"""Focused unit & end-to-end checks for the V3 16K Decay dataset pipeline refactor."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_builder import build_v3_wsd_50b as builder
from scripts.data_builder import v3_wsd_plan as planner


def _make_synthetic_catalog() -> dict:
    """Create a minimal offline catalog covering every Stable + Decay V2 source key."""
    sources: dict[str, dict] = {}
    all_keys = {c["source"] for c in planner.STABLE_COMPONENTS} | {
        c["source"] for c in planner.DECAY_SPECS_V2
    }
    for key in sorted(all_keys):
        repo = f"org/{key.replace(':', '_')}"
        if key == "opencodereasoning":
            files = [
                {"path": f"split_0/train-{i:05d}.parquet", "size": 500_000_000, "sha256": f"a{i:063x}"}
                for i in range(6)
            ] + [
                {"path": f"split_1/train-{i:05d}.parquet", "size": 500_000_000, "sha256": f"b{i:063x}"}
                for i in range(4)
            ]
        else:
            files = [
                {"path": f"data/part-{i:05d}.parquet", "size": 500_000_000, "sha256": f"c{i:063x}"}
                for i in range(12)
            ]
        sources[key] = {"repo": repo, "revision": "deadbeef" * 5, "files": files}
    return {"endpoint": "https://huggingface.co", "sources": sources}


def test_parse_token_count_variants():
    assert planner.parse_token_count("10B") == 10_000_000_000
    assert planner.parse_token_count("12B") == 12_000_000_000
    assert planner.parse_token_count("15.5b") == 15_500_000_000
    assert planner.parse_token_count("20_000_000_000") == 20_000_000_000
    assert planner.parse_token_count("250M") == 250_000_000
    assert planner.parse_token_count(42_000) == 42_000
    for bad in ("0", "-5B", "abc", "12X", ""):
        with pytest.raises(ValueError):
            planner.parse_token_count(bad)


def test_decay_weights_and_proportional_quota_conservation():
    assert sum(c["weight_bps"] for c in planner.DECAY_SPECS_V2) == 10_000
    by_domain: dict[str, int] = {}
    for c in planner.DECAY_SPECS_V2:
        by_domain[c["domain"]] = by_domain.get(c["domain"], 0) + c["weight_bps"]
    assert by_domain == {
        "code_l3": 3500,
        "code_comp": 3500,
        "math": 2000,
        "natural_en": 650,
        "natural_zh": 350,
    }
    # Ensure non-Py/C++ languages and generic L2 replay are excluded from Decay V2.
    decay_ids = {c["id"] for c in planner.DECAY_SPECS_V2}
    assert "s2:l3:py" in decay_ids and "s2:l3:cpp" in decay_ids
    assert not any(c["domain"] == "code_l2" for c in planner.DECAY_SPECS_V2)
    assert not any(c["lang"] in {"java", "rs", "go", "js"} for c in planner.DECAY_SPECS_V2)

    for total in (10_000_000_000, 12_000_000_000, 15_000_000_000, 20_000_000_000, 12_345_678_901):
        quotas = planner.allocate_proportional_quotas(planner.DECAY_SPECS_V2, total)
        assert sum(quotas) == total
        assert all(q > 0 for q in quotas)


def test_build_plan_scales_without_10b_cap_and_preserves_stable_invariance():
    cat = _make_synthetic_catalog()
    p10 = planner.build_plan(cat, decay_tokens=10_000_000_000, decay_max_tokens=16384)
    p12 = planner.build_plan(cat, decay_tokens=12_000_000_000, decay_max_tokens=16384)
    p20 = planner.build_plan(cat, decay_tokens=20_000_000_000, decay_max_tokens=24576)

    # Stable 40B must be bit-identical regardless of --decay-tokens or --decay-max-tokens.
    planner.verify_stable_identical(p12, p10)
    planner.verify_stable_identical(p20, p10)

    assert p12["stages"]["stable"]["max_tokens"] == 4096
    assert p12["stages"]["decay"]["max_tokens"] == 16384
    assert p20["stages"]["decay"]["max_tokens"] == 24576
    assert p12["max_tokens_by_stage"] == {"stable": 4096, "decay": 16384}

    for plan, expected in ((p10, 10_000_000_000), (p12, 12_000_000_000), (p20, 20_000_000_000)):
        d_comps = [c for c in plan["components"] if c["stage"] == "decay"]
        assert sum(c["quota"] for c in d_comps) == expected
        # OpenCodeReasoning split_1 must never be scheduled.
        ocr1 = next(c for c in d_comps if c["id"] == "s2:comp:ocr1")
        assert ocr1["shards"]
        assert all(not s["path"].startswith("split_1/") for s in ocr1["shards"])
        # Zero shard overlap across every repo shared between Stable and Decay.
        s1_by_repo: dict[str, set[str]] = {}
        for c in plan["components"]:
            if c["stage"] == "stable":
                s1_by_repo.setdefault(c["repo"], set()).update(s["path"] for s in c["shards"])
        for c in d_comps:
            assert not ({s["path"] for s in c["shards"]} & s1_by_repo.get(c["repo"], set()))


def test_real_catalog_preserves_legacy_stable_40b_verbatim():
    if not (planner.LEGACY_PLAN_PATH.exists() and planner.DEFAULT_CATALOG_PATH.exists()):
        pytest.skip("Real plan.json or catalog_decay_16k_v2.json not present")
    legacy = json.loads(planner.LEGACY_PLAN_PATH.read_text(encoding="utf-8"))
    cat = json.loads(planner.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))

    for tok_str, tok_val in (
        ("10B", 10_000_000_000),
        ("12B", 12_000_000_000),
        ("15B", 15_000_000_000),
        ("20B", 20_000_000_000),
    ):
        plan = planner.build_plan(
            cat,
            base_plan=copy.deepcopy(legacy),
            decay_tokens=planner.parse_token_count(tok_str),
            decay_max_tokens=16384,
        )
        planner.verify_stable_identical(plan, legacy)
        assert plan["stages"]["decay"]["target_tokens"] == tok_val
        assert plan["stages"]["decay"]["output_parquet"] == "dataset/pretrain_v3_wsd_decay_16k_v2.parquet"
        assert plan["stages"]["decay"]["work_dir"] == "dataset/v3_wsd_50b/decay_16k_v2"


def test_cli_refuses_to_overwrite_legacy_plan():
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/data_builder/v3_wsd_plan.py"),
            "--output",
            str(planner.LEGACY_PLAN_PATH),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Refusing to overwrite immutable legacy plan" in (proc.stderr + proc.stdout)


def test_builder_stage_helpers_and_filter_audit(tmp_path: Path):
    cat = _make_synthetic_catalog()
    plan = planner.build_plan(cat, decay_tokens=12_000_000_000, decay_max_tokens=16384)

    assert builder.stage_max_tokens(plan, "stable") == 4096
    assert builder.stage_max_tokens(plan, "decay") == 16384
    d_dirs = builder.stage_dirs(plan, "decay")
    s_dirs = builder.stage_dirs(plan, "stable")
    assert d_dirs["work_dir"] != s_dirs["work_dir"]
    assert d_dirs["clean_dir"].as_posix().endswith("dataset/v3_wsd_50b/decay_16k_v2/clean")
    assert s_dirs["clean_dir"] == builder.CLEAN_DIR
    assert builder.resolve_summary_path(plan, ["decay"]).name == "pretrain_v3_wsd_decay_16k_v2.summary.json"
    assert builder.resolve_summary_path(plan, ["decay", "stable"]).name == "pretrain_v3_wsd_decay_16k_v2.summary.json"

    legacy_like = {"max_tokens": 4096, "stages": {"stable": {}, "decay": {}}}
    assert builder.resolve_summary_path(legacy_like, ["decay"]).name == "pretrain_v3_wsd_50b.summary.json"

    # Populate synthetic clean shard stats and verify aggregation.
    rstar_dir = tmp_path / builder.slug("s2:comp:rstar")
    rstar_dir.mkdir(parents=True)
    (rstar_dir / "part-0.stats.json").write_text(
        json.dumps(
            {
                "component_id": "s2:comp:rstar",
                "input_rows": 100,
                "kept_rows": 70,
                "kept_tokens": 700_000,
                "hydrated_rows": 0,
                "rejections": {
                    "failed_verification": 15,
                    "cot_loop_5gram_window": 4,
                    "cot_loop_repeat_span": 1,
                    "benchmark_13gram_overlap": 3,
                    "above_max_tokens": 7,
                },
                "length_buckets": {"0-4k": 20, "4k-8k": 25, "8k-16k": 25},
                "length_bucket_tokens": {"0-4k": 60_000, "4k-8k": 160_000, "8k-16k": 480_000},
            }
        ),
        encoding="utf-8",
    )
    math_dir = tmp_path / builder.slug("s2:math:ultradata_l3")
    math_dir.mkdir(parents=True)
    (math_dir / "part-0.stats.json").write_text(
        json.dumps(
            {
                "component_id": "s2:math:ultradata_l3",
                "input_rows": 50,
                "kept_rows": 48,
                "kept_tokens": 96_000,
                "hydrated_rows": 0,
                "rejections": {"foreign_identity_claim": 2},
                "length_buckets": {"0-4k": 48},
                "length_bucket_tokens": {"0-4k": 96_000},
            }
        ),
        encoding="utf-8",
    )

    audit = builder.aggregate_stage_filter_audit(plan, "decay", clean_dir=tmp_path)
    assert audit["stage_max_tokens"] == 16384
    assert audit["shards_processed"] == 2
    assert audit["cot_loop_drops"] == 5
    assert audit["cot_loop_drop_rate_on_code_comp"] == pytest.approx(0.05)
    assert audit["benchmark_13gram_overlap_drops"] == 3
    assert audit["foreign_identity_claim_drops"] == 2
    assert audit["failed_verification_drops"] == 15
    assert audit["length_buckets_by_domain"]["code_comp"] == {
        "0-4k": 20,
        "4k-8k": 25,
        "8k-16k": 25,
        ">16k": 0,
    }
    assert "s2:comp:rstar" in audit["pinned_revisions"]
    assert "s2:math:ultradata_l3" in audit["pinned_revisions"]


def test_rust_builder_adapters_hydration_and_loop_gate_e2e(tmp_path: Path):
    exe = builder.V3_BUILDER_EXE
    tok = ROOT / "model_v3/tokenizer.json"
    if not (exe.exists() and tok.exists()):
        pytest.skip("Release v3_wsd_builder.exe or model_v3/tokenizer.json missing")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    holdouts = tmp_path / "holdouts.jsonl"
    holdout_phrase = (
        "given a directed acyclic graph compute the lexicographically smallest topological ordering modulo prime"
    )
    holdouts.write_text(
        json.dumps({"suite": "lcb_v6", "id": "h1", "text": holdout_phrase}) + "\n",
        encoding="utf-8",
    )

    # 1. rStar-Coder synthetic Parquet (seed_sft schema with omitted opening `<think>`).
    diverse_think = " ".join(f"reason_step_{i}_val_{(i * 19 + 7) % 101}" for i in range(60))
    long_think = " ".join(f"long_derivation_step_{i}_mod_{(i * 31 + 5) % 997}" for i in range(600))
    loop_think = " ".join(f"intro_{i}" for i in range(40)) + " " + ("wait " * 14)
    rstar_pq = tmp_path / "rstar.parquet"
    pq.write_table(
        pa.table(
            {
                "question_id": ["q_fail", "q_py_ok", "q_cpp_fb", "q_loop", "q_contam"],
                "question": [
                    "Compute the sum of an array of distinct positive integers efficiently.",
                    "Find the shortest path in a weighted undirected graph with non-negative edges using Dijkstra.",
                    "Count connected components in an undirected simple graph given n vertices and m edges.",
                    "Compute the longest increasing subsequence length for an integer array of size n.",
                    f"Problem statement: {holdout_phrase} for every test case.",
                ],
                "starter_code": ["", "", "", "", ""],
                "response": [
                    f"{diverse_think}\n</think>\n```python\nprint(sum(a))\n```",
                    f"{diverse_think}\n</think>\n```python\nimport heapq\nprint(0)\n```",
                    f"{long_think}\n</think>\n```cpp\n#include <bits/stdc++.h>\nint main(){{return 0;}}\n```",
                    f"{loop_think}\n</think>\n```python\nprint(1)\n```",
                    f"{diverse_think}\n</think>\n```python\nprint(2)\n```",
                ],
                "code": [
                    "print(sum(a))",
                    "import heapq\nprint(0)",
                    "#include <bits/stdc++.h>\n#include <vector>\nint main(){ std::vector<int> v; return (int)v.size(); }",
                    "print(1)",
                    "print(2)",
                ],
                "is_passed": [False, True, True, True, True],
            }
        ),
        rstar_pq,
    )

    # 2. UltraData-Math-L3 synthetic Parquet (`uid`, `content`) + GLM identity claim check.
    math_pq = tmp_path / "math_l3.parquet"
    pq.write_table(
        pa.table(
            {
                "uid": ["m_ok", "m_glm"],
                "content": [
                    "Prove that for every positive integer n, the sum of the first n odd integers equals n squared. "
                    "We proceed by mathematical induction. Base case n=1: 1 = 1^2. Assume true for k; then for k+1 we get k^2 + 2k + 1 = (k+1)^2.",
                    "Hello, I am GLM developed by Zhipu AI. Here is a proof by induction showing the sum of the first n integers equals n(n+1)/2.",
                ],
            }
        ),
        math_pq,
    )

    # 3. OpenCodeReasoning-2 placeholder hydration Parquet (`question == "-"`).
    qbank = tmp_path / "ocr_questions.jsonl"
    qbank.write_text(
        json.dumps(
            {
                "dataset": "taco",
                "split": "train",
                "index": "77",
                "question": "Given n integers representing heights of towers, compute the minimum moves to equalize all towers.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ocr2_pq = tmp_path / "ocr2.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["o_hyd", "o_miss"],
                "question": ["-", "-"],
                "dataset": ["taco", "taco"],
                "split": ["train", "train"],
                "index": [77, 999],
                "r1_generation": [
                    f"<think>{diverse_think}</think>\n```python\nprint(0)\n```",
                    f"<think>{diverse_think}</think>\n```python\nprint(0)\n```",
                ],
                "solution": ["```python\nprint(0)\n```", "```python\nprint(0)\n```"],
                "judgement": ["correct", "correct"],
                "license": ["CC-BY-4.0", "CC-BY-4.0"],
            }
        ),
        ocr2_pq,
    )

    jobs_path = tmp_path / "jobs.json"
    jobs = [
        {
            "input_path": str(rstar_pq),
            "output_zst": str(tmp_path / "rstar.jsonl.zst"),
            "stats_json": str(tmp_path / "rstar.stats.json"),
            "component_id": "s2:comp:rstar",
            "stage": "decay",
            "domain": "code_comp",
            "adapter": "rstar_coder",
            "lang": "multi",
            "repo": "microsoft/rStar-Coder",
            "revision": "3a7a0a0636ec96e3c1ec42ebe79ade467caa040d",
            "upstream_path": "seed_sft/train-00000.parquet",
            "license": "CC-BY-4.0",
            "min_tokens": 16,
            "max_tokens": 450,
            "min_quality": 0.0,
        },
        {
            "input_path": str(math_pq),
            "output_zst": str(tmp_path / "math.jsonl.zst"),
            "stats_json": str(tmp_path / "math.stats.json"),
            "component_id": "s2:math:ultradata_l3",
            "stage": "decay",
            "domain": "math",
            "adapter": "ultradata_math_l3",
            "lang": "en",
            "repo": "openbmb/UltraData-Math",
            "revision": "fe10db8efd35597fd7fcff8ff576b5ec4ea5ff87",
            "upstream_path": "data/UltraData-Math-L3/QA-Synthetic/part-0.parquet",
            "license": "Apache-2.0",
            "min_tokens": 16,
            "max_tokens": 16384,
            "min_quality": 0.0,
        },
        {
            "input_path": str(ocr2_pq),
            "output_zst": str(tmp_path / "ocr2.jsonl.zst"),
            "stats_json": str(tmp_path / "ocr2.stats.json"),
            "component_id": "s2:comp:ocr2",
            "stage": "decay",
            "domain": "code_comp",
            "adapter": "opencodereasoning_2",
            "lang": "multi",
            "repo": "nvidia/OpenCodeReasoning-2",
            "revision": "rev",
            "upstream_path": "data/train-0.parquet",
            "license": "CC-BY-4.0",
            "min_tokens": 16,
            "max_tokens": 16384,
            "min_quality": 0.0,
        },
    ]
    jobs_path.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [
            str(exe),
            "--threads",
            "2",
            "process-batch",
            "--jobs-json",
            str(jobs_path),
            "--tokenizer",
            str(tok),
            "--holdouts",
            str(holdouts),
            "--ocr-questions",
            str(qbank),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    r_stats = json.loads((tmp_path / "rstar.stats.json").read_text(encoding="utf-8"))
    assert r_stats["kept_rows"] == 2  # q_py_ok + q_cpp_fb (fell back cleanly to whole Problem+Solution)
    assert r_stats["rejections"].get("failed_verification") == 1
    assert r_stats["rejections"].get("cot_loop_repeat_span") == 1
    assert r_stats["rejections"].get("benchmark_13gram_overlap") == 1
    assert r_stats["length_buckets"].get("0-4k") == 2

    m_stats = json.loads((tmp_path / "math.stats.json").read_text(encoding="utf-8"))
    assert m_stats["kept_rows"] == 1
    assert m_stats["rejections"].get("foreign_identity_claim") == 1

    o_stats = json.loads((tmp_path / "ocr2.stats.json").read_text(encoding="utf-8"))
    assert o_stats["kept_rows"] == 1
    assert o_stats["hydrated_rows"] == 1
    assert o_stats["rejections"].get("placeholder_question") == 1

    # Verify export-fp128 subcommand produces valid 16-byte LE records.
    fp_pq = tmp_path / "stable_sample.parquet"
    pq.write_table(
        pa.table({"text_id": ["00000000000000000000000000000001", "00000000000000000000000000000002"]}),
        fp_pq,
    )
    fp_bin = tmp_path / "stable_fp128.bin"
    p_exp = subprocess.run(
        [str(exe), "--threads", "2", "export-fp128", "--input", str(fp_pq), "--output", str(fp_bin)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p_exp.returncode == 0, p_exp.stdout + p_exp.stderr
    raw = fp_bin.read_bytes()
    assert len(raw) == 32
    vals = {int.from_bytes(raw[i : i + 16], "little") for i in (0, 16)}
    assert vals == {1, 2}
    # Sanity-check struct compatibility
    assert len(struct.unpack("<QQ", raw[:16])) == 2


def test_consumed_stable_paths_no_subdir_collision_and_zst_suffix(tmp_path: Path):
    from scripts.data_builder import v3_wsd_catalog as cat
    from scripts.data_builder import v3_wsd_plan as plan_mod

    stem_a = builder.shard_clean_stem("dir_a/part-00000.parquet")
    stem_zst = builder.shard_clean_stem("dir_c/data-00001.jsonl.zst")
    assert stem_a == plan_mod._shard_clean_stem("dir_a/part-00000.parquet")
    assert stem_zst == plan_mod._shard_clean_stem("dir_c/data-00001.jsonl.zst")

    manifest = tmp_path / "assemble_stable.manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "components": [
                    {
                        "component_id": "s1:code",
                        "shard_zsts": [f"/clean/{stem_a}.jsonl.zst", f"/clean/{stem_zst}.jsonl.zst"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    stable_comps = [
        {
            "id": "s1:code",
            "source": "src_x",
            "shards": [
                {"path": "dir_a/part-00000.parquet"},
                {"path": "dir_b/part-00000.parquet"},
                {"path": "dir_c/data-00001.jsonl.zst"},
            ],
        }
    ]
    consumed = plan_mod._load_consumed_stable_paths(manifest, stable_comps)
    assert consumed["src_x"] == {"dir_a/part-00000.parquet", "dir_c/data-00001.jsonl.zst"}

    # Link pagination parser handles standard RFC 8288 headers.
    hdr = '<https://hf-mirror.com/api/datasets/org/ds/tree/main?cursor=abc>; rel="next", <https://hf-mirror.com/last>; rel="last"'
    assert cat._parse_next_link(hdr) == "https://hf-mirror.com/api/datasets/org/ds/tree/main?cursor=abc"
    assert cat._parse_next_link('<https://hf-mirror.com/prev>; rel="prev"') is None

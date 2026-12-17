#!/usr/bin/env python3
"""Generate the strictly unseen 3.0B Forensic-Calibrated Algorithmic/Execution/STEM CPT plan
for Instinct V3 1.038B (Block 1: 27.0h on RTX 5090).

Calibrated to live `step 546k` (74.6% Stage-2 16K) forensics:
- Excludes EVERY shard consumed in Stage 1 (40B Stable) AND Stage 2 (12B 16K Decay).
- Concatenates `stable_fp128.bin` + `decay_fp128.bin` into a unified `exclude_fp128.bin`
  for exact cross-stage 128-bit text deduplication in `v3_wsd_builder`.
- Cuts rambling 8K-16K R1 CoT to 0% (all CoT capped <= 4,096 tok, `uniq5 >= 0.90`),
  retaining a 3% non-CoT 8K-16K multi-file Python/STEM anchor for native 16K RoPE.
- Targets the 4 measured step-546k bottlenecks directly:
    20% Code Execution Tracing & Bug-Fix Diffs (600M)
    25% Concise (<=4K) Algo Editorials & Typed Python/LeetCode CP (750M)
    25% High-Density EN Reading Comprehension, STEM & World Knowledge (750M)
    15% Concise (<=4K) Discrete Math, Combinatorics & Proofs (450M)
    15% Idiomatic Python (8%) + Clean ZH (4%) + Non-CoT 8K-16K Anchor (3%) (450M)

Run from the repository root::

    python scripts/data_builder/v3_cpt_algo_plan.py --concat-exclude-fp128
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_builder.v3_wsd_plan import (
    _filter_source_files,
    _load_consumed_stable_paths,
    allocate_proportional_quotas,
    deterministic_shuffle,
    parse_token_count,
)


WORK = ROOT / "dataset/v3_wsd_50b"
DEFAULT_CATALOG = WORK / "catalog_decay_16k_v2.json"
DEFAULT_BASE_PLAN = WORK / "plan_decay_16k_v2.json"
DEFAULT_STABLE_MANIFEST = WORK / "staging/assemble_stable.manifest.json"
DEFAULT_DECAY_MANIFEST = WORK / "decay_16k_v2/staging/assemble_decay.manifest.json"
DEFAULT_STABLE_FP128 = WORK / "decay_16k_v2/staging/stable_fp128.bin"
DEFAULT_DECAY_FP128 = WORK / "decay_16k_v2/staging/decay_fp128.bin"
DEFAULT_OUT_PLAN = WORK / "plan_cpt_algo_3b.json"
DEFAULT_CPT_WORK = WORK / "cpt_algo_3b"
CPT_SEED = 20261217

# Forensic-calibrated 3.0B CPT mixture — 151-task LCBv6 exhaustive audit rebalance (exact sum = 10,000 bps = 100.0%)
#   35.0% (1,050M) Concise (<=4K) Algo Editorials, Typed Python/LeetCode CP & Math-Code (0% C++, 0% >4K CoTs)
#   25.0% (  750M) Code Execution Tracing, Unit-Tested Python & Bug-Fix Diffs (real assert/test/doctest filter)
#   15.0% (  450M) Concise (<=4K) Discrete Math, Combinatorics & Self-Checked Algebra
#   12.0% (  360M) High-Density EN STEM/CS Textbooks, Formal Logic & Core Wikipedia (~2x Stage-2 EN share)
#   13.0% (  390M) Idiomatic Python L3 (6%) + Clean ZH (4%) + Non-CoT 8K-16K RoPE Anchor (3%)
CPT_ALGO_3B_SPECS: list[dict] = [
    # ── Group 1: Code Execution Tracing, Unit-Test Python & Bug-Fix Diffs (25.0% = 750M)
    {
        "id": "cpt:exec:commitpackft_py",
        "group": "exec_trace_and_debug",
        "domain": "code_debug",
        "source_kind": "local_jsonl",
        "source": "commitpackft_python",
        "local_path": "dataset/first_sft_sources/commitpackft/data/python/data.jsonl",
        "weight_bps": 100,  # 30M (actual clean ~22.9M; overflows remainder to py_trace_and_unittest)
        "min_tokens": 64,
        "max_tokens": 4096,
        "license": "permissive-open; bigcode/commitpackft",
        "overflow_to": "cpt:exec:py_trace_and_unittest",
        "note": "On-disk Python bug-fix commit diffs (56K rows, 135.9 MB); teaches exact diff/edge-case repair",
    },
    {
        "id": "cpt:exec:py_trace_and_unittest",
        "group": "exec_trace_and_debug",
        "domain": "code_trace",
        "source_kind": "catalog_or_synth",
        "source": "ultradata_l3:py",
        "adapter": "ultradata_l3_unittest_trace",
        "weight_bps": 2400,  # 720M (~727.1M after commitpackft overflow)
        "min_tokens": 128,
        "max_tokens": 4096,
        "license": "Apache-2.0",
        "note": "Untouched UltraData-Code L3 Python strictly filtered in Rust for assert/unittest/pytest/doctest/trace signals (0% C++, CRUXEval-decontaminated)",
    },
    # ── Group 2: Concise (<=4K) Algo Editorials, Typed Python/LeetCode & Math-Code (35.0% = 1,050M)
    {
        "id": "cpt:algo:cf_editorials_py",
        "group": "concise_algo_editorials",
        "domain": "code_comp",
        "source_kind": "local_parquet_dir",
        "source": "cf_cots_editorials_py",
        "local_path": "dataset/v3_sft_sources/codeforces_cots/solutions_w_editorials_py_decontaminated",
        "repo": "open-r1/codeforces-cots",
        "revision": "39ac85c150806230473c70ad72c31f6232fe3f41",
        "weight_bps": 100,  # 30M (actual clean ~7.1M; overflows remainder to ocr2_concise_py)
        "min_tokens": 128,
        "max_tokens": 4096,
        "cot_loop_threshold": 0.90,
        "license": "CC-BY-4.0",
        "overflow_to": "cpt:algo:ocr2_concise_py",
        "note": "Official Codeforces editorials + Python solutions (<=4K, strict uniq5>=0.90)",
    },
    {
        "id": "cpt:algo:kodcode_typed_py",
        "group": "concise_algo_editorials",
        "domain": "code_comp",
        "source_kind": "local_parquet_dir",
        "source": "kodcode_sft_4o",
        "local_path": "dataset/quality_python_sft/raw/kodcode_sft_4o/data",
        "weight_bps": 600,  # 180M (actual clean ~177.6M; overflows remainder to ocr2_concise_py)
        "min_tokens": 128,
        "max_tokens": 4096,
        "filter_rule": "4o_correctness == 'True'",
        "license": "Apache-2.0",
        "overflow_to": "cpt:algo:ocr2_concise_py",
        "note": "Typed Python/LeetCode/algorithmic complete+instruct verified solutions + unit tests",
    },
    {
        "id": "cpt:algo:ocr1_concise_py",
        "group": "concise_algo_editorials",
        "domain": "code_comp",
        "source_kind": "catalog",
        "source": "opencodereasoning",
        "adapter": "opencodereasoning",
        "weight_bps": 900,  # 270M
        "min_tokens": 128,
        "max_tokens": 4096,
        "cot_loop_threshold": 0.90,
        "license": "CC-BY-4.0",
        "overflow_to": "cpt:algo:ocr2_concise_py",
        "note": "22 strictly untouched OCR1 Python shards; <=4K concise traces or compact Problem+Solution fallback (0% C++, 0% >4K CoT)",
    },
    {
        "id": "cpt:algo:megamath_code",
        "group": "concise_algo_editorials",
        "domain": "code_algo",
        "source_kind": "catalog",
        "source": "megamath_code",
        "adapter": "megamath",
        "weight_bps": 600,  # 180M
        "min_tokens": 128,
        "max_tokens": 4096,
        "license": "ODC-By-1.0",
        "overflow_to": "cpt:algo:ocr2_concise_py",
        "note": "16 untouched LLM360/MegaMath code shards (1.85 GB) filtered strictly to Python mathematical algorithms (0% C++)",
    },
    {
        "id": "cpt:algo:ocr2_concise_py",
        "group": "concise_algo_editorials",
        "domain": "code_comp",
        "source_kind": "catalog",
        "source": "opencodereasoning_2",
        "adapter": "opencodereasoning_2",
        "path_contains": "/python/",
        "weight_bps": 1300,  # 390M (~415M+ after overflows)
        "min_tokens": 128,
        "max_tokens": 4096,
        "cot_loop_threshold": 0.90,
        "license": "CC-BY-4.0",
        "overflow_to": "cpt:exec:py_trace_and_unittest",
        "note": "33 strictly untouched OCR2 train/python/ shards ONLY (0% train/cpp/, hydrated via ocr_questions.jsonl, <=4K concise or compact Solution, uniq5>=0.90)",
    },
    # ── Group 3: High-Density EN STEM/CS Textbooks, Formal Logic & Core Wikipedia (12.0% = 360M)
    {
        "id": "cpt:en:cosmopedia_v2",
        "group": "en_reading_stem",
        "domain": "natural_en",
        "source_kind": "hf_pinned",
        "source": "smollm_cosmopedia_v2",
        "repo": "HuggingFaceTB/smollm-corpus",
        "revision": "3ba9d605774198c5868892d7a8deda78031a781f",
        "subpath": "cosmopedia-v2",
        "weight_bps": 600,  # 180M
        "min_tokens": 128,
        "max_tokens": 4096,
        "license": "ODC-By-1.0",
        "note": "High-density STEM/CS textbooks & structured explanations (~2x Stage-2 EN share without burning CPT on trivia)",
    },
    {
        "id": "cpt:en:wikipedia_en",
        "group": "en_reading_stem",
        "domain": "natural_en",
        "source_kind": "hf_pinned",
        "source": "wikimedia_wikipedia_en",
        "repo": "wikimedia/wikipedia",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "subpath": "20231101.en",
        "weight_bps": 400,  # 120M
        "min_tokens": 128,
        "max_tokens": 4096,
        "license": "CC-BY-SA-3.0",
        "note": "Dense encyclopedic EN facts & reading comprehension to stop MMLU/ARC-C decay",
    },
    {
        "id": "cpt:en:fineweb_edu_untouched",
        "group": "en_reading_stem",
        "domain": "natural_en",
        "source_kind": "catalog",
        "source": "fineweb_edu_en",
        "adapter": "fineweb_en",
        "weight_bps": 200,  # 60M
        "min_tokens": 128,
        "max_tokens": 4096,
        "min_quality": 4.0,
        "license": "ODC-By-1.0",
        "note": "Untouched FineWeb-Edu EN shards (score >= 4.0) outside Stage 1 & Stage 2",
    },
    # ── Group 4: Concise (<=4K) Discrete Math, Combinatorics & Proofs (15.0% = 450M)
    {
        "id": "cpt:math:numinamath_valid_yes",
        "group": "concise_discrete_math",
        "domain": "math",
        "source_kind": "local_parquet_dir",
        "source": "numinamath_1.5",
        "local_path": "dataset/numinamath-1.5/data",
        "weight_bps": 700,  # 210M (382.25M clean already on disk)
        "min_tokens": 64,
        "max_tokens": 4096,
        "filter_rule": "problem_is_valid == 'Yes' && solution_is_valid == 'Yes'",
        "license": "Apache-2.0",
        "overflow_to": "cpt:math:ultradata_math_l3",
        "note": "On-disk NuminaMath-1.5 competition proofs strictly validated on UTF-8 string 'Yes'",
    },
    {
        "id": "cpt:math:ultradata_math_l3",
        "group": "concise_discrete_math",
        "domain": "math",
        "source_kind": "catalog",
        "source": "ultradata_math_l3",
        "adapter": "ultradata_math_l3",
        "weight_bps": 500,  # 150M
        "min_tokens": 64,
        "max_tokens": 4096,
        "license": "Apache-2.0",
        "note": "Untouched UltraData-Math-L3 shards (193 untouched available)",
    },
    {
        "id": "cpt:math:finemath4_and_megamath",
        "group": "concise_discrete_math",
        "domain": "math",
        "source_kind": "catalog",
        "source": "finemath_4plus",
        "adapter": "finemath",
        "weight_bps": 300,  # 90M
        "min_tokens": 64,
        "max_tokens": 4096,
        "min_quality": 4.0,
        "license": "ODC-By-1.0",
        "overflow_to": "cpt:math:ultradata_math_l3",
        "note": "Untouched FineMath-4+ shards for discrete math & combinatorics",
    },
    # ── Group 5: Idiomatic Python (6%) + Clean ZH (4%) + Non-CoT 8K-16K Anchor (3%) (13.0% = 390M)
    {
        "id": "cpt:anchor:ultradata_l3_py",
        "group": "py_zh_and_16k_anchor",
        "domain": "code_l3",
        "source_kind": "catalog",
        "source": "ultradata_l3:py",
        "adapter": "ultradata_l3",
        "weight_bps": 600,  # 180M
        "min_tokens": 128,
        "max_tokens": 4096,
        "license": "Apache-2.0",
        "note": "Untouched idiomatic Python L3 shards (trimmed 8%->6% per 151-task audit)",
    },
    {
        "id": "cpt:anchor:zh_fineweb",
        "group": "py_zh_and_16k_anchor",
        "domain": "natural_zh",
        "source_kind": "catalog",
        "source": "chinese_fineweb_edu",
        "adapter": "fineweb_zh",
        "weight_bps": 400,  # 120M
        "min_tokens": 64,
        "max_tokens": 4096,
        "license": "Apache-2.0",
        "note": "Untouched clean Chinese-FineWeb-Edu shards",
    },
    {
        "id": "cpt:anchor:long_non_cot_16k",
        "group": "py_zh_and_16k_anchor",
        "domain": "code_long_anchor",
        "source_kind": "catalog",
        "source": "ultradata_l3:py",
        "adapter": "ultradata_l3",
        "weight_bps": 300,  # 90M
        "min_tokens": 8192,
        "max_tokens": 16384,
        "license": "Apache-2.0",
        "note": "Non-CoT 8K-16K multi-file Python / long technical documents preserving native 16K RoPE without meandering R1 CoTs",
    },
]

assert sum(c["weight_bps"] for c in CPT_ALGO_3B_SPECS) == 10_000, "CPT weights must sum to 10,000 bps"


def _load_consumed_from_manifest(manifest_path: Path, plan_components: list[dict]) -> dict[str, set[str]]:
    if not manifest_path.exists():
        return {}
    return _load_consumed_stable_paths(manifest_path, plan_components)


def concat_exclude_fp128(stable_fp: Path, decay_fp: Path, out_fp: Path) -> dict:
    """Concatenate 128-bit (16-byte) fingerprint binaries from Stage 1 and Stage 2."""
    for p in (stable_fp, decay_fp):
        if not p.exists():
            raise FileNotFoundError(f"Missing fp128 file: {p}")
        sz = p.stat().st_size
        if sz % 16 != 0:
            raise ValueError(f"{p} size {sz} is not a multiple of 16 bytes!")

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total_bytes = 0
    with out_fp.open("wb") as out_f:
        for src in (stable_fp, decay_fp):
            with src.open("rb") as in_f:
                while True:
                    chunk = in_f.read(8 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    digest.update(chunk)
                    total_bytes += len(chunk)

    assert total_bytes == stable_fp.stat().st_size + decay_fp.stat().st_size
    return {
        "output": str(out_fp.resolve()),
        "stable_entries": stable_fp.stat().st_size // 16,
        "decay_entries": decay_fp.stat().st_size // 16,
        "total_entries": total_bytes // 16,
        "total_bytes": total_bytes,
        "sha256": digest.hexdigest(),
    }


def build_cpt_plan(
    *,
    catalog_path: Path,
    base_plan_path: Path,
    stable_manifest: Path,
    decay_manifest: Path,
    total_tokens: int,
    seed: int,
) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    base_plan = json.loads(base_plan_path.read_text(encoding="utf-8"))
    all_base_comps = base_plan.get("components", [])

    # Union of consumed shard paths across BOTH Stage 1 (40B) AND Stage 2 (12B 16K)
    consumed_s1 = _load_consumed_from_manifest(stable_manifest, [c for c in all_base_comps if c["stage"] == "stable"])
    consumed_s2 = _load_consumed_from_manifest(decay_manifest, [c for c in all_base_comps if c["stage"] == "decay"])

    reserved_by_source: dict[str, set[str]] = {}
    reserved_by_repo: dict[str, set[str]] = {}
    comp_repo_map = {c["source"]: c.get("repo", "") for c in all_base_comps}

    for src_map in (consumed_s1, consumed_s2):
        for src_key, paths in src_map.items():
            reserved_by_source.setdefault(src_key, set()).update(paths)
            repo = comp_repo_map.get(src_key)
            if repo:
                reserved_by_repo.setdefault(repo, set()).update(paths)

    # Also reserve any shard explicitly scheduled in Stage 1 plan when manifest lacked an entry
    for comp in all_base_comps:
        if comp["stage"] == "stable" and comp["source"] not in consumed_s1:
            paths = {s["path"] for s in comp.get("shards", [])}
            reserved_by_source.setdefault(comp["source"], set()).update(paths)
            if comp.get("repo"):
                reserved_by_repo.setdefault(comp["repo"], set()).update(paths)

    quotas = allocate_proportional_quotas(CPT_ALGO_3B_SPECS, total_tokens)
    components = []
    # Keep track of catalog shards split across multiple components sharing `ultradata_l3:py`
    assigned_in_cpt: dict[str, set[str]] = {}

    for spec, quota in zip(CPT_ALGO_3B_SPECS, quotas):
        entry = dict(spec)
        entry["weight"] = round(spec["weight_bps"] / 10_000.0, 6)
        entry["quota"] = int(quota)
        kind = spec["source_kind"]
        if kind in ("catalog", "catalog_or_synth"):
            src_key = spec["source"]
            src_info = catalog["sources"].get(src_key)
            if not src_info:
                raise KeyError(f"Source {src_key!r} missing from catalog {catalog_path}")
            repo = src_info["repo"]
            eligible = _filter_source_files(src_key, src_info["files"])
            shuffled = deterministic_shuffle(eligible, f"cpt3b:{spec['id']}:{src_key}", seed=seed)
            reserved = (
                reserved_by_source.get(src_key, set())
                | reserved_by_repo.get(repo, set())
                | assigned_in_cpt.get(src_key, set())
            )
            free_shards = [f for f in shuffled if f["path"] not in reserved]
            if spec.get("path_contains"):
                needle = str(spec["path_contains"])
                free_shards = [f for f in free_shards if needle in f["path"]]
            # Partition ultradata_l3:py cleanly across its 3 CPT roles so they stay shard-disjoint too
            if src_key == "ultradata_l3:py" and len(free_shards) >= 12:
                take = max(4, min(len(free_shards) // 3, 35))
                free_shards = free_shards[:take]
            assigned_in_cpt.setdefault(src_key, set()).update(f["path"] for f in free_shards)
            entry["repo"] = repo
            entry["revision"] = src_info["revision"]
            entry["untouched_shard_count"] = len(free_shards)
            entry["untouched_bytes"] = sum(int(f.get("size", 0)) for f in free_shards)
            entry["shards"] = free_shards
            # Disjointness assertion
            overlap = {s["path"] for s in free_shards} & (reserved_by_source.get(src_key, set()) | reserved_by_repo.get(repo, set()))
            assert not overlap, f"Shard overlap in {spec['id']}: {len(overlap)}"
        components.append(entry)

    # Group summary
    group_totals: dict[str, int] = {}
    for c in components:
        group_totals[c["group"]] = group_totals.get(c["group"], 0) + c["quota"]

    return {
        "name": "instinct_v3_cpt_algo_3b",
        "schema_version": 3,
        "tokenizer_path": "model_v3/tokenizer.json",
        "holdouts_path": "dataset/v3_sft_sources/holdouts_v3_sft.jsonl",
        "exclude_fp128_path": "dataset/v3_wsd_50b/cpt_algo_3b/staging/exclude_fp128.bin",
        "ocr_questions_path": "dataset/v3_wsd_50b/staging/ocr_hydrate/ocr_questions.jsonl",
        "seed": seed,
        "target_tokens": total_tokens,
        "max_tokens": 16384,
        "cot_max_tokens": 4096,
        "group_quotas": group_totals,
        "recommended_remote_5090_training_contract": {
            "compute_profile": "v2_mxfp8_16k",
            "batch_size": 1,
            "max_seq_len": 16384,
            "accumulation_steps": 6,
            "use_grad_checkpoint": 5,
            "ckpt5_hybrid_layers": 24,
            "learning_rate": 7.0e-5,
            "lr_schedule": "sqrt",
            "lr_warmup_ratio": 0.03,
            "lr_init_ratio": 0.05,
            "lr_min_ratio": 0.02,
            "weight_decay": 0.05,
            "milestone_fracs": "0.85,0.90,0.95",
            "milestone_dir": "/root/autodl-tmp/cpt_algo_3b_soup",
            "estimated_5090_hours": round(total_tokens / (31_100 * 3600), 2),
        },
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--base-plan", type=Path, default=DEFAULT_BASE_PLAN)
    parser.add_argument("--stable-manifest", type=Path, default=DEFAULT_STABLE_MANIFEST)
    parser.add_argument("--decay-manifest", type=Path, default=DEFAULT_DECAY_MANIFEST)
    parser.add_argument("--stable-fp128", type=Path, default=DEFAULT_STABLE_FP128)
    parser.add_argument("--decay-fp128", type=Path, default=DEFAULT_DECAY_FP128)
    parser.add_argument("--tokens", default="3.0B", help="Total CPT token budget (default 3.0B)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PLAN)
    parser.add_argument("--concat-exclude-fp128", action="store_true", help="Concatenate stable_fp128 + decay_fp128")
    parser.add_argument("--seed", type=int, default=CPT_SEED)
    args = parser.parse_args()

    total_tokens = parse_token_count(args.tokens)
    plan = build_cpt_plan(
        catalog_path=args.catalog,
        base_plan_path=args.base_plan,
        stable_manifest=args.stable_manifest,
        decay_manifest=args.decay_manifest,
        total_tokens=total_tokens,
        seed=args.seed,
    )

    if args.concat_exclude_fp128:
        out_fp = DEFAULT_CPT_WORK / "staging/exclude_fp128.bin"
        fp_meta = concat_exclude_fp128(args.stable_fp128, args.decay_fp128, out_fp)
        plan["exclude_fp128_meta"] = fp_meta
        print(
            f"[fp128] concatenated stable ({fp_meta['stable_entries']:,}) + decay ({fp_meta['decay_entries']:,}) "
            f"= {fp_meta['total_entries']:,} entries ({fp_meta['total_bytes']/1e6:.2f} MB)",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    print(f"[cpt-plan] wrote {args.output} (target={total_tokens/1e9:.2f}B tokens)")
    for c in plan["components"]:
        extra = ""
        if "untouched_shard_count" in c:
            extra = f" | untouched_shards={c['untouched_shard_count']:3d} ({c['untouched_bytes']/1e9:5.2f} GB)"
        print(f"  {c['id']:32s} {c['quota']/1e6:6.1f}M ({c['weight']*100:4.1f}%) max_tok={c['max_tokens']:5d}{extra}")


if __name__ == "__main__":
    main()

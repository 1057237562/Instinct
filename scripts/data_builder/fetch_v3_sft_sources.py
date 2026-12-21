"""Pinned, resumable, SHA-256-verified Hugging Face source fetcher for Instinct V3 SFT.

Downloads pinned commit revisions of ungated datasets into `dataset/v3_sft_sources/`,
verifies every LFS SHA-256 and byte size against the HF tree API, writes a deterministic
`fetch_manifest.json`, and builds the unified `holdouts_v3_sft.jsonl` benchmark holdout
superset (`holdouts_v3` + `IFEval` + `MMLU all/test` + `CRUXEval`).

Run from the repository root::

    python scripts/data_builder/fetch_v3_sft_sources.py --groups holdouts tools cf_cots
    python scripts/data_builder/fetch_v3_sft_sources.py --groups ultradata_sft rstar --workers 4
    python scripts/data_builder/fetch_v3_sft_sources.py --build-holdouts-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass


DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_OUT_DIR = Path("dataset/v3_sft_sources")
DEFAULT_BASE_HOLDOUTS = Path("dataset/v3_wsd_50b/holdouts_v3.jsonl")
DEFAULT_PAUSE_PATHS = (Path("checkpoints/.pause_request"),)


@dataclass(frozen=True)
class SourceSpec:
    group: str
    name: str
    repo: str
    rev: str
    subpath: str
    local_subdir: str
    selected_paths: tuple[str, ...]  # exact repo paths; empty => all data files in subpath


def _evenly_spaced(prefix: str, total: int, width: int, indices: list[int]) -> tuple[str, ...]:
    return tuple(f"{prefix}{idx:0{width}d}-of-{total:0{width}d}.jsonl" for idx in indices)


def build_source_specs() -> list[SourceSpec]:
    """Return pinned commit SHAs and exact file selections for all V3 SFT source groups."""
    ud_rev = "affda6aca75e7cff78e73f93ad08d4c3b01f097c"
    ud_repo = "openbmb/UltraData-SFT-2605"

    return [
        # ── Holdouts (~3.9 MB total) ─────────────────────────────────────────
        SourceSpec(
            group="holdouts",
            name="ifeval",
            repo="google/IFEval",
            rev="966cd89545d6b6acfd7638bc708b98261ca58e84",
            subpath="",
            local_subdir="holdouts/ifeval",
            selected_paths=("ifeval_input_data.jsonl",),
        ),
        SourceSpec(
            group="holdouts",
            name="mmlu_test",
            repo="cais/mmlu",
            rev="c30699e8356da336a370243923dbaf21066bb9fe",
            subpath="all",
            local_subdir="holdouts/mmlu",
            selected_paths=("all/test-00000-of-00001.parquet",),
        ),
        SourceSpec(
            group="holdouts",
            name="cruxeval",
            repo="cruxeval-org/cruxeval",
            rev="b96af0450242eb4da433032b90998f25588a5d0f",
            subpath="",
            local_subdir="holdouts/cruxeval",
            selected_paths=("test.jsonl",),
        ),
        # ── Apache-2.0 Tool Calling (~190 MB total) ──────────────────────────
        SourceSpec(
            group="tools",
            name="hermes_reasoning_tool_use",
            repo="interstellarninja/hermes_reasoning_tool_use",
            rev="c27e454925db6295b160d20ad8a756aa75bfdb77",
            subpath="data",
            local_subdir="tools/hermes_reasoning_tool_use",
            selected_paths=("data/train-00000-of-00001.parquet",),
        ),
        SourceSpec(
            group="tools",
            name="hermes_function_calling_v1",
            repo="NousResearch/hermes-function-calling-v1",
            rev="dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
            subpath="",
            local_subdir="tools/hermes_function_calling_v1",
            selected_paths=(
                "func-calling.json",
                "func-calling-singleturn.json",
                "glaive-function-calling-5k.json",
            ),
        ),
        # ── Open-R1 Codeforces CoTs (~966 MB total) ──────────────────────────
        SourceSpec(
            group="cf_cots",
            name="cf_cots_py",
            repo="open-r1/codeforces-cots",
            rev="39ac85c150806230473c70ad72c31f6232fe3f41",
            subpath="solutions_py_decontaminated",
            local_subdir="codeforces_cots",
            selected_paths=(),
        ),
        SourceSpec(
            group="cf_cots",
            name="cf_cots_editorials_py",
            repo="open-r1/codeforces-cots",
            rev="39ac85c150806230473c70ad72c31f6232fe3f41",
            subpath="solutions_w_editorials_py_decontaminated",
            local_subdir="codeforces_cots",
            selected_paths=(),
        ),
        # ── Selective OpenBMB UltraData-SFT-2605 (48 shards, ~5.42 GB) ───────
        SourceSpec(
            group="ultradata_sft",
            name="ud_think_code",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Code",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/think/Code/Code_think_part-", 279, 3, [1, 70, 140, 210]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_nothink_code",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/no_think/Code",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced(
                "data/no_think/Code/Code_no_think_part-",
                300,
                3,
                [1 + 18 * i for i in range(16)],
            ),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_think_math",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Math",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/think/Math/Math_think_part-", 250, 3, [1, 85, 170]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_nothink_math",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/no_think/Math",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/no_think/Math/Math_no_think_part-", 300, 3, [1, 150]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_think_knowledge",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Knowledge",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/think/Knowledge/Knowledge_think_part-", 50, 2, [1, 25]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_nothink_knowledge",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/no_think/Knowledge",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced(
                "data/no_think/Knowledge/Knowledge_no_think_part-",
                80,
                2,
                [1, 14, 27, 40, 53, 66],
            ),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_think_if",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/IF",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/think/IF/IF_think_part-", 20, 2, [1, 6, 11, 16]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_nothink_if",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/no_think/IF",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/no_think/IF/IF_no_think_part-", 20, 2, [1, 6, 11, 16]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_think_zh",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Chinese-general",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/think/Chinese-general/Chinese-general_think_part-", 50, 2, [1, 17, 34]),
        ),
        SourceSpec(
            group="ultradata_sft",
            name="ud_nothink_zh",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/no_think/Chinese-general",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced("data/no_think/Chinese-general/Chinese-general_no_think_part-", 50, 2, [1, 13, 25, 37]),
        ),
        # ── Microsoft rStar-Coder (35 shards, ~18.59 GB) ─────────────────────
        SourceSpec(
            group="rstar",
            name="rstar_seed_sft",
            repo="microsoft/rStar-Coder",
            rev="3a7a0a0636ec96e3c1ec42ebe79ade467caa040d",
            subpath="seed_sft",
            local_subdir="rstar_coder",
            selected_paths=(),
        ),
        SourceSpec(
            group="rstar",
            name="rstar_synthetic_sft",
            repo="microsoft/rStar-Coder",
            rev="3a7a0a0636ec96e3c1ec42ebe79ade467caa040d",
            subpath="synthetic_sft",
            local_subdir="rstar_coder",
            selected_paths=(),
        ),
        # ── Scaled UltraData-SFT-2605 CompCode Waves (May-2026 non-looping CoT) ──
        # Wave 1 (~21.5 GB): 44 extra no_think/Code shards + 36 stratified think/Code shards
        # across all 4 compcode blocks (OCR, OCR-2 non-tail, rStar-Coder, OpenCodeInstruct-Reasoning)
        SourceSpec(
            group="ultradata_compcode_w1",
            name="ud_compcode_w1_nothink_code",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/no_think/Code",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced(
                "data/no_think/Code/Code_no_think_part-",
                300,
                3,
                [4 + 6 * i for i in range(44)],
            ),
        ),
        SourceSpec(
            group="ultradata_compcode_w1",
            name="ud_compcode_w1_think_code",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Code",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced(
                "data/think/Code/Code_think_part-",
                279,
                3,
                [
                    # Block A: OpenCodeReasoning (incl. high-LeetCode 055..073)
                    5, 15, 25, 35, 48, 58, 64, 68, 72,
                    # Block B: OpenCodeReasoning-2 (avoiding repeated 190..212 tail)
                    78, 88, 98, 108, 118, 128, 134, 146, 158, 170, 182,
                    # Block C: rStar-Coder (100% Python, hesit p50=0.73)
                    215, 219, 223, 227, 231, 235, 239, 243, 245, 247,
                    # Block D: OpenCodeInstruct-Reasoning (100% Python, hesit p50=0.73)
                    251, 256, 261, 266, 271, 276,
                ],
            ),
        ),
        # Wave 2 (~21 GB): 36 additional disjoint think/Code shards for Stage 2 deep 14K scale
        SourceSpec(
            group="ultradata_compcode_w2",
            name="ud_compcode_w2_think_code",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Code",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced(
                "data/think/Code/Code_think_part-",
                279,
                3,
                [
                    8, 18, 28, 38, 52, 60, 66, 69, 73,
                    75, 83, 93, 103, 113, 123, 131, 143, 152, 164, 176,
                    216, 220, 224, 228, 232, 236, 240, 244, 246, 248,
                    253, 258, 263, 268, 273, 278,
                ],
            ),
        ),
        # Wave 3 (~26 GB): 50 additional disjoint think/Code shards (heavy fn + rStar + OCI)
        # Brings total UltraData think/Code coverage to 126 shards (~3.2B+ clean <=14K tokens)
        SourceSpec(
            group="ultradata_compcode_w3",
            name="ud_compcode_w3_think_code",
            repo=ud_repo,
            rev=ud_rev,
            subpath="data/think/Code",
            local_subdir="ultradata_sft_2605",
            selected_paths=_evenly_spaced(
                "data/think/Code/Code_think_part-",
                279,
                3,
                [
                    3, 12, 22, 32, 42, 50, 56, 61, 63, 65, 67, 71,
                    74, 81, 86, 95, 105, 115, 125, 137, 149, 155, 161, 167, 173, 179,
                    213, 214, 217, 218, 221, 222, 225, 226, 229, 230, 233, 234, 237, 238,
                    250, 252, 254, 255, 257, 260, 264, 267, 270, 274,
                ],
            ),
        ),
    ]


def get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _headers(token: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {"User-Agent": "instinct-v3-sft-fetcher/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if extra:
        h.update(extra)
    return h


def fetch_tree_files(endpoint: str, repo: str, rev: str, subpath: str, token: str | None) -> dict[str, dict]:
    base = endpoint.rstrip("/")
    url = f"{base}/api/datasets/{repo}/tree/{rev}"
    if subpath:
        url += f"/{urllib.parse.quote(subpath, safe='/')}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_headers(token))
            with urllib.request.urlopen(req, timeout=45) as resp:
                items = json.loads(resp.read().decode("utf-8"))
            out: dict[str, dict] = {}
            for it in items:
                if it.get("type") == "file":
                    lfs = it.get("lfs") or {}
                    out[it["path"]] = {
                        "path": it["path"],
                        "size": int(it.get("size") or 0),
                        "sha256": lfs.get("oid"),
                    }
            return out
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"Tree API failed for {repo}@{rev}/{subpath}: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    return {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_pause_requested(out_dir: Path) -> bool:
    for p in (*DEFAULT_PAUSE_PATHS, out_dir / ".pause_request"):
        if p.exists():
            return True
    return False


def download_file_verified(
    *,
    endpoint: str,
    repo: str,
    rev: str,
    repo_path: str,
    dest_path: Path,
    expected_size: int,
    expected_sha256: str | None,
    token: str | None,
    out_dir: Path,
    skip_hash_if_size_match: bool = False,
) -> dict:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        actual_size = dest_path.stat().st_size
        if expected_size <= 0 or actual_size == expected_size:
            if expected_sha256 and not skip_hash_if_size_match:
                actual_sha = sha256_file(dest_path)
                if actual_sha == expected_sha256:
                    return {
                        "status": "cached",
                        "dest": str(dest_path),
                        "size": actual_size,
                        "sha256": actual_sha,
                    }
                print(f"[warn] SHA-256 mismatch on existing {dest_path.name}; re-downloading.", flush=True)
                dest_path.unlink(missing_ok=True)
            else:
                return {
                    "status": "cached",
                    "dest": str(dest_path),
                    "size": actual_size,
                    "sha256": expected_sha256 or sha256_file(dest_path),
                }

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    url = f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(repo_path, safe='/')}"
    t0 = time.time()

    for attempt in range(8):
        if is_pause_requested(out_dir):
            raise InterruptedError("Pause requested via .pause_request")
        existing = part_path.stat().st_size if part_path.exists() else 0
        if expected_size > 0 and existing > expected_size:
            part_path.unlink(missing_ok=True)
            existing = 0

        extra_headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        req = urllib.request.Request(url, headers=_headers(token, extra_headers))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                if mode == "wb":
                    existing = 0
                with part_path.open(mode) as out_f:
                    while True:
                        if is_pause_requested(out_dir):
                            raise InterruptedError("Pause requested via .pause_request")
                        chunk = resp.read(2 << 20)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        existing += len(chunk)
            if expected_size > 0 and existing != expected_size:
                raise IOError(f"Short read on {repo_path}: got {existing}, expected {expected_size}")
            actual_sha = sha256_file(part_path)
            if expected_sha256 and actual_sha != expected_sha256:
                part_path.unlink(missing_ok=True)
                raise IOError(f"SHA-256 mismatch on {repo_path}: got {actual_sha}, expected {expected_sha256}")
            part_path.replace(dest_path)
            elapsed = max(0.01, time.time() - t0)
            mb_s = (existing / 1e6) / elapsed
            return {
                "status": "downloaded",
                "dest": str(dest_path),
                "size": existing,
                "sha256": actual_sha,
                "elapsed_sec": round(elapsed, 2),
                "mb_per_sec": round(mb_s, 2),
            }
        except InterruptedError:
            raise
        except (urllib.error.URLError, IOError, ssl.SSLError, TimeoutError) as exc:
            if attempt == 7:
                raise RuntimeError(f"Failed downloading {repo}/{repo_path} after 8 attempts: {exc}") from exc
            wait = min(30.0, 2.0 * (attempt + 1))
            print(f"[retry {attempt+1}/7] {repo_path}: {exc} (sleep {wait:.0f}s)", flush=True)
            time.sleep(wait)

    raise RuntimeError(f"Unreachable download failure for {repo_path}")


def build_holdouts_v3_sft(
    base_holdouts: Path,
    out_dir: Path,
    out_jsonl: Path,
) -> dict:
    """Merge holdouts_v3.jsonl + IFEval + MMLU all/test + CRUXEval into holdouts_v3_sft.jsonl."""
    import pyarrow.parquet as pq

    if not base_holdouts.exists():
        raise FileNotFoundError(f"Missing base holdouts: {base_holdouts}")

    ifeval_path = out_dir / "holdouts/ifeval/ifeval_input_data.jsonl"
    mmlu_path = out_dir / "holdouts/mmlu/all/test-00000-of-00001.parquet"
    cruxeval_path = out_dir / "holdouts/cruxeval/test.jsonl"
    for req_p in (ifeval_path, mmlu_path, cruxeval_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing holdout source {req_p}; run with --groups holdouts first.")

    rows: list[dict] = []
    suite_counts: dict[str, int] = {}

    def add_row(suite: str, rid: str, title: str, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        rows.append({"suite": suite, "id": str(rid), "title": str(title or "").strip(), "text": text})
        suite_counts[suite] = suite_counts.get(suite, 0) + 1

    # 1. Existing V3 base holdouts (LCB v6 + HE+ + MBPP+ + GSM8K = 2,916)
    with base_holdouts.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            add_row(obj["suite"], obj["id"], obj.get("title", ""), obj["text"])

    # 2. Google IFEval (541 prompts)
    with ifeval_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            add_row("ifeval", str(obj.get("key", idx)), "", obj.get("prompt", ""))

    # 3. MMLU all/test (14,042 questions)
    tbl = pq.read_table(mmlu_path)
    questions = tbl["question"].to_pylist()
    subjects = tbl["subject"].to_pylist()
    choices_col = tbl["choices"].to_pylist()
    for idx, (q, subj, chs) in enumerate(zip(questions, subjects, choices_col)):
        q_str = str(q or "").strip()
        # Append choices only when the question stem itself is short (< 10 alphanumeric tokens)
        # so short fill-in-the-blank MMLU questions still get exact/13-gram coverage without
        # triggering false positives on long stems whose choices are formatted differently.
        word_cnt = len([w for w in q_str.split() if any(c.isalnum() for c in w)])
        if word_cnt < 10 and isinstance(chs, list) and chs:
            text = q_str + "\n" + " ".join(str(c) for c in chs)
        else:
            text = q_str
        add_row("mmlu_test", f"{subj}_{idx}", "", text)

    # 4. CRUXEval (800 Python execution-prediction functions)
    with cruxeval_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            add_row("cruxeval", str(obj.get("id", idx)), "", obj.get("code", ""))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with out_jsonl.open("wb") as f:
        for r in rows:
            line_b = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            f.write(line_b)
            digest.update(line_b)

    report = {
        "output": str(out_jsonl.resolve()),
        "total_rows": len(rows),
        "by_suite": suite_counts,
        "sha256": digest.hexdigest(),
        "sources": {
            "base_holdouts": str(base_holdouts.resolve()),
            "ifeval": "google/IFEval@966cd89545d6b6acfd7638bc708b98261ca58e84",
            "mmlu_test": "cais/mmlu@c30699e8356da336a370243923dbaf21066bb9fe",
            "cruxeval": "cruxeval-org/cruxeval@b96af0450242eb4da433032b90998f25588a5d0f",
        },
    }
    rep_path = out_jsonl.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["holdouts", "tools", "cf_cots"],
        choices=[
            "holdouts",
            "tools",
            "cf_cots",
            "ultradata_sft",
            "rstar",
            "ultradata_compcode_w1",
            "ultradata_compcode_w2",
            "ultradata_compcode_w3",
            "all",
        ],
        help="Source groups to fetch",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-holdouts", type=Path, default=DEFAULT_BASE_HOLDOUTS)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-hash-cached", action="store_true", help="Trust existing files when byte size matches")
    parser.add_argument("--build-holdouts-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve tree metadata & print sizes without downloading")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    holdouts_out = out_dir / "holdouts_v3_sft.jsonl"

    if args.build_holdouts_only:
        rep = build_holdouts_v3_sft(args.base_holdouts, out_dir, holdouts_out)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return

    token = get_hf_token()
    wanted_groups = set(args.groups)
    if "all" in wanted_groups:
        wanted_groups = {"holdouts", "tools", "cf_cots", "ultradata_sft", "rstar"}

    specs = [s for s in build_source_specs() if s.group in wanted_groups]
    tasks: list[dict] = []
    tree_cache: dict[tuple[str, str, str], dict[str, dict]] = {}

    print(f"[fetch] resolving pinned HF trees for groups={sorted(wanted_groups)} endpoint={args.endpoint}", flush=True)
    for sp in specs:
        key = (sp.repo, sp.rev, sp.subpath)
        if key not in tree_cache:
            tree_cache[key] = fetch_tree_files(args.endpoint, sp.repo, sp.rev, sp.subpath, token)
        tree = tree_cache[key]
        if sp.selected_paths:
            chosen = list(sp.selected_paths)
        else:
            chosen = sorted(
                p for p in tree.keys()
                if p.endswith((".parquet", ".jsonl", ".json", ".jsonl.zst"))
            )
        for repo_path in chosen:
            if repo_path not in tree:
                raise FileNotFoundError(f"Pinned path {repo_path} missing in {sp.repo}@{sp.rev}")
            meta = tree[repo_path]
            dest = out_dir / sp.local_subdir / repo_path
            tasks.append({
                "group": sp.group,
                "name": sp.name,
                "repo": sp.repo,
                "rev": sp.rev,
                "repo_path": repo_path,
                "dest": dest,
                "size": meta["size"],
                "sha256": meta["sha256"],
            })

    total_bytes = sum(t["size"] for t in tasks)
    cached_bytes = sum(t["size"] for t in tasks if t["dest"].exists() and t["dest"].stat().st_size == t["size"])
    print(
        f"[fetch] files={len(tasks)} total={total_bytes/1e9:.3f} GB "
        f"already_sized={cached_bytes/1e9:.3f} GB remaining={(total_bytes-cached_bytes)/1e9:.3f} GB",
        flush=True,
    )
    if args.dry_run:
        for grp in sorted(wanted_groups):
            gt = [t for t in tasks if t["group"] == grp]
            print(f"  group={grp:14s} files={len(gt):3d} size={sum(x['size'] for x in gt)/1e9:.3f} GB")
        return

    manifest_path = out_dir / "fetch_manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest.setdefault("files", {})
    lock = threading.Lock()
    done_count = 0
    done_bytes = 0
    t_start = time.time()

    def _run_one(task: dict) -> tuple[dict, dict]:
        res = download_file_verified(
            endpoint=args.endpoint,
            repo=task["repo"],
            rev=task["rev"],
            repo_path=task["repo_path"],
            dest_path=task["dest"],
            expected_size=task["size"],
            expected_sha256=task["sha256"],
            token=token,
            out_dir=out_dir,
            skip_hash_if_size_match=args.skip_hash_cached,
        )
        return task, res

    paused = False
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                task, res = fut.result()
            except InterruptedError as exc:
                print(f"[pause] {exc}", flush=True)
                paused = True
                break
            with lock:
                done_count += 1
                done_bytes += task["size"]
                key = f"{task['repo']}@{task['rev']}:{task['repo_path']}"
                manifest["files"][key] = {
                    "group": task["group"],
                    "name": task["name"],
                    "repo": task["repo"],
                    "rev": task["rev"],
                    "repo_path": task["repo_path"],
                    "local_path": str(task["dest"].resolve()),
                    "size": res["size"],
                    "sha256": res["sha256"],
                    "status": res["status"],
                }
                elapsed = max(0.1, time.time() - t_start)
                print(
                    f"[{done_count:3d}/{len(tasks):3d}] {res['status']:10s} "
                    f"{task['size']/1e6:7.2f} MB  {task['repo']}/{task['repo_path']}  "
                    f"({done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB, {elapsed:.0f}s)",
                    flush=True,
                )
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if paused:
        sys.exit(42)

    if "holdouts" in wanted_groups:
        rep = build_holdouts_v3_sft(args.base_holdouts, out_dir, holdouts_out)
        print(f"[holdouts] built {holdouts_out} total_rows={rep['total_rows']} by_suite={rep['by_suite']}", flush=True)


if __name__ == "__main__":
    main()

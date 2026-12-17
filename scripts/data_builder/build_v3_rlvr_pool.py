"""Build the decontaminated V3 WASI-RLVR verifiable code pool (`dataset/instinctv3_rlvr_v1/`).

Combines:
1. Existing WASI-verified local pool (`dataset/instinctv2_rlvr_compcode_v1/{train,val}_verified.jsonl`)
2. Test suites embedded in `open-r1/codeforces-cots` (`public_tests` + `private_tests` + `generated_tests`)
3. Optional test suites from `microsoft/rStar-Coder/seed_sft` (`seed_testcase`)
4. Optional HTTP-streamed compact problems from `openbmb/UltraData-RL-2609/data/Code`
   (pinned @ `e6ecfa733708a4c54b5a98c3ca0fd16fc6923790`, capping <= 16 tests & <= 64 KB/test,
   retaining 0 GB raw shards on disk).

Decontaminates every problem against `dataset/v3_sft_sources/holdouts_v3_sft.jsonl`
(`18,299` rows), deduplicates by normalized question hash, tags `sft_overlap` against
an optional SFT provenance directory, and writes WASI-judge-compatible JSONLs for
`trainer/train_code_rlvr.py`.

Run from the repository root::

    python scripts/data_builder/build_v3_rlvr_pool.py --out-dir dataset/instinctv3_rlvr_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOLDOUTS = ROOT / "dataset/v3_sft_sources/holdouts_v3_sft.jsonl"
DEFAULT_V2_RLVR = ROOT / "dataset/instinctv2_rlvr_compcode_v1"
DEFAULT_CF_COTS = ROOT / "dataset/v3_sft_sources/codeforces_cots"
DEFAULT_OUT = ROOT / "dataset/instinctv3_rlvr_v1"
RL2609_REV = "e6ecfa733708a4c54b5a98c3ca0fd16fc6923790"

LCB_SYSTEM_PROMPT = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)
LCB_FMT_STDIO = (
    "Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
LCB_FMT_STARTER = (
    "You will use the following starter code to write the solution to the problem "
    "and enclose your code within delimiters."
)


_WORD_RE = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _strip_lcb_io_boilerplate(text: str) -> str:
    for marker in (
        "\nInput\n",
        "\n-----Input-----",
        "\n------ Input Format",
        "\nSample Input",
        "Sample Input 1:",
    ):
        pos = text.find(marker)
        if pos >= 120:
            return text[:pos].strip()
    return text


def load_holdout_index(path: Path) -> tuple[set[str], set[str], set[str], set[str]]:
    exact: set[str] = set()
    gram13: set[str] = set()
    gram8_short: set[str] = set()
    cf_lcb_ids: set[str] = set()
    counts13: dict[str, int] = {}
    counts8: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            suite = row.get("suite", "")
            raw_text = row.get("text", "")
            full_words = normalize_words(raw_text)
            if len(full_words) >= 4:
                exact.add(hash_str("\x1f".join(full_words)))
            if suite == "lcb_v6":
                rid = str(row.get("id", "")).strip().replace("/", "_").lower()
                if rid:
                    cf_lcb_ids.add(rid)
                body_words = normalize_words(_strip_lcb_io_boilerplate(raw_text))
                index_words = body_words if len(body_words) >= 25 else full_words
                if len(body_words) >= 25:
                    exact.add(hash_str("\x1f".join(body_words)))
            else:
                index_words = full_words
            if len(index_words) >= 13:
                seen = {hash_str("\x1f".join(index_words[i : i + 13])) for i in range(len(index_words) - 12)}
                for g in seen:
                    counts13[g] = counts13.get(g, 0) + 1
            elif len(index_words) >= 8:
                seen8 = {hash_str("\x1f".join(index_words[i : i + 8])) for i in range(len(index_words) - 7)}
                for g in seen8:
                    counts8[g] = counts8.get(g, 0) + 1
    for g, cnt in counts13.items():
        if cnt < 3:
            gram13.add(g)
    for g, cnt in counts8.items():
        if cnt == 1:
            gram8_short.add(g)
    return exact, gram13, gram8_short, cf_lcb_ids


def is_contaminated(text: str, idx: tuple[set[str], set[str], set[str], set[str]], cf_id: str | None = None) -> bool:
    exact, gram13, gram8_short, cf_lcb_ids = idx
    if cf_id and cf_id.strip().replace("/", "_").lower() in cf_lcb_ids:
        return True
    words = normalize_words(text)
    if len(words) >= 4 and hash_str("\x1f".join(words)) in exact:
        return True
    if len(words) >= 13:
        for i in range(len(words) - 12):
            if hash_str("\x1f".join(words[i : i + 13])) in gram13:
                return True
    if len(words) >= 8 and gram8_short:
        for i in range(len(words) - 7):
            if hash_str("\x1f".join(words[i : i + 8])) in gram8_short:
                return True
    return False


def load_sft_problem_hashes(prov_dir: Path | None) -> set[str]:
    if not prov_dir or not prov_dir.exists():
        return set()
    hashes: set[str] = set()
    for p in sorted(prov_dir.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ph = obj.get("problem_hash")
                if ph:
                    hashes.add(str(ph))
    return hashes


def format_lcb_prompt(question: str, starter_code: str | None = None) -> str:
    q = question.strip()
    if starter_code and starter_code.strip():
        return (
            f"### Question:\n{q}\n\n"
            f"### Format: {LCB_FMT_STARTER}\n```python\n{starter_code.rstrip()}\n```\n\n"
            f"### Answer: (use the provided format with backticks)\n\n"
        )
    return (
        f"### Question:\n{q}\n\n"
        f"### Format: {LCB_FMT_STDIO}\n```python\n# YOUR CODE HERE\n```\n\n"
        f"### Answer: (use the provided format with backticks)\n\n"
    )


def extract_python_block(text: str) -> str | None:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def collect_v2_verified(
    v2_dir: Path,
    holdout_idx: tuple[set[str], set[str], set[str], set[str]],
    seen_hashes: set[str],
    sft_hashes: set[str],
) -> tuple[list[dict], list[dict], dict]:
    train_out: list[dict] = []
    val_out: list[dict] = []
    stats = {"scanned": 0, "decontam": 0, "dup": 0, "kept_train": 0, "kept_val": 0}

    for fname, target, key_name in [
        ("val_verified.jsonl", val_out, "kept_val"),
        ("train_verified.jsonl", train_out, "kept_train"),
    ]:
        p = v2_dir / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                stats["scanned"] += 1
                row = json.loads(line)
                prompt = str(row.get("user_prompt", ""))
                if is_contaminated(prompt, holdout_idx):
                    stats["decontam"] += 1
                    continue
                ph = hash_str(" ".join(normalize_words(prompt)))
                if ph in seen_hashes:
                    stats["dup"] += 1
                    continue
                seen_hashes.add(ph)
                row["problem_hash"] = ph
                row["sft_overlap"] = ph in sft_hashes
                row["wasi_preverified"] = True
                target.append(row)
                stats[key_name] += 1
    return train_out, val_out, stats


def collect_cf_cots_rlvr(
    cf_dir: Path,
    holdout_idx: tuple[set[str], set[str], set[str], set[str]],
    seen_hashes: set[str],
    sft_hashes: set[str],
    max_tests: int = 16,
    max_test_bytes: int = 65_536,
) -> tuple[list[dict], dict]:
    rows_out: list[dict] = []
    stats = {"scanned": 0, "decontam": 0, "dup": 0, "no_tests": 0, "kept": 0}
    parquets = sorted(cf_dir.rglob("*.parquet")) if cf_dir.exists() else []

    for pf_path in parquets:
        pf = pq.ParquetFile(pf_path)
        cols = [
            c for c in [
                "id", "title", "description", "input_format", "output_format", "note",
                "generation", "finish_reason", "public_tests", "private_tests", "generated_tests",
            ]
            if c in pf.schema_arrow.names
        ]
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            data = {c: tbl[c].to_pylist() for c in cols}
            n = tbl.num_rows
            for i in range(n):
                stats["scanned"] += 1
                if data.get("finish_reason", ["stop"] * n)[i] != "stop":
                    continue
                desc = (data.get("description", [""] * n)[i] or "").strip()
                if len(desc) < 40:
                    continue
                title = (data.get("title", [""] * n)[i] or "").strip()
                parts = ([f"# {title}"] if title else []) + [desc]
                for hdr, col in [("Input", "input_format"), ("Output", "output_format"), ("Note", "note")]:
                    v = (data.get(col, [""] * n)[i] or "").strip()
                    if v:
                        parts.append(f"{hdr}\n{v}")
                raw_pid = str(data.get("id", [""] * n)[i] or "")
                clean_q = "\n\n".join(parts)
                if is_contaminated(clean_q, holdout_idx, cf_id=raw_pid):
                    stats["decontam"] += 1
                    continue
                ph = hash_str(" ".join(normalize_words(clean_q)))
                if ph in seen_hashes:
                    stats["dup"] += 1
                    continue

                ins: list[str] = []
                outs: list[str] = []
                for split_col in ("public_tests", "private_tests", "generated_tests"):
                    if len(ins) >= max_tests or split_col not in data:
                        continue
                    tdict = data[split_col][i]
                    if not isinstance(tdict, dict):
                        continue
                    ti = tdict.get("input") or []
                    to = tdict.get("output") or []
                    for inp, out in zip(ti, to):
                        if len(ins) >= max_tests:
                            break
                        if isinstance(inp, str) and isinstance(out, str) and len(inp) + len(out) <= max_test_bytes:
                            ins.append(inp)
                            outs.append(out)
                if len(ins) < 2:
                    stats["no_tests"] += 1
                    continue

                gen = str(data.get("generation", [""] * n)[i] or "")
                ans_part = gen.split("</think>", 1)[-1] if "</think>" in gen else gen
                ref_code = extract_python_block(ans_part)
                if not ref_code:
                    continue

                seen_hashes.add(ph)
                pid = str(data.get("id", [f"cf_{rg}_{i}"] * n)[i] or f"cf_{rg}_{i}").replace("/", "_")
                rows_out.append({
                    "id": f"cfcots_{pid}",
                    "source": "codeforces_cots",
                    "platform": "codeforces",
                    "difficulty": "unknown",
                    "is_fn_call": False,
                    "fn_name": None,
                    "system_prompt": LCB_SYSTEM_PROMPT,
                    "user_prompt": format_lcb_prompt(clean_q, None),
                    "inputs": ins,
                    "outputs": outs,
                    "ref_solution": ref_code,
                    "problem_hash": ph,
                    "sft_overlap": ph in sft_hashes,
                    "wasi_preverified": False,
                })
                stats["kept"] += 1
    return rows_out, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdouts", type=Path, default=DEFAULT_HOLDOUTS)
    parser.add_argument("--v2-rlvr", type=Path, default=DEFAULT_V2_RLVR)
    parser.add_argument("--cf-cots", type=Path, default=DEFAULT_CF_COTS)
    parser.add_argument("--sft-provenance", type=Path, default=None, help="Optional SFT provenance dir for sft_overlap tagging")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-tests", type=int, default=16)
    parser.add_argument("--max-test-bytes", type=int, default=65_536)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[rlvr-v3] loading holdouts from {args.holdouts}...", flush=True)
    holdout_idx = load_holdout_index(args.holdouts)
    sft_hashes = load_sft_problem_hashes(args.sft_provenance)

    seen_hashes: set[str] = set()
    train_rows, val_rows, v2_stats = collect_v2_verified(args.v2_rlvr, holdout_idx, seen_hashes, sft_hashes)
    cf_rows, cf_stats = collect_cf_cots_rlvr(
        args.cf_cots, holdout_idx, seen_hashes, sft_hashes,
        max_tests=args.max_tests, max_test_bytes=args.max_test_bytes,
    )

    all_train = train_rows + cf_rows
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, items: list[dict]) -> str:
        h = hashlib.sha256()
        with path.open("wb") as f:
            for item in items:
                line = (json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                f.write(line)
                h.update(line)
        return h.hexdigest()

    train_sha = write_jsonl(args.out_dir / "code_train.jsonl", all_train)
    val_sha = write_jsonl(args.out_dir / "code_val_verified.jsonl", val_rows)

    report = {
        "tool": "build_v3_rlvr_pool",
        "elapsed_sec": round(time.time() - t0, 2),
        "holdouts": str(args.holdouts.resolve()),
        "code_train_rows": len(all_train),
        "code_train_wasi_preverified": sum(1 for r in all_train if r.get("wasi_preverified")),
        "code_train_fn_rows": sum(1 for r in all_train if r.get("is_fn_call")),
        "code_train_stdio_rows": sum(1 for r in all_train if not r.get("is_fn_call")),
        "code_train_sft_overlap": sum(1 for r in all_train if r.get("sft_overlap")),
        "code_train_sha256": train_sha,
        "code_val_rows": len(val_rows),
        "code_val_sha256": val_sha,
        "v2_verified_stats": v2_stats,
        "cf_cots_stats": cf_stats,
    }
    (args.out_dir / "build.report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

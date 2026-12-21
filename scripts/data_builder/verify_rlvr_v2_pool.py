"""Parallel WASI execution verifier for `dataset/instinctv3_rlvr_v2/candidates.jsonl`.

Verifies every unverified candidate that carries a Python `ref_solution` against its exact
RLVR judge (`scripts/wasi_lcb_judge.py`), dropping any broken test suite, Python 2 solution,
special-judge mismatch, or TLE problem before RLVR training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.wasi_lcb_judge import judge_code_wasi


def verify_one(row: dict, timeout_s: int) -> tuple[dict, bool, str]:
    verdict = judge_code_wasi(row, row["ref_solution"], timeout_s=timeout_s, retries=2)
    return row, bool(verdict.get("passed")), str(verdict.get("status", "err"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "dataset/instinctv3_rlvr_v2/candidates.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "dataset/instinctv3_rlvr_v2/code_train.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=2)
    ap.add_argument("--keep-official-or1cf", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    kept: list[dict] = []
    to_verify: list[dict] = []
    passthrough_stats = Counter()

    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("wasi_preverified"):
                kept.append(row)
                passthrough_stats["already_wasi_preverified"] += 1
            elif row.get("ref_solution", "").strip():
                to_verify.append(row)
            elif args.keep_official_or1cf and row.get("source") == "open_r1_codeforces":
                kept.append(row)
                passthrough_stats["official_or1cf_no_checker"] += 1
            else:
                passthrough_stats["dropped_no_ref"] += 1

    print(
        f"[verify-rlvr-v2] passthrough={len(kept)} ({dict(passthrough_stats)}), "
        f"to_verify={len(to_verify)} across {args.workers} workers...",
        flush=True,
    )

    by_src_pass = Counter()
    by_src_fail = Counter()
    fail_status = Counter()
    done = 0
    max_in_flight = args.workers * 4

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = set()
        it = iter(to_verify)

        def submit_more():
            while len(pending) < max_in_flight:
                try:
                    r = next(it)
                except StopIteration:
                    break
                pending.add(pool.submit(verify_one, r, args.timeout))

        submit_more()
        while pending:
            for fut in as_completed(list(pending)):
                pending.remove(fut)
                row, ok, st = fut.result()
                done += 1
                src = row.get("source", "unknown")
                if ok:
                    row["wasi_preverified"] = True
                    kept.append(row)
                    by_src_pass[src] += 1
                else:
                    by_src_fail[src] += 1
                    fail_status[st] += 1
                if done % 1000 == 0 or done == len(to_verify):
                    dt = time.time() - t0
                    passed_tot = sum(by_src_pass.values())
                    print(
                        f"[verify-rlvr-v2] {done}/{len(to_verify)} "
                        f"pass={passed_tot} ({100.0*passed_tot/max(done,1):.1f}%) "
                        f"rate={done/max(dt,1e-3):.1f}/s elapsed={dt:.1f}s",
                        flush=True,
                    )
                submit_more()
                break

    # Deterministic ordering by id
    kept.sort(key=lambda r: str(r.get("id", "")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".jsonl.tmp")
    h = hashlib.sha256()
    by_src = Counter()
    by_plat = Counter()
    by_diff = Counter()
    fn_cnt = 0
    ver_cnt = 0
    with tmp.open("wb") as out_f:
        for r in kept:
            by_src[r["source"]] += 1
            by_plat[r["platform"]] += 1
            by_diff[r["difficulty"]] += 1
            if r.get("is_fn_call"):
                fn_cnt += 1
            if r.get("wasi_preverified"):
                ver_cnt += 1
            line = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            out_f.write(line)
            h.update(line)
    tmp.replace(args.output)

    report = {
        "tool": "verify_rlvr_v2_pool",
        "elapsed_sec": round(time.time() - t0, 2),
        "output": str(args.output),
        "output_sha256": h.hexdigest(),
        "total_rows": len(kept),
        "wasi_preverified_rows": ver_cnt,
        "fn_call_rows": fn_cnt,
        "stdio_rows": len(kept) - fn_cnt,
        "passthrough": dict(passthrough_stats),
        "verified_passed_by_source": dict(sorted(by_src_pass.items())),
        "verified_failed_by_source": dict(sorted(by_src_fail.items())),
        "failed_statuses": dict(fail_status.most_common()),
        "final_by_source": dict(sorted(by_src.items())),
        "final_by_platform": dict(sorted(by_plat.items())),
        "final_by_difficulty": dict(sorted(by_diff.items())),
    }
    rep_path = args.output.parent / "verify.report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Static Python checks and isolated execution of v7 training candidates.

The Rust indexer handles corpus I/O and screening. This stage works on extracted
code only and never executes candidate code in the host interpreter.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["INSTINCT_JUDGE_BACKEND"] = "wasi"


def static_check(code):
    if not code.strip():
        return "missing"
    try:
        tree = ast.parse(code)
        compile(tree, "<check>", "exec")
    except (SyntaxError, RecursionError, ValueError, OverflowError):
        return "syntax"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            if node.level:
                return "relative_import"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
            return "dynamic_import"
        else:
            continue
        if any(name.split(".")[0] not in sys.stdlib_module_names for name in names):
            return "dependency"
    return "ok"


def check_file(path):
    warnings.simplefilter("ignore", SyntaxWarning)
    c = Counter()
    candidates = []
    out = path.with_suffix(".checks")
    with path.open("rb") as src, out.with_suffix(".partial").open("w", encoding="utf8") as dst:
        for line in src:
            x = json.loads(line)
            status = static_check(x["code"])
            c[status] += 1
            dst.write(x["sha"] + " " + status + "\n")
            if status == "ok" and x["test"]:
                candidates.append(x)
    out.with_suffix(".partial").replace(out)
    return c, candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tests", type=Path, default=ROOT/"dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl")
    p.add_argument("--limit", type=int, required=True)
    args = p.parse_args()
    assert (args.index/"complete.json").is_file()
    paths = sorted(args.index.glob("*.code"))
    assert paths and len(paths) == len(list(args.index.glob("part-*.jsonl")))
    candidates, counts = [], Counter()
    start = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for c, batch in ex.map(check_file, paths):
            counts.update(c)
            candidates.extend(batch)
    print("Syntax and stdlib", counts, "WASI supply", len(candidates), Counter(x["lane"] for x in candidates), flush=True)
    from scripts.wasi_lcb_judge import judge_code_wasi
    ids = {r["test"] for r in candidates}
    with args.tests.open("rb") as src:
        problems = {r["id"]: r for r in map(json.loads, src) if r["id"] in ids}
    assert problems.keys() == ids
    test_hash = sha256(args.tests.read_bytes()).hexdigest()
    def run(x):
        problem = problems[x["test"]]
        assert problem["wasi_preverified"] and problem["id"] == x["test"]
        assert problem["is_fn_call"] == x["is_fn"]
        assert problem.get("test_code") or (
            problem["inputs"] and len(problem["inputs"]) == len(problem["outputs"])
        )
        verdict = judge_code_wasi(problem, x["code"], timeout_s=3)
        return dict(sha=x["sha"], problem=x["test"], code_sha=sha256(x["code"].encode()).hexdigest(),
                    tests_sha=test_hash, **verdict)

    # Prefer novel and longer traces with external difficulty evidence.
    candidates.sort(key=lambda x: (not x["is_fn"], x["seen"], x["tier"] < 2, -x["rc"], x["sha"]))
    chosen = candidates[:args.limit]
    cache = args.index/"verdicts.jsonl"
    done = {}
    if cache.exists():
        with cache.open("rb") as f:
            for row in map(json.loads, f):
                assert row["tests_sha"] == test_hash
                done[row["sha"]] = row["status"]
    pending = [x for x in chosen if x["sha"] not in done]
    with cache.open("a", encoding="utf8") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, v in enumerate(ex.map(run, pending), 1):
            done[v["sha"]] = v["status"]
            print(json.dumps(v), file=f, flush=True)
            if i % 100 == 0:
                print(i, Counter(done.values()), round(time.time()-start, 1), flush=True)
    print("Finished", Counter(done.values()), round(time.time()-start, 1), flush=True)


if __name__ == "__main__":
    main()


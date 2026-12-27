"""Recount task-aligned greedy outcomes. Never export eval text to the builder."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EVAL = Path("eval")
RUNS = {
    "v4": EVAL / "v3_cpt_v4_ultracode_final_step244155",
    "v5_m12": EVAL / "cpt_v5_milestones/v3_cpt_v5_rebalance_m12_step21000",
    **{f"m{m}": EVAL / f"cpt_v6_l3cot_v2_milestones/v3_cpt_v6_l3cot_v2_m{m}_step{s}"
       for m, s in [(10, 3000), (20, 6000), (30, 9000), (39, 15000)]},
}


def read(path, n):
    rows = list(map(json.loads, Path(path).read_text(encoding="utf8").splitlines()))
    indexed = {r["task_id"]: r for r in rows}
    assert len(indexed) == len(rows) == n
    return indexed


def compare(passes, ids):
    now = passes["m10"]
    return {
        "n": len(ids), "target": (len(ids) * (68 if len(ids) == 164 else 88) + 99) // 100,
        "union": len(set.union(*passes.values())),
        "missed_by_all": len(ids - set.union(*passes.values())),
        "m10_vs": {name: {"passed": len(prev), "m10_only": len(now - prev),
                          "other_only": len(prev - now), "both": len(now & prev)}
                   for name, prev in passes.items()},
    }


def replay_examples(samples, *, test_math=False):
    # Literal prompt check is diagnostic only. Official grading uses its own comparators.
    from scripts.eval_base_suite import strip_markdown_unit_tests
    from scripts.eval_mbpp_wasi import invoke, load_mbpp_plus_problems, load_official_evalplus_code
    sanitize, _, _ = load_official_evalplus_code()
    tasks = load_mbpp_plus_problems()
    guest = """
import sys, json
code, example, test_math = json.load(sys.stdin)
try:
    namespace = {}
    exec(code, namespace)
    # The test may use math.isclose even when the solution needs no imports.
    scope = namespace.copy()
    if test_math and "math." in example:
        import math
        scope["math"] = math
    exec(example, scope)
except BaseException as exc:
    print(type(exc).__name__)
else:
    print("passed")
"""

    def one(k):
        raw = samples[k]["raw_response"]
        task = tasks[k]
        assert raw.startswith(task["prompt"])
        code = sanitize(strip_markdown_unit_tests(raw), entrypoint=task["entry_point"])
        example, = [s for s in task["prompt"].splitlines() if s.startswith("assert ")]
        if not code:
            return "empty"
        res = invoke(guest, [code, example, test_math], 3.0, 4096)
        return "trap" if res.trapped else res.stdout.decode().strip().splitlines()[-1]

    with ThreadPoolExecutor(8) as pool:
        results = dict(zip(samples, pool.map(one, samples), strict=True))
    return results


def shown_assertion(samples, passes):
    results = replay_examples(samples)
    return {label: Counter(results[k] for k in keys)
            for label, keys in [("base_failed", samples.keys() - passes), ("base_passed", passes)]}


def main():
    he, base, plus = {}, {}, {}
    for name, p in RUNS.items():
        h = read(f"{p}_humaneval_base.jsonl_results.jsonl", 164)
        b = read(f"{p}_mbpp/mbpp_base_results.jsonl", 378)
        if name == "v4":
            h_ids, b_ids = set(h), set(b)
        assert h_ids == h.keys() and b_ids == b.keys()
        he[name] = {k for k in h if h[k]["passed"]}
        base[name] = {k for k in b if b[k]["base"] == "passed"}
        plus[name] = {k for k in b if b[k]["plus"] == "passed"}
        if name == "m10":
            errors = Counter(b[k]["grades"]["base"].get("error_type") for k in b_ids - base[name])
            he_errors = json.loads(Path(f"{p}_humaneval_base.jsonl_analysis.json").read_text(
                encoding="utf8"))["failure_types"]
            assert sum(he_errors.values()) == 164 - len(he[name])
            samples = read(f"{p}_mbpp/mbpp_base_samples.jsonl", 378)
    report = {"humaneval": compare(he, h_ids), "mbpp": compare(base, b_ids),
              "plus_passes": {k: len(s) for k, s in plus.items()},
              "m10_errors": {"humaneval": he_errors, "mbpp": errors},
              "literal_example": shown_assertion(samples, base["m10"])}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

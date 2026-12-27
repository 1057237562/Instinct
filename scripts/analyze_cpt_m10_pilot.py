"""Paired CPU analysis of completed m10 pilot summaries and saved generations."""
import ast
import json
import math
import re
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.analyze_cpt_m10 import RUNS, read, replay_examples

ROOT = Path("eval/cpt_m10_pilot")


def delta(before, after):
    lost, won = before - after, after - before
    n = len(lost) + len(won)
    # Exact two-sided McNemar test conditional on the discordant tasks.
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(len(won), len(lost)) + 1)) / 2**n)
    return dict(passes=len(after), gained=sorted(won), lost=sorted(lost), paired_p=round(p, 4))


def body_size(code, entry=None):
    """Count executable statements, excluding docstrings, comments and trailing tests."""
    try:
        tree = ast.parse(code if entry else "def stub():\n" + code)
    except SyntaxError:
        return None
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == (entry or "stub"):
            return sum(isinstance(n, ast.stmt) and n is not fn and not (
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str)) for n in ast.walk(fn))
    return None


def lengths(before, after, ids):
    pairs = [(before[k], after[k]) for k in ids if None not in (before[k], after[k])]
    if not pairs:
        return {}
    return dict(n=len(pairs), mean_statements=[round(statistics.mean(col), 2) for col in zip(*pairs)],
                shorter=sum(a > b for a, b in pairs), longer=sum(a < b for a, b in pairs))


def general_metrics(b):
    """Preserve the denominators, raw vs normalized accuracy, and context lengths."""
    out = {"wt2_2048": b["wikitext2_raw_test"]["ppl"]}
    for ctx, rec in b["wikitext2_long_ctx"].items():
        out["wt2_" + ctx.removeprefix("ctx_")] = rec["ppl"]
    for key in ("gsm8k_4shot_300", "arc_challenge_test", "boolq_val", "mmlu_0shot_all"):
        if key in b:
            out[key] = {k: v for k, v in b[key].items()
                        if k in ("n", "correct", "format_rate", "acc", "acc_norm", "by_category")}
    return out


def exercise_stats(line):
    row = json.loads(line)
    code = row["text"]
    fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    doc = ast.get_docstring(fn) or ""
    return (row["component_id"], body_size(code, fn.name),
            bool(re.search(r"Args:|Parameters:|Returns:|Raises:|Examples:", doc)),
            row["subset"], row["token_count"])


def profile_exercises():
    """Inspect only the two new Python formats using CPython AST, without execution."""
    counts = {}
    path = Path("dataset/v3_wsd_50b/cpt_m10/pilot_clean.jsonl")
    with path.open("rb") as src, ProcessPoolExecutor(8) as pool:
        selected = (line for line in src if b'"component_id":"example"' in line
                    or b'"component_id":"doctest"' in line)
        for lane, size, structured, subset, nt in pool.map(exercise_stats, selected, chunksize=256):
            c = counts.setdefault(lane, Counter())
            c.update(rows=1, statements=size, one_statement=int(size == 1),
                     structured=int(structured), tokens=nt)
            c["subset_" + subset] += 1
    assert sum(x["rows"] for x in counts.values()) == 33234
    (ROOT / "exercise_style.json").write_text(json.dumps(counts, indent=2), encoding="utf8")


def weight_drift():
    """Compare saved BF16 inference weights on CPU, counting tied embeddings once."""
    import datasets  # noqa: F401  Windows import order
    import torch

    torch.set_num_threads(8)
    parent = Path("out/cpt_v6_l3cot_v2_milestones")
    pilot = Path("out/cpt_m10_pilot")

    def weights(path):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        assert torch.equal(state.pop("lm_head.weight"), state["model.embed_tokens.weight"])
        return state

    base = weights(next(parent.glob("*_m10_*.pth")))
    others = {"m20": weights(next(parent.glob("*_m20_*.pth")))}
    for step in (1002, 2004, 3000):
        others[str(step)] = weights(pilot / f"pilot_step{step}_1536.pth")
    assert all(other.keys() == base.keys() for other in others.values())
    groups = {"embedding": Counter(), "trunk": Counter()}
    matrices = {label: Counter() for label in others}
    for key, value in base.items():
        a = value.float().flatten()
        c = groups["embedding" if "embed_tokens" in key else "trunk"]
        c["base"] += torch.dot(a, a).item()
        for label, other in others.items():
            diff = other[key].float().flatten() - a
            c[label] += torch.dot(diff, diff).item()
            if value.ndim == 2 and value.dtype == torch.bfloat16 and "embed_tokens" not in key:
                # Positive BF16 bit patterns are ordered by magnitude.
                step = other[key].abs().view(torch.int16) - value.abs().view(torch.int16)
                m = matrices[label]
                m["elements"] += value.numel()
                m["same_abs"] += torch.count_nonzero(step == 0).item()
                m["down_one"] += torch.count_nonzero(step == -1).item()
                m["up_one"] += torch.count_nonzero(step == 1).item()
                m["squared_base"] += torch.dot(a, a).item()
                m["projection"] += torch.dot(a, diff).item()
    drift = {group: {label: round(100 * math.sqrt(c[label] / c["base"]), 5)
                     for label in others} for group, c in groups.items()}
    drift["hidden_matrix_pct"] = {
        label: {**{k: round(100 * m[k] / m["elements"], 4)
                   for k in ("same_abs", "down_one", "up_one")},
                "parallel_component": round(100 * m["projection"] / m["squared_base"], 5)}
        for label, m in matrices.items()}
    (ROOT / "relative_l2_pct.json").write_text(json.dumps(drift, indent=2), encoding="utf8")
    print(drift)


def main():
    from scripts.eval_base_suite import strip_markdown_unit_tests
    from scripts.eval_mbpp_wasi import load_mbpp_plus_problems, load_official_evalplus_code
    sanitize, _, _ = load_official_evalplus_code()
    tasks = load_mbpp_plus_problems()
    runs = {"m10": RUNS["m10"], "m20": RUNS["m20"]}
    for step in (1002, 2004, 3000):
        path = ROOT / f"pilot_step{step}"
        runs[str(step)] = path
    standard = ROOT / "standard/pilot_step3000"
    if Path(f"{standard}_benchmark_summary.json").exists():
        runs["3000_standard"] = standard
    report = {}
    by_run = {}
    for name, path in runs.items():
        summary = json.loads(Path(f"{path}_benchmark_summary.json").read_text(encoding="utf8"))
        b = summary["benchmarks"]
        if "ctx_16384" not in b.get("wikitext2_long_ctx", {}):
            print(f"Skipping unfinished suite {name}")
            continue
        mb = b["mbpp_plus_base_greedy"]
        he = read(f"{path}_humaneval_base.jsonl_results.jsonl", 164)
        grades = read(f"{path}_mbpp/mbpp_base_results.jsonl", 378)
        samples = read(f"{path}_mbpp/mbpp_base_samples.jsonl", 378)
        assert grades.keys() == samples.keys() == tasks.keys()
        assert mb["max_new_tokens"] == 384 and not mb["few_shot"]
        assert not summary["weight_health"]["nan"] and not summary["weight_health"]["inf"]
        passed = {"he": {k for k, r in he.items() if r["passed"]}}
        for suite in ("base", "plus"):
            passed[suite] = {k for k, r in grades.items() if r[suite] == "passed"}
            assert len(passed[suite]) == mb[f"mbpp_{suite}_passed"]
        assert passed["plus"] <= passed["base"]
        assert len(passed["he"]) == round(b["humaneval_base_greedy"]["metrics"]["pass@1"] * 164)
        replay = replay_examples(samples, test_math=True)
        passed["shown"] = {k for k, outcome in replay.items() if outcome == "passed"}
        sizes = {"he": {k: body_size(r["completion"]) for k, r in he.items()}, "base": {}}
        for k, r in samples.items():
            entry = tasks[k]["entry_point"]
            code = sanitize(strip_markdown_unit_tests(r["raw_response"]), entrypoint=entry)
            sizes["base"][k] = body_size(code, entry)
        if name == "m10":
            initial, old_sizes, initial_grades = passed, sizes, grades
        if name == "3000":
            scheduled_hash = summary["checkpoint_pth_sha256"]
            scheduled_he, scheduled_mbpp = he, samples
        by_run[name] = passed
        result = {k: delta(initial[k], ids) for k, ids in passed.items()}
        if name == "3000_standard":
            assert summary["checkpoint_pth_sha256"] == scheduled_hash
            result["identical_raw_to_scheduled"] = {
                key: sum(r["raw_response"] == prev[t]["raw_response"] for t, r in now.items())
                for key, now, prev in (("he", he, scheduled_he), ("mbpp", samples, scheduled_mbpp))}
        if name.startswith("3000"):
            for ref in ("m20", "2004", "3000"):
                if ref in by_run and ref != name:
                    result[f"vs_{ref}"] = {k: delta(by_run[ref][k], ids)
                                          for k, ids in passed.items()}
        for suite in sizes:
            assert old_sizes[suite].keys() == sizes[suite].keys()
            result[suite]["body"] = {
                group: lengths(old_sizes[suite], sizes[suite], ids)
                for group, ids in [("all", sizes[suite]), ("lost", result[suite]["lost"]),
                                   ("gained", result[suite]["gained"])]}
        both = initial["base"] & passed["base"]
        result.update(
            general=general_metrics(b),
            plus_outcomes_among_common_base=[
                Counter(g[t]["grades"]["plus"].get("error_type", g[t]["plus"]) for t in both)
                for g in (initial_grades, grades)],
            shown_among_base_failures=len(passed["shown"] - passed["base"]),
            failed_shown_among_base_passes=sorted(passed["base"] - passed["shown"]),
            failed_shown_among_base_losses=len(set(result["base"]["lost"]) - passed["shown"]),
            plus_among_common_base=[len(both & ids["plus"]) for ids in (initial, passed)],
            common_base=len(both),
            mbpp_errors=Counter(r["grades"]["base"].get("error_type") for r in grades.values()
                                if r["base"] != "passed"),
            he_errors=json.loads(Path(f"{path}_humaneval_base.jsonl_analysis.json").read_text(
                encoding="utf8"))["failure_types"],
            mbpp_style=mb["diagnostics"], capped_mbpp=sum(s["generated_tokens"] == 384 for s in samples.values()),
            capped_he=sum(s["reached_token_limit"] for s in he.values()),
            checkpoint_pth_sha256=summary["checkpoint_pth_sha256"])
        report[name] = result
        print(name, {k: len(v) for k, v in passed.items()}, flush=True)
    (ROOT / "paired.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--profile-exercises", action="store_true")
    options.add_argument("--weight-drift", action="store_true")
    args = parser.parse_args()
    if args.profile_exercises:
        profile_exercises()
    elif args.weight_drift:
        weight_drift()
    else:
        main()

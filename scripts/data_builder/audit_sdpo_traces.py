#!/usr/bin/env python3
"""Strict anti-copy and reasoning-depth auditor for hint-guided SDPO traces.

Compares every SDPO trace against its problem's `ref_solution` and filters out:
- exact or high-similarity code copies (`code_sim >= 0.85` or `ident_ov >= 0.85` with thin reasoning)
- shallow/boilerplate thinking (`think_chars < 1200`, `think/code < 1.5`, `< 4` derivation markers)
- verbatim reference code lines pasted inside `<think>`
- any soft hint/reference leakage words (`reference`, `hint`, `provided`, `snippet`, etc.)

Outputs only strictly verified genuine-reasoning traces to `sdpo_audited_clean.jsonl`
plus a complete machine-readable audit report `sdpo_audit.report.json`.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SOFT_LEAK_RE = re.compile(
    r"\b(?:reference|hint|provided|given\s+(?:code|solution|implementation)|"
    r"above\s+(?:code|solution|implementation)|snippet|study_reference)\b",
    re.I,
)
DERIVATION_RE = re.compile(
    r"\b(?:because|since|therefore|thus|implies|prove|invariant|complexity|O\(|edge case|base case|"
    r"transition|subproblem|greedy|induction|contradiction|suppose|if and only if|notice that|"
    r"observe that|key observation|let's trace|for example|consider|constraint|dp\[|time complexity|"
    r"space complexity|binary search|monotonic|prefix|suffix|graph|cycle|recurrence)\b",
    re.I,
)
BOILERPLATE_RE = re.compile(
    r"(?:we'll provide a solution in python|we'll include the algorithm explanation and code|"
    r"we'll write the algorithm step by step|we'll write the code accordingly)",
    re.I,
)


def norm_code(code: str) -> str:
    lines = []
    for ln in code.splitlines():
        s = ln.split("#", 1)[0].strip()
        if s:
            lines.append(re.sub(r"\s+", " ", s))
    return "\n".join(lines)


def extract_fenced(content: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, flags=re.S | re.I)
    return m[-1].strip() if m else content.strip()


def extract_py_idents(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except Exception:
        return set()
    skip = {
        "self", "n", "m", "i", "j", "k", "x", "y", "a", "b", "c", "s", "t", "ans", "res",
        "dp", "q", "dq", "arr", "nums", "len", "range", "int", "str", "list", "dict", "set",
        "min", "max", "sum", "abs", "print", "input", "sys", "stdin", "stdout", "main", "solve",
        "Solution", "List", "Optional", "Tuple", "Dict", "Set", "True", "False", "None",
        "enumerate", "zip", "sorted", "reversed", "map", "filter", "defaultdict", "deque",
        "Counter", "heapq", "bisect", "math", "collections", "itertools", "functools",
    }
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and len(node.id) >= 3 and node.id not in skip:
            ids.add(node.id)
        elif isinstance(node, ast.FunctionDef) and len(node.name) >= 3 and node.name not in skip:
            ids.add(node.name)
    return ids


def anon_ast_tokens(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except Exception:
        return []
    toks: list[str] = []
    for node in ast.walk(tree):
        t = type(node).__name__
        if isinstance(node, ast.Constant):
            toks.append(f"C:{type(node.value).__name__}")
        elif not isinstance(node, (ast.Load, ast.Store, ast.Del, ast.arg)):
            toks.append(t)
    return toks


def audit_one(thought: str, code: str, ref: str) -> tuple[bool, list[str], dict]:
    reasons: list[str] = []
    nc = norm_code(code)
    nr = norm_code(ref)
    exact_copy = bool(nc and nr and nc == nr)
    sim = difflib.SequenceMatcher(None, nc, nr).ratio() if (nc and nr) else 0.0
    ta = anon_ast_tokens(code)
    tr = anon_ast_tokens(ref)
    ast_sim = difflib.SequenceMatcher(None, ta, tr).ratio() if (ta and tr) else 0.0

    id_c = extract_py_idents(code)
    id_r = extract_py_idents(ref)
    ident_ov = len(id_c & id_r) / max(1, len(id_r)) if id_r else 0.0

    ref_lines = [
        ln.strip() for ln in ref.splitlines()
        if len(ln.strip()) >= 20 and not ln.strip().startswith(("import ", "from ", "class Solution", "def "))
    ]
    th_verbatim = sum(1 for rl in ref_lines if rl in thought)

    th_chars = len(thought)
    code_chars = max(1, len(code))
    th_to_code = th_chars / code_chars
    deriv_hits = len(DERIVATION_RE.findall(thought))
    boiler_hits = len(BOILERPLATE_RE.findall(thought))

    if exact_copy:
        reasons.append("exact_code_copy")
    if sim >= 0.85:
        reasons.append("high_code_sim_ge_085")
    if ast_sim >= 0.80:
        reasons.append("high_anon_ast_sim_ge_080")
    if len(id_r) >= 4 and ident_ov >= 0.85 and sim >= 0.70:
        reasons.append("high_ident_and_sim_copy")
    if th_chars < 1200:
        reasons.append("think_too_short_lt_1200")
    if th_to_code < 1.5:
        reasons.append("low_think_to_code_ratio")
    if deriv_hits < 4:
        reasons.append("low_derivation_markers")
    if th_verbatim > 0:
        reasons.append("verbatim_ref_line_in_think")
    if SOFT_LEAK_RE.search(thought):
        reasons.append("soft_hint_leak")
    if boiler_hits >= 2 and deriv_hits < 8:
        reasons.append("boilerplate_narration")

    metrics = {
        "code_sim": round(sim, 4),
        "anon_ast_sim": round(ast_sim, 4),
        "exact_copy": exact_copy,
        "ident_ov": round(ident_ov, 4),
        "think_chars": th_chars,
        "code_chars": len(code),
        "think_to_code": round(th_to_code, 2),
        "deriv_hits": deriv_hits,
        "verbatim_ref_lines": th_verbatim,
    }
    return len(reasons) == 0, reasons, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlvr", default=str(ROOT / "dataset/instinctv3_rlvr_v2/code_train.jsonl"))
    ap.add_argument("--input", default=str(ROOT / "dataset/instinctv3_sdpo_v1/sdpo_verified_traces.jsonl"))
    ap.add_argument("--output", default=str(ROOT / "dataset/instinctv3_sdpo_v1/sdpo_audited_clean.jsonl"))
    ap.add_argument("--report", default=str(ROOT / "dataset/instinctv3_sdpo_v1/sdpo_audit.report.json"))
    args = ap.parse_args()

    refs: dict[str, str] = {}
    with Path(args.rlvr).open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            refs[str(r["id"])] = (r.get("ref_solution") or "").strip()

    drop_reasons = Counter()
    kept_rows = []
    by_diff_in = Counter()
    by_diff_kept = Counter()
    total = 0

    with Path(args.input).open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            total += 1
            r = json.loads(ln)
            pid = str(r["id"])
            diff = str(r.get("difficulty", "unknown"))
            by_diff_in[diff] += 1
            asst = next(m for m in r["conversations"] if m["role"] == "assistant")
            th = (asst.get("reasoning_content") or "").strip()
            code = extract_fenced(asst.get("content") or "")
            ref = refs.get(pid, "")
            ok, reasons, qm = audit_one(th, code, ref)
            if ok:
                r["audit"] = qm
                kept_rows.append(r)
                by_diff_kept[diff] += 1
            else:
                for rsn in reasons:
                    drop_reasons[rsn] += 1

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    uniq_kept = len({str(r["id"]) for r in kept_rows})
    sims = sorted(r["audit"]["code_sim"] for r in kept_rows)
    ths = sorted(r["audit"]["think_chars"] for r in kept_rows)
    report = {
        "input": str(args.input),
        "output": str(out_p),
        "total_in": total,
        "kept": len(kept_rows),
        "kept_pct": round(100.0 * len(kept_rows) / max(1, total), 2),
        "unique_problems_kept": uniq_kept,
        "by_difficulty_in": dict(by_diff_in),
        "by_difficulty_kept": dict(by_diff_kept),
        "drop_reason_counts": dict(drop_reasons.most_common()),
        "kept_quantiles": {
            "code_sim_p50": sims[len(sims) // 2] if sims else None,
            "code_sim_p90": sims[int(len(sims) * 0.9)] if sims else None,
            "code_sim_max": sims[-1] if sims else None,
            "think_chars_min": ths[0] if ths else None,
            "think_chars_p50": ths[len(ths) // 2] if ths else None,
            "think_chars_p90": ths[int(len(ths) * 0.9)] if ths else None,
        },
    }
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

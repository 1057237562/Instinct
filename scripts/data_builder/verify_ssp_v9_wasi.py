"""Isolated WASI full-suite verifier, prompt-example screener, and canonical report writer for SSP Stage 2 v9.

Addresses v8 audit Findings #2, #6, and #7:
1. Pass 1 (Full-suite WASI verification): Executes 100% of candidate rows whose
   provenance has a matched `rlvr_test_id` against `code_train_preverified.jsonl`
   inside isolated WASI (`INSTINCT_JUDGE_BACKEND=wasi`, never on the host
   interpreter). Drops every failing/timing-out row and emits `verdicts.jsonl`
   directly compatible with `sft_ssp_v9 --wasi-verdicts`.
2. Pass 2 (Optional prompt-example consistency screen, `--screen-examples`):
   Extracts clean stdin/stdout examples from unmatched `stdio` coding prompts,
   skipping interactive / multi-answer / float-tolerance prompts to prevent
   false positives, and runs isolated WASI execution. Every failure is logged to
   `quarantined_example_failures.jsonl` for human audit; passing
   `--prune-example-fails` drops unverified failing rows while NEVER dropping
   Pass 1 full-suite verified rows.
3. Canonical post-prune output: Writes matched `train_jsonl/part-*.jsonl` and
   `provenance/part-*.jsonl` into a new `--out-dir` (never mutating `--in-dir`),
   verifies 1-to-1 SHA-256 parity, and computes one authoritative post-prune
   `build.report.json` (`report_phase = "post_wasi_prune"`).
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable
import warnings

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Always force isolated WASI backend — never execute untrusted candidate code on the host.
os.environ["INSTINCT_JUDGE_BACKEND"] = "wasi"

RATED_MH_TIERS = frozenset({"medium", "hard", "very_hard"})

# Match fenced code blocks (python/py/plain) in the final assistant response.
_FENCE_RE = re.compile(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Prompts where exact string equality on prompt examples would produce false failures.
_AMBIGUOUS_EXAMPLE_RE = re.compile(
    r"(?i)"
    r"\binteractive\s+(?:task|problem|challenge|question)\b"
    r"|\b(?:problem|task)\s+is\s+interactive\b"
    r"|\binteractor\b"
    r"|\bflush\s+(?:the\s+|your\s+)?output\b"
    r"|\bmultiple\s+(?:valid\s+)?(?:answers|solutions|outputs)\b"
    r"|\b(?:print|output|find)\s+any\s+(?:valid|one|such)\b"
    r"|\bany\s+(?:valid\s+)?(?:order|permutation|answer|solution)\s+(?:is\s+)?(?:accepted|allowed|fine|ok|will\s+be\s+accepted)\b"
    r"|\border\s+(?:does\s+not|doesn't)\s+matter\b"
    r"|\bspecial\s+judge\b"
    r"|\babsolute\s+or\s+relative\s+error\b"
    r"|\brelative\s+error\s+(?:does\s+not|doesn't)\s+exceed\b"
    r"|\bwithin\s+10\^?\{?-?\d+\}?\b"
    r"|\b10\^?\{?-\d+\}?\s+of\s+the\s+(?:judge|correct|exact)\b"
)

# Headings for Sample Input / Input and Sample Output / Output blocks.
_FENCED_IO_RE = re.compile(
    r"(?is)"
    r"(?:^|\n)[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?"
    r"(?:sample\s+)?input(?:\s*\d+)?[ \t]*:?(?:\*{1,2})?[ \t]*\r?\n+"
    r"```[^\n]*\r?\n(.*?)```"
    r"[ \t]*\r?\n+"
    r"[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?"
    r"(?:sample\s+)?output(?:\s*\d+)?[ \t]*:?(?:\*{1,2})?[ \t]*\r?\n+"
    r"```[^\n]*\r?\n(.*?)```"
)

_PLAIN_IO_RE = re.compile(
    r"(?is)"
    r"(?:^|\n)[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?"
    r"(?:sample\s+)?input(?:\s*\d+)?[ \t]*:?(?:\*{1,2})?[ \t]*\r?\n"
    r"(.*?)"
    r"(?:\r?\n)[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?"
    r"(?:sample\s+)?output(?:\s*\d+)?[ \t]*:?(?:\*{1,2})?[ \t]*\r?\n"
    r"(.*?)"
    r"(?=(?:\r?\n[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?(?:"
    r"(?:sample\s+)?input(?:\s*\d+)?|example(?:\s*\d+)?|explanation|note|notes|constraints?|hint|scoring|subtasks?|---+"
    r")\b)|\Z)"
)

_PROSE_STOP_RE = re.compile(r"(?i)\b(?:explanation|constraints?|the first line contains|it is guaranteed|in the first test case)\b")


def static_code_check(code: str) -> str:
    """AST syntax + stdlib-only check without executing any candidate code."""
    warnings.simplefilter("ignore", SyntaxWarning)
    if not code or not code.strip():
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
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
        ):
            return "dynamic_import"
        else:
            continue
        if any(name.split(".")[0] not in sys.stdlib_module_names for name in names):
            return "dependency"
    return "ok"


def extract_user_and_assistant(row: dict[str, Any]) -> tuple[str, str]:
    """Extract the last user prompt and last assistant message from a chat JSONL row."""
    convs = row.get("conversations") or row.get("messages") or []
    user_text = ""
    asst_text = ""
    for msg in convs:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue
        if role == "user":
            user_text = content
        elif role == "assistant":
            asst_text = content
    return user_text, asst_text


def extract_final_code(assistant_text: str) -> str:
    """Extract the final Python code block from an assistant response (strictly after </think> if present)."""
    if not assistant_text:
        return ""
    if "</think>" in assistant_text:
        _, _, body = assistant_text.partition("</think>")
    else:
        body = assistant_text
    matches = _FENCE_RE.findall(body)
    if matches:
        return matches[-1].strip()
    return ""


def _clean_io_block(text: str) -> str:
    text = text.replace("\r\n", "\n").strip("\n")
    # Remove accidental markdown fence lines if matched by plain regex.
    lines = [ln for ln in text.split("\n") if not ln.strip().startswith("```")]
    # Drop trailing blank lines.
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


def _looks_like_clean_io(inp: str, out: str) -> bool:
    if not inp.strip() or not out.strip():
        return False
    if len(inp) > 4000 or len(out) > 4000:
        return False
    if _PROSE_STOP_RE.search(inp) or _PROSE_STOP_RE.search(out):
        return False
    # Reject blocks that clearly contain long prose sentences instead of test I/O.
    for block in (inp, out):
        for ln in block.split("\n"):
            if len(ln.split()) > 25 and re.search(r"[.!?]\s+[A-Z]", ln):
                return False
    return True


def extract_prompt_stdio_examples(prompt: str, max_pairs: int = 4) -> tuple[list[tuple[str, str]], str]:
    """Extract clean `(stdin, stdout)` example pairs from a competitive-coding prompt.

    Returns `(pairs, reason)` where `reason` is `"ok"`, `"ambiguous_prompt"`, or `"no_examples"`.
    """
    if not prompt or not prompt.strip():
        return [], "no_examples"
    if _AMBIGUOUS_EXAMPLE_RE.search(prompt):
        return [], "ambiguous_prompt"

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for m in _FENCED_IO_RE.finditer(prompt):
        inp = _clean_io_block(m.group(1))
        out = _clean_io_block(m.group(2))
        if _looks_like_clean_io(inp, out) and (inp, out) not in seen:
            seen.add((inp, out))
            pairs.append((inp + "\n", out + "\n"))
            if len(pairs) >= max_pairs:
                return pairs, "ok"

    if not pairs:
        for m in _PLAIN_IO_RE.finditer(prompt):
            inp = _clean_io_block(m.group(1))
            out = _clean_io_block(m.group(2))
            if _looks_like_clean_io(inp, out) and (inp, out) not in seen:
                seen.add((inp, out))
                pairs.append((inp + "\n", out + "\n"))
                if len(pairs) >= max_pairs:
                    return pairs, "ok"

    if not pairs:
        return [], "no_examples"
    return pairs, "ok"


def load_verdict_cache(paths: list[Path], tests_sha: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Load cached WASI verdicts keyed by `(sha, code_sha)` matching `tests_sha`."""
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        with p.open("rb") as f:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if row.get("tests_sha") != tests_sha:
                    continue
                sha = row.get("sha")
                if not isinstance(sha, str) or len(sha) != 64:
                    continue
                code_sha = row.get("code_sha") if isinstance(row.get("code_sha"), str) else ""
                cache[(sha, code_sha)] = row
    return cache


def is_full_suite_pass(verdict: dict[str, Any]) -> bool:
    """Exact same acceptance predicate as `sft_ssp_v9.rs::load_wasi_verdicts`."""
    tests = int(verdict.get("tests") or 0)
    passed_cnt = int(verdict.get("tests_passed") or 0)
    return (
        verdict.get("passed") is True
        and verdict.get("status") == "passed"
        and tests > 0
        and passed_cnt == tests
    )


def _default_judge_fn(problem: dict[str, Any], code: str, timeout_s: int = 3) -> dict[str, Any]:
    os.environ["INSTINCT_JUDGE_BACKEND"] = "wasi"
    from scripts.wasi_lcb_judge import judge_code_wasi

    return judge_code_wasi(problem, code, timeout_s=timeout_s)


def _build_canonical_report(
    kept_provs: list[dict[str, Any]],
    pre_report: dict[str, Any],
    verification_summary: dict[str, Any],
    elapsed_sec: float,
) -> dict[str, Any]:
    tot_rows = len(kept_provs)
    tot_toks = sum(int(p.get("tokens", 0)) for p in kept_provs)
    denom = max(tot_toks, 1)

    uniq_probs = {p.get("problem_hash") for p in kept_provs if p.get("problem_hash")}
    uniq_cc_think = {
        p.get("problem_hash")
        for p in kept_provs
        if p.get("thinking") and p.get("lane") != "general_anchor" and p.get("problem_hash")
    }

    think_rows = sum(1 for p in kept_provs if p.get("thinking"))
    think_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("thinking"))
    new_prob_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("novelty_tier") == "new_problem")
    new_sol_same_toks = sum(
        int(p.get("tokens", 0)) for p in kept_provs if p.get("novelty_tier") == "new_solution_same_problem"
    )
    exact_replay_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("novelty_tier") == "exact_s1_replay")

    mh_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("diff_tier") in RATED_MH_TIERS)
    new_prob_mh_toks = sum(
        int(p.get("tokens", 0))
        for p in kept_provs
        if p.get("novelty_tier") == "new_problem" and p.get("diff_tier") in RATED_MH_TIERS
    )
    wasi_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("wasi_verified") is True)
    ex_pass_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("example_screen") == "passed")
    fn_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("is_fn") is True)
    rlvr_matched_toks = sum(int(p.get("tokens", 0)) for p in kept_provs if p.get("rlvr_test_id"))
    rstar_synth_toks = sum(
        int(p.get("tokens", 0))
        for p in kept_provs
        if str(p.get("source", "")).startswith("rstar:synth:")
    )

    max_r_per_1k = float(pre_report.get("max_restarts_per_1k", 2.5))
    min_u5_tail = float(pre_report.get("min_u5_tail", 0.80))
    over_restart_rate_rows = sum(
        1
        for p in kept_provs
        if p.get("thinking")
        and int(p.get("reasoning_tokens", 0)) >= 2000
        and float(p.get("restarts_per_1k", 0.0)) > max_r_per_1k
    )
    low_u5_tail_rows = sum(
        1
        for p in kept_provs
        if p.get("thinking")
        and int(p.get("reasoning_tokens", 0)) >= 2000
        and float(p.get("u5_tail", 1.0)) < min_u5_tail
    )

    q_toks = Counter()
    by_src_toks: dict[str, int] = defaultdict(int)
    by_lane: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in kept_provs:
        t = int(p.get("tokens", 0))
        q_toks[int(p.get("quality_tier", 3))] += t
        by_src_toks[str(p.get("source", "unknown"))] += t
        by_lane[str(p.get("lane", "unknown"))].append(p)

    lane_summary = {}
    for lane, rows in sorted(by_lane.items()):
        lt = sum(int(p.get("tokens", 0)) for p in rows)
        ld = max(lt, 1)
        l_mh = sum(int(p.get("tokens", 0)) for p in rows if p.get("diff_tier") in RATED_MH_TIERS)
        l_new_mh = sum(
            int(p.get("tokens", 0))
            for p in rows
            if p.get("novelty_tier") == "new_problem" and p.get("diff_tier") in RATED_MH_TIERS
        )
        l_fn = sum(int(p.get("tokens", 0)) for p in rows if p.get("is_fn") is True)
        l_wasi = sum(int(p.get("tokens", 0)) for p in rows if p.get("wasi_verified") is True)
        l_r1k = [float(p.get("restarts_per_1k", 0.0)) for p in rows if p.get("thinking")]
        lane_summary[lane] = {
            "rows": len(rows),
            "tokens": lt,
            "tokens_m": round(lt / 1e6, 3),
            "rated_mh_token_share": round(l_mh / ld, 4),
            "truly_new_problem_rated_mh_token_share": round(l_new_mh / ld, 4),
            "fn_token_share": round(l_fn / ld, 4),
            "wasi_suite_verified_token_share": round(l_wasi / ld, 4),
            "mean_restarts_per_1k": round(sum(l_r1k) / len(l_r1k), 3) if l_r1k else 0.0,
        }

    return {
        "builder": "sft_ssp_v9+verify_ssp_v9_wasi",
        "stage": pre_report.get("stage", "32k"),
        "report_phase": "post_wasi_prune",
        "elapsed_sec": round(elapsed_sec, 2),
        "pre_prune_rows": int(pre_report.get("selected_rows", 0)),
        "pre_prune_tokens": int(pre_report.get("selected_tokens", 0)),
        "selected_rows": tot_rows,
        "unique_problems": len(uniq_probs),
        "unique_compcode_thinking_problems": len(uniq_cc_think),
        "selected_tokens": tot_toks,
        "selected_tokens_m": round(tot_toks / 1e6, 3),
        "think_rows": think_rows,
        "think_tokens": think_toks,
        "think_token_share": round(think_toks / denom, 4),
        "truly_new_problem_tokens": new_prob_toks,
        "truly_new_problem_token_share": round(new_prob_toks / denom, 4),
        "new_solution_same_problem_tokens": new_sol_same_toks,
        "new_solution_same_problem_token_share": round(new_sol_same_toks / denom, 4),
        "exact_s1_replay_tokens": exact_replay_toks,
        "exact_s1_replay_share": round(exact_replay_toks / denom, 4),
        "rated_mh_tokens": mh_toks,
        "rated_mh_token_share": round(mh_toks / denom, 4),
        "truly_new_problem_rated_mh_tokens": new_prob_mh_toks,
        "truly_new_problem_rated_mh_token_share": round(new_prob_mh_toks / denom, 4),
        "wasi_suite_verified_tokens": wasi_toks,
        "wasi_suite_verified_token_share": round(wasi_toks / denom, 4),
        "example_screen_passed_tokens": ex_pass_toks,
        "example_screen_passed_token_share": round(ex_pass_toks / denom, 4),
        "rlvr_test_matched_tokens": rlvr_matched_toks,
        "rlvr_test_matched_token_share": round(rlvr_matched_toks / denom, 4),
        "fn_token_share": round(fn_toks / denom, 4),
        "rstar_synth_tokens": rstar_synth_toks,
        "over_restart_rate_rows": over_restart_rate_rows,
        "low_u5_tail_rows": low_u5_tail_rows,
        "quality_tier_tokens": {
            "q0_wasi_onpolicy": q_toks[0],
            "q1_attested_public": q_toks[1],
            "q2_high_trust": q_toks[2],
            "q3_filtered": q_toks[3],
        },
        "tokens_by_source": dict(sorted(by_src_toks.items())),
        "lanes": lane_summary,
        "verification": verification_summary,
    }


def verify_and_prune(
    in_dir: Path,
    out_dir: Path,
    tests_path: Path | None,
    verdict_cache_paths: list[Path] | None = None,
    workers: int = 16,
    timeout_s: int = 3,
    screen_examples: bool = False,
    prune_example_fails: bool = False,
    example_limit: int = 0,
    example_min_tokens: int = 0,
    skip_preverified: bool = False,
    judge_fn: Callable[[dict[str, Any], str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Pass 1 (full-suite WASI) + optional Pass 2 (prompt-example WASI) and emit verified shards."""
    t0 = time.time()
    in_dir = Path(in_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if in_dir == out_dir:
        raise ValueError("--out-dir must be distinct from --in-dir to avoid mutating pre-prune output")

    in_jdir = in_dir / "train_jsonl"
    in_pdir = in_dir / "provenance"
    j_shards = sorted(in_jdir.glob("part-*.jsonl"))
    p_shards = sorted(in_pdir.glob("part-*.jsonl"))
    if not j_shards or [p.name for p in j_shards] != [p.name for p in p_shards]:
        raise FileNotFoundError(
            f"Missing or mismatched train_jsonl/provenance shards in {in_dir}: "
            f"{len(j_shards)} train shards vs {len(p_shards)} provenance shards"
        )

    pre_report_path = in_dir / "build.report.json"
    pre_report = json.loads(pre_report_path.read_text(encoding="utf-8")) if pre_report_path.is_file() else {}

    # Load all shards in deterministic order, enforcing exact SHA-256 train<->provenance parity.
    records: list[dict[str, Any]] = []
    needed_test_ids: set[str] = set()
    for shard_idx, (jp, pp) in enumerate(zip(j_shards, p_shards)):
        with jp.open("rb") as jf, pp.open("rb") as pf:
            for line_no, (raw_j, raw_p) in enumerate(zip(jf, pf), 1):
                payload_bytes = raw_j.rstrip(b"\r\n")
                prov = json.loads(raw_p)
                actual_sha = sha256(payload_bytes).hexdigest()
                if prov.get("sha256") != actual_sha:
                    raise ValueError(
                        f"SHA-256 mismatch at {jp.name}:{line_no}: prov={prov.get('sha256')} actual={actual_sha}"
                    )
                rlvr_id = prov.get("rlvr_test_id")
                if isinstance(rlvr_id, str) and rlvr_id:
                    needed_test_ids.add(rlvr_id)
                records.append(
                    {
                        "shard_idx": shard_idx,
                        "shard_name": jp.name,
                        "line_no": line_no,
                        "payload_bytes": payload_bytes,
                        "prov": prov,
                        "sha": actual_sha,
                        "drop_reason": None,
                    }
                )
            # Ensure neither file had trailing extra lines.
            if jf.readline() or pf.readline():
                raise ValueError(f"Line count mismatch between {jp} and {pp}")

    # Load test bank only for needed IDs.
    problems: dict[str, dict[str, Any]] = {}
    tests_sha = ""
    if needed_test_ids:
        if tests_path is None or not Path(tests_path).is_file():
            raise FileNotFoundError(
                f"Found {len(needed_test_ids)} rlvr_test_id rows, but --tests file does not exist: {tests_path}"
            )
        tests_bytes = Path(tests_path).read_bytes()
        tests_sha = sha256(tests_bytes).hexdigest()
        for line in tests_bytes.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            pid = obj.get("id")
            if pid in needed_test_ids:
                problems[pid] = obj

    cache = load_verdict_cache(verdict_cache_paths or [], tests_sha) if tests_sha else {}
    run_judge = judge_fn or _default_judge_fn

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jdir = out_dir / "train_jsonl"
    out_pdir = out_dir / "provenance"
    out_jdir.mkdir(parents=True, exist_ok=True)
    out_pdir.mkdir(parents=True, exist_ok=True)

    # ── Pass 1: 100% Full-Suite WASI Verification on matched rlvr_test_id rows ──
    suite_stats = Counter()
    suite_tasks: list[tuple[int, str, str, str]] = []  # (rec_idx, rlvr_id, code, code_sha)
    all_verdicts: list[dict[str, Any]] = []
    dropped_suite: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        prov = rec["prov"]
        rlvr_id = prov.get("rlvr_test_id")
        if not (isinstance(rlvr_id, str) and rlvr_id):
            continue
        if skip_preverified and prov.get("wasi_verified") is True and str(prov.get("source", "")).startswith("rlvr_v4_preverified:"):
            prov["wasi_suite_status"] = "preverified_trusted"
            suite_stats["preverified_skipped"] += 1
            continue
        if rlvr_id not in problems:
            suite_stats["missing_in_test_bank"] += 1
            continue
        row_obj = json.loads(rec["payload_bytes"])
        _, asst_text = extract_user_and_assistant(row_obj)
        code = extract_final_code(asst_text)
        code_sha = sha256(code.encode("utf-8")).hexdigest()
        cached = cache.get((rec["sha"], code_sha)) or cache.get((rec["sha"], ""))
        if cached is not None:
            suite_stats["cache_hit"] += 1
            all_verdicts.append(cached)
            if is_full_suite_pass(cached):
                prov["wasi_verified"] = True
                prov["wasi_suite_status"] = "passed"
                prov["quality_tier"] = 0
                suite_stats["passed"] += 1
            else:
                rec["drop_reason"] = f"suite_{cached.get('status', 'failed')}"
                suite_stats[f"dropped_{cached.get('status', 'failed')}"] += 1
                dropped_suite.append(
                    {
                        "shard": rec["shard_name"],
                        "line": rec["line_no"],
                        "sha256": rec["sha"],
                        "rlvr_test_id": rlvr_id,
                        "source": prov.get("source"),
                        "lane": prov.get("lane"),
                        "tokens": prov.get("tokens"),
                        "verdict": cached,
                    }
                )
        else:
            st = static_code_check(code)
            if st != "ok":
                v = {
                    "sha": rec["sha"],
                    "problem": rlvr_id,
                    "code_sha": code_sha,
                    "tests_sha": tests_sha,
                    "status": f"static_{st}",
                    "passed": False,
                    "tests_passed": 0,
                    "tests": 0,
                }
                all_verdicts.append(v)
                rec["drop_reason"] = v["status"]
                suite_stats[f"dropped_{v['status']}"] += 1
                dropped_suite.append(
                    {
                        "shard": rec["shard_name"],
                        "line": rec["line_no"],
                        "sha256": rec["sha"],
                        "rlvr_test_id": rlvr_id,
                        "source": prov.get("source"),
                        "lane": prov.get("lane"),
                        "tokens": prov.get("tokens"),
                        "verdict": v,
                    }
                )
            else:
                suite_tasks.append((idx, rlvr_id, code, code_sha))

    def _run_suite_task(task: tuple[int, str, str, str]) -> tuple[int, dict[str, Any]]:
        rec_idx, rlvr_id, code, code_sha = task
        rec = records[rec_idx]
        problem = problems[rlvr_id]
        verdict = run_judge(problem, code, timeout_s)
        full = {
            "sha": rec["sha"],
            "problem": rlvr_id,
            "code_sha": code_sha,
            "tests_sha": tests_sha,
            "status": verdict.get("status", "failed"),
            "passed": bool(verdict.get("passed", False)),
            "tests_passed": int(verdict.get("tests_passed", 0)),
            "tests": int(verdict.get("tests", 0)),
        }
        return rec_idx, full

    if suite_tasks:
        print(f"[verify_ssp_v9_wasi] executing {len(suite_tasks)} full-suite WASI tasks (workers={workers}, preverified_skipped={suite_stats['preverified_skipped']})...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for rec_idx, full in ex.map(_run_suite_task, suite_tasks):
                rec = records[rec_idx]
                prov = rec["prov"]
                all_verdicts.append(full)
                suite_stats["executed"] += 1
                if suite_stats["executed"] % 250 == 0 or suite_stats["executed"] == len(suite_tasks):
                    print(f"  [wasi] {suite_stats['executed']}/{len(suite_tasks)} passed={suite_stats['passed']} dropped={len(dropped_suite)} elapsed={time.time()-t0:.1f}s", flush=True)
                if is_full_suite_pass(full):
                    prov["wasi_verified"] = True
                    prov["wasi_suite_status"] = "passed"
                    prov["quality_tier"] = 0
                    suite_stats["passed"] += 1
                else:
                    rec["drop_reason"] = f"suite_{full['status']}"
                    suite_stats[f"dropped_{full['status']}"] += 1
                    dropped_suite.append(
                        {
                            "shard": rec["shard_name"],
                            "line": rec["line_no"],
                            "sha256": rec["sha"],
                            "rlvr_test_id": full["problem"],
                            "source": prov.get("source"),
                            "lane": prov.get("lane"),
                            "tokens": prov.get("tokens"),
                            "verdict": full,
                        }
                    )

    # Write verdicts.jsonl in exact `sft_ssp_v9 --wasi-verdicts` format.
    with (out_dir / "verdicts.jsonl").open("w", encoding="utf-8") as vf:
        for v in all_verdicts:
            vf.write(json.dumps(v, ensure_ascii=False) + "\n")

    if dropped_suite:
        with (out_dir / "dropped_suite_failures.jsonl").open("w", encoding="utf-8") as df:
            for d in dropped_suite:
                df.write(json.dumps(d, ensure_ascii=False) + "\n")

    # ── Pass 2: Optional Prompt-Example Consistency Screen (isolated WASI) ──
    example_stats = Counter()
    quarantined_examples: list[dict[str, Any]] = []
    if screen_examples:
        ex_tasks: list[tuple[int, str, list[tuple[str, str]]]] = []
        for idx, rec in enumerate(records):
            if rec["drop_reason"] is not None:
                continue
            prov = rec["prov"]
            if prov.get("wasi_verified") is True:
                prov["example_screen"] = "skipped_suite_verified"
                example_stats["skipped_suite_verified"] += 1
                continue
            if prov.get("lane") == "general_anchor" or prov.get("is_fn") is True:
                prov["example_screen"] = "skipped_non_stdio"
                example_stats["skipped_non_stdio"] += 1
                continue
            if int(prov.get("tokens", 0)) < example_min_tokens:
                prov["example_screen"] = "skipped_below_min_tokens"
                example_stats["skipped_below_min_tokens"] += 1
                continue
            row_obj = json.loads(rec["payload_bytes"])
            user_text, asst_text = extract_user_and_assistant(row_obj)
            pairs, reason = extract_prompt_stdio_examples(user_text)
            if reason != "ok":
                prov["example_screen"] = reason
                example_stats[reason] += 1
                continue
            code = extract_final_code(asst_text)
            st = static_code_check(code)
            if st != "ok":
                prov["example_screen"] = f"failed:static_{st}"
                example_stats[f"failed_static_{st}"] += 1
                quarantined_examples.append(
                    {
                        "shard": rec["shard_name"],
                        "line": rec["line_no"],
                        "sha256": rec["sha"],
                        "source": prov.get("source"),
                        "lane": prov.get("lane"),
                        "diff_tier": prov.get("diff_tier"),
                        "tokens": prov.get("tokens"),
                        "n_examples": len(pairs),
                        "status": f"static_{st}",
                        "tests_passed": 0,
                        "tests": len(pairs),
                        "pruned": bool(prune_example_fails),
                    }
                )
                if prune_example_fails:
                    rec["drop_reason"] = f"example_static_{st}"
                continue
            ex_tasks.append((idx, code, pairs))
            if example_limit > 0 and len(ex_tasks) >= example_limit:
                break

        def _run_ex_task(task: tuple[int, str, list[tuple[str, str]]]) -> tuple[int, dict[str, Any], list[tuple[str, str]]]:
            rec_idx, code, pairs = task
            problem = {
                "inputs": [p[0] for p in pairs],
                "outputs": [p[1] for p in pairs],
                "fn_name": None,
            }
            verdict = run_judge(problem, code, timeout_s)
            return rec_idx, verdict, pairs

        if ex_tasks:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                for rec_idx, verdict, pairs in ex.map(_run_ex_task, ex_tasks):
                    rec = records[rec_idx]
                    prov = rec["prov"]
                    example_stats["screened"] += 1
                    if is_full_suite_pass(verdict):
                        prov["example_screen"] = "passed"
                        example_stats["passed"] += 1
                    else:
                        status = str(verdict.get("status", "failed"))
                        prov["example_screen"] = f"failed:{status}"
                        example_stats[f"failed_{status}"] += 1
                        quarantined_examples.append(
                            {
                                "shard": rec["shard_name"],
                                "line": rec["line_no"],
                                "sha256": rec["sha"],
                                "source": prov.get("source"),
                                "lane": prov.get("lane"),
                                "diff_tier": prov.get("diff_tier"),
                                "tokens": prov.get("tokens"),
                                "n_examples": len(pairs),
                                "status": status,
                                "tests_passed": int(verdict.get("tests_passed", 0)),
                                "tests": int(verdict.get("tests", len(pairs))),
                                "pruned": bool(prune_example_fails),
                                "examples_preview": [
                                    {"input": p[0][:240], "output": p[1][:240]} for p in pairs[:2]
                                ],
                            }
                        )
                        if prune_example_fails:
                            rec["drop_reason"] = f"example_{status}"

        with (out_dir / "quarantined_example_failures.jsonl").open("w", encoding="utf-8") as qf:
            for q in quarantined_examples:
                qf.write(json.dumps(q, ensure_ascii=False) + "\n")

    # ── Write matched output shards + used_payload_hashes.txt ──
    n_shards = len(j_shards)
    j_handles = [(out_jdir / f"part-{i:02d}.jsonl").open("wb") for i in range(n_shards)]
    p_handles = [(out_pdir / f"part-{i:02d}.jsonl").open("w", encoding="utf-8") for i in range(n_shards)]
    kept_provs: list[dict[str, Any]] = []
    written_hashes: set[str] = set()
    try:
        with (out_dir / "used_payload_hashes.txt").open("w", encoding="utf-8") as hf:
            for rec in records:
                if rec["drop_reason"] is not None:
                    continue
                s = rec["shard_idx"]
                j_handles[s].write(rec["payload_bytes"] + b"\n")
                p_handles[s].write(json.dumps(rec["prov"], ensure_ascii=False) + "\n")
                kept_provs.append(rec["prov"])
                if rec["sha"] not in written_hashes:
                    written_hashes.add(rec["sha"])
                    hf.write(rec["sha"][:16] + "\n")
    finally:
        for h in j_handles:
            h.close()
        for h in p_handles:
            h.close()

    verification_summary = {
        "tests_file": str(tests_path) if tests_path else None,
        "tests_sha256": tests_sha or None,
        "suite_stats": dict(sorted(suite_stats.items())),
        "suite_dropped_rows": len(dropped_suite),
        "example_screen_enabled": bool(screen_examples),
        "prune_example_fails": bool(prune_example_fails),
        "example_stats": dict(sorted(example_stats.items())),
        "quarantined_example_failures": len(quarantined_examples),
        "total_dropped_rows": sum(1 for r in records if r["drop_reason"] is not None),
    }

    report = _build_canonical_report(
        kept_provs=kept_provs,
        pre_report=pre_report,
        verification_summary=verification_summary,
        elapsed_sec=time.time() - t0,
    )
    (out_dir / "build.report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Isolated WASI full-suite verifier, prompt-example screener, and canonical report writer for SSP v9."
    )
    p.add_argument("--in-dir", type=Path, required=True, help="Pre-prune sft_ssp_v9 output directory.")
    p.add_argument("--out-dir", type=Path, required=True, help="New destination directory for verified output.")
    p.add_argument(
        "--tests",
        type=Path,
        default=ROOT / "dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl",
        help="WASI-preverified RLVR v4 unit-test bank JSONL.",
    )
    p.add_argument(
        "--verdict-cache",
        type=str,
        default="",
        help="Optional comma-separated paths to prior verdicts.jsonl caches.",
    )
    p.add_argument("--workers", type=int, default=16, help="Parallel isolated WASI workers.")
    p.add_argument("--timeout", type=int, default=3, help="Per-test WASI timeout in seconds.")
    p.add_argument(
        "--screen-examples",
        action="store_true",
        help="Run Pass 2 isolated WASI prompt-example consistency screen on unmatched stdio coding rows.",
    )
    p.add_argument(
        "--prune-example-fails",
        action="store_true",
        help="When --screen-examples is set, drop unverified rows failing prompt examples (never drops full-suite WASI passes).",
    )
    p.add_argument(
        "--example-limit",
        type=int,
        default=0,
        help="Optional cap on Pass 2 example-screened rows (0 = screen all eligible rows).",
    )
    p.add_argument(
        "--example-min-tokens",
        type=int,
        default=0,
        help="Only example-screen unmatched stdio rows with tokens >= this threshold (e.g., 8500 for long lanes).",
    )
    p.add_argument(
        "--skip-preverified",
        action="store_true",
        help="Trust rows already marked wasi_verified=True from rlvr_v4_preverified:* without re-running code_train_preverified.jsonl reference solutions.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cache_paths = [Path(s.strip()) for s in args.verdict_cache.split(",") if s.strip()]
    report = verify_and_prune(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        tests_path=args.tests,
        verdict_cache_paths=cache_paths,
        workers=args.workers,
        timeout_s=args.timeout,
        screen_examples=args.screen_examples,
        prune_example_fails=args.prune_example_fails,
        example_limit=args.example_limit,
        example_min_tokens=args.example_min_tokens,
        skip_preverified=args.skip_preverified,
    )
    print(
        f"[verify_ssp_v9_wasi] DONE rows={report['selected_rows']} "
        f"tokens={report['selected_tokens_m']:.2f}M "
        f"rated_mh={report['rated_mh_token_share']*100:.1f}% "
        f"new_prob_mh={report['truly_new_problem_rated_mh_token_share']*100:.1f}% "
        f"wasi_suite={report['wasi_suite_verified_token_share']*100:.1f}% "
        f"dropped={report['verification']['total_dropped_rows']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

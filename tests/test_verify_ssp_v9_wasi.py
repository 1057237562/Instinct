"""CPU-only unit tests for scripts/data_builder/verify_ssp_v9_wasi.py."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import pytest

from scripts.data_builder.verify_ssp_v9_wasi import (
    extract_final_code,
    extract_prompt_stdio_examples,
    is_full_suite_pass,
    static_code_check,
    verify_and_prune,
)


def _make_row(user_prompt: str, assistant_reply: str) -> bytes:
    obj = {
        "conversations": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_reply},
        ]
    }
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _write_synthetic_v9_dir(base: Path, rows: list[tuple[bytes, dict]]) -> Path:
    in_dir = base / "pre_prune"
    jdir = in_dir / "train_jsonl"
    pdir = in_dir / "provenance"
    jdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    with (jdir / "part-00.jsonl").open("wb") as jf, (pdir / "part-00.jsonl").open("w", encoding="utf-8") as pf:
        for payload, prov in rows:
            p = dict(prov)
            p["sha256"] = sha256(payload).hexdigest()
            jf.write(payload + b"\n")
            pf.write(json.dumps(p) + "\n")

    pre_report = {
        "builder": "sft_ssp_v9",
        "stage": "32k",
        "report_phase": "pre_wasi_prune",
        "selected_rows": len(rows),
        "selected_tokens": sum(int(p.get("tokens", 0)) for _, p in rows),
        "max_restarts_per_1k": 2.5,
        "min_u5_tail": 0.80,
    }
    (in_dir / "build.report.json").write_text(json.dumps(pre_report), encoding="utf-8")
    return in_dir


def test_extract_final_code_ignores_think_block():
    reply = (
        "<think>\nDraft:\n```python\nprint('wrong')\n```\nActually fix it.\n</think>\n"
        "Here is the solution:\n```python\nprint('right')\n```\n"
    )
    assert extract_final_code(reply) == "print('right')"


def test_extract_prompt_stdio_examples_fenced_and_plain():
    fenced_prompt = (
        "Given n, print n*2.\n\n"
        "Sample Input 1:\n```\n3\n```\n"
        "Sample Output 1:\n```\n6\n```\n"
        "Sample Input 2:\n```\n10\n```\n"
        "Sample Output 2:\n```\n20\n```\n"
    )
    pairs, reason = extract_prompt_stdio_examples(fenced_prompt)
    assert reason == "ok"
    assert pairs == [("3\n", "6\n"), ("10\n", "20\n")]

    plain_prompt = (
        "Add two numbers.\n\n"
        "Input:\n2 5\n"
        "Output:\n7\n"
        "Explanation:\n2 + 5 = 7.\n"
    )
    pairs2, reason2 = extract_prompt_stdio_examples(plain_prompt)
    assert reason2 == "ok"
    assert pairs2 == [("2 5\n", "7\n")]


def test_extract_prompt_stdio_examples_skips_ambiguous_prompts():
    for prompt in [
        "This is an interactive problem. Flush the output after each query.\nInput:\n1\nOutput:\n2\n",
        "If there are multiple valid answers, print any valid permutation.\nInput:\n3\nOutput:\n1 2 3\n",
        "Your answer is accepted if absolute or relative error does not exceed 10^-6.\nInput:\n1\nOutput:\n0.5\n",
    ]:
        pairs, reason = extract_prompt_stdio_examples(prompt)
        assert reason == "ambiguous_prompt"
        assert pairs == []


def test_static_code_check_rejects_third_party_and_syntax():
    assert static_code_check("import sys\nprint(sys.stdin.read())") == "ok"
    assert static_code_check("import numpy as np\nprint(np.zeros(3))") == "dependency"
    assert static_code_check("def broken(:\n pass") == "syntax"


def test_verify_and_prune_full_suite_cache_and_example_quarantine(tmp_path: Path):
    # Create synthetic test bank.
    tests_path = tmp_path / "tests.jsonl"
    tests_rows = [
        {"id": "prob_pass", "inputs": ["2\n", "5\n"], "outputs": ["4\n", "10\n"], "is_fn_call": False, "wasi_preverified": True},
        {"id": "prob_fail", "inputs": ["2\n"], "outputs": ["4\n"], "is_fn_call": False, "wasi_preverified": True},
        {"id": "prob_cached", "inputs": ["1\n"], "outputs": ["2\n"], "is_fn_call": False, "wasi_preverified": True},
    ]
    tests_path.write_text("\n".join(json.dumps(r) for r in tests_rows) + "\n", encoding="utf-8")
    tests_sha = sha256(tests_path.read_bytes()).hexdigest()

    # Row 0: matched rlvr_test_id -> passes WASI full suite (even though prompt has tricky example).
    r0 = _make_row(
        "Double n.\nInput:\n```\n2\n```\nOutput:\n```\n999\n```\n",
        "<think>ok</think>\n```python\nprint(int(input()) * 2)\n```",
    )
    p0 = {
        "lane": "hard_14k", "source": "ud_think:OpenCodeReasoning-2", "teacher": "r1",
        "quality_tier": 2, "thinking": True, "is_fn": False, "tokens": 10000,
        "reasoning_tokens": 9000, "diff_tier": "hard", "rlvr_test_id": "prob_pass",
        "restarts": 4, "restarts_per_1k": 0.44, "u5_tail": 0.92,
        "novelty_tier": "new_problem", "wasi_verified": False, "problem_hash": "aaaaaaaaaaaaaaaa",
    }

    # Row 1: matched rlvr_test_id -> fails WASI full suite -> MUST be dropped.
    r1 = _make_row("Double n.", "<think>bad</think>\n```python\nprint(int(input()) + 1)\n```")
    p1 = {
        "lane": "hard_14k", "source": "r1_0528:TACO", "teacher": "r1_0528",
        "quality_tier": 2, "thinking": True, "is_fn": False, "tokens": 12000,
        "reasoning_tokens": 11000, "diff_tier": "medium", "rlvr_test_id": "prob_fail",
        "restarts": 3, "restarts_per_1k": 0.27, "u5_tail": 0.90,
        "novelty_tier": "new_problem", "wasi_verified": False, "problem_hash": "bbbbbbbbbbbbbbbb",
    }

    # Row 2: matched rlvr_test_id -> served from verdict cache (judge_fn must NOT be called for it).
    r2 = _make_row("Double n.", "<think>cached</think>\n```python\nprint(int(input()) * 2)\n```")
    p2 = {
        "lane": "deep_8k", "source": "ocr2_pass1:r1", "teacher": "r1",
        "quality_tier": 1, "thinking": True, "is_fn": True, "tokens": 6000,
        "reasoning_tokens": 5000, "diff_tier": "medium", "rlvr_test_id": "prob_cached",
        "restarts": 2, "restarts_per_1k": 0.40, "u5_tail": 0.91,
        "novelty_tier": "new_solution_same_problem", "wasi_verified": False, "problem_hash": "cccccccccccccccc",
    }

    # Row 3: unmatched stdio row with prompt example -> fails example screen.
    r3 = _make_row(
        "Print n+1.\nInput:\n```\n5\n```\nOutput:\n```\n6\n```\n",
        "<think>oops</think>\n```python\nprint(int(input()) - 1)\n```",
    )
    p3 = {
        "lane": "extreme_30k", "source": "ud_think:OpenCodeReasoning-2", "teacher": "r1",
        "quality_tier": 2, "thinking": True, "is_fn": False, "tokens": 16000,
        "reasoning_tokens": 15000, "diff_tier": "hard", "rlvr_test_id": None,
        "restarts": 6, "restarts_per_1k": 0.40, "u5_tail": 0.88,
        "novelty_tier": "new_problem", "wasi_verified": False, "problem_hash": "dddddddddddddddd",
    }

    # Row 4: unmatched stdio row with prompt example -> passes example screen.
    r4 = _make_row(
        "Print n+1.\nInput:\n```\n5\n```\nOutput:\n```\n6\n```\n",
        "<think>good</think>\n```python\nprint(int(input()) + 1)\n```",
    )
    p4 = {
        "lane": "med_4k", "source": "rstar:seed_passed:python", "teacher": "rstar",
        "quality_tier": 1, "thinking": True, "is_fn": False, "tokens": 3000,
        "reasoning_tokens": 2400, "diff_tier": "medium", "rlvr_test_id": None,
        "restarts": 1, "restarts_per_1k": 0.42, "u5_tail": 0.94,
        "novelty_tier": "new_problem", "wasi_verified": False, "problem_hash": "eeeeeeeeeeeeeeee",
    }

    in_dir = _write_synthetic_v9_dir(tmp_path, [(r0, p0), (r1, p1), (r2, p2), (r3, p3), (r4, p4)])

    # Write cache containing r2's verdict.
    cache_path = tmp_path / "prior_verdicts.jsonl"
    r2_code = "print(int(input()) * 2)"
    cache_entry = {
        "sha": sha256(r2).hexdigest(),
        "problem": "prob_cached",
        "code_sha": sha256(r2_code.encode()).hexdigest(),
        "tests_sha": tests_sha,
        "status": "passed",
        "passed": True,
        "tests_passed": 1,
        "tests": 1,
    }
    cache_path.write_text(json.dumps(cache_entry) + "\n", encoding="utf-8")

    judge_calls: list[tuple[str | None, str]] = []

    def mock_judge(problem: dict, code: str, timeout_s: int = 3) -> dict:
        pid = problem.get("id")
        judge_calls.append((pid, code))
        if pid == "prob_pass":
            return {"status": "passed", "passed": True, "tests_passed": 2, "tests": 2}
        if pid == "prob_fail":
            return {"status": "failed", "passed": False, "tests_passed": 0, "tests": 1}
        # Prompt-example synthetic problems have no "id".
        if "+ 1" in code:
            return {"status": "passed", "passed": True, "tests_passed": 1, "tests": 1}
        return {"status": "failed", "passed": False, "tests_passed": 0, "tests": 1}

    # Mode A: screen_examples=True, prune_example_fails=False -> r1 dropped, r3 quarantined but kept.
    out_keep = tmp_path / "verified_quarantine_only"
    rep_keep = verify_and_prune(
        in_dir=in_dir,
        out_dir=out_keep,
        tests_path=tests_path,
        verdict_cache_paths=[cache_path],
        workers=2,
        screen_examples=True,
        prune_example_fails=False,
        judge_fn=mock_judge,
    )

    # prob_cached must NOT have invoked mock_judge.
    assert not any(pid == "prob_cached" for pid, _ in judge_calls)
    assert rep_keep["report_phase"] == "post_wasi_prune"
    assert rep_keep["pre_prune_rows"] == 5
    assert rep_keep["selected_rows"] == 4  # r1 dropped
    assert rep_keep["selected_tokens"] == 10000 + 6000 + 16000 + 3000
    assert rep_keep["wasi_suite_verified_tokens"] == 10000 + 6000  # r0 + r2
    assert rep_keep["example_screen_passed_tokens"] == 3000  # r4
    assert rep_keep["rated_mh_token_share"] == 1.0
    assert rep_keep["rstar_synth_tokens"] == 0
    assert rep_keep["over_restart_rate_rows"] == 0
    assert rep_keep["verification"]["suite_dropped_rows"] == 1
    assert rep_keep["verification"]["quarantined_example_failures"] == 1

    # Verify verdicts.jsonl has all 3 suite rows in sft_ssp_v9-compatible format.
    v_lines = [json.loads(x) for x in (out_keep / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(v_lines) == 3
    assert sum(1 for v in v_lines if is_full_suite_pass(v)) == 2

    # Verify 1-to-1 SHA-256 parity on written train_jsonl <-> provenance.
    j_lines = (out_keep / "train_jsonl/part-00.jsonl").read_bytes().splitlines()
    p_lines = [json.loads(x) for x in (out_keep / "provenance/part-00.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(j_lines) == len(p_lines) == 4
    for raw_j, prov in zip(j_lines, p_lines):
        assert sha256(raw_j).hexdigest() == prov["sha256"]
    # r0 was promoted to tier 0 and wasi_verified=True, and skipped example screen.
    assert p_lines[0]["wasi_verified"] is True
    assert p_lines[0]["quality_tier"] == 0
    assert p_lines[0]["example_screen"] == "skipped_suite_verified"

    # Mode B: prune_example_fails=True -> r1 AND r3 dropped, r0 (suite verified) still kept!
    out_prune = tmp_path / "verified_pruned"
    rep_prune = verify_and_prune(
        in_dir=in_dir,
        out_dir=out_prune,
        tests_path=tests_path,
        verdict_cache_paths=[out_keep / "verdicts.jsonl"],
        workers=2,
        screen_examples=True,
        prune_example_fails=True,
        judge_fn=mock_judge,
    )
    assert rep_prune["selected_rows"] == 3  # r0, r2, r4
    assert rep_prune["selected_tokens"] == 10000 + 6000 + 3000
    assert rep_prune["verification"]["total_dropped_rows"] == 2
    assert rep_prune["verification"]["quarantined_example_failures"] == 1


def test_verify_and_prune_rejects_in_place_and_sha_mismatch(tmp_path: Path):
    r0 = _make_row("hi", "```python\nprint(1)\n```")
    p0 = {"lane": "med_4k", "source": "x", "tokens": 100, "diff_tier": "medium", "novelty_tier": "new_problem"}
    in_dir = _write_synthetic_v9_dir(tmp_path, [(r0, p0)])

    with pytest.raises(ValueError, match="distinct"):
        verify_and_prune(in_dir=in_dir, out_dir=in_dir, tests_path=None)

    # Corrupt provenance sha256.
    pfile = in_dir / "provenance/part-00.jsonl"
    bad = json.loads(pfile.read_text(encoding="utf-8"))
    bad["sha256"] = "0" * 64
    pfile.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_and_prune(in_dir=in_dir, out_dir=tmp_path / "out", tests_path=None)

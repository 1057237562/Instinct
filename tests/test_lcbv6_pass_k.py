"""Unit tests for LCBv6 pass@K aggregation, metrics reporting, and sampling helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from model.mxfp8_cache import sample_next_tokens
from scripts import eval_lcbv6


def test_sample_next_tokens_greedy_and_bounds():
    logits = torch.tensor([[0.1, 2.5, -1.0, 0.4], [-3.0, -2.0, -0.5, -4.0]])
    greedy = sample_next_tokens(logits, temperature=0.0, top_p=0.95)
    assert greedy.tolist() == [1, 2]

    with pytest.raises(ValueError, match="top_p"):
        sample_next_tokens(logits, temperature=0.8, top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        sample_next_tokens(logits, temperature=0.8, top_p=1.5)


def test_sample_next_tokens_top_p_matches_reference_and_never_picks_zero_prob():
    # Leading, interior, and trailing effectively-zero probability entries.
    logits = torch.tensor([
        [-100.0, 1.0, -100.0, 2.0, -100.0],
        [5.0, 4.9, 1.0, -10.0, -20.0],
    ], dtype=torch.float32)

    # Boundary uniform values u=0.0 and u=1.0 must never select zero-prob tokens
    # for either top_p=1.0 or top_p<1.0.
    for top_p in (1.0, 0.95, 0.6, 0.1):
        for u_val in (0.0, 1e-12, 0.5, 1.0 - 1e-7, 1.0):
            u = torch.full((2, 1), u_val, dtype=torch.float32)
            toks = sample_next_tokens(logits, temperature=0.8, top_p=top_p, uniform_u=u).tolist()
            assert toks[0] in (1, 3), f"Row 0 picked zero-prob token {toks[0]} at top_p={top_p}, u={u_val}"
            if top_p == 0.1:
                assert toks == [3, 0], f"top_p=0.1 must only keep argmax token, got {toks}"

    # Verify top_p nucleus cutoff retains the token that crosses top_p.
    # Probs at T=1.0: [0.5, 0.3, 0.15, 0.05] -> cum = [0.5, 0.8, 0.95, 1.0].
    # For top_p=0.75: token 0 (0.5) + token 1 (0.3, crosses 0.75) kept; tokens 2, 3 dropped.
    probs = torch.tensor([[0.50, 0.30, 0.15, 0.05]], dtype=torch.float32)
    ref_logits = torch.log(probs)
    grid = torch.linspace(0.0, 1.0, 1001).unsqueeze(1)
    picks = sample_next_tokens(ref_logits.expand(1001, -1), temperature=1.0, top_p=0.75, uniform_u=grid)
    unique = set(picks.tolist())
    assert unique == {0, 1}
    # Expected conditional prob of token 0 is 0.5 / 0.8 = 0.625.
    frac0 = (picks == 0).float().mean().item()
    assert abs(frac0 - 0.625) < 0.005


def test_estimate_pass_at_k_and_multi_sample_report(tmp_path: Path):
    assert eval_lcbv6.estimate_pass_at_k(10, 0, 1) == 0.0
    assert eval_lcbv6.estimate_pass_at_k(10, 0, 10) == 0.0
    assert eval_lcbv6.estimate_pass_at_k(10, 1, 1) == pytest.approx(0.1)
    assert eval_lcbv6.estimate_pass_at_k(10, 1, 5) == pytest.approx(0.5)
    assert eval_lcbv6.estimate_pass_at_k(10, 1, 10) == 1.0
    assert eval_lcbv6.estimate_pass_at_k(10, 3, 5) == pytest.approx(1.0 - math.comb(7, 5) / math.comb(10, 5))

    sample_records = []
    # Task A: 2/4 passed (easy, atcoder); Task B: 0/4 passed (hard, leetcode)
    for s in range(4):
        sample_records.append({
            "question_id": "qA", "sample": s, "platform": "atcoder", "difficulty": "easy",
            "contest_date": "2025-02-01", "shard": "test6.jsonl",
            "status": "passed" if s < 2 else "failed", "passed": s < 2,
            "tests": 5, "tests_passed": 5 if s < 2 else 2,
        })
        sample_records.append({
            "question_id": "qB", "sample": s, "platform": "leetcode", "difficulty": "hard",
            "contest_date": "2025-02-02", "shard": "test6.jsonl",
            "status": "no_code" if s == 0 else "failed", "passed": False,
            "tests": 3, "tests_passed": 0,
        })

    inference = {
        "response_counts": {"has_final_code": 7},
        "repetition_diagnostics": {"capped_severe_loop_lt_0_70": 0},
    }
    report = eval_lcbv6._write_metrics_report(
        tmp_path, "latest175", "latest", inference, {"test6.jsonl": "deadbeef"},
        sample_records, 1.5, num_samples=4, ks=[1, 2, 4, 10],
    )
    m = report["metrics"]
    assert m["tasks"] == 2
    assert m["samples"] == 8
    assert m["passed_samples"] == 2
    assert m["tasks_passed"] == 1
    assert m["pass@1"] == pytest.approx(0.25)
    assert m["pass@2"] == pytest.approx(0.5 * (1.0 - math.comb(2, 2) / math.comb(4, 2)))
    assert m["pass@4"] == pytest.approx(0.5)
    assert "pass@10" not in m
    assert m["solved_count_histogram"] == {"0": 1, "2": 1}
    assert (tmp_path / "latest.sample_results.jsonl").is_file()
    assert (tmp_path / "latest.results.jsonl").is_file()
    assert (tmp_path / "latest.metrics.json").is_file()

    # Verify union summary handles multi-sample mode directories.
    mode_b = tmp_path / "mode_b"
    mode_b.mkdir()
    sample_records_b = []
    for s in range(4):
        sample_records_b.append({
            "question_id": "qA", "sample": s, "platform": "atcoder", "difficulty": "easy",
            "contest_date": "2025-02-01", "shard": "test6.jsonl",
            "status": "failed", "passed": False, "tests": 5, "tests_passed": 0,
        })
        sample_records_b.append({
            "question_id": "qB", "sample": s, "platform": "leetcode", "difficulty": "hard",
            "contest_date": "2025-02-02", "shard": "test6.jsonl",
            "status": "passed" if s == 0 else "failed", "passed": s == 0, "tests": 3, "tests_passed": 3 if s == 0 else 0,
        })
    eval_lcbv6._write_metrics_report(
        mode_b, "latest175", "latest", inference, {"test6.jsonl": "deadbeef"},
        sample_records_b, 1.0, num_samples=4, ks=[1, 4],
    )
    prefix = str(tmp_path / "union_test")
    eval_lcbv6.write_union_summary(prefix, {"nothink": tmp_path, "think": mode_b}, split="latest175", num_samples=4)
    union_data = json.loads(Path(f"{prefix}_union_summary.json").read_text(encoding="utf-8"))
    assert union_data["union_passed"] == 2
    assert union_data["samples_per_task_per_mode"] == 4
    assert union_data["modes"] == {"nothink": 1, "think": 1}


def test_evaluate_one_wasi_retries_transient_permission_error():
    import threading
    from types import SimpleNamespace

    attempts = {"n": 0}

    def fake_wasi_run(argv, *, stdin, **kwargs):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PermissionError(32, "sharing violation")
        _, _, _, _, nonce = json.loads(stdin.decode())
        return SimpleNamespace(
            trapped=None,
            exit_code=0,
            stdout=f"{nonce} [[true, true], {{}}]\n".encode(),
        )

    verdict = eval_lcbv6._evaluate_one_wasi(
        fake_wasi_run, "judge", set(), threading.Lock(), {}, 2, "print(1)"
    )
    assert attempts["n"] == 3
    assert verdict["passed"] is True
    assert verdict["status"] == "passed"

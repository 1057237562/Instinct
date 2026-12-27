"""Focused unit tests for train_opd.py MGPO curriculum sampling and unclosed_think_penalty."""
from __future__ import annotations

import random

from trainer.train_opd import build_arg_parser, sample_opd_batch


def test_sample_opd_batch_uniform_preserves_rng():
    pool = [{"id": f"p{i}"} for i in range(20)]
    r1 = random.Random(123)
    r2 = random.Random(123)
    got = sample_opd_batch(r1, pool, 6, curriculum_mode="uniform", prob_stats={"p0": [10, 10]})
    expected = [r2.choice(pool) for _ in range(6)]
    assert got == expected


def test_sample_opd_batch_mgpo_prioritizes_frontier_over_saturated():
    pool = [{"id": f"easy_{i}"} for i in range(40)] + [{"id": f"frontier_{i}"} for i in range(40)]
    stats = {f"easy_{i}": [12, 12] for i in range(40)}
    stats.update({f"frontier_{i}": [12, 6] for i in range(40)})
    rng = random.Random(42)
    frontier_hits = 0
    total = 0
    for _ in range(100):
        batch = sample_opd_batch(rng, pool, 8, curriculum_mode="mgpo", prob_stats=stats)
        assert len({p["id"] for p in batch}) == 8
        frontier_hits += sum(1 for p in batch if p["id"].startswith("frontier_"))
        total += len(batch)
    assert frontier_hits / total > 0.90


def test_opd_parser_accepts_mgpo_and_unclosed_think_penalty():
    p = build_arg_parser()
    args = p.parse_args([
        "--init_weights", "a.pth",
        "--config_path", "c.json",
        "--train_data", "d.jsonl",
        "--curriculum_mode", "mgpo",
        "--unclosed_think_penalty", "0.35",
    ])
    assert args.curriculum_mode == "mgpo"
    assert abs(args.unclosed_think_penalty - 0.35) < 1e-9

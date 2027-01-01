"""CPU contracts for opt-in RLVR experiments."""
import argparse
import json
import math
import random
from types import SimpleNamespace

import pytest

from trainer import rlvr_policy as policy
from trainer.train_code_rlvr import build_rlvr_step_trajectories, sample_rlvr_batch

MIX = (0.65, 0.25, 0.10)


def config(**kw):
    base = dict(seed=42, steps=2, curriculum_mode="frontier", num_generations=12, problems_per_step=2,
                min_informative_probs=0, max_oversample_waves=2, think_ratio=.85, platform_balance=1,
                budget_mix=MIX, strict_pass_gate=1, skip_all_pass=1, max_total_len=16384, max_new_tokens=14336,
                per_problem_norm=1, mask_truncated_nonloop=1, neg_ratio=.4, difficulties="easy,medium,hard",
                pass_len_bonus=0., length_norm_pos=0, length_norm_neg=1, overlong_penalty=0.,
                advantage_mode="dapo_centered", replay_groups=None)
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize("text", ["1,0", "1,-.1,.1", "0,.5,.5", "1,nan,0", "1,0,inf", ".6,.2,.1", "x"])
def test_bad_mix(text):
    with pytest.raises(argparse.ArgumentTypeError):
        policy.parse_budget_mix(text)


@pytest.mark.parametrize("update", [dict(advantage_mode="rft_balanced"), dict(strict_pass_gate=0),
                                    dict(skip_all_pass=0), dict(length_norm_pos=1), dict(pass_len_bonus=.1),
                                    dict(num_generations=5), dict(overlong_penalty=.12),
                                    dict(replay_groups="plan", min_informative_probs=1)])
def test_incompatible_flags(update):
    with pytest.raises(ValueError):
        policy.validate_policy(config(**update))


def test_finite_group_weights():
    assert policy.parse_budget_mix("0.65,0.25,0.10") == MIX
    assert policy.budget_factor(12, 1, MIX) == pytest.approx(1.65)
    assert policy.budget_factor(12, 11, MIX) == pytest.approx(.65)
    assert policy.budget_factor(5, 1, MIX) == 1
    assert policy.budget_factor(12, 2, (1, 0, 0)) == 1
    # Average over the remaining n-2 draws, conditional on an opposite-label pair.
    for n in [6, 12]:
        for p in [.05, .30, .80]:
            actual = sum(math.comb(n-2, x) * p**x * (1-p)**(n-2-x) * policy.budget_factor(n, x+1, MIX)
                         for x in range(n-1))
            assert actual == pytest.approx(.65 + .50*(1-p) + .50*(1-p)**4)


def test_reweight_after_masking_and_preserve_cap():
    gens, scores = [], []
    for group, hits in enumerate([1, 11, 1, 0, 12]):
        for j in range(12):
            masked = group == 2 and j >= 5
            gens.append(([1], [group] * 10, masked))
            scores.append(dict(status="unclosed_think" if masked else ("passed" if j < hits else "failed"),
                               passed=j < hits, rep_ratio=.90))
    def run(mix):
        diag = {}
        active, rates = build_rlvr_step_trajectories(
            gens, scores, problems_per_step=5, num_generations=12, max_total_len=20, neg_ratio=.20,
            advantage_mode="dapo_centered", budget_mix=mix, mask_truncated_nonloop=True,
            length_norm_neg=True, diagnostics=diag)
        assert len(rates) == 5 and diag["update_groups"] == 3
        assert diag["negative_mass"] <= .20 * diag["positive_mass"] + 1e-6
        return {c[0]: w for _, c, w in active if w > 0}, diag

    baseline, _ = run(None)
    neutral, _ = run((1, 0, 0))
    new, diag = run(MIX)
    assert neutral == baseline
    assert set(new) == {0, 1, 2}
    assert diag["budget_fallback_groups"] == 1
    assert (new[0]/baseline[0]) / (new[1]/baseline[1]) == pytest.approx(1.65 / .65)
    assert (new[2]/baseline[2]) / (new[1]/baseline[1]) == pytest.approx(1 / .65)


def test_frontier_training_only_and_reproducible():
    pool = [{"id": str(i)} for i in range(20)]
    stats = {"0": [20, 19], "1": [20, 14], "2": [20, 6], "3": [20, 1], "4": [20, 0]}
    assert [policy.bucket(stats.get(str(i))) for i in range(6)] == [
        "retention", "consolidation", "frontier", "rare", "unsolved", "unseen"]
    def pick(rng, stats, exclude):
        return [x["id"] for x in sample_rlvr_batch(
            rng, [(pool[:10], .35), (pool[10:], .65)], 8, curriculum_mode="frontier",
            prob_stats=stats, excluded=exclude)]
    rng = random.Random(51)
    wave = pick(rng, {}, set())
    restored = random.Random()
    restored.setstate(rng.getstate())
    second = pick(rng, stats, wave)
    assert second == pick(restored, json.loads(json.dumps(stats)), wave)
    assert len(set(wave + second)) == 16
    with pytest.raises(ValueError):
        pick(rng, stats, wave + second)


def test_frontier_bucket_shares_and_platforms():
    pool = [{"id": str(i)} for i in range(10)]
    stats = {str(i): [20, p] for i, p in enumerate([18, 9, 2, 1]*2)}
    rng = random.Random(83)
    counts = {k: 0 for k in policy.FRONTIER_WEIGHTS}
    first = 0
    for _ in range(3000):
        row, = policy.sample_frontier(rng, [(pool[:4]+[pool[8]], .35), (pool[4:8]+[pool[9]], .65)], 1, stats)
        first += row in pool[:4]+[pool[8]]
        counts[policy.bucket(stats.get(row["id"]))] += 1
    assert first/3000 == pytest.approx(.35, abs=.04)
    for name, weight in policy.FRONTIER_WEIGHTS.items():
        assert counts[name]/3000 == pytest.approx(weight/100, abs=.04)


def test_fixed_plan_and_resume(tmp_path):
    train = tmp_path/"train.jsonl"
    pool = [{"id": "a"}, {"id": "b"}]
    train.write_text("".join(json.dumps(x)+"\n" for x in pool))
    args = config(train_data=train)
    _, _, original = policy.prepare_policy(args, pool)
    p = tmp_path/"groups.jsonl"
    rows = [dict(step=i, policy=original, group_plan=[["a", True], ["b", False]], total_trajs=24)
            for i in [1, 2]]
    def write():
        p.write_text("".join(json.dumps(x)+"\n" for x in rows))
    write()
    args.replay_groups = p
    by_id, replay, current = policy.prepare_policy(args, pool)
    assert by_id["a"] == pool[0] and replay[2] == rows[1]["group_plan"]
    policy.check_resume_policy({"policy": json.loads(json.dumps(current))}, current)
    policy.check_resume_policy({}, None)
    for old in [None, original, dict(current, seed=1)]:
        with pytest.raises(ValueError):
            policy.check_resume_policy({"policy": old}, current)
    for bad in ["a", "heldout"]:
        rows[0]["group_plan"][1][0] = bad
        write()
        with pytest.raises(ValueError):
            policy.prepare_policy(args, pool)
    rows.pop(0)
    write()
    with pytest.raises(ValueError):
        policy.prepare_policy(args, pool)
    train.write_text("changed")
    with pytest.raises(ValueError, match="pool"):
        policy.prepare_policy(args, pool)


def test_reasoning_metrics_exclude_code_failures_and_direct_answers():
    meta = [(i, {"difficulty": d}, think) for i, (d, think) in enumerate([
        ("easy", True), ("hard", True), ("medium", False), ("medium", True), ("hard", True)])]
    gens = [([], ids, False) for ids in [[1, 26, 2, 2], [1]*4097+[26, 2], [26], [1, 2], [26, 3]]]
    verdicts = [dict(passed=i != 4, status="timeout" if i == 4 else "passed") for i in range(5)]
    z = policy.rollout_summary(meta, gens, verdicts, ["unseen"]*5, {}, [26])
    assert z["median_pass_think_tokens"] == 2049
    assert z["thinking_passes"] == 3 and z["unmeasured_thinking_passes"] == 1
    assert z["mh_thinking_passes_gt4096"] == 1 and z["median_mh_pass_think_tokens"] == 4097
    assert z["timeouts"] == 1


def test_cli_wires_policy_before_model_load(monkeypatch):
    import sys
    from trainer import train_code_rlvr as trainer

    class Parsed(Exception):
        pass

    def capture(args):
        assert args.curriculum_mode == "frontier" and args.budget_mix == MIX
        assert args.replay_groups.name == "prior.jsonl"
        raise Parsed

    monkeypatch.setattr(sys, "argv", [
        "train_code_rlvr.py", "--init_weights", "mock.pth", "--config_path", "mock.json",
        "--curriculum_mode", "frontier", "--advantage_mode", "dapo_centered",
        "--budget_mix", "0.65,0.25,0.10", "--overlong_penalty", "0",
        "--replay_groups", "prior.jsonl", "--num_generations", "12"])
    monkeypatch.setattr(trainer.rlvr_policy, "validate_policy", capture)
    with pytest.raises(Parsed):
        trainer.main()

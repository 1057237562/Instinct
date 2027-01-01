"""Opt-in problem selection and mixed-budget coefficients for code RLVR (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

# Fractions within each platform lane, before cold-start and availability fallback.
FRONTIER_WEIGHTS = {"retention": 10, "consolidation": 25, "frontier": 40, "rare": 15, "unseen": 10}
BUDGETS = (1, 2, 5)


def parse_budget_mix(text: str) -> tuple[float, ...]:
    try:
        weights = tuple(float(x) for x in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected probabilities for k=1,2,5") from exc
    if (len(weights) != len(BUDGETS) or not all(math.isfinite(x) and 0 <= x <= 1 for x in weights)
            or weights[0] <= 0 or not math.isclose(sum(weights), 1., abs_tol=1e-8)):
        raise argparse.ArgumentTypeError("use three probabilities summing to 1 with positive k=1 mass")
    return weights


def budget_factor(n: int, passed: int, mix: tuple[float, ...]) -> float:
    """Relative multiplier on a mixed group's centered advantages.

    Hold out one pass and one failure. For iid binary outcomes the fraction of
    all-failure (k-1)-subsets of the remaining n-2 estimates (1-p)**(k-1).
    The identity applies to the pairwise binary gradient, not to the complete
    shaped, masked and clipped trainer. Fall back to neutral for tiny groups.
    """
    if not 0 < passed < n or n <= max(k for k, w in zip(BUDGETS, mix) if w):
        return 1.0
    return sum(
        w * k * math.comb(n - passed - 1, k - 1) / math.comb(n - 2, k - 1)
        for k, w in zip(BUDGETS, mix) if w
    )


def bucket(stats: list[int] | None) -> str:
    if not stats or not stats[0]:
        return "unseen"
    attempts, passed = stats
    if passed == 0:
        return "unsolved"
    p = passed / attempts
    if p > 0.70:
        return "retention"
    if p > 0.30:
        return "consolidation"
    return "frontier" if p > 0.05 else "rare"


def sample_frontier(rng: random.Random, lanes, count: int, stats, excluded=()):
    """Draw without replacement from training-only history, platform first.

    Give empty buckets' shares to fresh problems. Revisit zero-hit IDs only
    after exhausting unseen examples in that lane. Never mutate the pool.
    """
    used = set(excluded)
    available = []
    for pool, weight in lanes:
        if weight <= 0:
            continue
        bins = {k: [] for k in (*FRONTIER_WEIGHTS, "unsolved")}
        for row in pool:
            pid = str(row["id"])
            if pid not in used:
                bins[bucket(stats.get(pid))].append(row)
        if any(bins.values()):
            available.append((bins, weight))
    result = []
    while len(result) < count and available:
        i = rng.choices(range(len(available)), [w for _, w in available])[0]
        bins = available[i][0]
        preferred = rng.choices(list(FRONTIER_WEIGHTS), list(FRONTIER_WEIGHTS.values()))[0]
        if not bins[preferred]:
            if bins["unseen"]:
                preferred = "unseen"
            elif bins["unsolved"] and preferred == "unseen":
                preferred = "unsolved"
            else:
                present = [k for k in FRONTIER_WEIGHTS if bins[k]]
                preferred = (rng.choices(present, [FRONTIER_WEIGHTS[k] for k in present])[0]
                             if present else "unsolved")
        rows = bins[preferred]
        j = rng.randrange(len(rows))
        rows[j], rows[-1] = rows[-1], rows[j]
        item = rows.pop()
        if not any(bins.values()):
            available.pop(i)
        pid = str(item["id"])
        if pid not in used:
            result.append(item)
            used.add(pid)
    if len(result) != count:
        raise ValueError("frontier requires enough distinct training IDs for one step including top-ups")
    return result


def validate_policy(args):
    if args.replay_groups and (args.curriculum_mode != "frontier" or args.min_informative_probs != 0):
        raise ValueError("--replay_groups requires frontier and --min_informative_probs 0")
    if args.budget_mix is None:
        return
    if args.advantage_mode != "dapo_centered" or not args.strict_pass_gate or not args.skip_all_pass:
        raise ValueError("--budget_mix requires dapo_centered, strict_pass_gate and skip_all_pass")
    if args.num_generations <= max(k for k, w in zip(BUDGETS, args.budget_mix) if w):
        raise ValueError("--budget_mix requires more generations than the largest active budget")
    if args.pass_len_bonus or args.length_norm_pos or args.overlong_penalty:
        raise ValueError("--budget_mix requires --pass_len_bonus 0 --length_norm_pos 0 --overlong_penalty 0")


def load_replay(path: Path, by_id, args, pool_digest):
    """Read fixed single-wave plans. Resolve IDs only against the filtered training pool."""
    result = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if "val_think" in row:
                continue
            step = row["step"]
            if type(step) is not int or step < 1 or step in result:
                raise ValueError(f"bad or duplicate replay step {step}")
            plan = row.get("group_plan", [])
            recorded = row.get("policy", {})
            if (len(plan) != args.problems_per_step or row.get("total_trajs") != len(plan) * args.num_generations
                    or recorded.get("min_informative_probs") != 0
                    or recorded.get("num_generations") != args.num_generations
                    or recorded.get("seed") != args.seed or recorded.get("pool_digest") != pool_digest):
                raise ValueError(f"replay size, G, pool or seed mismatch at step {step}")
            ids = set()
            for pid, thinking in plan:
                if pid not in by_id or pid in ids or type(thinking) is not bool:
                    raise ValueError(f"invalid training ID or mode in replay step {step}")
                ids.add(pid)
            result[step] = plan
    if not set(range(1, args.steps + 1)).issubset(result):
        raise ValueError("replay must cover every scheduled step")
    return result


def policy_config(args, plan, pool_digest):
    """JSON-safe identity for opt-in runs and exact plan replay on resume."""
    if args.curriculum_mode != "frontier" and args.budget_mix is None:
        return None
    keys = ("seed", "curriculum_mode", "advantage_mode", "platform_balance", "num_generations",
            "problems_per_step", "min_informative_probs", "max_oversample_waves", "think_ratio",
            "pass_len_bonus", "length_norm_pos", "length_norm_neg", "overlong_penalty", "neg_ratio",
            "strict_pass_gate", "skip_all_pass", "per_problem_norm", "mask_truncated_nonloop",
            "difficulties", "max_total_len", "max_new_tokens")
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() if plan else None
    return {**{k: getattr(args, k) for k in keys}, "budget_mix": list(args.budget_mix or ()),
            "pool_digest": pool_digest, "plan_sha256": plan_hash}


def check_resume_policy(meta, current):
    if meta.get("policy") != current:
        raise ValueError("RLVR sampling or budget settings changed on resume. Restore them or start a new run.")


def prepare_policy(args, pool):
    if args.curriculum_mode != "frontier" and args.budget_mix is None:
        return {}, {}, None
    by_id = {str(r["id"]): r for r in pool}
    if len(by_id) != len(pool) or any(r["id"] is None or not str(r["id"]).strip() for r in pool):
        raise ValueError("expected unique, nonempty training IDs")
    waves = 1 + (max(0, args.max_oversample_waves) if args.min_informative_probs > 0 else 0)
    if args.curriculum_mode == "frontier" and len(pool) < args.problems_per_step * waves:
        raise ValueError("too few distinct training IDs for the requested frontier waves")
    with args.train_data.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    plan = load_replay(args.replay_groups, by_id, args, digest) if args.replay_groups else {}
    return by_id, plan, policy_config(args, plan, digest)


def rollout_summary(rollout_meta, gens, scored, history_bins, metrics, closing_ids):
    # Use generated IDs, not re-tokenized code. A missing delimiter is never a zero-length thought.
    thoughts, mh_thoughts = [], []
    missing = 0
    for (_, c, _), verdict, (_, prob, thinking) in zip(gens, scored, rollout_meta, strict=True):
        if not (thinking and verdict["passed"]):
            continue
        if len(closing_ids) != 1 or closing_ids[0] not in c:
            missing += 1
            continue
        length = c.index(closing_ids[0])
        thoughts.append(length)
        if prob.get("difficulty") in ("medium", "hard"):
            mh_thoughts.append(length)
    return {
        "selection_counts": dict(Counter(history_bins)),
        "thinking_passes": len(thoughts) + missing,
        "unmeasured_thinking_passes": missing,
        "median_pass_think_tokens": median(thoughts) if thoughts else None,
        "median_mh_pass_think_tokens": median(mh_thoughts) if mh_thoughts else None,
        "mh_measured_passes": len(mh_thoughts),
        "mh_thinking_passes_gt4096": sum(n > 4096 for n in mh_thoughts),
        "unclosed_or_no_code": sum(x["status"] in ("unclosed_think", "no_code") for x in scored),
        "timeouts": sum(x["status"] == "timeout" for x in scored),
        **metrics,
    }

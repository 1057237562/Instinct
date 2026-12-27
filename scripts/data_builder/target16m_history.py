"""Conservative failure evidence from historical V3 RLVR draws, never evaluation items.
Reproduce the RNG stream of sample_rlvr_batch. Allow any MGPO weight for previously
possible picks. Only record certain draws when even ALL unsaved passes cannot make
that problem an all-pass group. Require every recorded positive to be reachable.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import orjson

ROOT = Path("dataset/instinctv3_target16m_s19")
RUNS = [
    ("rlvr_v2_stage3a", 2, 21, 24),
    ("rlvr_v2_stage3b", 2, 22, 16),
    ("rlvr_v3_stage4a", 2, 24, 16),
    ("rlvr_v3_stage4c_v1", 2, 26, 16),
    ("rlvr_v3_stage4c_v2", 3, 29, 16),
    ("instinctv3_rlvr_v4_m10", 3, 27, 16),
    ("instinctv3_rlvr_fp32_s4c", 3, 30, 16),
]


def rows(path):
    with path.open("rb") as f:
        yield from map(orjson.loads, f)


def replay(name, version, seed, size, problems):
    if name.startswith("instinct"):
        traces = ROOT / "evidence" / (name + ".jsonl")
        metrics = traces.with_suffix(".metrics")
    else:
        folder = Path("eval") / (name + "_backup")
        traces = folder / "verified_passing_traces.jsonl"
        metrics = folder / "rlvr_metrics.jsonl"
    positives = defaultdict(Counter)
    for row in rows(traces):
        positives[row["step"]][row["problem_id"]] += 1
    pool = [r for r in problems if seed != 22 or r["difficulty"] != "easy"]
    lanes = [
        [r["id"] for r in pool if r["is_fn_call"] or r["platform"] == "leetcode"],
        [r["id"] for r in pool if not r["is_fn_call"] and r["platform"] == "atcoder"],
        [r["id"] for r in pool if not r["is_fn_call"] and r["platform"] != "atcoder"],
    ]
    rng = random.Random(20261200 + seed)
    seen = set()
    result = {}
    n = saved = 0
    for m in rows(metrics):
        if "sampled_probs" not in m:
            continue
        n += 1
        assert m["step"] == n and m["sampled_probs"] * 8 == m["total_trajs"]
        assert m["sampled_probs"] % size == 0
        sure, maybe = Counter(), set()
        for _ in range(m["sampled_probs"] // size):
            possible, certain = set(), set()
            for i in range(size):
                u = rng.random()
                candidates = rng.sample(lanes[int(u > .35) + int(u > .65)], 8)
                draw = rng.random()
                # Unknown previous weights lie in [.05,1.25], possible duplicates
                # can drop to zero. If the entire tournament could be duplicates,
                # allow the sampler's fallback to all candidates.
                if all(q in possible for q in candidates):
                    options = candidates
                else:
                    low = [0 if q in possible else .05 if q in seen else 1 for q in candidates]
                    high = [0 if q in certain else 1.25 if q in seen else 1 for q in candidates]
                    options = [q for j,q in enumerate(candidates) if high[j] and
                        sum(low[:j]) * (1-draw) <= draw * sum(high[j:]) and
                        sum(high[:j+1]) * (1-draw) >= draw * sum(low[j+1:])]
                assert options
                possible.update(options)
                if len(options) == 1:
                    certain.add(options[0])
                    sure[options[0]] += 1
            seen.update(possible)
            maybe.update(possible)
            for _ in range(size):
                rng.random()
        hits = positives[n]
        saved += sum(hits.values())
        if saved != m["verified_saved"] or not set(hits).issubset(maybe):
            raise ValueError((name,n,saved,m["verified_saved"],len(set(hits)-maybe)))
        missing = round(m["pass_rate"] * m["total_trajs"]) - sum(hits.values())
        assert missing >= 0
        for q, count in sure.items():
            if hits[q]+missing < 8*count:
                info = dict(run=name,step=n,minimum_attempts=8*count,
                            clean_passes=hits[q],max_passes=hits[q]+missing)
                if q not in result or result[q]["max_passes"] > info["max_passes"]:
                    result[q] = info
    print(name, n, saved, len(result), flush=True)
    return result


def opd(seed, ids, traces, log):
    rng = random.Random(20261200 + seed)
    saved = defaultdict(Counter)
    for r in rows(traces):
        saved[r["step"]][r["problem_id"]] += 1
    result = {}
    steps = 0
    for m in rows(log):
        if "pass_rate" not in m:
            continue
        steps += 1
        assert m["step"] == steps
        hits = saved[steps]
        chosen = [rng.choice(ids) for _ in range(8)]
        for _ in chosen:
            rng.random()
        assert set(hits).issubset(chosen)
        # The historical scoring denominator can be <32. Bound both
        # unscored attempts and passes removed by the repetition filter.
        possible = [(n,k) for n in range(1,33) for k in range(sum(hits.values()),n+1)
                    if abs(k/n-m["pass_rate"]) < .000051]
        if not possible:
            continue
        extra = max(32-n+k for n,k in possible)-sum(hits.values())
        for q,count in Counter(chosen).items():
            if hits[q]+extra < 4*count:
                result[q] = dict(run=traces.parent.name+str(seed),step=steps,
                                 minimum_attempts=4*count,clean_passes=hits[q],
                                 max_passes=hits[q]+extra)
    assert max(saved)<=steps
    print("OPD",seed,steps,len(result))
    return result


def main():
    pools = {v: list(rows(Path(f"dataset/instinctv3_rlvr_v{v}/code_train.jsonl"))) for v in [2,3]}
    evidence = {}
    ids = [r["id"] for r in rows(Path("dataset/instinctv3_rlvr_v3/code_train_opd_medhard_v3.jsonl"))]
    cycle = Path("eval/opd_v2_cycle2_backup")
    evidence.update(opd(31,ids,cycle/"verified_passing_traces.jsonl",cycle/"opd_metrics.jsonl"))
    f = ROOT/"evidence/opd_fp32_p2b.jsonl"
    evidence.update(opd(32,ids,f,f.with_suffix(".metrics")))
    for args in RUNS:
        evidence.update(replay(*args, pools[args[1]]))
    recorded = json.loads((ROOT/"evidence/recorded.json").read_text(encoding="utf8"))
    assert sum(n for n,k in recorded["problem_counts"].values()) == 32*recorded["step"]
    for q,(n,k) in recorded["problem_counts"].items():
        if k<n:
            evidence[q]=dict(run="p2c_checkpoint",through_step=recorded["step"],
                             attempts=n,passes=k)
    # IDs transferred from V2 must still represent the exact training prompt.
    prompts={r["id"]:r["user_prompt"] for r in pools[3]}
    for r in pools[2]:
        if r["id"] in evidence and r["id"] in prompts:
            assert r["user_prompt"]==prompts[r["id"]]
    print("Total problems", len(evidence))
    (ROOT/"failures.json").write_text(json.dumps(evidence,sort_keys=True,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()


"""Evaluate all preserved Base / CPT checkpoints on HumanEval & MBPP/MBPP+ (greedy T=0 + sampled pass@5).

Uses exact `eval_base_suite.py` / `eval_humaneval.py` / `eval_mbpp_wasi.py` prompts,
sanitizers, BF16 KV batching (`eval_batch.generate_batches`), and WASI / official
functional graders, with pipelined CPU grading overlapped behind GPU generation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

# Windows DLL order: datasets before torch
import datasets  # noqa: F401
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for _wasi_deps in (REPO_ROOT / "dataset/eval_runtime/wasi_deps", REPO_ROOT / "tmp/humaneval_wasi_deps"):
    if _wasi_deps.is_dir():
        if str(_wasi_deps) not in sys.path:
            sys.path.insert(0, str(_wasi_deps))
        break
if not os.environ.get("WASI_PYTHON_CACHE", "").strip() and os.environ.get("WASI_USE_DEFAULT_CACHE") != "1":
    _wasi_cache = REPO_ROOT / "dataset/eval_runtime/wasi_cache"
    _wasi_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WASI_PYTHON_CACHE", str(_wasi_cache))

import eval_batch
import eval_humaneval
import eval_llm
from model.inference_runtime import release_unfused_eval_projections
from scripts import eval_base_suite, eval_mbpp_wasi


DEFAULT_CHECKPOINTS: list[tuple[str, str, str]] = [
    ("stage1_wsd_stable_ckpt5", "Stage 1 WSD Stable ckpt5", "out/pretrain_v3_wsd_stable_ckpt5_1536.pth"),
    ("stage2_decay_732k", "Stage 2 16K Decay (732k)", "out/pretrain_v3_wsd_decay_16k_v2_step732376_1536.pth"),
    ("cpt_v3_verified_3b_final", "CPT v3 Verified 3B Final", "out/pretrain_v3_cpt_v3_verified_3b_final_1536.pth"),
    ("cpt_v3_verified_3b_soup_w4", "CPT v3 Verified 3B Soup w4", "out/instinct_v3_cpt_v3_verified_3b_soup_w4.pth"),
    ("cpt_v4_ultracode_final", "CPT v4 UltraCode Final", "out/pretrain_v3_cpt_v4_ultracode_final_step244155_1536.pth"),
    ("cpt_v5_rebalance_m12", "CPT v5 Rebalance m12 (21k)", "out/cpt_v5_milestones/pretrain_v3_cpt_v5_rebalance_m12_step21000_1536.pth"),
    ("cpt_v6_l3cot_m08", "CPT v6-L3CoT m08 (3k)", "out/cpt_v6_l3cot_milestones/pretrain_v3_cpt_v6_l3cot_m08_step3000_1536.pth"),
    ("cpt_v6_l3cot_v2_m10", "CPT v6-L3CoT v2 m10 (3k)", "out/cpt_v6_l3cot_v2_milestones/pretrain_v3_cpt_v6_l3cot_v2_m10_step3000_1536.pth"),
    ("cpt_v6_l3cot_v2_m20", "CPT v6-L3CoT v2 m20 (6k)", "out/cpt_v6_l3cot_v2_milestones/pretrain_v3_cpt_v6_l3cot_v2_m20_step6000_1536.pth"),
    ("cpt_v6_l3cot_v2_m30", "CPT v6-L3CoT v2 m30 (9k)", "out/cpt_v6_l3cot_v2_milestones/pretrain_v3_cpt_v6_l3cot_v2_m30_step9000_1536.pth"),
    ("cpt_v6_l3cot_v2_m39", "CPT v6-L3CoT v2 m39 (15k)", "out/cpt_v6_l3cot_v2_milestones/pretrain_v3_cpt_v6_l3cot_v2_m39_step15000_1536.pth"),
    ("cpt_m10_pilot_s1002", "CPT m10 Pilot step 1002", "out/cpt_m10_pilot/pilot_step1002_1536.pth"),
    ("cpt_m10_pilot_s2004", "CPT m10 Pilot step 2004", "out/cpt_m10_pilot/pilot_step2004_1536.pth"),
    ("cpt_m10_pilot_s3000", "CPT m10 Pilot step 3000", "out/cpt_m10_pilot/pilot_step3000_1536.pth"),
]


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def _summarize_pass_k(task_ids: list[str], pass_counts: Counter[str], n: int, ks: tuple[int, ...]) -> dict:
    n_tasks = len(task_ids)
    out = {
        "tasks": n_tasks,
        "samples_per_task": n,
        "total_samples": n_tasks * n,
        "passed_samples": int(sum(pass_counts[t] for t in task_ids)),
        "tasks_passed_any": int(sum(1 for t in task_ids if pass_counts[t] > 0)),
    }
    for k in ks:
        if k <= n:
            out[f"pass@{k}"] = round(
                sum(estimate_pass_at_k(n, int(pass_counts[t]), k) for t in task_ids) / max(n_tasks, 1),
                6,
            )
    hist = Counter(int(pass_counts[t]) for t in task_ids)
    out["solved_histogram"] = {str(i): int(hist.get(i, 0)) for i in range(n + 1)}
    return out


def run_humaneval(
    model,
    tokenizer,
    base_args,
    problems: dict[str, dict],
    out_dir: Path,
    *,
    num_samples: int,
    temperature: float,
    top_p: float,
    seed: int,
    batch_size: int,
    workers: int,
    timeout: float = 3.0,
) -> dict:
    t0 = time.monotonic()
    tag = "he_greedy" if num_samples == 1 and temperature == 0.0 else f"he_n{num_samples}_t{temperature}"
    jobs = []
    for idx, (tid, prob) in enumerate(problems.items()):
        for s in range(num_samples):
            jobs.append({
                "task_id": tid,
                "sample": s,
                "text": prob["prompt"],
                "entry_point": prob["entry_point"],
                "index": idx * num_samples + s,
            })

    gen_args = argparse.Namespace(**vars(base_args))
    gen_args.temperature = float(temperature)
    gen_args.top_p = float(top_p) if temperature > 0.0 else 1.0
    gen_args.max_new_tokens = 512

    results: list[dict] = []
    futures = []

    def _grade(row: dict) -> dict:
        diag = eval_humaneval.check_sample(problems[row["task_id"]], row["completion"], timeout, details=True)
        return {
            "task_id": row["task_id"],
            "sample": row["sample"],
            "passed": bool(diag["result"] == "passed"),
            "result": diag["result"],
            "generated_tokens": row["generated_tokens"],
        }

    raw_rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job, response, tok_count in eval_batch.generate_batches(gen_args, model, tokenizer, jobs, batch_size, seed):
            comp = eval_humaneval.extract_completion(
                response, problems[job["task_id"]]["prompt"], "base", entry_point=job["entry_point"]
            )
            row = {
                "task_id": job["task_id"],
                "sample": job["sample"],
                "completion": comp,
                "generated_tokens": tok_count,
            }
            raw_rows.append(row)
            futures.append(pool.submit(_grade, row))
        gen_s = time.monotonic() - t0
        for f in futures:
            results.append(f.result())
    total_s = time.monotonic() - t0

    assert len(results) == len(jobs), f"{tag}: expected {len(jobs)} results, got {len(results)}"
    (out_dir / f"{tag}_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8"
    )
    pass_counts: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    for r in results:
        outcomes[r["result"]] += 1
        if r["passed"]:
            pass_counts[r["task_id"]] += 1

    # Diversity sanity check for sampled mode
    distinct_ratio = None
    if num_samples > 1:
        by_t: dict[str, set[str]] = {}
        for row in raw_rows:
            by_t.setdefault(row["task_id"], set()).add(row["completion"])
        distinct_ratio = round(sum(len(v) for v in by_t.values()) / max(len(raw_rows), 1), 4)

    ks = (1,) if num_samples == 1 else (1, num_samples)
    summary = _summarize_pass_k(list(problems.keys()), pass_counts, num_samples, ks)
    summary.update({
        "temperature": temperature,
        "top_p": top_p if temperature > 0.0 else 1.0,
        "seed": seed,
        "max_new_tokens": 512,
        "outcomes": dict(outcomes),
        "distinct_completion_ratio": distinct_ratio,
        "gen_seconds": round(gen_s, 1),
        "total_seconds": round(total_s, 1),
    })
    print(
        f"  [{tag}] pass@1={summary['pass@1']*100:.2f}%"
        + (f" pass@{num_samples}={summary[f'pass@{num_samples}']*100:.2f}% (distinct={distinct_ratio:.2f})" if num_samples > 1 else "")
        + f" [{total_s:.1f}s]",
        flush=True,
    )
    return summary


def run_mbpp(
    model,
    tokenizer,
    base_args,
    tasks: dict[str, dict],
    references: dict[str, dict],
    sanitize,
    judge: str,
    out_dir: Path,
    *,
    num_samples: int,
    temperature: float,
    top_p: float,
    seed: int,
    batch_size: int,
    workers: int,
    max_new_tokens: int = 384,
) -> dict:
    t0 = time.monotonic()
    tag = "mbpp_greedy" if num_samples == 1 and temperature == 0.0 else f"mbpp_n{num_samples}_t{temperature}"
    jobs = []
    for idx, (key, prob) in enumerate(tasks.items()):
        for s in range(num_samples):
            jobs.append({
                "task_id": key,
                "sample": s,
                "text": prob["prompt"],
                "raw_prompt": prob["prompt"],
                "entry_point": prob["entry_point"],
                "index": idx * num_samples + s,
            })

    gen_args = argparse.Namespace(**vars(base_args))
    gen_args.temperature = float(temperature)
    gen_args.top_p = float(top_p) if temperature > 0.0 else 1.0
    gen_args.max_new_tokens = int(max_new_tokens)

    results: list[dict] = []
    futures = []
    raw_comps: list[tuple[str, str]] = []

    def _grade(row: dict) -> dict:
        key = row["task_id"]
        prob = tasks[key]
        cleaned = eval_base_suite.strip_markdown_unit_tests(row["raw_response"])
        solution = sanitize(cleaned, entrypoint=prob["entry_point"])
        grades = eval_mbpp_wasi.grade_mbpp_solution(prob, solution, references[key], judge)
        return {
            "task_id": key,
            "sample": row["sample"],
            "base": grades["base"]["result"],
            "plus": grades["plus"]["result"],
            "base_passed": bool(grades["base"]["result"] == "passed"),
            "plus_passed": bool(grades["plus"]["result"] == "passed"),
            "generated_tokens": row["generated_tokens"],
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job, response, tok_count in eval_batch.generate_batches(gen_args, model, tokenizer, jobs, batch_size, seed):
            row = {
                "task_id": job["task_id"],
                "sample": job["sample"],
                "raw_response": job["raw_prompt"] + response,
                "generated_tokens": tok_count,
            }
            raw_comps.append((job["task_id"], response))
            futures.append(pool.submit(_grade, row))
        gen_s = time.monotonic() - t0
        for f in futures:
            results.append(f.result())
    total_s = time.monotonic() - t0

    assert len(results) == len(jobs), f"{tag}: expected {len(jobs)} results, got {len(results)}"
    (out_dir / f"{tag}_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8"
    )
    base_counts: Counter[str] = Counter()
    plus_counts: Counter[str] = Counter()
    for r in results:
        if r["base_passed"]:
            base_counts[r["task_id"]] += 1
        if r["plus_passed"]:
            plus_counts[r["task_id"]] += 1

    distinct_ratio = None
    if num_samples > 1:
        by_t: dict[str, set[str]] = {}
        for tid, comp in raw_comps:
            by_t.setdefault(tid, set()).add(comp)
        distinct_ratio = round(sum(len(v) for v in by_t.values()) / max(len(raw_comps), 1), 4)

    ks = (1,) if num_samples == 1 else (1, num_samples)
    tids = list(tasks.keys())
    base_sum = _summarize_pass_k(tids, base_counts, num_samples, ks)
    plus_sum = _summarize_pass_k(tids, plus_counts, num_samples, ks)
    summary = {
        "temperature": temperature,
        "top_p": top_p if temperature > 0.0 else 1.0,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "distinct_completion_ratio": distinct_ratio,
        "gen_seconds": round(gen_s, 1),
        "total_seconds": round(total_s, 1),
        "mbpp": base_sum,
        "mbpp_plus": plus_sum,
    }
    print(
        f"  [{tag}] MBPP p@1={base_sum['pass@1']*100:.2f}%"
        + (f" p@{num_samples}={base_sum[f'pass@{num_samples}']*100:.2f}%" if num_samples > 1 else "")
        + f" | MBPP+ p@1={plus_sum['pass@1']*100:.2f}%"
        + (f" p@{num_samples}={plus_sum[f'pass@{num_samples}']*100:.2f}% (distinct={distinct_ratio:.2f})" if num_samples > 1 else "")
        + f" [{total_s:.1f}s]",
        flush=True,
    )
    return summary


def _clear_static_decode_states(model) -> None:
    if hasattr(model, "_decode_states"):
        model._decode_states.clear()
    if hasattr(model, "_decode_states_batched"):
        model._decode_states_batched.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", default="eval/cpt_pass5_audit")
    p.add_argument("--tokenizer", default="model_v3")
    p.add_argument("--greedy_batch_size", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--num_samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", default="", help="Optional comma-separated subset of checkpoint tags to run")
    p.add_argument("--force", action="store_true", help="Re-run even if matching summary.json exists")
    args = p.parse_args()

    out_root = REPO_ROOT / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    print("[Init] Loading HumanEval (164) & EvalPlus MBPP/MBPP+ v0.2.0 (378) once...", flush=True)
    he_problems = eval_humaneval.load_problems()
    mbpp_tasks = eval_mbpp_wasi.load_mbpp_plus_problems()
    mbpp_refs = eval_mbpp_wasi.load_mbpp_references()
    sanitize, common, _ = eval_mbpp_wasi.load_official_evalplus_code()
    mbpp_judge = "\n".join((eval_mbpp_wasi.GUEST_IMPORTS, common, eval_mbpp_wasi.CHECK_BODY))
    print(f"[Init] Ready: HumanEval={len(he_problems)} tasks, MBPP/MBPP+={len(mbpp_tasks)} tasks.", flush=True)

    all_summaries: list[dict] = []
    for tag, label, rel_pth in DEFAULT_CHECKPOINTS:
        if only_set and tag not in only_set:
            continue
        pth = REPO_ROOT / rel_pth
        cfg = pth.with_suffix(".json")
        if not pth.is_file() or not cfg.is_file():
            print(f"[SKIP] Missing {pth} or {cfg}", flush=True)
            continue

        ckpt_sha = sha256_file(pth)
        ckpt_dir = out_root / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sum_path = ckpt_dir / "summary.json"
        if not args.force and sum_path.is_file():
            try:
                existing = json.loads(sum_path.read_text(encoding="utf-8"))
                if (
                    existing.get("checkpoint_sha256") == ckpt_sha
                    and existing.get("num_samples") == args.num_samples
                    and existing.get("temperature") == args.temperature
                ):
                    print(f"[REUSE] {tag} ({ckpt_sha[:12]})", flush=True)
                    all_summaries.append(existing)
                    continue
            except Exception:
                pass

        print(f"\n==================== [{tag}] {label} ====================", flush=True)
        t_ckpt = time.monotonic()
        init_args = eval_llm.build_parser().parse_args([
            "--load_from", str(REPO_ROOT / args.tokenizer),
            "--checkpoint_path", str(pth),
            "--config_path", str(cfg),
            "--device", "cuda",
            "--inference_compile", "auto",
        ])
        model, tokenizer = eval_llm.init_model(init_args)
        freed = release_unfused_eval_projections(model)
        if freed:
            print(f"  [Model] Released {freed / 2**30:.2f} GiB unfused weights", flush=True)

        he_greedy = run_humaneval(
            model, tokenizer, init_args, he_problems, ckpt_dir,
            num_samples=1, temperature=0.0, top_p=1.0, seed=args.seed,
            batch_size=args.greedy_batch_size, workers=args.workers,
        )
        _clear_static_decode_states(model)
        he_passk = run_humaneval(
            model, tokenizer, init_args, he_problems, ckpt_dir,
            num_samples=args.num_samples, temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            batch_size=args.batch_size, workers=args.workers,
        )
        _clear_static_decode_states(model)
        mbpp_greedy = run_mbpp(
            model, tokenizer, init_args, mbpp_tasks, mbpp_refs, sanitize, mbpp_judge, ckpt_dir,
            num_samples=1, temperature=0.0, top_p=1.0, seed=args.seed,
            batch_size=args.greedy_batch_size, workers=args.workers,
        )
        _clear_static_decode_states(model)
        mbpp_passk = run_mbpp(
            model, tokenizer, init_args, mbpp_tasks, mbpp_refs, sanitize, mbpp_judge, ckpt_dir,
            num_samples=args.num_samples, temperature=args.temperature, top_p=args.top_p, seed=args.seed,
            batch_size=args.batch_size, workers=args.workers,
        )
        _clear_static_decode_states(model)

        record = {
            "tag": tag,
            "label": label,
            "checkpoint": rel_pth,
            "checkpoint_sha256": ckpt_sha,
            "config_sha256": sha256_file(cfg),
            "gpu": torch.cuda.get_device_name(),
            "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
            "num_samples": args.num_samples,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "elapsed_seconds": round(time.monotonic() - t_ckpt, 1),
            "humaneval_greedy": he_greedy,
            "humaneval_sampled": he_passk,
            "mbpp_greedy": mbpp_greedy,
            "mbpp_sampled": mbpp_passk,
        }
        sum_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        all_summaries.append(record)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    (out_root / "all_summaries.json").write_text(json.dumps(all_summaries, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Evaluated {len(all_summaries)} checkpoints -> {out_root / 'all_summaries.json'}", flush=True)


if __name__ == "__main__":
    main()

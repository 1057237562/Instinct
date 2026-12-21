#!/usr/bin/env python3
"""Resumable On-Policy Hint-Guided Self-Distillation (SDPO) harvester for Hard/Medium RLVR problems.

Uses the local GPU (PersistentPagedRolloutEngine) to generate on-policy <think>...</think> + Python
derivations guided by each problem's verified `ref_solution` (strictly from the decontaminated RLVR
train pool), verifies 100% test pass via `scripts.wasi_lcb_judge`, filters out any hint leakage or
repetitive CoT, and writes clean `(pure_problem -> verified_on_policy_trace)` JSONL records with the
hint completely stripped.

Graceful stop: create `<out_dir>/.stop_request` to exit cleanly after the current chunk.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer

from model.inference_runtime import optimize_inference
from model.model_instinct import InstinctConfig, InstinctForCausalLM
from model.mxfp8_cache import PersistentPagedRolloutEngine
from scripts.data_builder.audit_sdpo_traces import audit_one as audit_sdpo_anticopy
from scripts.wasi_lcb_judge import judge_code_wasi, score_trajectory, unique_5gram_ratio

LEAK_RE = re.compile(
    r"(?:\b(?:reference solution|reference code|reference implementation|study_reference|"
    r"provided solution|provided code|provided implementation|given solution|given code|"
    r"from the hint|the hint|above solution|above code|above implementation|code above|"
    r"sample solution|working solution provided|solution provided|from the reference|"
    r"in the reference|the reference uses|reference uses|as shown in the reference)\b)",
    re.I,
)
HESIT_RE = re.compile(
    r"\b(?:wait|hmm|hold on|let me reconsider|actually|wait a second|wait a minute|"
    r"let's double check|oh wait|no wait|let me re-?read|mistake|contradiction|confused)\b",
    re.I,
)


def make_hint_prompt(tokenizer, problem: dict) -> str:
    ref = (problem.get("ref_solution") or "").strip()
    user_with_hint = (
        f"{problem['user_prompt']}\n\n"
        f"<study_reference>\n"
        f"Below is a working implementation for you to understand the core algorithmic idea:\n"
        f"```python\n{ref}\n```\n"
        f"</study_reference>\n\n"
        f"Instructions:\n"
        f"1. Inside your thinking process, reason deeply from first principles: analyze constraints and why naive approaches fail, derive the key observation/invariant or DP transition, trace through a concrete small example, check tricky edge cases, and state exact time/space complexity.\n"
        f"2. Write a completely fresh, independent Python implementation from scratch using your own clean structure and variable names — do NOT copy or paraphrase the code above, and do NOT write boilerplate summaries.\n"
        f"3. NEVER mention, refer to, or allude to any reference, hint, snippet, or provided code anywhere in your thinking or final answer."
    )
    messages = [
        {"role": "system", "content": problem["system_prompt"]},
        {"role": "user", "content": user_with_hint},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, open_thinking=True
    )


def tail_u5(text: str, tail_words: int = 300) -> float:
    toks = text.split()
    if len(toks) <= tail_words:
        return unique_5gram_ratio(text)
    return unique_5gram_ratio(" ".join(toks[-tail_words:]))


def validate_sdpo_trace(outcome: dict, text: str, ref_solution: str = "") -> tuple[bool, str, dict]:
    if not outcome.get("passed"):
        return False, str(outcome.get("status", "failed")), {}
    th = (outcome.get("thought") or "").strip()
    code = (outcome.get("code") or "").strip()
    if len(th) < 1200:
        return False, "think_too_short", {}
    if len(code) < 30:
        return False, "code_too_short", {}
    if LEAK_RE.search(text):
        return False, "hint_leak", {}
    try:
        ast.parse(code)
    except Exception:
        return False, "ast_fail", {}
    u5 = unique_5gram_ratio(th)
    if u5 < 0.86:
        return False, "low_u5", {}
    tu5 = tail_u5(th, 300)
    if tu5 < 0.85:
        return False, "low_tail_u5", {}
    hesit = len(HESIT_RE.findall(th)) / max(0.25, len(th) / 1000.0)
    if hesit > 1.75:
        return False, "high_hesit", {}
    ok_ac, ac_reasons, ac_m = audit_sdpo_anticopy(th, code, ref_solution)
    if not ok_ac:
        return False, f"anticopy:{ac_reasons[0]}", ac_m
    return True, "clean_sdpo", {
        "u5": round(u5, 4),
        "tail_u5": round(tu5, 4),
        "hesit_per_1kch": round(hesit, 3),
        "think_chars": len(th),
        "code_chars": len(code),
        "code_sim": ac_m["code_sim"],
        "anon_ast_sim": ac_m["anon_ast_sim"],
        "deriv_hits": ac_m["deriv_hits"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "out/rlvr_v2_stage3a/instinctv3_rlvr_v2_stage3a_step00050.pth"))
    ap.add_argument("--config", default=str(ROOT / "out/rlvr_v2_stage3a/instinctv3_rlvr_v2_stage3a_step00050.json"))
    ap.add_argument("--tokenizer", default=str(ROOT / "model_v3"))
    ap.add_argument("--data", default=str(ROOT / "dataset/instinctv3_rlvr_v2/code_train.jsonl"))
    ap.add_argument("--out_dir", default=str(ROOT / "dataset/instinctv3_sdpo_v1"))
    ap.add_argument("--traces_file", default="sdpo_audited_clean.jsonl")
    ap.add_argument("--difficulties", default="hard,medium")
    ap.add_argument("--g_hard", type=int, default=3)
    ap.add_argument("--g_medium", type=int, default=2)
    ap.add_argument("--g_other", type=int, default=2)
    ap.add_argument("--chunk_probs", type=int, default=48)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--max_new_tokens", type=int, default=5120)
    ap.add_argument("--max_prompt_chars", type=int, default=6500)
    ap.add_argument("--kv_budget_gb", type=float, default=6.5)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--wasi_workers", type=int, default=16)
    ap.add_argument("--max_keep_per_prob", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_path = out_dir / args.traces_file
    done_path = out_dir / "done_ids.txt"
    stop_path = out_dir / ".stop_request"
    stats_path = out_dir / "sdpo_audited_stats.json"

    done_ids: set[str] = set()
    if done_path.exists():
        for ln in done_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(ln.strip())

    diff_order = [d.strip().lower() for d in args.difficulties.split(",") if d.strip()]
    buckets: dict[str, list[dict]] = {d: [] for d in diff_order}
    skipped_done = 0
    skipped_noref = 0
    skipped_long = 0
    with Path(args.data).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d = str(r.get("difficulty", "unknown")).lower()
            if d not in buckets:
                continue
            pid = str(r.get("id", ""))
            if pid in done_ids:
                skipped_done += 1
                continue
            ref = (r.get("ref_solution") or "").strip()
            if not ref:
                skipped_noref += 1
                continue
            if len(r.get("user_prompt", "")) + len(ref) > args.max_prompt_chars:
                skipped_long += 1
                continue
            buckets[d].append(r)

    rng = random.Random(args.seed)
    queue: list[tuple[dict, int]] = []
    for d in diff_order:
        rng.shuffle(buckets[d])
        g = args.g_hard if d == "hard" else (args.g_medium if d == "medium" else args.g_other)
        for p in buckets[d]:
            queue.append((p, g))

    print(
        f"[SDPO] Queue={len(queue)} ({', '.join(f'{d}:{len(buckets[d])}' for d in diff_order)}) "
        f"| resumed_done={skipped_done} skipped_noref={skipped_noref} skipped_long={skipped_long}",
        flush=True,
    )
    if not queue:
        print("[SDPO] Nothing left to process.", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    cfg = InstinctConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
    model = InstinctForCausalLM(cfg)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    optimize_inference(model, "auto")

    engine = PersistentPagedRolloutEngine(
        model,
        tokenizer,
        context=args.context,
        batch_size=args.batch_size,
        check_interval=16,
        kv_budget_gb=args.kv_budget_gb,
        verbose=True,
    )

    judge_code_wasi(queue[0][0], queue[0][0]["ref_solution"], timeout_s=3)
    pool = ProcessPoolExecutor(max_workers=args.wasi_workers)

    total_processed = 0
    total_solved_probs = 0
    total_saved_traces = 0
    by_diff_stats: dict[str, dict[str, int]] = {
        d: {"processed": 0, "solved_probs": 0, "saved_traces": 0, "leaks": 0}
        for d in diff_order
    }
    t_start = time.perf_counter()

    try:
        idx = 0
        chunk_idx = 0
        while idx < len(queue):
            if stop_path.exists():
                print(f"[SDPO] Stop request detected at {stop_path}; exiting cleanly after {total_processed} problems.", flush=True)
                break
            chunk = queue[idx : idx + args.chunk_probs]
            idx += len(chunk)
            chunk_idx += 1

            t0 = time.perf_counter()
            prompts: list[str] = []
            meta_map: list[tuple[int, dict]] = []
            for ci, (p, g) in enumerate(chunk):
                pr = make_hint_prompt(tokenizer, p)
                for _ in range(g):
                    prompts.append(pr)
                    meta_map.append((ci, p))

            futs = [None] * len(prompts)
            texts = [None] * len(prompts)

            def _on_done(k, item):
                _, comp, cap = item
                txt = tokenizer.decode(comp, skip_special_tokens=True)
                texts[k] = txt
                futs[k] = pool.submit(score_trajectory, meta_map[k][1], txt, True, cap, 3)

            gens = engine.generate_tokens(
                prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=0,
                seed=args.seed + chunk_idx * 97,
                on_complete=_on_done,
            )
            outcomes = [f.result() for f in futs]

            # Group by problem within chunk, keep up to max_keep_per_prob cleanest verified traces
            per_ci: dict[int, list[tuple[dict, str, dict]]] = {}
            chunk_leaks = 0
            for k, (ci, p) in enumerate(meta_map):
                o = outcomes[k]
                ok, rsn, qm = validate_sdpo_trace(o, texts[k], (p.get("ref_solution") or "").strip())
                if rsn == "hint_leak":
                    chunk_leaks += 1
                    by_diff_stats[str(p.get("difficulty", "unknown")).lower()]["leaks"] += 1
                if ok:
                    per_ci.setdefault(ci, []).append((o, texts[k], qm))

            chunk_solved = 0
            chunk_saved = 0
            with traces_path.open("a", encoding="utf-8") as tf, done_path.open("a", encoding="utf-8") as df:
                for ci, (p, _) in enumerate(chunk):
                    d = str(p.get("difficulty", "unknown")).lower()
                    pid = str(p.get("id", ""))
                    by_diff_stats[d]["processed"] += 1
                    total_processed += 1
                    df.write(pid + "\n")
                    cands = per_ci.get(ci, [])
                    if cands:
                        # Prefer highest u5, lowest hesit, moderate crisp length
                        cands.sort(key=lambda x: (-x[2]["u5"], x[2]["hesit_per_1kch"], x[2]["think_chars"]))
                        kept = cands[: args.max_keep_per_prob]
                        chunk_solved += 1
                        total_solved_probs += 1
                        by_diff_stats[d]["solved_probs"] += 1
                        for o, txt, qm in kept:
                            rec = {
                                "id": pid,
                                "platform": p.get("platform", "unknown"),
                                "difficulty": d,
                                "is_fn_call": bool(p.get("is_fn_call", False)),
                                "source": f"sdpo_onpolicy:{d}:{p.get('platform', 'unknown')}",
                                "conversations": [
                                    {"role": "system", "content": p["system_prompt"]},
                                    {"role": "user", "content": p["user_prompt"]},
                                    {
                                        "role": "assistant",
                                        "reasoning_content": (o.get("thought") or "").strip(),
                                        "content": f"```python\n{(o.get('code') or '').strip()}\n```",
                                    },
                                ],
                                "quality": qm,
                            }
                            tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            chunk_saved += 1
                            total_saved_traces += 1
                            by_diff_stats[d]["saved_traces"] += 1

            dt = time.perf_counter() - t0
            tot_tok = sum(len(c) for _, c, _ in gens)
            elapsed_m = (time.perf_counter() - t_start) / 60.0
            print(
                f"[SDPO chunk {chunk_idx:3d}] +{len(chunk)} probs ({total_processed}/{len(queue)}) "
                f"| chunk_solved={chunk_solved}/{len(chunk)} (+{chunk_saved} traces, leaks={chunk_leaks}) "
                f"| cum_solved={total_solved_probs}/{total_processed} ({100*total_solved_probs/max(1,total_processed):.1f}%) "
                f"cum_traces={total_saved_traces} | {tot_tok/max(dt,0.1):.0f} tok/s ({dt:.1f}s, {elapsed_m:.1f}m)",
                flush=True,
            )
            stats_path.write_text(
                json.dumps(
                    {
                        "processed": total_processed,
                        "queue_total": len(queue),
                        "solved_probs": total_solved_probs,
                        "saved_traces": total_saved_traces,
                        "by_difficulty": by_diff_stats,
                        "elapsed_min": round(elapsed_m, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    finally:
        pool.shutdown(wait=False)
    print(f"[SDPO] Finished: solved={total_solved_probs}/{total_processed}, saved_traces={total_saved_traces}", flush=True)


if __name__ == "__main__":
    main()

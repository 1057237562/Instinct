"""Fast continuous-paged WASI-verified competitive-coding distillation generator using MiniCPM5-2B.

Loads HuggingFace `openbmb/MiniCPM5-2B` (`LlamaForCausalLM`, 42L, 16Q/2KV, head_dim=128) directly into
`InstinctForCausalLM(use_qk_norm=False)` for bit-exact mathematical parity with fused RMSNorm, SwiGLU,
fused QKV/GateUp, Triton RoPE+MXFP8 paged KV store, FlashDecoding, and CUDA-graphed continuous batching.
Every generated rollout is verified on-the-fly in a pipelined WASI/Linux sandbox thread pool; only
100%-passing, AST-valid, non-looping trajectories are written in Instinct V3 ChatML SFT format.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

# Enforce datasets-before-torch import order on Windows
try:
    import datasets  # noqa: F401
except Exception:
    pass

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.inference_runtime import optimize_inference, release_unfused_eval_projections
from model.model_instinct import InstinctConfig, InstinctForCausalLM
from model.mxfp8_cache import generate_continuous
from scripts.wasi_lcb_judge import score_trajectory, unique_5gram_ratio


class _NoExtraBosTokenizer:
    """Thin wrapper around MiniCPM5's HF tokenizer for `generate_continuous`.

    - Prevents double `<s>` when `chat_template.jinja` already emits `<s>`.
    - Sets `eos_token_id` to `<|im_end|>` (130073) so chat turns stop cleanly.
    """

    def __init__(self, tok: Any, stop_id: int) -> None:
        self._tok = tok
        self.eos_token_id = int(stop_id)
        self.pad_token_id = getattr(tok, "pad_token_id", 1)
        self.bos_token_id = getattr(tok, "bos_token_id", 0)

    def __call__(self, text: str, truncation: bool = False, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("add_special_tokens", False)
        return self._tok(text, truncation=truncation, **kwargs)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)


def tail_unique_5gram_ratio(text: str, tail_frac: float = 0.40) -> float:
    """Digit-normalized unique 5-gram ratio on the trailing fraction of a thinking trace."""
    norm = re.sub(r"\d+", "#", text.lower())
    words = re.findall(r"[a-zA-Z_#]+", norm)
    if len(words) < 60:
        return 1.0
    start = int(len(words) * (1.0 - tail_frac))
    tw = words[start:]
    if len(tw) < 20:
        return 1.0
    total = len(tw) - 4
    return len({tuple(tw[i : i + 5]) for i in range(total)}) / max(total, 1)


def load_minicpm5_as_instinct(
    teacher_dir: Path,
    *,
    context: int,
    device: str = "cuda",
) -> tuple[InstinctForCausalLM, Any, _NoExtraBosTokenizer]:
    cfg_j = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    raw_tok = AutoTokenizer.from_pretrained(str(teacher_dir), local_files_only=True)
    im_end_id = raw_tok.convert_tokens_to_ids("<|im_end|>")
    stop_id = int(im_end_id) if isinstance(im_end_id, int) and im_end_id >= 0 else int(raw_tok.eos_token_id)

    # Round RoPE cache to multiple of 256 >= context
    max_pos = ((int(context) + 255) // 256) * 256
    icfg = InstinctConfig(
        hidden_size=int(cfg_j["hidden_size"]),
        num_hidden_layers=int(cfg_j["num_hidden_layers"]),
        num_attention_heads=int(cfg_j["num_attention_heads"]),
        num_key_value_heads=int(cfg_j["num_key_value_heads"]),
        head_dim=int(cfg_j["head_dim"]),
        intermediate_size=int(cfg_j["intermediate_size"]),
        vocab_size=int(cfg_j["vocab_size"]),
        max_position_embeddings=max_pos,
        rms_norm_eps=float(cfg_j["rms_norm_eps"]),
        rope_theta=float(cfg_j["rope_theta"]),
        hidden_act=str(cfg_j.get("hidden_act", "silu")),
        tie_word_embeddings=bool(cfg_j.get("tie_word_embeddings", False)),
        bos_token_id=int(cfg_j.get("bos_token_id", 0)),
        eos_token_id=stop_id,
        pad_token_id=int(cfg_j.get("pad_token_id", 1)),
        use_qk_norm=False,
        flash_attn=True,
        dropout=0.0,
    )

    model = InstinctForCausalLM(icfg).to(torch.bfloat16)
    st_files = sorted(teacher_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {teacher_dir}")
    sd: dict[str, torch.Tensor] = {}
    for sf in st_files:
        sd.update(load_file(str(sf), device="cpu"))
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected MiniCPM5 weight mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    del sd

    model = model.to(device=device, dtype=torch.bfloat16).eval()
    if str(device).startswith("cuda"):
        optimize_inference(model, "auto")
        freed = release_unfused_eval_projections(model)
        if freed:
            print(f"[MiniCPM5] Released {freed / (1024 ** 3):.2f} GiB redundant unfused QKV/GateUp weights", flush=True)
    return model, raw_tok, _NoExtraBosTokenizer(raw_tok, stop_id)


def render_minicpm5_prompt(raw_tok: Any, problem: dict) -> str:
    sys_p = str(problem.get("system_prompt") or "").strip()
    usr_p = str(problem.get("user_prompt") or "").strip()
    msgs: list[dict[str, str]] = []
    if sys_p:
        msgs.append({"role": "system", "content": sys_p})
    msgs.append({"role": "user", "content": usr_p})
    prompt = raw_tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if not prompt.rstrip().endswith("<think>"):
        prompt = prompt + "<think>\n"
    return prompt


def load_ordered_problems(
    path: Path,
    *,
    skip_easy: bool = False,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[dict]:
    """Load WASI-testable problems, prioritizing Hard -> Medium -> Unknown -> Easy."""
    diff_rank = {"hard": 0, "medium": 1, "unknown": 2, "easy": 3}
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if not ((r.get("inputs") and r.get("outputs")) or r.get("test_code")):
                continue
            d = str(r.get("difficulty") or "unknown").strip().lower()
            if skip_easy and d == "easy":
                continue
            r["_orig_idx"] = idx
            r["difficulty"] = d
            r["id"] = str(r.get("id") or f"prob_{idx}")
            rows.append(r)
    rows.sort(key=lambda r: (diff_rank.get(r["difficulty"], 2), r["_orig_idx"]))
    if num_shards > 1:
        rows = [r for i, r in enumerate(rows) if (i % num_shards) == shard_idx]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate WASI-verified MiniCPM5-2B distillation SFT traces")
    ap.add_argument("--teacher_dir", type=Path, default=ROOT / "models/teachers/openbmb/MiniCPM5-2B")
    ap.add_argument("--problems", type=Path, default=ROOT / "dataset/instinctv3_rlvr_v3/code_train_opd_medhard_v3.jsonl")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "dataset/minicpm5_wasi_distill_v1")
    ap.add_argument("--context", type=int, default=16384)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--attempt", type=int, default=0, help="Attempt index (increment to retry previously failed problems with a new seed)")
    ap.add_argument("--skip_easy", type=int, default=1, help="Skip easy-labeled problems (default 1 = pure Med/Hard/Unknown)")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_problems", type=int, default=0, help="Cap number of problems to generate (0 = all)")
    ap.add_argument("--wasi_workers", type=int, default=14)
    ap.add_argument("--wasi_timeout_s", type=int, default=2)
    ap.add_argument("--check_interval", type=int, default=32)
    ap.add_argument("--min_rep_ratio", type=float, default=0.55)
    ap.add_argument("--min_tail_rep", type=float, default=0.60)
    ap.add_argument("--min_thought_chars", type=int, default=80)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"_s{args.shard_idx}of{args.num_shards}" if args.num_shards > 1 else ""
    sft_path = args.out_dir / f"verified_sft{shard_tag}.jsonl"
    prog_path = args.out_dir / f"progress{shard_tag}.jsonl"

    # Resume state: skip problems that ALREADY passed (on any attempt) or were already attempted at this attempt idx.
    passed_ids: set[str] = set()
    tried_this_attempt: set[str] = set()
    if prog_path.exists():
        with prog_path.open("r", encoding="utf-8") as pf:
            for line in pf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = str(rec["id"])
                if rec.get("passed"):
                    passed_ids.add(pid)
                if int(rec.get("attempt", 0)) == int(args.attempt):
                    tried_this_attempt.add(pid)

    all_probs = load_ordered_problems(
        args.problems,
        skip_easy=bool(args.skip_easy),
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )
    todo = [p for p in all_probs if p["id"] not in passed_ids and p["id"] not in tried_this_attempt]
    if args.max_problems > 0:
        todo = todo[: args.max_problems]

    print(
        f"[MiniCPM5 Distill] pool={len(all_probs)} | already_passed={len(passed_ids)} | "
        f"already_tried_a{args.attempt}={len(tried_this_attempt)} | todo={len(todo)} | "
        f"ctx={args.context} bs={args.batch_size} T={args.temperature} p={args.top_p}",
        flush=True,
    )
    if not todo:
        print("[MiniCPM5 Distill] Nothing left to generate.", flush=True)
        return

    model, raw_tok, gen_tok = load_minicpm5_as_instinct(args.teacher_dir, context=args.context, device=args.device)

    # Sanity-check single-BOS tokenization on first prompt
    first_prompt = render_minicpm5_prompt(raw_tok, todo[0])
    first_ids = gen_tok(first_prompt, truncation=False)["input_ids"]
    if len(first_ids) >= 2 and first_ids[0] == first_ids[1] == raw_tok.bos_token_id:
        raise RuntimeError(f"Double BOS detected in MiniCPM5 prompt tokenization: {first_ids[:6]}")
    print(f"[MiniCPM5] Prompt tokenization verified (bos={first_ids[:3]}, stop_id={gen_tok.eos_token_id})", flush=True)

    # Filter out any prompt too long to leave >= 2048 decode tokens
    jobs: list[dict[str, Any]] = []
    prob_by_id: dict[str, dict[str, Any]] = {}
    skipped_long_prompt = 0
    for p in todo:
        text = render_minicpm5_prompt(raw_tok, p)
        ptoks = len(gen_tok(text, truncation=False)["input_ids"])
        if ptoks >= args.context - 2048:
            skipped_long_prompt += 1
            continue
        prob_by_id[p["id"]] = p
        jobs.append({"task_id": p["id"], "text": text, "sample": args.attempt})
    if skipped_long_prompt:
        print(f"[MiniCPM5] Skipped {skipped_long_prompt} prompts exceeding ctx-2048", flush=True)
    if not jobs:
        return

    io_lock = threading.Lock()
    stats = {
        "done": 0,
        "passed": 0,
        "saved": 0,
        "unclosed": 0,
        "failed": 0,
        "no_code": 0,
        "filtered_rep": 0,
        "filtered_ast": 0,
        "gen_tokens": 0,
        "saved_tokens": 0,
    }
    t0 = time.perf_counter()

    def _judge_and_record(job: dict[str, Any], raw_text: str, gen_tokens: int, reached_cap: bool) -> None:
        pid = str(job["task_id"])
        prob = prob_by_id[pid]
        sc = score_trajectory(prob, raw_text, thinking=True, reached_cap=reached_cap, timeout_s=args.wasi_timeout_s)
        thought = str(sc.get("thought") or "").strip()
        code = str(sc.get("code") or "").strip()
        rep = float(sc.get("rep_ratio", 0.0))
        t_rep = tail_unique_5gram_ratio(thought) if thought else 0.0

        saved = False
        reject_reason = ""
        if sc["passed"]:
            if len(thought) < args.min_thought_chars:
                reject_reason = "short_thought"
            elif rep < args.min_rep_ratio or t_rep < args.min_tail_rep:
                reject_reason = "rep"
            else:
                try:
                    ast.parse(code)
                except SyntaxError:
                    reject_reason = "ast"
                else:
                    # Preserve clean final answer text if concise, else exact verified Python fence
                    _, closing, final_part = raw_text.partition("</think>")
                    final_clean = final_part.strip() if closing else ""
                    if not final_clean or len(final_clean) > 6000 or "```" not in final_clean:
                        final_clean = f"```python\n{code}\n```"
                    conv = [
                        {"role": "system", "content": str(prob.get("system_prompt") or "").strip()},
                        {"role": "user", "content": str(prob.get("user_prompt") or "").strip()},
                        {
                            "role": "assistant",
                            "reasoning_content": thought,
                            "content": final_clean,
                        },
                    ]
                    sft_row = {
                        "id": pid,
                        "source": "minicpm5_2b_wasi_verified",
                        "platform": prob.get("platform", "unknown"),
                        "difficulty": prob.get("difficulty", "unknown"),
                        "is_fn_call": bool(prob.get("is_fn_call", False)),
                        "attempt": int(args.attempt),
                        "gen_tokens": int(gen_tokens),
                        "rep_ratio": round(rep, 4),
                        "tail_rep_ratio": round(t_rep, 4),
                        "conversations": conv,
                    }
                    with io_lock:
                        with sft_path.open("a", encoding="utf-8") as sf:
                            sf.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
                    saved = True

        prog_row = {
            "id": pid,
            "attempt": int(args.attempt),
            "difficulty": prob.get("difficulty", "unknown"),
            "platform": prob.get("platform", "unknown"),
            "status": sc["status"],
            "passed": bool(sc["passed"]),
            "saved": saved,
            "reject": reject_reason,
            "gen_tokens": int(gen_tokens),
            "reached_cap": bool(reached_cap),
            "rep_ratio": round(rep, 4),
            "tail_rep_ratio": round(t_rep, 4),
        }
        with io_lock:
            with prog_path.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(prog_row, ensure_ascii=False) + "\n")
            stats["done"] += 1
            stats["gen_tokens"] += int(gen_tokens)
            if sc["passed"]:
                stats["passed"] += 1
            elif sc["status"] == "unclosed_think":
                stats["unclosed"] += 1
            elif sc["status"] == "no_code":
                stats["no_code"] += 1
            else:
                stats["failed"] += 1
            if saved:
                stats["saved"] += 1
                stats["saved_tokens"] += int(gen_tokens)
            elif reject_reason == "rep":
                stats["filtered_rep"] += 1
            elif reject_reason == "ast":
                stats["filtered_ast"] += 1
            if stats["done"] % 25 == 0 or stats["done"] == len(jobs):
                dt = max(time.perf_counter() - t0, 1e-6)
                d = stats["done"]
                print(
                    f"[MiniCPM5 {d:5d}/{len(jobs)}] pass={stats['passed']}/{d} ({100*stats['passed']/d:5.1f}%) "
                    f"saved={stats['saved']} ({stats['saved_tokens']/1e6:.2f}M tok) "
                    f"unclosed={stats['unclosed']} failed={stats['failed']} rep_rej={stats['filtered_rep']} "
                    f"avg_tok={stats['gen_tokens']/d:.0f} ({stats['gen_tokens']/dt:.0f} tok/s, {dt/60:.1f}m)",
                    flush=True,
                )

    futs = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.wasi_workers))) as pool:
        for job, raw_text, gen_tok_cnt, budget in generate_continuous(
            model,
            gen_tok,
            jobs,
            context=args.context,
            batch_size=args.batch_size,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed + args.attempt * 10007 + args.shard_idx * 97,
            check_interval=args.check_interval,
            paged=True,
            verbose=True,
        ):
            reached_cap = int(gen_tok_cnt) >= int(budget)
            futs.append(pool.submit(_judge_and_record, job, raw_text, int(gen_tok_cnt), reached_cap))

        for fut in futs:
            fut.result()

    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[MiniCPM5 DONE] total={stats['done']} passed={stats['passed']} ({100*stats['passed']/max(stats['done'],1):.1f}%) "
        f"saved={stats['saved']} ({stats['saved_tokens']/1e6:.2f}M tok) "
        f"throughput={stats['gen_tokens']/dt:.0f} tok/s in {dt/60:.1f}m -> {sft_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

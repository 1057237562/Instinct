"""WASI-Verified GRPO+ / DAPO Reinforcement Learning for Competitive Coding (Instinct V2 Dense, 16 GB GPU).

Features:
- Batched rollouts with shared optimized MXFP8 E4M3 static KV cache (model/mxfp8_cache.py)
  and persistent CUDA decode graph across steps (with in-place fused QKV/Gate+Up refresh)
- Overlapped CPU WASI verification: each rollout sub-batch submits completions to the WASI
  worker pool immediately while the GPU decodes subsequent batches
- Packed multi-trajectory policy update using InstinctModel's native `sequence_ids` packed
  block-sparse FlexAttention (zero cross-trajectory leakage, mathematically identical gradients)
- Supports BOTH functional (`class Solution:` / `fn_name`) AND stdin/stdout problems
- DeepCoder GRPO+ / DAPO policy optimization:
    * KL-free (beta=0.0) -> no reference model in VRAM
    * Clip-Higher (epsilon_low=0.20, epsilon_high=0.28) -> prevents entropy collapse
    * Dynamic sampling + balanced negative cap (`--neg_ratio`)
    * Token-level loss normalization -> no length bias
    * Chunked log-prob computation -> never allocates [B, T, V] fp32 logits
    * BatchedMuon with mantissa + bf16 momentum + full gradient checkpointing
- Saves all 100%-passing clean trajectories to verified_passing_traces.jsonl for iterative RFT
- Save-and-pause support via checkpoints/<run>/.pause_request (exit code 42)
"""
from __future__ import annotations

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import trainer.compile_cache  # noqa: F401
import datasets  # noqa: F401

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import random
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import AutoTokenizer

from eval_batch import generate_batches_tokens
from model.inference_runtime import optimize_inference, refresh_fused_decode_projections
from model.model_instinct import InstinctConfig, InstinctForCausalLM
from model.mxfp8_cache import install as install_mxfp8_cache
from scripts.wasi_lcb_judge import judge_code_wasi, score_trajectory, unique_5gram_ratio  # noqa: F401
from trainer.trainer_utils import build_optimizer, cast_training_parameters

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]


def _lm_head_chunk_logp_and_ent(
    h_chunk: torch.Tensor,
    t_chunk: torch.Tensor,
    weight: torch.Tensor,
    use_cuda_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
        logits = F.linear(h_chunk.to(weight.dtype), weight).float()
    lse = torch.logsumexp(logits, dim=-1)
    target_logit = logits.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)
    logp = target_logit - lse
    with torch.no_grad():
        log_probs = logits - lse.unsqueeze(-1)
        probs = torch.exp(log_probs)
        ent = -(probs * log_probs).sum(dim=-1)
    return logp, ent


def _chunked_lm_head_logps_and_ent(
    comp_hidden: torch.Tensor,
    comp_targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log_probs and entropy without retaining [B, C, V] fp32 logits.

    Checkpointing each chunk ensures autograd discards each chunk's [B, chunk_size, V]
    FP32 logits during forward and recomputes only one chunk at a time during backward
    (~25 MB vs. ~1.50 GiB at C=16384, V=24576).
    """
    use_cuda_amp = comp_hidden.device.type == "cuda"
    use_ckpt = torch.is_grad_enabled() and (comp_hidden.requires_grad or weight.requires_grad)
    C = comp_hidden.shape[1]
    logps_list = []
    ent_list = []
    for start in range(0, C, chunk_size):
        end = min(C, start + chunk_size)
        h_chunk = comp_hidden[:, start:end, :]
        t_chunk = comp_targets[:, start:end]
        if use_ckpt:
            logp, ent = torch.utils.checkpoint.checkpoint(
                _lm_head_chunk_logp_and_ent,
                h_chunk,
                t_chunk,
                weight,
                use_cuda_amp,
                use_reentrant=False,
            )
        else:
            logp, ent = _lm_head_chunk_logp_and_ent(h_chunk, t_chunk, weight, use_cuda_amp)
        logps_list.append(logp)
        ent_list.append(ent)
    return torch.cat(logps_list, dim=1), torch.cat(ent_list, dim=1)


def chunked_token_logps(
    model: InstinctForCausalLM,
    input_ids: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 256,
    pad_id: int = 0,
    pad_multiple: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log_probs and entropy over completion tokens for a single sequence.

    Right-pads to a multiple of ``pad_multiple`` so flex_attention only compiles a small set
    of fixed shapes. Causal masking ensures positions < orig_len never attend to right padding.
    """
    orig_len = input_ids.shape[1]
    comp_len = orig_len - prompt_len
    if pad_multiple > 1:
        padded_len = ((orig_len + pad_multiple - 1) // pad_multiple) * pad_multiple
    else:
        padded_len = orig_len
    if padded_len > orig_len:
        pad_t = torch.full((input_ids.shape[0], padded_len - orig_len), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        feed_ids = torch.cat([input_ids, pad_t], dim=1)
    else:
        feed_ids = input_ids
    use_cuda_amp = input_ids.device.type == "cuda"
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
        hidden, _, _ = model.model(input_ids=feed_ids, use_cache=False)
    comp_hidden = hidden[:, prompt_len - 1 : orig_len - 1, :]  # [B, comp_len, H]
    comp_targets = input_ids[:, prompt_len:orig_len]           # [B, comp_len]
    assert comp_hidden.shape[1] == comp_len
    return _chunked_lm_head_logps_and_ent(comp_hidden, comp_targets, model.lm_head.weight, chunk_size=chunk_size)


def pack_trajectories(
    trajs: list[tuple[list[int], list[int], float]],
    max_pack_tokens: int,
) -> list[list[tuple[int, list[int], list[int], float]]]:
    """First-Fit Decreasing bin-packing of (prompt_ids, comp_ids, adv) trajectories."""
    if max_pack_tokens <= 0:
        return [[(i, p, c, a)] for i, (p, c, a) in enumerate(trajs)]
    indexed = sorted(
        ((i, p, c, a, len(p) + len(c)) for i, (p, c, a) in enumerate(trajs)),
        key=lambda item: item[4],
        reverse=True,
    )
    blocks: list[list[tuple[int, list[int], list[int], float]]] = []
    block_lens: list[int] = []
    for i, p, c, a, total_len in indexed:
        placed = False
        for b_idx, cur_len in enumerate(block_lens):
            if cur_len + total_len <= max_pack_tokens:
                blocks[b_idx].append((i, p, c, a))
                block_lens[b_idx] = cur_len + total_len
                placed = True
                break
        if not placed:
            blocks.append([(i, p, c, a)])
            block_lens.append(total_len)
    return blocks


def _build_packed_block_tensors(
    block: list[tuple[int, list[int], list[int], float]],
    *,
    pad_id: int,
    pad_multiple: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, int, float]]]:
    cat_ids: list[int] = []
    cat_seq_ids: list[int] = []
    spans: list[tuple[int, int, int, int, float]] = []
    offset = 0
    for local_doc_id, (traj_i, p_ids, c_ids, adv) in enumerate(block):
        p_len = len(p_ids)
        c_len = len(c_ids)
        tot = p_len + c_len
        cat_ids.extend(p_ids)
        cat_ids.extend(c_ids)
        cat_seq_ids.extend([local_doc_id] * tot)
        spans.append((offset, p_len, c_len, traj_i, adv))
        offset += tot
    raw_len = len(cat_ids)
    if pad_multiple > 1:
        padded_len = ((raw_len + pad_multiple - 1) // pad_multiple) * pad_multiple
    else:
        padded_len = raw_len
    if padded_len > raw_len:
        pad_n = padded_len - raw_len
        cat_ids.extend([pad_id] * pad_n)
        cat_seq_ids.extend([-1] * pad_n)
    feed_ids = torch.tensor([cat_ids], dtype=torch.long, device=device)
    seq_ids = torch.tensor([cat_seq_ids], dtype=torch.long, device=device)
    return feed_ids, seq_ids, spans


@torch.no_grad()
def compute_packed_old_logps(
    model: InstinctForCausalLM,
    blocks: list[list[tuple[int, list[int], list[int], float]]],
    num_trajs: int,
    *,
    chunk_size: int = 256,
    pad_id: int = 0,
    pad_multiple: int = 256,
    device: torch.device | str = "cuda",
) -> list[torch.Tensor]:
    """Compute detached reference old_logps for all trajectories using packed forward passes."""
    old_logps: list[torch.Tensor | None] = [None] * num_trajs
    use_cuda_amp = torch.device(device).type == "cuda"
    weight = model.lm_head.weight
    for block in blocks:
        feed_ids, seq_ids, spans = _build_packed_block_tensors(
            block, pad_id=pad_id, pad_multiple=pad_multiple, device=device,
        )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            hidden, _, _ = model.model(input_ids=feed_ids, sequence_ids=seq_ids, use_cache=False)
        for offset, p_len, c_len, traj_i, _ in spans:
            comp_hidden = hidden[:, offset + p_len - 1 : offset + p_len + c_len - 1, :]
            comp_targets = feed_ids[:, offset + p_len : offset + p_len + c_len]
            lp, _ = _chunked_lm_head_logps_and_ent(comp_hidden, comp_targets, weight, chunk_size=chunk_size)
            old_logps[traj_i] = lp.squeeze(0).detach()
    return old_logps  # type: ignore[return-value]


def packed_dapo_block_backward(
    model: InstinctForCausalLM,
    block: list[tuple[int, list[int], list[int], float]],
    total_comp_tokens: int,
    *,
    epsilon_low: float,
    epsilon_high: float,
    old_logps_list: list[torch.Tensor] | None = None,
    chunk_size: int = 256,
    pad_id: int = 0,
    pad_multiple: int = 256,
    device: torch.device | str = "cuda",
) -> tuple[float, float, int]:
    """Run one packed forward + DAPO clipped loss + backward pass over a block of trajectories."""
    feed_ids, seq_ids, spans = _build_packed_block_tensors(
        block, pad_id=pad_id, pad_multiple=pad_multiple, device=device,
    )
    use_cuda_amp = torch.device(device).type == "cuda"
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
        hidden, _, _ = model.model(input_ids=feed_ids, sequence_ids=seq_ids, use_cache=False)

    weight = model.lm_head.weight
    denom = max(total_comp_tokens, 1)
    block_loss = None
    ent_contrib = 0.0
    clip_count = 0

    for offset, p_len, c_len, traj_i, adv in spans:
        comp_hidden = hidden[:, offset + p_len - 1 : offset + p_len + c_len - 1, :]
        comp_targets = feed_ids[:, offset + p_len : offset + p_len + c_len]
        new_lp, ent = _chunked_lm_head_logps_and_ent(comp_hidden, comp_targets, weight, chunk_size=chunk_size)
        new_lp = new_lp.squeeze(0)
        ent = ent.squeeze(0)
        old_lp = new_lp.detach() if old_logps_list is None else old_logps_list[traj_i]
        log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        clipped = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
        surr1 = ratio * adv
        surr2 = clipped * adv
        tok_loss = -torch.minimum(surr1, surr2)
        scaled = tok_loss.sum() / denom
        block_loss = scaled if block_loss is None else (block_loss + scaled)
        ent_contrib += float(ent.sum().item()) / denom
        clip_count += int(((ratio < 1.0 - epsilon_low) | (ratio > 1.0 + epsilon_high)).sum().item())

    assert block_loss is not None
    block_loss.backward()
    loss_val = float(block_loss.detach().item())
    return loss_val, ent_contrib, clip_count


def build_rlvr_step_trajectories(
    gens: list[tuple[list[int], list[int], bool]],
    scored: list[dict],
    *,
    problems_per_step: int,
    num_generations: int,
    max_total_len: int,
    neg_ratio: float = 0.05,
    skip_all_pass: bool = True,
    per_problem_norm: bool = True,
    min_rep_ratio: float = 0.88,
) -> tuple[list[tuple[list[int], list[int], float]], list[float]]:
    """Construct boundary-filtered, mass-balanced RLVR trajectories for one step.

    Online dynamic boundary filtering skips trivial all-pass (n_pass == G) and
    zero-pass problems for positive reinforcement. When ``per_problem_norm`` is
    enabled, each passing problem's total positive token mass is normalized to
    ``pos_w * avg_prob_tok`` so long traces cannot drown out concise passes.
    """
    G = num_generations
    per_prob_pos: list[tuple[list[tuple[list[int], list[int], float]], int]] = []
    neg_trajs: list[tuple[list[int], list[int], float]] = []
    group_pass_rates: list[float] = []

    for p_idx in range(problems_per_step):
        sl = slice(p_idx * G, (p_idx + 1) * G)
        g_scored = scored[sl]
        n_pass = sum(bool(s["passed"]) for s in g_scored)
        group_pass_rates.append(n_pass / max(G, 1))
        if skip_all_pass and n_pass >= G:
            continue
        pos_w = 1.0 / math.sqrt(max(n_pass, 1)) if n_pass > 0 else 0.0
        prob_pos: list[tuple[list[int], list[int], float]] = []
        for offset in range(G):
            idx = p_idx * G + offset
            p_ids, c_ids, _ = gens[idx]
            if len(c_ids) < 2 or len(p_ids) + len(c_ids) > max_total_len:
                continue
            sc = g_scored[offset]
            if sc["passed"] and sc["rep_ratio"] >= min_rep_ratio:
                prob_pos.append((p_ids, c_ids, pos_w))
            elif neg_ratio > 0.0 and sc["status"] in ("unclosed_think", "no_code"):
                neg_trajs.append((p_ids, c_ids, -1.0))
        if prob_pos:
            per_prob_pos.append((prob_pos, sum(len(c) for _, c, _ in prob_pos)))

    pos_trajs: list[tuple[list[int], list[int], float]] = []
    if per_prob_pos:
        avg_prob_tok = sum(tok for _, tok in per_prob_pos) / len(per_prob_pos)
        for prob_pos, prob_tok in per_prob_pos:
            scale = (avg_prob_tok / max(prob_tok, 1)) if per_problem_norm else 1.0
            pos_trajs.extend((p, c, w * scale) for p, c, w in prob_pos)

    active_trajs: list[tuple[list[int], list[int], float]] = []
    if pos_trajs:
        pos_mass = sum(len(c) * w for _, c, w in pos_trajs)
        active_trajs.extend(pos_trajs)
        if neg_trajs and neg_ratio > 0.0:
            raw_neg_mass = sum(len(c) * abs(w) for _, c, w in neg_trajs)
            neg_scale = min(1.0, (neg_ratio * pos_mass) / max(raw_neg_mass, 1.0))
            if neg_scale > 1e-4:
                for p_ids, c_ids, w in neg_trajs:
                    active_trajs.append((p_ids, c_ids, w * neg_scale))
    return active_trajs, group_pass_rates


def load_problems(path: Path, difficulties: set[str] | None = None) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if difficulties and r.get("difficulty") not in difficulties:
            continue
        rows.append(r)
    return rows


def format_prompt(tokenizer, problem: dict, thinking: bool) -> str:
    messages = [
        {"role": "system", "content": problem["system_prompt"]},
        {"role": "user", "content": problem["user_prompt"]},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        open_thinking=thinking,
    )


def generate_batch_rollouts(
    model: InstinctForCausalLM,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    max_total_len: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    *,
    top_k: int = 0,
    clear_cache_after: bool = False,
    on_batch_complete=None,
) -> list[tuple[list[int], list[int], bool]]:
    """Thin wrapper over shared eval_batch.generate_batches_tokens."""
    return generate_batches_tokens(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        max_total_len=max_total_len,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        batch_size=batch_size,
        device="cuda",
        clear_cache_after=clear_cache_after,
        on_batch_complete=on_batch_complete,
    )


def quick_val_eval(
    model,
    tokenizer,
    val_problems: list[dict],
    wasi_pool: ThreadPoolExecutor,
    max_new_tokens: int,
    max_total_len: int,
    batch_size: int,
    thinking: bool,
    *,
    keep_kv_cache: bool = True,
) -> dict:
    prompts = [format_prompt(tokenizer, p, thinking=thinking) for p in val_problems]
    futs = [None] * len(val_problems)

    def _on_val_batch(idxs, batch_items):
        for orig_idx, (_, comp, cap) in zip(idxs, batch_items):
            text = tokenizer.decode(comp, skip_special_tokens=True)
            futs[orig_idx] = wasi_pool.submit(score_trajectory, val_problems[orig_idx], text, thinking, cap, 3)

    gens = generate_batch_rollouts(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        max_total_len=max_total_len,
        temperature=0.0,
        top_p=1.0,
        batch_size=batch_size,
        clear_cache_after=True,
        on_batch_complete=_on_val_batch,
    )
    if hasattr(model, "_mxfp8_clear"):
        model._mxfp8_clear()
    if hasattr(model, "_decode_states_batched"):
        model._decode_states_batched.clear()
    if hasattr(model, "_decode_states"):
        model._decode_states.clear()
    gc.collect()
    torch.cuda.empty_cache()
    outcomes = [f.result() for f in futs]
    passed = sum(o["passed"] for o in outcomes)
    by_diff = Counter()
    by_diff_pass = Counter()
    by_kind = Counter()
    by_kind_pass = Counter()
    statuses = Counter()
    for p, o in zip(val_problems, outcomes):
        d = p["difficulty"]
        k = "fn" if p["is_fn_call"] else "stdio"
        by_diff[d] += 1
        by_kind[k] += 1
        statuses[o["status"]] += 1
        if o["passed"]:
            by_diff_pass[d] += 1
            by_kind_pass[k] += 1
    avg_len = float(np.mean([len(c) for _, c, _ in gens])) if gens else 0.0
    nonempty = sum(1 for o in outcomes if o["thought"].strip())
    return {
        "tasks": len(val_problems),
        "passed": passed,
        "pass@1": passed / max(len(val_problems), 1),
        "nonempty_think": nonempty,
        "avg_tokens": round(avg_len, 1),
        "by_difficulty": {d: f"{by_diff_pass[d]}/{by_diff[d]}" for d in sorted(by_diff)},
        "by_kind": {k: f"{by_kind_pass[k]}/{by_kind[k]}" for k in sorted(by_kind)},
        "statuses": dict(statuses),
    }


def _load_state_dict_checked(model: InstinctForCausalLM, state_dict: dict, *, source: str) -> None:
    cleaned = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if getattr(model.config, "tie_word_embeddings", False) and missing == ["lm_head.weight"]:
        model.tie_weights()
        missing = []
    if missing or unexpected:
        raise ValueError(
            f"Incompatible checkpoint {source}: missing={missing[:5]} ({len(missing)}), "
            f"unexpected={unexpected[:5]} ({len(unexpected)})"
        )


def save_checkpoint(model, optimizer, step: int, save_dir: Path, ckpt_dir: Path, name: str, config_path: Path, meta: dict, rng_state=None, total_verified_saved: int = 0):
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = save_dir / f"{name}_step{step:05d}.pth"
    latest_path = save_dir / f"{name}_latest.pth"
    resume_path = ckpt_dir / f"{name}_resume.pth"
    raw_sd = model.state_dict()
    weights_state = {
        k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_sd.items()
    }
    # Preserve exact native parameter dtypes (FP32 embeddings/norms + BF16 hidden matrices)
    # in full resume checkpoints so resumed training never truncates FP32 states to BF16.
    resume_state = {k: v.detach().cpu().clone() for k, v in raw_sd.items()}
    tmp_w = weights_path.with_suffix(".tmp")
    torch.save(weights_state, tmp_w)
    tmp_w.replace(weights_path)
    tmp_l = latest_path.with_suffix(".tmp")
    torch.save(weights_state, tmp_l)
    tmp_l.replace(latest_path)
    # Write matching .json config sidecars for eval_llm / post-training auto-discovery
    if hasattr(model, "config") and hasattr(model.config, "to_dict"):
        sidecar_cfg = dict(model.config.to_dict())
        sidecar_cfg["use_grad_checkpoint"] = 0
        sidecar_text = json.dumps(sidecar_cfg, indent=2, ensure_ascii=False) + "\n"
        for target_pth in (weights_path, latest_path):
            sidecar_path = target_pth.with_suffix(".json")
            tmp_cfg = sidecar_path.with_suffix(".json.tmp")
            tmp_cfg.write_text(sidecar_text, encoding="utf-8")
            tmp_cfg.replace(sidecar_path)
    # Full resume state (weights + optimizer + rng + step cursor)
    resume_payload = {
        "step": step,
        "total_verified_saved": total_verified_saved,
        "model": resume_state,
        "optimizer": optimizer.state_dict(),
        "rng_state": rng_state,
        "meta": meta,
    }
    tmp_r = resume_path.with_suffix(".tmp")
    torch.save(resume_payload, tmp_r)
    tmp_r.replace(resume_path)
    (save_dir / f"{name}_step{step:05d}.meta.json").write_text(
        json.dumps({"step": step, "config_path": str(config_path), **meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[RLVR Save] Saved weights + full resume state at step {step} -> {weights_path}", flush=True)


def _run_policy_update(
    model: InstinctForCausalLM,
    optimizer,
    active_trajs: list[tuple[list[int], list[int], float]],
    *,
    ppo_epochs: int,
    epsilon_low: float,
    epsilon_high: float,
    pack_update_tokens: int,
    pad_id: int,
) -> tuple[float, float, float]:
    total_comp_tokens = sum(len(c_ids) for _, c_ids, _ in active_trajs)
    use_packing = pack_update_tokens > 0
    blocks = pack_trajectories(active_trajs, pack_update_tokens) if use_packing else None

    old_logps_list = None
    if ppo_epochs > 1:
        model.eval()
        if use_packing and blocks is not None:
            old_logps_list = compute_packed_old_logps(
                model, blocks, len(active_trajs), pad_id=pad_id, device="cuda",
            )
        else:
            old_logps_list = []
            with torch.no_grad():
                for p_ids, c_ids, _ in active_trajs:
                    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda")
                    lp, _ = chunked_token_logps(model, full, len(p_ids), pad_id=pad_id)
                    old_logps_list.append(lp.squeeze(0).detach())

    model.train()
    loss_val = 0.0
    ent_val = 0.0
    clip_frac = 0.0
    for _ep in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_ent = 0.0
        ep_clip = 0
        if use_packing and blocks is not None:
            for block in blocks:
                b_loss, b_ent, b_clip = packed_dapo_block_backward(
                    model,
                    block,
                    total_comp_tokens,
                    epsilon_low=epsilon_low,
                    epsilon_high=epsilon_high,
                    old_logps_list=old_logps_list,
                    pad_id=pad_id,
                    device="cuda",
                )
                ep_loss += b_loss
                ep_ent += b_ent
                ep_clip += b_clip
        else:
            for traj_i, (p_ids, c_ids, adv) in enumerate(active_trajs):
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda")
                new_lp, ent = chunked_token_logps(model, full, len(p_ids), pad_id=pad_id)
                new_lp = new_lp.squeeze(0)
                ent = ent.squeeze(0)
                old_lp = new_lp.detach() if old_logps_list is None else old_logps_list[traj_i]
                log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
                surr1 = ratio * adv
                surr2 = clipped * adv
                tok_loss = -torch.minimum(surr1, surr2)
                scaled_loss = tok_loss.sum() / max(total_comp_tokens, 1)
                scaled_loss.backward()
                ep_loss += float(scaled_loss.detach().item())
                ep_ent += float(ent.sum().item()) / max(total_comp_tokens, 1)
                ep_clip += int(((ratio < 1.0 - epsilon_low) | (ratio > 1.0 + epsilon_high)).sum().item())
                del full, new_lp, ent, old_lp, log_ratio, ratio, clipped, surr1, surr2, tok_loss, scaled_loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        # Keep preallocated fused QKV & Gate+Up decode buffers in sync in-place (preserves CUDA graph addresses)
        refresh_fused_decode_projections(model)
        loss_val = ep_loss
        ent_val = ep_ent
        clip_frac = ep_clip / max(total_comp_tokens, 1)
    del old_logps_list
    return loss_val, ent_val, clip_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_weights", type=Path, required=True)
    ap.add_argument("--config_path", type=Path, required=True)
    ap.add_argument("--tokenizer_path", type=Path, default=None, help="Tokenizer directory (auto-detects model_v3 when vocab_size==24576, else model)")
    ap.add_argument("--train_data", type=Path, default=ROOT / "dataset/instinctv2_rlvr_compcode_v1/train_verified.jsonl")
    ap.add_argument("--val_data", type=Path, default=ROOT / "dataset/instinctv2_rlvr_compcode_v1/val_verified.jsonl")
    ap.add_argument("--save_name", default="instinctv2_compcode_rlvr_v1")
    ap.add_argument("--save_dir", type=Path, default=ROOT / "out/instinctv2_compcode_rlvr_v1")
    ap.add_argument("--ckpt_dir", type=Path, default=ROOT / "checkpoints/instinctv2_compcode_rlvr_v1")
    ap.add_argument("--difficulties", default="easy,medium")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--problems_per_step", type=int, default=8)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--rollout_batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--max_total_len", type=int, default=3584)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=0, help="Optional top-k sampling cutoff (0 disables)")
    ap.add_argument("--think_ratio", type=float, default=0.85)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--min_lr", type=float, default=5e-7)
    ap.add_argument("--epsilon_low", type=float, default=0.20)
    ap.add_argument("--epsilon_high", type=float, default=0.28)
    ap.add_argument("--ppo_epochs", type=int, default=1)
    ap.add_argument("--eval_interval", type=int, default=25)
    ap.add_argument("--save_interval", type=int, default=25)
    ap.add_argument("--wasi_workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from_resume", type=int, default=0)
    ap.add_argument("--skip_init_val", type=int, default=0)
    ap.add_argument("--strict_pass_gate", type=int, default=1, help="Never give positive advantage to wrong (non-passing) trajectories")
    ap.add_argument("--neg_ratio", type=float, default=0.05, help="Cap total negative token-weighted advantage to <= neg_ratio * total positive token-weighted advantage (prevents Muon entropy explosion!)")
    ap.add_argument("--entropy_floor", type=float, default=0.20, help="Prevent over-sharpening: if previous step entropy < entropy_floor, raise rollout temp by +0.10 and halve step LR")
    ap.add_argument("--val_difficulties", default="", help="Optional comma-separated difficulty filter for val_pool")
    ap.add_argument("--keep_kv_cache", type=int, default=1, help="Keep MXFP8 static KV cache and captured CUDA decode graph alive across steps (auto-clears on OOM)")
    ap.add_argument("--pack_update_tokens", type=int, default=8192, help="Pack active trajectories up to N tokens per FlexAttention forward/backward block (0 disables packing)")
    ap.add_argument("--skip_all_pass", type=int, default=1, help="Online dynamic boundary filter: skip trivial n_pass == G (all-pass) problems from policy updates")
    ap.add_argument("--per_problem_norm", type=int, default=1, help="Normalize positive token mass per problem so long traces cannot drown out concise verified passes")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg_dict = json.loads(args.config_path.read_text(encoding="utf-8"))
    cfg_dict["use_grad_checkpoint"] = 2  # full layer checkpointing for low VRAM
    cfg_dict["dropout"] = 0.0
    if int(cfg_dict.get("max_position_embeddings", 0)) < int(args.max_total_len):
        cfg_dict["max_position_embeddings"] = int(args.max_total_len)
    lm_cfg = InstinctConfig(**cfg_dict)
    lm_cfg.use_grad_checkpoint = 2

    from trainer.trainer_utils import validate_tokenizer_vocab_size
    tok_dir = args.tokenizer_path or (ROOT / ("model_v3" if lm_cfg.vocab_size == 24576 and (ROOT / "model_v3").is_dir() else "model"))
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    validate_tokenizer_vocab_size(tokenizer, lm_cfg.vocab_size, source="RLVR model")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model = InstinctForCausalLM(lm_cfg)
    sd = torch.load(args.init_weights, map_location="cpu", weights_only=True)
    _load_state_dict_checked(model, sd, source=str(args.init_weights))
    print(f"[RLVR Init] Loaded {args.init_weights} (strict parity verified)", flush=True)
    model = model.to(device="cuda")
    os.environ["INSTINCT_MUON_BACKEND"] = "batched"
    os.environ["INSTINCT_MUON_MANTISSA"] = "1"
    os.environ["INSTINCT_MUON_MOMENTUM_DTYPE"] = "bf16"
    os.environ["INSTINCT_MUON_FUSED_UPDATES"] = "0"
    os.environ["INSTINCT_MUON_NS_BACKEND"] = "torch"
    os.environ["INSTINCT_FLEX_AUTOTUNE"] = "0"
    # Cast hidden 2D matrices to BF16 while keeping embeddings/norms FP32 for BatchedMuon mantissa
    cast_training_parameters(model, "bf16")

    # Enable fused inference RMSNorm/SwiGLU kernels + fused QKV/GateUp decode buffers
    optimize_inference(model, "auto")

    # Install shared optimized MXFP8 static KV cache
    install_mxfp8_cache(model, args.max_total_len, args.max_total_len, free_ratio=0.92)

    optimizer = build_optimizer(
        model.named_parameters(),
        lr=args.lr,
        optimizer="muon",
        use_mantissa=True,
        momentum_dtype="bf16",
        weight_decay=0.0,
    )

    diffs = {d.strip().lower() for d in args.difficulties.split(",") if d.strip()}
    if "all" in diffs or "*" in diffs:
        diffs = None
    val_diffs = {d.strip().lower() for d in args.val_difficulties.split(",") if d.strip()} or None
    if val_diffs and ("all" in val_diffs or "*" in val_diffs):
        val_diffs = None
    train_pool = load_problems(args.train_data, diffs)
    val_pool = load_problems(args.val_data, val_diffs)[:100]
    print(
        f"[RLVR Data] train_pool={len(train_pool)} (diffs={sorted(diffs)}), val_pool={len(val_pool)} "
        f"fn_ratio={sum(r['is_fn_call'] for r in train_pool)/max(len(train_pool),1):.2f} "
        f"keep_kv={bool(args.keep_kv_cache)} pack_upd={args.pack_update_tokens}",
        flush=True,
    )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    passing_buf_path = args.save_dir / "verified_passing_traces.jsonl"
    metrics_log_path = args.save_dir / "rlvr_metrics.jsonl"

    rng = random.Random(args.seed)
    start_step = 1
    total_verified_saved = 0
    resume_path = args.ckpt_dir / f"{args.save_name}_resume.pth"
    if args.from_resume and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        _load_state_dict_checked(model, ck["model"], source=str(resume_path))
        refresh_fused_decode_projections(model)
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"]) + 1
        total_verified_saved = int(ck.get("total_verified_saved", 0))
        if ck.get("rng_state") is not None:
            rng.setstate(ck["rng_state"])
        print(f"[RLVR Resume] Restored full resume state from step {start_step - 1} (verified_saved={total_verified_saved})", flush=True)

    wasi_pool = ThreadPoolExecutor(max_workers=args.wasi_workers)
    keep_kv_cache = bool(args.keep_kv_cache)

    # Warmup WASI once
    if val_pool:
        judge_code_wasi(val_pool[0], val_pool[0]["ref_solution"], timeout_s=3)

    # Initial baseline val before step 1
    if val_pool and start_step == 1 and not args.skip_init_val:
        t_v = time.perf_counter()
        v_th = quick_val_eval(
            model, tokenizer, val_pool, wasi_pool,
            args.max_new_tokens, args.max_total_len, args.rollout_batch_size,
            thinking=True, keep_kv_cache=keep_kv_cache,
        )
        print(f"[Val step=0] think pass@1={v_th['pass@1']:.4f} ({v_th['passed']}/{v_th['tasks']}) "
              f"nonempty={v_th['nonempty_think']}/{v_th['tasks']} avg_tok={v_th['avg_tokens']} "
              f"diff={v_th['by_difficulty']} kind={v_th['by_kind']} "
              f"statuses={v_th['statuses']} ({time.perf_counter()-t_v:.1f}s)", flush=True)

    pause_marker = args.ckpt_dir / ".pause_request"
    fn_pool = [p for p in train_pool if p["is_fn_call"]]
    io_pool = [p for p in train_pool if not p["is_fn_call"]]
    last_nonzero_ent = 0.50

    try:
        for step in range(start_step, args.steps + 1):
            t_step = time.perf_counter()
            # Cosine LR schedule + entropy-floor protection against over-sharpening
            prog = (step - 1) / max(args.steps - 1, 1)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            step_temp = args.temperature
            if args.entropy_floor > 0.0 and last_nonzero_ent < args.entropy_floor:
                cur_lr *= 0.5
                step_temp = min(1.10, args.temperature + 0.12)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            # Sample balanced batch of problems (50% fn_call, 50% stdio when available)
            batch_probs = []
            for i in range(args.problems_per_step):
                if i % 2 == 0 and fn_pool:
                    batch_probs.append(rng.choice(fn_pool))
                elif io_pool:
                    batch_probs.append(rng.choice(io_pool))
                else:
                    batch_probs.append(rng.choice(train_pool))

            # Build G prompts per problem
            rollout_prompts = []
            rollout_meta = []
            for p_idx, prob in enumerate(batch_probs):
                thinking = rng.random() < args.think_ratio
                ptxt = format_prompt(tokenizer, prob, thinking=thinking)
                for _g in range(args.num_generations):
                    rollout_prompts.append(ptxt)
                    rollout_meta.append((p_idx, prob, thinking))

            # Overlapped GPU decode + async CPU WASI verification per sub-batch
            futs = [None] * len(rollout_prompts)
            raw_texts = [""] * len(rollout_prompts)

            def _on_rollout_batch(idxs, batch_items):
                for orig_idx, (_, comp, cap) in zip(idxs, batch_items):
                    _, prob, thinking = rollout_meta[orig_idx]
                    txt = tokenizer.decode(comp, skip_special_tokens=True)
                    raw_texts[orig_idx] = txt
                    futs[orig_idx] = wasi_pool.submit(score_trajectory, prob, txt, thinking, cap, 2)

            t_gen = time.perf_counter()
            gens = generate_batch_rollouts(
                model,
                tokenizer,
                rollout_prompts,
                max_new_tokens=args.max_new_tokens,
                max_total_len=args.max_total_len,
                temperature=step_temp,
                top_p=args.top_p,
                top_k=args.top_k,
                batch_size=args.rollout_batch_size,
                clear_cache_after=not keep_kv_cache,
                on_batch_complete=_on_rollout_batch,
            )
            gen_s = time.perf_counter() - t_gen
            total_gen_tok = sum(len(c) for _, c, _ in gens)

            # Drain remaining in-flight WASI verification futures (earlier batches ran overlapped!)
            t_ver = time.perf_counter()
            scored = [f.result() for f in futs]
            ver_s = time.perf_counter() - t_ver

            # Save verified passing clean trajectories to RFT buffer
            with passing_buf_path.open("a", encoding="utf-8") as pbf:
                for (_, prob, thinking), sc in zip(rollout_meta, scored):
                    if sc["passed"] and sc["rep_ratio"] >= 0.90:
                        conv = [
                            {"role": "system", "content": prob["system_prompt"]},
                            {"role": "user", "content": prob["user_prompt"]},
                        ]
                        if thinking and sc["thought"].strip():
                            conv.append({
                                "role": "assistant",
                                "content": f"```python\n{sc['code']}\n```",
                                "reasoning_content": sc["thought"].strip(),
                            })
                        else:
                            conv.append({"role": "assistant", "content": f"```python\n{sc['code']}\n```"})
                        pbf.write(json.dumps({
                            "step": step,
                            "problem_id": prob["id"],
                            "difficulty": prob["difficulty"],
                            "is_fn_call": prob["is_fn_call"],
                            "thinking": thinking,
                            "conversations": conv,
                        }, ensure_ascii=False) + "\n")
                        total_verified_saved += 1

            # Online RFT / Balanced-Negative RLVR advantage construction
            # Key invariants:
            # 1) Online boundary filter skips trivial all-pass (n_pass == G) problems
            # 2) Per-problem token-mass normalization prevents long traces from drowning crisp passes
            # 3) Negative unlearning token mass never exceeds neg_ratio * positive token mass
            active_trajs, group_pass_rates = build_rlvr_step_trajectories(
                gens,
                scored,
                problems_per_step=args.problems_per_step,
                num_generations=args.num_generations,
                max_total_len=args.max_total_len,
                neg_ratio=args.neg_ratio,
                skip_all_pass=bool(args.skip_all_pass),
                per_problem_norm=bool(args.per_problem_norm),
            )

            all_rewards = [s["reward"] for s in scored]
            pass_rate = sum(s["passed"] for s in scored) / max(len(scored), 1)
            unclosed_rate = sum(s["status"] == "unclosed_think" for s in scored) / max(len(scored), 1)

            t_upd = time.perf_counter()
            loss_val = 0.0
            ent_val = 0.0
            clip_frac = 0.0
            if active_trajs:
                try:
                    loss_val, ent_val, clip_frac = _run_policy_update(
                        model,
                        optimizer,
                        active_trajs,
                        ppo_epochs=args.ppo_epochs,
                        epsilon_low=args.epsilon_low,
                        epsilon_high=args.epsilon_high,
                        pack_update_tokens=args.pack_update_tokens,
                        pad_id=pad_id,
                    )
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    if hasattr(model, "_mxfp8_clear"):
                        model._mxfp8_clear()
                    if hasattr(model, "_decode_states_batched"):
                        model._decode_states_batched.clear()
                    if hasattr(model, "_decode_states"):
                        model._decode_states.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    keep_kv_cache = False
                    print("[RLVR OOM] Cleared persistent MXFP8 KV cache; retrying policy update without keeping KV cache.", flush=True)
                    loss_val, ent_val, clip_frac = _run_policy_update(
                        model,
                        optimizer,
                        active_trajs,
                        ppo_epochs=args.ppo_epochs,
                        epsilon_low=args.epsilon_low,
                        epsilon_high=args.epsilon_high,
                        pack_update_tokens=0,
                        pad_id=pad_id,
                    )
                if not keep_kv_cache:
                    gc.collect()
                    torch.cuda.empty_cache()
            if ent_val > 0.0:
                last_nonzero_ent = ent_val
            upd_s = time.perf_counter() - t_upd

            row_log = {
                "step": step,
                "lr": round(cur_lr, 8),
                "temp": round(step_temp, 3),
                "mean_reward": round(float(np.mean(all_rewards)), 4),
                "pass_rate": round(pass_rate, 4),
                "unclosed_rate": round(unclosed_rate, 4),
                "active_trajs": len(active_trajs),
                "total_trajs": len(scored),
                "avg_gen_tok": round(total_gen_tok / max(len(scored), 1), 1),
                "gen_tok_s": round(total_gen_tok / max(gen_s, 1e-6), 1),
                "loss": round(loss_val, 5),
                "entropy": round(ent_val, 4),
                "clip_frac": round(clip_frac, 4),
                "gen_s": round(gen_s, 1),
                "ver_s": round(ver_s, 1),
                "upd_s": round(upd_s, 1),
                "step_s": round(time.perf_counter() - t_step, 1),
                "verified_saved": total_verified_saved,
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            with metrics_log_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")
            print(
                f"[Step {step:4d}/{args.steps}] R={row_log['mean_reward']:+.3f} pass={pass_rate*100:5.1f}% "
                f"unclosed={unclosed_rate*100:4.1f}% active={len(active_trajs):2d}/{len(scored)} "
                f"tok={row_log['avg_gen_tok']:6.1f} ({row_log['gen_tok_s']:.0f} tok/s) "
                f"ent={ent_val:.3f} vram={row_log['vram_peak_gb']:.1f}G "
                f"(gen={gen_s:.1f}s ver={ver_s:.1f}s upd={upd_s:.1f}s)",
                flush=True,
            )

            paused = pause_marker.exists()
            if step % args.save_interval == 0 or step == args.steps or paused:
                save_checkpoint(
                    model, optimizer, step, args.save_dir, args.ckpt_dir, args.save_name,
                    args.config_path, row_log, rng_state=rng.getstate(), total_verified_saved=total_verified_saved,
                )
            if (step % args.eval_interval == 0 or step == args.steps) and val_pool and not paused:
                t_v = time.perf_counter()
                v_th = quick_val_eval(
                    model, tokenizer, val_pool, wasi_pool,
                    args.max_new_tokens, args.max_total_len, args.rollout_batch_size,
                    thinking=True, keep_kv_cache=keep_kv_cache,
                )
                print(
                    f"[Val step={step}] think pass@1={v_th['pass@1']:.4f} ({v_th['passed']}/{v_th['tasks']}) "
                    f"nonempty={v_th['nonempty_think']}/{v_th['tasks']} avg_tok={v_th['avg_tokens']} "
                    f"diff={v_th['by_difficulty']} kind={v_th['by_kind']} "
                    f"statuses={v_th['statuses']} ({time.perf_counter()-t_v:.1f}s)",
                    flush=True,
                )
                with metrics_log_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "val_think": v_th}) + "\n")
            if paused:
                pause_marker.unlink(missing_ok=True)
                print(f"[RLVR Paused] Verified save at step {step}.", flush=True)
                raise SystemExit(42)
    finally:
        wasi_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

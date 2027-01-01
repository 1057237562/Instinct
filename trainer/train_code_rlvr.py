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
    * Token-level loss normalization with optional trajectory length shaping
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
from model.mxfp8_cache import PersistentPagedRolloutEngine, install as install_mxfp8_cache
from scripts.wasi_lcb_judge import judge_code_wasi, score_trajectory, unique_5gram_ratio  # noqa: F401
from trainer.trainer_utils import build_optimizer, cast_training_parameters
from trainer import rlvr_policy

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

_COMPILED_LOGP_ENT = None
_COMPILED_LOGP_ENT_FAILED = False


def _logits_logp_and_ent_impl(
    logits: torch.Tensor,
    t_chunk: torch.Tensor,
    need_ent_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    lse = torch.logsumexp(logits, dim=-1)
    target_logit = logits.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)
    logp = target_logit - lse
    if need_ent_grad:
        log_probs = logits - lse.unsqueeze(-1)
        probs = torch.exp(log_probs)
        ent = -(probs * log_probs).sum(dim=-1)
    else:
        with torch.no_grad():
            log_probs = logits - lse.unsqueeze(-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs).sum(dim=-1)
    return logp, ent


def _logits_logp_and_ent(
    logits: torch.Tensor,
    t_chunk: torch.Tensor,
    use_compiled: bool,
    need_ent_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _COMPILED_LOGP_ENT, _COMPILED_LOGP_ENT_FAILED
    if use_compiled and not need_ent_grad and logits.is_cuda and not _COMPILED_LOGP_ENT_FAILED:
        try:
            if _COMPILED_LOGP_ENT is None:
                _COMPILED_LOGP_ENT = torch.compile(_logits_logp_and_ent_impl, dynamic=True)
            return _COMPILED_LOGP_ENT(logits, t_chunk)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            _COMPILED_LOGP_ENT_FAILED = True
            _COMPILED_LOGP_ENT = None
    return _logits_logp_and_ent_impl(logits, t_chunk, need_ent_grad=need_ent_grad)


def _lm_head_chunk_logp_and_ent(
    h_chunk: torch.Tensor,
    t_chunk: torch.Tensor,
    weight: torch.Tensor,
    use_cuda_amp: bool,
    use_compiled_loss: bool = False,
    need_ent_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_cuda_amp:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = F.linear(h_chunk, weight).float()
    else:
        logits = F.linear(h_chunk.to(weight.dtype), weight).float()
    return _logits_logp_and_ent(logits, t_chunk, use_compiled_loss, need_ent_grad=need_ent_grad)


def _chunked_lm_head_logps_and_ent(
    comp_hidden: torch.Tensor,
    comp_targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_size: int = 1024,
    use_compiled_loss: bool = False,
    need_ent_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log_probs and entropy without retaining [B, C, V] fp32 logits.

    Checkpointing each chunk ensures autograd discards each chunk's [B, chunk_size, V]
    FP32 logits during forward and recomputes only one chunk at a time during backward.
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
                use_compiled_loss,
                need_ent_grad,
                use_reentrant=False,
            )
        else:
            logp, ent = _lm_head_chunk_logp_and_ent(
                h_chunk, t_chunk, weight, use_cuda_amp, use_compiled_loss, need_ent_grad,
            )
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
    need_ent_grad: bool = False,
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
    valid_mask = torch.arange(padded_len, device=input_ids.device).unsqueeze(0) < orig_len
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
        hidden, _, moe_aux = model.model(input_ids=feed_ids, use_cache=False, token_mask=valid_mask)
    comp_hidden = hidden[:, prompt_len - 1 : orig_len - 1, :]  # [B, comp_len, H]
    comp_targets = input_ids[:, prompt_len:orig_len]           # [B, comp_len]
    assert comp_hidden.shape[1] == comp_len
    lp, ent = _chunked_lm_head_logps_and_ent(
        comp_hidden, comp_targets, model.lm_head.weight, chunk_size=chunk_size, need_ent_grad=need_ent_grad
    )
    model._last_chunked_moe_aux = moe_aux
    return lp, ent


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


def fixed_bucket_lens(pack_update_tokens: int) -> tuple[int, ...]:
    """Return 2-3 fixed FlexAttention/Inductor shape buckets up to `pack_update_tokens`."""
    cap = int(pack_update_tokens)
    if cap <= 0:
        return ()
    if cap >= 16384:
        return (4096, 8192, cap)
    if cap >= 8192:
        return (4096, cap)
    if cap >= 4096:
        return (2048, cap)
    return (cap,)


def _build_packed_block_tensors(
    block: list[tuple[int, list[int], list[int], float]],
    *,
    pad_id: int,
    pad_multiple: int,
    device: torch.device | str,
    fixed_buckets: tuple[int, ...] | None = None,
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
    padded_len = None
    if fixed_buckets:
        for b in fixed_buckets:
            if b >= raw_len:
                padded_len = b
                break
    if padded_len is None:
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
def _reference_logps(hidden, targets, weight, chunk_size):
    """Score frozen PPO targets without materializing unused vocabulary-wide entropy terms."""
    cuda = hidden.is_cuda
    result = []
    # A single autocast scope reuses the BF16 projection of a tied FP32 head.
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
        for start in range(0, hidden.shape[1], chunk_size):
            h = hidden[:, start : start + chunk_size]
            ids = targets[:, start : start + chunk_size]
            logits = F.linear(h if cuda else h.to(weight.dtype), weight).float()
            result.append(logits.gather(-1, ids.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1))
            del logits
    return torch.cat(result, dim=1)


@torch.no_grad()
def compute_packed_old_logps(
    model: InstinctForCausalLM,
    blocks: list[list[tuple[int, list[int], list[int], float]]],
    num_trajs: int,
    *,
    chunk_size: int = 1024,
    pad_id: int = 0,
    pad_multiple: int = 256,
    device: torch.device | str = "cuda",
    fixed_buckets: tuple[int, ...] | None = None,
    use_compiled_loss: bool = False,
) -> list[torch.Tensor]:
    """Compute detached reference old_logps for all trajectories using packed forward passes."""
    old_logps: list[torch.Tensor | None] = [None] * num_trajs
    use_cuda_amp = torch.device(device).type == "cuda"
    weight = model.lm_head.weight
    for block in blocks:
        feed_ids, seq_ids, spans = _build_packed_block_tensors(
            block, pad_id=pad_id, pad_multiple=pad_multiple, device=device, fixed_buckets=fixed_buckets,
        )
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            hidden, _, _ = model.model(input_ids=feed_ids, sequence_ids=seq_ids, use_cache=False)
        pos_indices: list[int] = []
        for offset, p_len, c_len, _traj_i, _adv in spans:
            h0 = offset + p_len - 1
            pos_indices.extend(range(h0, h0 + c_len))
        pos_idx_t = torch.tensor(pos_indices, dtype=torch.long, device=device)
        comp_hidden = hidden[0].index_select(0, pos_idx_t).unsqueeze(0)
        comp_targets = feed_ids[0, 1:].index_select(0, pos_idx_t).unsqueeze(0)
        lp_flat = _reference_logps(comp_hidden, comp_targets, weight, chunk_size).squeeze(0)
        cursor = 0
        for _offset, _p_len, c_len, traj_i, _adv in spans:
            old_logps[traj_i] = lp_flat[cursor : cursor + c_len]
            cursor += c_len
    return old_logps  # type: ignore[return-value]


def packed_dapo_block_backward(
    model: InstinctForCausalLM,
    block: list[tuple[int, list[int], list[int], float]],
    total_comp_tokens: int,
    *,
    epsilon_low: float,
    epsilon_high: float,
    old_logps_list: list[torch.Tensor] | None = None,
    chunk_size: int = 1024,
    pad_id: int = 0,
    pad_multiple: int = 256,
    device: torch.device | str = "cuda",
    trunk=None,
    fixed_buckets: tuple[int, ...] | None = None,
    use_compiled_loss: bool = False,
    entropy_coef: float = 0.0,
) -> tuple[float, float, int]:
    """Run one vectorized packed forward + DAPO clipped loss + optional entropy bonus + backward pass."""
    feed_ids, seq_ids, spans = _build_packed_block_tensors(
        block, pad_id=pad_id, pad_multiple=pad_multiple, device=device, fixed_buckets=fixed_buckets,
    )
    use_cuda_amp = torch.device(device).type == "cuda"
    active_trunk = model.model if trunk is None else trunk
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
        hidden, _, moe_aux = active_trunk(input_ids=feed_ids, sequence_ids=seq_ids, use_cache=False)

    pos_indices: list[int] = []
    adv_vals: list[float] = []
    for offset, p_len, c_len, _traj_i, adv in spans:
        h0 = offset + p_len - 1
        pos_indices.extend(range(h0, h0 + c_len))
        adv_vals.extend([float(adv)] * c_len)

    pos_idx_t = torch.tensor(pos_indices, dtype=torch.long, device=device)
    adv_t = torch.tensor(adv_vals, dtype=torch.float32, device=device)

    comp_hidden = hidden[0].index_select(0, pos_idx_t).unsqueeze(0)
    comp_targets = feed_ids[0, 1:].index_select(0, pos_idx_t).unsqueeze(0)

    weight = model.lm_head.weight
    denom = max(total_comp_tokens, 1)
    need_ent_grad = entropy_coef > 0.0
    new_lp, ent = _chunked_lm_head_logps_and_ent(
        comp_hidden,
        comp_targets,
        weight,
        chunk_size=chunk_size,
        use_compiled_loss=use_compiled_loss,
        need_ent_grad=need_ent_grad,
    )
    new_lp = new_lp.squeeze(0)
    ent = ent.squeeze(0)
    if old_logps_list is None:
        old_lp = new_lp.detach()
    else:
        old_lp = torch.cat([old_logps_list[traj_i] for _, _, _, traj_i, _ in spans], dim=0)
    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
    tok_loss = -torch.minimum(ratio * adv_t, clipped * adv_t)
    if need_ent_grad:
        tok_loss = tok_loss - float(entropy_coef) * ent
    block_loss = tok_loss.sum() / denom
    if (getattr(model.config, "use_moe", False) and moe_aux is not None
            and float(getattr(model.config, "router_aux_loss_coef", 0.0) or 0.0) > 0.0):
        block_comp_tokens = sum(c_len for _, _, c_len, _, _ in spans)
        block_loss = block_loss + moe_aux.float() * (float(block_comp_tokens) / float(denom))
    block_loss.backward()

    # Single GPU->CPU sync per block instead of 2x per trajectory
    ent_sum = ent.detach().sum()
    clip_sum = ((ratio < 1.0 - epsilon_low) | (ratio > 1.0 + epsilon_high)).sum()
    loss_val = float(block_loss.detach().item())
    ent_contrib = float(ent_sum.item()) / denom
    clip_count = int(clip_sum.item())
    return loss_val, ent_contrib, clip_count


def _soft_overlong_penalty(comp_len: int, max_new_tokens: int, buffer_frac: float, max_penalty: float) -> float:
    if max_new_tokens <= 0 or buffer_frac <= 0.0 or max_penalty <= 0.0:
        return 0.0
    buf = max(1, int(max_new_tokens * buffer_frac))
    thresh = max_new_tokens - buf
    if comp_len <= thresh:
        return 0.0
    return float(max_penalty) * min(1.0, (comp_len - thresh) / buf)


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
    min_rep_ratio: float = 0.68,
    advantage_mode: str = "rft_balanced",
    max_new_tokens: int = 0,
    overlong_buffer_frac: float = 0.15,
    overlong_penalty: float = 0.25,
    mask_truncated_nonloop: bool = False,
    length_norm_neg: bool = False,
    strict_pass_gate: bool = True,
    pass_len_bonus: float = 0.0,
    length_norm_pos: bool = False,
    budget_mix: tuple[float, ...] | None = None,
    diagnostics: dict | None = None,
) -> tuple[list[tuple[list[int], list[int], float]], list[float]]:
    """Construct boundary-filtered, mass-balanced RLVR trajectories for one step.

    Modes:
    - ``rft_balanced`` (legacy): positive reinforcement on clean passes + capped unclosed negatives.
    - ``dapo_centered`` (Dr.GRPO / DAPO): true group-relative centered advantages ``R_i - mean(R)``
      over informative (``0 < n_pass < G``) groups with soft overlong shaping, penalizing wrong
      algorithms and repetition/unclosed loops while capping total negative token mass to
      ``neg_ratio * pos_mass`` for Muon stability.
    """
    G = num_generations
    per_prob_pos: list[tuple[list[tuple[list[int], list[int], float]], int]] = []
    per_prob_neg: list[tuple[list[tuple[list[int], list[int], float]], int]] = []
    neg_trajs: list[tuple[list[int], list[int], float]] = []
    group_pass_rates: list[float] = []

    if advantage_mode == "dapo_centered":
        factors = []
        fallback_groups = 0
        for p_idx in range(problems_per_step):
            sl = slice(p_idx * G, (p_idx + 1) * G)
            g_scored = scored[sl]
            n_pass = sum(bool(s["passed"]) for s in g_scored)
            group_pass_rates.append(n_pass / max(G, 1))
            if skip_all_pass and n_pass >= G:
                continue
            if n_pass == 0:
                continue
            # Pre-compute min/max length among clean passing rollouts of this problem for
            # correctness-first within-group length shaping (never penalizes a lone Hard pass).
            clean_pass_lens = [
                len(gens[p_idx * G + offset][1])
                for offset in range(G)
                if g_scored[offset]["passed"]
                and float(g_scored[offset].get("rep_ratio", 1.0)) >= min_rep_ratio
            ]
            use_pass_len_bonus = (
                pass_len_bonus > 0.0
                and len(clean_pass_lens) >= 2
                and (max(clean_pass_lens) - min(clean_pass_lens)) >= 256
            )
            min_pass_len = min(clean_pass_lens) if use_pass_len_bonus else 0
            span_pass_len = (max(clean_pass_lens) - min_pass_len) if use_pass_len_bonus else 1

            rewards: list[float] = []
            valid_items: list[tuple[list[int], list[int], float, bool]] = []
            for offset in range(G):
                idx = p_idx * G + offset
                p_ids, c_ids, hit_cap = gens[idx]
                sc = g_scored[offset]
                rep = float(sc.get("rep_ratio", 1.0))
                if (
                    mask_truncated_nonloop
                    and hit_cap
                    and sc["status"] == "unclosed_think"
                    and rep >= min_rep_ratio
                ):
                    # DAPO Overlong Filtering: mask genuine non-looping truncated trajectories out
                    # of both group baseline and gradient updates so they do not compress depth.
                    continue
                is_pass = bool(sc["passed"])
                if is_pass:
                    if rep >= 0.50:
                        r = 1.0 - _soft_overlong_penalty(
                            len(c_ids), max_new_tokens, overlong_buffer_frac, overlong_penalty
                        )
                        # Only rank the passes used to define this range. Extrapolating
                        # to lower-diversity passes can make a correct reward negative.
                        if use_pass_len_bonus and rep >= min_rep_ratio:
                            rel = (len(c_ids) - min_pass_len) / max(span_pass_len, 1)
                            r += float(pass_len_bonus) * (0.5 - rel)
                    else:
                        r = 0.85
                elif sc["status"] in ("unclosed_think", "no_code"):
                    r = -0.50 if rep < 0.65 else -0.35
                else:
                    r = -0.35 if rep < 0.65 else -0.25
                rewards.append(r)
                if len(c_ids) >= 2 and len(p_ids) + len(c_ids) <= max_total_len:
                    valid_items.append((p_ids, c_ids, r, is_pass))
            # Masking can remove the only failed siblings. Respect skip_all_pass
            # here too, so length differences alone cannot trigger an update.
            if not valid_items or (skip_all_pass and all(item[3] for item in valid_items)):
                continue
            if budget_mix is not None:
                # Center and weight the same set after censorship and validity checks.
                rewards = [v[2] for v in valid_items]
            mean_r = sum(rewards) / max(len(rewards), 1)
            prob_pos: list[tuple[list[int], list[int], float]] = []
            prob_neg: list[tuple[list[int], list[int], float]] = []
            for p_ids, c_ids, r, is_pass in valid_items:
                adv = r - mean_r
                if adv > 1e-4:
                    if strict_pass_gate and not is_pass:
                        # Strict correctness gate: never positively reinforce wrong code even
                        # when unclosed sibling rollouts pull the group mean below r_failed.
                        continue
                    prob_pos.append((p_ids, c_ids, adv))
                elif adv < -1e-4:
                    if strict_pass_gate and is_pass:
                        # Strict pass floor: never negatively penalize a verified passing trace!
                        continue
                    prob_neg.append((p_ids, c_ids, adv))
            if length_norm_pos and prob_pos:
                avg_pos_len = sum(len(c) for _, c, _ in prob_pos) / len(prob_pos)
                prob_pos = [
                    (p, c, adv * math.sqrt(avg_pos_len / max(len(c), 1)))
                    for p, c, adv in prob_pos
                ]
            if length_norm_neg and prob_neg:
                avg_neg_len = sum(len(c) for _, c, _ in prob_neg) / len(prob_neg)
                prob_neg = [
                    (p, c, adv * (avg_neg_len / max(len(c), 1)))
                    for p, c, adv in prob_neg
                ]
            if prob_pos:
                pos_tok = sum(len(c) for _, c, _ in prob_pos)
                per_prob_pos.append((prob_pos, pos_tok))
                per_prob_neg.append((prob_neg, pos_tok))
                if budget_mix is not None:
                    n = len(valid_items)
                    hits = sum(v[3] for v in valid_items)
                    factors.append(rlvr_policy.budget_factor(n, hits, budget_mix))
                    fallback_groups += n <= max(k for k, w in zip(rlvr_policy.BUDGETS, budget_mix) if w)
                else:
                    factors.append(1.0)

        pos_trajs: list[tuple[list[int], list[int], float]] = []
        if per_prob_pos:
            avg_prob_tok = sum(tok for _, tok in per_prob_pos) / len(per_prob_pos)
            mean_factor = sum(factors) / len(factors)
            for (prob_pos, pos_tok), (prob_neg, _), factor in zip(per_prob_pos, per_prob_neg, factors):
                scale = (avg_prob_tok / max(pos_tok, 1)) if per_problem_norm else 1.0
                # Apply one multiplier to both signs before the global negative cap.
                scale *= factor / mean_factor
                pos_trajs.extend((p, c, w * scale) for p, c, w in prob_pos)
                neg_trajs.extend((p, c, w * scale) for p, c, w in prob_neg)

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
        if diagnostics is not None:
            diagnostics.update(update_groups=len(factors), budget_fallback_groups=fallback_groups,
                               budget_factor_min=min(factors, default=None),
                               budget_factor_max=max(factors, default=None),
                               positive_mass=sum(len(c) * w for _, c, w in active_trajs if w > 0),
                               negative_mass=sum(-len(c) * w for _, c, w in active_trajs if w < 0))
        return active_trajs, group_pass_rates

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

    pos_trajs = []
    if per_prob_pos:
        avg_prob_tok = sum(tok for _, tok in per_prob_pos) / len(per_prob_pos)
        for prob_pos, prob_tok in per_prob_pos:
            scale = (avg_prob_tok / max(prob_tok, 1)) if per_problem_norm else 1.0
            pos_trajs.extend((p, c, w * scale) for p, c, w in prob_pos)

    active_trajs = []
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


def rollout_wave_size(
    problems_per_step: int, num_generations: int, rollout_batch_size: int,
    *, sampled: int, informative: int, target: int, adaptive: bool, final_retry: bool = False,
) -> int:
    """Plan whole problem groups, keeping the original first wave and hard wave cap."""
    if sampled == 0:
        return problems_per_step
    missing = target - informative
    if missing <= 0:
        return 0
    # If a top-up already failed, spend the final allowed retry on a full wave.
    if not adaptive or informative == 0 or final_retry:
        return problems_per_step
    # Estimate groups needed from this step's mixed-pass rate. Round up to
    # full decode batches when possible so a short tail doesn't cost a full pass.
    groups = math.ceil(missing * sampled / informative)
    batches = math.ceil(groups * num_generations / rollout_batch_size)
    return min(problems_per_step, (batches * rollout_batch_size) // num_generations)


def sample_rlvr_batch(
    rng: random.Random,
    lanes: list[tuple[list[dict], float]],
    problems_per_step: int,
    *,
    curriculum_mode: str = "uniform",
    prob_stats: dict[str, list[int]] | None = None,
    excluded=(),
) -> list[dict]:
    """Sample a problem batch with optional platform balancing and MGPO frontier weighting."""
    if curriculum_mode == "frontier":
        return rlvr_policy.sample_frontier(rng, lanes, problems_per_step, prob_stats or {}, excluded)
    non_empty = [(pool, w) for pool, w in lanes if pool and w > 0.0]
    if not non_empty:
        return []
    lane_weights = [w for _, w in non_empty]
    tot_w = sum(lane_weights)
    lane_probs = [w / tot_w for w in lane_weights]

    def _prob_weight(p: dict) -> float:
        if curriculum_mode != "mgpo" or prob_stats is None:
            return 1.0
        st = prob_stats.get(str(p.get("id", "")))
        if not st or st[0] <= 0:
            return 1.0
        att, pas = st[0], st[1]
        if pas >= att and att >= 8:
            return 0.05
        if pas == 0 and att >= 16:
            return 0.15
        rate = pas / att
        return 0.50 + 3.0 * rate * (1.0 - rate)

    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    for _ in range(problems_per_step):
        # Pick lane according to lane_probs
        u = rng.random()
        acc = 0.0
        pool = non_empty[-1][0]
        for cand_pool, lp in zip((p for p, _ in non_empty), lane_probs):
            acc += lp
            if u <= acc:
                pool = cand_pool
                break
        # Tournament sample of up to 8 distinct candidates from the lane weighted by MGPO score
        k = min(8, len(pool))
        cands = rng.sample(pool, k)
        # Prefer unseen-in-batch candidates
        unseen = [c for c in cands if str(c.get("id", "")) not in chosen_ids]
        if unseen:
            cands = unseen
        if curriculum_mode == "mgpo" and prob_stats is not None:
            wts = [_prob_weight(c) for c in cands]
            pick = rng.choices(cands, weights=wts, k=1)[0]
        else:
            pick = cands[0]
        chosen.append(pick)
        chosen_ids.add(str(pick.get("id", "")))
    return chosen


def validate_eval_pool(train_pool: list[dict], val_pool: list[dict]) -> None:
    """Fail before generation on empty, duplicate, overlapping or ungradable validation."""
    if not val_pool:
        raise ValueError("No validation tasks survived loading and difficulty filtering")

    def body(row):
        q = (row.get("user_prompt") or "").strip().removeprefix("### Question:")
        return " ".join(q.partition("### Format:")[0].lower().split())

    training_ids = {str(row["id"]) for row in train_pool if row.get("id") is not None}
    prompts = {body(row) for row in train_pool}
    ids = set()
    for row in val_pool:
        key = str(row.get("id", "")).strip()
        prompt = body(row)
        if not key or key in ids or not prompt or prompt in prompts:
            raise ValueError(f"Duplicate, overlapping or missing validation task: {key}")
        if key in training_ids and not key.startswith("row_"):
            raise ValueError(f"Validation ID also in training: {key}")
        if not row.get("test_code") and (
            not row.get("inputs") or len(row["inputs"]) != len(row.get("outputs") or [])
        ):
            raise ValueError(f"No matching validation tests: {key}")
        ids.add(key)
        prompts.add(prompt)


def load_problems(path: Path, difficulties: set[str] | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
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


def _set_grad_checkpoint(model: InstinctForCausalLM, mode: int) -> None:
    mode = int(mode)
    if hasattr(model, "config") and hasattr(model.config, "use_grad_checkpoint"):
        model.config.use_grad_checkpoint = mode
    trunk = getattr(model, "model", None)
    trunk = getattr(trunk, "original", trunk)
    for layer in getattr(trunk, "layers", ()):
        if hasattr(layer, "use_grad_checkpoint"):
            layer.use_grad_checkpoint = mode
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "use_grad_checkpoint"):
            attn.use_grad_checkpoint = mode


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
    rollout_engine: PersistentPagedRolloutEngine | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> dict:
    prompts = [format_prompt(tokenizer, p, thinking=thinking) for p in val_problems]
    futs = [None] * len(val_problems)

    if rollout_engine is not None:
        def _on_val_item(orig_idx, item):
            _, comp, cap = item
            text = tokenizer.decode(comp, skip_special_tokens=True)
            futs[orig_idx] = wasi_pool.submit(score_trajectory, val_problems[orig_idx], text, thinking, cap, 3)

        gens = rollout_engine.generate_tokens(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p if temperature > 0.0 else 1.0,
            top_k=0,
            seed=42,
            on_complete=_on_val_item,
        )
    else:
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
            temperature=temperature,
            top_p=top_p if temperature > 0.0 else 1.0,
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


def save_checkpoint(model, optimizer, step: int, save_dir: Path, ckpt_dir: Path, name: str, config_path: Path, meta: dict, rng_state=None, total_verified_saved: int = 0, prob_stats: dict | None = None):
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
    if tmp_l.exists():
        tmp_l.unlink()
    try:
        os.link(weights_path, tmp_l)
    except OSError:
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
    # Full resume state (weights + optimizer + rng + step cursor + curriculum stats)
    resume_payload = {
        "step": step,
        "total_verified_saved": total_verified_saved,
        "model": resume_state,
        "optimizer": optimizer.state_dict(),
        "rng_state": rng_state,
        "prob_stats": prob_stats or {},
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
    chunk_size: int = 1024,
    trunk=None,
    fixed_buckets: tuple[int, ...] | None = None,
    use_compiled_loss: bool = False,
    ppo_minibatches: int = 1,
    entropy_coef: float = 0.0,
    device: torch.device | str = "cuda",
    shuffle_seed: int = 0,
) -> tuple[float, float, float]:
    use_packing = pack_update_tokens > 0
    eff_mb = max(1, min(int(ppo_minibatches), len(active_trajs)))
    need_old_lp = (ppo_epochs > 1) or (eff_mb > 1)
    eff_buckets = fixed_buckets if fixed_buckets is not None else (
        fixed_bucket_lens(pack_update_tokens) if use_packing else None
    )

    old_logps_list = None
    if need_old_lp:
        model.eval()
        if use_packing:
            full_blocks = pack_trajectories(active_trajs, pack_update_tokens)
            old_logps_list = compute_packed_old_logps(
                model,
                full_blocks,
                len(active_trajs),
                chunk_size=chunk_size,
                pad_id=pad_id,
                device=device,
                fixed_buckets=eff_buckets,
                use_compiled_loss=use_compiled_loss,
            )
        else:
            old_logps_list = []
            with torch.no_grad():
                for p_ids, c_ids, _ in active_trajs:
                    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    lp, _ = chunked_token_logps(model, full, len(p_ids), chunk_size=chunk_size, pad_id=pad_id)
                    old_logps_list.append(lp.squeeze(0).detach())

    model.train()
    loss_val = 0.0
    ent_val = 0.0
    clip_frac = 0.0
    mb_rng = random.Random(shuffle_seed)
    base_indices = list(range(len(active_trajs)))

    for _ep in range(ppo_epochs):
        if eff_mb > 1:
            mb_rng.shuffle(base_indices)
        # Partition into eff_mb balanced slices
        chunks: list[list[int]] = [base_indices[m::eff_mb] for m in range(eff_mb)]
        ep_loss_sum = 0.0
        ep_ent_sum = 0.0
        ep_clip_sum = 0
        ep_tok_sum = 0
        for mb_idxs in chunks:
            if not mb_idxs:
                continue
            mb_trajs = [active_trajs[i] for i in mb_idxs]
            mb_old_lps = [old_logps_list[i] for i in mb_idxs] if old_logps_list is not None else None
            mb_comp_tokens = sum(len(c_ids) for _, c_ids, _ in mb_trajs)
            optimizer.zero_grad(set_to_none=True)
            mb_loss = 0.0
            mb_ent = 0.0
            mb_clip = 0
            if use_packing:
                mb_blocks = pack_trajectories(mb_trajs, pack_update_tokens)
                for block in mb_blocks:
                    b_loss, b_ent, b_clip = packed_dapo_block_backward(
                        model,
                        block,
                        mb_comp_tokens,
                        epsilon_low=epsilon_low,
                        epsilon_high=epsilon_high,
                        old_logps_list=mb_old_lps,
                        chunk_size=chunk_size,
                        pad_id=pad_id,
                        device=device,
                        trunk=trunk,
                        fixed_buckets=eff_buckets,
                        use_compiled_loss=use_compiled_loss,
                        entropy_coef=entropy_coef,
                    )
                    mb_loss += b_loss
                    mb_ent += b_ent
                    mb_clip += b_clip
            else:
                need_ent_grad = entropy_coef > 0.0
                for traj_i, (p_ids, c_ids, adv) in enumerate(mb_trajs):
                    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    new_lp, ent = chunked_token_logps(
                        model, full, len(p_ids), chunk_size=chunk_size, pad_id=pad_id, need_ent_grad=need_ent_grad
                    )
                    new_lp = new_lp.squeeze(0)
                    ent = ent.squeeze(0)
                    old_lp = new_lp.detach() if mb_old_lps is None else mb_old_lps[traj_i]
                    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
                    surr1 = ratio * adv
                    surr2 = clipped * adv
                    tok_loss = -torch.minimum(surr1, surr2)
                    if need_ent_grad:
                        tok_loss = tok_loss - float(entropy_coef) * ent
                    scaled_loss = tok_loss.sum() / max(mb_comp_tokens, 1)
                    moe_aux = getattr(model, "_last_chunked_moe_aux", None)
                    if (getattr(model.config, "use_moe", False) and moe_aux is not None
                            and float(getattr(model.config, "router_aux_loss_coef", 0.0) or 0.0) > 0.0):
                        scaled_loss = scaled_loss + moe_aux.float() * (float(len(c_ids)) / float(max(mb_comp_tokens, 1)))
                    scaled_loss.backward()
                    mb_loss += float(scaled_loss.detach().item())
                    mb_ent += float(ent.detach().sum().item()) / max(mb_comp_tokens, 1)
                    mb_clip += int(((ratio < 1.0 - epsilon_low) | (ratio > 1.0 + epsilon_high)).sum().item())
                    del full, new_lp, ent, old_lp, log_ratio, ratio, clipped, surr1, surr2, tok_loss, scaled_loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # Keep preallocated fused QKV, Gate+Up, & embed/LM-head decode buffers in sync in-place (preserves CUDA graph addresses)
            refresh_fused_decode_projections(model)
            ep_loss_sum += mb_loss * mb_comp_tokens
            ep_ent_sum += mb_ent * mb_comp_tokens
            ep_clip_sum += mb_clip
            ep_tok_sum += mb_comp_tokens
        loss_val = ep_loss_sum / max(ep_tok_sum, 1)
        ent_val = ep_ent_sum / max(ep_tok_sum, 1)
        clip_frac = ep_clip_sum / max(ep_tok_sum, 1)
    del old_logps_list
    return loss_val, ent_val, clip_frac


def build_parser() -> argparse.ArgumentParser:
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
    ap.add_argument("--rollout_decode_warps", type=int, choices=(2, 4), default=None,
                    help="Override the Triton warp count for persistent paged D96 rollout attention")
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
    ap.add_argument("--ppo_minibatches", type=int, default=1, help="Split active trajectories into K mini-batches per PPO epoch so Clip-Higher activates cleanly")
    ap.add_argument("--advantage_mode", choices=["rft_balanced", "dapo_centered"], default="rft_balanced", help="Advantage estimator: legacy positive-weighted RFT or Dr.GRPO/DAPO centered group advantage")
    ap.add_argument("--entropy_coef", type=float, default=0.0, help="Adaptive differentiable entropy bonus coefficient when policy entropy < target_entropy (0 disables)")
    ap.add_argument("--target_entropy", type=float, default=0.34, help="Target entropy threshold for adaptive entropy controller")
    ap.add_argument("--overlong_buffer_frac", type=float, default=0.15, help="DAPO soft overlong shaping buffer fraction of max_new_tokens")
    ap.add_argument("--overlong_penalty", type=float, default=0.25, help="Maximum soft overlong reward penalty near max_new_tokens")
    ap.add_argument("--curriculum_mode", choices=["uniform", "mgpo", "frontier"], default="uniform",
                    help="Training problem sampler: uniform, MGPO tournament or frontier by pass history")
    ap.add_argument("--budget_mix", type=rlvr_policy.parse_budget_mix, default=None,
                    help="Opt-in relative group weighting for pass@1,2,5 e.g. 0.65,0.25,0.10")
    ap.add_argument("--replay_groups", type=Path, default=None,
                    help="Reuse a fixed-wave frontier run's rlvr_metrics.jsonl problem IDs and think modes")
    ap.add_argument("--platform_balance", type=int, default=0, help="Balance sampling across LeetCode/fn (35%%), AtCoder (30%%), and Codeforces/other (35%%)")
    ap.add_argument("--min_informative_probs", type=int, default=0, help="DAPO dynamic oversampling: keep drawing rollout waves until >= N problems have 0 < n_pass < G (0 disables)")
    ap.add_argument("--max_oversample_waves", type=int, default=2, help="Maximum extra rollout waves per step when dynamic oversampling is enabled")
    ap.add_argument("--adaptive_oversampling", action="store_true",
                    help="Size extra waves by the remaining mixed-pass target and observed yield. Keeps G and the wave limit fixed.")
    ap.add_argument("--val_temperature", type=float, default=0.0, help="Sampling temperature for quick_val_eval (0.0=greedy, e.g. 0.6 for long-CoT)")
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
    ap.add_argument("--keep_kv_cache", type=int, default=1, help="Keep MXFP8 KV cache and captured CUDA decode graph alive across steps (auto-clears on OOM)")
    ap.add_argument("--continuous_rollouts", type=int, default=1, help="Use PersistentPagedRolloutEngine (continuous slot-refill paged MXFP8 + CUDA-graphed sampling + 8x group-broadcast prefill)")
    ap.add_argument("--kv_budget_gb", type=float, default=0.0, help="Explicit VRAM cap in GiB for PersistentPagedRolloutEngine page pool (0 = auto 38%% of free VRAM)")
    ap.add_argument("--check_interval", type=int, default=16, help="CUDA-graph decode steps per D2H sync in continuous rollouts")
    ap.add_argument("--grad_checkpoint", type=int, default=2, choices=[0, 1, 2, 3, 4], help="Activation checkpoint mode during policy update (0=none, 2=full, 3=Dense MFU SAC, 4=bounded SAC)")
    ap.add_argument("--compile_update", type=int, default=1, help="Compile policy-update trunk with fixed-bucket packed FlexAttention (keeps eval CUDA decode graph separate)")
    ap.add_argument("--lm_head_chunk_size", type=int, default=1024, help="Token chunk width for chunked LM-head logp+entropy during policy update")
    ap.add_argument("--pack_update_tokens", type=int, default=8192, help="Pack active trajectories up to N tokens per FlexAttention forward/backward block (0 disables packing)")
    ap.add_argument("--skip_all_pass", type=int, default=1, help="Online dynamic boundary filter: skip trivial n_pass == G (all-pass) problems from policy updates")
    ap.add_argument("--per_problem_norm", type=int, default=1, help="Normalize positive token mass per problem so long traces cannot drown out concise verified passes")
    ap.add_argument("--mask_truncated_nonloop", type=int, default=0, help="DAPO Overlong Filtering: mask cap-truncated non-looping unclosed_think trajectories out of baseline and loss so RLVR does not compress thinking depth")
    ap.add_argument("--length_norm_neg", type=int, default=0, help="Normalize per-trajectory negative advantage by completion length so long failed attempts do not receive disproportionate length-compressing negative mass")
    ap.add_argument("--pass_len_bonus", type=float, default=0.0, help="Correctness-first within-group length bonus amplitude among >=2 clean passing rollouts of the same problem (0 disables; never penalizes lone Hard passes)")
    ap.add_argument("--length_norm_pos", type=int, default=0, help="Mild sqrt length balance across positive passing trajectories of the same problem so rambling passes do not drown out concise passes")
    ap.add_argument("--optimizer", choices=["muon", "adamw"], default="muon", help="Optimizer: muon (default BatchedMuon) or adamw")
    ap.add_argument("--weight_decay", type=float, default=0.0, help="Optimizer weight decay (default 0.0)")
    ap.add_argument("--fp32_master_weights", type=int, default=0, help="Keep lossless CPU FP32 master weights & optimizer states while running live CUDA model in BF16 IEEE RTN (eliminates BatchedMuon BF16 truncation-toward-zero shock)")
    ap.add_argument("--train_policy", default="full", help="Named trainability policy from trainer.moe_trainability (e.g. full, moe_pilot_down_only, moe_pilot_down_and_router, dense_control_down_only, routed_all)")
    ap.add_argument("--router_lr", type=float, default=None, help="Independent LR for mlp.gate.weight")
    ap.add_argument("--routed_lr_scale", type=float, default=1.0, help="Optional LR scale for routed MoE params")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    try:
        rlvr_policy.validate_policy(args)
    except ValueError as exc:
        ap.error(str(exc))
    if min(args.problems_per_step, args.num_generations, args.rollout_batch_size) < 1:
        ap.error("problems_per_step, num_generations and rollout_batch_size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    active_grad_ckpt = int(args.grad_checkpoint)
    cfg_dict = json.loads(args.config_path.read_text(encoding="utf-8"))
    cfg_dict["use_grad_checkpoint"] = active_grad_ckpt
    cfg_dict["dropout"] = 0.0
    if int(cfg_dict.get("max_position_embeddings", 0)) < int(args.max_total_len):
        cfg_dict["max_position_embeddings"] = int(args.max_total_len)
    lm_cfg = InstinctConfig(**cfg_dict)
    lm_cfg.use_grad_checkpoint = active_grad_ckpt

    from trainer.trainer_utils import validate_tokenizer_vocab_size
    tok_dir = args.tokenizer_path or (ROOT / ("model_v3" if lm_cfg.vocab_size == 24576 and (ROOT / "model_v3").is_dir() else "model"))
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    validate_tokenizer_vocab_size(tokenizer, lm_cfg.vocab_size, source="RLVR model")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model = InstinctForCausalLM(lm_cfg)
    sd = torch.load(args.init_weights, map_location="cpu", weights_only=True)
    _load_state_dict_checked(model, sd, source=str(args.init_weights))
    del sd
    print(f"[RLVR Init] Loaded {args.init_weights} (strict parity verified)", flush=True)
    model = model.to(device="cuda")
    use_fp32_master = bool(args.fp32_master_weights)
    if args.optimizer == "muon" and not use_fp32_master:
        os.environ.setdefault("INSTINCT_MUON_BACKEND", "batched")
        os.environ.setdefault("INSTINCT_MUON_MANTISSA", "1")
        os.environ.setdefault("INSTINCT_MUON_MOMENTUM_DTYPE", "bf16")
        os.environ.setdefault("INSTINCT_MUON_FUSED_UPDATES", "auto")
        os.environ.setdefault("INSTINCT_MUON_NS_BACKEND", "auto")
    else:
        os.environ["INSTINCT_MUON_MANTISSA"] = "0"
    os.environ.setdefault("INSTINCT_FLEX_AUTOTUNE", "0")
    # Cast hidden 2D matrices to BF16 while keeping embeddings/norms FP32
    cast_training_parameters(model, "bf16")
    if getattr(args, "train_policy", "full") != "full":
        from trainer.moe_trainability import apply_train_policy
        pinfo = apply_train_policy(model, args.train_policy, router_active=True)
        print(
            f"[RLVR Policy] policy={args.train_policy} trainable={pinfo['trainable_params']:,} "
            f"({pinfo['trainable_tensors']} tensors, frozen={pinfo['frozen_tensors']})",
            flush=True,
        )

    # Enable fused inference RMSNorm/SwiGLU/QKNormRoPE+AddNorm kernels + fused QKV/GateUp/Embed decode buffers
    optimize_inference(model, "auto")

    # Install fallback static MXFP8 KV cache (used only when continuous_rollouts=0 or after OOM fallback)
    if not args.continuous_rollouts:
        install_mxfp8_cache(model, args.max_total_len, args.max_total_len, free_ratio=0.92)

    if use_fp32_master:
        from trainer.train_opd import FP32MasterWeightOptimizer
        optimizer = FP32MasterWeightOptimizer(
            model,
            lr=args.lr,
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            router_lr=getattr(args, "router_lr", None),
            routed_lr_scale=float(getattr(args, "routed_lr_scale", 1.0)),
        )
        master_gb = sum(mp.numel() * 4 for _, _, mp in optimizer._pairs) / (1024 ** 3)
        print(
            f"[RLVR Opt] FP32 CPU master weights active ({len(optimizer._pairs)} params, "
            f"{master_gb:.2f} GiB host RAM; live CUDA weights in bf16 IEEE RTN, opt={args.optimizer})",
            flush=True,
        )
    elif args.optimizer == "muon":
        optimizer = build_optimizer(
            model.named_parameters(),
            lr=args.lr,
            optimizer="muon",
            use_mantissa=True,
            momentum_dtype="bf16",
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = build_optimizer(
            model.named_parameters(),
            lr=args.lr,
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
        )

    diffs = {d.strip().lower() for d in args.difficulties.split(",") if d.strip()}
    if "all" in diffs or "*" in diffs:
        diffs = None
    val_diffs = {d.strip().lower() for d in args.val_difficulties.split(",") if d.strip()} or None
    if val_diffs and ("all" in val_diffs or "*" in val_diffs):
        val_diffs = None
    train_pool = load_problems(args.train_data, diffs)
    val_pool = load_problems(args.val_data, val_diffs)
    validate_eval_pool(train_pool, val_pool)
    by_id, replay, policy = rlvr_policy.prepare_policy(args, train_pool)
    if policy:
        closing_ids = tokenizer.encode("</think>", add_special_tokens=False)
        print(f"[RLVR Policy] {policy}", flush=True)
    print(
        f"[RLVR Data] train_pool={len(train_pool)} (diffs={sorted(diffs) if diffs else ['all']}), val_pool={len(val_pool)} "
        f"fn_ratio={sum(r['is_fn_call'] for r in train_pool)/max(len(train_pool),1):.2f} "
        f"adv={args.advantage_mode} curr={args.curriculum_mode} plat_bal={bool(args.platform_balance)} "
        f"mb={args.ppo_minibatches} ent_coef={args.entropy_coef}@{args.target_entropy} "
        f"keep_kv={bool(args.keep_kv_cache)} pack_upd={args.pack_update_tokens} "
        f"adaptive_oversampling={args.adaptive_oversampling}",
        flush=True,
    )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    passing_buf_path = args.save_dir / "verified_passing_traces.jsonl"
    metrics_log_path = args.save_dir / "rlvr_metrics.jsonl"

    rng = random.Random(args.seed)
    start_step = 1
    total_verified_saved = 0
    prob_stats: dict[str, list[int]] = {}
    resume_path = args.ckpt_dir / f"{args.save_name}_resume.pth"
    last_nonzero_ent = 0.50
    if args.from_resume and policy and not resume_path.exists():
        raise FileNotFoundError(resume_path)
    if args.from_resume and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        rlvr_policy.check_resume_policy(ck.get("meta") or {}, policy)
        if policy:
            last_nonzero_ent = float(ck["meta"]["last_nonzero_ent"])
        _load_state_dict_checked(model, ck["model"], source=str(resume_path))
        optimizer.load_state_dict(ck["optimizer"])
        refresh_fused_decode_projections(model)
        start_step = int(ck["step"]) + 1
        total_verified_saved = int(ck.get("total_verified_saved", 0))
        if ck.get("rng_state") is not None:
            rng.setstate(ck["rng_state"])
        if isinstance(ck.get("prob_stats"), dict):
            prob_stats = {str(k): [int(v[0]), int(v[1])] for k, v in ck["prob_stats"].items()}
        del ck
        print(
            f"[RLVR Resume] Restored full resume state from step {start_step - 1} "
            f"(verified_saved={total_verified_saved}, tracked_probs={len(prob_stats)})",
            flush=True,
        )

    wasi_pool = ThreadPoolExecutor(max_workers=args.wasi_workers)
    keep_kv_cache = bool(args.keep_kv_cache)

    # Compile a separate training trunk reference (keeps eval model.model untouched for CUDA graph decode).
    # Keep chunked LM-head loss eager inside torch.utils.checkpoint to avoid PyTorch 2.12 recompute early_stop bugs.
    train_trunk = None
    use_compiled_loss = False
    if args.compile_update and args.pack_update_tokens > 0 and torch.cuda.is_available():
        try:
            train_trunk = torch.compile(model.model, dynamic=False)
            print(
                f"[RLVR Compile] Enabled torch.compile policy-update trunk "
                f"(buckets={fixed_bucket_lens(args.pack_update_tokens)}, grad_ckpt={active_grad_ckpt}, "
                f"lm_chunk={args.lm_head_chunk_size})",
                flush=True,
            )
        except Exception as exc:
            train_trunk = None
            print(f"[RLVR Compile] Unavailable ({type(exc).__name__}: {str(exc)[:140]}); using eager policy update.", flush=True)

    # Allocate persistent paged MXFP8 continuous rollout engine after optimizer state reservation
    rollout_engine: PersistentPagedRolloutEngine | None = None
    if args.continuous_rollouts and keep_kv_cache and torch.cuda.is_available():
        try:
            rollout_engine = PersistentPagedRolloutEngine(
                model,
                tokenizer,
                context=args.max_total_len,
                batch_size=args.rollout_batch_size,
                check_interval=args.check_interval,
                kv_budget_gb=args.kv_budget_gb,
                verbose=True,
                decode_warps=args.rollout_decode_warps,
            )
        except Exception as exc:
            rollout_engine = None
            print(
                f"[RLVR Paged Rollout Engine] Init failed ({type(exc).__name__}: {str(exc)[:140]}); "
                f"falling back to static MXFP8 batches.",
                flush=True,
            )
            install_mxfp8_cache(model, args.max_total_len, args.max_total_len, free_ratio=0.92)

    # Warmup WASI once
    if val_pool:
        judge_code_wasi(val_pool[0], val_pool[0]["ref_solution"], timeout_s=3)

    # Initial baseline val before step 1
    if val_pool and start_step == 1 and not args.skip_init_val:
        t_v = time.perf_counter()
        v_th = quick_val_eval(
            model, tokenizer, val_pool, wasi_pool,
            args.max_new_tokens, args.max_total_len, args.rollout_batch_size,
            thinking=True, keep_kv_cache=keep_kv_cache, rollout_engine=rollout_engine,
            temperature=args.val_temperature, top_p=args.top_p,
        )
        print(f"[Val step=0] think pass@1={v_th['pass@1']:.4f} ({v_th['passed']}/{v_th['tasks']}) "
              f"nonempty={v_th['nonempty_think']}/{v_th['tasks']} avg_tok={v_th['avg_tokens']} "
              f"diff={v_th['by_difficulty']} kind={v_th['by_kind']} "
              f"statuses={v_th['statuses']} ({time.perf_counter()-t_v:.1f}s)", flush=True)

    pause_marker = args.ckpt_dir / ".pause_request"
    fn_pool = [p for p in train_pool if p["is_fn_call"]]
    io_pool = [p for p in train_pool if not p["is_fn_call"]]
    if args.platform_balance:
        lc_fn_pool = [p for p in train_pool if p.get("platform") == "leetcode" or p["is_fn_call"]]
        atc_pool = [p for p in train_pool if p.get("platform") == "atcoder" and not p["is_fn_call"]]
        other_io_pool = [p for p in train_pool if not p["is_fn_call"] and p.get("platform") != "atcoder"]
        sampling_lanes = [
            (lc_fn_pool, 0.35),
            (atc_pool, 0.30),
            (other_io_pool, 0.35),
        ]
        print(
            f"[RLVR Lanes] leetcode/fn={len(lc_fn_pool)} (35%), atcoder={len(atc_pool)} (30%), "
            f"cf/other={len(other_io_pool)} (35%)",
            flush=True,
        )
    else:
        sampling_lanes = [(fn_pool, 0.50), (io_pool, 0.50)] if (fn_pool and io_pool) else [(train_pool, 1.0)]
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
            # Adaptive differentiable entropy controller (only active when entropy dips below target_entropy)
            eff_ent_coef = 0.0
            if args.entropy_coef > 0.0 and last_nonzero_ent < args.target_entropy:
                deficit = (args.target_entropy - last_nonzero_ent) / max(args.target_entropy * 0.5, 1e-3)
                eff_ent_coef = args.entropy_coef * min(2.0, max(0.0, deficit))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # Rollout + overlapped verification (with optional DAPO dynamic oversampling waves)
            all_gens: list[tuple[list[int], list[int], bool]] = []
            all_scored: list[dict] = []
            all_meta: list[tuple[int, dict, bool]] = []
            group_plan = []
            history_bins = []
            used_ids = set()
            total_probs_sampled = 0
            informative_probs = 0
            wave_sizes = []
            wave_informative = []
            preemptions = discarded_tokens = 0
            gen_s = 0.0
            ver_s = 0.0
            max_waves = 1 + (max(0, int(args.max_oversample_waves)) if args.min_informative_probs > 0 else 0)

            for wave in range(max_waves):
                wave_size = rollout_wave_size(
                    args.problems_per_step, args.num_generations, args.rollout_batch_size,
                    sampled=total_probs_sampled, informative=informative_probs,
                    target=args.min_informative_probs, adaptive=args.adaptive_oversampling,
                    final_retry=wave > 1 and wave == max_waves - 1,
                )
                if wave_size == 0:
                    break
                if replay:
                    batch_probs = [by_id[pid] for pid, _ in replay[step]]
                else:
                    batch_probs = sample_rlvr_batch(
                        rng, sampling_lanes, wave_size,
                        curriculum_mode=args.curriculum_mode, prob_stats=prob_stats,
                        excluded=used_ids,
                    )
                rollout_prompts = []
                rollout_meta = []
                for local_idx, prob in enumerate(batch_probs):
                    thinking = replay[step][local_idx][1] if replay else rng.random() < args.think_ratio
                    if policy:
                        pid = str(prob["id"])
                        used_ids.add(pid)
                        group_plan.append([pid, thinking])
                        history_bins.append(rlvr_policy.bucket(prob_stats.get(pid)))
                    ptxt = format_prompt(tokenizer, prob, thinking=thinking)
                    for _g in range(args.num_generations):
                        rollout_prompts.append(ptxt)
                        rollout_meta.append((total_probs_sampled + local_idx, prob, thinking))

                futs = [None] * len(rollout_prompts)
                t_gen_w = time.perf_counter()
                if rollout_engine is not None:
                    def _on_rollout_item(orig_idx, item, _meta=rollout_meta, _futs=futs):
                        _, comp, cap = item
                        _, prob, thinking = _meta[orig_idx]
                        txt = tokenizer.decode(comp, skip_special_tokens=True)
                        _futs[orig_idx] = wasi_pool.submit(score_trajectory, prob, txt, thinking, cap, 2)

                    wave_gens = rollout_engine.generate_tokens(
                        rollout_prompts,
                        max_new_tokens=args.max_new_tokens,
                        temperature=step_temp,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        seed=args.seed + step * 1009 + wave * 97,
                        on_complete=_on_rollout_item,
                    )
                    preemptions += rollout_engine.last_preemptions
                    discarded_tokens += rollout_engine.last_discarded_tokens
                else:
                    def _on_rollout_batch(idxs, batch_items, _meta=rollout_meta, _futs=futs):
                        for orig_idx, (_, comp, cap) in zip(idxs, batch_items):
                            _, prob, thinking = _meta[orig_idx]
                            txt = tokenizer.decode(comp, skip_special_tokens=True)
                            _futs[orig_idx] = wasi_pool.submit(score_trajectory, prob, txt, thinking, cap, 2)

                    wave_gens = generate_batch_rollouts(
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
                gen_s += time.perf_counter() - t_gen_w

                t_ver_w = time.perf_counter()
                wave_scored = [f.result() for f in futs]
                ver_s += time.perf_counter() - t_ver_w

                # Update per-problem MGPO stats and count informative (0 < n_pass < G) groups
                G = args.num_generations
                prev_informative = informative_probs
                for local_idx, prob in enumerate(batch_probs):
                    g_sc = wave_scored[local_idx * G : (local_idx + 1) * G]
                    n_pass = sum(bool(s["passed"]) for s in g_sc)
                    pid = str(prob.get("id", ""))
                    st = prob_stats.get(pid)
                    if st is None:
                        prob_stats[pid] = [G, n_pass]
                    else:
                        st[0] += G
                        st[1] += n_pass
                    if 0 < n_pass < G:
                        informative_probs += 1

                all_gens.extend(wave_gens)
                all_scored.extend(wave_scored)
                all_meta.extend(rollout_meta)
                total_probs_sampled += len(batch_probs)
                wave_sizes.append(len(batch_probs))
                wave_informative.append(informative_probs - prev_informative)

            gens = all_gens
            scored = all_scored
            rollout_meta = all_meta
            total_gen_tok = sum(len(c) for _, c, _ in gens)

            # Save verified passing clean trajectories to RFT buffer
            with passing_buf_path.open("a", encoding="utf-8") as pbf:
                for (_, prob, thinking), sc in zip(rollout_meta, scored):
                    if sc["passed"] and sc["rep_ratio"] >= 0.60:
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
                            "platform": prob.get("platform", "unknown"),
                            "difficulty": prob["difficulty"],
                            "is_fn_call": prob["is_fn_call"],
                            "thinking": thinking,
                            "conversations": conv,
                        }, ensure_ascii=False) + "\n")
                        total_verified_saved += 1

            # Boundary-filtered advantage construction (DAPO centered or legacy RFT balanced)
            update_metrics = {}
            active_trajs, group_pass_rates = build_rlvr_step_trajectories(
                gens,
                scored,
                problems_per_step=total_probs_sampled,
                num_generations=args.num_generations,
                max_total_len=args.max_total_len,
                neg_ratio=args.neg_ratio,
                skip_all_pass=bool(args.skip_all_pass),
                per_problem_norm=bool(args.per_problem_norm),
                advantage_mode=args.advantage_mode,
                max_new_tokens=args.max_new_tokens,
                overlong_buffer_frac=args.overlong_buffer_frac,
                overlong_penalty=args.overlong_penalty,
                mask_truncated_nonloop=bool(args.mask_truncated_nonloop),
                length_norm_neg=bool(args.length_norm_neg),
                strict_pass_gate=bool(args.strict_pass_gate),
                pass_len_bonus=float(args.pass_len_bonus),
                length_norm_pos=bool(args.length_norm_pos),
                budget_mix=args.budget_mix,
                diagnostics=update_metrics if policy else None,
            )

            all_rewards = [s["reward"] for s in scored]
            pass_rate = sum(s["passed"] for s in scored) / max(len(scored), 1)
            unclosed_rate = sum(s["status"] == "unclosed_think" for s in scored) / max(len(scored), 1)

            t_upd = time.perf_counter()
            loss_val = 0.0
            ent_val = 0.0
            clip_frac = 0.0
            total_upd_tok = sum(len(p_ids) + len(c_ids) for p_ids, c_ids, _ in active_trajs)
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
                        chunk_size=args.lm_head_chunk_size,
                        trunk=train_trunk,
                        use_compiled_loss=use_compiled_loss,
                        ppo_minibatches=args.ppo_minibatches,
                        entropy_coef=eff_ent_coef,
                        shuffle_seed=args.seed + step * 31,
                    )
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if active_grad_ckpt != 2:
                        print(
                            f"[RLVR OOM] Downgrading grad_checkpoint {active_grad_ckpt} -> 2 "
                            f"(keeping persistent paged rollout engine alive).",
                            flush=True,
                        )
                        active_grad_ckpt = 2
                        _set_grad_checkpoint(model, 2)
                        if train_trunk is not None:
                            try:
                                train_trunk = torch.compile(model.model, dynamic=False)
                            except Exception:
                                train_trunk = None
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
                                chunk_size=min(args.lm_head_chunk_size, 512),
                                trunk=train_trunk,
                                use_compiled_loss=use_compiled_loss,
                                ppo_minibatches=args.ppo_minibatches,
                                entropy_coef=eff_ent_coef,
                                shuffle_seed=args.seed + step * 31,
                            )
                        except torch.cuda.OutOfMemoryError:
                            optimizer.zero_grad(set_to_none=True)
                            train_trunk = None
                            if rollout_engine is not None:
                                rollout_engine.clear()
                                rollout_engine = None
                                install_mxfp8_cache(model, args.max_total_len, args.max_total_len, free_ratio=0.92)
                            if hasattr(model, "_mxfp8_clear"):
                                model._mxfp8_clear()
                            if hasattr(model, "_decode_states_batched"):
                                model._decode_states_batched.clear()
                            if hasattr(model, "_decode_states"):
                                model._decode_states.clear()
                            gc.collect()
                            torch.cuda.empty_cache()
                            keep_kv_cache = False
                            print("[RLVR OOM] Cleared persistent KV cache; retrying unpacked policy update.", flush=True)
                            loss_val, ent_val, clip_frac = _run_policy_update(
                                model,
                                optimizer,
                                active_trajs,
                                ppo_epochs=args.ppo_epochs,
                                epsilon_low=args.epsilon_low,
                                epsilon_high=args.epsilon_high,
                                pack_update_tokens=0,
                                pad_id=pad_id,
                                chunk_size=256,
                                ppo_minibatches=args.ppo_minibatches,
                                entropy_coef=eff_ent_coef,
                                shuffle_seed=args.seed + step * 31,
                            )
                    else:
                        train_trunk = None
                        if rollout_engine is not None:
                            rollout_engine.clear()
                            rollout_engine = None
                            install_mxfp8_cache(model, args.max_total_len, args.max_total_len, free_ratio=0.92)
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
                            chunk_size=256,
                            ppo_minibatches=args.ppo_minibatches,
                            entropy_coef=eff_ent_coef,
                            shuffle_seed=args.seed + step * 31,
                        )
                if not keep_kv_cache:
                    gc.collect()
                    torch.cuda.empty_cache()
            if ent_val > 0.0:
                last_nonzero_ent = ent_val
            upd_s = time.perf_counter() - t_upd
            step_s = time.perf_counter() - t_step

            row_log = {
                "step": step,
                "lr": round(cur_lr, 8),
                "temp": round(step_temp, 3),
                "ent_coef": round(eff_ent_coef, 5),
                "mean_reward": round(float(np.mean(all_rewards)), 4),
                "pass_rate": round(pass_rate, 4),
                "unclosed_rate": round(unclosed_rate, 4),
                "informative_probs": informative_probs,
                "sampled_probs": total_probs_sampled,
                "adaptive_oversampling": args.adaptive_oversampling,
                "wave_sizes": wave_sizes,
                "wave_informative": wave_informative,
                "informative_target_met": informative_probs >= args.min_informative_probs,
                "kv_preemptions": preemptions,
                "kv_discarded_tokens": discarded_tokens,
                "rollout_decode_warps": args.rollout_decode_warps if rollout_engine is not None else None,
                "gen_tokens": total_gen_tok,
                "active_trajs": len(active_trajs),
                "total_trajs": len(scored),
                "avg_gen_tok": round(total_gen_tok / max(len(scored), 1), 1),
                "gen_tok_s": round(total_gen_tok / max(gen_s, 1e-6), 1),
                "upd_tok_s": round(total_upd_tok / max(upd_s, 1e-6), 1) if total_upd_tok else 0.0,
                "rollouts_s": round(len(scored) / max(step_s, 1e-6), 2),
                "loss": round(loss_val, 5),
                "entropy": round(ent_val, 4),
                "clip_frac": round(clip_frac, 4),
                "gen_s": round(gen_s, 1),
                "ver_s": round(ver_s, 1),
                "upd_s": round(upd_s, 1),
                "step_s": round(step_s, 1),
                "verified_saved": total_verified_saved,
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            if policy:
                row_log.update(policy=policy, group_plan=group_plan, last_nonzero_ent=last_nonzero_ent,
                               **rlvr_policy.rollout_summary(
                                   rollout_meta, gens, scored, history_bins, update_metrics, closing_ids))
            with metrics_log_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")
            print(
                f"[Step {step:4d}/{args.steps}] R={row_log['mean_reward']:+.3f} pass={pass_rate*100:5.1f}% "
                f"info={informative_probs}/{total_probs_sampled} unclosed={unclosed_rate*100:4.1f}% "
                f"active={len(active_trajs):3d}/{len(scored)} waves={wave_sizes} "
                f"kv_restarts={preemptions} discarded={discarded_tokens} "
                f"tok={row_log['avg_gen_tok']:6.1f} (gen={row_log['gen_tok_s']:.0f} upd={row_log['upd_tok_s']:.0f} tok/s) "
                f"ent={ent_val:.3f}(c={eff_ent_coef:.4f}) clip={clip_frac*100:4.1f}% vram={row_log['vram_peak_gb']:.1f}G "
                f"({row_log['rollouts_s']:.2f} r/s | gen={gen_s:.1f}s ver={ver_s:.1f}s upd={upd_s:.1f}s)",
                flush=True,
            )

            paused = pause_marker.exists()
            if step % args.save_interval == 0 or step == args.steps or paused:
                save_checkpoint(
                    model, optimizer, step, args.save_dir, args.ckpt_dir, args.save_name,
                    args.config_path, row_log, rng_state=rng.getstate(), total_verified_saved=total_verified_saved,
                    prob_stats=prob_stats,
                )
            if (step % args.eval_interval == 0 or step == args.steps) and val_pool and not paused:
                t_v = time.perf_counter()
                v_th = quick_val_eval(
                    model, tokenizer, val_pool, wasi_pool,
                    args.max_new_tokens, args.max_total_len, args.rollout_batch_size,
                    thinking=True, keep_kv_cache=keep_kv_cache, rollout_engine=rollout_engine,
                    temperature=args.val_temperature, top_p=args.top_p,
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
        if rollout_engine is not None:
            rollout_engine.clear()
        wasi_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

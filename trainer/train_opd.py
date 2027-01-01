"""On-Policy Distillation (OPD) & Hybrid OPD + RLVR trainer for Instinct models.

Pure-PyTorch standalone trainer following `trainer/train_code_rlvr.py`:
- Batched rollouts via shared `eval_batch.generate_batches_tokens` (optional MXFP8 static KV cache
  + fused inference projections / CUDA decode graph refresh across steps).
- Auto-detected tokenizer alignment:
    * Identical tokenizer: exact 1:1 token reverse KL (`--same_vocab_kl sampled|full`, chunked).
    * Mismatched tokenizer (e.g. Instinct V3 24,576 BPE <-> `openbmb/MiniCPM5-2B` 130,560 BPE):
      minimal UTF-8 byte-span aligned sampled reverse KL split cleanly at `</think>` under each
      model's native chat template, plus optional 1:1 EOS alignment (`--align_eos 1`).
- Pluggable `TeacherScorer` backends (`hf`, `instinct`, `http` vLLM/SGLang) with chunked teacher
  `lm_head` projection (<150 MB logit VRAM even at 16K x 130K vocab) and load-time parity check.
- Automatic or explicit teacher CPU offloading (`--teacher_offload auto|cpu|none`).
- Both pure OPD (`--rlvr_weight 0`, skips WASI completely) and hybrid OPD + WASI RLVR
  (`--rlvr_weight > 0` on prompt rows containing executable unit tests).
- Surrogate loss: `--loss_type cispo|dapo` (default `cispo`) with clipped reverse-KL advantages,
  unbiased group/batch baseline centering (`--adv_norm`), optional `--neg_ratio` guard for
  BatchedMuon, and optional frozen reference KL anchor (`--ref_kl_beta`).
- Full save-and-pause support via `checkpoints/<save_name>/.pause_request` or
  `checkpoints/.pause_request` (atomic weights + optimizer + RNG + step save, exit code 42).
"""
from __future__ import annotations

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import trainer.compile_cache  # noqa: F401
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache", "huggingface"))
import datasets  # noqa: F401  # Windows pyarrow/torch DLL import order workaround

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any
import warnings

import numpy as np
import torch
from transformers import AutoTokenizer

from eval_batch import generate_batches_tokens
from model.inference_runtime import optimize_inference, refresh_fused_decode_projections
from model.model_instinct import InstinctConfig, InstinctForCausalLM
from trainer.opd_utils import (
    DEFAULT_HF_ENDPOINT,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEACHERS_DIR,
    HttpVllmTeacherScorer,
    InstinctTeacherScorer,
    LocalHFTeacherScorer,
    TeacherScorer,
    _chunked_linear_target_logps,
    build_teacher_sequence_plan,
    chunked_full_vocab_reverse_kl,
    combine_and_normalize_advantages,
    compute_cross_tokenizer_span_advantages,
    compute_opd_surrogate_loss,
    compute_same_tokenizer_advantages,
    load_opd_prompts,
    render_chat_prompt,
    split_completion_segments,
    tokenizers_identical,
)
from trainer.train_code_rlvr import _chunked_lm_head_logps_and_ent, validate_eval_pool
from trainer.trainer_utils import (
    build_optimizer,
    cast_training_parameters,
    validate_tokenizer_vocab_size,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Packed per-token OPD trajectory helpers
# ---------------------------------------------------------------------------

@dataclass
class PackedOPDTrajectory:
    prompt_ids: list[int]
    comp_ids: list[int]
    adv: torch.Tensor                  # float32 [len(comp_ids)]
    mask: torch.Tensor                 # float32 [len(comp_ids)]
    old_logps: torch.Tensor | None = None
    ref_logps: torch.Tensor | None = None


def pack_token_trajectories(
    trajs: list[PackedOPDTrajectory],
    max_pack_tokens: int,
) -> list[list[tuple[int, PackedOPDTrajectory]]]:
    """First-Fit Decreasing bin-packing of per-token OPD trajectories."""
    if max_pack_tokens <= 0:
        return [[(i, t)] for i, t in enumerate(trajs)]
    indexed = sorted(
        ((i, t, len(t.prompt_ids) + len(t.comp_ids)) for i, t in enumerate(trajs)),
        key=lambda item: item[2],
        reverse=True,
    )
    blocks: list[list[tuple[int, PackedOPDTrajectory]]] = []
    block_lens: list[int] = []
    for i, t, total_len in indexed:
        placed = False
        for b_idx, cur_len in enumerate(block_lens):
            if cur_len + total_len <= max_pack_tokens:
                blocks[b_idx].append((i, t))
                block_lens[b_idx] = cur_len + total_len
                placed = True
                break
        if not placed:
            blocks.append([(i, t)])
            block_lens.append(total_len)
    return blocks


def _build_packed_opd_block(
    block: list[tuple[int, PackedOPDTrajectory]],
    *,
    pad_id: int,
    pad_multiple: int,
    device: torch.device | str,
    max_single_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[int, int, int, int, PackedOPDTrajectory]]]:
    cat_ids: list[int] = []
    cat_seq_ids: list[int] = []
    spans: list[tuple[int, int, int, int, PackedOPDTrajectory]] = []
    offset = 0
    for local_doc_id, (traj_i, traj) in enumerate(block):
        p_len = len(traj.prompt_ids)
        c_len = len(traj.comp_ids)
        tot = p_len + c_len
        cat_ids.extend(traj.prompt_ids)
        cat_ids.extend(traj.comp_ids)
        cat_seq_ids.extend([local_doc_id] * tot)
        spans.append((offset, p_len, c_len, traj_i, traj))
        offset += tot
    raw_len = len(cat_ids)
    if pad_multiple > 1:
        padded_len = ((raw_len + pad_multiple - 1) // pad_multiple) * pad_multiple
        if len(block) == 1 and max_single_len > 0 and raw_len <= max_single_len:
            padded_len = min(padded_len, max_single_len)
    else:
        padded_len = raw_len
    if padded_len > raw_len:
        pad_n = padded_len - raw_len
        cat_ids.extend([pad_id] * pad_n)
        cat_seq_ids.extend([-1] * pad_n)
    feed_ids = torch.tensor([cat_ids], dtype=torch.long, device=device)
    seq_ids = (
        torch.tensor([cat_seq_ids], dtype=torch.long, device=device)
        if len(block) > 1
        else None
    )
    return feed_ids, seq_ids, spans


def _clear_student_kv_caches(model: torch.nn.Module) -> None:
    if hasattr(model, "_mxfp8_clear"):
        model._mxfp8_clear()
    if hasattr(model, "_decode_states_batched"):
        model._decode_states_batched.clear()
    if hasattr(model, "_decode_states"):
        model._decode_states.clear()


def _iter_leaf_optimizers(opt: Any):
    inner = getattr(opt, "inner_opt", None)
    if inner is not None:
        yield from _iter_leaf_optimizers(inner)
        return
    subs = getattr(opt, "optimizers", None) or getattr(opt, "_optimizers", None)
    if subs:
        for sub in subs:
            yield from _iter_leaf_optimizers(sub)
    else:
        yield opt


class FP32MasterWeightOptimizer:
    """Lossless CPU FP32 master weights & optimizer wrapper for BF16 live CUDA models.

    Eliminates BF16 truncation-toward-zero bias (e.g. BatchedMuon mantissa split
    dropping 50% of weights by -1 ULP on Step 1 at low RL learning rates) while
    keeping live model weights in BF16 on CUDA for full fused-kernel decode speed
    and zero optimizer VRAM overhead during rollouts and teacher scoring.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float,
        optimizer: str = "adamw",
        cpu_threads: int = 24,
        router_lr: float | None = None,
        routed_lr_scale: float = 1.0,
        zero_decay_adapter_down: bool = True,
        **opt_kwargs,
    ) -> None:
        self._pairs: list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]] = []
        master_named: list[tuple[str, torch.nn.Parameter]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            mp = torch.nn.Parameter(
                p.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                requires_grad=True,
            )
            self._pairs.append((name, p, mp))
            master_named.append((name, mp))
        self.cpu_threads = max(1, min(int(cpu_threads), os.cpu_count() or 1))
        if optimizer == "adamw" and (router_lr is not None or routed_lr_scale != 1.0 or zero_decay_adapter_down):
            from trainer.moe_trainability import build_policy_param_groups
            groups = build_policy_param_groups(
                master_named,
                base_lr=lr,
                weight_decay=float(opt_kwargs.get("weight_decay", 0.01)),
                router_lr=router_lr,
                routed_lr_scale=routed_lr_scale,
                zero_decay_adapter_down=zero_decay_adapter_down,
            )
            self.inner_opt = torch.optim.AdamW(
                groups,
                lr=lr,
                betas=opt_kwargs.get("betas", (0.9, 0.95)),
                eps=float(opt_kwargs.get("eps", 1e-8)),
            )
        else:
            self.inner_opt = build_optimizer(master_named, lr=lr, optimizer=optimizer, **opt_kwargs)

    @property
    def param_groups(self):
        return self.inner_opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p, _ in self._pairs:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.inner_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def sync_model_from_master(self) -> None:
        """Versioned copy of exact FP32 master weights to live model (increments _version)."""
        for _, p, mp in self._pairs:
            p.copy_(mp)

    @torch.no_grad()
    def step(self, closure=None):
        has_grad = False
        for _, p, mp in self._pairs:
            if p.grad is not None:
                mp.grad = p.grad.detach().to(device="cpu", dtype=torch.float32)
                p.grad = None
                has_grad = True
            else:
                mp.grad = None
        if not has_grad:
            return None
        prev_threads = torch.get_num_threads()
        need_threads = self.cpu_threads > prev_threads
        if need_threads:
            torch.set_num_threads(self.cpu_threads)
        try:
            res = self.inner_opt.step(closure=closure) if closure is not None else self.inner_opt.step()
        finally:
            if need_threads:
                torch.set_num_threads(prev_threads)
            for _, _, mp in self._pairs:
                mp.grad = None
        self.sync_model_from_master()
        return res

    def state_dict(self) -> dict[str, Any]:
        return {
            "fp32_master_weights": True,
            "master_params": {name: mp.detach().cpu().clone() for name, _, mp in self._pairs},
            "inner_optimizer": self.inner_opt.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not isinstance(state_dict, dict) or not state_dict.get("fp32_master_weights"):
            raise ValueError("Expected FP32MasterWeightOptimizer state_dict with 'fp32_master_weights': True")
        saved_masters = state_dict["master_params"]
        for name, _, mp in self._pairs:
            if name not in saved_masters:
                raise KeyError(f"Missing FP32 master parameter {name!r} in resume checkpoint")
            mp.data.copy_(saved_masters[name].to(device="cpu", dtype=torch.float32))
        self.inner_opt.load_state_dict(state_dict["inner_optimizer"])
        self.sync_model_from_master()


def _drop_student_fused_projections(model: torch.nn.Module) -> list[tuple[torch.nn.Module, str]]:
    """Free plain-attribute fused decode weight copies before offloading student to CPU.

    `optimize_inference` attaches `_fused_qkv_w` and `_fused_gate_up_w` as plain attributes
    (not `register_buffer`), so `model.to("cpu")` leaves them stranded on CUDA (1.31 GB in
    BF16 or 2.62 GB in FP32 on Instinct V3 1B Dense). Dropping and rebuilding from the live
    projection weights frees both VRAM and host RAM cleanly.
    """
    dropped: list[tuple[torch.nn.Module, str]] = []
    for module in model.modules():
        for attr in ("_fused_qkv_w", "_fused_gate_up_w"):
            t = getattr(module, attr, None)
            if torch.is_tensor(t):
                delattr(module, attr)
                dropped.append((module, attr))
    return dropped


def _restore_student_fused_projections(dropped: list[tuple[torch.nn.Module, str]]) -> None:
    if not dropped:
        return
    with torch.no_grad():
        for module, attr in dropped:
            if attr == "_fused_qkv_w":
                module._fused_qkv_w = torch.cat(
                    (module.q_proj.weight.data, module.k_proj.weight.data, module.v_proj.weight.data),
                    dim=0,
                ).contiguous()
            elif attr == "_fused_gate_up_w":
                module._fused_gate_up_w = torch.cat(
                    (module.gate_proj.weight.data, module.up_proj.weight.data),
                    dim=0,
                ).contiguous()


def _replace_with_retry(src: Path, dst: Path, attempts: int = 12) -> None:
    for att in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if att + 1 >= attempts:
                raise
            time.sleep(min(0.5, 0.05 * (att + 1)))


def _is_hidden_linear_weight(key: str, tensor: torch.Tensor) -> bool:
    """Match Instinct V3's native checkpoint convention: 2D hidden linears in BF16,
    embeddings/lm_head and 1D RMSNorm/Q/K-norms preserved in FP32."""
    if tensor.ndim != 2:
        return False
    if "embed_tokens" in key or "lm_head" in key or "norm" in key:
        return False
    return True


def _load_state_dict_checked(model: torch.nn.Module, sd: dict[str, torch.Tensor], *, label: str) -> tuple[list[str], list[str]]:
    missing, unexpected = model.load_state_dict(sd, strict=False)
    cfg = getattr(model, "config", None)
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    real_missing = [
        k for k in missing
        if not (tied and k == "lm_head.weight" and "model.embed_tokens.weight" in sd)
    ]
    if tied and hasattr(model, "lm_head") and hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            model.lm_head.weight = model.model.embed_tokens.weight
    if unexpected:
        print(f"[{label}] Warning: {len(unexpected)} unexpected key(s): {unexpected[:5]}", flush=True)
    if real_missing:
        raise RuntimeError(f"[{label}] Missing required checkpoint key(s): {real_missing[:10]}")
    return missing, unexpected


def sample_opd_batch(
    rng: random.Random,
    train_pool: list[dict],
    problems_per_step: int,
    *,
    curriculum_mode: str = "uniform",
    prob_stats: dict[str, list[int]] | None = None,
) -> list[dict]:
    """Sample a problem batch with optional MGPO frontier weighting."""
    if not train_pool or problems_per_step <= 0:
        return []
    if curriculum_mode != "mgpo" or prob_stats is None:
        return [rng.choice(train_pool) for _ in range(problems_per_step)]

    def _prob_weight(p: dict) -> float:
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
        k = min(8, len(train_pool))
        cands = rng.sample(train_pool, k)
        unseen = [c for c in cands if str(c.get("id", "")) not in chosen_ids]
        if unseen:
            cands = unseen
        wts = [_prob_weight(c) for c in cands]
        pick = rng.choices(cands, weights=wts, k=1)[0]
        chosen.append(pick)
        chosen_ids.add(str(pick.get("id", "")))
    return chosen


def save_opd_checkpoint(
    model: torch.nn.Module,
    optimizer: Any,
    step: int,
    save_dir: Path,
    ckpt_dir: Path,
    name: str,
    lm_cfg: InstinctConfig,
    config_path: Path,
    meta: dict,
    *,
    rng_state: Any = None,
    total_verified_saved: int = 0,
    last_nonzero_ent: float = 0.50,
    param_dtype: str = "fp32",
    optimizer_name: str = "adamw",
    prob_stats: dict[str, list[int]] | None = None,
) -> None:
    """Save V3-native inference weights (+ JSON sidecar) and lossless native-dtype resume state.

    Unlike `train_code_rlvr.save_checkpoint` (which truncates all resume weights to BF16),
    this preserves full FP32 master parameters under AdamW and keeps Instinct V3's exact
    131-FP32 (tied embeddings + RMSNorm/QK-norm) + 224-BF16 (hidden linear) split under Muon.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = save_dir / f"{name}_step{step:05d}.pth"
    latest_path = save_dir / f"{name}_latest.pth"
    weights_cfg_path = save_dir / f"{name}_step{step:05d}.json"
    latest_cfg_path = save_dir / f"{name}_latest.json"
    resume_path = ckpt_dir / f"{name}_resume.pth"

    raw_sd = model.state_dict()
    resume_seen: dict[tuple[int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
    export_seen: dict[tuple[int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
    resume_state: dict[str, torch.Tensor] = {}
    export_state: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        det = v.detach()
        r_key = (det.data_ptr(), tuple(det.shape), det.dtype)
        cpu_t = resume_seen.get(r_key)
        if cpu_t is None:
            cpu_t = det.to(device="cpu")
            resume_seen[r_key] = cpu_t
        resume_state[k] = cpu_t

        exp_dtype = torch.bfloat16 if (_is_hidden_linear_weight(k, det) and det.is_floating_point()) else det.dtype
        e_key = (det.data_ptr(), tuple(det.shape), exp_dtype)
        exp_t = export_seen.get(e_key)
        if exp_t is None:
            exp_t = cpu_t if cpu_t.dtype == exp_dtype else det.to(device="cpu", dtype=exp_dtype)
            export_seen[e_key] = exp_t
        export_state[k] = exp_t

    cfg_dict = lm_cfg.to_dict() if hasattr(lm_cfg, "to_dict") else dict(vars(lm_cfg))
    cfg_json = json.dumps(cfg_dict, indent=2) + "\n"

    tmp_w = weights_path.with_suffix(".pth.tmp")
    torch.save(export_state, tmp_w)
    _replace_with_retry(tmp_w, weights_path)

    tmp_l = latest_path.with_suffix(".pth.tmp")
    torch.save(export_state, tmp_l)
    _replace_with_retry(tmp_l, latest_path)

    for cp in (weights_cfg_path, latest_cfg_path):
        tmp_c = cp.with_suffix(".json.tmp")
        tmp_c.write_text(cfg_json, encoding="utf-8")
        _replace_with_retry(tmp_c, cp)

    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    resume_payload = {
        "step": step,
        "total_verified_saved": total_verified_saved,
        "last_nonzero_ent": float(last_nonzero_ent),
        "param_dtype": param_dtype,
        "optimizer_name": optimizer_name,
        "config": cfg_dict,
        "model": resume_state,
        "optimizer": optimizer.state_dict(),
        "rng_state": rng_state,
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": cuda_rng,
        "prob_stats": prob_stats or {},
        "meta": meta,
    }
    tmp_r = resume_path.with_suffix(".pth.tmp")
    torch.save(resume_payload, tmp_r)
    _replace_with_retry(tmp_r, resume_path)

    meta_path = save_dir / f"{name}_step{step:05d}.meta.json"
    tmp_m = meta_path.with_suffix(".tmp")
    tmp_m.write_text(
        json.dumps(
            {
                "step": step,
                "config_path": str(config_path),
                "effective_config_json": str(weights_cfg_path),
                "param_dtype": param_dtype,
                "optimizer": optimizer_name,
                **meta,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    _replace_with_retry(tmp_m, meta_path)
    n_fp32_res = sum(1 for t in resume_state.values() if t.dtype == torch.float32)
    print(
        f"[OPD Save] Saved weights + lossless resume state at step {step} "
        f"(resume fp32={n_fp32_res}/{len(resume_state)}) -> {weights_path}",
        flush=True,
    )


def _run_opd_val_eval(
    model: InstinctForCausalLM,
    tokenizer,
    val_problems: list[dict],
    wasi_pool: ThreadPoolExecutor,
    score_trajectory_fn,
    *,
    max_new_tokens: int,
    max_total_len: int,
    batch_size: int,
    device: str,
    thinking: bool = True,
    rollout_engine: Any = None,
) -> dict:
    """Device-aware WASI validation pass using explicit `model.eval()` and native prompt rendering."""
    prompts = [render_chat_prompt(tokenizer, p["messages"], thinking=thinking) for p in val_problems]
    futs: list = [None] * len(val_problems)

    def _on_val_one(orig_idx: int, item) -> None:
        _, comp, cap = item
        text = tokenizer.decode(comp, skip_special_tokens=True)
        futs[orig_idx] = wasi_pool.submit(
            score_trajectory_fn, val_problems[orig_idx], text, thinking, cap, 3,
        )

    def _on_val_batch(idxs, batch_items):
        for orig_idx, item in zip(idxs, batch_items):
            _on_val_one(orig_idx, item)

    model.eval()
    if rollout_engine is not None:
        gens = rollout_engine.generate_tokens(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            seed=42,
            on_complete=_on_val_one,
        )
    else:
        gens = generate_batches_tokens(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            max_total_len=max_total_len,
            temperature=0.0,
            top_p=1.0,
            batch_size=batch_size,
            device=device,
            clear_cache_after=True,
            on_batch_complete=_on_val_batch,
        )
        _clear_student_kv_caches(model)
        gc.collect()
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    outcomes = [f.result() for f in futs]
    passed = sum(1 for o in outcomes if o["passed"])
    by_diff: Counter[str] = Counter()
    by_diff_pass: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    by_kind_pass: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    for p, o in zip(val_problems, outcomes):
        d = p["difficulty"]
        k = "fn" if p.get("is_fn_call") else "stdio"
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


def _offload_optimizer_to_cpu(opt: Any) -> list[tuple[dict, Any, torch.device]]:
    """Move CUDA tensor entries in optimizer state to CPU, returning restore records."""
    moved: list[tuple[dict, Any, torch.device]] = []
    for leaf in _iter_leaf_optimizers(opt):
        # Drop BatchedMuon's lazily rebuilt NS CUDA graph cache so it does not pin VRAM.
        if hasattr(leaf, "__dict__"):
            leaf.__dict__.pop("_ns_graph_cache", None)
        st_map = getattr(leaf, "state", None)
        if not isinstance(st_map, dict):
            continue
        for entry in st_map.values():
            if not isinstance(entry, dict):
                continue
            for k, v in list(entry.items()):
                if torch.is_tensor(v) and v.device.type == "cuda":
                    orig_dev = v.device
                    entry[k] = v.to(device="cpu")
                    moved.append((entry, k, orig_dev))
    return moved


def _restore_optimizer_devices(moved: list[tuple[dict, Any, torch.device]]) -> None:
    for entry, k, orig_dev in moved:
        v = entry.get(k)
        if torch.is_tensor(v) and v.device != orig_dev:
            entry[k] = v.to(device=orig_dev)


@torch.no_grad()
def compute_packed_student_logps(
    model: InstinctForCausalLM,
    seqs: list[tuple[list[int], list[int]]],
    *,
    max_pack_tokens: int,
    chunk_size: int = 256,
    pad_id: int = 0,
    pad_multiple: int = 256,
    temperature: float = 1.0,
    return_unscaled: bool = False,
    device: torch.device | str = "cuda",
):
    """Compute detached completion log-probs `[len(c_ids)]` on CPU for every `(p_ids, c_ids)`.

    When ``temperature != 1.0``, log-probs are computed from ``logits / temperature`` so
    sampled reverse-KL advantages match a temperature-scaled teacher. When ``return_unscaled``
    is ``True``, returns ``(temp_logps, unscaled_logps)`` from a single backbone pass so
    PPO/CISPO/DAPO importance ratios still use unscaled ``T=1.0`` ``old_logps``.
    """
    if not seqs:
        return ([], []) if return_unscaled else []
    dummy = [
        PackedOPDTrajectory(p, c, torch.empty(0), torch.empty(0))
        for p, c in seqs
    ]
    blocks = pack_token_trajectories(dummy, max_pack_tokens)
    out_t: list[torch.Tensor | None] = [None] * len(seqs)
    out_1: list[torch.Tensor | None] = [None] * len(seqs)
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    use_temp = abs(float(temperature) - 1.0) > 1e-6
    max_pos = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    prev_training = model.training
    prev_ckpt = getattr(model.config, "use_grad_checkpoint", 0)
    model.eval()
    if hasattr(model.config, "use_grad_checkpoint"):
        model.config.use_grad_checkpoint = 0
    try:
        weight = model.lm_head.weight
        bias = getattr(model.lm_head, "bias", None)
        for block in blocks:
            feed_ids, seq_ids, spans = _build_packed_opd_block(
                block,
                pad_id=pad_id,
                pad_multiple=pad_multiple if use_amp else 1,
                device=dev,
                max_single_len=max_pos,
            )
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                if seq_ids is not None:
                    hidden, _, _ = model.model(input_ids=feed_ids, sequence_ids=seq_ids, use_cache=False)
                else:
                    hidden, _, _ = model.model(input_ids=feed_ids, use_cache=False)
            for offset, p_len, c_len, traj_i, _ in spans:
                if c_len <= 0:
                    empty = torch.empty(0, dtype=torch.float32)
                    out_t[traj_i] = empty
                    out_1[traj_i] = empty
                    continue
                comp_h = hidden[:, offset + p_len - 1 : offset + p_len + c_len - 1, :]
                comp_t = feed_ids[:, offset + p_len : offset + p_len + c_len]
                if use_temp:
                    lp_t = _chunked_linear_target_logps(
                        comp_h, comp_t, weight, bias=bias, temperature=temperature, chunk_size=chunk_size,
                    ).squeeze(0).float().cpu()
                    out_t[traj_i] = lp_t
                    if return_unscaled:
                        lp_1, _ = _chunked_lm_head_logps_and_ent(comp_h, comp_t, weight, chunk_size=chunk_size)
                        out_1[traj_i] = lp_1.squeeze(0).float().cpu()
                else:
                    lp_1, _ = _chunked_lm_head_logps_and_ent(comp_h, comp_t, weight, chunk_size=chunk_size)
                    lp_cpu = lp_1.squeeze(0).float().cpu()
                    out_t[traj_i] = lp_cpu
                    out_1[traj_i] = lp_cpu
            del feed_ids, seq_ids, hidden
    finally:
        if hasattr(model.config, "use_grad_checkpoint"):
            model.config.use_grad_checkpoint = prev_ckpt
        model.train(prev_training)
    if return_unscaled:
        return out_t, out_1  # type: ignore[return-value]
    return out_t  # type: ignore[return-value]


def _compute_student_logps_oom_safe(
    model: InstinctForCausalLM,
    seqs: list[tuple[list[int], list[int]]],
    *,
    max_pack_tokens: int,
    chunk_size: int,
    pad_id: int,
    temperature: float = 1.0,
    return_unscaled: bool = False,
    device: str = "cuda",
    label: str = "student",
):
    try:
        res = compute_packed_student_logps(
            model,
            seqs,
            max_pack_tokens=max_pack_tokens,
            chunk_size=chunk_size,
            pad_id=pad_id,
            temperature=temperature,
            return_unscaled=return_unscaled,
            device=device,
        )
        return res, max_pack_tokens
    except torch.cuda.OutOfMemoryError:
        if max_pack_tokens <= 0:
            raise
        _clear_student_kv_caches(model)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[OPD OOM] Retrying {label} log-prob scoring unpacked (pack_update_tokens=0).", flush=True)
        res = compute_packed_student_logps(
            model,
            seqs,
            max_pack_tokens=0,
            chunk_size=chunk_size,
            pad_id=pad_id,
            temperature=temperature,
            return_unscaled=return_unscaled,
            device=device,
        )
        return res, 0


def packed_opd_block_backward(
    model: InstinctForCausalLM,
    block: list[tuple[int, PackedOPDTrajectory]],
    total_active_tokens: float,
    *,
    loss_type: str = "cispo",
    epsilon_low: float = 0.20,
    epsilon_high: float = 0.28,
    cispo_eps_high: float = 5.0,
    ref_kl_beta: float = 0.0,
    use_stored_old_logps: bool = False,
    chunk_size: int = 256,
    pad_id: int = 0,
    pad_multiple: int = 256,
    device: torch.device | str = "cuda",
) -> tuple[float, float, int]:
    """Run one packed forward + per-token CISPO/DAPO surrogate loss + backward pass."""
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    max_pos = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    feed_ids, seq_ids, spans = _build_packed_opd_block(
        block,
        pad_id=pad_id,
        pad_multiple=pad_multiple if use_amp else 1,
        device=dev,
        max_single_len=max_pos,
    )
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        if seq_ids is not None:
            hidden, _, moe_aux = model.model(input_ids=feed_ids, sequence_ids=seq_ids, use_cache=False)
        else:
            hidden, _, moe_aux = model.model(input_ids=feed_ids, use_cache=False)

    weight = model.lm_head.weight
    denom = max(float(total_active_tokens), 1.0)
    block_loss: torch.Tensor | None = None
    ent_contrib = 0.0
    clip_count = 0

    for offset, p_len, c_len, _traj_i, traj in spans:
        if c_len <= 0:
            continue
        comp_h = hidden[:, offset + p_len - 1 : offset + p_len + c_len - 1, :]
        comp_t = feed_ids[:, offset + p_len : offset + p_len + c_len]
        new_lp, ent = _chunked_lm_head_logps_and_ent(comp_h, comp_t, weight, chunk_size=chunk_size)
        new_lp = new_lp.squeeze(0)
        ent = ent.squeeze(0)
        adv_t = traj.adv.to(device=dev, dtype=torch.float32)
        mask_t = traj.mask.to(device=dev, dtype=torch.float32)
        old_lp = (
            traj.old_logps.to(device=dev, dtype=torch.float32)
            if (use_stored_old_logps and traj.old_logps is not None)
            else new_lp.detach()
        )
        ref_lp = (
            traj.ref_logps.to(device=dev, dtype=torch.float32)
            if (ref_kl_beta > 0.0 and traj.ref_logps is not None)
            else None
        )
        tok_loss, clipped = compute_opd_surrogate_loss(
            new_lp,
            old_lp,
            adv_t,
            mask_t,
            loss_type=loss_type,
            epsilon_low=epsilon_low,
            epsilon_high=epsilon_high,
            cispo_eps_high=cispo_eps_high,
            ref_lp=ref_lp,
            ref_kl_beta=ref_kl_beta,
        )
        scaled = tok_loss.sum() / denom
        block_loss = scaled if block_loss is None else (block_loss + scaled)
        ent_contrib += float((ent * mask_t).sum().item()) / denom
        clip_count += clipped

    if block_loss is None:
        return 0.0, 0.0, 0
    if (getattr(model.config, "use_moe", False) and moe_aux is not None
            and float(getattr(model.config, "router_aux_loss_coef", 0.0) or 0.0) > 0.0):
        block_active = sum(float(traj.mask.sum().item()) for _, _, c_len, _, traj in spans if c_len > 0)
        if block_active > 0.0:
            block_loss = block_loss + moe_aux.float() * (block_active / denom)
    block_loss.backward()
    loss_val = float(block_loss.detach().item())
    del feed_ids, seq_ids, hidden, block_loss
    return loss_val, ent_contrib, clip_count


def run_sampled_opd_update(
    model: InstinctForCausalLM,
    optimizer: torch.optim.Optimizer,
    active_trajs: list[PackedOPDTrajectory],
    *,
    ppo_epochs: int,
    loss_type: str,
    epsilon_low: float,
    epsilon_high: float,
    cispo_eps_high: float,
    ref_kl_beta: float,
    pack_update_tokens: int,
    chunk_size: int,
    pad_id: int,
    grad_clip: float = 1.0,
    start_epoch: int = 0,
    completed_epochs_out: list[int] | None = None,
    device: torch.device | str = "cuda",
) -> tuple[float, float, float]:
    """Run 1+ optimization epochs of packed per-token OPD updates."""
    total_active_tokens = sum(float(t.mask.sum().item()) for t in active_trajs)
    if total_active_tokens <= 0.0:
        return 0.0, 0.0, 0.0
    blocks = pack_token_trajectories(active_trajs, pack_update_tokens)
    use_stored_old = ppo_epochs > 1

    model.train()
    loss_val = 0.0
    ent_val = 0.0
    clip_frac = 0.0
    for ep in range(max(0, start_epoch), ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_ent = 0.0
        ep_clip = 0
        for block in blocks:
            b_loss, b_ent, b_clip = packed_opd_block_backward(
                model,
                block,
                total_active_tokens,
                loss_type=loss_type,
                epsilon_low=epsilon_low,
                epsilon_high=epsilon_high,
                cispo_eps_high=cispo_eps_high,
                ref_kl_beta=ref_kl_beta,
                use_stored_old_logps=use_stored_old,
                chunk_size=chunk_size,
                pad_id=pad_id,
                device=device,
            )
            ep_loss += b_loss
            ep_ent += b_ent
            ep_clip += b_clip
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        refresh_fused_decode_projections(model)
        if completed_epochs_out is not None:
            completed_epochs_out[0] = ep + 1
        loss_val = ep_loss
        ent_val = ep_ent
        clip_frac = ep_clip / max(total_active_tokens, 1.0)
    return loss_val, ent_val, clip_frac


def run_full_vocab_opd_update(
    model: InstinctForCausalLM,
    optimizer: torch.optim.Optimizer,
    teacher: TeacherScorer,
    active_trajs: list[PackedOPDTrajectory],
    *,
    opd_weight: float,
    rlvr_weight: float,
    temperature: float,
    loss_type: str,
    epsilon_low: float,
    epsilon_high: float,
    cispo_eps_high: float,
    chunk_size: int,
    pad_id: int,
    grad_clip: float = 1.0,
    ppo_epochs: int = 1,
    ref_kl_beta: float = 0.0,
    device: torch.device | str = "cuda",
) -> tuple[float, float, float]:
    """Exact same-tokenizer chunked full-vocab reverse KL (+ optional RLVR & ref-KL anchor)."""
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    max_pos = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    n_epochs = max(1, int(ppo_epochs))
    use_stored_old = n_epochs > 1
    total_tokens = sum(len(t.comp_ids) for t in active_trajs if len(t.comp_ids) > 0)
    if total_tokens <= 0:
        return 0.0, 0.0, 0.0

    # Cache detached teacher hidden states across multi-epoch updates (CPU-staged on CUDA).
    cached_teacher: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float] | None] = [None] * len(active_trajs)
    model.train()
    weight_s = model.lm_head.weight
    bias_s = getattr(model.lm_head, "bias", None)
    last_loss = 0.0
    last_ent = 0.0
    last_kl = 0.0

    for ep in range(n_epochs):
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_ent = 0.0
        ep_kl = 0.0
        for t_idx, traj in enumerate(active_trajs):
            p_len = len(traj.prompt_ids)
            c_len = len(traj.comp_ids)
            if c_len <= 0:
                continue
            full_ids = traj.prompt_ids + traj.comp_ids
            if cached_teacher[t_idx] is not None:
                th_cpu, t_weight, t_bias, t_scale = cached_teacher[t_idx]  # type: ignore[misc]
                t_hidden = th_cpu.to(device=t_weight.device)
            else:
                t_hidden, t_weight, t_bias, t_scale = teacher.hidden_for_full_vocab(full_ids, start_pos=p_len)
                if n_epochs > 1:
                    cached_teacher[t_idx] = (
                        t_hidden.detach().cpu() if use_amp else t_hidden.detach(),
                        t_weight,
                        t_bias,
                        t_scale,
                    )

            orig_len = len(full_ids)
            pad_mult = 256 if use_amp else 1
            padded_len = ((orig_len + pad_mult - 1) // pad_mult) * pad_mult
            if max_pos > 0 and orig_len <= max_pos:
                padded_len = min(padded_len, max_pos)
            if padded_len > orig_len:
                feed_ids = torch.tensor([full_ids + [pad_id] * (padded_len - orig_len)], dtype=torch.long, device=dev)
            else:
                feed_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                s_hidden, _, moe_aux = model.model(input_ids=feed_ids, use_cache=False)
            comp_hs = s_hidden[:, p_len - 1 : orig_len - 1, :]
            kl_tok, ent_tok = chunked_full_vocab_reverse_kl(
                comp_hs,
                weight_s,
                t_hidden,
                t_weight,
                student_bias=bias_s,
                teacher_bias=t_bias,
                temperature=temperature,
                logit_scale_t=t_scale,
                chunk_size=chunk_size,
            )
            loss_term = opd_weight * kl_tok.sum() / total_tokens
            has_rlvr_term = rlvr_weight > 0.0 and bool((traj.adv.abs() > 0).any().item())
            has_ref_term = ref_kl_beta > 0.0 and traj.ref_logps is not None
            if has_rlvr_term or has_ref_term:
                comp_t = feed_ids[:, p_len:orig_len]
                new_lp, _ = _chunked_lm_head_logps_and_ent(comp_hs, comp_t, weight_s, chunk_size=chunk_size)
                new_lp = new_lp.squeeze(0)
                old_lp = (
                    traj.old_logps.to(device=dev, dtype=torch.float32)
                    if (use_stored_old and traj.old_logps is not None)
                    else new_lp.detach()
                )
                adv_t = (
                    traj.adv.to(device=dev, dtype=torch.float32)
                    if has_rlvr_term
                    else torch.zeros_like(new_lp)
                )
                mask_t = (
                    traj.mask.to(device=dev, dtype=torch.float32)
                    if has_rlvr_term
                    else torch.ones_like(new_lp)
                )
                ref_lp = traj.ref_logps.to(device=dev, dtype=torch.float32) if has_ref_term else None
                aux_loss, _ = compute_opd_surrogate_loss(
                    new_lp,
                    old_lp,
                    adv_t,
                    mask_t,
                    loss_type=loss_type,
                    epsilon_low=epsilon_low,
                    epsilon_high=epsilon_high,
                    cispo_eps_high=cispo_eps_high,
                    ref_lp=ref_lp,
                    ref_kl_beta=ref_kl_beta if has_ref_term else 0.0,
                )
                loss_term = loss_term + aux_loss.sum() / total_tokens
            if (getattr(model.config, "use_moe", False) and moe_aux is not None
                    and float(getattr(model.config, "router_aux_loss_coef", 0.0) or 0.0) > 0.0):
                loss_term = loss_term + moe_aux.float() * (float(len(traj.comp_ids)) / total_tokens)
            loss_term.backward()
            ep_loss += float(loss_term.detach().item())
            ep_ent += float(ent_tok.sum().item()) / total_tokens
            ep_kl += float(kl_tok.detach().sum().item()) / total_tokens
            del feed_ids, s_hidden, comp_hs, t_hidden, kl_tok, ent_tok, loss_term

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        refresh_fused_decode_projections(model)
        last_loss = ep_loss
        last_ent = ep_ent
        last_kl = ep_kl
    return last_loss, last_ent, last_kl


# ---------------------------------------------------------------------------
# Teacher builder & pause marker check
# ---------------------------------------------------------------------------

def _resolve_teacher_offload(flag: str, device: str) -> bool:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False
    if flag == "cpu":
        return True
    if flag == "none":
        return False
    # Auto: keep teacher resident on 24+ GB GPUs (e.g. RTX 5090 32 GB), offload on 16 GB cards.
    total_gb = torch.cuda.get_device_properties(torch.device(device)).total_memory / (1024 ** 3)
    return total_gb < 24.0


def _build_teacher(args, offload_to_cpu: bool) -> TeacherScorer:
    allow_fb = bool(args.allow_hf_fallback)
    local_only = bool(args.local_files_only)
    teachers_dir = args.teachers_dir if args.teachers_dir.is_absolute() else (ROOT / args.teachers_dir)
    if args.teacher_backend == "hf":
        return LocalHFTeacherScorer(
            args.teacher_model,
            device=args.device,
            dtype=torch.bfloat16,
            offload_to_cpu=offload_to_cpu,
            chunk_size=args.teacher_chunk_size,
            teachers_dir=teachers_dir,
            hf_endpoint=args.hf_endpoint,
            allow_hf_fallback=allow_fb,
            local_files_only=local_only,
        )
    if args.teacher_backend == "instinct":
        if not args.teacher_config_path:
            raise ValueError("--teacher_backend instinct requires --teacher_config_path")
        t_tok = args.teacher_tokenizer_path or args.tokenizer_path or (ROOT / "model_v3")
        return InstinctTeacherScorer(
            args.teacher_model,
            args.teacher_config_path,
            t_tok,
            device=args.device,
            dtype=torch.bfloat16,
            offload_to_cpu=offload_to_cpu,
            chunk_size=args.teacher_chunk_size,
            max_total_len=args.max_total_len,
        )
    if args.teacher_backend == "http":
        if not args.teacher_url:
            raise ValueError("--teacher_backend http requires --teacher_url")
        tok_id = str(args.teacher_tokenizer_path or args.teacher_model)
        return HttpVllmTeacherScorer(
            args.teacher_url,
            args.teacher_model,
            tok_id,
            api_key=args.teacher_api_key,
            timeout=args.teacher_http_timeout,
            teachers_dir=teachers_dir,
            hf_endpoint=args.hf_endpoint,
            allow_hf_fallback=allow_fb,
            local_files_only=local_only,
            sleep_mode=bool(getattr(args, "teacher_vllm_sleep", 0)),
            http_concurrency=int(getattr(args, "teacher_http_concurrency", 8)),
            reasoning_effort=str(getattr(args, "teacher_reasoning_effort", "medium")),
        )
    raise ValueError(f"Unknown --teacher_backend {args.teacher_backend!r}")


def _find_pause_marker(ckpt_dir: Path) -> Path | None:
    for p in (ckpt_dir / ".pause_request", ROOT / "checkpoints/.pause_request"):
        if p.exists():
            return p
    return None


def _verify_saved_checkpoint(save_dir: Path, ckpt_dir: Path, name: str, step: int) -> None:
    w = save_dir / f"{name}_step{step:05d}.pth"
    r = ckpt_dir / f"{name}_resume.pth"
    for p in (w, r):
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Checkpoint verification failed: missing or empty {p}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Instinct On-Policy Distillation (OPD) trainer")
    # Student model & tokenizer
    ap.add_argument("--init_weights", type=Path, required=True)
    ap.add_argument("--config_path", type=Path, required=True)
    ap.add_argument("--tokenizer_path", type=Path, default=None, help="Auto-detects model_v3 when vocab_size==24576, else model")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use_grad_checkpoint", type=int, default=2, help="Student gradient checkpointing level (default 2 = full layer)")
    ap.add_argument("--train_policy", default="full", help="Named trainability policy from trainer.moe_trainability (e.g. full, moe_pilot_down_only, moe_pilot_down_and_router, dense_control_down_only, routed_all)")
    ap.add_argument("--router_lr", type=float, default=None, help="Independent LR for mlp.gate.weight (e.g. 1e-5)")
    ap.add_argument("--routed_lr_scale", type=float, default=1.0, help="Optional LR scale for routed MoE params")

    # Teacher scorer
    ap.add_argument("--teacher_backend", choices=["hf", "instinct", "http"], default="hf")
    ap.add_argument("--teacher_model", default="openbmb/MiniCPM5-2B", help="Repo id (auto-resolved under --teachers_dir), local folder, Instinct .pth, or HTTP model name")
    ap.add_argument("--teachers_dir", type=Path, default=DEFAULT_TEACHERS_DIR, help="Managed external teacher root (default: models/teachers)")
    ap.add_argument("--teacher_config_path", type=Path, default=None, help="Required when --teacher_backend instinct")
    ap.add_argument("--teacher_tokenizer_path", type=str, default=None, help="Optional override tokenizer path/repo for teacher")
    ap.add_argument("--teacher_url", default=None, help="Base URL for --teacher_backend http (vLLM/SGLang)")
    ap.add_argument("--teacher_api_key", default=None)
    ap.add_argument("--teacher_http_timeout", type=float, default=120.0)
    ap.add_argument("--teacher_vllm_sleep", type=int, default=0, help="Call vLLM /sleep?level=1 outside scoring and /wake_up during scoring (auto-enables --offload_student_during_teacher 1 for single-GPU 30B OPD)")
    ap.add_argument("--teacher_http_concurrency", type=int, default=8, help="Parallel HTTP prefill workers for --teacher_backend http")
    ap.add_argument("--teacher_reasoning_effort", default="medium", help="Reasoning effort passed to Muse-Glimmer teacher chat template (low|medium|high|xhigh)")
    ap.add_argument("--teacher_offload", choices=["auto", "cpu", "none"], default="auto", help="Offload teacher to CPU outside scoring (auto: cpu on <24 GiB GPUs, none on 32 GiB RTX 5090)")
    ap.add_argument("--offload_student_during_teacher", type=int, default=0, help="Move student to CPU during teacher scoring to minimize peak VRAM (auto-enabled on OOM)")
    ap.add_argument("--teacher_chunk_size", type=int, default=256, help="Token chunk size for streaming teacher lm_head log-probs")
    ap.add_argument("--teacher_temperature", type=float, default=1.0)
    ap.add_argument("--hf_endpoint", default=os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT), help="Primary HuggingFace endpoint (default: https://hf-mirror.com)")
    ap.add_argument("--allow_hf_fallback", type=int, default=1, help="Fallback to https://huggingface.co if primary --hf_endpoint fails")
    ap.add_argument("--local_files_only", type=int, default=0)

    # Data & outputs
    ap.add_argument("--train_data", type=Path, required=True, help="RLVR JSONL, ChatML JSONL/Parquet, plain QA file, or directory")
    ap.add_argument("--val_data", type=Path, default=None, help="Optional WASI-verified val JSONL")
    ap.add_argument("--difficulties", default="", help="Optional comma-separated difficulty filter")
    ap.add_argument("--domains", default="", help="Optional comma-separated domain filter")
    ap.add_argument("--val_difficulties", default="")
    ap.add_argument("--max_train_rows", type=int, default=0, help="Optional cap on loaded train prompts (0 = all)")
    ap.add_argument("--default_system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--save_name", default="instinct_v3_opd_v1")
    ap.add_argument("--save_dir", type=Path, default=ROOT / "out/instinct_v3_opd_v1")
    ap.add_argument("--ckpt_dir", type=Path, default=ROOT / "checkpoints/instinct_v3_opd_v1")

    # Rollout settings
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--problems_per_step", type=int, default=4)
    ap.add_argument("--num_generations", type=int, default=4)
    ap.add_argument("--rollout_batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--max_total_len", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--think_ratio", type=float, default=1.0)
    ap.add_argument("--use_mxfp8_cache", type=int, default=1)
    ap.add_argument("--keep_kv_cache", type=int, default=1)
    ap.add_argument("--continuous_rollouts", type=int, default=0, help="Use PersistentPagedRolloutEngine (group-broadcast prefill + continuous paged slot refill + reusable CUDA graph)")
    ap.add_argument("--kv_budget_gb", type=float, default=0.0, help="Explicit paged KV VRAM cap in GiB when --continuous_rollouts 1 (0 = auto free_ratio)")
    ap.add_argument("--check_interval", type=int, default=32, help="Decode tokens between host EOS/refill checks when --continuous_rollouts 1")

    # OPD alignment & objective
    ap.add_argument("--same_vocab_kl", choices=["sampled", "full"], default="sampled", help="When student & teacher share identical tokenizers: sampled advantage or exact chunked full-vocab reverse KL")
    ap.add_argument("--max_span_tokens", type=int, default=16, help="Mask cross-tokenizer aligned spans longer than N tokens on either side")
    ap.add_argument("--span_adv_mode", choices=["exact", "per_token"], default="exact", help="exact: assign clip(A_u) to each token in span u (unbiased span PG); per_token: clip(A_u / |S_u|)")
    ap.add_argument("--align_eos", type=int, default=1, help="Include 1:1 student<->teacher EOS span when completion ends with EOS")
    ap.add_argument("--skip_unclosed_think", type=int, default=0, help="Skip rollouts that did not close </think>")
    ap.add_argument("--opd_think_only", type=int, default=0, help="Skip OPD teacher scoring on nothink (thinking=False) rollouts while still allowing WASI RLVR supervision (prevents cross-template teachers like Muse from penalizing direct-code nothink answers)")
    ap.add_argument("--opd_weight", type=float, default=1.0)
    ap.add_argument("--rlvr_weight", type=float, default=0.0, help="0 = pure OPD (skip WASI); >0 = hybrid OPD + WASI execution reward on rows with unit tests")
    ap.add_argument("--strict_pass_gate", type=int, default=1, help="Never give positive RLVR advantage to non-passing trajectories or negative RLVR advantage to passing trajectories")
    ap.add_argument("--rlvr_skip_zero_pass", type=int, default=1, help="Skip group-relative RLVR contrast on 0-pass groups so wrong short answers are never favored over unclosed attempts when nobody solved the problem")
    ap.add_argument("--rlvr_skip_all_pass", type=int, default=1, help="Skip group-relative RLVR contrast on all-pass groups so long correct reasoning traces are never penalized against shorter passes")
    ap.add_argument("--opd_clamp_failed_pos", type=int, default=1, help="Clamp positive whitened OPD advantages to 0 on WASI-verified wrong rollouts (corrective negative teacher tokens still apply)")
    ap.add_argument("--pass_len_bonus", type=float, default=0.0, help="Within-group length conciseness bonus among >=2 clean passing rollouts of the same problem (0 disables; never penalizes lone Hard passes)")
    ap.add_argument("--mask_truncated_nonloop", type=int, default=0, help="Mask cap-truncated non-looping unclosed_think rollouts out of RLVR reward so deep Hard thinking is not penalized")
    ap.add_argument("--nonloop_rep_thresh", type=float, default=0.68, help="Digit-normalized unique-5gram threshold at or above which cap-truncated unclosed_think rollouts count as genuine non-looping reasoning")
    ap.add_argument("--length_norm_neg", type=int, default=0, help="Scale negative RLVR/loop advantages by min(1, avg_pos_len / traj_len) so long unclosed rollouts do not swamp neg_ratio")
    ap.add_argument("--length_norm_pos", type=int, default=0, help="Scale positive RLVR advantages by min(2, avg_pos_len / traj_len) so long rambling passes do not drown out concise passes and inflate CoT length")
    ap.add_argument("--overlong_buffer_frac", type=float, default=0.0, help="DAPO soft overlong buffer fraction of max_new_tokens for NON-passing rollouts (0 disables; never penalizes passing traces)")
    ap.add_argument("--overlong_penalty", type=float, default=0.0, help="Max soft overlong reward penalty at max_new_tokens cap for NON-passing rollouts (0 disables)")
    ap.add_argument("--loop_tail_penalty", type=float, default=0.0, help="Direct negative advantage applied ONLY to the tail of severe-looping unclosed_think rollouts (breaks 0/G all-loop Hard groups)")
    ap.add_argument("--loop_tail_frac", type=float, default=0.35, help="Fraction of trailing completion tokens receiving --loop_tail_penalty")
    ap.add_argument("--loop_rep_thresh", type=float, default=0.65, help="unique-5gram threshold below which an unclosed_think rollout counts as a severe loop")
    ap.add_argument("--unclosed_think_penalty", type=float, default=0.0, help="Additional negative RLVR reward subtracted from unclosed_think rollouts (0 disables; never affects passing rollouts)")
    ap.add_argument("--curriculum_mode", choices=["uniform", "mgpo"], default="uniform", help="Problem sampling curriculum: uniform or MGPO frontier weighting (prioritizes 0 < pass_rate < 1)")
    ap.add_argument("--wasi_workers", type=int, default=16)
    ap.add_argument("--wasi_timeout_s", type=int, default=2)
    ap.add_argument("--loss_type", choices=["cispo", "dapo"], default="cispo")
    ap.add_argument("--adv_norm", choices=["auto", "group_center", "batch_center", "whiten", "seg_center", "seg_whiten", "none"], default="auto")
    ap.add_argument("--adv_clip", type=float, default=5.0)
    ap.add_argument("--epsilon_low", type=float, default=0.20)
    ap.add_argument("--epsilon_high", type=float, default=0.28)
    ap.add_argument("--cispo_eps_high", type=float, default=5.0)
    ap.add_argument("--neg_ratio", type=float, default=0.0, help="Optional BatchedMuon safety cap: total negative token adv mass <= neg_ratio * positive mass (0 disables)")
    ap.add_argument("--ref_kl_beta", type=float, default=0.0, help="Optional frozen reference-model KL penalty coefficient (0 disables)")
    ap.add_argument("--ref_weights", type=Path, default=None, help="Reference weights when --ref_kl_beta > 0 (defaults to --init_weights)")

    # Optimizer & schedule
    ap.add_argument("--optimizer", choices=["adamw", "muon", "adafactor"], default="adamw")
    ap.add_argument("--param_dtype", choices=["auto", "fp32", "bf16"], default="auto", help="auto: fp32 for adamw/adafactor, bf16 (with mantissa) for muon")
    ap.add_argument("--fp32_master_weights", type=int, default=0, help="Keep lossless CPU FP32 master weights & optimizer states while running live CUDA model in --param_dtype (eliminates BF16 truncation bias at low RL LR with zero optimizer VRAM overhead)")
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--min_lr", type=float, default=5e-7)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--ppo_epochs", type=int, default=1)
    ap.add_argument("--entropy_floor", type=float, default=0.0, help="If >0 and previous entropy < floor, raise temp by +0.10 and halve LR")
    ap.add_argument("--pack_update_tokens", type=int, default=16384, help="Max tokens per packed FlexAttention block (0 disables packing)")
    ap.add_argument("--student_chunk_size", type=int, default=256)

    # Checkpointing & eval
    ap.add_argument("--eval_interval", type=int, default=25)
    ap.add_argument("--save_interval", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from_resume", type=int, default=0)
    ap.add_argument("--skip_init_val", type=int, default=0)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.teacher_backend == "http" and abs(float(args.teacher_temperature) - 1.0) > 1e-6:
        raise ValueError(
            f"--teacher_backend http requires --teacher_temperature 1.0 "
            f"(got {args.teacher_temperature}; OpenAI /v1/completions echo logprobs ignore temperature)."
        )

    cfg_dict = json.loads(args.config_path.read_text(encoding="utf-8"))
    orig_max_pos = int(cfg_dict.get("max_position_embeddings", 4096))
    # Round expanded RoPE table up to the 256-token forward padding multiple so single-doc
    # padded blocks never exceed `freqs_cos` when `--max_total_len` is not divisible by 256.
    req_max_pos = ((int(args.max_total_len) + 255) // 256) * 256
    if req_max_pos > orig_max_pos:
        print(
            f"[OPD Init] Expanding student max_position_embeddings {orig_max_pos} -> {req_max_pos} "
            f"(max_total_len={args.max_total_len}, rope_theta={cfg_dict.get('rope_theta')})",
            flush=True,
        )
        cfg_dict["max_position_embeddings"] = req_max_pos
    cfg_dict["use_grad_checkpoint"] = int(args.use_grad_checkpoint)
    cfg_dict["dropout"] = 0.0
    lm_cfg = InstinctConfig(**cfg_dict)
    lm_cfg.use_grad_checkpoint = int(args.use_grad_checkpoint)

    tok_dir = args.tokenizer_path or (
        ROOT / ("model_v3" if lm_cfg.vocab_size == 24576 and (ROOT / "model_v3").is_dir() else "model")
    )
    student_tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    validate_tokenizer_vocab_size(student_tok, lm_cfg.vocab_size, source="OPD student model")
    pad_id = student_tok.pad_token_id if student_tok.pad_token_id is not None else 0

    model = InstinctForCausalLM(lm_cfg)
    sd = torch.load(args.init_weights, map_location="cpu", weights_only=True)
    missing, unexpected = _load_state_dict_checked(model, sd, label="OPD Init")
    del sd
    print(
        f"[OPD Init] Student {args.init_weights} (missing={len(missing)}, unexpected={len(unexpected)}, "
        f"vocab={lm_cfg.vocab_size}, max_pos={lm_cfg.max_position_embeddings})",
        flush=True,
    )

    param_dtype = args.param_dtype
    if param_dtype == "auto":
        param_dtype = "bf16" if args.optimizer == "muon" else "fp32"
    os.environ["INSTINCT_FLEX_AUTOTUNE"] = "0"
    if int(args.use_grad_checkpoint) > 0:
        # Avoid torch.compile LRU graph reordering between checkpoint forward & recompute
        # (PyTorch #166926 CheckpointError on varying packed sequence shapes).
        try:
            torch._C._dynamo.eval_frame._set_lru_cache(False)
        except Exception:
            pass
    use_fp32_master = bool(getattr(args, "fp32_master_weights", 0))
    if args.optimizer == "muon" and param_dtype == "bf16" and not use_fp32_master:
        os.environ["INSTINCT_MUON_BACKEND"] = "batched"
        os.environ["INSTINCT_MUON_MANTISSA"] = "1"
        os.environ["INSTINCT_MUON_MOMENTUM_DTYPE"] = "bf16"
        os.environ["INSTINCT_MUON_FUSED_UPDATES"] = "0"
        os.environ["INSTINCT_MUON_NS_BACKEND"] = "torch"
    else:
        os.environ["INSTINCT_MUON_MANTISSA"] = "0"
        if args.optimizer == "muon":
            os.environ["INSTINCT_MUON_BACKEND"] = "batched"
            os.environ["INSTINCT_MUON_FUSED_UPDATES"] = "0"
            os.environ["INSTINCT_MUON_NS_BACKEND"] = "torch"

    # When using vLLM sleep-mode swapping on a single GPU, put the live HTTP teacher to sleep
    # BEFORE allocating student weights/KV cache on CUDA so startup never OOMs.
    teacher_enabled = float(args.opd_weight) > 0.0
    teacher_offload = _resolve_teacher_offload(args.teacher_offload, args.device)
    teacher = None
    t_load = time.perf_counter()
    if teacher_enabled and args.teacher_backend == "http" and getattr(args, "teacher_vllm_sleep", 0):
        teacher = _build_teacher(args, offload_to_cpu=teacher_offload)
        teacher.finish_scoring()
        print(
            f"[OPD Teacher] Put vLLM server at {args.teacher_url} to sleep (level=1) before student GPU init.",
            flush=True,
        )

    model = model.to(device=args.device)
    cast_training_parameters(model, param_dtype)
    if getattr(args, "train_policy", "full") != "full":
        from trainer.moe_trainability import apply_train_policy
        pinfo = apply_train_policy(model, args.train_policy, router_active=True)
        print(
            f"[OPD Policy] policy={args.train_policy} trainable={pinfo['trainable_params']:,} "
            f"({pinfo['trainable_tensors']} tensors, frozen={pinfo['frozen_tensors']})",
            flush=True,
        )
    optimize_inference(model, "auto")
    if args.use_mxfp8_cache and not args.continuous_rollouts and str(args.device).startswith("cuda"):
        from model.mxfp8_cache import install as install_mxfp8_cache
        install_mxfp8_cache(model, args.max_total_len, args.max_total_len, free_ratio=0.90)

    opt_kwargs: dict = {"weight_decay": args.weight_decay}
    if use_fp32_master:
        optimizer: Any = FP32MasterWeightOptimizer(
            model,
            lr=args.lr,
            optimizer=args.optimizer,
            router_lr=getattr(args, "router_lr", None),
            routed_lr_scale=float(getattr(args, "routed_lr_scale", 1.0)),
            **opt_kwargs,
        )
        master_gb = sum(mp.numel() * 4 for _, _, mp in optimizer._pairs) / (1024 ** 3)
        print(
            f"[OPD Opt] FP32 CPU master weights active ({len(optimizer._pairs)} params, "
            f"{master_gb:.2f} GiB host RAM; live CUDA weights in {param_dtype} IEEE RTN, "
            f"opt={args.optimizer})",
            flush=True,
        )
    else:
        if args.optimizer == "muon" and param_dtype == "bf16":
            opt_kwargs.update(use_mantissa=True, momentum_dtype="bf16")
        optimizer = build_optimizer(model.named_parameters(), lr=args.lr, optimizer=args.optimizer, **opt_kwargs)

    # Load frozen teacher scorer only when --opd_weight > 0 (bypass when disabled!)
    if not teacher_enabled:
        same_tok = False
        use_full_vocab_kl = False
        align_mode = "disabled_opd_weight_0"
        print("[OPD Teacher] Bypassed teacher loading & scoring (--opd_weight <= 0).", flush=True)
    else:
        if teacher is None:
            t_load = time.perf_counter()
            teacher = _build_teacher(args, offload_to_cpu=teacher_offload)
        same_tok = tokenizers_identical(student_tok, teacher.tokenizer)
        use_full_vocab_kl = bool(same_tok and args.same_vocab_kl == "full")
        if use_full_vocab_kl and not teacher.supports_full_vocab:
            raise ValueError("--same_vocab_kl full requires a local HF/Instinct teacher exposing backbone + lm_head.")
        if not same_tok and args.same_vocab_kl == "full":
            print(
                "[OPD Init] Mismatched tokenizers detected; falling back from full-vocab KL to "
                "UTF-8 byte-span aligned sampled reverse KL.",
                flush=True,
            )
        align_mode = (
            "same_vocab_full_kl"
            if use_full_vocab_kl
            else ("same_vocab_sampled_kl" if same_tok else "cross_vocab_byte_span_kl")
        )
        print(
            f"[OPD Teacher] backend={args.teacher_backend} model={args.teacher_model} "
            f"vocab={len(teacher.tokenizer)} align={align_mode} offload_cpu={teacher_offload} "
            f"max_ctx={teacher.max_context_len} loaded in {time.perf_counter()-t_load:.1f}s",
            flush=True,
        )

    # Optional frozen reference model for --ref_kl_beta > 0
    ref_model: InstinctForCausalLM | None = None
    if args.ref_kl_beta > 0.0:
        ref_path = args.ref_weights or args.init_weights
        ref_cfg = InstinctConfig(**{**cfg_dict, "use_grad_checkpoint": 0, "dropout": 0.0})
        ref_model = InstinctForCausalLM(ref_cfg)
        ref_sd = torch.load(ref_path, map_location="cpu", weights_only=True)
        _load_state_dict_checked(ref_model, ref_sd, label="OPD Ref")
        del ref_sd
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.to(device="cpu" if teacher_offload else args.device, dtype=torch.bfloat16)
        print(f"[OPD Ref] Loaded frozen reference {ref_path} (beta={args.ref_kl_beta}, offload={teacher_offload})", flush=True)

    # Load prompts
    diffs = {d.strip() for d in args.difficulties.split(",") if d.strip()} or None
    doms = {d.strip() for d in args.domains.split(",") if d.strip()} or None
    train_pool = load_opd_prompts(
        args.train_data,
        difficulties=diffs,
        domains=doms,
        max_rows=args.max_train_rows,
        default_system_prompt=args.default_system_prompt,
    )
    if not train_pool:
        raise RuntimeError(f"No valid prompts loaded from {args.train_data}")
    n_testable = sum(1 for r in train_pool if r["has_wasi_tests"])

    val_pool: list[dict] = []
    if args.val_data is not None:
        v_diffs = {d.strip().lower() for d in args.val_difficulties.split(",") if d.strip()} or None
        if v_diffs and ("all" in v_diffs or "*" in v_diffs):
            v_diffs = None
        val_pool = load_opd_prompts(
            args.val_data,
            difficulties=v_diffs,
            max_rows=0,
            default_system_prompt=args.default_system_prompt,
        )
        validate_eval_pool(train_pool, val_pool)
    print(
        f"[OPD Data] train_pool={len(train_pool)} (wasi_testable={n_testable}) | val_pool={len(val_pool)} | "
        f"opd_w={args.opd_weight} rlvr_w={args.rlvr_weight} loss={args.loss_type} adv_norm={args.adv_norm} "
        f"opt={args.optimizer}({param_dtype})",
        flush=True,
    )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    passing_buf_path = args.save_dir / "verified_passing_traces.jsonl"
    metrics_log_path = args.save_dir / "opd_metrics.jsonl"

    rng = random.Random(args.seed)
    start_step = 1
    total_verified_saved = 0
    last_nonzero_ent = 0.50
    prob_stats: dict[str, list[int]] = {}
    resume_path = args.ckpt_dir / f"{args.save_name}_resume.pth"
    if args.from_resume and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        saved_pd = ck.get("param_dtype")
        saved_opt = ck.get("optimizer_name")
        if saved_pd and saved_pd != param_dtype:
            print(f"[OPD Resume] Warning: checkpoint param_dtype={saved_pd} != current {param_dtype}", flush=True)
        if saved_opt and saved_opt != args.optimizer:
            print(f"[OPD Resume] Warning: checkpoint optimizer={saved_opt} != current {args.optimizer}", flush=True)
        _load_state_dict_checked(model, ck["model"], label="OPD Resume")
        optimizer.load_state_dict(ck["optimizer"])
        refresh_fused_decode_projections(model)
        start_step = int(ck["step"]) + 1
        total_verified_saved = int(ck.get("total_verified_saved", 0))
        if isinstance(ck.get("prob_stats"), dict):
            prob_stats = {str(k): [int(v[0]), int(v[1])] for k, v in ck["prob_stats"].items()}
        if ck.get("last_nonzero_ent") is not None:
            last_nonzero_ent = float(ck["last_nonzero_ent"])
        if ck.get("rng_state") is not None:
            rng.setstate(ck["rng_state"])
        if ck.get("np_rng_state") is not None:
            np.random.set_state(ck["np_rng_state"])
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"])
        if ck.get("cuda_rng_state") is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(ck["cuda_rng_state"])
            except Exception as exc:
                print(f"[OPD Resume] Skipped CUDA RNG restore ({exc})", flush=True)
        print(
            f"[OPD Resume] Restored step {start_step - 1} "
            f"(verified_saved={total_verified_saved}, last_ent={last_nonzero_ent:.4f})",
            flush=True,
        )

    # Lazy WASI pool: only spawned when rlvr_weight > 0 (and testable rows exist) or val_data is set.
    need_wasi = (args.rlvr_weight > 0.0 and n_testable > 0) or bool(val_pool)
    wasi_pool: ThreadPoolExecutor | None = None
    score_trajectory_fn = None
    if need_wasi:
        from scripts.wasi_lcb_judge import judge_code_wasi, score_trajectory
        score_trajectory_fn = score_trajectory
        wasi_pool = ThreadPoolExecutor(max_workers=args.wasi_workers)
        if val_pool and val_pool[0].get("ref_solution"):
            judge_code_wasi(val_pool[0], val_pool[0]["ref_solution"], timeout_s=3)

    dev_obj = torch.device(args.device)
    is_cuda_dev = dev_obj.type == "cuda" and torch.cuda.is_available()
    keep_kv_cache = bool(args.keep_kv_cache)
    offload_student = bool(args.offload_student_during_teacher or getattr(args, "teacher_vllm_sleep", 0))
    active_pack_tokens = int(args.pack_update_tokens)
    rollout_engine: Any = None
    _rollout_engine_builds = 0

    def _ensure_rollout_engine() -> Any:
        nonlocal rollout_engine, _rollout_engine_builds
        if not (args.continuous_rollouts and is_cuda_dev):
            return None
        if rollout_engine is None:
            from model.mxfp8_cache import PersistentPagedRolloutEngine
            rollout_engine = PersistentPagedRolloutEngine(
                model,
                student_tok,
                context=args.max_total_len,
                batch_size=args.rollout_batch_size,
                check_interval=args.check_interval,
                kv_budget_gb=args.kv_budget_gb,
                free_ratio=0.35,
                verbose=(_rollout_engine_builds == 0),
            )
            _rollout_engine_builds += 1
        return rollout_engine

    _ensure_rollout_engine()

    try:
        if val_pool and start_step == 1 and not args.skip_init_val and wasi_pool and score_trajectory_fn:
            t_v = time.perf_counter()
            v_th = _run_opd_val_eval(
                model, student_tok, val_pool, wasi_pool, score_trajectory_fn,
                max_new_tokens=args.max_new_tokens,
                max_total_len=args.max_total_len,
                batch_size=args.rollout_batch_size,
                device=args.device,
                thinking=True,
                rollout_engine=rollout_engine,
            )
            print(
                f"[Val step=0] think pass@1={v_th['pass@1']:.4f} ({v_th['passed']}/{v_th['tasks']}) "
                f"avg_tok={v_th['avg_tokens']} ({time.perf_counter()-t_v:.1f}s)",
                flush=True,
            )

        for step in range(start_step, args.steps + 1):
            t_step = time.perf_counter()
            if is_cuda_dev:
                torch.cuda.reset_peak_memory_stats(dev_obj)

            prog = (step - 1) / max(args.steps - 1, 1)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            step_temp = args.temperature
            if args.entropy_floor > 0.0 and last_nonzero_ent < args.entropy_floor:
                cur_lr *= 0.5
                step_temp = min(1.10, args.temperature + 0.10)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            batch_probs = sample_opd_batch(
                rng,
                train_pool,
                args.problems_per_step,
                curriculum_mode=args.curriculum_mode,
                prob_stats=prob_stats,
            )
            rollout_prompts: list[str] = []
            rollout_meta: list[tuple[int, dict, bool, bool]] = []
            for p_idx, prob in enumerate(batch_probs):
                thinking = rng.random() < args.think_ratio
                ptxt = render_chat_prompt(student_tok, prob["messages"], thinking=thinking)
                prompt_opened_think = ptxt.rstrip(" \t\r\n").endswith("<think>")
                for _g in range(args.num_generations):
                    rollout_prompts.append(ptxt)
                    rollout_meta.append((p_idx, prob, thinking, prompt_opened_think))

            # 1. Batched student rollouts (+ overlapped async WASI verification when rlvr_weight > 0)
            futs: list = [None] * len(rollout_prompts)

            def _on_rollout_one(orig_idx: int, item) -> None:
                if wasi_pool is None or score_trajectory_fn is None or args.rlvr_weight <= 0.0:
                    return
                p_ids, comp, cap = item
                # Skip degenerate/empty rollouts produced by over-length prompts so pass_rate stays accurate.
                if len(comp) < 2 or len(p_ids) + len(comp) > args.max_total_len:
                    return
                _, prob, thinking, _ = rollout_meta[orig_idx]
                if not prob["has_wasi_tests"]:
                    return
                txt = student_tok.decode(comp, skip_special_tokens=True)
                futs[orig_idx] = wasi_pool.submit(
                    score_trajectory_fn, prob, txt, thinking, cap, args.wasi_timeout_s,
                )

            def _on_rollout_batch(idxs, batch_items):
                for orig_idx, item in zip(idxs, batch_items):
                    _on_rollout_one(orig_idx, item)

            t_gen = time.perf_counter()
            model.eval()
            active_engine = _ensure_rollout_engine()
            if active_engine is not None:
                gens = active_engine.generate_tokens(
                    rollout_prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=step_temp,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    seed=args.seed + step * 1009,
                    on_complete=_on_rollout_one,
                )
            else:
                gens = generate_batches_tokens(
                    model,
                    student_tok,
                    rollout_prompts,
                    max_new_tokens=args.max_new_tokens,
                    max_total_len=args.max_total_len,
                    temperature=step_temp,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    batch_size=args.rollout_batch_size,
                    device=args.device,
                    clear_cache_after=(not keep_kv_cache) or teacher_offload,
                    on_batch_complete=_on_rollout_batch,
                )
            gen_s = time.perf_counter() - t_gen
            total_gen_tok = sum(len(c) for _, c, _ in gens)

            # Filter usable rollouts
            valid_indices: list[int] = []
            valid_seqs: list[tuple[list[int], list[int]]] = []
            for idx, (p_ids, c_ids, _cap) in enumerate(gens):
                if len(c_ids) < 2 or len(p_ids) + len(c_ids) > args.max_total_len:
                    continue
                valid_indices.append(idx)
                valid_seqs.append((p_ids, c_ids))

            # 2. Student completion log-probs (and optional ref log-probs)
            t_tchr = time.perf_counter()
            if teacher_offload or offload_student:
                _clear_student_kv_caches(model)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            student_opd_lps: list[torch.Tensor] = []
            student_old_lps: list[torch.Tensor | None] = [None] * len(valid_seqs)
            if valid_seqs and teacher_enabled and teacher is not None and not use_full_vocab_kl:
                need_old_t1 = args.ppo_epochs > 1
                lp_res, active_pack_tokens = _compute_student_logps_oom_safe(
                    model,
                    valid_seqs,
                    max_pack_tokens=active_pack_tokens,
                    chunk_size=args.student_chunk_size,
                    pad_id=pad_id,
                    temperature=args.teacher_temperature,
                    return_unscaled=need_old_t1,
                    device=args.device,
                    label="student",
                )
                if need_old_t1:
                    student_opd_lps, old_t1 = lp_res
                    student_old_lps = list(old_t1)
                else:
                    student_opd_lps = lp_res
                    if abs(float(args.teacher_temperature) - 1.0) <= 1e-6:
                        student_old_lps = list(student_opd_lps)
            elif valid_seqs and use_full_vocab_kl and args.ppo_epochs > 1 and args.rlvr_weight > 0.0:
                old_t1, active_pack_tokens = _compute_student_logps_oom_safe(
                    model,
                    valid_seqs,
                    max_pack_tokens=active_pack_tokens,
                    chunk_size=args.student_chunk_size,
                    pad_id=pad_id,
                    temperature=1.0,
                    return_unscaled=False,
                    device=args.device,
                    label="student old_logps",
                )
                student_old_lps = list(old_t1)

            ref_lps: list[torch.Tensor | None] = [None] * len(valid_seqs)
            if ref_model is not None and valid_seqs:
                if teacher_offload and is_cuda_dev:
                    ref_model.to(device=args.device)
                try:
                    computed_ref, active_pack_tokens = _compute_student_logps_oom_safe(
                        ref_model,
                        valid_seqs,
                        max_pack_tokens=active_pack_tokens,
                        chunk_size=args.student_chunk_size,
                        pad_id=pad_id,
                        temperature=1.0,
                        return_unscaled=False,
                        device=args.device,
                        label="reference",
                    )
                    ref_lps = list(computed_ref)
                finally:
                    if teacher_offload and is_cuda_dev:
                        ref_model.to(device="cpu")
                        gc.collect()
                        torch.cuda.empty_cache()

            # 3. Teacher scoring & reverse-KL alignment
            opd_results = []
            aligned_tok_total = 0
            cand_tok_total = 0
            aligned_spans_total = 0
            skipped_long_total = 0
            utf8_mismatch_count = 0
            unclosed_think_count = 0
            raw_kl_sum_total = 0.0
            span_t_len_total = 0

            if valid_seqs and teacher_enabled and teacher is not None and not use_full_vocab_kl:
                student_was_offloaded = False
                dropped_fused: list[tuple[torch.nn.Module, str]] = []
                moved_opt_state: list[tuple[dict, Any, torch.device]] = []

                def _offload_student_now() -> None:
                    nonlocal student_was_offloaded, dropped_fused, moved_opt_state, offload_student, rollout_engine
                    if student_was_offloaded or not is_cuda_dev:
                        return
                    if rollout_engine is not None:
                        rollout_engine.clear()
                        rollout_engine = None
                    _clear_student_kv_caches(model)
                    dropped_fused = _drop_student_fused_projections(model)
                    model.to(device="cpu")
                    moved_opt_state = _offload_optimizer_to_cpu(optimizer)
                    gc.collect()
                    torch.cuda.empty_cache()
                    student_was_offloaded = True
                    offload_student = True

                if offload_student and is_cuda_dev:
                    _offload_student_now()

                try:
                    try:
                        teacher.prepare_for_scoring()
                    except torch.cuda.OutOfMemoryError:
                        if not student_was_offloaded and is_cuda_dev:
                            print(
                                "[OPD OOM] Offloading student + fused buffers + optimizer to CPU during teacher load.",
                                flush=True,
                            )
                            _offload_student_now()
                            teacher.prepare_for_scoring()
                        else:
                            raise

                    def _score_teacher_oom_safe(input_ids: list[int], start_pos: int) -> torch.Tensor:
                        try:
                            return teacher.score_sequence_logps(
                                input_ids,
                                start_pos=start_pos,
                                temperature=args.teacher_temperature,
                            )
                        except torch.cuda.OutOfMemoryError:
                            if not student_was_offloaded and is_cuda_dev:
                                print(
                                    "[OPD OOM] Offloading student + fused buffers + optimizer to CPU during teacher forward.",
                                    flush=True,
                                )
                                teacher.finish_scoring()
                                _offload_student_now()
                                teacher.prepare_for_scoring()
                                return teacher.score_sequence_logps(
                                    input_ids,
                                    start_pos=start_pos,
                                    temperature=args.teacher_temperature,
                                )
                            raise

                    # Build all teacher sequence plans first so HTTP backends can prefill in parallel.
                    prepared_plans: list[tuple[int, Any, Any, list[int], int] | None] = []
                    for loc_i, orig_idx in enumerate(valid_indices):
                        p_ids, c_ids = valid_seqs[loc_i]
                        _, prob, thinking, opened_think = rollout_meta[orig_idx]
                        if args.opd_think_only and not thinking:
                            prepared_plans.append(None)
                            continue
                        if same_tok:
                            full_ids = p_ids + c_ids
                            prepared_plans.append((loc_i, None, None, full_ids, len(p_ids)))
                        else:
                            segs = split_completion_segments(
                                c_ids,
                                student_tok,
                                thinking_prompt_opened=opened_think,
                                allow_inline_think=thinking,
                            )
                            if thinking and not segs.has_closed_think:
                                unclosed_think_count += 1
                                if args.skip_unclosed_think:
                                    prepared_plans.append(None)
                                    continue
                            t_plan = build_teacher_sequence_plan(
                                teacher.tokenizer,
                                prob["messages"],
                                segs,
                                thinking=thinking,
                                align_eos=bool(args.align_eos),
                                max_teacher_len=teacher.max_context_len,
                                reasoning_effort=str(getattr(args, "teacher_reasoning_effort", "medium")),
                            )
                            t_start = len(t_plan.input_ids)
                            if t_plan.thought_t_slice is not None:
                                t_start = min(t_start, t_plan.thought_t_slice[0])
                            if t_plan.answer_t_slice is not None:
                                t_start = min(t_start, t_plan.answer_t_slice[0])
                            if t_plan.eos_t_index is not None:
                                t_start = min(t_start, t_plan.eos_t_index)
                            prepared_plans.append((loc_i, segs, t_plan, t_plan.input_ids, max(1, t_start)))

                    parallel_lps: dict[int, torch.Tensor] = {}
                    if isinstance(teacher, HttpVllmTeacherScorer):
                        active_items = [
                            (idx_p, item[3], item[4])
                            for idx_p, item in enumerate(prepared_plans)
                            if item is not None
                        ]
                        scored_list = teacher.score_sequences_logps_parallel(
                            [(ids_p, st_p) for _, ids_p, st_p in active_items],
                            temperature=args.teacher_temperature,
                        )
                        for (idx_p, _, _), t_lp_tensor in zip(active_items, scored_list):
                            parallel_lps[idx_p] = t_lp_tensor

                    for idx_p, item in enumerate(prepared_plans):
                        if item is None:
                            opd_results.append(None)
                            continue
                        loc_i, segs, t_plan, t_input_ids, t_start_pos = item
                        p_ids, _ = valid_seqs[loc_i]
                        s_lp = student_opd_lps[loc_i]
                        t_seq_lp = (
                            parallel_lps[idx_p]
                            if idx_p in parallel_lps
                            else _score_teacher_oom_safe(t_input_ids, start_pos=t_start_pos)
                        )
                        if same_tok:
                            res = compute_same_tokenizer_advantages(
                                s_lp,
                                t_seq_lp[len(p_ids):],
                                adv_clip=args.adv_clip,
                            )
                        else:
                            res = compute_cross_tokenizer_span_advantages(
                                s_lp,
                                t_seq_lp,
                                segs,
                                t_plan,
                                max_span_tokens=args.max_span_tokens,
                                adv_clip=args.adv_clip,
                                span_adv_mode=args.span_adv_mode,
                                align_eos=bool(args.align_eos),
                            )
                        opd_results.append(res)
                        aligned_tok_total += res.aligned_tokens
                        cand_tok_total += res.total_tokens
                        aligned_spans_total += res.aligned_spans
                        skipped_long_total += res.skipped_too_long_spans
                        utf8_mismatch_count += int(res.utf8_mismatch)
                        raw_kl_sum_total += res.raw_kl_sum
                        span_t_len_total += res.aligned_span_len_t
                finally:
                    teacher.finish_scoring()
                    if student_was_offloaded:
                        model.to(device=args.device)
                        _restore_student_fused_projections(dropped_fused)
                        _restore_optimizer_devices(moved_opt_state)
                        refresh_fused_decode_projections(model)
            teacher_s = time.perf_counter() - t_tchr

            # 4. Collect optional WASI RLVR rewards
            t_ver = time.perf_counter()
            rlvr_scored: list[dict | None] = [
                f.result() if f is not None else None for f in futs
            ]
            ver_s = time.perf_counter() - t_ver
            n_rlvr_checked = sum(1 for s in rlvr_scored if s is not None)
            n_rlvr_passed = sum(1 for s in rlvr_scored if s is not None and s["passed"])
            if n_rlvr_passed > 0:
                with passing_buf_path.open("a", encoding="utf-8") as pbf:
                    for (_, prob, thinking, _), sc in zip(rollout_meta, rlvr_scored):
                        if sc is not None and sc["passed"] and sc["rep_ratio"] >= 0.60:
                            conv = list(prob["messages"])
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
                                "thinking": thinking,
                                "conversations": conv,
                            }, ensure_ascii=False) + "\n")
                            total_verified_saved += 1

            # 5. Combine & normalize per-token advantages
            # Shape RLVR rewards with optional correctness-first length bonus + non-loop cap masking,
            # then compute full G-rollout RLVR reward pools per prompt before any OPD-side filtering
            # so surviving trajectories always normalize against the unbiased group baseline.
            shaped_rlvr_rewards: list[float | None] = [None] * len(rlvr_scored)
            loop_tail_pens: list[float] = [0.0] * len(rlvr_scored)
            group_clean_pass_lens: dict[int, list[int]] = {}
            full_rlvr_group_pass_counts: dict[int, tuple[int, int]] = {}
            for oi, sc in enumerate(rlvr_scored):
                if sc is None:
                    continue
                gid_oi = int(rollout_meta[oi][0])
                p_cnt, t_cnt = full_rlvr_group_pass_counts.get(gid_oi, (0, 0))
                full_rlvr_group_pass_counts[gid_oi] = (p_cnt + int(bool(sc["passed"])), t_cnt + 1)
                pid_oi = str(rollout_meta[oi][1].get("id", ""))
                if pid_oi:
                    st_oi = prob_stats.get(pid_oi)
                    if st_oi is None:
                        prob_stats[pid_oi] = [1, int(bool(sc["passed"]))]
                    else:
                        st_oi[0] += 1
                        st_oi[1] += int(bool(sc["passed"]))
                if sc["passed"] and float(sc.get("rep_ratio", 1.0)) >= 0.50:
                    group_clean_pass_lens.setdefault(gid_oi, []).append(len(gens[oi][1]))
            overlong_start = int(round(args.max_new_tokens * (1.0 - max(0.0, min(0.95, float(args.overlong_buffer_frac))))))
            overlong_span = max(1, int(args.max_new_tokens) - overlong_start)
            nonloop_thresh = float(args.nonloop_rep_thresh)
            full_rlvr_group_rewards: dict[int, list[float]] = {}
            for oi, sc in enumerate(rlvr_scored):
                if sc is None:
                    continue
                _, c_ids, hit_cap = gens[oi]
                rep = float(sc.get("rep_ratio", 1.0))
                if (
                    args.loop_tail_penalty > 0.0
                    and sc["status"] == "unclosed_think"
                    and rep < float(args.loop_rep_thresh)
                ):
                    loop_tail_pens[oi] = float(args.loop_tail_penalty)
                if (
                    args.mask_truncated_nonloop
                    and hit_cap
                    and sc["status"] == "unclosed_think"
                    and rep >= nonloop_thresh
                ):
                    continue
                r = float(sc["reward"])
                if (
                    args.unclosed_think_penalty > 0.0
                    and not sc["passed"]
                    and sc["status"] == "unclosed_think"
                ):
                    r -= float(args.unclosed_think_penalty)
                # Never penalize CORRECT passing traces for taking long reasoning chains!
                # Soft overlong shaping applies strictly to non-passing rollouts.
                if (
                    not sc["passed"]
                    and args.overlong_buffer_frac > 0.0
                    and args.overlong_penalty > 0.0
                    and len(c_ids) > overlong_start
                ):
                    frac_over = min(1.0, (len(c_ids) - overlong_start) / overlong_span)
                    r -= float(args.overlong_penalty) * frac_over
                gid_oi = int(rollout_meta[oi][0])
                if args.pass_len_bonus > 0.0 and sc["passed"] and rep >= 0.50:
                    plens = group_clean_pass_lens.get(gid_oi, [])
                    if len(plens) >= 2 and (max(plens) - min(plens)) >= 256:
                        rel = (len(c_ids) - min(plens)) / max(max(plens) - min(plens), 1)
                        r += float(args.pass_len_bonus) * (0.5 - rel)
                shaped_rlvr_rewards[oi] = r
                full_rlvr_group_rewards.setdefault(gid_oi, []).append(r)

            active_trajs: list[PackedOPDTrajectory] = []
            adv_stats = {"raw_adv_mean": 0.0, "raw_adv_std": 0.0, "final_adv_mean": 0.0, "final_adv_std": 0.0}
            if use_full_vocab_kl and valid_seqs:
                zero_advs = [torch.zeros(len(c), dtype=torch.float32) for _, c in valid_seqs]
                ones_masks = [torch.ones(len(c), dtype=torch.float32) for _, c in valid_seqs]
                gids = [rollout_meta[oi][0] for oi in valid_indices]
                r_vals = [shaped_rlvr_rewards[oi] for oi in valid_indices]
                r_passed = [
                    bool(rlvr_scored[oi]["passed"]) if rlvr_scored[oi] is not None else None
                    for oi in valid_indices
                ]
                r_ltp = [loop_tail_pens[oi] for oi in valid_indices]
                comb_advs, comb_masks, adv_stats = combine_and_normalize_advantages(
                    zero_advs,
                    ones_masks,
                    gids,
                    opd_weight=0.0,
                    rlvr_rewards=r_vals,
                    rlvr_group_rewards=full_rlvr_group_rewards,
                    rlvr_group_pass_counts=full_rlvr_group_pass_counts,
                    rlvr_passed=r_passed,
                    strict_pass_gate=bool(args.strict_pass_gate),
                    rlvr_skip_zero_pass=bool(args.rlvr_skip_zero_pass),
                    rlvr_skip_all_pass=bool(args.rlvr_skip_all_pass),
                    opd_clamp_failed_pos=bool(args.opd_clamp_failed_pos),
                    rlvr_weight=args.rlvr_weight,
                    adv_norm="none",
                    num_generations=args.num_generations,
                    neg_ratio=args.neg_ratio,
                    length_norm_neg=bool(args.length_norm_neg),
                    length_norm_pos=bool(args.length_norm_pos),
                    loop_tail_penalties=r_ltp if args.loop_tail_penalty > 0.0 else None,
                    loop_tail_frac=float(args.loop_tail_frac),
                )
                for loc_i in range(len(valid_seqs)):
                    p_ids, c_ids = valid_seqs[loc_i]
                    active_trajs.append(
                        PackedOPDTrajectory(
                            prompt_ids=p_ids,
                            comp_ids=c_ids,
                            adv=comb_advs[loc_i],
                            mask=comb_masks[loc_i],
                            old_logps=student_old_lps[loc_i],
                            ref_logps=ref_lps[loc_i],
                        )
                    )
            elif valid_seqs:
                # Keep unclosed-think rollouts skipped for OPD when RLVR or loop_tail_penalty is active so RLVR
                # retains the full group baseline and still penalizes incomplete/looping trajectories.
                kept_locs = [
                    i for i, r in enumerate(opd_results)
                    if r is not None
                    or (args.rlvr_weight > 0.0 and shaped_rlvr_rewards[valid_indices[i]] is not None)
                    or loop_tail_pens[valid_indices[i]] > 0.0
                ]
                if kept_locs:
                    raw_advs = [
                        opd_results[i].advantages
                        if opd_results[i] is not None
                        else torch.zeros(len(valid_seqs[i][1]), dtype=torch.float32)
                        for i in kept_locs
                    ]
                    raw_masks = [
                        opd_results[i].mask
                        if opd_results[i] is not None
                        else torch.zeros(len(valid_seqs[i][1]), dtype=torch.float32)
                        for i in kept_locs
                    ]
                    raw_seg_slices = [
                        opd_results[i].segment_slices
                        if opd_results[i] is not None
                        else ()
                        for i in kept_locs
                    ]
                    gids = [rollout_meta[valid_indices[i]][0] for i in kept_locs]
                    r_vals = [shaped_rlvr_rewards[valid_indices[i]] for i in kept_locs]
                    r_passed = [
                        bool(rlvr_scored[valid_indices[i]]["passed"])
                        if rlvr_scored[valid_indices[i]] is not None
                        else None
                        for i in kept_locs
                    ]
                    r_ltp = [loop_tail_pens[valid_indices[i]] for i in kept_locs]
                    comb_advs, comb_masks, adv_stats = combine_and_normalize_advantages(
                        raw_advs,
                        raw_masks,
                        gids,
                        opd_weight=args.opd_weight,
                        opd_segment_slices=raw_seg_slices,
                        rlvr_rewards=r_vals,
                        rlvr_group_rewards=full_rlvr_group_rewards,
                        rlvr_group_pass_counts=full_rlvr_group_pass_counts,
                        rlvr_passed=r_passed,
                        strict_pass_gate=bool(args.strict_pass_gate),
                        rlvr_skip_zero_pass=bool(args.rlvr_skip_zero_pass),
                        rlvr_skip_all_pass=bool(args.rlvr_skip_all_pass),
                        opd_clamp_failed_pos=bool(args.opd_clamp_failed_pos),
                        rlvr_weight=args.rlvr_weight,
                        adv_norm=args.adv_norm,
                        num_generations=args.num_generations,
                        neg_ratio=args.neg_ratio,
                        length_norm_neg=bool(args.length_norm_neg),
                        length_norm_pos=bool(args.length_norm_pos),
                        loop_tail_penalties=r_ltp if args.loop_tail_penalty > 0.0 else None,
                        loop_tail_frac=float(args.loop_tail_frac),
                    )
                    for k_i, loc_i in enumerate(kept_locs):
                        if float(comb_masks[k_i].sum().item()) <= 0.0:
                            continue
                        if args.ref_kl_beta <= 0.0 and float((comb_advs[k_i] * comb_masks[k_i]).abs().max().item()) <= 0.0:
                            continue
                        p_ids, c_ids = valid_seqs[loc_i]
                        active_trajs.append(
                            PackedOPDTrajectory(
                                prompt_ids=p_ids,
                                comp_ids=c_ids,
                                adv=comb_advs[k_i],
                                mask=comb_masks[k_i],
                                old_logps=student_old_lps[loc_i],
                                ref_logps=ref_lps[loc_i],
                            )
                        )

            # 6. Policy update step
            t_upd = time.perf_counter()
            loss_val = 0.0
            ent_val = 0.0
            clip_frac = 0.0
            kl_per_tok = raw_kl_sum_total / max(aligned_tok_total, 1)
            if active_trajs:
                if use_full_vocab_kl:
                    teacher.prepare_for_scoring()
                    try:
                        loss_val, ent_val, kl_per_tok = run_full_vocab_opd_update(
                            model,
                            optimizer,
                            teacher,
                            active_trajs,
                            opd_weight=args.opd_weight,
                            rlvr_weight=args.rlvr_weight,
                            temperature=args.teacher_temperature,
                            loss_type=args.loss_type,
                            epsilon_low=args.epsilon_low,
                            epsilon_high=args.epsilon_high,
                            cispo_eps_high=args.cispo_eps_high,
                            chunk_size=args.student_chunk_size,
                            pad_id=pad_id,
                            grad_clip=args.grad_clip,
                            ppo_epochs=args.ppo_epochs,
                            ref_kl_beta=args.ref_kl_beta,
                            device=args.device,
                        )
                    finally:
                        teacher.finish_scoring()
                    aligned_tok_total = sum(len(t.comp_ids) for t in active_trajs)
                    cand_tok_total = aligned_tok_total
                else:
                    completed_epochs = [0]
                    try:
                        loss_val, ent_val, clip_frac = run_sampled_opd_update(
                            model,
                            optimizer,
                            active_trajs,
                            ppo_epochs=args.ppo_epochs,
                            loss_type=args.loss_type,
                            epsilon_low=args.epsilon_low,
                            epsilon_high=args.epsilon_high,
                            cispo_eps_high=args.cispo_eps_high,
                            ref_kl_beta=args.ref_kl_beta,
                            pack_update_tokens=active_pack_tokens,
                            chunk_size=args.student_chunk_size,
                            pad_id=pad_id,
                            grad_clip=args.grad_clip,
                            start_epoch=0,
                            completed_epochs_out=completed_epochs,
                            device=args.device,
                        )
                    except torch.cuda.OutOfMemoryError:
                        optimizer.zero_grad(set_to_none=True)
                        if rollout_engine is not None:
                            rollout_engine.clear()
                            rollout_engine = None
                        _clear_student_kv_caches(model)
                        gc.collect()
                        torch.cuda.empty_cache()
                        keep_kv_cache = False
                        active_pack_tokens = 0
                        resume_ep = completed_epochs[0]
                        print(
                            f"[OPD OOM] Cleared KV cache & retrying policy update unpacked "
                            f"from epoch {resume_ep + 1}/{args.ppo_epochs} (persisting pack_update_tokens=0).",
                            flush=True,
                        )
                        if resume_ep < args.ppo_epochs:
                            loss_val, ent_val, clip_frac = run_sampled_opd_update(
                                model,
                                optimizer,
                                active_trajs,
                                ppo_epochs=args.ppo_epochs,
                                loss_type=args.loss_type,
                                epsilon_low=args.epsilon_low,
                                epsilon_high=args.epsilon_high,
                                cispo_eps_high=args.cispo_eps_high,
                                ref_kl_beta=args.ref_kl_beta,
                                pack_update_tokens=0,
                                chunk_size=args.student_chunk_size,
                                pad_id=pad_id,
                                grad_clip=args.grad_clip,
                                start_epoch=resume_ep,
                                completed_epochs_out=completed_epochs,
                                device=args.device,
                            )
            if ent_val > 0.0:
                last_nonzero_ent = ent_val
            upd_s = time.perf_counter() - t_upd

            align_cov = aligned_tok_total / max(cand_tok_total, 1)
            mean_span_s = aligned_tok_total / max(aligned_spans_total, 1)
            mean_span_t = span_t_len_total / max(aligned_spans_total, 1)
            vram_gb = (
                round(torch.cuda.max_memory_allocated(dev_obj) / 1e9, 2)
                if is_cuda_dev
                else 0.0
            )
            pass_rate = (n_rlvr_passed / n_rlvr_checked) if n_rlvr_checked > 0 else None
            row_log = {
                "step": step,
                "align_mode": align_mode,
                "lr": round(cur_lr, 9),
                "temp": round(step_temp, 3),
                "kl_s_t": round(kl_per_tok, 4),
                "align_cov": round(align_cov, 4),
                "aligned_tok": aligned_tok_total,
                "aligned_spans": aligned_spans_total,
                "mean_span_s": round(mean_span_s, 2),
                "mean_span_t": round(mean_span_t, 2),
                "skipped_long_spans": skipped_long_total,
                "utf8_mismatches": utf8_mismatch_count,
                "unclosed_think": unclosed_think_count,
                "raw_adv_mean": round(adv_stats["raw_adv_mean"], 4),
                "raw_adv_std": round(adv_stats["raw_adv_std"], 4),
                "final_adv_mean": round(adv_stats["final_adv_mean"], 4),
                "final_adv_std": round(adv_stats["final_adv_std"], 4),
                "pass_rate": round(pass_rate, 4) if pass_rate is not None else None,
                "active_trajs": len(active_trajs),
                "total_trajs": len(gens),
                "avg_gen_tok": round(total_gen_tok / max(len(gens), 1), 1),
                "gen_tok_s": round(total_gen_tok / max(gen_s, 1e-6), 1),
                "loss": round(loss_val, 5),
                "entropy": round(ent_val, 4),
                "clip_frac": round(clip_frac, 4),
                "gen_s": round(gen_s, 2),
                "teacher_s": round(teacher_s, 2),
                "ver_s": round(ver_s, 2),
                "upd_s": round(upd_s, 2),
                "step_s": round(time.perf_counter() - t_step, 2),
                "verified_saved": total_verified_saved,
                "vram_peak_gb": vram_gb,
            }
            with metrics_log_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")
            rlvr_str = f" pass={pass_rate*100:5.1f}%" if pass_rate is not None else ""
            print(
                f"[OPD {step:4d}/{args.steps}] kl={kl_per_tok:+.3f} cov={align_cov*100:5.1f}% "
                f"span={mean_span_s:.2f}/{mean_span_t:.2f} loss={loss_val:+.4f} ent={ent_val:.3f}"
                f"{rlvr_str} active={len(active_trajs)}/{len(gens)} tok={row_log['avg_gen_tok']:.1f} "
                f"({row_log['gen_tok_s']:.0f} tok/s) vram={vram_gb:.1f}G "
                f"(gen={gen_s:.1f}s tchr={teacher_s:.1f}s ver={ver_s:.1f}s upd={upd_s:.1f}s)",
                flush=True,
            )

            pause_hit = _find_pause_marker(args.ckpt_dir)
            if step % args.save_interval == 0 or step == args.steps or pause_hit is not None:
                save_opd_checkpoint(
                    model,
                    optimizer,
                    step,
                    args.save_dir,
                    args.ckpt_dir,
                    args.save_name,
                    lm_cfg,
                    args.config_path,
                    row_log,
                    rng_state=rng.getstate(),
                    total_verified_saved=total_verified_saved,
                    last_nonzero_ent=last_nonzero_ent,
                    param_dtype=param_dtype,
                    optimizer_name=args.optimizer,
                    prob_stats=prob_stats,
                )
                _verify_saved_checkpoint(args.save_dir, args.ckpt_dir, args.save_name, step)
            if (
                (step % args.eval_interval == 0 or step == args.steps)
                and val_pool
                and pause_hit is None
                and wasi_pool
                and score_trajectory_fn
            ):
                t_v = time.perf_counter()
                v_th = _run_opd_val_eval(
                    model, student_tok, val_pool, wasi_pool, score_trajectory_fn,
                    max_new_tokens=args.max_new_tokens,
                    max_total_len=args.max_total_len,
                    batch_size=args.rollout_batch_size,
                    device=args.device,
                    thinking=True,
                    rollout_engine=_ensure_rollout_engine(),
                )
                print(
                    f"[Val step={step}] think pass@1={v_th['pass@1']:.4f} ({v_th['passed']}/{v_th['tasks']}) "
                    f"avg_tok={v_th['avg_tokens']} ({time.perf_counter()-t_v:.1f}s)",
                    flush=True,
                )
                with metrics_log_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "val_think": v_th}) + "\n")
            if pause_hit is not None:
                pause_hit.unlink(missing_ok=True)
                print(f"[OPD Paused] Verified save at step {step}; exiting 42.", flush=True)
                raise SystemExit(42)
    finally:
        if rollout_engine is not None:
            rollout_engine.clear()
        if wasi_pool is not None:
            wasi_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

"""Unified Pure JAX Cloud-TPU / GPU / CPU training entry point for Instinct.

Supports ALL Instinct backbones and training stages:
- Backbones: Dense (V1/V2/V3), MoE, Linear (GatedDeltaNet), RecurrsiveInstinct, Looped Legacy
- Residuals: standard, mHC (Sinkhorn), AttnRes (full & block)
- Train types: pretrain, sft, lora, dpo, distill, grpo, cispo, ppo, code_rlvr
- Optimizers: Muon (vectorized Newton-Schulz + optional BF16/uint16 mantissa split & BF16 momentum),
              AdamW, Adafactor
- TPU Optimizations: 2D SPMD (FSDP x TP) mesh, Pallas Splash Attention with packed SegmentIds,
                     BF16 / INT8 (AQT) / FP8 MXU quantization, jax.lax.scan over layers & micro-batches,
                     jax.remat policies, chunked cross-entropy, async TPU host prefetching
- Save-and-pause: create ``checkpoints/.pause_request`` to finish the current accumulated
  optimizer update, save full resume state, and exit with code 42.

Run from repository root:
    python trainer/train_jax.py --train_type pretrain --config_path trainer/config_instinct_v3.json ...
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from model.jax_instinct.checkpoint import AsyncCheckpointer, load_checkpoint, save_checkpoint
from model.jax_instinct.config import JAXInstinctConfig
from model.jax_instinct.data import (
    DevicePrefetcher,
    group_micro_batches,
    iter_dpo_batches,
    iter_pretrain_batches,
    iter_rl_records,
    iter_sft_batches,
    load_tokenizer,
)
from model.jax_instinct.inference import generate
from model.jax_instinct.lora import DEFAULT_LORA_TARGETS, init_lora_params
from model.jax_instinct.model import (
    count_params,
    forward,
    init_params,
    sample_recurrent_steps,
)
from model.jax_instinct.objectives import (
    compute_gae,
    compute_group_advantages,
    distillation_loss_from_logits,
    dpo_loss_from_logps,
    grpo_cispo_loss,
    per_token_logps_and_entropy,
    positive_dominant_rlvr_loss,
    ppo_loss,
    pretrain_sft_loss,
)
from model.jax_instinct.optim import (
    OptimizerConfig,
    accumulate_gradients_scan,
    init_optimizer_state,
    lr_schedule_scale,
    optimizer_update,
)
from model.jax_instinct.rope import build_rope_caches
from model.jax_instinct.sharding import create_mesh, infer_param_sharding, shard_pytree


TRAIN_TYPES = (
    "pretrain",
    "sft",
    "lora",
    "dpo",
    "distill",
    "grpo",
    "cispo",
    "ppo",
    "code_rlvr",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure JAX Cloud-TPU Trainer for Instinct")
    p.add_argument("--train_type", choices=TRAIN_TYPES, default="pretrain")
    p.add_argument("--config_path", type=str, default=None)
    p.add_argument("--teacher_config_path", type=str, default=None)
    p.add_argument("--tokenizer_path", type=str, default="./model")
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--relay_base_url", "--relay-base-url", dest="relay_base_url", type=str, default=None,
                   help="Remote HTTP Range / data_relay base URL for .bin.xz shards")
    p.add_argument("--relay_bearer_token", "--bearer-token", dest="relay_bearer_token", type=str, default=None,
                   help="Optional Authorization Bearer token for --relay_base_url")
    p.add_argument("--xz_cache_dir", "--cache-dir", dest="xz_cache_dir", type=str, default=None,
                   help="Ring-buffer cache dir for .bin.xz shards (default: /dev/shm on Linux)")
    p.add_argument("--xz_prefetch_shards", "--prefetch-shards", dest="xz_prefetch_shards", type=int, default=2,
                   help="Number of upcoming .bin.xz shards to prefetch (ring holds 1 + N)")

    # Model overrides
    p.add_argument("--model_architecture", type=str, default=None)
    p.add_argument("--hidden_size", type=int, default=None)
    p.add_argument("--num_hidden_layers", type=int, default=None)
    p.add_argument("--num_attention_heads", type=int, default=None)
    p.add_argument("--num_key_value_heads", type=int, default=None)
    p.add_argument("--vocab_size", type=int, default=None)
    p.add_argument("--use_moe", type=int, choices=[0, 1], default=None)
    p.add_argument("--residual_type", choices=["standard", "mhc", "attnres"], default=None)

    # Precision, TPU quantization, attention, sharding
    p.add_argument("--dtype", choices=["fp32", "bfloat16", "float16"], default="bfloat16")
    p.add_argument("--param_dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--kv_cache_dtype", choices=["fp32", "bf16", "fp16", "int8", "fp8_e4m3", "fp8_e5m2"], default="bf16")
    p.add_argument("--quant_mode", choices=["none", "bf16", "int8", "fp8_e4m3", "fp8_e5m2"], default="bf16")
    p.add_argument("--attention_impl", choices=["auto", "splash", "xla", "cudnn", "math"], default="auto")
    p.add_argument("--splash_block_size", type=int, default=128)
    p.add_argument("--remat_policy", choices=["none", "dots_saveable", "nothing_saveable", "attn_only"], default="dots_saveable")
    p.add_argument("--scan_layers", type=int, choices=[0, 1], default=1)
    p.add_argument("--loss_chunk_size", type=int, default=1024)
    p.add_argument("--matmul_precision", choices=["default", "high", "highest"], default="default")
    p.add_argument("--fsdp", type=int, default=-1, help="FSDP mesh axis size (-1 = auto)")
    p.add_argument("--tp", type=int, default=1, help="Tensor-parallel mesh axis size")
    p.add_argument("--distributed", action="store_true", help="Call jax.distributed.initialize() for multi-host TPU pods")

    # Optimizer & schedule
    p.add_argument("--optimizer", choices=["muon", "adamw", "adafactor"], default="muon")
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--adamw_lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--lr_schedule", choices=["cosine", "wsd"], default="cosine")
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--decay_steps", type=int, default=0)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--muon_mantissa", type=int, choices=[0, 1], default=0)
    p.add_argument("--muon_momentum_dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--muon_ns_steps", type=int, default=5)

    # Batching & loop
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accumulation_steps", type=int, default=4)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--packing", action="store_true")
    p.add_argument("--packed_attention", action="store_true")
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=10000, help="Total optimizer steps for LR schedule")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--async_checkpoint", action="store_true")

    # Checkpoints & weights
    p.add_argument("--save_dir", type=str, default="./out")
    p.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    p.add_argument("--save_weight", type=str, default="jax_instinct")
    p.add_argument("--from_weight", type=str, default=None)
    p.add_argument("--from_teacher_weight", type=str, default=None)
    p.add_argument("--from_resume", type=int, choices=[0, 1], default=0)
    p.add_argument("--resume_path", type=str, default=None)

    # LoRA / DPO / Distill / RL / Code RLVR hyperparams
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_gen_len", type=int, default=256)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--epsilon", type=float, default=0.20)
    p.add_argument("--epsilon_high", type=float, default=0.28)
    p.add_argument("--cispo_clip_high", type=float, default=5.0)
    p.add_argument("--neg_ratio", type=float, default=0.05)
    p.add_argument("--entropy_floor", type=float, default=0.22)
    p.add_argument("--kl_coef", type=float, default=0.02)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--cliprange_value", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--ppo_update_iters", type=int, default=2)
    p.add_argument("--wasi_workers", type=int, default=8)
    return p


def build_config(args: argparse.Namespace) -> JAXInstinctConfig:
    overrides: dict[str, Any] = {
        "compute_dtype": args.dtype,
        "param_dtype": args.param_dtype,
        "kv_cache_dtype": args.kv_cache_dtype,
        "quant_mode": args.quant_mode,
        "attention_impl": args.attention_impl,
        "splash_block_size": args.splash_block_size,
        "remat_policy": args.remat_policy,
        "scan_layers": bool(args.scan_layers),
        "loss_chunk_size": args.loss_chunk_size,
        "matmul_precision": args.matmul_precision,
    }
    for k in (
        "model_architecture",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "residual_type",
    ):
        v = getattr(args, k, None)
        if v is not None:
            overrides[k] = v
    if args.use_moe is not None:
        overrides["use_moe"] = bool(args.use_moe)

    if args.config_path:
        return JAXInstinctConfig.from_json(args.config_path, **overrides)
    return JAXInstinctConfig.from_dict(overrides)


def _pause_requested(checkpoint_dir: Path) -> Optional[Path]:
    marker = checkpoint_dir / ".pause_request"
    return marker if marker.exists() else None


def _is_primary() -> bool:
    return jax.process_index() == 0


def _log(msg: str) -> None:
    if _is_primary():
        print(msg, flush=True)


def _save_pause_and_exit(
    checkpointer: AsyncCheckpointer,
    resume_path: Path,
    weights_path: Path,
    params: Any,
    cfg: JAXInstinctConfig,
    opt_state: Any,
    lora_params: Any,
    critic_params: Any,
    rng_key: jax.Array,
    progress: dict[str, Any],
    marker: Path,
) -> None:
    _log(f"[JAX Trainer] Pause requested via {marker}; saving full resume state at step={progress.get('step')}...")
    if _is_primary():
        checkpointer.flush()
        save_checkpoint(
            resume_path,
            params,
            cfg,
            opt_state=opt_state,
            lora_params=lora_params,
            critic_params=critic_params,
            rng_key=rng_key,
            progress=progress,
        )
        save_checkpoint(weights_path, params, cfg, lora_params=lora_params, progress=progress)
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
    checkpointer.close()
    _log(f"[JAX Trainer] Saved verified resume checkpoint to {resume_path}. Exiting with code 42.")
    sys.exit(42)


# ═══════════════════════════════════════════════════════════════
# Supervised & Preference Training Loop (Pretrain / SFT / LoRA / DPO / Distill)
# ═══════════════════════════════════════════════════════════════

def run_supervised_training(
    args: argparse.Namespace,
    cfg: JAXInstinctConfig,
    mesh,
    params: dict[str, Any],
    lora_params: Optional[dict[str, Any]],
    ref_params: Optional[dict[str, Any]],
    teacher_params: Optional[dict[str, Any]],
    teacher_cfg: Optional[JAXInstinctConfig],
    opt_cfg: OptimizerConfig,
    opt_state,
    rng_key: jax.Array,
    progress: dict[str, Any],
    resume_path: Path,
    weights_path: Path,
) -> None:
    from trainer.sharded_xz_reader import is_sharded_xz_source

    using_xz = args.train_type == "pretrain" and (
        args.relay_base_url is not None or is_sharded_xz_source(args.data_path)
    )
    tokenizer = None if using_xz else load_tokenizer(args.tokenizer_path)
    rope_caches = build_rope_caches(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_scaling)
    teacher_rope = (
        build_rope_caches(teacher_cfg.head_dim, teacher_cfg.max_position_embeddings, teacher_cfg.rope_theta, teacher_cfg.rope_scaling)
        if teacher_cfg is not None
        else None
    )
    is_lora = args.train_type == "lora"
    lora_scale = args.lora_alpha / max(args.lora_rank, 1)
    accum = max(1, args.accumulation_steps)
    scanned = "layers_scanned" in params

    param_sharding = infer_param_sharding(params, mesh, scanned_layers=scanned)
    trainable_template = lora_params if is_lora else params
    trainable_sharding = infer_param_sharding(trainable_template, mesh, scanned_layers=scanned)
    opt_sharding = infer_param_sharding(opt_state, mesh, scanned_layers=scanned)

    def _micro_loss(trainable, base_p, ref_p, teach_p, mb, key, rec_steps):
        active_params = base_p if is_lora else trainable
        active_lora = trainable if is_lora else None

        if args.train_type in ("pretrain", "sft", "lora"):
            return pretrain_sft_loss(
                active_params,
                cfg,
                mb,
                rope_caches=rope_caches,
                mesh=mesh,
                rng_key=key,
                training=True,
                lora_params=active_lora,
                lora_scale=lora_scale,
                num_steps=rec_steps,
            )

        if args.train_type == "dpo":
            pi_logps, _, aux = per_token_logps_and_entropy(
                active_params, cfg, mb["input_ids"], mb["labels"],
                rope_caches=rope_caches, mesh=mesh, rng_key=key, training=True,
            )
            ref_logps, _, _ = per_token_logps_and_entropy(
                ref_p, cfg, mb["input_ids"], mb["labels"],
                rope_caches=rope_caches, mesh=mesh, training=False,
            )
            mask = mb["loss_mask"]
            pi_seq = jnp.sum(pi_logps * mask, axis=-1)
            ref_seq = jnp.sum(ref_logps * mask, axis=-1)
            loss, metrics = dpo_loss_from_logps(pi_seq, ref_seq, beta=args.beta)
            return loss + aux, metrics

        if args.train_type == "distill":
            s_out = forward(
                active_params, cfg, mb["input_ids"],
                compute_logits=True, rope_caches=rope_caches, mesh=mesh, rng_key=key, training=True,
            )
            t_out = forward(
                teach_p, teacher_cfg, mb["input_ids"],
                compute_logits=True, rope_caches=teacher_rope, mesh=mesh, training=False,
            )
            loss, metrics = distillation_loss_from_logits(
                s_out.logits,
                t_out.logits,
                mb["labels"],
                loss_mask=mb.get("loss_mask"),
                alpha=args.alpha,
                temperature=args.temperature,
            )
            return loss + s_out.aux_loss, metrics

        raise ValueError(f"Unsupported supervised train_type: {args.train_type}")

    def _train_step_impl(trainable, base_p, ref_p, teach_p, o_state, micro_batches, lr_scale_val, key, rec_steps):
        loss, grads, metrics = accumulate_gradients_scan(
            lambda tr, mb, k: _micro_loss(tr, base_p, ref_p, teach_p, mb, k, rec_steps),
            trainable,
            micro_batches,
            key,
            num_micro_batches=accum,
        )
        new_tr, new_opt, gnorm = optimizer_update(trainable, grads, o_state, opt_cfg, lr_scale=lr_scale_val)
        metrics["grad_norm"] = gnorm
        return new_tr, new_opt, metrics

    # Compile with full 2D FSDP x TP sharding when multi-device mesh is active
    in_shardings = None
    out_shardings = None
    if mesh.size > 1:
        repl = NamedSharding(mesh, P())
        ref_sh = infer_param_sharding(ref_params, mesh, scanned_layers=scanned) if ref_params is not None else None
        teach_sh = (
            infer_param_sharding(teacher_params, mesh, scanned_layers="layers_scanned" in teacher_params)
            if teacher_params is not None
            else None
        )
        in_shardings = (trainable_sharding, param_sharding, ref_sh, teach_sh, opt_sharding, None, repl, repl)
        out_shardings = (trainable_sharding, opt_sharding, repl)

    train_step = jax.jit(
        _train_step_impl,
        static_argnums=(8,),
        donate_argnums=(0, 4),
    )

    step = int(progress.get("step", 0))
    start_epoch = int(progress.get("epoch", 0))
    skip_batches = int(progress.get("epoch_batches", 0))
    raw_xz_cursor = progress.get("xz_cursor")
    start_xz_cursor = (
        (int(raw_xz_cursor[0]), int(raw_xz_cursor[1]))
        if isinstance(raw_xz_cursor, (list, tuple)) and len(raw_xz_cursor) == 2
        else None
    )
    checkpoint_dir = Path(args.checkpoint_dir)

    with AsyncCheckpointer(enabled=args.async_checkpoint) as ckpt:
        for epoch in range(start_epoch, args.epochs):
            xz_cursor_queue: Optional[deque[tuple[int, int]]] = deque() if using_xz else None
            if args.train_type == "pretrain":
                raw_iter = iter_pretrain_batches(
                    args.data_path,
                    tokenizer,
                    batch_size=args.batch_size,
                    seq_len=args.max_seq_len,
                    packing=args.packing,
                    packed_attention=args.packed_attention,
                    process_index=jax.process_index(),
                    process_count=jax.process_count(),
                    skip_batches=skip_batches if epoch == start_epoch else 0,
                    relay_base_url=args.relay_base_url,
                    bearer_token=args.relay_bearer_token,
                    cache_dir=args.xz_cache_dir,
                    prefetch_shards=args.xz_prefetch_shards,
                    start_cursor=start_xz_cursor if epoch == start_epoch else None,
                    cursor_history=xz_cursor_queue,
                )
            elif args.train_type == "dpo":
                raw_iter = iter_dpo_batches(
                    args.data_path,
                    tokenizer,
                    batch_size=args.batch_size,
                    seq_len=args.max_seq_len,
                    process_index=jax.process_index(),
                    process_count=jax.process_count(),
                    skip_batches=skip_batches if epoch == start_epoch else 0,
                )
            else:
                raw_iter = iter_sft_batches(
                    args.data_path,
                    tokenizer,
                    batch_size=args.batch_size,
                    seq_len=args.max_seq_len,
                    process_index=jax.process_index(),
                    process_count=jax.process_count(),
                    skip_batches=skip_batches if epoch == start_epoch else 0,
                )

            grouped = group_micro_batches(raw_iter, accum)
            prefetcher = DevicePrefetcher(grouped, mesh=mesh, prefetch_size=2, micro_batch_axis=True)
            epoch_batches = skip_batches if epoch == start_epoch else 0
            t_last = time.perf_counter()
            tokens_since_log = 0

            for mb_stack in prefetcher:
                rng_key, step_key, rec_key = jax.random.split(rng_key, 3)
                rec_steps = (
                    sample_recurrent_steps(cfg, rec_key)
                    if cfg.model_architecture == "recurrsive_instinct"
                    else None
                )
                lr_scale_val = jnp.asarray(
                    lr_schedule_scale(
                        step,
                        args.total_steps,
                        schedule=args.lr_schedule,
                        warmup_steps=args.warmup_steps,
                        decay_steps=args.decay_steps,
                        min_lr_ratio=args.min_lr_ratio,
                    ),
                    dtype=jnp.float32,
                )

                trainable = lora_params if is_lora else params
                new_tr, opt_state, metrics = train_step(
                    trainable,
                    params if is_lora else None,
                    ref_params,
                    teacher_params,
                    opt_state,
                    mb_stack,
                    lr_scale_val,
                    step_key,
                    rec_steps,
                )
                if is_lora:
                    lora_params = new_tr
                else:
                    params = new_tr

                step += 1
                epoch_batches += accum
                tokens_since_log += int(mb_stack["input_ids"].size)
                progress = {"step": step, "epoch": epoch, "epoch_batches": epoch_batches}
                if xz_cursor_queue is not None:
                    last_cur = None
                    for _ in range(accum):
                        if xz_cursor_queue:
                            last_cur = xz_cursor_queue.popleft()
                    if last_cur is not None:
                        progress["xz_cursor"] = [int(last_cur[0]), int(last_cur[1])]

                if step % args.log_interval == 0 or step == 1:
                    m_host = {k: float(jax.device_get(v)) for k, v in metrics.items()}
                    dt = max(time.perf_counter() - t_last, 1e-6)
                    tok_s = tokens_since_log / dt
                    eff_lr = args.learning_rate * float(lr_scale_val)
                    _log(
                        f"[{args.train_type.upper()}][E{epoch+1}/{args.epochs}][step {step}] "
                        f"loss={m_host['loss']:.4f} gnorm={m_host.get('grad_norm', 0.0):.3f} "
                        f"lr={eff_lr:.2e} tok/s={tok_s:,.0f}"
                    )
                    t_last = time.perf_counter()
                    tokens_since_log = 0

                if step % args.save_interval == 0 and _is_primary():
                    ckpt.save(
                        resume_path,
                        params,
                        cfg,
                        weights_path=weights_path,
                        opt_state=opt_state,
                        lora_params=lora_params,
                        rng_key=rng_key,
                        progress=progress,
                    )

                marker = _pause_requested(checkpoint_dir)
                if marker is not None:
                    _save_pause_and_exit(
                        ckpt, resume_path, weights_path, params, cfg, opt_state,
                        lora_params, None, rng_key, progress, marker,
                    )

                if args.max_steps > 0 and step >= args.max_steps:
                    break

            skip_batches = 0
            start_xz_cursor = None
            if args.max_steps > 0 and step >= args.max_steps:
                break

        if _is_primary():
            ckpt.save(
                resume_path,
                params,
                cfg,
                weights_path=weights_path,
                opt_state=opt_state,
                lora_params=lora_params,
                rng_key=rng_key,
                progress=progress,
            )


# ═══════════════════════════════════════════════════════════════
# Online RL Training Loop (GRPO / CISPO / PPO / Code RLVR)
# ═══════════════════════════════════════════════════════════════

def run_rl_training(
    args: argparse.Namespace,
    cfg: JAXInstinctConfig,
    mesh,
    params: dict[str, Any],
    ref_params: Optional[dict[str, Any]],
    critic_params: Optional[dict[str, Any]],
    opt_cfg: OptimizerConfig,
    opt_state,
    rng_key: jax.Array,
    progress: dict[str, Any],
    resume_path: Path,
    weights_path: Path,
) -> None:
    tokenizer = load_tokenizer(args.tokenizer_path)
    rope_caches = build_rope_caches(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_scaling)
    is_ppo = args.train_type == "ppo"
    is_rlvr = args.train_type == "code_rlvr"
    checkpoint_dir = Path(args.checkpoint_dir)
    step = int(progress.get("step", 0))

    if is_rlvr:
        from scripts.wasi_lcb_judge import judge_code_wasi, score_trajectory
    else:
        judge_code_wasi = None
        score_trajectory = None

    def _rl_update_step(cur_params, cur_critic, cur_opt_state, rollouts, lr_scale_val):
        ids = rollouts["input_ids"]
        labels = rollouts["labels"]
        mask = rollouts["mask"]
        old_logps = rollouts["old_logps"]
        ref_logps = rollouts.get("ref_logps")
        advantages = rollouts["advantages"]

        def _loss_fn(state_tuple):
            p, c = state_tuple
            out = forward(p, cfg, ids, compute_logits=False, rope_caches=rope_caches, mesh=mesh, training=True)
            logps, ent, aux = per_token_logps_and_entropy(
                p, cfg, ids, labels, rope_caches=rope_caches, mesh=mesh, training=True
            )
            if is_ppo:
                values = jnp.einsum("bth,h->bt", out.hidden_states.astype(jnp.float32), c["value_head"].astype(jnp.float32))
                loss, metrics = ppo_loss(
                    logps, old_logps, ref_logps, values, rollouts["old_values"],
                    advantages, rollouts["returns"], mask,
                    clip_epsilon=args.epsilon, cliprange_value=args.cliprange_value,
                    kl_coef=args.kl_coef, vf_coef=args.vf_coef,
                )
            elif is_rlvr:
                loss, metrics = positive_dominant_rlvr_loss(
                    logps, old_logps, advantages, mask,
                    epsilon_low=args.epsilon, epsilon_high=args.epsilon_high, neg_ratio=args.neg_ratio,
                )
            else:
                loss, metrics = grpo_cispo_loss(
                    logps, old_logps, ref_logps, advantages, mask,
                    beta=args.beta, epsilon=args.epsilon, epsilon_high=args.epsilon_high,
                    cispo_clip_high=args.cispo_clip_high, kind=args.train_type,
                )
            metrics["entropy"] = jnp.sum(ent * mask) / jnp.maximum(jnp.sum(mask), 1.0)
            return loss + aux, metrics

        if is_ppo:
            (loss, metrics), (p_grads, c_grads) = jax.value_and_grad(_loss_fn, has_aux=True)((cur_params, cur_critic))
            new_p, new_opt, gnorm = optimizer_update(cur_params, p_grads, cur_opt_state, opt_cfg, lr_scale=lr_scale_val)
            # Lightweight critic SGD/Adam step
            new_c = jax.tree_util.tree_map(
                lambda w, g: (w.astype(jnp.float32) - args.learning_rate * float(lr_scale_val) * g.astype(jnp.float32)).astype(w.dtype),
                cur_critic,
                c_grads,
            )
        else:
            (loss, metrics), (p_grads, _) = jax.value_and_grad(_loss_fn, has_aux=True)((cur_params, cur_critic))
            new_p, new_opt, gnorm = optimizer_update(cur_params, p_grads, cur_opt_state, opt_cfg, lr_scale=lr_scale_val)
            new_c = cur_critic
        metrics["grad_norm"] = gnorm
        return new_p, new_c, new_opt, metrics

    rl_step_jit = jax.jit(_rl_update_step)

    @jax.jit
    def _eval_logps_and_values(p, c, ids, labels):
        out = forward(p, cfg, ids, compute_logits=False, rope_caches=rope_caches, mesh=mesh, training=False)
        logps, _, _ = per_token_logps_and_entropy(p, cfg, ids, labels, rope_caches=rope_caches, mesh=mesh, training=False)
        values = (
            jnp.einsum("bth,h->bt", out.hidden_states.astype(jnp.float32), c["value_head"].astype(jnp.float32))
            if c is not None
            else None
        )
        return logps, values

    cur_temp = float(args.temperature)
    with AsyncCheckpointer(enabled=args.async_checkpoint) as ckpt, ThreadPoolExecutor(max_workers=max(1, args.wasi_workers)) as pool:
        for epoch in range(args.epochs):
            records = list(iter_rl_records(args.data_path, process_index=jax.process_index(), process_count=jax.process_count()))
            for b_start in range(0, len(records), args.batch_size):
                batch_recs = records[b_start : b_start + args.batch_size]
                if not batch_recs:
                    continue

                prompts = [str(r.get("prompt") or r.get("question") or r.get("text") or "") for r in batch_recs]
                enc_list = [tokenizer.encode(pr, add_special_tokens=False)[-args.max_seq_len :] or [cfg.bos_token_id] for pr in prompts]
                p_len = max(len(e) for e in enc_list)
                pad_id = int(tokenizer.pad_token_id or 0)
                # Left-pad prompts and replicate num_generations times
                padded = [[pad_id] * (p_len - len(e)) + e for e in enc_list]
                rep_prompts = [row for row in padded for _ in range(args.num_generations)]
                prompt_arr = jnp.asarray(rep_prompts, dtype=jnp.int32)

                rng_key, gen_key = jax.random.split(rng_key)
                full_seqs = generate(
                    params,
                    cfg,
                    prompt_arr,
                    max_new_tokens=args.max_gen_len,
                    temperature=cur_temp,
                    top_p=0.95,
                    rng_key=gen_key,
                    mesh=mesh,
                )
                full_np = np.asarray(jax.device_get(full_seqs), dtype=np.int32)
                comp_np = full_np[:, p_len:]

                # Score completions (WASI judge for code_rlvr, or rule/format reward fallback)
                rewards = np.zeros(full_np.shape[0], dtype=np.float32)
                decoded = [tokenizer.decode(row.tolist(), skip_special_tokens=True) for row in comp_np]
                if is_rlvr and judge_code_wasi is not None:
                    futs = []
                    for i, text in enumerate(decoded):
                        rec = batch_recs[i // args.num_generations]
                        futs.append(pool.submit(score_trajectory, text, rec))
                    for i, fut in enumerate(futs):
                        res = fut.result()
                        rewards[i] = float(res[0] if isinstance(res, tuple) else res)
                else:
                    for i, text in enumerate(decoded):
                        rec = batch_recs[i // args.num_generations]
                        answer = str(rec.get("answer", ""))
                        if answer and answer in text:
                            rewards[i] = 1.0
                        elif len(text.strip()) > 0:
                            rewards[i] = 0.1

                x_ids = jnp.asarray(full_np[:, :-1], dtype=jnp.int32)
                y_ids = jnp.asarray(full_np[:, 1:], dtype=jnp.int32)
                comp_mask = np.zeros_like(full_np[:, 1:], dtype=np.float32)
                comp_mask[:, max(0, p_len - 1) :] = (full_np[:, p_len:] != pad_id).astype(np.float32)
                mask_j = jnp.asarray(comp_mask, dtype=jnp.float32)

                old_logps, old_vals = _eval_logps_and_values(params, critic_params, x_ids, y_ids)
                ref_logps = (
                    _eval_logps_and_values(ref_params, None, x_ids, y_ids)[0]
                    if ref_params is not None
                    else old_logps
                )

                if is_ppo:
                    adv_np, ret_np = compute_gae(
                        rewards, np.asarray(jax.device_get(old_vals)), comp_mask, gamma=args.gamma, lam=args.lam
                    )
                    rollout_dict = {
                        "input_ids": x_ids,
                        "labels": y_ids,
                        "mask": mask_j,
                        "old_logps": old_logps,
                        "ref_logps": ref_logps,
                        "old_values": old_vals,
                        "advantages": jnp.asarray(adv_np),
                        "returns": jnp.asarray(ret_np),
                    }
                    n_iters = args.ppo_update_iters
                else:
                    adv_np = compute_group_advantages(rewards, args.num_generations)
                    rollout_dict = {
                        "input_ids": x_ids,
                        "labels": y_ids,
                        "mask": mask_j,
                        "old_logps": old_logps,
                        "ref_logps": ref_logps if args.beta > 0 else None,
                        "advantages": jnp.asarray(adv_np),
                    }
                    n_iters = 1

                lr_scale = lr_schedule_scale(
                    step, args.total_steps, schedule=args.lr_schedule,
                    warmup_steps=args.warmup_steps, decay_steps=args.decay_steps, min_lr_ratio=args.min_lr_ratio,
                )
                metrics = {}
                for _ in range(n_iters):
                    params, critic_params, opt_state, metrics = rl_step_jit(
                        params, critic_params, opt_state, rollout_dict, jnp.asarray(lr_scale, dtype=jnp.float32)
                    )

                step += 1
                progress = {"step": step, "epoch": epoch}
                m_host = {k: float(jax.device_get(v)) for k, v in metrics.items()}

                # Entropy-floor adaptive guard for Code RLVR
                if is_rlvr and m_host.get("entropy", 1.0) < args.entropy_floor:
                    cur_temp = min(1.5, args.temperature + 0.12)
                else:
                    cur_temp = float(args.temperature)

                if step % args.log_interval == 0 or step == 1:
                    _log(
                        f"[{args.train_type.upper()}][step {step}] loss={m_host['loss']:.4f} "
                        f"reward={rewards.mean():.3f} ent={m_host.get('entropy', 0.0):.3f} "
                        f"gnorm={m_host.get('grad_norm', 0.0):.3f}"
                    )

                if step % args.save_interval == 0 and _is_primary():
                    ckpt.save(
                        resume_path, params, cfg, weights_path=weights_path,
                        opt_state=opt_state, critic_params=critic_params, rng_key=rng_key, progress=progress,
                    )

                marker = _pause_requested(checkpoint_dir)
                if marker is not None:
                    _save_pause_and_exit(
                        ckpt, resume_path, weights_path, params, cfg, opt_state,
                        None, critic_params, rng_key, progress, marker,
                    )

                if args.max_steps > 0 and step >= args.max_steps:
                    break
            if args.max_steps > 0 and step >= args.max_steps:
                break

        if _is_primary():
            ckpt.save(
                resume_path, params, cfg, weights_path=weights_path,
                opt_state=opt_state, critic_params=critic_params, rng_key=rng_key, progress=progress,
            )


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.data_path and not args.relay_base_url:
        raise SystemExit("error: one of --data_path or --relay_base_url is required")
    if args.distributed:
        jax.distributed.initialize()

    mesh = create_mesh(fsdp=args.fsdp, tp=args.tp)
    cfg = build_config(args)
    rng_key = jax.random.PRNGKey(args.seed)
    rng_key, init_key, lora_key = jax.random.split(rng_key, 3)

    _log(
        f"[JAX Instinct] backend={jax.default_backend()} devices={jax.device_count()} "
        f"mesh={dict(mesh.shape)} arch={cfg.model_architecture} moe={cfg.use_moe} "
        f"residual={cfg.residual_type} quant={cfg.quant_mode} attn={cfg.attention_impl} "
        f"scan_layers={cfg.can_scan_layers}"
    )

    params = init_params(cfg, init_key)
    _log(f"[JAX Instinct] Initialized {count_params(params):,} parameters")

    is_lora = args.train_type == "lora"
    lora_params = init_lora_params(params, cfg, lora_key, rank=args.lora_rank, target_modules=DEFAULT_LORA_TARGETS) if is_lora else None
    critic_params = {"value_head": jnp.zeros((cfg.hidden_size,), dtype=jnp.float32)} if args.train_type == "ppo" else None

    opt_cfg = OptimizerConfig(
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        muon_ns_steps=args.muon_ns_steps,
        muon_mantissa=bool(args.muon_mantissa),
        muon_momentum_dtype=args.muon_momentum_dtype,
        scanned_layers="layers_scanned" in params,
    )
    opt_state = init_optimizer_state(lora_params if is_lora else params, opt_cfg)

    save_dir = Path(args.save_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    suffix = f"_{cfg.hidden_size}{'_moe' if cfg.use_moe else ''}"
    weights_path = save_dir / f"{args.save_weight}{suffix}.npz"
    resume_path = Path(args.resume_path) if args.resume_path else (ckpt_dir / f"{args.save_weight}{suffix}_resume.npz")
    progress: dict[str, Any] = {}

    if args.from_resume and resume_path.exists():
        loaded = load_checkpoint(
            resume_path,
            cfg=cfg,
            opt_template=opt_state,
            lora_template=lora_params,
            critic_template=critic_params,
        )
        params = loaded["params"]
        if loaded["opt_state"] is not None:
            opt_state = loaded["opt_state"]
        if loaded["lora_params"] is not None:
            lora_params = loaded["lora_params"]
        if loaded["critic_params"] is not None:
            critic_params = loaded["critic_params"]
        if loaded["rng_key"] is not None:
            rng_key = loaded["rng_key"]
        progress = loaded["progress"]
        _log(f"[JAX Instinct] Resumed from {resume_path} at progress={progress}")
    elif args.from_weight:
        loaded = load_checkpoint(args.from_weight, cfg=cfg)
        params = loaded["params"]
        _log(f"[JAX Instinct] Loaded initial weights from {args.from_weight}")

    ref_params = None
    if args.train_type in ("dpo", "grpo", "cispo", "ppo") and (args.beta > 0 or args.train_type in ("dpo", "ppo")):
        ref_params = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params)

    teacher_params = None
    teacher_cfg = None
    if args.train_type == "distill":
        if not args.from_teacher_weight:
            raise ValueError("--train_type distill requires --from_teacher_weight")
        teacher_cfg = JAXInstinctConfig.from_json(args.teacher_config_path) if args.teacher_config_path else cfg
        teacher_params = load_checkpoint(args.from_teacher_weight, cfg=teacher_cfg)["params"]

    # Place PyTrees onto the 2D TPU mesh
    scanned = "layers_scanned" in params
    if mesh.size > 1:
        params = shard_pytree(params, mesh, scanned_layers=scanned)
        opt_state = shard_pytree(opt_state, mesh, scanned_layers=scanned)
        if lora_params is not None:
            lora_params = shard_pytree(lora_params, mesh, scanned_layers=scanned)
        if ref_params is not None:
            ref_params = shard_pytree(ref_params, mesh, scanned_layers=scanned)
        if teacher_params is not None:
            teacher_params = shard_pytree(teacher_params, mesh, scanned_layers="layers_scanned" in teacher_params)

    if args.train_type in ("pretrain", "sft", "lora", "dpo", "distill"):
        run_supervised_training(
            args, cfg, mesh, params, lora_params, ref_params, teacher_params, teacher_cfg,
            opt_cfg, opt_state, rng_key, progress, resume_path, weights_path,
        )
    else:
        run_rl_training(
            args, cfg, mesh, params, ref_params, critic_params,
            opt_cfg, opt_state, rng_key, progress, resume_path, weights_path,
        )


if __name__ == "__main__":
    main()

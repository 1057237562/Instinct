"""Benchmark Pure JAX Instinct V3 BF16 pretrain tokens/sec on Cloud TPU v6e.

Measures steady-state JIT-compiled training step throughput (forward + backward
+ gradient accumulation + Muon/AdamW optimizer update) with zero host-I/O
bottleneck, reporting tokens/sec and BF16 MFU against TPU v6e (918 TFLOPs/chip).

Usage:
    python experiments/bench_jax_tpu_v6e.py --config_path trainer/config_instinct_v3.json
    python experiments/bench_jax_tpu_v6e.py --sweep
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from model.jax_instinct.config import JAXInstinctConfig
from model.jax_instinct.model import count_params, init_params
from model.jax_instinct.objectives import pretrain_sft_loss
from model.jax_instinct.optim import (
    OptimizerConfig,
    accumulate_gradients_scan,
    init_optimizer_state,
    optimizer_update,
)
from model.jax_instinct.rope import build_rope_caches
from model.jax_instinct.sharding import create_mesh, shard_pytree


def estimate_model_flops_per_token(cfg: JAXInstinctConfig, seq_len: int) -> float:
    """Standard 6*N + 6*L*H_q*D*T causal Transformer training FLOPs per token."""
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    l = cfg.num_hidden_layers
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    d = cfg.head_dim
    v = cfg.vocab_size

    attn_params = (hq * d * h) + 2 * (hkv * d * h) + (h * hq * d)
    mlp_params = 3 * inter * h
    non_emb = l * (attn_params + mlp_params)
    lm_head = v * h
    dense_flops = 6.0 * (non_emb + lm_head)
    attn_flops = 6.0 * l * hq * d * seq_len
    return dense_flops + attn_flops


def run_one(
    *,
    config_path: str,
    batch_size: int,
    accum: int,
    seq_len: int,
    remat_policy: str,
    attention_impl: str,
    splash_block_size: int,
    loss_chunk_size: int,
    scan_layers: int,
    optimizer: str,
    muon_mantissa: int,
    muon_momentum_dtype: str,
    packed_attention: bool,
    warmup_steps: int,
    bench_steps: int,
    peak_tflops_per_chip: float,
) -> dict[str, Any]:
    mesh = create_mesh(fsdp=-1, tp=1)
    cfg = JAXInstinctConfig.from_json(
        config_path,
        compute_dtype="bfloat16",
        param_dtype="bf16",
        quant_mode="bf16",
        attention_impl=attention_impl,
        splash_block_size=splash_block_size,
        remat_policy=remat_policy,
        scan_layers=bool(scan_layers),
        loss_chunk_size=loss_chunk_size,
        matmul_precision="default",
    )
    rng = jax.random.PRNGKey(42)
    rng, init_key, data_key = jax.random.split(rng, 3)

    params = init_params(cfg, init_key)
    n_params = count_params(params)
    scanned = "layers_scanned" in params
    opt_cfg = OptimizerConfig(
        optimizer=optimizer,
        learning_rate=3e-4,
        weight_decay=0.1,
        grad_clip=1.0,
        muon_mantissa=bool(muon_mantissa),
        muon_momentum_dtype=muon_momentum_dtype,
        scanned_layers=scanned,
    )
    opt_state = init_optimizer_state(params, opt_cfg)
    if mesh.size > 1:
        params = shard_pytree(params, mesh, scanned_layers=scanned)
        opt_state = shard_pytree(opt_state, mesh, scanned_layers=scanned)

    rope_caches = build_rope_caches(
        cfg.head_dim,
        max(cfg.max_position_embeddings, seq_len),
        cfg.rope_theta,
        cfg.rope_scaling,
    )

    # Synthetic packed pretrain micro-batches directly on device (zero host I/O bottleneck)
    k1, k2 = jax.random.split(data_key)
    input_ids = jax.random.randint(k1, (accum, batch_size, seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
    labels = jax.random.randint(k2, (accum, batch_size, seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
    mb_stack: dict[str, jnp.ndarray] = {"input_ids": input_ids, "labels": labels}
    if packed_attention:
        # 2 packed documents per sequence
        half = seq_len // 2
        doc_row = jnp.concatenate([jnp.ones((half,), dtype=jnp.int32), jnp.full((seq_len - half,), 2, dtype=jnp.int32)])
        mb_stack["sequence_ids"] = jnp.broadcast_to(doc_row[None, None, :], (accum, batch_size, seq_len))

    def _micro_loss(p, mb, k):
        return pretrain_sft_loss(
            p,
            cfg,
            mb,
            rope_caches=rope_caches,
            mesh=mesh,
            rng_key=k,
            training=True,
        )

    def _train_step(p, o_state, mbs, lr_scale, key):
        loss, grads, metrics = accumulate_gradients_scan(
            _micro_loss,
            p,
            mbs,
            key,
            num_micro_batches=accum,
        )
        new_p, new_opt, gnorm = optimizer_update(p, grads, o_state, opt_cfg, lr_scale=lr_scale)
        metrics["grad_norm"] = gnorm
        return new_p, new_opt, metrics

    train_step = jax.jit(_train_step, donate_argnums=(0, 1))
    lr_scale = jnp.asarray(1.0, dtype=jnp.float32)

    # Compile + warmup
    t_c0 = time.perf_counter()
    for _ in range(max(1, warmup_steps)):
        rng, step_key = jax.random.split(rng)
        params, opt_state, metrics = train_step(params, opt_state, mb_stack, lr_scale, step_key)
        jax.block_until_ready(metrics["loss"])
    compile_and_warmup_s = time.perf_counter() - t_c0

    # Steady-state timed window
    t0 = time.perf_counter()
    last_loss = None
    for _ in range(bench_steps):
        rng, step_key = jax.random.split(rng)
        params, opt_state, metrics = train_step(params, opt_state, mb_stack, lr_scale, step_key)
        last_loss = metrics["loss"]
    jax.block_until_ready(last_loss)
    elapsed_s = time.perf_counter() - t0

    tokens_per_step = batch_size * accum * seq_len
    total_tokens = tokens_per_step * bench_steps
    tok_per_s = total_tokens / elapsed_s
    step_ms = (elapsed_s / bench_steps) * 1000.0
    flops_per_tok = estimate_model_flops_per_token(cfg, seq_len)
    achieved_tflops = (tok_per_s * flops_per_tok) / 1e12
    total_peak_tflops = peak_tflops_per_chip * jax.device_count()
    mfu_pct = 100.0 * achieved_tflops / total_peak_tflops

    return {
        "ok": True,
        "backend": jax.default_backend(),
        "devices": jax.device_count(),
        "device_kind": str(jax.devices()[0].device_kind),
        "params": n_params,
        "batch_size": batch_size,
        "accum": accum,
        "seq_len": seq_len,
        "tokens_per_step": tokens_per_step,
        "remat_policy": remat_policy,
        "attention_impl": attention_impl,
        "splash_block_size": splash_block_size,
        "loss_chunk_size": loss_chunk_size,
        "scan_layers": bool(scan_layers),
        "optimizer": optimizer,
        "packed_attention": packed_attention,
        "compile_warmup_s": round(compile_and_warmup_s, 2),
        "step_ms": round(step_ms, 2),
        "tok_per_s": round(tok_per_s, 1),
        "achieved_tflops": round(achieved_tflops, 2),
        "mfu_pct": round(mfu_pct, 2),
        "loss": round(float(jax.device_get(last_loss)), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Pure JAX Instinct BF16 pretrain throughput on TPU v6e")
    p.add_argument("--config_path", type=str, default="trainer/config_instinct_v3.json")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=4096)
    p.add_argument("--remat_policy", type=str, default="dots_saveable")
    p.add_argument("--attention_impl", type=str, default="splash")
    p.add_argument("--splash_block_size", type=int, default=256)
    p.add_argument("--loss_chunk_size", type=int, default=4096)
    p.add_argument("--scan_layers", type=int, default=1)
    p.add_argument("--optimizer", type=str, default="muon")
    p.add_argument("--muon_mantissa", type=int, default=1)
    p.add_argument("--muon_momentum_dtype", type=str, default="bf16")
    p.add_argument("--packed_attention", type=int, default=1)
    p.add_argument("--warmup_steps", type=int, default=2)
    p.add_argument("--bench_steps", type=int, default=10)
    p.add_argument("--peak_tflops", type=float, default=918.0, help="BF16 peak TFLOPs per chip (v6e=918, v5e=197)")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--json_out", type=str, default=None)
    args = p.parse_args()

    print(
        f"[ENV] jax={jax.__version__} backend={jax.default_backend()} "
        f"devices={jax.device_count()} kind={jax.devices()[0].device_kind}",
        flush=True,
    )

    configs: list[dict[str, Any]]
    if args.sweep:
        configs = [
            # Baseline & block/remat/batch sweep for BF16 on TPU v6e-1 (32 GB HBM)
            dict(batch_size=2, accum=4, remat_policy="dots_saveable", attention_impl="splash", splash_block_size=128, loss_chunk_size=1024, scan_layers=1),
            dict(batch_size=4, accum=4, remat_policy="dots_saveable", attention_impl="splash", splash_block_size=256, loss_chunk_size=4096, scan_layers=1),
            dict(batch_size=4, accum=4, remat_policy="dots_saveable", attention_impl="splash", splash_block_size=512, loss_chunk_size=4096, scan_layers=1),
            dict(batch_size=4, accum=4, remat_policy="none", attention_impl="splash", splash_block_size=512, loss_chunk_size=4096, scan_layers=1),
            dict(batch_size=2, accum=8, remat_policy="none", attention_impl="splash", splash_block_size=512, loss_chunk_size=4096, scan_layers=1),
            dict(batch_size=8, accum=2, remat_policy="dots_saveable", attention_impl="splash", splash_block_size=512, loss_chunk_size=4096, scan_layers=1),
            dict(batch_size=8, accum=2, remat_policy="nothing_saveable", attention_impl="splash", splash_block_size=512, loss_chunk_size=4096, scan_layers=1),
            dict(batch_size=4, accum=4, remat_policy="dots_saveable", attention_impl="xla", splash_block_size=256, loss_chunk_size=4096, scan_layers=1),
        ]
    else:
        configs = [
            dict(
                batch_size=args.batch_size,
                accum=args.accum,
                remat_policy=args.remat_policy,
                attention_impl=args.attention_impl,
                splash_block_size=args.splash_block_size,
                loss_chunk_size=args.loss_chunk_size,
                scan_layers=args.scan_layers,
            )
        ]

    results = []
    for i, c in enumerate(configs, 1):
        label = (
            f"B={c['batch_size']} A={c['accum']} remat={c['remat_policy']} "
            f"attn={c['attention_impl']}(blk={c['splash_block_size']}) "
            f"ce_chk={c['loss_chunk_size']} scan={c['scan_layers']}"
        )
        print(f"\n[{i}/{len(configs)}] Running {label} ...", flush=True)
        try:
            res = run_one(
                config_path=args.config_path,
                seq_len=args.seq_len,
                optimizer=args.optimizer,
                muon_mantissa=args.muon_mantissa,
                muon_momentum_dtype=args.muon_momentum_dtype,
                packed_attention=bool(args.packed_attention),
                warmup_steps=args.warmup_steps,
                bench_steps=args.bench_steps,
                peak_tflops_per_chip=args.peak_tflops,
                **c,
            )
            print(
                f"  -> {res['tok_per_s']:,.1f} tok/s | {res['step_ms']:.1f} ms/step | "
                f"{res['achieved_tflops']:.1f} TFLOPs | MFU={res['mfu_pct']:.1f}% | "
                f"compile+warm={res['compile_warmup_s']:.1f}s | loss={res['loss']}",
                flush=True,
            )
            results.append(res)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"  -> FAILED: {err_msg}", flush=True)
            results.append({"ok": False, "config": c, "error": err_msg})

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()

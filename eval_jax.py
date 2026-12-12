"""CLI inference and throughput benchmark for Pure JAX Instinct models.

Supports JAX ``.npz``, native cuBLAS ``.npz``, and PyTorch ``.pth`` checkpoints
across Dense, MoE, Linear (GatedDeltaNet), and RecurrsiveInstinct backbones.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from model.jax_instinct.checkpoint import load_checkpoint
from model.jax_instinct.config import JAXInstinctConfig
from model.jax_instinct.data import load_tokenizer
from model.jax_instinct.inference import generate
from model.jax_instinct.model import count_params, init_params
from model.jax_instinct.sharding import create_mesh, shard_pytree


def parse_args():
    p = argparse.ArgumentParser(description="Pure JAX Instinct inference & decode benchmark")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to .npz or .pth checkpoint")
    p.add_argument("--config_path", type=str, default=None, help="Model config JSON (optional if embedded)")
    p.add_argument("--tokenizer_path", type=str, default="./model")
    p.add_argument("--prompt", type=str, default="Hello, Instinct!")
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--kv_cache_dtype", choices=["fp32", "bf16", "fp16", "int8", "fp8_e4m3", "fp8_e5m2"], default="bf16")
    p.add_argument("--dtype", choices=["fp32", "bfloat16", "float16"], default="bfloat16")
    p.add_argument("--quant_mode", choices=["none", "bf16", "int8", "fp8_e4m3", "fp8_e5m2"], default="bf16")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--fsdp", type=int, default=-1)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--benchmark", action="store_true", help="Run warmup + timed decode benchmark")
    p.add_argument("--num_steps", type=int, default=None, help="RecurrsiveInstinct test-time recurrence depth")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mesh = create_mesh(fsdp=args.fsdp, tp=args.tp)
    overrides = {
        "compute_dtype": args.dtype,
        "kv_cache_dtype": args.kv_cache_dtype,
        "quant_mode": args.quant_mode,
    }

    if args.checkpoint:
        cfg = JAXInstinctConfig.from_json(args.config_path, **overrides) if args.config_path else None
        loaded = load_checkpoint(args.checkpoint, cfg=cfg)
        params = loaded["params"]
        cfg = loaded["config"].with_overrides(**overrides)
    else:
        cfg = (
            JAXInstinctConfig.from_json(args.config_path, **overrides)
            if args.config_path
            else JAXInstinctConfig.from_dict(overrides)
        )
        params = init_params(cfg, jax.random.PRNGKey(args.seed))

    if mesh.size > 1:
        params = shard_pytree(params, mesh, scanned_layers=("layers_scanned" in params))

    tokenizer = load_tokenizer(args.tokenizer_path)
    prompt_tokens = tokenizer.encode(args.prompt, add_special_tokens=False) or [cfg.bos_token_id]
    prompt_ids = jnp.asarray([prompt_tokens for _ in range(args.batch_size)], dtype=jnp.int32)
    rng_key = jax.random.PRNGKey(args.seed)

    print(
        f"[JAX Eval] backend={jax.default_backend()} devices={jax.device_count()} "
        f"params={count_params(params):,} arch={cfg.model_architecture} "
        f"kv_dtype={cfg.kv_cache_dtype} quant={cfg.quant_mode}",
        flush=True,
    )

    # First run (compiles XLA static-cache graph)
    t0 = time.perf_counter()
    out = generate(
        params,
        cfg,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        rng_key=rng_key,
        mesh=mesh,
        num_steps=args.num_steps,
    )
    out.block_until_ready()
    compile_and_run_s = time.perf_counter() - t0
    print(f"[JAX Eval] Compile + first generate: {compile_and_run_s:.2f}s", flush=True)

    if args.benchmark:
        t1 = time.perf_counter()
        out = generate(
            params,
            cfg,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            rng_key=jax.random.PRNGKey(args.seed + 1),
            mesh=mesh,
            num_steps=args.num_steps,
        )
        out.block_until_ready()
        dt = max(time.perf_counter() - t1, 1e-6)
        toks = args.batch_size * args.max_new_tokens
        print(f"[JAX Eval] Warm decode: {toks} tokens in {dt:.3f}s ({toks / dt:,.1f} tok/s)", flush=True)

    out_np = np.asarray(jax.device_get(out))
    decoded = tokenizer.decode(out_np[0].tolist(), skip_special_tokens=False)
    print("\n--- Output ---\n" + decoded, flush=True)


if __name__ == "__main__":
    main()

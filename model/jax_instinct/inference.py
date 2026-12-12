"""JIT-compiled Static KV-Cache inference and batched rollout engine in Pure JAX.

Features:
- Preallocated static KV cache (``[L, B, max_len, H_kv, D]`` for scanned models,
  per-layer static buffers + conv/recurrent states for Linear & Recurrsive models)
  updated via ``jax.lax.dynamic_update_slice`` -> ZERO XLA recompilation across decode tokens!
- KV cache quantization (``fp32``, ``bf16``, ``fp16``, ``int8``, ``fp8_e4m3``, ``fp8_e5m2``)
- Exact temperature, top-k, top-p (nucleus), greedy, and repetition-penalty sampling
- Compiled multi-step ``jax.lax.scan`` generation loop for ultra-fast Cloud TPU rollouts
"""
from __future__ import annotations

from functools import partial
from typing import Any, Optional

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from .config import JAXInstinctConfig
from .model import forward
from .quant import resolve_dtype
from .rope import build_rope_caches


def _kv_storage_dtype(kv_dtype: str) -> tuple[jnp.dtype, bool]:
    mode = str(kv_dtype).lower()
    if mode in ("fp32", "float32"):
        return jnp.float32, False
    if mode in ("bf16", "bfloat16"):
        return jnp.bfloat16, False
    if mode in ("fp16", "float16"):
        return jnp.float16, False
    if mode == "int8":
        return jnp.int8, True
    if mode == "fp8_e4m3":
        return jnp.float8_e4m3fn, True
    if mode == "fp8_e5m2":
        return jnp.float8_e5m2, True
    raise ValueError(f"Unsupported kv_cache_dtype: {kv_dtype!r}")


def _make_static_kv_entry(
    batch_size: int,
    max_len: int,
    cfg: JAXInstinctConfig,
    *,
    num_layers: Optional[int] = None,
) -> dict[str, Any]:
    dtype, has_scale = _kv_storage_dtype(cfg.kv_cache_dtype)
    shape = (batch_size, max_len, cfg.num_key_value_heads, cfg.head_dim)
    scale_shape = (batch_size, max_len, cfg.num_key_value_heads, 1)
    if num_layers is not None:
        shape = (num_layers,) + shape
        scale_shape = (num_layers,) + scale_shape
    return {
        "k": jnp.zeros(shape, dtype=dtype),
        "v": jnp.zeros(shape, dtype=dtype),
        "k_scale": jnp.ones(scale_shape, dtype=jnp.bfloat16) if has_scale else None,
        "v_scale": jnp.ones(scale_shape, dtype=jnp.bfloat16) if has_scale else None,
    }


def _make_linear_state_entry(batch_size: int, cfg: JAXInstinctConfig) -> dict[str, Any]:
    compute_dtype = resolve_dtype(cfg.compute_dtype)
    conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    return {
        "conv_state": jnp.zeros((batch_size, conv_dim, max(cfg.linear_conv_kernel_dim - 1, 1)), dtype=compute_dtype),
        "recurrent_state": jnp.zeros(
            (batch_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            dtype=jnp.float32,
        ),
    }


def init_static_cache(
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    batch_size: int,
    max_len: int,
    *,
    num_steps: Optional[int] = None,
) -> Any:
    """Allocate static KV (and conv/recurrent) caches matching ``params`` layout."""
    if "layers_scanned" in params:
        return _make_static_kv_entry(batch_size, max_len, cfg, num_layers=cfg.num_hidden_layers)
    if cfg.model_architecture == "linear":
        return tuple(
            _make_linear_state_entry(batch_size, cfg)
            if lt == "linear_attention"
            else _make_static_kv_entry(batch_size, max_len, cfg)
            for lt in cfg.layer_types
        )
    if cfg.model_architecture == "recurrsive_instinct":
        steps = cfg.loop_iters if num_steps is None else int(num_steps)
        depth = cfg.prelude_layers + steps * cfg.recurrent_layers + cfg.coda_layers
        return tuple(_make_static_kv_entry(batch_size, max_len, cfg) for _ in range(depth))
    if cfg.model_architecture == "looped_legacy":
        depth = cfg.prelude_layers + cfg.loop_iters + cfg.coda_layers
        return tuple(_make_static_kv_entry(batch_size, max_len, cfg) for _ in range(depth))
    return tuple(_make_static_kv_entry(batch_size, max_len, cfg) for _ in range(cfg.num_hidden_layers))


def sample_next_token(
    logits: jnp.ndarray,
    rng_key: jax.Array,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generated_tokens: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Sample next token IDs ``[B]`` from ``logits [B, V]`` inside ``jax.jit``."""
    scores = logits.astype(jnp.float32)

    if repetition_penalty != 1.0 and generated_tokens is not None:
        # Apply HF-style repetition penalty across seen tokens
        vocab = scores.shape[-1]
        seen = jax.nn.one_hot(generated_tokens, vocab, dtype=jnp.float32).sum(axis=1) > 0
        scores = jnp.where(
            seen,
            jnp.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty),
            scores,
        )

    if temperature <= 0.0:
        return jnp.argmax(scores, axis=-1).astype(jnp.int32)

    scores = scores / jnp.asarray(temperature, dtype=jnp.float32)

    if top_k > 0 and top_k < scores.shape[-1]:
        top_vals, _ = jax.lax.top_k(scores, top_k)
        kth = top_vals[:, -1:]
        scores = jnp.where(scores >= kth, scores, -1e9)

    if 0.0 < top_p < 1.0:
        sorted_idx = jnp.argsort(-scores, axis=-1)
        sorted_logits = jnp.take_along_axis(scores, sorted_idx, axis=-1)
        sorted_probs = jax.nn.softmax(sorted_logits, axis=-1)
        cum_probs = jnp.cumsum(sorted_probs, axis=-1)
        # Keep at least the top-1 token
        remove = (cum_probs - sorted_probs) > top_p
        sorted_logits = jnp.where(remove, -1e9, sorted_logits)
        inv_idx = jnp.argsort(sorted_idx, axis=-1)
        scores = jnp.take_along_axis(sorted_logits, inv_idx, axis=-1)

    return jax.random.categorical(rng_key, scores, axis=-1).astype(jnp.int32)


def generate(
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    prompt_ids: jnp.ndarray,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    rng_key: Optional[jax.Array] = None,
    mesh: Optional[Mesh] = None,
    lora_params: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
    num_steps: Optional[int] = None,
) -> jnp.ndarray:
    """JIT-compiled static-KV-cache prefill + ``lax.scan`` decode loop.

    Returns generated sequence ``[B, prompt_len + max_new_tokens]``.
    """
    b, prompt_len = prompt_ids.shape
    max_len = prompt_len + max_new_tokens
    eos_id = cfg.eos_token_id if eos_token_id is None else int(eos_token_id)
    pad_id = cfg.pad_token_id if pad_token_id is None else int(pad_token_id)
    key = jax.random.PRNGKey(0) if rng_key is None else rng_key
    rope_caches = build_rope_caches(
        cfg.head_dim,
        max(cfg.max_position_embeddings, max_len),
        cfg.rope_theta,
        cfg.rope_scaling,
    )

    use_static = cfg.model_architecture != "linear"
    init_cache = (
        None
        if not use_static
        else init_static_cache(params, cfg, b, max_len, num_steps=num_steps)
    )

    @jax.jit
    def _prefill_and_decode(p, lp, ids, k):
        # 1. Prefill prompt
        prefill_out = forward(
            p,
            cfg,
            ids,
            cache=init_cache,
            cache_index=jnp.asarray(0, dtype=jnp.int32),
            static_cache=use_static,
            use_cache=True,
            compute_logits=True,
            rope_caches=rope_caches,
            mesh=mesh,
            training=False,
            lora_params=lp,
            lora_scale=lora_scale,
            num_steps=num_steps,
        )
        k, k0 = jax.random.split(k)
        first_tok = sample_next_token(
            prefill_out.logits[:, -1, :],
            k0,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generated_tokens=ids if repetition_penalty != 1.0 else None,
        )
        finished = first_tok == eos_id

        if max_new_tokens == 1:
            return jnp.concatenate([ids, first_tok[:, None]], axis=1)

        # Static token buffer for optional repetition penalty
        tok_buf = jnp.full((b, max_len), pad_id, dtype=jnp.int32)
        tok_buf = jax.lax.dynamic_update_slice(tok_buf, ids.astype(jnp.int32), (0, 0))
        tok_buf = tok_buf.at[:, prompt_len].set(first_tok)

        # 2. Decode remaining tokens in a single XLA-compiled lax.scan!
        def _decode_body(carry, step_i):
            cur_tok, cur_cache, cur_fin, cur_buf, cur_key = carry
            pos = jnp.asarray(prompt_len, dtype=jnp.int32) + step_i
            out = forward(
                p,
                cfg,
                cur_tok[:, None],
                cache=cur_cache,
                cache_index=pos,
                static_cache=use_static,
                use_cache=True,
                compute_logits=True,
                rope_caches=rope_caches,
                mesh=mesh,
                training=False,
                lora_params=lp,
                lora_scale=lora_scale,
                num_steps=num_steps,
            )
            cur_key, sk = jax.random.split(cur_key)
            nxt = sample_next_token(
                out.logits[:, 0, :],
                sk,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generated_tokens=cur_buf if repetition_penalty != 1.0 else None,
            )
            nxt = jnp.where(cur_fin, pad_id, nxt)
            nxt_fin = cur_fin | (nxt == eos_id)
            nxt_buf = cur_buf.at[:, pos + 1].set(nxt)
            return (nxt, out.cache, nxt_fin, nxt_buf, cur_key), nxt

        init_carry = (first_tok, prefill_out.cache, finished, tok_buf, k)
        _, rest_toks = jax.lax.scan(_decode_body, init_carry, jnp.arange(max_new_tokens - 1, dtype=jnp.int32))
        gen = jnp.concatenate([first_tok[:, None], rest_toks.T], axis=1)
        return jnp.concatenate([ids.astype(jnp.int32), gen], axis=1)

    return _prefill_and_decode(params, lora_params, jnp.asarray(prompt_ids, dtype=jnp.int32), key)

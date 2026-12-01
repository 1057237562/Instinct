"""Pure JAX Instinct models: Dense, MoE, Linear (GatedDeltaNet), and RecurrsiveInstinct.

Features:
- ``jax.lax.scan`` over stacked layers (collapses 32-layer XLA compile time to seconds)
- ``jax.checkpoint`` (``remat``) policies: ``none``, ``dots_saveable``, ``nothing_saveable``, ``attn_only``
- 2D TPU SPMD sharding constraints integrated cleanly throughout forward passes
- Chunked cross-entropy + log-probs + entropy via ``jax.lax.scan`` (never allocates ``[B, T, V]`` FP32 logits)
- Full support for packed sequences (``sequence_ids``), RoPE/YaRN/LongRoPE, Early Exit,
  mHC & AttnRes residuals, LoRA adapters, and static/growing KV caches
"""
from __future__ import annotations

from functools import partial
import math
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from .config import JAXInstinctConfig
from .layers import (
    apply_dropout,
    apply_linear,
    attnres_mix,
    mhc_head,
    rms_norm,
    transformer_layer_attnres_forward,
    transformer_layer_forward,
)
from .quant import resolve_dtype, resolve_precision
from .rope import build_rope_caches, positions_from_sequence_ids, select_rope_cache
from .sharding import shard_constraint


class ForwardOutput(NamedTuple):
    hidden_states: jnp.ndarray
    logits: Optional[jnp.ndarray]
    aux_loss: jnp.ndarray
    cache: Any
    early_exit_hidden: tuple[jnp.ndarray, ...]
    depth: int


# ═══════════════════════════════════════════════════════════════
# Parameter Initialization (all 4 backbones)
# ═══════════════════════════════════════════════════════════════

def _normal(key: jax.Array, shape: tuple[int, ...], std: float, dtype: jnp.dtype) -> jnp.ndarray:
    return (jax.random.normal(key, shape, dtype=jnp.float32) * std).astype(dtype)


def _init_layer_params(
    cfg: JAXInstinctConfig,
    key: jax.Array,
    *,
    is_linear_layer: bool = False,
    sandwich_norm: bool = False,
) -> dict[str, Any]:
    dtype = resolve_dtype(cfg.param_dtype)
    std = float(cfg.initializer_range)
    h = cfg.hidden_size
    keys = iter(jax.random.split(key, 16))
    layer: dict[str, Any] = {
        "input_layernorm": jnp.ones((h,), dtype=dtype),
        "post_attention_layernorm": jnp.ones((h,), dtype=dtype),
    }
    if sandwich_norm:
        layer["post_attention_residual_layernorm"] = jnp.ones((h,), dtype=dtype)
        layer["post_mlp_residual_layernorm"] = jnp.ones((h,), dtype=dtype)

    if is_linear_layer:
        kh, vh = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        k_dim = kh * dk
        v_dim = vh * dv
        conv_dim = 2 * k_dim + v_dim
        a_u = jax.random.uniform(next(keys), (vh,), minval=1e-2, maxval=16.0, dtype=jnp.float32)
        layer["linear_attn"] = {
            "in_proj_qkv": _normal(next(keys), (conv_dim, h), std, dtype),
            "in_proj_z": _normal(next(keys), (v_dim, h), std, dtype),
            "in_proj_b": _normal(next(keys), (vh, h), std, dtype),
            "in_proj_a": _normal(next(keys), (vh, h), std, dtype),
            "out_proj": _normal(next(keys), (h, v_dim), std, dtype),
            "conv1d_weight": _normal(next(keys), (conv_dim, 1, cfg.linear_conv_kernel_dim), std, dtype),
            "norm": jnp.ones((dv,), dtype=dtype),
            "dt_bias": jnp.ones((vh,), dtype=dtype),
            "A_log": jnp.log(a_u).astype(dtype),
        }
    else:
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        attn: dict[str, Any] = {
            "q_proj": _normal(next(keys), (q_dim, h), std, dtype),
            "k_proj": _normal(next(keys), (kv_dim, h), std, dtype),
            "v_proj": _normal(next(keys), (kv_dim, h), std, dtype),
            "o_proj": _normal(next(keys), (h, q_dim), std, dtype),
        }
        if cfg.qk_bias:
            attn["q_bias"] = jnp.zeros((q_dim,), dtype=dtype)
            attn["k_bias"] = jnp.zeros((kv_dim,), dtype=dtype)
        if cfg.qk_norm:
            attn["q_norm"] = jnp.ones((cfg.head_dim,), dtype=dtype)
            attn["k_norm"] = jnp.ones((cfg.head_dim,), dtype=dtype)
        layer["self_attn"] = attn

    if cfg.use_moe:
        e = cfg.num_experts
        inter = cfg.moe_intermediate_size
        layer["mlp"] = {
            "gate": _normal(next(keys), (e, h), std, dtype),
            "gate_w": _normal(next(keys), (e, inter, h), std, dtype),
            "up_w": _normal(next(keys), (e, inter, h), std, dtype),
            "down_w": _normal(next(keys), (e, h, inter), std, dtype),
        }
    else:
        inter = cfg.intermediate_size
        layer["mlp"] = {
            "gate_proj": _normal(next(keys), (inter, h), std, dtype),
            "up_proj": _normal(next(keys), (inter, h), std, dtype),
            "down_proj": _normal(next(keys), (h, inter), std, dtype),
        }

    if cfg.residual_type == "mhc":
        hc = cfg.hc_mult
        mix = (2 + hc) * hc
        layer["attn_hc"] = {
            "fn": _normal(next(keys), (mix, hc * h), cfg.mhc_init_std, dtype),
            "base": jnp.zeros((mix,), dtype=dtype),
            "scale": jnp.ones((3,), dtype=dtype),
        }
        layer["ffn_hc"] = {
            "fn": _normal(next(keys), (mix, hc * h), cfg.mhc_init_std, dtype),
            "base": jnp.zeros((mix,), dtype=dtype),
            "scale": jnp.ones((3,), dtype=dtype),
        }
    elif cfg.residual_type == "attnres":
        layer["attn_residual"] = {"query": jnp.zeros((h,), dtype=dtype)}
        layer["mlp_residual"] = {"query": jnp.zeros((h,), dtype=dtype)}

    return layer


def stack_layers(layers: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack a list of homogeneous layer dicts along leading axis 0 for ``lax.scan``."""
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *layers)


def unstack_layers(scanned_layers: dict[str, Any], num_layers: int) -> list[dict[str, Any]]:
    """Unstack a ``layers_scanned`` PyTree into a Python list of per-layer dicts."""
    return [jax.tree_util.tree_map(lambda x: x[i], scanned_layers) for i in range(num_layers)]


def init_params(cfg: JAXInstinctConfig, key: jax.Array) -> dict[str, Any]:
    """Initialize a Pure JAX parameter PyTree for any Instinct backbone."""
    dtype = resolve_dtype(cfg.param_dtype)
    std = float(cfg.initializer_range)
    h = cfg.hidden_size
    keys = iter(jax.random.split(key, 64))

    params: dict[str, Any] = {
        "embed_tokens": _normal(next(keys), (cfg.vocab_size, h), std, dtype),
        "norm": jnp.ones((h,), dtype=dtype),
    }
    if not cfg.tie_word_embeddings:
        params["lm_head"] = _normal(next(keys), (cfg.vocab_size, h), std, dtype)

    if cfg.residual_type == "mhc":
        params["hc_head"] = {
            "fn": _normal(next(keys), (cfg.hc_mult, cfg.hc_mult * h), cfg.mhc_init_std, dtype),
            "base": jnp.zeros((cfg.hc_mult,), dtype=dtype),
            "scale": jnp.ones((1,), dtype=dtype),
        }
    elif cfg.residual_type == "attnres":
        params["output_residual"] = {"query": jnp.zeros((h,), dtype=dtype)}

    arch = cfg.model_architecture
    if arch == "standard":
        layer_keys = jax.random.split(next(keys), cfg.num_hidden_layers)
        layers = [_init_layer_params(cfg, lk, is_linear_layer=False, sandwich_norm=False) for lk in layer_keys]
        if cfg.can_scan_layers:
            params["layers_scanned"] = stack_layers(layers)
        else:
            params["layers"] = tuple(layers)
    elif arch == "linear":
        layer_keys = jax.random.split(next(keys), cfg.num_hidden_layers)
        layers = [
            _init_layer_params(cfg, lk, is_linear_layer=(lt == "linear_attention"), sandwich_norm=False)
            for lk, lt in zip(layer_keys, cfg.layer_types)
        ]
        params["layers"] = tuple(layers)
    elif arch == "recurrsive_instinct":
        pre_keys = jax.random.split(next(keys), max(cfg.prelude_layers, 1))
        rec_keys = jax.random.split(next(keys), cfg.recurrent_layers)
        coda_keys = jax.random.split(next(keys), max(cfg.coda_layers, 1))
        params["prelude"] = tuple(
            _init_layer_params(cfg, pre_keys[i], sandwich_norm=True) for i in range(cfg.prelude_layers)
        )
        params["recurrent_block"] = tuple(
            _init_layer_params(cfg, rec_keys[i], sandwich_norm=True) for i in range(cfg.recurrent_layers)
        )
        params["coda"] = tuple(
            _init_layer_params(cfg, coda_keys[i], sandwich_norm=True) for i in range(cfg.coda_layers)
        )
        params["recurrent_norm"] = jnp.ones((h,), dtype=dtype)
        if cfg.use_input_injection:
            params["input_adapter"] = _normal(next(keys), (h, 2 * h), std, dtype)
    elif arch == "looped_legacy":
        pre_keys = jax.random.split(next(keys), max(cfg.prelude_layers, 1))
        coda_keys = jax.random.split(next(keys), max(cfg.coda_layers, 1))
        params["prelude"] = tuple(
            _init_layer_params(cfg, pre_keys[i], sandwich_norm=True) for i in range(cfg.prelude_layers)
        )
        if cfg.loop_iters > 0:
            params["loop_block"] = _init_layer_params(cfg, next(keys), sandwich_norm=True)
            params["loop_pos_embed"] = jnp.zeros((cfg.loop_iters, h), dtype=dtype)
        params["coda"] = tuple(
            _init_layer_params(cfg, coda_keys[i], sandwich_norm=True) for i in range(cfg.coda_layers)
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    return params


def count_params(params: dict[str, Any]) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params) if hasattr(x, "size")))


def lm_head_weight(params: dict[str, Any], cfg: JAXInstinctConfig) -> jnp.ndarray:
    return params["embed_tokens"] if cfg.tie_word_embeddings else params["lm_head"]


# ═══════════════════════════════════════════════════════════════
# Remat Policy Helper
# ═══════════════════════════════════════════════════════════════

def _remat_wrapper(fn, policy: str):
    if policy == "none" or policy == "attn_only":
        return fn
    if policy == "nothing_saveable":
        return jax.checkpoint(fn, policy=jax.checkpoint_policies.nothing_saveable)
    if policy == "dots_saveable":
        return jax.checkpoint(fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
    return jax.checkpoint(fn)


def _readout_hidden(
    hidden_states: jnp.ndarray,
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    completed_layers: int,
) -> jnp.ndarray:
    if cfg.residual_type == "mhc":
        return mhc_head(hidden_states, params["hc_head"], cfg)
    if cfg.residual_type == "attnres":
        bank = hidden_states
        if cfg.attnres_variant == "block":
            partial_count = (2 * completed_layers) % cfg.attnres_block_size
            bank = bank[:-1] if partial_count == 0 else bank
        return attnres_mix(bank, params["output_residual"], cfg)
    return hidden_states


def _init_residual_state(x: jnp.ndarray, cfg: JAXInstinctConfig) -> jnp.ndarray:
    if cfg.residual_type == "mhc":
        return jnp.broadcast_to(x[:, :, None, :], (*x.shape[:2], cfg.hc_mult, x.shape[-1]))
    if cfg.residual_type == "attnres":
        if cfg.attnres_variant == "full":
            return x[None, ...]
        return jnp.stack([x, jnp.zeros_like(x)], axis=0)
    return x


def _prepare_rope(
    cfg: JAXInstinctConfig,
    seq_length: int,
    *,
    rope_caches: Optional[tuple] = None,
    start_pos: int | jnp.ndarray = 0,
    position_ids: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    if rope_caches is None:
        rope_caches = build_rope_caches(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            cfg.rope_scaling,
        )
    long_cos, long_sin, short_cos, short_sin = rope_caches
    if position_ids is None and sequence_ids is not None:
        position_ids = positions_from_sequence_ids(sequence_ids)
    return select_rope_cache(
        long_cos,
        long_sin,
        short_cos,
        short_sin,
        cfg.rope_scaling,
        start_pos=start_pos,
        seq_length=seq_length,
        position_ids=position_ids,
    )


def sample_recurrent_steps(cfg: JAXInstinctConfig, key: jax.Array) -> tuple[int, int]:
    """Sample ``(no_grad_steps, grad_steps)`` for RecurrsiveInstinct outside JIT."""
    if cfg.recurrence_sampling == "fixed":
        total = cfg.loop_iters
    else:
        sigma = cfg.recurrence_log_normal_sigma
        mu = math.log(max(float(cfg.loop_iters), 1.0)) - 0.5 * sigma * sigma
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, shape=(), dtype=jnp.float32)
        rate = jnp.exp(mu + sigma * z)
        sampled = int(jax.random.poisson(k2, rate)) + 1
        total = max(1, min(sampled, cfg.max_recurrence))
    grad_steps = min(cfg.mean_backprop_depth, total)
    return total - grad_steps, grad_steps


# ═══════════════════════════════════════════════════════════════
# Unified Forward Pass (All 4 Backbones)
# ═══════════════════════════════════════════════════════════════

def forward(
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    input_ids: jnp.ndarray,
    *,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    position_ids: Optional[jnp.ndarray] = None,
    cache: Optional[Any] = None,
    cache_index: Optional[jnp.ndarray] = None,
    static_cache: bool = False,
    use_cache: bool = False,
    compute_logits: bool = True,
    return_early_exit: bool = False,
    rope_caches: Optional[tuple] = None,
    mesh: Optional[Mesh] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    lora_params: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
    num_steps: Optional[int | tuple[int, int]] = None,
    input_states: Optional[jnp.ndarray] = None,
) -> ForwardOutput:
    """Forward pass for Dense, MoE, Linear (GatedDeltaNet), and RecurrsiveInstinct."""
    compute_dtype = resolve_dtype(cfg.compute_dtype)
    b, seq_length = input_ids.shape
    emb_key, body_key, state_key = (
        jax.random.split(rng_key, 3) if rng_key is not None else (None, None, None)
    )

    # Determine start_pos for RoPE when cache is provided
    if cache_index is not None:
        start_pos: int | jnp.ndarray = cache_index
    elif cache is not None:
        if isinstance(cache, dict) and "k" in cache:
            start_pos = 0 if static_cache else cache["k"].shape[2]
        elif isinstance(cache, (list, tuple)):
            start_pos = 0
            for c in cache:
                if c is not None and "k" in c:
                    start_pos = 0 if static_cache else c["k"].shape[1]
                    break
        else:
            start_pos = 0
    else:
        start_pos = 0

    cos, sin = _prepare_rope(
        cfg,
        seq_length,
        rope_caches=rope_caches,
        start_pos=start_pos,
        position_ids=position_ids,
        sequence_ids=sequence_ids,
    )

    # Embedding lookup
    x = params["embed_tokens"][input_ids].astype(compute_dtype)
    x = apply_dropout(x, cfg.dropout, emb_key, training)
    if cfg.model_architecture == "recurrsive_instinct" and cfg.embedding_scale != 1.0:
        x = x * jnp.asarray(cfg.embedding_scale, dtype=compute_dtype)
    x = shard_constraint(x, P("fsdp", None, None), mesh)
    hidden = _init_residual_state(x, cfg)

    aux_loss = jnp.asarray(0.0, dtype=jnp.float32)
    early_exits: list[jnp.ndarray] = []
    out_cache: Any = None
    depth = cfg.num_hidden_layers

    # ── 1. Scanned Standard / MoE Fast Path (Cloud TPU primary path) ──
    if "layers_scanned" in params:
        scanned = params["layers_scanned"]
        num_layers = cfg.num_hidden_layers
        layer_keys = jax.random.split(body_key, num_layers) if body_key is not None else None
        lora_scanned = None if lora_params is None else lora_params.get("layers_scanned")

        def _scan_body(carry, xs):
            h_cur = carry
            l_params, l_cache, l_key, l_lora = xs
            h_next, present, l_aux = transformer_layer_forward(
                h_cur,
                l_params,
                cfg,
                cos,
                sin,
                is_linear_layer=False,
                sandwich_norm=False,
                attention_mask=attention_mask,
                sequence_ids=sequence_ids,
                layer_cache=l_cache,
                cache_index=cache_index,
                static_cache=static_cache,
                use_cache=use_cache,
                mesh=mesh,
                rng_key=l_key,
                training=training,
                lora_layer=l_lora,
                lora_scale=lora_scale,
            )
            return h_next, (present, l_aux)

        body_fn = _remat_wrapper(_scan_body, cfg.remat_policy) if training else _scan_body
        scan_xs = (scanned, cache, layer_keys, lora_scanned)
        hidden, (presents, aux_losses) = jax.lax.scan(body_fn, hidden, scan_xs, length=num_layers)
        aux_loss = jnp.sum(aux_losses)
        out_cache = presents if use_cache else None

    # ── 2. Unrolled Standard / MoE / Linear (GatedDeltaNet) ──
    elif cfg.model_architecture in ("standard", "linear"):
        layers = params["layers"]
        num_layers = len(layers)
        layer_keys = jax.random.split(body_key, num_layers) if body_key is not None else [None] * num_layers
        in_caches = cache if (cache is not None) else [None] * num_layers
        lora_layers = (lora_params.get("layers") if lora_params is not None else None) or [None] * num_layers
        presents_list = []

        for idx, (lp, l_type, l_cache, l_key, l_lora) in enumerate(
            zip(layers, cfg.layer_types, in_caches, layer_keys, lora_layers)
        ):
            is_lin = l_type == "linear_attention"

            def _step(h_cur, _lp=lp, _is_lin=is_lin, _lc=l_cache, _lk=l_key, _ll=l_lora, _i=idx):
                if cfg.residual_type == "attnres":
                    return transformer_layer_attnres_forward(
                        h_cur, _lp, cfg, cos, sin, depth_index=_i, is_linear_layer=_is_lin,
                        attention_mask=attention_mask, sequence_ids=sequence_ids,
                        layer_cache=_lc, cache_index=cache_index, static_cache=static_cache, use_cache=use_cache,
                        mesh=mesh, rng_key=_lk, training=training,
                        lora_layer=_ll, lora_scale=lora_scale,
                    )
                return transformer_layer_forward(
                    h_cur, _lp, cfg, cos, sin, is_linear_layer=_is_lin, sandwich_norm=False,
                    attention_mask=attention_mask, sequence_ids=sequence_ids,
                    layer_cache=_lc, cache_index=cache_index, static_cache=static_cache, use_cache=use_cache,
                    mesh=mesh, rng_key=_lk, training=training,
                    lora_layer=_ll, lora_scale=lora_scale,
                )

            step_fn = _remat_wrapper(_step, cfg.remat_policy) if training else _step
            hidden, present, l_aux = step_fn(hidden)
            presents_list.append(present)
            aux_loss = aux_loss + l_aux
            if return_early_exit and (idx + 1) in cfg.early_exit_layers:
                ro = _readout_hidden(hidden, params, cfg, idx + 1)
                early_exits.append(rms_norm(ro, params["norm"], cfg.rms_norm_eps))

        out_cache = tuple(presents_list) if use_cache else None

    # ── 3. RecurrsiveInstinct (Prelude -> Shared Core x r -> Coda) ──
    elif cfg.model_architecture == "recurrsive_instinct":
        if num_steps is None:
            total_steps = cfg.loop_iters
            grad_steps = min(cfg.mean_backprop_depth, total_steps) if training else total_steps
            no_grad_steps = total_steps - grad_steps
        elif isinstance(num_steps, (tuple, list)):
            no_grad_steps, grad_steps = int(num_steps[0]), int(num_steps[1])
            total_steps = no_grad_steps + grad_steps
        else:
            total_steps = int(num_steps)
            grad_steps = min(cfg.mean_backprop_depth, total_steps) if training else total_steps
            no_grad_steps = total_steps - grad_steps

        depth = cfg.prelude_layers + total_steps * cfg.recurrent_layers + cfg.coda_layers
        in_caches = cache if cache is not None else [None] * depth
        presents_list = []
        kv_idx = 0

        lora_pre = (lora_params.get("prelude") if lora_params else None) or [None] * cfg.prelude_layers
        lora_rec = (lora_params.get("recurrent_block") if lora_params else None) or [None] * cfg.recurrent_layers
        lora_coda = (lora_params.get("coda") if lora_params else None) or [None] * cfg.coda_layers
        lora_adapter = lora_params.get("input_adapter") if lora_params else None

        def _run_rec_layer(h_cur, lp, d_idx, lc, ll):
            if cfg.residual_type == "attnres":
                return transformer_layer_attnres_forward(
                    h_cur, lp, cfg, cos, sin, depth_index=d_idx,
                    attention_mask=attention_mask, sequence_ids=sequence_ids,
                    layer_cache=lc, cache_index=cache_index, static_cache=static_cache, use_cache=use_cache,
                    mesh=mesh, training=training, lora_layer=ll, lora_scale=lora_scale,
                )
            return transformer_layer_forward(
                h_cur, lp, cfg, cos, sin, sandwich_norm=True,
                attention_mask=attention_mask, sequence_ids=sequence_ids,
                layer_cache=lc, cache_index=cache_index, static_cache=static_cache, use_cache=use_cache,
                mesh=mesh, training=training, lora_layer=ll, lora_scale=lora_scale,
            )

        # Prelude
        for i, lp in enumerate(params["prelude"]):
            hidden, present, l_aux = _run_rec_layer(hidden, lp, kv_idx, in_caches[kv_idx], lora_pre[i])
            presents_list.append(present)
            aux_loss = aux_loss + l_aux
            kv_idx += 1

        embedded_input = hidden
        if input_states is not None:
            state = input_states.astype(hidden.dtype)
        elif not cfg.use_input_injection:
            state = embedded_input
        elif cfg.state_init_std == 0.0:
            state = jnp.zeros_like(embedded_input)
        else:
            skey = jax.random.PRNGKey(0) if state_key is None else state_key
            state = (
                jax.random.truncated_normal(skey, -3.0, 3.0, shape=embedded_input.shape, dtype=jnp.float32)
                * cfg.state_init_std
            ).astype(embedded_input.dtype)

        def _inject(st, emb, d_idx):
            if not cfg.use_input_injection:
                return st
            if cfg.residual_type != "attnres":
                cat = jnp.concatenate([st, emb], axis=-1)
                return apply_linear(cat, params["input_adapter"], cfg, lora=lora_adapter, lora_scale=lora_scale)
            ro = _readout_hidden(st, params, cfg, d_idx)
            emb_ro = _readout_hidden(emb, params, cfg, cfg.prelude_layers)
            adapted = apply_linear(
                jnp.concatenate([ro, emb_ro], axis=-1),
                params["input_adapter"],
                cfg,
                lora=lora_adapter,
                lora_scale=lora_scale,
            )
            return st + (adapted - ro)[None, ...]

        def _core_iter(st, emb, d_start, c_slice):
            st = _inject(st, emb, d_start)
            iter_presents = []
            iter_aux = jnp.asarray(0.0, dtype=jnp.float32)
            for off, lp in enumerate(params["recurrent_block"]):
                st, pr, la = _run_rec_layer(st, lp, d_start + off, c_slice[off], lora_rec[off])
                iter_presents.append(pr)
                iter_aux = iter_aux + la
            return st, iter_presents, iter_aux

        # No-grad warmup recurrences via stop_gradient (exact Geiping et al. truncated BPTT)
        for _ in range(no_grad_steps):
            c_slice = in_caches[kv_idx : kv_idx + cfg.recurrent_layers]
            state, ip, _ = _core_iter(state, embedded_input, kv_idx, c_slice)
            state = jax.lax.stop_gradient(state)
            presents_list.extend(ip)
            kv_idx += cfg.recurrent_layers

        # Grad-enabled recurrences (remat per recurrence step when training)
        for _ in range(grad_steps):
            c_slice = in_caches[kv_idx : kv_idx + cfg.recurrent_layers]
            if training and not use_cache and cfg.remat_policy != "none":
                def _ckpt_iter(st, emb, _d=kv_idx, _cs=c_slice):
                    out_st, _, ia = _core_iter(st, emb, _d, _cs)
                    return out_st, ia

                state, ia = _remat_wrapper(_ckpt_iter, cfg.remat_policy)(state, embedded_input)
                ip = [None] * cfg.recurrent_layers
            else:
                state, ip, ia = _core_iter(state, embedded_input, kv_idx, c_slice)
            aux_loss = aux_loss + ia
            presents_list.extend(ip)
            kv_idx += cfg.recurrent_layers

        hidden = rms_norm(state, params["recurrent_norm"], cfg.rms_norm_eps)

        # Coda
        for i, lp in enumerate(params["coda"]):
            hidden, present, l_aux = _run_rec_layer(hidden, lp, kv_idx, in_caches[kv_idx], lora_coda[i])
            presents_list.append(present)
            aux_loss = aux_loss + l_aux
            kv_idx += 1

        out_cache = tuple(presents_list) if use_cache else None

    # ── 4. Legacy Looped Transformer (looped_legacy) ──
    elif cfg.model_architecture == "looped_legacy":
        depth = cfg.prelude_layers + cfg.loop_iters + cfg.coda_layers
        in_caches = cache if cache is not None else [None] * depth
        presents_list = []
        kv_idx = 0

        for lp in params["prelude"]:
            hidden, present, l_aux = transformer_layer_forward(
                hidden, lp, cfg, cos, sin, sandwich_norm=True,
                attention_mask=attention_mask, sequence_ids=sequence_ids,
                layer_cache=in_caches[kv_idx], cache_index=cache_index, use_cache=use_cache,
                mesh=mesh, training=training,
            )
            presents_list.append(present)
            aux_loss = aux_loss + l_aux
            kv_idx += 1

        frozen_input = hidden if cfg.use_input_injection else None
        if cfg.loop_iters > 0:
            loop_lp = params["loop_block"]
            for t_iter in range(cfg.loop_iters):
                loop_sig = params["loop_pos_embed"][t_iter].astype(hidden.dtype)
                updated = hidden + loop_sig
                if frozen_input is not None:
                    updated = updated + frozen_input
                hidden, present, l_aux = transformer_layer_forward(
                    updated, loop_lp, cfg, cos, sin, sandwich_norm=True,
                    attention_mask=attention_mask, sequence_ids=sequence_ids,
                    layer_cache=in_caches[kv_idx], cache_index=cache_index, use_cache=use_cache,
                    mesh=mesh, training=training,
                )
                presents_list.append(present)
                aux_loss = aux_loss + l_aux
                kv_idx += 1

        for lp in params["coda"]:
            hidden, present, l_aux = transformer_layer_forward(
                hidden, lp, cfg, cos, sin, sandwich_norm=True,
                attention_mask=attention_mask, sequence_ids=sequence_ids,
                layer_cache=in_caches[kv_idx], cache_index=cache_index, use_cache=use_cache,
                mesh=mesh, training=training,
            )
            presents_list.append(present)
            aux_loss = aux_loss + l_aux
            kv_idx += 1

        out_cache = tuple(presents_list) if use_cache else None

    else:
        raise ValueError(f"Unsupported architecture: {cfg.model_architecture}")

    # Final readout & RMSNorm
    readout = _readout_hidden(hidden, params, cfg, depth)
    final_hidden = rms_norm(readout, params["norm"], cfg.rms_norm_eps)

    logits = None
    if compute_logits:
        head_w = lm_head_weight(params, cfg)
        logits = jnp.einsum(
            "bth,vh->btv",
            final_hidden.astype(compute_dtype),
            head_w.astype(compute_dtype),
            precision=resolve_precision(cfg.matmul_precision),
        ).astype(jnp.float32)

    return ForwardOutput(
        hidden_states=final_hidden,
        logits=logits,
        aux_loss=aux_loss,
        cache=out_cache,
        early_exit_hidden=tuple(early_exits),
        depth=depth,
    )


def forward_logits(params: dict[str, Any], cfg: JAXInstinctConfig, input_ids: jnp.ndarray, **kwargs) -> jnp.ndarray:
    return forward(params, cfg, input_ids, compute_logits=True, **kwargs).logits


# ═══════════════════════════════════════════════════════════════
# Chunked Cross-Entropy / Log-Probs / Entropy (Zero [B,T,V] HBM Spike)
# ═══════════════════════════════════════════════════════════════

def chunked_cross_entropy(
    hidden_states: jnp.ndarray,
    head_weight: jnp.ndarray,
    targets: jnp.ndarray,
    *,
    loss_mask: Optional[jnp.ndarray] = None,
    chunk_size: int = 1024,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    return_per_token: bool = False,
) -> tuple[jnp.ndarray, Optional[jnp.ndarray], Optional[jnp.ndarray]]:
    """Compute exact CE loss over ``[B, T, H]`` without materializing ``[B, T, V]`` logits.

    Targets equal to ``-100`` are ignored automatically; ``loss_mask`` (if provided)
    multiplies the valid token mask.
    Returns ``(mean_loss, per_token_logps | None, per_token_entropy | None)``.
    """
    b, t, h = hidden_states.shape
    n = b * t
    h_flat = hidden_states.reshape(n, h).astype(compute_dtype)
    t_flat = targets.reshape(n).astype(jnp.int32)
    valid = (t_flat >= 0).astype(jnp.float32)
    if loss_mask is not None:
        valid = valid * loss_mask.reshape(n).astype(jnp.float32)
    safe_t = jnp.where(t_flat >= 0, t_flat, 0)

    w_c = head_weight.astype(compute_dtype)
    c = n if (chunk_size <= 0 or chunk_size >= n) else chunk_size
    if c == n:
        logits = jax.lax.dot_general(
            h_flat,
            w_c,
            dimension_numbers=(((1,), (1,)), ((), ())),
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(jnp.float32)
        lse = jax.scipy.special.logsumexp(logits, axis=-1)
        tgt_logit = jnp.take_along_axis(logits, safe_t[:, None], axis=-1)[:, 0]
        logp = tgt_logit - lse
        nll = -logp * valid
        mean_loss = jnp.sum(nll) / jnp.maximum(jnp.sum(valid), 1.0)
        if return_per_token:
            probs = jnp.exp(logits - lse[:, None])
            ent = -jnp.sum(probs * (logits - lse[:, None]), axis=-1)
            return mean_loss, logp.reshape(b, t), ent.reshape(b, t)
        return mean_loss, None, None

    pad = (c - (n % c)) % c
    if pad > 0:
        h_flat = jnp.pad(h_flat, ((0, pad), (0, 0)))
        safe_t = jnp.pad(safe_t, ((0, pad),))
        valid = jnp.pad(valid, ((0, pad),))

    num_chunks = (n + pad) // c
    h_chunks = h_flat.reshape(num_chunks, c, h)
    t_chunks = safe_t.reshape(num_chunks, c)
    v_chunks = valid.reshape(num_chunks, c)

    @jax.checkpoint
    def _chunk_fn(carry, xs):
        sum_loss, sum_weight = carry
        hc, tc, vc = xs
        logits = jax.lax.dot_general(
            hc,
            w_c,
            dimension_numbers=(((1,), (1,)), ((), ())),
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(jnp.float32)
        lse = jax.scipy.special.logsumexp(logits, axis=-1)
        tgt_logit = jnp.take_along_axis(logits, tc[:, None], axis=-1)[:, 0]
        logp = tgt_logit - lse
        nll = -logp * vc
        if return_per_token:
            probs = jnp.exp(logits - lse[:, None])
            ent = -jnp.sum(probs * (logits - lse[:, None]), axis=-1)
            tok_out = (logp, ent)
        else:
            tok_out = None
        return (sum_loss + jnp.sum(nll), sum_weight + jnp.sum(vc)), tok_out

    (total_loss, total_weight), tok_outs = jax.lax.scan(
        _chunk_fn,
        (jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)),
        (h_chunks, t_chunks, v_chunks),
    )
    mean_loss = total_loss / jnp.maximum(total_weight, 1.0)
    if return_per_token:
        logps = tok_outs[0].reshape(n + pad)[:n].reshape(b, t)
        ents = tok_outs[1].reshape(n + pad)[:n].reshape(b, t)
        return mean_loss, logps, ents
    return mean_loss, None, None

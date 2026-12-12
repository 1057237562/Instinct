"""Pure JAX building blocks for all Instinct backbones.

Covers:
- RMSNorm, UnweightedRMSNorm, RMSNormGated
- Linear projections with TPU MXU quantization (BF16/INT8/FP8) + optional LoRA
- GQA Attention (Splash / XLA / Math) with QK-Norm, optional QK-Bias, KV cache
- GatedDeltaNet Linear Attention (causal depthwise conv1d + chunkwise/recurrent delta rule)
- SwiGLU FeedForward and Top-K Routed MoE (static-shape TPU-friendly dispatch + ragged_dot)
- Residual topologies: Standard, mHC (Sinkhorn manifold projection), AttnRes (full & block)
- Standard 2-norm and RecurrsiveInstinct 4-norm sandwich Transformer blocks
"""
from __future__ import annotations

from functools import partial
from typing import Any, Optional

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from .attention import (
    chunk_gated_delta_rule,
    l2norm,
    recurrent_gated_delta_rule,
    scaled_dot_product_attention,
)
from .config import JAXInstinctConfig
from .quant import (
    dequantize_kv_tensor,
    quantize_kv_tensor,
    quantized_linear,
    resolve_dtype,
    resolve_precision,
)
from .rope import apply_rotary_pos_emb
from .sharding import shard_constraint


def get_activation(name: str):
    key = str(name).lower()
    if key in ("silu", "swish"):
        return jax.nn.silu
    if key == "gelu":
        return jax.nn.gelu
    if key == "relu":
        return jax.nn.relu
    if key == "relu2":
        return lambda x: jnp.square(jax.nn.relu(x))
    raise ValueError(f"Unsupported hidden_act: {name!r}")


def rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """FP32-variance RMSNorm matching ``model/model_instinct.py``."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * weight.astype(jnp.float32)).astype(x.dtype)


def unweighted_rms_norm(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype)


def rms_norm_gated(
    x: jnp.ndarray,
    gate: jnp.ndarray,
    weight: jnp.ndarray,
    eps: float = 1e-6,
) -> jnp.ndarray:
    """Gated RMSNorm matching ``RMSNormGated`` in ``model/model_instinct_linear.py``."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    normed = (weight.astype(x.dtype) * (x_f32 * inv_rms).astype(x.dtype))
    return normed * jax.nn.silu(gate.astype(jnp.float32)).astype(x.dtype)


def apply_dropout(
    x: jnp.ndarray,
    rate: float,
    rng_key: Optional[jax.Array],
    training: bool,
) -> jnp.ndarray:
    if (not training) or rate <= 0.0 or rng_key is None:
        return x
    keep_prob = 1.0 - rate
    keep = jax.random.bernoulli(rng_key, keep_prob, x.shape)
    return jnp.where(keep, x / keep_prob, 0.0).astype(x.dtype)


def apply_linear(
    x: jnp.ndarray,
    weight: jnp.ndarray,
    cfg: JAXInstinctConfig,
    *,
    bias: Optional[jnp.ndarray] = None,
    lora: Optional[dict[str, jnp.ndarray]] = None,
    lora_scale: float = 1.0,
) -> jnp.ndarray:
    compute_dtype = resolve_dtype(cfg.compute_dtype)
    precision = resolve_precision(cfg.matmul_precision)
    y = quantized_linear(
        x,
        weight,
        bias=bias,
        quant_mode=cfg.quant_mode,
        compute_dtype=compute_dtype,
        precision=precision,
    )
    if lora is not None:
        # lora_A: [r, in], lora_B: [out, r]
        la = lora["lora_A"].astype(compute_dtype)
        lb = lora["lora_B"].astype(compute_dtype)
        xc = x.astype(compute_dtype)
        delta = jnp.einsum("...i,ri->...r", xc, la)
        delta = jnp.einsum("...r,or->...o", delta, lb)
        y = y + delta * jnp.asarray(lora_scale, dtype=y.dtype)
    return y


# ═══════════════════════════════════════════════════════════════
# Residual Topologies (mHC / AttnRes)
# ═══════════════════════════════════════════════════════════════

def mhc_pre(
    hidden_streams: jnp.ndarray,
    hc_params: dict[str, jnp.ndarray],
    cfg: JAXInstinctConfig,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """ManifoldHyperConnection pre-mixer with Sinkhorn manifold projection."""
    hc = cfg.hc_mult
    b, t = hidden_streams.shape[:2]
    flat = unweighted_rms_norm(hidden_streams.reshape(b, t, -1), cfg.rms_norm_eps).astype(jnp.float32)
    logits = jnp.einsum("btd,md->btm", flat, hc_params["fn"].astype(jnp.float32))
    pre_w = logits[..., :hc]
    post_w = logits[..., hc : 2 * hc]
    comb_w = logits[..., 2 * hc :]
    base = hc_params["base"].astype(jnp.float32)
    pre_b, post_b, comb_b = base[:hc], base[hc : 2 * hc], base[2 * hc :]
    scale = hc_params["scale"].astype(jnp.float32)
    pre = jax.nn.sigmoid(pre_w * scale[0] + pre_b) + cfg.hc_eps
    post = 2.0 * jax.nn.sigmoid(post_w * scale[1] + post_b)
    comb_logits = comb_w.reshape(b, t, hc, hc) * scale[2] + comb_b.reshape(hc, hc)
    comb = jax.nn.softmax(comb_logits, axis=-1) + cfg.hc_eps
    comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + cfg.hc_eps)

    if cfg.hc_sinkhorn_iters > 1:
        def _sinkhorn_step(c, _):
            c = c / (jnp.sum(c, axis=-1, keepdims=True) + cfg.hc_eps)
            c = c / (jnp.sum(c, axis=-2, keepdims=True) + cfg.hc_eps)
            return c, None

        comb, _ = jax.lax.scan(_sinkhorn_step, comb, None, length=cfg.hc_sinkhorn_iters - 1)

    collapsed = jnp.sum(pre[..., None] * hidden_streams.astype(jnp.float32), axis=2).astype(hidden_streams.dtype)
    return post, comb, collapsed


def mhc_merge(
    hidden_streams: jnp.ndarray,
    sublayer_output: jnp.ndarray,
    post: jnp.ndarray,
    comb: jnp.ndarray,
) -> jnp.ndarray:
    dtype = hidden_streams.dtype
    mixed = jnp.einsum("btij,btid->btjd", comb.astype(dtype), hidden_streams)
    return mixed + post.astype(dtype)[..., None] * sublayer_output[:, :, None, :]


def mhc_head(
    hidden_streams: jnp.ndarray,
    head_params: dict[str, jnp.ndarray],
    cfg: JAXInstinctConfig,
) -> jnp.ndarray:
    b, t = hidden_streams.shape[:2]
    flat = unweighted_rms_norm(hidden_streams.reshape(b, t, -1), cfg.rms_norm_eps).astype(jnp.float32)
    logits = jnp.einsum("btd,md->btm", flat, head_params["fn"].astype(jnp.float32))
    pre = jax.nn.sigmoid(logits * head_params["scale"].astype(jnp.float32) + head_params["base"].astype(jnp.float32)) + cfg.hc_eps
    return jnp.sum(pre[..., None] * hidden_streams.astype(jnp.float32), axis=2).astype(hidden_streams.dtype)


def attnres_mix(
    sources: jnp.ndarray,
    res_params: dict[str, jnp.ndarray],
    cfg: JAXInstinctConfig,
) -> jnp.ndarray:
    """Depth-wise softmax attention over ``[depth, B, T, H]`` sources."""
    keys = unweighted_rms_norm(sources, cfg.rms_norm_eps).astype(jnp.float32)
    logits = jnp.einsum("d,nbtd->nbt", res_params["query"].astype(jnp.float32), keys)
    weights = jax.nn.softmax(logits, axis=0).astype(sources.dtype)
    return jnp.einsum("nbt,nbtd->btd", weights, sources)


# ═══════════════════════════════════════════════════════════════
# GQA Attention & GatedDeltaNet Linear Attention
# ═══════════════════════════════════════════════════════════════

def attention_forward(
    x: jnp.ndarray,
    attn_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
    *,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    kv_cache: Optional[dict[str, Any]] = None,
    cache_index: Optional[jnp.ndarray] = None,
    static_cache: bool = False,
    use_cache: bool = False,
    mesh: Optional[Mesh] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    lora_attn: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
) -> tuple[jnp.ndarray, Optional[dict[str, Any]]]:
    b, t, _ = x.shape
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    d = cfg.head_dim

    la = lora_attn or {}
    can_fuse_qkv = (
        cfg.quant_mode in ("bf16", "none")
        and (mesh is None or mesh.shape.get("tp", 1) == 1)
        and attn_params.get("q_bias") is None
        and attn_params.get("k_bias") is None
        and not any(k in la for k in ("q_proj", "k_proj", "v_proj"))
    )
    if can_fuse_qkv:
        w_qkv = jnp.concatenate(
            [attn_params["q_proj"], attn_params["k_proj"], attn_params["v_proj"]],
            axis=0,
        )
        qkv = apply_linear(x, w_qkv, cfg)
        q_dim = h_q * d
        kv_dim = h_kv * d
        xq = qkv[..., :q_dim]
        xk = qkv[..., q_dim : q_dim + kv_dim]
        xv = qkv[..., q_dim + kv_dim :]
    else:
        xq = apply_linear(x, attn_params["q_proj"], cfg, bias=attn_params.get("q_bias"), lora=la.get("q_proj"), lora_scale=lora_scale)
        xk = apply_linear(x, attn_params["k_proj"], cfg, bias=attn_params.get("k_bias"), lora=la.get("k_proj"), lora_scale=lora_scale)
        xv = apply_linear(x, attn_params["v_proj"], cfg, lora=la.get("v_proj"), lora_scale=lora_scale)

    xq = xq.reshape(b, t, h_q, d)
    xk = xk.reshape(b, t, h_kv, d)
    xv = xv.reshape(b, t, h_kv, d)

    xq = shard_constraint(xq, P("fsdp", None, "tp", None), mesh)
    xk = shard_constraint(xk, P("fsdp", None, "tp", None), mesh)
    xv = shard_constraint(xv, P("fsdp", None, "tp", None), mesh)

    if cfg.qk_norm and "q_norm" in attn_params:
        xq = rms_norm(xq, attn_params["q_norm"], cfg.rms_norm_eps)
        xk = rms_norm(xk, attn_params["k_norm"], cfg.rms_norm_eps)

    xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

    new_cache = None
    is_causal = True
    eff_mask = attention_mask

    if kv_cache is not None:
        if static_cache:
            # Static preallocated KV cache updated via dynamic_update_slice (zero recompilation!)
            idx = jnp.asarray(0 if cache_index is None else cache_index, dtype=jnp.int32)
            qk, sk = quantize_kv_tensor(xk, cfg.kv_cache_dtype)
            qv, sv = quantize_kv_tensor(xv, cfg.kv_cache_dtype)
            k_buf = jax.lax.dynamic_update_slice(kv_cache["k"], qk, (0, idx, 0, 0))
            v_buf = jax.lax.dynamic_update_slice(kv_cache["v"], qv, (0, idx, 0, 0))
            ks_buf = (
                jax.lax.dynamic_update_slice(kv_cache["k_scale"], sk, (0, idx, 0, 0))
                if sk is not None and kv_cache.get("k_scale") is not None
                else kv_cache.get("k_scale")
            )
            vs_buf = (
                jax.lax.dynamic_update_slice(kv_cache["v_scale"], sv, (0, idx, 0, 0))
                if sv is not None and kv_cache.get("v_scale") is not None
                else kv_cache.get("v_scale")
            )
            new_cache = {
                "k": k_buf,
                "v": v_buf,
                "k_scale": ks_buf,
                "v_scale": vs_buf,
            }
            xk = dequantize_kv_tensor(k_buf, ks_buf, xq.dtype)
            xv = dequantize_kv_tensor(v_buf, vs_buf, xq.dtype)
            cap = k_buf.shape[1]
            # Build exact causal + valid-range mask against static capacity
            k_pos = jnp.arange(cap, dtype=jnp.int32)[None, None, None, :]
            q_pos = (idx + jnp.arange(t, dtype=jnp.int32))[None, None, :, None]
            valid_causal = k_pos <= q_pos
            if eff_mask is not None:
                if eff_mask.ndim == 2:
                    # [B, cap] valid key positions
                    valid_causal = valid_causal & (eff_mask[:, None, None, :] != 0)
                elif eff_mask.ndim == 4:
                    valid_causal = valid_causal & (eff_mask != 0 if eff_mask.dtype != jnp.bool_ else eff_mask)
            eff_mask = valid_causal
            is_causal = False
        else:
            # Growing KV cache (concatenation along sequence axis)
            k_past = dequantize_kv_tensor(kv_cache["k"], kv_cache.get("k_scale"), xq.dtype)
            v_past = dequantize_kv_tensor(kv_cache["v"], kv_cache.get("v_scale"), xq.dtype)
            xk = jnp.concatenate([k_past, xk], axis=1)
            xv = jnp.concatenate([v_past, xv], axis=1)
            if use_cache:
                qk, sk = quantize_kv_tensor(xk, cfg.kv_cache_dtype)
                qv, sv = quantize_kv_tensor(xv, cfg.kv_cache_dtype)
                new_cache = {"k": qk, "v": qv, "k_scale": sk, "v_scale": sv}
            if t == 1:
                is_causal = False
    elif use_cache:
        qk, sk = quantize_kv_tensor(xk, cfg.kv_cache_dtype)
        qv, sv = quantize_kv_tensor(xv, cfg.kv_cache_dtype)
        new_cache = {"k": qk, "v": qv, "k_scale": sk, "v_scale": sv}

    attn_key, resid_key = (jax.random.split(rng_key) if rng_key is not None else (None, None))

    def _attn_core(q_in, k_in, v_in):
        return scaled_dot_product_attention(
            q_in,
            k_in,
            v_in,
            is_causal=is_causal,
            attention_mask=eff_mask,
            sequence_ids=sequence_ids,
            impl=cfg.attention_impl,
            splash_block_size=cfg.splash_block_size,
            mesh=mesh,
            dropout_rate=cfg.dropout,
            rng_key=attn_key,
            training=training,
        )

    if training and cfg.remat_policy == "attn_only":
        out = jax.checkpoint(_attn_core)(xq, xk, xv)
    else:
        out = _attn_core(xq, xk, xv)

    out = out.reshape(b, t, h_q * d)
    out = apply_linear(out, attn_params["o_proj"], cfg, lora=la.get("o_proj"), lora_scale=lora_scale)
    out = apply_dropout(out, cfg.dropout, resid_key, training)
    return out, new_cache


def gated_delta_net_forward(
    x: jnp.ndarray,
    lin_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    *,
    lin_cache: Optional[dict[str, Any]] = None,
    use_cache: bool = False,
    lora_lin: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
) -> tuple[jnp.ndarray, Optional[dict[str, Any]]]:
    """Pure JAX GatedDeltaNet matching ``model/model_instinct_linear.py``."""
    b, t, _ = x.shape
    kh = cfg.linear_num_key_heads
    vh = cfg.linear_num_value_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    key_dim = kh * dk
    val_dim = vh * dv
    k_size = cfg.linear_conv_kernel_dim
    la = lora_lin or {}

    mixed_qkv = apply_linear(x, lin_params["in_proj_qkv"], cfg, lora=la.get("in_proj_qkv"), lora_scale=lora_scale)
    z = apply_linear(x, lin_params["in_proj_z"], cfg, lora=la.get("in_proj_z"), lora_scale=lora_scale).reshape(b, t, vh, dv)
    beta = jax.nn.sigmoid(
        apply_linear(x, lin_params["in_proj_b"], cfg, lora=la.get("in_proj_b"), lora_scale=lora_scale).astype(jnp.float32)
    ).astype(x.dtype)
    a = apply_linear(x, lin_params["in_proj_a"], cfg, lora=la.get("in_proj_a"), lora_scale=lora_scale)

    # conv1d weight stored as [conv_dim, 1, k_size] (PyTorch convention)
    conv_w = lin_params["conv1d_weight"]  # [C, 1, K]
    conv_dim = conv_w.shape[0]
    use_recurrent = lin_cache is not None and t == 1

    if use_recurrent:
        # conv_state: [B, C, K - 1], mixed_qkv: [B, 1, C] -> [B, C, 1]
        cur = jnp.transpose(mixed_qkv, (0, 2, 1))
        xc = jnp.concatenate([lin_cache["conv_state"].astype(cur.dtype), cur], axis=-1)  # [B, C, K]
        new_conv_state = xc[:, :, 1:]
        w_ck = conv_w[:, 0, :].astype(cur.dtype)  # [C, K]
        conv_out = jnp.sum(xc * w_ck[None, :, :], axis=-1, keepdims=True)  # [B, C, 1]
        mixed_qkv = jax.nn.silu(conv_out.astype(jnp.float32)).astype(x.dtype)
        mixed_qkv = jnp.transpose(mixed_qkv, (0, 2, 1))  # [B, 1, C]
    else:
        # Causal depthwise conv1d over [B, C, T]
        x_bct = jnp.transpose(mixed_qkv, (0, 2, 1))
        if use_cache:
            if t >= k_size - 1:
                new_conv_state = x_bct[:, :, -(k_size - 1) :]
            else:
                new_conv_state = jnp.pad(x_bct, ((0, 0), (0, 0), (k_size - 1 - t, 0)))
        else:
            new_conv_state = None
        # Left-pad by k_size - 1 for causal convolution
        conv_out = jax.lax.conv_general_dilated(
            lhs=x_bct.astype(jnp.float32),
            rhs=conv_w.astype(jnp.float32),
            window_strides=(1,),
            padding=((k_size - 1, 0),),
            dimension_numbers=("NCH", "OIH", "NCH"),
            feature_group_count=conv_dim,
        )
        mixed_qkv = jax.nn.silu(conv_out).astype(x.dtype)
        mixed_qkv = jnp.transpose(mixed_qkv, (0, 2, 1))  # [B, T, C]

    q = l2norm(mixed_qkv[..., :key_dim].reshape(b, t, kh, dk).astype(jnp.float32)).astype(x.dtype)
    k = l2norm(mixed_qkv[..., key_dim : 2 * key_dim].reshape(b, t, kh, dk).astype(jnp.float32)).astype(x.dtype)
    v = mixed_qkv[..., 2 * key_dim :].reshape(b, t, vh, dv)

    g = -jnp.exp(lin_params["A_log"].astype(jnp.float32)) * jax.nn.softplus(
        a.astype(jnp.float32) + lin_params["dt_bias"].astype(jnp.float32)
    )
    g = g.astype(x.dtype)

    if vh // kh > 1:
        rep = vh // kh
        q = jnp.repeat(q, rep, axis=2)
        k = jnp.repeat(k, rep, axis=2)

    if use_recurrent:
        out, new_rec_state = recurrent_gated_delta_rule(q, k, v, g, beta, lin_cache["recurrent_state"])
    else:
        init_state = None if lin_cache is None else lin_cache.get("recurrent_state")
        out, new_rec_state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            chunk_size=cfg.linear_chunk_size,
            initial_state=init_state,
            output_final_state=use_cache,
        )

    out = rms_norm_gated(out, z, lin_params["norm"], cfg.rms_norm_eps)
    out = apply_linear(out.reshape(b, t, val_dim), lin_params["out_proj"], cfg, lora=la.get("out_proj"), lora_scale=lora_scale)
    new_cache = {"conv_state": new_conv_state, "recurrent_state": new_rec_state} if use_cache else None
    return out, new_cache


# ═══════════════════════════════════════════════════════════════
# FeedForward (SwiGLU) & Routed MoE
# ═══════════════════════════════════════════════════════════════

def feedforward_forward(
    x: jnp.ndarray,
    mlp_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    *,
    mesh: Optional[Mesh] = None,
    lora_mlp: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
) -> jnp.ndarray:
    act_fn = get_activation(cfg.hidden_act)
    lm = lora_mlp or {}
    can_fuse_gu = (
        cfg.quant_mode in ("bf16", "none")
        and (mesh is None or mesh.shape.get("tp", 1) == 1)
        and not any(k in lm for k in ("gate_proj", "up_proj"))
    )
    if can_fuse_gu:
        w_gu = jnp.concatenate([mlp_params["gate_proj"], mlp_params["up_proj"]], axis=0)
        gu = apply_linear(x, w_gu, cfg)
        gate, up = jnp.split(gu, 2, axis=-1)
    else:
        gate = apply_linear(x, mlp_params["gate_proj"], cfg, lora=lm.get("gate_proj"), lora_scale=lora_scale)
        up = apply_linear(x, mlp_params["up_proj"], cfg, lora=lm.get("up_proj"), lora_scale=lora_scale)
    gate = shard_constraint(gate, P("fsdp", None, "tp"), mesh)
    up = shard_constraint(up, P("fsdp", None, "tp"), mesh)
    hidden = act_fn(gate) * up
    return apply_linear(hidden, mlp_params["down_proj"], cfg, lora=lm.get("down_proj"), lora_scale=lora_scale)


def moe_forward(
    x: jnp.ndarray,
    moe_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    *,
    training: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Static-shape TPU-optimized Top-K Routed MoE matching ``model/model_instinct.py``.

    Uses exact load-balancing auxiliary loss and static-shape grouped computation
    (``jax.lax.ragged_dot`` when available and beneficial on TPU, or exact batched
    einsum fallback with zero host-device sync).
    """
    b, t, h = x.shape
    num_tokens = b * t
    num_experts = cfg.num_experts
    top_k = cfg.num_experts_per_tok
    compute_dtype = resolve_dtype(cfg.compute_dtype)
    precision = resolve_precision(cfg.matmul_precision)
    act_fn = get_activation(cfg.hidden_act)

    x_flat = x.reshape(num_tokens, h)
    # Router logits in FP32 for numerical parity
    router_logits = jnp.einsum(
        "nh,eh->ne",
        x_flat.astype(jnp.float32),
        moe_params["gate"].astype(jnp.float32),
    )
    scores = jax.nn.softmax(router_logits, axis=-1)  # [N, E]
    topk_weight, topk_idx = jax.lax.top_k(scores, top_k)  # [N, K]
    if cfg.norm_topk_prob and top_k > 1:
        topk_weight = topk_weight / (jnp.sum(topk_weight, axis=-1, keepdims=True) + 1e-20)

    # Exact load-balancing aux loss matching PyTorch MOEFeedForward
    if training and cfg.router_aux_loss_coef > 0.0:
        one_hot = jax.nn.one_hot(topk_idx, num_experts, dtype=jnp.float32)  # [N, K, E]
        load = jnp.mean(one_hot, axis=0)  # [K, E]
        mean_scores = jnp.mean(scores, axis=0)  # [E]
        aux_loss = jnp.sum(load * mean_scores[None, :]) * num_experts * cfg.router_aux_loss_coef
    else:
        aux_loss = jnp.asarray(0.0, dtype=jnp.float32)

    gate_w = moe_params["gate_w"].astype(compute_dtype)  # [E, I, H]
    up_w = moe_params["up_w"].astype(compute_dtype)      # [E, I, H]
    down_w = moe_params["down_w"].astype(compute_dtype)  # [E, H, I]

    # Fast TPU path: sort tokens by expert and run jax.lax.ragged_dot (no wasted FLOPs)
    use_ragged = hasattr(jax.lax, "ragged_dot") and (num_experts >= 4) and (num_tokens * top_k >= 32)
    if use_ragged:
        flat_experts = topk_idx.reshape(-1)  # [N * K]
        flat_tokens = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), top_k)
        flat_weights = topk_weight.reshape(-1)
        order = jnp.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]
        group_sizes = jnp.bincount(sorted_experts, length=num_experts).astype(jnp.int32)

        routed_x = x_flat[sorted_tokens].astype(compute_dtype)  # [M, H]
        # ragged_dot contracts lhs dim 1 with rhs dim 1: rhs shape [E, H, I]
        g_proj = jax.lax.ragged_dot(routed_x, jnp.swapaxes(gate_w, 1, 2), group_sizes, precision=precision)
        u_proj = jax.lax.ragged_dot(routed_x, jnp.swapaxes(up_w, 1, 2), group_sizes, precision=precision)
        mid = act_fn(g_proj) * u_proj
        routed_y = jax.lax.ragged_dot(mid, jnp.swapaxes(down_w, 1, 2), group_sizes, precision=precision)
        routed_y = (routed_y.astype(jnp.float32) * sorted_weights[:, None]).astype(x.dtype)
        y_flat = jnp.zeros_like(x_flat).at[sorted_tokens].add(routed_y)
    else:
        # Exact static-shape dense-gather path for small token counts / decode / CPU
        xc = x_flat.astype(compute_dtype)  # [N, H]
        # Compute per-route expert matmuls: select weights for topk_idx [N, K]
        # Build [N, E] routing weights and evaluate experts via batched einsum
        route_weights = jnp.zeros((num_tokens, num_experts), dtype=jnp.float32)
        tok_idx = jnp.arange(num_tokens)[:, None]
        route_weights = route_weights.at[tok_idx, topk_idx].add(topk_weight)
        g_all = jnp.einsum("nh,eih->nei", xc, gate_w, precision=precision)
        u_all = jnp.einsum("nh,eih->nei", xc, up_w, precision=precision)
        mid_all = act_fn(g_all) * u_all
        y_all = jnp.einsum("nei,ehi->neh", mid_all, down_w, precision=precision)
        y_flat = jnp.einsum("neh,ne->nh", y_all.astype(jnp.float32), route_weights).astype(x.dtype)

    return y_flat.reshape(b, t, h), aux_loss


# ═══════════════════════════════════════════════════════════════
# Unified Transformer Layer Forward (Standard / MoE / Linear / mHC / AttnRes / Sandwich)
# ═══════════════════════════════════════════════════════════════

def transformer_layer_forward(
    hidden_states: jnp.ndarray,
    layer_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
    *,
    is_linear_layer: bool = False,
    sandwich_norm: bool = False,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    layer_cache: Optional[dict[str, Any]] = None,
    cache_index: Optional[jnp.ndarray] = None,
    static_cache: bool = False,
    use_cache: bool = False,
    mesh: Optional[Mesh] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    lora_layer: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
) -> tuple[jnp.ndarray, Optional[dict[str, Any]], jnp.ndarray]:
    """Run one Instinct Transformer layer (Standard or mHC residual)."""
    ll = lora_layer or {}

    def _run_mixer(normed_x):
        if is_linear_layer:
            return gated_delta_net_forward(
                normed_x,
                layer_params["linear_attn"],
                cfg,
                lin_cache=layer_cache,
                use_cache=use_cache,
                lora_lin=ll.get("linear_attn"),
                lora_scale=lora_scale,
            )
        return attention_forward(
            normed_x,
            layer_params["self_attn"],
            cfg,
            cos,
            sin,
            attention_mask=attention_mask,
            sequence_ids=sequence_ids,
            kv_cache=layer_cache,
            cache_index=cache_index,
            static_cache=static_cache,
            use_cache=use_cache,
            mesh=mesh,
            rng_key=rng_key,
            training=training,
            lora_attn=ll.get("self_attn"),
            lora_scale=lora_scale,
        )

    def _run_mlp(normed_x):
        if cfg.use_moe:
            return moe_forward(normed_x, layer_params["mlp"], cfg, training=training)
        return (
            feedforward_forward(
                normed_x,
                layer_params["mlp"],
                cfg,
                mesh=mesh,
                lora_mlp=ll.get("mlp"),
                lora_scale=lora_scale,
            ),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    if cfg.residual_type == "mhc":
        post, comb, collapsed = mhc_pre(hidden_states, layer_params["attn_hc"], cfg)
        normed = rms_norm(collapsed, layer_params["input_layernorm"], cfg.rms_norm_eps)
        attn_out, present = _run_mixer(normed)
        hidden_states = mhc_merge(hidden_states, attn_out, post, comb)
        if sandwich_norm:
            hidden_states = rms_norm(hidden_states, layer_params["post_attention_residual_layernorm"], cfg.rms_norm_eps)
        post, comb, collapsed = mhc_pre(hidden_states, layer_params["ffn_hc"], cfg)
        normed_mlp = rms_norm(collapsed, layer_params["post_attention_layernorm"], cfg.rms_norm_eps)
        mlp_out, aux_loss = _run_mlp(normed_mlp)
        hidden_states = mhc_merge(hidden_states, mlp_out, post, comb)
        if sandwich_norm:
            hidden_states = rms_norm(hidden_states, layer_params["post_mlp_residual_layernorm"], cfg.rms_norm_eps)
        return hidden_states, present, aux_loss

    # Standard residual (with optional 4-norm sandwich for RecurrsiveInstinct)
    residual = hidden_states
    normed = rms_norm(hidden_states, layer_params["input_layernorm"], cfg.rms_norm_eps)
    attn_out, present = _run_mixer(normed)
    hidden_states = residual + attn_out
    if sandwich_norm:
        hidden_states = rms_norm(hidden_states, layer_params["post_attention_residual_layernorm"], cfg.rms_norm_eps)

    normed_mlp = rms_norm(hidden_states, layer_params["post_attention_layernorm"], cfg.rms_norm_eps)
    mlp_out, aux_loss = _run_mlp(normed_mlp)
    hidden_states = hidden_states + mlp_out
    if sandwich_norm:
        hidden_states = rms_norm(hidden_states, layer_params["post_mlp_residual_layernorm"], cfg.rms_norm_eps)
    hidden_states = shard_constraint(hidden_states, P("fsdp", None, None), mesh)
    return hidden_states, present, aux_loss


def transformer_layer_attnres_forward(
    source_bank: jnp.ndarray,
    layer_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
    *,
    depth_index: int,
    is_linear_layer: bool = False,
    input_injection: Optional[jnp.ndarray] = None,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    layer_cache: Optional[dict[str, Any]] = None,
    cache_index: Optional[jnp.ndarray] = None,
    static_cache: bool = False,
    use_cache: bool = False,
    mesh: Optional[Mesh] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    lora_layer: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
) -> tuple[jnp.ndarray, Optional[dict[str, Any]], jnp.ndarray]:
    """Attention Residual (full or block) layer matching ``model/model_instinct.py``."""
    ll = lora_layer or {}
    is_block = cfg.attnres_variant == "block"

    def _block_sources(bank, partial_count):
        return bank[:-1] if (is_block and partial_count == 0) else bank

    def _append(bank, partial_count, delta):
        if not is_block:
            return jnp.concatenate([bank, delta[None, ...]], axis=0)
        partial_sum = bank[-1] + delta
        if partial_count + 1 == cfg.attnres_block_size:
            return jnp.concatenate([bank[:-1], partial_sum[None, ...], jnp.zeros_like(partial_sum)[None, ...]], axis=0)
        return jnp.concatenate([bank[:-1], partial_sum[None, ...]], axis=0)

    partial_count = (2 * depth_index) % cfg.attnres_block_size
    h_in = attnres_mix(_block_sources(source_bank, partial_count), layer_params["attn_residual"], cfg)
    if input_injection is not None:
        h_in = h_in + input_injection
    normed = rms_norm(h_in, layer_params["input_layernorm"], cfg.rms_norm_eps)
    if is_linear_layer:
        attn_out, present = gated_delta_net_forward(
            normed, layer_params["linear_attn"], cfg, lin_cache=layer_cache, use_cache=use_cache,
            lora_lin=ll.get("linear_attn"), lora_scale=lora_scale,
        )
    else:
        attn_out, present = attention_forward(
            normed, layer_params["self_attn"], cfg, cos, sin,
            attention_mask=attention_mask, sequence_ids=sequence_ids,
            kv_cache=layer_cache, cache_index=cache_index, static_cache=static_cache, use_cache=use_cache,
            mesh=mesh, rng_key=rng_key, training=training,
            lora_attn=ll.get("self_attn"), lora_scale=lora_scale,
        )
    source_bank = _append(source_bank, partial_count, attn_out)
    partial_count = (partial_count + 1) % cfg.attnres_block_size

    h_mlp = attnres_mix(_block_sources(source_bank, partial_count), layer_params["mlp_residual"], cfg)
    normed_mlp = rms_norm(h_mlp, layer_params["post_attention_layernorm"], cfg.rms_norm_eps)
    if cfg.use_moe:
        mlp_out, aux_loss = moe_forward(normed_mlp, layer_params["mlp"], cfg, training=training)
    else:
        mlp_out = feedforward_forward(
            normed_mlp, layer_params["mlp"], cfg, mesh=mesh, lora_mlp=ll.get("mlp"), lora_scale=lora_scale,
        )
        aux_loss = jnp.asarray(0.0, dtype=jnp.float32)
    source_bank = _append(source_bank, partial_count, mlp_out)
    return source_bank, present, aux_loss

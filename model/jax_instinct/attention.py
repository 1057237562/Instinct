"""TPU Pallas Splash Attention, XLA Flash Attention, GQA Math, and GatedDeltaNet.

Attention backend dispatch:
1. ``splash`` (or ``auto`` on Cloud TPU): Pallas Splash Attention with fused causal
   masking, packed-document ``SegmentIds`` (zero cross-document leakage), and
   2D ``shard_map`` over ``('fsdp', 'tp')``.
2. ``xla`` / ``cudnn``: ``jax.nn.dot_product_attention`` (BTNH layout, native GQA).
3. ``math`` (or CPU fallback / arbitrary shapes / decode): exact FP32-softmax GQA
   reference matching PyTorch ``model/model_instinct.py`` numerically.

Also implements chunkwise and single-step recurrent GatedDeltaNet linear attention
in Pure JAX using ``jax.lax.scan`` for O(T) XLA-compiled prefill/training and
O(1) decode, matching ``model/model_instinct_linear.py``.
"""
from __future__ import annotations

from functools import partial
import math
from typing import Optional

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

try:
    from jax.experimental.pallas.ops.tpu.splash_attention import (
        splash_attention_kernel,
        splash_attention_mask,
    )
    HAS_SPLASH_ATTENTION = True
except Exception:
    splash_attention_kernel = None
    splash_attention_mask = None
    HAS_SPLASH_ATTENTION = False

try:
    _SHARD_MAP = jax.shard_map
except AttributeError:
    from jax.experimental.shard_map import shard_map as _SHARD_MAP


def repeat_kv(x: jnp.ndarray, n_rep: int) -> jnp.ndarray:
    """Repeat KV heads from ``[B, T, H_kv, D]`` to ``[B, T, H_kv * n_rep, D]``."""
    if n_rep == 1:
        return x
    b, t, h_kv, d = x.shape
    return jnp.broadcast_to(x[:, :, :, None, :], (b, t, h_kv, n_rep, d)).reshape(b, t, h_kv * n_rep, d)


def build_packed_causal_mask(
    q_len: int,
    kv_len: int,
    *,
    is_causal: bool = True,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
) -> Optional[jnp.ndarray]:
    """Build boolean keep-mask of shape ``[B, 1, q_len, kv_len]`` (or ``[1, 1, q_len, kv_len]``)."""
    mask = None
    if is_causal and q_len > 1:
        # Bottom-right aligned causal mask (handles both q_len == kv_len and kv cache prefill)
        q_idx = jnp.arange(q_len)[:, None] + (kv_len - q_len)
        k_idx = jnp.arange(kv_len)[None, :]
        mask = (k_idx <= q_idx)[None, None, :, :]

    if sequence_ids is not None:
        # Packed documents: tokens attend iff same positive doc ID
        seq = jnp.asarray(sequence_ids, dtype=jnp.int32)
        same_doc = (seq[:, None, :, None] == seq[:, None, None, :]) & (seq[:, None, :, None] > 0)
        mask = same_doc if mask is None else (mask & same_doc)

    if attention_mask is not None:
        am = jnp.asarray(attention_mask)
        if am.ndim == 2:
            # [B, kv_len] 1/0 or bool valid key mask
            valid_k = (am != 0)[:, None, None, :]
            mask = valid_k if mask is None else (mask & valid_k)
        elif am.ndim == 3:
            valid = (am != 0)[:, None, :, :]
            mask = valid if mask is None else (mask & valid)
        elif am.ndim == 4:
            if am.dtype == jnp.bool_:
                mask = am if mask is None else (mask & am)
            else:
                # Additive bias mask (0 = keep, negative large = mask)
                valid = am > -1e4
                mask = valid if mask is None else (mask & valid)
    return mask


def _can_use_splash(
    q: jnp.ndarray,
    k: jnp.ndarray,
    *,
    is_causal: bool,
    attention_mask: Optional[jnp.ndarray],
    block_size: int,
    dropout_rate: float,
) -> bool:
    if not HAS_SPLASH_ATTENTION:
        return False
    if jax.default_backend() != "tpu":
        return False
    if dropout_rate > 0.0 or attention_mask is not None:
        return False
    q_len, kv_len = q.shape[1], k.shape[1]
    if q_len != kv_len or q_len < block_size or (q_len % block_size != 0):
        return False
    if not is_causal:
        return False
    return True


def _splash_attention(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    *,
    sequence_ids: Optional[jnp.ndarray] = None,
    block_size: int = 128,
    mesh: Optional[Mesh] = None,
) -> jnp.ndarray:
    """Cloud TPU Pallas Splash Attention with GQA, causal mask, and packed SegmentIds.

    Inputs/outputs have shape ``[B, T, H, D]``. Scales ``q`` by ``D**-0.5``.
    """
    b, t, h_q, d = q.shape
    h_kv = k.shape[2]
    scale = 1.0 / math.sqrt(d)
    q_scaled = (q * scale).astype(jnp.bfloat16)
    k_bf16 = k.astype(jnp.bfloat16)
    v_bf16 = v.astype(jnp.bfloat16)

    # Cloud TPU Pallas Splash Attention requires head_dim % 128 == 0 on TPU MXU/VPU.
    # Zero-padding after scaling by 1/sqrt(d) preserves exact dot products and outputs.
    d_pad = ((d + 127) // 128) * 128 - d
    if d_pad > 0:
        pad_spec = ((0, 0), (0, 0), (0, 0), (0, d_pad))
        q_scaled = jnp.pad(q_scaled, pad_spec)
        k_bf16 = jnp.pad(k_bf16, pad_spec)
        v_bf16 = jnp.pad(v_bf16, pad_spec)

    # Splash Attention expects [H, T, D] per sequence
    q_htd = jnp.transpose(q_scaled, (0, 2, 1, 3))
    k_htd = jnp.transpose(k_bf16, (0, 2, 1, 3))
    v_htd = jnp.transpose(v_bf16, (0, 2, 1, 3))

    tp_size = mesh.shape.get("tp", 1) if mesh is not None else 1
    head_shards = tp_size if (tp_size > 1 and h_q % tp_size == 0 and h_kv % tp_size == 0) else 1
    local_heads = h_q // head_shards

    blk = min(block_size, t)
    block_sizes = splash_attention_kernel.BlockSizes(
        block_q=blk,
        block_kv_compute=blk,
        block_kv=blk,
        block_q_dkv=blk,
        block_kv_dkv=blk,
        block_kv_dkv_compute=blk,
        block_q_dq=blk,
        block_kv_dq=blk,
    )
    causal = splash_attention_mask.CausalMask(shape=(t, t))
    multi_mask = splash_attention_mask.MultiHeadMask(masks=[causal for _ in range(local_heads)])
    kernel = splash_attention_kernel.make_splash_mha(
        mask=multi_mask,
        head_shards=head_shards,
        q_seq_shards=1,
        block_sizes=block_sizes,
    )

    def _run_local(ql, kl, vl, seg):
        if seg is None:
            out = jax.vmap(lambda qi, ki, vi: kernel(qi, ki, vi))(ql, kl, vl)
        else:
            def _one(qi, ki, vi, si):
                seg_ids = splash_attention_kernel.SegmentIds(q=si, kv=si)
                return kernel(qi, ki, vi, segment_ids=seg_ids)

            out = jax.vmap(_one)(ql, kl, vl, seg)
        return out

    if mesh is not None and mesh.size > 1:
        fsdp_ax = "fsdp" if (mesh.shape.get("fsdp", 1) > 1 and b % mesh.shape["fsdp"] == 0) else None
        tp_ax = "tp" if head_shards > 1 else None
        q_spec = P(fsdp_ax, tp_ax, None, None)
        kv_spec = P(fsdp_ax, tp_ax, None, None)
        seg_spec = P(fsdp_ax, None) if sequence_ids is not None else None
        in_specs = (q_spec, kv_spec, kv_spec, seg_spec)
        out_htd = _SHARD_MAP(
            _run_local,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=q_spec,
            check_rep=False,
        )(q_htd, k_htd, v_htd, sequence_ids)
    else:
        out_htd = _run_local(q_htd, k_htd, v_htd, sequence_ids)

    if d_pad > 0:
        out_htd = out_htd[..., :d]
    return jnp.transpose(out_htd, (0, 2, 1, 3)).astype(q.dtype)


def math_attention(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    *,
    is_causal: bool = True,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    dropout_rate: float = 0.0,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
) -> jnp.ndarray:
    """Exact reference GQA scaled dot-product attention in ``[B, T, H, D]`` layout."""
    b, q_len, h_q, d = q.shape
    kv_len = k.shape[1]
    h_kv = k.shape[2]
    n_rep = h_q // h_kv
    k_rep = repeat_kv(k, n_rep)
    v_rep = repeat_kv(v, n_rep)

    # [B, H, Q, D] @ [B, H, D, K] -> [B, H, Q, K] in FP32 for exact softmax stability
    scale = jnp.asarray(1.0 / math.sqrt(d), dtype=jnp.float32)
    scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_rep.astype(jnp.float32)) * scale

    keep_mask = build_packed_causal_mask(
        q_len,
        kv_len,
        is_causal=is_causal,
        attention_mask=attention_mask,
        sequence_ids=sequence_ids,
    )
    if keep_mask is not None:
        neg_inf = jnp.asarray(-1e9, dtype=jnp.float32)
        scores = jnp.where(keep_mask, scores, neg_inf)

    # Guard completely masked rows (e.g. padding query tokens in packed batches) from NaN
    weights = jax.nn.softmax(scores, axis=-1)
    if keep_mask is not None:
        any_valid = jnp.any(keep_mask, axis=-1, keepdims=True)
        weights = jnp.where(any_valid, weights, 0.0)

    if training and dropout_rate > 0.0 and rng_key is not None:
        keep_prob = 1.0 - dropout_rate
        keep = jax.random.bernoulli(rng_key, keep_prob, weights.shape)
        weights = jnp.where(keep, weights / keep_prob, 0.0)

    out = jnp.einsum("bhqk,bkhd->bqhd", weights.astype(q.dtype), v_rep)
    return out.astype(q.dtype)


def scaled_dot_product_attention(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    *,
    is_causal: bool = True,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    impl: str = "auto",
    splash_block_size: int = 128,
    mesh: Optional[Mesh] = None,
    dropout_rate: float = 0.0,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
) -> jnp.ndarray:
    """Dispatch GQA attention across Pallas Splash (TPU), XLA/cuDNN SDPA, and Math."""
    q_len, kv_len = q.shape[1], k.shape[1]

    if impl in ("auto", "splash") and _can_use_splash(
        q,
        k,
        is_causal=is_causal,
        attention_mask=attention_mask,
        block_size=splash_block_size,
        dropout_rate=dropout_rate if training else 0.0,
    ):
        return _splash_attention(
            q,
            k,
            v,
            sequence_ids=sequence_ids,
            block_size=splash_block_size,
            mesh=mesh,
        )

    if impl in ("xla", "cudnn") and (not training or dropout_rate == 0.0):
        backend = "cudnn" if (impl == "cudnn" and jax.default_backend() == "gpu") else "xla"
        keep_mask = None
        if attention_mask is not None or sequence_ids is not None:
            keep_mask = build_packed_causal_mask(
                q_len,
                kv_len,
                is_causal=is_causal,
                attention_mask=attention_mask,
                sequence_ids=sequence_ids,
            )
            use_causal = False
        else:
            use_causal = is_causal and (q_len > 1) and (q_len == kv_len)
        return jax.nn.dot_product_attention(
            q,
            k,
            v,
            mask=keep_mask,
            is_causal=use_causal,
            implementation=backend,
        ).astype(q.dtype)

    return math_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        attention_mask=attention_mask,
        sequence_ids=sequence_ids,
        dropout_rate=dropout_rate,
        rng_key=rng_key,
        training=training,
    )


# ═══════════════════════════════════════════════════════════════
# GatedDeltaNet Linear Attention (O(T) Chunked + O(1) Recurrent)
# ═══════════════════════════════════════════════════════════════

def l2norm(x: jnp.ndarray, axis: int = -1, eps: float = 1e-6) -> jnp.ndarray:
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps)


def chunk_gated_delta_rule(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    g: jnp.ndarray,
    beta: jnp.ndarray,
    *,
    chunk_size: int = 64,
    initial_state: Optional[jnp.ndarray] = None,
    output_final_state: bool = False,
) -> tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    """Pure JAX chunkwise GatedDeltaNet linear attention via ``jax.lax.scan``.

    Matches ``torch_chunk_gated_delta_rule`` in ``model/model_instinct_linear.py``:
    - ``q, k``: ``[B, T, H, Dk]``
    - ``v``: ``[B, T, H, Dv]``
    - ``g, beta``: ``[B, T, H]``
    Returns ``(out [B, T, H, Dv], final_state [B, H, Dk, Dv] | None)``.
    """
    orig_dtype = q.dtype
    q = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)  # [B, H, T, Dk]
    k = jnp.transpose(k, (0, 2, 1, 3)).astype(jnp.float32)
    v = jnp.transpose(v, (0, 2, 1, 3)).astype(jnp.float32)
    g = jnp.transpose(g, (0, 2, 1)).astype(jnp.float32)     # [B, H, T]
    beta = jnp.transpose(beta, (0, 2, 1)).astype(jnp.float32)

    b, h, t, dk = k.shape
    dv = v.shape[-1]
    c = min(chunk_size, max(t, 1))
    pad = (c - (t % c)) % c
    if pad > 0:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, pad), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, pad), (0, 0)))
        g = jnp.pad(g, ((0, 0), (0, 0), (0, pad)))
        beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad)))

    num_chunks = (t + pad) // c
    q = q * (dk ** -0.5)
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]

    # Reshape into [num_chunks, B, H, C, D] for scan over chunks
    q_c = jnp.transpose(q.reshape(b, h, num_chunks, c, dk), (2, 0, 1, 3, 4))
    k_c = jnp.transpose(k.reshape(b, h, num_chunks, c, dk), (2, 0, 1, 3, 4))
    k_beta_c = jnp.transpose(k_beta.reshape(b, h, num_chunks, c, dk), (2, 0, 1, 3, 4))
    v_beta_c = jnp.transpose(v_beta.reshape(b, h, num_chunks, c, dv), (2, 0, 1, 3, 4))
    g_c = jnp.transpose(g.reshape(b, h, num_chunks, c), (2, 0, 1, 3))

    g_cum = jnp.cumsum(g_c, axis=-1)  # [N, B, H, C]
    tril_inc = jnp.tril(jnp.ones((c, c), dtype=jnp.bool_), k=0)
    tril_strict = jnp.tril(jnp.ones((c, c), dtype=jnp.bool_), k=-1)
    eye_c = jnp.eye(c, dtype=jnp.float32)

    # Compute (I - B)^{-1} per chunk via exact lower-triangular solve (strictly faster & XLA-native!)
    # Note: B is strictly lower triangular, so (I - B) is unit lower triangular.
    # solve_triangular(I - B, X, lower=True) == A @ X where A = (I - B)^{-1}!
    # This eliminates the Python O(C) inner loop completely and runs as a single TPU BLAS/XLA op.
    def _chunk_step(state, chunk_inputs):
        qi, ki, kbi, vbi, gi = chunk_inputs
        # gi: [B, H, C]
        diff = jnp.where(tril_inc, gi[..., :, None] - gi[..., None, :], 0.0)
        decay_mask = jnp.where(tril_inc, jnp.exp(diff), 0.0)
        # B = -(k_beta @ k^T) * decay_mask, strictly lower triangular
        b_mat = -jnp.einsum("bhik,bhjk->bhij", kbi, ki) * jnp.where(tril_strict, decay_mask, 0.0)
        # Solve (I - B) U = RHS  <=>  U = (I - B)^{-1} RHS
        lhs = eye_c - b_mat  # [B, H, C, C] unit lower triangular
        v_i = jax.lax.linalg.triangular_solve(lhs, vbi, left_side=True, lower=True, unit_diagonal=True)
        k_decay = kbi * jnp.exp(gi)[..., None]
        k_cumdecay = jax.lax.linalg.triangular_solve(lhs, k_decay, left_side=True, lower=True, unit_diagonal=True)

        attn_intra = jnp.einsum("bhik,bhjk->bhij", qi, ki) * decay_mask
        v_prime = jnp.einsum("bhik,bhkv->bhiv", k_cumdecay, state)
        v_new = v_i - v_prime
        attn_inter = jnp.einsum("bhik,bhkv->bhiv", qi * jnp.exp(gi)[..., None], state)
        out_i = attn_inter + jnp.einsum("bhij,bhjv->bhiv", attn_intra, v_new)

        g_last = gi[..., -1]  # [B, H]
        k_scaled = ki * jnp.exp(g_last[..., None] - gi)[..., None]
        new_state = state * jnp.exp(g_last)[..., None, None] + jnp.einsum("bhik,bhiv->bhkv", k_scaled, v_new)
        return new_state, out_i

    init_s = (
        jnp.zeros((b, h, dk, dv), dtype=jnp.float32)
        if initial_state is None
        else initial_state.astype(jnp.float32)
    )
    final_s, outs_c = jax.lax.scan(_chunk_step, init_s, (q_c, k_c, k_beta_c, v_beta_c, g_cum))
    # outs_c: [N, B, H, C, Dv] -> [B, H, N*C, Dv] -> [B, T, H, Dv]
    out = jnp.transpose(outs_c, (1, 2, 0, 3, 4)).reshape(b, h, t + pad, dv)[:, :, :t, :]
    out = jnp.transpose(out, (0, 2, 1, 3)).astype(orig_dtype)
    return out, (final_s if output_final_state else None)


def recurrent_gated_delta_rule(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    g: jnp.ndarray,
    beta: jnp.ndarray,
    state: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Single-token O(1) GatedDeltaNet decode update.

    ``q, k``: ``[B, 1, H, Dk]``, ``v``: ``[B, 1, H, Dv]``, ``g, beta``: ``[B, 1, H]``,
    ``state``: ``[B, H, Dk, Dv]``.
    """
    orig_dtype = q.dtype
    scale = q.shape[-1] ** -0.5
    q_t = q[:, 0].astype(jnp.float32) * scale  # [B, H, Dk]
    k_t = k[:, 0].astype(jnp.float32)
    v_t = v[:, 0].astype(jnp.float32)
    g_t = g[:, 0].astype(jnp.float32)
    b_t = beta[:, 0].astype(jnp.float32)

    s = state.astype(jnp.float32) * jnp.exp(g_t)[..., None, None]
    kv_mem = jnp.einsum("bhkv,bhk->bhv", s, k_t)
    delta = (v_t - kv_mem) * b_t[..., None]
    s = s + jnp.einsum("bhk,bhv->bhkv", k_t, delta)
    out = jnp.einsum("bhkv,bhk->bhv", s, q_t)[:, None, :, :].astype(orig_dtype)
    return out, s

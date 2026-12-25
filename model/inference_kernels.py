"""Fused zero-drift Triton inference kernels for Instinct decode & prefill.

Provides:
- `fused_add_rmsnorm(x, residual, weight, eps) -> (h_sum, normed)`:
  Fuses `h = x + residual` (in x.dtype) and `RMSNorm(h, weight, eps)` into one kernel.
- `fused_qkv_norm_rope_store_mxfp8(...) -> q_out`:
  Fuses Q/K RMSNorm + RoPE + MXFP8 E4M3/UE8M0 KV quantization & store (both contiguous
  and paged KV layouts) directly from the packed QKV projection output for `seq_len == 1`.
- `fused_qk_norm_rope(...) -> (q_out, k_out)`:
  Fuses Q/K RMSNorm + RoPE for general prefill / non-MXFP8 paths.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _scale_exponent_mxfp8(maximum, FP8_MAX: tl.constexpr):
    """Bit-exact UE8M0 exponent & inverse scale matching model/mxfp8_cache.py."""
    SHIFT: tl.constexpr = 8 if FP8_MAX == 448.0 else 15
    bits = maximum.to(tl.uint32, bitcast=True)
    raw_exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    exponent = raw_exponent.to(tl.int32) - SHIFT + (mantissa > 0x600000).to(tl.int32)
    exponent = tl.where(bits <= ((SHIFT << 23) | 0x600001), 0, exponent)
    exponent = tl.where(raw_exponent == 255, 255, exponent).to(tl.uint32)
    inverse_bits = tl.where(
        exponent < 254,
        (254 - exponent) << 23,
        tl.where(exponent == 254, 0x400000, 0x200000),
    )
    inverse = inverse_bits.to(tl.float32, bitcast=True)
    return exponent.to(tl.uint8), inverse


@triton.jit
def _fused_add_rmsnorm_kernel(
    X, R, W, H_OUT, Y_OUT,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    off = row * H + cols
    xv = tl.load(X + off, mask, other=0.0)
    rv = tl.load(R + off, mask, other=0.0)
    # Round residual sum in x.dtype first to match PyTorch `h = x + residual`.
    h = (xv + rv).to(X.dtype.element_ty)
    tl.store(H_OUT + off, h, mask)
    hf = h.to(tl.float32)
    mean_sq = tl.sum(hf * hf, axis=0) / H
    inv_rms = tl.rsqrt(mean_sq + EPS)
    w = tl.load(W + cols, mask, other=0.0).to(tl.float32)
    y = (w * (hf * inv_rms)).to(X.dtype.element_ty)
    tl.store(Y_OUT + off, y, mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(x + residual, rmsnorm(x + residual, weight, eps))` in one Triton launch."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    h_dim = x.shape[-1]
    rows = x.numel() // h_dim
    h_out = torch.empty_like(x)
    y_out = torch.empty_like(x)
    block_h = triton.next_power_of_2(h_dim)
    num_warps = 8 if block_h >= 2048 else 4
    _fused_add_rmsnorm_kernel[(rows,)](
        x, residual, weight, h_out, y_out,
        h_dim, eps, block_h,
        num_warps=num_warps,
    )
    return h_out, y_out


@triton.jit
def _fused_qkv_norm_rope_store_mxfp8_kernel(
    QKV, QW, KW, COS, SIN, POS, FINISHED, BLOCK_TABLE,
    Q_OUT, QK, QV, KS, VS,
    QKV_STRIDE: tl.constexpr,
    COS_B_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    BT_STRIDE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    CAP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    COS_FP32: tl.constexpr,
    HAS_FINISHED: tl.constexpr,
    PAGED: tl.constexpr,
    USE_QK_NORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per (batch_row, head) across all Q, K, and V heads for seq_len == 1."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    head_ptr = QKV + b * QKV_STRIDE + h * D

    if h < HQ:
        # Query head: optional RMSNorm -> RoPE -> write Q_OUT[b, 0, h, :]
        x = tl.load(head_ptr + d, mask, other=0.0)
        partner = tl.where(d < HALF, d + HALF, d - HALF)
        if USE_QK_NORM:
            xf = x.to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS)
            w = tl.load(QW + d, mask, other=0.0).to(tl.float32)
            xn = (w * (xf * inv_rms)).to(Q_OUT.dtype.element_ty)
            xp = tl.load(head_ptr + partner, mask, other=0.0).to(tl.float32)
            wp = tl.load(QW + partner, mask, other=0.0).to(tl.float32)
            xnp = (wp * (xp * inv_rms)).to(Q_OUT.dtype.element_ty)
        else:
            xn = x.to(Q_OUT.dtype.element_ty)
            xnp = tl.load(head_ptr + partner, mask, other=0.0).to(Q_OUT.dtype.element_ty)

        c = tl.load(COS + b * COS_B_STRIDE + d, mask, other=0.0)
        s = tl.load(SIN + b * COS_B_STRIDE + d, mask, other=0.0)
        if COS_FP32:
            sign = tl.where(d < HALF, -1.0, 1.0)
            rot = (xn.to(tl.float32) * c + (sign * xnp.to(tl.float32)) * s).to(Q_OUT.dtype.element_ty)
        else:
            xnp_signed = tl.where(d < HALF, -xnp, xnp)
            t1 = (xn.to(tl.float32) * c.to(tl.float32)).to(Q_OUT.dtype.element_ty)
            t2 = (xnp_signed.to(tl.float32) * s.to(tl.float32)).to(Q_OUT.dtype.element_ty)
            rot = (t1.to(tl.float32) + t2.to(tl.float32)).to(Q_OUT.dtype.element_ty)
        tl.store(Q_OUT + (b * HQ + h) * D + d, rot, mask)
        return

    # Key or Value head: skip store entirely for finished slots!
    if HAS_FINISHED:
        if tl.load(FINISHED + b):
            return

    pos = tl.load(POS + b * POS_STRIDE).to(tl.int32)
    kv_h = h - HQ if h < HQ + HKV else h - (HQ + HKV)

    if PAGED:
        page_idx = pos // PAGE_SIZE
        page_off = pos % PAGE_SIZE
        phys_page = tl.load(BLOCK_TABLE + b * BT_STRIDE + page_idx).to(tl.int32)
        slot = (phys_page * PAGE_SIZE + page_off) * HKV + kv_h
    else:
        slot = (b * CAP + pos) * HKV + kv_h

    if h < HQ + HKV:
        # Key head: optional RMSNorm -> RoPE -> MXFP8 E4M3 + UE8M0 store
        x = tl.load(head_ptr + d, mask, other=0.0)
        partner = tl.where(d < HALF, d + HALF, d - HALF)
        if USE_QK_NORM:
            xf = x.to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS)
            w = tl.load(KW + d, mask, other=0.0).to(tl.float32)
            xn = (w * (xf * inv_rms)).to(QKV.dtype.element_ty)
            xp = tl.load(head_ptr + partner, mask, other=0.0).to(tl.float32)
            wp = tl.load(KW + partner, mask, other=0.0).to(tl.float32)
            xnp = (wp * (xp * inv_rms)).to(QKV.dtype.element_ty)
        else:
            xn = x.to(QKV.dtype.element_ty)
            xnp = tl.load(head_ptr + partner, mask, other=0.0).to(QKV.dtype.element_ty)

        c = tl.load(COS + b * COS_B_STRIDE + d, mask, other=0.0)
        s = tl.load(SIN + b * COS_B_STRIDE + d, mask, other=0.0)
        if COS_FP32:
            sign = tl.where(d < HALF, -1.0, 1.0)
            val = (xn.to(tl.float32) * c + (sign * xnp.to(tl.float32)) * s).to(QKV.dtype.element_ty)
        else:
            xnp_signed = tl.where(d < HALF, -xnp, xnp)
            t1 = (xn.to(tl.float32) * c.to(tl.float32)).to(QKV.dtype.element_ty)
            t2 = (xnp_signed.to(tl.float32) * s.to(tl.float32)).to(QKV.dtype.element_ty)
            val = (t1.to(tl.float32) + t2.to(tl.float32)).to(QKV.dtype.element_ty)
        val_f = tl.where(mask, val.to(tl.float32), 0.0)
        out_ptr, scale_ptr = QK, KS
    else:
        # Value head: MXFP8 E4M3 + UE8M0 store directly from QKV
        val_f = tl.load(head_ptr + d, mask, other=0.0).to(tl.float32)
        out_ptr, scale_ptr = QV, VS

    S_GROUPS: tl.constexpr = BLOCK_D // 32
    NUM_S: tl.constexpr = D // 32
    blocks = val_f.reshape((S_GROUPS, 32))
    exponent, inverse = _scale_exponent_mxfp8(tl.max(tl.abs(blocks), axis=1), 448.0)
    scaled = (blocks * inverse[:, None]).reshape((BLOCK_D,))
    qval = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(out_ptr + slot * D + d, qval, mask)
    sb = tl.arange(0, S_GROUPS)
    tl.store(scale_ptr + slot * NUM_S + sb, exponent, sb < NUM_S)


def fused_qkv_norm_rope_store_mxfp8(
    qkv: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    qk: torch.Tensor,
    qv: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    finished: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    page_size: int = 0,
    use_qk_norm: bool = True,
) -> torch.Tensor:
    """Fused decode (seq_len == 1) Q/K RMSNorm + RoPE + MXFP8 KV quantize & store.

    Returns contiguous `q_out` of shape `[B, 1, num_heads, head_dim]`.
    """
    bsz = qkv.shape[0]
    if qkv.ndim == 3:
        qkv = qkv.view(bsz, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    if cos.ndim == 3:
        cos_2d = cos.view(cos.shape[0], head_dim)
        sin_2d = sin.view(sin.shape[0], head_dim)
    else:
        cos_2d, sin_2d = cos, sin
    cos_b_stride = cos_2d.stride(0) if cos_2d.shape[0] > 1 else 0
    pos_stride = positions.stride(0) if positions.ndim == 2 and positions.shape[0] > 1 else (
        positions.stride(0) if positions.ndim == 1 and positions.shape[0] > 1 else 0
    )
    paged = block_table is not None and page_size > 0
    bt_stride = block_table.stride(0) if paged else 0
    cap = 0 if paged else qk.shape[1]

    q_out = torch.empty((bsz, 1, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    has_fin = finished is not None
    fin_buf = finished if has_fin else q_out
    bt_buf = block_table if paged else q_out
    eff_qk_norm = bool(use_qk_norm and q_weight is not None and k_weight is not None)
    qw_buf = q_weight if eff_qk_norm else q_out
    kw_buf = k_weight if eff_qk_norm else q_out
    block_d = triton.next_power_of_2(head_dim)

    _fused_qkv_norm_rope_store_mxfp8_kernel[(bsz, num_heads + 2 * num_kv_heads)](
        qkv, qw_buf, kw_buf, cos_2d, sin_2d, positions, fin_buf, bt_buf,
        q_out, qk, qv, ks, vs,
        qkv.stride(0), cos_b_stride, pos_stride, bt_stride,
        num_heads, num_kv_heads, head_dim, head_dim // 2,
        cap, page_size if paged else 1, eps,
        cos_2d.dtype == torch.float32,
        has_fin, paged, eff_qk_norm, block_d,
        num_warps=2,
    )
    return q_out


@triton.jit
def _fused_qk_norm_rope_kernel(
    QKV, QW, KW, COS, SIN, Q_OUT, K_OUT,
    QKV_STRIDE: tl.constexpr,
    COS_ROW_STRIDE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    EPS: tl.constexpr,
    COS_FP32: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused Q/K RMSNorm + RoPE over flattened [B * T, (Hq + 2*Hkv) * D] rows."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    head_ptr = QKV + row * QKV_STRIDE + h * D

    x = tl.load(head_ptr + d, mask, other=0.0)
    xf = x.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS)
    partner = tl.where(d < HALF, d + HALF, d - HALF)
    xp = tl.load(head_ptr + partner, mask, other=0.0).to(tl.float32)
    if h < HQ:
        w = tl.load(QW + d, mask, other=0.0).to(tl.float32)
        wp = tl.load(QW + partner, mask, other=0.0).to(tl.float32)
    else:
        w = tl.load(KW + d, mask, other=0.0).to(tl.float32)
        wp = tl.load(KW + partner, mask, other=0.0).to(tl.float32)
    xn = (w * (xf * inv_rms)).to(Q_OUT.dtype.element_ty)
    xnp = (wp * (xp * inv_rms)).to(Q_OUT.dtype.element_ty)

    c = tl.load(COS + row * COS_ROW_STRIDE + d, mask, other=0.0)
    s = tl.load(SIN + row * COS_ROW_STRIDE + d, mask, other=0.0)
    if COS_FP32:
        sign = tl.where(d < HALF, -1.0, 1.0)
        rot = (xn.to(tl.float32) * c + (sign * xnp.to(tl.float32)) * s).to(Q_OUT.dtype.element_ty)
    else:
        xnp_signed = tl.where(d < HALF, -xnp, xnp)
        t1 = (xn * c).to(Q_OUT.dtype.element_ty)
        t2 = (xnp_signed * s).to(Q_OUT.dtype.element_ty)
        rot = (t1 + t2).to(Q_OUT.dtype.element_ty)

    if h < HQ:
        tl.store(Q_OUT + (row * HQ + h) * D + d, rot, mask)
    else:
        tl.store(K_OUT + (row * HKV + (h - HQ)) * D + d, rot, mask)


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + RoPE from packed QKV `[B, T, (Hq+2*Hkv)*D]` -> `(q, k, v)`."""
    bsz, seq_len, _ = qkv.shape
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    flat_qkv = qkv.view(bsz * seq_len, -1)
    if cos.ndim == 2:
        cos_bt = cos.unsqueeze(0).expand(bsz, seq_len, head_dim).reshape(bsz * seq_len, head_dim)
        sin_bt = sin.unsqueeze(0).expand(bsz, seq_len, head_dim).reshape(bsz * seq_len, head_dim)
    elif cos.ndim == 3 and cos.shape[0] == 1 and bsz > 1:
        cos_bt = cos.expand(bsz, seq_len, head_dim).reshape(bsz * seq_len, head_dim)
        sin_bt = sin.expand(bsz, seq_len, head_dim).reshape(bsz * seq_len, head_dim)
    else:
        cos_bt = cos.reshape(bsz * seq_len, head_dim)
        sin_bt = sin.reshape(bsz * seq_len, head_dim)
    if not cos_bt.is_contiguous():
        cos_bt = cos_bt.contiguous()
        sin_bt = sin_bt.contiguous()

    q_out = torch.empty((bsz, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((bsz, seq_len, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    v_offset = (num_heads + num_kv_heads) * head_dim
    v_out = qkv[:, :, v_offset:].unflatten(-1, (num_kv_heads, head_dim))
    block_d = triton.next_power_of_2(head_dim)

    _fused_qk_norm_rope_kernel[(bsz * seq_len, num_heads + num_kv_heads)](
        flat_qkv, q_weight, k_weight, cos_bt, sin_bt, q_out, k_out,
        flat_qkv.stride(0), cos_bt.stride(0),
        num_heads, num_kv_heads, head_dim, head_dim // 2,
        eps, cos_bt.dtype == torch.float32, block_d,
        num_warps=2,
    )
    return q_out, k_out, v_out

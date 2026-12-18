"""Shared MXFP8 E4M3 KV cache and length-aware Triton GPU decode for Instinct eval and RLVR.

Op-level optimizations over the per-run eval copy:
- Bit-exact IEEE-754 UE8M0 scale bitcast in `_decode` (eliminates two `tl.exp2` ops per KV tile).
- `splits = 1` when `batch * kv_heads >= 64` (saturates SMs without launching `_merge` or
  allocating `partial`/`stats` buffers on every layer x decode token).
- Software-pipelined KV loads (`num_stages=2`) in `_decode`.
- Persistent, optionally clearable `MXFP8State` pool so RLVR keeps its captured CUDA graph
  alive across optimizer steps without re-allocating or re-capturing every step.
"""
from __future__ import annotations

from collections import deque
import gc
import math
import torch
import triton
import triton.language as tl

PAGED_KV_BLOCK_SIZE = 64

from model.static_cache import (
    DecodeState,
    StaticKVCache,
    StaticKVCacheLayer,
    layer_specs,
    left_pad_starts,
)


@triton.jit
def scale_exponent(maximum, FP8_MAX: tl.constexpr):
    # Both FP8 maxima are 1.75 * 2**SHIFT. Compare the mantissa directly
    # instead of dividing every block maximum and evaluating exp2. Preserve
    # the reference's FP32 division rounding at the subnormal threshold:
    # the first float above 1.75 * 2**(SHIFT-127) still rounds to 2**-127.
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
def _ue8m0_to_fp32(exp_u8):
    """Bit-exact conversion of UE8M0 byte e in [0..255] to float32 2**(e - 127).

    - e == 0   -> 0x00400000 (IEEE-754 subnormal 2^-127)
    - e 1..254 -> e << 23    (IEEE-754 normal 1.0 * 2^(e - 127))
    - e == 255 -> 255 << 23  (+inf, matching exp2(128) float32 overflow)
    """
    e = exp_u8.to(tl.uint32)
    bits = tl.where(e == 0, 0x00400000, e << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _decode(
    Q, K, V, KS, VS, Start, Position, Finished, Out, Partial, Stats,
    QB: tl.constexpr, QH: tl.constexpr,
    KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    POS_STRIDE: tl.constexpr, KV_HEADS: tl.constexpr, GROUP: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, CAPACITY: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    row_head = tl.program_id(0)
    split = tl.program_id(1)
    row, kv_head = row_head // KV_HEADS, row_head % KV_HEADS
    start = tl.load(Start + row).to(tl.int32)
    end = tl.minimum(tl.load(Position + row * POS_STRIDE).to(tl.int32) + 1, CAPACITY)
    end = tl.where(tl.load(Finished + row), start, end)
    # Partition live tiles, so a large allocated capacity costs no extra KV reads.
    tiles = tl.cdiv(tl.maximum(end - start, 0), BLOCK_T)
    split_tiles = tl.cdiv(tiles, SPLITS)
    first = start + split * split_tiles * BLOCK_T
    last = tl.minimum(first + split_tiles * BLOCK_T, end)
    group = tl.arange(0, 16)
    d = tl.arange(0, BLOCK_D)
    head = kv_head * GROUP + group
    output_row = row * HEADS + head
    active_head = group < GROUP

    # Early exit for finished rows or unused splits (zero Q/K/V traffic).
    if first >= last:
        if SPLITS == 1:
            tl.store(
                Out + output_row[:, None] * DIM + d[None, :],
                tl.zeros((16, BLOCK_D), dtype=Out.dtype.element_ty),
                active_head[:, None] & (d[None, :] < DIM),
            )
        else:
            part = output_row * SPLITS + split
            tl.store(
                Partial + part[:, None] * DIM + d[None, :],
                tl.zeros((16, BLOCK_D), dtype=tl.float32),
                active_head[:, None] & (d[None, :] < DIM),
            )
            tl.store(Stats + part * 2, tl.full((16,), -1.0e30, tl.float32), active_head)
            tl.store(Stats + part * 2 + 1, tl.zeros((16,), tl.float32), active_head)
        return

    q = tl.load(
        Q + row * QB + head[:, None] * QH + d[None, :],
        (group[:, None] < GROUP) & (d[None, :] < DIM),
        other=0,
    )
    inv_sqrt_d_log2e: tl.constexpr = 1.4426950408889634 / (DIM ** 0.5)
    maximum = tl.full((16,), -1.0e30, tl.float32)
    denominator = tl.full((16,), 0.0, tl.float32)
    numerator = tl.full((16, BLOCK_D), 0.0, tl.float32)

    S_GROUPS: tl.constexpr = BLOCK_D // 32
    NUM_S: tl.constexpr = DIM // 32
    sb = tl.arange(0, S_GROUPS)
    k_base = K.to(tl.pointer_type(tl.uint8)) + row * KB + kv_head * KH
    v_base = V.to(tl.pointer_type(tl.uint8)) + row * VB + kv_head * VH
    s_base = ((row * CAPACITY) * KV_HEADS + kv_head) * NUM_S
    s_t_stride: tl.constexpr = KV_HEADS * NUM_S

    for offset in range(first, last, BLOCK_T):
        pos = offset + tl.arange(0, BLOCK_T)
        valid_t = pos < last
        valid = valid_t[:, None] & (d[None, :] < DIM)
        k_raw = tl.load(k_base + pos[:, None] * KT + d[None, :], valid, other=0).to(tl.float8e4nv, bitcast=True)
        v_raw = tl.load(v_base + pos[:, None] * VT + d[None, :], valid, other=0).to(tl.float8e4nv, bitcast=True)
        # Load each 32-element block's UE8M0 scale once (32x fewer scale loads/conversions).
        s_valid = valid_t[:, None] & (sb[None, :] < NUM_S)
        s_off = s_base + pos[:, None] * s_t_stride + sb[None, :]
        ks = _ue8m0_to_fp32(tl.load(KS + s_off, s_valid, other=127))
        vs = _ue8m0_to_fp32(tl.load(VS + s_off, s_valid, other=127))
        k = (k_raw.to(tl.float32).reshape((BLOCK_T, S_GROUPS, 32)) * ks[:, :, None]).reshape((BLOCK_T, BLOCK_D)).to(q.dtype)
        v = (v_raw.to(tl.float32).reshape((BLOCK_T, S_GROUPS, 32)) * vs[:, :, None]).reshape((BLOCK_T, BLOCK_D)).to(q.dtype)
        score = tl.dot(q, tl.trans(k)) * inv_sqrt_d_log2e
        score = tl.where(valid_t[None, :], score, -1.0e30)
        new_maximum = tl.maximum(maximum, tl.max(score, axis=1))
        correction = tl.exp2(maximum - new_maximum)
        p = tl.exp2(score - new_maximum[:, None])
        numerator = tl.dot(p.to(v.dtype), v, numerator * correction[:, None])
        denominator = denominator * correction + tl.sum(p, axis=1)
        maximum = new_maximum

    if SPLITS == 1:
        y = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
        tl.store(
            Out + output_row[:, None] * DIM + d[None, :],
            y,
            active_head[:, None] & (d[None, :] < DIM),
        )
    else:
        part = output_row * SPLITS + split
        tl.store(
            Partial + part[:, None] * DIM + d[None, :],
            numerator,
            active_head[:, None] & (d[None, :] < DIM),
        )
        tl.store(Stats + part * 2, maximum, active_head)
        tl.store(Stats + part * 2 + 1, denominator, active_head)


@triton.jit
def _merge(Partial, Stats, Out, SPLITS: tl.constexpr, DIM: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    split = tl.arange(0, SPLITS)
    d = tl.arange(0, BLOCK_D)
    part = row * SPLITS + split
    maximum = tl.load(Stats + part * 2)
    denominator = tl.load(Stats + part * 2 + 1)
    weights = tl.exp2(maximum - tl.max(maximum, axis=0))
    total = tl.sum(weights * denominator, axis=0)
    numerators = tl.load(Partial + part[:, None] * DIM + d[None, :], d[None, :] < DIM, other=0)
    y = tl.sum(weights[:, None] * numerators, axis=0) / tl.where(total > 0, total, 1.0)
    tl.store(Out + row * DIM + d, y, d < DIM)


@triton.jit
def _decode_d96(
    Q, K, V, KS, VS, Start, Position, Finished, Out, Partial, Stats,
    QB: tl.constexpr, QH: tl.constexpr,
    KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    POS_STRIDE: tl.constexpr, KV_HEADS: tl.constexpr, GROUP: tl.constexpr,
    HEADS: tl.constexpr, CAPACITY: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """Unpadded DIM=96 (64+32 split) MXFP8 decode eliminating 25% BLOCK_D=128 zero padding."""
    row_head = tl.program_id(0)
    split = tl.program_id(1)
    row, kv_head = row_head // KV_HEADS, row_head % KV_HEADS
    start = tl.load(Start + row).to(tl.int32)
    end = tl.minimum(tl.load(Position + row * POS_STRIDE).to(tl.int32) + 1, CAPACITY)
    end = tl.where(tl.load(Finished + row), start, end)
    tiles = tl.cdiv(tl.maximum(end - start, 0), BLOCK_T)
    split_tiles = tl.cdiv(tiles, SPLITS)
    first = start + split * split_tiles * BLOCK_T
    last = tl.minimum(first + split_tiles * BLOCK_T, end)
    group = tl.arange(0, 16)
    d0 = tl.arange(0, 64)
    d1 = 64 + tl.arange(0, 32)
    head = kv_head * GROUP + group
    output_row = row * HEADS + head
    active_head = group < GROUP

    if first >= last:
        if SPLITS == 1:
            tl.store(Out + output_row[:, None] * 96 + d0[None, :], tl.zeros((16, 64), dtype=Out.dtype.element_ty), active_head[:, None])
            tl.store(Out + output_row[:, None] * 96 + d1[None, :], tl.zeros((16, 32), dtype=Out.dtype.element_ty), active_head[:, None])
        else:
            part = output_row * SPLITS + split
            tl.store(Partial + part[:, None] * 96 + d0[None, :], tl.zeros((16, 64), dtype=tl.float32), active_head[:, None])
            tl.store(Partial + part[:, None] * 96 + d1[None, :], tl.zeros((16, 32), dtype=tl.float32), active_head[:, None])
            tl.store(Stats + part * 2, tl.full((16,), -1.0e30, tl.float32), active_head)
            tl.store(Stats + part * 2 + 1, tl.zeros((16,), tl.float32), active_head)
        return

    q_row = Q + row * QB + head[:, None] * QH
    q0 = tl.load(q_row + d0[None, :], active_head[:, None], other=0)
    q1 = tl.load(q_row + d1[None, :], active_head[:, None], other=0)
    inv_sqrt_d_log2e: tl.constexpr = 1.4426950408889634 / (96.0 ** 0.5)
    maximum = tl.full((16,), -1.0e30, tl.float32)
    denominator = tl.full((16,), 0.0, tl.float32)
    num0 = tl.full((16, 64), 0.0, tl.float32)
    num1 = tl.full((16, 32), 0.0, tl.float32)

    sb0 = tl.arange(0, 2)
    k_base = K.to(tl.pointer_type(tl.uint8)) + row * KB + kv_head * KH
    v_base = V.to(tl.pointer_type(tl.uint8)) + row * VB + kv_head * VH
    s_base = ((row * CAPACITY) * KV_HEADS + kv_head) * 3
    s_t_stride: tl.constexpr = KV_HEADS * 3

    for offset in range(first, last, BLOCK_T):
        pos = offset + tl.arange(0, BLOCK_T)
        valid_t = pos < last
        k_ptrs = k_base + pos[:, None] * KT
        s_off = s_base + pos * s_t_stride
        k0_raw = tl.load(k_ptrs + d0[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        k1_raw = tl.load(k_ptrs + d1[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        ks0 = _ue8m0_to_fp32(tl.load(KS + s_off[:, None] + sb0[None, :], valid_t[:, None], other=127))
        ks2 = _ue8m0_to_fp32(tl.load(KS + s_off + 2, valid_t, other=127))
        k0 = (k0_raw.to(tl.float32).reshape((BLOCK_T, 2, 32)) * ks0[:, :, None]).reshape((BLOCK_T, 64)).to(q0.dtype)
        k1 = (k1_raw.to(tl.float32) * ks2[:, None]).to(q1.dtype)
        score = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * inv_sqrt_d_log2e
        score = tl.where(valid_t[None, :], score, -1.0e30)
        new_maximum = tl.maximum(maximum, tl.max(score, axis=1))
        correction = tl.exp2(maximum - new_maximum)
        p = tl.exp2(score - new_maximum[:, None]).to(q0.dtype)

        v_ptrs = v_base + pos[:, None] * VT
        v0_raw = tl.load(v_ptrs + d0[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        v1_raw = tl.load(v_ptrs + d1[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        vs0 = _ue8m0_to_fp32(tl.load(VS + s_off[:, None] + sb0[None, :], valid_t[:, None], other=127))
        vs2 = _ue8m0_to_fp32(tl.load(VS + s_off + 2, valid_t, other=127))
        v0 = (v0_raw.to(tl.float32).reshape((BLOCK_T, 2, 32)) * vs0[:, :, None]).reshape((BLOCK_T, 64)).to(q0.dtype)
        v1 = (v1_raw.to(tl.float32) * vs2[:, None]).to(q1.dtype)
        num0 = tl.dot(p, v0, num0 * correction[:, None])
        num1 = tl.dot(p, v1, num1 * correction[:, None])
        denominator = denominator * correction + tl.sum(p.to(tl.float32), axis=1)
        maximum = new_maximum

    if SPLITS == 1:
        inv_den = 1.0 / tl.where(denominator > 0, denominator, 1.0)
        tl.store(Out + output_row[:, None] * 96 + d0[None, :], num0 * inv_den[:, None], active_head[:, None])
        tl.store(Out + output_row[:, None] * 96 + d1[None, :], num1 * inv_den[:, None], active_head[:, None])
    else:
        part = output_row * SPLITS + split
        tl.store(Partial + part[:, None] * 96 + d0[None, :], num0, active_head[:, None])
        tl.store(Partial + part[:, None] * 96 + d1[None, :], num1, active_head[:, None])
        tl.store(Stats + part * 2, maximum, active_head)
        tl.store(Stats + part * 2 + 1, denominator, active_head)


@triton.jit
def _paged_decode_d96(
    Q, K, V, KS, VS, BlockTable, Start, Position, Finished, Out, Partial, Stats,
    QB: tl.constexpr, QH: tl.constexpr,
    KP: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    BT_STRIDE: tl.constexpr, POS_STRIDE: tl.constexpr,
    KV_HEADS: tl.constexpr, GROUP: tl.constexpr, HEADS: tl.constexpr,
    CAPACITY: tl.constexpr, SPLITS: tl.constexpr,
):
    """Paged (PAGE_SIZE=64) unpadded DIM=96 MXFP8 decode (1 page lookup per 64-token tile)."""
    row_head = tl.program_id(0)
    split = tl.program_id(1)
    row, kv_head = row_head // KV_HEADS, row_head % KV_HEADS
    start = tl.load(Start + row).to(tl.int32)
    end = tl.minimum(tl.load(Position + row * POS_STRIDE).to(tl.int32) + 1, CAPACITY)
    end = tl.where(tl.load(Finished + row), start, end)
    first_live_page = start // 64
    last_live_page = tl.cdiv(tl.maximum(end, 0), 64)
    n_pages = tl.maximum(last_live_page - first_live_page, 0)
    split_pages = tl.cdiv(n_pages, SPLITS)
    first_p = first_live_page + split * split_pages
    last_p = tl.minimum(first_p + split_pages, last_live_page)

    group = tl.arange(0, 16)
    d0 = tl.arange(0, 64)
    d1 = 64 + tl.arange(0, 32)
    head = kv_head * GROUP + group
    output_row = row * HEADS + head
    active_head = group < GROUP

    if first_p >= last_p or start >= end:
        if SPLITS == 1:
            tl.store(Out + output_row[:, None] * 96 + d0[None, :], tl.zeros((16, 64), dtype=Out.dtype.element_ty), active_head[:, None])
            tl.store(Out + output_row[:, None] * 96 + d1[None, :], tl.zeros((16, 32), dtype=Out.dtype.element_ty), active_head[:, None])
        else:
            part = output_row * SPLITS + split
            tl.store(Partial + part[:, None] * 96 + d0[None, :], tl.zeros((16, 64), dtype=tl.float32), active_head[:, None])
            tl.store(Partial + part[:, None] * 96 + d1[None, :], tl.zeros((16, 32), dtype=tl.float32), active_head[:, None])
            tl.store(Stats + part * 2, tl.full((16,), -1.0e30, tl.float32), active_head)
            tl.store(Stats + part * 2 + 1, tl.zeros((16,), tl.float32), active_head)
        return

    q_row = Q + row * QB + head[:, None] * QH
    q0 = tl.load(q_row + d0[None, :], active_head[:, None], other=0)
    q1 = tl.load(q_row + d1[None, :], active_head[:, None], other=0)
    inv_sqrt_d_log2e: tl.constexpr = 1.4426950408889634 / (96.0 ** 0.5)
    maximum = tl.full((16,), -1.0e30, tl.float32)
    denominator = tl.full((16,), 0.0, tl.float32)
    num0 = tl.full((16, 64), 0.0, tl.float32)
    num1 = tl.full((16, 32), 0.0, tl.float32)

    sb0 = tl.arange(0, 2)
    t_off = tl.arange(0, 64)
    k_u8 = K.to(tl.pointer_type(tl.uint8)) + kv_head * KH
    v_u8 = V.to(tl.pointer_type(tl.uint8)) + kv_head * VH
    bt_row = BlockTable + row * BT_STRIDE
    s_t_stride: tl.constexpr = KV_HEADS * 3
    s_p_stride: tl.constexpr = 64 * KV_HEADS * 3
    s_h_off: tl.constexpr = 3

    for p_idx in range(first_p, last_p):
        phys_p = tl.load(bt_row + p_idx).to(tl.int32)
        pos = p_idx * 64 + t_off
        valid_t = (pos >= start) & (pos < end)
        k_ptrs = k_u8 + phys_p * KP + t_off[:, None] * KT
        s_off = phys_p * s_p_stride + t_off * s_t_stride + kv_head * s_h_off
        k0_raw = tl.load(k_ptrs + d0[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        k1_raw = tl.load(k_ptrs + d1[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        ks0 = _ue8m0_to_fp32(tl.load(KS + s_off[:, None] + sb0[None, :], valid_t[:, None], other=127))
        ks2 = _ue8m0_to_fp32(tl.load(KS + s_off + 2, valid_t, other=127))
        k0 = (k0_raw.to(tl.float32).reshape((64, 2, 32)) * ks0[:, :, None]).reshape((64, 64)).to(q0.dtype)
        k1 = (k1_raw.to(tl.float32) * ks2[:, None]).to(q1.dtype)
        score = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * inv_sqrt_d_log2e
        score = tl.where(valid_t[None, :], score, -1.0e30)
        new_maximum = tl.maximum(maximum, tl.max(score, axis=1))
        correction = tl.exp2(maximum - new_maximum)
        p = tl.exp2(score - new_maximum[:, None]).to(q0.dtype)

        v_ptrs = v_u8 + phys_p * VP + t_off[:, None] * VT
        v0_raw = tl.load(v_ptrs + d0[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        v1_raw = tl.load(v_ptrs + d1[None, :], valid_t[:, None], other=0).to(tl.float8e4nv, bitcast=True)
        vs0 = _ue8m0_to_fp32(tl.load(VS + s_off[:, None] + sb0[None, :], valid_t[:, None], other=127))
        vs2 = _ue8m0_to_fp32(tl.load(VS + s_off + 2, valid_t, other=127))
        v0 = (v0_raw.to(tl.float32).reshape((64, 2, 32)) * vs0[:, :, None]).reshape((64, 64)).to(q0.dtype)
        v1 = (v1_raw.to(tl.float32) * vs2[:, None]).to(q1.dtype)
        num0 = tl.dot(p, v0, num0 * correction[:, None])
        num1 = tl.dot(p, v1, num1 * correction[:, None])
        denominator = denominator * correction + tl.sum(p.to(tl.float32), axis=1)
        maximum = new_maximum

    if SPLITS == 1:
        inv_den = 1.0 / tl.where(denominator > 0, denominator, 1.0)
        tl.store(Out + output_row[:, None] * 96 + d0[None, :], num0 * inv_den[:, None], active_head[:, None])
        tl.store(Out + output_row[:, None] * 96 + d1[None, :], num1 * inv_den[:, None], active_head[:, None])
    else:
        part = output_row * SPLITS + split
        tl.store(Partial + part[:, None] * 96 + d0[None, :], num0, active_head[:, None])
        tl.store(Partial + part[:, None] * 96 + d1[None, :], num1, active_head[:, None])
        tl.store(Stats + part * 2, maximum, active_head)
        tl.store(Stats + part * 2 + 1, denominator, active_head)


@triton.jit
def _paged_decode(
    Q, K, V, KS, VS, BlockTable, Start, Position, Finished, Out, Partial, Stats,
    QB: tl.constexpr, QH: tl.constexpr,
    KP: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    BT_STRIDE: tl.constexpr, POS_STRIDE: tl.constexpr,
    KV_HEADS: tl.constexpr, GROUP: tl.constexpr, HEADS: tl.constexpr,
    DIM: tl.constexpr, CAPACITY: tl.constexpr, SPLITS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """General paged (PAGE_SIZE=64) MXFP8 decode for any DIM divisible by 32."""
    row_head = tl.program_id(0)
    split = tl.program_id(1)
    row, kv_head = row_head // KV_HEADS, row_head % KV_HEADS
    start = tl.load(Start + row).to(tl.int32)
    end = tl.minimum(tl.load(Position + row * POS_STRIDE).to(tl.int32) + 1, CAPACITY)
    end = tl.where(tl.load(Finished + row), start, end)
    first_live_page = start // 64
    last_live_page = tl.cdiv(tl.maximum(end, 0), 64)
    n_pages = tl.maximum(last_live_page - first_live_page, 0)
    split_pages = tl.cdiv(n_pages, SPLITS)
    first_p = first_live_page + split * split_pages
    last_p = tl.minimum(first_p + split_pages, last_live_page)

    group = tl.arange(0, 16)
    d = tl.arange(0, BLOCK_D)
    head = kv_head * GROUP + group
    output_row = row * HEADS + head
    active_head = group < GROUP

    if first_p >= last_p or start >= end:
        if SPLITS == 1:
            tl.store(
                Out + output_row[:, None] * DIM + d[None, :],
                tl.zeros((16, BLOCK_D), dtype=Out.dtype.element_ty),
                active_head[:, None] & (d[None, :] < DIM),
            )
        else:
            part = output_row * SPLITS + split
            tl.store(
                Partial + part[:, None] * DIM + d[None, :],
                tl.zeros((16, BLOCK_D), dtype=tl.float32),
                active_head[:, None] & (d[None, :] < DIM),
            )
            tl.store(Stats + part * 2, tl.full((16,), -1.0e30, tl.float32), active_head)
            tl.store(Stats + part * 2 + 1, tl.zeros((16,), tl.float32), active_head)
        return

    q = tl.load(
        Q + row * QB + head[:, None] * QH + d[None, :],
        active_head[:, None] & (d[None, :] < DIM),
        other=0,
    )
    inv_sqrt_d_log2e: tl.constexpr = 1.4426950408889634 / (DIM ** 0.5)
    maximum = tl.full((16,), -1.0e30, tl.float32)
    denominator = tl.full((16,), 0.0, tl.float32)
    numerator = tl.full((16, BLOCK_D), 0.0, tl.float32)

    S_GROUPS: tl.constexpr = BLOCK_D // 32
    NUM_S: tl.constexpr = DIM // 32
    sb = tl.arange(0, S_GROUPS)
    t_off = tl.arange(0, 64)
    k_u8 = K.to(tl.pointer_type(tl.uint8)) + kv_head * KH
    v_u8 = V.to(tl.pointer_type(tl.uint8)) + kv_head * VH
    bt_row = BlockTable + row * BT_STRIDE
    s_t_stride: tl.constexpr = KV_HEADS * NUM_S
    s_p_stride: tl.constexpr = 64 * KV_HEADS * NUM_S

    for p_idx in range(first_p, last_p):
        phys_p = tl.load(bt_row + p_idx).to(tl.int32)
        pos = p_idx * 64 + t_off
        valid_t = (pos >= start) & (pos < end)
        valid = valid_t[:, None] & (d[None, :] < DIM)
        k_raw = tl.load(k_u8 + phys_p * KP + t_off[:, None] * KT + d[None, :], valid, other=0).to(tl.float8e4nv, bitcast=True)
        s_valid = valid_t[:, None] & (sb[None, :] < NUM_S)
        s_off = phys_p * s_p_stride + t_off[:, None] * s_t_stride + kv_head * NUM_S + sb[None, :]
        ks = _ue8m0_to_fp32(tl.load(KS + s_off, s_valid, other=127))
        k = (k_raw.to(tl.float32).reshape((64, S_GROUPS, 32)) * ks[:, :, None]).reshape((64, BLOCK_D)).to(q.dtype)
        score = tl.dot(q, tl.trans(k)) * inv_sqrt_d_log2e
        score = tl.where(valid_t[None, :], score, -1.0e30)
        new_maximum = tl.maximum(maximum, tl.max(score, axis=1))
        correction = tl.exp2(maximum - new_maximum)
        p = tl.exp2(score - new_maximum[:, None])

        v_raw = tl.load(v_u8 + phys_p * VP + t_off[:, None] * VT + d[None, :], valid, other=0).to(tl.float8e4nv, bitcast=True)
        vs = _ue8m0_to_fp32(tl.load(VS + s_off, s_valid, other=127))
        v = (v_raw.to(tl.float32).reshape((64, S_GROUPS, 32)) * vs[:, :, None]).reshape((64, BLOCK_D)).to(q.dtype)
        numerator = tl.dot(p.to(v.dtype), v, numerator * correction[:, None])
        denominator = denominator * correction + tl.sum(p, axis=1)
        maximum = new_maximum

    if SPLITS == 1:
        y = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
        tl.store(Out + output_row[:, None] * DIM + d[None, :], y, active_head[:, None] & (d[None, :] < DIM))
    else:
        part = output_row * SPLITS + split
        tl.store(Partial + part[:, None] * DIM + d[None, :], numerator, active_head[:, None] & (d[None, :] < DIM))
        tl.store(Stats + part * 2, maximum, active_head)
        tl.store(Stats + part * 2 + 1, denominator, active_head)


def static_gqa_attention(q, k, v, ks, vs, pad_starts, positions, finished):
    """Q is [B, 1, Hq, D], K/V are [B, capacity, Hkv, D]."""
    batch, _, heads, dim = q.shape
    _, capacity, kv_heads, _ = k.shape
    group = heads // kv_heads
    block_d = triton.next_power_of_2(dim)
    block_t = 64
    if batch * kv_heads >= 64:
        splits = 1
    else:
        splits = min(
            16,
            triton.next_power_of_2(triton.cdiv(128, batch * kv_heads)),
            triton.next_power_of_2(triton.cdiv(capacity, block_t)),
        )
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    partial = stats = out
    if splits > 1:
        partial = torch.empty((batch, heads, splits, dim), device=q.device, dtype=torch.float32)
        stats = torch.empty((batch, heads, splits, 2), device=q.device, dtype=torch.float32)
    position_stride = positions.stride(0) if positions.ndim == 2 and positions.shape[0] > 1 else 0
    if splits == 1 and 64 <= batch * kv_heads < 160:
        num_warps, num_stages = 8, 3
    else:
        num_warps, num_stages = 4, 2
    if dim == 96:
        _decode_d96[(batch * kv_heads, splits)](
            q, k, v, ks, vs, pad_starts, positions, finished, out, partial, stats,
            q.stride(0), q.stride(2), *k.stride()[:3], *v.stride()[:3],
            position_stride, kv_heads, group, heads, capacity, splits, block_t,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _decode[(batch * kv_heads, splits)](
            q, k, v, ks, vs, pad_starts, positions, finished, out, partial, stats,
            q.stride(0), q.stride(2), *k.stride()[:3], *v.stride()[:3],
            position_stride, kv_heads, group, heads, dim, capacity, splits, block_d, block_t,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if splits > 1:
        _merge[(batch * heads,)](partial, stats, out, splits, dim, block_d, num_warps=4)
    return out


def paged_gqa_attention(q, k, v, ks, vs, block_table, pad_starts, positions, finished, capacity: int):
    """Paged (PAGE_SIZE=64) GQA decode: Q [B, 1, Hq, D], K/V [num_pages, 64, Hkv, D]."""
    batch, _, heads, dim = q.shape
    _, page_size, kv_heads, _ = k.shape
    assert page_size == PAGED_KV_BLOCK_SIZE
    group = heads // kv_heads
    block_d = triton.next_power_of_2(dim)
    if batch * kv_heads >= 64:
        splits = 1
    else:
        splits = min(
            16,
            triton.next_power_of_2(triton.cdiv(128, batch * kv_heads)),
            triton.next_power_of_2(triton.cdiv(capacity, page_size)),
        )
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    partial = stats = out
    if splits > 1:
        partial = torch.empty((batch, heads, splits, dim), device=q.device, dtype=torch.float32)
        stats = torch.empty((batch, heads, splits, 2), device=q.device, dtype=torch.float32)
    position_stride = positions.stride(0) if positions.ndim == 2 and positions.shape[0] > 1 else 0
    if splits == 1 and 64 <= batch * kv_heads < 160:
        num_warps, num_stages = 8, 3
    else:
        num_warps, num_stages = 4, 2
    if dim == 96:
        _paged_decode_d96[(batch * kv_heads, splits)](
            q, k, v, ks, vs, block_table, pad_starts, positions, finished, out, partial, stats,
            q.stride(0), q.stride(2), *k.stride()[:3], *v.stride()[:3],
            block_table.stride(0), position_stride, kv_heads, group, heads, capacity, splits,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _paged_decode[(batch * kv_heads, splits)](
            q, k, v, ks, vs, block_table, pad_starts, positions, finished, out, partial, stats,
            q.stride(0), q.stride(2), *k.stride()[:3], *v.stride()[:3],
            block_table.stride(0), position_stride, kv_heads, group, heads, dim, capacity, splits, block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if splits > 1:
        _merge[(batch * heads,)](partial, stats, out, splits, dim, block_d, num_warps=4)
    return out


@triton.jit
def _store_kv(
    K, V, Position, QK, QV, KS, VS,
    B: tl.constexpr, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr, CAP: tl.constexpr,
    KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    PB: tl.constexpr, PT: tl.constexpr, ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    batch, token, head = row // (N * H), row // H % N, row % H
    dim = tl.arange(0, BLOCK_D)
    valid = (row[:, None] < B * N * H) & (dim[None, :] < D)
    position = tl.load(Position + batch * PB + token * PT, row < B * N * H, 0)
    if tl.program_id(1) == 0:
        x = tl.load(K + (batch * KB + token * KT + head * KH)[:, None] + dim[None, :], valid, 0)
        output, scales = QK, KS
    else:
        x = tl.load(V + (batch * VB + token * VT + head * VH)[:, None] + dim[None, :], valid, 0)
        output, scales = QV, VS
    blocks = x.to(tl.float32).reshape((ROWS, BLOCK_D // 32, 32))
    exponent, inverse = scale_exponent(tl.max(tl.abs(blocks), 2), 448.0)
    scaled = (blocks * inverse[:, :, None]).reshape((ROWS, BLOCK_D))
    value = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    slot = (batch * CAP + position) * H + head
    tl.store(output + slot[:, None] * D + dim[None, :], value, valid)
    block = tl.arange(0, BLOCK_D // 32)
    tl.store(
        scales + slot[:, None] * (D // 32) + block[None, :],
        exponent,
        (row[:, None] < B * N * H) & (block[None, :] < D // 32),
    )


class MXFP8Layer(StaticKVCacheLayer):
    __slots__ = ("key_scale", "value_scale")

    def __init__(self, batch, capacity, heads, dim, device, rows, start, finished):
        shape = (batch, capacity, heads, dim)
        scales = (batch, capacity, heads, dim // 32)
        super().__init__(
            torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
            rows,
            self.attention,
            start,
            finished,
        )
        self.key_scale = torch.empty(scales, dtype=torch.uint8, device=device)
        self.value_scale = torch.empty_like(self.key_scale)

    def append(self, keys, values, positions):
        batch, tokens, heads, dim = keys.shape
        if keys.stride(-1) != 1 or values.stride(-1) != 1:
            raise ValueError("MXFP8 KV requires contiguous head dimensions")
        pb, pt = positions.stride() if positions.ndim == 2 else (0, positions.stride(0))
        if positions.ndim == 2 and positions.shape[0] == 1:
            pb = 0
        _store_kv[(triton.cdiv(batch * tokens * heads, 16), 2)](
            keys, values, positions, self.key, self.value, self.key_scale, self.value_scale,
            batch, tokens, heads, dim, self.key.shape[1], *keys.stride()[:3],
            *values.stride()[:3], pb, pt, 16, triton.next_power_of_2(dim), num_warps=4,
        )
        return self.key, self.value

    def attention(self, q, k, v, pad_starts, positions, finished):
        return static_gqa_attention(q, k, v, self.key_scale, self.value_scale, pad_starts, positions, finished)

    def slice_view(self, start_row: int, end_row: int, rows, start, finished):
        """Zero-copy view of rows [start_row:end_row] for continuous-batching slot prefill."""
        view = object.__new__(MXFP8Layer)
        StaticKVCacheLayer.__init__(
            view,
            self.key[start_row:end_row],
            self.value[start_row:end_row],
            rows,
            view.attention,
            start,
            finished,
        )
        view.key_scale = self.key_scale[start_row:end_row]
        view.value_scale = self.value_scale[start_row:end_row]
        return view


class MXFP8Cache(StaticKVCache):
    def __init__(self, capacity, specs, device, batch):
        if not all(dim % 32 == 0 for _, dim in specs):
            raise ValueError("MXFP8 KV requires head dimensions divisible by 32")
        self.batch_size = batch
        self.max_cache_len = capacity
        self.key_positions = torch.arange(capacity, device=device)
        self.pad_starts = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.finished = torch.zeros(batch, dtype=torch.bool, device=device)
        rows = torch.arange(batch, device=device).view(batch, 1)
        self.layers = [
            MXFP8Layer(batch, capacity, heads, dim, device, rows, self.pad_starts, self.finished)
            for heads, dim in specs
        ]
        self.decode_attention = self.layers[0].decode_attention
        self._mark_static()
        for layer in self.layers:
            torch._dynamo.mark_static_address(layer.key_scale)
            torch._dynamo.mark_static_address(layer.value_scale)

    def copy_prefix_from(self, previous, length):
        super().copy_prefix_from(previous, length)
        for layer, old in zip(self.layers, previous.layers):
            layer.key_scale[:, :length].copy_(old.key_scale[:, :length])
            layer.value_scale[:, :length].copy_(old.value_scale[:, :length])

    def slot_view(self, start_row: int, end_row: int | None = None):
        """Zero-copy StaticKVCache view targeting rows [start_row:end_row] for in-flight prefill."""
        if end_row is None:
            end_row = start_row + 1
        k = end_row - start_row
        view = object.__new__(MXFP8Cache)
        view.batch_size = k
        view.max_cache_len = self.max_cache_len
        view.key_positions = self.key_positions
        view.pad_starts = self.pad_starts[start_row:end_row]
        view.finished = self.finished[start_row:end_row]
        rows = torch.arange(k, device=self.key_positions.device).view(k, 1)
        view.layers = [
            layer.slice_view(start_row, end_row, rows, view.pad_starts, view.finished)
            for layer in self.layers
        ]
        view.decode_attention = view.layers[0].decode_attention
        return view


@triton.jit
def _store_kv_paged(
    K, V, Position, BlockTable, Finished, QK, QV, KS, VS,
    B: tl.constexpr, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    PAGE_SIZE: tl.constexpr, BT_STRIDE: tl.constexpr,
    KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    PB: tl.constexpr, PT: tl.constexpr, HAS_FINISHED: tl.constexpr,
    ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    in_bounds = row < B * N * H
    batch, token, head = row // (N * H), row // H % N, row % H
    if HAS_FINISHED:
        fin = tl.load(Finished + batch, in_bounds, True)
        active = in_bounds & (~fin)
    else:
        active = in_bounds
    dim = tl.arange(0, BLOCK_D)
    valid = active[:, None] & (dim[None, :] < D)
    position = tl.load(Position + batch * PB + token * PT, active, 0).to(tl.int32)
    page_idx = position // PAGE_SIZE
    page_off = position % PAGE_SIZE
    phys_page = tl.load(BlockTable + batch * BT_STRIDE + page_idx, active, 0).to(tl.int32)
    if tl.program_id(1) == 0:
        x = tl.load(K + (batch * KB + token * KT + head * KH)[:, None] + dim[None, :], valid, 0)
        output, scales = QK, KS
    else:
        x = tl.load(V + (batch * VB + token * VT + head * VH)[:, None] + dim[None, :], valid, 0)
        output, scales = QV, VS
    blocks = x.to(tl.float32).reshape((ROWS, BLOCK_D // 32, 32))
    exponent, inverse = scale_exponent(tl.max(tl.abs(blocks), 2), 448.0)
    scaled = (blocks * inverse[:, :, None]).reshape((ROWS, BLOCK_D))
    value = tl.minimum(tl.maximum(scaled, -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    slot = (phys_page * PAGE_SIZE + page_off) * H + head
    tl.store(output + slot[:, None] * D + dim[None, :], value, valid)
    block = tl.arange(0, BLOCK_D // 32)
    tl.store(
        scales + slot[:, None] * (D // 32) + block[None, :],
        exponent,
        active[:, None] & (block[None, :] < D // 32),
    )


class PagedMXFP8Layer(StaticKVCacheLayer):
    """Paged (PAGE_SIZE=64) MXFP8 E4M3 KV layer backed by a shared physical page pool."""

    __slots__ = ("key_scale", "value_scale", "block_table", "page_size", "max_cache_len")

    def __init__(self, num_pages: int, capacity: int, heads: int, dim: int, device,
                 rows, start, finished, block_table: torch.Tensor):
        shape = (num_pages, PAGED_KV_BLOCK_SIZE, heads, dim)
        scales = (num_pages, PAGED_KV_BLOCK_SIZE, heads, dim // 32)
        super().__init__(
            torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
            rows,
            self.attention,
            start,
            finished,
        )
        self.key_scale = torch.empty(scales, dtype=torch.uint8, device=device)
        self.value_scale = torch.empty_like(self.key_scale)
        self.block_table = block_table
        self.page_size = PAGED_KV_BLOCK_SIZE
        self.max_cache_len = capacity

    def append(self, keys, values, positions):
        batch, tokens, heads, dim = keys.shape
        if keys.stride(-1) != 1 or values.stride(-1) != 1:
            raise ValueError("Paged MXFP8 KV requires contiguous head dimensions")
        pb, pt = positions.stride() if positions.ndim == 2 else (0, positions.stride(0))
        if positions.ndim == 2 and positions.shape[0] == 1:
            pb = 0
        has_fin = self.finished is not None
        fin_buf = self.finished if has_fin else self.key
        _store_kv_paged[(triton.cdiv(batch * tokens * heads, 16), 2)](
            keys, values, positions, self.block_table, fin_buf,
            self.key, self.value, self.key_scale, self.value_scale,
            batch, tokens, heads, dim, self.page_size, self.block_table.stride(0),
            *keys.stride()[:3], *values.stride()[:3], pb, pt, has_fin,
            16, triton.next_power_of_2(dim), num_warps=4,
        )
        return self.key, self.value

    def attention(self, q, k, v, pad_starts, positions, finished):
        return paged_gqa_attention(
            q, k, v, self.key_scale, self.value_scale,
            self.block_table, pad_starts, positions, finished, self.max_cache_len,
        )

    def slice_view(self, start_row: int, end_row: int, rows, start, finished, block_table_slice):
        """Zero-copy view sharing the physical page pool with a sliced block table."""
        view = object.__new__(PagedMXFP8Layer)
        StaticKVCacheLayer.__init__(
            view, self.key, self.value, rows, view.attention, start, finished,
        )
        view.key_scale = self.key_scale
        view.value_scale = self.value_scale
        view.block_table = block_table_slice
        view.page_size = self.page_size
        view.max_cache_len = self.max_cache_len
        return view


class PagedMXFP8Cache(StaticKVCache):
    """Fixed-slot, dynamically-paged MXFP8 KV cache (`PAGE_SIZE=64`) for high-batch continuous decode."""

    def __init__(self, num_pages: int, capacity: int, specs, device, batch: int):
        if not all(dim % 32 == 0 for _, dim in specs):
            raise ValueError("Paged MXFP8 KV requires head dimensions divisible by 32")
        self.batch_size = batch
        self.num_pages = num_pages
        self.page_size = PAGED_KV_BLOCK_SIZE
        self.max_cache_len = capacity
        self.max_pages_per_seq = math.ceil(capacity / PAGED_KV_BLOCK_SIZE)
        self.key_positions = torch.arange(capacity, device=device)
        self.pad_starts = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.finished = torch.zeros(batch, dtype=torch.bool, device=device)
        self.block_table = torch.zeros((batch, self.max_pages_per_seq), dtype=torch.int32, device=device)
        rows = torch.arange(batch, device=device).view(batch, 1)
        self.layers = [
            PagedMXFP8Layer(
                num_pages, capacity, heads, dim, device, rows,
                self.pad_starts, self.finished, self.block_table,
            )
            for heads, dim in specs
        ]
        self.decode_attention = self.layers[0].decode_attention
        self._mark_static()
        torch._dynamo.mark_static_address(self.block_table)
        torch._dynamo.mark_static_address(self.finished)
        for layer in self.layers:
            torch._dynamo.mark_static_address(layer.key_scale)
            torch._dynamo.mark_static_address(layer.value_scale)

    def slot_view(self, start_row: int, end_row: int | None = None):
        if end_row is None:
            end_row = start_row + 1
        k = end_row - start_row
        view = object.__new__(PagedMXFP8Cache)
        view.batch_size = k
        view.num_pages = self.num_pages
        view.page_size = self.page_size
        view.max_cache_len = self.max_cache_len
        view.max_pages_per_seq = self.max_pages_per_seq
        view.key_positions = self.key_positions
        view.pad_starts = self.pad_starts[start_row:end_row]
        view.finished = self.finished[start_row:end_row]
        view.block_table = self.block_table[start_row:end_row]
        rows = torch.arange(k, device=self.key_positions.device).view(k, 1)
        view.layers = [
            layer.slice_view(start_row, end_row, rows, view.pad_starts, view.finished, view.block_table)
            for layer in self.layers
        ]
        view.decode_attention = view.layers[0].decode_attention
        return view


class PagedMXFP8State(DecodeState):
    def __init__(self, num_pages: int, capacity: int, specs, device, batch: int):
        self.batch_size = batch
        self.cache = PagedMXFP8Cache(num_pages, capacity, specs, device, batch)
        self.step_ids = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.step_position = torch.zeros_like(self.step_ids)
        self.graph = None
        self.capture_failed = False


class MXFP8State(DecodeState):
    def __init__(self, capacity, specs, device, batch):
        self.batch_size = batch
        self.cache = MXFP8Cache(capacity, specs, device, batch)
        self.step_ids = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.step_position = torch.zeros_like(self.step_ids)
        self.graph = None
        self.capture_failed = False


def install(model, boundary: int, context: int | None = None, *, free_ratio: float = 0.90, verbose: bool = True):
    """Install MXFP8 static KV cache on `model` with reusable state & clear handle."""
    if context is None:
        context = boundary
    specs = layer_specs(model)
    allocated: dict[tuple[int, int], MXFP8State] = {}

    def state_for(
        ids, attention_mask, new_tokens, *, use_cache, early_exit, kwargs,
        pad_starts=None, raise_on_memory=False,
    ):
        batch, width = ids.shape
        if not use_cache or early_exit or kwargs or ids.device.type != "cuda":
            raise ValueError("MXFP8 cache requires standard cached CUDA decoding")
        capacity = boundary if width + new_tokens <= boundary else context
        if width + new_tokens > capacity:
            raise ValueError(f"Request {width}+{new_tokens} exceeds MXFP8 KV capacity {capacity}")
        if pad_starts is None:
            pad_starts, left_padded = left_pad_starts(attention_mask)
            if not left_padded:
                raise ValueError("Expected left-padded prompts")
        key = (batch, capacity)
        if key not in allocated:
            # Drop stale batch-size states only if we need room or another batch was active
            if allocated and next(iter(allocated))[0] != batch:
                allocated.clear()
                torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(ids.device)
            needed = 2 * batch * capacity * sum(heads * (dim + dim // 32) for heads, dim in specs)
            if needed > free * free_ratio:
                allocated.clear()
                gc.collect()
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(ids.device)
            if needed > free * free_ratio:
                raise MemoryError(f"MXFP8 KV needs {needed} bytes with {free} bytes free")
            allocated[key] = MXFP8State(capacity, specs, ids.device, batch)
            if verbose:
                print(f"[MXFP8 KV] batch={batch}, capacity={capacity}, storage_bytes={needed}", flush=True)
        state = allocated[key]
        state.cache.pad_starts.copy_(pad_starts)
        return state

    def clear_cache():
        allocated.clear()

    model._decode_state_for = state_for
    model._mxfp8_clear = clear_cache
    model._mxfp8_allocated = allocated
    model._static_cache_ok = True
    model._static_cache_decode_headroom = context
    return clear_cache


def _capture_greedy_step(model, cache, step_ids, step_position, last_tok, eos_t, max_pos_t: int):
    """Capture `forward + argmax + finished + step_ids/step_position update` into ONE CUDA graph."""
    if not torch.cuda.is_available() or not model._decode_is_capturable():
        return None
    forward_kwargs = {"logits_to_keep": 1}

    def run_step():
        outputs = model.forward(
            step_ids, None, cache, use_cache=True,
            position_ids=step_position, **forward_kwargs,
        )
        next_tok = torch.argmax(outputs.logits[:, -1, :], dim=-1)
        last_tok.copy_(next_tok)
        next_pos = step_position[:, 0] + 1
        hit_done = next_tok.eq(eos_t) | next_pos.ge(max_pos_t)
        cache.finished.bitwise_or_(hit_done)
        step_ids[:, 0].copy_(next_tok)
        step_position[:, 0].copy_(next_pos.clamp(max=max_pos_t))

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(2):
            step_ids.zero_()
            step_position.zero_()
            cache.finished.zero_()
            run_step()
    torch.cuda.current_stream().wait_stream(side_stream)

    step_ids.zero_()
    step_position.zero_()
    cache.finished.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()
    return graph


@torch.inference_mode()
def generate_continuous_greedy(
    model,
    tokenizer,
    jobs: list[dict],
    *,
    context: int,
    batch_size: int,
    check_interval: int = 16,
    paged: bool = True,
    verbose: bool = True,
):
    """Continuous-batching greedy (T=0) decode on a CUDA-graphed MXFP8 slot pool.

    When `paged=True` (default), backs the `B` slots with a dynamically-allocated
    `PAGE_SIZE=64` MXFP8 physical page pool (`PagedMXFP8Cache`), allowing 2x+ higher
    concurrency (`B=96..128`) in the same VRAM with deadlock-free admission throttling
    and worst-case shortest-slot preemption. Also captures `argmax`, EOS/cap check,
    and `step_ids`/`step_position` updates directly inside the CUDA decode graph.

    Yields `(job, response_text, generated_token_count, token_budget)` as each job finishes.
    """
    if not jobs:
        return
    device = next(model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("generate_continuous_greedy requires tokenizer.eos_token_id")
    specs = layer_specs(model)
    B = min(batch_size, len(jobs))

    # Pre-tokenize all prompts on CPU and verify context bounds up front.
    items: list[tuple[dict, list[int]]] = []
    for job in jobs:
        ids = tokenizer(job["text"], truncation=False)["input_ids"]
        if not 0 < len(ids) < context:
            raise ValueError(f"Job {job.get('task_id')} has {len(ids)} prompt tokens >= {context}")
        items.append((job, ids))
    # Launch longer prompts first (LPT tail minimization so the final wave has minimal skew).
    items.sort(key=lambda item: len(item[1]), reverse=True)
    queue: deque[tuple[dict, list[int]]] = deque(items)

    # Clear any prior static caches to maximize free VRAM for the continuous slot pool.
    if hasattr(model, "_mxfp8_clear"):
        model._mxfp8_clear()
    if hasattr(model, "_decode_states_batched"):
        model._decode_states_batched.clear()
    if hasattr(model, "_decode_states"):
        model._decode_states.clear()
    gc.collect()
    torch.cuda.empty_cache()

    bytes_per_token = 2 * sum(h * (d + d // 32) for h, d in specs)
    free, _ = torch.cuda.mem_get_info(device)
    max_pages_per_seq = math.ceil(context / PAGED_KV_BLOCK_SIZE)

    if paged:
        bytes_per_page = PAGED_KV_BLOCK_SIZE * bytes_per_token
        max_useful_pages = B * max_pages_per_seq
        num_pages = min(max_useful_pages, int((free * 0.88) // bytes_per_page))
        if num_pages < max_pages_per_seq:
            raise MemoryError(
                f"Paged MXFP8 pool needs at least {max_pages_per_seq} pages "
                f"({max_pages_per_seq * bytes_per_page / 2**30:.2f} GiB) with {free / 2**30:.2f} GiB free"
            )
        state = PagedMXFP8State(num_pages, context, specs, device, B)
        cache = state.cache
        needed = num_pages * bytes_per_page
        if verbose:
            print(
                f"[MXFP8 Paged Continuous] slots={B}, capacity={context}, "
                f"pages={num_pages} ({num_pages * PAGED_KV_BLOCK_SIZE:,} live tok cap), "
                f"kv_bytes={needed / 2**30:.2f} GiB (free_before={free / 2**30:.2f} GiB)",
                flush=True,
            )
    else:
        bytes_per_slot = context * bytes_per_token
        max_safe_b = max(1, int((free * 0.88) // bytes_per_slot))
        if B > max_safe_b:
            if verbose:
                print(
                    f"[MXFP8 Continuous] clamping slots {B} -> {max_safe_b} "
                    f"to stay within 88% of {free / 2**30:.2f} GiB free VRAM",
                    flush=True,
                )
            B = max_safe_b
        needed = B * bytes_per_slot
        state = MXFP8State(context, specs, device, B)
        cache = state.cache
        if verbose:
            print(
                f"[MXFP8 Continuous] slots={B}, capacity={context}, "
                f"kv_bytes={needed / 2**30:.2f} GiB (free_before={free / 2**30:.2f} GiB)",
                flush=True,
            )

    cache.pad_starts.zero_()
    cache.finished.zero_()

    # Capture ONE reusable B-slot CUDA graph (forward + argmax + step update) BEFORE prefill.
    last_tok = torch.zeros((B,), dtype=torch.long, device=device)
    eos_t = torch.tensor(eos_id, dtype=torch.long, device=device)
    max_pos_t = context - 1
    if paged:
        cache.block_table.zero_()
    graph = _capture_greedy_step(model, cache, state.step_ids, state.step_position, last_tok, eos_t, max_pos_t)
    if graph is None:
        raise RuntimeError("CUDA graph capture failed for continuous MXFP8 decode")

    # Per-slot host bookkeeping
    slot_jobs: list[dict | None] = [None] * B
    slot_prompt_ids: list[list[int] | None] = [None] * B
    slot_prompt_lens: list[int] = [0] * B
    slot_tokens: list[list[int]] = [[] for _ in range(B)]
    slot_active: list[bool] = [False] * B
    active_count = 0
    host_step_ids = torch.zeros((B, 1), dtype=torch.long)
    host_step_pos = torch.zeros((B, 1), dtype=torch.long)
    host_finished = torch.ones((B,), dtype=torch.bool)
    slot_views = [cache.slot_view(s, s + 1) for s in range(B)]

    # Paged allocator bookkeeping
    free_pages: list[int] = list(range(num_pages - 1, -1, -1)) if paged else []
    slot_pages: list[list[int]] = [[] for _ in range(B)]
    block_table_cpu = torch.zeros((B, max_pages_per_seq), dtype=torch.int32) if paged else None
    preemptions = 0

    finished_immediate: list[tuple[dict, str, int, int]] = []

    def free_slot_pages(s: int) -> None:
        if paged and slot_pages[s]:
            free_pages.extend(slot_pages[s])
            slot_pages[s].clear()

    def clear_slot(s: int) -> None:
        nonlocal active_count
        if slot_active[s]:
            active_count -= 1
        free_slot_pages(s)
        slot_jobs[s] = None
        slot_prompt_ids[s] = None
        slot_prompt_lens[s] = 0
        slot_tokens[s] = []
        slot_active[s] = False
        host_step_ids[s, 0] = 0
        host_step_pos[s, 0] = 0
        host_finished[s] = True

    def try_refill_slot(s: int) -> bool:
        nonlocal active_count
        while queue:
            job, prompt_ids = queue[0]
            L = len(prompt_ids)
            if paged:
                need_p = math.ceil((L + check_interval) / PAGED_KV_BLOCK_SIZE)
                # Keep headroom so running slots can grow cleanly without preemption.
                watermark = min(num_pages // 4, active_count * 8 + 16) if active_count > 0 else 0
                if len(free_pages) < need_p + watermark:
                    return False
                queue.popleft()
                pages = [free_pages.pop() for _ in range(need_p)]
                slot_pages[s] = pages
                for pi, pid in enumerate(pages):
                    block_table_cpu[s, pi] = pid
                cache.block_table[s, :need_p].copy_(block_table_cpu[s, :need_p], non_blocking=True)
            else:
                queue.popleft()

            budget = context - L
            inp = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
            pos = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0)
            cache.pad_starts[s, 0] = 0
            cache.finished[s] = False
            out = model.forward(inp, None, slot_views[s], use_cache=True, position_ids=pos, logits_to_keep=1)
            tok0 = int(torch.argmax(out.logits[0, -1, :]).item())
            if tok0 == eos_id or budget <= 1:
                text = tokenizer.decode([tok0], skip_special_tokens=True)
                finished_immediate.append((job, text, 1, budget))
                free_slot_pages(s)
                continue
            slot_jobs[s] = job
            slot_prompt_ids[s] = prompt_ids
            slot_prompt_lens[s] = L
            slot_tokens[s] = [tok0]
            slot_active[s] = True
            active_count += 1
            host_step_ids[s, 0] = tok0
            host_step_pos[s, 0] = L
            host_finished[s] = False
            return True
        clear_slot(s)
        return False

    def ensure_chunk_pages() -> tuple[bool, bool]:
        """Ensure every active slot has pages covering the next `check_interval` writes.

        Returns `(bt_dirty, state_dirty)`. If the pool is completely exhausted, cleanly
        preempts the active slot with the fewest generated tokens and re-queues it.
        """
        nonlocal preemptions
        if not paged:
            return False, False
        bt_dirty = False
        state_dirty = False
        for s in range(B):
            if not slot_active[s]:
                continue
            cur_pos = slot_prompt_lens[s] + len(slot_tokens[s]) - 1
            max_write_pos = min(max_pos_t, cur_pos + check_interval - 1)
            req_pages = (max_write_pos // PAGED_KV_BLOCK_SIZE) + 1
            while len(slot_pages[s]) < req_pages:
                if not free_pages:
                    # Worst-case safety valve: preempt active slot with least progress.
                    victims = [v for v in range(B) if slot_active[v] and v != s]
                    if not victims:
                        raise RuntimeError("Paged KV pool exhausted with a single active sequence")
                    victim = min(victims, key=lambda v: len(slot_tokens[v]))
                    queue.appendleft((slot_jobs[victim], slot_prompt_ids[victim]))
                    clear_slot(victim)
                    preemptions += 1
                    state_dirty = True
                pid = free_pages.pop()
                idx = len(slot_pages[s])
                slot_pages[s].append(pid)
                block_table_cpu[s, idx] = pid
                bt_dirty = True
        return bt_dirty, state_dirty

    # Initial fill of slots
    for s in range(B):
        if not try_refill_slot(s):
            clear_slot(s)
    for item in finished_immediate:
        yield item
    finished_immediate.clear()

    chunk_tokens = torch.empty((B, check_interval), dtype=torch.long, device=device)
    dirty_state = True
    try:
        while active_count > 0 or queue:
            if active_count == 0 and queue:
                for s in range(B):
                    if not slot_active[s] and queue:
                        if not try_refill_slot(s):
                            break
                for item in finished_immediate:
                    yield item
                finished_immediate.clear()
                dirty_state = True
                if active_count == 0:
                    continue

            bt_dirty, pre_dirty = ensure_chunk_pages()
            if bt_dirty:
                cache.block_table.copy_(block_table_cpu, non_blocking=True)
            if dirty_state or pre_dirty:
                state.step_ids.copy_(host_step_ids, non_blocking=True)
                state.step_position.copy_(host_step_pos, non_blocking=True)
                cache.finished.copy_(host_finished, non_blocking=True)
                dirty_state = False

            for t in range(check_interval):
                graph.replay()
                chunk_tokens[:, t].copy_(last_tok)

            # Single D2H sync per `check_interval` steps
            chunk_cpu = chunk_tokens.cpu().tolist()
            any_changed = False
            for s in range(B):
                if not slot_active[s]:
                    continue
                L = slot_prompt_lens[s]
                budget = context - L
                toks = slot_tokens[s]
                done = False
                for tok in chunk_cpu[s]:
                    toks.append(tok)
                    if tok == eos_id or len(toks) >= budget:
                        done = True
                        break
                if done:
                    job = slot_jobs[s]
                    text = tokenizer.decode(toks, skip_special_tokens=True)
                    yield (job, text, len(toks), budget)
                    clear_slot(s)
                    any_changed = True
                else:
                    host_step_ids[s, 0] = toks[-1]
                    host_step_pos[s, 0] = L + len(toks) - 1
                    host_finished[s] = False

            # Refill any empty slots (including previously throttled slots now that pages freed!)
            if queue and (any_changed or active_count < B):
                for s in range(B):
                    if not slot_active[s] and queue:
                        if try_refill_slot(s):
                            any_changed = True
                        else:
                            break
                if finished_immediate:
                    for item in finished_immediate:
                        yield item
                    finished_immediate.clear()

            if any_changed:
                dirty_state = True
        if verbose and paged and preemptions:
            print(f"[MXFP8 Paged Continuous] completed with {preemptions} page-pressure preemptions", flush=True)
    finally:
        state.graph = None
        del state, cache, slot_views, graph, last_tok, chunk_tokens
        gc.collect()
        torch.cuda.empty_cache()

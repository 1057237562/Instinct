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
import os
import torch
import triton
import triton.language as tl

PAGED_KV_BLOCK_SIZE = 64
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 64
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM_COUNT_CACHE.get(idx)
    if cached is None:
        cached = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = cached
    return cached


def _choose_decode_splits(
    batch: int,
    kv_heads: int,
    capacity: int,
    block_t: int,
    device: torch.device,
    *,
    sm_count: int | None = None,
) -> int:
    """Choose FlashDecoding KV split count balancing SM occupancy and long-context stragglers.

    At short contexts (`capacity < 8192`) with plenty of `(batch * kv_heads)` blocks, keep
    `splits = 1` to avoid `_merge` overhead. At long contexts (`capacity >= 8192`), split
    every KV head across `4..8` SMs so a single 15K-token slot never stalls the GPU while
    shorter slots finish early.
    """
    max_splits = min(16, triton.next_power_of_2(max(1, triton.cdiv(capacity, block_t))))
    env_override = os.environ.get("INSTINCT_DECODE_SPLITS", "").strip()
    if env_override:
        req = int(env_override)
        if req >= 1:
            return min(max_splits, triton.next_power_of_2(req))
    base_blocks = max(1, batch * kv_heads)
    sms = _get_sm_count(device) if sm_count is None else max(1, int(sm_count))
    if capacity >= 8192:
        target_blocks = max(128, sms * 4)
        occ_splits = triton.next_power_of_2(triton.cdiv(target_blocks, base_blocks))
        min_long = 8 if (capacity >= 16384 and base_blocks <= 256) else 4
        splits = max(occ_splits, min_long)
    elif base_blocks >= max(64, sms * 2):
        splits = 1
    else:
        splits = triton.next_power_of_2(triton.cdiv(max(128, sms * 2), base_blocks))
    return min(max_splits, max(1, splits))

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
    splits = _choose_decode_splits(batch, kv_heads, capacity, block_t, q.device)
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


def paged_gqa_attention(q, k, v, ks, vs, block_table, pad_starts, positions, finished, capacity: int,
                        *, decode_warps: int | None = None):
    """Paged (PAGE_SIZE=64) GQA decode: Q [B, 1, Hq, D], K/V [num_pages, 64, Hkv, D]."""
    batch, _, heads, dim = q.shape
    _, page_size, kv_heads, _ = k.shape
    assert page_size == PAGED_KV_BLOCK_SIZE
    group = heads // kv_heads
    block_d = triton.next_power_of_2(dim)
    splits = _choose_decode_splits(batch, kv_heads, capacity, page_size, q.device)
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
        if decode_warps is not None:
            num_warps = decode_warps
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

    __slots__ = ("key_scale", "value_scale", "block_table", "page_size", "max_cache_len", "decode_warps")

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
        self.decode_warps = None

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
            decode_warps=self.decode_warps,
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
        view.decode_warps = self.decode_warps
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


def sample_next_tokens(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    uniform_u: torch.Tensor | None = None,
    inv_temp_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample next token IDs from `[B, V]` logits using CUDA-graph-safe inverse-CDF sampling.

    When `inv_temp_t` is None and `temperature <= 0.0`, performs greedy `argmax`.
    Otherwise applies temperature scaling (via dynamic `inv_temp_t` GPU scalar when provided,
    or `1.0 / temperature`), optional `top_k > 0` truncation, and optional nucleus (`top_p < 1.0`)
    truncation matching HuggingFace `TopPLogitsWarper`, then samples via `torch.searchsorted`
    against a pre-drawn uniform tensor `uniform_u` of shape `[B, 1]` in `[0, 1)`.
    """
    if inv_temp_t is None and temperature <= 0.0:
        return torch.argmax(logits, dim=-1)
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    scaled = logits.float() * inv_temp_t if inv_temp_t is not None else (logits.float() / float(temperature))
    if uniform_u is None:
        u = torch.rand((scaled.shape[0], 1), device=scaled.device, dtype=torch.float32)
    else:
        u = uniform_u
    u_safe = u.clamp(min=1e-7)
    if top_k > 0 and top_k < scaled.shape[-1]:
        sorted_logits, sorted_indices = torch.topk(scaled, k=int(top_k), dim=-1, largest=True, sorted=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        if top_p < 1.0:
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cum_probs > top_p
            remove_shifted = torch.zeros_like(remove)
            remove_shifted[:, 1:] = remove[:, :-1]
            sorted_probs = sorted_probs.masked_fill(remove_shifted, 0.0)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        total = cdf[:, -1:]
        threshold = (u_safe * total).clamp(max=total)
        picked_sorted = torch.searchsorted(cdf, threshold, right=False).clamp(max=cdf.shape[-1] - 1)
        return sorted_indices.gather(-1, picked_sorted).squeeze(-1)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove_shifted = torch.zeros_like(remove)
        remove_shifted[:, 1:] = remove[:, :-1]
        masked_probs = sorted_probs.masked_fill(remove_shifted, 0.0)
        cdf = torch.cumsum(masked_probs, dim=-1)
        total = cdf[:, -1:]
        threshold = (u_safe * total).clamp(max=total)
        picked_sorted = torch.searchsorted(cdf, threshold, right=False).clamp(max=cdf.shape[-1] - 1)
        return sorted_indices.gather(-1, picked_sorted).squeeze(-1)
    probs = torch.softmax(scaled, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    total = cdf[:, -1:]
    threshold = (u_safe * total).clamp(max=total)
    return torch.searchsorted(cdf, threshold, right=False).clamp(max=cdf.shape[-1] - 1).squeeze(-1)


def _capture_decode_step(
    model,
    cache,
    step_ids,
    step_position,
    last_tok,
    eos_t,
    max_pos_t: int | torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    step_u: torch.Tensor | None = None,
    inv_temp_t: torch.Tensor | None = None,
):
    """Capture `forward + token selection + finished + step_ids/step_position update` into ONE CUDA graph."""
    if not torch.cuda.is_available() or not model._decode_is_capturable():
        return None
    forward_kwargs = {"logits_to_keep": 1}
    use_sampling = (inv_temp_t is not None) or (temperature > 0.0)
    is_tensor_max = isinstance(max_pos_t, torch.Tensor)

    def run_step():
        outputs = model.forward(
            step_ids, None, cache, use_cache=True,
            position_ids=step_position, **forward_kwargs,
        )
        if use_sampling:
            next_tok = sample_next_tokens(
                outputs.logits[:, -1, :],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                uniform_u=step_u,
                inv_temp_t=inv_temp_t,
            )
        else:
            next_tok = torch.argmax(outputs.logits[:, -1, :], dim=-1)
        last_tok.copy_(next_tok)
        next_pos = step_position[:, 0] + 1
        hit_done = next_tok.eq(eos_t) | next_pos.ge(max_pos_t)
        cache.finished.bitwise_or_(hit_done)
        step_ids[:, 0].copy_(next_tok)
        clamped_pos = torch.minimum(next_pos, max_pos_t) if is_tensor_max else next_pos.clamp(max=max_pos_t)
        step_position[:, 0].copy_(clamped_pos)

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(2):
            step_ids.zero_()
            step_position.zero_()
            cache.finished.zero_()
            if step_u is not None:
                step_u.fill_(0.5)
            run_step()
    torch.cuda.current_stream().wait_stream(side_stream)

    step_ids.zero_()
    step_position.zero_()
    cache.finished.zero_()
    if step_u is not None:
        step_u.fill_(0.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()
    return graph


def _capture_greedy_step(model, cache, step_ids, step_position, last_tok, eos_t, max_pos_t: int):
    return _capture_decode_step(model, cache, step_ids, step_position, last_tok, eos_t, max_pos_t)


@torch.inference_mode()
def generate_continuous(
    model,
    tokenizer,
    jobs: list[dict],
    *,
    context: int,
    batch_size: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 42,
    check_interval: int = 16,
    paged: bool = True,
    verbose: bool = True,
):
    """Continuous-batching greedy or sampled decode on a CUDA-graphed MXFP8 slot pool.

    When `paged=True` (default), backs the `B` slots with a dynamically-allocated
    `PAGE_SIZE=64` MXFP8 physical page pool (`PagedMXFP8Cache`), allowing 2x+ higher
    concurrency (`B=70..105`) in the same VRAM with deadlock-free admission throttling
    and worst-case shortest-slot preemption. Captures token selection (`argmax` or
    temperature/top-p inverse-CDF sampling), EOS/cap check, and `step_ids`/`step_position`
    updates directly inside the CUDA decode graph.

    Yields `(job, response_text, generated_token_count, token_budget)` as each job finishes.
    """
    if not jobs:
        return
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if temperature > 0.0 and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    device = next(model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("generate_continuous requires tokenizer.eos_token_id")
    specs = layer_specs(model)
    B = min(batch_size, len(jobs))

    # Pre-tokenize all prompts on CPU (reusing repeated prompt text across multi-sample jobs).
    tok_cache: dict[str, list[int]] = {}
    items: list[tuple[dict, list[int]]] = []
    for job in jobs:
        text = job["text"]
        ids = tok_cache.get(text)
        if ids is None:
            ids = tokenizer(text, truncation=False)["input_ids"]
            tok_cache[text] = ids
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
            mode_desc = f"sample(T={temperature},p={top_p},seed={seed})" if temperature > 0.0 else "greedy"
            print(
                f"[MXFP8 Paged Continuous] {mode_desc}, slots={B}, capacity={context}, "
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
            mode_desc = f"sample(T={temperature},p={top_p},seed={seed})" if temperature > 0.0 else "greedy"
            print(
                f"[MXFP8 Continuous] {mode_desc}, slots={B}, capacity={context}, "
                f"kv_bytes={needed / 2**30:.2f} GiB (free_before={free / 2**30:.2f} GiB)",
                flush=True,
            )

    cache.pad_starts.zero_()
    cache.finished.zero_()

    # Capture ONE reusable B-slot CUDA graph (forward + token selection + step update) BEFORE prefill.
    last_tok = torch.zeros((B,), dtype=torch.long, device=device)
    eos_t = torch.tensor(eos_id, dtype=torch.long, device=device)
    max_pos_t = context - 1
    rng = torch.Generator(device=device).manual_seed(int(seed)) if temperature > 0.0 else None
    step_u = torch.full((B, 1), 0.5, dtype=torch.float32, device=device) if temperature > 0.0 else None
    chunk_u = torch.empty((check_interval, B, 1), dtype=torch.float32, device=device) if temperature > 0.0 else None
    prefill_u = torch.empty((1, 1), dtype=torch.float32, device=device) if temperature > 0.0 else None
    if paged:
        cache.block_table.zero_()
    graph = _capture_decode_step(
        model, cache, state.step_ids, state.step_position, last_tok, eos_t, max_pos_t,
        temperature=temperature, top_p=top_p, top_k=top_k, step_u=step_u,
    )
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
                # Dynamic headroom: scale admission watermark with already-allocated pages so
                # long/16K-heavy waves throttle cleanly instead of triggering eviction thrashing.
                used_p = num_pages - len(free_pages)
                watermark = (
                    min(num_pages // 2, max(active_count * 8 + 16, (used_p * 3) // 8))
                    if active_count > 0
                    else 0
                )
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
            if temperature > 0.0:
                prefill_u.uniform_(0.0, 1.0, generator=rng)
                tok0 = int(
                    sample_next_tokens(
                        out.logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k, uniform_u=prefill_u
                    ).item()
                )
            else:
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

            if chunk_u is not None:
                chunk_u.uniform_(0.0, 1.0, generator=rng)
            for t in range(check_interval):
                if step_u is not None:
                    step_u.copy_(chunk_u[t])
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
        del state, cache, slot_views, graph, last_tok, chunk_tokens, step_u, chunk_u, prefill_u
        gc.collect()
        torch.cuda.empty_cache()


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
    """Backwards-compatible wrapper for greedy (T=0) continuous MXFP8 decode."""
    yield from generate_continuous(
        model,
        tokenizer,
        jobs,
        context=context,
        batch_size=batch_size,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        check_interval=check_interval,
        paged=paged,
        verbose=verbose,
    )


class PersistentPagedRolloutEngine:
    """Persistent paged MXFP8 continuous-batching engine for multi-step RLVR rollouts & val.

    Key MFU advantages over static `generate_batches_tokens`:
    - Keeps ONE `PagedMXFP8State` + captured sampled/greedy CUDA decode graphs alive across
      RLVR optimizer steps (compatible with in-place Muon + `refresh_fused_decode_projections`).
    - Dynamic `inv_temp_t` GPU scalar avoids graph recapture when RLVR adjusts temperature.
    - Per-slot `slot_max_pos` enforces `min(max_new_tokens, context - L)` inside the CUDA graph.
    - Group-broadcast prefill computes prefill ONCE for identical prompt copies (e.g. G=8 RLVR
      rollouts per problem) and copies their MXFP8 KV pages to sibling slots via GPU index_copy_.
    - Invokes `on_complete(orig_idx, prompt_ids, comp_ids, reached_cap)` immediately as each
      trajectory finishes so CPU verification overlaps 100% with ongoing GPU decode.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        context: int,
        batch_size: int,
        check_interval: int = 16,
        kv_budget_gb: float = 0.0,
        free_ratio: float = 0.38,
        verbose: bool = True,
        decode_warps: int | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.context = int(context)
        self.batch_size = max(1, int(batch_size))
        self.check_interval = max(1, int(check_interval))
        self.verbose = bool(verbose)
        self.device = next(model.parameters()).device
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        if self.eos_id is None:
            raise ValueError("PersistentPagedRolloutEngine requires tokenizer.eos_token_id")
        if self.device.type != "cuda":
            raise ValueError("PersistentPagedRolloutEngine requires a CUDA model")

        specs = layer_specs(model)
        self.max_pages_per_seq = math.ceil(self.context / PAGED_KV_BLOCK_SIZE)
        bytes_per_token = 2 * sum(h * (d + d // 32) for h, d in specs)
        bytes_per_page = PAGED_KV_BLOCK_SIZE * bytes_per_token
        max_useful_pages = self.batch_size * self.max_pages_per_seq

        free, _ = torch.cuda.mem_get_info(self.device)
        if kv_budget_gb > 0.0:
            cap_bytes = min(int(kv_budget_gb * (2**30)), int(free * 0.85))
        else:
            cap_bytes = int(free * free_ratio)
        self.num_pages = min(max_useful_pages, cap_bytes // bytes_per_page)
        if self.num_pages < self.max_pages_per_seq:
            raise MemoryError(
                f"PersistentPagedRolloutEngine needs >= {self.max_pages_per_seq} pages "
                f"({self.max_pages_per_seq * bytes_per_page / 2**30:.2f} GiB), "
                f"budget={cap_bytes / 2**30:.2f} GiB (free={free / 2**30:.2f} GiB)"
            )

        self.state = PagedMXFP8State(self.num_pages, self.context, specs, self.device, self.batch_size)
        self.cache = self.state.cache
        if decode_warps is not None:
            if decode_warps not in (2, 4):
                raise ValueError("decode_warps must be 2, 4 or None")
            for layer in self.cache.layers:
                layer.decode_warps = decode_warps
        self.cache.pad_starts.zero_()
        self.cache.finished.zero_()
        self.cache.block_table.zero_()

        B = self.batch_size
        self.last_tok = torch.zeros((B,), dtype=torch.long, device=self.device)
        self.eos_t = torch.tensor(self.eos_id, dtype=torch.long, device=self.device)
        self.slot_max_pos = torch.full((B,), self.context - 1, dtype=torch.long, device=self.device)
        self.inv_temp_t = torch.ones((1,), dtype=torch.float32, device=self.device)
        self.step_u = torch.full((B, 1), 0.5, dtype=torch.float32, device=self.device)
        self.chunk_u = torch.empty((self.check_interval, B, 1), dtype=torch.float32, device=self.device)
        self.chunk_tokens = torch.empty((B, self.check_interval), dtype=torch.long, device=self.device)
        self.slot_views = [self.cache.slot_view(s, s + 1) for s in range(B)]

        self._sampled_graph = None
        self._sampled_key: tuple[float, int] | None = None
        self._greedy_graph = None
        self._rng_step = 0
        self.last_preemptions = 0
        self.last_discarded_tokens = 0

        if self.verbose:
            kv_gib = (self.num_pages * bytes_per_page) / (2**30)
            print(
                f"[RLVR Paged Rollout Engine] slots={B}, capacity={self.context}, "
                f"pages={self.num_pages} ({self.num_pages * PAGED_KV_BLOCK_SIZE:,} live tok cap), "
                f"d96_warps={decode_warps or 'default'}, "
                f"kv_bytes={kv_gib:.2f} GiB (free_before={free / 2**30:.2f} GiB)",
                flush=True,
            )

    def clear(self) -> None:
        self._sampled_graph = None
        self._sampled_key = None
        self._greedy_graph = None
        if hasattr(self, "state") and self.state is not None:
            self.state.graph = None
            self.state = None
        self.cache = None
        self.slot_views = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_graph(self, *, temperature: float, top_p: float, top_k: int):
        if temperature <= 0.0:
            if self._greedy_graph is None:
                self.slot_max_pos.fill_(self.context - 1)
                self.cache.block_table.zero_()
                g = _capture_decode_step(
                    self.model,
                    self.cache,
                    self.state.step_ids,
                    self.state.step_position,
                    self.last_tok,
                    self.eos_t,
                    self.slot_max_pos,
                    temperature=0.0,
                    top_p=1.0,
                    top_k=0,
                    step_u=None,
                    inv_temp_t=None,
                )
                if g is None:
                    raise RuntimeError("CUDA graph capture failed for persistent greedy MXFP8 decode")
                self._greedy_graph = g
            return self._greedy_graph

        key = (float(top_p), int(top_k))
        if self._sampled_graph is None or self._sampled_key != key:
            self._sampled_graph = None
            self.slot_max_pos.fill_(self.context - 1)
            self.inv_temp_t.fill_(1.0 / float(temperature))
            self.cache.block_table.zero_()
            g = _capture_decode_step(
                self.model,
                self.cache,
                self.state.step_ids,
                self.state.step_position,
                self.last_tok,
                self.eos_t,
                self.slot_max_pos,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                step_u=self.step_u,
                inv_temp_t=self.inv_temp_t,
            )
            if g is None:
                raise RuntimeError("CUDA graph capture failed for persistent sampled MXFP8 decode")
            self._sampled_graph = g
            self._sampled_key = key
        else:
            self.inv_temp_t.fill_(1.0 / float(temperature))
        return self._sampled_graph

    @torch.inference_mode()
    def generate_tokens(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        on_complete=None,
    ) -> list[tuple[list[int], list[int], bool]]:
        """Generate token IDs for all prompts with continuous slot refill & group-broadcast prefill."""
        self.last_preemptions = 0
        self.last_discarded_tokens = 0
        if not prompts:
            return []
        if self.state is None or self.cache is None:
            raise RuntimeError("PersistentPagedRolloutEngine has been cleared")

        model = self.model
        tokenizer = self.tokenizer
        device = self.device
        eos_id = self.eos_id
        B = self.batch_size
        context = self.context
        check_interval = self.check_interval
        cache = self.cache
        state = self.state

        model.eval()
        prev_ckpt = getattr(model.config, "use_grad_checkpoint", 0)
        if hasattr(model.config, "use_grad_checkpoint"):
            model.config.use_grad_checkpoint = 0

        results: list[tuple[list[int], list[int], bool] | None] = [None] * len(prompts)

        # Pre-tokenize unique prompts on CPU (matching eval_batch.py add_special_tokens=False)
        tok_cache: dict[str, list[int]] = {}
        items: list[tuple[int, str, list[int]]] = []
        for orig_idx, p_text in enumerate(prompts):
            ids = tok_cache.get(p_text)
            if ids is None:
                ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
                tok_cache[p_text] = ids
            if len(ids) >= context - 16 or len(ids) == 0:
                item = (ids, [], True)
                results[orig_idx] = item
                if on_complete is not None:
                    on_complete(orig_idx, item)
                continue
            items.append((orig_idx, p_text, ids))

        if not items:
            if hasattr(model.config, "use_grad_checkpoint"):
                model.config.use_grad_checkpoint = prev_ckpt
            return results  # type: ignore[return-value]

        # LPT sort descending by prompt length while keeping identical prompt copies adjacent
        items.sort(key=lambda it: (-len(it[2]), it[1], it[0]))
        queue: deque[tuple[int, str, list[int]]] = deque(items)

        try:
            graph = self._get_graph(temperature=temperature, top_p=top_p, top_k=top_k)
            use_sampling = temperature > 0.0
            if seed is None:
                self._rng_step += 1
                eff_seed = 1000003 * self._rng_step + 42
            else:
                eff_seed = int(seed)
            rng = torch.Generator(device=device).manual_seed(eff_seed) if use_sampling else None

            slot_orig_idx: list[int] = [-1] * B
            slot_prompt_ids: list[list[int] | None] = [None] * B
            slot_prompt_text: list[str] = [""] * B
            slot_prompt_lens: list[int] = [0] * B
            slot_budgets: list[int] = [0] * B
            slot_tokens: list[list[int]] = [[] for _ in range(B)]
            slot_active: list[bool] = [False] * B
            active_count = 0

            host_step_ids = torch.zeros((B, 1), dtype=torch.long)
            host_step_pos = torch.zeros((B, 1), dtype=torch.long)
            host_max_pos = torch.full((B,), context - 1, dtype=torch.long)
            host_finished = torch.ones((B,), dtype=torch.bool)

            free_pages: list[int] = list(range(self.num_pages - 1, -1, -1))
            slot_pages: list[list[int]] = [[] for _ in range(B)]
            block_table_cpu = torch.zeros((B, self.max_pages_per_seq), dtype=torch.int32)

            def free_slot_pages(s: int) -> None:
                if slot_pages[s]:
                    free_pages.extend(slot_pages[s])
                    slot_pages[s].clear()

            def clear_slot(s: int) -> None:
                nonlocal active_count
                if slot_active[s]:
                    active_count -= 1
                free_slot_pages(s)
                slot_orig_idx[s] = -1
                slot_prompt_ids[s] = None
                slot_prompt_text[s] = ""
                slot_prompt_lens[s] = 0
                slot_budgets[s] = 0
                slot_tokens[s] = []
                slot_active[s] = False
                host_step_ids[s, 0] = 0
                host_step_pos[s, 0] = 0
                host_max_pos[s] = context - 1
                host_finished[s] = True

            def refill_empty_slots() -> tuple[bool, bool]:
                """Fill idle slots using 1x prefill + GPU page broadcast for duplicate prompts."""
                nonlocal active_count
                empty_slots = [s for s in range(B) if not slot_active[s]]
                any_filled = False
                bt_dirty = False
                while empty_slots and queue:
                    orig0, p_text0, prompt_ids = queue[0]
                    L = len(prompt_ids)
                    budget = min(int(max_new_tokens), context - L)
                    need_p = math.ceil(min(context, L + check_interval) / PAGED_KV_BLOCK_SIZE)
                    used_p = self.num_pages - len(free_pages)
                    watermark = (
                        min(self.num_pages // 2, max(active_count * 8 + 16, (used_p * 3) // 8))
                        if active_count > 0
                        else 0
                    )
                    avail_for_new = len(free_pages) - watermark
                    if avail_for_new < need_p:
                        break

                    # Count consecutive queued jobs sharing the exact same prompt text
                    want_k = 1
                    max_check = min(len(empty_slots), len(queue))
                    while want_k < max_check and queue[want_k][1] == p_text0:
                        want_k += 1
                    k = min(want_k, avail_for_new // need_p)
                    if k <= 0:
                        break

                    batch_jobs = [queue.popleft() for _ in range(k)]
                    target_slots = empty_slots[:k]
                    del empty_slots[:k]

                    # Allocate pages for leader slot s0 and run prefill ONCE
                    s0 = target_slots[0]
                    src_pages = [free_pages.pop() for _ in range(need_p)]
                    slot_pages[s0] = src_pages
                    for pi, pid in enumerate(src_pages):
                        block_table_cpu[s0, pi] = pid
                    cache.block_table[s0, :need_p].copy_(block_table_cpu[s0, :need_p], non_blocking=True)

                    inp = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
                    pos = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0)
                    cache.pad_starts[s0, 0] = 0
                    cache.finished[s0] = False
                    out = model.forward(
                        inp, None, self.slot_views[s0], use_cache=True,
                        position_ids=pos, logits_to_keep=1,
                    )
                    prefill_logits = out.logits[:, -1, :]  # [1, V]

                    # Broadcast leader's prefilled MXFP8 KV pages to follower slots on GPU
                    if k > 1:
                        all_dst_pages: list[int] = []
                        for s_f in target_slots[1:]:
                            f_pages = [free_pages.pop() for _ in range(need_p)]
                            slot_pages[s_f] = f_pages
                            for pi, pid in enumerate(f_pages):
                                block_table_cpu[s_f, pi] = pid
                            all_dst_pages.extend(f_pages)
                        src_t = torch.tensor(src_pages, dtype=torch.long, device=device)
                        dst_t = torch.tensor(all_dst_pages, dtype=torch.long, device=device)
                        src_rep = src_t.repeat(k - 1)
                        for layer in cache.layers:
                            k_u8 = layer.key.view(torch.uint8)
                            v_u8 = layer.value.view(torch.uint8)
                            k_u8.index_copy_(0, dst_t, k_u8.index_select(0, src_rep))
                            v_u8.index_copy_(0, dst_t, v_u8.index_select(0, src_rep))
                            layer.key_scale.index_copy_(0, dst_t, layer.key_scale.index_select(0, src_rep))
                            layer.value_scale.index_copy_(0, dst_t, layer.value_scale.index_select(0, src_rep))
                        bt_dirty = True

                    # Sample k independent first tokens from prefill_logits in one GPU op
                    if use_sampling:
                        u0 = torch.empty((k, 1), dtype=torch.float32, device=device)
                        u0.uniform_(0.0, 1.0, generator=rng)
                        tok0_list = sample_next_tokens(
                            prefill_logits.expand(k, -1),
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            uniform_u=u0,
                            inv_temp_t=self.inv_temp_t,
                        ).cpu().tolist()
                    else:
                        tok0_val = int(torch.argmax(prefill_logits[0]).item())
                        tok0_list = [tok0_val] * k

                    max_pos_val = min(context - 1, L + budget - 1)
                    for s_i, (orig_i, p_txt_i, p_ids_i), tok0 in zip(target_slots, batch_jobs, tok0_list):
                        if tok0 == eos_id or budget <= 1:
                            reached_cap = tok0 != eos_id
                            item = (p_ids_i, [tok0], reached_cap)
                            results[orig_i] = item
                            free_slot_pages(s_i)
                            host_finished[s_i] = True
                            empty_slots.append(s_i)
                            any_filled = True
                            if on_complete is not None:
                                on_complete(orig_i, item)
                            continue
                        slot_orig_idx[s_i] = orig_i
                        slot_prompt_ids[s_i] = p_ids_i
                        slot_prompt_text[s_i] = p_txt_i
                        slot_prompt_lens[s_i] = L
                        slot_budgets[s_i] = budget
                        slot_tokens[s_i] = [tok0]
                        slot_active[s_i] = True
                        active_count += 1
                        host_step_ids[s_i, 0] = tok0
                        host_step_pos[s_i, 0] = L
                        host_max_pos[s_i] = max_pos_val
                        host_finished[s_i] = False
                        any_filled = True
                return any_filled, bt_dirty

            def ensure_chunk_pages() -> tuple[bool, bool]:
                bt_dirty = False
                state_dirty = False
                for s in range(B):
                    if not slot_active[s]:
                        continue
                    cur_pos = slot_prompt_lens[s] + len(slot_tokens[s]) - 1
                    max_write_pos = min(int(host_max_pos[s].item()), cur_pos + check_interval - 1)
                    req_pages = (max_write_pos // PAGED_KV_BLOCK_SIZE) + 1
                    while len(slot_pages[s]) < req_pages:
                        if not free_pages:
                            victims = [v for v in range(B) if slot_active[v] and v != s]
                            if not victims:
                                raise RuntimeError("Paged KV pool exhausted with a single active sequence")
                            victim = min(victims, key=lambda v: len(slot_tokens[v]))
                            queue.appendleft(
                                (slot_orig_idx[victim], slot_prompt_text[victim], slot_prompt_ids[victim])  # type: ignore[arg-type]
                            )
                            self.last_discarded_tokens += len(slot_tokens[victim])
                            self.last_preemptions += 1
                            clear_slot(victim)
                            state_dirty = True
                        pid = free_pages.pop()
                        idx = len(slot_pages[s])
                        slot_pages[s].append(pid)
                        block_table_cpu[s, idx] = pid
                        bt_dirty = True
                return bt_dirty, state_dirty

            # Initial fill
            _, init_bt_dirty = refill_empty_slots()
            dirty_state = True
            bt_needs_sync = init_bt_dirty

            while active_count > 0 or queue:
                if active_count == 0 and queue:
                    _, r_bt = refill_empty_slots()
                    bt_needs_sync = bt_needs_sync or r_bt
                    dirty_state = True
                    if active_count == 0:
                        continue

                p_bt, pre_dirty = ensure_chunk_pages()
                if bt_needs_sync or p_bt:
                    cache.block_table.copy_(block_table_cpu, non_blocking=True)
                    bt_needs_sync = False
                if dirty_state or pre_dirty:
                    state.step_ids.copy_(host_step_ids, non_blocking=True)
                    state.step_position.copy_(host_step_pos, non_blocking=True)
                    self.slot_max_pos.copy_(host_max_pos, non_blocking=True)
                    cache.finished.copy_(host_finished, non_blocking=True)
                    dirty_state = False

                if use_sampling:
                    self.chunk_u.uniform_(0.0, 1.0, generator=rng)
                for t in range(check_interval):
                    if use_sampling:
                        self.step_u.copy_(self.chunk_u[t])
                    graph.replay()
                    self.chunk_tokens[:, t].copy_(self.last_tok)

                chunk_cpu = self.chunk_tokens.cpu().tolist()
                any_changed = False
                for s in range(B):
                    if not slot_active[s]:
                        continue
                    L = slot_prompt_lens[s]
                    budget = slot_budgets[s]
                    toks = slot_tokens[s]
                    done = False
                    reached_cap = False
                    for tok in chunk_cpu[s]:
                        toks.append(tok)
                        if tok == eos_id:
                            done = True
                            reached_cap = False
                            break
                        if len(toks) >= budget:
                            done = True
                            reached_cap = True
                            break
                    if done:
                        orig_i = slot_orig_idx[s]
                        p_ids_i = slot_prompt_ids[s]
                        item = (p_ids_i, list(toks), reached_cap)
                        results[orig_i] = item
                        clear_slot(s)
                        any_changed = True
                        if on_complete is not None:
                            on_complete(orig_i, item)
                    else:
                        host_step_ids[s, 0] = toks[-1]
                        host_step_pos[s, 0] = L + len(toks) - 1
                        host_finished[s] = False

                if queue and (any_changed or active_count < B):
                    filled, r_bt = refill_empty_slots()
                    bt_needs_sync = bt_needs_sync or r_bt
                    if filled:
                        any_changed = True

                if any_changed:
                    dirty_state = True

            if self.verbose and self.last_preemptions:
                print(
                    f"[RLVR Paged Rollout Engine] finished wave with {self.last_preemptions} "
                    f"page-pressure preemptions ({self.last_discarded_tokens} discarded tokens)",
                    flush=True,
                )
        finally:
            if hasattr(model.config, "use_grad_checkpoint"):
                model.config.use_grad_checkpoint = prev_ckpt

        return results  # type: ignore[return-value]

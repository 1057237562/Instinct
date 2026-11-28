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

import gc
import torch
import triton
import triton.language as tl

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
    q = tl.load(
        Q + row * QB + head[:, None] * QH + d[None, :],
        (first < last) & (group[:, None] < GROUP) & (d[None, :] < DIM),
        other=0,
    )
    inv_sqrt_d_log2e: tl.constexpr = 1.4426950408889634 / (DIM ** 0.5)
    maximum = tl.full((16,), -1.0e30, tl.float32)
    denominator = tl.full((16,), 0.0, tl.float32)
    numerator = tl.full((16, BLOCK_D), 0.0, tl.float32)
    for offset in range(first, last, BLOCK_T):
        pos = offset + tl.arange(0, BLOCK_T)
        valid = (pos[:, None] < last) & (d[None, :] < DIM)
        k = tl.load(
            K.to(tl.pointer_type(tl.uint8)) + row * KB + pos[:, None] * KT + kv_head * KH + d[None, :],
            valid,
            other=0,
        ).to(tl.float8e4nv, bitcast=True)
        v = tl.load(
            V.to(tl.pointer_type(tl.uint8)) + row * VB + pos[:, None] * VT + kv_head * VH + d[None, :],
            valid,
            other=0,
        ).to(tl.float8e4nv, bitcast=True)
        scale_offset = ((row * CAPACITY + pos[:, None]) * KV_HEADS + kv_head) * (DIM // 32) + d[None, :] // 32
        ke = tl.load(KS + scale_offset, valid, other=127)
        ve = tl.load(VS + scale_offset, valid, other=127)
        ks = _ue8m0_to_fp32(ke)
        vs = _ue8m0_to_fp32(ve)
        k = (k.to(tl.float32) * ks).to(q.dtype)
        v = (v.to(tl.float32) * vs).to(q.dtype)
        score = tl.dot(q, tl.trans(k)) * inv_sqrt_d_log2e
        score = tl.where(pos[None, :] < last, score, -1.0e30)
        new_maximum = tl.maximum(maximum, tl.max(score, axis=1))
        correction = tl.exp2(maximum - new_maximum)
        p = tl.exp2(score - new_maximum[:, None])
        numerator = tl.dot(p.to(v.dtype), v, numerator * correction[:, None])
        denominator = denominator * correction + tl.sum(p, axis=1)
        maximum = new_maximum

    output_row = row * HEADS + head
    active_head = group < GROUP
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


def static_gqa_attention(q, k, v, ks, vs, pad_starts, positions, finished):
    """Q is [B, 1, Hq, D], K/V are [B, capacity, Hkv, D]."""
    batch, _, heads, dim = q.shape
    _, capacity, kv_heads, _ = k.shape
    group = heads // kv_heads
    block_d = triton.next_power_of_2(dim)
    block_t = 64
    # Once batch * kv_heads >= 64 (e.g. B>=16 with 4 KV heads), SMs are already
    # saturated: splits=1 skips _merge launches and partial/stats allocations.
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
    _decode[(batch * kv_heads, splits)](
        q, k, v, ks, vs, pad_starts, positions, finished, out, partial, stats,
        q.stride(0), q.stride(2), *k.stride()[:3], *v.stride()[:3],
        position_stride, kv_heads, group, heads, dim, capacity, splits, block_d, block_t,
        num_warps=4,
        num_stages=2,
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

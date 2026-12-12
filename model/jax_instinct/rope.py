"""Pure JAX/NumPy RoPE, YaRN, and LongRoPE (position / batch / smooth) helpers.

Mathematically matches ``model/rope.py`` including:
- Default RoPE
- YaRN frequency ramp & attention scaling
- LongRoPE short/long factor tables, ``retained_start_tokens`` (n-hat),
  per-position switching, legacy batch switching, and monotone accumulated-phase
  smooth ramping
- Packed-sequence position resets (``positions_from_sequence_ids``)
"""
from __future__ import annotations

import math
import os
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np


def rope_scaling_type(rope_scaling: Optional[dict]) -> str:
    if not rope_scaling:
        return "default"
    rope_type = str(rope_scaling.get("rope_type", rope_scaling.get("type", "yarn"))).lower()
    return "default" if rope_type == "rope" else rope_type


def _validate_factor_vector(name: str, values, half_dim: int) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"LongRoPE {name} must be a list of {half_dim} numbers")
    if len(values) != half_dim:
        raise ValueError(f"LongRoPE {name} must contain head_dim / 2 = {half_dim} values, got {len(values)}")
    vector = [float(v) for v in values]
    if any(not math.isfinite(v) or v < 1.0 for v in vector):
        raise ValueError(f"LongRoPE {name} values must be finite and >= 1.0")
    return vector


def rope_switch_mode(rope_scaling: Optional[dict]) -> str:
    configured = (rope_scaling or {}).get("switch_mode")
    mode = os.environ.get("INSTINCT_ROPE_SWITCH_MODE") or configured or "position"
    if mode not in {"position", "batch", "smooth"}:
        raise ValueError('LongRoPE switch_mode must be "position", "batch" or "smooth"')
    return mode


def _smooth_window(config: dict, max_position_embeddings: int) -> tuple[int, int]:
    original_max = int(config["original_max_position_embeddings"])
    raw_start = config.get("smooth_start")
    raw_end = config.get("smooth_end")
    smooth_start = original_max if raw_start is None else int(raw_start)
    smooth_end = (
        min(2 * original_max, max_position_embeddings) if raw_end is None else int(raw_end)
    )
    if not (original_max <= smooth_start < smooth_end <= max_position_embeddings):
        raise ValueError(
            "LongRoPE smooth_start/smooth_end must satisfy "
            "original_max <= smooth_start < smooth_end <= max_position_embeddings"
        )
    return smooth_start, smooth_end


def validate_rope_scaling(
    rope_scaling: Optional[dict],
    dim: int,
    max_position_embeddings: int,
) -> Optional[dict]:
    if rope_scaling is None:
        return None
    if not isinstance(rope_scaling, dict):
        raise ValueError("rope_scaling must be a dictionary or None")
    if dim < 2 or dim % 2:
        raise ValueError("RoPE head_dim must be a positive even integer")

    config = dict(rope_scaling)
    rope_type = rope_scaling_type(config)
    if rope_type not in {"default", "yarn", "longrope"}:
        raise ValueError("rope_scaling type must be one of: default, yarn, longrope")
    config["type"] = rope_type
    config["rope_type"] = rope_type
    if rope_type == "default":
        return config

    original_max = int(config.get("original_max_position_embeddings", 0))
    if original_max < 2:
        raise ValueError("original_max_position_embeddings must be >= 2")
    if int(max_position_embeddings) < original_max:
        raise ValueError("max_position_embeddings must be >= original_max_position_embeddings")
    raw_factor = config.get("factor")
    factor = float(max_position_embeddings / original_max if raw_factor is None else raw_factor)
    if not math.isfinite(factor) or factor < 1.0:
        raise ValueError("rope_scaling factor must be finite and >= 1.0")
    config["factor"] = factor
    config["original_max_position_embeddings"] = original_max

    attention_factor = config.get("attention_factor")
    if attention_factor is not None:
        attention_factor = float(attention_factor)
        if not math.isfinite(attention_factor) or attention_factor <= 0:
            raise ValueError("attention_factor must be finite and > 0")
        config["attention_factor"] = attention_factor

    if rope_type == "yarn":
        beta_fast = float(config.get("beta_fast", 32.0))
        beta_slow = float(config.get("beta_slow", 1.0))
        if beta_fast < beta_slow:
            raise ValueError("YaRN beta_fast must be >= beta_slow")
        config["beta_fast"] = beta_fast
        config["beta_slow"] = beta_slow
        return config

    half_dim = dim // 2
    config["short_factor"] = _validate_factor_vector("short_factor", config.get("short_factor"), half_dim)
    config["long_factor"] = _validate_factor_vector("long_factor", config.get("long_factor"), half_dim)
    for key in ("short_attention_factor", "long_attention_factor"):
        value = config.get(key)
        if value is not None:
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"LongRoPE {key} must be finite and > 0")
            config[key] = value
    raw_retained = config.get("retained_start_tokens")
    retained = 0 if raw_retained is None else int(raw_retained)
    raw_short_retained = config.get("short_retained_start_tokens")
    short_retained = retained if raw_short_retained is None else int(raw_short_retained)
    raw_long_retained = config.get("long_retained_start_tokens")
    long_retained = retained if raw_long_retained is None else int(raw_long_retained)
    if short_retained < 0 or long_retained < 0:
        raise ValueError("LongRoPE retained start-token counts must be >= 0")
    if short_retained > original_max or long_retained > original_max:
        raise ValueError("LongRoPE retained start-token counts must not exceed the original context")
    config["short_retained_start_tokens"] = short_retained
    config["long_retained_start_tokens"] = long_retained
    config["switch_mode"] = rope_switch_mode(config)
    if config["switch_mode"] == "smooth":
        config["smooth_start"], config["smooth_end"] = _smooth_window(config, max_position_embeddings)
    return config


def _longrope_attention_factor(config: dict, long_context: bool) -> float:
    contextual = config.get("long_attention_factor" if long_context else "short_attention_factor")
    if contextual is not None:
        return float(contextual)
    explicit = config.get("attention_factor")
    if explicit is not None:
        return float(explicit)
    factor = float(config["factor"])
    if factor <= 1.0:
        return 1.0
    original_max = float(config["original_max_position_embeddings"])
    return math.sqrt(1.0 + math.log(factor) / math.log(original_max))


def precompute_freqs_cis_np(
    dim: int,
    end: int = 32768,
    rope_base: float = 1e6,
    rope_scaling: Optional[dict] = None,
    *,
    long_context: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    config = validate_rope_scaling(rope_scaling, dim, end)
    exponent = np.arange(0, dim, 2, dtype=np.float32) / float(dim)
    original_inv_freq = (1.0 / (float(rope_base) ** exponent)).astype(np.float32)
    inv_freq = original_inv_freq
    attention_factor = 1.0
    retained_start_tokens = 0
    rope_type = rope_scaling_type(config)

    if rope_type == "yarn":
        original_max = config["original_max_position_embeddings"]
        factor = config["factor"]
        beta_fast = config["beta_fast"]
        beta_slow = config["beta_slow"]
        attention_factor = float(config.get("attention_factor", 1.0))
        if end / original_max > 1.0:
            inv_dim = lambda beta: (dim * math.log(original_max / (beta * 2.0 * math.pi))) / (2.0 * math.log(rope_base))
            low = max(math.floor(inv_dim(beta_fast)), 0)
            high = min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / max(high - low, 0.001), 0.0, 1.0)
            inv_freq = (original_inv_freq * (1.0 - ramp + ramp / factor)).astype(np.float32)
    elif rope_type == "longrope":
        prefix = "long" if long_context else "short"
        factors = np.asarray(config[f"{prefix}_factor"], dtype=np.float32)
        inv_freq = original_inv_freq / factors
        attention_factor = _longrope_attention_factor(config, long_context)
        retained_start_tokens = int(config[f"{prefix}_retained_start_tokens"])

    positions = np.arange(end, dtype=np.float32)
    angles = np.outer(positions, inv_freq).astype(np.float32)
    freqs_cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1) * np.float32(attention_factor)
    freqs_sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1) * np.float32(attention_factor)

    if retained_start_tokens:
        orig_angles = np.outer(positions[:retained_start_tokens], original_inv_freq).astype(np.float32)
        freqs_cos[:retained_start_tokens] = np.concatenate([np.cos(orig_angles), np.cos(orig_angles)], axis=-1)
        freqs_sin[:retained_start_tokens] = np.concatenate([np.sin(orig_angles), np.sin(orig_angles)], axis=-1)

    return freqs_cos.astype(np.float32), freqs_sin.astype(np.float32)


def precompute_smooth_freqs_cis_np(
    dim: int,
    end: int,
    rope_base: float,
    rope_scaling: dict,
) -> tuple[np.ndarray, np.ndarray]:
    config = validate_rope_scaling(rope_scaling, dim, end)
    if config is None or rope_scaling_type(config) != "longrope":
        raise ValueError("smooth mode requires a longrope rope_scaling config")
    start, stop = _smooth_window(config, end)
    factors_short = np.asarray(config["short_factor"], dtype=np.float64)
    factors_long = np.asarray(config["long_factor"], dtype=np.float64)
    base_inv = 1.0 / (float(rope_base) ** (np.arange(0, dim, 2, dtype=np.float64) / float(dim)))
    short_amp = _longrope_attention_factor(config, False)
    long_amp = _longrope_attention_factor(config, True)
    positions = np.arange(end, dtype=np.float64)
    t = np.clip((positions - start) / max(stop - start, 1), 0.0, 1.0)
    log_factors = (1.0 - t)[:, None] * np.log(factors_short)[None, :] + t[:, None] * np.log(factors_long)[None, :]
    step = base_inv[None, :] / np.exp(log_factors)
    phase = np.cumsum(step, axis=0) - step[:1]
    amplitude = (short_amp + (long_amp - short_amp) * t)[:, None]
    cos = np.concatenate([np.cos(phase), np.cos(phase)], axis=-1) * amplitude
    sin = np.concatenate([np.sin(phase), np.sin(phase)], axis=-1) * amplitude
    retained = int(config["short_retained_start_tokens"])
    if retained:
        original = positions[:retained, None] * base_inv[None, :]
        cos[:retained] = np.concatenate([np.cos(original), np.cos(original)], axis=-1)
        sin[:retained] = np.concatenate([np.sin(original), np.sin(original)], axis=-1)
    return cos.astype(np.float32), sin.astype(np.float32)


def build_rope_caches(
    dim: int,
    end: int,
    rope_base: float = 1e6,
    rope_scaling: Optional[dict] = None,
) -> tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray], Optional[jnp.ndarray]]:
    """Build JAX arrays ``(long_cos, long_sin, short_cos, short_sin)``."""
    if rope_scaling_type(rope_scaling) == "longrope" and rope_switch_mode(rope_scaling) == "smooth":
        cos, sin = precompute_smooth_freqs_cis_np(dim, end, rope_base, rope_scaling)
        return jnp.asarray(cos), jnp.asarray(sin), None, None
    long_cos, long_sin = precompute_freqs_cis_np(dim, end, rope_base, rope_scaling, long_context=True)
    if rope_scaling_type(rope_scaling) != "longrope":
        return jnp.asarray(long_cos), jnp.asarray(long_sin), None, None
    short_cos, short_sin = precompute_freqs_cis_np(dim, end, rope_base, rope_scaling, long_context=False)
    return (
        jnp.asarray(long_cos),
        jnp.asarray(long_sin),
        jnp.asarray(short_cos),
        jnp.asarray(short_sin),
    )


def select_rope_cache(
    long_cos: jnp.ndarray,
    long_sin: jnp.ndarray,
    short_cos: Optional[jnp.ndarray],
    short_sin: Optional[jnp.ndarray],
    rope_scaling: Optional[dict],
    *,
    start_pos: int | jnp.ndarray = 0,
    seq_length: int = 1,
    position_ids: Optional[jnp.ndarray] = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Select RoPE ``(cos, sin)`` dynamically inside ``jax.jit`` without host sync."""
    if position_ids is None:
        positions = jnp.arange(seq_length, dtype=jnp.int32) + jnp.asarray(start_pos, dtype=jnp.int32)
        if short_cos is None:
            return long_cos[positions], long_sin[positions]
        original_max = int(rope_scaling["original_max_position_embeddings"])
        switch_mode = rope_switch_mode(rope_scaling)
        if switch_mode == "batch":
            use_long = (jnp.asarray(start_pos, dtype=jnp.int32) + seq_length) > original_max
            cos = jnp.where(use_long, long_cos[positions], short_cos[positions])
            sin = jnp.where(use_long, long_sin[positions], short_sin[positions])
            return cos, sin
        long_mask = (positions >= original_max)[:, None]
        return (
            jnp.where(long_mask, long_cos[positions], short_cos[positions]),
            jnp.where(long_mask, long_sin[positions], short_sin[positions]),
        )

    pos = jnp.asarray(position_ids, dtype=jnp.int32)
    if short_cos is None:
        return long_cos[pos], long_sin[pos]
    original_max = int(rope_scaling["original_max_position_embeddings"])
    switch_mode = rope_switch_mode(rope_scaling)
    short_c, short_s = short_cos[pos], short_sin[pos]
    long_c, long_s = long_cos[pos], long_sin[pos]
    if switch_mode == "batch":
        use_long = (jnp.max(pos) + 1) > original_max
        return jnp.where(use_long, long_c, short_c), jnp.where(use_long, long_s, short_s)
    long_mask = (pos >= original_max)[..., None]
    return jnp.where(long_mask, long_c, short_c), jnp.where(long_mask, long_s, short_s)


def apply_rotary_pos_emb(
    q: jnp.ndarray,
    k: jnp.ndarray,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Apply rotary position embeddings to ``q, k`` of shape ``[B, T, H, D]``."""
    half = q.shape[-1] // 2

    def _rotate_half(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)

    if cos.ndim == 2:
        # [T, D] -> [1, T, 1, D]
        c = cos[None, :, None, :]
        s = sin[None, :, None, :]
    elif cos.ndim == 3:
        # [B, T, D] -> [B, T, 1, D]
        c = cos[:, :, None, :]
        s = sin[:, :, None, :]
    else:
        c, s = cos, sin

    c1, c2 = c[..., :half], c[..., half:]
    s1, s2 = s[..., :half], s[..., half:]
    q_f32 = q.astype(jnp.float32)
    q1, q2 = q_f32[..., :half], q_f32[..., half:]
    q_out = jnp.concatenate([q1 * c1 - q2 * s1, q2 * c2 + q1 * s2], axis=-1).astype(q.dtype)
    k_f32 = k.astype(jnp.float32)
    k1, k2 = k_f32[..., :half], k_f32[..., half:]
    k_out = jnp.concatenate([k1 * c1 - k2 * s1, k2 * c2 + k1 * s2], axis=-1).astype(k.dtype)
    return q_out, k_out


def positions_from_sequence_ids(sequence_ids: jnp.ndarray) -> jnp.ndarray:
    """Compute per-document 0-based position IDs from packed ``sequence_ids`` ``[B, T]``.

    Uses a parallel prefix max (``jax.lax.associative_scan``) instead of an O(T)
    sequential scan so long sequences (e.g. T=4096) execute in O(log T) on TPU.
    Padding slots with ``sequence_ids <= 0`` map to position 0, matching
    ``model/sequence_packing.py``.
    """
    seq = jnp.asarray(sequence_ids, dtype=jnp.int32)
    B, T = seq.shape
    if T == 0:
        return jnp.zeros((B, 0), dtype=jnp.int32)

    idx = jnp.arange(T, dtype=jnp.int32)[None, :]
    prev = jnp.concatenate([jnp.full((B, 1), -1, dtype=jnp.int32), seq[:, :-1]], axis=1)
    same_doc = (seq == prev) & (seq > 0)
    start_marker = jnp.where(same_doc, jnp.int32(0), idx)
    doc_start = jax.lax.associative_scan(jnp.maximum, start_marker, axis=1)
    return jnp.where(seq > 0, idx - doc_start, jnp.int32(0))

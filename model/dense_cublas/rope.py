"""NumPy LongRoPE tables for the Torch-free native runtime."""
import math
import os
import numpy as np


def is_longrope(scaling):
    return isinstance(scaling, dict) and scaling.get('rope_type', scaling.get('type')) == 'longrope'


def rope_switch_mode(scaling):
    """Resolve the LongRoPE table mode: position / smooth / legacy batch."""
    configured = (scaling or {}).get('switch_mode')
    mode = os.environ.get('INSTINCT_ROPE_SWITCH_MODE') or configured or 'position'
    if mode not in ('position', 'batch', 'smooth'):
        raise ValueError('LongRoPE switch_mode must be position, batch or smooth')
    return mode


def validate_longrope(scaling, head_dim, maximum):
    allowed = {'type', 'rope_type', 'factor', 'original_max_position_embeddings',
               'short_factor', 'long_factor', 'attention_factor',
               'short_attention_factor', 'long_attention_factor',
               'retained_start_tokens', 'short_retained_start_tokens',
               'long_retained_start_tokens', 'switch_mode',
               'smooth_start', 'smooth_end'}
    if set(scaling) - allowed:
        raise ValueError('unknown LongRoPE fields')
    mode = rope_switch_mode(scaling)
    original = scaling.get('original_max_position_embeddings')
    if type(original) is not int or original < 2 or original > maximum:
        raise ValueError('invalid LongRoPE original context')
    if mode == 'smooth':
        _smooth_window(scaling, maximum)
    factor = scaling.get('factor')
    if factor is None:
        factor = maximum / original
    if type(factor) not in (int, float) or not math.isfinite(factor) or factor < 1 or head_dim % 2:
        raise ValueError('invalid LongRoPE factor or head dimension')
    for prefix in ('short', 'long'):
        values = scaling.get(prefix + '_factor')
        if not isinstance(values, list) or len(values) != head_dim // 2:
            raise ValueError('LongRoPE requires head_dim / 2 factors')
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 1 for v in values):
            raise ValueError('LongRoPE factors must be finite and >= 1')
        retained = _retained(scaling, prefix)
        if type(retained) is not int or not 0 <= retained <= original:
            raise ValueError('invalid LongRoPE retained-start count')
    for key in ('attention_factor', 'short_attention_factor', 'long_attention_factor'):
        value = scaling.get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError('invalid LongRoPE attention factor')


def _smooth_window(scaling, maximum):
    """Validated ``(smooth_start, smooth_end)``; the window only exists in smooth mode."""
    original = scaling['original_max_position_embeddings']
    smooth_start = scaling.get('smooth_start')
    if smooth_start is None:
        smooth_start = original
    smooth_end = scaling.get('smooth_end')
    if smooth_end is None:
        smooth_end = min(2 * original, maximum)
    if (type(smooth_start) is not int or type(smooth_end) is not int
            or not (original <= smooth_start < smooth_end <= maximum)):
        raise ValueError('LongRoPE smooth_start/smooth_end out of range')
    return smooth_start, smooth_end


def _attention_factor(scaling, prefix, maximum):
    """Per-table amplitude; mirrors ``model.rope._longrope_attention_factor``."""
    contextual = scaling.get(prefix + '_attention_factor')
    if contextual is not None:
        return float(contextual)
    explicit = scaling.get('attention_factor')
    if explicit is not None:
        return float(explicit)
    original = scaling['original_max_position_embeddings']
    factor = scaling.get('factor')
    if factor is None:
        factor = maximum / original
    return math.sqrt(1 + math.log(factor) / math.log(original)) if factor > 1 else 1.0


def _retained(scaling, prefix):
    value = scaling.get(prefix + '_retained_start_tokens')
    if value is not None:
        return value
    value = scaling.get('retained_start_tokens')
    return 0 if value is None else value


def longrope_tables(config, long_context=True):
    scaling = config['rope_scaling']
    dim, end = config['head_dim'], config['max_position_embeddings']
    validate_longrope(scaling, dim, end)
    prefix = 'long' if long_context else 'short'
    original = scaling['original_max_position_embeddings']
    amplitude = _attention_factor(scaling, prefix, end)
    if not long_context:
        end = original
    frequencies = 1. / (config['rope_theta'] ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    phase = np.outer(np.arange(end, dtype=np.float32),
                     frequencies / np.asarray(scaling[prefix + '_factor'], np.float32))
    result = [np.tile(fn(phase), (1, 2)).astype(np.float32) * amplitude
              for fn in (np.cos, np.sin)]
    retained = _retained(scaling, prefix)
    if retained:
        native = np.outer(np.arange(retained, dtype=np.float32), frequencies)
        for table, fn in zip(result, (np.cos, np.sin)):
            table[:retained] = np.tile(fn(native), (1, 2))
    return tuple(result)


def smooth_longrope_phase(config):
    """Float64 rotary phase ``(positions, head_dim / 2)`` and attention amplitude.

    The *frequency* of every rotary pair, ``w / F(p)``, is interpolated
    geometrically between its short and long factor over
    ``[smooth_start, smooth_end]`` and the phase is its running sum
    ``sum_{u=1..p} w / F(u)``.  Do **not** use ``p * w / F(p)`` instead: once the
    factor grows with position that product is not monotone in ``p`` (for any pair
    whose long factor exceeds e the phase runs backwards inside the ramp, so a key
    behind the query is encoded as ahead of it).  Accumulating the frequency keeps
    the phase strictly increasing, continuous at both ends of the ramp, equal to
    plain RoPE for ``p <= smooth_start`` and parallel to the long table (same
    *relative* phase, which is all RoPE uses) for ``p >= smooth_end``.
    """
    scaling = config['rope_scaling']
    dim, maximum = config['head_dim'], config['max_position_embeddings']
    validate_longrope(scaling, dim, maximum)
    start, stop = _smooth_window(scaling, maximum)
    # Same defaults as the short/long tables of the position mode (and the
    # Torch smooth table): an unset short amplitude is not silently 1.0.
    short_amp = _attention_factor(scaling, 'short', maximum)
    long_amp = _attention_factor(scaling, 'long', maximum)
    frequencies = 1. / (config['rope_theta'] ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    positions = np.arange(maximum, dtype=np.float64)
    t = np.clip((positions - start) / max(stop - start, 1), 0.0, 1.0)
    factors = (np.power(np.asarray(scaling['short_factor'], np.float64)[None, :], (1.0 - t)[:, None])
               * np.power(np.asarray(scaling['long_factor'], np.float64)[None, :], t[:, None]))
    step = frequencies[None, :] / factors
    phase = np.cumsum(step, axis=0) - step[:1]
    return phase, short_amp + (long_amp - short_amp) * t


def smooth_longrope_tables(config):
    """Single LongRoPE table with a smooth post-boundary ramp to the long factors.

    Positions up to ``smooth_start`` are exactly the position mode's short table
    (factors, attention scale and ``short_retained_start_tokens`` prefix of
    original RoPE). Over ``[smooth_start, smooth_end]`` each rotary
    pair's frequency is interpolated geometrically between short and long and
    the attention scale is ramped linearly, so the encoding is continuous at the
    boundary. Beyond ``smooth_end`` the table has the long table's *relative*
    phase; see :func:`smooth_longrope_phase` for why the phase is accumulated.
    """
    phase, amplitude = smooth_longrope_phase(config)
    tables = tuple(np.tile(fn(phase), (1, 2)).astype(np.float32) * amplitude[:, None].astype(np.float32)
                   for fn in (np.cos, np.sin))
    scaling, dim = config['rope_scaling'], config['head_dim']
    retained = _retained(scaling, 'short')
    if retained:
        frequencies = 1. / (config['rope_theta'] ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        native = np.outer(np.arange(retained, dtype=np.float64), frequencies)
        for table, fn in zip(tables, (np.cos, np.sin)):
            table[:retained] = np.tile(fn(native), (1, 2))
    return tables


def mixed_longrope_tables(config):
    """Position-unique LongRoPE tables (short rows then long rows).

    Rows below ``original_max_position_embeddings`` come from the short table
    (normally the original RoPE, since short factors are 1.0); rows at or beyond
    it come from the scaled long table. A position therefore has exactly one
    encoding regardless of document length, batch packing or KV-cache decoding.
    """
    scaling = config['rope_scaling']
    original = scaling['original_max_position_embeddings']
    long_cos, long_sin = longrope_tables(config, True)
    short_cos, short_sin = longrope_tables(config, False)
    cos, sin = long_cos.copy(), long_sin.copy()
    cos[:original] = short_cos[:original]
    sin[:original] = short_sin[:original]
    return cos, sin

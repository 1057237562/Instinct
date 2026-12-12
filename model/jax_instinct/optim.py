"""Pure JAX Muon (with vectorized Newton-Schulz & BF16/uint16 mantissa split), AdamW, Adafactor, and LR schedules.

Highlights for Cloud TPU & Instinct parity:
- **Muon** orthogonalizes 2D hidden matrices via the exact quintic Newton-Schulz
  polynomial ``(3.4445, -4.7750, 2.0315)`` for 5 steps.
  For scanned layer tensors ``[L, out, in]`` (and MoE stacks ``[L, E, out, in]``),
  ``jax.vmap`` runs all layers/experts as one batched TPU MXU matmul!
- **Mantissa mode** (``muon_mantissa=True``): bit-exact BF16 high-16 + uint16 low-16
  reconstruction/splitting via ``jax.lax.bitcast_convert_type``, matching
  ``trainer/batched_muon.py`` bit-for-bit, with optional ``bf16`` momentum buffers.
- **Hybrid routing**: hidden 2D matrices use Muon; embeddings, LM head, norms,
  biases, conv1d, and 1D gates automatically use AdamW.
- **Schedules**: Cosine decay and WSD (Warmup-Stable-Decay) used by Instinct V3.
- **Micro-batch accumulation**: ``accumulate_gradients_scan`` runs all micro-batches
  inside one compiled ``jax.lax.scan`` for zero Python loop overhead on TPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp


NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


# ═══════════════════════════════════════════════════════════════
# Bit-Exact BF16 + uint16 Mantissa Split / Reconstruct
# ═══════════════════════════════════════════════════════════════

def split_fp32_to_bf16_mantissa(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Truncating bit-split of FP32 into ``(bf16_high, uint16_low)``."""
    bits = jax.lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
    high_u16 = (bits >> jnp.uint32(16)).astype(jnp.uint16)
    low_u16 = (bits & jnp.uint32(0xFFFF)).astype(jnp.uint16)
    high_bf16 = jax.lax.bitcast_convert_type(high_u16, jnp.bfloat16)
    return high_bf16, low_u16


def reconstruct_fp32_from_bf16_mantissa(high_bf16: jnp.ndarray, low_u16: jnp.ndarray) -> jnp.ndarray:
    """Bit-exact recombination of ``bf16_high`` + ``uint16_low`` into FP32."""
    hi = jax.lax.bitcast_convert_type(high_bf16, jnp.uint16).astype(jnp.uint32)
    lo = low_u16.astype(jnp.uint32)
    bits = (hi << jnp.uint32(16)) | lo
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


# ═══════════════════════════════════════════════════════════════
# Quintic Newton-Schulz Orthogonalization (Batched via vmap)
# ═══════════════════════════════════════════════════════════════

def _zeropower_2d(
    g: jnp.ndarray,
    *,
    ns_steps: int = 5,
    ns_coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
    eps: float = 1e-7,
) -> jnp.ndarray:
    """Apply quintic Newton-Schulz iteration to a single 2D matrix in BF16."""
    x = g.astype(jnp.bfloat16)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = jnp.linalg.norm(x.astype(jnp.float32))
    x = (x.astype(jnp.float32) / jnp.maximum(norm, eps)).astype(jnp.bfloat16)
    a, b, c = (jnp.asarray(v, dtype=jnp.float32) for v in ns_coefficients)

    def _ns_step(cur, _):
        gram = jnp.matmul(cur, cur.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        gram2_f32 = jnp.matmul(gram, gram, preferred_element_type=jnp.float32)
        poly = (b * gram.astype(jnp.float32) + c * gram2_f32).astype(jnp.bfloat16)
        nxt = (a * cur.astype(jnp.float32) + jnp.matmul(poly, cur, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        return nxt, None

    x, _ = jax.lax.scan(_ns_step, x, None, length=ns_steps)
    return x.T if transposed else x


def zeropower_via_newtonschulz(
    g: jnp.ndarray,
    *,
    ns_steps: int = 5,
    ns_coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
    eps: float = 1e-7,
) -> jnp.ndarray:
    """Orthogonalize 2D matrix ``[M, N]`` or batched leading dims ``[..., M, N]`` via ``vmap``."""
    fn = lambda m: _zeropower_2d(m, ns_steps=ns_steps, ns_coefficients=ns_coefficients, eps=eps)
    if g.ndim == 2:
        return fn(g)
    lead = g.shape[:-2]
    flat = g.reshape((-1, g.shape[-2], g.shape[-1]))
    out = jax.vmap(fn)(flat)
    return out.reshape((*lead, g.shape[-2], g.shape[-1]))


# ═══════════════════════════════════════════════════════════════
# Parameter Classification & LR Scaling
# ═══════════════════════════════════════════════════════════════

def _path_str(path: tuple[Any, ...]) -> str:
    parts = []
    for entry in path:
        if hasattr(entry, "key"):
            parts.append(str(entry.key))
        elif hasattr(entry, "idx"):
            parts.append(str(entry.idx))
        else:
            parts.append(str(entry))
    return "/".join(parts)


def is_muon_param(path_str: str, shape: tuple[int, ...], *, scanned_layers: bool = False) -> bool:
    """Return True if a leaf should be optimized with Muon (hidden 2D matrices)."""
    if any(skip in path_str for skip in ("embed_tokens", "lm_head", "loop_pos_embed", "conv1d", "layernorm", "norm", "bias", "A_log", "scale", "base", "query")):
        return False
    is_scanned = scanned_layers and ("layers_scanned" in path_str)
    inner_ndim = len(shape) - (1 if is_scanned else 0)
    # 2D projections or 3D MoE expert stacks [E, out, in]
    if inner_ndim == 2:
        return min(shape[-2], shape[-1]) >= 2
    if inner_ndim == 3 and ("mlp" in path_str) and any(k in path_str for k in ("gate_w", "up_w", "down_w")):
        return min(shape[-2], shape[-1]) >= 2
    return False


def _muon_lr_multiplier(shape: tuple[int, ...], adjust_lr_fn: Optional[str]) -> float:
    m, n = shape[-2], shape[-1]
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(m, n))
    return math.sqrt(max(1.0, m / max(n, 1)))


# ═══════════════════════════════════════════════════════════════
# Optimizer Configuration & State
# ═══════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class OptimizerConfig:
    optimizer: str = "muon"  # muon | adamw | adafactor
    learning_rate: float = 3e-4
    adamw_lr: Optional[float] = None  # defaults to learning_rate if None
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    # Muon-specific
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_eps: float = 1e-7
    muon_adjust_lr_fn: Optional[str] = "match_rms_adamw"
    muon_mantissa: bool = False
    muon_momentum_dtype: str = "fp32"  # fp32 | bf16
    scanned_layers: bool = True


class OptimizerState(NamedTuple):
    step: jnp.ndarray
    m: Any             # first moment (AdamW) or momentum buffer (Muon)
    v: Any             # second moment (AdamW) or empty placeholder (Muon)
    mantissa: Any      # uint16 low bits when muon_mantissa=True, else None


def init_optimizer_state(params: Any, opt_cfg: OptimizerConfig) -> OptimizerState:
    """Allocate zeroed optimizer state matching ``params`` PyTree structure."""
    mom_dtype = jnp.bfloat16 if (opt_cfg.muon_mantissa and opt_cfg.muon_momentum_dtype == "bf16") else jnp.float32

    def _init_m(path, p):
        pstr = _path_str(path)
        if opt_cfg.optimizer == "muon" and is_muon_param(pstr, p.shape, scanned_layers=opt_cfg.scanned_layers):
            return jnp.zeros_like(p, dtype=mom_dtype)
        return jnp.zeros_like(p, dtype=jnp.float32)

    def _init_v(path, p):
        pstr = _path_str(path)
        if opt_cfg.optimizer == "muon" and is_muon_param(pstr, p.shape, scanned_layers=opt_cfg.scanned_layers):
            return jnp.zeros((), dtype=jnp.float32)  # zero-memory scalar placeholder for Muon params
        if opt_cfg.optimizer == "adafactor" and p.ndim >= 2:
            return (
                jnp.zeros(p.shape[:-1], dtype=jnp.float32),
                jnp.zeros(p.shape[:-2] + (p.shape[-1],), dtype=jnp.float32),
            )
        return jnp.zeros_like(p, dtype=jnp.float32)

    def _init_mantissa(path, p):
        if not opt_cfg.muon_mantissa:
            return None
        pstr = _path_str(path)
        if opt_cfg.optimizer == "muon" and is_muon_param(pstr, p.shape, scanned_layers=opt_cfg.scanned_layers):
            return jnp.zeros_like(p, dtype=jnp.uint16)
        return None

    m = jax.tree_util.tree_map_with_path(_init_m, params)
    v = jax.tree_util.tree_map_with_path(_init_v, params)
    mantissa = jax.tree_util.tree_map_with_path(_init_mantissa, params) if opt_cfg.muon_mantissa else None
    return OptimizerState(step=jnp.asarray(0, dtype=jnp.int32), m=m, v=v, mantissa=mantissa)


def global_grad_norm(grads: Any) -> jnp.ndarray:
    sq = [jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)]
    return jnp.sqrt(jnp.sum(jnp.stack(sq)) if sq else jnp.asarray(0.0, dtype=jnp.float32))


def clip_grads_by_global_norm(grads: Any, max_norm: float) -> tuple[Any, jnp.ndarray]:
    norm = global_grad_norm(grads)
    if max_norm <= 0.0:
        return grads, norm
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
    clipped = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * scale).astype(g.dtype), grads)
    return clipped, norm


def optimizer_update(
    params: Any,
    grads: Any,
    opt_state: OptimizerState,
    opt_cfg: OptimizerConfig,
    *,
    lr_scale: float | jnp.ndarray = 1.0,
) -> tuple[Any, OptimizerState, jnp.ndarray]:
    """Perform one Pure JAX optimizer step (Muon+AdamW, AdamW, or Adafactor)."""
    clipped_grads, grad_norm = clip_grads_by_global_norm(grads, opt_cfg.grad_clip)
    next_step = opt_state.step + jnp.int32(1)
    step_f = next_step.astype(jnp.float32)
    base_lr = jnp.asarray(opt_cfg.learning_rate, dtype=jnp.float32) * jnp.asarray(lr_scale, dtype=jnp.float32)
    adam_lr = jnp.asarray(
        opt_cfg.learning_rate if opt_cfg.adamw_lr is None else opt_cfg.adamw_lr,
        dtype=jnp.float32,
    ) * jnp.asarray(lr_scale, dtype=jnp.float32)

    bc1 = 1.0 - (opt_cfg.beta1 ** step_f)
    bc2 = 1.0 - (opt_cfg.beta2 ** step_f)

    def _update_leaf(path, p, g, m_old, v_old, mant_old):
        pstr = _path_str(path)
        g_f32 = g.astype(jnp.float32)

        # ── Muon path for hidden 2D matrices ──
        if opt_cfg.optimizer == "muon" and is_muon_param(pstr, p.shape, scanned_layers=opt_cfg.scanned_layers):
            mom = opt_cfg.muon_momentum
            m_f32 = m_old.astype(jnp.float32)
            # lerp(m_old, g, 1 - mom) matching BatchedMuon / dense_cublas
            m_new_f32 = mom * m_f32 + (1.0 - mom) * g_f32
            m_new = m_new_f32.astype(m_old.dtype)
            upd_in = (mom * m_new_f32 + (1.0 - mom) * g_f32) if opt_cfg.muon_nesterov else m_new_f32
            orth = zeropower_via_newtonschulz(
                upd_in,
                ns_steps=opt_cfg.muon_ns_steps,
                eps=opt_cfg.muon_eps,
            ).astype(jnp.float32)
            eff_lr = base_lr * _muon_lr_multiplier(p.shape, opt_cfg.muon_adjust_lr_fn)
            decay = 1.0 - base_lr * opt_cfg.weight_decay

            if opt_cfg.muon_mantissa and mant_old is not None and p.dtype == jnp.bfloat16:
                p_f32 = reconstruct_fp32_from_bf16_mantissa(p, mant_old)
                p_f32 = p_f32 * decay - eff_lr * orth
                p_new, mant_new = split_fp32_to_bf16_mantissa(p_f32)
            else:
                p_f32 = p.astype(jnp.float32) * decay - eff_lr * orth
                p_new = p_f32.astype(p.dtype)
                mant_new = mant_old
            return p_new, m_new, v_old, mant_new

        # ── Adafactor path for >=2D params when optimizer == 'adafactor' ──
        if opt_cfg.optimizer == "adafactor" and isinstance(v_old, tuple):
            v_r, v_c = v_old
            rho = jnp.minimum(0.999, 1.0 - step_f ** -0.8)
            g2 = g_f32 * g_f32 + 1e-30
            v_r_new = rho * v_r + (1.0 - rho) * jnp.mean(g2, axis=-1)
            v_c_new = rho * v_c + (1.0 - rho) * jnp.mean(g2, axis=-2)
            v_hat = v_r_new[..., None] * v_c_new[..., None, :] / jnp.maximum(jnp.mean(v_r_new, axis=-1, keepdims=True)[..., None], 1e-30)
            upd = g_f32 * jax.lax.rsqrt(v_hat + opt_cfg.eps)
            rms = jnp.sqrt(jnp.mean(upd * upd))
            upd = upd / jnp.maximum(1.0, rms)
            wd = opt_cfg.weight_decay if p.ndim >= 2 else 0.0
            p_new = (p.astype(jnp.float32) * (1.0 - adam_lr * wd) - adam_lr * upd).astype(p.dtype)
            return p_new, m_old, (v_r_new, v_c_new), mant_old

        # ── Standard AdamW path (1D params, embeddings, LM head, or full AdamW mode) ──
        m_new = opt_cfg.beta1 * m_old.astype(jnp.float32) + (1.0 - opt_cfg.beta1) * g_f32
        v_new = opt_cfg.beta2 * v_old.astype(jnp.float32) + (1.0 - opt_cfg.beta2) * (g_f32 * g_f32)
        m_hat = m_new / bc1
        v_hat = v_new / bc2
        # Apply weight decay only to >=2D matrices (not RMSNorm / biases)
        wd = opt_cfg.weight_decay if (p.ndim >= 2 and "norm" not in pstr and "bias" not in pstr) else 0.0
        p_f32 = p.astype(jnp.float32)
        p_f32 = p_f32 * (1.0 - adam_lr * wd) - adam_lr * m_hat / (jnp.sqrt(v_hat) + opt_cfg.eps)
        return p_f32.astype(p.dtype), m_new, v_new, mant_old

    # Run leafwise update cleanly preserving PyTree structure
    mant_tree = opt_state.mantissa if opt_cfg.muon_mantissa else jax.tree_util.tree_map(lambda _: None, params)

    flat_leaves_with_paths, treedef = jax.tree_util.tree_flatten_with_path(params)
    g_leaves = jax.tree_util.tree_leaves(clipped_grads)
    m_leaves = jax.tree_util.tree_leaves(opt_state.m)
    # Handle tuple v_old for adafactor vs standard leaf
    v_leaves = (
        jax.tree_util.tree_leaves(opt_state.v, is_leaf=lambda x: isinstance(x, tuple) and len(x) == 2 and all(hasattr(a, "shape") for a in x))
        if opt_cfg.optimizer == "adafactor"
        else jax.tree_util.tree_leaves(opt_state.v)
    )
    mant_leaves = [None] * len(flat_leaves_with_paths) if not opt_cfg.muon_mantissa else jax.tree_util.tree_leaves(mant_tree, is_leaf=lambda x: x is None)

    new_p_list, new_m_list, new_v_list, new_mant_list = [], [], [], []
    for (path, p), g, m_o, v_o, mt_o in zip(flat_leaves_with_paths, g_leaves, m_leaves, v_leaves, mant_leaves):
        np_, nm_, nv_, nmt_ = _update_leaf(path, p, g, m_o, v_o, mt_o)
        new_p_list.append(np_)
        new_m_list.append(nm_)
        new_v_list.append(nv_)
        new_mant_list.append(nmt_)

    new_params = jax.tree_util.tree_unflatten(treedef, new_p_list)
    new_m = jax.tree_util.tree_unflatten(treedef, new_m_list)
    new_v = jax.tree_util.tree_unflatten(treedef, new_v_list)
    new_mant = jax.tree_util.tree_unflatten(treedef, new_mant_list) if opt_cfg.muon_mantissa else None
    return new_params, OptimizerState(step=next_step, m=new_m, v=new_v, mantissa=new_mant), grad_norm


# ═══════════════════════════════════════════════════════════════
# Learning Rate Schedules (Cosine & WSD) + Micro-Batch Accumulation
# ═══════════════════════════════════════════════════════════════

def lr_schedule_scale(
    step: int,
    total_steps: int,
    *,
    schedule: str = "cosine",
    warmup_steps: int = 0,
    decay_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Return multiplicative LR scale in ``[min_lr_ratio, 1.0]`` for Cosine or WSD."""
    total_steps = max(1, int(total_steps))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    if schedule == "wsd":
        # Warmup -> Stable (1.0) -> Cosine/Linear Decay over final decay_steps
        d_steps = decay_steps if decay_steps > 0 else max(1, int(0.1 * total_steps))
        decay_start = max(warmup_steps, total_steps - d_steps)
        if step < decay_start:
            return 1.0
        progress = min(1.0, max(0.0, (step - decay_start) / max(1, total_steps - decay_start)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    # Default: cosine
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def accumulate_gradients_scan(
    loss_and_aux_fn: Callable[[Any, Any, jax.Array], tuple[jnp.ndarray, dict[str, jnp.ndarray]]],
    params: Any,
    micro_batches: Any,
    rng_key: jax.Array,
    *,
    num_micro_batches: int,
) -> tuple[jnp.ndarray, Any, dict[str, jnp.ndarray]]:
    """Run ``num_micro_batches`` forward+backward passes inside a single ``jax.lax.scan``.

    ``micro_batches`` is a PyTree whose leading axis has size ``num_micro_batches``.
    Returns ``(mean_loss, mean_grads, mean_metrics)``.
    """
    value_and_grad_fn = jax.value_and_grad(loss_and_aux_fn, has_aux=True)
    if num_micro_batches == 1:
        mb0 = jax.tree_util.tree_map(lambda x: x[0], micro_batches)
        (loss, metrics), grads = value_and_grad_fn(params, mb0, rng_key)
        mean_grads = jax.tree_util.tree_map(lambda g, p: g.astype(p.dtype), grads, params)
        return loss.astype(jnp.float32), mean_grads, metrics

    keys = jax.random.split(rng_key, num_micro_batches)

    init_grads = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)

    def _micro_step(carry, xs):
        acc_loss, acc_grads = carry
        mb, k = xs
        (loss, metrics), grads = value_and_grad_fn(params, mb, k)
        acc_loss = acc_loss + loss.astype(jnp.float32)
        acc_grads = jax.tree_util.tree_map(lambda a, g: a + g.astype(jnp.float32), acc_grads, grads)
        return (acc_loss, acc_grads), metrics

    (sum_loss, sum_grads), all_metrics = jax.lax.scan(
        _micro_step,
        (jnp.asarray(0.0, dtype=jnp.float32), init_grads),
        (micro_batches, keys),
        length=num_micro_batches,
    )
    inv_n = jnp.asarray(1.0 / max(1, num_micro_batches), dtype=jnp.float32)
    mean_loss = sum_loss * inv_n
    mean_grads = jax.tree_util.tree_map(lambda g, p: (g * inv_n).astype(p.dtype), sum_grads, params)
    mean_metrics = jax.tree_util.tree_map(lambda m: jnp.mean(m, axis=0), all_metrics)
    return mean_loss, mean_grads, mean_metrics

"""Pure JAX differentiable training objectives: Pretrain/SFT, Early Exit, KD, DPO, GRPO/CISPO, PPO, and Code RLVR.

Numerically matches ``model/dense_cublas/objectives.py`` and ``trainer/train_*.py``.
"""
from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import JAXInstinctConfig
from .model import chunked_cross_entropy, forward, lm_head_weight
from .quant import resolve_dtype, resolve_precision


def masked_mean(x: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    m = mask.astype(jnp.float32)
    return jnp.sum(x.astype(jnp.float32) * m) / jnp.maximum(jnp.sum(m), 1.0)


def per_token_logps_and_entropy(
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    input_ids: jnp.ndarray,
    targets: jnp.ndarray,
    *,
    attention_mask: Optional[jnp.ndarray] = None,
    sequence_ids: Optional[jnp.ndarray] = None,
    rope_caches: Optional[tuple] = None,
    mesh: Optional[Any] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    lora_params: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute per-token ``(logps [B, T], entropy [B, T], aux_loss)`` chunked without ``[B,T,V]`` HBM spike."""
    out = forward(
        params,
        cfg,
        input_ids,
        attention_mask=attention_mask,
        sequence_ids=sequence_ids,
        compute_logits=False,
        rope_caches=rope_caches,
        mesh=mesh,
        rng_key=rng_key,
        training=training,
        lora_params=lora_params,
        lora_scale=lora_scale,
    )
    _, logps, ent = chunked_cross_entropy(
        out.hidden_states,
        lm_head_weight(params, cfg),
        targets,
        chunk_size=cfg.loss_chunk_size,
        compute_dtype=resolve_dtype(cfg.compute_dtype),
        precision=resolve_precision(cfg.matmul_precision),
        return_per_token=True,
    )
    return logps, ent, out.aux_loss


# ═══════════════════════════════════════════════════════════════
# 1. Pretrain / SFT / LoRA Loss (Chunked CE + Early Exit + MoE Aux)
# ═══════════════════════════════════════════════════════════════

def pretrain_sft_loss(
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    batch: dict[str, jnp.ndarray],
    *,
    rope_caches: Optional[tuple] = None,
    mesh: Optional[Any] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = True,
    lora_params: Optional[dict[str, Any]] = None,
    lora_scale: float = 1.0,
    num_steps: Optional[int | tuple[int, int]] = None,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    input_ids = batch["input_ids"]
    targets = batch["labels"]
    loss_mask = batch.get("loss_mask")
    attention_mask = batch.get("attention_mask")
    sequence_ids = batch.get("sequence_ids")
    position_ids = batch.get("position_ids")

    use_early = len(cfg.early_exit_layers) > 0 and cfg.early_exit_loss_weight > 0.0
    out = forward(
        params,
        cfg,
        input_ids,
        attention_mask=attention_mask,
        sequence_ids=sequence_ids,
        position_ids=position_ids,
        compute_logits=False,
        return_early_exit=use_early,
        rope_caches=rope_caches,
        mesh=mesh,
        rng_key=rng_key,
        training=training,
        lora_params=lora_params,
        lora_scale=lora_scale,
        num_steps=num_steps,
    )
    head_w = lm_head_weight(params, cfg)
    compute_dtype = resolve_dtype(cfg.compute_dtype)
    precision = resolve_precision(cfg.matmul_precision)
    ce_loss, _, _ = chunked_cross_entropy(
        out.hidden_states,
        head_w,
        targets,
        loss_mask=loss_mask,
        chunk_size=cfg.loss_chunk_size,
        compute_dtype=compute_dtype,
        precision=precision,
    )

    early_loss = jnp.asarray(0.0, dtype=jnp.float32)
    if use_early and out.early_exit_hidden:
        ee_losses = [
            chunked_cross_entropy(
                eh,
                head_w,
                targets,
                loss_mask=loss_mask,
                chunk_size=cfg.loss_chunk_size,
                compute_dtype=compute_dtype,
                precision=precision,
            )[0]
            for eh in out.early_exit_hidden
        ]
        early_loss = jnp.mean(jnp.stack(ee_losses))

    total = ce_loss + out.aux_loss + cfg.early_exit_loss_weight * early_loss
    metrics = {
        "loss": total,
        "ce_loss": ce_loss,
        "aux_loss": out.aux_loss,
        "early_exit_loss": early_loss,
    }
    return total, metrics


# ═══════════════════════════════════════════════════════════════
# 2. Knowledge Distillation (CE + Temperature-Scaled KL)
# ═══════════════════════════════════════════════════════════════

def distillation_loss_from_logits(
    student_logits: jnp.ndarray,
    teacher_logits: jnp.ndarray,
    labels: jnp.ndarray,
    *,
    loss_mask: Optional[jnp.ndarray] = None,
    alpha: float = 0.5,
    temperature: float = 2.0,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    valid = (labels >= 0).astype(jnp.float32)
    if loss_mask is not None:
        valid = valid * loss_mask.astype(jnp.float32)
    safe_labels = jnp.where(labels >= 0, labels, 0)

    s_f32 = student_logits.astype(jnp.float32)
    t_f32 = jax.lax.stop_gradient(teacher_logits.astype(jnp.float32))

    # Standard CE on student
    s_lse = jax.scipy.special.logsumexp(s_f32, axis=-1)
    tgt_logit = jnp.take_along_axis(s_f32, safe_labels[..., None], axis=-1)[..., 0]
    ce = masked_mean(-(tgt_logit - s_lse), valid)

    # Temperature-scaled forward KL: sum(p_t * (log p_t - log p_s)) * T^2
    t_logp = jax.nn.log_softmax(t_f32 / temperature, axis=-1)
    s_logp = jax.nn.log_softmax(s_f32 / temperature, axis=-1)
    kl_tok = jnp.sum(jnp.exp(t_logp) * (t_logp - s_logp), axis=-1) * (temperature * temperature)
    kl = masked_mean(kl_tok, valid)

    total = alpha * ce + (1.0 - alpha) * kl
    return total, {"loss": total, "ce_loss": ce, "kl_loss": kl}


# ═══════════════════════════════════════════════════════════════
# 3. Direct Preference Optimization (DPO)
# ═══════════════════════════════════════════════════════════════

def dpo_loss_from_logps(
    policy_seq_logps: jnp.ndarray,
    reference_seq_logps: jnp.ndarray,
    *,
    beta: float = 0.1,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Compute DPO loss where first half of batch is chosen and second half is rejected."""
    n = policy_seq_logps.shape[0]
    if n % 2 != 0:
        raise ValueError("DPO batch must have even size: chosen rows followed by rejected rows")
    half = n // 2
    pi_c, pi_r = policy_seq_logps[:half], policy_seq_logps[half:]
    ref_c, ref_r = jax.lax.stop_gradient(reference_seq_logps[:half]), jax.lax.stop_gradient(reference_seq_logps[half:])
    margin = (pi_c - pi_r) - (ref_c - ref_r)
    loss = jnp.mean(jax.nn.softplus(-beta * margin))
    reward_acc = jnp.mean((margin > 0).astype(jnp.float32))
    return loss, {"loss": loss, "margin": jnp.mean(margin), "reward_acc": reward_acc}


# ═══════════════════════════════════════════════════════════════
# 4. GRPO / DAPO (Clip-Higher) / CISPO
# ═══════════════════════════════════════════════════════════════

def grpo_cispo_loss(
    current_logps: jnp.ndarray,
    old_logps: jnp.ndarray,
    reference_logps: Optional[jnp.ndarray],
    advantages: jnp.ndarray,
    mask: jnp.ndarray,
    *,
    beta: float = 0.04,
    epsilon: float = 0.2,
    epsilon_high: float = 0.28,
    cispo_clip_high: float = 5.0,
    kind: str = "grpo",
    token_level_norm: bool = True,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Pure JAX GRPO / DAPO (Clip-Higher) / CISPO objective."""
    old_sg = jax.lax.stop_gradient(old_logps.astype(jnp.float32))
    cur = current_logps.astype(jnp.float32)
    ratio = jnp.exp(jnp.clip(cur - old_sg, -20.0, 20.0))
    adv = advantages.astype(jnp.float32)
    if adv.ndim == 1:
        adv = adv[:, None]

    if kind == "cispo":
        surrogate = jax.lax.stop_gradient(jnp.clip(ratio, 0.0, cispo_clip_high)) * adv * cur
    elif kind == "grpo":
        clipped = jnp.clip(ratio, 1.0 - epsilon, 1.0 + epsilon_high)
        surrogate = jnp.minimum(ratio * adv, clipped * adv)
    else:
        raise ValueError(f"Unknown GRPO objective kind: {kind!r}")

    if reference_logps is not None and beta > 0.0:
        ref_sg = jax.lax.stop_gradient(reference_logps.astype(jnp.float32))
        delta = jnp.clip(ref_sg - cur, -20.0, 20.0)
        kl = jnp.exp(delta) - delta - 1.0
    else:
        kl = jnp.zeros_like(cur)

    per_tok_loss = -(surrogate - beta * kl)
    m = mask.astype(jnp.float32)
    if token_level_norm:
        loss = masked_mean(per_tok_loss, m)
    else:
        seq_loss = jnp.sum(per_tok_loss * m, axis=-1) / jnp.maximum(jnp.sum(m, axis=-1), 1.0)
        loss = jnp.mean(seq_loss)

    approx_kl = masked_mean(0.5 * jnp.square(cur - old_sg), m)
    return loss, {
        "loss": loss,
        "kl": masked_mean(kl, m),
        "approx_kl": approx_kl,
        "ratio_mean": masked_mean(ratio, m),
    }


def positive_dominant_rlvr_loss(
    current_logps: jnp.ndarray,
    old_logps: jnp.ndarray,
    advantages: jnp.ndarray,
    mask: jnp.ndarray,
    *,
    epsilon_low: float = 0.20,
    epsilon_high: float = 0.28,
    neg_ratio: float = 0.05,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Positive-Dominant Online RFT-RL objective from ``trainer/train_code_rlvr.py``.

    Caps negative advantage token mass to at most ``neg_ratio`` of positive token mass
    to prevent entropy explosion on long failing trajectories.
    """
    adv = advantages.astype(jnp.float32)
    if adv.ndim == 1:
        adv = adv[:, None]
    m = mask.astype(jnp.float32)
    pos_mass = jnp.sum(jnp.where(adv > 0.0, m, 0.0))
    neg_mass = jnp.sum(jnp.where(adv < 0.0, m, 0.0))
    neg_scale = jnp.where(
        neg_mass > 0.0,
        jnp.minimum(1.0, (neg_ratio * pos_mass) / jnp.maximum(neg_mass, 1.0)),
        0.0,
    )
    eff_adv = jnp.where(adv < 0.0, adv * neg_scale, adv)
    loss, metrics = grpo_cispo_loss(
        current_logps,
        old_logps,
        None,
        eff_adv,
        m,
        beta=0.0,
        epsilon=epsilon_low,
        epsilon_high=epsilon_high,
        kind="grpo",
        token_level_norm=True,
    )
    metrics["neg_scale"] = neg_scale
    return loss, metrics


# ═══════════════════════════════════════════════════════════════
# 5. PPO (Clipped Policy + Clipped Value + GAE)
# ═══════════════════════════════════════════════════════════════

def ppo_loss(
    current_logps: jnp.ndarray,
    old_logps: jnp.ndarray,
    reference_logps: jnp.ndarray,
    values: jnp.ndarray,
    old_values: jnp.ndarray,
    advantages: jnp.ndarray,
    returns: jnp.ndarray,
    mask: jnp.ndarray,
    *,
    clip_epsilon: float = 0.2,
    cliprange_value: float = 0.2,
    kl_coef: float = 0.02,
    vf_coef: float = 0.5,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    cur = current_logps.astype(jnp.float32)
    old_sg = jax.lax.stop_gradient(old_logps.astype(jnp.float32))
    ref_sg = jax.lax.stop_gradient(reference_logps.astype(jnp.float32))
    adv = jax.lax.stop_gradient(advantages.astype(jnp.float32))
    ret = jax.lax.stop_gradient(returns.astype(jnp.float32))
    v = values.astype(jnp.float32)
    v_old = jax.lax.stop_gradient(old_values.astype(jnp.float32))
    m = mask.astype(jnp.float32)

    ratio = jnp.exp(jnp.clip(cur - old_sg, -20.0, 20.0))
    delta = jnp.clip(ref_sg - cur, -20.0, 20.0)
    kl = jnp.exp(delta) - delta - 1.0

    pg_loss1 = -adv * ratio
    pg_loss2 = -adv * jnp.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy_loss = masked_mean(jnp.maximum(pg_loss1, pg_loss2) + kl_coef * kl, m)

    v_clipped = v_old + jnp.clip(v - v_old, -cliprange_value, cliprange_value)
    vf_loss1 = jnp.square(v - ret)
    vf_loss2 = jnp.square(v_clipped - ret)
    value_loss = 0.5 * masked_mean(jnp.maximum(vf_loss1, vf_loss2), m)

    approx_kl = masked_mean(0.5 * jnp.square(cur - old_sg), m)
    total = policy_loss + vf_coef * value_loss
    return total, {
        "loss": total,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "approx_kl": approx_kl,
    }


def compute_group_advantages(rewards: np.ndarray, group_size: int) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float32).reshape(-1, group_size)
    return ((r - r.mean(axis=-1, keepdims=True)) / (r.std(axis=-1, keepdims=True) + 1e-4)).reshape(-1)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
    *,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Terminal-reward Generalized Advantage Estimation matching ``model/dense_cublas/objectives.py``."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    b, t_len = values.shape
    adv = np.zeros_like(values)
    running = np.zeros(b, dtype=np.float32)
    last = np.where(mask != 0, np.arange(t_len)[None, :], -1).max(axis=-1)
    for t in range(t_len - 1, -1, -1):
        valid = mask[:, t]
        next_valid = mask[:, t + 1] if t + 1 < t_len else np.zeros_like(valid)
        nxt = values[:, t + 1] if t + 1 < t_len else np.zeros_like(valid)
        r_t = rewards * (last == t)
        delta = r_t + gamma * nxt * next_valid - values[:, t]
        running = (delta + gamma * lam * running * next_valid) * valid
        adv[:, t] = running
    returns = adv + values
    selected = adv[mask.astype(bool)]
    if selected.size:
        adv = (adv - selected.mean()) / np.sqrt(selected.var() + 1e-8) * mask
    return adv.astype(np.float32), returns.astype(np.float32)

"""Unified named trainability policy for Dense, Dense-Residual Control, and Shared-MoE pilots.

Shared across SFT (``train_packed_sft_pt.py``), RLVR (``train_code_rlvr.py``),
and OPD (``train_opd.py``) so frozen tensors, zero-decay new down projections,
independent router LR, and delayed router activation behave identically everywhere.
"""
from __future__ import annotations

from typing import Any

import torch

from model.model_instinct import MOEFeedForward

TRAIN_POLICIES = (
    "full",
    "moe_pilot_down_only",
    "moe_pilot_down_and_router",
    "dense_control_down_only",
    "routed_all",
)


def is_router_param(name: str) -> bool:
    return ".mlp.gate." in name or name.endswith("mlp.gate.weight")


def is_routed_down_param(name: str) -> bool:
    return ".mlp.experts." in name and name.endswith(".down_proj.weight")


def is_routed_input_param(name: str) -> bool:
    return ".mlp.experts." in name and (
        name.endswith(".gate_proj.weight") or name.endswith(".up_proj.weight")
    )


def is_residual_down_param(name: str) -> bool:
    return name.endswith(".mlp.residual_expert.down_proj.weight")


def is_zero_decay_adapter_param(name: str) -> bool:
    """New zero-initialized down projections use zero weight decay by design."""
    return is_routed_down_param(name) or is_residual_down_param(name)


def classify_param_for_policy(name: str, policy: str, *, router_active: bool = True) -> tuple[bool, str]:
    """Return ``(trainable, role)`` for ``name`` under ``policy``.

    Roles: ``'down'``, ``'router'``, ``'routed_in'``, ``'trunk'``, ``'frozen'``.
    """
    if policy not in TRAIN_POLICIES:
        raise ValueError(f"Unknown train_policy {policy!r}; expected one of {TRAIN_POLICIES}")
    if policy == "full":
        if is_router_param(name):
            return True, "router"
        if is_routed_down_param(name) or is_residual_down_param(name):
            return True, "down"
        if is_routed_input_param(name):
            return True, "routed_in"
        return True, "trunk"
    if policy == "moe_pilot_down_only":
        if is_routed_down_param(name):
            return True, "down"
        return False, "frozen"
    if policy == "moe_pilot_down_and_router":
        if is_routed_down_param(name):
            return True, "down"
        if is_router_param(name):
            return bool(router_active), ("router" if router_active else "frozen")
        return False, "frozen"
    if policy == "dense_control_down_only":
        if is_residual_down_param(name):
            return True, "down"
        return False, "frozen"
    if policy == "routed_all":
        if is_routed_down_param(name):
            return True, "down"
        if is_routed_input_param(name):
            return True, "routed_in"
        if is_router_param(name):
            return bool(router_active), ("router" if router_active else "frozen")
        return False, "frozen"
    raise AssertionError("unreachable")


def apply_train_policy(
    model: torch.nn.Module,
    policy: str,
    *,
    router_active: bool = True,
    disable_aux_when_router_frozen: bool = True,
) -> dict[str, Any]:
    """Enforce exact ``requires_grad`` whitelist and MoE aux-loss toggle on ``model``."""
    if policy not in TRAIN_POLICIES:
        raise ValueError(f"Unknown train_policy {policy!r}; expected one of {TRAIN_POLICIES}")

    trainable_names: list[str] = []
    frozen_names: list[str] = []
    role_counts: dict[str, int] = {}
    trainable_params = 0
    total_params = 0

    for name, p in model.named_parameters():
        total_params += p.numel()
        want_grad, role = classify_param_for_policy(name, policy, router_active=router_active)
        p.requires_grad_(want_grad)
        role_counts[role] = role_counts.get(role, 0) + 1
        if want_grad:
            trainable_names.append(name)
            trainable_params += p.numel()
        else:
            p.grad = None
            frozen_names.append(name)

    if not trainable_names:
        raise ValueError(
            f"train_policy={policy!r} matched 0 trainable parameters! "
            "Check that model architecture matches policy."
        )

    # Strict whitelist verification so accidental extra parameters can never slip in.
    if policy == "moe_pilot_down_only":
        bad = [n for n in trainable_names if not is_routed_down_param(n)]
        if bad:
            raise AssertionError(f"Unexpected trainable params under moe_pilot_down_only: {bad[:5]}")
    elif policy == "moe_pilot_down_and_router":
        bad = [n for n in trainable_names if not (is_routed_down_param(n) or (router_active and is_router_param(n)))]
        if bad:
            raise AssertionError(f"Unexpected trainable params under moe_pilot_down_and_router: {bad[:5]}")
    elif policy == "dense_control_down_only":
        bad = [n for n in trainable_names if not is_residual_down_param(n)]
        if bad:
            raise AssertionError(f"Unexpected trainable params under dense_control_down_only: {bad[:5]}")

    # Keep router gates in FP32 even if trunk is BF16, and disable aux_loss while
    # routers are frozen during warmup so routers stay locked to initial assignment.
    for mod in model.modules():
        if isinstance(mod, MOEFeedForward):
            mod.disable_aux_loss = bool(disable_aux_when_router_frozen and not router_active)
            if mod.gate.weight.dtype != torch.float32 and mod.gate.weight.requires_grad:
                mod.gate.weight.data = mod.gate.weight.data.float()

    return {
        "policy": policy,
        "router_active": bool(router_active),
        "trainable_tensors": len(trainable_names),
        "frozen_tensors": len(frozen_names),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "role_counts": role_counts,
        "trainable_names": trainable_names,
    }


def build_policy_param_groups(
    named_params: list[tuple[str, torch.nn.Parameter]],
    *,
    base_lr: float,
    weight_decay: float = 0.01,
    router_lr: float | None = None,
    routed_lr_scale: float = 1.0,
    zero_decay_adapter_down: bool = True,
) -> list[dict[str, Any]]:
    """Build optimizer param groups with independent router LR and zero-decay new downs.

    Note: ``router_lr`` sets an explicit learning rate ratio ``router_lr / base_lr``
    for ``mlp.gate.weight`` (independent of ``routed_lr_scale``). New zero-initialized
    down projections use ``weight_decay = 0.0`` when ``zero_decay_adapter_down=True``.
    """
    if base_lr <= 0.0:
        raise ValueError(f"base_lr must be > 0, got {base_lr}")
    router_mult = (float(router_lr) / float(base_lr)) if router_lr is not None else float(routed_lr_scale)
    buckets: dict[tuple[float, float, str], list[torch.nn.Parameter]] = {}
    for name, p in named_params:
        if not p.requires_grad:
            continue
        no_wd = (
            (p.ndim < 2)
            or ("embed_tokens" in name)
            or ("lm_head" in name)
            or ("norm" in name)
            or is_router_param(name)
            or (zero_decay_adapter_down and is_zero_decay_adapter_param(name))
        )
        wd = 0.0 if no_wd else float(weight_decay)
        if is_router_param(name):
            lr_mult, role = router_mult, "router"
        elif is_routed_down_param(name) or is_residual_down_param(name):
            lr_mult, role = (float(routed_lr_scale) if routed_lr_scale != 1.0 else 1.0), "down"
        elif is_routed_input_param(name):
            lr_mult, role = float(routed_lr_scale), "routed_in"
        else:
            lr_mult, role = 1.0, "trunk"
        buckets.setdefault((wd, lr_mult, role), []).append(p)
    return [
        {"params": params, "weight_decay": wd, "lr": base_lr * lr_mult, "lr_mult": lr_mult, "role": role}
        for (wd, lr_mult, role), params in buckets.items()
    ]

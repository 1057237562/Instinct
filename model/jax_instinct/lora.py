"""Pure JAX LoRA adapters supporting both scanned ``[L, ...]`` and unrolled backbones."""
from __future__ import annotations

from typing import Any, Iterable

import jax
import jax.numpy as jnp

from .config import JAXInstinctConfig
from .quant import resolve_dtype


DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _init_lora_pair(
    key: jax.Array,
    weight_shape: tuple[int, ...],
    rank: int,
    dtype: jnp.dtype,
    *,
    leading_layers: int = 0,
) -> dict[str, jnp.ndarray]:
    if leading_layers > 0:
        out_dim, in_dim = weight_shape[1], weight_shape[2]
        a_shape = (leading_layers, rank, in_dim)
        b_shape = (leading_layers, out_dim, rank)
    else:
        out_dim, in_dim = weight_shape[0], weight_shape[1]
        a_shape = (rank, in_dim)
        b_shape = (out_dim, rank)
    std = (1.0 / (in_dim ** 0.5))
    lora_a = (jax.random.normal(key, a_shape, dtype=jnp.float32) * std).astype(dtype)
    lora_b = jnp.zeros(b_shape, dtype=dtype)
    return {"lora_A": lora_a, "lora_B": lora_b}


def init_lora_params(
    base_params: dict[str, Any],
    cfg: JAXInstinctConfig,
    key: jax.Array,
    *,
    rank: int = 16,
    target_modules: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> dict[str, Any]:
    """Build a LoRA adapter PyTree mirroring ``base_params`` for targeted projections."""
    targets = set(target_modules)
    dtype = resolve_dtype(cfg.param_dtype)
    keys = iter(jax.random.split(key, 512))

    def _build_layer(layer_dict: dict[str, Any], leading: int = 0) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for section in ("self_attn", "linear_attn", "mlp"):
            if section not in layer_dict:
                continue
            sec_lora: dict[str, Any] = {}
            for name, w in layer_dict[section].items():
                if name in targets and hasattr(w, "shape") and (w.ndim == (3 if leading > 0 else 2)):
                    sec_lora[name] = _init_lora_pair(next(keys), tuple(w.shape), rank, dtype, leading_layers=leading)
            if sec_lora:
                out[section] = sec_lora
        return out

    lora: dict[str, Any] = {}
    if "layers_scanned" in base_params:
        lora["layers_scanned"] = _build_layer(base_params["layers_scanned"], leading=cfg.num_hidden_layers)
    elif "layers" in base_params:
        lora["layers"] = tuple(_build_layer(lp, leading=0) for lp in base_params["layers"])
    else:
        for group in ("prelude", "recurrent_block", "coda"):
            if group in base_params:
                lora[group] = tuple(_build_layer(lp, leading=0) for lp in base_params[group])
        if "loop_block" in base_params:
            lora["loop_block"] = _build_layer(base_params["loop_block"], leading=0)
        if "input_adapter" in base_params and "input_adapter" in targets:
            w = base_params["input_adapter"]
            lora["input_adapter"] = _init_lora_pair(next(keys), tuple(w.shape), rank, dtype, leading_layers=0)
    return lora


def merge_lora_params(
    base_params: dict[str, Any],
    lora_params: dict[str, Any],
    *,
    lora_scale: float = 1.0,
    subtract: bool = False,
) -> dict[str, Any]:
    """Merge (or unmerge when ``subtract=True``) LoRA adapters into base weights."""
    sign = -lora_scale if subtract else lora_scale

    def _merge_layer(base_l: dict[str, Any], lora_l: dict[str, Any], scanned: bool) -> dict[str, Any]:
        merged = dict(base_l)
        for section, sec_lora in lora_l.items():
            if section not in merged or not isinstance(merged[section], dict):
                continue
            sec_out = dict(merged[section])
            for name, pair in sec_lora.items():
                w = sec_out[name]
                a, b = pair["lora_A"].astype(jnp.float32), pair["lora_B"].astype(jnp.float32)
                if scanned:
                    delta = jnp.einsum("lor,lri->loi", b, a)
                else:
                    delta = jnp.einsum("or,ri->oi", b, a)
                sec_out[name] = (w.astype(jnp.float32) + sign * delta).astype(w.dtype)
            merged[section] = sec_out
        return merged

    out = dict(base_params)
    if "layers_scanned" in lora_params and "layers_scanned" in out:
        out["layers_scanned"] = _merge_layer(out["layers_scanned"], lora_params["layers_scanned"], scanned=True)
    if "layers" in lora_params and "layers" in out:
        out["layers"] = tuple(
            _merge_layer(bl, ll, scanned=False) for bl, ll in zip(out["layers"], lora_params["layers"])
        )
    for group in ("prelude", "recurrent_block", "coda"):
        if group in lora_params and group in out:
            out[group] = tuple(
                _merge_layer(bl, ll, scanned=False) for bl, ll in zip(out[group], lora_params[group])
            )
    if "loop_block" in lora_params and "loop_block" in out:
        out["loop_block"] = _merge_layer(out["loop_block"], lora_params["loop_block"], scanned=False)
    if "input_adapter" in lora_params and "input_adapter" in out:
        w = out["input_adapter"]
        a = lora_params["input_adapter"]["lora_A"].astype(jnp.float32)
        b = lora_params["input_adapter"]["lora_B"].astype(jnp.float32)
        out["input_adapter"] = (w.astype(jnp.float32) + sign * jnp.einsum("or,ri->oi", b, a)).astype(w.dtype)
    return out

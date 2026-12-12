"""Cloud TPU 2D SPMD (FSDP x Tensor Parallel) mesh and PartitionSpec helpers.

Follows MaxText / Megatron-style 2D parameter partitioning on ``Mesh(devices, ('fsdp', 'tp'))``:
- Row/output-parallel projections (q/k/v, gate/up, embed/lm_head): ``P('tp', 'fsdp')``
- Column/input-parallel projections (o_proj, down_proj): ``P('fsdp', 'tp')``
- Scanned layer arrays prepend ``None`` for the leading layer axis.
- MoE expert stacks ``[E, out, in]`` shard experts/hidden across ``('fsdp', 'tp')``.
- Activations use ``P('fsdp', None, None)`` (replicated hidden) or ``P('fsdp', None, 'tp')``.
- Divisibility is checked automatically per tensor so small unit-test shapes or
  single-device runs fall back gracefully without shape-divisibility errors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


@dataclass(frozen=True)
class MeshConfig:
    fsdp: int = -1  # -1 = auto fill remaining devices
    tp: int = 1
    axis_names: tuple[str, str] = ("fsdp", "tp")


def create_mesh(
    fsdp: int = -1,
    tp: int = 1,
    *,
    devices: Optional[list[jax.Device]] = None,
    axis_names: tuple[str, str] = ("fsdp", "tp"),
) -> Mesh:
    """Build a 2D ``(fsdp, tp)`` JAX device mesh for TPU pods, multi-GPU, or CPU."""
    devs = list(jax.devices() if devices is None else devices)
    n = len(devs)
    if tp < 1:
        raise ValueError(f"tp must be >= 1, got {tp}")
    if fsdp == -1:
        if n % tp != 0:
            raise ValueError(f"Device count {n} is not divisible by tp={tp}")
        fsdp = n // tp
    if fsdp * tp != n:
        raise ValueError(f"Mesh shape ({fsdp}, {tp}) does not match device count {n}")
    mesh_devices = np.asarray(devs).reshape(fsdp, tp)
    return Mesh(mesh_devices, axis_names=axis_names)


def _fit_pspec(shape: tuple[int, ...], spec: tuple[Optional[str], ...], mesh: Mesh) -> P:
    """Drop any axis partition whose tensor dimension is not divisible by mesh axis size."""
    if len(spec) < len(shape):
        spec = spec + (None,) * (len(shape) - len(spec))
    elif len(spec) > len(shape):
        spec = spec[: len(shape)]
    fitted = []
    for dim, axis in zip(shape, spec):
        if axis is None:
            fitted.append(None)
        else:
            axis_size = mesh.shape.get(axis, 1)
            if axis_size > 1 and dim % axis_size == 0:
                fitted.append(axis)
            else:
                fitted.append(None)
    return P(*fitted)


def _rule_for_leaf(key_path: tuple[str, ...], shape: tuple[int, ...], is_scanned: bool) -> tuple[Optional[str], ...]:
    """Return logical PartitionSpec axes for a parameter leaf."""
    if len(shape) == 0:
        return ()
    name = "/".join(key_path)
    leaf = key_path[-1] if key_path else ""
    prefix = (None,) if is_scanned else ()
    inner_ndim = len(shape) - len(prefix)

    # 1D weights (RMSNorm, biases, dt_bias, A_log) -> replicated or FSDP
    if inner_ndim <= 1:
        return prefix + (None,) * inner_ndim

    # Embedding / LM head: [vocab, hidden]
    if "embed_tokens" in name or "lm_head" in name or "loop_pos_embed" in name:
        return ("tp", "fsdp")

    # LoRA adapters: A is [rank, in], B is [out, rank]
    if leaf == "lora_A":
        return prefix + (None, "fsdp")
    if leaf == "lora_B":
        return prefix + ("tp", None)

    # 3D MoE expert weights: [E, out, in]
    if inner_ndim == 3 and ("experts" in name or leaf in ("gate_w", "up_w", "down_w")):
        if "down" in leaf or "down_proj" in name:
            return prefix + (None, "fsdp", "tp")
        return prefix + (None, "tp", "fsdp")

    # Depthwise Conv1d: [channels, kernel] or [channels, 1, kernel]
    if "conv1d" in name:
        return prefix + ("tp",) + (None,) * (inner_ndim - 1)

    # 2D projections: weights stored as [out_features, in_features] (PyTorch convention)
    if inner_ndim == 2:
        # Column/input-parallel: input dimension is sharded across TP
        if any(tok in name for tok in ("o_proj", "down_proj", "out_proj")):
            return prefix + ("fsdp", "tp")
        # Row/output-parallel: output dimension is sharded across TP
        if any(
            tok in name
            for tok in (
                "q_proj",
                "k_proj",
                "v_proj",
                "gate_proj",
                "up_proj",
                "in_proj_qkv",
                "in_proj_z",
                "input_adapter",
            )
        ):
            return prefix + ("tp", "fsdp")
        # Small gates / router / mHC projections -> shard over fsdp only
        return prefix + (None, "fsdp")

    return prefix + (None,) * inner_ndim


def _path_strings(path: tuple[Any, ...]) -> tuple[str, ...]:
    parts = []
    for entry in path:
        if hasattr(entry, "key"):
            parts.append(str(entry.key))
        elif hasattr(entry, "idx"):
            parts.append(str(entry.idx))
        elif hasattr(entry, "name"):
            parts.append(str(entry.name))
        else:
            parts.append(str(entry))
    return tuple(parts)


def infer_param_pspecs(params: Any, mesh: Mesh, *, scanned_layers: bool = False) -> Any:
    """Infer a PyTree of ``PartitionSpec`` matching ``params``."""

    def _for_leaf(path, leaf):
        if not hasattr(leaf, "shape"):
            return P()
        str_path = _path_strings(path)
        is_scanned = scanned_layers and ("layers_scanned" in str_path)
        raw = _rule_for_leaf(str_path, tuple(leaf.shape), is_scanned=is_scanned)
        return _fit_pspec(tuple(leaf.shape), raw, mesh)

    return jax.tree_util.tree_map_with_path(_for_leaf, params)


def infer_param_sharding(params: Any, mesh: Mesh, *, scanned_layers: bool = False) -> Any:
    """Infer a PyTree of ``NamedSharding`` matching ``params``."""
    pspecs = infer_param_pspecs(params, mesh, scanned_layers=scanned_layers)
    return jax.tree_util.tree_map(lambda p: NamedSharding(mesh, p), pspecs)


def shard_pytree(tree: Any, mesh: Mesh, *, scanned_layers: bool = False) -> Any:
    """Place a PyTree of arrays onto ``mesh`` with inferred 2D FSDP x TP sharding."""
    shardings = infer_param_sharding(tree, mesh, scanned_layers=scanned_layers)
    return jax.tree_util.tree_map(
        lambda x, s: jax.device_put(x, s) if hasattr(x, "shape") else x,
        tree,
        shardings,
    )


def batch_sharding(mesh: Mesh, ndim: int = 2) -> NamedSharding:
    """Data-parallel sharding over the FSDP axis: ``P('fsdp', None, ...)``."""
    spec = ("fsdp",) + (None,) * max(0, ndim - 1)
    return NamedSharding(mesh, P(*spec))


def shard_constraint(x: jnp.ndarray, spec: P, mesh: Optional[Mesh] = None) -> jnp.ndarray:
    """Apply ``with_sharding_constraint`` only when an active multi-device mesh is given."""
    if mesh is None or mesh.size <= 1:
        return x
    fitted = _fit_pspec(tuple(x.shape), tuple(spec), mesh)
    return jax.lax.with_sharding_constraint(x, NamedSharding(mesh, fitted))

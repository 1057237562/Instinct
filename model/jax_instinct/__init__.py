"""Pure JAX Cloud-TPU-optimized implementation of Instinct.

Supports all Instinct backbones (Dense, MoE, GatedDeltaNet Linear Attention,
RecurrsiveInstinct / Looped) with:
- 2D SPMD (FSDP x TP) sharding via ``jax.sharding.Mesh`` / ``NamedSharding``
- Cloud TPU Pallas Splash Attention + packed document ``SegmentIds``
- MXU BF16 / INT8 (AQT-style) / FP8 (E4M3/E5M2) quantized linear & KV cache
- ``jax.lax.scan`` over stacked layers for fast XLA compilation + ``jax.remat``
- Pure JAX Muon (vectorized Newton-Schulz + optional BF16/uint16 mantissa split)
  and AdamW/Adafactor optimizers
- Exact bidirectional checkpoint interoperability with PyTorch ``.pth`` and
  native cuBLAS ``.npz`` formats
"""
from .config import JAXInstinctConfig
from .sharding import (
    MeshConfig,
    create_mesh,
    infer_param_sharding,
    shard_constraint,
    shard_pytree,
)
from .model import (
    init_params,
    forward,
    forward_logits,
    chunked_cross_entropy,
    count_params,
)

__all__ = [
    "JAXInstinctConfig",
    "MeshConfig",
    "create_mesh",
    "infer_param_sharding",
    "shard_constraint",
    "shard_pytree",
    "init_params",
    "forward",
    "forward_logits",
    "chunked_cross_entropy",
    "count_params",
]

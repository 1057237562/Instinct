"""TPU MXU quantization primitives (BF16 / INT8 AQT-style / FP8 E4M3 & E5M2) in Pure JAX.

Designed for Cloud TPU v4 / v5e / v5p / v6e:
- ``bf16`` / ``none``: native BF16/FP32 ``dot_general`` with configurable precision.
- ``int8``: symmetric per-token x per-channel INT8 ``dot_general`` with INT32
  accumulation and custom VJP (doubles MXU throughput on TPU v5e/v5p/v6e!).
- ``fp8_e4m3`` / ``fp8_e5m2``: dynamic-scaled FP8 ``dot_general`` with custom VJP
  (native on TPU v5p/v6e and Hopper/Blackwell GPUs).
- KV cache quantization helpers for ``fp32``, ``bf16``, ``fp16``, ``int8``, ``fp8_e4m3``, ``fp8_e5m2``.
"""
from __future__ import annotations

from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp


_DTYPE_MAP = {
    "fp32": jnp.float32,
    "float32": jnp.float32,
    "bf16": jnp.bfloat16,
    "bfloat16": jnp.bfloat16,
    "fp16": jnp.float16,
    "float16": jnp.float16,
}


def resolve_dtype(name: str) -> jnp.dtype:
    key = str(name).lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def resolve_precision(name: str) -> jax.lax.Precision:
    key = str(name).lower()
    if key == "highest":
        return jax.lax.Precision.HIGHEST
    if key == "high":
        return jax.lax.Precision.HIGH
    return jax.lax.Precision.DEFAULT


def _quantize_int8(x: jnp.ndarray, axis: int = -1) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Symmetric absmax INT8 quantization along ``axis``."""
    amax = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    scale = jnp.maximum(amax / 127.0, 1e-8).astype(jnp.float32)
    q = jnp.clip(jnp.round(x.astype(jnp.float32) / scale), -127.0, 127.0).astype(jnp.int8)
    return q, scale


def _fp8_spec(mode: str):
    if mode == "fp8_e4m3":
        return jnp.float8_e4m3fn, 448.0
    if mode == "fp8_e5m2":
        return jnp.float8_e5m2, 57344.0
    raise ValueError(f"Unknown FP8 mode: {mode}")


def _quantize_fp8(x: jnp.ndarray, fp8_dtype, fp8_max: float, axis: int = -1) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Dynamic per-row/channel FP8 quantization with absmax scaling."""
    amax = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    scale = jnp.maximum(amax / fp8_max, 1e-12).astype(jnp.float32)
    scaled = jnp.clip(x.astype(jnp.float32) / scale, -fp8_max, fp8_max)
    return scaled.astype(fp8_dtype), scale


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _int8_matmul(x: jnp.ndarray, w: jnp.ndarray, precision: jax.lax.Precision) -> jnp.ndarray:
    """Compute ``x @ w.T`` via INT8xINT8 -> INT32 MXU matmul with per-row/per-col scales.

    ``x`` has shape ``[..., in_dim]``, ``w`` has shape ``[out_dim, in_dim]``.
    """
    out_dtype = x.dtype
    x_2d = x.reshape(-1, x.shape[-1])
    qx, sx = _quantize_int8(x_2d, axis=-1)  # [N, K], [N, 1]
    qw, sw = _quantize_int8(w, axis=-1)     # [M, K], [M, 1]
    acc = jax.lax.dot_general(
        qx,
        qw,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    y = acc.astype(jnp.float32) * (sx * sw.T)
    return y.reshape(*x.shape[:-1], w.shape[0]).astype(out_dtype)


def _int8_matmul_fwd(x: jnp.ndarray, w: jnp.ndarray, precision: jax.lax.Precision):
    y = _int8_matmul(x, w, precision)
    return y, (x, w)


def _int8_matmul_bwd(precision: jax.lax.Precision, res, dy: jnp.ndarray):
    x, w = res
    x_2d = x.reshape(-1, x.shape[-1])
    dy_2d = dy.reshape(-1, dy.shape[-1])
    # Quantized backward dx = dy @ w, dw = dy.T @ x
    qdy, sdy = _quantize_int8(dy_2d, axis=-1)       # [N, M]
    qw_col, sw_col = _quantize_int8(w, axis=0)      # [M, K], scale [1, K]
    dx_acc = jax.lax.dot_general(
        qdy,
        qw_col,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    dx = (dx_acc.astype(jnp.float32) * (sdy * sw_col)).reshape(x.shape).astype(x.dtype)

    qdy_t, sdy_t = _quantize_int8(dy_2d, axis=0)    # [N, M], scale [1, M]
    qx_col, sx_col = _quantize_int8(x_2d, axis=0)   # [N, K], scale [1, K]
    dw_acc = jax.lax.dot_general(
        qdy_t,
        qx_col,
        dimension_numbers=(((0,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    dw = (dw_acc.astype(jnp.float32) * (sdy_t.T * sx_col)).astype(w.dtype)
    return dx, dw


_int8_matmul.defvjp(_int8_matmul_fwd, _int8_matmul_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _fp8_matmul(
    x: jnp.ndarray,
    w: jnp.ndarray,
    mode: str,
    precision: jax.lax.Precision,
) -> jnp.ndarray:
    """Compute ``x @ w.T`` using FP8 E4M3/E5M2 dynamic-scaled dot_general."""
    out_dtype = x.dtype
    fp8_dtype, fp8_max = _fp8_spec(mode)
    x_2d = x.reshape(-1, x.shape[-1])
    qx, sx = _quantize_fp8(x_2d, fp8_dtype, fp8_max, axis=-1)
    qw, sw = _quantize_fp8(w, fp8_dtype, fp8_max, axis=-1)
    acc = jax.lax.dot_general(
        qx,
        qw,
        dimension_numbers=(((1,), (1,)), ((), ())),
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    y = acc * (sx * sw.T)
    return y.reshape(*x.shape[:-1], w.shape[0]).astype(out_dtype)


def _fp8_matmul_fwd(x: jnp.ndarray, w: jnp.ndarray, mode: str, precision: jax.lax.Precision):
    y = _fp8_matmul(x, w, mode, precision)
    return y, (x, w)


def _fp8_matmul_bwd(mode: str, precision: jax.lax.Precision, res, dy: jnp.ndarray):
    x, w = res
    # Use E5M2 for gradients (wider dynamic range) and selected FP8 format for activations/weights
    fwd_dtype, fwd_max = _fp8_spec(mode)
    grad_dtype, grad_max = jnp.float8_e5m2, 57344.0
    x_2d = x.reshape(-1, x.shape[-1])
    dy_2d = dy.reshape(-1, dy.shape[-1])

    qdy, sdy = _quantize_fp8(dy_2d, grad_dtype, grad_max, axis=-1)
    qw, sw = _quantize_fp8(w, fwd_dtype, fwd_max, axis=0)
    dx_acc = jax.lax.dot_general(
        qdy,
        qw,
        dimension_numbers=(((1,), (0,)), ((), ())),
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    dx = (dx_acc * (sdy * sw)).reshape(x.shape).astype(x.dtype)

    qdy_t, sdy_t = _quantize_fp8(dy_2d, grad_dtype, grad_max, axis=0)
    qx, sx = _quantize_fp8(x_2d, fwd_dtype, fwd_max, axis=0)
    dw_acc = jax.lax.dot_general(
        qdy_t,
        qx,
        dimension_numbers=(((0,), (0,)), ((), ())),
        precision=precision,
        preferred_element_type=jnp.float32,
    )
    dw = (dw_acc * (sdy_t.T * sx)).astype(w.dtype)
    return dx, dw


_fp8_matmul.defvjp(_fp8_matmul_fwd, _fp8_matmul_bwd)


def quantized_linear(
    x: jnp.ndarray,
    weight: jnp.ndarray,
    *,
    bias: Optional[jnp.ndarray] = None,
    quant_mode: str = "bf16",
    compute_dtype: jnp.dtype = jnp.bfloat16,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
) -> jnp.ndarray:
    """Linear layer ``x @ weight.T + bias`` with TPU MXU quantization support."""
    if quant_mode == "int8" and x.shape[-1] >= 16 and weight.shape[0] >= 16:
        y = _int8_matmul(x.astype(compute_dtype), weight.astype(compute_dtype), precision)
    elif quant_mode in ("fp8_e4m3", "fp8_e5m2") and x.shape[-1] >= 16 and weight.shape[0] >= 16:
        y = _fp8_matmul(x.astype(compute_dtype), weight.astype(compute_dtype), quant_mode, precision)
    else:
        xc = x.astype(compute_dtype)
        wc = weight.astype(compute_dtype)
        y = jax.lax.dot_general(
            xc,
            wc,
            dimension_numbers=(((xc.ndim - 1,), (1,)), ((), ())),
            precision=precision,
            preferred_element_type=jnp.float32 if compute_dtype == jnp.float32 else None,
        ).astype(compute_dtype)
    if bias is not None:
        y = y + bias.astype(y.dtype)
    return y


def quantize_kv_tensor(x: jnp.ndarray, kv_dtype: str) -> tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    """Quantize a KV tensor ``[B, T, H_kv, D]`` for cache storage."""
    mode = str(kv_dtype).lower()
    if mode in ("fp32", "float32"):
        return x.astype(jnp.float32), None
    if mode in ("bf16", "bfloat16"):
        return x.astype(jnp.bfloat16), None
    if mode in ("fp16", "float16"):
        return x.astype(jnp.float16), None
    if mode == "int8":
        q, scale = _quantize_int8(x, axis=-1)
        return q, scale.astype(jnp.bfloat16)
    if mode in ("fp8_e4m3", "fp8_e5m2"):
        fp8_dtype, fp8_max = _fp8_spec(mode)
        q, scale = _quantize_fp8(x, fp8_dtype, fp8_max, axis=-1)
        return q, scale.astype(jnp.bfloat16)
    raise ValueError(f"Unsupported kv_cache_dtype: {kv_dtype!r}")


def dequantize_kv_tensor(
    q: jnp.ndarray,
    scale: Optional[jnp.ndarray],
    target_dtype: jnp.dtype,
) -> jnp.ndarray:
    if scale is None:
        return q.astype(target_dtype)
    return (q.astype(jnp.float32) * scale.astype(jnp.float32)).astype(target_dtype)

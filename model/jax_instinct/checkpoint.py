"""Atomic, pickle-free JAX checkpoints and exact PyTorch .pth / native cuBLAS .npz interop.

Handles:
- Saving/loading full JAX training resume states (params, optimizer state including
  Muon mantissa uint16 low bits & momentum, LoRA adapters, PRNG key, progress, config)
- Asynchronous background saving (``AsyncCheckpointer``)
- Exact bidirectional conversion between:
    * Pure JAX PyTree (both ``layers_scanned`` stacked and unrolled formats)
    * PyTorch ``state_dict`` (``InstinctForCausalLM``, ``model_instinct_linear``,
      ``RecurrsiveInstinctForCausalLM``)
    * Native cuBLAS ``.npz`` checkpoints (``model/model.*`` keys)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import JAXInstinctConfig
from .model import init_params, stack_layers, unstack_layers
from .optim import OptimizerState
from .quant import resolve_dtype


# ═══════════════════════════════════════════════════════════════
# Flat PyTorch-Key Mapping (Exact Interoperability)
# ═══════════════════════════════════════════════════════════════

def _flatten_layer_to_pt(prefix: str, layer: dict[str, Any], cfg: JAXInstinctConfig, out: dict[str, np.ndarray]) -> None:
    out[f"{prefix}input_layernorm.weight"] = np.asarray(layer["input_layernorm"])
    out[f"{prefix}post_attention_layernorm.weight"] = np.asarray(layer["post_attention_layernorm"])
    if "post_attention_residual_layernorm" in layer:
        out[f"{prefix}post_attention_residual_layernorm.weight"] = np.asarray(layer["post_attention_residual_layernorm"])
    if "post_mlp_residual_layernorm" in layer:
        out[f"{prefix}post_mlp_residual_layernorm.weight"] = np.asarray(layer["post_mlp_residual_layernorm"])

    if "linear_attn" in layer:
        la = layer["linear_attn"]
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            out[f"{prefix}linear_attn.{name}.weight"] = np.asarray(la[name])
        out[f"{prefix}linear_attn.conv1d.weight"] = np.asarray(la["conv1d_weight"])
        out[f"{prefix}linear_attn.norm.weight"] = np.asarray(la["norm"])
        out[f"{prefix}linear_attn.dt_bias"] = np.asarray(la["dt_bias"])
        out[f"{prefix}linear_attn.A_log"] = np.asarray(la["A_log"])
    elif "self_attn" in layer:
        sa = layer["self_attn"]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out[f"{prefix}self_attn.{name}.weight"] = np.asarray(sa[name])
        if "q_bias" in sa:
            out[f"{prefix}self_attn.q_proj.bias"] = np.asarray(sa["q_bias"])
        if "k_bias" in sa:
            out[f"{prefix}self_attn.k_proj.bias"] = np.asarray(sa["k_bias"])
        if "q_norm" in sa:
            out[f"{prefix}self_attn.q_norm.weight"] = np.asarray(sa["q_norm"])
        if "k_norm" in sa:
            out[f"{prefix}self_attn.k_norm.weight"] = np.asarray(sa["k_norm"])

    mlp = layer["mlp"]
    if cfg.use_moe:
        out[f"{prefix}mlp.gate.weight"] = np.asarray(mlp["gate"])
        gw, uw, dw = np.asarray(mlp["gate_w"]), np.asarray(mlp["up_w"]), np.asarray(mlp["down_w"])
        for e in range(cfg.num_experts):
            out[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = gw[e]
            out[f"{prefix}mlp.experts.{e}.up_proj.weight"] = uw[e]
            out[f"{prefix}mlp.experts.{e}.down_proj.weight"] = dw[e]
    else:
        for name in ("gate_proj", "up_proj", "down_proj"):
            out[f"{prefix}mlp.{name}.weight"] = np.asarray(mlp[name])

    if "attn_hc" in layer:
        for hc_name in ("attn_hc", "ffn_hc"):
            for k in ("fn", "base", "scale"):
                out[f"{prefix}{hc_name}.{k}"] = np.asarray(layer[hc_name][k])
    if "attn_residual" in layer:
        out[f"{prefix}attn_residual.query"] = np.asarray(layer["attn_residual"]["query"])
        out[f"{prefix}mlp_residual.query"] = np.asarray(layer["mlp_residual"]["query"])


def _unflatten_layer_from_pt(
    prefix: str,
    flat: dict[str, np.ndarray],
    cfg: JAXInstinctConfig,
    dtype: jnp.dtype,
    *,
    is_linear: bool = False,
    sandwich_norm: bool = False,
) -> dict[str, Any]:
    def _get(k: str) -> jnp.ndarray:
        return jnp.asarray(flat[k], dtype=dtype)

    layer: dict[str, Any] = {
        "input_layernorm": _get(f"{prefix}input_layernorm.weight"),
        "post_attention_layernorm": _get(f"{prefix}post_attention_layernorm.weight"),
    }
    if sandwich_norm:
        layer["post_attention_residual_layernorm"] = _get(f"{prefix}post_attention_residual_layernorm.weight")
        layer["post_mlp_residual_layernorm"] = _get(f"{prefix}post_mlp_residual_layernorm.weight")

    if is_linear:
        layer["linear_attn"] = {
            "in_proj_qkv": _get(f"{prefix}linear_attn.in_proj_qkv.weight"),
            "in_proj_z": _get(f"{prefix}linear_attn.in_proj_z.weight"),
            "in_proj_b": _get(f"{prefix}linear_attn.in_proj_b.weight"),
            "in_proj_a": _get(f"{prefix}linear_attn.in_proj_a.weight"),
            "out_proj": _get(f"{prefix}linear_attn.out_proj.weight"),
            "conv1d_weight": _get(f"{prefix}linear_attn.conv1d.weight"),
            "norm": _get(f"{prefix}linear_attn.norm.weight"),
            "dt_bias": _get(f"{prefix}linear_attn.dt_bias"),
            "A_log": _get(f"{prefix}linear_attn.A_log"),
        }
    else:
        sa: dict[str, Any] = {
            "q_proj": _get(f"{prefix}self_attn.q_proj.weight"),
            "k_proj": _get(f"{prefix}self_attn.k_proj.weight"),
            "v_proj": _get(f"{prefix}self_attn.v_proj.weight"),
            "o_proj": _get(f"{prefix}self_attn.o_proj.weight"),
        }
        if cfg.qk_bias and f"{prefix}self_attn.q_proj.bias" in flat:
            sa["q_bias"] = _get(f"{prefix}self_attn.q_proj.bias")
            sa["k_bias"] = _get(f"{prefix}self_attn.k_proj.bias")
        if cfg.qk_norm and f"{prefix}self_attn.q_norm.weight" in flat:
            sa["q_norm"] = _get(f"{prefix}self_attn.q_norm.weight")
            sa["k_norm"] = _get(f"{prefix}self_attn.k_norm.weight")
        layer["self_attn"] = sa

    if cfg.use_moe:
        gw = jnp.stack([_get(f"{prefix}mlp.experts.{e}.gate_proj.weight") for e in range(cfg.num_experts)], axis=0)
        uw = jnp.stack([_get(f"{prefix}mlp.experts.{e}.up_proj.weight") for e in range(cfg.num_experts)], axis=0)
        dw = jnp.stack([_get(f"{prefix}mlp.experts.{e}.down_proj.weight") for e in range(cfg.num_experts)], axis=0)
        layer["mlp"] = {
            "gate": _get(f"{prefix}mlp.gate.weight"),
            "gate_w": gw,
            "up_w": uw,
            "down_w": dw,
        }
    else:
        layer["mlp"] = {
            "gate_proj": _get(f"{prefix}mlp.gate_proj.weight"),
            "up_proj": _get(f"{prefix}mlp.up_proj.weight"),
            "down_proj": _get(f"{prefix}mlp.down_proj.weight"),
        }

    if cfg.residual_type == "mhc":
        for hc_name in ("attn_hc", "ffn_hc"):
            layer[hc_name] = {k: _get(f"{prefix}{hc_name}.{k}") for k in ("fn", "base", "scale")}
    elif cfg.residual_type == "attnres":
        layer["attn_residual"] = {"query": _get(f"{prefix}attn_residual.query")}
        layer["mlp_residual"] = {"query": _get(f"{prefix}mlp_residual.query")}

    return layer


def params_to_flat_dict(params: dict[str, Any], cfg: JAXInstinctConfig) -> dict[str, np.ndarray]:
    """Convert a Pure JAX param PyTree into PyTorch-named NumPy arrays."""
    out: dict[str, np.ndarray] = {}
    out["model.embed_tokens.weight"] = np.asarray(params["embed_tokens"])
    out["model.norm.weight"] = np.asarray(params["norm"])
    if cfg.tie_word_embeddings:
        out["lm_head.weight"] = out["model.embed_tokens.weight"]
    else:
        out["lm_head.weight"] = np.asarray(params["lm_head"])

    if "hc_head" in params:
        for k in ("fn", "base", "scale"):
            out[f"model.hc_head.{k}"] = np.asarray(params["hc_head"][k])
    if "output_residual" in params:
        out["model.output_residual.query"] = np.asarray(params["output_residual"]["query"])

    if "layers_scanned" in params:
        layers = unstack_layers(params["layers_scanned"], cfg.num_hidden_layers)
        for i, lp in enumerate(layers):
            _flatten_layer_to_pt(f"model.layers.{i}.", lp, cfg, out)
    elif "layers" in params:
        for i, lp in enumerate(params["layers"]):
            _flatten_layer_to_pt(f"model.layers.{i}.", lp, cfg, out)
    elif cfg.model_architecture == "recurrsive_instinct":
        for i, lp in enumerate(params["prelude"]):
            _flatten_layer_to_pt(f"model.prelude.{i}.", lp, cfg, out)
        for i, lp in enumerate(params["recurrent_block"]):
            _flatten_layer_to_pt(f"model.recurrent_block.{i}.", lp, cfg, out)
        for i, lp in enumerate(params["coda"]):
            _flatten_layer_to_pt(f"model.coda.{i}.", lp, cfg, out)
        out["model.recurrent_norm.weight"] = np.asarray(params["recurrent_norm"])
        if "input_adapter" in params:
            out["model.input_adapter.weight"] = np.asarray(params["input_adapter"])
    elif cfg.model_architecture == "looped_legacy":
        for i, lp in enumerate(params["prelude"]):
            _flatten_layer_to_pt(f"model.prelude.{i}.", lp, cfg, out)
        if "loop_block" in params:
            _flatten_layer_to_pt("model.loop_block.", params["loop_block"], cfg, out)
            out["model.loop_pos_embed.weight"] = np.asarray(params["loop_pos_embed"])
        for i, lp in enumerate(params["coda"]):
            _flatten_layer_to_pt(f"model.coda.{i}.", lp, cfg, out)
    return out


def flat_dict_to_params(flat: dict[str, np.ndarray], cfg: JAXInstinctConfig) -> dict[str, Any]:
    """Convert PyTorch-named NumPy/tensor dict into a Pure JAX param PyTree."""
    # Strip optional leading "model/" prefix from native cuBLAS .npz archives or "_orig_mod." from torch.compile
    cleaned: dict[str, np.ndarray] = {}
    for k, v in flat.items():
        if k.startswith("__"):
            continue
        nk = k
        if nk.startswith("model/"):
            nk = nk[len("model/") :]
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod.") :]
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        # Convert torch tensors cleanly if passed in-memory
        if hasattr(v, "detach"):
            arr = v.detach().cpu()
            # NumPy doesn't natively convert torch.bfloat16 without float32 cast
            if str(arr.dtype) == "torch.bfloat16":
                arr = arr.float()
            cleaned[nk] = arr.numpy()
        else:
            cleaned[nk] = np.asarray(v)

    dtype = resolve_dtype(cfg.param_dtype)
    params: dict[str, Any] = {
        "embed_tokens": jnp.asarray(cleaned["model.embed_tokens.weight"], dtype=dtype),
        "norm": jnp.asarray(cleaned["model.norm.weight"], dtype=dtype),
    }
    if not cfg.tie_word_embeddings:
        params["lm_head"] = jnp.asarray(cleaned["lm_head.weight"], dtype=dtype)

    if cfg.residual_type == "mhc":
        params["hc_head"] = {k: jnp.asarray(cleaned[f"model.hc_head.{k}"], dtype=dtype) for k in ("fn", "base", "scale")}
    elif cfg.residual_type == "attnres":
        params["output_residual"] = {"query": jnp.asarray(cleaned["model.output_residual.query"], dtype=dtype)}

    arch = cfg.model_architecture
    if arch == "standard":
        layers = [
            _unflatten_layer_from_pt(f"model.layers.{i}.", cleaned, cfg, dtype, is_linear=False, sandwich_norm=False)
            for i in range(cfg.num_hidden_layers)
        ]
        if cfg.can_scan_layers:
            params["layers_scanned"] = stack_layers(layers)
        else:
            params["layers"] = tuple(layers)
    elif arch == "linear":
        layers = [
            _unflatten_layer_from_pt(
                f"model.layers.{i}.",
                cleaned,
                cfg,
                dtype,
                is_linear=(lt == "linear_attention"),
                sandwich_norm=False,
            )
            for i, lt in enumerate(cfg.layer_types)
        ]
        params["layers"] = tuple(layers)
    elif arch == "recurrsive_instinct":
        params["prelude"] = tuple(
            _unflatten_layer_from_pt(f"model.prelude.{i}.", cleaned, cfg, dtype, sandwich_norm=True)
            for i in range(cfg.prelude_layers)
        )
        params["recurrent_block"] = tuple(
            _unflatten_layer_from_pt(f"model.recurrent_block.{i}.", cleaned, cfg, dtype, sandwich_norm=True)
            for i in range(cfg.recurrent_layers)
        )
        params["coda"] = tuple(
            _unflatten_layer_from_pt(f"model.coda.{i}.", cleaned, cfg, dtype, sandwich_norm=True)
            for i in range(cfg.coda_layers)
        )
        params["recurrent_norm"] = jnp.asarray(cleaned["model.recurrent_norm.weight"], dtype=dtype)
        if cfg.use_input_injection:
            params["input_adapter"] = jnp.asarray(cleaned["model.input_adapter.weight"], dtype=dtype)
    elif arch == "looped_legacy":
        params["prelude"] = tuple(
            _unflatten_layer_from_pt(f"model.prelude.{i}.", cleaned, cfg, dtype, sandwich_norm=True)
            for i in range(cfg.prelude_layers)
        )
        if cfg.loop_iters > 0:
            params["loop_block"] = _unflatten_layer_from_pt("model.loop_block.", cleaned, cfg, dtype, sandwich_norm=True)
            params["loop_pos_embed"] = jnp.asarray(cleaned["model.loop_pos_embed.weight"], dtype=dtype)
        params["coda"] = tuple(
            _unflatten_layer_from_pt(f"model.coda.{i}.", cleaned, cfg, dtype, sandwich_norm=True)
            for i in range(cfg.coda_layers)
        )
    return params


# ═══════════════════════════════════════════════════════════════
# Atomic .npz Checkpointing (Weights + Full Optimizer / Resume State)
# ═══════════════════════════════════════════════════════════════

def _encode_array_for_npz(arr: Any) -> tuple[np.ndarray, str]:
    """Encode a JAX/NumPy array for pickle-free .npz storage (preserving bf16 bit-exact)."""
    x = jax.device_get(arr)
    if x.dtype == jnp.bfloat16 or str(x.dtype) == "bfloat16":
        raw_u16 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(x, dtype=jnp.bfloat16), jnp.uint16))
        return raw_u16, "bfloat16"
    np_arr = np.asarray(x)
    return np_arr, str(np_arr.dtype)


def _decode_array_from_npz(arr: np.ndarray, dtype_name: str) -> jnp.ndarray:
    if dtype_name == "bfloat16":
        return jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.uint16), jnp.bfloat16)
    return jnp.asarray(arr, dtype=getattr(jnp, dtype_name))


def _pack_pytree(prefix: str, tree: Any, arrays: dict[str, np.ndarray], dtypes: dict[str, str]) -> None:
    if tree is None:
        return
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        if leaf is None or not hasattr(leaf, "shape"):
            continue
        parts = []
        for p in path:
            if hasattr(p, "key"):
                parts.append(str(p.key))
            elif hasattr(p, "idx"):
                parts.append(str(p.idx))
            elif hasattr(p, "name"):
                parts.append(str(p.name))
            else:
                parts.append(str(p))
        key = f"{prefix}/" + ".".join(parts)
        raw, dt = _encode_array_for_npz(leaf)
        arrays[key] = raw
        dtypes[key] = dt


def _unpack_pytree(prefix: str, template: Any, archive: Any, dtypes: dict[str, str]) -> Any:
    if template is None:
        return None
    flat_paths, treedef = jax.tree_util.tree_flatten_with_path(template)
    restored = []
    for path, leaf in flat_paths:
        if leaf is None or not hasattr(leaf, "shape"):
            restored.append(leaf)
            continue
        parts = []
        for p in path:
            if hasattr(p, "key"):
                parts.append(str(p.key))
            elif hasattr(p, "idx"):
                parts.append(str(p.idx))
            elif hasattr(p, "name"):
                parts.append(str(p.name))
            else:
                parts.append(str(p))
        key = f"{prefix}/" + ".".join(parts)
        if key not in archive:
            raise KeyError(f"Missing key {key!r} in JAX checkpoint")
        restored.append(_decode_array_from_npz(archive[key], dtypes.get(key, str(leaf.dtype))))
    return jax.tree_util.tree_unflatten(treedef, restored)


def write_npz_atomic(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def build_checkpoint_payload(
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    *,
    opt_state: Optional[OptimizerState] = None,
    lora_params: Optional[dict[str, Any]] = None,
    critic_params: Optional[dict[str, Any]] = None,
    rng_key: Optional[jax.Array] = None,
    progress: Optional[dict[str, Any]] = None,
    extra_meta: Optional[dict[str, Any]] = None,
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    _pack_pytree("params", params, arrays, dtypes)
    if lora_params is not None:
        _pack_pytree("lora", lora_params, arrays, dtypes)
    if critic_params is not None:
        _pack_pytree("critic", critic_params, arrays, dtypes)
    if opt_state is not None:
        arrays["opt/step"] = np.asarray(jax.device_get(opt_state.step), dtype=np.int32)
        dtypes["opt/step"] = "int32"
        _pack_pytree("opt_m", opt_state.m, arrays, dtypes)
        _pack_pytree("opt_v", opt_state.v, arrays, dtypes)
        if opt_state.mantissa is not None:
            _pack_pytree("opt_mantissa", opt_state.mantissa, arrays, dtypes)
    if rng_key is not None:
        arrays["rng_key"] = np.asarray(jax.device_get(jax.random.key_data(rng_key)))
        dtypes["rng_key"] = str(arrays["rng_key"].dtype)

    metadata = {
        "format": "instinct-jax-v1",
        "config": cfg.to_dict(),
        "progress": progress or {},
        "has_optimizer": opt_state is not None,
        "has_lora": lora_params is not None,
        "has_critic": critic_params is not None,
        "has_mantissa": opt_state is not None and opt_state.mantissa is not None,
        "dtypes": dtypes,
        **(extra_meta or {}),
    }
    arrays["__metadata__"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
    return arrays


def save_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    cfg: JAXInstinctConfig,
    **kwargs: Any,
) -> None:
    payload = build_checkpoint_payload(params, cfg, **kwargs)
    write_npz_atomic(path, payload)
    # Write matching JSON config sidecar for easy inspection
    sidecar = Path(path).with_suffix(".json")
    sidecar.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def load_checkpoint(
    path: str | Path,
    *,
    cfg: Optional[JAXInstinctConfig] = None,
    opt_template: Optional[OptimizerState] = None,
    lora_template: Optional[dict[str, Any]] = None,
    critic_template: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Load a JAX ``.npz`` checkpoint, native cuBLAS ``.npz``, or PyTorch ``.pth`` file."""
    path = Path(path)
    if path.suffix == ".pth":
        import torch

        sd = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        if cfg is None:
            sidecar = path.with_suffix(".json")
            if not sidecar.exists():
                raise ValueError(f"Loading PyTorch .pth requires cfg or matching {sidecar}")
            cfg = JAXInstinctConfig.from_json(sidecar)
        return {
            "params": flat_dict_to_params(sd, cfg),
            "config": cfg,
            "opt_state": None,
            "lora_params": None,
            "critic_params": None,
            "rng_key": None,
            "progress": {},
            "metadata": {"format": "pytorch-pth"},
        }

    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["__metadata__"])) if "__metadata__" in archive else {}
        fmt = meta.get("format", "")
        if cfg is None:
            if "config" not in meta:
                raise ValueError(f"Checkpoint {path} has no embedded config; pass cfg explicitly")
            cfg = JAXInstinctConfig.from_dict(meta["config"])

        if fmt != "instinct-jax-v1":
            # Native cuBLAS .npz checkpoint (decode compact bf16_keys if present)
            bf16_keys = set(meta.get("bf16_keys", ()))
            flat = {}
            for k in archive.files:
                if not k.startswith("model/"):
                    continue
                arr = archive[k]
                if k in bf16_keys:
                    arr = (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
                flat[k] = arr
            return {
                "params": flat_dict_to_params(flat, cfg),
                "config": cfg,
                "opt_state": None,
                "lora_params": None,
                "critic_params": None,
                "rng_key": None,
                "progress": meta.get("progress", {}),
                "metadata": meta,
            }

        dtypes = meta.get("dtypes", {})
        param_template = init_params(cfg, jax.random.PRNGKey(0))
        params = _unpack_pytree("params", param_template, archive, dtypes)

        lora_params = None
        if meta.get("has_lora"):
            if lora_template is None:
                lora_a_keys = [k for k in archive.files if k.startswith("lora/") and k.endswith(".lora_A")]
                if lora_a_keys:
                    from .lora import init_lora_params
                    sample = archive[lora_a_keys[0]]
                    scanned = lora_a_keys[0].startswith("lora/layers_scanned.")
                    rank = int(sample.shape[1] if scanned else sample.shape[0])
                    targets = {k.rsplit(".", 2)[-2] for k in lora_a_keys}
                    lora_template = init_lora_params(
                        params, cfg, jax.random.PRNGKey(0), rank=rank, target_modules=targets
                    )
            if lora_template is not None:
                lora_params = _unpack_pytree("lora", lora_template, archive, dtypes)

        critic_params = None
        if meta.get("has_critic") and critic_template is not None:
            critic_params = _unpack_pytree("critic", critic_template, archive, dtypes)

        opt_state = None
        if meta.get("has_optimizer") and opt_template is not None:
            step = jnp.asarray(archive["opt/step"], dtype=jnp.int32)
            m = _unpack_pytree("opt_m", opt_template.m, archive, dtypes)
            v = _unpack_pytree("opt_v", opt_template.v, archive, dtypes)
            mant = (
                _unpack_pytree("opt_mantissa", opt_template.mantissa, archive, dtypes)
                if (meta.get("has_mantissa") and opt_template.mantissa is not None)
                else None
            )
            opt_state = OptimizerState(step=step, m=m, v=v, mantissa=mant)

        rng_key = None
        if "rng_key" in archive:
            rng_key = jax.random.wrap_key_data(jnp.asarray(archive["rng_key"]))

        return {
            "params": params,
            "config": cfg,
            "opt_state": opt_state,
            "lora_params": lora_params,
            "critic_params": critic_params,
            "rng_key": rng_key,
            "progress": meta.get("progress", {}),
            "metadata": meta,
        }


class AsyncCheckpointer:
    """Single-worker background checkpoint writer with flush-on-next-save ordering."""

    def __init__(self, enabled: bool = True):
        self.executor = ThreadPoolExecutor(max_workers=1) if enabled else None
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def flush(self) -> None:
        if self.pending is not None:
            fut, self.pending = self.pending, None
            fut.result()

    def close(self) -> None:
        self.flush()
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

    def save(
        self,
        resume_path: str | Path,
        params: dict[str, Any],
        cfg: JAXInstinctConfig,
        *,
        weights_path: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> None:
        self.flush()
        payload = build_checkpoint_payload(params, cfg, **kwargs)
        weights_payload = (
            build_checkpoint_payload(
                params,
                cfg,
                lora_params=kwargs.get("lora_params"),
                progress=kwargs.get("progress"),
            )
            if weights_path is not None
            else None
        )
        cfg_json = json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False)

        def _write():
            t0 = perf_counter()
            if weights_path is not None and weights_payload is not None:
                write_npz_atomic(weights_path, weights_payload)
                Path(weights_path).with_suffix(".json").write_text(cfg_json, encoding="utf-8")
            write_npz_atomic(resume_path, payload)
            Path(resume_path).with_suffix(".json").write_text(cfg_json, encoding="utf-8")
            step = (kwargs.get("progress") or {}).get("step", "?")
            print(f"[JAX Checkpoint] step={step} saved in {perf_counter() - t0:.2f}s", flush=True)

        if self.executor is not None:
            self.pending = self.executor.submit(_write)
        else:
            _write()

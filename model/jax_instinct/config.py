"""Unified frozen configuration for Pure JAX Instinct backbones and TPU execution."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Optional

from .rope import validate_rope_scaling


VALID_ARCHITECTURES = (
    "standard",
    "moe",
    "linear",
    "recurrsive_instinct",
    "looped_legacy",
)
VALID_RESIDUAL_TYPES = ("standard", "mhc", "attnres")
VALID_QUANT_MODES = ("none", "bf16", "int8", "fp8_e4m3", "fp8_e5m2")
VALID_ATTENTION_IMPLS = ("auto", "splash", "xla", "cudnn", "math")
VALID_REMAT_POLICIES = ("none", "dots_saveable", "nothing_saveable", "attn_only")


def _freeze_value(value: Any) -> Any:
    """Convert nested lists/dicts into hashable tuples for JAX static_argnums."""
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    return value


def _thaw_value(value: Any) -> Any:
    if isinstance(value, tuple):
        if value and all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {k: _thaw_value(v) for k, v in value}
        return [_thaw_value(v) for v in value]
    return value


@dataclass(frozen=True)
class JAXInstinctConfig:
    """Hashable model + TPU runtime configuration shared across all JAX backbones.

    Mirrors ``model/model_instinct.py``, ``model/model_instinct_linear.py``, and
    ``model/model_recurrsive_instinct.py`` field-for-field so JSON presets and
    PyTorch checkpoints load without translation ambiguity.
    """

    # Core architecture
    model_architecture: str = "standard"
    hidden_size: int = 768
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: Optional[int] = None
    intermediate_size: Optional[int] = None
    vocab_size: int = 6400
    hidden_act: str = "silu"
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    initializer_range: Optional[float] = None
    max_position_embeddings: int = 32768
    rope_theta: float = 1e6
    tie_word_embeddings: bool = True
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    inference_rope_scaling: bool = False
    rope_scaling_frozen: Optional[tuple] = field(default=None, repr=False)

    # Attention / QK options
    flash_attn: bool = True
    qk_norm: Optional[bool] = None
    qk_bias: Optional[bool] = None

    # Early Exit (LayerSkip-style shared LM head)
    early_exit_layers: tuple[int, ...] = ()
    early_exit_loss_weight: float = 0.3

    # MoE options
    use_moe: bool = False
    num_experts: int = 4
    num_experts_per_tok: int = 1
    moe_intermediate_size: Optional[int] = None
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 5e-4

    # Residual topology (standard / mhc / attnres)
    residual_type: str = "standard"
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    mhc_init_std: float = 0.02
    attnres_variant: str = "block"
    attnres_block_size: Optional[int] = None

    # GatedDeltaNet linear-attention hybrid options
    full_attention_interval: int = 4
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: Optional[int] = None
    linear_value_head_dim: Optional[int] = None
    linear_num_key_heads: Optional[int] = None
    linear_num_value_heads: Optional[int] = None
    linear_chunk_size: int = 64

    # RecurrsiveInstinct / Looped options (Geiping et al. arXiv:2502.05171)
    prelude_layers: Optional[int] = None
    coda_layers: Optional[int] = None
    recurrent_layers: Optional[int] = None
    loop_iters: int = 8
    mean_backprop_depth: Optional[int] = None
    recurrence_sampling: str = "lognormal_poisson"
    recurrence_log_normal_sigma: float = 1.0
    max_recurrence: Optional[int] = None
    state_init_std: float = math.sqrt(2.0 / 5.0)
    embedding_scale: Optional[float] = None
    use_input_injection: bool = True

    # Precision, TPU MXU quantization, sharding, and compilation policy
    compute_dtype: str = "bfloat16"
    param_dtype: str = "fp32"
    kv_cache_dtype: str = "bf16"
    quant_mode: str = "bf16"
    attention_impl: str = "auto"
    splash_block_size: int = 128
    remat_policy: str = "dots_saveable"
    scan_layers: bool = True
    loss_chunk_size: int = 1024
    matmul_precision: str = "default"  # default | high | highest
    use_grad_checkpoint: int = 0

    def __post_init__(self) -> None:
        arch = self.model_architecture
        if arch == "moe":
            object.__setattr__(self, "use_moe", True)
            arch = "standard"
            object.__setattr__(self, "model_architecture", arch)
        if arch not in VALID_ARCHITECTURES:
            raise ValueError(f"model_architecture must be one of {VALID_ARCHITECTURES}, got {arch!r}")
        if self.num_attention_heads < 1 or self.num_key_value_heads < 1:
            raise ValueError("attention head counts must be >= 1")
        if self.num_key_value_heads > self.num_attention_heads:
            raise ValueError("num_key_value_heads must not exceed num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        head_dim = self.head_dim if self.head_dim is not None else (self.hidden_size // self.num_attention_heads)
        object.__setattr__(self, "head_dim", int(head_dim))

        inter = self.intermediate_size
        if inter is None:
            inter = math.ceil(self.hidden_size * math.pi / 64) * 64
        object.__setattr__(self, "intermediate_size", int(inter))

        moe_inter = self.moe_intermediate_size if self.moe_intermediate_size is not None else inter
        object.__setattr__(self, "moe_intermediate_size", int(moe_inter))

        if self.initializer_range is None:
            init_range = math.sqrt(2.0 / (5.0 * self.hidden_size)) if arch == "recurrsive_instinct" else 0.02
            object.__setattr__(self, "initializer_range", float(init_range))

        # QK norm/bias defaults match each PyTorch backbone
        if self.qk_norm is None:
            object.__setattr__(self, "qk_norm", arch != "recurrsive_instinct")
        if self.qk_bias is None:
            object.__setattr__(self, "qk_bias", arch == "recurrsive_instinct")

        # Residual topology validation
        if self.residual_type not in VALID_RESIDUAL_TYPES:
            raise ValueError(f"residual_type must be one of {VALID_RESIDUAL_TYPES}")
        if self.hc_mult < 1 or self.hc_sinkhorn_iters < 1:
            raise ValueError("hc_mult and hc_sinkhorn_iters must be >= 1")
        if self.attnres_variant not in ("full", "block"):
            raise ValueError("attnres_variant must be 'full' or 'block'")

        # Linear attention defaults
        object.__setattr__(self, "linear_key_head_dim", int(self.linear_key_head_dim or head_dim))
        object.__setattr__(self, "linear_value_head_dim", int(self.linear_value_head_dim or head_dim))
        object.__setattr__(self, "linear_num_key_heads", int(self.linear_num_key_heads or self.num_attention_heads))
        object.__setattr__(self, "linear_num_value_heads", int(self.linear_num_value_heads or self.num_attention_heads))
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")

        # RecurrsiveInstinct / Looped defaults
        if arch == "looped_legacy":
            pre = 1 if self.prelude_layers is None else int(self.prelude_layers)
            coda = 1 if self.coda_layers is None else int(self.coda_layers)
            rec = 1
        else:
            default_side = 2 if self.num_hidden_layers >= 8 else 1
            pre = default_side if self.prelude_layers is None else int(self.prelude_layers)
            coda = default_side if self.coda_layers is None else int(self.coda_layers)
            rec = (
                max(1, self.num_hidden_layers - pre - coda)
                if self.recurrent_layers is None
                else int(self.recurrent_layers)
            )
        object.__setattr__(self, "prelude_layers", pre)
        object.__setattr__(self, "coda_layers", coda)
        object.__setattr__(self, "recurrent_layers", rec)
        max_rec = max(self.loop_iters, 4 * self.loop_iters) if self.max_recurrence is None else int(self.max_recurrence)
        object.__setattr__(self, "max_recurrence", max_rec)
        mbd = min(4, self.loop_iters) if self.mean_backprop_depth is None else int(self.mean_backprop_depth)
        object.__setattr__(self, "mean_backprop_depth", mbd)
        if self.embedding_scale is None:
            emb_scale = math.sqrt(self.hidden_size) if arch == "recurrsive_instinct" else 1.0
            object.__setattr__(self, "embedding_scale", float(emb_scale))

        if self.attnres_block_size is None:
            if arch == "recurrsive_instinct":
                eff = pre + self.loop_iters * rec + coda
            elif arch == "looped_legacy":
                eff = pre + self.loop_iters + coda
            else:
                eff = self.num_hidden_layers
            object.__setattr__(self, "attnres_block_size", max(1, math.ceil(2 * eff / 8)))

        if self.quant_mode not in VALID_QUANT_MODES:
            raise ValueError(f"quant_mode must be one of {VALID_QUANT_MODES}")
        if self.attention_impl not in VALID_ATTENTION_IMPLS:
            raise ValueError(f"attention_impl must be one of {VALID_ATTENTION_IMPLS}")
        if self.remat_policy not in VALID_REMAT_POLICIES:
            raise ValueError(f"remat_policy must be one of {VALID_REMAT_POLICIES}")

        # Early exit tuple normalization
        if not isinstance(self.early_exit_layers, tuple):
            object.__setattr__(self, "early_exit_layers", tuple(int(x) for x in self.early_exit_layers))

        # Validate rope_scaling
        raw_rs = self.rope_scaling
        if raw_rs is None and self.inference_rope_scaling:
            raw_rs = {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
        validated_rs = validate_rope_scaling(raw_rs, self.head_dim, self.max_position_embeddings)
        object.__setattr__(self, "rope_scaling_frozen", _freeze_value(validated_rs) if validated_rs is not None else None)

    @property
    def rope_scaling(self) -> Optional[dict]:
        if self.rope_scaling_frozen is None:
            return None
        return _thaw_value(self.rope_scaling_frozen)

    @property
    def layer_types(self) -> tuple[str, ...]:
        if self.model_architecture != "linear":
            return tuple("full_attention" for _ in range(self.num_hidden_layers))
        return tuple(
            "full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
            for i in range(self.num_hidden_layers)
        )

    @property
    def can_scan_layers(self) -> bool:
        """Whether layers share identical static structure and can run in ``jax.lax.scan``."""
        return (
            self.scan_layers
            and self.model_architecture == "standard"
            and self.residual_type in ("standard", "mhc")
            and len(self.early_exit_layers) == 0
        )

    def with_overrides(self, **kwargs: Any) -> "JAXInstinctConfig":
        if "rope_scaling" in kwargs:
            rs = kwargs.pop("rope_scaling")
            kwargs["rope_scaling_frozen"] = _freeze_value(rs) if rs is not None else None
        if "early_exit_layers" in kwargs and kwargs["early_exit_layers"] is not None:
            kwargs["early_exit_layers"] = tuple(int(x) for x in kwargs["early_exit_layers"])
        return replace(self, **kwargs)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JAXInstinctConfig":
        d = dict(data)
        rope_scaling = d.pop("rope_scaling", None) or d.pop("rope_parameters", None)
        if "dtype" in d and "compute_dtype" not in d:
            d["compute_dtype"] = d.pop("dtype")
        if "mean_recurrence" in d and "loop_iters" not in d:
            d["loop_iters"] = d.pop("mean_recurrence")
        if "recurrent_block_layers" in d and "recurrent_layers" not in d:
            d["recurrent_layers"] = d.pop("recurrent_block_layers")
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        if "early_exit_layers" in filtered and filtered["early_exit_layers"] is not None:
            filtered["early_exit_layers"] = tuple(int(x) for x in filtered["early_exit_layers"])
        if rope_scaling is not None:
            filtered["rope_scaling_frozen"] = _freeze_value(rope_scaling)
        # Map PyTorch use_grad_checkpoint numeric modes into remat_policy if not explicitly set
        if "remat_policy" not in filtered and "use_grad_checkpoint" in filtered:
            gc_mode = int(filtered["use_grad_checkpoint"])
            if gc_mode == 0:
                filtered["remat_policy"] = "none"
            elif gc_mode == 1:
                filtered["remat_policy"] = "attn_only"
            elif gc_mode == 2:
                filtered["remat_policy"] = "nothing_saveable"
            else:
                filtered["remat_policy"] = "dots_saveable"
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path, **overrides: Any) -> "JAXInstinctConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        out = {}
        for f in self.__dataclass_fields__.values():
            if f.name == "rope_scaling_frozen":
                continue
            val = getattr(self, f.name)
            if isinstance(val, tuple):
                val = list(val)
            out[f.name] = val
        out["rope_scaling"] = self.rope_scaling
        return out

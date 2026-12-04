"""
Instinct Config WebUI
=======================
Interactive configuration tool for Instinct model parameters.
Streamlit-based UI with real-time parameter count estimation
and architecture visualization. Works standalone — no model
weights required.

Run from the scripts/ directory:
    streamlit run config_webui.py
"""

import streamlit as st
import hashlib
import inspect
import math
import json
import os
import re
import shlex
import sys
import subprocess
import time

try:
    from scripts.moe_router_controls import migration_args as moe_router_migration_args
    from scripts.cpt_defaults import apply_cpt_defaults
    from scripts.sft_profiles import track_sft_training_type, switch_sft_profile
    from scripts.sft_profiles import _apply_state_value
    from scripts.config_templates import (
        snapshot_config, restore_config, load_templates, save_template, delete_template,
        initialize_default_templates, load_model_presets, load_legacy_preset_names,
        preset_initial_state,
    )
    from scripts.autotune_panel import active as autotune_active
    from scripts.muon_controls import panel_arguments as muon_panel_arguments, use_chunk16
    from scripts import native_training_monitor
except ModuleNotFoundError:
    from moe_router_controls import migration_args as moe_router_migration_args
    from cpt_defaults import apply_cpt_defaults
    from sft_profiles import track_sft_training_type, switch_sft_profile
    from sft_profiles import _apply_state_value
    from config_templates import (
        snapshot_config, restore_config, load_templates, save_template, delete_template,
        initialize_default_templates, load_model_presets, load_legacy_preset_names,
        preset_initial_state,
    )
    from autotune_panel import active as autotune_active
    from muon_controls import panel_arguments as muon_panel_arguments, use_chunk16
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import native_training_monitor

# ═══════════════════════════════════════════════════════════════
# Page config
# ═══════════════════════════════════════════════════════════════
st.set_page_config(page_title="Instinct Config", layout="wide")


def _state_aware_widget(widget, default_argument, *args, **kwargs):
    """Let Session State win without also passing a widget default."""
    key = kwargs.get("key")
    if key is not None and key in st.session_state:
        bound = inspect.signature(widget).bind_partial(*args, **kwargs)
        bound.arguments.pop(default_argument, None)
        return widget(*bound.args, **bound.kwargs)
    return widget(*args, **kwargs)


def _slider(*args, **kwargs):
    return _state_aware_widget(st.slider, "value", *args, **kwargs)


def _number_input(*args, **kwargs):
    return _state_aware_widget(st.number_input, "value", *args, **kwargs)


def _checkbox(*args, **kwargs):
    return _state_aware_widget(st.checkbox, "value", *args, **kwargs)


def _selectbox(*args, **kwargs):
    return _state_aware_widget(st.selectbox, "index", *args, **kwargs)


def _radio(*args, **kwargs):
    return _state_aware_widget(st.radio, "index", *args, **kwargs)


def _text_input(*args, **kwargs):
    return _state_aware_widget(st.text_input, "value", *args, **kwargs)


def _text_area(*args, **kwargs):
    return _state_aware_widget(st.text_area, "value", *args, **kwargs)


def _packing_preprocess_workers(value=None, *, platform_name=None, cpu_count=None):
    """Mirror the trainer's platform-aware packing worker safety limit."""
    platform_name = os.name if platform_name is None else str(platform_name)
    cpu_count = (os.cpu_count() or 1) if cpu_count is None else int(cpu_count)
    cpu_count = max(1, cpu_count)
    maximum = min(4 if platform_name == "nt" else 32, cpu_count)
    automatic = min(4 if platform_name == "nt" else 8, cpu_count)
    requested = automatic if value is None else int(value)
    return max(1, min(requested, maximum))

# ═══════════════════════════════════════════════════════════════
# Preset definitions
# ═══════════════════════════════════════════════════════════════
PRESETS = load_model_presets()

# ═══════════════════════════════════════════════════════════════
# CSS — dark theme, clean modern look
# ═══════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
    [data-testid="stAppDeployButton"] { display: none; }

    /* Architecture diagram blocks */
    .arch-wrap {
        display: flex; flex-direction: column; align-items: center;
        width: 100%;
    }
    .arch-block {
        display: flex; flex-direction: column; align-items: center;
        justify-content: center;
        padding: 10px 20px; border-radius: 10px; margin: 3px 0;
        font-family: 'Courier New', monospace; font-size: 14px;
        font-weight: 700; letter-spacing: 0.5px;
        border: 1px solid rgba(255,255,255,0.08);
        width: 100%; max-width: 360px;
        transition: transform 0.15s;
    }
    .arch-block:hover { transform: translateX(4px); }
    .arch-arrow {
        color: #64748b; text-align: center; font-size: 16px;
        line-height: 1; margin: 1px 0; font-weight: 300;
    }
    .arch-label {
        font-size: 10px; opacity: 0.65; font-weight: 400;
        margin-top: 2px; font-family: -apple-system, sans-serif;
        letter-spacing: 0.3px;
    }
    .arch-summary {
        width: 100%; max-width: 560px; display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px;
        margin: 2px 0 10px 0;
    }
    .arch-stat {
        background: #111c2e; border: 1px solid #26354b; border-radius: 8px;
        padding: 8px 6px; text-align: center;
    }
    .arch-stat-value {
        color: #f8fafc; font: 700 14px 'Courier New', monospace;
    }
    .arch-stat-label {
        color: #7f8da3; font-size: 9px; margin-top: 2px;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .arch-split {
        width: 100%; max-width: 500px; display: grid;
        grid-template-columns: 1fr 1fr; gap: 8px; margin: 2px 0;
    }
    .arch-branch {
        background: #162033; border: 1px solid #334155; border-radius: 9px;
        padding: 8px 10px; text-align: center; color: #dbeafe;
        font: 700 12px 'Courier New', monospace;
    }
    .arch-branch span {
        display: block; color: #8291a8; font: 400 9px -apple-system, sans-serif;
        margin-top: 3px;
    }
    .recurrent-shell {
        width: 100%; max-width: 520px; box-sizing: border-box;
        border: 1px solid #a855f7; border-radius: 14px; padding: 10px;
        background: linear-gradient(145deg, rgba(88,28,135,.5), rgba(30,20,55,.88));
        box-shadow: 0 0 20px rgba(168,85,247,.10);
    }
    .recurrent-title {
        color: #e9d5ff; text-align: center; font-size: 11px;
        font-weight: 700; letter-spacing: .8px; text-transform: uppercase;
        margin-bottom: 7px;
    }
    .recurrent-core {
        border-radius: 10px; padding: 11px; text-align: center;
        background: linear-gradient(135deg, #4a1d5e, #8b2fc9);
        color: white; font: 700 14px 'Courier New', monospace;
    }
    .recurrent-core span {
        display: block; opacity: .75; font: 400 10px -apple-system, sans-serif;
        margin-top: 4px;
    }
    .arch-loop-arrow {
        color: #d8b4fe; text-align: center; font: 700 12px 'Courier New', monospace;
        margin-top: 7px;
    }
    /* Architecture precision view */
    .arch2-meta { width: 100%; display: flex; flex-wrap: wrap; gap: 4px; margin: 2px 0 6px; justify-content: center; }
    .arch2-chip-pair { display: inline-flex; align-items: center; white-space: nowrap; }
    .arch2-chip-label { color: #7f8da3; font: 400 9px -apple-system, sans-serif; margin: 1px 2px 1px 6px; }
    .arch2-chip { display: inline-block; padding: 1px 6px; border-radius: 6px; font: 600 9px 'Courier New', monospace; letter-spacing: 0.2px; border: 1px solid transparent; white-space: nowrap; }
    .prec-fp32 { background: rgba(245,158,11,.16); color: #fbbf24; border-color: rgba(245,158,11,.35); }
    .prec-bf16 { background: rgba(59,130,246,.16); color: #93c5fd; border-color: rgba(59,130,246,.35); }
    .prec-fp16 { background: rgba(20,184,166,.16); color: #5eead4; border-color: rgba(20,184,166,.35); }
    .prec-fp8 { background: rgba(168,85,247,.18); color: #d8b4fe; border-color: rgba(168,85,247,.38); }
    .prec-off { background: rgba(100,116,139,.14); color: #94a3b8; border-color: rgba(100,116,139,.3); }
    .prec-mix { background: rgba(148,163,184,.14); color: #cbd5e1; border-color: rgba(148,163,184,.3); }
    .arch2-block-chips { margin-top: 5px; text-align: center; line-height: 1.9; }
    .arch2-block-chips .arch2-chip-label { color: rgba(255,255,255,.55); }
    .arch2-note { width: 100%; max-width: 520px; color: #7f8da3; font: 400 9px -apple-system, sans-serif; line-height: 1.6; margin: 2px 0 10px; text-align: left; }
    .arch2-group { width: 100%; max-width: 480px; box-sizing: border-box; border: 1px solid #334155; border-radius: 14px; padding: 10px 10px 8px; background: linear-gradient(150deg, rgba(30,58,95,.5), rgba(17,28,46,.92)); margin: 4px 0; }
    .arch2-group-title { text-align: center; color: #dbeafe; font: 700 12px 'Courier New', monospace; letter-spacing: 0.5px; }
    .arch2-group-sub { text-align: center; color: #94a3b8; font: 400 9.5px -apple-system, sans-serif; margin: 3px 0 8px; line-height: 1.5; }
    .arch2-module { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 8px; align-items: center; background: #0f1a2b; border: 1px solid #22314a; border-radius: 8px; padding: 6px 8px; margin: 3px 0; }
    .arch2-module-name { color: #e2e8f0; font: 600 10.5px 'Courier New', monospace; }
    .arch2-module-detail { color: #7f8da3; font: 400 9px -apple-system, sans-serif; margin-top: 1px; }
    .arch2-module-chips { text-align: right; line-height: 1.9; min-width: 120px; max-width: 58%; }
    .arch2-residual { text-align: center; color: #fbbf24; font: 600 9.5px 'Courier New', monospace; margin: 4px 0; }
    .arch2-layers { display: flex; flex-wrap: wrap; gap: 4px; justify-content: center; margin-top: 8px; border-top: 1px dashed #2b3b53; padding-top: 7px; }
    .arch2-layer-pill { background: #162033; border: 1px solid #334155; border-radius: 6px; padding: 2px 7px; color: #9fb0c7; font: 600 9px 'Courier New', monospace; }
    .arch2-layer-pill.hi { border-color: #2563eb; color: #bfdbfe; background: #1e3354; }
    .arch2-module.cached { border-color: rgba(251,191,36,.55); box-shadow: inset 3px 0 0 #fbbf24; }
    .arch2-module.cached .arch2-module-name { color: #fde68a; }
    .arch2-module.recomputed { border-style: dashed; background: #0d1726; }
    .arch2-module.recomputed .arch2-module-name { color: #94a3b8; }
    .arch2-cache-chip { display: inline-block; padding: 1px 6px; border-radius: 6px; font: 700 9px 'Courier New', monospace; margin-right: 4px; }
    .arch2-cache-chip.gold { background: rgba(245,158,11,.22); color: #fbbf24; border: 1px solid rgba(245,158,11,.55); }
    .arch2-cache-chip.muted { background: rgba(100,116,139,.14); color: #94a3b8; border: 1px dashed rgba(148,163,184,.4); }
    .arch-block.cached { outline: 2px solid rgba(251,191,36,.7); outline-offset: 1px; }
    .arch-block.recomputed { outline: 2px dashed rgba(148,163,184,.45); outline-offset: 1px; }
    .arch2-gold-legend { display: inline-block; padding: 1px 7px; border-radius: 6px; font: 700 9px 'Courier New', monospace; color: #fbbf24; background: rgba(245,158,11,.16); border: 1px solid rgba(245,158,11,.55); margin: 1px 2px 1px 6px; }
    @media (max-width: 700px) {
        .arch2-module { grid-template-columns: 1fr; }
        .arch2-module-chips { text-align: left; }
        .arch2-meta { justify-content: flex-start; }
    }

    @media (max-width: 700px) {
        .arch-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .arch-split { grid-template-columns: 1fr; }
    }

    /* Parameter cards */
    .param-card {
        background: linear-gradient(135deg, #1e293b 0%, #1a2234 100%);
        border: 1px solid #2d3a4e; border-radius: 10px;
        padding: 12px 16px; margin: 6px 0;
    }
    .param-label {
        font-size: 11px; color: #94a3b8; font-weight: 500;
        text-transform: uppercase; letter-spacing: 0.6px;
    }
    .param-value {
        font-size: 20px; font-weight: 700;
        font-family: 'Courier New', monospace;
        color: #f1f5f9; margin-top: 2px;
    }

    /* Badge row */
    .badge {
        display: inline-block;
        background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
        color: white; padding: 4px 14px; border-radius: 20px;
        font-size: 12px; font-weight: 600; margin: 2px 4px;
        white-space: nowrap; font-family: 'Courier New', monospace;
    }
    .badge-moe {
        background: linear-gradient(135deg, #5b21b6 0%, #7c3aed 100%);
    }
    .badge-green {
        background: linear-gradient(135deg, #065f46 0%, #10b981 100%);
    }

    /* Section header */
    .section-title {
        font-size: 11px; font-weight: 600; letter-spacing: 1px;
        color: #64748b; text-transform: uppercase; margin: 20px 0 8px 0;
        border-bottom: 1px solid #1e293b; padding-bottom: 6px;
    }

    /* Streamlit dark overrides (base theme also pinned in scripts/.streamlit/config.toml) */
    .stApp { background: #0f172a; }
    div[data-testid="stExpander"] div[role="button"] p {
        font-size: 14px; font-weight: 600;
    }
    .stDataFrame { font-size: 13px; }
</style>
""",
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════


def fmt_num(n: int) -> str:
    """Format integer with thousands separators."""
    return f"{n:,}"


def compute_intermediate_size(hidden_size: int) -> int:
    """Compute the FFN intermediate size the same way InstinctConfig does."""
    return math.ceil(hidden_size * math.pi / 64) * 64


def compute_head_dim(hidden_size: int, num_attention_heads: int) -> int:
    """Auto-compute head dimension."""
    if num_attention_heads <= 0:
        return 0
    return hidden_size // num_attention_heads


def calc_params(config: dict) -> dict:
    """Calculate full parameter breakdown from a config dict.

    All formulas are implemented in pure Python — no model imports.
    """
    h = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    q_heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config.get("head_dim", compute_head_dim(h, q_heads))
    int_size = config.get("intermediate_size", compute_intermediate_size(h))
    tie_word = config.get("tie_word_embeddings", False)
    use_moe = config.get("use_moe", False)
    num_experts = config.get("num_experts", 4)
    num_experts_per_tok = config.get("num_experts_per_tok", 1)
    moe_int_size = config.get("moe_intermediate_size", int_size)
    arch = config.get("model_architecture", "standard")
    residual_type = config.get("residual_type", "standard")
    qk_bias_enabled = config.get("qk_bias", arch == "recurrsive_instinct")
    qk_norm_enabled = config.get("qk_norm", arch != "recurrsive_instinct")

    # ---- Embedding ----
    embedding = vocab * h

    # ---- Per-layer Full Attention ----
    q_proj = h * (q_heads * head_dim)
    k_proj = h * (kv_heads * head_dim)
    v_proj = h * (kv_heads * head_dim)
    o_proj = (q_heads * head_dim) * h
    qk_bias = (
        q_heads * head_dim + kv_heads * head_dim
        if qk_bias_enabled else 0
    )
    qk_norm = 2 * head_dim if qk_norm_enabled else 0
    full_attn_per_layer = q_proj + k_proj + v_proj + o_proj + qk_bias + qk_norm

    q_proj_str = f"{h} x ({q_heads} x {head_dim})"
    k_proj_str = f"{h} x ({kv_heads} x {head_dim})"
    v_proj_str = f"{h} x ({kv_heads} x {head_dim})"
    o_proj_str = f"({q_heads} x {head_dim}) x {h}"

    # ---- GatedDeltaNet (Linear) Attention params ----
    if arch == "linear":
        lkhd = config.get("linear_key_head_dim", head_dim)
        lvhd = config.get("linear_value_head_dim", head_dim)
        lnkh = config.get("linear_num_key_heads", q_heads)
        lnvh = config.get("linear_num_value_heads", q_heads)
        lkd = config.get("linear_conv_kernel_dim", 4)

        key_dim = lkhd * lnkh
        value_dim = lvhd * lnvh
        conv_dim = key_dim * 2 + value_dim

        conv1d_params = conv_dim * lkd
        dt_bias_A_log = lnvh * 2
        norm = lvhd
        out_proj = value_dim * h
        in_proj_qkv = h * (key_dim * 2 + value_dim)
        in_proj_z = h * value_dim
        in_proj_b = h * lnvh
        in_proj_a = h * lnvh

        linear_attn_per_layer = (
            conv1d_params + dt_bias_A_log + norm + out_proj
            + in_proj_qkv + in_proj_z + in_proj_b + in_proj_a
        )

        lin_attn_formula = (
            f"conv1d={conv_dim}x{lkd}, dt_bias+A_log=2x{lnvh}, "
            f"norm={lvhd}, out_proj={value_dim}x{h}, "
            f"in_proj_qkv={h}x({key_dim}x2+{value_dim}), "
            f"in_proj_z={h}x{value_dim}, "
            f"in_proj_b={h}x{lnvh}, in_proj_a={h}x{lnvh}"
        )

        interval = config.get("full_attention_interval", 4)
        num_full = n_layers // interval if interval > 0 else n_layers
        num_linear = n_layers - num_full
    else:
        linear_attn_per_layer = 0
        lin_attn_formula = ""
        num_full = n_layers
        if arch == "recurrsive_instinct":
            num_full = (
                config.get("prelude_layers", 2)
                + config.get("recurrent_layers", 4)
                + config.get("coda_layers", 2)
            )
        num_linear = 0

    # ---- Per-layer FFN ----
    if use_moe:
        gate_proj = h * moe_int_size
        up_proj = h * moe_int_size
        down_proj = moe_int_size * h
        per_expert = gate_proj + up_proj + down_proj
        router = h * num_experts
        ffn_per_layer = router + num_experts * per_expert
        active_ffn_per_layer = router + num_experts_per_tok * per_expert
        ffn_detail = (
            f"router={h}x{num_experts} + "
            f"{num_experts} experts x ({h}x{moe_int_size} + "
            f"{h}x{moe_int_size} + {moe_int_size}x{h})"
        )
        active_ffn_detail = (
            f"router={h}x{num_experts} + {num_experts_per_tok} active x ({h}x{moe_int_size} + "
            f"{h}x{moe_int_size} + {moe_int_size}x{h})"
        )
    else:
        gate_proj = h * int_size
        up_proj = h * int_size
        down_proj = int_size * h
        ffn_per_layer = gate_proj + up_proj + down_proj
        active_ffn_per_layer = ffn_per_layer
        ffn_detail = f"gate={h}x{int_size}, up={h}x{int_size}, down={int_size}x{h}"
        active_ffn_detail = ffn_detail

    # ---- Norms per layer ----
    norm_count = 4 if arch == "recurrsive_instinct" else 2
    norms_per_layer = norm_count * h

    # ---- Layer totals (per type) ----
    full_layer_total = full_attn_per_layer + ffn_per_layer + norms_per_layer
    full_active_layer_total = full_attn_per_layer + active_ffn_per_layer + norms_per_layer
    if arch == "linear" and num_linear > 0:
        linear_layer_total = linear_attn_per_layer + ffn_per_layer + norms_per_layer
        linear_active_layer_total = linear_attn_per_layer + active_ffn_per_layer + norms_per_layer
    else:
        linear_layer_total = 0
        linear_active_layer_total = 0

    # ---- Final norm ----
    final_norm = h * (2 if arch == "recurrsive_instinct" else 1)

    # ---- LM Head ----
    lm_head = 0 if tie_word else vocab * h

    # ---- RecurrsiveInstinct recurrent input adapter [state || prelude] -> state ----
    recurrent_adapter = 0
    if arch == "recurrsive_instinct":
        recurrent_adapter = 2 * h * h

    # ---- Residual topology ----
    residual_params = 0
    residual_formula = ""
    residual_layers = n_layers
    if arch == "recurrsive_instinct":
        residual_layers = (
            config.get("prelude_layers", 2)
            + config.get("recurrent_layers", 4)
            + config.get("coda_layers", 2)
        )
    if residual_type == "mhc":
        hc = config.get("hc_mult", 4)
        mix = (2 + hc) * hc
        per_connector = mix * (hc * h) + mix + 3
        hyper_head = hc * (hc * h) + hc + 1
        residual_params = 2 * residual_layers * per_connector + hyper_head
        residual_formula = (
            f"2x{residual_layers} connectors x [({mix}x{hc * h})+{mix}+3] "
            f"+ head [({hc}x{hc * h})+{hc}+1]"
        )
    elif residual_type == "attnres":
        residual_params = (2 * residual_layers + 1) * h
        variant = config.get("attnres_variant", "block")
        residual_formula = f"(2x{residual_layers}+1) pseudo-queries x {h} ({variant})"

    # ---- Grand totals ----
    total = (
        embedding
        + num_full * full_layer_total
        + num_linear * linear_layer_total
        + final_norm + lm_head
        + recurrent_adapter
        + residual_params
    )
    total_active = (
        embedding
        + num_full * full_active_layer_total
        + num_linear * linear_active_layer_total
        + final_norm + lm_head
        + recurrent_adapter
        + residual_params
    )

    if arch == "linear":
        breakdown = {
            "Embedding": {"value": embedding, "formula": f"{vocab} x {h}"},
            "Full Attention (per layer)": {
                "value": full_attn_per_layer,
                "formula": (
                    f"q_proj={q_proj_str}, k_proj={k_proj_str}, "
                    f"v_proj={v_proj_str}, o_proj={o_proj_str}, "
                    f"qk_bias={qk_bias}, qk_norm={qk_norm}"
                ),
            },
            "Linear Attention (per layer)": {
                "value": linear_attn_per_layer,
                "formula": lin_attn_formula,
            },
            "Per-Layer FFN": {
                "value": ffn_per_layer,
                "formula": ffn_detail,
            },
            "Per-Layer Norms": {
                "value": norms_per_layer,
                "formula": f"sandwich RMSNorm = {norm_count}x{h}",
            },
            "Layer Distribution": {
                "value": 0,
                "formula": f"{num_full} full attention + {num_linear} linear attention",
            },
            "Final Norm": {
                "value": final_norm,
                "formula": f"{2 if arch == 'recurrsive_instinct' else 1}x RMSNorm({h})",
            },
            "LM Head": {
                "value": lm_head,
                "formula": "0 (tied)" if tie_word else f"{vocab} x {h}",
            },
            "Total Params": {
                "value": total,
                "formula": "",
            },
        }

    else:
        breakdown = {
            "Embedding": {"value": embedding, "formula": f"{vocab} x {h}"},
            "Per-Layer Attention": {
                "value": full_attn_per_layer,
                "formula": (
                    f"q_proj={q_proj_str}, k_proj={k_proj_str}, "
                    f"v_proj={v_proj_str}, o_proj={o_proj_str}, "
                    f"qk_bias={qk_bias}, qk_norm={qk_norm}"
                ),
            },
            "Per-Layer FFN": {
                "value": ffn_per_layer,
                "formula": ffn_detail,
            },
            "Per-Layer Norms": {
                "value": norms_per_layer,
                "formula": f"sandwich RMSNorm = {norm_count}x{h}",
            },
            f"All {num_full} Materialized Layers": {
                "value": num_full * full_layer_total,
                "formula": f"{num_full} x (attn + ffn + norms)",
            },
            "Final Norm": {
                "value": final_norm,
                "formula": f"{2 if arch == 'recurrsive_instinct' else 1}x RMSNorm({h})",
            },
            "LM Head": {
                "value": lm_head,
                "formula": "0 (tied)" if tie_word else f"{vocab} x {h}",
            },
            "Total Params": {
                "value": total,
                "formula": "",
            },
        }

    if residual_params:
        total_row = breakdown.pop("Total Params")
        breakdown[f"Residual ({residual_type})"] = {
            "value": residual_params,
            "formula": residual_formula,
        }
        breakdown["Total Params"] = total_row

    if arch == "recurrsive_instinct":
        breakdown["Recurrent Input Adapter"] = {
            "value": recurrent_adapter,
            "formula": f"Linear(2x{h}, {h}, bias=False)",
        }
        breakdown["Mean Effective Depth"] = {
            "value": 0,
            "formula": (
                f"{config.get('prelude_layers', 2)} + "
                f"{config.get('loop_iters', 8)}x{config.get('recurrent_layers', 4)} + "
                f"{config.get('coda_layers', 2)}"
            ),
        }

    if use_moe:
        if arch == "linear":
            breakdown["Per-Layer Active FFN"] = {
                "value": active_ffn_per_layer,
                "formula": active_ffn_detail,
            }
        else:
            breakdown["Per-Layer Active FFN"] = {
                "value": active_ffn_per_layer,
                "formula": active_ffn_detail,
            }
        breakdown["Active Total"] = {
            "value": total_active,
            "formula": "",
        }

    return breakdown


def estimate_bucket_vram_plan(
    config: dict, *, target_gb: float, bucket_count: int,
    optimizer: str, param_dtype: str, use_compile: bool, compile_mode: str,
    muon_mantissa: bool = False, muon_momentum_dtype: str = 'fp32',
) -> dict:
    """Mirror the trainer's conservative per-card bucket budget for the UI."""
    breakdown = calc_params(config)
    total_params = breakdown["Total Params"]["value"]
    element_bytes = 4 if str(param_dtype) == "fp32" else 2
    optimizer = str(optimizer).lower()
    # parameter + gradient + optimizer state. Muon has one momentum tensor;
    # AdamW has two moments. This intentionally uses total MoE parameters.
    tensors_per_param = 3 if optimizer in {"muon", "adafactor", "adafactory"} else 4
    persistent_gb = total_params * element_bytes * tensors_per_param / 1024 ** 3
    if optimizer == 'muon' and param_dtype == 'bf16' and muon_mantissa:
        # Mixed initialization keeps non-Muon tensors in FP32 AdamW. Include
        # uint16 low bits and the selected momentum instead of counting three
        # BF16 tensors. This remains a planning estimate, not a peak measurement.
        h, layers = config['hidden_size'], config['num_hidden_layers']
        arch = config.get('model_architecture', 'standard')
        if arch == 'recurrsive_instinct':
            layers = sum(config.get(k, d) for k, d in
                         [('prelude_layers', 2), ('recurrent_layers', 4), ('coda_layers', 2)])
        q, kv = config['num_attention_heads'], config['num_key_value_heads']
        dim = config.get('head_dim', compute_head_dim(h, q))
        interval = config.get('full_attention_interval', 4)
        full = layers // interval if arch == 'linear' and interval > 0 else layers
        auxiliary = sum(breakdown[k]['value'] for k in ('Embedding', 'LM Head', 'Final Norm'))
        auxiliary += layers * breakdown['Per-Layer Norms']['value']
        auxiliary += full * ((q + kv) * dim if config.get('qk_bias', arch == 'recurrsive_instinct') else 0)
        auxiliary += full * (2 * dim if config.get('qk_norm', arch != 'recurrsive_instinct') else 0)
        if arch == 'linear':
            kd, vd = config.get('linear_key_head_dim', dim), config.get('linear_value_head_dim', dim)
            nk, nv = config.get('linear_num_key_heads', q), config.get('linear_num_value_heads', q)
            auxiliary += (layers - full) * ((2 * kd * nk + vd * nv)
                          * config.get('linear_conv_kernel_dim', 4) + 2 * nv + vd)
        # Conservatively count custom residual parameters as FP32 AdamW.
        auxiliary += sum(v['value'] for k, v in breakdown.items() if k.startswith('Residual ('))
        auxiliary = min(auxiliary, total_params)
        matrix_bytes = 8 if muon_momentum_dtype == 'bf16' else 10
        persistent_gb = ((total_params - auxiliary) * matrix_bytes + auxiliary * 16) / 1024 ** 3
    bucket_count = max(1, int(bucket_count))
    graph_per_extra = (
        0.50
        if use_compile and compile_mode in ("reduce-overhead", "max-autotune")
        else 0.125
    )
    reserve_gb = 0.50 + graph_per_extra * (bucket_count - 1)
    available_gb = float(target_gb) - persistent_gb - reserve_gb
    token_budget = max(0, math.floor(24576 * available_gb / 15.25))
    return {
        "persistent_gb": persistent_gb,
        "reserve_gb": reserve_gb,
        "available_gb": available_gb,
        "token_budget": token_budget,
    }


def fmt_table(breakdown: dict) -> list:
    """Convert breakdown dict to list-of-dicts for st.dataframe."""
    rows = []
    for name, info in breakdown.items():
        rows.append(
            {
                "Component": name,
                "Parameters": fmt_num(info["value"]),
                "Computation": info["formula"],
            }
        )
    return rows


def _parse_longrope_factors(value, count, default_value):
    """Parse a JSON array or comma-separated LongRoPE factor vector."""
    if isinstance(value, (list, tuple)):
        factors = [float(item) for item in value]
    else:
        text = str(value or "").strip()
        if text.startswith("["):
            factors = [float(item) for item in json.loads(text)]
        else:
            factors = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not factors:
        factors = [float(default_value)] * count
    if len(factors) != count:
        raise ValueError(
            f"LongRoPE factor vector needs {count} values for head_dim={count * 2}; "
            f"got {len(factors)}"
        )
    return factors


def build_config_dict() -> dict:
    """Assemble a InstinctConfig-compatible dict from st.session_state."""
    d = {
        "hidden_size": st.session_state.get("hidden_size", 768),
        "num_hidden_layers": st.session_state.get("num_hidden_layers", 8),
        "vocab_size": st.session_state.get("vocab_size", 6400),
        "dropout": st.session_state.get("dropout", 0.0),
        "hidden_act": st.session_state.get("hidden_act", "silu"),
        "tie_word_embeddings": st.session_state.get("tie_word_embeddings", False),
        "num_attention_heads": st.session_state.get("num_attention_heads", 8),
        "num_key_value_heads": st.session_state.get("num_key_value_heads", 4),
        "max_position_embeddings": st.session_state.get("max_position_embeddings", 32768),
        "rope_theta": st.session_state.get("rope_theta", 1e6),
        "inference_rope_scaling": st.session_state.get("inference_rope_scaling", False),
        "use_moe": st.session_state.get("use_moe", False),
        "use_grad_checkpoint": st.session_state.get("use_grad_checkpoint", 0),
        "rms_norm_eps": st.session_state.get("rms_norm_eps", 1e-6),
        "flash_attn": st.session_state.get("flash_attn", True),
        "intermediate_size": st.session_state.get(
            "intermediate_size",
            compute_intermediate_size(st.session_state.get("hidden_size", 768)),
        ),
        "residual_type": st.session_state.get("residual_type", "standard"),
    }

    # head_dim
    h = d["hidden_size"]
    q_heads = d["num_attention_heads"]
    d["head_dim"] = compute_head_dim(h, q_heads)

    scaling_type = st.session_state.get("rope_scaling_type")
    if scaling_type is None:
        scaling_type = "yarn" if d.get("inference_rope_scaling") else "none"
    d["inference_rope_scaling"] = scaling_type != "none"

    if scaling_type == "yarn":
        d["rope_scaling"] = {
            "type": "yarn",
            "beta_fast": st.session_state.get("beta_fast", 32),
            "beta_slow": st.session_state.get("beta_slow", 1),
            "factor": st.session_state.get("factor", 16),
            "original_max_position_embeddings": st.session_state.get(
                "original_max_position_embeddings", 2048
            ),
            "attention_factor": st.session_state.get("attention_factor", 1.0),
        }
    elif scaling_type == "longrope":
        half_dim = d["head_dim"] // 2
        original_max = int(st.session_state.get(
            "original_max_position_embeddings", 4096
        ))
        factor = float(st.session_state.get(
            "factor", d["max_position_embeddings"] / original_max
        ))
        rope_scaling = {
            "type": "longrope",
            "factor": factor,
            "original_max_position_embeddings": original_max,
            "short_factor": _parse_longrope_factors(
                st.session_state.get("longrope_short_factors"), half_dim, 1.0
            ),
            # PI is only a safe initialization. Replace this vector with the
            # model-specific result from the paper's perplexity search.
            "long_factor": _parse_longrope_factors(
                st.session_state.get("longrope_long_factors"), half_dim, factor
            ),
            "short_attention_factor": float(st.session_state.get(
                "longrope_short_attention_factor", 1.0
            )),
            "short_retained_start_tokens": int(st.session_state.get(
                "longrope_short_retained_tokens", 0
            )),
            "long_retained_start_tokens": int(st.session_state.get(
                "longrope_long_retained_tokens", 0
            )),
        }
        long_attention_factor = float(st.session_state.get(
            "longrope_long_attention_factor", 0.0
        ))
        if long_attention_factor > 0:
            rope_scaling["long_attention_factor"] = long_attention_factor
        d["rope_scaling"] = rope_scaling

    # Model architecture
    d["model_architecture"] = st.session_state.get("model_architecture", "standard")

    # Early Exit
    if st.session_state.get("early_exit_enabled", False):
        d["early_exit_layers"] = st.session_state.get("early_exit_layers", [4, 5, 6, 7])
        d["early_exit_loss_weight"] = st.session_state.get("early_exit_loss_weight", 0.3)

    # Linear arch params
    if d["model_architecture"] == "linear":
        d["full_attention_interval"] = st.session_state.get("full_attention_interval", 4)
        d["linear_conv_kernel_dim"] = st.session_state.get("linear_conv_kernel_dim", 4)
        d["linear_key_head_dim"] = st.session_state.get("linear_key_head_dim", compute_head_dim(h, q_heads))
        d["linear_value_head_dim"] = st.session_state.get("linear_value_head_dim", compute_head_dim(h, q_heads))
        d["linear_num_key_heads"] = st.session_state.get("linear_num_key_heads", q_heads)
        d["linear_num_value_heads"] = st.session_state.get("linear_num_value_heads", q_heads)

    # RecurrsiveInstinct latent recurrent-depth params
    if d["model_architecture"] == "recurrsive_instinct":
        d["recurrent_architecture_version"] = 2
        d["qk_bias"] = bool(st.session_state.get("qk_bias", True))
        d["qk_norm"] = bool(st.session_state.get("qk_norm", False))
        d["prelude_layers"] = int(st.session_state.get("prelude_layers", 2))
        d["recurrent_layers"] = int(st.session_state.get("recurrent_layers", 4))
        d["coda_layers"] = int(st.session_state.get("coda_layers", 2))
        d["loop_iters"] = int(st.session_state.get("loop_iters", 8))
        d["mean_backprop_depth"] = int(st.session_state.get("mean_backprop_depth", 4))
        d["recurrence_sampling"] = st.session_state.get(
            "recurrence_sampling", "lognormal_poisson"
        )
        d["recurrence_log_normal_sigma"] = float(st.session_state.get(
            "recurrence_log_normal_sigma", 1.0
        ))
        d["max_recurrence"] = int(st.session_state.get("max_recurrence", 32))
        d["state_init_std"] = float(st.session_state.get(
            "state_init_std", math.sqrt(2 / 5)
        ))
        d["embedding_scale"] = float(st.session_state.get(
            "embedding_scale", math.sqrt(h)
        ))
        d["use_input_injection"] = bool(st.session_state.get(
            "use_input_injection", True
        ))

    if d["residual_type"] == "mhc":
        d["hc_mult"] = st.session_state.get("hc_mult", 4)
        d["hc_sinkhorn_iters"] = st.session_state.get("hc_sinkhorn_iters", 20)
        d["hc_eps"] = st.session_state.get("hc_eps", 1e-6)
    elif d["residual_type"] == "attnres":
        d["attnres_variant"] = st.session_state.get("attnres_variant", "block")
        d["attnres_block_size"] = st.session_state.get(
            "attnres_block_size", max(1, math.ceil(2 * d["num_hidden_layers"] / 8))
        )

    # MoE
    if d["use_moe"]:
        d["num_experts"] = st.session_state.get("num_experts", 4)
        d["num_experts_per_tok"] = st.session_state.get("num_experts_per_tok", 1)
        d["moe_intermediate_size"] = st.session_state.get(
            "moe_intermediate_size",
            compute_intermediate_size(h),
        )
        d["norm_topk_prob"] = st.session_state.get("norm_topk_prob", True)
        d["router_aux_loss_coef"] = st.session_state.get("router_aux_loss_coef", 5e-4)

    return d


def gen_python_code(cfg: dict) -> str:
    """Generate InstinctConfig instantiation code."""
    is_linear = cfg.get("model_architecture") == "linear"
    is_recurrsive_instinct = cfg.get("model_architecture") == "recurrsive_instinct"
    if is_recurrsive_instinct:
        module = "model.model_recurrsive_instinct"
        cls = "RecurrsiveInstinctConfig"
    else:
        module = "model.model_instinct_linear" if is_linear else "model.model_instinct"
        cls = "InstinctConfig"
    lines = [f"from {module} import {cls}", "", f"config = {cls}("]
    params = [
        ("hidden_size", cfg["hidden_size"]),
        ("num_hidden_layers", cfg["num_hidden_layers"]),
        ("vocab_size", cfg["vocab_size"]),
        ("dropout", cfg["dropout"]),
        ("hidden_act", f'"{cfg["hidden_act"]}"'),
        ("tie_word_embeddings", str(cfg["tie_word_embeddings"])),
        ("num_attention_heads", cfg["num_attention_heads"]),
        ("num_key_value_heads", cfg["num_key_value_heads"]),
        ("max_position_embeddings", cfg["max_position_embeddings"]),
        ("rope_theta", f'{cfg["rope_theta"]:.0f}'),
        ("rms_norm_eps", f'{cfg["rms_norm_eps"]}'),
        ("flash_attn", str(cfg["flash_attn"])),
        ("residual_type", f'"{cfg.get("residual_type", "standard")}"'),
    ]

    if cfg["use_moe"]:
        params.append(("use_moe", "True"))
        params.append(("num_experts", cfg["num_experts"]))
        params.append(("num_experts_per_tok", cfg["num_experts_per_tok"]))
        params.append(("norm_topk_prob", str(cfg["norm_topk_prob"])))
        params.append(("router_aux_loss_coef", f'{cfg["router_aux_loss_coef"]}'))
    else:
        params.append(("use_moe", "False"))

    if cfg.get("use_grad_checkpoint"):
        params.append(("use_grad_checkpoint", cfg.get("use_grad_checkpoint")))

    if cfg.get("residual_type") == "mhc":
        params.append(("hc_mult", cfg.get("hc_mult", 4)))
        params.append(("hc_sinkhorn_iters", cfg.get("hc_sinkhorn_iters", 20)))
        params.append(("hc_eps", cfg.get("hc_eps", 1e-6)))
    elif cfg.get("residual_type") == "attnres":
        params.append(("attnres_variant", f'"{cfg.get("attnres_variant", "block")}"'))
        params.append(("attnres_block_size", cfg.get("attnres_block_size", 2)))

    if cfg["inference_rope_scaling"]:
        params.append(("inference_rope_scaling", "True"))
        params.append(("rope_scaling", repr(cfg["rope_scaling"])))

    if cfg.get("model_architecture") == "linear":
        params.append(("full_attention_interval", cfg.get("full_attention_interval", 4)))
        params.append(("linear_conv_kernel_dim", cfg.get("linear_conv_kernel_dim", 4)))
        params.append(("linear_key_head_dim", cfg.get("linear_key_head_dim", cfg["head_dim"])))
        params.append(("linear_value_head_dim", cfg.get("linear_value_head_dim", cfg["head_dim"])))
        params.append(("linear_num_key_heads", cfg.get("linear_num_key_heads", cfg["num_attention_heads"])))
        params.append(("linear_num_value_heads", cfg.get("linear_num_value_heads", cfg["num_attention_heads"])))

    if cfg.get("model_architecture") == "recurrsive_instinct":
        params.extend([
            ("qk_bias", str(cfg.get("qk_bias", True))),
            ("qk_norm", str(cfg.get("qk_norm", False))),
            ("prelude_layers", cfg.get("prelude_layers", 2)),
            ("recurrent_layers", cfg.get("recurrent_layers", 4)),
            ("coda_layers", cfg.get("coda_layers", 2)),
            ("loop_iters", cfg.get("loop_iters", 8)),
            ("mean_backprop_depth", cfg.get("mean_backprop_depth", 4)),
            ("recurrence_sampling", f'"{cfg.get("recurrence_sampling", "lognormal_poisson")}"'),
            ("recurrence_log_normal_sigma", cfg.get("recurrence_log_normal_sigma", 1.0)),
            ("max_recurrence", cfg.get("max_recurrence", 32)),
            ("state_init_std", cfg.get("state_init_std", math.sqrt(2 / 5))),
            ("embedding_scale", cfg.get("embedding_scale", math.sqrt(cfg["hidden_size"]))),
            ("use_input_injection", str(cfg.get("use_input_injection", True))),
        ])

    if cfg.get("early_exit_layers") and cfg.get("early_exit_layers") != [4, 5, 6, 7]:
        params.append(("early_exit_layers", str(cfg["early_exit_layers"])))
    if cfg.get("early_exit_loss_weight") and cfg["early_exit_loss_weight"] != 0.3:
        params.append(("early_exit_loss_weight", cfg["early_exit_loss_weight"]))

    for i, (k, v) in enumerate(params):
        comma = "," if i < len(params) - 1 else ""
        lines.append(f"    {k}={v}{comma}")

    lines.append(")")
    return "\n".join(lines)


def gen_config_json(cfg: dict) -> str:
    """Generate a clean config.json dict."""
    out = {}
    keys = [
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "max_position_embeddings",
        "rope_theta",
        "hidden_act",
        "dropout",
        "tie_word_embeddings",
        "rms_norm_eps",
        "flash_attn",
        "use_moe",
        "use_grad_checkpoint",
        "residual_type",
    ]
    for k in keys:
        if k == "rope_theta":
            out[k] = int(cfg[k])
        else:
            out[k] = cfg.get(k)

    if cfg.get("inference_rope_scaling") and cfg.get("rope_scaling"):
        out["inference_rope_scaling"] = True
        out["rope_scaling"] = cfg["rope_scaling"]
    else:
        out["inference_rope_scaling"] = False

    out["model_architecture"] = cfg.get("model_architecture", "standard")

    if cfg.get("residual_type") == "mhc":
        for k in ["hc_mult", "hc_sinkhorn_iters", "hc_eps"]:
            out[k] = cfg.get(k)
    elif cfg.get("residual_type") == "attnres":
        for k in ["attnres_variant", "attnres_block_size"]:
            out[k] = cfg.get(k)

    if cfg.get("use_moe"):
        for k in ["num_experts", "num_experts_per_tok", "moe_intermediate_size",
                   "norm_topk_prob", "router_aux_loss_coef"]:
            out[k] = cfg.get(k)

    if cfg.get("model_architecture") == "linear":
        for k in ["full_attention_interval", "linear_conv_kernel_dim",
                   "linear_key_head_dim", "linear_value_head_dim",
                   "linear_num_key_heads", "linear_num_value_heads"]:
            out[k] = cfg.get(k)

    if cfg.get("model_architecture") == "recurrsive_instinct":
        for k in ["recurrent_architecture_version", "qk_bias", "qk_norm",
                  "prelude_layers", "recurrent_layers", "coda_layers",
                  "loop_iters", "mean_backprop_depth", "recurrence_sampling",
                  "recurrence_log_normal_sigma", "max_recurrence",
                  "state_init_std", "embedding_scale", "use_input_injection"]:
            out[k] = cfg.get(k)

    if cfg.get("early_exit_layers"):
        out["early_exit_layers"] = cfg["early_exit_layers"]
    if cfg.get("early_exit_loss_weight"):
        out["early_exit_loss_weight"] = cfg["early_exit_loss_weight"]

    return json.dumps(out, indent=2)


_ROPE_PRESET_KEYS = {
    "beta_fast", "beta_slow", "factor",
    "original_max_position_embeddings", "attention_factor",
    "short_factor", "long_factor", "short_retained_start_tokens",
    "long_retained_start_tokens", "short_attention_factor",
    "long_attention_factor",
}

_LEGACY_PRESET_NAMES = load_legacy_preset_names()
_OPTIONAL_PRESET_DEFAULTS = {
    "num_experts": 4,
    "num_experts_per_tok": 1,
    "norm_topk_prob": True,
    "router_aux_loss_coef": 5e-4,
}


def _preset_fingerprint(preset_name) -> str:
    """Preset 定义的稳定指纹，用于区分「同一预设下的手动修改」与「旧版本存档」。

    指纹随 PRESETS 定义内容变化。恢复存档时指纹一致说明预设定义未变，
    用户在预设基础上手动调整过的值应原样保留；指纹不一致（预设随代码
    修订过，或存档来自没有指纹的旧版本）才重新套用当前预设定义。
    """
    preset_name = _LEGACY_PRESET_NAMES.get(preset_name, preset_name)
    data = PRESETS.get(preset_name)
    if data is None:
        return ""
    blob = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _config_preset_value(config_dict, key):
    """Read flattened preset fields from serialized nested RoPE configs."""
    if key == "rope_scaling_type":
        if not config_dict.get("inference_rope_scaling", False):
            return "none"
        rope = config_dict.get("rope_scaling") or config_dict.get("rope_parameters") or {}
        return rope.get("rope_type", rope.get("type", "yarn"))
    if key in config_dict:
        return config_dict[key]
    if key in _ROPE_PRESET_KEYS:
        rope = config_dict.get("rope_scaling") or config_dict.get("rope_parameters") or {}
        return rope.get(key)
    return _OPTIONAL_PRESET_DEFAULTS.get(key)


def load_config_to_session(config_dict: dict):
    """Populate st.session_state from a config dict (reverse of build_config_dict).
    Detects matching preset name; falls back to 'Custom'."""
    # Detect matching preset
    matched = "Custom"
    for name, preset in PRESETS.items():
        match = True
        for k, v in preset.items():
            if _config_preset_value(config_dict, k) != v:
                match = False
                break
        if match:
            matched = name
            break

    st.session_state.preset = matched
    if matched != "Custom":
        init_from_preset(matched)
        return

    # Manual populate for custom configs
    st.session_state.hidden_size = config_dict.get("hidden_size", 768)
    st.session_state.intermediate_size = config_dict.get(
        "intermediate_size", compute_intermediate_size(st.session_state.hidden_size)
    )
    st.session_state.num_hidden_layers = config_dict.get("num_hidden_layers", 8)
    st.session_state.vocab_size = config_dict.get("vocab_size", 6400)
    st.session_state.dropout = config_dict.get("dropout", 0.0)
    st.session_state.hidden_act = config_dict.get("hidden_act", "silu")
    st.session_state.tie_word_embeddings = config_dict.get("tie_word_embeddings", False)
    st.session_state.num_attention_heads = config_dict.get("num_attention_heads", 8)
    st.session_state.num_key_value_heads = config_dict.get("num_key_value_heads", 4)
    st.session_state.max_position_embeddings = config_dict.get("max_position_embeddings", 32768)
    st.session_state.rope_theta = float(config_dict.get("rope_theta", 1e6))
    st.session_state.inference_rope_scaling = config_dict.get("inference_rope_scaling", False)
    st.session_state.use_moe = config_dict.get("use_moe", False)
    st.session_state.use_grad_checkpoint = config_dict.get("use_grad_checkpoint", 0)
    st.session_state.rms_norm_eps = config_dict.get("rms_norm_eps", 1e-6)
    st.session_state.flash_attn = config_dict.get("flash_attn", True)
    st.session_state.residual_type = config_dict.get("residual_type", "standard")
    st.session_state.pop("_residual_radio", None)
    st.session_state.hc_mult = config_dict.get("hc_mult", 4)
    st.session_state.hc_sinkhorn_iters = config_dict.get("hc_sinkhorn_iters", 20)
    st.session_state.hc_eps = config_dict.get("hc_eps", 1e-6)
    st.session_state.attnres_variant = config_dict.get("attnres_variant", "block")
    st.session_state.attnres_block_size = config_dict.get(
        "attnres_block_size", max(1, math.ceil(2 * st.session_state.num_hidden_layers / 8))
    )

    # Model architecture
    arch = config_dict.get("model_architecture", "standard")
    st.session_state.model_architecture = arch

    # RoPE scaling params (legacy configs without a type are YaRN).
    rs = config_dict.get("rope_scaling") or {}
    if config_dict.get("inference_rope_scaling") and rs:
        rope_type = rs.get("rope_type", rs.get("type", "yarn"))
        st.session_state.rope_scaling_type = rope_type
        st.session_state.beta_fast = rs.get("beta_fast", 32)
        st.session_state.beta_slow = rs.get("beta_slow", 1)
        st.session_state.factor = rs.get("factor", 16)
        st.session_state.original_max_position_embeddings = rs.get("original_max_position_embeddings", 2048)
        st.session_state.attention_factor = rs.get("attention_factor", 1.0)
        if rope_type == "longrope":
            st.session_state.longrope_short_attention_factor = rs.get(
                "short_attention_factor", rs.get("attention_factor", 1.0)
            )
            st.session_state.longrope_long_attention_factor = rs.get(
                "long_attention_factor", rs.get("attention_factor", 0.0)
            )
            st.session_state.longrope_short_factors = json.dumps(rs.get("short_factor", []))
            st.session_state.longrope_long_factors = json.dumps(rs.get("long_factor", []))
            st.session_state.longrope_short_retained_tokens = rs.get(
                "short_retained_start_tokens", rs.get("retained_start_tokens", 0)
            )
            st.session_state.longrope_long_retained_tokens = rs.get(
                "long_retained_start_tokens", rs.get("retained_start_tokens", 0)
            )
    else:
        st.session_state.rope_scaling_type = "none"

    # MoE
    if config_dict.get("use_moe"):
        st.session_state.num_experts = config_dict.get("num_experts", 4)
        st.session_state.num_experts_per_tok = config_dict.get("num_experts_per_tok", 1)
        st.session_state.moe_intermediate_size = config_dict.get(
            "moe_intermediate_size",
            compute_intermediate_size(st.session_state.hidden_size),
        )
        st.session_state.norm_topk_prob = config_dict.get("norm_topk_prob", True)
        st.session_state.router_aux_loss_coef = config_dict.get("router_aux_loss_coef", 5e-4)

    # Linear arch
    if arch == "linear":
        st.session_state.full_attention_interval = config_dict.get("full_attention_interval", 4)
        st.session_state.linear_conv_kernel_dim = config_dict.get("linear_conv_kernel_dim", 4)
        st.session_state.linear_key_head_dim = config_dict.get(
            "linear_key_head_dim",
            compute_head_dim(st.session_state.hidden_size, st.session_state.num_attention_heads),
        )
        st.session_state.linear_value_head_dim = config_dict.get(
            "linear_value_head_dim",
            compute_head_dim(st.session_state.hidden_size, st.session_state.num_attention_heads),
        )
        st.session_state.linear_num_key_heads = config_dict.get("linear_num_key_heads", st.session_state.num_attention_heads)
        st.session_state.linear_num_value_heads = config_dict.get("linear_num_value_heads", st.session_state.num_attention_heads)

    # RecurrsiveInstinct recurrent-depth arch
    if arch == "recurrsive_instinct":
        st.session_state.qk_bias = config_dict.get("qk_bias", True)
        st.session_state.qk_norm = config_dict.get("qk_norm", False)
        st.session_state.prelude_layers = config_dict.get("prelude_layers", 2)
        st.session_state.recurrent_layers = config_dict.get("recurrent_layers", 4)
        st.session_state.coda_layers = config_dict.get("coda_layers", 2)
        st.session_state.loop_iters = config_dict.get(
            "loop_iters", config_dict.get("mean_recurrence", 8)
        )
        st.session_state.mean_backprop_depth = config_dict.get("mean_backprop_depth", 4)
        st.session_state.recurrence_sampling = config_dict.get(
            "recurrence_sampling", "lognormal_poisson"
        )
        st.session_state.recurrence_log_normal_sigma = config_dict.get(
            "recurrence_log_normal_sigma", 1.0
        )
        st.session_state.max_recurrence = config_dict.get("max_recurrence", 32)
        st.session_state.state_init_std = config_dict.get(
            "state_init_std", math.sqrt(2 / 5)
        )
        st.session_state.embedding_scale = config_dict.get(
            "embedding_scale", math.sqrt(config_dict.get("hidden_size", 768))
        )
        st.session_state.use_input_injection = config_dict.get(
            "use_input_injection", True
        )

    # Early Exit
    ee_layers = config_dict.get("early_exit_layers")
    st.session_state.early_exit_enabled = bool(ee_layers)
    if ee_layers:
        st.session_state.early_exit_layers = ee_layers
        st.session_state.early_exit_loss_weight = config_dict.get("early_exit_loss_weight", 0.3)


def parse_training_metrics(log_text):
    """Extract training metrics from log for charting. Returns list of dicts.

    Keep history when a launch explicitly resumes the same saved run. New or
    unidentified launches start a new curve. ETA windows reset on every launch;
    lifecycle status still uses only the latest launch's log segment.
    """
    try:
        from trainer.training_eta import RecentThroughputETA
    except ModuleNotFoundError as exc:
        if exc.name != 'trainer':
            raise
        # Streamlit is also launched directly with scripts/ as its cwd.
        import sys
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from trainer.training_eta import RecentThroughputETA

    rows = []
    eta_estimator = RecentThroughputETA()
    eta_epoch = None
    command = ''
    run_weight = None
    first_metric = True

    def command_value(names):
        match = re.search(
            r'(?:^|\s)--(?:' + names + r')(?:=|\s+)(?:"([^"]+)"|\'([^\']+)\'|(\S+))',
            command,
        )
        return next((value for value in match.groups() if value is not None), None) if match else None

    for line in log_text.strip().split("\n"):
        if line.startswith('# command:'):
            command = line[len('# command:'):].strip()
            continue
        if line.startswith('# epochs:'):
            weight = command_value('save_weight|lora_name')
            if not (weight and weight == run_weight and command_value('from_resume') == '1'):
                rows.clear()
            run_weight = weight
            command = ''
            eta_estimator = RecentThroughputETA()
            eta_epoch = None
            first_metric = True
            continue
        resume = re.search(r"Epoch \[(\d+)/\d+\]:.*(?:resume global step (\d+)|跳过前(\d+)个step)", line)
        if resume:
            epoch = int(resume.group(1))
            next_step = int(resume.group(2)) if resume.group(2) else int(resume.group(3)) + 1
            # A periodic checkpoint can predate the last logged step. Discard
            # only the abandoned suffix before plotting the replayed work.
            rows = [row for row in rows if (row['_epoch'], row['_epoch_step']) < (epoch, next_step)]
            eta_estimator = RecentThroughputETA()
            first_metric = True
        ep = re.search(r"Epoch:\[(\d+)/(\d+)\]\((\d+)/~?(\d+)\)", line)
        completed_epoch = (
            'Streaming epoch complete' in line
            and re.search(r'\bcheckpoint_saved:\s*1\b', line) is not None
        )
        if not ep or ('loss:' not in line and not completed_epoch):
            continue
        epoch, _epochs, epoch_step, epoch_steps = map(int, ep.groups())
        if first_metric:
            rows = [row for row in rows if (row['_epoch'], row['_epoch_step']) < (epoch, epoch_step)]
            first_metric = False
        if epoch != eta_epoch:
            eta_estimator = RecentThroughputETA()
            eta_epoch = epoch
        row = {
            "_epoch": epoch,
            "_epoch_step": epoch_step,
            "_global_step": (epoch - 1) * epoch_steps + epoch_step,
        }
        for m in re.finditer(r"([a-zA-Z_]\w*):\s*([\d.eE+-]+)", line):
            try:
                row[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
        # New trainers report synchronized window ETA directly. Recompute
        # legacy logs for the chart without changing the file or running job.
        if 'eta_basis: recent_' not in line:
            elapsed = row.get('elapsed_seconds')
            if elapsed is None and 'elapsed_time' in row:
                elapsed = row['elapsed_time'] * 60
            tokens = re.search(r"\btokens:\s*(\d+)/(\d+)", line)
            if elapsed is not None:
                completed, total = map(int, tokens.groups()) if tokens else (epoch_step, epoch_steps)
                eta = eta_estimator.update(completed, elapsed, total)
                row.pop('epoch_time', None)
                if eta is not None:
                    row['epoch_time'] = eta
        if row:
            rows.append(row)
    return rows


@st.cache_data(show_spinner=False, max_entries=128)
def _training_log_snapshot(path, mtime_ns, size):
    """Cache contents and parsed metrics for one version of a log file."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        content = handle.read()
    return content, parse_training_metrics(content)


def _read_training_log(path):
    if not path:
        return "", []
    try:
        version = os.stat(path)
        return _training_log_snapshot(path, version.st_mtime_ns, version.st_size)
    except OSError:
        return "", []


def _format_training_duration(minutes):
    """Format minute-valued log metrics with normalized days/hours/minutes."""
    if not math.isfinite(minutes):
        return "estimating"
    days, remainder = divmod(max(0, round(minutes * 10)), 14400)
    hours, tenths = divmod(remainder, 600)
    parts = []
    if days:
        parts.append(f"{days} d")
    if days or hours:
        parts.append(f"{hours} h")
    parts.append(f"{tenths / 10:g} min")
    return " ".join(parts)


def render_log_metrics_charts(metrics):
    """Render loss, learning rate and epoch time separately for one log."""
    if not metrics:
        st.info("Waiting for training metrics…")
        return

    latest = metrics[-1]
    durations = []
    elapsed = (latest["elapsed_seconds"] / 60 if "elapsed_seconds" in latest
               else latest.get("elapsed_time"))
    if elapsed is not None:
        durations.append(f"Elapsed: {_format_training_duration(elapsed)}")
    if "epoch_time" in latest:
        durations.append(f"Epoch Remaining: {_format_training_duration(latest['epoch_time'])}")
    elif elapsed is not None:
        durations.append("Epoch Remaining: estimating")
    if durations:
        st.caption(" · ".join(durations))

    loss_keys = sorted({
        key for metric in metrics for key in metric
        if key == "loss" or key.endswith("_loss")
    })
    lr_keys = [
        key for key in ("lr", "learning_rate")
        if any(key in metric for metric in metrics)
    ]
    time_keys = ["epoch_time"] if any("epoch_time" in metric for metric in metrics) else []
    chart_groups = [
        ("Loss", loss_keys),
        ("Learning Rate", lr_keys[:1]),
        ("Epoch Remaining", time_keys),
    ]

    rendered = False
    for title, keys in chart_groups:
        if not keys:
            continue
        rendered = True
        st.caption(title)
        chart_data = [
            {
                "step": metric.get("_global_step", index + 1),
                **{key: metric[key] for key in keys if key in metric},
            }
            for index, metric in enumerate(metrics)
        ]
        if keys == ["epoch_time"]:
            for point in chart_data:
                if "epoch_time" in point:
                    point["duration"] = _format_training_duration(point["epoch_time"])
            # Keep the numeric minute scale; format axis labels and hover text.
            tenths = "round(datum.value * 10)"
            axis_duration = (
                f"({tenths} >= 14400 ? floor({tenths} / 14400) + ' d ' : '') + "
                f"({tenths} >= 600 ? floor(({tenths} % 14400) / 600) + ' h ' : '') + "
                f"format(({tenths} % 600) / 10, '~g') + ' min'"
            )
            st.vega_lite_chart(chart_data, {
                "mark": {"type": "line", "point": True},
                "encoding": {
                    "x": {"field": "step", "type": "quantitative", "title": "Step"},
                    "y": {
                        "field": "epoch_time", "type": "quantitative", "title": title,
                        "axis": {"labelExpr": axis_duration},
                    },
                    "tooltip": [
                        {"field": "step", "type": "quantitative", "title": "Step"},
                        {"field": "duration", "type": "nominal", "title": title},
                    ],
                },
            }, width="stretch")
        else:
            st.line_chart(chart_data, x="step", width="stretch")

    if not rendered:
        st.info("This log has no plottable training metrics yet.")


# ═══════════════════════════════════════════════════════════════
# Architecture diagram (HTML)
# ═══════════════════════════════════════════════════════════════

def precision_options() -> dict:
    """Snapshot the precision controls that the architecture diagram annotates."""
    return {
        "optimizer": st.session_state.get("optimizer", "adamw"),
        "param_dtype": st.session_state.get("param_dtype", "fp32"),
        "activation": st.session_state.get("activation_dtype", "bfloat16"),
        "muon_mantissa": bool(st.session_state.get("muon_mantissa", False)),
        "muon_momentum_dtype": st.session_state.get("muon_momentum_dtype", "fp32"),
        "fp8_training": st.session_state.get("fp8_training", "off"),
        "fp8_filter": st.session_state.get("fp8_filter", "auto"),
        "kv_cache_dtype": st.session_state.get("kv_cache_dtype", "fp32"),
        "use_grad_checkpoint": int(st.session_state.get("use_grad_checkpoint", 0)),
    }


def arch_diagram(cfg: dict, precision: dict | None = None) -> str:
    """Build an HTML architecture diagram with per-module precision labels.

    "precision" mirrors the training panel's precision controls (optimizer,
    parameter/activation dtype, TorchAO FP8 recipe, Muon mantissa, KV cache and
    gradient checkpointing). When omitted the diagram falls back to plain
    AdamW fp32 defaults so CPU-only preset tests can call it directly.
    """
    n = cfg["num_hidden_layers"]
    use_moe = cfg.get("use_moe", False)
    arch = cfg.get("model_architecture", "standard")
    residual_type = cfg.get("residual_type", "standard")
    h = cfg["hidden_size"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", compute_head_dim(h, q_heads))
    int_size = cfg.get("intermediate_size", compute_intermediate_size(h))
    moe_int = cfg.get("moe_intermediate_size", int_size)

    # ── precision model ─────────────────────────────────────────
    profile = {
        "optimizer": "adamw",
        "param_dtype": "fp32",
        "activation": "bfloat16",
        "muon_mantissa": False,
        "muon_momentum_dtype": "fp32",
        "fp8_training": "off",
        "fp8_filter": "auto",
        "kv_cache_dtype": "fp32",
        "use_grad_checkpoint": 0,
    }
    if precision:
        profile.update({key: value for key, value in precision.items() if value is not None})
    optimizer = str(profile["optimizer"]).lower()
    param_dtype = str(profile["param_dtype"]).lower()
    compute = {"bfloat16": "bf16", "float16": "fp16", "fp32": "fp32"}.get(
        str(profile["activation"]).lower(), "bf16"
    )
    fp8_training = str(profile["fp8_training"]).lower()
    fp8_filter = str(profile["fp8_filter"]).lower()
    fp8_on = fp8_training != "off"
    fp8_compute = fp8_on and compute == "bf16"
    fp8_mode = "rowwise" if "rowwise" in fp8_training else "tensorwise"
    mantissa = (
        optimizer == "muon"
        and bool(profile["muon_mantissa"])
        and param_dtype == "bf16"
    )
    matrix_w = "bf16" if mantissa else param_dtype
    aux_w = "fp32" if mantissa else param_dtype
    # fp32 auxiliary parameters (embedding/head/norms) seed the residual stream;
    # bf16 projection outputs are promoted back to fp32 on every residual add.
    residual_dtype = "fp32" if aux_w == "fp32" else aux_w
    if mantissa:
        matrix_opt = "Muon bf16 动量+u16"
        aux_opt = "AdamW 2×fp32"
        opt_summary = "Muon: bf16+uint16 权重 / bf16 动量 · AdamW: 2×fp32"
    elif optimizer == "muon":
        matrix_opt = f"Muon 1×{matrix_w}"
        aux_opt = f"AdamW 2×{param_dtype}"
        opt_summary = f"Muon: 1×{matrix_w} 动量 · AdamW: 2×{param_dtype}"
    elif optimizer == "adafactor":
        matrix_opt = aux_opt = "Adafactor 分解"
        opt_summary = "Adafactor: 分解状态"
    else:
        matrix_opt = aux_opt = f"AdamW 2×{param_dtype}"
        opt_summary = f"AdamW: 2×{param_dtype}"
    linear_compute = f"{compute} → FP8" if fp8_compute else compute
    ckpt_mode = int(profile["use_grad_checkpoint"])
    ckpt_label = {0: "off", 1: "mode1 Attention-only", 2: "mode2 整层",
                  3: "mode3 Dense selective", 4: "mode4 预算 selective"}.get(
        ckpt_mode, "off"
    )
    # Gradient-checkpoint activation cache coverage:
    #   mode 0: nothing is replayed in backward -> every module keeps its activations.
    #   mode 1: only the attention core is replayed -> everything else keeps them.
    #   mode 2: the whole transformer layer is replayed -> only the layer input lasts.
    layer_internal_cached = ckpt_mode in (0, 1)
    attention_core_cached = ckpt_mode == 0
    block_cached = ckpt_mode in (0, 1)
    layer_cache = "saved" if layer_internal_cached else "recomputed"
    projection_cache = "saved" if ckpt_mode == 3 else layer_cache
    ffn_projection_cache = "saved" if ckpt_mode == 3 else layer_cache
    attn_cache = "saved" if attention_core_cached else "recomputed"
    if ckpt_mode == 3 and cfg.get("flash_attn", True) and cfg.get("dropout", 0.0) == 0.0:
        attn_cache = "saved"
    if ckpt_mode == 4:
        attn_cache = None  # selected by bucket, rather than every layer unconditionally
    block_cache = "saved" if block_cached else "recomputed"
    kv_dtype = str(profile["kv_cache_dtype"]).lower()
    attn_backend = "Flash/Flex/SDPA" if cfg.get("flash_attn", True) else "SDPA/math"
    attn_type = (
        f"MHA {q_heads}×{head_dim}"
        if q_heads == kv_heads
        else f"GQA {q_heads}q/{kv_heads}kv × {head_dim}"
    )
    ffn_label = "MoE-FFN" if use_moe else "SwiGLU FFN"

    def _esc(text) -> str:
        return (str(text).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))

    def _kind(value) -> str:
        text = str(value).lower()
        if "fp8" in text:
            return "fp8"
        if "bf16" in text:
            return "bf16"
        if "fp16" in text:
            return "fp16"
        if "fp32" in text:
            return "fp32"
        if "off" in text:
            return "off"
        return "mix"

    def _chip(label, value) -> str:
        return (
            f'<span class="arch2-chip-pair">'
            f'<span class="arch2-chip-label">{_esc(label)}</span>'
            f'<span class="arch2-chip prec-{_kind(value)}">{_esc(value)}</span>'
            f'</span>'
        )

    def _chips(items) -> str:
        return "".join(_chip(label, value) for label, value in items)

    def _cache_cls(cache_state) -> str:
        return {"saved": " cached", "recomputed": " recomputed"}.get(cache_state, "")

    def _block(text, detail="", color_start="#1e3a5f", color_end="#2563eb",
               chips=(), cache_state=None):
        chip_html = (
            f'<div class="arch2-block-chips">{_chips(chips)}</div>' if chips else ""
        )
        return (
            f'<div class="arch-block{_cache_cls(cache_state)}" '
            f'style="background: linear-gradient(135deg, '
            f'{color_start} 0%, {color_end} 100%);">'
            f"<div>{text}</div>"
            f'<div class="arch-label">{detail}</div>'
            f"{chip_html}"
            f"</div>"
        )

    def _arrow() -> str:
        return '<div class="arch-arrow">&#9660;</div>'

    def _stat(value, label) -> str:
        return (
            '<div class="arch-stat">'
            f'<div class="arch-stat-value">{value}</div>'
            f'<div class="arch-stat-label">{label}</div></div>'
        )

    def _meta() -> str:
        width = " / ".join(sorted({matrix_w, aux_w})) if matrix_w != aux_w else matrix_w
        fp8_state = f"FP8 {fp8_mode}" if fp8_compute else "off"
        return (
            '<div class="arch2-meta">'
            + _chip("W 权重", width)
            + _chip("C 计算", compute)
            + _chip("G 梯度", "同 W")
            + _chip("O 优化器", opt_summary)
            + _chip("残差流", residual_dtype)
            + _chip("FP8", fp8_state)
            + _chip("检查点", ckpt_label)
            + '<span class="arch2-gold-legend">金色 = 激活保存</span>'
            + "</div>"
        )

    def _note() -> str:
        lines = [
            "W=权重存储 · C=矩阵乘计算（autocast） · G=梯度（与参数同 dtype） · "
            "O=优化器状态；RMSNorm 内部与 CE loss 按 fp32 计算。"
        ]
        ckpt_notes = {
            0: "梯度检查点关闭（mode0）：金色模块的激活全部保存到 backward。",
            1: "mode1（Attention-only）：金色=激活保存，虚线灰框=backward 重算；"
               "仅重算 attention core（QKᵀ/softmax/dropout/AV，输入 q/k/v 仍保存），"
               "QKV/O 投影、QK-Norm、RoPE、FFN 的输出都保留。",
            2: "mode2（整层）：金色=激活保存；层内模块全部在 backward 重算（虚线灰框），"
               "每层只保存一份输入的 fp32 残差流 [B,S,hidden]。",
            3: "mode3（Dense selective）：保留 GEMM 和受支持的融合 Attention 结果；"
               "RMSNorm、RoPE、SwiGLU 中间量重算。显存高于 mode2，目标是提高 MFU。"
               "math Attention、非零 dropout 的 Attention 仍重算；仅支持 standard Dense/残差。",
            4: "mode4（预算 selective）：短桶保留紧凑 K/V、重算 Attention；4096 及更长桶优先保留融合 Attention。"
               "剩余预算保留顶部部分层的 gate/up；输出缓存估算上限 1.75 GiB，不是总显存上限。仅支持 standard Dense/残差。",
        }
        lines.append(ckpt_notes[ckpt_mode])
        if mantissa:
            lines.append(
                f"Muon mantissa：隐藏矩阵 {matrix_w} 高位 + uint16 低位，"
                f"embedding/head/norm 保持 {aux_w} 由 AdamW 管理，"
                f"残差流因此为 {residual_dtype}。"
            )
        if fp8_compute:
            lines.append(
                f"FP8 {fp8_mode}（filter={fp8_filter}）只替换尺寸兼容 Linear 的 "
                f"GEMM，权重与优化器状态仍为 {matrix_w}；反向以 e5m2 动态量化梯度输入。"
            )
        else:
            lines.append("FP8 关闭：投影 GEMM 使用 " + compute + " autocast。")
        if use_moe:
            lines.append(
                "MoE grouped dispatch 直接读取专家权重（BF16），"
                "转换后的 FP8 卷积在此路径不生效。"
            )
        if residual_type != "standard":
            lines.append(f"残差拓扑 {residual_type}，残差/路由参数按辅助参数精度处理。")
        return '<div class="arch2-note">' + "".join(lines) + "</div>"

    def _module(name, detail, chips, cache_state=None) -> str:
        cache_chip = {
            "saved": '<span class="arch2-cache-chip gold">保存</span>',
            "recomputed": '<span class="arch2-cache-chip muted">重算</span>',
        }.get(cache_state, "")
        return (
            f'<div class="arch2-module{_cache_cls(cache_state)}">'
            f'<div><div class="arch2-module-name">{_esc(name)}</div>'
            f'<div class="arch2-module-detail">{_esc(detail)}</div></div>'
            f'<div class="arch2-module-chips">{cache_chip}{_chips(chips)}</div></div>'
        )

    def _residual_line() -> str:
        return (
            '<div class="arch2-residual">'
            f"&#8853; 残差相加 · 残差流 {residual_dtype}</div>"
        )

    def _layer_pills() -> str:
        if n > 32:
            indices = list(range(1, 17)) + [None] + list(range(n - 15, n + 1))
        else:
            indices = list(range(1, n + 1))
        pills = []
        for index in indices:
            if index is None:
                pills.append('<span class="arch2-layer-pill">&#8943;</span>')
            else:
                hi = " hi" if index in (1, n) else ""
                pills.append(
                    f'<span class="arch2-layer-pill{hi}">Layer {index}</span>'
                )
        return '<div class="arch2-layers">' + "".join(pills) + "</div>"

    blocks = []
    total_params = calc_params(cfg)["Total Params"]["value"]
    ffn_width_label = "专家 FFN" if use_moe else "FFN"
    ffn_width = moe_int if use_moe else int_size
    blocks.append(
        '<div class="arch-summary">'
        + _stat(f"{total_params:,}", "Parameters")
        + _stat(n, "Layers")
        + _stat(h, "Hidden")
        + _stat(ffn_width, ffn_width_label)
        + "</div>"
    )
    blocks.append(_meta())
    blocks.append(_note())

    # ── Input / embedding ──────────────────────────────────────
    blocks.append(_block("Input", "token ids · int64", "#1e293b", "#334155"))
    blocks.append(_arrow())
    embedding_detail = f"vocab={cfg['vocab_size']} · dim={h}"
    if cfg.get("tie_word_embeddings"):
        embedding_detail += " · tied with LM Head"
    blocks.append(
        _block("Embedding", embedding_detail, "#0f3b5e", "#1d6fa5", cache_state="saved",
               chips=(("W", aux_w), ("输出", residual_dtype), ("G", aux_w), ("O", aux_opt)))
    )
    blocks.append(_arrow())

    # ── RecurrsiveInstinct keeps its recurrent graph, with precision chips ──
    if arch == "recurrsive_instinct":
        prelude = cfg.get("prelude_layers", 2)
        recurrent = cfg.get("recurrent_layers", 4)
        coda = cfg.get("coda_layers", 2)
        recurrences = cfg.get("loop_iters", 32)
        backprop = cfg.get("mean_backprop_depth", 8)
        sigma = cfg.get("recurrence_log_normal_sigma", 1.0)
        materialized = prelude + recurrent + coda
        effective = prelude + recurrent * recurrences + coda
        blocks.append(
            '<div class="arch-summary">'
            + _stat(f"{total_params:,}", "Parameters")
            + _stat(materialized, "Physical layers")
            + _stat(effective, "Mean effective depth")
            + _stat(recurrences, "Mean recurrences")
            + "</div>"
        )
        blocks.append(
            _block(
                f"Prelude x{prelude}",
                f"{attn_type} · {ffn_label} {h}->{int_size}->{h} · sandwich RMSNorm",
                "#0f3b5e", "#1d6fa5", cache_state=block_cache,
                chips=(("W", matrix_w), ("C", compute), ("O", matrix_opt)),
            )
        )
        blocks.append(_arrow())
        blocks.append(
            '<div class="arch-split">'
            '<div class="arch-branch">Input latent e<span>Prelude output, injected every recurrence</span></div>'
            '<div class="arch-branch">Initial state s0<span>TruncNormal, std='
            + f"{cfg.get('state_init_std', math.sqrt(2 / 5)):.4f}"
            + "</span></div>"
            "</div>"
        )
        blocks.append(_arrow())
        blocks.append(
            _block(
                "Input Injection Adapter",
                f"concat [state ; e] -> Linear({2 * h}, {h}, bias=False)",
                "#3b1f6e", "#6d28a8", cache_state=block_cache,
                chips=(("W", matrix_w), ("C", compute), ("O", matrix_opt)),
            )
        )
        blocks.append(_arrow())
        blocks.append(
            '<div class="recurrent-shell">'
            '<div class="recurrent-title">'
            f"Shared recurrent operator R · target mean {recurrences}"
            "</div>"
            '<div class="recurrent-core">'
            f"Core Transformer x{recurrent}"
            f"<span>{attn_type} · Q/K bias={cfg.get('qk_bias', True)} · "
            f"QK norm={cfg.get('qk_norm', False)} · {ffn_label} {int_size}</span>"
            "</div>"
            + _meta()
            + '<div class="arch-loop-arrow">&#8635; log-normal Poisson '
            f"&#963;={sigma:g} · gradient through final {backprop} recurrences</div>"
            "</div>"
        )
        blocks.append(_arrow())
        blocks.append(
            _block("Recurrent RMSNorm", f"RMSNorm({h})", "#4a1d5e", "#7e22ce",
                   cache_state="saved",
                   chips=(("W", aux_w), ("C", "fp32 内部")))
        )
        blocks.append(_arrow())
        blocks.append(
            _block(
                f"Coda x{coda}",
                f"{attn_type} · {ffn_label} {h}->{int_size}->{h} · sandwich RMSNorm",
                "#1b4332", "#2d8a4e", cache_state=block_cache,
                chips=(("W", matrix_w), ("C", compute), ("O", matrix_opt)),
            )
        )
        blocks.append(_arrow())
        blocks.append(
            _block("Final Norm", f"RMSNorm({h})", "#1b4332", "#2d8a4e",
                   cache_state="saved",
                   chips=(("W", aux_w), ("C", "fp32 内部")))
        )
        blocks.append(_arrow())
        lm_detail = f"vocab={cfg['vocab_size']}, dim={h}"
        if cfg.get("tie_word_embeddings"):
            lm_detail += " (tied with embedding)"
        blocks.append(
            _block("LM Head", lm_detail, "#4a1942", "#7c3aed", cache_state="saved",
                   chips=(("W", aux_w), ("C", compute), ("logits", compute),
                          ("O", aux_opt)))
        )
        blocks.append(_arrow())
        blocks.append(
            _block("Output", f"next-token logits {compute} · CE fp32",
                   "#3b0f2e", "#6b1d5e", cache_state="saved",
                   chips=(("loss", "fp32"),))
        )
        return f'<div class="arch-wrap">{"".join(blocks)}</div>'

    # ── Detailed Transformer block (all repetitions share this shape) ──
    if arch == "linear":
        interval = max(1, int(cfg.get("full_attention_interval", 4)))
        full_layers = sum(1 for index in range(n) if (index + 1) % interval == 0)
        linear_layers = n - full_layers
        block_detail = (
            f"Linear Attn x{linear_layers} + Full Attn x{full_layers}"
            f"（每 {interval} 层一次 Full）· {ffn_label} · {residual_type}"
        )
    else:
        block_detail = f"{attn_type} · {ffn_label} · {residual_type}"
    if use_moe:
        block_detail += (
            f"（{cfg.get('num_experts', 4)}E, top-{cfg.get('num_experts_per_tok', 1)}）"
        )
    early_exit_layers = cfg.get("early_exit_layers") or []
    if early_exit_layers:
        block_detail += " · EE=" + ",".join(str(x) for x in early_exit_layers)

    layer_modules = []
    if ckpt_mode in (2, 3, 4):
        # Both checkpoint policies retain the layer input; mode 3 also caches
        # selected expensive results within that boundary.
        layer_modules.append(_module(
            "层输入残差流（保存）",
            f"[B,S,{h}] {residual_dtype} · " + (
                "整层 checkpoint 唯一保留的激活" if ckpt_mode == 2 else
                "按桶/层选择保留 KV、Attention、gate/up" if ckpt_mode == 4 else "另保留 GEMM/融合 Attention 结果"),
            (("C", residual_dtype),), cache_state="saved",
        ))
    layer_modules.extend([
        _module("RMSNorm（输入）", f"hidden {h} · fp32 内部", (
            ("W", aux_w), ("C", "fp32 内部"), ("O", aux_opt),
        ), cache_state=layer_cache),
        _module(
            "Q/K/V 投影",
            f"{h} -> {q_heads * head_dim} / {kv_heads * head_dim} x2" + (" · 短桶仅 K/V 选择保留" if ckpt_mode == 4 else ""),
            (("W", matrix_w), ("C", linear_compute), ("G", matrix_w),
             ("O", matrix_opt)), cache_state=None if ckpt_mode == 4 else projection_cache,
        ),
        _module(
            "QK-Norm",
            f"RMSNorm(head_dim={head_dim}) · 每头归一化",
            (("W", aux_w), ("C", "fp32 内部"), ("O", aux_opt)),
            cache_state=layer_cache,
        ),
        _module(
            "RoPE",
            f"theta={cfg['rope_theta']:.0e} · cos/sin fp32 缓存",
            (("缓存", "fp32"), ("输出", compute)), cache_state=layer_cache,
        ),
        _module(
            f"Attention 核心（{attn_backend}）",
            ("QK^T · softmax(fp32) · AV · checkpoint 重算（输入 q/k/v 保存）"
             if ckpt_mode == 1 else
             "QK^T · softmax(fp32) · AV · 整层重算" if ckpt_mode == 2 else
             "融合结果保存；math / 非零 dropout 重算" if ckpt_mode == 3 else
             "短桶重算；4096+ 桶优先保存融合输出/LSE" if ckpt_mode == 4 else
             "QK^T · softmax(fp32) · AV"),
            (("C", f"{compute} · softmax fp32"), ("KV cache", f"{kv_dtype}（推理）")),
            cache_state=attn_cache,
        ),
        _module(
            "O 投影",
            f"{q_heads * head_dim} -> {h}",
            (("W", matrix_w), ("C", linear_compute), ("G", matrix_w),
             ("O", matrix_opt)), cache_state=projection_cache,
        ),
        _residual_line(),
        _module("RMSNorm（FFN 前）", f"hidden {h} · fp32 内部", (
            ("W", aux_w), ("C", "fp32 内部"), ("O", aux_opt),
        ), cache_state=layer_cache),
    ])
    if use_moe:
        layer_modules.extend([
            _module(
                "Router",
                f"{h} -> {cfg.get('num_experts', 4)} experts · aux loss fp32",
                (("W", matrix_w), ("C", compute), ("G", matrix_w),
                 ("O", matrix_opt), ("aux", "fp32")), cache_state=layer_cache,
            ),
            _module(
                f"MoE-FFN ({cfg.get('num_experts', 4)}E, top-"
                f"{cfg.get('num_experts_per_tok', 1)})",
                f"专家 SwiGLU {h}->{moe_int}->{h} · grouped dispatch 直读权重",
                (("W", matrix_w), ("C", "BF16 grouped"), ("FP8", "不生效")),
                cache_state=layer_cache,
            ),
        ])
    else:
        layer_modules.extend([
            _module(
                "Gate/Up 投影",
                f"{h} -> {int_size} x2 · SwiGLU" + (" · 顶部部分层保留" if ckpt_mode == 4 else ""),
                (("W", matrix_w), ("C", linear_compute), ("G", matrix_w),
                 ("O", matrix_opt)), cache_state=None if ckpt_mode == 4 else ffn_projection_cache,
            ),
            _module(
                "SwiGLU",
                "silu(gate) x up",
                (("C", compute),), cache_state=layer_cache,
            ),
            _module(
                "Down 投影",
                f"{int_size} -> {h}",
                (("W", matrix_w), ("C", linear_compute), ("G", matrix_w),
                 ("O", matrix_opt)), cache_state=ffn_projection_cache,
            ),
        ])
    layer_modules.append(_residual_line())
    blocks.append(
        '<div class="arch2-group">'
        '<div class="arch2-group-title">'
        f"Transformer Layer x{n}"
        "</div>"
        f'<div class="arch2-group-sub">{_esc(block_detail)}</div>'
        + "".join(layer_modules)
        + _layer_pills()
        + "</div>"
    )
    blocks.append(_arrow())

    # ── Final norm / LM head / output ──────────────────────────
    blocks.append(
        _block("Final Norm", f"RMSNorm({h})", "#1b4332", "#2d8a4e",
               cache_state="saved",
               chips=(("W", aux_w), ("C", "fp32 内部"), ("O", aux_opt)))
    )
    blocks.append(_arrow())
    lm_detail = f"vocab={cfg['vocab_size']}, dim={h}"
    if cfg.get("tie_word_embeddings"):
        lm_detail += " (tied with embedding)"
    blocks.append(
        _block("LM Head", lm_detail, "#4a1942", "#7c3aed", cache_state="saved",
               chips=(("W", aux_w), ("C", compute), ("logits", compute),
                      ("G", aux_w), ("O", aux_opt)))
    )
    blocks.append(_arrow())
    blocks.append(
        _block("Output", f"logits {compute} · CE loss fp32",
               "#3b0f2e", "#6b1d5e", cache_state="saved",
               chips=(("loss", "fp32"),))
    )
    return f'<div class="arch-wrap">{"".join(blocks)}</div>'


# ═══════════════════════════════════════════════════════════════
# Initialize session state
# ═══════════════════════════════════════════════════════════════

def init_from_preset(preset_name: str):
    """Apply the catalog's shared preset state before rendering widgets."""
    data = preset_initial_state(preset_name)
    if data is None:
        return
    st.session_state.pop("_residual_radio", None)
    st.session_state.pop("_arch_radio", None)
    st.session_state._sync_arch_radio = True
    st.session_state.update(data)


if "preset" not in st.session_state:
    st.session_state.preset = "RecurrsiveInstinct"
    init_from_preset("RecurrsiveInstinct")

if "model_architecture" not in st.session_state:
    st.session_state.model_architecture = "standard"

def _panel_state_key_allowed(key):
    """Buttons and upload widgets own their state; never restore saved values."""
    return not (key.startswith('btn_') or key in (
        'clear_train_log', 'pipeline_upload', 'train_triggered', 'shutdown_deadline',
    ))


# ═══════════════════════════════════════════════════════════════
# 延迟 widget 值消费：本轮渲染后才写入的键（SFT 配置切换、基座结构同步）
# 在此统一应用——此刻本轮尚无任何控件实例化，直接赋值是安全的。
# ═══════════════════════════════════════════════════════════════
for _pending_key in [k for k in list(st.session_state.keys())
                     if k.startswith("_pending_widget_")]:
    _pending_value = st.session_state.pop(_pending_key)
    st.session_state[_pending_key[len("_pending_widget_"):]] = _pending_value

# Auto-load config from file on first page load (before any user interaction)
if not st.session_state.get("_config_auto_loaded"):
    st.session_state._config_auto_loaded = True
    trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trainer")
    state_file = os.path.join(trainer_dir, "webui_state.json")
    if os.path.exists(state_file):
        with open(state_file, "r", encoding="utf-8") as f:
            saved_state = json.load(f)
        for k, v in saved_state.items():
            if not _panel_state_key_allowed(k):
                continue  # 兼容旧 state 文件里已保存的按钮 key，赋值会报错
            st.session_state[k] = v
        # A named preset is canonical.  Reapply its current definition only
        # when the saved state predates it (fingerprint mismatch, e.g. a state
        # file written by an older revision).  When the fingerprint matches,
        # the user's manual tweaks on top of the preset must survive reload —
        # unconditionally re-running init_from_preset would silently revert
        # batch_size / max_seq_len / optimizer etc. on every page load.
        restored_preset = _LEGACY_PRESET_NAMES.get(
            st.session_state.get("preset"), st.session_state.get("preset")
        )
        if restored_preset in PRESETS and not st.session_state.get("config_template"):
            st.session_state.preset = restored_preset
            if saved_state.get("preset_fingerprint") != _preset_fingerprint(restored_preset):
                init_from_preset(restored_preset)
        st.rerun()
    else:
        default_config = os.path.join(trainer_dir, "config_pretrain.json")
        if os.path.exists(default_config):
            with open(default_config, "r", encoding="utf-8") as f:
                load_config_to_session(json.load(f))
            if st.session_state.preset != "RecurrsiveInstinct":
                st.rerun()

# Handle deferred config load from button click (must run before any widget with the same key)
if "_pending_config_load" in st.session_state:
    load_config_to_session(st.session_state._pending_config_load)
    del st.session_state._pending_config_load
    st.rerun()

# Template loads must precede every model/training widget. Keep inactive widget
# values as ordinary state so Streamlit cleanup cannot discard another stage.
if "_pending_template_load" in st.session_state:
    _template_name, _template_config = st.session_state.pop("_pending_template_load")
    restore_config(st.session_state, _template_config)
    st.session_state.config_template = _template_name
for _config_key, _config_value in snapshot_config(st.session_state).items():
    st.session_state[_config_key] = _config_value

# ═══════════════════════════════════════════════════════════════
# Refresh recovery — detect running training process on page reload
# ═══════════════════════════════════════════════════════════════
def _training_script_from_argv(argv):
    """Return a ``train_*`` script stem from a real ``.py`` argv entry."""
    for argument in argv or ():
        candidate = str(argument).strip('"\'')
        if not candidate.lower().endswith('.py'):
            continue
        stem = os.path.splitext(os.path.basename(candidate))[0]
        if re.fullmatch(r'train_[A-Za-z0-9_]+', stem):
            return stem
    return None


def _training_mode_from_argv(argv):
    """Return the UI mode, distinguishing CPT from ordinary pretraining."""
    script = _training_script_from_argv(argv)
    arguments = [str(argument).strip('"\'') for argument in (argv or ())]
    if script == "train_pretrain":
        for index, argument in enumerate(arguments[:-1]):
            if argument == "--save_weight" and arguments[index + 1].lower().startswith("cpt_"):
                return "train_cpt"
    return script


def _find_running_train_process():
    """Check if a train_*.py process is still alive. Returns (pid, script_name) or (None, None)."""
    import subprocess as _sp
    # psutil is already installed with Streamlit in the supported environment
    # and avoids WMIC quoting/encoding differences across Windows releases.
    try:
        import psutil
        try:
            from scripts.training_control import local_training_process
        except ModuleNotFoundError:
            from training_control import local_training_process
        repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
        for process in psutil.process_iter(['pid', 'name', 'cmdline']):
            name = (process.info.get('name') or '').lower()
            if name not in ('python', 'python.exe'):
                continue
            if any(str(arg).split('=', 1)[0] == '--autotune_trial'
                   for arg in process.info.get('cmdline') or ()):
                continue
            script = _training_mode_from_argv(process.info.get('cmdline'))
            if script:
                try:
                    local_training_process(int(process.info['pid']), repo_root)
                except (psutil.Error, ValueError):
                    continue
                return int(process.info['pid']), script
        return None, None
    except ImportError:
        pass
    except (OSError, psutil.Error):
        pass

    try:
        if sys.platform == "win32":
            # Do not use ``where name=...``: WMIC parses that expression
            # differently when passed as a subprocess argv list and returns
            # "Invalid alias verb" on current Windows builds.
            result = _sp.run(
                ['wmic', 'process', 'get', 'ProcessId,CommandLine'],
                capture_output=True, timeout=5,
            )
            output = result.stdout.decode('utf-8', errors='replace')
            for line in output.splitlines():
                if '--autotune_trial' in line:
                    continue
                match = re.search(r'(train_[A-Za-z0-9_]+)\.py(?:\s|$)', line)
                if match:
                    parts = line.strip().rsplit(None, 1)
                    if len(parts) == 2 and parts[1].isdigit():
                        mode = match.group(1)
                        if mode == "train_pretrain" and re.search(r'--save_weight\s+["\']?cpt_', line, re.I):
                            mode = "train_cpt"
                        return int(parts[1]), mode
        else:
            result = _sp.run(['pgrep', '-f', 'train_.*\\.py'], capture_output=True, text=True, timeout=5)
            pids = result.stdout.strip().split()
            if pids:
                result2 = _sp.run(['ps', '-p', pids[0], '-o', 'command='], capture_output=True, text=True, timeout=5)
                command = result2.stdout
                if '--autotune_trial' in command:
                    return None, None
                script = 'train_' + command.split('train_')[1].split('.py')[0] if 'train_' in command else '?'
                if script == "train_pretrain" and re.search(r'--save_weight\s+["\']?cpt_', command, re.I):
                    script = "train_cpt"
                return int(pids[0]), script
    except Exception:
        pass
    return None, None

def _latest_train_log(trainer_dir):
    """Return the most recently modified training log file (or None)."""
    candidates = []
    logs_dir = os.path.join(trainer_dir, "logs")
    if os.path.isdir(logs_dir):
        candidates += [os.path.join(logs_dir, f) for f in os.listdir(logs_dir) if f.endswith(".log")]
    legacy = os.path.join(trainer_dir, "train_output.log")
    if os.path.exists(legacy):
        candidates.append(legacy)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


_DEFAULT_WEIGHT_PREFIX = {
    "pretrain": "pretrain",
    "cpt": "cpt",
    "full_sft": "full_sft",
    "lora": "lora",
    "dpo": "dpo",
    "ppo": "ppo_actor",
    "grpo": "grpo",
    "agent": "agent",
    "distillation": "full_dist",
}

_DEFAULT_EPOCHS = {
    "pretrain": 2,
    "cpt": 1,
    "full_sft": 2,
    "lora": 10,
    "dpo": 1,
    "ppo": 1,
    "grpo": 1,
    "agent": 1,
    "distillation": 6,
}

_DEFAULT_LEARNING_RATES = {
    "pretrain": 5e-4,
    "cpt": 3e-5,
    "full_sft": 1e-5,
    "lora": 1e-4,
    "dpo": 4e-8,
    "ppo": 3e-7,
    "grpo": 3e-7,
    "agent": 3e-7,
    "distillation": 5e-6,
}

_DATASET_KINDS_BY_TRAIN_TYPE = {
    "pretrain": {"pretrain"},
    "cpt": {"pretrain"},
    "full_sft": {"sft"},
    "lora": {"sft", "lora"},
    "dpo": {"dpo"},
    "ppo": {"rlaif"},
    "grpo": {"rlaif"},
    "agent": {"agent"},
    "distillation": {"sft"},
}

_DEFAULT_DATASET_NAMES = {
    "pretrain": "pretrain_t2t_mini.jsonl",
    "cpt": "pretrain_continue.jsonl",
    "full_sft": "sft_t2t_mini.jsonl",
    "lora": "lora_identity.jsonl",
    "dpo": "dpo.jsonl",
    "ppo": "rlaif.jsonl",
    "grpo": "rlaif.jsonl",
    "agent": "agent_rl.jsonl",
    "distillation": "sft_t2t_mini.jsonl",
}

_TRAINER_NAME = {
    "cpt": "pretrain",
}

# 暂停退出码：训练进程识别到 .pause_request 标记后保存检查点并以 42 退出，
# 与 0=成功 / 其他=失败 相区分，WebUI 轮询时据此把状态置为 "paused"。
PAUSE_EXIT_CODE = 42


def _default_weight_prefix(train_type):
    return _DEFAULT_WEIGHT_PREFIX.get(train_type, train_type)


def _default_epochs(train_type):
    return _DEFAULT_EPOCHS.get(train_type, 2)


def _default_learning_rate(train_type):
    return _DEFAULT_LEARNING_RATES.get(train_type, 5e-4)


def _trainer_name(train_type):
    """Map a UI training mode to its underlying trainer/config stem."""
    return _TRAINER_NAME.get(train_type, train_type)


# Trainers read JSONL sources and their compiled parquet equivalents.  Report
# sidecars (``*.report.json``) deliberately do not match, so a compiled corpus
# never contributes a second, unreadable entry to the picker.
_DATASET_SUFFIXES = (".jsonl", ".jsonl.gz", ".parquet", ".pq")


def _dataset_kind(filename):
    """Classify top-level dataset files by their filename prefix."""
    name = os.path.basename(os.fspath(filename)).lower()
    if not name.endswith(_DATASET_SUFFIXES):
        return None
    for prefix in ("pretrain", "sft", "lora", "dpo", "rlaif", "agent"):
        if name.startswith(prefix):
            return prefix
    return None


def _available_training_datasets(train_type, dataset_dir=None):
    """Return JSONL/parquet datasets for a trainer; ``sft*`` means SFT."""
    if dataset_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        dataset_dir = os.path.join(repo_root, "dataset")
        display_prefix = dataset_dir
    else:
        dataset_dir = os.fspath(dataset_dir)
        display_prefix = dataset_dir
    accepted = _DATASET_KINDS_BY_TRAIN_TYPE.get(train_type, set())
    try:
        names = os.listdir(dataset_dir)
    except OSError:
        return []
    paths = [
        os.path.join(display_prefix, name)
        for name in names
        if _dataset_kind(name) in accepted
        and os.path.isfile(os.path.join(dataset_dir, name))
    ]
    default_name = _DEFAULT_DATASET_NAMES.get(train_type)
    return sorted(
        paths,
        key=lambda path: (os.path.basename(path) != default_name, os.path.basename(path).lower()),
    )


def _dataset_option_label(path):
    kind = (_dataset_kind(path) or "unknown").upper()
    try:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        return f"{kind} · {os.path.basename(path)} ({size_mb:,.1f} MiB)"
    except OSError:
        return f"{kind} · {os.path.basename(path)}"


def _arch_tag():
    architecture = st.session_state.get("model_architecture", "standard")
    tag = {"standard": "", "linear": "_linear", "recurrsive_instinct": "_recurrsive_instinct"}.get(
        architecture, f"_{architecture}"
    )
    residual_type = st.session_state.get("residual_type", "standard")
    if residual_type == "mhc":
        tag += "_mhc"
    elif residual_type == "attnres":
        variant = st.session_state.get("attnres_variant", "block")
        tag += f"_attnres_{variant}"
        if variant == "block":
            tag += str(st.session_state.get("attnres_block_size", 2))
    return tag


def _matches_arch_tag(prefix, arch_tag):
    """Match generated weight prefixes without mixing backbone/residual topologies."""
    if arch_tag:
        return prefix.endswith(arch_tag)
    return not (
        prefix.endswith(("_linear", "_recurrsive_instinct", "_mhc", "_attnres_full"))
        or re.search(r"_attnres_block\d+$", prefix) is not None
    )


def _persist_panel_state(trainer_dir):
    """把训练面板参数（含训练超参）写入 webui_state.json，刷新/重启后自动恢复。"""
    state = snapshot_config(st.session_state)
    # Panel reloads resume monitoring; reusable templates never restore job IDs.
    for key in ('autotune_run_dir', 'autotune_result', 'pipeline_run_dir', 'history_log_select',
                'train_log_path'):
        if isinstance(st.session_state.get(key), str):
            state[key] = st.session_state[key]
    state["config_template"] = st.session_state.get("config_template", "")
    state["preset_fingerprint"] = _preset_fingerprint(st.session_state.get("preset", ""))
    with open(os.path.join(trainer_dir, "webui_state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _latest_checkpoint_prefix(train_type, hidden_size, use_moe, arch_tag=""):
    """Derive the newest matching run id from checkpoints/{train_type}_*_{dim}{moe}_resume.pth."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ckpt_dir = os.path.join(repo_root, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    dim_suffix = f"_{hidden_size}{'_moe' if use_moe else ''}"
    # 按默认权重前缀匹配（如 distillation 对应 full_dist_*），而非直接用 train_type，
    # 否则蒸馏的 full_dist_*_resume.pth 无法被续训发现。
    expect_stem = _default_weight_prefix(train_type) + "_"
    matches = []
    for f in os.listdir(ckpt_dir):
        if not f.endswith("_resume.pth"):
            continue
        stem = f[: -len("_resume.pth")]
        if stem.endswith(dim_suffix):
            prefix = stem[: -len(dim_suffix)]
            if prefix.startswith(expect_stem):
                if not _matches_arch_tag(prefix, arch_tag):
                    continue
                matches.append((os.path.getmtime(os.path.join(ckpt_dir, f)), prefix))
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][1]


def _resolve_save_prefix(train_type, hidden_size, use_moe, from_resume, stamp):
    arch_tag = _arch_tag()
    if from_resume:
        # 1. 暂停状态记录的 weight 优先：这正是刚刚被暂停的那一轮训练，绝不落到旧检查点。
        paused = _read_paused_state()
        if paused and paused.get("weight"):
            weight = paused["weight"]
            if _resume_checkpoint_exists(weight, hidden_size, use_moe):
                st.session_state[f"save_prefix_{train_type}"] = weight
                return weight
        # 2. 会话内已选择的 save_prefix（同会话续训无需重新扫描磁盘）。
        session_key = f"save_prefix_{train_type}"
        prefix = st.session_state.get(session_key)
        if prefix:
            # A fresh run updates this session value before it has necessarily
            # produced a resume checkpoint.  Do not let that stale value mask
            # an older, valid checkpoint already present on disk.
            if (
                _resume_checkpoint_exists(prefix, hidden_size, use_moe)
                and _matches_arch_tag(prefix, arch_tag)
            ):
                return prefix
            st.session_state.pop(session_key, None)
        # 3. 磁盘扫描最新匹配检查点（仍按默认前缀 stem 匹配，保持 train_type 隔离）。
        prefix = _latest_checkpoint_prefix(train_type, hidden_size, use_moe, arch_tag)
        if prefix:
            return prefix
        # 4. 找不到任何续训检查点：不清静合成新前缀，置标记让调用方告警（避免续训落到旧/新权重）。
        st.session_state["_resume_not_found"] = True
        return None
    prefix = f"{_default_weight_prefix(train_type)}_{stamp}{arch_tag}"
    st.session_state[f"save_prefix_{train_type}"] = prefix
    return prefix


def _format_command(cmd, wrap=True):
    """把 argv 列表渲染为命令行文本。

    wrap=True（页面展示）按 flag 逐行换行、以 ``\\`` 续行，便于在侧边栏阅读；
    wrap=False（写日志）输出单行完整命令。逐 token 引号按平台规则处理。
    """
    def _quote(token):
        if sys.platform == "win32":
            return subprocess.list2cmdline([token])
        return shlex.quote(token)

    if not wrap:
        if sys.platform == "win32":
            return subprocess.list2cmdline(cmd)
        return shlex.join(cmd)
    lines = [_quote(cmd[0])]
    current = []
    for token in cmd[1:]:
        if token.startswith("--") and current:
            lines.append("  " + " ".join(current) + " \\")
            current = []
        current.append(_quote(token))
    if current:
        lines.append("  " + " ".join(current))
    elif lines:
        lines[-1] = lines[-1][: -2].rstrip()
    return "\n".join(lines)


# 非从零训练场景自动解析基座权重：按训练类型取 out/ 与 checkpoints/ 中最新
# 可用的基座（排除 _resume 检查点），不再让用户在权重间手选。
_BASE_WEIGHT_FAMILIES = {
    "cpt": ("cpt_", "pretrain_"),
    "full_sft": ("pretrain_",),
    "lora": ("full_sft_",),
    "dpo": ("full_sft_",),
    "ppo": ("full_sft_",),
    "grpo": ("full_sft_",),
    "agent": ("full_sft_",),
    "distillation": ("full_sft_",),
}


def _auto_base_weight(train_type, continue_completed_sft=False):
    """按训练类型返回自动解析的基座权重路径；从零训练（pretrain）返回 None。"""
    if train_type == "pretrain":
        return None
    families = _BASE_WEIGHT_FAMILIES.get(train_type, ())
    if train_type == "full_sft" and continue_completed_sft:
        families = ("full_sft_",)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = []
    for sub in ("out", "checkpoints"):
        directory = os.path.join(repo_root, sub)
        if not os.path.isdir(directory):
            continue
        for name in os.listdir(directory):
            if not name.endswith(".pth") or "_resume.pth" in name:
                continue
            stem = name[: -len(".pth")]
            if stem.startswith(families):
                candidates.append(
                    (os.path.getmtime(os.path.join(directory, name)),
                     os.path.join(sub, name))
                )
    if not candidates:
        # 类型前缀未命中时（如自定义命名的成品权重），回退到 out/ 下最新的
        # 非续训 .pth——out/ 只存放已完成的模型权重，checkpoints/ 的中间产物
        # 不会误选。
        out_dir = os.path.join(repo_root, "out")
        if os.path.isdir(out_dir):
            for name in os.listdir(out_dir):
                if name.endswith(".pth") and "_resume.pth" not in name:
                    candidates.append(
                        (os.path.getmtime(os.path.join(out_dir, name)),
                         os.path.join("out", name))
                    )
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _resolve_cli_from_weight(train_type, cfg, continue_completed_sft=False):
    """解析 --from_weight 的值：非从零场景自动取最新相关基座。"""
    return _auto_base_weight(train_type, continue_completed_sft)


# 模型结构键：非从零训练时以基座 checkpoint 保存的配置为准。
# 训练超参与精度选项（param_dtype、use_grad_checkpoint、router_aux_loss_coef
# 等）不在其中，仍来自面板。
_BASE_MODEL_CONFIG_KEYS = (
    "hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads",
    "num_key_value_heads", "head_dim", "intermediate_size", "hidden_act",
    "dropout", "tie_word_embeddings", "rms_norm_eps", "flash_attn",
    "max_position_embeddings", "rope_theta", "inference_rope_scaling",
    "rope_scaling",
    "use_moe", "num_experts", "num_experts_per_tok", "norm_topk_prob",
    "moe_intermediate_size",
    "model_architecture", "residual_type",
    "full_attention_interval", "linear_conv_kernel_dim", "linear_key_head_dim",
    "linear_value_head_dim", "linear_num_key_heads", "linear_num_value_heads",
    "qk_bias", "qk_norm", "prelude_layers", "recurrent_layers", "coda_layers",
    "loop_iters", "mean_backprop_depth", "recurrence_sampling",
    "recurrence_log_normal_sigma", "max_recurrence", "state_init_std",
    "embedding_scale", "use_input_injection",
    "hc_mult", "hc_sinkhorn_iters", "hc_eps",
    "attnres_variant", "attnres_block_size",
    "early_exit_layers", "early_exit_loss_weight",
)


def _load_base_model_config(base_weight_path):
    """读取基座权重旁的 .json 配置边车（transformers 风格的 InstinctConfig 转储）。"""
    if not base_weight_path or base_weight_path == "none":
        return None
    path = base_weight_path
    if not os.path.isabs(path):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(repo_root, path)
    json_path = os.path.splitext(path)[0] + ".json"
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return None
    return saved if isinstance(saved, dict) else None


def _sync_panel_from_base_config(base_cfg):
    """把基座 checkpoint 的模型结构同步进面板 widget（仅结构键，不动训练超参）。

    读取不代表锁死：同步只是预填起点，所有控件仍可修改。模型控件在本轮
    已渲染时，写入会降级为延迟标记，由运行开始处的统一消费逻辑应用。
    """
    for key in _BASE_MODEL_CONFIG_KEYS:
        if key in base_cfg:
            _apply_state_value(st.session_state, key, base_cfg[key])
    rs = base_cfg.get("rope_scaling") or {}
    if base_cfg.get("inference_rope_scaling") and rs:
        rope_type = rs.get("rope_type", rs.get("type", "yarn"))
        _apply_state_value(st.session_state, "rope_scaling_type", rope_type)
        for key in ("beta_fast", "beta_slow", "factor",
                    "original_max_position_embeddings", "attention_factor"):
            if key in rs:
                _apply_state_value(st.session_state, key, rs[key])
        if rope_type == "longrope":
            _apply_state_value(st.session_state, "longrope_short_factors",
                               json.dumps(rs.get("short_factor", [])))
            _apply_state_value(st.session_state, "longrope_long_factors",
                               json.dumps(rs.get("long_factor", [])))
            _apply_state_value(st.session_state, "longrope_short_retained_tokens", rs.get(
                "short_retained_start_tokens", rs.get("retained_start_tokens", 0)))
            _apply_state_value(st.session_state, "longrope_long_retained_tokens", rs.get(
                "long_retained_start_tokens", rs.get("retained_start_tokens", 0)))
            _apply_state_value(st.session_state, "longrope_short_attention_factor", rs.get(
                "short_attention_factor", rs.get("attention_factor", 1.0)))
            _apply_state_value(st.session_state, "longrope_long_attention_factor", rs.get(
                "long_attention_factor", rs.get("attention_factor", 0.0)))
    else:
        _apply_state_value(st.session_state, "rope_scaling_type", "none")
    # 预设/拓扑单选框的旧前端选中值会在下一次渲染时触发回退（chosen != preset
    # 重放预设、mapped != model_architecture 改写结构），把它们的会话值显式
    # 对齐到同步后的值——读取不代表锁死，之后用户仍可自由改选。
    _apply_state_value(st.session_state, "_preset_radio", "Custom")
    arch = base_cfg.get("model_architecture", "standard")
    if arch == "linear":
        _apply_state_value(st.session_state, "_arch_radio", "GatedDeltaNet (Linear)")
    elif arch == "recurrsive_instinct":
        _apply_state_value(st.session_state, "_arch_radio", "RecurrsiveInstinct")
    elif base_cfg.get("use_moe", False):
        _apply_state_value(st.session_state, "_arch_radio", "MoE Transformer")
    else:
        _apply_state_value(st.session_state, "_arch_radio", "Standard Transformer")
    residual_labels = {
        "standard": "Standard residual",
        "mhc": "mHC (Manifold-Constrained Hyper-Connections)",
        "attnres": "AttnRes (Attention Residuals)",
    }
    _apply_state_value(
        st.session_state, "_residual_radio",
        residual_labels.get(base_cfg.get("residual_type", "standard"),
                            "Standard residual"),
    )


def _base_weight_routing(base_weight_path):
    """读取基座权重保存的路由设置；缺失、非 MoE 或边车不可读时返回 None。"""
    if not base_weight_path or base_weight_path == "none":
        return None
    saved = _load_base_model_config(base_weight_path)
    if not saved or not saved.get("use_moe"):
        return None
    try:
        return {
            "top_k": int(saved["num_experts_per_tok"]),
            "norm": bool(saved["norm_topk_prob"]),
        }
    except (KeyError, TypeError, ValueError):
        return None


def _build_training_command(train_type, cfg, save_prefix, from_resume,
                            continue_completed_sft=False, apply_autotune=True):
    """按当前面板配置组装将要执行的完整训练命令行。

    命令预览与 Start Training 的实际启动共用这一份实现，保证展示与执行
    永远一致。返回 dict：cmd 及日志头需要的派生值。
    """
    try:
        from scripts.muon_controls import panel_arguments as muon_panel_arguments
    except ModuleNotFoundError:
        from muon_controls import panel_arguments as muon_panel_arguments
    trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trainer")
    script_path = os.path.join(trainer_dir, f"train_{_trainer_name(train_type)}.py")
    if cfg.get("model_architecture") == "linear":
        # linear 架构必须经 run_linear.py 的 sys.modules 劫持启动，直接跑 trainer 会静默回退到标准 Transformer
        runner = os.path.join(os.path.dirname(trainer_dir), "run_linear.py")
        cmd = [sys.executable, "-u", runner, script_path]
    else:
        cmd = [sys.executable, "-u", script_path]
    cmd.extend([
        "--config_path", os.path.join(trainer_dir, f"config_{train_type}.json"),
        "--hidden_size", str(cfg["hidden_size"]),
        "--num_hidden_layers", str(cfg["num_hidden_layers"]),
        "--use_moe", "1" if cfg["use_moe"] else "0",
    ])
    tokenizer_path = (st.session_state.get("tokenizer_path") or "").strip()
    if not tokenizer_path and int(cfg.get("vocab_size", 6400)) == 24576:
        tokenizer_path = "./model_v3"
    if tokenizer_path and tokenizer_path not in ("./model", "model"):
        cmd.extend(["--tokenizer_path", tokenizer_path])
    from_weight = _resolve_cli_from_weight(train_type, cfg, continue_completed_sft)
    if train_type == "distillation":
        if from_weight:
            cmd.extend(["--from_student_weight", from_weight])
            cmd.extend(["--from_teacher_weight", from_weight])
    else:
        cmd.extend(["--from_weight", from_weight or "none"])
    for key, value in moe_router_migration_args(
        st.session_state, cfg, train_type, from_resume=from_resume,
    ).items():
        cmd.extend([f"--{key}", str(value)])
    cmd.extend(["--batch_size", str(st.session_state.get("batch_size", 32))])
    epochs = int(st.session_state.get(
        f"epochs_{train_type}", _default_epochs(train_type)
    ))
    cmd.extend(["--epochs", str(epochs)])
    packing_enabled = bool(
        train_type in ("pretrain", "cpt", "full_sft", "lora", "distillation")
        and st.session_state.get("sequence_packing", False)
    )
    packing_mode = st.session_state.get("sequence_packing_mode", "fixed")
    # Hidden in bucket mode, but retained for exact migration from
    # a non-packed checkpoint during the current epoch.
    cmd.extend(["--max_seq_len", str(st.session_state.get("max_seq_len", 768))])
    cmd.extend(["--sequence_packing", "1" if packing_enabled else "0"])
    cmd.extend(["--sequence_packing_mode", packing_mode])
    cmd.extend(["--seq_bucket", str(st.session_state.get("seq_bucket", 2))])
    cmd.extend(["--bucket_gpu_memory_gb", str(
        st.session_state.get("bucket_gpu_memory_gb", 16.0)
    )])
    if st.session_state.get('bucket_token_budget', 0):
        cmd.extend(['--bucket_token_budget', str(st.session_state['bucket_token_budget'])])
    cmd.extend(["--bucket_max_seq_len", str(
        st.session_state.get("bucket_max_seq_len", 16384)
    )])
    cmd.extend(["--bucket_large_threshold", str(
        st.session_state.get("bucket_large_threshold", 8192)
    )])
    cmd.extend(["--packing_batch_size", str(st.session_state.get("packing_batch_size", 1000))])
    cmd.extend(["--data_cache_max_gb", str(
        st.session_state.get("data_cache_max_gb", 5.0)
    )])
    cmd.extend(["--dataset_streaming", str(
        st.session_state.get("dataset_streaming", "auto")
    )])
    cmd.extend(["--streaming_chunk_mb", str(
        st.session_state.get("streaming_chunk_mb", 1024)
    )])
    cmd.extend(["--streaming_prefetch_chunks", str(int(bool(
        st.session_state.get("streaming_prefetch_chunks", 1)
    )))])
    cmd.extend(["--cache_build_mode", str(
        st.session_state.get("cache_build_mode", "inline")
    )])
    if (train_type == 'pretrain' and st.session_state.get('dataset_streaming') == 'on'
            and st.session_state.get('cache_build_mode', 'inline') == 'inline'):
        cmd.extend(['--num_workers', '0'])
    packing_workers = _packing_preprocess_workers(
        st.session_state.get("packing_num_proc"),
    )
    cmd.extend(["--packing_num_proc", str(packing_workers)])
    cmd.extend(["--bucket_loader_workers", str(
        st.session_state.get("bucket_loader_workers", 0)
    )])
    cmd.extend(["--accumulation_steps", str(st.session_state.get("accumulation_steps", 1))])
    cmd.extend(["--optimizer", st.session_state.get("optimizer", "adamw")])
    for key, value in muon_panel_arguments(st.session_state).items():
        cmd.extend(['--' + key, str(value)])
    cmd.extend(["--learning_rate", str(st.session_state.get(
        f"learning_rate_{train_type}", _default_learning_rate(train_type)
    ))])
    cmd.extend(["--warmup_ratio", str(st.session_state.get(
        f"warmup_ratio_{train_type}", 0.03 if train_type == "cpt" else 0.0
    ))])
    cmd.extend(["--min_lr_ratio", "0.1"])
    cmd.extend(["--dtype", st.session_state.get("activation_dtype", "bfloat16")])
    cmd.extend(["--param_dtype", st.session_state.get("param_dtype", "fp32")])
    cmd.extend(["--kv_cache_dtype", st.session_state.get("kv_cache_dtype", "fp32")])
    cmd.extend(["--fp8_training", st.session_state.get("fp8_training", "off")])
    cmd.extend(["--fp8_filter", st.session_state.get("fp8_filter", "auto")])
    cmd.extend(["--profile", st.session_state.get("profile", "off")])
    cmd.extend(["--profile_warmup", str(st.session_state.get("profile_warmup", 10))])
    cmd.extend(["--profile_interval", str(st.session_state.get("profile_interval", 100))])
    cmd.extend(["--profile_active_steps", str(st.session_state.get("profile_active_steps", 5))])
    if st.session_state.get("use_compile", True):
        cmd.extend(["--use_compile", "1"])
        cmd.extend(["--compile_mode", st.session_state.get("compile_mode", "reduce-overhead")])
    grad_ckpt = st.session_state.get("use_grad_checkpoint", 0)
    if grad_ckpt:
        cmd.extend(["--use_grad_checkpoint", str(grad_ckpt)])
    if train_type == "lora":
        cmd.extend(["--lora_name", save_prefix])
    else:
        cmd.extend(["--save_weight", save_prefix])
    if cfg.get("model_architecture") == "recurrsive_instinct":
        cmd.extend(["--use_recurrsive", "1"])
    if cfg.get("early_exit_layers") and st.session_state.get("early_exit_enabled", False):
        cmd.extend(["--early_exit", "1"])
    if from_resume:
        cmd.extend(["--from_resume", "1"])
    selected_data_path = st.session_state.get(f"data_path_{train_type}")
    if selected_data_path:
        cmd.extend(["--data_path", selected_data_path])
    if apply_autotune and train_type == 'pretrain' and st.session_state.get('autotune_use_profile'):
        try:
            from scripts.autotune_panel import profile_command
        except ModuleNotFoundError:
            from autotune_panel import profile_command
        profile_path = st.session_state.get('autotune_profile_path', '').strip()
        if not profile_path:
            raise ValueError('请选择已验收的生产 profile 路径')
        cmd = profile_command(cmd, profile_path, train_type, cfg)
    return {
        "cmd": cmd,
        "epochs": epochs,
        "packing_enabled": packing_enabled,
        "packing_mode": packing_mode,
        "packing_workers": packing_workers,
        "from_weight": from_weight,
    }


def _checkpoints_dir():
    """与训练进程共享的 checkpoints/ 目录（训练默认 ./checkpoints，相对仓库根）。"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    return os.path.join(repo_root, "checkpoints")


def _resume_checkpoint_exists(weight, hidden_size, use_moe):
    """续训检查点是否存在：checkpoints/{weight}_{dim}{_moe}_resume.pth。"""
    return os.path.exists(os.path.join(
        _checkpoints_dir(),
        f"{weight}_{hidden_size}{'_moe' if use_moe else ''}_resume.pth",
    ))


def _training_progress_from_log(log):
    """Use tokens for streaming progress; estimated batch counts are not totals."""
    # A resume appends to the same log. Ignore the previous launch's completion.
    log = log.rsplit('# epochs:', 1)[-1]
    matches = list(re.finditer(
        r'Epoch:\[(\d+)/(\d+)\]\((\d+)/(~?)(\d+)\)([^\n]*)', log,
    ))
    if not matches:
        return None
    ep, epochs, step, estimated, steps, tail = matches[-1].groups()
    ep, epochs, step, steps = map(int, (ep, epochs, step, steps))
    tokens = re.search(r'tokens:\s*(\d+)/(\d+)', tail)
    saved = bool(re.search(r'checkpoint_saved:\s*1\b', tail))
    if tokens:
        done, total = map(int, tokens.groups())
        fraction = done / max(total, 1)
        detail = f'Step {step:,} — Tokens {done:,}/{total:,}'
    elif estimated:
        return None
    else:
        fraction = step / max(steps, 1)
        detail = f'Step {step:,}/{steps:,}'
    complete = ep >= epochs and not estimated and step >= steps
    if saved:
        fraction = 1.0
        detail = f'Completed — {step:,} steps; checkpoint saved'
    pct = min(max(((ep - 1) + min(fraction, 1.0)) / max(epochs, 1), 0.0), 1.0)
    return {'fraction': pct, 'caption': f'Epoch {ep}/{epochs} — {detail} ({pct * 100:.1f}%)',
            'complete': complete, 'checkpoint_saved': saved}


def _training_log_is_complete(log_path):
    """Whether the last logged epoch/step reached the declared end of training."""
    if not log_path or not os.path.exists(log_path):
        return False
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as log_file:
            progress = _training_progress_from_log(log_file.read())
    except OSError:
        return False
    if not progress:
        return False
    return progress['complete']


def _training_activity_from_log(log):
    """Describe preprocessing/warmup before the first train-step record."""
    if not log:
        return "Initializing model and dataset..."
    events = []
    patterns = (
        (r"Tokenizing pretrain for sequence buckets:\s+(\d+)%", "tokenizing {0}%"),
        (r"Packing pretrain bucket at (\d+) tokens:\s+(\d+)%", "packing {0}-token bucket {1}%"),
        (r"\[Packing DP\].*starting", "optimizing sequence buckets"),
        (r"\[Streaming Build\] stage=materialize source_bytes=(\d+)MiB", "materializing {0}MiB source window"),
        (r"\[Streaming Build\] stage=json-tokenize-pack starting", "loading JSON / tokenizing / packing"),
    )
    for pattern, template in patterns:
        matches = list(re.finditer(pattern, log))
        if matches:
            match = matches[-1]
            events.append((match.start(), template.format(*match.groups())))
    if not events:
        return "Initializing model or planning streaming chunks..."
    position, activity = max(events, key=lambda item: item[0])
    prefetches = list(re.finditer(
        r"\[Streaming Prefetch\].*packing chunk=(\d+)/(\d+)", log,
    ))
    if prefetches and prefetches[-1].start() < position:
        chunk, total = prefetches[-1].groups()
        return f"Training warmup + background prefetch chunk {chunk}/{total}: {activity}"
    chunks = list(re.finditer(
        r"\[Streaming Chunk\].*chunk=(\d+)/(\d+)", log,
    ))
    if chunks:
        chunk, total = chunks[-1].groups()
        return f"Preparing streaming chunk {chunk}/{total}: {activity}"
    return activity.capitalize() + "..."


def _completed_checkpoint_exists(log_path):
    """Check that this log's final atomic resume checkpoint was written.

    A fresh-run log is named ``train_{save_prefix}.log`` and the corresponding
    resume file starts with ``{save_prefix}_``.  The checkpoint must be at least
    as new as the final log write, which prevents an older periodic checkpoint
    from making a crashed run look successful.
    """
    if not log_path or not os.path.exists(log_path):
        return False
    log_name = os.path.basename(log_path)
    if not log_name.startswith("train_") or not log_name.endswith(".log"):
        return False

    save_prefix = log_name[len("train_"):-len(".log")]
    prefixes = [save_prefix]
    # Fresh logs add _2, _3, ... only on a rare filename collision; the trainer
    # still receives the original save prefix.
    collision_suffix = re.match(r"^(.*)_([2-9]\d*)$", save_prefix)
    if collision_suffix:
        prefixes.append(collision_suffix.group(1))

    try:
        log_mtime = os.path.getmtime(log_path)
        checkpoint_names = os.listdir(_checkpoints_dir())
        with open(log_path, 'r', encoding='utf-8', errors='replace') as log_file:
            progress = _training_progress_from_log(log_file.read())
        saved_marker = bool(progress and progress['complete'] and progress['checkpoint_saved'])
    except OSError:
        return False

    for prefix in prefixes:
        for name in checkpoint_names:
            if not (name.startswith(prefix + "_") and name.endswith("_resume.pth")):
                continue
            checkpoint_path = os.path.join(_checkpoints_dir(), name)
            try:
                if os.path.isfile(checkpoint_path) and (saved_marker or os.path.getmtime(checkpoint_path) >= log_mtime):
                    return True
            except OSError:
                continue
    return False


def _pause_checkpoint_saved(log_path, paused_state=None):
    """A pause request alone does not prove that the trainer saved and exited."""
    if not log_path:
        return False
    log_name = os.path.basename(log_path)
    if not (log_name.startswith('train_') and log_name.endswith('.log')):
        return False
    prefix = log_name[len('train_'):-len('.log')]
    weight = paused_state.get('weight') if isinstance(paused_state, dict) else None
    if weight and prefix != weight and not re.fullmatch(re.escape(weight) + r'_[2-9]\d*', prefix):
        # An unrelated historical request cannot establish this run's status.
        weight = None
    prefixes = [weight or prefix]
    collision = re.fullmatch(r'(.*)_([2-9]\d*)', prefix)
    if not weight and collision:
        prefixes.append(collision.group(1))
    try:
        with open(log_path, 'r', encoding='utf-8', errors='replace') as log_file:
            # Resumes append to the log; ignore confirmations from prior launches.
            latest_launch = log_file.read().rsplit('# epochs:', 1)[-1]
        if not re.search(r'^\[PAUSED\] Training paused .*checkpoint saved\.$',
                         latest_launch, re.MULTILINE):
            return False
        return any(
            any(re.fullmatch(re.escape(candidate) + r'_\d+(?:_moe)?_resume\.pth', name)
                for candidate in prefixes)
            and os.path.isfile(os.path.join(_checkpoints_dir(), name))
            and os.path.getsize(os.path.join(_checkpoints_dir(), name)) > 0
            for name in os.listdir(_checkpoints_dir())
        )
    except OSError:
        return False


def _paused_resume_prefix(train_type, cfg):
    """Identify the paused run itself, never an unrelated newest checkpoint."""
    if st.session_state.get('train_status') != 'paused':
        return None
    log_path = st.session_state.get('train_log_path')
    paused = _read_paused_state()
    if not _pause_checkpoint_saved(log_path, paused):
        return None
    prefix = os.path.basename(log_path)[len('train_'):-len('.log')]
    candidates = [prefix]
    if paused and paused.get('train_type') == train_type:
        weight = paused.get('weight')
        if weight and re.fullmatch(re.escape(weight) + r'(?:_[2-9]\d*)?', prefix):
            candidates.insert(0, weight)
    # CLI pauses have no .paused.json. The launch header also disambiguates
    # collision-suffixed log names without scanning unrelated checkpoints.
    try:
        with open(log_path, 'r', encoding='utf-8', errors='replace') as handle:
            commands = re.findall(r'^# command: (.+)$', handle.read(), re.MULTILINE)
        if commands:
            match = re.search(
                r'(?:^|\s)--(?:save_weight|lora_name)(?:=|\s+)(?:"([^"]+)"|\'([^\']+)\'|(\S+))',
                commands[-1],
            )
            if match:
                weight = next(value for value in match.groups() if value is not None)
                if re.fullmatch(re.escape(weight) + r'(?:_[2-9]\d*)?', prefix):
                    candidates.insert(0, weight)
    except OSError:
        return None
    for weight in candidates:
        if (re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', weight)
                and weight.startswith(_default_weight_prefix(train_type) + '_')
                and _matches_arch_tag(weight, _arch_tag())
                and _resume_checkpoint_exists(weight, cfg['hidden_size'], cfg['use_moe'])):
            return weight
    return None


def _request_resume(train_type, weight):
    """A button callback selects resume before Streamlit rebuilds its widgets."""
    if (st.session_state.get('train_type', 'pretrain') != train_type
            or _paused_resume_prefix(train_type, build_config_dict()) != weight):
        st.session_state['_resume_action_error'] = '暂停断点已变化，请刷新并重新选择。'
        return
    pid, _ = _find_running_train_process()
    if pid is not None:
        st.session_state['_resume_action_error'] = '已有训练进程运行，未重复启动。'
        return
    st.session_state.pop('_resume_action_error', None)
    st.session_state.from_resume = True
    if train_type == 'full_sft':
        st.session_state.sft_start_mode = 'resume'
    st.session_state[f'save_prefix_{train_type}'] = weight
    st.session_state['_paused_resume_target'] = {
        'train_type': train_type, 'weight': weight,
        'log_path': st.session_state.get('train_log_path'),
    }
    st.session_state.train_triggered = True


def _detached_training_status(log_path, process_found, paused_state, now=None):
    """Resolve a recovered run for which this WebUI has no ``Popen`` object."""
    if process_found:
        return "running"
    if _training_log_is_stopped(log_path):
        return "stopped"
    if _pause_checkpoint_saved(log_path, paused_state):
        return "paused"
    if _training_log_is_complete(log_path) and _completed_checkpoint_exists(log_path):
        return "success"
    try:
        age = (time.time() if now is None else now) - os.path.getmtime(log_path)
    except (OSError, TypeError):
        return "failed"
    # A process scan can transiently fail.  Keep polling while the log is fresh;
    # once it becomes stale, an incomplete run is treated as failed.
    return "running" if age < 60 else "failed"


def _training_log_is_stopped(log_path):
    """A user stop belongs only to the latest launch in an appended resume log."""
    try:
        with open(log_path, 'rb') as log:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 65536))
            tail = log.read().decode('utf-8', errors='replace')
        return '[STOPPED] Training terminated by user.' in tail.rsplit('# epochs:', 1)[-1]
    except (OSError, TypeError):
        return False


def _request_stop():
    try:
        from scripts.training_control import stop_training_process
    except ModuleNotFoundError:
        from training_control import stop_training_process
    proc = st.session_state.get('train_proc')
    pid = proc.pid if proc is not None and proc.poll() is None else st.session_state.get('_train_pid')
    if pid is None:
        raise RuntimeError('未找到当前训练进程，请刷新页面后重试。')
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    if not stop_training_process(pid, repo_root):
        return
    st.session_state.train_status = 'stopped'
    st.session_state.train_proc = None
    st.session_state.train_triggered = False
    st.session_state.pop('_train_pid', None)
    _clear_pause_markers()
    log_path = st.session_state.get('train_log_path')
    if log_path:
        with open(log_path, 'a', encoding='utf-8') as log:
            log.write('\n[STOPPED] Training terminated by user. No additional checkpoint saved.\n')


def _render_training_controls(suffix=''):
    pause_column, stop_column = st.columns(2)
    with pause_column:
        if st.button('暂停并保存', width='stretch', key='btn_pause_train' + suffix,
                     icon=':material/pause:',
                     help='在下一个 step 边界保存模型和完整续训状态后退出。'):
            _request_pause(st.session_state.get('train_type', 'pretrain'))
            st.rerun()
    with stop_column:
        if st.button('终止训练（不保存）', width='stretch', key='btn_stop_train' + suffix,
                     icon=':material/stop_circle:',
                     help='立即结束训练及其子进程，不保存当前进度；保留已有检查点。'):
            try:
                _request_stop()
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.rerun()


def _pause_flag_path():
    """暂停请求标记：训练进程在每个 step 边界检查该文件，存在则保存检查点并以 42 退出。"""
    return os.path.join(_checkpoints_dir(), ".pause_request")


def _paused_state_path():
    """WebUI 恢复用暂停状态记录；页面重载时据此把状态置为 \"paused\"。"""
    return os.path.join(_checkpoints_dir(), ".paused.json")


def _request_pause(train_type):
    """请求暂停当前训练：写暂停标记 + 状态记录。checkpoints/ 可能在首次周期保存前不存在，需先创建。"""
    os.makedirs(_checkpoints_dir(), exist_ok=True)
    with open(_pause_flag_path(), "w", encoding="utf-8"):
        pass  # 训练进程仅检查文件存在性
    state = {
        "train_type": train_type,
        "paused_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epoch": None,  # 点击时 epoch 未知，真实进度以训练进程保存的检查点为准
        "weight": st.session_state.get(f"save_prefix_{train_type}") or None,
        "log_path": st.session_state.get("train_log_path"),
    }
    with open(_paused_state_path(), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _clear_pause_markers():
    """清除暂停标记与状态记录（启动 / 续训前调用，防止残留标记误触发暂停）。"""
    for path in (_pause_flag_path(), _paused_state_path()):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def _read_paused_state():
    """Read an identified pause request; legacy records without a run are ignored."""
    path = _paused_state_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        if not isinstance(state, dict) or not isinstance(state.get('weight'), str):
            return None
        weight = state['weight']
        if not weight or weight in ('.', '..') or '/' in weight or '\\' in weight:
            return None
        return state
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
# Auto-shutdown after training (训练结束后自动关机)
# ═══════════════════════════════════════════════════════════════
def _shutdown_delay_seconds():
    return max(10, int(st.session_state.get("shutdown_delay_seconds", 60)))


def _arm_shutdown_monitor(pid) -> bool:
    """拉起独立的关机看门狗（monitor_training_shutdown.ps1 -Detach）。

    看门狗按 PID 等待训练/流水线进程退出，与浏览器会话无关：关闭页面后
    训练结束仍能关机。仅在 Windows 上可用。
    """
    if sys.platform != "win32":
        return False
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "monitor_training_shutdown.ps1"
    )
    if not os.path.exists(script):
        return False
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", script,
        "-ProcessId", str(int(pid)),
        "-ShutdownDelaySeconds", str(_shutdown_delay_seconds()),
        "-Detach",
    ]
    try:
        subprocess.Popen(
            cmd,
            cwd=os.path.dirname(script),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return True
    except OSError:
        return False


def _maybe_arm_shutdown_monitor(pid):
    """勾选了自动关机时，为刚启动的训练/流水线进程布防看门狗。"""
    if not st.session_state.get("shutdown_after_train", False):
        return
    if _arm_shutdown_monitor(pid):
        st.caption(":material/shield: 自动关机看门狗已布防（独立进程，关闭浏览器仍生效）。")
    else:
        st.warning(
            "未能启动自动关机看门狗（需要 Windows PowerShell）。"
            "训练结束后仅在页面保持打开时才会关机。"
        )


def _trigger_auto_shutdown():
    """训练/流水线在本会话内正常退出时调度关机（同会话只执行一次）。

    看门狗通常已先调度过一次：重复的 shutdown /s 会以错误码 1190 失败，
    属预期情况（系统已有关机计划）。这里仍记录 deadline 用于页面倒计时。
    """
    if st.session_state.get("_shutdown_triggered", False):
        return
    if not st.session_state.get("shutdown_after_train", False):
        return
    st.session_state._shutdown_triggered = True
    delay = _shutdown_delay_seconds()
    if sys.platform == "win32":
        cmd = ["shutdown", "/s", "/t", str(delay),
               "/c", "Instinct training completed; auto shutdown."]
    else:
        cmd = ["shutdown", "-h", f"+{max(1, delay // 60)}"]
    scheduled = False
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        scheduled = result.returncode in (0, 1190)
    except (OSError, subprocess.SubprocessError):
        scheduled = False
    if scheduled:
        st.session_state.shutdown_deadline = time.time() + delay
    else:
        st.session_state.pop("shutdown_deadline", None)
        st.warning("自动关机调度失败（shutdown 命令返回错误）；机器将保持开机。")


def _cancel_auto_shutdown():
    """取消已调度的系统关机（shutdown /a），并清除页面倒计时状态。"""
    st.session_state.pop("shutdown_deadline", None)
    try:
        cmd = ["shutdown", "/a"] if sys.platform == "win32" else ["shutdown", "-c"]
        subprocess.run(cmd, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        pass


_BASE_WEIGHT_TYPE = {
    "pretrain": "pretrain",
    "cpt": "pretrain",
    "full_sft": "pretrain",
    "lora": "full_sft",
    "dpo": "full_sft",
    "ppo": "full_sft",
    "grpo": "full_sft",
    "agent": "full_sft",
    "distillation": "full_sft",
}


def _base_weight_type(train_type, continue_completed_sft=False):
    if train_type == "full_sft" and continue_completed_sft:
        return "full_sft"
    return _BASE_WEIGHT_TYPE.get(train_type, train_type)


def _is_completed_sft_weight(path):
    name = os.path.basename(os.fspath(path)).lower()
    return name.startswith("full_sft_") and name.endswith(".pth") and "_resume.pth" not in name


def _is_cpt_base_weight(path):
    """CPT may continue a pretraining or an earlier completed CPT weight."""
    name = os.path.basename(os.fspath(path)).lower()
    return (
        name.startswith(("pretrain_", "cpt_"))
        and name.endswith(".pth")
        and "_resume.pth" not in name
    )


def _available_weight_files():
    """Scan out/ + checkpoints/ for loadable base-weight .pth files (excludes _resume.pth)."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    files = []
    for sub in ("out", "checkpoints"):
        d = os.path.join(repo_root, sub)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".pth") and "_resume.pth" not in f:
                    files.append(os.path.join(sub, f))
    return files


def _latest_weight_file(base_type, hidden_size, use_moe, arch_tag=""):
    """Newest loadable .pth of a base weight type (out/ preferred, then checkpoints/)."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    dim_suffix = f"_{hidden_size}{'_moe' if use_moe else ''}"
    candidates = []
    for sub in ("out", "checkpoints"):
        d = os.path.join(repo_root, sub)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.endswith(".pth") or "_resume.pth" in f:
                continue
            stem = f[: -len(".pth")]
            if stem.endswith(dim_suffix) and stem[: -len(dim_suffix)].startswith(f"{base_type}_"):
                type_part = stem[: -len(dim_suffix)]
                if not _matches_arch_tag(type_part, arch_tag):
                    continue
                candidates.append((os.path.getmtime(os.path.join(d, f)), os.path.join(sub, f)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _latest_base_weight_file(train_type, hidden_size, use_moe, arch_tag="",
                             continue_completed_sft=False):
    """Resolve the newest valid automatic base for a UI training mode."""
    if train_type == "cpt" or (
        train_type == "full_sft" and not continue_completed_sft
    ):
        base_types = ("cpt", "pretrain")
    else:
        base_types = (_base_weight_type(train_type, continue_completed_sft),)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    candidates = []
    for base_type in base_types:
        path = _latest_weight_file(base_type, hidden_size, use_moe, arch_tag)
        if path:
            candidates.append((os.path.getmtime(os.path.join(repo_root, path)), path))
    return max(candidates, default=(None, None))[1]


def _try_recover_training_state():
    trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trainer")
    log_path = _latest_train_log(trainer_dir)

    # A browser tab/session may retain a terminal status from an earlier failed
    # launch while another tab has successfully started the trainer.  The live
    # OS process is authoritative and must override that stale session value.
    pid, script = _find_running_train_process()
    if pid is not None:
        st.session_state.train_status = "running"
        st.session_state._train_pid = pid
        if log_path is not None:
            st.session_state.train_log_path = log_path
        if script:
            st.session_state.train_type = script.removeprefix("train_")
        return

    paused_state = _read_paused_state()
    if "train_status" in st.session_state:
        if st.session_state.train_status != "paused":
            return
        proc = st.session_state.get('train_proc')
        if proc is not None and proc.poll() == PAUSE_EXIT_CODE:
            return
        if _pause_checkpoint_saved(st.session_state.get('train_log_path'), paused_state):
            return
        # Revalidate paused sessions retained across a source-code reload too.
        st.session_state.pop('train_status', None)
        st.session_state.pop('train_log_path', None)

    # Only restore an explicitly tracked run. The newest file in logs/ may
    # belong to an old model, a different stage, or a copied remote workspace.
    log_path = st.session_state.get('train_log_path')
    if not log_path and paused_state is not None:
        train_type = st.session_state.get('train_type', 'pretrain')
        cfg = build_config_dict()
        weight = paused_state['weight']
        if (paused_state.get('train_type') == train_type
                and _matches_arch_tag(weight, _arch_tag())
                and _resume_checkpoint_exists(weight, cfg['hidden_size'], cfg['use_moe'])):
            candidate = paused_state.get('log_path') or os.path.join(
                trainer_dir, 'logs', f'train_{weight}.log',
            )
            if _pause_checkpoint_saved(candidate, paused_state):
                log_path = candidate
    if not log_path:
        return

    st.session_state.train_status = _detached_training_status(
        log_path, False, paused_state
    )
    st.session_state.train_log_path = log_path
    if (st.session_state.train_status == "paused" and paused_state is not None
            and re.fullmatch(r'train_' + re.escape(paused_state['weight'])
                             + r'(?:_[2-9]\d*)?\.log', os.path.basename(log_path))):
        train_type = paused_state.get("train_type") or st.session_state.get("train_type", "pretrain")
        st.session_state.train_type = train_type
        if paused_state.get("weight"):
            st.session_state[f"save_prefix_{train_type}"] = paused_state.get("weight")

_try_recover_training_state()

# ═══════════════════════════════════════════════════════════════
# ═══ SIDEBAR ═══
# ═══════════════════════════════════════════════════════════════

def _load_layout_module():
    """Load the layout helper straight from disk.

    The Config WebUI is launched from scripts/ (streamlit run config_webui.py),
    so "from scripts import ..." depends on the launch cwd/sys.path and can hit
    a half-initialised namespace package after a hot reload. Loading the module
    by its own path is cwd independent and always reads the latest file, so
    edits to config_layout.py apply after a plain rerun without a restart.
    """
    import importlib.util
    from pathlib import Path

    layout_path = Path(__file__).resolve().with_name("config_layout.py")
    spec = importlib.util.spec_from_file_location(
        "_instinct_config_layout", layout_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load layout helper from {layout_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_layout_module = _load_layout_module()
workspace = _layout_module.workspace
render_summary = _layout_module.render_summary

_ui = workspace(st)
if "model_panel" not in _ui:
    # Cached pre-two-column layout module (or a partial source update): keep the
    # structure controls in one column instead of failing mid-render.
    _ui["model_panel"] = _ui.get("model_left") or st.container()

with st.sidebar:
    st.markdown(
        '<div style="font-size:22px; font-weight:700; letter-spacing:-0.5px; '
        'background: linear-gradient(135deg, #60a5fa, #a78bfa); '
        '-webkit-background-clip: text; -webkit-text-fill-color: transparent; '
        'margin-bottom: 4px;">instinct</div>',
        unsafe_allow_html=True,
    )
    st.caption("配置模板 · 自动保存")
    st.markdown(
        '<hr style="margin: 8px 0 16px 0; border-color: #1e293b;">',
        unsafe_allow_html=True,
    )

    with st.expander("配置模板", expanded=True):
        try:
            initialize_default_templates()
            _templates = load_templates()
            _templates_error = False
        except (OSError, ValueError) as exc:
            _templates = {}
            _templates_error = True
            st.error(f"无法读取模板：{exc}")
        _template_options = [""] + list(_templates)
        if st.session_state.get("_template_select") not in _template_options:
            _active_template = st.session_state.get("config_template", "")
            st.session_state._template_select = (
                _active_template if _active_template in _templates else ""
            )
        _selected_template = _selectbox(
            "已保存模板", _template_options, key="_template_select",
            format_func=lambda name: name or "选择配置模板…",
        )
        if not _templates and not _templates_error:
            st.caption("暂无模板。调整配置后，输入名称并添加。")
        st.caption("保存模型、训练、数据加载、精度、调优及流水线配置。")
        _template_name = _text_input("新模板名称", key="_template_name")
        if st.button("添加当前配置到模板", key="btn_template_add", width="stretch",
                     disabled=_templates_error):
            st.session_state._template_save = (_template_name, False)
        _template_cols = st.columns(2)
        _template_pipeline = st.session_state.get('_pipeline_proc')
        _template_busy = (
            st.session_state.get('train_status') == 'running'
            or autotune_active(st.session_state)
            or (_template_pipeline is not None and _template_pipeline.poll() is None)
        )
        with _template_cols[0]:
            if st.button("载入模板", key="btn_template_load", width="stretch",
                         disabled=not _selected_template or _template_busy):
                st.session_state._pending_template_load = (
                    _selected_template, _templates[_selected_template],
                )
                st.rerun()
        with _template_cols[1]:
            if st.button("更新所选模板", key="btn_template_update", width="stretch",
                         disabled=not _selected_template):
                st.session_state._template_save = (_selected_template, True)
        if st.button("删除所选模板", key="btn_template_delete", width="stretch",
                     disabled=not _selected_template):
            try:
                delete_template(_selected_template)
                st.session_state.config_template = ""
                st.session_state.pop("_template_select", None)
                st.session_state._template_notice = "模板已删除"
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(f"无法删除模板：{exc}")
        if st.session_state.get("_template_notice"):
            st.success(st.session_state.pop("_template_notice"))

    st.divider()
    st.markdown("**使用顺序**")
    st.caption("1. 训练配置：选阶段、数据和精度。\n\n2. 自动调优：检查条件，实测并应用结果。\n\n3. 回到训练配置，检查命令并启动。")
    st.caption("模型结构、流水线、监控与导出分别位于顶部页签。")
    _sidebar_status = st.empty()

    # ── Model Architecture ──
    with _ui["model_panel"].expander("模型类型", expanded=True):
        arch_options = ["Standard Transformer", "MoE Transformer", "GatedDeltaNet (Linear)", "RecurrsiveInstinct"]
        current_arch = st.session_state.get("model_architecture", "standard")
        if current_arch == "standard":
            arch_index = 1 if st.session_state.get("use_moe", False) else 0
        else:
            arch_index = {"linear": 2, "recurrsive_instinct": 3}.get(current_arch, 0)
        if st.session_state.pop("_sync_arch_radio", False):
            st.session_state._arch_radio = arch_options[arch_index]
        chosen_arch = _radio(
            "Architecture type",
            arch_options,
            index=arch_index,
            key="_arch_radio",
            label_visibility="collapsed",
            horizontal=False,
        )
        arch_map = {
            "Standard Transformer": "standard",
            "MoE Transformer": "standard",
            "GatedDeltaNet (Linear)": "linear",
            "RecurrsiveInstinct": "recurrsive_instinct",
        }
        mapped = arch_map[chosen_arch]
        desired_moe = (
            True if chosen_arch == "MoE Transformer"
            else st.session_state.get("use_moe", False) if mapped == "recurrsive_instinct"
            else False
        )
        if (
            mapped != st.session_state.get("model_architecture", "standard")
            or desired_moe != st.session_state.get("use_moe", False)
        ):
            st.session_state.model_architecture = mapped
            st.session_state.use_moe = desired_moe
            st.rerun()

    # ── Core Architecture ──
    with _ui["model_panel"].expander("核心结构", expanded=True):
        _slider(
            "hidden_size",
            128,
            2048,
            st.session_state.get("hidden_size", 768),
            step=32,
            key="hidden_size",
        )
        _number_input(
            "intermediate_size",
            128,
            32768,
            st.session_state.get(
                "intermediate_size",
                compute_intermediate_size(st.session_state.get("hidden_size", 768)),
            ),
            step=64,
            key="intermediate_size",
            help="SwiGLU FFN width; the paper-scaled RecurrsiveInstinct preset uses 4224.",
        )
        _slider(
            "num_hidden_layers",
            1,
            64,
            st.session_state.get("num_hidden_layers", 8),
            key="num_hidden_layers",
        )
        _number_input(
            "vocab_size",
            1000,
            100000,
            st.session_state.get("vocab_size", 6400),
            step=100,
            key="vocab_size",
        )
        _slider(
            "dropout",
            0.0,
            0.5,
            st.session_state.get("dropout", 0.0),
            step=0.05,
            key="dropout",
        )
        _selectbox(
            "hidden_act",
            ["silu", "gelu", "relu"],
            index=["silu", "gelu", "relu"].index(
                st.session_state.get("hidden_act", "silu")
            ),
            key="hidden_act",
        )
        _checkbox(
            "tie_word_embeddings",
            value=st.session_state.get("tie_word_embeddings", False),
            key="tie_word_embeddings",
        )

    # ── Residual Connections ──
    with _ui["model_panel"].expander("残差连接 · 实验性", expanded=False):
        _residual_labels = {
            "standard": "Standard residual",
            "mhc": "mHC (Manifold-Constrained Hyper-Connections)",
            "attnres": "AttnRes (Attention Residuals)",
        }
        _residual_options = list(_residual_labels)
        _current_residual = st.session_state.get("residual_type", "standard")
        _chosen_residual = _radio(
            "Residual topology",
            _residual_options,
            index=_residual_options.index(_current_residual),
            format_func=lambda value: _residual_labels[value],
            key="_residual_radio",
        )
        st.session_state.residual_type = _chosen_residual

        if _chosen_residual == "mhc":
            st.caption("Keeps parallel residual streams and projects their mixer onto a doubly-stochastic manifold.")
            _slider(
                "hc_mult (parallel streams)", 1, 8,
                st.session_state.get("hc_mult", 4), key="hc_mult",
            )
            _slider(
                "hc_sinkhorn_iters", 1, 50,
                st.session_state.get("hc_sinkhorn_iters", 20), key="hc_sinkhorn_iters",
                help="Alternating row/column normalizations used by the Sinkhorn-Knopp projection.",
            )
            _number_input(
                "hc_eps", min_value=1e-9, max_value=1e-3,
                value=float(st.session_state.get("hc_eps", 1e-6)),
                format="%.1e", key="hc_eps",
            )
        elif _chosen_residual == "attnres":
            st.caption("Uses learned pseudo-queries to select residual sources along model depth.")
            _radio(
                "AttnRes variant", ["block", "full"],
                index=["block", "full"].index(st.session_state.get("attnres_variant", "block")),
                format_func=lambda value: "Block AttnRes (recommended)" if value == "block" else "Full AttnRes",
                key="attnres_variant",
                horizontal=True,
            )
            if st.session_state.get("attnres_variant", "block") == "block":
                _default_attnres_block = max(
                    1, math.ceil(2 * st.session_state.get("num_hidden_layers", 8) / 8)
                )
                _max_attnres_block = max(2, 2 * st.session_state.get("num_hidden_layers", 8))
                st.session_state.attnres_block_size = min(
                    _max_attnres_block,
                    max(1, st.session_state.get("attnres_block_size", _default_attnres_block)),
                )
                _number_input(
                    "attnres_block_size (sublayers)", min_value=1,
                    max_value=_max_attnres_block,
                    value=st.session_state.get("attnres_block_size", _default_attnres_block),
                    step=1, key="attnres_block_size",
                    help="Counts attention and MLP sublayers; choose about total_sublayers / 8 for ~8 blocks.",
                )

    # ── Attention ──
    with _ui["model_panel"].expander("注意力", expanded=True):
        _q_heads = _slider(
            "num_attention_heads",
            1,
            32,
            st.session_state.get("num_attention_heads", 8),
            key="num_attention_heads",
        )
        _valid_kv_heads = [value for value in range(1, _q_heads + 1) if _q_heads % value == 0]
        _current_kv_heads = st.session_state.get("num_key_value_heads", 4)
        if _current_kv_heads not in _valid_kv_heads:
            _current_kv_heads = max(
                (value for value in _valid_kv_heads if value <= _current_kv_heads),
                default=1,
            )
            st.session_state.num_key_value_heads = _current_kv_heads
        _selectbox(
            "num_key_value_heads",
            options=_valid_kv_heads,
            index=_valid_kv_heads.index(_current_kv_heads),
            key="num_key_value_heads",
            help="KV heads must divide Q heads; use fewer KV heads for GQA.",
        )
        _h = st.session_state.get("hidden_size", 768)
        _q = st.session_state.get("num_attention_heads", 8)
        _hd = compute_head_dim(_h, _q)
        st.markdown(
            f'<div style="background:#1a2332;border:1px solid #2d3a4e;'
            f'border-radius:8px;padding:8px 12px;margin-top:4px;">'
            f'<span style="color:#94a3b8;font-size:12px;">head_dim (auto) </span>'
            f'<span style="font-family:Courier New;font-weight:700;font-size:18px;'
            f'color:#e2e8f0;">{_hd}</span>'
            f'<span style="color:#64748b;font-size:12px;margin-left:8px;">'
            f'= {_h} // {_q}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── Linear Attention Config ──
    if st.session_state.get("model_architecture") == "linear":
        with _ui["model_panel"].expander("线性注意力", expanded=True):
            _h = st.session_state.get("hidden_size", 768)
            _q = st.session_state.get("num_attention_heads", 8)
            _hd = compute_head_dim(_h, _q)
            _slider(
                "full_attention_interval",
                1, 16,
                st.session_state.get("full_attention_interval", 4),
                key="full_attention_interval",
                help="Every Nth layer uses standard full attention",
            )
            _slider(
                "linear_conv_kernel_dim",
                1, 8,
                st.session_state.get("linear_conv_kernel_dim", 4),
                key="linear_conv_kernel_dim",
                help="Conv1d kernel size for GatedDeltaNet",
            )
            override_lin_kd = _checkbox(
                "Override linear_key_head_dim",
                value=st.session_state.get("_override_lin_kd", False),
                key="_override_lin_kd",
            )
            if override_lin_kd:
                _number_input(
                    "linear_key_head_dim",
                    value=st.session_state.get("linear_key_head_dim", _hd),
                    step=8, key="linear_key_head_dim",
                )
            else:
                st.session_state["linear_key_head_dim"] = _hd
                st.markdown(
                    f'<div style="background:#1a2332;border:1px solid #2d3a4e;'
                    f'border-radius:8px;padding:8px 12px;margin-top:4px;">'
                    f'<span style="color:#94a3b8;font-size:12px;">linear_key_head_dim (auto) </span>'
                    f'<span style="font-family:Courier New;font-weight:700;'
                    f'font-size:18px;color:#e2e8f0;">{_hd}</span>'
                    f"</div>", unsafe_allow_html=True,
                )
            override_lin_vd = _checkbox(
                "Override linear_value_head_dim",
                value=st.session_state.get("_override_lin_vd", False),
                key="_override_lin_vd",
            )
            if override_lin_vd:
                _number_input(
                    "linear_value_head_dim",
                    value=st.session_state.get("linear_value_head_dim", _hd),
                    step=8, key="linear_value_head_dim",
                )
            else:
                st.session_state["linear_value_head_dim"] = _hd
                st.markdown(
                    f'<div style="background:#1a2332;border:1px solid #2d3a4e;'
                    f'border-radius:8px;padding:8px 12px;margin-top:4px;">'
                    f'<span style="color:#94a3b8;font-size:12px;">linear_value_head_dim (auto) </span>'
                    f'<span style="font-family:Courier New;font-weight:700;'
                    f'font-size:18px;color:#e2e8f0;">{_hd}</span>'
                    f"</div>", unsafe_allow_html=True,
                )
            _number_input(
                "linear_num_key_heads",
                value=st.session_state.get("linear_num_key_heads", _q),
                step=1, key="linear_num_key_heads",
            )
            _number_input(
                "linear_num_value_heads",
                value=st.session_state.get("linear_num_value_heads", _q),
                step=1, key="linear_num_value_heads",
            )

    # ── RecurrsiveInstinct latent recurrent-depth Config ──
    if st.session_state.get("model_architecture") == "recurrsive_instinct":
        with _ui["model_panel"].expander("RecurrsiveInstinct 循环深度", expanded=True):
            _n_layers = st.session_state.get("num_hidden_layers", 8)
            _number_input(
                "Prelude layers",
                min_value=0, max_value=16,
                value=st.session_state.get("prelude_layers", 2),
                key="prelude_layers",
                help="Non-recurrent layers that embed tokens into latent space.",
            )
            _number_input(
                "Recurrent core layers",
                min_value=1, max_value=32,
                value=st.session_state.get("recurrent_layers", 4),
                key="recurrent_layers",
                help="Number of shared Transformer layers applied in every recurrence.",
            )
            _number_input(
                "Coda layers",
                min_value=0, max_value=16,
                value=st.session_state.get("coda_layers", 2),
                key="coda_layers",
                help="Non-recurrent layers that decode the final latent state.",
            )
            st.caption(
                f"Materialized layers: "
                f"{st.session_state.get('prelude_layers', 2) + st.session_state.get('recurrent_layers', 4) + st.session_state.get('coda_layers', 2)} "
                f"/ configured RecurrsiveInstinct layer budget: {_n_layers}"
            )
            _number_input(
                "Mean recurrence (r-bar)",
                min_value=1, max_value=128,
                value=st.session_state.get("loop_iters", 8),
                key="loop_iters",
                help="Default test-time depth and center of the training depth distribution.",
            )
            _number_input(
                "Backprop recurrences (k)",
                min_value=1, max_value=128,
                value=st.session_state.get("mean_backprop_depth", 4),
                key="mean_backprop_depth",
                help="Only the final k recurrences retain activations and gradients.",
            )
            _selectbox(
                "Training depth sampling",
                ["lognormal_poisson", "fixed"],
                key="recurrence_sampling",
            )
            _number_input(
                "Log-normal sigma",
                min_value=0.0, max_value=2.0,
                value=float(st.session_state.get("recurrence_log_normal_sigma", 1.0)),
                step=0.05, format="%.2f", key="recurrence_log_normal_sigma",
            )
            _number_input(
                "Maximum sampled recurrence",
                min_value=1, max_value=512,
                value=st.session_state.get("max_recurrence", 32),
                key="max_recurrence",
                help="Safety cap for the heavy tail of the log-normal Poisson sampler.",
            )
            _number_input(
                "Latent initial-state std",
                min_value=0.0, max_value=2.0,
                value=float(st.session_state.get("state_init_std", math.sqrt(2 / 5))),
                step=0.01, format="%.4f", key="state_init_std",
                help="Truncated Gaussian s0 standard deviation; paper default sqrt(2/5).",
            )
            _number_input(
                "Embedding scale",
                min_value=0.01, max_value=128.0,
                value=float(st.session_state.get(
                    "embedding_scale", math.sqrt(st.session_state.get("hidden_size", 768))
                )),
                step=0.1, format="%.4f", key="embedding_scale",
                help="Paper default sqrt(hidden_size).",
            )
            _checkbox(
                "Concatenative input injection",
                value=st.session_state.get("use_input_injection", True),
                key="use_input_injection",
                help="Inject Prelude output every recurrence through Linear([state; input]).",
            )

    # ── Position Encoding ──
    with _ui["model_panel"].expander("位置编码与 RoPE", expanded=False):
        _number_input(
            "max_position_embeddings",
            value=st.session_state.get("max_position_embeddings", 32768),
            step=1024,
            key="max_position_embeddings",
            format="%d",
        )
        _number_input(
            "rope_theta",
            10000.0,
            10000000.0,
            value=st.session_state.get("rope_theta", 1e6),
            format="%.0e",
            key="rope_theta",
        )
        legacy_scaling = (
            "yarn" if st.session_state.get("inference_rope_scaling", False) else "none"
        )
        rope_scaling_type = _selectbox(
            "RoPE scaling",
            ["none", "yarn", "longrope"],
            index=["none", "yarn", "longrope"].index(
                st.session_state.get("rope_scaling_type", legacy_scaling)
            ),
            format_func=lambda value: {
                "none": "RoPE (native)",
                "yarn": "YaRN",
                "longrope": "LongRoPE (ICML 2024)",
            }[value],
            key="rope_scaling_type",
        )
        st.session_state.inference_rope_scaling = rope_scaling_type != "none"
        if rope_scaling_type == "yarn":
            c1, c2 = st.columns(2)
            with c1:
                _number_input(
                    "beta_fast",
                    value=st.session_state.get("beta_fast", 32),
                    key="beta_fast",
                )
                _number_input(
                    "beta_slow",
                    value=st.session_state.get("beta_slow", 1),
                    key="beta_slow",
                )
                _number_input(
                    "factor",
                    value=st.session_state.get("factor", 16),
                    key="factor",
                )
            with c2:
                _number_input(
                    "original_max_pos",
                    value=st.session_state.get(
                        "original_max_position_embeddings", 2048
                    ),
                    key="original_max_position_embeddings",
                )
                _number_input(
                    "attention_factor",
                    value=st.session_state.get("attention_factor", 1.0),
                    step=0.1,
                    key="attention_factor",
                    format="%.1f",
                )
        elif rope_scaling_type == "longrope":
            c1, c2 = st.columns(2)
            with c1:
                _number_input(
                    "original_max_pos",
                    min_value=2,
                    value=int(st.session_state.get(
                        "original_max_position_embeddings", 4096
                    )),
                    key="original_max_position_embeddings",
                )
                _number_input(
                    "target factor",
                    min_value=1.0,
                    value=float(st.session_state.get("factor", 8.0)),
                    step=1.0,
                    key="factor",
                )
                _number_input(
                    "short retained (n-hat)",
                    min_value=0,
                    value=int(st.session_state.get(
                        "longrope_short_retained_tokens", 0
                    )),
                    key="longrope_short_retained_tokens",
                )
            with c2:
                _number_input(
                    "short attn factor",
                    min_value=0.01,
                    value=float(st.session_state.get(
                        "longrope_short_attention_factor", 1.0
                    )),
                    step=0.01,
                    key="longrope_short_attention_factor",
                    format="%.4f",
                )
                _number_input(
                    "long attn factor (0=paper)",
                    min_value=0.0,
                    value=float(st.session_state.get(
                        "longrope_long_attention_factor", 0.0
                    )),
                    step=0.01,
                    key="longrope_long_attention_factor",
                    format="%.4f",
                )
                _number_input(
                    "long retained (n-hat)",
                    min_value=0,
                    value=int(st.session_state.get(
                        "longrope_long_retained_tokens", 0
                    )),
                    key="longrope_long_retained_tokens",
                )

            half_dim = compute_head_dim(
                st.session_state.get("hidden_size", 768),
                st.session_state.get("num_attention_heads", 8),
            ) // 2
            default_factor = float(st.session_state.get("factor", 8.0))
            _text_area(
                f"short_factor ({half_dim} values)",
                value=", ".join(["1.0"] * half_dim),
                key="longrope_short_factors",
                help="Short-context recovery factors found by LongRoPE search; 1.0 preserves native RoPE.",
            )
            _text_area(
                f"long_factor ({half_dim} values)",
                value=", ".join([f"{default_factor:g}"] * half_dim),
                key="longrope_long_factors",
                help="Per-dimension lambda_i search result. The uniform PI vector is only an initialization.",
            )
            st.caption(
                "LongRoPE factors are checkpoint-specific search results. The displayed uniform vector is "
                "the paper's PI seed, not an optimized LongRoPE result."
            )

    # ── MoE ──
    with _ui["model_panel"].expander("MoE 专家与路由", expanded=True):
        _checkbox(
            "use_moe",
            value=st.session_state.get("use_moe", False),
            key="use_moe",
        )
        if st.session_state.get("use_moe", False):
            _slider(
                "num_experts",
                2,
                16,
                st.session_state.get("num_experts", 4),
                key="num_experts",
            )
            _experts = int(st.session_state.get("num_experts", 4))
            st.session_state.num_experts_per_tok = max(
                1, min(_experts, int(st.session_state.get("num_experts_per_tok", 1)))
            )
            _slider(
                "num_experts_per_tok",
                1,
                _experts,
                st.session_state.get("num_experts_per_tok", 1),
                key="num_experts_per_tok",
                help="每个 token 激活的专家数，可选 1 到 num_experts。迁移开关开启后将采用这里的设置。",
            )
            _moe_int = st.session_state.get(
                "moe_intermediate_size", compute_intermediate_size(_h)
            )
            override_moe = _checkbox(
                "Override moe_intermediate_size",
                value=st.session_state.get("_override_moe_int", False),
                key="_override_moe_int",
            )
            if override_moe:
                _number_input(
                    "moe_intermediate_size",
                    value=_moe_int,
                    step=64,
                    key="moe_intermediate_size",
                )
            else:
                _auto_moe_int = compute_intermediate_size(
                    st.session_state.get("hidden_size", 768)
                )
                st.session_state["moe_intermediate_size"] = _auto_moe_int
                st.markdown(
                    f'<div style="background:#1a2332;border:1px solid #2d3a4e;'
                    f'border-radius:8px;padding:8px 12px;margin-top:4px;">'
                    f'<span style="color:#94a3b8;font-size:12px;">'
                    f"moe_intermediate_size (auto) </span>"
                    f'<span style="font-family:Courier New;font-weight:700;'
                    f'font-size:18px;color:#e2e8f0;">{_auto_moe_int}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            _checkbox(
                "norm_topk_prob",
                value=st.session_state.get("norm_topk_prob", True),
                key="norm_topk_prob",
            )
            if (st.session_state.get("num_experts_per_tok", 1) == 1
                    and st.session_state.get("norm_topk_prob", True)):
                st.warning(
                    "Top-1 归一化会让专家权重变成 1，阻断 router 的任务损失梯度。"
                    "从头训练请取消勾选；旧权重会保留原配置。迁移旧权重请勾选下方"
                    "『显式迁移 MoE 路由』。"
                )
            # 路由迁移是训练启动参数而非模型结构，放在路由参数旁便于对照；
            # 仅对从基座启动的训练阶段生效，断点续训沿用 checkpoint 路由。
            _router_train_type = st.session_state.get("train_type", "pretrain")
            if _router_train_type in ("pretrain", "cpt", "full_sft"):
                _router_resume = bool(st.session_state.get("from_resume", False))
                _router_continue_sft = (
                    _router_train_type == "full_sft"
                    and st.session_state.get("sft_start_mode", "base") == "continue"
                )
                _saved_routing = _base_weight_routing(_resolve_cli_from_weight(
                    _router_train_type, build_config_dict(), _router_continue_sft,
                ))
                _panel_top_k = int(st.session_state.get("num_experts_per_tok", 1))
                _panel_norm = bool(st.session_state.get("norm_topk_prob", True))
                _routing_matches_base = (
                    _saved_routing is not None
                    and _saved_routing["top_k"] == _panel_top_k
                    and _saved_routing["norm"] == _panel_norm
                )
                if _routing_matches_base:
                    # 目标路由与基座保存的路由一致：迁移是空操作，隐藏开关并清掉残留勾选。
                    st.session_state.pop("moe_router_migration", None)
                    st.caption(
                        f"基座路由已是 top-{_saved_routing['top_k']}"
                        f"（norm_topk_prob={'开' if _saved_routing['norm'] else '关'}），"
                        "与当前设置一致，无需迁移。"
                    )
                elif _router_resume:
                    _checkbox(
                        "显式迁移 MoE 路由（新训练阶段）",
                        value=False, key="moe_router_migration", disabled=True,
                        help="覆盖所选基座保存的路由设置，启动时传入明确参数；不修改原权重。",
                    )
                    st.caption("断点续训沿用 checkpoint 的路由，迁移设置不会传入。")
                else:
                    _checkbox(
                        "显式迁移 MoE 路由（新训练阶段）",
                        value=False, key="moe_router_migration", disabled=False,
                        help="覆盖所选基座保存的路由设置，启动时传入明确参数；不修改原权重。",
                    )
                    if st.session_state.get("moe_router_migration", False):
                        _router_args = moe_router_migration_args(
                            st.session_state, build_config_dict(), _router_train_type,
                        )
                        st.caption(
                            f"迁移目标：top-{_router_args['moe_router_top_k']}，"
                            "采用本面板的 num_experts_per_tok；top-1 自动关闭归一化，"
                            "top-k>1 沿用 norm_topk_prob 选择。"
                        )
                        st.code(" ".join(f"--{key} {value}" for key, value in _router_args.items()), language="text")
                        st.caption("当前路由设置将覆盖基座的 top-k；专家总数仍取自基座。输出幅度/路由会改变，请先做短适应验证。")
            _number_input(
                "router_aux_loss_coef",
                0.0,
                0.01,
                value=st.session_state.get("router_aux_loss_coef", 5e-4),
                format="%.1e",
                key="router_aux_loss_coef",
            )

    # ── Early Exit (training only) ──
    with _ui["model_panel"].expander("提前退出 · 训练", expanded=False):
        _checkbox(
            "Enable Early Exit Loss",
            value=st.session_state.get("early_exit_enabled", False),
            key="early_exit_enabled",
            help="Add shared-LM-head CE loss at intermediate layers during training",
        )
        if st.session_state.get("early_exit_enabled", False):
            ee_default = st.session_state.get("early_exit_layers", [4, 5, 6, 7])
            layers_str = _text_input(
                "early_exit_layers (comma-separated)",
                value=",".join(str(x) for x in ee_default),
                key="_early_exit_layers_str",
            )
            try:
                st.session_state.early_exit_layers = [int(x.strip()) for x in layers_str.split(",") if x.strip()]
            except ValueError:
                st.session_state.early_exit_layers = [4, 5, 6, 7]
            _slider(
                "early_exit_loss_weight",
                0.0, 1.0,
                st.session_state.get("early_exit_loss_weight", 0.3),
                0.05,
                key="early_exit_loss_weight",
            )

    # ── Misc ──
    with _ui["model_panel"].expander("其他结构选项", expanded=False):
        _number_input(
            "rms_norm_eps",
            value=st.session_state.get("rms_norm_eps", 1e-6),
            format="%.0e",
            key="rms_norm_eps",
        )
        _checkbox(
            "flash_attn",
            value=st.session_state.get("flash_attn", True),
            key="flash_attn",
        )

    # ── Training: task & data ──
    with _ui["train_left"].expander("01 · 训练任务与数据", expanded=True, icon=":material/target:"):
        train_type = _selectbox(
            "训练阶段",
            ["pretrain", "cpt", "full_sft", "lora", "dpo", "ppo", "grpo", "agent", "distillation"],
            key="train_type",
            format_func=lambda value: "cpt (continual pretraining)" if value == "cpt" else value,
        )
        _entering_sft = track_sft_training_type(st.session_state, train_type)
        if train_type == "full_sft":
            _sft_start_modes = ["base", "continue", "resume"]
            _sft_start_labels = {
                "base": "首次 SFT（从 pretrain/CPT 权重开始）",
                "continue": "继续 SFT（从已完成 SFT 权重开始）",
                "resume": "断点续训（恢复完整训练状态）",
            }
            if "sft_start_mode" not in st.session_state:
                st.session_state.sft_start_mode = (
                    "resume" if st.session_state.get("from_resume", False) else "base"
                )
            _sft_start_mode = _radio(
                "SFT start mode", _sft_start_modes, key="sft_start_mode",
                format_func=lambda mode: _sft_start_labels[mode],
                disabled=st.session_state.get("train_status") == "running",
                help="切换时保存并加载各模式独立配置。继续 SFT 新建 optimizer/scheduler/step；"
                     "断点续训恢复原运行。",
            )
            switch_sft_profile(st.session_state, _sft_start_mode, entering=_entering_sft)
            if st.session_state.pop("_rerun_after_sft_switch", False):
                # 切换时有 widget 键已被本轮实例化、只能延迟写入：重跑一次，
                # 让延迟值在控件实例化之前生效。
                st.rerun()
            st.session_state.from_resume = _sft_start_mode == "resume"
            _continue_completed_sft = _sft_start_mode == "continue"
            if _sft_start_mode == "resume":
                st.caption("断点续训不套用首次/继续 SFT 的默认配置，沿用当前运行设置并恢复 checkpoint。")
            else:
                st.caption(
                    f"{'继续' if _continue_completed_sft else '首次'} SFT 独立配置："
                    f"LR={st.session_state.get('learning_rate_full_sft', 1e-5):g}，"
                    f"epochs={st.session_state.get('epochs_full_sft', 2)}，"
                    f"warmup={st.session_state.get('warmup_ratio_full_sft', 0):.0%}。"
                    "可手动调整，切换回来会恢复你的修改。"
                )
        else:
            _continue_completed_sft = False
        if train_type == "cpt":
            apply_cpt_defaults(st.session_state)
            if st.button(
                "应用推荐 CPT 默认配置", key="btn_cpt_defaults",
                disabled=bool(st.session_state.get("from_resume", False))
                or st.session_state.get("train_status") in ("running", "paused"),
            ):
                apply_cpt_defaults(st.session_state, force=True)
            st.info(
                "CPT 使用 train_pretrain.py 的 next-token 预训练目标，从已有 pretrain/cpt 权重继续。"
                "它不使用 reward、chosen/rejected 或 RL rollout。"
            )
            st.caption(
                "低预算适应起点：LR=3e-5、3% warmup、余弦衰减至3e-6，1 epoch；"
                "Muon、FP32主权重、BF16/FP8、4096分桶packing、20GB缓存、流式加载。"
                "MoE 显式迁移采用模型面板当前的激活专家数（低预算推荐top-1）。显存预算保留你的设置；FP8需要torchao。"
                "这不是实测最优，1 epoch仍会遍历所选全量数据，请先使用经过审核的小子集。"
            )
        _dataset_options = _available_training_datasets(train_type)
        _dataset_key = f"data_path_{train_type}"
        if _dataset_options:
            if st.session_state.get(_dataset_key) not in _dataset_options:
                st.session_state[_dataset_key] = _dataset_options[0]
            _selectbox(
                "训练数据集",
                _dataset_options,
                key=_dataset_key,
                format_func=_dataset_option_label,
                help="自动扫描 dataset/ 顶层的 .jsonl / .parquet；文件名以 sft、pretrain 等前缀开头即被归类。",
            )
            _dataset_missing = False
        else:
            st.error(f"No compatible JSONL/Parquet dataset found for {train_type} in dataset/.")
            _dataset_missing = True
        config_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "trainer",
            f"config_{train_type}.json"
        )
        if train_type == "cpt" and not os.path.exists(config_file):
            config_file = os.path.join(
                os.path.dirname(config_file), "config_pretrain.json"
            )
        if os.path.exists(config_file):
            if st.button("载入此阶段的模型配置", width="stretch", key="btn_load_config",
                         icon=":material/folder_open:",
                         help=f"Load model architecture from {config_file}"):
                with open(config_file, "r", encoding="utf-8") as f:
                    st.session_state._pending_config_load = json.load(f)
                st.rerun()
        if train_type != "full_sft":
            _checkbox("从检查点续训（Resume）", value=False, key="from_resume",
                      help="Auto-detect and resume from checkpoints/{weight}_{dim}{_moe}_resume.pth")
        # 基座权重自动解析：非从零场景一律取最新相关 checkpoint，不再让用户手选。
        # 模型结构从该 checkpoint 的配置边车预填进面板（读取不锁死，之后仍可修改）。
        _resolved_base = _auto_base_weight(train_type, _continue_completed_sft)
        _base_sidecar = _load_base_model_config(_resolved_base)
        _base_missing = train_type != "pretrain" and not _resolved_base
        if train_type == "pretrain":
            st.caption("从零开始训练：模型结构使用面板当前配置。")
        elif _resolved_base:
            if _base_sidecar:
                st.caption(
                    f"基座权重（自动）：`{_resolved_base}` — 模型结构已从该 checkpoint "
                    f"预填（hidden={_base_sidecar.get('hidden_size')}, "
                    f"layers={_base_sidecar.get('num_hidden_layers')}"
                    + (f", MoE top-{_base_sidecar.get('num_experts_per_tok')}"
                       if _base_sidecar.get("use_moe") else "")
                    + "），仍可修改。"
                )
            else:
                st.caption(f"基座权重（自动）：`{_resolved_base}`（未找到配置边车，沿用面板结构）。")
            if st.session_state.get("_panel_synced_base") != _resolved_base:
                if _base_sidecar:
                    _sync_panel_from_base_config(_base_sidecar)
                    # 结构已来自 checkpoint，不再对应命名预设；避免刷新时
                    # 预设指纹逻辑用预设定义覆盖同步结果。
                    st.session_state.preset = "Custom"
                st.session_state._panel_synced_base = _resolved_base
                st.rerun()
        else:
            st.error(f"未找到 {train_type} 可用的基座权重（out/ 或 checkpoints/ 下的对应前缀 .pth）。")
    # ── Training: data loading & packing ──
    with _ui["train_right"].expander("02 · 数据加载与动态批量", expanded=True, icon=":material/dataset:"):
        _packing_supported = train_type in ("pretrain", "cpt", "full_sft", "lora", "distillation")
        with st.expander("缓存与流式加载", expanded=False):
            _number_input(
                "Dataset cache budget (GB)",
                min_value=0.0, max_value=1024.0,
                value=float(st.session_state.get("data_cache_max_gb", 5.0)),
                step=1.0, key="data_cache_max_gb",
                help="Hugging Face/Arrow 可重建缓存的总上限。超限按 LRU 自动淘汰；"
                     "正在训练使用的 mmap 文件受租约保护。0 表示不限制。",
            )
            _selectbox(
                "Large dataset loading",
                ["auto", "on", "off"],
                index=["auto", "on", "off"].index(
                    st.session_state.get("dataset_streaming", "auto")
                ),
                key="dataset_streaming",
                format_func=lambda value: {
                    "auto": "Auto — stream when cache is too small",
                    "on": "Streaming chunks — always",
                    "off": "Whole-dataset Arrow cache",
                }[value],
                help="Pretrain 把大型语料按块逐片展开、packing、训练和释放；不会生成整库 Arrow。"
                     "JSONL 按字节范围切块，Parquet 按 row group 切块（token_count 直接取自列，无需分词）。",
            )
            _number_input(
                "Streaming source chunk (MiB)",
                min_value=64, max_value=16384,
                value=int(st.session_state.get("streaming_chunk_mb", 1024)),
                step=64, key="streaming_chunk_mb",
                help="开启下一片预取时，5GB 缓存最多使用 1024 MiB；峰值按最多约 5× 源分片预留。",
            )
            _checkbox(
                "Pack next chunk while training",
                value=bool(st.session_state.get("streaming_prefetch_chunks", 1)),
                key="streaming_prefetch_chunks",
                help="双缓冲：GPU 训练当前分片时，rank 0 用后台线程展开并 packing 下一分片；"
                     "配合 Inline 模式不启动 Python 子进程。",
            )
            _selectbox(
                "Cache build process",
                ["inline", "spawn"],
                index=["inline", "spawn"].index(
                    st.session_state.get("cache_build_mode", "inline")
                ),
                key="cache_build_mode",
                format_func=lambda value: {
                    "inline": "Inline — spawn-free and Windows-safe",
                    "spawn": "Spawn worker — faster isolation, higher risk",
                }[value],
                help="Inline 流式预训练会强制 packing_num_proc=1、DataLoader workers=0，避免任何 Python spawn。",
            )
        st.caption(
            f"流式加载：{st.session_state.get('dataset_streaming', 'auto')} · "
            f"缓存构建：{st.session_state.get('cache_build_mode', 'inline')} · "
            f"缓存预算：{st.session_state.get('data_cache_max_gb', 5):g} GB"
        )
        _checkbox(
            "Sequence packing",
            value=st.session_state.get("sequence_packing", False),
            key="sequence_packing",
            disabled=not _packing_supported,
            help="把多个完整 Pretrain/SFT 样本装入固定长度 block，保留 BOS/EOS 与 SFT loss mask，"
                 "显著减少 padding。首次启用会构建并缓存 Arrow 数据集；packing 与非 packing "
                 "的 step 坐标不同时，resume 会在当前 epoch 内先训练未对齐的原始数据行，"
                 "到达 packing 分组边界后再切换 packed blocks。",
        )
        _packing_enabled = _packing_supported and st.session_state.get("sequence_packing", False)
        _show_packing_mode = (
            _packing_supported
            and (_packing_enabled or st.session_state.get("from_resume", False))
        )
        if _show_packing_mode:
            _packing_mode_labels = {
                "fixed": "Fixed max_seq_len (stable)",
                "bucket": "Auto sequence buckets (experimental)",
            }
            _packing_mode_options = list(_packing_mode_labels)
            _current_packing_mode = st.session_state.get("sequence_packing_mode", "fixed")
            if _current_packing_mode not in _packing_mode_options:
                _current_packing_mode = "fixed"
            _packing_mode = _radio(
                "Packing strategy",
                _packing_mode_options,
                index=_packing_mode_options.index(_current_packing_mode),
                format_func=lambda value: _packing_mode_labels[value],
                key="sequence_packing_mode",
                horizontal=True,
                help="Fixed 保持原有定长 packing；Auto buckets 是实验性动态桶方案。",
            )
        else:
            _packing_mode = "fixed"
        _bucket_packing = _packing_enabled and _packing_mode == "bucket"
        if _bucket_packing:
            _number_input(
                "Sequence buckets",
                min_value=1, max_value=32,
                value=st.session_state.get("seq_bucket", 2),
                step=1, key="seq_bucket",
                help="按 token 长度排序后，用分组 DP + 斜率优化自动求各桶的 block 长度。"
                     "每个桶独立 packing；默认 2 桶。",
            )
            _number_input(
                "Maximum bucket context (tokens)",
                min_value=512, max_value=32768,
                value=int(st.session_state.get("bucket_max_seq_len", 16384)),
                step=512, key="bucket_max_seq_len",
                help="Auto buckets 的单样本硬上限。SFT 样本超过该长度会整条丢弃，"
                     "不会截断成残缺的代码或回答。16GB 显卡建议 16384。",
            )
            st.caption("超过最大上下文的 SFT 样本会在 tokenization 阶段整条丢弃并记录数量。")
            _number_input(
                "Group large buckets above (tokens)",
                min_value=512, max_value=32767,
                value=int(st.session_state.get("bucket_large_threshold", 8192)),
                step=512, key="bucket_large_threshold",
                help="长度严格超过此值的桶会集中排在每个 epoch 开头。训练完大桶阶段后，"
                     "销毁该阶段的 CUDA Graph 和静态 GPU 张量并释放显存。",
            )
            st.caption("默认 >8192 tokens 的桶先连续训练，结束后会记录实际释放的 GPU 显存。")
            _bucket_gpu_memory = _number_input(
                "GPU VRAM per card (GB)",
                min_value=1.0, max_value=192.0,
                value=float(st.session_state.get("bucket_gpu_memory_gb", 16.0)),
                step=1.0, key="bucket_gpu_memory_gb",
                help="填写每张训练 GPU 的显存硬预算。启动时根据实际 GPU、模型、优化器和"
                     "checkpoint 配置选择显存曲线，计入编译与临时张量预留，"
                     "再计算每个长度桶的 batch_size。已保存的续训预算保持不变。",
            )
            _number_input(
                'Bucket token budget（0=自动）', min_value=0, max_value=1048576,
                value=int(st.session_state.get('bucket_token_budget', 0)),
                step=512, key='bucket_token_budget',
                help='手动覆盖自动 batch 的 token 预算。已验收调优 profile 启用时由 profile 管理；续训使用保存预算。',
            )
            _vram_plan = estimate_bucket_vram_plan(
                build_config_dict(),
                target_gb=float(_bucket_gpu_memory),
                bucket_count=int(st.session_state.get("seq_bucket", 2)),
                optimizer=st.session_state.get("optimizer", "adamw"),
                param_dtype=st.session_state.get("param_dtype", "fp32"),
                use_compile=bool(st.session_state.get("use_compile", True)),
                compile_mode=st.session_state.get("compile_mode", "default"),
                muon_mantissa=bool(st.session_state.get('muon_mantissa', False)),
                muon_momentum_dtype=st.session_state.get('muon_momentum_dtype', 'fp32'),
            )
            if _vram_plan["token_budget"] > 0:
                _batch_4096 = max(1, _vram_plan["token_budget"] // 4096)
                st.caption(
                    f"保守预估：模型常驻约 {_vram_plan['persistent_gb']:.2f} GiB；"
                    f"安全/桶预留 {_vram_plan['reserve_gb']:.2f} GiB；"
                    f"activation token budget ≈ {_vram_plan['token_budget']:,}/card。"
                    f"例如 4096-token 桶预计 batch={_batch_4096}。"
                    "匹配实测显存曲线的 GPU/训练配置会在启动时重新校准，以训练日志为准。"
                )
            else:
                st.error(
                    f"模型常驻约 {_vram_plan['persistent_gb']:.2f} GiB，"
                    f"再加 {_vram_plan['reserve_gb']:.2f} GiB 安全/桶预留后已超过"
                    f" {_bucket_gpu_memory:g} GiB；需要减少参数/桶数或提高显存预算。"
                )
            st.caption("分桶模式按长度自动计算 batch；「批次与优化器」中的手动 batch_size 不参与计算。显存估算用于确定可运行预算；实测吞吐推荐请进入「自动调优」。")
        else:
            _number_input(
                "max_seq_len (训练截断长度)",
                min_value=64, max_value=8192,
                value=st.session_state.get("max_seq_len", 768),
                step=32, key="max_seq_len",
                help="未启用 packing 或使用 Fixed packing 时的固定训练截断长度（token 数）。",
            )
        with st.expander("Packing 预处理与加载进程", expanded=False):
            _number_input(
                "Packing cache batch size",
                min_value=32, max_value=10000,
                value=st.session_state.get("packing_batch_size", 1000),
                step=100, key="packing_batch_size",
                disabled=not _packing_enabled,
                help="首次构建 Arrow cache 时每批处理的原始样本数；越大通常填充率越高，但占用更多 CPU 内存。",
            )
            _packing_worker_limit = _packing_preprocess_workers(
                32, platform_name=os.name, cpu_count=os.cpu_count(),
            )
            _packing_workers = _packing_preprocess_workers(
                st.session_state.get("packing_num_proc"),
            )
            # A saved value from an older UI may exceed the new Windows-safe max.
            if st.session_state.get("packing_num_proc") != _packing_workers:
                st.session_state.packing_num_proc = _packing_workers
            _number_input(
                "Packing preprocessing workers",
                min_value=1, max_value=_packing_worker_limit,
                value=_packing_workers,
                step=1, key="packing_num_proc",
                disabled=not _bucket_packing,
                help="Auto buckets 的 tokenizer/长度统计和桶内 packing 使用的并行进程数；"
                     "Windows 最多 4，避免多个 PyTorch 子进程耗尽提交内存。"
                     "分桶 DP 已是 O(bucket×样本数)，通常不是耗时瓶颈。",
            )
            _number_input(
                "Bucket training DataLoader workers",
                min_value=0, max_value=max(1, min(16, os.cpu_count() or 1)),
                value=min(
                    int(st.session_state.get("bucket_loader_workers", 0)),
                    max(1, min(16, os.cpu_count() or 1)),
                ),
                step=1, key="bucket_loader_workers",
                disabled=not _bucket_packing,
                help="训练阶段读取 packed Arrow 数据的进程数。Windows 建议 0：每个 spawn worker "
                     "都会重新导入 PyTorch，显著增加任务管理器的已提交内存。",
            )
        if _packing_enabled and st.session_state.get("from_resume", False):
            st.info(
                "从非 packing checkpoint 切换时会保留模型、优化器与 GradScaler，并还原当前 "
                "epoch 的 shuffle 顺序。未对齐的数据行继续使用原始 batch，抵达下一个 packing "
                "分组边界后，同一 epoch 的剩余数据立即切换为 packed blocks。"
            )

    # ── Training: batch & optimizer ──
    with _ui["train_left"].expander("03 · 批次与优化器", expanded=True, icon=":material/tune:"):
        _bucket_auto_batch = (
            train_type in ("pretrain", "cpt", "full_sft", "lora", "distillation")
            and st.session_state.get("sequence_packing", False)
            and st.session_state.get("sequence_packing_mode", "fixed") == "bucket"
        )
        _number_input(
            "batch_size (fixed/non-packing)",
            min_value=1, max_value=512,
            value=st.session_state.get("batch_size", 32),
            step=8, key="batch_size",
            disabled=_bucket_auto_batch,
            help="批次大小。小模型 GPU 利用率低时，可提升到 64/128 放大单步 GEMM "
                 "(注意：batch×seq 与激活显存成正比，过高会 OOM)。Auto buckets 模式下"
                 "此项停用（见『数据加载与动态批量』），改为根据显存和桶长度自动计算。",
        )
        epochs_key = f"epochs_{train_type}"
        _number_input(
            "epochs (训练轮数)",
            min_value=1, max_value=1000,
            value=int(st.session_state.get(epochs_key, _default_epochs(train_type))),
            step=1, key=epochs_key,
            help="完整遍历训练数据的次数。续训时表示目标总 Epoch 数，而不是额外增加的轮数。",
        )
        _number_input(
            "Gradient accumulation steps",
            min_value=1, max_value=128,
            value=st.session_state.get("accumulation_steps", 1),
            step=1, key="accumulation_steps",
            help="1 = 每个 batch 立即更新（不做梯度累积）。大于 1 会放大有效 batch，"
                 "但与 reduce-overhead 的 CUDA Graph 梯度缓冲不兼容，建议改用 default compile mode。",
        )
        if (
            st.session_state.get("residual_type") == "attnres"
            and not _packing_enabled
            and st.session_state.get("batch_size", 32)
            * st.session_state.get("max_seq_len", 768) > 8192
        ):
            st.warning(
                "AttnRes 会保留残差 source bank；当前 batch×seq 偏高。"
                "16 GB GPU 建议先用 batch_size=4–8，再通过梯度累积放大有效批量。"
            )
        _selectbox(
            "Optimizer",
            ["adamw", "adafactor", "muon"],
            index=["adamw", "adafactor", "muon"].index(
                st.session_state.get("optimizer", "adamw")
            ),
            key="optimizer",
            help="AdamW (默认) / Adafactor (torch 内置) / Muon (torch>=2.10 内置，"
                 "否则自动回退到原生纯 PyTorch 实现)",
        )
        learning_rate_key = f"learning_rate_{train_type}"
        _number_input(
            "learning_rate",
            min_value=1e-9, max_value=1.0,
            value=float(st.session_state.get(
                learning_rate_key, _default_learning_rate(train_type)
            )),
            step=1e-6, format="%.2e", key=learning_rate_key,
            help="各训练阶段使用独立学习率。Muon 使用 match_rms_adamw 调整，"
                 "可直接沿用 AdamW 调好的学习率。",
        )
        warmup_ratio_key = f"warmup_ratio_{train_type}"
        _number_input(
            "LR warmup ratio",
            min_value=0.0, max_value=0.2,
            value=float(st.session_state.get(
                warmup_ratio_key, 0.03 if train_type == "cpt" else 0.0
            )),
            step=0.005, format="%.3f", key=warmup_ratio_key,
            help="线性 warmup 比例；CPT 默认 3%，流式模式按有效 token 计进度。warmup 后从 peak LR "
                 "余弦衰减到 peak 的 10%。0 保持旧版纯余弦调度。",
        )

    # ── Training: precision & performance ──
    with _ui["train_right"].expander("04 · 精度与性能", expanded=False, icon=":material/speed:"):
        _checkbox(
            "Use torch.compile (Triton)",
            value=st.session_state.get("use_compile", True),
            key="use_compile",
            help="启用 torch.compile (Triton 后端)，实测约 40% 提速；MoE/Loop 变体兼容性请自行验证",
        )
        _selectbox(
            "torch.compile mode",
            ["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
            index=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"].index(
                st.session_state.get("compile_mode", "reduce-overhead")
            ),
            key="compile_mode",
            disabled=not st.session_state.get("use_compile", True),
            help="default=Triton 编译（现状）；reduce-overhead=叠加 CUDA graph，"
                 "消除 kernel launch 间隙，小模型首选（MoE 动态路由可能部分 fallback，无碍）；"
                 "max-autotune=搜索更多 kernel，首次编译较慢；"
                 "max-autotune-no-cudagraphs=保留 autotune 但关闭 CUDA Graph",
        )
        if st.session_state.get("use_compile", True):
            st.caption("编译缓存持久化到项目目录：./.cache/torch_compile/")
        _compile_invalid = (
            st.session_state.get("use_compile", True)
            and st.session_state.get("compile_mode", "reduce-overhead")
            in ("reduce-overhead", "max-autotune")
            and st.session_state.get("accumulation_steps", 1) > 1
        )
        if _compile_invalid:
            st.error(
                "当前 compile mode 使用 CUDA Graph，不能安全地跨 step 累积梯度。"
                "请把 Gradient accumulation steps 设为 1，或改用 default / "
                "max-autotune-no-cudagraphs。"
            )
        _selectbox(
            "Training profiler",
            ["off", "timing", "torch"],
            index=["off", "timing", "torch"].index(
                st.session_state.get("profile", "off")
            ),
            key="profile",
            help="timing：低开销统计真实 step、tokens/s、前向/反向/优化器耗时和峰值显存；"
                 "torch：额外采集一个短窗口的算子/kernel trace，文件写入 profiler_traces。",
        )
        _profile_enabled = st.session_state.get("profile", "off") != "off"
        _profile_col1, _profile_col2 = st.columns(2)
        with _profile_col1:
            _number_input(
                "Profiler warmup steps", min_value=0, max_value=1000,
                value=st.session_state.get("profile_warmup", 10), step=1,
                key="profile_warmup", disabled=not _profile_enabled,
                help="每次启动或 resume 后先跳过这些编译/预热 step。",
            )
            _number_input(
                "Profiler report interval", min_value=1, max_value=10000,
                value=st.session_state.get("profile_interval", 100), step=10,
                key="profile_interval", disabled=not _profile_enabled,
                help="每隔多少个稳定 step 输出一次 [PROFILE] 汇总。",
            )
        with _profile_col2:
            _number_input(
                "Trace active steps", min_value=1, max_value=100,
                value=st.session_state.get("profile_active_steps", 5), step=1,
                key="profile_active_steps",
                disabled=st.session_state.get("profile", "off") != "torch",
                help="torch 模式实际记录到 trace 的 step 数；建议 3–10。",
            )
        if st.session_state.get("profile", "off") == "torch":
            st.warning("算子 trace 会明显拖慢采集窗口，只建议短时诊断；其余训练会继续正常运行。")
        _selectbox(
            "梯度检查点模式（0关闭/1仅Attention/2整层/3 Dense selective/4 预算selective）",
            [0, 1, 2, 3, 4],
            index=st.session_state.get("use_grad_checkpoint", 0),
            key="use_grad_checkpoint",
            help="0 = off; 1 = Attention-only: recompute the attention core, "
                 "keeping QKV/O projections and FFN activations; 2 = full-layer checkpointing. "
                 "3 = standard Dense selective: retain GEMM and supported fused attention results, "
                 "recompute cheap intermediates. Uses more VRAM than mode 2 to reduce replay. "
                 "4 = budgeted bucket-aware retention of KV or fused attention, plus upper-layer gate/up. "
                 "MoE, linear, recurrent and nonstandard residuals require mode 0/1/2.",
        )
        _selectbox(
            "参数精度 (param_dtype)",
            ["fp32", "bf16", "fp16"],
            index=["fp32", "bf16", "fp16"].index(st.session_state.get("param_dtype", "fp32")),
            key="param_dtype",
            help="模型参数精度：fp32=主权重(推荐)；bf16/fp16=训练时权重直接 cast",
        )
        _selectbox(
            "激活层精度 (dtype)",
            ["bfloat16", "float16", "fp32"],
            index=["bfloat16", "float16", "fp32"].index(st.session_state.get("activation_dtype", "bfloat16")),
            key="activation_dtype",
            help="激活层计算精度：bfloat16(推荐) / float16 / fp32(纯精度，慢)",
        )
        st.markdown('**Muon 精度与分块（可选）**')
        _is_muon = st.session_state.get('optimizer', 'adamw') == 'muon'
        _checkbox(
            'Muon BF16 补偿权重（BF16 + uint16）',
            value=st.session_state.get('muon_mantissa', False), key='muon_mantissa',
            disabled=not _is_muon,
            help='需参数精度 bf16。Muon 矩阵保存 BF16 高位和 uint16 低位，累积 FP32 更新；'
                 '嵌入、输出头、归一化和偏置保持 FP32。默认关闭。',
        )
        _muon_split = _is_muon and st.session_state.get('muon_mantissa', False)
        _selectbox(
            'Muon 动量存储精度', ['fp32', 'bf16'],
            index=['fp32', 'bf16'].index(st.session_state.get('muon_momentum_dtype', 'fp32')),
            key='muon_momentum_dtype', disabled=not _muon_split,
            help='FP32 为默认；BF16 每个 Muon 元素再省 2 字节，更新算术仍使用 FP32。'
                 '完整续训须保持检查点的动量精度。',
        )
        _number_input(
            'Muon 每块矩阵数上限（0=自动）', min_value=0, max_value=256,
            value=int(st.session_state.get('muon_batch_size', 0)), step=1,
            key='muon_batch_size', disabled=not _is_muon,
            help='0 沿用环境变量或默认 16。实际分块还受工作区预算和矩阵形状限制。',
        )
        _number_input(
            'Muon 工作区预算（MiB，0=自动）', min_value=0.0, max_value=8192.0,
            value=float(st.session_state.get('muon_workspace_mb', 0)), step=16.0,
            key='muon_workspace_mb', disabled=not _is_muon,
            help='0 沿用环境变量或平台默认：低精度 64 MiB，已验证的 FP32 CUDA 路径 256 MiB。'
                 '预算不包含模型、优化器状态和各形状保留的 CUDA 图。',
        )
        st.button('使用 16 矩阵 / 272 MiB 分块', key='btn_muon_chunk16',
                  disabled=not _is_muon, on_click=use_chunk16, args=(st.session_state,),
                  help='仅调整分块；本机 V1 专家矩阵实测有效，不会开启低精度。')
        _muon_invalid = False
        try:
            muon_panel_arguments(st.session_state)
        except ValueError as _muon_error:
            _muon_invalid = True
            st.error(str(_muon_error))
        if _muon_split:
            st.caption('补偿权重使用截断后的 BF16 做前向；BF16 动量也会改变训练轨迹。'
                       '短程实验已验证实现，长期预训练质量仍需评估。续训保持原精度设置。')
            _muon_config = build_config_dict()
            if (_muon_config.get('use_moe') and not _muon_invalid
                    and st.session_state.get('muon_batch_size', 0) > 0
                    and st.session_state.get('muon_workspace_mb', 0) > 0):
                _rows = _muon_config.get('moe_intermediate_size') or compute_intermediate_size(_muon_config['hidden_size'])
                _cols = _muon_config['hidden_size']
                _matrix_bytes = 18 * _rows * _cols + 8 * min(_rows, _cols) ** 2
                _chunk = max(1, min(int(st.session_state.muon_batch_size),
                    int(st.session_state.muon_workspace_mb * 2**20 // _matrix_bytes)))
                st.caption(f'当前 {_rows}×{_cols} 专家矩阵按预算最多每块 {_chunk} 个；不足一块时按实际数量处理。')
        _selectbox(
            "TorchAO FP8 training",
            ["off", "tensorwise", "rowwise", "rowwise_with_gw_hp"],
            index=["off", "tensorwise", "rowwise", "rowwise_with_gw_hp"].index(
                st.session_state.get("fp8_training", "off")
            ),
            key="fp8_training",
            help="仅量化兼容 Linear 的前向/反向 GEMM，权重与优化器状态仍保持 BF16/FP32。"
                 "tensorwise 最快；rowwise 数值更稳健，但部分消费级 GPU 暂不支持。",
        )
        _selectbox(
            "TorchAO FP8 Linear filter",
            ["auto", "eligible"],
            index=["auto", "eligible"].index(st.session_state.get("fp8_filter", "auto")),
            key="fp8_filter",
            disabled=st.session_state.get("fp8_training", "off") == "off",
            help="auto 跳过预计量化开销大于收益的小 GEMM；eligible 转换全部尺寸可被 FP8 支持的 Linear。",
        )
        _fp8_invalid = (
            st.session_state.get("fp8_training", "off") != "off"
            and st.session_state.get("activation_dtype", "bfloat16") != "bfloat16"
        )
        if _fp8_invalid:
            st.error("TorchAO FP8 training 需要将激活层精度设为 bfloat16。")
        if st.session_state.get("fp8_training", "off").startswith("rowwise"):
            st.info("部分消费级 Blackwell GPU 暂不支持 TorchAO rowwise；启动时会先实测，不支持则降级为 tensorwise。")
        _selectbox(
            "KV Cache 精度 (kv_cache_dtype)",
            ["fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2"],
            index=["fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2"].index(st.session_state.get("kv_cache_dtype", "fp32")),
            key="kv_cache_dtype",
            help="KV Cache 精度：fp8 量化缓存，decode 带宽减半(影响 RL rollouts 与推理)",
        )
        _selected_lr = float(st.session_state.get(
            learning_rate_key, _default_learning_rate(train_type)
        ))
        _selected_param_dtype = st.session_state.get("param_dtype", "fp32")
        _low_precision_floor = {"bf16": 1e-4, "fp16": 1e-5}.get(_selected_param_dtype)
        _low_precision_invalid = (
            _low_precision_floor is not None and _selected_lr <= _low_precision_floor
            and not (_muon_split and not _muon_invalid)
        )
        if _low_precision_invalid:
            st.error(
                f"当前 learning_rate={_selected_lr:g} 会被 {_selected_param_dtype} 参数舍入吞掉。"
                "请将参数精度设为 fp32；激活仍可使用 BF16，TorchAO FP8 训练也仍然有效。"
            )

    # ── Training: after completion ──
    with _ui["train_left"].expander("训练完成后", expanded=False, icon=":material/bedtime:"):
        _checkbox(
            "训练结束后自动关机",
            value=st.session_state.get("shutdown_after_train", False),
            key="shutdown_after_train",
            help="训练/流水线正常退出（退出码 0）后自动关机；暂停(42)与失败保持开机。"
                 "启动训练时会同时布防独立的看门狗进程，关闭浏览器仍然生效；"
                 "结束前取消勾选即可撤防。",
        )
        if st.session_state.get("shutdown_after_train", False):
            _number_input(
                "关机倒计时 (秒)",
                min_value=10, max_value=3600,
                value=int(st.session_state.get("shutdown_delay_seconds", 60)),
                step=10, key="shutdown_delay_seconds",
                help="训练完成后等待这么多秒再关机；期间可在页面点击「取消自动关机」。",
            )

    # The tuner uses this same command builder, with profile application off,
    # and freezes the model configuration into its own scratch run directory.
    try:
        from scripts.autotune_panel import render as render_autotune_panel
    except ModuleNotFoundError:
        from autotune_panel import render as render_autotune_panel
    with _ui["tune"]:
        render_autotune_panel(
            st, build_config_dict(),
            lambda *args: _build_training_command(*args, apply_autotune=False),
            st.session_state.get('train_status') == 'running',
        )

    # ── Training: launch & status ──
    with _ui["launch"].expander("检查并启动训练", expanded=True, icon=":material/play_circle:"):
        _launch_details, _launch_action = st.columns([3, 1], gap="large")
        with _launch_details:
            _autotune_profile_invalid = False
            # ── 将执行的训练命令 ──
            _launch_proc = st.session_state.get("train_proc")
            if (_launch_proc is not None and _launch_proc.poll() is None
                    and st.session_state.get("train_executed_cmd")):
                # 运行中：冻结展示该进程实际执行的命令，不随面板修改而变。
                st.caption("训练进程正在执行：")
                st.code(_format_command(st.session_state.train_executed_cmd),
                        language="bash", line_numbers=False)
            else:
                _cmd_error = None
                try:
                    _preview_type = st.session_state.get("train_type", "pretrain")
                    _preview_cfg = build_config_dict()
                    _preview_sft_mode = st.session_state.get("sft_start_mode", "base")
                    _preview_resume = (
                        _preview_sft_mode == "resume"
                        if _preview_type == "full_sft"
                        else st.session_state.get("from_resume", False)
                    )
                    _preview_continue_sft = (
                        _preview_type == "full_sft" and _preview_sft_mode == "continue"
                    )
                    _preview_prefix = _resolve_save_prefix(
                        _preview_type, _preview_cfg["hidden_size"], _preview_cfg["use_moe"],
                        _preview_resume, time.strftime("%Y%m%d_%H%M%S"),
                    )
                    if _preview_resume and _preview_prefix is None:
                        _cmd_error = "未找到匹配的续训检查点——请检查 Resume from checkpoint 设置。"
                    elif _preview_type != "pretrain" and not _auto_base_weight(
                        _preview_type, _preview_continue_sft,
                    ):
                        _cmd_error = f"未找到 {_preview_type} 可用的基座权重（out/ 或 checkpoints/）。"
                    elif not st.session_state.get(f"data_path_{_preview_type}"):
                        _cmd_error = "未选择训练数据集。"
                    else:
                        _preview_built = _build_training_command(
                            _preview_type, _preview_cfg, _preview_prefix,
                            _preview_resume, _preview_continue_sft,
                        )
                        st.caption("启动后将使用以下命令。修改参数后自动更新预览。")
                        with st.expander("查看完整训练命令", expanded=False):
                            st.code(_format_command(_preview_built["cmd"]), language="bash", line_numbers=False)
                        if not _preview_resume:
                            st.caption("新训练的 save_prefix 时间戳以实际启动时间为准。")
                except Exception as _cmd_exc:
                    _cmd_error = f"命令预览生成失败：{_cmd_exc}"
                    _autotune_profile_invalid = bool(st.session_state.get('autotune_use_profile'))
                if _cmd_error:
                    st.error(_cmd_error)
        with _launch_action:
            _launch_disabled = (
                _compile_invalid or _fp8_invalid or _low_precision_invalid or _muon_invalid
                or _dataset_missing or _base_missing
                or st.session_state.get('train_status') == 'running'
                or autotune_active(st.session_state) or _autotune_profile_invalid
                or bool((native_training_monitor.snapshot(os.path.join(
                    _checkpoints_dir(), 'native_cublas', 'training_run.json')) or {}).get('alive'))
            )
            if st.session_state.get('train_status') == 'paused':
                _resume_type = st.session_state.get('train_type', 'pretrain')
                _resume_prefix = _paused_resume_prefix(_resume_type, build_config_dict())
                st.button(
                    '继续训练', width='stretch', key='btn_resume_train', type='primary',
                    disabled=_launch_disabled or _resume_prefix is None,
                    on_click=_request_resume, args=(_resume_type, _resume_prefix),
                    help='恢复当前暂停轮次的模型、优化器和数据进度，自动选择从检查点续训。',
                )
                if _resume_prefix is None:
                    st.caption('未找到与当前模型匹配的暂停断点，请检查模型和训练阶段。')
            if st.button(
                "开始训练", width="stretch", key="btn_start_train", type="primary",
                disabled=_launch_disabled,
            ):
                st.session_state.train_triggered = True
            if st.session_state.get('_resume_action_error'):
                st.error(st.session_state['_resume_action_error'])
        if st.session_state.get("train_status") == "running":
            _render_training_controls()

            @st.fragment(run_every=2)
            def _render_launch_progress():
                log_path = st.session_state.get("train_log_path")
                if log_path and os.path.exists(log_path):
                    with open(log_path, "r", encoding="utf-8") as f:
                        log = f.read()
                    progress = _training_progress_from_log(log)
                    if progress:
                        st.progress(progress['fraction'])
                        st.caption(progress['caption'])
                    else:
                        st.info(_training_activity_from_log(log))
                else:
                    st.info("Training in progress...")

            _render_launch_progress()
        elif st.session_state.get("train_status") == "success":
            st.success("Training completed")
        elif st.session_state.get("train_status") == "stopped":
            st.warning('训练已终止，未额外保存当前进度。可从已有检查点续训。')
        elif st.session_state.get("train_status") == "failed":
            st.error("Training process exited with an error")
            _failed_log_path = st.session_state.get("train_log_path")
            if _failed_log_path and os.path.exists(_failed_log_path):
                with open(_failed_log_path, "r", encoding="utf-8", errors="replace") as _failed_log:
                    _failed_tail = "".join(_failed_log.readlines()[-80:])
                if "out of memory" in _failed_tail.lower() or "CUBLAS_STATUS_INTERNAL_ERROR" in _failed_tail:
                    st.warning(
                        "检测到 CUDA OOM。请降低 batch_size；AttnRes + 1024 tokens "
                        "在 16 GB GPU 上建议从 batch_size=4 开始。"
                    )
                if "gradient tensor output of CUDAGraphs" in _failed_tail:
                    st.warning(
                        "检测到 CUDA Graph 梯度缓冲被覆盖。无需梯度累积时请将 "
                        "Gradient accumulation steps 设为 1；需要累积时请改用 default "
                        "或 max-autotune-no-cudagraphs。"
                    )
                with st.expander("Failure log (last 80 lines)", expanded=True):
                    st.code(_failed_tail, language="text")
        elif st.session_state.get("train_status") == "paused":
            st.warning("训练已暂停并保存。点击「继续训练」可恢复本轮断点。",
                       icon=":material/pause_circle:")
            st.caption("暂停时已保存模型权重和完整续训状态。")

# ═══════════════════════════════════════════════════════════════
# ═══ MAIN AREA ═══
# ═══════════════════════════════════════════════════════════════

if st.session_state.get("train_triggered", False):
    if autotune_active(st.session_state):
        st.session_state.train_triggered = False
        st.session_state.pop('_paused_resume_target', None)
        st.warning('自动调优正在运行，请先停止调优。')

if st.session_state.get("train_triggered", False):
    _pipeline_process = st.session_state.get('_pipeline_proc')
    if _pipeline_process is not None and _pipeline_process.poll() is None:
        st.session_state.train_triggered = False
        st.session_state.pop('_paused_resume_target', None)
        st.warning('训练流水线正在运行，请先暂停流水线。')

if st.session_state.get("train_triggered", False):
    st.session_state.train_triggered = False
    _paused_resume_target = st.session_state.pop('_paused_resume_target', None)
    proc = st.session_state.get("train_proc")
    if proc is not None:
        if proc.poll() is None:
            st.session_state.train_status = "running"
        else:
            st.session_state.train_proc = None
    if st.session_state.get("train_proc") is None:
        _clear_pause_markers()  # 清掉残留的暂停标记/状态，冷启动与续训都从干净状态开始
        try:
            trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trainer")
            train_type = st.session_state.get("train_type", "pretrain")
            trainer_name = _trainer_name(train_type)
            script_name = f"train_{trainer_name}.py"
            script_path = os.path.join(trainer_dir, script_name)
            if not os.path.exists(script_path):
                st.session_state.train_status = "failed"
            else:
                cfg = build_config_dict()
                config_path = os.path.join(trainer_dir, f"config_{train_type}.json")
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, ensure_ascii=False, indent=2)
                sft_start_mode = st.session_state.get("sft_start_mode", "base")
                from_resume = (
                    sft_start_mode == "resume"
                    if train_type == "full_sft"
                    else st.session_state.get("from_resume", False)
                )
                continue_completed_sft = train_type == "full_sft" and sft_start_mode == "continue"
                stamp = time.strftime("%Y%m%d_%H%M%S")
                if _paused_resume_target is not None:
                    if _paused_resume_target['train_type'] != train_type or not from_resume:
                        raise ValueError('暂停续训目标与当前训练模式不一致。')
                    save_prefix = _paused_resume_target['weight']
                else:
                    save_prefix = _resolve_save_prefix(train_type, cfg["hidden_size"], cfg["use_moe"],
                                                       from_resume, stamp)
                _launch_ok = True
                if from_resume and (save_prefix is None or not _resume_checkpoint_exists(
                        save_prefix, cfg["hidden_size"], cfg["use_moe"])):
                    # 续训找不到/缺失对应 *_resume.pth：不清静启动（绝不落到旧权重或新一轮），置 failed 并告警。
                    _launch_ok = False
                    st.session_state.train_status = "failed"
                    logs_dir = os.path.join(trainer_dir, "logs")
                    os.makedirs(logs_dir, exist_ok=True)
                    warn_path = os.path.join(logs_dir, f"train_{_default_weight_prefix(train_type)}.log")
                    warn_msg = (f"Resume failed: no matching checkpoints/{train_type}_*_resume.pth "
                                f"for hidden_size={cfg['hidden_size']}. Untick 'Resume from checkpoint' to start "
                                "fresh, or tick it only when a paused/periodic resume checkpoint exists.")
                    with open(warn_path, "a", encoding="utf-8") as _log:
                        _log.write(warn_msg + "\n")
                    st.session_state.train_log_path = warn_path
                    st.warning(warn_msg + " — 本次未启动训练进程。")
                else:
                    st.session_state.pop("_resume_not_found", None)
                if _launch_ok:
                    built = _build_training_command(
                        train_type, cfg, save_prefix, from_resume, continue_completed_sft,
                    )
                    cmd = built["cmd"]
                    if not st.session_state.get(f"data_path_{train_type}"):
                        _launch_ok = False
                        st.session_state.train_status = "failed"
                if _launch_ok:
                    logs_dir = os.path.join(trainer_dir, "logs")
                    os.makedirs(logs_dir, exist_ok=True)
                    log_path = os.path.join(logs_dir, f"train_{save_prefix}.log")
                    if from_resume and _paused_resume_target is not None:
                        # Preserve the exact paused log, including a collision
                        # suffix such as _2; the callback verified its run.
                        paused_log = _paused_resume_target.get('log_path')
                        if paused_log and os.path.isfile(paused_log):
                            log_path = paused_log
                    if not from_resume:
                        seq = 1
                        while os.path.exists(log_path):
                            seq += 1
                            log_path = os.path.join(logs_dir, f"train_{save_prefix}_{seq}.log")
                    log_file = open(log_path, "a" if from_resume else "w", encoding="utf-8")
                    log_file.write(f"# command: {_format_command(cmd, wrap=False)}\n")
                    log_file.write(f"# torch.compile (Triton): {'ON' if st.session_state.get('use_compile', True) else 'OFF'}\n")
                    log_file.write(f"# epochs: {built['epochs']}\n")
                    log_file.write(
                        f"# LR schedule: linear warmup ratio="
                        f"{st.session_state.get(f'warmup_ratio_{train_type}', 0.03 if train_type == 'cpt' else 0.0)} "
                        f"then cosine decay to 0.1x peak\n"
                    )
                    log_file.write(f"# gradient accumulation steps: {st.session_state.get('accumulation_steps', 1)}\n")
                    log_file.write(
                        f"# Sequence packing: {'ON' if built['packing_enabled'] else 'OFF'} "
                        f"(mode={built['packing_mode']}, buckets={st.session_state.get('seq_bucket', 2)}, "
                        f"cache_batch={st.session_state.get('packing_batch_size', 1000)}, "
                        f"disk_budget={st.session_state.get('data_cache_max_gb', 5.0)}GB, "
                        f"streaming={st.session_state.get('dataset_streaming', 'auto')}, "
                        f"stream_chunk={st.session_state.get('streaming_chunk_mb', 1024)}MiB, "
                        f"prefetch={int(bool(st.session_state.get('streaming_prefetch_chunks', 1)))}, "
                        f"cache_build={st.session_state.get('cache_build_mode', 'inline')}, "
                        f"gpu_memory={st.session_state.get('bucket_gpu_memory_gb', 16.0)}GB, "
                        f"max_context={st.session_state.get('bucket_max_seq_len', 16384)}, "
                        f"large_threshold={st.session_state.get('bucket_large_threshold', 8192)}, "
                        f"preprocess_workers={built['packing_workers']}, "
                        f"loader_workers={st.session_state.get('bucket_loader_workers', 0)})\n"
                    )
                    log_file.write(
                        f"# TorchAO FP8 training: {st.session_state.get('fp8_training', 'off')} "
                        f"(filter={st.session_state.get('fp8_filter', 'auto')})\n"
                    )
                    log_file.write(
                        f"# Training profiler: {st.session_state.get('profile', 'off')} "
                        f"(warmup={st.session_state.get('profile_warmup', 10)}, "
                        f"interval={st.session_state.get('profile_interval', 100)}, "
                        f"trace_steps={st.session_state.get('profile_active_steps', 5)})\n"
                    )
                    log_file.flush()
                    st.session_state.train_log_path = log_path
                    st.session_state.train_executed_cmd = list(cmd)
                    st.session_state.train_proc = subprocess.Popen(
                        cmd,
                        cwd=os.path.dirname(trainer_dir),
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONUTF8": "1", "INSTINCT_MANAGED_DATA_CACHE": "1"},
                    )
                    st.session_state.train_status = "running"
                    _maybe_arm_shutdown_monitor(st.session_state.train_proc.pid)
                    if _paused_resume_target is not None:
                        st.rerun()  # Replace paused controls with the running controls.
        except Exception:
            st.session_state.train_status = "failed"


def _refresh_training_status():
    """Poll jobs from the activity fragment; refresh other controls only on a transition."""
    previous = (st.session_state.get("train_status"),
                st.session_state.get("_pipeline_running", False))
    if st.session_state.get("train_status") == "running":
        proc = st.session_state.get("train_proc")
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                if _training_log_is_stopped(st.session_state.get('train_log_path')):
                    st.session_state.train_status = 'stopped'
                elif rc == PAUSE_EXIT_CODE:
                    st.session_state.train_status = "paused"
                elif rc == 0:
                    st.session_state.train_status = "success"
                    _trigger_auto_shutdown()
                else:
                    st.session_state.train_status = "failed"
        else:
            # Reloaded sessions have no Popen object, so keep checking the OS.
            recovered_pid, _ = _find_running_train_process()
            st.session_state.train_status = _detached_training_status(
                st.session_state.get("train_log_path"),
                recovered_pid is not None,
                _read_paused_state(),
            )
            if st.session_state.train_status == "success":
                _trigger_auto_shutdown()

    # Pipeline exit 0 means every stage succeeded; pause/failure must not shut down.
    pipeline_proc = st.session_state.get('_pipeline_proc')
    if pipeline_proc is not None:
        pipeline_rc = pipeline_proc.poll()
        if pipeline_rc is None:
            st.session_state._pipeline_running = True
        elif st.session_state.pop("_pipeline_running", False) and pipeline_rc == 0:
            _trigger_auto_shutdown()
    return previous != (st.session_state.get("train_status"),
                        st.session_state.get("_pipeline_running", False))


_refresh_training_status()

cfg = build_config_dict()
try:
    from scripts.pipeline_panel import render as render_pipeline_panel
except ModuleNotFoundError:  # running from scripts/ as documented
    from pipeline_panel import render as render_pipeline_panel
with _ui["pipeline"]:
    render_pipeline_panel(st, cfg, st.session_state.get('train_status') == 'running' or autotune_active(st.session_state),
                          arm_shutdown_monitor=_maybe_arm_shutdown_monitor)

breakdown = calc_params(cfg)
total_params = breakdown["Total Params"]["value"]

with _ui["summary"]:
    render_summary(st, cfg, breakdown)
_status_labels = {"running": "训练运行中", "paused": "训练已暂停", "stopped": "训练已终止", "success": "训练已完成", "failed": "训练失败"}
_sidebar_status.info("自动调优运行中" if autotune_active(st.session_state) else
                     _status_labels.get(st.session_state.get("train_status"), "就绪 · 等待启动"))


@st.fragment(run_every=2 if (
    st.session_state.get("train_status") == "running"
    or st.session_state.get("_pipeline_running", False)
    or st.session_state.get("shutdown_deadline") is not None
) else None)
def _render_training_activity():
    if _refresh_training_status():
        # A single app rerun updates launch controls, sidebar status and timers.
        st.rerun()
    activity = st.empty()
    if (st.session_state.get("train_status") in ("running", "paused")
            or st.session_state.get("shutdown_deadline") is not None):
        with activity.container():
            # ── Training progress bar (prominent, top of page) ──
            if st.session_state.get("train_status") == "running":
                log_path = st.session_state.get("train_log_path")
                if log_path and os.path.exists(log_path):
                    with open(log_path, "r", encoding="utf-8") as f:
                        log = f.read()
                    progress = _training_progress_from_log(log)
                    if progress:
                        st.progress(progress['fraction'], text=f"Training — {progress['caption']}")
                    else:
                        st.info(_training_activity_from_log(log), icon=":material/hourglass_top:")
                else:
                    st.info("Training started...", icon=":material/hourglass_top:")
            elif st.session_state.get("train_status") == "paused":
                tt = st.session_state.get("train_type", "pretrain")
                cfg_local = build_config_dict()
                ckpt_prefix = _paused_resume_prefix(tt, cfg_local)
                st.warning(f"训练已暂停。点击「继续训练」恢复 {ckpt_prefix}。" if ckpt_prefix else "训练已暂停，当前模型未匹配到本轮续训断点。",
                           icon=":material/pause_circle:")

            # ── Auto-shutdown countdown ──
            if st.session_state.get("shutdown_deadline") is not None:
                _shutdown_remaining = int(st.session_state["shutdown_deadline"] - time.time())
                if _shutdown_remaining > 0:
                    st.warning(
                        f"训练已完成 — 系统将在约 {_shutdown_remaining} 秒后自动关机。"
                        "如需继续使用这台机器，请立即取消。",
                        icon=":material/power_settings_new:",
                    )
                    if st.button("取消自动关机", key="btn_cancel_shutdown", type="primary"):
                        _cancel_auto_shutdown()
                        st.rerun()
                else:
                    st.session_state.pop("shutdown_deadline", None)
                    st.rerun()

with _ui["activity"]:
    @st.fragment(run_every=2)
    def _render_native_training_activity():
        native_training_monitor.render(st, os.path.join(
            _checkpoints_dir(), 'native_cublas', 'training_run.json'),
            read_log=_read_training_log, render_charts=render_log_metrics_charts)

    _render_native_training_activity()
    _render_training_activity()


with _ui["diagram"]:
    # ── Main content (single column) ──

    # ═══ Architecture diagram ──
    architecture_title = (
        "RecurrsiveInstinct Architecture"
        if cfg.get("model_architecture") == "recurrsive_instinct"
        else "Architecture · 精度视图"
    )
    st.markdown(
        '<div style="font-size: 13px; font-weight: 600; letter-spacing: 0.8px; '
        'color: #94a3b8; text-transform: uppercase; margin-bottom: 8px;">'
        f"{architecture_title}</div>",
        unsafe_allow_html=True,
    )

    st.markdown(arch_diagram(cfg, precision_options()), unsafe_allow_html=True)

    # Additional architecture info
    int_size = cfg.get("intermediate_size", compute_intermediate_size(cfg["hidden_size"]))
    loop_badges = ""
    if cfg.get("model_architecture") == "recurrsive_instinct":
        physical_depth = (
            cfg.get("prelude_layers", 2)
            + cfg.get("recurrent_layers", 4)
            + cfg.get("coda_layers", 2)
        )
        effective_depth = (
            cfg.get("prelude_layers", 2)
            + cfg.get("loop_iters", 32) * cfg.get("recurrent_layers", 4)
            + cfg.get("coda_layers", 2)
        )
        loop_badges = (
            f'<span class="badge" style="background:#3b1f6e;">physical: {physical_depth}</span>'
            f'<span class="badge" style="background:#4a1d5e;">effective: {effective_depth}</span>'
            f'<span class="badge" style="background:#581c87;">'
            f'recurrence: {cfg.get("loop_iters", 32)} / BPTT: {cfg.get("mean_backprop_depth", 8)}</span>'
        )
    st.markdown(
        f'<div style="margin-top: 12px; display: flex; flex-wrap: wrap; gap: 8px;">'
        f'<span class="badge" style="background: #1e293b; border: 1px solid #334155; '
        f'background: none; -webkit-text-fill-color: #e2e8f0; color: #e2e8f0;">'
        f"FFN intermediate: {fmt_num(int_size)}</span>"
        f'<span class="badge" style="background: #1e293b; border: 1px solid #334155; '
        f'background: none; -webkit-text-fill-color: #e2e8f0; color: #e2e8f0;">'
        f"head_dim: {cfg['head_dim']}</span>"
        f'<span class="badge" style="background: #1e293b; border: 1px solid #334155; '
        f'background: none; -webkit-text-fill-color: #e2e8f0; color: #e2e8f0;">'
        f"max_pos: {cfg['max_position_embeddings']}</span>"
        f'<span class="badge" style="background: #1e293b; border: 1px solid #334155; '
        f'background: none; -webkit-text-fill-color: #e2e8f0; color: #e2e8f0;">'
        f"rope_theta: {cfg['rope_theta']:.0e}</span>"
        f'<span class="badge" style="background: #1e293b; border: 1px solid #334155; '
        f'background: none; -webkit-text-fill-color: #e2e8f0; color: #e2e8f0;">'
        f"rope: {(cfg.get('rope_scaling') or {}).get('type', 'native')}</span>"
        f"{loop_badges}"
        f"</div>",
        unsafe_allow_html=True,
    )


with _ui["breakdown"]:
    # ═══ Breakdown + JSON + Code ═══
    # ── Parameter Breakdown ──
    st.markdown(
        '<div class="section-title">Parameter Breakdown</div>',
        unsafe_allow_html=True,
    )

    table_data = []
    for name, info in breakdown.items():
        table_data.append(
            {
                "Component": name,
                "Params": fmt_num(info["value"]),
            }
        )
    st.dataframe(
        table_data,
        width="stretch",
        hide_index=True,
        column_config={
            "Component": st.column_config.TextColumn("Component", width="medium"),
            "Params": st.column_config.TextColumn("Parameters", width="small"),
        },
    )

    # Show percentage of total
    pct_rows = []
    for name, info in breakdown.items():
        if name in ("Total Params", "Active Total", "Layer Distribution"):
            continue
        val = info["value"]
        pct = (val / total_params * 100) if total_params > 0 else 0
        pct_rows.append(
            {
                "Component": name,
                "% of Total": f"{pct:.1f}%",
            }
        )
    st.dataframe(
        pct_rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Component": st.column_config.TextColumn("Component", width="medium"),
            "% of Total": st.column_config.TextColumn("% of Total", width="small"),
        },
    )


with _ui["export"]:
    # ── Config JSON ──
    st.markdown(
        '<div class="section-title">Config JSON</div>',
        unsafe_allow_html=True,
    )

    json_str = gen_config_json(cfg)
    st.download_button("下载模型配置 JSON", json_str, file_name="instinct_config.json", mime="application/json", key="btn_export_model")
    st.code(json_str, language="json", line_numbers=False)

    # ── Python Code ──
    st.markdown(
        '<div class="section-title">Python Code</div>',
        unsafe_allow_html=True,
    )

    py_code = gen_python_code(cfg)
    st.download_button("下载 Python 配置", py_code, file_name="instinct_config.py", mime="text/x-python", key="btn_export_python")
    with st.expander("查看 Python 配置代码"):
        st.code(py_code, language="python", line_numbers=False)


with _ui["monitor"]:
    # ── Training Log ──
    _auto_refresh_training_log = False
    _CHART_SVG = (
        '<svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" '
        'style="vertical-align:-1px;margin-right:5px;" aria-hidden="true">'
        '<rect x="1" y="9" width="3" height="6" rx="1"/>'
        '<rect x="6.5" y="5" width="3" height="10" rx="1"/>'
        '<rect x="12" y="1" width="3" height="14" rx="1"/>'
        "</svg>"
    )
    # Clear the controls slot explicitly when running transitions to a terminal state.
    _monitor_controls = st.empty()
    if st.session_state.get("train_status") == "running":
        with _monitor_controls.container():
            st.markdown(
                f'<div class="section-title">{_CHART_SVG}Training Monitor</div>',
                unsafe_allow_html=True,
            )
            _render_training_controls('_monitor')
            c1, c2, c3 = st.columns([1, 1, 1])
            with c1:
                _auto_refresh_training_log = _checkbox(
                    "Auto-refresh 2s", value=True, key="auto_refresh_log"
                )
            with c2:
                if st.button("Clear Log", key="btn_clear_train_log"):
                    log_path = st.session_state.get("train_log_path")
                    if log_path and os.path.exists(log_path):
                        open(log_path, "w").close()
                        st.rerun()
            with c3:
                current_log = st.session_state.get("train_log_path")
                st.caption(f"log: {os.path.basename(current_log) if current_log else '-'}")

    # Let each scheduled run finish so Streamlit can remove stale elements.
    @st.fragment(run_every=2 if _auto_refresh_training_log else None)
    def _render_training_log():
        current_log_path = st.session_state.get("train_log_path")
        current_content, current_metrics = _read_training_log(current_log_path)
        if st.session_state.get("train_status") == "running":
            log_path = st.session_state.get("train_log_path")
            if log_path and os.path.exists(log_path):
                log, metrics = current_content, current_metrics
                with st.expander("Raw Log", expanded=len(metrics) == 0, icon=":material/description:"):
                    st.code(log[-10000:] if len(log) > 10000 else log or "(empty)", language="text", line_numbers=False)
        elif st.session_state.get("train_status") == "paused":
            tt = st.session_state.get("train_type", "pretrain")
            cfg_local = build_config_dict()
            ckpt_prefix = _paused_resume_prefix(tt, cfg_local)
            st.warning(f"训练已暂停。可继续本轮断点 {ckpt_prefix}。" if ckpt_prefix else "训练已暂停，当前模型未匹配到本轮续训断点。",
                       icon=":material/pause_circle:")
            st.caption("暂停时已保存模型权重和完整续训状态。")
            if st.button(
                '继续训练', key='btn_resume_train_monitor', type='primary',
                disabled=_launch_disabled or ckpt_prefix is None,
                on_click=_request_resume, args=(tt, ckpt_prefix),
            ):
                # The monitor runs as a fragment; dispatch the shared launcher
                # on a full app run after the callback selects the saved run.
                st.rerun(scope='app')
        elif st.session_state.get("train_status") == "stopped":
            st.warning('训练已终止，未额外保存当前进度；已有检查点保留。')
        elif st.session_state.get("train_status") == "success":
            st.success("Training completed successfully")
            log_path = st.session_state.get("train_log_path")
            if log_path and os.path.exists(log_path):
                log = current_content
                with st.expander("Training Log", expanded=False, icon=":material/description:"):
                    st.code(log[-5000:] if len(log) > 5000 else log, language="text", line_numbers=False)
        elif st.session_state.get("train_status") == "failed":
            st.error("Training stopped or failed (see log below)")
            log_path = st.session_state.get("train_log_path")
            if log_path and os.path.exists(log_path):
                log = current_content
                if log.strip():
                    with st.expander("Error Log", expanded=True, icon=":material/description:"):
                        st.code(log[-5000:] if len(log) > 5000 else log, language="text", line_numbers=False)

        st.markdown("#### Current training")
        if current_log_path and os.path.exists(current_log_path):
            st.caption(os.path.basename(current_log_path))
            render_log_metrics_charts(current_metrics)
        else:
            st.info("No current training log is selected.")

    # History is discovered only on a full page run, outside the live fragment.
    # Unchanged files reuse their parsed snapshot across page interactions.
    trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trainer")
    logs_dir = os.path.join(trainer_dir, "logs")
    current_log_path = st.session_state.get("train_log_path")
    if not current_log_path or not os.path.exists(current_log_path):
        current_log_path = None

    log_candidates = []
    if os.path.isdir(logs_dir):
        log_candidates.extend(
            os.path.join(logs_dir, filename)
            for filename in os.listdir(logs_dir)
            if filename.endswith(".log")
        )
    legacy_log = os.path.join(trainer_dir, "train_output.log")
    if os.path.exists(legacy_log):
        log_candidates.append(legacy_log)

    current_log_key = (
        os.path.normcase(os.path.abspath(current_log_path)) if current_log_path else None
    )
    history_logs = sorted(
        (
            path for path in log_candidates
            if os.path.normcase(os.path.abspath(path)) != current_log_key
        ),
        key=os.path.getmtime,
        reverse=True,
    )

    # Failed/compile-only logs have no Epoch metrics and should not occupy the one
    # historical comparison slot.
    history_data = {}
    for history_path in history_logs:
        history_content, history_metrics = _read_training_log(history_path)
        if history_metrics:
            history_data[history_path] = (history_content, history_metrics)

    if history_data or current_log_path:
        st.markdown(
            f'<div class="section-title">{_CHART_SVG}Training Data</div>',
            unsafe_allow_html=True,
        )
        history_column, current_column = st.columns(2)

        with history_column:
            st.markdown("#### Historical log")
            if history_data:
                if st.session_state.get("history_log_select") not in history_data:
                    st.session_state.history_log_select = next(iter(history_data))
                selected_history = _selectbox(
                    "Compare against",
                    list(history_data),
                    format_func=os.path.basename,
                    key="history_log_select",
                )
                historical_content, historical_metrics = history_data[selected_history]
                st.caption(os.path.basename(selected_history))
                render_log_metrics_charts(historical_metrics)
                with st.expander("Historical raw log", expanded=False, icon=":material/description:"):
                    st.code(
                        historical_content[-5000:] if len(historical_content) > 5000 else historical_content,
                        language="text", line_numbers=False,
                    )
            else:
                st.info("No earlier log with training metrics is available.")

        with current_column:
            _render_training_log()
    else:
        _render_training_log()


# Footer
st.markdown(
'<div style="margin-top: 24px; font-size: 11px; color: #475569; '
'text-align: center; border-top: 1px solid #1e293b; padding-top: 12px;">'
"Instinct Config WebUI &mdash; standalone, no model weights required"
"</div>",
unsafe_allow_html=True,
)

# 每次交互后持久化面板参数（widget 变更触发 rerun，此时 session_state 即当前值）
_trainer_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trainer")
if "_template_save" in st.session_state:
    _save_name, _overwrite = st.session_state.pop("_template_save")
    try:
        _saved_name = save_template(_save_name, st.session_state, overwrite=_overwrite)
        st.session_state.config_template = _saved_name
        st.session_state.pop("_template_select", None)
        st.session_state._template_notice = f"已保存完整配置：{_saved_name}"
        _persist_panel_state(_trainer_dir)
        st.rerun()
    except (OSError, ValueError) as exc:
        with st.sidebar:
            st.error(f"无法保存模板：{exc}")
_persist_panel_state(_trainer_dir)

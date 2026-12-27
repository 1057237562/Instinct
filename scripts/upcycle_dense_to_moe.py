"""Upcycle an Instinct Dense checkpoint into a Selective Shared + Zero-Init MoE (or Matched Dense Control).

Supports both the planned 8-layer selective MoE pilot (``--mode moe``,
default layers ``8,11,14,17,20,23,26,29``, 8 experts × width 512, top-2) and the
matched always-on dense residual control (``--mode dense_control``, same 8 layers,
single 1,024-wide residual from the exact same first two channel groups):
  - Untouched layers retain exact Dense keys (``mlp.{gate,up,down}_proj.weight``).
  - Converted layers preserve the full trained Dense MLP bit-for-bit in
    ``mlp.shared_expert.{gate,up,down}_proj.weight``.
  - ``--expert_init disjoint_perm_zero`` (default): per converted layer, takes a
    seeded permutation of the parent Dense FFN channels (e.g. 5,504), partitions
    into ``num_experts`` disjoint groups of ``moe_intermediate_size`` (e.g. 8×512
    = 4,096 ≤ 5,504, zero overlap, zero noise), copies those exact row indices
    into ``experts.{e}.{gate,up}_proj``, and sets ``experts.{e}.down_proj = 0``.
  - ``--mode dense_control`` uses the exact same per-layer seeded permutation and
    takes the first ``num_experts_per_tok`` groups (2×512 = 1,024) into
    ``mlp.residual_expert.{gate,up}_proj`` with ``mlp.residual_expert.down_proj = 0``.
  - Guarantees exact Step-0 zero-drift logit parity (rejects NaN/Inf or drift > 1e-5)
    under the actual output config, and asserts exact parameter & trainable budgets.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import datasets  # noqa: F401  # Windows pyarrow/torch DLL import order
import torch

from model.model_instinct import InstinctConfig, InstinctForCausalLM
from scripts.convert_cublas_checkpoint import (
    _atomic_torch_save,
    _sanitize_pytorch_config,
    clean_name,
    load_npz_weights,
    pth_to_npz,
)

DEFAULT_PILOT_LAYERS = (8, 11, 14, 17, 20, 23, 26, 29)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_layer_indices(spec: str | None, num_layers: int) -> list[int]:
    if spec is None or not spec.strip():
        return [i for i in DEFAULT_PILOT_LAYERS if i < num_layers]
    if spec.strip().lower() == "all":
        return list(range(num_layers))
    out = sorted({int(x.strip()) for x in spec.split(",") if x.strip()})
    if not out or any(i < 0 or i >= num_layers for i in out):
        raise ValueError(f"Invalid layer indices {spec!r} for num_layers={num_layers}")
    return out


def _load_dense_source(
    input_path: Path, config_path: Path | None
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if input_path.suffix == ".npz":
        state, cfg = load_npz_weights(str(input_path), dtype="auto")
    else:
        raw = torch.load(input_path, map_location="cpu", weights_only=True)
        cfg = None
        if isinstance(raw, dict) and isinstance(raw.get("config"), dict):
            cfg = dict(raw["config"])
        if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
            raw = raw["model"]
        elif isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
            raw = raw["state_dict"]
        state = {clean_name(k): v.detach().cpu() for k, v in raw.items() if isinstance(v, torch.Tensor)}
    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    elif cfg is None:
        sidecar = input_path.with_suffix(".json")
        if not sidecar.exists():
            raise FileNotFoundError(f"Missing config JSON sidecar {sidecar}; pass --config_path")
        cfg = json.loads(sidecar.read_text(encoding="utf-8"))
    return state, dict(cfg)


def canonicalize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a clean Instinct/native-compatible config dict without stale native keys."""
    cleaned = _sanitize_pytorch_config(dict(cfg)) or {}
    return cleaned


def upcycle_state_dict(
    dense_state: dict[str, torch.Tensor],
    dense_cfg: dict[str, Any],
    *,
    mode: str = "moe",
    moe_layer_indices: list[int] | None = None,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 512,
    shared_intermediate_size: int | None = None,
    router_aux_loss_coef: float = 0.0,
    norm_topk_prob: bool = True,
    max_position_embeddings: int | None = None,
    expert_init: str = "disjoint_perm_zero",
    router_init_std: float = 0.02,
    expert_noise_std: float = 0.0,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build a Selective Shared + Zero-Init MoE (or Matched Dense Control) state_dict & config."""
    if mode not in ("moe", "dense_control"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'moe' or 'dense_control'")
    if dense_cfg.get("use_moe", False):
        raise ValueError("Input checkpoint is already a MoE model (use_moe=True)")
    if dense_cfg.get("residual_ffn_intermediate_size", 0):
        raise ValueError("Input checkpoint already has residual_ffn_intermediate_size > 0")
    if expert_init not in ("disjoint_perm_zero", "sliced_zero", "random_zero"):
        raise ValueError(f"Unsupported expert_init: {expert_init}")
    if num_experts < 2 or num_experts_per_tok < 1 or num_experts_per_tok > num_experts:
        raise ValueError("Invalid num_experts / num_experts_per_tok")

    hidden_size = int(dense_cfg["hidden_size"])
    num_layers = int(dense_cfg["num_hidden_layers"])
    parent_inter = int(dense_cfg["intermediate_size"])
    shared_dim = parent_inter if shared_intermediate_size is None else int(shared_intermediate_size)
    if shared_dim != parent_inter:
        raise ValueError(
            f"shared_intermediate_size ({shared_dim}) must match parent intermediate_size ({parent_inter}) "
            "for exact zero-drift shared-expert upcycling"
        )

    if moe_layer_indices is None:
        target_layers = list(range(num_layers))
    else:
        target_layers = sorted({int(i) for i in moe_layer_indices})
        if not target_layers or any(i < 0 or i >= num_layers for i in target_layers):
            raise ValueError(f"Invalid moe_layer_indices {moe_layer_indices} for num_layers={num_layers}")
    target_set = set(target_layers)

    if expert_init == "disjoint_perm_zero":
        needed = num_experts * moe_intermediate_size
        if needed > parent_inter:
            raise ValueError(
                f"disjoint_perm_zero requires num_experts * moe_intermediate_size ({needed}) "
                f"<= parent intermediate_size ({parent_inter})"
            )

    out_cfg = canonicalize_config(dense_cfg)
    out_cfg["model_architecture"] = "standard"
    out_cfg["use_grad_checkpoint"] = 2
    if max_position_embeddings is not None:
        out_cfg["max_position_embeddings"] = int(max_position_embeddings)

    if mode == "moe":
        out_cfg["use_moe"] = True
        out_cfg["num_experts"] = int(num_experts)
        out_cfg["num_experts_per_tok"] = int(num_experts_per_tok)
        out_cfg["moe_intermediate_size"] = int(moe_intermediate_size)
        out_cfg["shared_intermediate_size"] = int(shared_dim)
        out_cfg["moe_layer_indices"] = None if len(target_layers) == num_layers else list(target_layers)
        out_cfg["residual_ffn_intermediate_size"] = 0
        out_cfg["residual_ffn_layer_indices"] = None
        out_cfg["norm_topk_prob"] = bool(norm_topk_prob)
        out_cfg["router_aux_loss_coef"] = float(router_aux_loss_coef)
    else:
        res_width = int(num_experts_per_tok) * int(moe_intermediate_size)
        out_cfg["use_moe"] = False
        out_cfg["shared_intermediate_size"] = int(shared_dim)
        out_cfg["moe_layer_indices"] = None
        out_cfg["residual_ffn_intermediate_size"] = res_width
        out_cfg["residual_ffn_layer_indices"] = None if len(target_layers) == num_layers else list(target_layers)
        out_cfg["router_aux_loss_coef"] = 0.0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    out_state: dict[str, torch.Tensor] = {}
    mlp_suffixes = (".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight")

    # Copy all non-converted tensors verbatim (including untouched Dense layer MLPs!).
    for k, v in dense_state.items():
        if k.endswith(("freqs_cos", "freqs_sin")):
            continue
        skip = False
        if k.startswith("model.layers.") and any(k.endswith(sfx) for sfx in mlp_suffixes):
            try:
                li = int(k.split(".")[2])
            except (IndexError, ValueError):
                li = -1
            if li in target_set:
                skip = True
        if not skip:
            out_state[k] = v.clone()

    stride = max(1, parent_inter // num_experts)

    for layer_idx in target_layers:
        prefix = f"model.layers.{layer_idx}.mlp."
        g_parent = dense_state[prefix + "gate_proj.weight"]
        u_parent = dense_state[prefix + "up_proj.weight"]
        d_parent = dense_state[prefix + "down_proj.weight"]
        target_dtype = g_parent.dtype

        if g_parent.shape != (parent_inter, hidden_size):
            raise ValueError(f"Layer {layer_idx} gate_proj shape {tuple(g_parent.shape)} != ({parent_inter}, {hidden_size})")
        if u_parent.shape != (parent_inter, hidden_size):
            raise ValueError(f"Layer {layer_idx} up_proj shape {tuple(u_parent.shape)} != ({parent_inter}, {hidden_size})")
        if d_parent.shape != (hidden_size, parent_inter):
            raise ValueError(f"Layer {layer_idx} down_proj shape {tuple(d_parent.shape)} != ({hidden_size}, {parent_inter})")

        # Shared expert = bit-for-bit copy of parent Dense MLP.
        out_state[prefix + "shared_expert.gate_proj.weight"] = g_parent.clone()
        out_state[prefix + "shared_expert.up_proj.weight"] = u_parent.clone()
        out_state[prefix + "shared_expert.down_proj.weight"] = d_parent.clone()

        # Draw per-layer channel permutation with a layer-indexed generator so
        # 'moe' and 'dense_control' receive the exact same channel groups on every layer!
        if expert_init == "disjoint_perm_zero":
            perm_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(layer_idx))
            perm = torch.randperm(parent_inter, generator=perm_gen)
        else:
            perm = None

        if mode == "dense_control":
            res_width = int(num_experts_per_tok) * int(moe_intermediate_size)
            if expert_init == "disjoint_perm_zero":
                idx = perm[:res_width]
                rg = g_parent.index_select(0, idx).clone()
                ru = u_parent.index_select(0, idx).clone()
            elif expert_init == "sliced_zero":
                idx = torch.tensor([j % parent_inter for j in range(res_width)], dtype=torch.long)
                rg = g_parent.index_select(0, idx).clone()
                ru = u_parent.index_select(0, idx).clone()
            else:
                rg = torch.empty((res_width, hidden_size), dtype=torch.float32).normal_(0.0, 0.02, generator=gen).to(target_dtype)
                ru = torch.empty((res_width, hidden_size), dtype=torch.float32).normal_(0.0, 0.02, generator=gen).to(target_dtype)
            rd = torch.zeros((hidden_size, res_width), dtype=target_dtype)
            out_state[prefix + "residual_expert.gate_proj.weight"] = rg.contiguous()
            out_state[prefix + "residual_expert.up_proj.weight"] = ru.contiguous()
            out_state[prefix + "residual_expert.down_proj.weight"] = rd
            continue

        # Router gate in FP32 (small nonzero normal init -> balanced initial routing).
        router_w = torch.empty((num_experts, hidden_size), dtype=torch.float32)
        router_w.normal_(mean=0.0, std=float(router_init_std), generator=gen)
        out_state[prefix + "gate.weight"] = router_w

        g_f32 = g_parent.float()
        u_f32 = u_parent.float()
        g_std = float(g_f32.std().item()) or 0.02
        u_std = float(u_f32.std().item()) or 0.02

        for e_idx in range(num_experts):
            ep = f"{prefix}experts.{e_idx}."
            if expert_init == "disjoint_perm_zero":
                start = e_idx * moe_intermediate_size
                idx = perm[start : start + moe_intermediate_size]
                eg = g_parent.index_select(0, idx).clone()
                eu = u_parent.index_select(0, idx).clone()
                if expert_noise_std > 0.0:
                    eg = (eg.float() + torch.empty_like(eg, dtype=torch.float32).normal_(0.0, expert_noise_std * g_std, generator=gen)).to(target_dtype)
                    eu = (eu.float() + torch.empty_like(eu, dtype=torch.float32).normal_(0.0, expert_noise_std * u_std, generator=gen)).to(target_dtype)
            elif expert_init == "sliced_zero":
                idx = torch.tensor(
                    [(e_idx * stride + j) % parent_inter for j in range(moe_intermediate_size)],
                    dtype=torch.long,
                )
                eg = g_f32.index_select(0, idx)
                eu = u_f32.index_select(0, idx)
                if expert_noise_std > 0.0:
                    eg = eg + torch.empty_like(eg).normal_(0.0, expert_noise_std * g_std, generator=gen)
                    eu = eu + torch.empty_like(eu).normal_(0.0, expert_noise_std * u_std, generator=gen)
                eg = eg.to(dtype=target_dtype)
                eu = eu.to(dtype=target_dtype)
            else:
                eg = torch.empty((moe_intermediate_size, hidden_size), dtype=torch.float32).normal_(0.0, 0.02, generator=gen).to(target_dtype)
                eu = torch.empty((moe_intermediate_size, hidden_size), dtype=torch.float32).normal_(0.0, 0.02, generator=gen).to(target_dtype)
            ed = torch.zeros((hidden_size, moe_intermediate_size), dtype=target_dtype)
            out_state[ep + "gate_proj.weight"] = eg.contiguous()
            out_state[ep + "up_proj.weight"] = eu.contiguous()
            out_state[ep + "down_proj.weight"] = ed

    return out_state, out_cfg


@torch.no_grad()
def verify_zero_drift_parity(
    dense_state: dict[str, torch.Tensor],
    dense_cfg: dict[str, Any],
    out_state: dict[str, torch.Tensor],
    out_cfg: dict[str, Any],
    *,
    seq_len: int = 16,
    seed: int = 1234,
) -> float:
    """Verify Step-0 logits match between parent Dense and upcycled model using actual output config."""
    d_cfg_clean = canonicalize_config(dense_cfg)
    d_cfg_clean["use_grad_checkpoint"] = 0
    m_cfg_clean = canonicalize_config(out_cfg)
    m_cfg_clean["use_grad_checkpoint"] = 0

    dense_model = InstinctForCausalLM(InstinctConfig(**d_cfg_clean)).eval()
    missing_d, unexpected_d = dense_model.load_state_dict(dense_state, strict=False)
    bad_d = [k for k in missing_d if not k.endswith(("freqs_cos", "freqs_sin"))]
    if bad_d or unexpected_d:
        raise RuntimeError(f"Dense load mismatch: missing={bad_d}, unexpected={unexpected_d}")
    dense_model.float()

    moe_model = InstinctForCausalLM(InstinctConfig(**m_cfg_clean)).eval()
    missing_m, unexpected_m = moe_model.load_state_dict(out_state, strict=False)
    bad_m = [k for k in missing_m if not k.endswith(("freqs_cos", "freqs_sin"))]
    if bad_m or unexpected_m:
        raise RuntimeError(f"Upcycled load mismatch: missing={bad_m}, unexpected={unexpected_m}")
    moe_model.float()

    g = torch.Generator(device="cpu").manual_seed(seed)
    vocab = int(dense_cfg["vocab_size"])
    ids = torch.randint(0, vocab, (2, seq_len), generator=g)

    out_d = dense_model(ids).logits
    out_m = moe_model(ids).logits
    if not (torch.isfinite(out_d).all() and torch.isfinite(out_m).all()):
        raise RuntimeError("Non-finite logits encountered during Step-0 parity verification")
    max_diff = float((out_d - out_m).abs().max().item())
    if not math.isfinite(max_diff):
        raise RuntimeError(f"Non-finite max_diff={max_diff}")
    return max_diff


def count_params(cfg: dict[str, Any], state: dict[str, torch.Tensor]) -> dict[str, int]:
    total = sum(
        v.numel()
        for k, v in state.items()
        if k != "lm_head.weight" or not cfg.get("tie_word_embeddings", True)
    )
    embed = state["model.embed_tokens.weight"].numel()
    non_embed = total - embed
    if cfg.get("use_moe"):
        moe_layers = cfg.get("moe_layer_indices")
        n_moe_layers = int(cfg["num_hidden_layers"]) if moe_layers is None else len(moe_layers)
        h = int(cfg["hidden_size"])
        e_tot = int(cfg["num_experts"])
        e_act = int(cfg["num_experts_per_tok"])
        e_dim = int(cfg["moe_intermediate_size"])
        inactive_routed = n_moe_layers * (e_tot - e_act) * 3 * h * e_dim
        active = total - inactive_routed
        active_non_embed = non_embed - inactive_routed
        pilot_trainable = n_moe_layers * (e_tot * h * e_dim + e_tot * h)
    elif int(cfg.get("residual_ffn_intermediate_size", 0) or 0) > 0:
        res_layers = cfg.get("residual_ffn_layer_indices")
        n_res_layers = int(cfg["num_hidden_layers"]) if res_layers is None else len(res_layers)
        h = int(cfg["hidden_size"])
        r_dim = int(cfg["residual_ffn_intermediate_size"])
        active = total
        active_non_embed = non_embed
        pilot_trainable = n_res_layers * h * r_dim
    else:
        active = total
        active_non_embed = non_embed
        pilot_trainable = 0
    return {
        "total": total,
        "non_embed": non_embed,
        "active": active,
        "active_non_embed": active_non_embed,
        "pilot_trainable": pilot_trainable,
    }


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", "-i", required=True, help="Parent Dense checkpoint (.pth or .npz)")
    p.add_argument("--config_path", default=None, help="Optional parent Dense JSON config")
    p.add_argument("--output_pth", required=True, help="Output .pth path (writes matching .json sidecar)")
    p.add_argument("--output_npz", default=None, help="Optional output native cuBLAS .npz path")
    p.add_argument("--mode", choices=("moe", "dense_control"), default="moe")
    p.add_argument(
        "--moe_layers",
        default="8,11,14,17,20,23,26,29",
        help="Comma-separated layer indices to convert, or 'all' (default: 8,11,14,17,20,23,26,29)",
    )
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--num_experts_per_tok", type=int, default=2)
    p.add_argument("--moe_intermediate_size", type=int, default=512)
    p.add_argument("--shared_intermediate_size", type=int, default=None)
    p.add_argument("--router_aux_loss_coef", type=float, default=0.0)
    p.add_argument("--max_position_embeddings", type=int, default=None, help="Omit to preserve parent context length")
    p.add_argument("--expert_init", choices=("disjoint_perm_zero", "sliced_zero", "random_zero"), default="disjoint_perm_zero")
    p.add_argument("--router_init_std", type=float, default=0.02)
    p.add_argument("--expert_noise_std", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify_parity", type=int, choices=(0, 1), default=1)
    p.add_argument("--expected_total_params", type=int, default=None)
    p.add_argument("--expected_active_params", type=int, default=None)
    p.add_argument("--expected_pilot_trainable", type=int, default=None)
    args = p.parse_args()

    in_path = Path(args.input)
    cfg_path = Path(args.config_path) if args.config_path else None
    out_pth = Path(args.output_pth)
    out_json = out_pth.with_suffix(".json")

    print(f"[Upcycle] Loading Dense parent: {in_path}", flush=True)
    dense_state, dense_cfg = _load_dense_source(in_path, cfg_path)
    parent_counts = count_params(dense_cfg, dense_state)
    layer_indices = parse_layer_indices(args.moe_layers, int(dense_cfg["num_hidden_layers"]))

    out_state, out_cfg = upcycle_state_dict(
        dense_state,
        dense_cfg,
        mode=args.mode,
        moe_layer_indices=layer_indices,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        moe_intermediate_size=args.moe_intermediate_size,
        shared_intermediate_size=args.shared_intermediate_size,
        router_aux_loss_coef=args.router_aux_loss_coef,
        max_position_embeddings=args.max_position_embeddings,
        expert_init=args.expert_init,
        router_init_std=args.router_init_std,
        expert_noise_std=args.expert_noise_std,
        seed=args.seed,
    )
    out_counts = count_params(out_cfg, out_state)

    if args.expected_total_params is not None and out_counts["total"] != args.expected_total_params:
        raise RuntimeError(f"Total params {out_counts['total']} != expected {args.expected_total_params}")
    if args.expected_active_params is not None and out_counts["active"] != args.expected_active_params:
        raise RuntimeError(f"Active params {out_counts['active']} != expected {args.expected_active_params}")
    if args.expected_pilot_trainable is not None and out_counts["pilot_trainable"] != args.expected_pilot_trainable:
        raise RuntimeError(f"Pilot trainable {out_counts['pilot_trainable']} != expected {args.expected_pilot_trainable}")

    max_diff = None
    if args.verify_parity:
        max_diff = verify_zero_drift_parity(dense_state, dense_cfg, out_state, out_cfg)
        print(f"[Upcycle] Step-0 Zero-Drift Logit Parity: max|Upcycled - Dense| = {max_diff:.3e}", flush=True)
        if not math.isfinite(max_diff) or max_diff > 1e-5:
            raise RuntimeError(f"Zero-drift parity check failed: max_diff={max_diff}")

    out_pth.parent.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(out_pth, out_state)
    out_json.write_text(json.dumps(out_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    pth_sha = _sha256(out_pth)

    npz_sha = None
    if args.output_npz:
        out_npz = Path(args.output_npz)
        pth_to_npz(str(out_pth), str(out_npz), config_path=str(out_json), dtype="auto")
        npz_sha = _sha256(out_npz)

    summary = {
        "mode": args.mode,
        "parent_path": str(in_path),
        "converted_layers": layer_indices,
        "parent_params": parent_counts,
        "output_params": out_counts,
        "config": {
            "use_moe": out_cfg.get("use_moe", False),
            "moe_layer_indices": out_cfg.get("moe_layer_indices"),
            "residual_ffn_intermediate_size": out_cfg.get("residual_ffn_intermediate_size", 0),
            "residual_ffn_layer_indices": out_cfg.get("residual_ffn_layer_indices"),
            "num_experts": out_cfg.get("num_experts"),
            "num_experts_per_tok": out_cfg.get("num_experts_per_tok"),
            "moe_intermediate_size": out_cfg.get("moe_intermediate_size"),
            "shared_intermediate_size": out_cfg.get("shared_intermediate_size"),
            "router_aux_loss_coef": out_cfg.get("router_aux_loss_coef"),
            "max_position_embeddings": out_cfg.get("max_position_embeddings"),
            "expert_init": args.expert_init,
            "seed": args.seed,
        },
        "step0_max_logit_diff": max_diff,
        "output_pth": str(out_pth),
        "output_pth_sha256": pth_sha,
        "output_json": str(out_json),
        "output_npz": args.output_npz,
        "output_npz_sha256": npz_sha,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

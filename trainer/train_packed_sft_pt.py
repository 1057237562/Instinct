"""Pure-PyTorch Packed Arrow SFT trainer for Instinct Dense, Dense-Residual Control, and Selective Shared-MoE.

Audit-hardened features:
  - Unified named trainability policies (``trainer.moe_trainability``):
    ``full``, ``moe_pilot_down_only``, ``moe_pilot_down_and_router``,
    ``dense_control_down_only``, ``routed_all``.
  - Delayed router activation (``--router_warmup_steps``): freezes routers and
    disables load-balancing aux loss during initial down-only steps, then
    activates routers at independent ``--router_lr`` with persisted phase state.
  - Zero weight decay on newly zero-initialized down projections & routers.
  - Versioned FP32 CPU master weight updates (``p.copy_(mp)`` under ``no_grad``)
    so PyTorch version counters always increment.
  - True low-VRAM chunked shifted CE: detaches hidden state and backpropagates
    one vocab chunk at a time (constant ~chunk_size * vocab * 4B peak VRAM).
  - Exact supervised-token weighting across accumulation microbatches and
    partial-tail flushing (zero dropped blocks, rejects empty runs).
  - Fail-closed resume validating dataset fingerprint, batch geometry, policy,
    router warmup, strict model state, RNG states, cursor, and named masters.
  - Save-before-unlink verified pause (reopens saved pair before acknowledging
    ``.pause_request`` and exiting with code 42).
  - Per-layer non-padding router load accumulation and dead/2x-uniform diagnostics.
"""
from __future__ import annotations

import os
import sys

__package__ = "trainer"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import trainer.compile_cache  # noqa: F401
os.environ.setdefault(
    "HF_HOME",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache", "huggingface"),
)
import datasets  # noqa: F401  # Windows pyarrow/torch DLL import order

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from model.dense_cublas.data import Tokenizer as NativeTokenizer
from model.dense_cublas.sft_data import PackedSFT
from model.model_instinct import InstinctConfig, InstinctForCausalLM, MOEFeedForward
from trainer.moe_trainability import (
    TRAIN_POLICIES,
    apply_train_policy,
    build_policy_param_groups,
)


def _atomic_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _save_weights_and_config(model: InstinctForCausalLM, out_pth: Path) -> str:
    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.endswith(("freqs_cos", "freqs_sin"))
    }
    _atomic_save(out_pth, state)
    cfg = model.config.to_dict()
    out_pth.with_suffix(".json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return _sha256_file(out_pth)


def _load_state_dict_strict(model: InstinctForCausalLM, state: dict[str, torch.Tensor], *, label: str) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.endswith(("freqs_cos", "freqs_sin"))]
    if bad_missing or unexpected:
        raise RuntimeError(f"[{label}] Strict weight mismatch: missing={bad_missing[:8]}, unexpected={unexpected[:8]}")


def _chunked_shifted_ce_backward(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_weight: torch.Tensor,
    *,
    denom_tokens: float,
    chunk_size: int = 2048,
    z_loss_coef: float = 0.0,
) -> tuple[float, int, torch.Tensor | None]:
    """Low-VRAM chunked shifted CE that frees each vocab chunk immediately after backward.

    Returns ``(ce_sum_value, valid_count, d_hidden)`` where ``d_hidden`` is the exact
    gradient w.r.t. ``hidden`` (for ``loss = ce_sum / denom_tokens``). If
    ``lm_weight.requires_grad`` is True, its gradient is accumulated directly in-place.
    """
    h_shift = hidden[:, :-1, :]
    y_shift = labels[:, 1:]
    flat_y = y_shift.reshape(-1)
    valid_mask = flat_y != -100
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0 or denom_tokens <= 0.0:
        return 0.0, 0, None

    h_det = h_shift.detach().reshape(-1, h_shift.shape[-1])
    h_valid_src = h_det[valid_mask]
    y_valid = flat_y[valid_mask]
    d_h_valid = torch.zeros_like(h_valid_src)

    ce_sum_val = 0.0
    inv_denom = 1.0 / float(denom_tokens)
    n = h_valid_src.shape[0]
    w_needs_grad = bool(lm_weight.requires_grad)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        hc = h_valid_src[start:end].detach().requires_grad_(True)
        yc = y_valid[start:end]
        w_use = lm_weight if w_needs_grad else lm_weight.detach()
        w_cast = w_use.to(dtype=hc.dtype) if w_use.dtype != hc.dtype else w_use
        logits = F.linear(hc, w_cast).float()
        ce_chunk = F.cross_entropy(logits, yc, reduction="sum")
        ce_sum_val += float(ce_chunk.detach().item())
        loss_chunk = ce_chunk
        if z_loss_coef > 0.0:
            lse = torch.logsumexp(logits, dim=-1)
            loss_chunk = loss_chunk + float(z_loss_coef) * (lse * lse).sum()
        (loss_chunk * inv_denom).backward()
        if hc.grad is not None:
            d_h_valid[start:end] = hc.grad.detach()
        del hc, yc, logits, ce_chunk, loss_chunk

    d_shift = torch.zeros_like(h_shift)
    d_shift_flat = d_shift.reshape(-1, hidden.shape[-1])
    d_shift_flat[valid_mask] = d_h_valid
    d_hidden = torch.zeros_like(hidden)
    d_hidden[:, :-1, :] = d_shift
    return ce_sum_val, valid_count, d_hidden


def _cosine_lr(
    step: int,
    total_steps: int,
    *,
    max_lr: float,
    warmup_ratio: float,
    init_ratio: float,
    min_ratio: float,
) -> float:
    total_steps = max(1, int(total_steps))
    warmup_steps = int(round(total_steps * warmup_ratio))
    if warmup_steps > 0 and step < warmup_steps:
        frac = float(step + 1) / float(warmup_steps)
        return max_lr * (init_ratio + (1.0 - init_ratio) * frac)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return max_lr * (min_ratio + (1.0 - min_ratio) * cos_val)


def _set_optimizer_lrs(optimizer: Any, base_lr: float) -> None:
    for pg in optimizer.param_groups:
        mult = float(pg.get("lr_mult", 1.0))
        pg["lr"] = base_lr * mult


class FP32MasterPolicyAdamW:
    """FP32 master weights (CPU or CUDA) + AdamW supporting train_policy, dynamic router activation, and versioned writes."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        router_lr: float | None = None,
        routed_lr_scale: float = 1.0,
        zero_decay_adapter_down: bool = True,
        cpu_threads: int = 32,
        include_param_names: set[str] | None = None,
        master_device: str = "cpu",
    ) -> None:
        self._pairs: list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]] = []
        master_named: list[tuple[str, torch.nn.Parameter]] = []
        self.master_device = str(master_device)
        use_cuda_master = (self.master_device == "cuda") and torch.cuda.is_available()
        for name, p in model.named_parameters():
            keep = (name in include_param_names) if include_param_names is not None else p.requires_grad
            if not keep:
                continue
            target_dev = p.device if use_cuda_master else torch.device("cpu")
            mp = torch.nn.Parameter(
                p.detach().to(device=target_dev, dtype=torch.float32).contiguous(),
                requires_grad=True,
            )
            self._pairs.append((name, p, mp))
            master_named.append((name, mp))
        self.cpu_threads = max(1, min(int(cpu_threads), os.cpu_count() or 1))
        self._use_cuda_master = use_cuda_master
        groups = build_policy_param_groups(
            master_named,
            base_lr=lr,
            weight_decay=weight_decay,
            router_lr=router_lr,
            routed_lr_scale=routed_lr_scale,
            zero_decay_adapter_down=zero_decay_adapter_down,
        )
        adam_kwargs: dict[str, Any] = {"lr": lr, "betas": betas, "eps": 1e-8}
        if use_cuda_master:
            adam_kwargs["fused"] = True
        self.inner_opt = torch.optim.AdamW(groups, **adam_kwargs)

    @property
    def param_groups(self):
        return self.inner_opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p, _ in self._pairs:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.inner_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def sync_model_from_master(self, *, only_trainable: bool = False) -> None:
        """Versioned copy of FP32 masters into live params (increments PyTorch _version)."""
        for _, p, mp in self._pairs:
            if only_trainable and not p.requires_grad:
                continue
            p.copy_(mp)

    @torch.no_grad()
    def step(self) -> None:
        has_grad = False
        active_pairs = []
        for name, p, mp in self._pairs:
            if p.requires_grad and p.grad is not None:
                mp.grad = p.grad.detach().to(device=mp.device, dtype=torch.float32)
                p.grad = None
                has_grad = True
                active_pairs.append((name, p, mp))
            else:
                mp.grad = None
        if not has_grad:
            return
        if self._use_cuda_master:
            try:
                self.inner_opt.step()
            finally:
                for _, _, mp in self._pairs:
                    mp.grad = None
        else:
            prev = torch.get_num_threads()
            if self.cpu_threads > prev:
                torch.set_num_threads(self.cpu_threads)
            try:
                self.inner_opt.step()
            finally:
                if self.cpu_threads > prev:
                    torch.set_num_threads(prev)
                for _, _, mp in self._pairs:
                    mp.grad = None
        # Only sync trainable params so frozen params (e.g. warmup-frozen routers)
        # never receive even weight-decay drift.
        for _, p, mp in active_pairs:
            p.copy_(mp)

    def state_dict(self) -> dict[str, Any]:
        inner_sd = self.inner_opt.state_dict()
        # Move optimizer state tensors to CPU for portable, device-agnostic resume checkpoints.
        cpu_state = {}
        for k, v in inner_sd.get("state", {}).items():
            cpu_state[k] = {
                sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv)
                for sk, sv in v.items()
            }
        inner_sd = {"state": cpu_state, "param_groups": inner_sd.get("param_groups", [])}
        return {
            "fp32_master_weights": True,
            "inner_opt": inner_sd,
            "master_weights": {n: mp.detach().cpu().clone() for n, _, mp in self._pairs},
            "param_names": [n for n, _, _ in self._pairs],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        mw = state.get("master_weights", {})
        expected = set(state.get("param_names", []))
        actual = {n for n, _, _ in self._pairs}
        if expected and expected != actual:
            raise RuntimeError(f"Master weight parameter set mismatch on resume: {len(expected)} vs {len(actual)}")
        for n, _, mp in self._pairs:
            if n not in mw:
                raise RuntimeError(f"Missing master weight {n!r} in resume checkpoint")
            mp.copy_(mw[n].to(device=mp.device, dtype=torch.float32))
        self.inner_opt.load_state_dict(state["inner_opt"])
        self.sync_model_from_master(only_trainable=False)


class RouterWindowTracker:
    """Accumulate per-layer valid-token expert assignment counts over a logging window."""

    def __init__(self, model: InstinctForCausalLM) -> None:
        self.layers: list[tuple[int, MOEFeedForward]] = [
            (idx, layer.mlp)
            for idx, layer in enumerate(model.model.layers)
            if isinstance(layer.mlp, MOEFeedForward)
        ]
        self.reset()

    def reset(self) -> None:
        self.counts: dict[int, torch.Tensor | None] = {idx: None for idx, _ in self.layers}
        self.valid_tokens: dict[int, int] = {idx: 0 for idx, _ in self.layers}

    def update(self) -> None:
        for idx, mlp in self.layers:
            if mlp.router_load_counts is not None and mlp.router_valid_tokens > 0:
                c = mlp.router_load_counts.detach().float().cpu()
                self.counts[idx] = c if self.counts[idx] is None else (self.counts[idx] + c)
                self.valid_tokens[idx] += int(mlp.router_valid_tokens)

    def summarize_and_reset(self) -> tuple[str, dict[str, Any]]:
        if not self.layers:
            return "", {}
        per_layer = {}
        worst_min = 1.0
        worst_max = 0.0
        dead_layers = 0
        over2x_layers = 0
        for idx, mlp in self.layers:
            c = self.counts[idx]
            if c is None or c.sum().item() <= 0:
                continue
            shares = (c / c.sum()).tolist()
            mn, mx = min(shares), max(shares)
            unif = 1.0 / float(mlp.config.num_experts)
            worst_min = min(worst_min, mn)
            worst_max = max(worst_max, mx)
            if mn < 1e-4:
                dead_layers += 1
            if mx > 2.0 * unif:
                over2x_layers += 1
            per_layer[str(idx)] = {
                "valid_tokens": self.valid_tokens[idx],
                "min_share": round(mn, 4),
                "max_share": round(mx, 4),
                "shares": [round(s, 4) for s in shares],
            }
        self.reset()
        if not per_layer:
            return "", {}
        warn = ""
        if dead_layers or over2x_layers:
            warn = f" WARN(dead={dead_layers},gt2x={over2x_layers})"
        text = f" rload_valid[min={worst_min:.3f} max={worst_max:.3f}]{warn}"
        return text, per_layer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init_weights", required=True, help="Initial .pth checkpoint")
    p.add_argument("--config_path", default=None, help="Optional config JSON (defaults to sidecar)")
    p.add_argument("--tokenizer_path", default="./model_v3", help="Tokenizer path for cache namespace check")
    p.add_argument("--data_path", required=True, help="Packed SFT Arrow cache dir or manifest.json")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--milestone_dir", default=None)
    p.add_argument("--save_weight", required=True)
    p.add_argument("--max_seq_len", type=int, default=16384)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--accumulation_steps", type=int, default=4)
    p.add_argument("--max_opt_steps", type=int, default=0, help="0 = full 1 epoch (including partial tail flush)")
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--router_lr", type=float, default=None, help="Independent LR for mlp.gate.weight (e.g. 1e-5)")
    p.add_argument("--router_warmup_steps", type=int, default=0, help="Freeze routers & disable aux loss for first N opt steps")
    p.add_argument("--train_policy", choices=TRAIN_POLICIES, default="full")
    p.add_argument("--freeze_non_routed", action="store_true", help="Alias for --train_policy routed_all if train_policy=='full'")
    p.add_argument("--moe_routed_lr_scale", type=float, default=1.0)
    p.add_argument("--zero_decay_adapter_down", type=int, choices=(0, 1), default=1)
    p.add_argument("--lr_warmup_ratio", type=float, default=0.05)
    p.add_argument("--lr_init_ratio", type=float, default=0.10)
    p.add_argument("--lr_min_ratio", type=float, default=0.08)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--z_loss_coef", type=float, default=1e-4)
    p.add_argument("--loss_chunk_size", type=int, default=2048)
    p.add_argument("--use_grad_checkpoint", type=int, default=2)
    p.add_argument("--router_aux_loss_coef", type=float, default=None)
    p.add_argument("--fp32_master_weights", type=int, choices=(0, 1), default=1)
    p.add_argument("--fp32_master_device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--cpu_threads", type=int, default=48)
    p.add_argument("--milestone_fracs", default="")
    p.add_argument("--milestone_steps", default="", help="Comma-separated explicit opt steps to snapshot (e.g. 10,50)")
    p.add_argument("--log_interval", type=int, default=4)
    p.add_argument("--save_interval", type=int, default=250)
    p.add_argument("--from_resume", type=int, choices=(0, 1), default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile_trunk", type=int, choices=(0, 1), default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    policy = args.train_policy
    if args.freeze_non_routed and policy == "full":
        policy = "routed_all"

    init_pth = Path(args.init_weights)
    cfg_path = Path(args.config_path) if args.config_path else init_pth.with_suffix(".json")
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    for k in list(cfg_dict.keys()):
        if k.startswith(("native_", "selective_cache_")):
            cfg_dict.pop(k, None)
    cfg_dict["use_grad_checkpoint"] = int(args.use_grad_checkpoint)
    if args.router_aux_loss_coef is not None:
        cfg_dict["router_aux_loss_coef"] = float(args.router_aux_loss_coef)
    if int(cfg_dict.get("max_position_embeddings", 0)) < args.max_seq_len:
        cfg_dict["max_position_embeddings"] = int(args.max_seq_len)

    cfg = InstinctConfig(**cfg_dict)
    model = InstinctForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    raw_sd = torch.load(init_pth, map_location="cpu", weights_only=True)
    if isinstance(raw_sd, dict) and "model" in raw_sd and isinstance(raw_sd["model"], dict):
        raw_sd = raw_sd["model"]
    _load_state_dict_strict(model, raw_sd, label="PT-SFT Init")
    del raw_sd

    # Determine superset of parameters that will ever train under this policy (including
    # routers that activate after router_warmup_steps) so optimizer groups & masters
    # remain stable across the phase transition and resume.
    full_policy_info = apply_train_policy(model, policy, router_active=True)
    ever_trainable_names = set(full_policy_info["trainable_names"])

    start_router_active = args.router_warmup_steps <= 0
    cur_policy_info = apply_train_policy(model, policy, router_active=start_router_active)
    print(
        f"[PT-SFT Policy] policy={policy} router_active={start_router_active} "
        f"router_warmup_steps={args.router_warmup_steps} "
        f"trainable_now={cur_policy_info['trainable_params']:,} ({cur_policy_info['trainable_tensors']} tensors) "
        f"ever_trainable={full_policy_info['trainable_params']:,} ({full_policy_info['trainable_tensors']} tensors)",
        flush=True,
    )

    if args.fp32_master_weights:
        optimizer: Any = FP32MasterPolicyAdamW(
            model,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(args.adam_beta1, args.adam_beta2),
            router_lr=args.router_lr,
            routed_lr_scale=args.moe_routed_lr_scale,
            zero_decay_adapter_down=bool(args.zero_decay_adapter_down),
            cpu_threads=args.cpu_threads,
            include_param_names=ever_trainable_names,
            master_device=args.fp32_master_device,
        )
    else:
        # Build groups over ever-trainable parameters while keeping requires_grad gated by phase.
        ever_named = [(n, p) for n, p in model.named_parameters() if n in ever_trainable_names]
        # Temporarily mark ever_named requires_grad for build_policy_param_groups, then restore phase.
        for _, p in ever_named:
            p.requires_grad_(True)
        groups = build_policy_param_groups(
            ever_named,
            base_lr=args.learning_rate,
            weight_decay=args.weight_decay,
            router_lr=args.router_lr,
            routed_lr_scale=args.moe_routed_lr_scale,
            zero_decay_adapter_down=bool(args.zero_decay_adapter_down),
        )
        apply_train_policy(model, policy, router_active=start_router_active)
        optimizer = torch.optim.AdamW(
            groups, lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2), eps=1e-8
        )

    native_tok = NativeTokenizer(args.tokenizer_path)
    sft_data = PackedSFT(args.data_path, native_tok, args.max_seq_len)
    n_blocks = len(sft_data)
    if n_blocks <= 0:
        raise ValueError(f"PackedSFT dataset at {args.data_path} is empty (0 blocks)")
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n_blocks)
    blocks_per_opt = int(args.batch_size) * int(args.accumulation_steps)
    # Flush partial tail so zero packed blocks are silently dropped!
    epoch_opt_steps = int(math.ceil(n_blocks / float(blocks_per_opt)))
    total_opt_steps = min(epoch_opt_steps, args.max_opt_steps) if args.max_opt_steps > 0 else epoch_opt_steps
    if total_opt_steps <= 0:
        raise ValueError(f"Computed total_opt_steps={total_opt_steps} <= 0")

    save_dir = Path(args.save_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    mile_dir = Path(args.milestone_dir) if args.milestone_dir else (save_dir / "milestones")
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = ckpt_dir / f"{args.save_weight}_resume.pth"
    final_pth = save_dir / f"{args.save_weight}.pth"

    start_step = 0
    block_cursor = 0
    seen_tokens = 0
    seen_sup_tokens = 0
    router_active = start_router_active

    if args.from_resume:
        if not resume_path.is_file():
            raise FileNotFoundError(f"--from_resume 1 requested but resume file missing: {resume_path}")
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck.get("data_fingerprint") != sft_data.fingerprint:
            raise RuntimeError(
                f"Resume dataset fingerprint mismatch: saved={ck.get('data_fingerprint')} vs cur={sft_data.fingerprint}"
            )
        for field, expected_val in (
            ("batch_size", int(args.batch_size)),
            ("accumulation_steps", int(args.accumulation_steps)),
            ("max_seq_len", int(args.max_seq_len)),
            ("train_policy", policy),
            ("router_warmup_steps", int(args.router_warmup_steps)),
        ):
            if ck.get(field) != expected_val:
                raise RuntimeError(f"Resume {field} mismatch: saved={ck.get(field)!r} vs cur={expected_val!r}")
        _load_state_dict_strict(model, ck["model"], label="PT-SFT Resume")
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["opt_step"])
        block_cursor = int(ck["block_cursor"])
        seen_tokens = int(ck["seen_tokens"])
        seen_sup_tokens = int(ck["seen_sup_tokens"])
        router_active = bool(ck["router_active"])
        order = np.asarray(ck["order"], dtype=np.int64)
        if len(order) != n_blocks:
            raise RuntimeError(f"Resume order length {len(order)} != dataset blocks {n_blocks}")
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        if "numpy_rng" in ck:
            np.random.set_state(ck["numpy_rng"])
        apply_train_policy(model, policy, router_active=router_active)
        print(
            f"[PT-SFT] Resumed strictly from {resume_path}: opt_step={start_step}/{total_opt_steps}, "
            f"block_cursor={block_cursor}/{n_blocks}, router_active={router_active}",
            flush=True,
        )

    mile_fracs = sorted(
        {float(x) for x in args.milestone_fracs.split(",") if x.strip() and 0.0 < float(x) < 1.0}
    )
    mile_steps_explicit = sorted(
        {int(x) for x in args.milestone_steps.split(",") if x.strip() and int(x) > 0}
    )
    mile_targets: list[tuple[str, int]] = [
        (f"p{int(round(f * 1000)):04d}", max(1, int(round(f * total_opt_steps)))) for f in mile_fracs
    ] + [(f"step{s:04d}", s) for s in mile_steps_explicit]
    fired_miles: set[tuple[str, int]] = {t for t in mile_targets if t[1] <= start_step}

    trunk = torch.compile(model.model, dynamic=False) if args.compile_trunk else model.model
    router_tracker = RouterWindowTracker(model)

    print(
        f"[PT-SFT] {args.save_weight}: total={full_policy_info['total_params']/1e6:.2f}M "
        f"blocks={n_blocks} total_opt_steps={total_opt_steps} (bs={args.batch_size} accum={args.accumulation_steps}, "
        f"seq={args.max_seq_len}, fp32_master={args.fp32_master_weights}, lr={args.learning_rate:.2e}, "
        f"router_lr={args.router_lr}, routed_lr_x={args.moe_routed_lr_scale})",
        flush=True,
    )

    pause_paths = [ckpt_dir / ".pause_request", Path("checkpoints") / ".pause_request"]

    def _save_and_verify_resume(opt_step: int, next_block_cursor: int, cur_router_active: bool) -> None:
        w_sha = _save_weights_and_config(model, final_pth)
        payload = {
            "opt_step": int(opt_step),
            "block_cursor": int(next_block_cursor),
            "seen_tokens": int(seen_tokens),
            "seen_sup_tokens": int(seen_sup_tokens),
            "router_active": bool(cur_router_active),
            "data_fingerprint": sft_data.fingerprint,
            "batch_size": int(args.batch_size),
            "accumulation_steps": int(args.accumulation_steps),
            "max_seq_len": int(args.max_seq_len),
            "train_policy": policy,
            "router_warmup_steps": int(args.router_warmup_steps),
            "weights_sha256": w_sha,
            "order": order.tolist(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "numpy_rng": np.random.get_state(),
            "model": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
                if not k.endswith(("freqs_cos", "freqs_sin"))
            },
            "optimizer": optimizer.state_dict(),
            "config": model.config.to_dict(),
        }
        _atomic_save(resume_path, payload)
        # Reopen and verify the saved pair before reporting success or clearing pause!
        chk = torch.load(resume_path, map_location="cpu", weights_only=False)
        if int(chk.get("opt_step", -1)) != int(opt_step) or chk.get("weights_sha256") != w_sha:
            raise RuntimeError("Saved resume checkpoint failed read-back verification")
        if _sha256_file(final_pth) != w_sha or not final_pth.with_suffix(".json").is_file():
            raise RuntimeError("Saved weights/config sidecar failed read-back verification")
        del chk

    model.train()
    t_window = time.perf_counter()
    tok_window = 0
    ce_sum_window = 0.0
    sup_window = 0
    aux_sum_window = 0.0
    n_log = 0

    for opt_step in range(start_step, total_opt_steps):
        want_router_active = opt_step >= int(args.router_warmup_steps)
        if want_router_active != router_active:
            router_active = want_router_active
            phase_info = apply_train_policy(model, policy, router_active=router_active)
            print(
                f"[PT-SFT Phase] opt_step={opt_step}: switched router_active={router_active} "
                f"(trainable={phase_info['trainable_params']:,}, {phase_info['trainable_tensors']} tensors)",
                flush=True,
            )

        lr_now = _cosine_lr(
            opt_step,
            total_opt_steps,
            max_lr=args.learning_rate,
            warmup_ratio=args.lr_warmup_ratio,
            init_ratio=args.lr_init_ratio,
            min_ratio=args.lr_min_ratio,
        )
        _set_optimizer_lrs(optimizer, lr_now)
        optimizer.zero_grad(set_to_none=True)

        # Gather exact microbatches for this step (handles partial tail cleanly!).
        step_end_cursor = min(n_blocks, block_cursor + blocks_per_opt)
        step_block_ids = order[block_cursor:step_end_cursor]
        micro_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        step_total_sup = 0
        for mb_start in range(0, len(step_block_ids), args.batch_size):
            sl = step_block_ids[mb_start : mb_start + args.batch_size]
            batch = sft_data.batch(sl.tolist())
            ids_np, labels_np, segs_np = batch[0], batch[1], batch[2]
            mb_sup = int((labels_np[:, 1:] != -100).sum())
            micro_batches.append((ids_np, labels_np, segs_np, mb_sup))
            step_total_sup += mb_sup

        if not micro_batches:
            break

        step_ce_sum = 0.0
        step_aux_weighted = 0.0
        step_tok = 0
        denom_sup = max(float(step_total_sup), 1.0)

        for ids_np, labels_np, segs_np, mb_sup in micro_batches:
            ids_t = torch.from_numpy(ids_np).to(device=device, non_blocking=True)
            labels_t = torch.from_numpy(labels_np).to(device=device, non_blocking=True)
            segs_t = torch.from_numpy(segs_np).to(device=device, non_blocking=True)
            valid_tok_mask = segs_t >= 0

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                hidden, _, moe_aux = trunk(
                    input_ids=ids_t,
                    sequence_ids=segs_t,
                    use_cache=False,
                    token_mask=valid_tok_mask,
                )

            router_tracker.update()
            ce_sum_val, n_sup, d_hidden = _chunked_shifted_ce_backward(
                hidden,
                labels_t,
                model.lm_head.weight,
                denom_tokens=denom_sup,
                chunk_size=args.loss_chunk_size,
                z_loss_coef=args.z_loss_coef,
            )
            aux_weight = float(mb_sup) / denom_sup if step_total_sup > 0 else (1.0 / float(len(micro_batches)))
            aux_term = None
            aux_val = 0.0
            if cfg.use_moe and moe_aux is not None and moe_aux.requires_grad:
                aux_val = float(moe_aux.detach().item())
                aux_term = moe_aux.float() * aux_weight
            elif cfg.use_moe and moe_aux is not None:
                aux_val = float(moe_aux.detach().item())

            if d_hidden is not None and aux_term is not None:
                torch.autograd.backward([hidden, aux_term], [d_hidden, torch.ones_like(aux_term)])
            elif d_hidden is not None:
                hidden.backward(d_hidden)
            elif aux_term is not None:
                aux_term.backward()

            step_ce_sum += ce_sum_val
            step_aux_weighted += aux_val * aux_weight
            step_tok += int((segs_np >= 0).sum())
            del ids_t, labels_t, segs_t, valid_tok_mask, hidden, d_hidden, aux_term

        trainable_now = [p for p in model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_now, args.grad_clip).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        block_cursor = step_end_cursor
        seen_tokens += step_tok
        seen_sup_tokens += step_total_sup
        tok_window += step_tok
        ce_sum_window += step_ce_sum
        sup_window += step_total_sup
        aux_sum_window += step_aux_weighted
        n_log += 1

        step_done = opt_step + 1
        if step_done == 1 or step_done % args.log_interval == 0 or step_done == total_opt_steps:
            dt = max(time.perf_counter() - t_window, 1e-6)
            tps = tok_window / dt
            vram = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
            rtext, _ = router_tracker.summarize_and_reset()
            mean_ce = ce_sum_window / max(float(sup_window), 1.0)
            print(
                f"[Step {step_done:5d}/{total_opt_steps}] "
                f"ce={mean_ce:.4f} aux={aux_sum_window/n_log:.4f} gnorm={grad_norm:.3f} "
                f"lr={lr_now:.2e} r_act={int(router_active)} blk={block_cursor}/{n_blocks} "
                f"tok={seen_tokens/1e6:.2f}M sup={seen_sup_tokens/1e6:.2f}M "
                f"tps={tps:7.0f} vram={vram:.2f}G{rtext}",
                flush=True,
            )
            t_window = time.perf_counter()
            tok_window = 0
            ce_sum_window = 0.0
            sup_window = 0
            aux_sum_window = 0.0
            n_log = 0

        for tag, target_s in mile_targets:
            if (tag, target_s) not in fired_miles and step_done >= target_s:
                fired_miles.add((tag, target_s))
                m_pth = mile_dir / f"{args.save_weight}_{tag}_step{step_done}.pth"
                _save_weights_and_config(model, m_pth)
                print(f"[Milestone] Saved {m_pth}", flush=True)

        if args.save_interval > 0 and step_done % args.save_interval == 0 and step_done < total_opt_steps:
            _save_and_verify_resume(step_done, block_cursor, router_active)
            print(f"[Checkpoint] Verified resume saved at step={step_done} -> {resume_path}", flush=True)

        active_pauses = [p for p in pause_paths if p.exists()]
        if active_pauses:
            _save_and_verify_resume(step_done, block_cursor, router_active)
            for p in active_pauses:
                try:
                    p.unlink()
                except OSError:
                    pass
            print(f"[Pause] Verified full resume saved at step={step_done} -> {resume_path}; exiting 42.", flush=True)
            sys.exit(42)

    _save_and_verify_resume(total_opt_steps, block_cursor, router_active)
    print(
        f"[Done] Verified final weights -> {final_pth} "
        f"(steps={total_opt_steps}, blocks={block_cursor}/{n_blocks}, tok={seen_tokens/1e6:.2f}M, sup={seen_sup_tokens/1e6:.2f}M)",
        flush=True,
    )


if __name__ == "__main__":
    main()

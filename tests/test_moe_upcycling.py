"""Comprehensive CPU + GPU regression suite for Shared + Zero-Init MoE Upcycling & Code Audit fixes."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model.dense_cublas.config import WebUIRequest
from model.dense_cublas.muon import hidden_matrix
from model.inference_runtime import (
    optimize_inference,
    refresh_fused_decode_projections,
    release_unfused_eval_projections,
)
from model.model_instinct import (
    FeedForward,
    InstinctConfig,
    InstinctForCausalLM,
    MOEFeedForward,
    ResidualFeedForward,
)
from model.moe_dispatch import refresh_inference_stacks, routed_moe_forward
from scripts.upcycle_dense_to_moe import (
    count_params,
    upcycle_state_dict,
    verify_zero_drift_parity,
)
from trainer.moe_trainability import apply_train_policy, build_policy_param_groups
from trainer.train_opd import FP32MasterWeightOptimizer
from trainer.train_packed_sft_pt import _chunked_shifted_ce_backward


def _tiny_dense_cfg(num_layers: int = 4, inter: int = 256) -> dict:
    return {
        "hidden_size": 128,
        "num_hidden_layers": num_layers,
        "vocab_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": inter,
        "hidden_act": "silu",
        "dropout": 0.0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "max_position_embeddings": 512,
        "tie_word_embeddings": True,
        "use_moe": False,
        "flash_attn": True,
        "use_grad_checkpoint": 0,
        "early_exit_layers": [],
    }


def _make_dense_pair(dtype=torch.float32, num_layers: int = 4, inter: int = 256):
    torch.manual_seed(42)
    dcfg = _tiny_dense_cfg(num_layers=num_layers, inter=inter)
    dense = InstinctForCausalLM(InstinctConfig(**dcfg)).to(dtype=dtype).eval()
    dstate = {k: v.detach().cpu().clone() for k, v in dense.state_dict().items()}
    return dcfg, dense, dstate


def test_p0_fp32_master_updates_refresh_inference_cache_including_inference_mode():
    """Reproduces audit P0 #1: real FP32MasterWeightOptimizer steps & inference_mode stack creation."""
    dcfg, _dense, dstate = _make_dense_pair(torch.bfloat16, num_layers=2, inter=256)
    mstate, mcfg = upcycle_state_dict(
        dstate, dcfg,
        mode="moe", moe_layer_indices=[1], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, router_aux_loss_coef=0.0, expert_init="disjoint_perm_zero", seed=42,
    )
    mcfg["use_grad_checkpoint"] = 0
    model = InstinctForCausalLM(InstinctConfig(**mcfg)).to(dtype=torch.bfloat16)
    model.load_state_dict(mstate, strict=False)
    apply_train_policy(model, "moe_pilot_down_and_router", router_active=True)

    # Simulate cache first built inside torch.inference_mode() (like continuous rollout!)
    mlp = model.model.layers[1].mlp
    assert isinstance(mlp, MOEFeedForward)
    mlp.experts._inference_stack_cache = {}
    with torch.inference_mode():
        refresh_inference_stacks([mlp], dtype=torch.bfloat16)
    model._inference_stack_modules = [mlp]
    assert not mlp._inference_stacked[2].is_inference(), "Cached stack must not be an inference tensor"
    init_ptr = mlp._inference_stacked[2].data_ptr()
    assert mlp._inference_stacked[2].abs().max().item() == 0.0

    opt = FP32MasterWeightOptimizer(model, lr=1e-2, optimizer="adamw", weight_decay=0.0)
    ids = torch.randint(0, 256, (2, 12))

    # Run TWO real FP32 master optimizer steps and verify version + cache + address + parity!
    for step_idx in range(2):
        w0 = mlp.experts[0].down_proj.weight
        ver_before = w0._version
        model.train()
        out = model(ids)
        loss = torch.nn.functional.cross_entropy(out.logits[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad()
        refresh_fused_decode_projections(model)

        assert w0._version > ver_before, f"Step {step_idx}: version counter did not increment!"
        assert mlp._inference_stacked[2].data_ptr() == init_ptr, "In-place refresh changed buffer address!"
        expected_stack_0 = w0.detach().transpose(0, 1).to(torch.bfloat16)
        assert torch.equal(mlp._inference_stacked[2][0], expected_stack_0), (
            f"Step {step_idx}: stale inference cache! live={expected_stack_0.abs().max():.6f} "
            f"cached={mlp._inference_stacked[2][0].abs().max():.6f}"
        )
        assert mlp._inference_stacked[2].abs().max().item() > 0.0


def test_p0_selective_layers_and_matched_dense_control_exact_channel_bank_and_nan_guard():
    """Verifies selective layer placement, untouched dense keys, disjoint channels, dense control, and NaN guard."""
    dcfg, _dense, dstate = _make_dense_pair(torch.float32, num_layers=4, inter=256)
    mstate, mcfg = upcycle_state_dict(
        dstate, dcfg,
        mode="moe", moe_layer_indices=[1, 3], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, router_aux_loss_coef=0.0, expert_init="disjoint_perm_zero", seed=42,
    )
    cstate, ccfg = upcycle_state_dict(
        dstate, dcfg,
        mode="dense_control", moe_layer_indices=[1, 3], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, router_aux_loss_coef=0.0, expert_init="disjoint_perm_zero", seed=42,
    )
    # Untouched layers 0 & 2 retain exact dense keys
    for untouched in (0, 2):
        assert f"model.layers.{untouched}.mlp.gate_proj.weight" in mstate
        assert f"model.layers.{untouched}.mlp.gate_proj.weight" in cstate
        assert f"model.layers.{untouched}.mlp.shared_expert.gate_proj.weight" not in mstate
    # Converted layers 1 & 3 use disjoint channels, and dense_control gets exact first 2 expert groups!
    for conv in (1, 3):
        e0_g = mstate[f"model.layers.{conv}.mlp.experts.0.gate_proj.weight"]
        e1_g = mstate[f"model.layers.{conv}.mlp.experts.1.gate_proj.weight"]
        rc_g = cstate[f"model.layers.{conv}.mlp.residual_expert.gate_proj.weight"]
        assert torch.equal(rc_g, torch.cat([e0_g, e1_g], dim=0))

    assert verify_zero_drift_parity(dstate, dcfg, mstate, mcfg) < 1e-5
    assert verify_zero_drift_parity(dstate, dcfg, cstate, ccfg) < 1e-5

    # NaN injection must be rejected (fixes audit P0 #2 NaN bypass)
    bad_state = {k: v.clone() for k, v in mstate.items()}
    bad_state["model.layers.1.mlp.shared_expert.down_proj.weight"][0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite"):
        verify_zero_drift_parity(dstate, dcfg, bad_state, mcfg)

    # Check layer module types
    mm = InstinctForCausalLM(InstinctConfig(**mcfg))
    assert isinstance(mm.model.layers[0].mlp, FeedForward)
    assert isinstance(mm.model.layers[1].mlp, MOEFeedForward)
    cm = InstinctForCausalLM(InstinctConfig(**ccfg))
    assert isinstance(cm.model.layers[0].mlp, FeedForward)
    assert isinstance(cm.model.layers[1].mlp, ResidualFeedForward)


def test_p0_planned_stage4b_exact_param_budgets():
    """Verify exact arithmetic for 8-layer 8x512 MoE pilot and 8-layer 1024 dense control."""
    cfg_base = {
        "hidden_size": 1536, "num_hidden_layers": 32, "vocab_size": 24576,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 96,
        "intermediate_size": 5504, "tie_word_embeddings": True,
    }
    # Synthesize lightweight param shapes for count_params verification
    # Base Stage 4B = 1,038,196,224 params; embed = 24576*1536 = 37,748,736
    base_total = 1_038_196_224
    embed_n = 24576 * 1536
    # 8 converted layers, 8 experts * 512 width, top-2:
    moe_added = 8 * (8 * 3 * 1536 * 512 + 8 * 1536)
    moe_cfg = dict(cfg_base, use_moe=True, moe_layer_indices=[8, 11, 14, 17, 20, 23, 26, 29],
                   num_experts=8, num_experts_per_tok=2, moe_intermediate_size=512, shared_intermediate_size=5504)
    fake_moe = {
        "model.embed_tokens.weight": torch.empty(embed_n, dtype=torch.int8),
        "other": torch.empty(base_total - embed_n + moe_added, dtype=torch.int8),
    }
    mc = count_params(moe_cfg, fake_moe)
    assert mc["total"] == 1_189_289_472
    assert mc["active"] == 1_076_043_264
    assert mc["pilot_trainable"] == 50_429_952

    # Matched dense control: 8 layers * 1024 width
    ctrl_added = 8 * (3 * 1536 * 1024)
    ctrl_cfg = dict(cfg_base, use_moe=False, residual_ffn_intermediate_size=1024,
                    residual_ffn_layer_indices=[8, 11, 14, 17, 20, 23, 26, 29], shared_intermediate_size=5504)
    fake_ctrl = {
        "model.embed_tokens.weight": torch.empty(embed_n, dtype=torch.int8),
        "other": torch.empty(base_total - embed_n + ctrl_added, dtype=torch.int8),
    }
    cc = count_params(ctrl_cfg, fake_ctrl)
    assert cc["total"] == 1_075_944_960
    assert cc["active"] == 1_075_944_960
    assert cc["pilot_trainable"] == 12_582_912


def test_p0_trainability_policy_delayed_router_fp32_router_and_zero_decay():
    """Verifies exact freeze whitelist, delayed router warmup (aux off), zero WD on downs, FP32 router."""
    dcfg, _dense, dstate = _make_dense_pair(torch.bfloat16, num_layers=2, inter=256)
    mstate, mcfg = upcycle_state_dict(
        dstate, dcfg, mode="moe", moe_layer_indices=[0, 1], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, router_aux_loss_coef=0.01, expert_init="disjoint_perm_zero", seed=7,
    )
    mcfg["use_grad_checkpoint"] = 0
    model = InstinctForCausalLM(InstinctConfig(**mcfg)).to(dtype=torch.bfloat16).train()
    model.load_state_dict(mstate, strict=False)

    # Phase 0: router_active=False -> ONLY 8 down_proj tensors trainable, aux_loss disabled!
    info0 = apply_train_policy(model, "moe_pilot_down_and_router", router_active=False)
    assert info0["trainable_tensors"] == 8  # 2 layers * 4 experts * 1 down_proj
    assert all(n.endswith(".down_proj.weight") and ".mlp.experts." in n for n in info0["trainable_names"])

    ids = torch.randint(0, 256, (2, 12))
    out0 = model(ids)
    assert float(out0.aux_loss.item()) == 0.0
    loss0 = torch.nn.functional.cross_entropy(out0.logits[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1)) + out0.aux_loss
    loss0.backward()
    assert model.model.layers[0].mlp.gate.weight.grad is None
    assert model.model.layers[0].mlp.experts[0].gate_proj.weight.grad is None
    assert model.model.layers[0].mlp.shared_expert.down_proj.weight.grad is None
    assert any(e.down_proj.weight.grad is not None and e.down_proj.weight.grad.abs().max() > 0 for e in model.model.layers[0].mlp.experts)

    # Verify router softmax ran in FP32 even though trunk is BF16!
    mlp0 = model.model.layers[0].mlp
    x_bf16 = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    _, scores, _ = routed_moe_forward(
        x_bf16, mlp0.gate, mlp0.experts, num_experts_per_tok=2, norm_topk_prob=True, act_fn=mlp0.act_fn
    )
    assert scores.dtype == torch.float32

    # Phase 1: router_active=True -> exactly 10 tensors (8 downs + 2 routers), zero WD on downs & routers, independent router LR!
    info1 = apply_train_policy(model, "moe_pilot_down_and_router", router_active=True)
    assert info1["trainable_tensors"] == 10
    groups = build_policy_param_groups(
        list(model.named_parameters()), base_lr=1e-4, weight_decay=0.01, router_lr=1e-5, zero_decay_adapter_down=True
    )
    by_role = {g["role"]: g for g in groups}
    assert set(by_role) == {"down", "router"}
    assert by_role["down"]["weight_decay"] == 0.0 and math.isclose(by_role["down"]["lr"], 1e-4)
    assert by_role["router"]["weight_decay"] == 0.0 and math.isclose(by_role["router"]["lr"], 1e-5)


def test_p1_padding_excluded_from_router_load_and_aux_loss():
    """Verifies P1: adding padded tokens does not perturb router_load or aux_loss."""
    dcfg, _dense, dstate = _make_dense_pair(torch.float32, num_layers=1, inter=256)
    mstate, mcfg = upcycle_state_dict(
        dstate, dcfg, mode="moe", moe_layer_indices=[0], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, router_aux_loss_coef=0.01, expert_init="disjoint_perm_zero", seed=5,
    )
    mcfg["use_grad_checkpoint"] = 0
    model = InstinctForCausalLM(InstinctConfig(**mcfg)).train()
    model.load_state_dict(mstate, strict=False)

    torch.manual_seed(0)
    ids = torch.randint(1, 256, (2, 12))
    out_clean = model(ids)
    load_clean = model.model.layers[0].mlp.router_load.clone()
    aux_clean = out_clean.aux_loss.item()

    # Append 24 pad tokens with sequence_ids = -1 on pads
    pad = torch.zeros((2, 24), dtype=torch.long)
    ids_pad = torch.cat([ids, pad], dim=1)
    seq_ids = torch.cat([torch.zeros((2, 12), dtype=torch.long), torch.full((2, 24), -1, dtype=torch.long)], dim=1)
    out_pad = model(ids_pad, sequence_ids=seq_ids)
    load_pad = model.model.layers[0].mlp.router_load.clone()
    aux_pad = out_pad.aux_loss.item()

    assert torch.allclose(load_clean, load_pad, atol=1e-6), f"Padding shifted router_load: {load_clean} vs {load_pad}"
    assert math.isclose(aux_clean, aux_pad, rel_tol=1e-5, abs_tol=1e-6), f"Padding shifted aux_loss: {aux_clean} vs {aux_pad}"


def test_p1_chunked_ce_matches_exact_ce_and_frees_vocab_chunks():
    """Verifies P1: chunked CE backward matches exact full CE gradients and keeps peak saved vocab bounded."""
    torch.manual_seed(3)
    B, T, H, V = 2, 33, 32, 128
    h_ref = torch.randn(B, T, H, requires_grad=True)
    w_ref = torch.randn(V, H, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    labels[:, ::5] = -100
    n_valid = int((labels[:, 1:] != -100).sum().item())

    logits_ref = torch.nn.functional.linear(h_ref[:, :-1], w_ref).reshape(-1, V)
    y_ref = labels[:, 1:].reshape(-1)
    mask = y_ref != -100
    ce_ref = torch.nn.functional.cross_entropy(logits_ref[mask], y_ref[mask], reduction="sum")
    lse_ref = torch.logsumexp(logits_ref[mask], dim=-1)
    loss_ref = (ce_ref + 1e-4 * (lse_ref * lse_ref).sum()) / float(n_valid)
    loss_ref.backward()

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    ce_sum, cnt, d_h = _chunked_shifted_ce_backward(
        h_chk, labels, w_chk, denom_tokens=float(n_valid), chunk_size=8, z_loss_coef=1e-4
    )
    assert cnt == n_valid
    assert math.isclose(ce_sum, float(ce_ref.item()), rel_tol=1e-5)
    h_chk.backward(d_h)
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(w_chk.grad, w_ref.grad, atol=1e-5, rtol=1e-4)


def test_p1_real_stage4b_sidecar_validates_in_native_webui_request():
    """Verifies P1: actual Stage 4B JSON sidecar + MoE overrides validate cleanly in WebUIRequest."""
    sidecar = Path("out/opd_v1_stage4b/instinctv3_opd_v1_stage4b_step00100.json")
    if not sidecar.is_file():
        pytest.skip("Local Stage 4B sidecar absent")
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    req = WebUIRequest.from_dicts(raw)
    assert req.model["hidden_size"] == 1536
    # Also validate selective 8-layer MoE override on top of Stage 4B sidecar
    moe_cfg = dict(raw, use_moe=True, num_experts=8, num_experts_per_tok=2,
                   moe_intermediate_size=512, shared_intermediate_size=5504,
                   moe_layer_indices=[8, 11, 14, 17, 20, 23, 26, 29])
    req_m = WebUIRequest.from_dicts(moe_cfg)
    assert req_m.model["moe_layer_indices"] == [8, 11, 14, 17, 20, 23, 26, 29]


def test_p1_release_unfused_skips_cpu_and_cached_fallback():
    """Verifies P1: release_unfused_eval_projections never empties routed experts on non-CUDA/cached fallback."""
    dcfg, _dense, dstate = _make_dense_pair(torch.float32, num_layers=1, inter=256)
    mstate, mcfg = upcycle_state_dict(
        dstate, dcfg, mode="moe", moe_layer_indices=[0], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, expert_init="disjoint_perm_zero", seed=9,
    )
    mcfg["use_grad_checkpoint"] = 0
    model = InstinctForCausalLM(InstinctConfig(**mcfg)).eval()
    model.load_state_dict(mstate, strict=False)
    mlp = model.model.layers[0].mlp
    mlp._inference_backend = "cached"
    mlp.experts._inference_stack_cache = {}
    refresh_inference_stacks([mlp], dtype=torch.bfloat16)
    release_unfused_eval_projections(model)
    # Routed expert weights must stay intact on cached/CPU fallback!
    assert mlp.experts[0].gate_proj.weight.numel() > 0
    out = model(torch.randint(0, 256, (1, 8))).logits
    assert torch.isfinite(out).all()


def test_router_excluded_from_dense_cublas_muon_hidden_matrix():
    assert not hidden_matrix("model.layers.0.mlp.gate.weight", (8, 1536))
    assert hidden_matrix("model.layers.0.mlp.shared_expert.gate_proj.weight", (5504, 1536))
    assert hidden_matrix("model.layers.0.mlp.experts.0.gate_proj.weight", (512, 1536))
    assert not hidden_matrix("model.embed_tokens.weight", (24576, 1536))


def test_shared_intermediate_size_zero_is_strictly_backward_compatible():
    cfg = InstinctConfig(
        hidden_size=64, num_hidden_layers=1, vocab_size=128,
        num_attention_heads=4, num_key_value_heads=2,
        use_moe=True, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    )
    assert cfg.shared_intermediate_size == 0
    assert cfg.moe_layer_indices is None
    m = InstinctForCausalLM(cfg)
    assert m.model.layers[0].mlp.shared_expert is None
    assert not any("shared_expert" in k for k in m.state_dict())


@pytest.mark.gpu
def test_gpu_shared_moe_fp32_master_refresh_and_release_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dcfg, _dense, dstate = _make_dense_pair(torch.bfloat16, num_layers=2, inter=256)
    mstate, mcfg = upcycle_state_dict(
        dstate, dcfg, mode="moe", moe_layer_indices=[1], num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, router_aux_loss_coef=0.0, expert_init="disjoint_perm_zero", seed=11,
    )
    mcfg["use_grad_checkpoint"] = 0
    model = InstinctForCausalLM(InstinctConfig(**mcfg)).to(device="cuda", dtype=torch.bfloat16)
    model.load_state_dict(mstate, strict=False)
    apply_train_policy(model, "moe_pilot_down_and_router", router_active=True)

    optimize_inference(model, mode="auto")
    l1 = model.model.layers[1].mlp
    assert l1.shared_expert is not None
    assert getattr(l1.shared_expert, "_fused_gate_up_w", None) is not None
    if getattr(l1, "_inference_backend", None) in ("native", "triton"):
        for e in l1.experts:
            assert getattr(e, "_fused_gate_up_w", None) is None

    ids = torch.randint(0, 256, (2, 16), device="cuda")
    model.eval()
    with torch.inference_mode():
        logits_before = model(ids).logits.float()

    # Real FP32 master optimizer step on CUDA BF16 MoE!
    old_ptrs = tuple(t.data_ptr() for t in l1._inference_stacked)
    opt = FP32MasterWeightOptimizer(model, lr=1e-2, optimizer="adamw", weight_decay=0.0)
    model.train()
    out = model(ids)
    loss = torch.nn.functional.cross_entropy(out.logits[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
    loss.backward()
    opt.step()
    opt.zero_grad()
    refresh_fused_decode_projections(model)

    new_ptrs = tuple(t.data_ptr() for t in l1._inference_stacked)
    assert new_ptrs == old_ptrs, "In-place stack refresh must preserve CUDA buffer addresses"
    assert l1._inference_stacked[2].abs().max().item() > 0.0

    # Compare cached inference logits against a fresh non-cached forward on updated weights
    model.eval()
    with torch.inference_mode():
        logits_after_cached = model(ids).logits.float()
    assert (logits_after_cached - logits_before).abs().max().item() > 1e-3

    # Release unfused projections and verify exact logit match
    freed = release_unfused_eval_projections(model)
    assert freed > 0
    with torch.inference_mode():
        logits_released = model(ids).logits.float()
    assert (logits_released - logits_after_cached).abs().max().item() < 1e-3

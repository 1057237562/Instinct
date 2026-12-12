"""Comprehensive numerical parity, TPU sharding, quantization, optimizer, and trainer tests for Pure JAX Instinct."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.model_instinct import InstinctConfig as PtDenseConfig, InstinctForCausalLM as PtDenseModel
from model.model_instinct_linear import InstinctConfig as PtLinearConfig, InstinctForCausalLM as PtLinearModel
from model.model_recurrsive_instinct import (
    RecurrsiveInstinctConfig as PtRecConfig,
    RecurrsiveInstinctForCausalLM as PtRecModel,
)
from model.rope import build_rope_caches as pt_build_rope_caches

from model.jax_instinct.checkpoint import (
    flat_dict_to_params,
    load_checkpoint,
    params_to_flat_dict,
    save_checkpoint,
)
from model.jax_instinct.config import JAXInstinctConfig
from model.jax_instinct.inference import generate
from model.jax_instinct.lora import init_lora_params, merge_lora_params
from model.jax_instinct.model import (
    chunked_cross_entropy,
    forward,
    init_params,
    lm_head_weight,
)
from model.jax_instinct.objectives import (
    compute_gae,
    compute_group_advantages,
    distillation_loss_from_logits,
    dpo_loss_from_logps,
    grpo_cispo_loss,
    positive_dominant_rlvr_loss,
    ppo_loss,
    pretrain_sft_loss,
)
from model.jax_instinct.optim import (
    OptimizerConfig,
    accumulate_gradients_scan,
    init_optimizer_state,
    lr_schedule_scale,
    optimizer_update,
    reconstruct_fp32_from_bf16_mantissa,
    split_fp32_to_bf16_mantissa,
    zeropower_via_newtonschulz,
)
from model.jax_instinct.rope import build_rope_caches as jax_build_rope_caches


# ═══════════════════════════════════════════════════════════════
# 1. Exact PyTorch Numerical Parity (All 4 Backbones + Residuals + RoPE)
# ═══════════════════════════════════════════════════════════════

def test_rope_yarn_longrope_smooth_parity():
    head_dim = 32
    max_pos = 128
    # Default RoPE
    p_c, p_s, _, _ = pt_build_rope_caches(head_dim, max_pos, 1e6, None)
    j_c, j_s, _, _ = jax_build_rope_caches(head_dim, max_pos, 1e6, None)
    np.testing.assert_allclose(np.asarray(j_c), p_c.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(j_s), p_s.numpy(), atol=1e-5, rtol=1e-5)

    # YaRN
    yarn_cfg = {"type": "yarn", "original_max_position_embeddings": 32, "factor": 4.0, "beta_fast": 32.0, "beta_slow": 1.0}
    p_c, p_s, _, _ = pt_build_rope_caches(head_dim, max_pos, 1e6, yarn_cfg)
    j_c, j_s, _, _ = jax_build_rope_caches(head_dim, max_pos, 1e6, yarn_cfg)
    np.testing.assert_allclose(np.asarray(j_c), p_c.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(j_s), p_s.numpy(), atol=1e-5, rtol=1e-5)

    # LongRoPE smooth accumulated phase
    lr_cfg = {
        "type": "longrope",
        "original_max_position_embeddings": 32,
        "factor": 4.0,
        "short_factor": [1.0 + 0.05 * i for i in range(head_dim // 2)],
        "long_factor": [1.5 + 0.1 * i for i in range(head_dim // 2)],
        "retained_start_tokens": 8,
        "switch_mode": "smooth",
        "smooth_start": 32,
        "smooth_end": 64,
    }
    p_c, p_s, _, _ = pt_build_rope_caches(head_dim, max_pos, 1e6, lr_cfg)
    j_c, j_s, _, _ = jax_build_rope_caches(head_dim, max_pos, 1e6, lr_cfg)
    np.testing.assert_allclose(np.asarray(j_c), p_c.numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(j_s), p_s.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("scan_layers", [True, False])
@pytest.mark.parametrize("use_moe", [False, True])
def test_dense_and_moe_parity_against_pytorch(scan_layers: bool, use_moe: bool):
    torch.manual_seed(0)
    pt_cfg = PtDenseConfig(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_intermediate_size=96,
        vocab_size=128,
        use_moe=use_moe,
        num_experts=4,
        num_experts_per_tok=2 if use_moe else 1,
        flash_attn=False,
        dropout=0.0,
        early_exit_layers=[],
        max_position_embeddings=128,
    )
    pt_model = PtDenseModel(pt_cfg).eval()

    jax_cfg = JAXInstinctConfig(
        model_architecture="standard",
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_intermediate_size=96,
        vocab_size=128,
        use_moe=use_moe,
        num_experts=4,
        num_experts_per_tok=2 if use_moe else 1,
        compute_dtype="fp32",
        param_dtype="fp32",
        quant_mode="none",
        attention_impl="math",
        scan_layers=scan_layers,
        matmul_precision="highest",
        max_position_embeddings=128,
    )
    jax_params = flat_dict_to_params(pt_model.state_dict(), jax_cfg)

    ids_np = np.random.default_rng(7).integers(0, 128, size=(2, 16), dtype=np.int64)
    seq_np = np.array(
        [[1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3],
         [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0]],
        dtype=np.int64,
    )

    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(ids_np), sequence_ids=torch.from_numpy(seq_np))

    jax_out = forward(
        jax_params,
        jax_cfg,
        jnp.asarray(ids_np, dtype=jnp.int32),
        sequence_ids=jnp.asarray(seq_np, dtype=jnp.int32),
        training=False,
    )
    # Compare valid (non-pad) positions
    valid = seq_np > 0
    np.testing.assert_allclose(
        np.asarray(jax_out.logits)[valid],
        pt_out.logits.numpy()[valid],
        atol=1e-4,
        rtol=1e-4,
    )

    # Also verify MoE training aux_loss parity
    if use_moe:
        pt_model.train()
        with torch.no_grad():
            pt_train_out = pt_model(torch.from_numpy(ids_np))
        jax_train_out = forward(jax_params, jax_cfg, jnp.asarray(ids_np, dtype=jnp.int32), training=True)
        np.testing.assert_allclose(
            float(jax_train_out.aux_loss),
            float(pt_train_out.aux_loss.item()),
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("residual_type,variant", [("mhc", "block"), ("attnres", "full"), ("attnres", "block")])
def test_residual_topologies_parity(residual_type: str, variant: str):
    torch.manual_seed(11)
    pt_cfg = PtDenseConfig(
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        vocab_size=64,
        residual_type=residual_type,
        hc_mult=3,
        hc_sinkhorn_iters=6,
        attnres_variant=variant,
        attnres_block_size=2,
        flash_attn=False,
        early_exit_layers=[],
        max_position_embeddings=64,
    )
    pt_model = PtDenseModel(pt_cfg).eval()
    jax_cfg = JAXInstinctConfig(
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        vocab_size=64,
        residual_type=residual_type,
        hc_mult=3,
        hc_sinkhorn_iters=6,
        attnres_variant=variant,
        attnres_block_size=2,
        compute_dtype="fp32",
        param_dtype="fp32",
        quant_mode="none",
        attention_impl="math",
        matmul_precision="highest",
        max_position_embeddings=64,
    )
    jax_params = flat_dict_to_params(pt_model.state_dict(), jax_cfg)
    ids_np = np.random.default_rng(12).integers(0, 64, size=(2, 10), dtype=np.int64)
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(ids_np)).logits.numpy()
    jax_logits = np.asarray(forward(jax_params, jax_cfg, jnp.asarray(ids_np, dtype=jnp.int32)).logits)
    np.testing.assert_allclose(jax_logits, pt_logits, atol=2e-4, rtol=2e-4)


def test_linear_gated_deltanet_parity_prefill_and_decode():
    torch.manual_seed(3)
    pt_cfg = PtLinearConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=96,
        full_attention_interval=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        flash_attn=False,
        early_exit_layers=[],
        max_position_embeddings=64,
    )
    pt_model = PtLinearModel(pt_cfg).eval()
    jax_cfg = JAXInstinctConfig(
        model_architecture="linear",
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=96,
        full_attention_interval=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_chunk_size=8,
        compute_dtype="fp32",
        param_dtype="fp32",
        kv_cache_dtype="fp32",
        quant_mode="none",
        attention_impl="math",
        matmul_precision="highest",
        max_position_embeddings=64,
    )
    jax_params = flat_dict_to_params(pt_model.state_dict(), jax_cfg)
    ids_np = np.random.default_rng(5).integers(0, 96, size=(2, 12), dtype=np.int64)

    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(ids_np), use_cache=True)
        next_tok = torch.from_numpy(np.array([[7], [13]], dtype=np.int64))
        pt_step = pt_model(next_tok, past_key_values=pt_out.past_key_values, use_cache=True)

    jax_out = forward(jax_params, jax_cfg, jnp.asarray(ids_np, dtype=jnp.int32), use_cache=True)
    np.testing.assert_allclose(np.asarray(jax_out.logits), pt_out.logits.numpy(), atol=2e-4, rtol=2e-4)

    jax_step = forward(
        jax_params,
        jax_cfg,
        jnp.asarray([[7], [13]], dtype=jnp.int32),
        cache=jax_out.cache,
        cache_index=jnp.asarray(12, dtype=jnp.int32),
        use_cache=True,
    )
    np.testing.assert_allclose(np.asarray(jax_step.logits), pt_step.logits.numpy(), atol=2e-4, rtol=2e-4)


def test_recurrsive_instinct_parity_against_pytorch():
    torch.manual_seed(17)
    pt_cfg = PtRecConfig(
        hidden_size=48,
        num_hidden_layers=6,
        prelude_layers=1,
        recurrent_layers=2,
        coda_layers=1,
        loop_iters=3,
        mean_backprop_depth=2,
        recurrence_sampling="fixed",
        state_init_std=0.0,  # deterministic zero state for exact comparison
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        vocab_size=64,
        flash_attn=False,
        max_position_embeddings=64,
    )
    pt_model = PtRecModel(pt_cfg).eval()
    jax_cfg = JAXInstinctConfig(
        model_architecture="recurrsive_instinct",
        hidden_size=48,
        num_hidden_layers=6,
        prelude_layers=1,
        recurrent_layers=2,
        coda_layers=1,
        loop_iters=3,
        mean_backprop_depth=2,
        recurrence_sampling="fixed",
        state_init_std=0.0,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        vocab_size=64,
        compute_dtype="fp32",
        param_dtype="fp32",
        quant_mode="none",
        attention_impl="math",
        matmul_precision="highest",
        max_position_embeddings=64,
    )
    jax_params = flat_dict_to_params(pt_model.state_dict(), jax_cfg)
    ids_np = np.random.default_rng(19).integers(0, 64, size=(2, 8), dtype=np.int64)

    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(ids_np), num_steps=(1, 2)).logits.numpy()
    jax_logits = np.asarray(
        forward(jax_params, jax_cfg, jnp.asarray(ids_np, dtype=jnp.int32), num_steps=(1, 2)).logits
    )
    np.testing.assert_allclose(jax_logits, pt_logits, atol=2e-4, rtol=2e-4)


# ═══════════════════════════════════════════════════════════════
# 2. Chunked CE, MXU Quantization (BF16/INT8/FP8), Remat, LoRA
# ═══════════════════════════════════════════════════════════════

def test_chunked_cross_entropy_exact_match():
    cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        vocab_size=64, compute_dtype="fp32", param_dtype="fp32", quant_mode="none",
        attention_impl="math", matmul_precision="highest", loss_chunk_size=5,
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    ids = jax.random.randint(jax.random.PRNGKey(1), (2, 13), 0, 64)
    targets = jax.random.randint(jax.random.PRNGKey(2), (2, 13), 0, 64)
    targets = targets.at[:, -2:].set(-100)

    out = forward(params, cfg, ids, compute_logits=True)
    # Reference dense CE
    logits = out.logits.astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    safe_t = jnp.where(targets >= 0, targets, 0)
    ref_tok_logp = jnp.take_along_axis(log_probs, safe_t[..., None], axis=-1)[..., 0]
    valid = (targets >= 0).astype(jnp.float32)
    ref_loss = -jnp.sum(ref_tok_logp * valid) / jnp.sum(valid)
    ref_ent = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)

    chk_loss, chk_logp, chk_ent = chunked_cross_entropy(
        out.hidden_states,
        lm_head_weight(params, cfg),
        targets,
        chunk_size=5,
        compute_dtype=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
        return_per_token=True,
    )
    np.testing.assert_allclose(float(chk_loss), float(ref_loss), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(chk_logp)[valid > 0], np.asarray(ref_tok_logp)[valid > 0], atol=1e-5)
    np.testing.assert_allclose(np.asarray(chk_ent), np.asarray(ref_ent), atol=1e-5)


@pytest.mark.parametrize("quant_mode", ["bf16", "int8", "fp8_e4m3", "fp8_e5m2"])
def test_tpu_mxu_quantization_forward_and_backward(quant_mode: str):
    cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=64, compute_dtype="bfloat16", param_dtype="fp32",
        quant_mode=quant_mode, attention_impl="math", scan_layers=True, remat_policy="dots_saveable",
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    batch = {
        "input_ids": jax.random.randint(jax.random.PRNGKey(1), (2, 16), 0, 64),
        "labels": jax.random.randint(jax.random.PRNGKey(2), (2, 16), 0, 64),
    }

    def _loss(p):
        return pretrain_sft_loss(p, cfg, batch, training=True)[0]

    loss, grads = jax.value_and_grad(_loss)(params)
    assert np.isfinite(float(loss))
    for g in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("remat_policy", ["none", "dots_saveable", "nothing_saveable", "attn_only"])
def test_remat_policies_gradient_equivalence(remat_policy: str):
    base_cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=64, compute_dtype="fp32", param_dtype="fp32",
        quant_mode="none", attention_impl="math", matmul_precision="highest", remat_policy="none",
    )
    test_cfg = base_cfg.with_overrides(remat_policy=remat_policy)
    params = init_params(base_cfg, jax.random.PRNGKey(0))
    batch = {
        "input_ids": jax.random.randint(jax.random.PRNGKey(3), (2, 8), 0, 64),
        "labels": jax.random.randint(jax.random.PRNGKey(4), (2, 8), 0, 64),
    }
    g_ref = jax.grad(lambda p: pretrain_sft_loss(p, base_cfg, batch, training=True)[0])(params)
    g_tst = jax.grad(lambda p: pretrain_sft_loss(p, test_cfg, batch, training=True)[0])(params)
    for a, b in zip(jax.tree_util.tree_leaves(g_ref), jax.tree_util.tree_leaves(g_tst)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=1e-5, rtol=1e-5)


def test_lora_forward_and_merge_equivalence():
    cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=64, compute_dtype="fp32", param_dtype="fp32",
        quant_mode="none", attention_impl="math", matmul_precision="highest", scan_layers=True,
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    lora = init_lora_params(params, cfg, jax.random.PRNGKey(1), rank=4)
    # Set non-zero lora_B to test delta
    lora = jax.tree_util.tree_map(lambda x: x + 0.05 if x.shape[-1] == 4 else x, lora)
    ids = jax.random.randint(jax.random.PRNGKey(2), (2, 8), 0, 64)

    out_with_lora = forward(params, cfg, ids, lora_params=lora, lora_scale=2.0).logits
    merged = merge_lora_params(params, lora, lora_scale=2.0)
    out_merged = forward(merged, cfg, ids).logits
    np.testing.assert_allclose(np.asarray(out_with_lora), np.asarray(out_merged), atol=1e-5, rtol=1e-5)


# ═══════════════════════════════════════════════════════════════
# 3. Pure JAX Muon (Newton-Schulz + Mantissa), AdamW, Adafactor, Objectives
# ═══════════════════════════════════════════════════════════════

def test_muon_mantissa_bit_exact_and_optimizer_step():
    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.normal(size=(64, 64)).astype(np.float32))
    hi, lo = split_fp32_to_bf16_mantissa(x)
    rec = reconstruct_fp32_from_bf16_mantissa(hi, lo)
    np.testing.assert_array_equal(np.asarray(rec).view(np.uint32), np.asarray(x).view(np.uint32))

    # Newton-Schulz matches PyTorch BatchedMuon reference closely
    from trainer.batched_muon import _NS_COEFFICIENTS, _batched_zeropower_reference

    sample = rng.normal(size=(2, 32, 64)).astype(np.float32)
    orth_jax = zeropower_via_newtonschulz(jnp.asarray(sample))
    orth_pt = _batched_zeropower_reference(
        torch.from_numpy(sample), ns_coefficients=_NS_COEFFICIENTS, ns_steps=5, eps=1e-7
    ).float().numpy()
    assert orth_jax.shape == (2, 32, 64)
    np.testing.assert_allclose(np.asarray(orth_jax, dtype=np.float32), orth_pt, atol=2e-2, rtol=2e-2)

    # Full Muon + mantissa + bf16 momentum + micro-batch scan step
    cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=64, compute_dtype="bfloat16", param_dtype="bf16",
        quant_mode="bf16", attention_impl="math", scan_layers=True,
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    opt_cfg = OptimizerConfig(
        optimizer="muon", learning_rate=1e-3, muon_mantissa=True, muon_momentum_dtype="bf16", scanned_layers=True
    )
    opt_state = init_optimizer_state(params, opt_cfg)
    mb = {
        "input_ids": jax.random.randint(jax.random.PRNGKey(1), (3, 2, 8), 0, 64),
        "labels": jax.random.randint(jax.random.PRNGKey(2), (3, 2, 8), 0, 64),
    }
    loss, grads, _ = accumulate_gradients_scan(
        lambda p, b, k: pretrain_sft_loss(p, cfg, b, rng_key=k, training=True),
        params,
        mb,
        jax.random.PRNGKey(3),
        num_micro_batches=3,
    )
    new_params, new_state, gnorm = optimizer_update(params, grads, opt_state, opt_cfg, lr_scale=lr_schedule_scale(10, 100, schedule="wsd", warmup_steps=5))
    assert np.isfinite(float(loss)) and np.isfinite(float(gnorm))
    assert int(new_state.step) == 1
    assert new_state.mantissa is not None


def test_all_rl_and_preference_objectives():
    # DPO
    pi_lp = jnp.array([-1.0, -2.0, -3.0, -4.0])
    ref_lp = jnp.array([-1.2, -2.1, -2.5, -3.5])
    dpo_l, dpo_m = dpo_loss_from_logps(pi_lp, ref_lp, beta=0.1)
    assert np.isfinite(float(dpo_l)) and float(dpo_m["reward_acc"]) == 1.0

    # Distillation
    s_log = jax.random.normal(jax.random.PRNGKey(0), (2, 6, 32))
    t_log = jax.random.normal(jax.random.PRNGKey(1), (2, 6, 32))
    labels = jax.random.randint(jax.random.PRNGKey(2), (2, 6), 0, 32)
    kd_l, _ = distillation_loss_from_logits(s_log, t_log, labels, alpha=0.5, temperature=2.0)
    assert np.isfinite(float(kd_l))

    # GRPO / CISPO / Positive-Dominant RLVR
    cur = jnp.full((4, 8), -1.5)
    old = jnp.full((4, 8), -1.6)
    ref = jnp.full((4, 8), -1.7)
    mask = jnp.ones((4, 8))
    adv = jnp.asarray(compute_group_advantages(np.array([1.0, 0.0, 0.0, 0.0]), 4))
    for kind in ("grpo", "cispo"):
        gl, _ = grpo_cispo_loss(cur, old, ref, adv, mask, kind=kind)
        assert np.isfinite(float(gl))
    rlvr_l, rlvr_m = positive_dominant_rlvr_loss(cur, old, adv, mask, neg_ratio=0.05)
    assert np.isfinite(float(rlvr_l)) and float(rlvr_m["neg_scale"]) <= 0.05 + 1e-6

    # PPO + GAE
    vals = np.zeros((4, 8), dtype=np.float32)
    gae_adv, gae_ret = compute_gae(np.array([1.0, 0.0, 1.0, 0.0]), vals, np.ones((4, 8), dtype=np.float32))
    pl, _ = ppo_loss(cur, old, ref, jnp.asarray(vals), jnp.asarray(vals), jnp.asarray(gae_adv), jnp.asarray(gae_ret), mask)
    assert np.isfinite(float(pl))


# ═══════════════════════════════════════════════════════════════
# 4. JIT Static KV-Cache Inference Parity & Checkpoint Round-Trip
# ═══════════════════════════════════════════════════════════════

@pytest.mark.parametrize("kv_dtype", ["fp32", "bf16", "int8", "fp8_e4m3"])
def test_static_kv_cache_decode_matches_full_forward(kv_dtype: str):
    cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=64, compute_dtype="fp32", param_dtype="fp32",
        kv_cache_dtype=kv_dtype, quant_mode="none", attention_impl="math",
        matmul_precision="highest", scan_layers=True, max_position_embeddings=64,
    )
    params = init_params(cfg, jax.random.PRNGKey(9))
    prompt = jnp.asarray([[1, 5, 9, 12]], dtype=jnp.int32)
    gen_seq = generate(params, cfg, prompt, max_new_tokens=6, temperature=0.0)
    assert gen_seq.shape == (1, 10)

    if kv_dtype == "fp32":
        # Greedy decode with FP32 static cache must match step-by-step full forward bit-closely!
        cur = prompt
        for _ in range(6):
            logits = forward(params, cfg, cur, compute_logits=True).logits[:, -1, :]
            nxt = jnp.argmax(logits, axis=-1, keepdims=True).astype(jnp.int32)
            cur = jnp.concatenate([cur, nxt], axis=1)
        np.testing.assert_array_equal(np.asarray(gen_seq), np.asarray(cur))


def test_checkpoint_roundtrip_with_muon_mantissa(tmp_path: Path):
    cfg = JAXInstinctConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=64, compute_dtype="bfloat16", param_dtype="bf16",
        scan_layers=True,
    )
    params = init_params(cfg, jax.random.PRNGKey(42))
    opt_cfg = OptimizerConfig(optimizer="muon", muon_mantissa=True, muon_momentum_dtype="bf16", scanned_layers=True)
    opt_state = init_optimizer_state(params, opt_cfg)
    ckpt_path = tmp_path / "test_resume.npz"

    save_checkpoint(
        ckpt_path,
        params,
        cfg,
        opt_state=opt_state,
        rng_key=jax.random.PRNGKey(99),
        progress={"step": 17, "epoch": 1},
    )
    loaded = load_checkpoint(ckpt_path, opt_template=opt_state)
    assert loaded["progress"]["step"] == 17
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(loaded["params"])):
        np.testing.assert_array_equal(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))
    # PyTorch flat dict round-trip
    flat = params_to_flat_dict(params, cfg)
    rebuilt = flat_dict_to_params(flat, cfg)
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(rebuilt)):
        np.testing.assert_array_equal(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))

    # Compact native cuBLAS .npz with bf16_keys decodes bit-exact into JAX
    native_arrays = {}
    bf16_keys = []
    for k, v in flat.items():
        nkey = f"model/{k}"
        arr_f32 = np.asarray(v, dtype=np.float32)
        if arr_f32.ndim == 2 and "embed_tokens" not in k and "lm_head" not in k:
            native_arrays[nkey] = (arr_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
            bf16_keys.append(nkey)
        else:
            native_arrays[nkey] = arr_f32
    native_meta = {"format": "instinct-cublas-v1", "config": cfg.to_dict(), "bf16_keys": sorted(bf16_keys)}
    native_arrays["__metadata__"] = np.asarray(json.dumps(native_meta))
    native_path = tmp_path / "native_compact.npz"
    np.savez(native_path, **native_arrays)
    from_native = load_checkpoint(native_path, cfg=cfg)
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(from_native["params"])):
        np.testing.assert_array_equal(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))


# ═══════════════════════════════════════════════════════════════
# 5. Simulated 4-Device Cloud TPU 2D SPMD (FSDP=2 x TP=2) Sharding Test
# ═══════════════════════════════════════════════════════════════

def test_2d_fsdp_tp_sharding_matches_single_device():
    """Run a 4-device CPU SPMD subprocess verifying Mesh(fsdp=2, tp=2) matches 1-device."""
    code = r"""
import os
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
import sys
sys.path.insert(0, r"ROOT_DIR")
import jax
import jax.numpy as jnp
import numpy as np
from model.jax_instinct.config import JAXInstinctConfig
from model.jax_instinct.model import init_params, forward
from model.jax_instinct.objectives import pretrain_sft_loss
from model.jax_instinct.sharding import create_mesh, shard_pytree

assert jax.device_count() == 4
mesh = create_mesh(fsdp=2, tp=2)
cfg = JAXInstinctConfig(
    hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    intermediate_size=64, vocab_size=64, compute_dtype="fp32", param_dtype="fp32",
    quant_mode="none", attention_impl="math", matmul_precision="highest", scan_layers=True,
)
params = init_params(cfg, jax.random.PRNGKey(0))
batch = {
    "input_ids": jax.random.randint(jax.random.PRNGKey(1), (4, 8), 0, 64),
    "labels": jax.random.randint(jax.random.PRNGKey(2), (4, 8), 0, 64),
}

loss_1d, grad_1d = jax.value_and_grad(lambda p: pretrain_sft_loss(p, cfg, batch, training=True)[0])(params)
sharded_params = shard_pytree(params, mesh, scanned_layers=True)
loss_2d, grad_2d = jax.jit(
    jax.value_and_grad(lambda p: pretrain_sft_loss(p, cfg, batch, mesh=mesh, training=True)[0])
)(sharded_params)

np.testing.assert_allclose(float(loss_2d), float(loss_1d), atol=1e-5, rtol=1e-5)
for a, b in zip(jax.tree_util.tree_leaves(grad_1d), jax.tree_util.tree_leaves(grad_2d)):
    np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=1e-4, rtol=1e-4)
print("SPMD_2D_OK")
""".replace("ROOT_DIR", str(ROOT))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"SPMD test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SPMD_2D_OK" in proc.stdout


# ═══════════════════════════════════════════════════════════════
# 6. End-to-End trainer/train_jax.py Pause (code 42) & Resume Smoke Test
# ═══════════════════════════════════════════════════════════════

def test_train_jax_cli_pretrain_pause_and_resume(tmp_path: Path):
    data_file = tmp_path / "mini.jsonl"
    rows = [{"text": f"def solve_{i}(x):\n    return x * {i} + 1\n" * 6} for i in range(40)]
    data_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    save_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Trigger graceful save-and-pause after step 1
    (ckpt_dir / ".pause_request").write_text("pause", encoding="utf-8")

    common_cmd = [
        sys.executable,
        str(ROOT / "trainer" / "train_jax.py"),
        "--train_type", "pretrain",
        "--data_path", str(data_file),
        "--tokenizer_path", str(ROOT / "model"),
        "--hidden_size", "32",
        "--num_hidden_layers", "2",
        "--num_attention_heads", "4",
        "--num_key_value_heads", "2",
        "--vocab_size", "6400",
        "--dtype", "bfloat16",
        "--param_dtype", "bf16",
        "--quant_mode", "bf16",
        "--attention_impl", "math",
        "--optimizer", "muon",
        "--muon_mantissa", "1",
        "--muon_momentum_dtype", "bf16",
        "--batch_size", "2",
        "--accumulation_steps", "2",
        "--max_seq_len", "32",
        "--packing",
        "--packed_attention",
        "--max_steps", "3",
        "--log_interval", "1",
        "--save_dir", str(save_dir),
        "--checkpoint_dir", str(ckpt_dir),
        "--save_weight", "smoke",
    ]
    p1 = subprocess.run(common_cmd, capture_output=True, text=True, check=False)
    assert p1.returncode == 42, f"Expected exit code 42 on pause:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"
    assert (ckpt_dir / "smoke_32_resume.npz").exists()
    assert (save_dir / "smoke_32.npz").exists()

    # Resume and finish remaining steps to max_steps=3
    p2 = subprocess.run(common_cmd + ["--from_resume", "1"], capture_output=True, text=True, check=False)
    assert p2.returncode == 0, f"Resume failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"
    assert "Resumed from" in p2.stdout

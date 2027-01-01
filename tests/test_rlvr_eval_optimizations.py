"""CPU-only unit and numerical-parity tests for RLVR & eval speed optimizations."""
from __future__ import annotations

import struct
from types import SimpleNamespace

import datasets  # noqa: F401  # keep datasets-before-torch Windows import order
import numpy as np
import pytest
import torch

from eval_batch import generate_batches_tokens
from model.inference_runtime import (
    install_fused_decode_projections,
    refresh_fused_decode_projections,
)
from model.model_instinct import InstinctConfig, InstinctForCausalLM, _sample_next_token
from scripts.wasi_lcb_judge import score_trajectory, unique_5gram_ratio
from trainer.train_code_rlvr import (
    chunked_token_logps,
    compute_packed_old_logps,
    pack_trajectories,
    packed_dapo_block_backward,
    rollout_wave_size,
)


@pytest.mark.parametrize("sampled,info,target,adaptive,expected", [
    (0, 0, 0, True, 12),     # Always start with one full wave.
    (12, 0, 0, True, 0),     # Disabled target.
    (12, 6, 6, True, 0),
    (12, 7, 6, False, 0),
    (12, 5, 6, False, 12),   # Existing recipe.
    (12, 0, 6, True, 12),    # No usable yield estimate.
    (12, 2, 6, True, 12),
    (12, 3, 6, True, 12),
    (12, 4, 6, True, 8),
    (12, 5, 6, True, 4),
    (20, 5, 6, True, 4),     # Recompute with cumulative evidence.
])
def test_rollout_wave_size(sampled, info, target, adaptive, expected):
    assert rollout_wave_size(12, 12, 48, sampled=sampled, informative=info,
                             target=target, adaptive=adaptive) == expected


def test_rollout_wave_size_preserves_group_boundaries():
    for groups, copies, slots in [(3, 12, 48), (12, 12, 4), (7, 5, 13)]:
        for info in range(groups):
            size = rollout_wave_size(groups, copies, slots, sampled=groups, informative=info,
                                     target=groups, adaptive=True)
            assert 1 <= size <= groups
            assert size >= groups - info


def test_adaptive_rollout_final_retry():
    # First wave found five mixed groups. A small follow-up was all-pass or all-fail.
    assert rollout_wave_size(12, 12, 48, sampled=16, informative=5, target=6,
                             adaptive=True, final_retry=True) == 12
    assert rollout_wave_size(12, 12, 48, sampled=16, informative=6, target=6,
                             adaptive=True, final_retry=True) == 0


def _tiny_model(seed: int = 0) -> InstinctForCausalLM:
    torch.manual_seed(seed)
    cfg = InstinctConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        dropout=0.0,
        flash_attn=False,
        use_grad_checkpoint=0,
    )
    return InstinctForCausalLM(cfg)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_reference_logps_match_entropy_path(device):
    from trainer.train_code_rlvr import _chunked_lm_head_logps_and_ent, _reference_logps

    torch.manual_seed(357)
    hidden = torch.randn(1, 51, 128, device=device)
    weight = torch.randn(256, 128, device=device, requires_grad=True)
    targets = torch.randint(0, 256, (1, 51), device=device)
    with torch.no_grad():
        expected, _ = _chunked_lm_head_logps_and_ent(hidden, targets, weight, chunk_size=16)
    got = _reference_logps(hidden, targets, weight, chunk_size=16)
    assert not got.requires_grad
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_ue8m0_bitcast_matches_exp2_exact():
    """Verify IEEE-754 UE8M0 bitcast equals 2^(e-127) across all 256 byte values."""
    for e in range(256):
        bits = 0x00400000 if e == 0 else (e << 23)
        val = struct.unpack("<f", struct.pack("<I", bits))[0]
        if e == 255:
            assert np.isposinf(val)
        else:
            ref = np.float32(2.0 ** (e - 127))
            assert val == float(ref), f"Mismatch at e={e}: {val} != {ref}"


def test_fused_decode_projections_parity_refresh_and_training_bypass():
    model = _tiny_model(123)
    model.eval()
    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        ref_logits = model(x).logits.clone()

    qkv_n, gu_n = install_fused_decode_projections(model)
    assert qkv_n == 2 and gu_n == 2

    with torch.no_grad():
        fused_logits = model(x).logits.clone()
    assert torch.max(torch.abs(fused_logits - ref_logits)).item() < 1e-5

    # Record GPU/CPU data pointers to prove refresh updates in-place (CUDA graph safe)
    qkv_ptrs = [layer.self_attn._fused_qkv_w.data_ptr() for layer in model.model.layers]
    gu_ptrs = [layer.mlp._fused_gate_up_w.data_ptr() for layer in model.model.layers]

    # Simulate an in-place optimizer.step() weight update
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.add_(0.05)
            layer.self_attn.v_proj.weight.sub_(0.03)
            layer.mlp.gate_proj.weight.add_(0.04)
            layer.mlp.up_proj.weight.mul_(0.95)

    refresh_fused_decode_projections(model)
    assert [layer.self_attn._fused_qkv_w.data_ptr() for layer in model.model.layers] == qkv_ptrs
    assert [layer.mlp._fused_gate_up_w.data_ptr() for layer in model.model.layers] == gu_ptrs

    with torch.no_grad():
        refreshed_logits = model(x).logits.clone()

    # Temporarily remove fused buffers to verify exact post-update parity
    saved = []
    for layer in model.model.layers:
        saved.append((layer.self_attn._fused_qkv_w, layer.mlp._fused_gate_up_w))
        layer.self_attn._fused_qkv_w = None
        layer.mlp._fused_gate_up_w = None
    with torch.no_grad():
        unfused_updated = model(x).logits.clone()
    for layer, (w1, w2) in zip(model.model.layers, saved):
        layer.self_attn._fused_qkv_w = w1
        layer.mlp._fused_gate_up_w = w2
    assert torch.max(torch.abs(refreshed_logits - unfused_updated)).item() < 1e-5

    # Ensure model.train() bypasses fused buffers and propagates gradients to original projections
    model.train()
    model.zero_grad()
    loss = model(x).logits.pow(2).mean()
    loss.backward()
    for layer in model.model.layers:
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        ):
            assert proj.weight.grad is not None and proj.weight.grad.abs().sum().item() > 0


def test_sample_next_token_greedy_and_topk_topp():
    logits = torch.tensor([[0.1, 3.0, 2.0, -1.0, 0.5], [1.2, -0.5, 4.5, 2.1, 0.0]])
    input_ids = torch.tensor([[1, 2], [0, 3]])
    finished = torch.tensor([False, True])

    tok = _sample_next_token(
        logits.clone(), input_ids, finished,
        temperature=1.0, top_p=1.0, top_k=0, do_sample=False,
        repetition_penalty=1.0, eos_token_id=99,
    )
    assert tok.tolist() == [[1], [99]]

    # Top-k + top-p must only ever sample from within the top_k indices
    torch.manual_seed(7)
    big_logits = torch.randn(4, 200)
    top3_sets = [set(torch.topk(big_logits[i], 3).indices.tolist()) for i in range(4)]
    sampled = _sample_next_token(
        big_logits.clone(), torch.zeros((4, 2), dtype=torch.long),
        torch.zeros(4, dtype=torch.bool),
        temperature=0.8, top_p=0.9, top_k=3, do_sample=True,
        repetition_penalty=1.0, eos_token_id=None,
    )
    for i in range(4):
        assert sampled[i, 0].item() in top3_sets[i]


def test_packed_rlvr_matches_unpacked_loss_and_gradients():
    """Packed sequence_ids DAPO backward must match sequential B=1 backward to float32 precision."""
    trajs = [
        ([3, 7, 11, 15], [21, 25, 29, 33, 37], 1.0),
        ([4, 8, 12], [18, 22, 26], -0.25),
        ([5, 9, 13, 17, 19], [31, 35, 39, 43], 0.7071),
        ([6, 10], [14, 16, 20, 24, 28, 32], 0.5),
    ]
    total_comp = sum(len(c) for _, c, _ in trajs)

    # 1. Reference sequential unpacked update
    m_ref = _tiny_model(99)
    m_ref.train()
    m_ref.zero_grad()
    ref_loss = 0.0
    ref_ent = 0.0
    ref_old_lps = []
    for p_ids, c_ids, adv in trajs:
        full = torch.tensor([p_ids + c_ids], dtype=torch.long)
        lp, ent = chunked_token_logps(m_ref, full, len(p_ids), chunk_size=4, pad_id=0, pad_multiple=16)
        lp = lp.squeeze(0)
        ent = ent.squeeze(0)
        ref_old_lps.append(lp.detach().clone())
        old_lp = lp.detach()
        ratio = torch.exp((lp - old_lp).clamp(-10.0, 10.0))
        clipped = torch.clamp(ratio, 0.8, 1.28)
        tok_loss = -torch.minimum(ratio * adv, clipped * adv)
        scaled = tok_loss.sum() / total_comp
        scaled.backward()
        ref_loss += float(scaled.detach().item())
        ref_ent += float(ent.sum().item()) / total_comp

    # 2. Packed sequence_ids update (pack all 4 into 1 or 2 blocks)
    m_pack = _tiny_model(99)
    blocks = pack_trajectories(trajs, max_pack_tokens=32)
    assert len(blocks) < len(trajs)

    m_pack.eval()
    packed_old_lps = compute_packed_old_logps(
        m_pack, blocks, len(trajs), chunk_size=4, pad_id=0, pad_multiple=16, device="cpu",
    )
    for lp_r, lp_p in zip(ref_old_lps, packed_old_lps):
        assert torch.max(torch.abs(lp_r - lp_p)).item() < 1e-5

    m_pack.train()
    m_pack.zero_grad()
    pack_loss = 0.0
    pack_ent = 0.0
    for block in blocks:
        bl, be, bc = packed_dapo_block_backward(
            m_pack, block, total_comp,
            epsilon_low=0.20, epsilon_high=0.28,
            old_logps_list=None, chunk_size=4, pad_id=0, pad_multiple=16, device="cpu",
        )
        assert bc == 0
        pack_loss += bl
        pack_ent += be

    assert abs(pack_loss - ref_loss) < 1e-5
    assert abs(pack_ent - ref_ent) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_pack.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        diff = torch.max(torch.abs(p1.grad - p2.grad)).item()
        assert diff < 1e-5, f"Gradient mismatch on {n1}: max diff {diff}"


def test_generate_batches_tokens_overlap_callback_and_order():
    class _DummyTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def __init__(self):
            self.calls = 0

        def __call__(self, text, add_special_tokens=False):
            self.calls += 1
            return {"input_ids": [10 + i for i in range(len(text))]}

    class _DummyModel:
        def __init__(self):
            self.config = SimpleNamespace(use_grad_checkpoint=2)

        def eval(self):
            pass

        def generate(self, *, inputs, max_new_tokens, **kwargs):
            bs = inputs.shape[0]
            # Emit [99, 2, 0] for every row
            gen = torch.tensor([[99, 2, 0]] * bs, dtype=torch.long)
            return torch.cat([inputs, gen[:, :max_new_tokens]], dim=1)

    tok = _DummyTokenizer()
    mdl = _DummyModel()
    prompts = ["abcd", "ab", "abcd", "abcdef", "ab"]
    seen_batches = []

    def on_batch(idxs, items):
        seen_batches.append((list(idxs), list(items)))

    out = generate_batches_tokens(
        mdl, tok, prompts,
        max_new_tokens=3, max_total_len=64, batch_size=2,
        device="cpu", clear_cache_after=False, on_batch_complete=on_batch,
    )
    # Prompt tokenization cache: only 3 distinct strings in prompts
    assert tok.calls == 3
    assert len(seen_batches) == 3
    assert mdl.config.use_grad_checkpoint == 2
    for orig_p, (p_ids, c_ids, cap) in zip(prompts, out):
        assert len(p_ids) == len(orig_p)
        assert c_ids == [99, 2]
        assert cap is False


def test_wasi_judge_helpers_and_repetition_detector():
    # Digit-normalized 5-gram detector must catch counter loops like j=150, j=151...
    loop_thought = " ".join(f"check case j={i} gives valid answer now" for i in range(100, 140))
    assert unique_5gram_ratio(loop_thought) < 0.25

    normal_thought = (
        "We need to find the shortest path using Dijkstra algorithm with a min heap "
        "storing distance and node index while skipping stale states when popping from queue "
        "then print the final distance modulo one billion seven after checking reachability"
    )
    assert unique_5gram_ratio(normal_thought) > 0.90

    dummy_prob = {"inputs": ["1\n"], "outputs": ["2\n"], "fn_name": None}
    unclosed = score_trajectory(dummy_prob, "thinking forever without closing", thinking=True, reached_cap=True)
    assert unclosed["status"] == "unclosed_think" and unclosed["reward"] == pytest.approx(-0.50)

    nocode = score_trajectory(dummy_prob, "short thought</think>just prose no fence", thinking=True, reached_cap=False)
    assert nocode["status"] == "no_code" and nocode["reward"] == pytest.approx(-0.30)


def test_mixed_precision_fused_embed_lm_head_refresh_and_state_dict(monkeypatch):
    """Mixed FP32 embed/norms + BF16 hidden trunk (RLVR Muon layout) must share BF16 decode buffer cleanly."""
    from trainer.trainer_utils import cast_training_parameters

    monkeypatch.setenv("INSTINCT_MUON_BACKEND", "batched")
    monkeypatch.setenv("INSTINCT_MUON_MANTISSA", "1")
    model = _tiny_model(77)
    cast_training_parameters(model, "bf16")
    assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    orig_keys = set(model.state_dict().keys())

    model.eval()
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        # Reference pure BF16 forward
        ref_model = _tiny_model(77)
        ref_model.to(torch.bfloat16).eval()
        ref_logits = ref_model(x).logits.float()

    install_fused_decode_projections(model)
    assert hasattr(model.model, "_fused_embed_w") and model.model._fused_embed_w.dtype == torch.bfloat16
    assert hasattr(model, "_fused_lm_head_w") and model._fused_lm_head_w is model.model._fused_embed_w
    assert set(model.state_dict().keys()) == orig_keys

    emb_ptr = model.model._fused_embed_w.data_ptr()
    with torch.no_grad():
        got_logits = model(x).logits.float()
    assert got_logits.shape == ref_logits.shape
    assert torch.max(torch.abs(got_logits - ref_logits)).item() < 0.05

    with torch.no_grad():
        model.model.embed_tokens.weight.add_(0.1)
    refresh_fused_decode_projections(model)
    assert model.model._fused_embed_w.data_ptr() == emb_ptr
    assert torch.max(
        torch.abs(model.model._fused_embed_w.float() - model.model.embed_tokens.weight.to(torch.bfloat16).float())
    ).item() == 0.0

    # Training mode must bypass _fused_embed_w / _fused_lm_head_w and keep FP32 embed_tokens
    model.train()
    assert model.model.embed_tokens.weight.dtype == torch.float32


def test_packed_rlvr_fixed_buckets_and_ppo_epochs_parity():
    """Fixed-bucket packed DAPO with explicit old_logps must match sequential unpacked backward."""
    from trainer.train_code_rlvr import fixed_bucket_lens

    assert fixed_bucket_lens(8192) == (4096, 8192)
    assert fixed_bucket_lens(16384) == (4096, 8192, 16384)

    trajs = [
        ([3, 7, 11, 15], [21, 25, 29, 33, 37], 1.0),
        ([4, 8, 12], [18, 22, 26], -0.25),
        ([5, 9, 13, 17, 19], [31, 35, 39, 43], 0.7071),
    ]
    total_comp = sum(len(c) for _, c, _ in trajs)
    m_ref = _tiny_model(55)
    m_pack = _tiny_model(55)
    blocks = pack_trajectories(trajs, max_pack_tokens=32)

    m_pack.eval()
    old_lps = compute_packed_old_logps(
        m_pack, blocks, len(trajs), chunk_size=4, pad_id=0, pad_multiple=16,
        device="cpu", fixed_buckets=(32,),
    )
    # Perturb weights slightly so ratio != 1.0 and clipping exercises both branches
    with torch.no_grad():
        for p1, p2 in zip(m_ref.parameters(), m_pack.parameters()):
            p1.add_(0.02)
            p2.add_(0.02)

    m_ref.train()
    m_ref.zero_grad()
    ref_loss = 0.0
    for idx, (p_ids, c_ids, adv) in enumerate(trajs):
        full = torch.tensor([p_ids + c_ids], dtype=torch.long)
        lp, _ = chunked_token_logps(m_ref, full, len(p_ids), chunk_size=4, pad_id=0, pad_multiple=16)
        lp = lp.squeeze(0)
        ratio = torch.exp((lp - old_lps[idx]).clamp(-10.0, 10.0))
        clipped = torch.clamp(ratio, 0.80, 1.28)
        scaled = (-torch.minimum(ratio * adv, clipped * adv)).sum() / total_comp
        scaled.backward()
        ref_loss += float(scaled.detach().item())

    m_pack.train()
    m_pack.zero_grad()
    pack_loss = 0.0
    for block in blocks:
        bl, _, _ = packed_dapo_block_backward(
            m_pack, block, total_comp,
            epsilon_low=0.20, epsilon_high=0.28,
            old_logps_list=old_lps, chunk_size=4, pad_id=0, pad_multiple=16,
            device="cpu", fixed_buckets=(32,),
        )
        pack_loss += bl

    assert abs(pack_loss - ref_loss) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_pack.named_parameters()):
        assert torch.max(torch.abs(p1.grad - p2.grad)).item() < 1e-5, f"Grad mismatch on {n1}"


def test_sample_next_tokens_dynamic_inv_temp_and_topk():
    from model.mxfp8_cache import sample_next_tokens

    torch.manual_seed(0)
    logits = torch.randn(4, 128)
    u = torch.tensor([[0.1], [0.4], [0.7], [0.95]], dtype=torch.float32)
    t_val = 0.85
    inv_t = torch.tensor([1.0 / t_val], dtype=torch.float32)

    s_scalar = sample_next_tokens(logits, temperature=t_val, top_p=0.95, uniform_u=u)
    s_tensor = sample_next_tokens(logits, temperature=t_val, top_p=0.95, uniform_u=u, inv_temp_t=inv_t)
    assert torch.equal(s_scalar, s_tensor)

    top5_sets = [set(torch.topk(logits[i], 5).indices.tolist()) for i in range(4)]
    s_topk = sample_next_tokens(logits, temperature=t_val, top_p=0.95, top_k=5, uniform_u=u, inv_temp_t=inv_t)
    for i in range(4):
        assert int(s_topk[i].item()) in top5_sets[i]


def test_dapo_centered_advantages_and_overlong_shaping():
    from trainer.train_code_rlvr import build_rlvr_step_trajectories

    # 2 problems x 4 rollouts:
    # Problem 0: 1 clean short pass, 1 clean overlong pass, 1 wrong closed, 1 looping unclosed
    # Problem 1: 4/4 all-pass (must be skipped by boundary filter)
    gens = [
        ([1, 2], [10] * 20, False),
        ([1, 2], [10] * 98, False),  # in last 15% of max_new_tokens=100 -> soft overlong penalty
        ([1, 2], [10] * 30, False),
        ([1, 2], [10] * 50, True),
        ([3, 4], [11] * 10, False),
        ([3, 4], [11] * 10, False),
        ([3, 4], [11] * 10, False),
        ([3, 4], [11] * 10, False),
    ]
    scored = [
        {"passed": True, "status": "passed", "rep_ratio": 0.96},
        {"passed": True, "status": "passed", "rep_ratio": 0.95},
        {"passed": False, "status": "failed", "rep_ratio": 0.92},
        {"passed": False, "status": "unclosed_think", "rep_ratio": 0.55},
        {"passed": True, "status": "passed", "rep_ratio": 0.98},
        {"passed": True, "status": "passed", "rep_ratio": 0.98},
        {"passed": True, "status": "passed", "rep_ratio": 0.98},
        {"passed": True, "status": "passed", "rep_ratio": 0.98},
    ]
    active, rates = build_rlvr_step_trajectories(
        gens,
        scored,
        problems_per_step=2,
        num_generations=4,
        max_total_len=256,
        neg_ratio=0.85,
        skip_all_pass=True,
        per_problem_norm=True,
        advantage_mode="dapo_centered",
        max_new_tokens=100,
        overlong_buffer_frac=0.15,
        overlong_penalty=0.25,
    )
    assert rates == [0.5, 1.0]
    # Problem 1 all-pass skipped -> only Problem 0's 4 rollouts remain
    assert len(active) == 4
    adv_by_len = {len(c): adv for _, c, adv in active}
    assert adv_by_len[20] > adv_by_len[98] > 0.0  # short clean pass outranks overlong pass
    assert adv_by_len[30] < 0.0  # wrong closed answer gets negative advantage (true GRPO/DAPO)
    assert adv_by_len[50] < adv_by_len[30]  # looping unclosed penalized harder than clean wrong answer


def test_packed_rlvr_differentiable_entropy_and_minibatches():
    from trainer.train_code_rlvr import _run_policy_update

    trajs = [
        ([3, 7, 11], [21, 25, 29, 33], 0.8),
        ([4, 8, 12], [18, 22, 26], -0.4),
        ([5, 9, 13], [31, 35, 39, 43], 0.6),
        ([6, 10, 14], [14, 16, 20], -0.3),
    ]
    total_comp = sum(len(c) for _, c, _ in trajs)
    ent_coef = 0.05

    m_ref = _tiny_model(77)
    m_pack = _tiny_model(77)
    blocks = pack_trajectories(trajs, max_pack_tokens=32)

    m_ref.train()
    m_ref.zero_grad()
    ref_loss = 0.0
    for p_ids, c_ids, adv in trajs:
        full = torch.tensor([p_ids + c_ids], dtype=torch.long)
        lp, ent = chunked_token_logps(
            m_ref, full, len(p_ids), chunk_size=4, pad_id=0, pad_multiple=16, need_ent_grad=True
        )
        lp = lp.squeeze(0)
        ent = ent.squeeze(0)
        ratio = torch.exp((lp - lp.detach()).clamp(-10.0, 10.0))
        clipped = torch.clamp(ratio, 0.80, 1.28)
        scaled = (-torch.minimum(ratio * adv, clipped * adv) - ent_coef * ent).sum() / total_comp
        scaled.backward()
        ref_loss += float(scaled.detach().item())

    m_pack.train()
    m_pack.zero_grad()
    pack_loss = 0.0
    for block in blocks:
        bl, _, _ = packed_dapo_block_backward(
            m_pack, block, total_comp,
            epsilon_low=0.20, epsilon_high=0.28,
            old_logps_list=None, chunk_size=4, pad_id=0, pad_multiple=16,
            device="cpu", entropy_coef=ent_coef,
        )
        pack_loss += bl

    assert abs(pack_loss - ref_loss) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_pack.named_parameters()):
        assert torch.max(torch.abs(p1.grad - p2.grad)).item() < 1e-5, f"Ent grad mismatch on {n1}"

    # Verify multi-minibatch update executes cleanly and modifies weights
    m_mb = _tiny_model(77)
    w_before = m_mb.lm_head.weight.detach().clone()
    opt = torch.optim.AdamW(m_mb.parameters(), lr=1e-2)
    loss_v, ent_v, _ = _run_policy_update(
        m_mb, opt, trajs,
        ppo_epochs=1, epsilon_low=0.20, epsilon_high=0.28,
        pack_update_tokens=32, pad_id=0, chunk_size=4,
        ppo_minibatches=2, entropy_coef=0.02, device="cpu", shuffle_seed=123,
    )
    assert np.isfinite(loss_v) and ent_v > 0.0
    assert not torch.equal(w_before, m_mb.lm_head.weight)


def test_mgpo_frontier_curriculum_weights_and_check_guest():
    import random as _rnd
    from trainer.train_code_rlvr import sample_rlvr_batch
    from scripts.wasi_lcb_judge import judge_code_wasi

    frontier_p = {"id": "p_front"}
    mastered_p = {"id": "p_easy"}
    stats = {"p_front": [16, 8], "p_easy": [16, 16]}
    rng = _rnd.Random(42)
    picks = [
        sample_rlvr_batch(
            rng, [([frontier_p, mastered_p], 1.0)], 1, curriculum_mode="mgpo", prob_stats=stats
        )[0]["id"]
        for _ in range(200)
    ]
    assert picks.count("p_front") > 160

    lc_prob = {
        "inputs": [],
        "outputs": [],
        "test_prelude": "from typing import List\n",
        "test_code": "def check(candidate):\n    assert candidate([2, 7], 9) == [0, 1]\n",
        "entry_point": "Solution().twoSum",
    }
    ok_code = "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        return [0, 1]\n"
    bad_code = "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        return [1, 1]\n"
    assert judge_code_wasi(lc_prob, ok_code, timeout_s=3)["passed"] is True
    assert judge_code_wasi(lc_prob, bad_code, timeout_s=3)["passed"] is False


def test_dapo_overlong_filtering_and_length_norm_neg():
    """DAPO Overlong Filtering masks non-loop cap truncations while still penalizing loops,
    and length_norm_neg equalizes total negative mass across short vs long failed traces."""
    from trainer.train_code_rlvr import build_rlvr_step_trajectories

    gens = [
        ([1, 2], [10] * 10, False),   # clean pass
        ([1, 2], [11] * 80, True),    # non-looping cap truncation (must be masked!)
        ([1, 2], [12] * 60, True),    # looping cap truncation (must still be penalized!)
        ([1, 2], [13] * 20, False),   # short wrong code
    ]
    scored = [
        {"passed": True, "rep_ratio": 0.96, "status": "passed"},
        {"passed": False, "rep_ratio": 0.94, "status": "unclosed_think"},
        {"passed": False, "rep_ratio": 0.55, "status": "unclosed_think"},
        {"passed": False, "rep_ratio": 0.95, "status": "failed"},
    ]
    trajs, _ = build_rlvr_step_trajectories(
        gens, scored, problems_per_step=1, num_generations=4, max_total_len=200,
        neg_ratio=1.0, advantage_mode="dapo_centered",
        mask_truncated_nonloop=True, length_norm_neg=True,
    )
    # Non-looping cap truncation (token 11) must be completely excluded!
    comp_tokens = [c[0] for _, c, _ in trajs]
    assert 10 in comp_tokens
    assert 11 not in comp_tokens
    assert 12 in comp_tokens
    assert 13 in comp_tokens

    # Test equal negative mass on equal-reward short vs long failed traces under length_norm_neg=True
    gens2 = [
        ([1, 2], [10] * 10, False),
        ([1, 2], [20] * 10, False),  # short wrong (r=0)
        ([1, 2], [30] * 50, False),  # 5x longer wrong (r=0)
    ]
    scored2 = [
        {"passed": True, "rep_ratio": 0.96, "status": "passed"},
        {"passed": False, "rep_ratio": 0.95, "status": "failed"},
        {"passed": False, "rep_ratio": 0.95, "status": "failed"},
    ]
    trajs2, _ = build_rlvr_step_trajectories(
        gens2, scored2, problems_per_step=1, num_generations=3, max_total_len=200,
        neg_ratio=1.0, advantage_mode="dapo_centered", length_norm_neg=True,
    )
    neg_masses = {c[0]: abs(w) * len(c) for _, c, w in trajs2 if w < 0}
    assert abs(neg_masses[20] - neg_masses[30]) < 1e-6


@pytest.mark.parametrize("other_len", [100, 8000])
def test_length_bonus_uses_only_eligible_passes(other_len):
    from trainer.train_code_rlvr import build_rlvr_step_trajectories

    # The third pass is outside the clean [800, 1100] range. Its diversity
    # earns the ordinary pass reward, but it cannot participate in ranking.
    gens = [([1], [i] * n, False) for i, n in enumerate([800, 1100, other_len, 250])]
    scored = [
        {"passed": True, "rep_ratio": 0.90, "status": "passed"},
        {"passed": True, "rep_ratio": 0.85, "status": "passed"},
        {"passed": True, "rep_ratio": 0.63, "status": "passed"},
        {"passed": False, "rep_ratio": 0.90, "status": "failed"},
    ]
    active, _ = build_rlvr_step_trajectories(
        gens, scored, problems_per_step=1, num_generations=4, max_total_len=16384,
        advantage_mode="dapo_centered", pass_len_bonus=0.15,
    )
    weights = {c[0]: w for _, c, w in active}
    assert weights[0] > weights[2] > weights[1] > 0
    assert weights[2] == pytest.approx(1.0 - (3.0 - 0.25) / 4)
    assert weights[0] - weights[1] == pytest.approx(0.15)
    assert weights[3] < 0


def test_skip_all_pass_after_masking_prevents_length_only_update():
    from trainer.train_code_rlvr import build_rlvr_step_trajectories

    gens = [([1], [1] * 800, False), ([1], [2] * 3000, False), ([1], [3] * 4000, True)]
    scored = [
        {"passed": True, "rep_ratio": 0.90, "status": "passed"},
        {"passed": True, "rep_ratio": 0.88, "status": "passed"},
        {"passed": False, "rep_ratio": 0.83, "status": "unclosed_think"},
    ]
    kwargs = dict(problems_per_step=1, num_generations=3, max_total_len=4096,
                  advantage_mode="dapo_centered", pass_len_bonus=0.15,
                  mask_truncated_nonloop=True)
    active, rates = build_rlvr_step_trajectories(gens, scored, skip_all_pass=True, **kwargs)
    assert rates == [2 / 3]
    assert active == []
    opt_in, _ = build_rlvr_step_trajectories(gens, scored, skip_all_pass=False, **kwargs)
    assert [c[0] for _, c, _ in opt_in] == [1]


def test_strict_pass_gate_and_correctness_first_pass_len_bonus():
    """Verify wrong rollouts NEVER get positive advantage under strict_pass_gate=True,
    and pass_len_bonus rewards concise passing traces only when >=2 clean passes exist."""
    from trainer.train_code_rlvr import build_rlvr_step_trajectories

    # 1 pass + 1 wrong closed + 6 looping unclosed => mean_r < r_failed
    gens = [
        ([1, 2], [10] * 40, False),   # pass
        ([1, 2], [20] * 25, False),   # wrong closed code
    ] + [([1, 2], [30 + i] * 60, True) for i in range(6)]
    scored = [
        {"passed": True, "rep_ratio": 0.96, "status": "passed"},
        {"passed": False, "rep_ratio": 0.95, "status": "failed"},
    ] + [{"passed": False, "rep_ratio": 0.50, "status": "unclosed_think"} for _ in range(6)]

    trajs, _ = build_rlvr_step_trajectories(
        gens, scored, problems_per_step=1, num_generations=8, max_total_len=200,
        neg_ratio=1.0, advantage_mode="dapo_centered",
        strict_pass_gate=True, pass_len_bonus=0.25, length_norm_pos=True,
    )
    by_tok = {c[0]: w for _, c, w in trajs}
    assert by_tok[10] > 0.0
    # Wrong closed rollout (tok 20) MUST NOT get positive advantage!
    assert 20 not in by_tok or by_tok[20] <= 0.0
    # Looping unclosed rollouts MUST still receive negative advantage
    assert all(by_tok[30 + i] < 0.0 for i in range(6))

    # 2 clean passing traces of different lengths (400 vs 1200) + 2 failed => shorter pass > longer pass
    gens_len = [
        ([1, 2], [10] * 400, False),
        ([1, 2], [11] * 1200, False),
        ([1, 2], [20] * 600, False),
        ([1, 2], [21] * 600, False),
    ]
    scored_len = [
        {"passed": True, "rep_ratio": 0.95, "status": "passed"},
        {"passed": True, "rep_ratio": 0.95, "status": "passed"},
        {"passed": False, "rep_ratio": 0.95, "status": "failed"},
        {"passed": False, "rep_ratio": 0.95, "status": "failed"},
    ]
    trajs_len, _ = build_rlvr_step_trajectories(
        gens_len, scored_len, problems_per_step=1, num_generations=4, max_total_len=2000,
        neg_ratio=1.0, advantage_mode="dapo_centered",
        strict_pass_gate=True, pass_len_bonus=0.25, length_norm_pos=True,
    )
    w_map = {c[0]: w for _, c, w in trajs_len}
    assert w_map[10] > w_map[11] > 0.0
    assert w_map[20] < 0.0 and w_map[21] < 0.0


def test_wasi_judge_and_rlvr_correctness_over_short_wrong(monkeypatch):
    """Long correct passing reasoning (typical digit_u5 ~0.65-0.80) must get full +1.0 reward
    and strictly positive advantage, while short wrong code gets strictly negative reward (never >= 0)."""
    import scripts.wasi_lcb_judge as wj
    from trainer.train_code_rlvr import build_rlvr_step_trajectories

    dummy_prob = {"inputs": ["1\n", "2\n"], "outputs": ["2\n", "4\n"], "fn_name": None}
    # Realistic clean long passing CoT with digit_u5 in [0.60, 0.85] (unique algorithmic words + repeated trace)
    unique_body = " ".join(f"tok_{chr(97 + (i // 26) % 26)}{chr(97 + i % 26)}" for i in range(120))
    traced_cases = " ".join(
        f"check state transition at index {i} updates running total cleanly" for i in range(5)
    )
    long_thought = f"{unique_body} {traced_cases}"
    long_raw = f"{long_thought}</think>\n```python\nprint(int(input())*2)\n```"
    short_raw = "quick guess</think>\n```python\nprint(0)\n```"

    monkeypatch.setattr(
        wj,
        "judge_code_wasi",
        lambda prob, code, timeout_s=2: (
            {"status": "passed", "passed": True, "tests_passed": 2, "tests": 2}
            if "*2" in code
            else {"status": "failed", "passed": False, "tests_passed": 1, "tests": 2}
        ),
    )
    sc_long = wj.score_trajectory(dummy_prob, long_raw, thinking=True, reached_cap=False)
    sc_wrong = wj.score_trajectory(dummy_prob, short_raw, thinking=True, reached_cap=False)
    assert sc_long["passed"] is True
    assert 0.50 <= sc_long["rep_ratio"] < 0.88
    assert sc_long["reward"] == pytest.approx(1.0)
    assert sc_wrong["passed"] is False
    assert sc_wrong["reward"] <= -0.25  # strictly negative, never >= 0!

    # In build_rlvr_step_trajectories, a passing trace with rep=0.72 must NEVER land in prob_neg
    gens = [
        ([1, 2], [10] * 100, False),  # short pass
        ([1, 2], [11] * 100, False),  # short pass
        ([1, 2], [12] * 900, False),  # long pass with typical digit_u5=0.72
        ([1, 2], [20] * 80, False),   # short wrong
    ]
    scored = [
        {"passed": True, "rep_ratio": 0.96, "status": "passed"},
        {"passed": True, "rep_ratio": 0.95, "status": "passed"},
        {"passed": True, "rep_ratio": 0.72, "status": "passed"},
        {"passed": False, "rep_ratio": 0.98, "status": "failed"},
    ]
    trajs, _ = build_rlvr_step_trajectories(
        gens, scored, problems_per_step=1, num_generations=4, max_total_len=2000,
        neg_ratio=1.0, advantage_mode="dapo_centered", strict_pass_gate=True,
    )
    w_map = {c[0]: w for _, c, w in trajs}
    assert w_map[12] > 0.0 and w_map[12] == pytest.approx(w_map[10], rel=1e-5)
    assert w_map[20] < 0.0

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
)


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

"""Unit tests for fused decode kernels, unfused-weight release, and paged MXFP8 KV cache."""
from __future__ import annotations

import pytest
import torch

from model.model_instinct import InstinctConfig, InstinctForCausalLM, RMSNorm, apply_rotary_pos_emb
from model.inference_runtime import (
    install_fused_decode_projections,
    refresh_fused_decode_projections,
    release_unfused_eval_projections,
)


def _tiny_dense_model(device: str = "cpu", dtype: torch.dtype = torch.float32) -> InstinctForCausalLM:
    cfg = InstinctConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        max_position_embeddings=256,
        use_moe=False,
        flash_attn=True,
    )
    model = InstinctForCausalLM(cfg).to(device=device, dtype=dtype)
    model.eval()
    return model


def test_release_unfused_eval_projections_reclaims_and_guards_refresh():
    model = _tiny_dense_model("cpu", torch.float32)
    qkv_n, gu_n = install_fused_decode_projections(model)
    assert qkv_n == 2 and gu_n == 2

    freed = release_unfused_eval_projections(model)
    assert freed > 0
    assert getattr(model, "_unfused_eval_released", False) is True

    # Forward still works cleanly using fused buffers!
    ids = torch.randint(0, 256, (2, 8))
    with torch.inference_mode():
        out = model(ids, logits_to_keep=1)
    assert out.logits.shape == (2, 1, 256)

    # Refresh must fail fast instead of copying empty tensors.
    with pytest.raises(RuntimeError, match="release_unfused_eval_projections"):
        refresh_fused_decode_projections(model)


def test_release_unfused_eval_projections_rejects_train_mode():
    model = _tiny_dense_model("cpu", torch.float32)
    install_fused_decode_projections(model)
    model.train()
    with pytest.raises(RuntimeError, match="model.eval"):
        release_unfused_eval_projections(model)


def test_choose_decode_splits_long_context_and_env_override(monkeypatch):
    from model.mxfp8_cache import _choose_decode_splits

    dev = torch.device("cpu")
    monkeypatch.delenv("INSTINCT_DECODE_SPLITS", raising=False)
    # Short 4K high-batch nothink keeps splits=1 (no merge overhead).
    assert _choose_decode_splits(105, 4, 4096, 64, dev, sm_count=70) == 1
    # 16K continuous batching on 70-SM RTX 5070 Ti splits straggler slots across 8 SMs.
    assert _choose_decode_splits(28, 4, 16384, 64, dev, sm_count=70) == 8
    assert _choose_decode_splits(64, 4, 16384, 64, dev, sm_count=70) == 8
    # 10K OPD rollouts on 170-SM RTX 5090 saturates SMs with 8 splits.
    assert _choose_decode_splits(32, 4, 10240, 64, dev, sm_count=170) == 8
    # Explicit env override takes precedence (rounded up to power of 2, capped by tiles).
    monkeypatch.setenv("INSTINCT_DECODE_SPLITS", "1")
    assert _choose_decode_splits(28, 4, 16384, 64, dev, sm_count=70) == 1
    monkeypatch.setenv("INSTINCT_DECODE_SPLITS", "4")
    assert _choose_decode_splits(28, 4, 16384, 64, dev, sm_count=70) == 4


@pytest.mark.gpu
def test_fused_add_rmsnorm_matches_pytorch_bf16():
    from model.inference_kernels import fused_add_rmsnorm

    torch.manual_seed(0)
    x = torch.randn((16, 1, 1536), device="cuda", dtype=torch.bfloat16)
    r = torch.randn((16, 1, 1536), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((1536,), device="cuda", dtype=torch.bfloat16)
    eps = 1e-6

    h_ref = x + r
    y_ref = (w * (h_ref.float() * torch.rsqrt(h_ref.float().square().mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
    h_got, y_got = fused_add_rmsnorm(x, r, w, eps)

    assert torch.equal(h_got, h_ref)
    assert (y_got.float() - y_ref.float()).abs().max().item() <= 1e-2


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 96, 128])
def test_fused_qkv_norm_rope_store_and_paged_decode_parity(head_dim: int):
    from model.inference_kernels import fused_qkv_norm_rope_store_mxfp8
    from model.mxfp8_cache import (
        MXFP8Cache,
        PAGED_KV_BLOCK_SIZE,
        PagedMXFP8Cache,
        paged_gqa_attention,
        static_gqa_attention,
    )

    torch.manual_seed(42)
    B, Hq, Hkv, cap = 8, 8, 4, 256
    eps = 1e-6
    qkv = torch.randn((B, 1, (Hq + 2 * Hkv) * head_dim), device="cuda", dtype=torch.bfloat16)
    qn = RMSNorm(head_dim, eps=eps).to("cuda", torch.bfloat16)
    kn = RMSNorm(head_dim, eps=eps).to("cuda", torch.bfloat16)
    qn.weight.data.uniform_(0.5, 1.5)
    kn.weight.data.uniform_(0.5, 1.5)
    theta = torch.randn((B, 1, head_dim), device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(theta), torch.sin(theta)
    pos = torch.randint(0, cap, (B, 1), device="cuda", dtype=torch.long)

    # Reference eager norm + RoPE + MXFP8 store
    rq, rk, rv = qkv.split((Hq * head_dim, Hkv * head_dim, Hkv * head_dim), dim=-1)
    rq = qn(rq.view(B, 1, Hq, head_dim))
    rk = kn(rk.view(B, 1, Hkv, head_dim))
    rv = rv.view(B, 1, Hkv, head_dim)
    rq, rk = apply_rotary_pos_emb(rq, rk, cos, sin)

    c_ref = MXFP8Cache(cap, [(Hkv, head_dim)], "cuda", B)
    c_ref.layers[0].append(rk, rv, pos)

    # Fused contiguous store
    c_got = MXFP8Cache(cap, [(Hkv, head_dim)], "cuda", B)
    q_got = fused_qkv_norm_rope_store_mxfp8(
        qkv, qn.weight, kn.weight, cos, sin, pos,
        c_got.layers[0].key, c_got.layers[0].value,
        c_got.layers[0].key_scale, c_got.layers[0].value_scale,
        num_heads=Hq, num_kv_heads=Hkv, head_dim=head_dim, eps=eps,
    )
    assert (q_got.float() - rq.float()).abs().max().item() <= 4e-3

    # Fused paged store + paged decode vs contiguous decode parity
    pages_per_seq = cap // PAGED_KV_BLOCK_SIZE
    num_pages = B * pages_per_seq
    pc = PagedMXFP8Cache(num_pages, cap, [(Hkv, head_dim)], "cuda", B)
    perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    pc.block_table.copy_(perm.view(B, pages_per_seq))
    # Populate full history identically in contiguous & paged caches
    k_all = torch.randn((B, cap, Hkv, head_dim), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    v_all = torch.randn((B, cap, Hkv, head_dim), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    ks_all = torch.randint(122, 130, (B, cap, Hkv, head_dim // 32), device="cuda", dtype=torch.uint8)
    vs_all = torch.randint(122, 130, (B, cap, Hkv, head_dim // 32), device="cuda", dtype=torch.uint8)
    c_got.layers[0].key.copy_(k_all)
    c_got.layers[0].value.copy_(v_all)
    c_got.layers[0].key_scale.copy_(ks_all)
    c_got.layers[0].value_scale.copy_(vs_all)
    pc.layers[0].key[perm] = k_all.view(num_pages, PAGED_KV_BLOCK_SIZE, Hkv, head_dim)
    pc.layers[0].value[perm] = v_all.view(num_pages, PAGED_KV_BLOCK_SIZE, Hkv, head_dim)
    pc.layers[0].key_scale[perm] = ks_all.view(num_pages, PAGED_KV_BLOCK_SIZE, Hkv, head_dim // 32)
    pc.layers[0].value_scale[perm] = vs_all.view(num_pages, PAGED_KV_BLOCK_SIZE, Hkv, head_dim // 32)

    pad_s = torch.zeros((B, 1), device="cuda", dtype=torch.long)
    fin = torch.zeros((B,), device="cuda", dtype=torch.bool)
    out_c = static_gqa_attention(
        q_got, c_got.layers[0].key, c_got.layers[0].value,
        c_got.layers[0].key_scale, c_got.layers[0].value_scale, pad_s, pos, fin,
    )
    out_p = paged_gqa_attention(
        q_got, pc.layers[0].key, pc.layers[0].value,
        pc.layers[0].key_scale, pc.layers[0].value_scale,
        pc.block_table, pad_s, pos, fin, cap,
    )
    assert torch.equal(out_c, out_p)


@pytest.mark.gpu
def test_generate_continuous_sampled_cuda_graph_determinism_and_diversity():
    from model.inference_runtime import optimize_inference
    from model.mxfp8_cache import generate_continuous

    class _DummyTokenizer:
        eos_token_id = 2

        def __call__(self, text, truncation=False):
            return {"input_ids": [int(x) for x in text.split()]}

        def decode(self, ids, skip_special_tokens=True):
            toks = [i for i in ids if not (skip_special_tokens and i == self.eos_token_id)]
            return " ".join(str(i) for i in toks)

    torch.manual_seed(123)
    model = _tiny_dense_model("cuda", torch.bfloat16)
    model = optimize_inference(model, "auto")
    tok = _DummyTokenizer()
    jobs = [
        {"task_id": "p0", "sample": s, "text": "10 11 12 13 14 15 16 17"}
        for s in range(6)
    ]

    run1 = {
        j["sample"]: (resp, cnt)
        for j, resp, cnt, _ in generate_continuous(
            model, tok, jobs, context=48, batch_size=4,
            temperature=0.8, top_p=0.95, seed=42, check_interval=4, paged=True, verbose=False,
        )
    }
    run2 = {
        j["sample"]: (resp, cnt)
        for j, resp, cnt, _ in generate_continuous(
            model, tok, jobs, context=48, batch_size=4,
            temperature=0.8, top_p=0.95, seed=42, check_interval=4, paged=True, verbose=False,
        )
    }
    assert run1 == run2, "Same seed must produce identical sampled outputs"
    assert len({resp for resp, _ in run1.values()}) > 1, "Sampling must produce diverse replies across samples"

    # Greedy mode remains exact and identical across identical prompts.
    greedy_run = {
        j["sample"]: resp
        for j, resp, _, _ in generate_continuous(
            model, tok, jobs[:3], context=48, batch_size=3,
            temperature=0.0, top_p=1.0, seed=42, check_interval=4, paged=True, verbose=False,
        )
    }
    assert len(set(greedy_run.values())) == 1


@pytest.mark.gpu
def test_rlvr_two_warp_attention_mixed_lengths(monkeypatch):
    from model.mxfp8_cache import PagedMXFP8Cache

    monkeypatch.setenv("INSTINCT_DECODE_SPLITS", "4")
    torch.manual_seed(581)
    b, cap = 48, 2048
    pages = b * (cap // 64)
    cache = PagedMXFP8Cache(pages, cap, [(4, 96)], "cuda", b)
    cache.block_table.copy_(torch.randperm(pages, device="cuda").reshape(b, -1))
    layer = cache.layers[0]
    for t in (layer.key, layer.value):
        t.copy_(torch.randn(t.shape, dtype=torch.bfloat16, device=t.device))
    for t in (layer.key_scale, layer.value_scale):
        t.random_(123, 128)
    q = torch.randn(b, 1, 16, 96, device="cuda", dtype=torch.bfloat16)
    pos = torch.linspace(0, cap - 1, b, device="cuda").long().unsqueeze(1)
    cache.finished[::7] = True
    args = (q, layer.key, layer.value, cache.pad_starts, pos, cache.finished)
    baseline = layer.attention(*args)
    layer.decode_warps = 2
    fast = layer.attention(*args)
    assert cache.slot_view(0, 1).layers[0].decode_warps == 2
    torch.testing.assert_close(fast, baseline, atol=2e-3, rtol=1e-2)
    assert torch.count_nonzero(fast[::7]) == 0


@pytest.mark.gpu
def test_persistent_paged_rollout_engine_broadcast_temp_and_refresh(monkeypatch):
    from model.inference_runtime import optimize_inference, refresh_fused_decode_projections
    from model.mxfp8_cache import PersistentPagedRolloutEngine
    from trainer.trainer_utils import cast_training_parameters

    class _DummyTokenizer:
        eos_token_id = 2

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [int(x) for x in text.split()]}

    monkeypatch.setenv("INSTINCT_MUON_BACKEND", "batched")
    monkeypatch.setenv("INSTINCT_MUON_MANTISSA", "1")
    torch.manual_seed(321)
    model = _tiny_dense_model("cuda", torch.float32)
    cast_training_parameters(model, "bf16")
    model = optimize_inference(model, "auto")
    assert hasattr(model.model, "_fused_add_rmsnorm")
    assert hasattr(model.model, "_fused_embed_w")
    assert getattr(model, "_fused_lm_head_w", None) is model.model._fused_embed_w

    tok = _DummyTokenizer()
    engine = PersistentPagedRolloutEngine(
        model, tok, context=64, batch_size=6, check_interval=4, kv_budget_gb=0.1, verbose=False,
    )
    prompts = ["10 11 12 13 14 15"] * 4 + ["20 21 22 23"] * 4
    seen = []
    out1 = engine.generate_tokens(
        prompts, max_new_tokens=12, temperature=0.85, top_p=0.95, seed=7,
        on_complete=lambda idx, item: seen.append(idx),
    )
    assert len(seen) == len(prompts)
    assert all(1 <= len(c) <= 12 for _, c, _ in out1)
    assert engine.last_preemptions == engine.last_discarded_tokens == 0
    engine.last_preemptions, engine.last_discarded_tokens = 1, 9
    assert engine.generate_tokens([], max_new_tokens=12) == []
    assert engine.last_preemptions == engine.last_discarded_tokens == 0
    # Different temperatures must reuse the EXACT same sampled CUDA graph without recapturing
    g_ref = engine._sampled_graph
    out2 = engine.generate_tokens(prompts, max_new_tokens=10, temperature=1.05, top_p=0.95, seed=8)
    assert engine._sampled_graph is g_ref
    assert all(1 <= len(c) <= 10 for _, c, _ in out2)
    # Greedy validation graph works on the exact same engine
    g_out = engine.generate_tokens(["10 11 12 13 14 15"] * 3, max_new_tokens=8, temperature=0.0)
    assert g_out[0][1] == g_out[1][1] == g_out[2][1]
    # Simulated in-place optimizer step + refresh keeps CUDA graph valid
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight.add_(0.05)
        model.model.embed_tokens.weight.add_(0.05)
    refresh_fused_decode_projections(model)
    g_out_after = engine.generate_tokens(["10 11 12 13 14 15"] * 2, max_new_tokens=8, temperature=0.0)
    assert g_out_after[0][1] == g_out_after[1][1]
    engine.clear()

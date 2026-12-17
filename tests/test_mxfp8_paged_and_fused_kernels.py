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

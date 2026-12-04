"""Tests for scripts/convert_cublas_checkpoint.py (.npz <-> .pth conversion)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import datasets  # noqa: F401 - Windows DLL ordering before torch
import numpy as np
import pytest
import torch

from model.model_instinct import InstinctConfig, InstinctForCausalLM
from scripts.convert_cublas_checkpoint import npz_to_pth, pth_to_npz

ROOT = Path(__file__).resolve().parents[1]


def _tiny_v3_cfg() -> dict:
    return dict(
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        flash_attn=False,
        use_grad_checkpoint=5,
        native_fp8_recipe='mxfp8_experimental',
        native_mxfp8_cache_ffn=True,
        selective_cache_mib=1024,
    )


def test_npz_to_pth_decodes_bf16_keys_writes_sanitized_sidecar_and_loads_strict(tmp_path: Path):
    cfg = _tiny_v3_cfg()
    clean_cfg = {k: v for k, v in cfg.items() if not k.startswith(('native_', 'selective_cache_'))}
    clean_cfg['use_grad_checkpoint'] = 0
    ref = InstinctForCausalLM(InstinctConfig(**clean_cfg)).eval()

    arrays = {}
    bf16_keys = []
    for name, tensor in ref.state_dict().items():
        key = f'model/{name}'
        if tensor.ndim == 2:
            t_bf16 = tensor.detach().cpu().to(torch.bfloat16).contiguous()
            arrays[key] = t_bf16.view(torch.uint16).numpy().copy()
            bf16_keys.append(key)
        else:
            arrays[key] = tensor.detach().cpu().float().numpy().copy()
    meta = {'format': 'instinct-cublas-v1', 'config': cfg, 'bf16_keys': sorted(bf16_keys)}
    arrays['__metadata__'] = np.asarray(json.dumps(meta))

    npz_path = tmp_path / 'v3_weights.npz'
    pth_path = tmp_path / 'v3_weights.pth'
    np.savez(npz_path, **arrays)

    npz_to_pth(str(npz_path), str(pth_path), dtype='auto')

    sd = torch.load(pth_path, map_location='cpu', weights_only=True)
    assert len(sd) == len(ref.state_dict())
    for name, tensor in sd.items():
        assert tensor.dtype != torch.uint16, f'{name} leaked raw uint16 instead of bfloat16'
        if f'model/{name}' in bf16_keys:
            assert tensor.dtype == torch.bfloat16
            expected = ref.state_dict()[name].to(torch.bfloat16)
            assert torch.equal(tensor, expected)
        else:
            assert tensor.dtype == torch.float32
            assert torch.equal(tensor, ref.state_dict()[name].float())

    sidecar = pth_path.with_suffix('.json')
    assert sidecar.is_file()
    loaded_cfg = json.loads(sidecar.read_text(encoding='utf-8'))
    assert loaded_cfg['vocab_size'] == 128
    assert loaded_cfg['use_grad_checkpoint'] == 0
    assert not any(k.startswith(('native_', 'selective_cache_')) for k in loaded_cfg)

    reloaded = InstinctForCausalLM(InstinctConfig(**loaded_cfg)).eval()
    reloaded.load_state_dict(sd, strict=True)


def test_npz_to_pth_reconstructs_exact_fp32_from_muon_mantissa_and_master(tmp_path: Path):
    rng = np.random.default_rng(123)
    w_hidden = rng.normal(size=(8, 8)).astype(np.float32)
    bits = w_hidden.view(np.uint32)
    hi = (bits >> np.uint32(16)).astype(np.uint16)
    lo = (bits & np.uint32(0xFFFF)).astype(np.uint16)

    w_embed = rng.normal(size=(16, 8)).astype(np.float32)
    embed_hi = (w_embed.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    meta = {
        'format': 'instinct-cublas-v1',
        'bf16_keys': [
            'model/model.embed_tokens.weight',
            'model/model.layers.0.mlp.gate_proj.weight',
        ],
    }
    npz_path = tmp_path / 'resume.npz'
    np.savez(
        npz_path,
        **{
            'model/model.layers.0.mlp.gate_proj.weight': hi,
            'optimizer/model/model.layers.0.mlp.gate_proj.weight/mantissa': lo,
            'model/model.embed_tokens.weight': embed_hi,
            'optimizer/model/model.embed_tokens.weight/master': w_embed,
            '__metadata__': np.asarray(json.dumps(meta)),
        },
    )

    out_fp32 = tmp_path / 'exact_fp32.pth'
    npz_to_pth(str(npz_path), str(out_fp32), dtype='fp32', reconstruct_fp32=True, write_sidecar=False)
    sd = torch.load(out_fp32, map_location='cpu', weights_only=True)
    assert sd['model.layers.0.mlp.gate_proj.weight'].dtype == torch.float32
    np.testing.assert_array_equal(sd['model.layers.0.mlp.gate_proj.weight'].numpy(), w_hidden)
    np.testing.assert_array_equal(sd['model.embed_tokens.weight'].numpy(), w_embed)


def test_pth_to_npz_preserves_bf16_and_sidecar_config_and_rejects_jax_format(tmp_path: Path):
    pth_path = tmp_path / 'src.pth'
    cfg = {'vocab_size': 24576, 'hidden_size': 32}
    pth_path.with_suffix('.json').write_text(json.dumps(cfg), encoding='utf-8')
    bf16_w = torch.randn(8, 8, dtype=torch.bfloat16)
    fp32_w = torch.randn(8, dtype=torch.float32)
    torch.save({'_orig_mod.w_bf16': bf16_w, 'module.w_fp32': fp32_w}, pth_path)

    npz_path = tmp_path / 'dst.npz'
    pth_to_npz(str(pth_path), str(npz_path), dtype='auto')
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z['__metadata__']))
        assert meta['format'] == 'instinct-cublas-v1'
        assert meta['config'] == cfg
        assert meta['bf16_keys'] == ['model/w_bf16']
        assert z['model/w_bf16'].dtype == np.uint16
        assert z['model/w_fp32'].dtype == np.float32
        restored = torch.from_numpy(z['model/w_bf16'].copy()).view(torch.bfloat16)
        assert torch.equal(restored, bf16_w)

    jax_npz = tmp_path / 'jax.npz'
    np.savez(jax_npz, __metadata__=np.asarray(json.dumps({'format': 'instinct-jax-v1'})))
    with pytest.raises(ValueError, match='instinct-cublas-v1'):
        npz_to_pth(str(jax_npz), str(tmp_path / 'bad.pth'))


def test_cli_roundtrip_subprocess(tmp_path: Path):
    src = tmp_path / 'cli_in.pth'
    mid = tmp_path / 'cli_mid.npz'
    dst = tmp_path / 'cli_out.pth'
    t = torch.randn(4, 4, dtype=torch.bfloat16)
    torch.save({'layer.weight': t}, src)
    script = ROOT / 'scripts' / 'convert_cublas_checkpoint.py'
    subprocess.run([sys.executable, str(script), '--input', str(src), '--output', str(mid)], check=True)
    subprocess.run([sys.executable, str(script), '--input', str(mid), '--output', str(dst)], check=True)
    out = torch.load(dst, map_location='cpu', weights_only=True)
    assert out['layer.weight'].dtype == torch.bfloat16
    assert torch.equal(out['layer.weight'], t)

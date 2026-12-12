"""CPU-only tests for Model Soup checkpoint extraction/averaging and Muon FP32 scaled-gradient precision."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from model.dense_cublas import checkpoint
from model.dense_cublas.autograd import Engine
from model.dense_cublas.model import Model
from model.dense_cublas.optim import Optimizer
from scripts.average_cublas_checkpoints import (
    _bf16_u16_to_fp32,
    _fp32_to_bf16_u16,
    average_checkpoints,
    extract_weights_from_resume,
)


from tests.test_prepare_cublas_stage2_resume import _build_real_stage1_resume, _DummyCpuBackend


def _make_resume_ckpt(path: Path, seed: int, steps: int, tokens: int) -> tuple[dict[str, np.ndarray], dict]:
    _, _, cfg = _build_real_stage1_resume(path, num_hidden_layers=2, muon_momentum_dtype='fp32')
    rng = np.random.default_rng(seed)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['__metadata__']))
        bf16_keys = set(meta.get('bf16_keys', ()))
        meta['progress']['steps'] = steps
        meta['progress']['processed_tokens'] = tokens
        arrays = {k: z[k] for k in z.files if k != '__metadata__'}
        refs = {}
        for k, v in list(arrays.items()):
            if k.startswith('model/'):
                name = k[len('model/'):]
                if name == 'lm_head.weight' and cfg.get('tie_word_embeddings'):
                    continue
                perturbed = rng.normal(0.0, 0.25, size=v.shape).astype(np.float32)
                if k in bf16_keys:
                    u16 = _fp32_to_bf16_u16(perturbed)
                    arrays[k] = u16
                    refs[name] = _bf16_u16_to_fp32(u16)
                else:
                    arrays[k] = perturbed
                    refs[name] = perturbed
        if cfg.get('tie_word_embeddings') and 'model/lm_head.weight' in arrays:
            arrays['model/lm_head.weight'] = arrays['model/model.embed_tokens.weight'].copy()
            refs['lm_head.weight'] = refs['model.embed_tokens.weight'].copy()
    np.savez(path, **arrays, __metadata__=np.asarray(json.dumps(meta)))
    return refs, cfg


def test_extract_weights_and_average_model_soup_roundtrip(tmp_path: Path):
    r1 = tmp_path / 'resume_p85.npz'
    r2 = tmp_path / 'resume_p95.npz'
    r3 = tmp_path / 'resume_p100.npz'
    w1_ref, cfg = _make_resume_ckpt(r1, seed=11, steps=624000, tokens=10_223_616_000)
    w2_ref, _ = _make_resume_ckpt(r2, seed=22, steps=696000, tokens=11_403_264_000)
    w3_ref, _ = _make_resume_ckpt(r3, seed=33, steps=732376, tokens=11_998_528_634)

    s1 = tmp_path / 'weights_p85.npz'
    s2 = tmp_path / 'weights_p95.npz'
    ext1 = extract_weights_from_resume(r1, s1, extra_metadata={'soup_milestone_pct': 85})
    ext2 = extract_weights_from_resume(r2, s2, extra_metadata={'soup_milestone_pct': 95})
    assert ext1['steps'] == 624000
    assert ext2['steps'] == 696000
    assert s1.stat().st_size < r1.stat().st_size

    # Average mix of extracted weights-only .npz and a full resume .npz with custom EMA weights.
    soup_out = tmp_path / 'model_soup.npz'
    mix_w = [0.2, 0.3, 0.5]
    summary = average_checkpoints([s1, s2, r3], soup_out, weights=mix_w)
    assert summary['weights'] == pytest.approx(mix_w)
    assert summary['model_tensors'] == len(w1_ref)
    assert len(summary['sources']) == 3

    # Verify loadability via checkpoint.load (weights-only) and exact numerical values.
    b = _DummyCpuBackend()
    e = Engine(b, fp8=False, seed=99)
    loaded_model = Model(e, cfg, param_dtype='bf16', activation_dtype='bf16', kv_cache_dtype='fp32', seed=99, muon_mantissa=True)
    checkpoint.load(soup_out, loaded_model)
    with np.load(soup_out, allow_pickle=False) as z:
        meta = json.loads(str(z['__metadata__']))
        bf16_keys = set(meta.get('bf16_keys', ()))
        assert meta['optimizers'] == {}
        assert meta['rng'] is None
        assert len(meta['model_soup']['sources']) == 3
        for name, p in loaded_model.params.items():
            expected_f64 = (
                w1_ref[name].astype(np.float64) * 0.2
                + w2_ref[name].astype(np.float64) * 0.3
                + w3_ref[name].astype(np.float64) * 0.5
            )
            key = f'model/{name}'
            if key in bf16_keys:
                expected = _bf16_u16_to_fp32(_fp32_to_bf16_u16(expected_f64.astype(np.float32)))
            else:
                expected = expected_f64.astype(np.float32)
            np.testing.assert_array_equal(e.numpy(p), expected)


def test_average_checkpoints_rejects_mismatches_and_runs_torch_triton_free(tmp_path: Path):
    r1 = tmp_path / 'a.npz'
    r2 = tmp_path / 'b.npz'
    _make_resume_ckpt(r1, seed=1, steps=10, tokens=100)
    _make_resume_ckpt(r2, seed=2, steps=20, tokens=200)

    with pytest.raises(ValueError, match='at least two'):
        average_checkpoints([r1], tmp_path / 'out.npz')
    with pytest.raises(ValueError, match='finite and positive'):
        average_checkpoints([r1, r2], tmp_path / 'out.npz', weights=[1.0, 0.0])

    # Verify script executes in a fresh subprocess with neither torch nor triton imported.
    repo_root = Path(__file__).resolve().parents[1]
    out_p = tmp_path / 'cli_soup.npz'
    code = (
        'import sys\n'
        f'sys.path.insert(0, {str(repo_root)!r})\n'
        'from scripts.average_cublas_checkpoints import main\n'
        f'rc = main(["--inputs", {str(r1)!r}, {str(r2)!r}, "--output", {str(out_p)!r}])\n'
        'assert rc == 0\n'
        'assert "torch" not in sys.modules\n'
        'assert "triton" not in sys.modules\n'
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    res = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f'STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    assert out_p.is_file()


def test_muon_prepare_fp32_preserves_scaled_gradient_precision():
    """Under MOM_DTYPE=='fp32', prepare & prepare_tiled must NOT re-round grad*scale to BF16."""
    if os.environ.get('TRITON_INTERPRET') != '1':
        pytest.skip('CPU interpreter only (set TRITON_INTERPRET=1)')
    import triton
    from model.dense_cublas.muon import prepare, prepare_tiled

    # Verify with non-power-of-two scale (Stage 2 accumulation_steps=6 -> scale=1/6)
    rows, cols = 8, 4
    n = rows * cols
    mom = 0.95
    scale = np.float32(1.0 / 6.0)

    # Create bf16-representable grad values whose product with 1/6 is NOT exact in bf16.
    rng = np.random.default_rng(7)
    g_u16 = _fp32_to_bf16_u16(rng.uniform(0.5, 2.0, size=(rows, cols)).astype(np.float32))
    g_bf16_f32 = _bf16_u16_to_fp32(g_u16)
    old_mom = rng.uniform(-0.2, 0.2, size=(rows, cols)).astype(np.float32)

    # Use numpy arrays wrapped via Triton interpreter's pointer interface (torch tensor on CPU if available, else check source AST).
    try:
        import torch
    except ImportError:
        pytest.skip('torch CPU tensors required to invoke Triton interpreter pointer table')

    for kernel_name, kernel, grid in (
        ('prepare', prepare, (triton.cdiv(n, 1024), 1)),
        ('prepare_tiled', prepare_tiled, (triton.cdiv(rows, 32), triton.cdiv(cols, 32), 1)),
    ):
        g_t = torch.from_numpy(g_u16.copy()).view(torch.bfloat16)
        m_fp32 = torch.from_numpy(old_mom.copy())
        u_fp32 = torch.zeros((1, cols, rows), dtype=torch.bfloat16)
        table_fp32 = torch.tensor([[0, g_t.data_ptr(), m_fp32.data_ptr(), 0]], dtype=torch.int64)
        kernel[grid](table_fp32, u_fp32, float(scale), ROWS=rows, COLS=cols, MOM=mom, MOM_DTYPE='fp32')

        # Exact FP32 scaled gradient -> lerp(old, g*scale, 0.05)
        g_scaled_fp32 = (g_bf16_f32 * np.float32(scale)).astype(np.float32)
        expected_fp32 = (np.float32(0.05) * (g_scaled_fp32 - old_mom) + old_mom).astype(np.float32)
        g_scaled_bf16 = _bf16_u16_to_fp32(_fp32_to_bf16_u16(g_scaled_fp32))
        truncated_fp32 = (np.float32(0.05) * (g_scaled_bf16 - old_mom) + old_mom).astype(np.float32)

        actual_fp32 = m_fp32.numpy()
        np.testing.assert_allclose(actual_fp32, expected_fp32, rtol=1e-6, atol=1e-7, err_msg=kernel_name)
        # Confirm it strictly improved over BF16-truncated gradient rounding!
        err_vs_exact = float(np.max(np.abs(actual_fp32 - expected_fp32)))
        err_vs_trunc = float(np.max(np.abs(actual_fp32 - truncated_fp32)))
        assert err_vs_exact < err_vs_trunc / 10.0, f'{kernel_name} still appears to truncate g*scale to bf16'

        # Meanwhile MOM_DTYPE=='bf16' keeps the BF16 momentum path cleanly (within 1 BF16 ULP under Triton CPU interpret).
        m_bf16 = torch.from_numpy(_fp32_to_bf16_u16(old_mom.copy())).view(torch.bfloat16)
        u_bf16 = torch.zeros((1, cols, rows), dtype=torch.bfloat16)
        table_bf16 = torch.tensor([[0, g_t.data_ptr(), m_bf16.data_ptr(), 0]], dtype=torch.int64)
        kernel[grid](table_bf16, u_bf16, float(scale), ROWS=rows, COLS=cols, MOM=mom, MOM_DTYPE='bf16')
        old_bf16_f32 = _bf16_u16_to_fp32(_fp32_to_bf16_u16(old_mom))
        expected_bf16 = _bf16_u16_to_fp32(
            _fp32_to_bf16_u16((np.float32(0.05) * (g_scaled_bf16 - old_bf16_f32) + old_bf16_f32).astype(np.float32))
        )
        np.testing.assert_allclose(m_bf16.to(torch.float32).numpy(), expected_bf16, rtol=1e-2, atol=2e-3)

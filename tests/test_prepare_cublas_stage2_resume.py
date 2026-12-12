"""CPU-only unit tests for scripts/prepare_cublas_stage2_resume.py.

Validates:
- Streaming BF16 -> FP32 Muon momentum upcasting (bit-exact, removed from bf16_keys)
- Bit-for-bit preservation of BF16 weights, uint16 mantissas, FP32 1D norms/embeddings, AdamW m/v
- Companion AdamW beta2 update (--adam-beta2 0.95) and preserve mode (--adam-beta2 none)
- Native 16K RoPE enforcement (max_position_embeddings=16384, rope_theta=1e6, rope_scaling=None,
  inference_rope_scaling=False) and loud rejection of YaRN/LongRoPE scaling
- No-op identity copies (bf16 -> bf16, fp32 -> fp32) and rejection of lossy fp32 -> bf16 downcast
- Real model.dense_cublas.checkpoint.save() -> prepare_stage2_resume() -> checkpoint.load() roundtrip
- CLI defaults, --dry-run-metadata, and fail-closed corruption guards
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pytest

from model.dense_cublas import checkpoint
from model.dense_cublas import tensor_kernels as tk
from model.dense_cublas.autograd import Engine
from model.dense_cublas.model import Model
from model.dense_cublas.optim import Optimizer, _fp32_to_bf16_u16
from model.dense_triton import elementwise as ew
from scripts.prepare_cublas_stage2_resume import (
    _decode_bf16_u16_to_fp32,
    main as cli_main,
    prepare_stage2_resume,
    read_zip_metadata,
)


class _DummyTensor:
    """Pure-NumPy device tensor stand-in preserving exact bit storage for bf16/u16/fp32/i64."""

    _NP_DTYPE = {
        'fp32': np.float32,
        'bf16': np.uint16,
        'u16': np.uint16,
        'i64': np.int64,
        'fp16': np.float16,
    }

    def __init__(self, shape: tuple[int, ...], dtype: str, array: np.ndarray | None = None):
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.numel = int(math.prod(self.shape)) if self.shape else 1
        np_dtype = self._NP_DTYPE[dtype]
        if array is None:
            self.storage = np.zeros(self.shape, dtype=np_dtype)
        else:
            self.storage = np.ascontiguousarray(array, dtype=np_dtype).reshape(self.shape)

    def view(self, *shape):
        return _DummyTensor(tuple(shape), self.dtype, self.storage.reshape(shape))


class _DummyCpuBackend:
    """Minimal CPU-only backend supporting Engine, Model, Optimizer, and checkpoint.save/load."""

    def __init__(self):
        self.main_stream = 0
        self.weight_stream = 0
        self.kernel_options = {}
        self._mark = 0

    def empty(self, shape, dtype='fp32', zero=False):
        return _DummyTensor(tuple(shape), dtype)

    def from_numpy(self, array):
        arr = np.asarray(array)
        if arr.dtype == np.uint16:
            return _DummyTensor(arr.shape, 'u16', arr.copy())
        if arr.dtype == np.float32:
            return _DummyTensor(arr.shape, 'fp32', arr.copy())
        if arr.dtype == np.int64:
            return _DummyTensor(arr.shape, 'i64', arr.copy())
        if arr.dtype == np.float16:
            return _DummyTensor(arr.shape, 'fp16', arr.copy())
        return _DummyTensor(arr.shape, 'fp32', arr.astype(np.float32, copy=True))

    def to_numpy(self, tensor: _DummyTensor) -> np.ndarray:
        if tensor.dtype == 'bf16':
            return _decode_bf16_u16_to_fp32(tensor.storage).copy()
        return tensor.storage.copy()

    def copy_from_numpy(self, tensor: _DummyTensor, payload: np.ndarray):
        np.copyto(tensor.storage, np.ascontiguousarray(payload, dtype=tensor.storage.dtype).reshape(tensor.shape))

    def mark(self):
        self._mark += 1
        return self._mark

    def release_since(self, mark, keep=()):
        return None

    def launch(self, kernel, grid, args, **kwargs):
        if kernel is tk.fill:
            target, scalar = args
            val = scalar.value
            if target.dtype == 'bf16':
                fill_u16 = _fp32_to_bf16_u16(np.full(target.shape, val, dtype=np.float32))
                np.copyto(target.storage, fill_u16)
            elif target.dtype == 'u16':
                target.storage.fill(np.uint16(int(val)))
            else:
                target.storage.fill(val)
            return
        if kernel is ew.cast:
            src, dst = args
            if src.dtype == dst.dtype:
                np.copyto(dst.storage, src.storage)
            elif dst.dtype == 'bf16':
                src_f32 = self.to_numpy(src).astype(np.float32, copy=False)
                np.copyto(dst.storage, _fp32_to_bf16_u16(src_f32))
            elif dst.dtype == 'fp32':
                np.copyto(dst.storage, self.to_numpy(src).astype(np.float32, copy=False))
            else:
                np.copyto(dst.storage, self.to_numpy(src).astype(dst.storage.dtype, copy=False))
            return
        if kernel is tk.scaled_copy:
            src, dst, scale_scalar = args
            scale = float(scale_scalar.value)
            add = bool(kwargs.get('ADD', False))
            if dst.dtype == 'u16' and src.dtype == 'u16' and not add and scale == 1.0:
                np.copyto(dst.storage, src.storage)
                return
            src_f32 = self.to_numpy(src).astype(np.float32, copy=False) * np.float32(scale)
            if add:
                src_f32 = src_f32 + self.to_numpy(dst).astype(np.float32, copy=False)
            if dst.dtype == 'bf16':
                np.copyto(dst.storage, _fp32_to_bf16_u16(src_f32))
            elif dst.dtype == 'u16':
                np.copyto(dst.storage, src_f32.astype(np.uint16))
            else:
                np.copyto(dst.storage, src_f32.astype(dst.storage.dtype, copy=False))
            return
        raise NotImplementedError(f'unexpected kernel in CPU checkpoint test: {kernel}')


def _tiny_model_raw_config(
    *,
    num_hidden_layers: int = 2,
    max_position_embeddings: int = 4096,
    rope_theta: float = 1_000_000.0,
    rope_scaling=None,
    inference_rope_scaling: bool = False,
    use_grad_checkpoint: int = 5,
) -> dict:
    return {
        'model_architecture': 'standard',
        'hidden_size': 32,
        'intermediate_size': 64,
        'num_hidden_layers': num_hidden_layers,
        'num_attention_heads': 4,
        'num_key_value_heads': 2,
        'head_dim': 8,
        'vocab_size': 128,
        'tie_word_embeddings': True,
        'hidden_act': 'silu',
        'dropout': 0.0,
        'rms_norm_eps': 1e-6,
        'max_position_embeddings': max_position_embeddings,
        'rope_theta': rope_theta,
        'inference_rope_scaling': inference_rope_scaling,
        'rope_scaling': rope_scaling,
        'use_moe': False,
        'use_grad_checkpoint': use_grad_checkpoint,
        'flash_attn': True,
    }


def _make_fake_xz_dir(tmp_path: Path, vocab_size: int = 128) -> Path:
    ds = tmp_path / 'decay_16k_xz'
    ds.mkdir(parents=True, exist_ok=True)
    (ds / 'shard_0000.bin.xz').write_bytes(b'\x00' * 16)
    (ds / 'shard_0001.bin.xz').write_bytes(b'\x00' * 16)
    manifest = {
        'format': 'instinct-u16-bshuf-xz-v1',
        'dtype': 'uint16',
        'endianness': 'little',
        'byte_shuffle': True,
        'compression': 'xz',
        'xz_level': 6,
        'vocab_size': vocab_size,
        'eos_id': 2,
        'total_tokens': 131072,
        'tokens_per_shard': 65536,
        'shards': [
            {
                'index': 0,
                'filename': 'shard_0000.bin.xz',
                'num_tokens': 65536,
                'raw_bytes': 131072,
                'compressed_bytes': 16,
                'raw_sha256': 'a' * 64,
                'compressed_sha256': '0' * 64,
            },
            {
                'index': 1,
                'filename': 'shard_0001.bin.xz',
                'num_tokens': 65536,
                'raw_bytes': 131072,
                'compressed_bytes': 16,
                'raw_sha256': 'b' * 64,
                'compressed_sha256': '0' * 64,
            },
        ],
    }
    (ds / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return ds


def _build_real_stage1_resume(
    path: Path,
    *,
    num_hidden_layers: int = 2,
    muon_momentum_dtype: str = 'bf16',
    betas: tuple[float, float] = (0.9, 0.999),
    epoch: int = 1,
    steps: int = 3346343,
) -> tuple[Model, Optimizer, dict]:
    """Create a real Stage 1 resume .npz using model.dense_cublas.checkpoint.save()."""
    raw_cfg = _tiny_model_raw_config(
        num_hidden_layers=num_hidden_layers,
        max_position_embeddings=4096,
        rope_theta=1_000_000.0,
        rope_scaling=None,
        inference_rope_scaling=False,
        use_grad_checkpoint=5,
    )
    backend = _DummyCpuBackend()
    engine = Engine(backend, fp8=True, seed=42, fp8_filter='auto')
    model = Model(
        engine,
        raw_cfg,
        param_dtype='bf16',
        activation_dtype='bf16',
        kv_cache_dtype='fp32',
        seed=42,
        muon_mantissa=True,
    )
    opt = Optimizer(
        engine,
        model.parameters(),
        kind='muon',
        lr=3e-4,
        weight_decay=0.1,
        grad_clip=1.0,
        betas=betas,
        muon_mantissa=True,
        muon_momentum_dtype=muon_momentum_dtype,
    )

    # Populate distinct, reproducible non-zero optimizer states including BF16 edge bit patterns.
    rng = np.random.default_rng(2026)
    opt.updates = 418293
    opt.good_steps = 418293
    for idx, (param, state) in enumerate(opt.state.items()):
        state['step'] = 418293
        if 'momentum' in state:
            mom = state['momentum'].data
            if muon_momentum_dtype == 'bf16':
                vals = rng.normal(0.0, 0.25, size=mom.shape).astype(np.float32)
                bits = _fp32_to_bf16_u16(vals)
                if idx == 0 and bits.size >= 6:
                    flat = bits.reshape(-1)
                    # Exercise +1.0, -0.5, -0.0, +0.0, smallest positive subnormal, large value
                    flat[:6] = np.array([0x3F80, 0xBF00, 0x8000, 0x0000, 0x0001, 0x4500], dtype=np.uint16)
                np.copyto(mom.storage, bits)
            else:
                np.copyto(mom.storage, rng.normal(0.0, 0.25, size=mom.shape).astype(np.float32))
            mant = state['mantissa'].data
            np.copyto(mant.storage, rng.integers(0, 65536, size=mant.shape, dtype=np.uint16))
        else:
            np.copyto(state['m'].data.storage, rng.normal(0.0, 0.05, size=param.shape).astype(np.float32))
            np.copyto(state['v'].data.storage, rng.uniform(1e-6, 1e-2, size=param.shape).astype(np.float32))

    progress = {
        'epoch': epoch,
        'cursor': 0,
        'order': None,
        'steps': steps,
        'dataset_size': 9740233,
        'dataset_path': '/root/autodl-tmp/dataset/pretrain_v3_wsd_stable_40b_xz',
        'batch_size': 3,
        'accumulation_steps': 8,
        'train_type': 'pretrain',
        'data_seed': 42,
        'loader_version': 1,
        'sampler_version': 2,
        'world_size': 1,
        'data_options': {
            'packing': True,
            'length_bucket': 0,
            'sequence_buckets': [3072, 4096],
            'packed_attention': True,
            'xz_fingerprint': '0' * 64,
        },
        'compute_options': {
            'fuse_projections': False,
            'loss_chunk_size': 2048,
            'fused_ops': True,
            'muon_gemm_backend': 'cublas',
            'attention_backend': 'cudnn',
            'attention_cudnn_min_seq': 4096,
            'compute_profile': 'v2_mxfp8',
        },
        'xz_cursor': [0, 0],
        'processed_tokens': 39886255255,
    }
    checkpoint.save(path, model, opt, progress, np.random.default_rng(7))
    return model, opt, raw_cfg


def test_bf16_to_fp32_momentum_cast_adam_beta2_and_real_checkpoint_load(tmp_path: Path):
    src = tmp_path / 'stage1_resume.npz'
    dst = tmp_path / 'stage2_resume.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=2, muon_momentum_dtype='bf16', betas=(0.9, 0.999))

    cfg_16k = dict(base_cfg, max_position_embeddings=16384)
    cfg_path = tmp_path / 'config_16k.json'
    cfg_path.write_text(json.dumps(cfg_16k, indent=2), encoding='utf-8')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=cfg_16k['vocab_size'])

    src_meta, src_names = read_zip_metadata(src)
    # 2 layers * 7 hidden matrices = 14 BF16 weights + 14 BF16 momentum = 28 bf16_keys
    expected_hidden_count = 2 * 7
    assert len(src_meta['bf16_keys']) == 2 * expected_hidden_count
    assert src_meta['optimizers']['model']['muon_momentum_dtype'] == 'bf16'
    assert src_meta['optimizers']['model']['betas'] == [0.9, 0.999]

    summary = prepare_stage2_resume(
        src,
        dst,
        config_path=cfg_path,
        dataset_dir=ds_dir,
        seq_len=16384,
        batch_size=1,
        accumulation_steps=6,
        use_grad_checkpoint=5,
        muon_momentum_dtype='fp32',
        adam_beta2=0.95,
    )

    assert summary['source_muon_momentum_dtype'] == 'bf16'
    assert summary['target_muon_momentum_dtype'] == 'fp32'
    assert summary['cast_momentum_entries'] == expected_hidden_count
    assert summary['source_betas'] == [0.9, 0.999]
    assert summary['target_betas'] == [0.9, 0.95]
    assert summary['target_max_position_embeddings'] == 16384
    assert summary['target_rope_theta'] == pytest.approx(1_000_000.0)
    assert summary['target_rope_scaling'] is None
    assert summary['target_inference_rope_scaling'] is False
    assert summary['bf16_keys_count'] == expected_hidden_count
    assert summary['output_bytes'] == dst.stat().st_size

    # Verify ZIP_STORED + exact archive tensors and metadata.
    with zipfile.ZipFile(dst, 'r') as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())

    dst_meta, dst_names = read_zip_metadata(dst)
    assert set(dst_names) == set(src_names)
    assert dst_meta['config']['max_position_embeddings'] == 16384
    assert dst_meta['config']['rope_theta'] == pytest.approx(1_000_000.0)
    assert dst_meta['config']['rope_scaling'] is None
    assert dst_meta['config']['inference_rope_scaling'] is False
    assert dst_meta['optimizers']['model']['muon_momentum_dtype'] == 'fp32'
    assert dst_meta['optimizers']['model']['betas'] == [0.9, 0.95]
    assert dst_meta['optimizers']['model']['lr'] == pytest.approx(0.0002657)
    assert dst_meta['optimizers']['model']['updates'] == 418293

    dst_bf16 = set(dst_meta['bf16_keys'])
    with np.load(src, allow_pickle=False) as z_src, np.load(dst, allow_pickle=False) as z_dst:
        for key in z_src.files:
            if key == '__metadata__':
                continue
            if key.startswith('optimizer/model/') and key.endswith('/momentum'):
                assert key not in dst_bf16
                assert z_src[key].dtype == np.uint16
                assert z_dst[key].dtype == np.float32
                expected_f32 = checkpoint.decode_array(z_src, key, set(src_meta['bf16_keys']))
                np.testing.assert_array_equal(z_dst[key], expected_f32, err_msg=key)
                # Also verify raw bit pattern (including -0.0 and subnormals).
                np.testing.assert_array_equal(
                    z_dst[key].view(np.uint32),
                    z_src[key].astype(np.uint32) << np.uint32(16),
                    err_msg=f'bit mismatch on {key}',
                )
            else:
                assert z_dst[key].dtype == z_src[key].dtype, key
                np.testing.assert_array_equal(z_dst[key], z_src[key], err_msg=key)
                if key.endswith('/mantissa'):
                    assert key not in dst_bf16
                    assert z_dst[key].dtype == np.uint16
                elif key in src_meta['bf16_keys']:
                    assert key in dst_bf16
                    assert z_dst[key].dtype == np.uint16

    # Verify REAL checkpoint.load() passes with ZERO errors on Stage 2 FP32-momentum Optimizer!
    s2_backend = _DummyCpuBackend()
    s2_engine = Engine(s2_backend, fp8=True, seed=999, fp8_filter='auto')
    s2_model = Model(
        s2_engine,
        cfg_16k,
        param_dtype='bf16',
        activation_dtype='bf16',
        kv_cache_dtype='fp32',
        seed=999,
        muon_mantissa=True,
    )
    s2_opt = Optimizer(
        s2_engine,
        s2_model.parameters(),
        kind='muon',
        lr=1e-4,
        weight_decay=0.1,
        betas=(0.9, 0.999),
        muon_mantissa=True,
        muon_momentum_dtype='fp32',
    )
    s2_rng = np.random.default_rng(1)
    loaded_progress = checkpoint.load(dst, s2_model, s2_opt, s2_rng)
    assert loaded_progress['epoch'] == 0
    assert loaded_progress['steps'] == 0
    assert loaded_progress['xz_cursor'] == [0, 0]
    assert s2_opt.muon_momentum_dtype == 'fp32'
    assert s2_opt.betas == [0.9, 0.95]
    assert s2_opt.lr == pytest.approx(0.0002657)
    assert s2_opt.updates == 418293
    assert all(state['step'] == 418293 for state in s2_opt.state.values())

    # Verify every loaded parameter & optimizer tensor matches the Stage 2 archive bit-for-bit.
    with np.load(dst, allow_pickle=False) as z_dst:
        for name, param in s2_model.params.items():
            np.testing.assert_array_equal(param.data.storage, z_dst[f'model/{name}'], err_msg=name)
        for param, state in s2_opt.state.items():
            for sname, svalue in state.items():
                if sname == 'step':
                    continue
                key = f'optimizer/model/{param.name}/{sname}'
                np.testing.assert_array_equal(svalue.data.storage, z_dst[key], err_msg=key)

    # Negative check: loading FP32 Stage 2 archive into a BF16-momentum Optimizer must fail closed.
    wrong_opt = Optimizer(
        s2_engine,
        s2_model.parameters(),
        kind='muon',
        lr=1e-4,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        muon_mantissa=True,
        muon_momentum_dtype='bf16',
    )
    with pytest.raises(ValueError, match='Muon mantissa/momentum precision differs'):
        checkpoint.load(dst, s2_model, wrong_opt)


def test_large_layer_count_exercises_sampled_readback_and_full_header_check(tmp_path: Path):
    """3 layers = 21 hidden matrices (> 16), exercising header check of all 21 + [0, mid, -1] payload verify."""
    src = tmp_path / 'stage1_3l.npz'
    dst = tmp_path / 'stage2_3l.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=3, muon_momentum_dtype='bf16')
    cfg_16k = dict(base_cfg, max_position_embeddings=16384)
    cfg_path = tmp_path / 'config_3l_16k.json'
    cfg_path.write_text(json.dumps(cfg_16k), encoding='utf-8')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=cfg_16k['vocab_size'])

    summary = prepare_stage2_resume(
        src,
        dst,
        config_path=cfg_path,
        dataset_dir=ds_dir,
        muon_momentum_dtype='fp32',
        adam_beta2=0.95,
    )
    assert summary['cast_momentum_entries'] == 21
    assert summary['bf16_keys_count'] == 21

    # Verify all 21 momentum tensors on disk match decoded BF16 bit-for-bit.
    with np.load(src, allow_pickle=False) as z_src, np.load(dst, allow_pickle=False) as z_dst:
        mom_keys = [k for k in z_src.files if k.startswith('optimizer/model/') and k.endswith('/momentum')]
        assert len(mom_keys) == 21
        for k in mom_keys:
            assert z_dst[k].dtype == np.float32
            np.testing.assert_array_equal(
                z_dst[k].view(np.uint32),
                z_src[k].astype(np.uint32) << np.uint32(16),
                err_msg=k,
            )


def test_noop_bf16_to_bf16_and_fp32_to_fp32_and_reject_fp32_to_bf16(tmp_path: Path):
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=128)

    # 1) bf16 -> bf16 identity stream-copy with adam_beta2=None preserves source betas and BF16 momentum.
    src_bf16 = tmp_path / 'src_bf16.npz'
    dst_bf16 = tmp_path / 'dst_bf16.npz'
    _, _, base_cfg = _build_real_stage1_resume(src_bf16, num_hidden_layers=1, muon_momentum_dtype='bf16', betas=(0.9, 0.999))
    cfg_16k = dict(base_cfg, max_position_embeddings=16384)
    cfg_path = tmp_path / 'cfg_1l_16k.json'
    cfg_path.write_text(json.dumps(cfg_16k), encoding='utf-8')

    summary_bf16 = prepare_stage2_resume(
        src_bf16,
        dst_bf16,
        config_path=cfg_path,
        dataset_dir=ds_dir,
        muon_momentum_dtype='bf16',
        adam_beta2=None,
    )
    assert summary_bf16['cast_momentum_entries'] == 0
    assert summary_bf16['target_muon_momentum_dtype'] == 'bf16'
    assert summary_bf16['target_betas'] == [0.9, 0.999]
    assert summary_bf16['bf16_keys_count'] == 14  # 7 weights + 7 momentum

    with zipfile.ZipFile(src_bf16, 'r') as z_in, zipfile.ZipFile(dst_bf16, 'r') as z_out:
        for name in z_in.namelist():
            if name == '__metadata__.npy':
                continue
            assert z_in.read(name) == z_out.read(name), f'raw member bytes changed on no-op copy: {name}'

    # 2) fp32 -> fp32 identity stream-copy accepts FP32 source and updates beta2.
    src_fp32 = tmp_path / 'src_fp32.npz'
    dst_fp32 = tmp_path / 'dst_fp32.npz'
    _build_real_stage1_resume(src_fp32, num_hidden_layers=1, muon_momentum_dtype='fp32', betas=(0.9, 0.999))

    summary_fp32 = prepare_stage2_resume(
        src_fp32,
        dst_fp32,
        config_path=cfg_path,
        dataset_dir=ds_dir,
        muon_momentum_dtype='fp32',
        adam_beta2=0.95,
    )
    assert summary_fp32['source_muon_momentum_dtype'] == 'fp32'
    assert summary_fp32['target_muon_momentum_dtype'] == 'fp32'
    assert summary_fp32['cast_momentum_entries'] == 0
    assert summary_fp32['target_betas'] == [0.9, 0.95]
    assert summary_fp32['bf16_keys_count'] == 7  # weights only

    with zipfile.ZipFile(src_fp32, 'r') as z_in, zipfile.ZipFile(dst_fp32, 'r') as z_out:
        for name in z_in.namelist():
            if name == '__metadata__.npy':
                continue
            assert z_in.read(name) == z_out.read(name), f'raw member bytes changed on fp32->fp32 copy: {name}'

    # Confirm real checkpoint.load() accepts the fp32 -> fp32 handoff.
    s2_backend = _DummyCpuBackend()
    s2_engine = Engine(s2_backend, fp8=True, seed=11, fp8_filter='auto')
    s2_model = Model(s2_engine, cfg_16k, param_dtype='bf16', activation_dtype='bf16', kv_cache_dtype='fp32', muon_mantissa=True)
    s2_opt = Optimizer(s2_engine, s2_model.parameters(), kind='muon', muon_mantissa=True, muon_momentum_dtype='fp32')
    checkpoint.load(dst_fp32, s2_model, s2_opt)
    assert s2_opt.betas == [0.9, 0.95]

    # 3) fp32 -> bf16 lossy downcast must be rejected cleanly.
    with pytest.raises(ValueError, match='downcast'):
        prepare_stage2_resume(
            src_fp32,
            tmp_path / 'bad_downcast.npz',
            config_path=cfg_path,
            dataset_dir=ds_dir,
            muon_momentum_dtype='bf16',
        )


def test_native_16k_rope_enforcement_and_reject_scaling(tmp_path: Path):
    src = tmp_path / 'stage1.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=1, muon_momentum_dtype='bf16')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=128)

    # 4K config without --max-position-embeddings fails loudly.
    cfg_4k = tmp_path / 'cfg_4k.json'
    cfg_4k.write_text(json.dumps(base_cfg), encoding='utf-8')
    with pytest.raises(ValueError, match='max_position_embeddings'):
        prepare_stage2_resume(src, tmp_path / 'out_4k.npz', config_path=cfg_4k, dataset_dir=ds_dir, seq_len=16384)

    # 4K config WITH max_position_embeddings=16384 succeeds and enforces native 16K.
    out_override = tmp_path / 'out_override_16k.npz'
    summary = prepare_stage2_resume(
        src,
        out_override,
        config_path=cfg_4k,
        dataset_dir=ds_dir,
        seq_len=16384,
        max_position_embeddings=16384,
    )
    assert summary['target_max_position_embeddings'] == 16384
    assert summary['target_rope_theta'] == pytest.approx(1_000_000.0)
    assert summary['target_rope_scaling'] is None
    assert summary['target_inference_rope_scaling'] is False

    # 32K config with seq_len=16384 fails loudly (strict native 16K).
    cfg_32k = tmp_path / 'cfg_32k.json'
    cfg_32k.write_text(json.dumps(dict(base_cfg, max_position_embeddings=32768)), encoding='utf-8')
    with pytest.raises(ValueError, match='max_position_embeddings == 16384'):
        prepare_stage2_resume(src, tmp_path / 'out_32k.npz', config_path=cfg_32k, dataset_dir=ds_dir, seq_len=16384)

    # YaRN rope_scaling rejected.
    cfg_yarn = tmp_path / 'cfg_yarn.json'
    cfg_yarn.write_text(
        json.dumps(
            dict(
                base_cfg,
                max_position_embeddings=16384,
                rope_scaling={
                    'type': 'yarn',
                    'factor': 4.0,
                    'original_max_position_embeddings': 4096,
                    'beta_fast': 32.0,
                    'beta_slow': 1.0,
                    'attention_factor': 1.0,
                },
            )
        ),
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='rope_scaling=None'):
        prepare_stage2_resume(src, tmp_path / 'out_yarn.npz', config_path=cfg_yarn, dataset_dir=ds_dir)

    # LongRoPE rope_scaling rejected.
    cfg_longrope = tmp_path / 'cfg_longrope.json'
    cfg_longrope.write_text(
        json.dumps(
            dict(
                base_cfg,
                max_position_embeddings=16384,
                rope_scaling={
                    'type': 'longrope',
                    'original_max_position_embeddings': 4096,
                    'short_factor': [1.0, 1.0, 1.0, 1.0],
                    'long_factor': [1.0, 2.0, 3.0, 4.0],
                },
            )
        ),
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='rope_scaling=None'):
        prepare_stage2_resume(src, tmp_path / 'out_lr.npz', config_path=cfg_longrope, dataset_dir=ds_dir)

    # inference_rope_scaling=True rejected (would trigger implicit YaRN inside Model.__init__).
    cfg_inf_scale = tmp_path / 'cfg_inf_scale.json'
    cfg_inf_scale.write_text(
        json.dumps(dict(base_cfg, max_position_embeddings=16384, inference_rope_scaling=True)),
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='inference_rope_scaling=False'):
        prepare_stage2_resume(src, tmp_path / 'out_inf.npz', config_path=cfg_inf_scale, dataset_dir=ds_dir)

    # Non-1e6 rope_theta rejected.
    cfg_bad_theta = tmp_path / 'cfg_bad_theta.json'
    cfg_bad_theta.write_text(
        json.dumps(dict(base_cfg, max_position_embeddings=16384, rope_theta=10000.0)),
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='rope_theta'):
        prepare_stage2_resume(src, tmp_path / 'out_theta.npz', config_path=cfg_bad_theta, dataset_dir=ds_dir)


@pytest.mark.parametrize('bad_beta2', [0.0, 1.0, -0.1, 1.5, float('nan'), float('inf'), True])
def test_adam_beta2_rejects_invalid_values(tmp_path: Path, bad_beta2):
    src = tmp_path / 'stage1.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=1, muon_momentum_dtype='bf16')
    cfg_path = tmp_path / 'cfg_16k.json'
    cfg_path.write_text(json.dumps(dict(base_cfg, max_position_embeddings=16384)), encoding='utf-8')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=128)

    with pytest.raises(ValueError, match='adam_beta2'):
        prepare_stage2_resume(
            src,
            tmp_path / 'out.npz',
            config_path=cfg_path,
            dataset_dir=ds_dir,
            adam_beta2=bad_beta2,
        )


def test_cli_defaults_dry_run_and_preserve_flag(tmp_path: Path, capsys):
    src = tmp_path / 'stage1.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=1, muon_momentum_dtype='bf16', betas=(0.9, 0.999))
    cfg_4k = tmp_path / 'cfg_4k.json'
    cfg_4k.write_text(json.dumps(base_cfg), encoding='utf-8')
    cfg_16k = tmp_path / 'cfg_16k.json'
    cfg_16k.write_text(json.dumps(dict(base_cfg, max_position_embeddings=16384)), encoding='utf-8')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=128)

    # 1) --dry-run-metadata writes nothing and reports default fp32 + beta2=0.95.
    dry_dst = tmp_path / 'never_written.npz'
    rc = cli_main([
        '--source', str(src),
        '--output', str(dry_dst),
        '--config-path', str(cfg_16k),
        '--dataset-dir', str(ds_dir),
        '--dry-run-metadata',
    ])
    assert rc == 0
    assert not dry_dst.exists()
    dry_summary = json.loads(capsys.readouterr().out)
    assert dry_summary['dry_run'] is True
    assert dry_summary['target_muon_momentum_dtype'] == 'fp32'
    assert dry_summary['cast_momentum_entries'] == 7
    assert dry_summary['bf16_keys_count'] == 7
    assert dry_summary['target_betas'] == [0.9, 0.95]

    # 2) Default CLI run with 4K config + --max-position-embeddings 16384.
    out_default = tmp_path / 'cli_default.npz'
    rc = cli_main([
        '--source', str(src),
        '--output', str(out_default),
        '--config-path', str(cfg_4k),
        '--dataset-dir', str(ds_dir),
        '--max-position-embeddings', '16384',
    ])
    assert rc == 0
    default_summary = json.loads(capsys.readouterr().out)
    assert default_summary['target_muon_momentum_dtype'] == 'fp32'
    assert default_summary['target_betas'] == [0.9, 0.95]
    assert default_summary['target_max_position_embeddings'] == 16384
    meta_default, _ = read_zip_metadata(out_default)
    assert meta_default['optimizers']['model']['muon_momentum_dtype'] == 'fp32'
    assert meta_default['optimizers']['model']['betas'] == [0.9, 0.95]

    # 3) --adam-beta2 none preserves source betas [0.9, 0.999] with underscore aliases too.
    out_keep = tmp_path / 'cli_keep_beta2.npz'
    rc = cli_main([
        '--source', str(src),
        '--output', str(out_keep),
        '--config_path', str(cfg_16k),
        '--dataset_dir', str(ds_dir),
        '--muon_momentum_dtype', 'fp32',
        '--adam_beta2', 'none',
    ])
    assert rc == 0
    keep_summary = json.loads(capsys.readouterr().out)
    assert keep_summary['target_betas'] == [0.9, 0.999]
    meta_keep, _ = read_zip_metadata(out_keep)
    assert meta_keep['optimizers']['model']['betas'] == [0.9, 0.999]


def test_corrupt_bf16_metadata_and_storage_guards(tmp_path: Path):
    src = tmp_path / 'stage1.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=1, muon_momentum_dtype='bf16')
    cfg_path = tmp_path / 'cfg_16k.json'
    cfg_path.write_text(json.dumps(dict(base_cfg, max_position_embeddings=16384)), encoding='utf-8')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=128)

    # 1) BF16 momentum key missing from bf16_keys must fail loudly.
    bad_missing = tmp_path / 'bad_missing_bf16_key.npz'
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != '__metadata__'}
        meta = json.loads(str(z['__metadata__']))
    meta['bf16_keys'] = [k for k in meta['bf16_keys'] if not k.endswith('/momentum')]
    np.savez(bad_missing, **arrays, __metadata__=np.asarray(json.dumps(meta)))
    with pytest.raises(ValueError, match='missing from bf16_keys'):
        prepare_stage2_resume(bad_missing, tmp_path / 'out1.npz', config_path=cfg_path, dataset_dir=ds_dir)

    # 2) FP32 momentum checkpoint that still lists momentum in bf16_keys must fail loudly.
    bad_extra = tmp_path / 'bad_extra_bf16_key.npz'
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != '__metadata__'}
        meta = json.loads(str(z['__metadata__']))
    meta['optimizers']['model']['muon_momentum_dtype'] = 'fp32'
    np.savez(bad_extra, **arrays, __metadata__=np.asarray(json.dumps(meta)))
    with pytest.raises(ValueError, match='unexpectedly present in bf16_keys'):
        prepare_stage2_resume(bad_extra, tmp_path / 'out2.npz', config_path=cfg_path, dataset_dir=ds_dir)

    # 3) BF16 momentum metadata claiming uint16 while actual .npy storage is float32 must fail loudly.
    bad_dtype = tmp_path / 'bad_storage_dtype.npz'
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != '__metadata__'}
        meta = json.loads(str(z['__metadata__']))
    first_mom = next(k for k in arrays if k.endswith('/momentum'))
    arrays[first_mom] = arrays[first_mom].astype(np.float32)
    np.savez(bad_dtype, **arrays, __metadata__=np.asarray(json.dumps(meta)))
    with pytest.raises(ValueError, match='expected uint16 storage'):
        prepare_stage2_resume(bad_dtype, tmp_path / 'out3.npz', config_path=cfg_path, dataset_dir=ds_dir)


def test_allow_incomplete_prunes_gradient_bf16_keys_and_runs_torch_triton_free(tmp_path: Path):
    import os
    import subprocess
    import sys

    src = tmp_path / 'stage1_grad.npz'
    _, _, base_cfg = _build_real_stage1_resume(src, num_hidden_layers=1, muon_momentum_dtype='bf16')
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != '__metadata__'}
        meta = json.loads(str(z['__metadata__']))
    grad_key = 'gradient/model/model.layers.0.self_attn.q_proj.weight'
    arrays[grad_key] = np.zeros((32, 32), dtype=np.uint16)
    meta['bf16_keys'] = sorted(set(meta['bf16_keys']) | {grad_key})
    meta['optimizers']['model']['accumulated'] = 2
    meta['optimizers']['model']['present'] = ['model.layers.0.self_attn.q_proj.weight']
    np.savez(src, **arrays, __metadata__=np.asarray(json.dumps(meta)))

    cfg_path = tmp_path / 'cfg_16k.json'
    cfg_path.write_text(json.dumps(dict(base_cfg, max_position_embeddings=16384)), encoding='utf-8')
    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=128)
    dst = tmp_path / 'stage2_clean.npz'

    # Run inside a fresh subprocess asserting neither torch nor triton is imported.
    repo_root = Path(__file__).resolve().parents[1]
    script_code = (
        'import json, sys\n'
        f'sys.path.insert(0, {str(repo_root)!r})\n'
        'from scripts.prepare_cublas_stage2_resume import prepare_stage2_resume\n'
        'res = prepare_stage2_resume(\n'
        f'    {str(src)!r}, {str(dst)!r},\n'
        f'    config_path={str(cfg_path)!r}, dataset_dir={str(ds_dir)!r},\n'
        '    allow_incomplete=True, muon_momentum_dtype="fp32", adam_beta2=0.95,\n'
        ')\n'
        'assert "torch" not in sys.modules, "torch should not be imported"\n'
        'assert "triton" not in sys.modules, "triton should not be imported"\n'
        'print(json.dumps(res))\n'
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    proc = subprocess.run([sys.executable, '-c', script_code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f'STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
    summary = json.loads(proc.stdout)
    assert summary['target_muon_momentum_dtype'] == 'fp32'
    assert summary['target_betas'] == [0.9, 0.95]
    assert summary['cast_momentum_entries'] == 7
    dst_meta, dst_names = read_zip_metadata(dst)
    assert not any(n.startswith('gradient/') for n in dst_names)
    assert grad_key not in dst_meta.get('bf16_keys', ())
    assert dst_meta['optimizers']['model']['accumulated'] == 0
    assert dst_meta['optimizers']['model']['present'] == []


def test_shipped_v3_16k_config_matches_stage2_resume_and_cli_override(tmp_path: Path, capsys):
    from model.dense_cublas.checkpoint import validate_resume_config
    from model.dense_cublas.model import configuration
    from scripts.prepare_cublas_stage2_resume import build_stage2_metadata
    from trainer.train_cublas import parser, read_config

    repo_root = Path(__file__).resolve().parents[1]
    cfg_4k = json.loads((repo_root / 'trainer/config_instinct_v3.json').read_text(encoding='utf-8'))
    cfg_16k_path = repo_root / 'trainer/config_instinct_v3_16k.json'
    assert cfg_16k_path.is_file(), 'trainer/config_instinct_v3_16k.json must exist'
    cfg_16k = json.loads(cfg_16k_path.read_text(encoding='utf-8'))

    for key, val in cfg_4k.items():
        if key == 'max_position_embeddings':
            assert cfg_16k[key] == 16384
        elif key == 'use_grad_checkpoint':
            assert cfg_16k[key] == 5
        else:
            assert cfg_16k[key] == val, f'mismatch on {key}: {cfg_16k[key]!r} != {val!r}'
    assert cfg_16k['rope_theta'] == 1_000_000.0
    assert cfg_16k['rope_scaling'] is None
    assert cfg_16k['inference_rope_scaling'] is False

    base_argv = [
        '--train_type', 'pretrain',
        '--dtype', 'bfloat16', '--param_dtype', 'bf16',
        '--fp8', '1', '--fp8_filter', 'auto',
        '--compute_profile', 'v2_mxfp8_16k',
        '--fused_ops', '--loss_chunk_size', '2048',
        '--attention_backend', 'cudnn',
        '--optimizer', 'muon', '--muon_mantissa', '1',
        '--muon_momentum_dtype', 'fp32', '--muon_gemm_backend', 'cublas',
        '--use_grad_checkpoint', '5',
        '--allocator_backend', 'async',
        '--batch_size', '1', '--max_seq_len', '16384',
        '--sequence_buckets', '16384', '--accumulation_steps', '6',
        '--learning_rate', '0.0002657', '--lr_schedule', 'sqrt', '--lr_min_ratio', '0.05',
        '--adam_beta2', '0.95', '--z_loss_coef', '1e-4',
        '--packing', '--packed_attention',
    ]

    # 1) Shipped 16K config parses cleanly and matches build_stage2_metadata with zero delta.
    args_16k = parser().parse_args(['--config_path', str(cfg_16k_path), *base_argv])
    model_cfg_16k = configuration(read_config(args_16k))
    assert model_cfg_16k['max_position_embeddings'] == 16384

    ds_dir = _make_fake_xz_dir(tmp_path, vocab_size=cfg_4k['vocab_size'])
    fake_meta = {
        'format': 'instinct-cublas-v1',
        'config': configuration(cfg_4k),
        'bf16_keys': ['optimizer/model/model.layers.0.self_attn.q_proj.weight/momentum'],
        'optimizers': {
            'model': {
                'kind': 'muon', 'muon_mantissa': True, 'muon_momentum_dtype': 'bf16',
                'betas': [0.9, 0.999], 'accumulated': 0, 'present': [],
            }
        },
        'progress': {'epoch': 1, 'steps': 100},
    }
    fake_names = ['optimizer/model/model.layers.0.self_attn.q_proj.weight/momentum.npy', '__metadata__.npy']
    s2_meta = build_stage2_metadata(
        fake_meta, fake_names,
        config_path=cfg_16k_path, dataset_dir=ds_dir,
        seq_len=16384, batch_size=1, accumulation_steps=6, use_grad_checkpoint=5,
        muon_momentum_dtype='fp32', adam_beta2=0.95,
    )
    assert validate_resume_config(s2_meta['config'], model_cfg_16k) is None

    # 2) Passing 4K config WITHOUT --max_position_embeddings fails validation; WITH --max_position_embeddings 16384 succeeds.
    with pytest.raises(ValueError, match='max_position_embeddings'):
        read_config(parser().parse_args(['--config_path', str(repo_root / 'trainer/config_instinct_v3.json'), *base_argv]))

    args_override = parser().parse_args([
        '--config_path', str(repo_root / 'trainer/config_instinct_v3.json'),
        '--max_position_embeddings', '16384',
        *base_argv,
    ])
    model_cfg_override = configuration(read_config(args_override))
    assert validate_resume_config(s2_meta['config'], model_cfg_override) is None

    # 3) Overriding a 4K config in build_stage2_metadata emits a clear warning to stderr.
    build_stage2_metadata(
        fake_meta, fake_names,
        config_path=repo_root / 'trainer/config_instinct_v3.json',
        dataset_dir=ds_dir,
        seq_len=16384, batch_size=1, accumulation_steps=6, use_grad_checkpoint=5,
        max_position_embeddings=16384, muon_momentum_dtype='fp32', adam_beta2=0.95,
    )
    assert 'WARNING: --max-position-embeddings 16384 overrides' in capsys.readouterr().err

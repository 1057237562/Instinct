"""CPU-only unit tests for configurable ckpt5 hybrid layers, v2_mxfp8_16k, and Stage 2 resume handoff."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from model.dense_cublas import checkpoint
from model.dense_cublas import training_profile as profile
from scripts.prepare_cublas_stage2_resume import prepare_stage2_resume, read_zip_metadata

LADDER = (
    (5, 24, None, 2048, 26624),
    (5, 28, None, 2048, 25600),
    (5, 32, None, 1024, 24576),
    (4, None, 8192, 1024, 24576),
    (4, None, 6144, 1024, 23552),
    (4, None, 4096, 1024, 21504),
    (4, None, 1792, 1024, 19456),
)


def _v3_16k_config(tmp_path: Path, max_pos: int = 16384) -> Path:
    base = json.loads(Path('trainer/config_instinct_v3.json').read_text(encoding='utf-8'))
    base['max_position_embeddings'] = max_pos
    out = tmp_path / f'config_v3_{max_pos}.json'
    out.write_text(json.dumps(base, indent=2), encoding='utf-8')
    return out


def _stage2_args(cfg_path: Path, ckpt: int = 5, hybrid: int | None = 24, cache_mib: int | None = None, lc: int = 2048):
    from trainer.train_cublas import parser
    argv = [
        '--config_path', str(cfg_path),
        '--train_type', 'pretrain',
        '--dtype', 'bfloat16',
        '--param_dtype', 'bf16',
        '--fp8', '1',
        '--fp8_filter', 'auto',
        '--compute_profile', 'v2_mxfp8_16k',
        '--fused_ops',
        '--loss_chunk_size', str(lc),
        '--attention_backend', 'cudnn',
        '--optimizer', 'muon',
        '--muon_mantissa', '1',
        '--muon_momentum_dtype', 'bf16',
        '--muon_gemm_backend', 'cublas',
        '--use_grad_checkpoint', str(ckpt),
        '--allocator_backend', 'async',
        '--batch_size', '1',
        '--max_seq_len', '16384',
        '--sequence_buckets', '16384',
        '--accumulation_steps', '6',
        '--learning_rate', '0.0002657',
        '--lr_schedule', 'sqrt',
        '--lr_min_ratio', '0.05',
        '--packing',
        '--packed_attention',
    ]
    if hybrid is not None:
        argv += ['--ckpt5_hybrid_layers', str(hybrid)]
    if cache_mib is not None:
        argv += ['--selective_cache_mib', str(cache_mib)]
    return parser().parse_args(argv)


def _make_fake_xz_dir(tmp_path: Path, vocab_size: int = 24576) -> Path:
    ds = tmp_path / 'decay_16k_xz'
    ds.mkdir(parents=True, exist_ok=True)
    # Create tiny placeholder shard files referenced by manifest (probe never reads them).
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


def _make_synthetic_stage1_resume(
    path: Path,
    *,
    epoch: int = 1,
    steps: int = 3346343,
    accumulated: int = 0,
    present: list[str] | None = None,
    include_gradient_entry: bool = False,
    include_cache_ref: bool = False,
) -> dict[str, np.ndarray]:
    from model.dense_cublas.model import configuration

    raw = json.loads(Path('trainer/config_instinct_v3.json').read_text(encoding='utf-8'))
    raw['use_grad_checkpoint'] = 5
    cfg = configuration(raw)
    cfg.update(
        native_fp8_recipe='mxfp8_experimental',
        native_muon_gram_recurrence='fp16_restart3',
        native_mxfp8_cache_ffn=True,
        native_mxfp8_gradient_dtype='fp8e4nv',
        native_mxfp8_small_projections=True,
    )
    meta = {
        'format': 'instinct-cublas-v1',
        'config': cfg,
        'precision': {'activation_dtype': 'bf16', 'kv_cache_dtype': 'fp32', 'param_dtype': 'bf16'},
        'fp8': True,
        'fp8_filter': 'auto',
        'bf16_keys': ['model/model.layers.0.self_attn.q_proj.weight', 'optimizer/model/model.layers.0.self_attn.q_proj.weight/momentum'],
        'engine_rng': {'seed': 42, 'counter': 999},
        'rng': {'bit_generator': 'PCG64', 'state': {'state': 1, 'inc': 3}, 'has_uint32': 0, 'uinteger': 0},
        'optimizers': {
            'model': {
                'kind': 'muon',
                'lr': 0.0003,
                'weight_decay': 0.1,
                'grad_clip': 1.0,
                'betas': [0.9, 0.999],
                'eps': 1e-8,
                'momentum': 0.95,
                'ns_steps': 5,
                'muon_mantissa': True,
                'muon_momentum_dtype': 'bf16',
                'accumulated': accumulated,
                'updates': 418293,
                'present': list(present or []),
                'steps': {
                    'model.embed_tokens.weight': 418293,
                    'model.layers.0.self_attn.q_proj.weight': 418293,
                },
            }
        },
        'progress': {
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
        },
    }
    if include_cache_ref:
        meta['cache_precision_reference'] = {'selective_cache_mib': 2684}

    tensors = {
        'model/model.embed_tokens.weight': np.array([[0.25, -0.5, 1.0, 0.125]], dtype=np.float32),
        'model/model.layers.0.self_attn.q_proj.weight': np.array([[0x3F80, 0xBF00], [0x4000, 0x3E80]], dtype=np.uint16),
        'optimizer/model/model.layers.0.self_attn.q_proj.weight/mantissa': np.array([[13579, 24680], [11111, 55555]], dtype=np.uint16),
        'optimizer/model/model.layers.0.self_attn.q_proj.weight/momentum': np.array([[0x3D00, 0xBD00], [0x3C00, 0x0000]], dtype=np.uint16),
        'optimizer/model/model.embed_tokens.weight/m': np.array([[0.01, -0.02, 0.03, 0.04]], dtype=np.float32),
        'optimizer/model/model.embed_tokens.weight/v': np.array([[1e-4, 2e-4, 3e-4, 4e-4]], dtype=np.float32),
    }
    if include_gradient_entry:
        tensors['gradient/model/model.embed_tokens.weight'] = np.ones((1, 4), dtype=np.float32)

    np.savez(path, **tensors, __metadata__=np.asarray(json.dumps(meta, ensure_ascii=False)))
    return tensors


def test_v2_mxfp8_16k_profile_accepts_all_ladder_tiers(tmp_path):
    from trainer.train_cublas import read_config
    cfg_path = _v3_16k_config(tmp_path, 16384)
    policy = profile.settings('v2_mxfp8_16k')
    assert policy['backend']['activation_token_capacities'] == [16384]
    assert policy['compact_long_multiple'] == 0

    for ckpt, hybrid, cache_mib, lc, _ in LADDER:
        args = _stage2_args(cfg_path, ckpt=ckpt, hybrid=hybrid, cache_mib=cache_mib, lc=lc)
        cfg = read_config(args)
        assert cfg['use_grad_checkpoint'] == ckpt
        assert 'ckpt5_hybrid_layers' not in cfg
        if ckpt == 4:
            assert cfg['selective_cache_mib'] == cache_mib
        else:
            assert 'selective_cache_mib' not in cfg
        backend = SimpleNamespace(
            arch=120,
            native=SimpleNamespace(_plan_mxfp8=object(), _plan_pointer_gram_ex=object()),
            kernel_options={},
        )
        profile.apply(backend, 'v2_mxfp8_16k', policy, config=cfg)
        assert backend.mxfp8_training is True
        assert backend.mxfp8_cache_ffn is True
        assert backend.activation_token_capacities == [16384]


@pytest.mark.parametrize('mutator', [
    lambda a, p: setattr(a, 'use_grad_checkpoint', 0),
    lambda a, p: setattr(a, 'use_grad_checkpoint', 2),
    lambda a, p: setattr(a, 'batch_size', 3),
    lambda a, p: setattr(a, 'train_type', 'full_sft'),
    lambda a, p: setattr(a, 'sequence_buckets', '3072,4096'),
    lambda a, p: setattr(a, 'loss_chunk_size', 512),
    lambda a, p: setattr(a, 'max_seq_len', 4096),
    lambda a, p: setattr(a, 'config_path', str(_v3_16k_config(p, 4096))),
])
def test_v2_mxfp8_16k_profile_rejects_invalid_settings(tmp_path, mutator):
    from trainer.train_cublas import read_config
    cfg_path = _v3_16k_config(tmp_path, 16384)
    args = _stage2_args(cfg_path, ckpt=5, hybrid=None, lc=2048)
    mutator(args, tmp_path)
    with pytest.raises(ValueError):
        read_config(args)


def test_ckpt5_hybrid_count_and_cli_validation(tmp_path):
    from model.dense_cublas.model import Model
    from trainer.train_cublas import read_config

    assert Model.ckpt5_hybrid_count(SimpleNamespace(config={'num_hidden_layers': 32}, ckpt5_hybrid_layers=None)) == 8
    assert Model.ckpt5_hybrid_count(SimpleNamespace(config={'num_hidden_layers': 8}, ckpt5_hybrid_layers=None)) == 0
    for valid in (0, 1, 24, 28, 32):
        assert Model.ckpt5_hybrid_count(SimpleNamespace(config={'num_hidden_layers': 32}, ckpt5_hybrid_layers=valid)) == valid
    for bad in (-1, 33, True, 1.5, '24'):
        with pytest.raises(ValueError, match='ckpt5_hybrid_layers'):
            Model.ckpt5_hybrid_count(SimpleNamespace(config={'num_hidden_layers': 32}, ckpt5_hybrid_layers=bad))

    cfg_path = _v3_16k_config(tmp_path, 16384)
    # Must fail when ckpt != 5
    with pytest.raises(ValueError, match='use_grad_checkpoint 5'):
        read_config(_stage2_args(cfg_path, ckpt=4, hybrid=24, cache_mib=8192))
    # Must fail when out of range
    for bad_h in (-1, 33):
        with pytest.raises(ValueError, match='ckpt5_hybrid_layers'):
            read_config(_stage2_args(cfg_path, ckpt=5, hybrid=bad_h))


def test_stage2_resume_handoff_matches_all_ladder_tiers(tmp_path):
    from model.dense_cublas.model import configuration
    from model.dense_cublas.xz_data import ShardedXZPretrain
    from trainer.train_cublas import read_config

    src = tmp_path / 'stage1_resume.npz'
    tensors = _make_synthetic_stage1_resume(src, include_cache_ref=True)
    cfg_path = _v3_16k_config(tmp_path, 16384)
    ds_dir = _make_fake_xz_dir(tmp_path)
    xz_probe = ShardedXZPretrain(ds_dir, seq_len=16384, batch_size=1, prefetch_shards=0, packed_attention=True, expected_vocab_size=24576)

    # Dry-run writes nothing.
    dry_dst = tmp_path / 'should_not_exist.npz'
    dry = prepare_stage2_resume(
        src, dry_dst, config_path=cfg_path, dataset_dir=ds_dir,
        use_grad_checkpoint=5, loss_chunk_size=2048, dry_run_metadata=True,
    )
    assert dry['dry_run'] is True and not dry_dst.exists()
    assert dry['target_xz_fingerprint'] == xz_probe.fingerprint
    assert dry['target_dataset_size'] == len(xz_probe)

    for idx, (ckpt, hybrid, cache_mib, lc, _) in enumerate(LADDER):
        dst = tmp_path / f'stage2_tier{idx}.npz'
        summary = prepare_stage2_resume(
            src, dst, config_path=cfg_path, dataset_dir=ds_dir,
            use_grad_checkpoint=ckpt, selective_cache_mib=cache_mib, loss_chunk_size=lc,
            muon_momentum_dtype='bf16', adam_beta2=None,
        )
        assert summary['tensor_entries'] == len(tensors)
        assert summary['total_entries'] == len(tensors) + 1

        with zipfile.ZipFile(dst, 'r') as zf:
            assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())

        dst_meta, _ = read_zip_metadata(dst)
        assert 'cache_precision_reference' not in dst_meta
        assert dst_meta['optimizers']['model']['lr'] == pytest.approx(0.0002657)
        assert dst_meta['optimizers']['model']['updates'] == 418293
        assert dst_meta['optimizers']['model']['steps']['model.embed_tokens.weight'] == 418293
        assert dst_meta['progress']['epoch'] == 0
        assert dst_meta['progress']['steps'] == 0
        assert dst_meta['progress']['xz_cursor'] == [0, 0]
        assert dst_meta['progress']['processed_tokens'] == 0
        assert dst_meta['progress']['batch_size'] == 1
        assert dst_meta['progress']['accumulation_steps'] == 6
        assert dst_meta['progress']['dataset_path'] == str(ds_dir.resolve())
        assert dst_meta['progress']['dataset_size'] == len(xz_probe)
        assert dst_meta['progress']['data_options']['xz_fingerprint'] == xz_probe.fingerprint
        assert dst_meta['progress']['data_options']['sequence_buckets'] == [16384]
        assert dst_meta['progress']['compute_options'] == {
            'fuse_projections': False,
            'loss_chunk_size': lc,
            'fused_ops': True,
            'muon_gemm_backend': 'cublas',
            'attention_backend': 'cudnn',
            'attention_cudnn_min_seq': 4096,
            'compute_profile': 'v2_mxfp8_16k',
        }

        # Exact match with what train_cublas + Model.__init__ produces.
        args = _stage2_args(cfg_path, ckpt=ckpt, hybrid=hybrid, cache_mib=cache_mib, lc=lc)
        expected_cfg = configuration(read_config(args))
        expected_cfg.update(
            native_fp8_recipe='mxfp8_experimental',
            native_muon_gram_recurrence='fp16_restart3',
            native_mxfp8_cache_ffn=True,
            native_mxfp8_gradient_dtype='fp8e4nv',
            native_mxfp8_small_projections=True,
        )
        assert checkpoint.validate_resume_config(dst_meta['config'], expected_cfg) is None

        # Every tensor entry is bit-identical.
        with np.load(dst, allow_pickle=False) as loaded:
            for key, arr in tensors.items():
                np.testing.assert_array_equal(loaded[key], arr, err_msg=key)
                assert loaded[key].dtype == arr.dtype


def test_stage2_resume_handoff_fail_closed_guards(tmp_path):
    cfg_path = _v3_16k_config(tmp_path, 16384)
    ds_dir = _make_fake_xz_dir(tmp_path)

    # epoch == 0 rejected unless --allow-mid-epoch
    mid = tmp_path / 'mid.npz'
    _make_synthetic_stage1_resume(mid, epoch=0)
    with pytest.raises(ValueError, match='epoch=0'):
        prepare_stage2_resume(mid, tmp_path / 'out.npz', config_path=cfg_path, dataset_dir=ds_dir)

    # accumulated != 0 rejected
    acc = tmp_path / 'acc.npz'
    _make_synthetic_stage1_resume(acc, accumulated=3)
    with pytest.raises(ValueError, match='accumulated'):
        prepare_stage2_resume(acc, tmp_path / 'out.npz', config_path=cfg_path, dataset_dir=ds_dir)

    # non-empty present rejected
    pres = tmp_path / 'pres.npz'
    _make_synthetic_stage1_resume(pres, present=['model.embed_tokens.weight'])
    with pytest.raises(ValueError, match='present'):
        prepare_stage2_resume(pres, tmp_path / 'out.npz', config_path=cfg_path, dataset_dir=ds_dir)

    # gradient/ entry rejected
    grad = tmp_path / 'grad.npz'
    _make_synthetic_stage1_resume(grad, include_gradient_entry=True)
    with pytest.raises(ValueError, match='gradient/'):
        prepare_stage2_resume(grad, tmp_path / 'out.npz', config_path=cfg_path, dataset_dir=ds_dir)

    # ckpt5 + selective_cache_mib rejected
    ok = tmp_path / 'ok.npz'
    _make_synthetic_stage1_resume(ok)
    with pytest.raises(ValueError, match='selective_cache_mib'):
        prepare_stage2_resume(ok, tmp_path / 'out.npz', config_path=cfg_path, dataset_dir=ds_dir,
                              use_grad_checkpoint=5, selective_cache_mib=8192)

    # Refuses to overwrite existing Stage 2 checkpoint with steps > 0
    existing = tmp_path / 'existing_s2.npz'
    _make_synthetic_stage1_resume(existing, epoch=0, steps=6000)
    with pytest.raises(RuntimeError, match='steps=6000'):
        prepare_stage2_resume(ok, existing, config_path=cfg_path, dataset_dir=ds_dir)

    # Allows overwriting existing Stage 2 checkpoint with steps == 0 (pre-step-1 fallback)
    existing0 = tmp_path / 'existing_s2_zero.npz'
    _make_synthetic_stage1_resume(existing0, epoch=0, steps=0)
    prepare_stage2_resume(ok, existing0, config_path=cfg_path, dataset_dir=ds_dir,
                          use_grad_checkpoint=4, selective_cache_mib=8192)
    meta0, _ = read_zip_metadata(existing0)
    assert meta0['config']['use_grad_checkpoint'] == 4
    assert meta0['config']['selective_cache_mib'] == 8192

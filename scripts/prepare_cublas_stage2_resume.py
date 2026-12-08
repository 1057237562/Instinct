#!/usr/bin/env python3
"""Stream-copy a native cuBLAS resume.npz into a Stage 2 cooldown resume.npz.

Copies all tensor .npy archive members raw as ZIP_STORED in bounded memory
(16 MiB chunks, zero decompression, zero Torch/Triton imports) so weights,
Muon uint16 mantissas, Muon BF16 momentum, AdamW FP32 m/v, and warm per-param
step counts are preserved bit-for-bit, while rewriting only __metadata__.npy
for the new stage's context length, checkpoint mode, and sharded XZ corpus.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

CHUNK_BYTES = 16 * 1024 * 1024

STRUCTURAL_KEYS = (
    'hidden_size',
    'intermediate_size',
    'num_hidden_layers',
    'num_attention_heads',
    'num_key_value_heads',
    'head_dim',
    'vocab_size',
    'tie_word_embeddings',
    'hidden_act',
    'rms_norm_eps',
    'model_architecture',
    'use_moe',
)

NATIVE_PRECISION_KEYS = (
    'native_fp8_recipe',
    'native_muon_gram_recurrence',
    'native_mxfp8_cache_ffn',
    'native_mxfp8_gradient_dtype',
    'native_mxfp8_small_projections',
    'native_mxfp8_fast_accum',
)


def _ensure_repo_on_path(repo_root: str | Path | None = None) -> Path:
    if repo_root is not None:
        root = Path(repo_root).resolve()
    else:
        candidate = Path(__file__).resolve().parents[1]
        root = candidate if (candidate / 'model' / 'dense_cublas').is_dir() else Path.cwd().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def read_zip_metadata(path: str | Path) -> tuple[dict, list[str]]:
    with zipfile.ZipFile(path, 'r') as zf:
        names = zf.namelist()
        if '__metadata__.npy' not in names:
            raise ValueError(f'missing __metadata__.npy in {path}')
        raw = zf.read('__metadata__.npy')
    meta = json.loads(str(np.load(io.BytesIO(raw), allow_pickle=False).item()))
    return meta, names


def build_stage2_metadata(
    src_meta: dict,
    src_names: list[str],
    *,
    config_path: str | Path,
    dataset_dir: str | Path,
    seq_len: int,
    batch_size: int,
    accumulation_steps: int,
    use_grad_checkpoint: int,
    selective_cache_mib: int | None = None,
    loss_chunk_size: int = 2048,
    compute_profile: str = 'v2_mxfp8_16k',
    learning_rate: float = 0.0002657,
    seed: int = 42,
    attention_backend: str = 'cudnn',
    attention_cudnn_min_seq: int = 4096,
    muon_gemm_backend: str = 'cublas',
    allow_mid_epoch: bool = False,
    allow_incomplete: bool = False,
) -> dict:
    from model.dense_cublas.checkpoint import validate_resume_config
    from model.dense_cublas.config import WebUIRequest
    from model.dense_cublas.xz_data import ShardedXZPretrain

    if src_meta.get('format') != 'instinct-cublas-v1':
        raise ValueError(f"unsupported checkpoint format: {src_meta.get('format')!r}")

    src_progress = src_meta.get('progress') or {}
    if not allow_mid_epoch and int(src_progress.get('epoch', 0)) < 1:
        raise ValueError(
            f"source checkpoint has epoch={src_progress.get('epoch')!r} (< 1); "
            f"Stage 1 has not completed (pass --allow-mid-epoch only for dry-run tests)"
        )

    opt = (src_meta.get('optimizers') or {}).get('model')
    if not isinstance(opt, dict):
        raise ValueError('source checkpoint is missing optimizers.model metadata')
    if opt.get('kind') != 'muon' or not opt.get('muon_mantissa') or opt.get('muon_momentum_dtype') != 'bf16':
        raise ValueError(
            f"unexpected optimizer contract: kind={opt.get('kind')!r}, "
            f"muon_mantissa={opt.get('muon_mantissa')!r}, "
            f"muon_momentum_dtype={opt.get('muon_momentum_dtype')!r}"
        )

    grad_entries = [n for n in src_names if n.startswith('gradient/')]
    if not allow_incomplete:
        if int(opt.get('accumulated', 0)) != 0:
            raise ValueError(f"source checkpoint has pending accumulated={opt.get('accumulated')!r} micro-steps")
        if opt.get('present'):
            raise ValueError(f"source checkpoint has {len(opt['present'])} pending gradient(s) in optimizers.model.present")
        if grad_entries:
            raise ValueError(f"source checkpoint contains {len(grad_entries)} gradient/ archive member(s)")

    if use_grad_checkpoint not in (4, 5):
        raise ValueError(f'Stage 2 use_grad_checkpoint must be 4 or 5, got {use_grad_checkpoint!r}')
    if use_grad_checkpoint == 5 and selective_cache_mib is not None:
        raise ValueError('selective_cache_mib must be omitted when use_grad_checkpoint == 5')
    if selective_cache_mib is not None and selective_cache_mib < 0:
        raise ValueError(f'selective_cache_mib must be nonnegative, got {selective_cache_mib!r}')
    if seq_len < 2 or batch_size < 1 or accumulation_steps < 1 or loss_chunk_size < 0:
        raise ValueError('invalid seq_len/batch_size/accumulation_steps/loss_chunk_size')
    if learning_rate <= 0:
        raise ValueError(f'learning_rate must be positive, got {learning_rate!r}')

    raw_cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    raw_cfg['use_grad_checkpoint'] = int(use_grad_checkpoint)
    if use_grad_checkpoint == 4 and selective_cache_mib is not None:
        raw_cfg['selective_cache_mib'] = int(selective_cache_mib)
    else:
        raw_cfg.pop('selective_cache_mib', None)
        raw_cfg.pop('selective_cache_by_seq', None)

    req = WebUIRequest.from_dicts(
        raw_cfg,
        dict(
            train_type='pretrain',
            batch_size=int(batch_size),
            max_seq_len=int(seq_len),
            optimizer='muon',
            param_dtype='bf16',
            activation_dtype='bfloat16',
            kv_cache_dtype='fp32',
            num_workers=2,
            prefetch_factor=2,
            pin_memory=True,
        ),
    )

    src_cfg = deepcopy(src_meta.get('config') or {})
    if not src_cfg:
        raise ValueError('source checkpoint is missing config metadata')

    for key in STRUCTURAL_KEYS:
        if key in req.model and src_cfg.get(key) != req.model.get(key):
            raise ValueError(
                f'structural config mismatch on {key}: source={src_cfg.get(key)!r}, target={req.model.get(key)!r}'
            )

    if int(req.model.get('max_position_embeddings', 0)) < int(seq_len):
        raise ValueError(
            f"target config max_position_embeddings ({req.model.get('max_position_embeddings')}) "
            f"< seq_len ({seq_len})"
        )

    target_cfg = deepcopy(src_cfg)
    target_cfg.update(req.model)
    for key in NATIVE_PRECISION_KEYS:
        if key in src_cfg:
            target_cfg[key] = src_cfg[key]
    if use_grad_checkpoint == 5:
        target_cfg.pop('selective_cache_mib', None)
        target_cfg.pop('selective_cache_by_seq', None)
    elif selective_cache_mib is not None:
        target_cfg['selective_cache_mib'] = int(selective_cache_mib)
        target_cfg.pop('selective_cache_by_seq', None)

    # Probe target sharded XZ manifest directly (CPU-only, zero shard decompression).
    # Omit expected_vocab_size kwarg for compatibility with older remote xz_data.py,
    # and enforce the exact vocab check directly against xz.manifest.vocab_size.
    xz = ShardedXZPretrain(
        dataset_dir,
        seq_len=int(seq_len),
        batch_size=int(batch_size),
        prefetch_shards=0,
        packed_attention=True,
    )
    if int(xz.manifest.vocab_size) > 0 and int(xz.manifest.vocab_size) != int(target_cfg['vocab_size']):
        raise ValueError(
            f"sharded xz manifest vocab_size ({xz.manifest.vocab_size}) does not match "
            f"target config vocab_size ({int(target_cfg['vocab_size'])})"
        )

    dst_meta = deepcopy(src_meta)
    dst_meta['config'] = target_cfg
    dst_meta.pop('cache_precision_reference', None)
    dst_meta['optimizers']['model']['lr'] = float(learning_rate)
    if allow_incomplete:
        dst_meta['optimizers']['model']['accumulated'] = 0
        dst_meta['optimizers']['model']['present'] = []

    dst_meta['progress'] = {
        'epoch': 0,
        'cursor': 0,
        'order': None,
        'steps': 0,
        'dataset_size': len(xz),
        'dataset_path': xz.logical_path,
        'batch_size': int(batch_size),
        'accumulation_steps': int(accumulation_steps),
        'train_type': 'pretrain',
        'data_seed': int(seed),
        'loader_version': 1,
        'sampler_version': 2,
        'world_size': 1,
        'data_options': {
            'packing': True,
            'length_bucket': 0,
            'sequence_buckets': [int(seq_len)],
            'packed_attention': True,
            'xz_fingerprint': xz.fingerprint,
        },
        'compute_options': {
            'fuse_projections': False,
            'loss_chunk_size': int(loss_chunk_size),
            'fused_ops': True,
            'muon_gemm_backend': muon_gemm_backend,
            'attention_backend': attention_backend,
            'attention_cudnn_min_seq': int(attention_cudnn_min_seq),
            'compute_profile': compute_profile,
        },
        'xz_cursor': [0, 0],
        'processed_tokens': 0,
    }

    # Verify exact equality against Model's target config dict.
    diff = validate_resume_config(dst_meta['config'], target_cfg)
    if diff is not None:
        raise AssertionError(f'unexpected validate_resume_config delta: {diff}')

    return dst_meta


def _encode_metadata_npy(meta: dict) -> bytes:
    buf = io.BytesIO()
    payload = np.asarray(json.dumps(meta, ensure_ascii=False))
    np.save(buf, payload, allow_pickle=False)
    return buf.getvalue()


def prepare_stage2_resume(
    source: str | Path,
    destination: str | Path | None,
    *,
    config_path: str | Path,
    dataset_dir: str | Path,
    seq_len: int = 16384,
    batch_size: int = 1,
    accumulation_steps: int = 6,
    use_grad_checkpoint: int = 5,
    selective_cache_mib: int | None = None,
    loss_chunk_size: int = 2048,
    compute_profile: str = 'v2_mxfp8_16k',
    learning_rate: float = 0.0002657,
    seed: int = 42,
    attention_backend: str = 'cudnn',
    attention_cudnn_min_seq: int = 4096,
    muon_gemm_backend: str = 'cublas',
    allow_mid_epoch: bool = False,
    allow_incomplete: bool = False,
    force: bool = False,
    dry_run_metadata: bool = False,
    repo_root: str | Path | None = None,
) -> dict:
    _ensure_repo_on_path(repo_root)
    from model.dense_cublas.checkpoint import validate_resume_config

    src_path = Path(source)
    if not src_path.is_file():
        raise FileNotFoundError(f'source resume checkpoint not found: {src_path}')

    src_meta, src_names = read_zip_metadata(src_path)
    dst_meta = build_stage2_metadata(
        src_meta,
        src_names,
        config_path=config_path,
        dataset_dir=dataset_dir,
        seq_len=seq_len,
        batch_size=batch_size,
        accumulation_steps=accumulation_steps,
        use_grad_checkpoint=use_grad_checkpoint,
        selective_cache_mib=selective_cache_mib,
        loss_chunk_size=loss_chunk_size,
        compute_profile=compute_profile,
        learning_rate=learning_rate,
        seed=seed,
        attention_backend=attention_backend,
        attention_cudnn_min_seq=attention_cudnn_min_seq,
        muon_gemm_backend=muon_gemm_backend,
        allow_mid_epoch=allow_mid_epoch,
        allow_incomplete=allow_incomplete,
    )

    kept_members = [
        n for n in src_names
        if n != '__metadata__.npy' and not (allow_incomplete and n.startswith('gradient/'))
    ]
    summary = {
        'source': str(src_path),
        'destination': None if destination is None else str(destination),
        'tensor_entries': len(kept_members),
        'total_entries': len(kept_members) + 1,
        'source_epoch': (src_meta.get('progress') or {}).get('epoch'),
        'source_steps': (src_meta.get('progress') or {}).get('steps'),
        'source_updates': (src_meta.get('optimizers') or {}).get('model', {}).get('updates'),
        'target_use_grad_checkpoint': dst_meta['config']['use_grad_checkpoint'],
        'target_selective_cache_mib': dst_meta['config'].get('selective_cache_mib'),
        'target_max_position_embeddings': dst_meta['config']['max_position_embeddings'],
        'target_rope_theta': dst_meta['config']['rope_theta'],
        'target_dataset_path': dst_meta['progress']['dataset_path'],
        'target_dataset_size': dst_meta['progress']['dataset_size'],
        'target_xz_fingerprint': dst_meta['progress']['data_options']['xz_fingerprint'],
        'target_compute_options': dst_meta['progress']['compute_options'],
        'target_lr': dst_meta['optimizers']['model']['lr'],
        'bf16_keys_count': len(dst_meta.get('bf16_keys', ())),
        'dry_run': bool(dry_run_metadata),
    }

    if dry_run_metadata:
        return summary

    if destination is None:
        raise ValueError('--output is required unless --dry-run-metadata is set')
    dst_path = Path(destination)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError('destination must differ from source archive')

    if dst_path.exists() and not force:
        existing_meta, _ = read_zip_metadata(dst_path)
        existing_steps = int((existing_meta.get('progress') or {}).get('steps', 0))
        if existing_steps > 0:
            raise RuntimeError(
                f'refusing to overwrite existing Stage 2 checkpoint {dst_path} '
                f'with progress steps={existing_steps} > 0 (pass --force to override)'
            )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    meta_bytes = _encode_metadata_npy(dst_meta)

    fd, tmp_name = tempfile.mkstemp(prefix=dst_path.name + '.', suffix='.tmp', dir=dst_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as raw_out:
            with zipfile.ZipFile(src_path, 'r') as z_in, zipfile.ZipFile(
                raw_out, 'w', compression=zipfile.ZIP_STORED, allowZip64=True
            ) as z_out:
                for info in z_in.infolist():
                    name = info.filename
                    if name == '__metadata__.npy':
                        continue
                    if allow_incomplete and name.startswith('gradient/'):
                        continue
                    dst_info = zipfile.ZipInfo(filename=name, date_time=info.date_time)
                    dst_info.compress_type = zipfile.ZIP_STORED
                    dst_info.external_attr = info.external_attr
                    with z_in.open(info, 'r') as src_f, z_out.open(
                        dst_info, 'w', force_zip64=True
                    ) as dst_f:
                        shutil.copyfileobj(src_f, dst_f, CHUNK_BYTES)

                meta_info = zipfile.ZipInfo(filename='__metadata__.npy')
                meta_info.compress_type = zipfile.ZIP_STORED
                z_out.writestr(meta_info, meta_bytes)
            raw_out.flush()
            os.fsync(raw_out.fileno())
        os.replace(tmp_path, dst_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    # Post-write readback verification.
    verify_meta, verify_names = read_zip_metadata(dst_path)
    if len(verify_names) != len(kept_members) + 1:
        raise RuntimeError(
            f'post-write entry count mismatch: got {len(verify_names)}, expected {len(kept_members) + 1}'
        )
    if set(verify_names) != set(kept_members) | {'__metadata__.npy'}:
        raise RuntimeError('post-write archive member names mismatch')
    if validate_resume_config(verify_meta['config'], dst_meta['config']) is not None:
        raise RuntimeError('post-write config validation mismatch')
    if verify_meta['progress'] != dst_meta['progress']:
        raise RuntimeError('post-write progress metadata mismatch')

    summary['output_bytes'] = dst_path.stat().st_size
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='Completed Stage 1 resume .npz')
    p.add_argument('--output', default=None, help='Destination Stage 2 resume .npz')
    p.add_argument('--config-path', '--config_path', dest='config_path', required=True)
    p.add_argument('--dataset-dir', '--dataset_dir', dest='dataset_dir', required=True)
    p.add_argument('--seq-len', '--seq_len', dest='seq_len', type=int, default=16384)
    p.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=1)
    p.add_argument('--accumulation-steps', '--accumulation_steps', dest='accumulation_steps', type=int, default=6)
    p.add_argument('--use-grad-checkpoint', '--use_grad_checkpoint', dest='use_grad_checkpoint', type=int, choices=[4, 5], default=5)
    p.add_argument('--selective-cache-mib', '--selective_cache_mib', dest='selective_cache_mib', type=int, default=None)
    p.add_argument('--loss-chunk-size', '--loss_chunk_size', dest='loss_chunk_size', type=int, default=2048)
    p.add_argument('--compute-profile', '--compute_profile', dest='compute_profile', default='v2_mxfp8_16k')
    p.add_argument('--learning-rate', '--learning_rate', dest='learning_rate', type=float, default=0.0002657)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--attention-backend', dest='attention_backend', default='cudnn')
    p.add_argument('--attention-cudnn-min-seq', dest='attention_cudnn_min_seq', type=int, default=4096)
    p.add_argument('--muon-gemm-backend', dest='muon_gemm_backend', default='cublas')
    p.add_argument('--repo-root', dest='repo_root', default=None)
    p.add_argument('--allow-mid-epoch', action='store_true')
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--dry-run-metadata', action='store_true')
    args = p.parse_args(argv)

    summary = prepare_stage2_resume(
        args.source,
        args.output,
        config_path=args.config_path,
        dataset_dir=args.dataset_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        use_grad_checkpoint=args.use_grad_checkpoint,
        selective_cache_mib=args.selective_cache_mib,
        loss_chunk_size=args.loss_chunk_size,
        compute_profile=args.compute_profile,
        learning_rate=args.learning_rate,
        seed=args.seed,
        attention_backend=args.attention_backend,
        attention_cudnn_min_seq=args.attention_cudnn_min_seq,
        muon_gemm_backend=args.muon_gemm_backend,
        allow_mid_epoch=args.allow_mid_epoch,
        allow_incomplete=args.allow_incomplete,
        force=args.force,
        dry_run_metadata=args.dry_run_metadata,
        repo_root=args.repo_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

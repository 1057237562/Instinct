#!/usr/bin/env python3
"""Stream-copy/convert a native cuBLAS resume.npz into a Stage 2 cooldown resume.npz.

Copies non-cast tensor .npy archive members raw as ZIP_STORED in bounded memory
(16 MiB chunks, zero decompression, zero Torch/Triton imports) so weights,
Muon uint16 mantissas, AdamW FP32 m/v, and warm per-param step counts are
preserved bit-for-bit. When upgrading Muon momentum from BF16 to FP32
(--muon-momentum-dtype fp32), stream-converts each Muon momentum .npy member
one tensor at a time from uint16 BF16 bits to IEEE-754 float32 and removes
those keys from bf16_keys. Also rewrites __metadata__.npy for native 16K RoPE,
companion AdamW beta2 (--adam-beta2), checkpoint mode, and sharded XZ corpus.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

CHUNK_BYTES = 16 * 1024 * 1024
EXPECTED_ROPE_THETA = 1_000_000.0
SUPPORTED_MOMENTUM_DTYPES = ('fp32', 'bf16')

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


def _is_muon_momentum_member(name: str) -> bool:
    return name.startswith('optimizer/model/') and name.endswith('/momentum.npy')


def _is_muon_mantissa_member(name: str) -> bool:
    return name.startswith('optimizer/model/') and name.endswith('/mantissa.npy')


def _decode_bf16_u16_to_fp32(arr: np.ndarray) -> np.ndarray:
    """Bit-exact BF16 uint16 -> float32 decode matching checkpoint.decode_array."""
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return np.ascontiguousarray((u16.astype(np.uint32) << np.uint32(16)).view(np.float32), dtype=np.float32)


def _encode_array_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _read_npy_header(fp) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(fp)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(fp)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(fp)
    return np.lib.format._read_array_header(fp, version)


def _load_member_array(zf: zipfile.ZipFile, member: str | zipfile.ZipInfo) -> np.ndarray:
    return np.load(io.BytesIO(zf.read(member)), allow_pickle=False)


def _parse_optional_float(value: str) -> float | None:
    text = str(value).strip()
    if text.lower() in ('none', 'preserve', 'keep'):
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'expected float or "none", got {value!r}') from exc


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
    muon_momentum_dtype: str = 'fp32',
    adam_beta2: float | None = 0.95,
    max_position_embeddings: int | None = None,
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
    src_mom_dtype = opt.get('muon_momentum_dtype')
    if opt.get('kind') != 'muon' or not opt.get('muon_mantissa') or src_mom_dtype not in SUPPORTED_MOMENTUM_DTYPES:
        raise ValueError(
            f"unexpected optimizer contract: kind={opt.get('kind')!r}, "
            f"muon_mantissa={opt.get('muon_mantissa')!r}, "
            f"muon_momentum_dtype={src_mom_dtype!r}"
        )
    if muon_momentum_dtype not in SUPPORTED_MOMENTUM_DTYPES:
        raise ValueError(
            f'unsupported target muon_momentum_dtype={muon_momentum_dtype!r}; '
            f'expected one of {SUPPORTED_MOMENTUM_DTYPES}'
        )
    if src_mom_dtype == 'fp32' and muon_momentum_dtype == 'bf16':
        raise ValueError(
            "unsupported lossy Muon momentum downcast 'fp32' -> 'bf16'; "
            "only 'bf16' -> 'fp32' upcast or identity copy is supported"
        )

    momentum_members = [n for n in src_names if _is_muon_momentum_member(n)]
    if not momentum_members:
        raise ValueError('source Muon checkpoint contains no optimizer/model/*/momentum.npy entries')
    momentum_keys = [n[:-4] for n in momentum_members]
    src_bf16_keys = set(src_meta.get('bf16_keys') or ())
    if src_mom_dtype == 'bf16':
        missing_bf16 = [k for k in momentum_keys if k not in src_bf16_keys]
        if missing_bf16:
            raise ValueError(
                f'source BF16 Muon momentum key(s) missing from bf16_keys: {missing_bf16[:3]}'
            )
    else:
        unexpected_bf16 = [k for k in momentum_keys if k in src_bf16_keys]
        if unexpected_bf16:
            raise ValueError(
                f'source FP32 Muon momentum key(s) unexpectedly present in bf16_keys: {unexpected_bf16[:3]}'
            )

    target_betas = None
    src_betas = opt.get('betas')
    if adam_beta2 is not None:
        if (
            isinstance(adam_beta2, bool)
            or not isinstance(adam_beta2, (int, float))
            or not math.isfinite(adam_beta2)
            or not (0.0 < float(adam_beta2) < 1.0)
        ):
            raise ValueError(f'adam_beta2 must be finite and in (0, 1), got {adam_beta2!r}')
        if not isinstance(src_betas, (list, tuple)) or len(src_betas) != 2:
            raise ValueError(f'source checkpoint has invalid optimizers.model.betas: {src_betas!r}')
        beta1 = float(src_betas[0])
        if not math.isfinite(beta1) or not (0.0 <= beta1 < 1.0):
            raise ValueError(f'source checkpoint has invalid optimizers.model.betas[0]: {beta1!r}')
        target_betas = [beta1, float(adam_beta2)]
    elif isinstance(src_betas, (list, tuple)):
        target_betas = [float(x) for x in src_betas]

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
    if max_position_embeddings is not None:
        if isinstance(max_position_embeddings, bool) or int(max_position_embeddings) < int(seq_len):
            raise ValueError(
                f'max_position_embeddings ({max_position_embeddings!r}) must be >= seq_len ({seq_len})'
            )

    raw_cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if raw_cfg.get('rope_scaling') is not None:
        raise ValueError(
            f"Stage 2 requires native RoPE with rope_scaling=None (no YaRN/LongRoPE scaling), "
            f"got {raw_cfg.get('rope_scaling')!r}"
        )
    if bool(raw_cfg.get('inference_rope_scaling', False)):
        raise ValueError(
            'Stage 2 requires native RoPE with inference_rope_scaling=False (no YaRN/LongRoPE scaling)'
        )
    if max_position_embeddings is not None:
        orig_max_pos = raw_cfg.get('max_position_embeddings')
        if orig_max_pos is not None and int(orig_max_pos) != int(max_position_embeddings):
            print(
                f"WARNING: --max-position-embeddings {int(max_position_embeddings)} overrides "
                f"{config_path}'s max_position_embeddings={orig_max_pos}; launch train_cublas.py with a "
                f"matching 16K config (e.g. trainer/config_instinct_v3_16k.json) or --max_position_embeddings "
                f"{int(max_position_embeddings)} so validate_resume_config matches.",
                file=sys.stderr,
                flush=True,
            )
        raw_cfg['max_position_embeddings'] = int(max_position_embeddings)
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
            muon_mantissa=True,
            muon_momentum_dtype=muon_momentum_dtype,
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

    # Enforce native 16K RoPE contract (no YaRN/LongRoPE scaling).
    if target_cfg.get('rope_scaling') is not None:
        raise ValueError(
            f"Stage 2 requires native RoPE with rope_scaling=None (no YaRN/LongRoPE scaling), "
            f"got {target_cfg.get('rope_scaling')!r}"
        )
    if bool(target_cfg.get('inference_rope_scaling', False)):
        raise ValueError(
            'Stage 2 requires native RoPE with inference_rope_scaling=False (no YaRN/LongRoPE scaling)'
        )
    target_cfg['inference_rope_scaling'] = False
    if 'rope_scaling' in target_cfg:
        target_cfg['rope_scaling'] = None

    target_max_pos = int(target_cfg.get('max_position_embeddings', 0))
    if target_max_pos < int(seq_len):
        raise ValueError(
            f'target config max_position_embeddings ({target_max_pos}) < seq_len ({seq_len}); '
            f'pass a {seq_len} config or --max-position-embeddings {seq_len}'
        )
    if int(seq_len) == 16384 and target_max_pos != 16384:
        raise ValueError(
            f'Stage 2 native 16K requires max_position_embeddings == 16384, got {target_max_pos}'
        )

    dst_theta = float(target_cfg.get('rope_theta', 0.0))
    if not math.isclose(dst_theta, EXPECTED_ROPE_THETA, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f'Stage 2 native RoPE requires rope_theta == {EXPECTED_ROPE_THETA}, got {target_cfg.get("rope_theta")!r}'
        )
    src_theta = float(src_cfg.get('rope_theta', EXPECTED_ROPE_THETA))
    if not math.isclose(src_theta, dst_theta, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f'rope_theta mismatch between source ({src_theta}) and target ({dst_theta})')
    target_cfg['rope_theta'] = dst_theta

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
    dst_meta['optimizers']['model']['muon_momentum_dtype'] = muon_momentum_dtype
    if target_betas is not None:
        dst_meta['optimizers']['model']['betas'] = target_betas
    if allow_incomplete:
        dst_meta['optimizers']['model']['accumulated'] = 0
        dst_meta['optimizers']['model']['present'] = []

    dst_bf16_keys = list(src_meta.get('bf16_keys') or ())
    if allow_incomplete:
        dst_bf16_keys = [k for k in dst_bf16_keys if not k.startswith('gradient/')]
    if src_mom_dtype == 'bf16' and muon_momentum_dtype == 'fp32':
        momentum_key_set = set(momentum_keys)
        dst_bf16_keys = [k for k in dst_bf16_keys if k not in momentum_key_set]
    if dst_bf16_keys:
        dst_meta['bf16_keys'] = sorted(set(dst_bf16_keys))
    else:
        dst_meta.pop('bf16_keys', None)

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


def _verify_written_stage2_archive(
    src_path: Path,
    dst_path: Path,
    dst_meta: dict,
    kept_members: list[str],
    momentum_members: list[str],
    cast_shapes: dict[str, tuple[int, ...]],
) -> None:
    from model.dense_cublas.checkpoint import validate_resume_config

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

    dst_opt = dst_meta['optimizers']['model']
    verify_opt = (verify_meta.get('optimizers') or {}).get('model')
    if verify_opt != dst_opt:
        raise RuntimeError('post-write optimizer metadata mismatch')

    target_mom_dtype = dst_opt['muon_momentum_dtype']
    if verify_opt.get('muon_momentum_dtype') != target_mom_dtype:
        raise RuntimeError(
            f"post-write muon_momentum_dtype mismatch: got {verify_opt.get('muon_momentum_dtype')!r}, "
            f'expected {target_mom_dtype!r}'
        )
    if verify_opt.get('betas') != dst_opt.get('betas'):
        raise RuntimeError(
            f"post-write betas mismatch: got {verify_opt.get('betas')!r}, expected {dst_opt.get('betas')!r}"
        )

    verify_cfg = verify_meta['config']
    if verify_cfg.get('rope_scaling') is not None or bool(verify_cfg.get('inference_rope_scaling', False)):
        raise RuntimeError('post-write RoPE config violated native no-scaling contract')

    verify_bf16 = set(verify_meta.get('bf16_keys', ()))
    expected_bf16 = set(dst_meta.get('bf16_keys', ()))
    if verify_bf16 != expected_bf16:
        raise RuntimeError('post-write bf16_keys metadata mismatch')

    expected_mom_np_dtype = np.dtype(np.float32) if target_mom_dtype == 'fp32' else np.dtype(np.uint16)
    for name in momentum_members:
        key = name[:-4]
        if target_mom_dtype == 'fp32' and key in verify_bf16:
            raise RuntimeError(f'cast FP32 momentum key still listed in bf16_keys: {key}')
        if target_mom_dtype == 'bf16' and key not in verify_bf16:
            raise RuntimeError(f'BF16 momentum key missing from bf16_keys: {key}')

    # Header-verify every momentum, bf16_keys, and mantissa member in milliseconds.
    with zipfile.ZipFile(dst_path, 'r') as z_dst:
        info_by_name = {info.filename: info for info in z_dst.infolist()}
        for info in z_dst.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise RuntimeError(f'post-write member not ZIP_STORED: {info.filename}')

        for name in momentum_members:
            with z_dst.open(info_by_name[name], 'r') as fp:
                shape, _, dtype = _read_npy_header(fp)
            if dtype != expected_mom_np_dtype:
                raise RuntimeError(
                    f'post-write momentum dtype mismatch for {name}: got {dtype}, expected {expected_mom_np_dtype}'
                )
            if name in cast_shapes and tuple(shape) != cast_shapes[name]:
                raise RuntimeError(
                    f'post-write momentum shape mismatch for {name}: got {shape}, expected {cast_shapes[name]}'
                )

        for key in sorted(verify_bf16):
            member = f'{key}.npy'
            if member not in info_by_name:
                raise RuntimeError(f'post-write bf16_keys member missing from archive: {member}')
            with z_dst.open(info_by_name[member], 'r') as fp:
                _, _, dtype = _read_npy_header(fp)
            if dtype != np.dtype(np.uint16):
                raise RuntimeError(
                    f'post-write BF16 checkpoint tensor must have uint16 storage: {key} (got {dtype})'
                )

        for name in kept_members:
            if _is_muon_mantissa_member(name):
                key = name[:-4]
                if key in verify_bf16:
                    raise RuntimeError(f'post-write mantissa key unexpectedly in bf16_keys: {key}')
                with z_dst.open(info_by_name[name], 'r') as fp:
                    _, _, dtype = _read_npy_header(fp)
                if dtype != np.dtype(np.uint16):
                    raise RuntimeError(
                        f'post-write mantissa must have uint16 storage: {key} (got {dtype})'
                    )

        # Bit-exact numeric verification on cast momentum tensors (all when <= 16, else first/mid/last).
        if cast_shapes:
            if len(momentum_members) <= 16:
                sample_members = list(momentum_members)
            else:
                sample_idx = sorted({0, len(momentum_members) // 2, len(momentum_members) - 1})
                sample_members = [momentum_members[i] for i in sample_idx]
            with zipfile.ZipFile(src_path, 'r') as z_src:
                for name in sample_members:
                    src_u16 = _load_member_array(z_src, name)
                    dst_f32 = _load_member_array(z_dst, info_by_name[name])
                    if src_u16.dtype != np.uint16 or dst_f32.dtype != np.float32:
                        raise RuntimeError(f'post-write sample dtype mismatch for {name}')
                    if dst_f32.shape != src_u16.shape:
                        raise RuntimeError(f'post-write sample shape mismatch for {name}')
                    expected_bits = src_u16.astype(np.uint32) << np.uint32(16)
                    if not np.array_equal(dst_f32.view(np.uint32), expected_bits):
                        raise RuntimeError(f'post-write bit-exact BF16->FP32 verification failed for {name}')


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
    muon_momentum_dtype: str = 'fp32',
    adam_beta2: float | None = 0.95,
    max_position_embeddings: int | None = None,
    allow_mid_epoch: bool = False,
    allow_incomplete: bool = False,
    force: bool = False,
    dry_run_metadata: bool = False,
    repo_root: str | Path | None = None,
) -> dict:
    _ensure_repo_on_path(repo_root)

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
        muon_momentum_dtype=muon_momentum_dtype,
        adam_beta2=adam_beta2,
        max_position_embeddings=max_position_embeddings,
        allow_mid_epoch=allow_mid_epoch,
        allow_incomplete=allow_incomplete,
    )

    src_opt = (src_meta.get('optimizers') or {}).get('model') or {}
    src_mom_dtype = src_opt.get('muon_momentum_dtype')
    kept_members = [
        n for n in src_names
        if n != '__metadata__.npy' and not (allow_incomplete and n.startswith('gradient/'))
    ]
    momentum_members = [n for n in kept_members if _is_muon_momentum_member(n)]
    cast_momentum = src_mom_dtype == 'bf16' and muon_momentum_dtype == 'fp32'
    cast_member_set = set(momentum_members) if cast_momentum else set()

    summary = {
        'source': str(src_path),
        'destination': None if destination is None else str(destination),
        'tensor_entries': len(kept_members),
        'total_entries': len(kept_members) + 1,
        'source_epoch': (src_meta.get('progress') or {}).get('epoch'),
        'source_steps': (src_meta.get('progress') or {}).get('steps'),
        'source_updates': src_opt.get('updates'),
        'source_muon_momentum_dtype': src_mom_dtype,
        'target_muon_momentum_dtype': dst_meta['optimizers']['model']['muon_momentum_dtype'],
        'cast_momentum_entries': len(cast_member_set),
        'source_betas': list(src_opt['betas']) if isinstance(src_opt.get('betas'), (list, tuple)) else src_opt.get('betas'),
        'target_betas': dst_meta['optimizers']['model'].get('betas'),
        'target_use_grad_checkpoint': dst_meta['config']['use_grad_checkpoint'],
        'target_selective_cache_mib': dst_meta['config'].get('selective_cache_mib'),
        'target_max_position_embeddings': dst_meta['config']['max_position_embeddings'],
        'target_rope_theta': dst_meta['config']['rope_theta'],
        'target_rope_scaling': dst_meta['config'].get('rope_scaling'),
        'target_inference_rope_scaling': dst_meta['config'].get('inference_rope_scaling'),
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

    cast_shapes: dict[str, tuple[int, ...]] = {}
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
                    if name in cast_member_set:
                        # Stream-convert one Muon momentum tensor at a time (bounded memory).
                        src_arr = _load_member_array(z_in, info)
                        if src_arr.dtype != np.uint16:
                            raise ValueError(
                                f'expected uint16 storage for BF16 Muon momentum {name}, got {src_arr.dtype}'
                            )
                        dst_arr = _decode_bf16_u16_to_fp32(src_arr)
                        cast_shapes[name] = tuple(dst_arr.shape)
                        npy_bytes = _encode_array_npy(dst_arr)
                        with z_out.open(dst_info, 'w', force_zip64=True) as dst_f:
                            dst_f.write(npy_bytes)
                        del src_arr, dst_arr, npy_bytes
                    else:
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

    _verify_written_stage2_archive(
        src_path,
        dst_path,
        dst_meta,
        kept_members,
        momentum_members,
        cast_shapes,
    )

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
    p.add_argument(
        '--muon-momentum-dtype',
        '--muon_momentum_dtype',
        dest='muon_momentum_dtype',
        choices=list(SUPPORTED_MOMENTUM_DTYPES),
        default='fp32',
        help='Target Muon momentum buffer precision (default: fp32)',
    )
    p.add_argument(
        '--adam-beta2',
        '--adam_beta2',
        dest='adam_beta2',
        type=_parse_optional_float,
        default=0.95,
        help='Target companion AdamW beta2 in (0, 1) (default: 0.95; pass "none" to preserve source)',
    )
    p.add_argument(
        '--max-position-embeddings',
        '--max_position_embeddings',
        dest='max_position_embeddings',
        type=int,
        default=None,
        help='Optional override for config max_position_embeddings (e.g. 16384)',
    )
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
        muon_momentum_dtype=args.muon_momentum_dtype,
        adam_beta2=args.adam_beta2,
        max_position_embeddings=args.max_position_embeddings,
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

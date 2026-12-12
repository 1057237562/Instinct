#!/usr/bin/env python3
"""CPU-only, Torch-free Model Soup (checkpoint averaging) for native cuBLAS .npz weights.

Stream-averages two or more ``instinct-cublas-v1`` weight (or resume) ``.npz`` archives
tensor-by-tensor in bounded memory:
  - Decodes ``bf16_keys`` ``uint16`` storage to ``float32``, accumulates in ``float64``,
    and re-encodes with IEEE round-to-nearest-even back to ``uint16`` BF16 storage.
  - Averages FP32 tensors (norms, tied embeddings) in ``float64`` and writes ``float32``.
  - Emits a clean weights-only ``.npz`` (``model/*`` + ``__metadata__.npy`` with
    ``optimizers={}``, ``rng=None``, and provenance under ``metadata['model_soup']``)
    directly loadable by ``model.dense_cublas.checkpoint.load`` and
    ``scripts/convert_cublas_checkpoint.py``.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np


def _fp32_to_bf16_u16(array: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(array, dtype=np.float32)
    bits = arr.view(np.uint32)
    nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = (bits + rounding) >> np.uint32(16)
    return np.where(nan, (bits >> np.uint32(16)) | np.uint32(0x0040), rounded).astype(np.uint16)


def _bf16_u16_to_fp32(array: np.ndarray) -> np.ndarray:
    return (np.asarray(array, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _read_member_array(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    with zf.open(member, 'r') as f:
        return np.load(io.BytesIO(f.read()), allow_pickle=False)


def _encode_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _read_metadata_and_model_keys(zf: zipfile.ZipFile, path: Path) -> tuple[dict, list[str]]:
    names = zf.namelist()
    if '__metadata__.npy' not in names:
        raise ValueError(f'missing __metadata__.npy in {path}')
    meta = json.loads(str(_read_member_array(zf, '__metadata__.npy').item()))
    if meta.get('format') != 'instinct-cublas-v1':
        raise ValueError(f"unsupported checkpoint format in {path}: {meta.get('format')!r}")
    model_keys = sorted(n[:-4] for n in names if n.startswith('model/') and n.endswith('.npy'))
    if not model_keys:
        raise ValueError(f'no model/*.npy tensors found in {path}')
    return meta, model_keys


def extract_weights_from_resume(
    source_resume: str | Path,
    destination: str | Path,
    *,
    extra_metadata: dict | None = None,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> dict:
    """Stream-extract a standard weights-only .npz from a resume.npz (zero decompression)."""
    import shutil

    src_path = Path(source_resume)
    dst_path = Path(destination)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError('destination must differ from source')

    with zipfile.ZipFile(src_path, 'r') as z_in:
        meta, model_keys = _read_metadata_and_model_keys(z_in, src_path)
        info = deepcopy(meta)
        info['optimizers'] = {}
        info['rng'] = None
        if 'bf16_keys' in info:
            model_set = set(model_keys)
            model_bf16 = sorted(k for k in info['bf16_keys'] if k in model_set)
            if model_bf16:
                info['bf16_keys'] = model_bf16
            else:
                info.pop('bf16_keys', None)
        if extra_metadata:
            info.update(extra_metadata)

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = _encode_npy(np.asarray(json.dumps(info, ensure_ascii=False)))
        fd, tmp_name = tempfile.mkstemp(prefix=dst_path.name + '.', suffix='.tmp', dir=dst_path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'wb') as raw_out:
                with zipfile.ZipFile(raw_out, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z_out:
                    for key in model_keys:
                        member = key + '.npy'
                        src_info = z_in.getinfo(member)
                        dst_info = zipfile.ZipInfo(filename=member, date_time=src_info.date_time)
                        dst_info.compress_type = zipfile.ZIP_STORED
                        dst_info.external_attr = src_info.external_attr
                        with z_in.open(src_info, 'r') as sf, z_out.open(dst_info, 'w', force_zip64=True) as df:
                            shutil.copyfileobj(sf, df, chunk_bytes)
                    meta_info = zipfile.ZipInfo(filename='__metadata__.npy')
                    meta_info.compress_type = zipfile.ZIP_STORED
                    z_out.writestr(meta_info, meta_bytes)
                raw_out.flush()
                os.fsync(raw_out.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, dst_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    # Post-write readback check
    with zipfile.ZipFile(dst_path, 'r') as z_chk:
        chk_meta, chk_keys = _read_metadata_and_model_keys(z_chk, dst_path)
        if chk_keys != model_keys:
            raise RuntimeError(f'post-write key mismatch: {len(chk_keys)} != {len(model_keys)}')
    return {
        'source': str(src_path),
        'destination': str(dst_path),
        'model_tensors': len(model_keys),
        'steps': (chk_meta.get('progress') or {}).get('steps'),
        'processed_tokens': (chk_meta.get('progress') or {}).get('processed_tokens'),
        'bytes': dst_path.stat().st_size,
    }


def average_checkpoints(
    inputs: list[str | Path],
    output: str | Path,
    *,
    weights: list[float] | None = None,
    force: bool = False,
) -> dict:
    """Compute a bounded-memory Model Soup weighted average of native cuBLAS .npz checkpoints."""
    if len(inputs) < 2:
        raise ValueError('at least two input checkpoints are required for averaging')
    in_paths = [Path(p) for p in inputs]
    out_path = Path(output)
    for p in in_paths:
        if not p.is_file():
            raise FileNotFoundError(f'input checkpoint not found: {p}')
        if p.resolve() == out_path.resolve():
            raise ValueError(f'output must differ from input {p}')
    if out_path.exists() and not force:
        raise FileExistsError(f'output already exists: {out_path} (pass --force to overwrite)')

    if weights is None:
        raw_w = [1.0] * len(in_paths)
    else:
        if len(weights) != len(in_paths):
            raise ValueError(f'expected {len(in_paths)} weights, got {len(weights)}')
        raw_w = [float(x) for x in weights]
        if any((not math.isfinite(x)) or x <= 0.0 for x in raw_w):
            raise ValueError(f'weights must be finite and positive, got {weights!r}')
    total_w = sum(raw_w)
    norm_w = [x / total_w for x in raw_w]

    zfiles: list[zipfile.ZipFile] = []
    try:
        metas: list[dict] = []
        key_lists: list[list[str]] = []
        for p in in_paths:
            zf = zipfile.ZipFile(p, 'r')
            zfiles.append(zf)
            m, ks = _read_metadata_and_model_keys(zf, p)
            metas.append(m)
            key_lists.append(ks)

        ref_meta = metas[-1]  # Use latest checkpoint's progress/config as base metadata.
        ref_keys = key_lists[0]
        ref_bf16 = sorted(k for k in (metas[0].get('bf16_keys') or ()) if k in set(ref_keys))
        ref_cfg = ref_meta.get('config')
        ref_prec = ref_meta.get('precision')

        for idx, (p, m, ks) in enumerate(zip(in_paths, metas, key_lists)):
            if ks != ref_keys:
                raise ValueError(f'model tensor key mismatch in {p}')
            cur_bf16 = sorted(k for k in (m.get('bf16_keys') or ()) if k in set(ks))
            if cur_bf16 != ref_bf16:
                raise ValueError(f'bf16_keys mismatch in {p}')
            if m.get('precision') != ref_prec:
                raise ValueError(f'precision metadata mismatch in {p}')
            if idx > 0:
                # Allow selective_cache_* config differences, require identical architecture/RoPE.
                a = {k: v for k, v in (metas[0].get('config') or {}).items()
                     if k not in ('selective_cache_mib', 'selective_cache_by_seq', 'use_grad_checkpoint')}
                b = {k: v for k, v in (m.get('config') or {}).items()
                     if k not in ('selective_cache_mib', 'selective_cache_by_seq', 'use_grad_checkpoint')}
                if a != b:
                    raise ValueError(f'structural model config mismatch in {p}')

        bf16_set = set(ref_bf16)
        out_meta = deepcopy(ref_meta)
        out_meta['optimizers'] = {}
        out_meta['rng'] = None
        if ref_bf16:
            out_meta['bf16_keys'] = ref_bf16
        else:
            out_meta.pop('bf16_keys', None)
        out_meta['model_soup'] = {
            'sources': [
                {
                    'path': str(p),
                    'weight': w,
                    'steps': (m.get('progress') or {}).get('steps'),
                    'processed_tokens': (m.get('progress') or {}).get('processed_tokens'),
                }
                for p, w, m in zip(in_paths, norm_w, metas)
            ]
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=out_path.name + '.', suffix='.tmp', dir=out_path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'wb') as raw_out:
                with zipfile.ZipFile(raw_out, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z_out:
                    for key in ref_keys:
                        member = key + '.npy'
                        is_bf16 = key in bf16_set
                        acc: np.ndarray | None = None
                        ref_shape = None
                        ref_dtype = None
                        for zf, w, p in zip(zfiles, norm_w, in_paths):
                            arr = _read_member_array(zf, member)
                            if ref_shape is None:
                                ref_shape = arr.shape
                                ref_dtype = arr.dtype
                            elif arr.shape != ref_shape or arr.dtype != ref_dtype:
                                raise ValueError(
                                    f'tensor shape/dtype mismatch on {key} in {p}: '
                                    f'({arr.shape}, {arr.dtype}) != ({ref_shape}, {ref_dtype})'
                                )
                            if is_bf16:
                                if arr.dtype != np.uint16:
                                    raise ValueError(f'BF16 tensor {key} in {p} must have uint16 storage')
                                vals = _bf16_u16_to_fp32(arr).astype(np.float64)
                            else:
                                vals = arr.astype(np.float64)
                            if acc is None:
                                acc = vals * w
                            else:
                                acc += vals * w

                        assert acc is not None
                        if is_bf16:
                            out_arr = _fp32_to_bf16_u16(acc.astype(np.float32))
                        else:
                            out_arr = acc.astype(ref_dtype)

                        info = zipfile.ZipInfo(filename=member)
                        info.compress_type = zipfile.ZIP_STORED
                        z_out.writestr(info, _encode_npy(out_arr))

                    meta_info = zipfile.ZipInfo(filename='__metadata__.npy')
                    meta_info.compress_type = zipfile.ZIP_STORED
                    z_out.writestr(meta_info, _encode_npy(np.asarray(json.dumps(out_meta, ensure_ascii=False))))
                raw_out.flush()
                os.fsync(raw_out.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    finally:
        for zf in zfiles:
            zf.close()

    with zipfile.ZipFile(out_path, 'r') as z_chk:
        chk_meta, chk_keys = _read_metadata_and_model_keys(z_chk, out_path)
        if chk_keys != ref_keys:
            raise RuntimeError('post-write model tensor count mismatch')

    return {
        'output': str(out_path),
        'bytes': out_path.stat().st_size,
        'model_tensors': len(ref_keys),
        'bf16_tensors': len(ref_bf16),
        'weights': norm_w,
        'sources': out_meta['model_soup']['sources'],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', nargs='+', required=True, help='Two or more native cuBLAS .npz weight/resume checkpoints')
    p.add_argument('--output', required=True, help='Destination averaged weights-only .npz path')
    p.add_argument('--weights', nargs='+', type=float, default=None, help='Optional positive mixing weights (normalized)')
    p.add_argument('--force', action='store_true', help='Overwrite existing output')
    args = p.parse_args(argv)
    summary = average_checkpoints(args.inputs, args.output, weights=args.weights, force=args.force)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

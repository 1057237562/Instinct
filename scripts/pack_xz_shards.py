#!/usr/bin/env python3
"""Lossless pre-tokenized uint16 Byte-Shuffle + multi-threaded xz shard packer.

Converts pre-tokenized Parquet/Arrow datasets, JSONL files, or raw little-endian
``uint16`` token streams into deterministic ``.bin.xz`` shards + ``manifest.json``
for Instinct's 50B-token pretraining pipeline.

Shard Format (``instinct-u16-bshuf-xz-v1``):
  - Flat 1D stream of little-endian ``uint16`` token IDs (vocab <= 65,536).
  - Document boundaries are encoded inline by appending ``eos_id`` after each
    document (no separate ``doc_id`` column).
  - Before ``xz`` compression, each shard of ``N`` tokens (``2N`` bytes) is
    byte-shuffled: all ``N`` low bytes followed contiguously by all ``N`` high
    bytes (``[lo_0..lo_{N-1} | hi_0..hi_{N-1}]``).
  - Compressed with multi-threaded block-based LZMA2 (``xz -T0 -<level>`` when
    the ``xz`` CLI is functional, or parallel GIL-releasing ``liblzma`` streams
    producing standard multi-stream ``.xz`` archives).
  - ``raw_sha256`` hashes the exact decompressed byte-shuffled payload (``2N``
    bytes) so streaming readers can verify integrity during decompression prior
    to unshuffling; ``compressed_sha256`` hashes the final ``.bin.xz`` file.
"""
from __future__ import annotations

import argparse
from array import array
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator, Optional, Sequence

import numpy as np

SHARD_FORMAT = "instinct-u16-bshuf-xz-v1"
DEFAULT_TOKENS_PER_SHARD = 536_870_912  # 512M tokens = 1.0 GiB raw uint16
DEFAULT_XZ_LEVEL = 6
DEFAULT_VOCAB_SIZE = 24_576
DEFAULT_EOS_ID = 2
_XZ_CLI_PROBE_CACHE: Optional[bool] = None

# Default multi-stream block sizes when using Python's C liblzma fallback.
# Roughly matches xz's 3x-dictionary MT block sizing (8 MiB dict @ -6, 16 MiB @ -7).
_LZMA_BLOCK_BYTES_BY_LEVEL = {
    0: 4 * 1024 * 1024,
    1: 4 * 1024 * 1024,
    2: 8 * 1024 * 1024,
    3: 8 * 1024 * 1024,
    4: 12 * 1024 * 1024,
    5: 16 * 1024 * 1024,
    6: 24 * 1024 * 1024,
    7: 48 * 1024 * 1024,
    8: 64 * 1024 * 1024,
    9: 64 * 1024 * 1024,
}


# ---------------------------------------------------------------------------
# Byte-Shuffle / Byte-Unshuffle (lossless, vectorized)
# ---------------------------------------------------------------------------


def byte_shuffle_u16(tokens: np.ndarray) -> np.ndarray:
    """Split little-endian ``uint16`` tokens into ``[lo_0..lo_{N-1} | hi_0..hi_{N-1}]``.

    Accepts any 1D (or flattenable) uint16 array and returns a contiguous 1D
    ``uint8`` array of length ``2 * N``. Works for any ``N >= 0`` including odd ``N``.
    """
    arr = np.ascontiguousarray(tokens, dtype="<u2").reshape(-1)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    raw = arr.view(np.uint8).reshape(n, 2)
    shuffled = np.empty(n * 2, dtype=np.uint8)
    shuffled[:n] = raw[:, 0]
    shuffled[n:] = raw[:, 1]
    return shuffled


def byte_unshuffle_u16(buf: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Interleave ``[lo_0..lo_{N-1} | hi_0..hi_{N-1}]`` back into little-endian ``uint16``."""
    u8 = np.frombuffer(buf, dtype=np.uint8)
    if u8.size % 2 != 0:
        raise ValueError(
            f"byte-shuffled uint16 buffer must have even byte length, got {u8.size}"
        )
    n = u8.size // 2
    if n == 0:
        return np.empty(0, dtype="<u2")
    out = np.empty((n, 2), dtype=np.uint8)
    out[:, 0] = u8[:n]
    out[:, 1] = u8[n:]
    return out.reshape(-1).view("<u2")


# ---------------------------------------------------------------------------
# Multi-threaded LZMA2 (.xz) Compression & Single-Core Decompression
# ---------------------------------------------------------------------------


def xz_cli_available(xz_bin: str = "xz") -> bool:
    """Return True iff the ``xz`` executable exists and actually runs cleanly."""
    global _XZ_CLI_PROBE_CACHE
    if xz_bin == "xz" and _XZ_CLI_PROBE_CACHE is not None:
        return _XZ_CLI_PROBE_CACHE
    exe = shutil.which(xz_bin)
    ok = False
    if exe:
        try:
            res = subprocess.run(
                [exe, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                check=False,
            )
            ok = res.returncode == 0
        except OSError:
            ok = False
    if xz_bin == "xz":
        _XZ_CLI_PROBE_CACHE = ok
    return ok


def _resolve_threads(threads: int) -> int:
    if threads <= 0:
        return max(1, os.cpu_count() or 1)
    return int(threads)


def _validate_xz_level(level: int) -> int:
    lvl = int(level)
    if not (0 <= lvl <= 9):
        raise ValueError(f"--xz-level must be in 0..9, got {level}")
    return lvl


def _compress_xz_liblzma_mt(
    data: bytes | bytearray | memoryview | np.ndarray,
    *,
    level: int = DEFAULT_XZ_LEVEL,
    threads: int = 0,
    block_bytes: Optional[int] = None,
) -> bytes:
    """Parallel C ``liblzma`` compressor writing standard concatenated ``.xz`` streams.

    Python's ``lzma.compress`` releases the GIL inside ``liblzma``, so a thread
    pool saturates all CPU cores with zero subprocess overhead while emitting
    RFC-compliant multi-stream ``.xz`` output decoded transparently by ``xz -d``
    and Python ``lzma``.
    """
    lvl = _validate_xz_level(level)
    view = memoryview(data).cast("B")
    total = len(view)
    if total == 0:
        return lzma.compress(b"", format=lzma.FORMAT_XZ, preset=lvl)

    workers = _resolve_threads(threads)
    blk = int(block_bytes) if block_bytes else _LZMA_BLOCK_BYTES_BY_LEVEL.get(lvl, 24 * 1024 * 1024)
    # Only split when data is large enough to benefit from multiple threads.
    if workers <= 1 or total <= blk:
        return lzma.compress(view, format=lzma.FORMAT_XZ, preset=lvl)

    chunks = [view[i : i + blk] for i in range(0, total, blk)]
    n_workers = min(workers, len(chunks))

    def _encode_one(chunk: memoryview) -> bytes:
        return lzma.compress(chunk, format=lzma.FORMAT_XZ, preset=lvl)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        compressed_parts = list(pool.map(_encode_one, chunks))
    return b"".join(compressed_parts)


def compress_xz_bytes(
    data: bytes | bytearray | memoryview | np.ndarray,
    *,
    level: int = DEFAULT_XZ_LEVEL,
    threads: int = 0,
    use_xz_cli: bool = True,
    xz_bin: str = "xz",
    block_bytes: Optional[int] = None,
) -> bytes:
    """Compress raw bytes to a standard ``.xz`` stream using ``xz -T0`` or MT ``liblzma``."""
    lvl = _validate_xz_level(level)
    view = memoryview(data).cast("B")
    if use_xz_cli and xz_cli_available(xz_bin):
        exe = shutil.which(xz_bin) or xz_bin
        t_flag = f"-T{max(0, int(threads))}"
        cmd = [exe, "-z", f"-{lvl}", t_flag, "--stdout"]
        proc = subprocess.run(
            cmd,
            input=view,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
        # Fall back cleanly if the CLI fails for an environment reason.
    return _compress_xz_liblzma_mt(view, level=lvl, threads=threads, block_bytes=block_bytes)


def _compress_xz_to_file_with_parts(
    data: bytes | bytearray | memoryview | np.ndarray,
    dst_path: str | Path,
    *,
    level: int = DEFAULT_XZ_LEVEL,
    threads: int = 0,
    use_xz_cli: bool = True,
    xz_bin: str = "xz",
    block_bytes: Optional[int] = None,
) -> tuple[int, str, Optional[list[int]]]:
    """Compress ``data`` into ``dst_path``, returning ``(bytes, sha256, stream_part_sizes)``."""
    lvl = _validate_xz_level(level)
    dst = Path(dst_path)
    view = memoryview(data).cast("B")
    hasher = hashlib.sha256()
    written = 0

    if use_xz_cli and xz_cli_available(xz_bin):
        exe = shutil.which(xz_bin) or xz_bin
        t_flag = f"-T{max(0, int(threads))}"
        cmd = [exe, "-z", f"-{lvl}", t_flag, "--stdout"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None

        # Feed stdin in a writer thread while draining stdout to avoid pipe deadlock.
        write_error: list[BaseException] = []

        def _feed() -> None:
            try:
                step = 4 * 1024 * 1024
                for off in range(0, len(view), step):
                    proc.stdin.write(view[off : off + step])
                proc.stdin.close()
            except BaseException as exc:  # pragma: no cover - guarded fallback
                write_error.append(exc)

        import threading

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        with dst.open("wb") as out_f:
            while True:
                buf = proc.stdout.read(4 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                hasher.update(buf)
                written += len(buf)
            out_f.flush()
            os.fsync(out_f.fileno())
        feeder.join()
        _ = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait()
        if rc == 0 and not write_error:
            return written, hasher.hexdigest(), None
        # Clean partial file before fallback
        dst.unlink(missing_ok=True)
        hasher = hashlib.sha256()
        written = 0

    # Parallel C liblzma fallback writing standard multi-stream .xz chunks
    total = len(view)
    workers = _resolve_threads(threads)
    blk = int(block_bytes) if block_bytes else _LZMA_BLOCK_BYTES_BY_LEVEL.get(lvl, 24 * 1024 * 1024)
    part_sizes: list[int] = []

    with dst.open("wb") as out_f:
        if total == 0:
            comp = lzma.compress(b"", format=lzma.FORMAT_XZ, preset=lvl)
            out_f.write(comp)
            hasher.update(comp)
            written += len(comp)
            part_sizes.append(len(comp))
        elif workers <= 1 or total <= blk:
            comp = lzma.compress(view, format=lzma.FORMAT_XZ, preset=lvl)
            out_f.write(comp)
            hasher.update(comp)
            written += len(comp)
            part_sizes.append(len(comp))
        else:
            chunks = [view[i : i + blk] for i in range(0, total, blk)]
            n_workers = min(workers, len(chunks))

            def _encode_one(chunk: memoryview) -> bytes:
                return lzma.compress(chunk, format=lzma.FORMAT_XZ, preset=lvl)

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for comp in pool.map(_encode_one, chunks):
                    out_f.write(comp)
                    hasher.update(comp)
                    written += len(comp)
                    part_sizes.append(len(comp))
        out_f.flush()
        os.fsync(out_f.fileno())

    return written, hasher.hexdigest(), part_sizes


def compress_xz_to_file(
    data: bytes | bytearray | memoryview | np.ndarray,
    dst_path: str | Path,
    *,
    level: int = DEFAULT_XZ_LEVEL,
    threads: int = 0,
    use_xz_cli: bool = True,
    xz_bin: str = "xz",
    block_bytes: Optional[int] = None,
) -> tuple[int, str]:
    """Compress ``data`` into ``dst_path``, returning ``(compressed_bytes, compressed_sha256)``."""
    written, digest, _ = _compress_xz_to_file_with_parts(
        data,
        dst_path,
        level=level,
        threads=threads,
        use_xz_cli=use_xz_cli,
        xz_bin=xz_bin,
        block_bytes=block_bytes,
    )
    return written, digest


def decompress_xz_bytes(data: bytes | memoryview) -> bytes:
    """Single-core decompression of single- or multi-stream ``.xz`` bytes."""
    return lzma.decompress(data, format=lzma.FORMAT_XZ)


def decompress_xz_file(src_path: str | Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> bytes:
    """Read and decompress an ``.xz`` file on a single core via ``lzma.open``."""
    parts: list[bytes] = []
    with lzma.open(src_path, mode="rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            parts.append(chunk)
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Atomic Shard Writer & Manifest
# ---------------------------------------------------------------------------


def shard_filename(index: int) -> str:
    return f"shard_{index:04d}.bin.xz"


def write_shard_atomic(
    tokens: np.ndarray,
    out_dir: str | Path,
    index: int,
    *,
    xz_level: int = DEFAULT_XZ_LEVEL,
    threads: int = 0,
    use_xz_cli: bool = True,
    verify: bool = True,
    block_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """Byte-shuffle, xz-compress, atomically write, and verify one shard."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    arr = np.ascontiguousarray(tokens, dtype="<u2").reshape(-1)
    num_tokens = int(arr.size)
    shuffled = byte_shuffle_u16(arr)
    raw_bytes = int(shuffled.size)
    raw_sha256 = hashlib.sha256(shuffled.tobytes() if raw_bytes < 16 * 1024 * 1024 else memoryview(shuffled)).hexdigest()

    fname = shard_filename(index)
    final_path = out_root / fname
    fd, tmp_name = tempfile.mkstemp(dir=out_root, prefix=f".{fname}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        comp_bytes, comp_sha256, part_sizes = _compress_xz_to_file_with_parts(
            shuffled,
            tmp_path,
            level=xz_level,
            threads=threads,
            use_xz_cli=use_xz_cli,
            block_bytes=block_bytes,
        )
        if verify:
            workers = _resolve_threads(threads)
            if part_sizes and len(part_sizes) > 1 and workers > 1:
                # Read compressed multi-stream parts back from disk, verify exact
                # compressed_sha256, then decompress all streams in parallel (GIL-free
                # C liblzma) to verify exact raw_sha256 ~15x faster than single-core.
                disk_comp_hash = hashlib.sha256()
                disk_comp_len = 0
                disk_parts: list[bytes] = []
                with tmp_path.open("rb") as f:
                    for psz in part_sizes:
                        part = f.read(psz)
                        disk_comp_hash.update(part)
                        disk_comp_len += len(part)
                        disk_parts.append(part)
                    tail = f.read(1)
                    if tail:
                        disk_comp_len += len(tail)
                        disk_comp_hash.update(tail)
                if disk_comp_len != comp_bytes or disk_comp_hash.hexdigest() != comp_sha256:
                    raise IOError(
                        f"compressed_sha256 verification failed for {fname}: "
                        f"expected {comp_sha256} ({comp_bytes} B), got {disk_comp_hash.hexdigest()} ({disk_comp_len} B)"
                    )
                raw_check = hashlib.sha256()
                raw_len = 0
                n_ver = min(workers, len(disk_parts))
                with ThreadPoolExecutor(max_workers=n_ver) as vpool:
                    for dec in vpool.map(lambda p: lzma.decompress(p, format=lzma.FORMAT_XZ), disk_parts):
                        raw_check.update(dec)
                        raw_len += len(dec)
                if raw_len != raw_bytes or raw_check.hexdigest() != raw_sha256:
                    raise IOError(
                        f"raw_sha256 verification failed for {fname}: "
                        f"expected {raw_sha256} ({raw_bytes} B), got {raw_check.hexdigest()} ({raw_len} B)"
                    )
            else:
                # Verify compressed_sha256 on disk and raw_sha256 by streaming decompression.
                disk_comp_hash = hashlib.sha256()
                disk_comp_len = 0
                with tmp_path.open("rb") as f:
                    while True:
                        blk = f.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        disk_comp_hash.update(blk)
                        disk_comp_len += len(blk)
                if disk_comp_len != comp_bytes or disk_comp_hash.hexdigest() != comp_sha256:
                    raise IOError(
                        f"compressed_sha256 verification failed for {fname}: "
                        f"expected {comp_sha256} ({comp_bytes} B), got {disk_comp_hash.hexdigest()} ({disk_comp_len} B)"
                    )
                raw_check = hashlib.sha256()
                raw_len = 0
                with lzma.open(tmp_path, mode="rb") as xf:
                    while True:
                        blk = xf.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        raw_check.update(blk)
                        raw_len += len(blk)
                if raw_len != raw_bytes or raw_check.hexdigest() != raw_sha256:
                    raise IOError(
                        f"raw_sha256 verification failed for {fname}: "
                        f"expected {raw_sha256} ({raw_bytes} B), got {raw_check.hexdigest()} ({raw_len} B)"
                    )
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "index": int(index),
        "filename": fname,
        "num_tokens": num_tokens,
        "raw_bytes": raw_bytes,
        "compressed_bytes": int(comp_bytes),
        "raw_sha256": raw_sha256,
        "compressed_sha256": comp_sha256,
    }


def write_manifest_atomic(manifest: dict[str, Any], out_dir: str | Path) -> Path:
    """Atomically write ``manifest.json`` inside ``out_dir``."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    final_path = out_root / "manifest.json"
    fd, tmp_name = tempfile.mkstemp(dir=out_root, prefix=".manifest.json.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return final_path


# ---------------------------------------------------------------------------
# Input Streamers (Parquet / Arrow / JSONL / Raw uint16)
# ---------------------------------------------------------------------------


def _validate_tokens_u16(arr: np.ndarray, vocab_size: int) -> np.ndarray:
    """Validate token IDs fit in uint16 and ``[0, vocab_size)``, returning ``<u2``."""
    if arr.size == 0:
        return np.empty(0, dtype="<u2")
    if arr.dtype == np.dtype("<u2") or arr.dtype == np.uint16:
        if vocab_size < 65536 and int(arr.max()) >= vocab_size:
            raise ValueError(
                f"token ID {int(arr.max())} exceeds configured vocab_size={vocab_size}"
            )
        return np.ascontiguousarray(arr, dtype="<u2")
    lo = int(arr.min())
    hi = int(arr.max())
    if lo < 0 or hi > 65535:
        raise ValueError(f"token IDs must be in [0, 65535] for uint16 format, got [{lo}, {hi}]")
    if hi >= vocab_size:
        raise ValueError(f"token ID {hi} exceeds configured vocab_size={vocab_size}")
    return np.ascontiguousarray(arr, dtype="<u2")


def _load_fast_tokenizer(tokenizer_path: str | Path):
    """Load Rust ``tokenizers.Tokenizer`` (preferred) or HuggingFace AutoTokenizer."""
    p = Path(tokenizer_path)
    tok_json = p / "tokenizer.json" if p.is_dir() else p
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer as RustTokenizer

            return ("rust", RustTokenizer.from_file(str(tok_json)))
        except Exception:
            pass
    from transformers import AutoTokenizer

    return ("hf", AutoTokenizer.from_pretrained(str(p)))


def _encode_texts(tok_pair: tuple[str, Any], texts: list[str]) -> list[list[int]]:
    kind, tok = tok_pair
    if kind == "rust":
        encs = tok.encode_batch(texts, add_special_tokens=False)
        return [e.ids for e in encs]
    return tok(texts, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False).input_ids


def _flatten_docs_with_eos(
    docs: Sequence[Sequence[int] | np.ndarray],
    *,
    eos_id: int,
    eos_policy: str,
    vocab_size: int,
    bos_id: Optional[int] = None,
) -> np.ndarray:
    """Flatten a batch of document token sequences with optional ``bos_id`` and inline ``eos_id``."""
    if eos_policy not in ("ensure", "always", "never"):
        raise ValueError(f"invalid eos_policy {eos_policy!r}; expected ensure|always|never")
    # Fast C-level path for Python lists/tuples of ints (avoids millions of tiny numpy arrays).
    if docs and isinstance(docs[0], (list, tuple)):
        buf = array("H")
        try:
            for doc in docs:
                if not doc:
                    continue
                if bos_id is not None and doc[0] != bos_id:
                    buf.append(bos_id)
                buf.extend(doc)
                if eos_policy == "always":
                    buf.append(eos_id)
                elif eos_policy == "ensure" and doc[-1] != eos_id:
                    buf.append(eos_id)
            if not buf:
                return np.empty(0, dtype="<u2")
            out = np.frombuffer(buf, dtype="<u2").copy()
            if vocab_size < 65536 and int(out.max()) >= vocab_size:
                raise ValueError(
                    f"token ID {int(out.max())} exceeds configured vocab_size={vocab_size}"
                )
            return out
        except (OverflowError, TypeError):
            # Fall through to strict NumPy validator for detailed error messages or mixed types.
            pass

    parts: list[np.ndarray] = []
    eos_arr = np.asarray([eos_id], dtype="<u2")
    bos_arr = np.asarray([bos_id], dtype="<u2") if bos_id is not None else None
    for doc in docs:
        if doc is None:
            continue
        arr = np.asarray(doc)
        if arr.size == 0:
            continue
        u16 = _validate_tokens_u16(arr.reshape(-1), vocab_size)
        if bos_arr is not None and int(u16[0]) != bos_id:
            parts.append(bos_arr)
        parts.append(u16)
        if eos_policy == "always":
            parts.append(eos_arr)
        elif eos_policy == "ensure":
            if int(u16[-1]) != eos_id:
                parts.append(eos_arr)
    if not parts:
        return np.empty(0, dtype="<u2")
    return np.concatenate(parts)


def _expand_inputs(paths: Sequence[str | Path]) -> list[Path]:
    supported = (".parquet", ".pq", ".arrow", ".feather", ".ipc", ".jsonl", ".bin", ".u16", ".npy")
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"input path does not exist: {p}")
        if p.is_dir():
            found = sorted(
                f for f in p.rglob("*")
                if f.is_file()
                and not f.name.endswith(".report.json")
                and (f.suffix.lower() in supported or f.name.lower().endswith(".tokens.u16"))
            )
            if not found:
                raise FileNotFoundError(f"no supported dataset files found under {p}")
            out.extend(found)
        else:
            out.append(p)
    return out


def _detect_column(schema_names: Sequence[str], requested: Optional[str]) -> str:
    if requested:
        if requested not in schema_names:
            raise ValueError(f"column {requested!r} not found in schema {list(schema_names)}")
        return requested
    for candidate in ("input_ids", "tokens", "token_ids", "text", "content"):
        if candidate in schema_names:
            return candidate
    raise ValueError(
        f"cannot auto-detect token or text column from {list(schema_names)}; pass --column"
    )


def _iter_arrow_column_chunks(
    pa_col,
    *,
    col_name: str,
    eos_id: int,
    eos_policy: str,
    vocab_size: int,
    tokenizer_pair: Optional[tuple[str, Any]],
    bos_id: Optional[int] = None,
) -> Iterator[np.ndarray]:
    import pyarrow as pa

    col_type = pa_col.type
    pa_chunks = pa_col.iterchunks() if hasattr(pa_col, "iterchunks") else (pa_col,)
    if pa.types.is_list(col_type) or pa.types.is_large_list(col_type) or pa.types.is_fixed_size_list(col_type):
        # Pre-tokenized list-of-tokens column (one document per row).
        # Fast path: extract offsets + flat values without per-token Python boxing when possible.
        for chunk in pa_chunks:
            if len(chunk) == 0:
                continue
            if pa.types.is_fixed_size_list(chunk.type) or bos_id is not None:
                docs = chunk.to_pylist()
                yield _flatten_docs_with_eos(
                    docs, eos_id=eos_id, eos_policy=eos_policy, vocab_size=vocab_size, bos_id=bos_id
                )
                continue
            # Vectorized Arrow ListArray -> flat values + offsets
            values_np = chunk.values.to_numpy(zero_copy_only=False)
            offsets = chunk.offsets.to_numpy(zero_copy_only=False)
            if chunk.null_count == 0 and eos_policy in ("always", "never"):
                # Pure NumPy fast path!
                u16_vals = _validate_tokens_u16(values_np, vocab_size)
                if eos_policy == "never":
                    start = int(offsets[0])
                    end = int(offsets[-1])
                    yield u16_vals[start:end]
                else:
                    lengths = np.diff(offsets)
                    nonempty = lengths > 0
                    if not np.any(nonempty):
                        continue
                    total_vals = int(lengths[nonempty].sum())
                    n_docs = int(nonempty.sum())
                    out = np.empty(total_vals + n_docs, dtype="<u2")
                    pos = 0
                    for s, e in zip(offsets[:-1], offsets[1:]):
                        ln = int(e - s)
                        if ln <= 0:
                            continue
                        out[pos : pos + ln] = u16_vals[int(s) : int(e)]
                        out[pos + ln] = eos_id
                        pos += ln + 1
                    yield out
            else:
                docs = chunk.to_pylist()
                yield _flatten_docs_with_eos(
                    docs, eos_id=eos_id, eos_policy=eos_policy, vocab_size=vocab_size, bos_id=bos_id
                )
    elif pa.types.is_integer(col_type):
        # Flat 1D stream of pre-tokenized integer token IDs.
        for chunk in pa_chunks:
            if len(chunk) == 0:
                continue
            arr = chunk.to_numpy(zero_copy_only=False)
            yield _validate_tokens_u16(arr, vocab_size)
    elif pa.types.is_string(col_type) or pa.types.is_large_string(col_type) or pa.types.is_string_view(col_type):
        if tokenizer_pair is None:
            raise ValueError(
                f"column {col_name!r} is text; pass --tokenizer <path> to tokenize it into uint16 shards"
            )
        texts = [t for t in pa_col.to_pylist() if t]
        if texts:
            encoded = _encode_texts(tokenizer_pair, texts)
            yield _flatten_docs_with_eos(
                encoded,
                eos_id=eos_id,
                eos_policy=eos_policy if eos_policy != "never" else "always",
                vocab_size=vocab_size,
                bos_id=bos_id,
            )
    else:
        raise ValueError(f"unsupported Arrow column type {col_type} for column {col_name!r}")


def _resolve_rust_compiler_exe(explicit: Optional[str | Path] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"rust tokenizer binary not found: {p}")
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "dataset_compiler/target/release/dataset_compiler.exe",
        "dataset_compiler/target/release/dataset_compiler",
    ):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    return None


def _iter_parquet_rust_u16_chunks(
    compiler_exe: Path,
    fpath: Path,
    *,
    tokenizer_path: str | Path,
    col_name: str,
    eos_id: int,
    bos_id: Optional[int],
    vocab_size: int,
    threads: int,
    raw_chunk_tokens: int,
) -> Iterator[np.ndarray]:
    """Stream lock-free multi-threaded Rust tokenized uint16 chunks over a binary pipe."""
    tok_p = Path(tokenizer_path)
    tok_json = tok_p / "tokenizer.json" if tok_p.is_dir() else tok_p
    cmd = [
        str(compiler_exe),
        "tokenize-stream",
        "--input",
        str(fpath),
        "--output",
        "-",
        "--tokenizer",
        str(tok_json),
        "--column",
        col_name,
        "--eos",
        str(eos_id),
        "--vocab-size",
        str(vocab_size),
        "--threads",
        str(max(0, int(threads))),
    ]
    if bos_id is not None:
        cmd.extend(["--bos", str(bos_id)])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None)
    assert proc.stdout is not None
    read_bytes = max(2, int(raw_chunk_tokens) * 2)
    carry = b""
    try:
        while True:
            buf = proc.stdout.read(read_bytes)
            if not buf:
                break
            if carry:
                buf = carry + buf
                carry = b""
            if len(buf) % 2 != 0:
                carry = buf[-1:]
                buf = buf[:-1]
            if buf:
                yield np.frombuffer(buf, dtype="<u2").copy()
        if carry:
            raise IOError(f"odd trailing byte from rust tokenize-stream on {fpath}")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"rust tokenize-stream exited with code {rc} on {fpath}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def iter_source_token_chunks(
    inputs: Sequence[str | Path],
    *,
    column: Optional[str] = None,
    eos_id: int = DEFAULT_EOS_ID,
    eos_policy: str = "ensure",
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    tokenizer_path: Optional[str | Path] = None,
    bos_id: Optional[int] = None,
    batch_rows: int = 8192,
    raw_chunk_tokens: int = 8 * 1024 * 1024,
    rust_tokenizer: bool = False,
    rust_compiler_exe: Optional[str | Path] = None,
    tokenizer_threads: int = 0,
) -> Iterator[np.ndarray]:
    """Stream validated ``<u2`` token chunks from Parquet, Arrow, JSONL, or raw ``uint16`` files."""
    if bos_id is not None and not (0 <= bos_id < vocab_size):
        raise ValueError(f"--bos-id {bos_id} must be in [0, {vocab_size})")
    files = _expand_inputs(inputs)
    compiler_exe = _resolve_rust_compiler_exe(rust_compiler_exe) if (rust_tokenizer or rust_compiler_exe) else None
    tok_pair: Optional[tuple[str, Any]] = None

    for fpath in files:
        lower = fpath.name.lower()
        suffix = fpath.suffix.lower()

        if suffix in (".bin", ".u16") or lower.endswith(".tokens.u16"):
            size = fpath.stat().st_size
            if size % 2 != 0:
                raise ValueError(f"raw uint16 file {fpath} has odd byte length {size}")
            with fpath.open("rb") as f:
                while True:
                    raw = f.read(raw_chunk_tokens * 2)
                    if not raw:
                        break
                    arr = np.frombuffer(raw, dtype="<u2")
                    yield _validate_tokens_u16(arr, vocab_size)

        elif suffix == ".npy":
            arr = np.load(fpath, mmap_mode="r").reshape(-1)
            for off in range(0, arr.size, raw_chunk_tokens):
                yield _validate_tokens_u16(np.asarray(arr[off : off + raw_chunk_tokens]), vocab_size)

        elif suffix in (".parquet", ".pq"):
            import pyarrow as pa
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(fpath)
            col_name = _detect_column(pf.schema_arrow.names, column)
            col_type = pf.schema_arrow.field(col_name).type
            is_text_col = (
                pa.types.is_string(col_type)
                or pa.types.is_large_string(col_type)
                or pa.types.is_string_view(col_type)
            )
            if is_text_col and compiler_exe is not None and tokenizer_path and eos_policy == "ensure":
                yield from _iter_parquet_rust_u16_chunks(
                    compiler_exe,
                    fpath,
                    tokenizer_path=tokenizer_path,
                    col_name=col_name,
                    eos_id=eos_id,
                    bos_id=bos_id,
                    vocab_size=vocab_size,
                    threads=tokenizer_threads,
                    raw_chunk_tokens=raw_chunk_tokens,
                )
            else:
                if is_text_col and tok_pair is None and tokenizer_path:
                    tok_pair = _load_fast_tokenizer(tokenizer_path)
                for batch in pf.iter_batches(batch_size=batch_rows, columns=[col_name]):
                    yield from _iter_arrow_column_chunks(
                        batch.column(0),
                        col_name=col_name,
                        eos_id=eos_id,
                        eos_policy=eos_policy,
                        vocab_size=vocab_size,
                        tokenizer_pair=tok_pair,
                        bos_id=bos_id,
                    )

        elif suffix in (".arrow", ".feather", ".ipc"):
            if tok_pair is None and tokenizer_path:
                tok_pair = _load_fast_tokenizer(tokenizer_path)
            import pyarrow as pa
            import pyarrow.ipc as ipc

            with pa.memory_map(str(fpath), "r") as source:
                try:
                    reader = ipc.open_file(source)
                    col_name = _detect_column(reader.schema.names, column)
                    for i in range(reader.num_record_batches):
                        batch = reader.get_batch(i)
                        yield from _iter_arrow_column_chunks(
                            batch.column(col_name),
                            col_name=col_name,
                            eos_id=eos_id,
                            eos_policy=eos_policy,
                            vocab_size=vocab_size,
                            tokenizer_pair=tok_pair,
                            bos_id=bos_id,
                        )
                except pa.ArrowInvalid:
                    source.seek(0)
                    reader = ipc.open_stream(source)
                    col_name = _detect_column(reader.schema.names, column)
                    for batch in reader:
                        yield from _iter_arrow_column_chunks(
                            batch.column(col_name),
                            col_name=col_name,
                            eos_id=eos_id,
                            eos_policy=eos_policy,
                            vocab_size=vocab_size,
                            tokenizer_pair=tok_pair,
                            bos_id=bos_id,
                        )

        elif suffix == ".jsonl":
            if tok_pair is None and tokenizer_path:
                tok_pair = _load_fast_tokenizer(tokenizer_path)
            text_buf: list[str] = []
            doc_buf: list[list[int]] = []
            with fpath.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if column and column in rec:
                        val = rec[column]
                        if isinstance(val, list):
                            doc_buf.append(val)
                        else:
                            text_buf.append(str(val))
                    elif isinstance(rec.get("input_ids"), list):
                        doc_buf.append(rec["input_ids"])
                    elif isinstance(rec.get("tokens"), list):
                        doc_buf.append(rec["tokens"])
                    elif "text" in rec and rec["text"]:
                        text_buf.append(str(rec["text"]))

                    if len(doc_buf) >= batch_rows:
                        yield _flatten_docs_with_eos(
                            doc_buf, eos_id=eos_id, eos_policy=eos_policy, vocab_size=vocab_size, bos_id=bos_id
                        )
                        doc_buf.clear()
                    if len(text_buf) >= batch_rows:
                        if tok_pair is None:
                            raise ValueError("JSONL contains text; pass --tokenizer <path>")
                        encoded = _encode_texts(tok_pair, text_buf)
                        yield _flatten_docs_with_eos(
                            encoded, eos_id=eos_id, eos_policy=eos_policy, vocab_size=vocab_size, bos_id=bos_id
                        )
                        text_buf.clear()
            if doc_buf:
                yield _flatten_docs_with_eos(
                    doc_buf, eos_id=eos_id, eos_policy=eos_policy, vocab_size=vocab_size, bos_id=bos_id
                )
            if text_buf:
                if tok_pair is None:
                    raise ValueError("JSONL contains text; pass --tokenizer <path>")
                encoded = _encode_texts(tok_pair, text_buf)
                yield _flatten_docs_with_eos(
                    encoded, eos_id=eos_id, eos_policy=eos_policy, vocab_size=vocab_size, bos_id=bos_id
                )
        else:
            raise ValueError(f"unsupported input file type: {fpath}")


# ---------------------------------------------------------------------------
# Sharding Orchestrator
# ---------------------------------------------------------------------------


def pack_token_stream(
    token_chunks: Iterator[np.ndarray],
    out_dir: str | Path,
    *,
    tokens_per_shard: int = DEFAULT_TOKENS_PER_SHARD,
    xz_level: int = DEFAULT_XZ_LEVEL,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    eos_id: int = DEFAULT_EOS_ID,
    threads: int = 0,
    use_xz_cli: bool = True,
    verify: bool = True,
    max_tokens: Optional[int] = None,
    block_bytes: Optional[int] = None,
    shard_workers: int = 1,
    quiet: bool = False,
) -> dict[str, Any]:
    """Pack an iterator of ``uint16`` chunks into Byte-Shuffled ``.bin.xz`` shards + ``manifest.json``."""
    if tokens_per_shard <= 0:
        raise ValueError(f"--tokens-per-shard must be positive, got {tokens_per_shard}")
    if not (1 <= vocab_size <= 65536):
        raise ValueError(f"--vocab-size must be in [1, 65536], got {vocab_size}")
    if not (0 <= eos_id < vocab_size):
        raise ValueError(f"--eos-id {eos_id} must be in [0, {vocab_size})")
    _validate_xz_level(xz_level)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    n_shard_workers = max(1, int(shard_workers))
    total_threads = _resolve_threads(threads)
    per_shard_threads = max(1, total_threads // n_shard_workers) if n_shard_workers > 1 else threads

    shard_buf = np.empty(tokens_per_shard, dtype="<u2")
    fill = 0
    shard_idx = 0
    total_tokens = 0
    shards_meta: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _encode_shard(buf: np.ndarray, idx: int) -> tuple[dict[str, Any], float]:
        st = time.perf_counter()
        meta = write_shard_atomic(
            buf,
            out_root,
            idx,
            xz_level=xz_level,
            threads=per_shard_threads,
            use_xz_cli=use_xz_cli,
            verify=verify,
            block_bytes=block_bytes,
        )
        return meta, max(1e-6, time.perf_counter() - st)

    def _record_shard(meta: dict[str, Any], elapsed: float) -> None:
        shards_meta.append(meta)
        if not quiet:
            bpt = meta["compressed_bytes"] / max(1, meta["num_tokens"])
            ratio = meta["raw_bytes"] / max(1, meta["compressed_bytes"])
            tot_dt = max(1e-6, time.perf_counter() - t0)
            print(
                f"[pack_xz] shard {meta['index']:04d}: {meta['num_tokens']:,} tok | "
                f"raw={meta['raw_bytes']/1e6:.2f} MB -> xz={meta['compressed_bytes']/1e6:.2f} MB "
                f"({ratio:.2f}x, {bpt:.3f} B/tok) in {elapsed:.2f}s (wall {tot_dt:.1f}s)",
                flush=True,
            )

    # Always overlap shard compression/verification with upstream tokenization via a
    # bounded background worker pool (strictly ordered manifest emission).
    pending: deque[Future[tuple[dict[str, Any], float]]] = deque()

    with ThreadPoolExecutor(max_workers=n_shard_workers) as shard_pool:
        def _submit_shard(count: int) -> None:
            nonlocal shard_idx, shard_buf
            if count <= 0:
                return
            while len(pending) >= n_shard_workers:
                meta, elapsed = pending.popleft().result()
                _record_shard(meta, elapsed)
            payload = shard_buf[:count] if count == tokens_per_shard else shard_buf[:count].copy()
            idx = shard_idx
            shard_idx += 1
            pending.append(shard_pool.submit(_encode_shard, payload, idx))
            if count == tokens_per_shard:
                shard_buf = np.empty(tokens_per_shard, dtype="<u2")

        remaining_limit = max_tokens
        for chunk in token_chunks:
            arr = _validate_tokens_u16(np.asarray(chunk).reshape(-1), vocab_size)
            if arr.size == 0:
                continue
            if remaining_limit is not None:
                if remaining_limit <= 0:
                    break
                if arr.size > remaining_limit:
                    arr = arr[:remaining_limit]
                remaining_limit -= int(arr.size)

            pos = 0
            n = int(arr.size)
            while pos < n:
                take = min(tokens_per_shard - fill, n - pos)
                shard_buf[fill : fill + take] = arr[pos : pos + take]
                fill += take
                pos += take
                total_tokens += take
                if fill == tokens_per_shard:
                    _submit_shard(fill)
                    fill = 0

            if remaining_limit is not None and remaining_limit <= 0:
                break

        if fill > 0:
            _submit_shard(fill)

        while pending:
            meta, elapsed = pending.popleft().result()
            _record_shard(meta, elapsed)

    manifest = {
        "format": SHARD_FORMAT,
        "dtype": "uint16",
        "endianness": "little",
        "byte_shuffle": True,
        "compression": "xz",
        "xz_level": int(xz_level),
        "vocab_size": int(vocab_size),
        "eos_id": int(eos_id),
        "total_tokens": int(total_tokens),
        "tokens_per_shard": int(tokens_per_shard),
        "shards": shards_meta,
    }
    write_manifest_atomic(manifest, out_root)
    if not quiet:
        dt = max(1e-6, time.perf_counter() - t0)
        raw_total = sum(s["raw_bytes"] for s in shards_meta)
        comp_total = sum(s["compressed_bytes"] for s in shards_meta)
        bpt = comp_total / max(1, total_tokens)
        print(
            f"[pack_xz] DONE: {len(shards_meta)} shards, {total_tokens:,} tokens | "
            f"raw={raw_total/1e9:.3f} GB -> xz={comp_total/1e9:.3f} GB "
            f"({bpt:.3f} B/tok) in {dt:.2f}s | manifest={out_root / 'manifest.json'}",
            flush=True,
        )
    return manifest


# ---------------------------------------------------------------------------
# Benchmark Mode
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkResult:
    num_tokens: int
    raw_bytes: int
    zstd_bytes: Optional[int]
    zstd_bytes_per_token: Optional[float]
    xz_bytes: int
    xz_level: int
    xz_ratio: float
    xz_bytes_per_token: float
    compress_seconds: float
    decompress_seconds: float
    decompress_mb_per_s: float
    unshuffle_seconds: float
    end_to_end_decompress_mb_per_s: float
    engine: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_tokens": self.num_tokens,
            "raw_bytes": self.raw_bytes,
            "zstd_bytes": self.zstd_bytes,
            "zstd_bytes_per_token": self.zstd_bytes_per_token,
            "xz_bytes": self.xz_bytes,
            "xz_level": self.xz_level,
            "xz_ratio": self.xz_ratio,
            "xz_bytes_per_token": self.xz_bytes_per_token,
            "compress_seconds": self.compress_seconds,
            "decompress_seconds": self.decompress_seconds,
            "decompress_mb_per_s": self.decompress_mb_per_s,
            "unshuffle_seconds": self.unshuffle_seconds,
            "end_to_end_decompress_mb_per_s": self.end_to_end_decompress_mb_per_s,
            "engine": self.engine,
        }


def run_benchmark(
    tokens: np.ndarray,
    *,
    xz_level: int = DEFAULT_XZ_LEVEL,
    threads: int = 0,
    use_xz_cli: bool = True,
    zstd_level: int = 3,
) -> BenchmarkResult:
    """Benchmark raw vs plain zstd vs byte-shuffle + xz and single-core decompression speed."""
    arr = np.ascontiguousarray(tokens, dtype="<u2").reshape(-1)
    num_tokens = int(arr.size)
    raw_u8 = arr.view(np.uint8)
    raw_bytes = int(raw_u8.size)

    # Plain zstd baseline (if zstandard is available)
    zstd_bytes: Optional[int] = None
    zstd_bpt: Optional[float] = None
    try:
        import zstandard as zstd  # type: ignore

        cctx = zstd.ZstdCompressor(level=zstd_level, threads=_resolve_threads(threads))
        zstd_comp = cctx.compress(raw_u8.tobytes())
        zstd_bytes = len(zstd_comp)
        zstd_bpt = zstd_bytes / max(1, num_tokens)
    except Exception:
        pass

    # Byte-shuffle + multi-threaded xz
    t_c0 = time.perf_counter()
    shuffled = byte_shuffle_u16(arr)
    engine = "xz-cli" if (use_xz_cli and xz_cli_available()) else "python-liblzma-mt"
    xz_comp = compress_xz_bytes(shuffled, level=xz_level, threads=threads, use_xz_cli=use_xz_cli)
    compress_seconds = max(1e-9, time.perf_counter() - t_c0)

    # Single-core decompression + unshuffle benchmark
    t_d0 = time.perf_counter()
    decomp = decompress_xz_bytes(xz_comp)
    decompress_seconds = max(1e-9, time.perf_counter() - t_d0)

    t_u0 = time.perf_counter()
    restored = byte_unshuffle_u16(decomp)
    unshuffle_seconds = max(1e-9, time.perf_counter() - t_u0)

    if not np.array_equal(arr, restored):
        raise RuntimeError("benchmark round-trip verification failed: restored tokens differ!")

    xz_bytes = len(xz_comp)
    xz_ratio = raw_bytes / max(1, xz_bytes)
    xz_bpt = xz_bytes / max(1, num_tokens)
    raw_mb = raw_bytes / (1024.0 * 1024.0)
    decomp_mb_s = raw_mb / decompress_seconds
    e2e_mb_s = raw_mb / (decompress_seconds + unshuffle_seconds)

    return BenchmarkResult(
        num_tokens=num_tokens,
        raw_bytes=raw_bytes,
        zstd_bytes=zstd_bytes,
        zstd_bytes_per_token=zstd_bpt,
        xz_bytes=xz_bytes,
        xz_level=int(xz_level),
        xz_ratio=xz_ratio,
        xz_bytes_per_token=xz_bpt,
        compress_seconds=compress_seconds,
        decompress_seconds=decompress_seconds,
        decompress_mb_per_s=decomp_mb_s,
        unshuffle_seconds=unshuffle_seconds,
        end_to_end_decompress_mb_per_s=e2e_mb_s,
        engine=engine,
    )


def format_benchmark(res: BenchmarkResult) -> str:
    lines = [
        f"Benchmark ({res.num_tokens:,} uint16 tokens, engine={res.engine}):",
        f"  raw uint16 size       : {res.raw_bytes:,} B ({res.raw_bytes / (1024**2):.2f} MiB, 2.000 B/tok)",
    ]
    if res.zstd_bytes is not None and res.zstd_bytes_per_token is not None:
        z_ratio = res.raw_bytes / max(1, res.zstd_bytes)
        lines.append(
            f"  plain zstd size       : {res.zstd_bytes:,} B ({res.zstd_bytes / (1024**2):.2f} MiB, "
            f"{z_ratio:.2f}x, {res.zstd_bytes_per_token:.3f} B/tok)"
        )
    else:
        lines.append("  plain zstd size       : unavailable (install zstandard to compare)")
    lines.extend([
        f"  byte-shuffle + xz -{res.xz_level} : {res.xz_bytes:,} B ({res.xz_bytes / (1024**2):.2f} MiB, "
        f"{res.xz_ratio:.2f}x, {res.xz_bytes_per_token:.3f} B/tok)",
        f"  compress time         : {res.compress_seconds:.3f} s",
        f"  single-core xz decode : {res.decompress_mb_per_s:.1f} MiB/s ({res.decompress_seconds:.3f} s)",
        f"  decode + unshuffle    : {res.end_to_end_decompress_mb_per_s:.1f} MiB/s "
        f"(unshuffle {res.unshuffle_seconds * 1e3:.2f} ms)",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack pre-tokenized Parquet/Arrow/JSONL/uint16 streams into Byte-Shuffled .bin.xz shards"
    )
    p.add_argument(
        "-i", "--input", nargs="+", required=True,
        help="Input file(s) or directory (.parquet, .arrow, .jsonl, .bin, .u16, .npy)",
    )
    p.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output shard directory (required unless --benchmark is used without packing)",
    )
    p.add_argument("--column", type=str, default=None, help="Column name (auto: input_ids/tokens/text)")
    p.add_argument("--tokenizer", type=str, default=None, help="Tokenizer dir or tokenizer.json (for text inputs)")
    p.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE, help="Vocabulary size (<= 65536)")
    p.add_argument("--eos-id", type=int, default=DEFAULT_EOS_ID, help="Inline document-separator EOS token ID")
    p.add_argument(
        "--bos-id", type=int, default=None,
        help="Optional BOS token ID to prepend to each document (e.g. 1 for V3 parity with parquet_pack)",
    )
    p.add_argument(
        "--eos-policy", choices=["ensure", "always", "never"], default="ensure",
        help="How to append eos_id to per-document token lists (default: ensure)",
    )
    p.add_argument(
        "--tokens-per-shard", type=int, default=DEFAULT_TOKENS_PER_SHARD,
        help="Tokens per shard (default: 536870912 = 512M tokens = 1 GiB raw uint16)",
    )
    p.add_argument(
        "--xz-level", type=int, default=DEFAULT_XZ_LEVEL, choices=range(0, 10),
        help="LZMA2 compression level (recommended: 6 or 7; default: 6)",
    )
    p.add_argument("--threads", type=int, default=0, help="Compression threads (0 = all CPU cores)")
    p.add_argument(
        "--shard-workers", type=int, default=2,
        help="Concurrent shards compressed/verified in background while tokenizing ahead (default: 2)",
    )
    p.add_argument(
        "--rust-tokenizer", action="store_true",
        help="Use multithreaded lock-free Rust dataset_compiler tokenize-stream for text Parquet inputs",
    )
    p.add_argument(
        "--tokenizer-threads", type=int, default=0,
        help="Rayon threads for --rust-tokenizer (0 = all CPU cores)",
    )
    p.add_argument("--no-xz-cli", action="store_true", help="Force Python multi-threaded liblzma instead of xz CLI")
    p.add_argument("--no-verify", action="store_true", help="Skip post-write SHA-256 verification")
    p.add_argument("--max-tokens", type=int, default=None, help="Optional cap on total tokens packed")
    p.add_argument(
        "--benchmark", action="store_true",
        help="Benchmark raw, plain zstd, and byte-shuffle + xz on the first shard/sample slice",
    )
    p.add_argument(
        "--benchmark-tokens", type=int, default=None,
        help="Token count for --benchmark slice (default: min(tokens-per-shard, 16M))",
    )
    p.add_argument("--json", action="store_true", help="Emit benchmark/manifest summary as JSON")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress progress logs")
    return p


def _collect_sample_tokens(chunks: Iterator[np.ndarray], limit: int) -> np.ndarray:
    parts: list[np.ndarray] = []
    got = 0
    for c in chunks:
        if c.size == 0:
            continue
        take = min(int(c.size), limit - got)
        parts.append(np.ascontiguousarray(c[:take], dtype="<u2"))
        got += take
        if got >= limit:
            break
    if not parts:
        return np.empty(0, dtype="<u2")
    return np.concatenate(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.benchmark and not args.output:
        raise SystemExit("error: --output is required unless --benchmark is specified")

    chunks = iter_source_token_chunks(
        args.input,
        column=args.column,
        eos_id=args.eos_id,
        eos_policy=args.eos_policy,
        vocab_size=args.vocab_size,
        tokenizer_path=args.tokenizer,
        bos_id=args.bos_id,
        rust_tokenizer=args.rust_tokenizer,
        tokenizer_threads=args.tokenizer_threads,
    )

    if args.benchmark:
        bench_limit = args.benchmark_tokens or min(args.tokens_per_shard, 16 * 1024 * 1024)
        sample = _collect_sample_tokens(chunks, bench_limit)
        res = run_benchmark(
            sample,
            xz_level=args.xz_level,
            threads=args.threads,
            use_xz_cli=not args.no_xz_cli,
        )
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(format_benchmark(res))
        if not args.output:
            return 0
        # Re-open iterator if user requested both --benchmark and --output
        chunks = iter_source_token_chunks(
            args.input,
            column=args.column,
            eos_id=args.eos_id,
            eos_policy=args.eos_policy,
            vocab_size=args.vocab_size,
            tokenizer_path=args.tokenizer,
            bos_id=args.bos_id,
            rust_tokenizer=args.rust_tokenizer,
            tokenizer_threads=args.tokenizer_threads,
        )

    manifest = pack_token_stream(
        chunks,
        args.output,
        tokens_per_shard=args.tokens_per_shard,
        xz_level=args.xz_level,
        vocab_size=args.vocab_size,
        eos_id=args.eos_id,
        threads=args.threads,
        use_xz_cli=not args.no_xz_cli,
        verify=not args.no_verify,
        max_tokens=args.max_tokens,
        shard_workers=args.shard_workers,
        quiet=args.quiet or args.json,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

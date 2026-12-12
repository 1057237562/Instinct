"""Streaming ring-buffer reader for Byte-Shuffled ``uint16`` ``.bin.xz`` shards.

Works identically for:
  - Local shard directories (containing ``manifest.json`` + ``shard_XXXX.bin.xz``)
  - Remote HTTP Range servers / ``data_relay`` pull endpoints
    (``--relay-base-url`` + optional ``Authorization: Bearer <token>`` or
    preserved ``?t=<pull_token>`` query parameter)

Key properties:
  - Bounded ring buffer in ``cache_dir`` (default ``/dev/shm`` on Linux when
    writable, else temp dir) holding at most ``1 + prefetch_shards`` shards at
    any instant.
  - Background prefetch thread downloads upcoming shards (via ``aria2c -x 16
    -s 16`` when installed, or pure-Python resumable HTTP ``Range`` fallback),
    verifies ``compressed_sha256``, decompresses streaming via ``xz -d`` /
    ``lzma`` directly into an interleaved unshuffled ``uint16`` memmap while
    hashing ``raw_sha256``, verifies ``raw_sha256``, deletes the compressed
    download immediately, and deletes each consumed ``.u16`` shard immediately
    upon advancing past it.
  - Packs fixed-length training windows and reconstructs 1-based ``segment_ids``
    and cross-document next-token loss masks directly from inline ``eos_id``
    using ``np.cumsum(tokens == eos_id, axis=-1)``.
  - Exposes a deterministic, framework-agnostic 2-integer resume cursor
    ``(shard_idx, token_offset)`` compatible with both PyTorch/cuBLAS GPU and
    JAX/XLA TPU checkpoints.
"""
from __future__ import annotations

import argparse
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
import threading
import time
from typing import Any, Iterator, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np

from scripts.pack_xz_shards import (
    SHARD_FORMAT,
    byte_unshuffle_u16,
    xz_cli_available,
)


class ShardIntegrityError(ValueError):
    """Raised when a manifest or shard fails size, format, or SHA-256 checks."""


@dataclass(frozen=True)
class ShardSpec:
    index: int
    filename: str
    num_tokens: int
    raw_bytes: int
    compressed_bytes: int
    raw_sha256: str
    compressed_sha256: str


@dataclass(frozen=True)
class ShardManifest:
    format: str
    dtype: str
    endianness: str
    byte_shuffle: bool
    compression: str
    xz_level: int
    vocab_size: int
    eos_id: int
    total_tokens: int
    shards: tuple[ShardSpec, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShardManifest":
        if not isinstance(data, dict):
            raise ShardIntegrityError("manifest.json must be a JSON object")
        fmt = str(data.get("format", ""))
        if fmt != SHARD_FORMAT:
            raise ShardIntegrityError(
                f"unsupported shard manifest format {fmt!r}; expected {SHARD_FORMAT!r}"
            )
        if data.get("dtype") != "uint16":
            raise ShardIntegrityError(f"unsupported dtype {data.get('dtype')!r}; expected 'uint16'")
        if data.get("endianness") != "little":
            raise ShardIntegrityError(
                f"unsupported endianness {data.get('endianness')!r}; expected 'little'"
            )
        if data.get("byte_shuffle") is not True:
            raise ShardIntegrityError("manifest must have byte_shuffle=true")
        if data.get("compression") != "xz":
            raise ShardIntegrityError(
                f"unsupported compression {data.get('compression')!r}; expected 'xz'"
            )

        raw_shards = data.get("shards")
        if not isinstance(raw_shards, list) or len(raw_shards) == 0:
            raise ShardIntegrityError("manifest.json contains no shards")

        shards: list[ShardSpec] = []
        token_sum = 0
        for expected_idx, item in enumerate(raw_shards):
            if not isinstance(item, dict):
                raise ShardIntegrityError(f"shard entry {expected_idx} is not an object")
            idx = int(item["index"])
            if idx != expected_idx:
                raise ShardIntegrityError(
                    f"non-contiguous shard index {idx} at position {expected_idx}"
                )
            fname = str(item["filename"])
            if not fname or "/" in fname or "\\" in fname or fname in (".", ".."):
                raise ShardIntegrityError(f"unsafe shard filename {fname!r}")
            num_tokens = int(item["num_tokens"])
            raw_bytes = int(item["raw_bytes"])
            comp_bytes = int(item["compressed_bytes"])
            if num_tokens < 0 or raw_bytes != num_tokens * 2:
                raise ShardIntegrityError(
                    f"shard {fname}: raw_bytes ({raw_bytes}) != 2 * num_tokens ({num_tokens * 2})"
                )
            if comp_bytes <= 0:
                raise ShardIntegrityError(f"shard {fname}: compressed_bytes must be positive")
            raw_sha = str(item["raw_sha256"]).lower()
            comp_sha = str(item["compressed_sha256"]).lower()
            if len(raw_sha) != 64 or len(comp_sha) != 64:
                raise ShardIntegrityError(f"shard {fname}: invalid SHA-256 hex digest length")
            shards.append(
                ShardSpec(
                    index=idx,
                    filename=fname,
                    num_tokens=num_tokens,
                    raw_bytes=raw_bytes,
                    compressed_bytes=comp_bytes,
                    raw_sha256=raw_sha,
                    compressed_sha256=comp_sha,
                )
            )
            token_sum += num_tokens

        total_tokens = int(data.get("total_tokens", token_sum))
        if total_tokens != token_sum:
            raise ShardIntegrityError(
                f"manifest total_tokens ({total_tokens}) != sum of shard num_tokens ({token_sum})"
            )

        vocab_size = int(data["vocab_size"])
        eos_id = int(data["eos_id"])
        if not (1 <= vocab_size <= 65536):
            raise ShardIntegrityError(f"invalid vocab_size {vocab_size}")
        if not (0 <= eos_id < vocab_size):
            raise ShardIntegrityError(f"invalid eos_id {eos_id} for vocab_size {vocab_size}")

        return cls(
            format=fmt,
            dtype="uint16",
            endianness="little",
            byte_shuffle=True,
            compression="xz",
            xz_level=int(data.get("xz_level", 6)),
            vocab_size=vocab_size,
            eos_id=eos_id,
            total_tokens=total_tokens,
            shards=tuple(shards),
        )


# ---------------------------------------------------------------------------
# Document Isolation Helpers (Inline EOS -> segment_ids & Cross-Doc Mask)
# ---------------------------------------------------------------------------


def reconstruct_segment_ids(tokens: np.ndarray, eos_id: int) -> np.ndarray:
    """Reconstruct 1-based positive ``segment_ids`` from inline ``eos_id`` tokens.

    Document boundaries are encoded inline by appending ``eos_id`` as the final
    token of each document:
      - ``eos_id`` belongs to the document it terminates (so predicting ``eos_id``
        is a valid in-document target, and ``eos_id`` attends to its document).
      - The token immediately following ``eos_id`` begins a new segment (new
        document ID, RoPE position resets to 0, zero attention across docs, and
        the ``eos_id -> next_doc_first_token`` target is masked to ``-100``).
      - Uses 1-based positive ``int32`` IDs (``>= 1``) so it matches both
        PyTorch (``>= 0`` real / ``-1`` pad) and JAX (``> 0`` real / ``<= 0`` pad).
    """
    arr = np.asarray(tokens)
    is_eos = (arr == eos_id)
    # Exclusive cumsum of (tokens == eos_id), shifted by +1 for 1-based IDs:
    # seg[i] = 1 + count(eos in tokens[0..i-1]) = 1 + cumsum(is_eos)[i] - is_eos[i].
    cum = np.cumsum(is_eos, axis=-1, dtype=np.int32)
    return (cum - is_eos.astype(np.int32) + np.int32(1)).astype(np.int32, copy=False)


def build_training_batch(
    windows: np.ndarray,
    eos_id: int,
    *,
    shift_labels: bool = True,
    include_sequence_ids: bool = False,
) -> dict[str, np.ndarray]:
    """Convert raw token windows into causal LM tensors with document isolation.

    Args:
        windows:
            - When ``shift_labels=True`` (default, JAX/XLA & pre-shifted style):
              shape ``[B, seq_len + 1]`` (or ``[seq_len + 1]``). Produces
              ``input_ids = windows[..., :-1]``, ``labels = windows[..., 1:]``
              with cross-document targets masked to ``-100``, ``loss_mask``
              (``float32`` 1.0/0.0), and ``segment_ids`` (``int32``, 1-based).
            - When ``shift_labels=False`` (PyTorch / cuBLAS unshifted style where
              the model shifts ``logits[..., :-1, :]`` against ``labels[..., 1:]``):
              shape ``[B, seq_len]`` (or ``[seq_len]``). Produces ``input_ids``,
              unshifted ``labels`` with every new-document first token masked to
              ``-100``, ``loss_mask``, and ``segment_ids``.
        eos_id: Document-terminating EOS token ID.
        shift_labels: Whether to pre-shift labels by 1 token.
        include_sequence_ids: Also expose ``"sequence_ids"`` pointing to the
            same array as ``"segment_ids"`` for callers expecting that key.
    """
    arr = np.asarray(windows)
    if shift_labels:
        if arr.shape[-1] < 2:
            raise ValueError(f"shifted window must have length >= 2, got {arr.shape}")
        seg_all = reconstruct_segment_ids(arr, eos_id)
        input_ids = arr[..., :-1].astype(np.int32, copy=False)
        targets = arr[..., 1:].astype(np.int32, copy=False)
        segment_ids = seg_all[..., :-1]
        next_segment_ids = seg_all[..., 1:]
        same_doc = segment_ids == next_segment_ids
        labels = np.where(same_doc, targets, np.int32(-100)).astype(np.int32, copy=False)
        loss_mask = same_doc.astype(np.float32)
    else:
        if arr.shape[-1] < 1:
            raise ValueError(f"window must be non-empty, got {arr.shape}")
        input_ids = arr.astype(np.int32, copy=False)
        segment_ids = reconstruct_segment_ids(arr, eos_id)
        boundaries = np.zeros_like(segment_ids, dtype=bool)
        boundaries[..., 0] = True
        if arr.shape[-1] > 1:
            boundaries[..., 1:] = segment_ids[..., 1:] != segment_ids[..., :-1]
        labels = np.where(boundaries, np.int32(-100), input_ids).astype(np.int32, copy=False)
        loss_mask = (~boundaries).astype(np.float32)

    batch: dict[str, np.ndarray] = {
        "input_ids": input_ids,
        "labels": labels,
        "loss_mask": loss_mask,
        "segment_ids": segment_ids,
    }
    if include_sequence_ids:
        batch["sequence_ids"] = segment_ids
    return batch


# ---------------------------------------------------------------------------
# URL, Download (aria2c + Resumable HTTP Range), & Streaming Decompress
# ---------------------------------------------------------------------------


def is_http_url(value: str | Path | None) -> bool:
    if value is None:
        return False
    s = str(value).strip().lower()
    return s.startswith("http://") or s.startswith("https://")


def is_sharded_xz_source(source: str | Path | None) -> bool:
    """Detect whether ``source`` is an ``instinct-u16-bshuf-xz-v1`` manifest/dir or HTTP URL."""
    if source is None:
        return False
    if is_http_url(source):
        return True
    p = Path(source)
    manifest_path = p if p.is_file() and p.name == "manifest.json" else (p / "manifest.json" if p.is_dir() else None)
    if manifest_path is None or not manifest_path.is_file():
        return False
    try:
        header = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(header, dict) and header.get("format") == SHARD_FORMAT
    except Exception:
        return False


def _join_relay_url(base_url: str, filename: str) -> str:
    """Join ``filename`` onto ``base_url`` while preserving any ``?t=...`` query string."""
    parts = urlsplit(base_url.strip())
    base_path = parts.path.rstrip("/")
    if base_path.endswith("/manifest.json"):
        base_path = base_path[: -len("/manifest.json")]
    new_path = f"{base_path}/{quote(filename)}"
    return urlunsplit((parts.scheme, parts.netloc, new_path, parts.query, parts.fragment))


def _auth_headers(bearer_token: Optional[str]) -> dict[str, str]:
    headers = {"User-Agent": "Instinct-ShardedXZReader/1.0"}
    if bearer_token:
        tok = bearer_token.strip()
        headers["Authorization"] = tok if tok.lower().startswith("bearer ") else f"Bearer {tok}"
    return headers


def _fetch_bytes_http(
    url: str,
    *,
    bearer_token: Optional[str] = None,
    timeout: float = 60.0,
) -> bytes:
    req = Request(url, headers=_auth_headers(bearer_token), method="GET")
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_with_aria2c(
    url: str,
    dst_path: Path,
    *,
    bearer_token: Optional[str] = None,
    connections: int = 16,
) -> bool:
    exe = shutil.which("aria2c")
    if not exe:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        "-x", str(connections),
        "-s", str(connections),
        "--min-split-size=1M",
        "--continue=true",
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        "--file-allocation=none",
        "--console-log-level=warn",
        "--summary-interval=0",
        "--dir", str(dst_path.parent),
        "--out", dst_path.name,
    ]
    if bearer_token:
        hdr = _auth_headers(bearer_token)["Authorization"]
        cmd.extend(["--header", f"Authorization: {hdr}"])
    cmd.append(url)
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return res.returncode == 0 and dst_path.is_file()
    except OSError:
        return False


def download_http_range(
    url: str,
    dst_path: Path,
    *,
    expected_bytes: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    bearer_token: Optional[str] = None,
    use_aria2c: bool = True,
    timeout: float = 60.0,
    max_retries: int = 3,
    read_chunk_bytes: int = 1024 * 1024,
) -> Path:
    """Download ``url`` to ``dst_path`` via ``aria2c -x 16 -s 16`` or resumable HTTP Range."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst_path.with_name(dst_path.name + ".part")

    # Fast path: aria2c multi-connection download
    if use_aria2c and _download_with_aria2c(url, part_path, bearer_token=bearer_token):
        if _verify_file_digest(part_path, expected_bytes=expected_bytes, expected_sha256=expected_sha256):
            os.replace(part_path, dst_path)
            return dst_path
        # Corrupted or mismatched download from aria2c -> remove & fall through/fail
        part_path.unlink(missing_ok=True)

    last_err: Optional[BaseException] = None
    for attempt in range(max(1, int(max_retries))):
        existing = part_path.stat().st_size if part_path.is_file() else 0
        if expected_bytes is not None and existing > expected_bytes:
            part_path.unlink(missing_ok=True)
            existing = 0

        if expected_bytes is not None and existing == expected_bytes:
            break

        headers = _auth_headers(bearer_token)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = Request(url, headers=headers, method="GET")
        try:
            with urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if existing > 0 and status == 206:
                    content_range = resp.headers.get("Content-Range", "")
                    # Validate server honored our exact byte offset
                    if content_range and not content_range.startswith(f"bytes {existing}-"):
                        mode = "wb"
                        existing = 0
                    else:
                        mode = "ab"
                else:
                    mode = "wb"
                    existing = 0

                with part_path.open(mode) as out_f:
                    while True:
                        buf = resp.read(read_chunk_bytes)
                        if not buf:
                            break
                        out_f.write(buf)
                    out_f.flush()
                    os.fsync(out_f.fileno())
            # Check if we received the complete byte length; if truncated, retry with Range resume.
            got_size = part_path.stat().st_size if part_path.is_file() else 0
            if expected_bytes is None or got_size == expected_bytes:
                break
            last_err = IOError(
                f"incomplete download for {url}: got {got_size} of {expected_bytes} bytes"
            )
        except HTTPError as exc:
            if exc.code == 416 and expected_bytes is not None and existing == expected_bytes:
                break
            if exc.code in (401, 403, 404):
                part_path.unlink(missing_ok=True)
                raise
            last_err = exc
        except (URLError, OSError, TimeoutError) as exc:
            last_err = exc

        if attempt + 1 < max_retries:
            time.sleep(min(2.0, 0.2 * (2 ** attempt)))

    if not part_path.is_file():
        raise IOError(f"failed to download {url}: {last_err}") from last_err

    # Strict size & SHA-256 verification before promoting .part -> dst_path
    try:
        _assert_file_integrity(
            part_path,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            label=url,
        )
    except ShardIntegrityError:
        part_path.unlink(missing_ok=True)
        raise

    os.replace(part_path, dst_path)
    return dst_path


def _file_sha256_and_size(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
    return total, h.hexdigest()


def _verify_file_digest(
    path: Path,
    *,
    expected_bytes: Optional[int],
    expected_sha256: Optional[str],
) -> bool:
    if not path.is_file():
        return False
    size, digest = _file_sha256_and_size(path)
    if expected_bytes is not None and size != expected_bytes:
        return False
    if expected_sha256 is not None and digest != expected_sha256.lower():
        return False
    return True


def _assert_file_integrity(
    path: Path,
    *,
    expected_bytes: Optional[int],
    expected_sha256: Optional[str],
    label: str,
) -> None:
    if not path.is_file():
        raise ShardIntegrityError(f"missing shard file: {label}")
    size, digest = _file_sha256_and_size(path)
    if expected_bytes is not None and size != expected_bytes:
        raise ShardIntegrityError(
            f"compressed size mismatch for {label}: expected {expected_bytes} B, got {size} B"
        )
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ShardIntegrityError(
            f"compressed_sha256 mismatch for {label}: expected {expected_sha256}, got {digest}"
        )


def _close_memmap(arr: Optional[np.ndarray]) -> None:
    """Explicitly close a ``np.memmap`` handle (required before rename/unlink on Windows)."""
    if arr is None:
        return
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _iter_xz_decompressed_chunks(
    xz_path: Path,
    *,
    use_xz_cli: bool = True,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> Iterator[bytes]:
    """Stream decompressed bytes from ``xz_path`` via ``xz -d -c`` or Python ``lzma``."""
    if use_xz_cli and xz_cli_available():
        exe = shutil.which("xz") or "xz"
        proc = subprocess.Popen(
            [exe, "-d", "-c", str(xz_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(chunk_bytes)
                if not buf:
                    break
                yield buf
            rc = proc.wait()
            if rc != 0:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise ShardIntegrityError(f"xz -d failed for {xz_path} (rc={rc}): {err.strip()}")
            return
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    try:
        with lzma.open(xz_path, mode="rb") as xf:
            while True:
                buf = xf.read(chunk_bytes)
                if not buf:
                    break
                yield buf
    except (lzma.LZMAError, EOFError, OSError) as exc:
        raise ShardIntegrityError(f"lzma decompression failed for {xz_path}: {exc}") from exc


def decompress_verify_and_unshuffle_shard(
    xz_path: Path,
    dst_u16_path: Path,
    spec: ShardSpec,
    *,
    use_xz_cli: bool = True,
    verify_compressed: bool = True,
) -> Path:
    """Verify ``compressed_sha256``, stream-decompress, verify ``raw_sha256``, and unshuffle to ``.u16``.

    Streaming scatter writes low bytes directly to ``out_u8[0::2]`` and high
    bytes directly to ``out_u8[1::2]`` inside a single memory-mapped file so
    peak extra RAM is only a single 4 MiB streaming chunk buffer.
    """
    if verify_compressed:
        _assert_file_integrity(
            xz_path,
            expected_bytes=spec.compressed_bytes,
            expected_sha256=spec.compressed_sha256,
            label=spec.filename,
        )

    dst_u16_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dst_u16_path.parent,
        prefix=f".{dst_u16_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    n = spec.num_tokens
    raw_bytes = spec.raw_bytes
    raw_hasher = hashlib.sha256()
    mm_u8: Optional[np.memmap] = None

    try:
        if raw_bytes > 0:
            mm_u8 = np.memmap(tmp_path, dtype=np.uint8, mode="w+", shape=(raw_bytes,))
        pos = 0
        for chunk in _iter_xz_decompressed_chunks(xz_path, use_xz_cli=use_xz_cli):
            clen = len(chunk)
            if clen == 0:
                continue
            if pos + clen > raw_bytes:
                raise ShardIntegrityError(
                    f"decompressed size exceeds raw_bytes ({raw_bytes}) for {spec.filename}"
                )
            raw_hasher.update(chunk)
            if mm_u8 is not None:
                c_u8 = np.frombuffer(chunk, dtype=np.uint8)
                end = pos + clen
                # Overlap with low-byte half [0, n) -> even indices 2*i
                if pos < n:
                    lo_a = pos
                    lo_b = min(end, n)
                    mm_u8[2 * lo_a : 2 * lo_b : 2] = c_u8[0 : lo_b - lo_a]
                # Overlap with high-byte half [n, 2*n) -> odd indices 2*i + 1
                if end > n:
                    hi_a = max(pos, n)
                    hi_b = end
                    src_off = hi_a - pos
                    mm_u8[2 * (hi_a - n) + 1 : 2 * (hi_b - n) + 1 : 2] = c_u8[
                        src_off : src_off + (hi_b - hi_a)
                    ]
            pos += clen

        if pos != raw_bytes:
            raise ShardIntegrityError(
                f"raw_bytes mismatch for {spec.filename}: expected {raw_bytes} B, got {pos} B"
            )
        actual_raw_sha = raw_hasher.hexdigest()
        if actual_raw_sha != spec.raw_sha256:
            raise ShardIntegrityError(
                f"raw_sha256 mismatch for {spec.filename}: expected {spec.raw_sha256}, got {actual_raw_sha}"
            )
        if mm_u8 is not None:
            mm_u8.flush()
            _close_memmap(mm_u8)
            mm_u8 = None
        os.replace(tmp_path, dst_u16_path)
    except BaseException:
        if mm_u8 is not None:
            _close_memmap(mm_u8)
            mm_u8 = None
        tmp_path.unlink(missing_ok=True)
        raise

    return dst_u16_path


# ---------------------------------------------------------------------------
# Streaming Ring-Buffer Reader
# ---------------------------------------------------------------------------


def default_cache_dir() -> Path:
    """Prefer ``/dev/shm`` on Linux if writable, otherwise a temp directory."""
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        return shm / f"instinct_xz_cache_{os.getpid()}"
    return Path(tempfile.gettempdir()) / f"instinct_xz_cache_{os.getpid()}"


class _ReadyShard:
    """One verified, unshuffled ``uint16`` shard residing in the ring buffer."""

    __slots__ = ("spec", "u16_path", "_mm", "_lock")

    def __init__(self, spec: ShardSpec, u16_path: Path) -> None:
        self.spec = spec
        self.u16_path = u16_path
        self._mm: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def array(self) -> np.ndarray:
        with self._lock:
            if self._mm is None:
                if self.spec.num_tokens == 0:
                    self._mm = np.empty(0, dtype="<u2")
                else:
                    self._mm = np.memmap(
                        self.u16_path, dtype="<u2", mode="r", shape=(self.spec.num_tokens,)
                    )
            return self._mm

    def cleanup(self) -> None:
        with self._lock:
            mm = self._mm
            self._mm = None
        _close_memmap(mm)
        try:
            self.u16_path.unlink(missing_ok=True)
        except OSError:
            pass


class ShardedXZReader:
    """Bounded ring-buffer streaming reader for ``instinct-u16-bshuf-xz-v1`` shards.

    Maintains at most ``1 + prefetch_shards`` shards in ``cache_dir`` at any
    time, prefetches upcoming shards on a background daemon thread, verifies
    ``compressed_sha256`` and ``raw_sha256``, deletes consumed shards
    immediately, and exposes an exact 2-integer resume cursor
    ``(shard_idx, token_offset)``.
    """

    def __init__(
        self,
        source: Optional[str | Path] = None,
        *,
        relay_base_url: Optional[str] = None,
        bearer_token: Optional[str] = None,
        seq_len: int = 4096,
        batch_size: int = 1,
        prefetch_shards: int = 2,
        cache_dir: Optional[str | Path] = None,
        start_cursor: tuple[int, int] = (0, 0),
        shift_labels: bool = True,
        stride: Optional[int] = None,
        drop_last: bool = True,
        include_sequence_ids: bool = False,
        use_aria2c: bool = True,
        use_xz_cli: bool = True,
        timeout: float = 60.0,
        max_retries: int = 3,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if prefetch_shards < 0:
            raise ValueError(f"prefetch_shards must be >= 0, got {prefetch_shards}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"invalid rank={rank} for world_size={world_size}")

        # Resolve local directory vs remote HTTP relay base URL
        if relay_base_url is None and is_http_url(source):
            relay_base_url = str(source)
            source = None
        if relay_base_url is None and source is None:
            raise ValueError("either source (local shard dir/manifest) or relay_base_url is required")

        self.relay_base_url: Optional[str] = relay_base_url.strip() if relay_base_url else None
        self.bearer_token: Optional[str] = bearer_token
        self.local_dir: Optional[Path] = None
        if self.relay_base_url is None:
            p = Path(source)  # type: ignore[arg-type]
            self.local_dir = p.parent if p.is_file() else p

        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.prefetch_shards = int(prefetch_shards)
        self.max_resident_shards = 1 + self.prefetch_shards
        self.shift_labels = bool(shift_labels)
        self.window_len = self.seq_len + 1 if self.shift_labels else self.seq_len
        if stride is None:
            self.stride = self.seq_len if self.shift_labels else max(1, self.seq_len - 1)
        else:
            self.stride = int(stride)
            if self.stride < 1:
                raise ValueError(f"stride must be >= 1, got {self.stride}")
        self.drop_last = bool(drop_last)
        self.include_sequence_ids = bool(include_sequence_ids)
        self.use_aria2c = bool(use_aria2c)
        self.use_xz_cli = bool(use_xz_cli)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.rank = int(rank)
        self.world_size = int(world_size)

        self._owns_cache_dir = cache_dir is None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load & validate manifest.json
        self.manifest = self._load_manifest()
        self.eos_id = self.manifest.eos_id
        self.vocab_size = self.manifest.vocab_size

        # Determine shards owned by this rank
        if self.world_size == 1:
            self._rank_shards: list[int] = [s.index for s in self.manifest.shards]
        else:
            self._rank_shards = [
                s.index for s in self.manifest.shards if (s.index % self.world_size) == self.rank
            ]

        # Validate & normalize initial 2-integer cursor (shard_idx, token_offset)
        self._cursor: tuple[int, int] = self._validate_cursor(start_cursor)

        # Ring-buffer state
        self._cond = threading.Condition()
        self._ready: dict[int, _ReadyShard] = {}
        self._in_flight: set[int] = set()
        self._error: Optional[BaseException] = None
        self._closed = False
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_started = False

        # Observability counters (useful for logs & unit tests)
        self._peak_resident_shards = 0
        self._deleted_shards: list[int] = []
        self._prepared_shards: list[int] = []

    def _load_manifest(self) -> ShardManifest:
        if self.relay_base_url is not None:
            url = _join_relay_url(self.relay_base_url, "manifest.json")
            raw = _fetch_bytes_http(url, bearer_token=self.bearer_token, timeout=self.timeout)
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ShardIntegrityError(f"invalid JSON in remote manifest {url}: {exc}") from exc
            return ShardManifest.from_dict(data)
        assert self.local_dir is not None
        manifest_path = self.local_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found in {self.local_dir}")
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ShardIntegrityError(f"invalid JSON in {manifest_path}: {exc}") from exc
        return ShardManifest.from_dict(data)

    def _validate_cursor(self, cursor: tuple[int, int]) -> tuple[int, int]:
        s_idx, tok_off = int(cursor[0]), int(cursor[1])
        n_shards = len(self.manifest.shards)
        if s_idx < 0 or s_idx > n_shards:
            raise ValueError(f"cursor shard_idx {s_idx} out of range [0, {n_shards}]")
        if s_idx == n_shards:
            if tok_off != 0:
                raise ValueError(f"end-of-stream cursor must have token_offset=0, got {tok_off}")
            return (n_shards, 0)
        if tok_off < 0:
            raise ValueError(f"cursor token_offset must be >= 0, got {tok_off}")
        # Normalize if token_offset crosses into later shard(s)
        return self._advance_cursor_from(s_idx, tok_off, 0)

    def _next_rank_shard(self, shard_idx: int) -> Optional[int]:
        for s in self._rank_shards:
            if s > shard_idx:
                return s
        return None

    def _first_rank_shard_at_or_after(self, shard_idx: int) -> Optional[int]:
        for s in self._rank_shards:
            if s >= shard_idx:
                return s
        return None

    def _advance_cursor_from(self, shard_idx: int, token_offset: int, delta: int) -> tuple[int, int]:
        """Advance ``(shard_idx, token_offset)`` by ``delta`` tokens across owned shards."""
        rem = int(token_offset) + int(delta)
        cur = self._first_rank_shard_at_or_after(shard_idx)
        while cur is not None:
            n_tok = self.manifest.shards[cur].num_tokens
            if rem < n_tok:
                return (cur, rem)
            rem -= n_tok
            cur = self._next_rank_shard(cur)
        return (len(self.manifest.shards), 0)

    @property
    def cursor(self) -> tuple[int, int]:
        """Exact 2-integer resume cursor ``(shard_idx, token_offset)``."""
        return self._cursor

    @property
    def peak_resident_shards(self) -> int:
        return self._peak_resident_shards

    @property
    def deleted_shards(self) -> list[int]:
        return list(self._deleted_shards)

    @property
    def prepared_shards(self) -> list[int]:
        return list(self._prepared_shards)

    def cached_shard_files(self) -> list[Path]:
        """Return currently materialized shard files inside ``cache_dir``."""
        if not self.cache_dir.is_dir():
            return []
        return sorted(
            p for p in self.cache_dir.iterdir()
            if p.is_file() and (p.name.endswith(".u16") or p.name.endswith(".bin.xz"))
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": self.manifest.format,
            "shard_idx": self._cursor[0],
            "token_offset": self._cursor[1],
            "total_tokens": self.manifest.total_tokens,
            "eos_id": self.eos_id,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    # --- Prefetch Engine ---------------------------------------------------

    def _prepare_shard(self, shard_idx: int) -> _ReadyShard:
        spec = self.manifest.shards[shard_idx]
        u16_path = self.cache_dir / f"shard_{shard_idx:04d}.u16"
        downloaded_xz: Optional[Path] = None

        if self.relay_base_url is not None:
            url = _join_relay_url(self.relay_base_url, spec.filename)
            downloaded_xz = self.cache_dir / spec.filename
            download_http_range(
                url,
                downloaded_xz,
                expected_bytes=spec.compressed_bytes,
                expected_sha256=spec.compressed_sha256,
                bearer_token=self.bearer_token,
                use_aria2c=self.use_aria2c,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
            xz_path = downloaded_xz
            verify_comp = False  # Already verified by download_http_range
        else:
            assert self.local_dir is not None
            xz_path = self.local_dir / spec.filename
            verify_comp = True

        try:
            decompress_verify_and_unshuffle_shard(
                xz_path,
                u16_path,
                spec,
                use_xz_cli=self.use_xz_cli,
                verify_compressed=verify_comp,
            )
        finally:
            if downloaded_xz is not None:
                downloaded_xz.unlink(missing_ok=True)

        return _ReadyShard(spec, u16_path)

    def _start_prefetch(self, start_shard_idx: int) -> None:
        if self._prefetch_started:
            return
        self._prefetch_started = True
        queue_order = [s for s in self._rank_shards if s >= start_shard_idx]

        def _worker() -> None:
            for target in queue_order:
                with self._cond:
                    while (
                        not self._closed
                        and (len(self._ready) + len(self._in_flight)) >= self.max_resident_shards
                    ):
                        self._cond.wait(timeout=0.5)
                    if self._closed:
                        return
                    self._in_flight.add(target)
                    resident = len(self._ready) + len(self._in_flight)
                    if resident > self._peak_resident_shards:
                        self._peak_resident_shards = resident
                try:
                    ready = self._prepare_shard(target)
                except BaseException as exc:
                    with self._cond:
                        self._in_flight.discard(target)
                        self._error = exc
                        self._cond.notify_all()
                    return
                with self._cond:
                    self._in_flight.discard(target)
                    if self._closed:
                        ready.cleanup()
                        self._cond.notify_all()
                        return
                    self._ready[target] = ready
                    self._prepared_shards.append(target)
                    resident = len(self._ready) + len(self._in_flight)
                    if resident > self._peak_resident_shards:
                        self._peak_resident_shards = resident
                    self._cond.notify_all()

        self._prefetch_thread = threading.Thread(
            target=_worker,
            name="instinct-xz-prefetch",
            daemon=True,
        )
        self._prefetch_thread.start()

    def _acquire_shard(self, shard_idx: int) -> _ReadyShard:
        with self._cond:
            while True:
                if shard_idx in self._ready:
                    return self._ready[shard_idx]
                if self._error is not None:
                    raise self._error
                if self._closed:
                    raise RuntimeError("ShardedXZReader has been closed")
                self._cond.wait(timeout=0.5)

    def _release_shards_before(self, min_keep_shard_idx: int) -> None:
        """Immediately close and delete every cached shard with index < ``min_keep_shard_idx``."""
        with self._cond:
            to_drop = sorted(idx for idx in self._ready if idx < min_keep_shard_idx)
        for idx in to_drop:
            with self._cond:
                entry = self._ready.get(idx)
            # Close memmap and delete file BEFORE freeing the ring slot so disk
            # occupancy never transiently exceeds (1 + prefetch_shards).
            if entry is not None:
                entry.cleanup()
            with self._cond:
                if self._ready.pop(idx, None) is not None:
                    self._deleted_shards.append(idx)
                self._cond.notify_all()

    # --- Window Extraction & Iteration ------------------------------------

    def _read_window(self, shard_idx: int, token_offset: int) -> Optional[tuple[np.ndarray, tuple[int, int]]]:
        """Read one window of ``window_len`` tokens starting at ``(shard_idx, token_offset)``.

        Returns ``(window_u16, next_cursor)`` or ``None`` if fewer than
        ``window_len`` tokens remain before end-of-epoch.
        """
        cur_shard = self._first_rank_shard_at_or_after(shard_idx)
        if cur_shard is None:
            return None
        cur_off = token_offset if cur_shard == shard_idx else 0

        # Check remaining tokens from manifest metadata without blocking on extra shards.
        rem_needed = self.window_len
        probe_s: Optional[int] = cur_shard
        probe_off = cur_off
        while probe_s is not None and rem_needed > 0:
            avail = self.manifest.shards[probe_s].num_tokens - probe_off
            rem_needed -= min(avail, rem_needed)
            probe_s = self._next_rank_shard(probe_s)
            probe_off = 0
        if rem_needed > 0:
            return None

        next_cursor = self._advance_cursor_from(cur_shard, cur_off, self.stride)

        # Fast path: entire window sits inside the current shard
        spec = self.manifest.shards[cur_shard]
        if cur_off + self.window_len <= spec.num_tokens:
            entry = self._acquire_shard(cur_shard)
            win = np.array(entry.array()[cur_off : cur_off + self.window_len], dtype="<u2", copy=True)
            if next_cursor[0] > cur_shard:
                self._release_shards_before(next_cursor[0])
            return win, next_cursor

        # Straddling window across 2 (or more) shards
        win = np.empty(self.window_len, dtype="<u2")
        filled = 0
        s: Optional[int] = cur_shard
        off = cur_off
        while filled < self.window_len and s is not None:
            entry = self._acquire_shard(s)
            arr = entry.array()
            take = min(self.window_len - filled, int(arr.size) - off)
            win[filled : filled + take] = arr[off : off + take]
            filled += take
            prev_s = s
            s = self._next_rank_shard(s)
            off = 0
            # Release completed shard immediately before acquiring the next shard
            # (essential when prefetch_shards == 0 so max_resident stays 1).
            if filled < self.window_len and next_cursor[0] > prev_s:
                self._release_shards_before(prev_s + 1)

        if next_cursor[0] > cur_shard:
            self._release_shards_before(next_cursor[0])
        return win, next_cursor

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        if self._closed:
            raise RuntimeError("cannot iterate over a closed ShardedXZReader")
        cur_shard, cur_off = self._cursor
        if cur_shard >= len(self.manifest.shards):
            return

        self._start_prefetch(cur_shard)
        windows: list[np.ndarray] = []

        while True:
            res = self._read_window(cur_shard, cur_off)
            if res is None:
                # Release any remaining active shard at end-of-epoch
                self._release_shards_before(len(self.manifest.shards))
                break
            win, next_cursor = res
            windows.append(win)
            cur_shard, cur_off = next_cursor

            if len(windows) == self.batch_size:
                stacked = np.stack(windows, axis=0)
                windows.clear()
                self._cursor = (cur_shard, cur_off)
                yield build_training_batch(
                    stacked,
                    self.eos_id,
                    shift_labels=self.shift_labels,
                    include_sequence_ids=self.include_sequence_ids,
                )

        if windows and not self.drop_last:
            stacked = np.stack(windows, axis=0)
            windows.clear()
            self._cursor = (cur_shard, cur_off)
            yield build_training_batch(
                stacked,
                self.eos_id,
                shift_labels=self.shift_labels,
                include_sequence_ids=self.include_sequence_ids,
            )

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=5.0)
        with self._cond:
            entries = list(self._ready.items())
            self._ready.clear()
        for idx, entry in entries:
            entry.cleanup()
            self._deleted_shards.append(idx)
        # Clean up any leftover .part/.tmp/.bin.xz files we created in cache_dir
        if self.cache_dir.is_dir():
            for p in list(self.cache_dir.iterdir()):
                if p.is_file() and (
                    p.name.endswith(".u16")
                    or p.name.endswith(".part")
                    or p.name.endswith(".tmp")
                    or (self.relay_base_url is not None and p.name.endswith(".bin.xz"))
                ):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            if self._owns_cache_dir:
                try:
                    self.cache_dir.rmdir()
                except OSError:
                    pass

    def __enter__(self) -> "ShardedXZReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def prune_consumed_xz_shards(
    source_dir: Optional[str | Path],
    manifest: ShardManifest,
    persisted_shard_idx: int,
    *,
    step: Optional[int] = None,
    quiet: bool = False,
) -> tuple[list[str], int]:
    """Delete local source ``.bin.xz`` shards strictly below ``persisted_shard_idx``.

    Call ONLY after a resume checkpoint storing ``persisted_shard_idx`` has been
    atomically persisted (``os.replace`` completed) for a single-epoch,
    single-rank run. ``manifest.json`` is never touched so ``xz_fingerprint``
    remains valid for resume. Per-file ``OSError`` failures are logged and
    skipped so cleanup never masks a completed checkpoint write.
    """
    if source_dir is None:
        return [], 0
    cutoff = int(persisted_shard_idx)
    if cutoff <= 0:
        return [], 0
    raw_path = Path(source_dir)
    root = (raw_path.parent if raw_path.is_file() else raw_path).resolve()
    if not root.is_dir():
        return [], 0

    deleted: list[str] = []
    freed_bytes = 0
    for spec in manifest.shards:
        if spec.index >= cutoff:
            continue
        if spec.filename == "manifest.json":
            continue
        candidate = root / spec.filename
        try:
            if candidate.parent.resolve() != root or candidate.is_symlink() or not candidate.is_file():
                continue
            size = candidate.stat().st_size
            candidate.unlink(missing_ok=True)
            deleted.append(spec.filename)
            freed_bytes += size
        except OSError as exc:
            if not quiet:
                print(f"[XZ Prune] warning: failed to remove {candidate}: {exc}", flush=True)

    if deleted and not quiet:
        step_prefix = f"step={step} " if step is not None else ""
        print(
            f"[XZ Prune] {step_prefix}deleted {len(deleted)} consumed shard(s) "
            f"(< shard {cutoff}), freed {freed_bytes / (1024 ** 2):.1f} MiB",
            flush=True,
        )
    return deleted, freed_bytes


# ---------------------------------------------------------------------------
# PyTorch IterableDataset Adapter (lazy torch import)
# ---------------------------------------------------------------------------


def make_pytorch_iterable_dataset(
    source: Optional[str | Path] = None,
    *,
    relay_base_url: Optional[str] = None,
    bearer_token: Optional[str] = None,
    seq_len: int = 4096,
    batch_size: int = 1,
    prefetch_shards: int = 2,
    cache_dir: Optional[str | Path] = None,
    start_cursor: tuple[int, int] = (0, 0),
    shift_labels: bool = False,
    rank: int = 0,
    world_size: int = 1,
):
    """Return a PyTorch ``IterableDataset`` yielding ``(input_ids, labels, segment_ids)``."""
    import torch
    from torch.utils.data import IterableDataset

    class _ShardedXZTorchDataset(IterableDataset):
        def __init__(self) -> None:
            super().__init__()
            self.reader: Optional[ShardedXZReader] = None
            self.last_cursor: tuple[int, int] = start_cursor

        def __iter__(self):
            reader = ShardedXZReader(
                source,
                relay_base_url=relay_base_url,
                bearer_token=bearer_token,
                seq_len=seq_len,
                batch_size=batch_size,
                prefetch_shards=prefetch_shards,
                cache_dir=cache_dir,
                start_cursor=self.last_cursor,
                shift_labels=shift_labels,
                rank=rank,
                world_size=world_size,
            )
            self.reader = reader
            with reader:
                for batch in reader:
                    self.last_cursor = reader.cursor
                    yield (
                        torch.from_numpy(batch["input_ids"].astype(np.int64)),
                        torch.from_numpy(batch["labels"].astype(np.int64)),
                        torch.from_numpy(batch["segment_ids"].astype(np.int64)),
                    )

    return _ShardedXZTorchDataset()


# ---------------------------------------------------------------------------
# Smoke-Test / Verification CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inspect, verify, or stream Byte-Shuffled .bin.xz shards"
    )
    p.add_argument("--source", type=str, default=None, help="Local shard directory or manifest.json")
    p.add_argument("--relay-base-url", type=str, default=None, help="Remote HTTP Range / data_relay base URL")
    p.add_argument("--bearer-token", type=str, default=None, help="Optional Authorization Bearer token")
    p.add_argument("--cache-dir", type=str, default=None, help="Ring-buffer cache dir (default: /dev/shm on Linux)")
    p.add_argument("--prefetch-shards", type=int, default=2, help="Upcoming shards to prefetch (default: 2)")
    p.add_argument("--seq-len", type=int, default=4096, help="Sequence window length")
    p.add_argument("--batch-size", type=int, default=4, help="Batch size")
    p.add_argument("--start-shard", type=int, default=0, help="Resume cursor shard_idx")
    p.add_argument("--start-offset", type=int, default=0, help="Resume cursor token_offset")
    p.add_argument("--max-batches", type=int, default=0, help="Stop after N batches (0 = full stream)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    batches = 0
    tokens = 0
    with ShardedXZReader(
        args.source,
        relay_base_url=args.relay_base_url,
        bearer_token=args.bearer_token,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        prefetch_shards=args.prefetch_shards,
        cache_dir=args.cache_dir,
        start_cursor=(args.start_shard, args.start_offset),
    ) as reader:
        for batch in reader:
            batches += 1
            tokens += int(batch["input_ids"].size)
            if args.max_batches > 0 and batches >= args.max_batches:
                break
        final_cursor = reader.cursor
        peak = reader.peak_resident_shards
    dt = max(1e-6, time.perf_counter() - t0)
    print(
        f"[sharded_xz_reader] batches={batches} tokens={tokens:,} "
        f"throughput={tokens / dt:,.0f} tok/s peak_ring_shards={peak} cursor={final_cursor}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

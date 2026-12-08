"""Torch-free streaming ``instinct-u16-bshuf-xz-v1`` loader for ``trainer/train_cublas.py``.

Implements the same duck-typed ``streaming`` contract as
``model/dense_cublas/parquet_data.py::ParquetPretrain`` so ``train_cublas.py``
can selectively consume local or remote HTTP Range ``.bin.xz`` shards without
runtime tokenization, ``dataset_compiler``, or PyTorch imports, while persisting
an exact 2-integer ``[shard_idx, token_offset]`` resume cursor compatible with
``trainer/train_jax.py``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from trainer.sharded_xz_reader import (
    ShardedXZReader,
    is_http_url,
    prune_consumed_xz_shards,
)


def _normalize_xz_cursor(cursor: Any) -> tuple[int, int]:
    if cursor is None:
        return (0, 0)
    if isinstance(cursor, dict):
        if "shard_idx" in cursor and "token_offset" in cursor:
            return (int(cursor["shard_idx"]), int(cursor["token_offset"]))
        if "group" in cursor and "batch" in cursor:
            return (int(cursor["group"]), int(cursor["batch"]))
        raise ValueError(f"unrecognized xz cursor dict: {cursor!r}")
    if isinstance(cursor, (list, tuple)) and len(cursor) == 2:
        return (int(cursor[0]), int(cursor[1]))
    raise ValueError(f"expected 2-integer [shard_idx, token_offset] cursor, got {cursor!r}")


class ShardedXZPretrain:
    """Bounded ring-buffer ``.bin.xz`` pretrain loader matching ``ParquetPretrain``'s interface."""

    streaming = True
    is_xz_shards = True

    def __init__(
        self,
        source: Optional[str | Path] = None,
        *,
        relay_base_url: Optional[str] = None,
        bearer_token: Optional[str] = None,
        seq_len: int = 4096,
        batch_size: int = 1,
        cache_dir: Optional[str | Path] = None,
        prefetch_shards: int = 2,
        packed_attention: bool = True,
        rank: int = 0,
        world_size: int = 1,
        use_aria2c: bool = True,
        use_xz_cli: bool = True,
        timeout: float = 60.0,
        max_retries: int = 3,
        expected_vocab_size: Optional[int] = None,
    ) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2 for native causal LM pretraining, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        if relay_base_url is None and is_http_url(source):
            relay_base_url = str(source)
            source = None
        if relay_base_url is None and source is None:
            raise ValueError("either source or relay_base_url is required")

        self.source = None if source is None else Path(source).resolve()
        self.relay_base_url = relay_base_url.strip() if relay_base_url else None
        self.bearer_token = bearer_token
        self.max_length = int(seq_len)
        self.batch_size = int(batch_size)
        self.token_budget = self.batch_size * self.max_length
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.prefetch_shards = int(prefetch_shards)
        self.packed_attention = bool(packed_attention)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.use_aria2c = bool(use_aria2c)
        self.use_xz_cli = bool(use_xz_cli)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.mode = "pretrain"
        self.serial_rng = False
        self.shards = None
        self.pause_at_shard_end = False

        # Probe manifest eagerly (no shards are downloaded or decompressed yet).
        probe = ShardedXZReader(
            self.source,
            relay_base_url=self.relay_base_url,
            bearer_token=self.bearer_token,
            seq_len=self.max_length,
            batch_size=self.batch_size,
            prefetch_shards=0,
            cache_dir=self.cache_dir,
            shift_labels=False,
            stride=max(1, self.max_length - 1),
            use_aria2c=self.use_aria2c,
            use_xz_cli=self.use_xz_cli,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        try:
            self.manifest = probe.manifest
        finally:
            probe.close()

        if self.manifest.total_tokens < self.max_length:
            raise ValueError(
                f"sharded xz corpus has only {self.manifest.total_tokens} tokens, "
                f"smaller than max_seq_len={self.max_length}"
            )
        if expected_vocab_size is not None and self.manifest.vocab_size > 0:
            if int(self.manifest.vocab_size) != int(expected_vocab_size):
                raise ValueError(
                    f"sharded xz manifest vocab_size ({self.manifest.vocab_size}) does not match "
                    f"model config vocab_size ({int(expected_vocab_size)})"
                )

        self.logical_path = self.relay_base_url if self.relay_base_url is not None else str(self.source)
        self.path = Path(self.logical_path) if self.source is not None else Path(".")
        self.group_end = len(self.manifest.shards)
        self.stride = max(1, self.max_length - 1)
        est_windows = max(1, (self.manifest.total_tokens - 1) // self.stride)
        self.plan = {
            "format": self.manifest.format,
            "tokens": int(self.manifest.total_tokens),
            "rows": int(est_windows),
            "shards": len(self.manifest.shards),
        }
        identity = {
            "format": self.manifest.format,
            "vocab_size": self.manifest.vocab_size,
            "eos_id": self.manifest.eos_id,
            "total_tokens": self.manifest.total_tokens,
            "shards": [
                {"index": s.index, "num_tokens": s.num_tokens, "raw_sha256": s.raw_sha256}
                for s in self.manifest.shards
            ],
            "seq_len": self.max_length,
            "batch_size": self.batch_size,
            "packed_attention": self.packed_attention,
        }
        self.fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self._active_reader: Optional[ShardedXZReader] = None

    def __len__(self) -> int:
        return int(self.plan["rows"])

    def __enter__(self) -> "ShardedXZPretrain":
        return self

    def __exit__(self, *exc) -> None:
        if self._active_reader is not None:
            self._active_reader.close()
            self._active_reader = None

    def prune_consumed_shards(
        self,
        persisted_shard_idx: int,
        *,
        step: Optional[int] = None,
        quiet: bool = False,
    ) -> tuple[list[str], int]:
        """Delete local source ``.bin.xz`` shards strictly below ``persisted_shard_idx``."""
        if self.relay_base_url is not None or self.source is None:
            return [], 0
        return prune_consumed_xz_shards(
            self.source,
            self.manifest,
            persisted_shard_idx,
            step=step,
            quiet=quiet,
        )

    def batches(self, epoch: int, cursor: Any = None) -> Iterator[tuple[dict[str, int], tuple[np.ndarray, ...]]]:
        """Yield ``(after_cursor_meta, batch_tuple)`` for ``train_cublas.py``.

        ``batch_tuple`` is ``(input_ids, labels, segment_ids)`` (all ``np.int64``,
        unshifted labels matching ``model/dense_cublas``) when ``packed_attention``
        is enabled, or ``(input_ids, labels)`` otherwise.
        """
        del epoch  # Deterministic sequential shard stream; cursor encodes exact position.
        start_cursor = _normalize_xz_cursor(cursor)
        reader = ShardedXZReader(
            self.source,
            relay_base_url=self.relay_base_url,
            bearer_token=self.bearer_token,
            seq_len=self.max_length,
            batch_size=self.batch_size,
            prefetch_shards=self.prefetch_shards,
            cache_dir=self.cache_dir,
            start_cursor=start_cursor,
            shift_labels=False,
            stride=self.stride,
            drop_last=True,
            use_aria2c=self.use_aria2c,
            use_xz_cli=self.use_xz_cli,
            timeout=self.timeout,
            max_retries=self.max_retries,
            rank=self.rank,
            world_size=self.world_size,
        )
        self._active_reader = reader
        try:
            with reader:
                it = iter(reader)
                pending_batch = next(it, None)
                pending_cursor = reader.cursor if pending_batch is not None else start_cursor

                while pending_batch is not None:
                    cur_batch = pending_batch
                    cur_cursor = pending_cursor
                    next_batch = next(it, None)
                    next_cursor = reader.cursor if next_batch is not None else cur_cursor
                    is_last = next_batch is None

                    ids = np.ascontiguousarray(cur_batch["input_ids"], dtype=np.int64)
                    labels = np.ascontiguousarray(cur_batch["labels"], dtype=np.int64)
                    segments = np.ascontiguousarray(cur_batch["segment_ids"], dtype=np.int64)
                    valid_tokens = int(ids.size)
                    useful_targets = int(np.count_nonzero(labels[:, 1:] != -100))

                    # ``group`` signals epoch completion to train_cublas.py's
                    # ``last_batch = begin['group'] >= data.group_end`` check.
                    group_val = (
                        self.group_end
                        if is_last
                        else min(int(cur_cursor[0]), max(0, self.group_end - 1))
                    )
                    after = {
                        "shard_idx": int(cur_cursor[0]),
                        "token_offset": int(cur_cursor[1]),
                        "group": group_val,
                        "batch": int(cur_cursor[1]),
                        "valid_tokens": valid_tokens,
                        "useful_targets": useful_targets,
                    }
                    batch_tuple: tuple[np.ndarray, ...] = (
                        (ids, labels, segments) if self.packed_attention else (ids, labels)
                    )
                    yield after, batch_tuple

                    pending_batch = next_batch
                    pending_cursor = next_cursor
        finally:
            self._active_reader = None

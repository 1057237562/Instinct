"""Torch-free Parquet & JSONL dataset pipeline with async TPU device prefetching.

Supports:
- Pretrain (packed EOS-delimited streams with exact ``sequence_ids`` and cross-doc label masking)
- SFT / LoRA / Knowledge Distillation (ChatML conversations, optional empty-think loss masking)
- DPO (chosen / rejected preference pairs)
- RL / GRPO / CISPO / PPO / Code RLVR (prompts + optional verification test metadata)
- Multi-host TPU sharding (each process reads its own deterministic slice via ``jax.process_index()``)
- Background host-to-device prefetch thread placing batches onto ``NamedSharding(mesh, P('fsdp', None))``
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from queue import Queue
import threading
from typing import Any, Iterator, Optional

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def load_tokenizer(tokenizer_path: str | Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_path))
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    return tok


def _iter_raw_records(data_path: str | Path, *, process_index: int = 0, process_count: int = 1) -> Iterator[dict[str, Any]]:
    """Stream records from a JSONL file, Parquet file, or directory of shards."""
    path = Path(data_path)
    if path.is_dir():
        files = sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix in (".parquet", ".jsonl") and not p.name.endswith(".report.json")
        )
    else:
        files = [path]

    idx = 0
    for fpath in files:
        if fpath.suffix == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(fpath)
            for rg in range(pf.num_row_groups):
                table = pf.read_row_group(rg)
                cols = table.column_names
                py_dict = table.to_pydict()
                n_rows = table.num_rows
                for r in range(n_rows):
                    if (idx % process_count) == process_index:
                        yield {c: py_dict[c][r] for c in cols}
                    idx += 1
        else:
            with fpath.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if (idx % process_count) == process_index:
                        yield json.loads(line)
                    idx += 1


def _extract_text(rec: dict[str, Any]) -> str:
    if "text" in rec and rec["text"] is not None:
        return str(rec["text"])
    if "content" in rec and rec["content"] is not None:
        return str(rec["content"])
    if "conversations" in rec and isinstance(rec["conversations"], list):
        return "\n".join(str(m.get("content", "")) for m in rec["conversations"])
    return ""


def iter_pretrain_batches(
    data_path: Optional[str | Path],
    tokenizer,
    *,
    batch_size: int,
    seq_len: int,
    packing: bool = True,
    packed_attention: bool = True,
    process_index: int = 0,
    process_count: int = 1,
    skip_batches: int = 0,
    relay_base_url: Optional[str] = None,
    bearer_token: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
    prefetch_shards: int = 2,
    start_cursor: Optional[tuple[int, int]] = None,
    cursor_history: Optional[deque[tuple[int, int]]] = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield ``{input_ids, labels, sequence_ids}`` numpy batches for pretraining.

    Automatically uses ``ShardedXZReader`` when ``relay_base_url`` is given or
    ``data_path`` points to an ``instinct-u16-bshuf-xz-v1`` shard directory /
    ``manifest.json``, leaving Parquet and JSONL paths unchanged.
    """
    from trainer.sharded_xz_reader import ShardedXZReader, is_sharded_xz_source

    if relay_base_url is not None or is_sharded_xz_source(data_path):
        yielded = 0
        with ShardedXZReader(
            None if relay_base_url is not None else data_path,
            relay_base_url=relay_base_url,
            bearer_token=bearer_token,
            seq_len=seq_len,
            batch_size=batch_size,
            prefetch_shards=prefetch_shards,
            cache_dir=cache_dir,
            start_cursor=start_cursor if start_cursor is not None else (0, 0),
            shift_labels=True,
            rank=process_index,
            world_size=process_count,
        ) as reader:
            for xz_batch in reader:
                if start_cursor is None and yielded < skip_batches:
                    yielded += 1
                    continue
                yielded += 1
                if cursor_history is not None:
                    cursor_history.append(reader.cursor)
                out: dict[str, np.ndarray] = {
                    "input_ids": xz_batch["input_ids"],
                    "labels": xz_batch["labels"],
                }
                if packed_attention:
                    out["sequence_ids"] = xz_batch["segment_ids"]
                yield out
        return

    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    buf_tokens: deque[int] = deque()
    buf_doc_ids: deque[int] = deque()
    doc_counter = 1
    yielded = 0

    batch_x, batch_y, batch_s = [], [], []

    for rec in _iter_raw_records(data_path, process_index=process_index, process_count=process_count):
        if "input_ids" in rec and isinstance(rec["input_ids"], list):
            toks = [int(t) for t in rec["input_ids"]]
        else:
            text = _extract_text(rec)
            if not text:
                continue
            toks = tokenizer.encode(text, add_special_tokens=False)
        if not toks:
            continue

        if packing:
            buf_tokens.extend(toks)
            buf_tokens.append(eos_id)
            buf_doc_ids.extend([doc_counter] * (len(toks) + 1))
            doc_counter += 1
            while len(buf_tokens) >= seq_len + 1:
                chunk_t = [buf_tokens.popleft() for _ in range(seq_len)]
                next_t = buf_tokens[0]
                chunk_d = [buf_doc_ids.popleft() for _ in range(seq_len)]
                next_d = buf_doc_ids[0]
                x = np.asarray(chunk_t, dtype=np.int32)
                y = np.asarray(chunk_t[1:] + [next_t], dtype=np.int32)
                s = np.asarray(chunk_d, dtype=np.int32)
                if packed_attention:
                    # Mask cross-document next-token targets with -100
                    s_next = np.asarray(chunk_d[1:] + [next_d], dtype=np.int32)
                    y = np.where(s == s_next, y, -100).astype(np.int32)
                batch_x.append(x)
                batch_y.append(y)
                batch_s.append(s)
                if len(batch_x) == batch_size:
                    if yielded >= skip_batches:
                        batch = {
                            "input_ids": np.stack(batch_x, axis=0),
                            "labels": np.stack(batch_y, axis=0),
                        }
                        if packed_attention:
                            batch["sequence_ids"] = np.stack(batch_s, axis=0)
                        yield batch
                    yielded += 1
                    batch_x.clear()
                    batch_y.clear()
                    batch_s.clear()
        else:
            ids = (toks + [eos_id])[: seq_len + 1]
            if len(ids) < seq_len + 1:
                pad_n = seq_len + 1 - len(ids)
                x = np.asarray(ids[:-1] + [pad_id] * pad_n, dtype=np.int32)
                y = np.asarray(ids[1:] + [-100] * pad_n, dtype=np.int32)
            else:
                x = np.asarray(ids[:-1], dtype=np.int32)
                y = np.asarray(ids[1:], dtype=np.int32)
            batch_x.append(x)
            batch_y.append(y)
            if len(batch_x) == batch_size:
                if yielded >= skip_batches:
                    yield {
                        "input_ids": np.stack(batch_x, axis=0),
                        "labels": np.stack(batch_y, axis=0),
                    }
                yielded += 1
                batch_x.clear()
                batch_y.clear()


def _encode_sft_conversation(rec: dict[str, Any], tokenizer, seq_len: int) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2)
    convs = rec.get("conversations") or rec.get("messages")
    if isinstance(convs, str):
        convs = json.loads(convs)

    if convs and isinstance(convs, list):
        tokens: list[int] = []
        mask: list[int] = []
        for msg in convs:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            header = f"<|im_start|>{role}\n"
            body = f"{content}<|im_end|>\n"
            h_ids = tokenizer.encode(header, add_special_tokens=False)
            b_ids = tokenizer.encode(body, add_special_tokens=False)
            tokens.extend(h_ids)
            mask.extend([0] * len(h_ids))
            tokens.extend(b_ids)
            if role == "assistant":
                # Mask empty <think>\n\n</think>\n\n prefix if present (prevents greedy empty-think collapse)
                if content.startswith("<think>\n\n</think>\n\n"):
                    et_len = len(tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False))
                    mask.extend([0] * min(et_len, len(b_ids)) + [1] * max(0, len(b_ids) - et_len))
                else:
                    mask.extend([1] * len(b_ids))
            else:
                mask.extend([0] * len(b_ids))
    else:
        text = _extract_text(rec)
        if not text:
            return None
        tokens = tokenizer.encode(text, add_special_tokens=False) + [eos_id]
        mask = [1] * len(tokens)

    if len(tokens) < 2:
        return None
    tokens = tokens[: seq_len + 1]
    mask = mask[: seq_len + 1]
    pad_n = max(0, (seq_len + 1) - len(tokens))
    x = np.asarray(tokens[:-1] + [pad_id] * pad_n, dtype=np.int32)
    y_raw = tokens[1:] + [-100] * pad_n
    m_raw = mask[1:] + [0] * pad_n
    y = np.asarray([t if m else -100 for t, m in zip(y_raw, m_raw)], dtype=np.int32)
    lm = np.asarray(m_raw, dtype=np.float32)
    return x, y, lm


def iter_sft_batches(
    data_path: str | Path,
    tokenizer,
    *,
    batch_size: int,
    seq_len: int,
    process_index: int = 0,
    process_count: int = 1,
    skip_batches: int = 0,
) -> Iterator[dict[str, np.ndarray]]:
    bx, by, bm = [], [], []
    yielded = 0
    for rec in _iter_raw_records(data_path, process_index=process_index, process_count=process_count):
        enc = _encode_sft_conversation(rec, tokenizer, seq_len)
        if enc is None:
            continue
        x, y, m = enc
        bx.append(x)
        by.append(y)
        bm.append(m)
        if len(bx) == batch_size:
            if yielded >= skip_batches:
                yield {
                    "input_ids": np.stack(bx, axis=0),
                    "labels": np.stack(by, axis=0),
                    "loss_mask": np.stack(bm, axis=0),
                }
            yielded += 1
            bx.clear()
            by.clear()
            bm.clear()


def iter_dpo_batches(
    data_path: str | Path,
    tokenizer,
    *,
    batch_size: int,
    seq_len: int,
    process_index: int = 0,
    process_count: int = 1,
    skip_batches: int = 0,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield DPO batches with chosen rows stacked before rejected rows (shape ``[2*B, T]``)."""
    bc_x, bc_y, bc_m = [], [], []
    br_x, br_y, br_m = [], [], []
    yielded = 0
    for rec in _iter_raw_records(data_path, process_index=process_index, process_count=process_count):
        chosen = rec.get("chosen")
        rejected = rec.get("rejected")
        if chosen is None or rejected is None:
            continue
        enc_c = _encode_sft_conversation({"conversations": chosen} if isinstance(chosen, list) else {"text": chosen}, tokenizer, seq_len)
        enc_r = _encode_sft_conversation({"conversations": rejected} if isinstance(rejected, list) else {"text": rejected}, tokenizer, seq_len)
        if enc_c is None or enc_r is None:
            continue
        bc_x.append(enc_c[0]); bc_y.append(enc_c[1]); bc_m.append(enc_c[2])
        br_x.append(enc_r[0]); br_y.append(enc_r[1]); br_m.append(enc_r[2])
        if len(bc_x) == batch_size:
            if yielded >= skip_batches:
                yield {
                    "input_ids": np.stack(bc_x + br_x, axis=0),
                    "labels": np.stack(bc_y + br_y, axis=0),
                    "loss_mask": np.stack(bc_m + br_m, axis=0),
                }
            yielded += 1
            bc_x.clear(); bc_y.clear(); bc_m.clear()
            br_x.clear(); br_y.clear(); br_m.clear()


def iter_rl_records(
    data_path: str | Path,
    *,
    process_index: int = 0,
    process_count: int = 1,
) -> Iterator[dict[str, Any]]:
    yield from _iter_raw_records(data_path, process_index=process_index, process_count=process_count)


def group_micro_batches(
    batch_iter: Iterator[dict[str, np.ndarray]],
    accumulation_steps: int,
) -> Iterator[dict[str, np.ndarray]]:
    """Stack ``accumulation_steps`` micro-batches along leading axis 0 for ``lax.scan``."""
    acc: list[dict[str, np.ndarray]] = []
    for batch in batch_iter:
        acc.append(batch)
        if len(acc) == accumulation_steps:
            yield {k: np.stack([b[k] for b in acc], axis=0) for k in acc[0]}
            acc.clear()


class DevicePrefetcher:
    """Async host-to-TPU prefetcher placing micro-batch PyTrees onto ``NamedSharding``."""

    def __init__(
        self,
        iterator: Iterator[dict[str, np.ndarray]],
        mesh: Optional[Mesh] = None,
        *,
        prefetch_size: int = 2,
        micro_batch_axis: bool = True,
    ):
        self._iter = iterator
        self._mesh = mesh
        self._queue: Queue = Queue(maxsize=max(1, prefetch_size))
        self._micro_batch_axis = micro_batch_axis
        self._sentinel = object()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _to_device(self, batch: dict[str, np.ndarray]) -> dict[str, jnp.ndarray]:
        out: dict[str, jnp.ndarray] = {}
        for k, v in batch.items():
            arr = jnp.asarray(v)
            if self._mesh is not None and self._mesh.size > 1:
                if self._micro_batch_axis and arr.ndim >= 2:
                    # Shape: [accum, B, T] -> shard batch axis (dim 1) across fsdp
                    fsdp_size = self._mesh.shape.get("fsdp", 1)
                    b_ax = "fsdp" if (fsdp_size > 1 and arr.shape[1] % fsdp_size == 0) else None
                    spec = P(None, b_ax, *([None] * (arr.ndim - 2)))
                elif arr.ndim >= 1:
                    fsdp_size = self._mesh.shape.get("fsdp", 1)
                    b_ax = "fsdp" if (fsdp_size > 1 and arr.shape[0] % fsdp_size == 0) else None
                    spec = P(b_ax, *([None] * (arr.ndim - 1)))
                else:
                    spec = P()
                arr = jax.device_put(arr, NamedSharding(self._mesh, spec))
            out[k] = arr
        return out

    def _worker(self) -> None:
        try:
            for item in self._iter:
                self._queue.put(self._to_device(item))
        except BaseException as exc:
            self._error = exc
        finally:
            self._queue.put(self._sentinel)

    def __iter__(self) -> Iterator[dict[str, jnp.ndarray]]:
        while True:
            item = self._queue.get()
            if item is self._sentinel:
                if self._error is not None:
                    raise self._error
                break
            yield item

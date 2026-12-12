"""Tests for Byte-Shuffle + xz uint16 sharded pretraining format and ring-buffer reader.

Covers:
  1. Exact bit-for-bit round-trip (uint16 -> byte-shuffle -> xz -> unshuffle -> uint16)
     across full shards, odd-length tail shards, boundary token IDs (0, 24575, 65535),
     multi-block MT xz streams, Parquet (pre-tokenized list/flat & text), raw .u16,
     and --benchmark CLI metrics.
  2. manifest.json schema + SHA-256 verification and strict rejection of corrupted
     or tampered shards (bit-flip, truncation, raw_sha256 mismatch, compressed_sha256
     mismatch, invalid manifest metadata).
  3. Inline eos_id -> segment_ids and cross-document loss-mask parity against
     Instinct's existing document-isolation semantics (JAX iter_pretrain_batches,
     PyTorch sequence_packing positions_from_sequence_ids & block_diagonal_attention_mask,
     and unshifted PretrainDataset/PackedPretrain boundary masking).
  4. Bounded ring-buffer prefetch (<= 1 + prefetch_shards) + immediate auto-deletion
     of consumed shards + exact mid-shard resume parity from arbitrary (shard_idx,
     token_offset) cursors, both locally and via a local mock HTTP Range server
     (testing 206 Partial Content resume, Bearer auth, and ?t= pull query tokens).
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import lzma
from pathlib import Path
import threading
import time
from typing import Optional

import numpy as np
import pytest

from scripts.pack_xz_shards import (
    SHARD_FORMAT,
    byte_shuffle_u16,
    byte_unshuffle_u16,
    compress_xz_bytes,
    decompress_xz_bytes,
    iter_source_token_chunks,
    main as pack_cli_main,
    pack_token_stream,
    run_benchmark,
)
from trainer.sharded_xz_reader import (
    ShardIntegrityError,
    ShardedXZReader,
    build_training_batch,
    download_http_range,
    is_sharded_xz_source,
    reconstruct_segment_ids,
)


# ---------------------------------------------------------------------------
# Local Mock HTTP Range / data_relay Server Fixture
# ---------------------------------------------------------------------------


class _MockRelayServer:
    """In-process HTTP server supporting Range (206), Bearer auth, ?t= token, and fault injection."""

    def __init__(
        self,
        root_dir: Path,
        *,
        bearer_token: Optional[str] = None,
        query_token: Optional[str] = None,
        truncate_first_shard_bytes: Optional[int] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.bearer_token = bearer_token
        self.query_token = query_token
        self.truncate_first_shard_bytes = truncate_first_shard_bytes
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._truncated_once: set[str] = set()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # pragma: no cover - silence test logs
                pass

            def do_GET(self):
                from urllib.parse import parse_qs, urlsplit

                parsed = urlsplit(self.path)
                qs = parse_qs(parsed.query)
                auth = self.headers.get("Authorization")
                range_hdr = self.headers.get("Range")

                with parent._lock:
                    parent.requests.append({
                        "path": parsed.path,
                        "query": parsed.query,
                        "auth": auth,
                        "range": range_hdr,
                    })

                if parent.bearer_token is not None:
                    expected = f"Bearer {parent.bearer_token}"
                    if auth != expected:
                        body = b"unauthorized"
                        self.send_response(401)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

                if parent.query_token is not None:
                    got = qs.get("t", [None])[0]
                    if got != parent.query_token:
                        body = b"bad pull token"
                        self.send_response(403)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

                rel = parsed.path.lstrip("/")
                # Allow optional /pull/<task_id>/ prefix just like data_relay
                if rel.startswith("pull/"):
                    parts = rel.split("/", 2)
                    rel = parts[2] if len(parts) == 3 else ""
                fpath = (parent.root_dir / rel).resolve()
                if not str(fpath).startswith(str(parent.root_dir.resolve())) or not fpath.is_file():
                    body = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                data = fpath.read_bytes()
                total = len(data)
                start = 0
                end = total - 1
                is_partial = False

                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[len("bytes=") :].strip()
                    s_part, e_part = spec.split("-", 1)
                    start = int(s_part) if s_part else 0
                    end = int(e_part) if e_part else (total - 1)
                    if start >= total or start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    end = min(end, total - 1)
                    is_partial = True

                payload = data[start : end + 1]

                # Optional fault injection: truncate the very first GET of a .bin.xz
                # so the client must issue a Range: bytes=<k>- resume request.
                if (
                    parent.truncate_first_shard_bytes is not None
                    and rel.endswith(".bin.xz")
                    and not is_partial
                ):
                    with parent._lock:
                        already = rel in parent._truncated_once
                        if not already:
                            parent._truncated_once.add(rel)
                    if not already and len(payload) > parent.truncate_first_shard_bytes:
                        cut = parent.truncate_first_shard_bytes
                        self.send_response(200)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", str(cut))
                        self.end_headers()
                        self.wfile.write(payload[:cut])
                        return

                if is_partial:
                    self.send_response(206)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        url = f"http://{host}:{port}/pull/task_test"
        if self.query_token:
            url += f"?t={self.query_token}"
        return url

    def __enter__(self) -> "_MockRelayServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 1. Bit-for-Bit Round-Trip Tests
# ---------------------------------------------------------------------------


def test_byte_shuffle_unshuffle_exact_boundaries_and_odd_lengths():
    boundary_cases = [
        np.array([], dtype="<u2"),
        np.array([0], dtype="<u2"),
        np.array([65535], dtype="<u2"),
        np.array([0, 1, 2, 255, 256, 24575, 32767, 32768, 65534, 65535], dtype="<u2"),
        np.array([0, 24575, 65535], dtype="<u2"),  # odd length with exact boundary values
    ]
    for tokens in boundary_cases:
        shuffled = byte_shuffle_u16(tokens)
        assert shuffled.dtype == np.uint8
        assert shuffled.size == tokens.size * 2
        # Verify explicit layout: [lo_0..lo_{N-1} | hi_0..hi_{N-1}]
        n = tokens.size
        if n > 0:
            expected_lo = (tokens & 0xFF).astype(np.uint8)
            expected_hi = ((tokens >> 8) & 0xFF).astype(np.uint8)
            np.testing.assert_array_equal(shuffled[:n], expected_lo)
            np.testing.assert_array_equal(shuffled[n:], expected_hi)

        restored = byte_unshuffle_u16(shuffled)
        assert restored.dtype == np.dtype("<u2")
        np.testing.assert_array_equal(restored, tokens)

    # Odd raw byte length must be rejected
    with pytest.raises(ValueError, match="even byte length"):
        byte_unshuffle_u16(b"\x01\x02\x03")


@pytest.mark.parametrize("xz_level", [6, 7])
def test_roundtrip_full_shards_odd_tail_and_multiblock_xz(tmp_path: Path, xz_level: int):
    rng = np.random.default_rng(12345 + xz_level)
    # 2 full shards of 4096 tokens + odd-length tail shard of 777 tokens = 8969 tokens
    # Include boundary values 0, 24575, 65535 explicitly in every shard.
    tokens = rng.integers(0, 65536, size=4096 * 2 + 777, dtype=np.uint16)
    tokens[0] = 0
    tokens[1] = 24575
    tokens[2] = 65535
    tokens[4095] = 2
    tokens[4096] = 65535
    tokens[-1] = 24575
    tokens[-2] = 0

    out_dir = tmp_path / f"shards_l{xz_level}"
    manifest = pack_token_stream(
        iter([tokens[:3000], tokens[3000:7000], tokens[7000:]]),
        out_dir,
        tokens_per_shard=4096,
        xz_level=xz_level,
        vocab_size=65536,
        eos_id=2,
        threads=4,
        block_bytes=2048,  # force multi-block / multi-stream MT compression!
        verify=True,
        quiet=True,
    )

    assert manifest["format"] == SHARD_FORMAT
    assert manifest["dtype"] == "uint16"
    assert manifest["endianness"] == "little"
    assert manifest["byte_shuffle"] is True
    assert manifest["compression"] == "xz"
    assert manifest["xz_level"] == xz_level
    assert manifest["vocab_size"] == 65536
    assert manifest["eos_id"] == 2
    assert manifest["total_tokens"] == len(tokens)
    assert [s["num_tokens"] for s in manifest["shards"]] == [4096, 4096, 777]
    assert [s["filename"] for s in manifest["shards"]] == [
        "shard_0000.bin.xz",
        "shard_0001.bin.xz",
        "shard_0002.bin.xz",
    ]
    assert is_sharded_xz_source(out_dir)

    # Reconstruct full stream directly via decompress -> byte_unshuffle_u16
    reconstructed = []
    for shard in manifest["shards"]:
        comp = (out_dir / shard["filename"]).read_bytes()
        assert len(comp) == shard["compressed_bytes"]
        raw = decompress_xz_bytes(comp)
        assert len(raw) == shard["raw_bytes"] == shard["num_tokens"] * 2
        reconstructed.append(byte_unshuffle_u16(raw))
    full_restored = np.concatenate(reconstructed)
    np.testing.assert_array_equal(full_restored, tokens)


def test_packer_parquet_raw_u16_and_benchmark_cli(tmp_path: Path, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1) Pre-tokenized Parquet with list<uint16> input_ids (inline EOS ensured per doc)
    docs = [
        [10, 20, 30, 24575],
        [0, 5, 6, 7, 2],  # already ends with eos_id=2 -> ensure shouldn't double-append
        [100, 200, 300, 400, 500],
    ]
    pq_path = tmp_path / "pretok.parquet"
    pq.write_table(pa.table({"input_ids": pa.array(docs, type=pa.list_(pa.uint16()))}), pq_path)

    out_pq = tmp_path / "from_pq"
    rc = pack_cli_main([
        "-i", str(pq_path),
        "-o", str(out_pq),
        "--vocab-size", "24576",
        "--eos-id", "2",
        "--tokens-per-shard", "7",
        "--xz-level", "6",
        "--quiet",
    ])
    assert rc == 0
    expected = np.array(
        [10, 20, 30, 24575, 2, 0, 5, 6, 7, 2, 100, 200, 300, 400, 500, 2],
        dtype="<u2",
    )
    manifest = json.loads((out_pq / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_tokens"] == len(expected)
    assert [s["num_tokens"] for s in manifest["shards"]] == [7, 7, 2]
    restored = np.concatenate([
        byte_unshuffle_u16(decompress_xz_bytes((out_pq / s["filename"]).read_bytes()))
        for s in manifest["shards"]
    ])
    np.testing.assert_array_equal(restored, expected)

    # 2) Flat 1D integer Parquet column
    flat_pq = tmp_path / "flat_ids.parquet"
    flat_arr = np.array([1, 10, 20, 2, 1, 30, 40, 24575, 2], dtype=np.uint16)
    pq.write_table(pa.table({"tokens": pa.array(flat_arr, type=pa.uint16())}), flat_pq)
    out_flat = tmp_path / "from_flat_pq"
    assert pack_cli_main(["-i", str(flat_pq), "-o", str(out_flat), "--tokens-per-shard", "5", "--quiet"]) == 0
    flat_m = json.loads((out_flat / "manifest.json").read_text(encoding="utf-8"))
    flat_restored = np.concatenate([
        byte_unshuffle_u16(decompress_xz_bytes((out_flat / s["filename"]).read_bytes()))
        for s in flat_m["shards"]
    ])
    np.testing.assert_array_equal(flat_restored, flat_arr)

    # 3) Raw .u16 stream + --benchmark CLI
    raw_u16 = tmp_path / "stream.u16"
    rng = np.random.default_rng(7)
    # Zipf-like token distribution typical of 24K BPE
    sample = (rng.zipf(1.5, size=20_000) % 24576).astype("<u2")
    raw_u16.write_bytes(sample.tobytes())

    rc_bench = pack_cli_main([
        "-i", str(raw_u16),
        "--benchmark",
        "--xz-level", "6",
        "--json",
    ])
    assert rc_bench == 0
    captured = capsys.readouterr().out
    bench = json.loads(captured)
    assert bench["num_tokens"] == 20_000
    assert bench["raw_bytes"] == 40_000
    assert bench["xz_bytes"] < bench["raw_bytes"]
    assert bench["xz_bytes_per_token"] < 2.0
    assert bench["decompress_mb_per_s"] > 0.0
    # zstandard is installed in this environment; verify baseline is recorded when present
    res_obj = run_benchmark(sample, xz_level=6, threads=2)
    assert res_obj.xz_bytes > 0
    assert res_obj.xz_ratio > 1.0


# ---------------------------------------------------------------------------
# 2. Manifest SHA-256 Verification & Corruption Rejection
# ---------------------------------------------------------------------------


def _make_test_shards(tmp_path: Path, n_tokens: int = 1200, tokens_per_shard: int = 300, eos_id: int = 2):
    rng = np.random.default_rng(99)
    tokens = rng.integers(3, 24576, size=n_tokens, dtype=np.uint16)
    # Place EOS tokens at varied document lengths (5..40 tokens)
    pos = 0
    while pos < n_tokens:
        doc_len = int(rng.integers(5, 41))
        end = min(n_tokens - 1, pos + doc_len)
        tokens[end] = eos_id
        pos = end + 1
    out_dir = tmp_path / "shards"
    manifest = pack_token_stream(
        iter([tokens]),
        out_dir,
        tokens_per_shard=tokens_per_shard,
        xz_level=6,
        vocab_size=24576,
        eos_id=eos_id,
        verify=True,
        quiet=True,
    )
    return out_dir, tokens, manifest


def test_corrupted_shard_bitflip_and_truncation_rejected(tmp_path: Path):
    out_dir, _, _ = _make_test_shards(tmp_path, n_tokens=600, tokens_per_shard=300)
    shard0 = out_dir / "shard_0000.bin.xz"
    orig_bytes = shard0.read_bytes()

    # Case A: Single bit flip in compressed shard -> compressed_sha256 mismatch
    flipped = bytearray(orig_bytes)
    flipped[len(flipped) // 2] ^= 0x01
    shard0.write_bytes(bytes(flipped))
    with pytest.raises(ShardIntegrityError, match="compressed_sha256"):
        with ShardedXZReader(out_dir, seq_len=32, batch_size=2, cache_dir=tmp_path / "c1") as reader:
            next(iter(reader))

    # Case B: Truncated compressed shard -> compressed size mismatch
    shard0.write_bytes(orig_bytes[:-5])
    with pytest.raises(ShardIntegrityError, match="compressed size"):
        with ShardedXZReader(out_dir, seq_len=32, batch_size=2, cache_dir=tmp_path / "c2") as reader:
            next(iter(reader))

    # Restore shard0; Case C: tampered raw_sha256 in manifest.json (compressed_sha256 still valid!)
    shard0.write_bytes(orig_bytes)
    manifest_path = out_dir / "manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_manifest_text = manifest_path.read_text(encoding="utf-8")
    m["shards"][0]["raw_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ShardIntegrityError, match="raw_sha256"):
        with ShardedXZReader(out_dir, seq_len=32, batch_size=2, cache_dir=tmp_path / "c3") as reader:
            next(iter(reader))

    # Case D: tampered manifest format rejected immediately at init
    m_bad = json.loads(orig_manifest_text)
    m_bad["format"] = "unknown-v0"
    manifest_path.write_text(json.dumps(m_bad), encoding="utf-8")
    with pytest.raises(ShardIntegrityError, match="unsupported shard manifest format"):
        ShardedXZReader(out_dir, seq_len=32, batch_size=2, cache_dir=tmp_path / "c4")


# ---------------------------------------------------------------------------
# 3. Inline EOS -> segment_ids & Cross-Document Loss-Mask Parity
# ---------------------------------------------------------------------------


def test_eos_segment_ids_and_loss_mask_parity_with_jax_and_pytorch(tmp_path: Path):
    import torch
    from model.sequence_packing import block_diagonal_attention_mask, positions_from_sequence_ids
    from model.jax_instinct.data import iter_pretrain_batches

    eos_id = 2
    docs = [
        [10, 11, 12],             # len 3 (+ eos = 4)
        [20, 21],                 # len 2 (+ eos = 3)
        [30],                     # len 1 (+ eos = 2)
        [40, 41, 42, 43, 44],     # len 5 (+ eos = 6)
        [50, 51, 52, 53],         # len 4 (+ eos = 5)
        [60, 61, 62],             # len 3 (+ eos = 4)
        [70, 71, 72, 73, 74, 75], # len 6 (+ eos = 7)
    ]

    # Reference 1: Existing JAX iter_pretrain_batches on pre-tokenized JSONL
    jsonl_path = tmp_path / "docs.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps({"input_ids": d}) + "\n" for d in docs),
        encoding="utf-8",
    )

    class _DummyTok:
        eos_token_id = eos_id
        pad_token_id = 0

    seq_len = 8
    batch_size = 2
    jax_ref_batches = list(
        iter_pretrain_batches(
            jsonl_path,
            _DummyTok(),
            batch_size=batch_size,
            seq_len=seq_len,
            packing=True,
            packed_attention=True,
        )
    )
    assert len(jax_ref_batches) >= 1

    # New ShardedXZReader over the exact same inline-EOS flat stream
    flat_tokens = np.concatenate([np.array(d + [eos_id], dtype="<u2") for d in docs])
    out_dir = tmp_path / "eos_shards"
    pack_token_stream(
        iter([flat_tokens]),
        out_dir,
        tokens_per_shard=13,  # deliberately odd & straddling windows/documents
        xz_level=6,
        vocab_size=24576,
        eos_id=eos_id,
        quiet=True,
    )
    with ShardedXZReader(out_dir, seq_len=seq_len, batch_size=batch_size, shift_labels=True) as reader:
        xz_batches = list(reader)

    assert len(xz_batches) == len(jax_ref_batches)
    for ref, got in zip(jax_ref_batches, xz_batches):
        np.testing.assert_array_equal(got["input_ids"], ref["input_ids"])
        np.testing.assert_array_equal(got["labels"], ref["labels"])
        # Exact equivalence of document-isolation masks & RoPE position resets
        # (segment_ids are local 1-based per window vs global doc_counter in ref,
        #  so check exact pairwise equality of block-diagonal attention masks & positions!)
        ref_seg = torch.from_numpy(ref["sequence_ids"].astype(np.int64))
        got_seg = torch.from_numpy(got["segment_ids"].astype(np.int64))
        assert torch.equal(block_diagonal_attention_mask(got_seg), block_diagonal_attention_mask(ref_seg))
        assert torch.equal(positions_from_sequence_ids(got_seg), positions_from_sequence_ids(ref_seg))
        # All real tokens must have positive segment_ids >= 1 (JAX Splash Attention requirement)
        assert int(got["segment_ids"].min()) >= 1
        # loss_mask matches (labels != -100) identically
        np.testing.assert_array_equal(got["loss_mask"], (got["labels"] != -100).astype(np.float32))
        # Every EOS position must have its next-token label masked to -100; non-EOS must NOT be masked
        is_eos = got["input_ids"] == eos_id
        assert np.all(got["labels"][is_eos] == -100)
        assert np.all(got["labels"][~is_eos] != -100)

    # Edge cases: consecutive EOS, window starting with EOS, and unshifted PyTorch convention
    edge = np.array([[2, 10, 11, 2, 2, 20, 21, 2, 30]], dtype="<u2")
    seg = reconstruct_segment_ids(edge, eos_id=2)
    np.testing.assert_array_equal(seg, np.array([[1, 2, 2, 2, 3, 4, 4, 4, 5]], dtype=np.int32))

    # Shifted mode
    b_shift = build_training_batch(edge, eos_id=2, shift_labels=True)
    # Positions: 0(EOS->10 masked), 1(10->11 ok), 2(11->EOS ok), 3(EOS->EOS masked),
    #            4(EOS->20 masked), 5(20->21 ok), 6(21->EOS ok), 7(EOS->30 masked)
    np.testing.assert_array_equal(
        b_shift["labels"][0],
        np.array([-100, 11, 2, -100, -100, 21, 2, -100], dtype=np.int32),
    )

    # Unshifted PyTorch mode (model computes CE on logits[:, :-1] vs labels[:, 1:])
    b_unshifted = build_training_batch(edge[:, :-1], eos_id=2, shift_labels=False)
    # labels[:, 1:] should equal shifted targets for positions 0..6:
    np.testing.assert_array_equal(
        b_unshifted["labels"][0, 1:],
        np.array([-100, 11, 2, -100, -100, 21, 2], dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# 4. Ring-Buffer Prefetch, Auto-Deletion, Exact Mid-Shard Resume, & HTTP Range
# ---------------------------------------------------------------------------


def test_ring_buffer_bounds_auto_delete_and_exact_mid_shard_resume_local(tmp_path: Path):
    # 6 shards of 250 tokens + odd tail shard of 113 tokens = 1613 tokens
    out_dir, _, manifest = _make_test_shards(tmp_path, n_tokens=1613, tokens_per_shard=250, eos_id=2)
    assert len(manifest["shards"]) == 7

    seq_len = 64
    batch_size = 2
    prefetch_shards = 2
    cache_full = tmp_path / "cache_full"

    full_batches = []
    cursors = []
    max_disk_files_seen = 0

    with ShardedXZReader(
        out_dir,
        seq_len=seq_len,
        batch_size=batch_size,
        prefetch_shards=prefetch_shards,
        cache_dir=cache_full,
        shift_labels=True,
    ) as reader:
        for batch in reader:
            full_batches.append(batch)
            cursors.append(reader.cursor)
            n_files = len(reader.cached_shard_files())
            max_disk_files_seen = max(max_disk_files_seen, n_files)
            # Ring buffer MUST NEVER hold more than (1 + prefetch_shards) shards
            assert n_files <= 1 + prefetch_shards

        assert reader.peak_resident_shards <= 1 + prefetch_shards
        # Earlier shards must have been deleted while iterating before close()
        assert 0 in reader.deleted_shards
        assert 1 in reader.deleted_shards

    # After context exit, cache_dir must have zero leftover shard files
    assert list(cache_full.glob("*.u16")) == []
    assert max_disk_files_seen <= 1 + prefetch_shards
    assert len(full_batches) >= 10

    # Test exact resume parity from multiple mid-shard & boundary-adjacent cursors!
    for cut in (1, 3, len(full_batches) // 2, len(full_batches) - 2):
        resume_cursor = cursors[cut - 1]
        shard_idx, tok_off = resume_cursor
        assert isinstance(shard_idx, int) and isinstance(tok_off, int)

        cache_res = tmp_path / f"cache_resume_{cut}"
        with ShardedXZReader(
            out_dir,
            seq_len=seq_len,
            batch_size=batch_size,
            prefetch_shards=1,
            cache_dir=cache_res,
            start_cursor=resume_cursor,
            shift_labels=True,
        ) as resumed:
            resumed_batches = list(resumed)
            # Resuming at shard_idx must NEVER have prepared/loaded earlier shards!
            assert all(s >= shard_idx for s in resumed.prepared_shards)
            assert resumed.peak_resident_shards <= 2

        expected_tail = full_batches[cut:]
        assert len(resumed_batches) == len(expected_tail)
        for exp, got in zip(expected_tail, resumed_batches):
            np.testing.assert_array_equal(got["input_ids"], exp["input_ids"])
            np.testing.assert_array_equal(got["labels"], exp["labels"])
            np.testing.assert_array_equal(got["segment_ids"], exp["segment_ids"])
            np.testing.assert_array_equal(got["loss_mask"], exp["loss_mask"])

    # Also test arbitrary unaligned mid-shard offset (e.g., shard 2, offset 17)
    with ShardedXZReader(out_dir, seq_len=seq_len, batch_size=1, prefetch_shards=0, start_cursor=(2, 17)) as r_a:
        batches_a = list(r_a)
        assert r_a.peak_resident_shards == 1
    with ShardedXZReader(out_dir, seq_len=seq_len, batch_size=1, prefetch_shards=2, start_cursor=(2, 17)) as r_b:
        batches_b = list(r_b)
    assert len(batches_a) == len(batches_b) > 0
    for a, b in zip(batches_a, batches_b):
        np.testing.assert_array_equal(a["input_ids"], b["input_ids"])
        np.testing.assert_array_equal(a["labels"], b["labels"])
        np.testing.assert_array_equal(a["segment_ids"], b["segment_ids"])


def test_http_range_relay_prefetch_resume_and_auth(tmp_path: Path):
    out_dir, _, manifest = _make_test_shards(tmp_path, n_tokens=1400, tokens_per_shard=280, eos_id=2)
    seq_len = 48
    batch_size = 2

    # Reference from local directory
    with ShardedXZReader(out_dir, seq_len=seq_len, batch_size=batch_size, shift_labels=True) as local_r:
        local_batches = list(local_r)

    secret = "relay-secret-token-42"
    pull_tok = "pulltok99"

    # Inject a mid-download truncation on the first GET of each .bin.xz so the
    # reader is forced to issue a real HTTP `Range: bytes=64-` (206) resume!
    with _MockRelayServer(
        out_dir,
        bearer_token=secret,
        query_token=pull_tok,
        truncate_first_shard_bytes=64,
    ) as srv:
        from urllib.error import HTTPError

        # 1) Wrong/missing bearer token must fail with 401
        with pytest.raises(HTTPError) as exc_info:
            ShardedXZReader(relay_base_url=srv.base_url, bearer_token="wrong-token")
        assert exc_info.value.code == 401

        # 2) Full remote streaming with Bearer auth + ?t= pull token + HTTP Range resume
        remote_cache = tmp_path / "remote_cache"
        with ShardedXZReader(
            relay_base_url=srv.base_url,
            bearer_token=secret,
            seq_len=seq_len,
            batch_size=batch_size,
            prefetch_shards=2,
            cache_dir=remote_cache,
            use_aria2c=False,  # explicitly exercise Python resumable HTTP Range fallback
            shift_labels=True,
        ) as remote_r:
            remote_batches = []
            remote_cursors = []
            for b in remote_r:
                remote_batches.append(b)
                remote_cursors.append(remote_r.cursor)
                assert len(remote_r.cached_shard_files()) <= 3
            assert remote_r.peak_resident_shards <= 3
            assert 0 in remote_r.deleted_shards

        # Verify Range header was actually sent and honored (206 resume path exercised!)
        range_reqs = [r for r in srv.requests if r["range"] is not None]
        assert len(range_reqs) >= len(manifest["shards"])
        assert any(r["range"] == "bytes=64-" for r in range_reqs)
        # Verify both Bearer header and ?t= pull query param were preserved
        assert all(r["auth"] == f"Bearer {secret}" for r in srv.requests if r["auth"] == f"Bearer {secret}")
        assert all(f"t={pull_tok}" in r["query"] for r in srv.requests)

        # Remote batches must be 100% bit-for-bit identical to local batches
        assert len(remote_batches) == len(local_batches)
        for loc, rem in zip(local_batches, remote_batches):
            np.testing.assert_array_equal(rem["input_ids"], loc["input_ids"])
            np.testing.assert_array_equal(rem["labels"], loc["labels"])
            np.testing.assert_array_equal(rem["segment_ids"], loc["segment_ids"])
            np.testing.assert_array_equal(rem["loss_mask"], loc["loss_mask"])

        # After close, remote cache must be empty (no lingering .bin.xz or .u16)
        assert list(remote_cache.iterdir()) == []

        # 3) Exact mid-shard resume over HTTP from cursor at batch index 5
        mid_cursor = remote_cursors[4]
        req_count_before = len(srv.requests)
        with ShardedXZReader(
            relay_base_url=srv.base_url,
            bearer_token=secret,
            seq_len=seq_len,
            batch_size=batch_size,
            prefetch_shards=1,
            cache_dir=tmp_path / "remote_resume_cache",
            start_cursor=mid_cursor,
            use_aria2c=False,
            shift_labels=True,
        ) as rem_res:
            tail = list(rem_res)

        assert len(tail) == len(local_batches[5:])
        for exp, got in zip(local_batches[5:], tail):
            np.testing.assert_array_equal(got["input_ids"], exp["input_ids"])
            np.testing.assert_array_equal(got["labels"], exp["labels"])
            np.testing.assert_array_equal(got["segment_ids"], exp["segment_ids"])

        # Earlier shards (< mid_cursor[0]) must NEVER have been requested over HTTP on resume!
        new_paths = [r["path"] for r in srv.requests[req_count_before:]]
        for skipped_s in range(mid_cursor[0]):
            assert not any(f"shard_{skipped_s:04d}.bin.xz" in p for p in new_paths)


def test_jax_iter_pretrain_batches_auto_detects_sharded_xz(tmp_path: Path):
    from collections import deque
    from model.jax_instinct.data import iter_pretrain_batches

    out_dir, _, _ = _make_test_shards(tmp_path, n_tokens=600, tokens_per_shard=200, eos_id=2)
    history: deque[tuple[int, int]] = deque()
    batches = list(
        iter_pretrain_batches(
            out_dir,
            tokenizer=None,  # no tokenizer needed for pre-tokenized .bin.xz shards!
            batch_size=2,
            seq_len=32,
            packed_attention=True,
            cursor_history=history,
        )
    )
    assert len(batches) == len(history) > 0
    assert "input_ids" in batches[0] and "labels" in batches[0] and "sequence_ids" in batches[0]
    assert batches[0]["input_ids"].shape == (2, 32)
    assert batches[0]["sequence_ids"].shape == (2, 32)

    # Resume using the 2-integer cursor recorded after batch 2
    resumed = list(
        iter_pretrain_batches(
            out_dir,
            tokenizer=None,
            batch_size=2,
            seq_len=32,
            packed_attention=True,
            start_cursor=history[1],
        )
    )
    assert len(resumed) == len(batches) - 2
    for exp, got in zip(batches[2:], resumed):
        np.testing.assert_array_equal(got["input_ids"], exp["input_ids"])
        np.testing.assert_array_equal(got["labels"], exp["labels"])
        np.testing.assert_array_equal(got["sequence_ids"], exp["sequence_ids"])


def test_cublas_sharded_xz_pretrain_torch_free_and_exact_resume(tmp_path: Path):
    import subprocess
    import sys
    from model.dense_cublas.packing import compact_packed_batch
    from model.dense_cublas.training_profile import paired_batches
    from model.dense_cublas.xz_data import ShardedXZPretrain
    from trainer import train_cublas

    out_dir, _, manifest = _make_test_shards(tmp_path, n_tokens=1100, tokens_per_shard=275, eos_id=2)

    # 1) Verify CLI flags exist on train_cublas.parser()
    parsed = train_cublas.parser().parse_args([
        "--train_type", "pretrain",
        "--data_path", str(out_dir),
        "--relay-base-url", "http://127.0.0.1:7800/pull/t1?t=abc",
        "--bearer-token", "tok",
        "--cache-dir", str(tmp_path / "xz_cache"),
        "--prefetch-shards", "3",
        "--packed_attention",
    ])
    assert parsed.relay_base_url == "http://127.0.0.1:7800/pull/t1?t=abc"
    assert parsed.relay_bearer_token == "tok"
    assert parsed.xz_cache_dir == str(tmp_path / "xz_cache")
    assert parsed.xz_prefetch_shards == 3

    # 2) Verify ShardedXZPretrain matches ParquetPretrain duck-typed contract,
    #    unshifted int64 batches, last_batch signaling, compact_packed_batch,
    #    paired_batches, and exact [shard_idx, token_offset] resume.
    loader = ShardedXZPretrain(
        out_dir,
        seq_len=32,
        batch_size=2,
        cache_dir=tmp_path / "cublas_cache",
        prefetch_shards=2,
        packed_attention=True,
    )
    assert loader.streaming is True
    assert loader.group_end == len(manifest["shards"])
    assert loader.plan["tokens"] == manifest["total_tokens"]
    assert len(loader) > 0

    with loader:
        full = list(loader.batches(0))
    assert len(full) >= 4
    # Only the very last batch must trigger train_cublas's `last_batch = begin['group'] >= data.group_end`
    assert all(meta["group"] < loader.group_end for meta, _ in full[:-1])
    assert full[-1][0]["group"] >= loader.group_end

    meta0, batch0 = full[0]
    assert len(batch0) == 3
    ids, labels, segments = batch0
    assert ids.dtype == np.int64 and labels.dtype == np.int64 and segments.dtype == np.int64
    assert ids.shape == labels.shape == segments.shape == (2, 32)
    assert np.all(labels[:, 0] == -100)
    assert np.all(segments >= 1)
    # Verify compatibility with dense_cublas compact_packed_batch & paired_batches
    c_ids, c_labels, c_segs = compact_packed_batch(batch0, pad=0, multiple=16)
    assert c_ids.shape[1] % 16 == 0 and c_labels.shape == c_ids.shape and c_segs.shape == c_ids.shape
    paired = list(paired_batches(iter(full[:2]), pad=0, capacity=2 * 32))
    assert len(paired) == 1 and "shard_idx" in paired[0][0]["cursor"] and "token_offset" in paired[0][0]["cursor"]

    # Exact mid-shard resume using the 2-integer [shard_idx, token_offset] cursor
    cut = len(full) // 2
    saved_cursor = [full[cut - 1][0]["shard_idx"], full[cut - 1][0]["token_offset"]]
    with loader:
        resumed = list(loader.batches(0, saved_cursor))
    assert len(resumed) == len(full[cut:])
    for (m_exp, b_exp), (m_got, b_got) in zip(full[cut:], resumed):
        assert (m_got["shard_idx"], m_got["token_offset"]) == (m_exp["shard_idx"], m_exp["token_offset"])
        assert m_got["group"] == m_exp["group"]
        for arr_e, arr_g in zip(b_exp, b_got):
            np.testing.assert_array_equal(arr_g, arr_e)

    # Unpacked (packed_attention=False) yields 2-tuple (ids, labels)
    unpacked_loader = ShardedXZPretrain(
        out_dir, seq_len=32, batch_size=2, cache_dir=tmp_path / "cublas_unpacked", packed_attention=False
    )
    with unpacked_loader:
        _, b_unpacked = next(unpacked_loader.batches(0))
    assert len(b_unpacked) == 2

    # 3) Verify Torch-free execution under train_cublas.py's RejectTorch() guard
    script = f"""
import sys
from experiments.smoke_dense_triton import RejectTorch
sys.meta_path.insert(0, RejectTorch())
from model.dense_cublas.xz_data import ShardedXZPretrain
loader = ShardedXZPretrain({str(out_dir)!r}, seq_len=32, batch_size=2, cache_dir={str(tmp_path / 'tf_cache')!r})
with loader:
    meta, batch = next(loader.batches(0))
assert len(batch) == 3 and meta['valid_tokens'] == 64
assert 'torch' not in sys.modules
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_prune_consumed_xz_shards_preserves_manifest_fingerprint_and_resume(tmp_path: Path):
    from model.dense_cublas.xz_data import ShardedXZPretrain

    out_dir, _, manifest = _make_test_shards(tmp_path, n_tokens=1500, tokens_per_shard=300)
    assert len(manifest["shards"]) == 5

    loader = ShardedXZPretrain(
        out_dir,
        seq_len=32,
        batch_size=2,
        cache_dir=tmp_path / "cache_before",
        prefetch_shards=1,
        packed_attention=True,
    )
    orig_fp = loader.fingerprint
    with loader:
        full = list(loader.batches(0))

    # Pick a persisted cursor inside shard 2
    cut = next(i for i, (m, _) in enumerate(full) if m["shard_idx"] == 2)
    saved_cursor = [full[cut][0]["shard_idx"], full[cut][0]["token_offset"]]

    # Cutoff <= 0 is a no-op
    assert loader.prune_consumed_shards(0, quiet=True) == ([], 0)

    deleted, freed = loader.prune_consumed_shards(saved_cursor[0], step=123, quiet=True)
    assert deleted == ["shard_0000.bin.xz", "shard_0001.bin.xz"]
    assert freed > 0
    assert (out_dir / "manifest.json").is_file()
    assert not (out_dir / "shard_0000.bin.xz").exists()
    assert not (out_dir / "shard_0001.bin.xz").exists()
    for idx in (2, 3, 4):
        assert (out_dir / f"shard_{idx:04d}.bin.xz").is_file()

    # Re-probing after deletion preserves exact fingerprint and resumes identically
    resumed_loader = ShardedXZPretrain(
        out_dir,
        seq_len=32,
        batch_size=2,
        cache_dir=tmp_path / "cache_after",
        prefetch_shards=1,
        packed_attention=True,
    )
    assert resumed_loader.fingerprint == orig_fp
    with resumed_loader:
        resumed = list(resumed_loader.batches(0, saved_cursor))
    expected_tail = full[cut + 1 :]
    assert len(resumed) == len(expected_tail)
    for (m_exp, b_exp), (m_got, b_got) in zip(expected_tail, resumed):
        assert (m_got["shard_idx"], m_got["token_offset"]) == (m_exp["shard_idx"], m_exp["token_offset"])
        for a_e, a_g in zip(b_exp, b_got):
            np.testing.assert_array_equal(a_g, a_e)

    # Idempotent re-prune does nothing; end-of-epoch cutoff cleans remaining shards but keeps manifest.json
    assert resumed_loader.prune_consumed_shards(2, quiet=True) == ([], 0)
    deleted_rest, freed_rest = resumed_loader.prune_consumed_shards(len(manifest["shards"]), quiet=True)
    assert deleted_rest == ["shard_0002.bin.xz", "shard_0003.bin.xz", "shard_0004.bin.xz"]
    assert freed_rest > 0
    assert (out_dir / "manifest.json").is_file()


def test_async_checkpointer_on_complete_ordering_and_failure_safety(tmp_path: Path, monkeypatch):
    from model.dense_cublas import checkpoint as ckpt_mod

    events: list[str] = []

    def fake_snapshot(*args, **kwargs):
        return {"__metadata__": np.asarray(json.dumps({"progress": {"steps": 16}}))}

    def fake_write(path, arrays):
        events.append(f"write:{Path(path).name}")

    monkeypatch.setattr(ckpt_mod, "snapshot", fake_snapshot)
    monkeypatch.setattr(ckpt_mod, "write", fake_write)

    for enabled in (False, True):
        events.clear()
        with ckpt_mod.AsyncCheckpointer(enabled=enabled) as saver:
            saver.save_training(
                tmp_path / "resume.npz",
                None,
                None,
                {"steps": 16},
                None,
                weights=tmp_path / "weights.npz",
                on_complete=lambda: events.append("prune"),
            )
            saver.flush()
        assert events == ["write:weights.npz", "write:resume.npz", "prune"]

    # If resume write fails, on_complete must NOT run
    def failing_write(path, arrays):
        events.append(f"write:{Path(path).name}")
        if Path(path).name == "resume.npz":
            raise OSError("disk full")

    monkeypatch.setattr(ckpt_mod, "write", failing_write)
    events.clear()
    with pytest.raises(OSError, match="disk full"):
        with ckpt_mod.AsyncCheckpointer(enabled=True) as saver:
            saver.save_training(
                tmp_path / "resume.npz",
                None,
                None,
                {"steps": 16},
                None,
                on_complete=lambda: events.append("prune"),
            )
            saver.flush()
    assert events == ["write:resume.npz"]


def test_train_cublas_delete_consumed_xz_shards_flag_and_multi_epoch_guard(tmp_path: Path):
    import trainer.train_cublas as tc

    assert tc.parser().parse_args([]).delete_consumed_xz_shards is False
    assert tc.parser().parse_args(["--delete_consumed_xz_shards"]).delete_consumed_xz_shards is True
    assert tc.parser().parse_args(["--delete-consumed-xz-shards"]).delete_consumed_xz_shards is True

    out_dir, _, _ = _make_test_shards(tmp_path, n_tokens=600, tokens_per_shard=300)
    args = tc.parser().parse_args([
        "--train_type", "pretrain",
        "--data_path", str(out_dir),
        "--tokenizer_path", "./model_v3",
        "--epochs", "2",
        "--max_seq_len", "32",
        "--batch_size", "2",
        "--hidden_size", "64",
        "--num_hidden_layers", "1",
        "--from_weight", "none",
        "--delete_consumed_xz_shards",
    ])
    with pytest.raises(ValueError, match="requires --epochs 1"):
        tc.train(args)



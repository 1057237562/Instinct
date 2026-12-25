"""Compile V3 SFT JSONL shards to Parquet via Rust `dataset_compiler` and pack into
compact v2 fixed-16K Arrow IPC Stream shards for native `trainer/train_cublas.py`.

Strict invariants enforced before exit:
1. Full-row `dataset_compiler verify --rows <exact>` on every compiled Parquet shard.
2. Exact `model_v3` special token IDs (`bos_id`, `eos_id`, `empty_think_ids = [25, 307, 26, 307]`).
3. `packing_mode='fixed'`, `max_length=16384`, `max_docs_per_block=48` (100% Frost backward),
   `empty_think_ratio=1.0`, `mask_empty_think=True`, `add_system_ratio=0.0`, `discard_overlength=True`.
4. Exports standalone Arrow IPC **Stream** shards + `manifest.json` with `native_tokenizer_namespace`.
5. Audits every packed block: `supervised_empty_thinking_blocks == 0`, `max_docs_per_block_seen <= 48`,
   and `PackedSFT(out_dir, NativeTokenizer(tokenizer_dir), max_length=16384)` round-trip passes.

Run from the repository root::

    python scripts/data_builder/pack_v3_sft_16k.py \
        --input-jsonl dataset/instinctv3_sft_s1/train_jsonl \
        --parquet-dir dataset/instinctv3_sft_s1/train_parquet \
        --out-dir dataset/instinctv3_sft_s1/native_packed_16k \
        --tokenizer model_v3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep HuggingFace dataset/hub caches inside the project .cache/ folder instead of C:\Users\...
_PROJECT_HF_CACHE = ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(_PROJECT_HF_CACHE))
os.environ.setdefault("HF_DATASETS_CACHE", str(_PROJECT_HF_CACHE / "datasets"))
os.environ.setdefault("HF_HUB_CACHE", str(_PROJECT_HF_CACHE / "hub"))

# Windows safety (AGENTS.md): import `datasets` before `torch`.
import datasets  # noqa: F401
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from transformers import AutoTokenizer
from model.dense_cublas.data import Tokenizer as NativeTokenizer
from model.dense_cublas.sft_data import PackedSFT
from scripts.data_loader.lm_dataset import SFTDataset


EXPECTED_V3_BOS = [1, 430, 9879, 46]
EXPECTED_V3_EOS = [2, 46]
EXPECTED_V3_EMPTY_THINK = [25, 307, 26, 307]


def find_dataset_compiler() -> Path:
    candidates = [
        ROOT / "dataset_compiler/target/release/dataset_compiler.exe",
        ROOT / "dataset_compiler/target/release/dataset_compiler",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Rust dataset_compiler release binary not found. Build it with: "
        "cd dataset_compiler && cargo build --release"
    )


def count_nonempty_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def compile_and_verify_parquet(
    compiler: Path,
    input_jsonl: Path,
    parquet_dir: Path,
    threads: int,
) -> list[dict]:
    parquet_dir.mkdir(parents=True, exist_ok=True)
    if input_jsonl.is_file():
        jsonl_files = [input_jsonl]
    else:
        jsonl_files = sorted(
            p for p in input_jsonl.glob("*.jsonl")
            if not p.name.endswith(".report.json")
        )
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in {input_jsonl}")

    print(f"[1/4] Compiling {len(jsonl_files)} JSONL shards via Rust dataset_compiler (threads={threads})...", flush=True)
    cmd = [
        str(compiler),
        "compile",
        "-i", str(input_jsonl),
        "-o", str(parquet_dir if input_jsonl.is_dir() else parquet_dir / (input_jsonl.stem + ".parquet")),
        "--format", "sft",
        "--threads", str(threads),
        "--overwrite",
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"dataset_compiler compile failed with exit code {res.returncode}")

    # Ensure uniform struct fields across multi-shard Parquet directories so
    # Hugging Face `datasets.load_dataset('parquet')` never fails if one shard
    # has optional `tools`/`tool_calls`/`reasoning_content` and another does not.
    pq_files = [parquet_dir / (jf.stem + ".parquet") for jf in jsonl_files]
    _unify_parquet_sft_schemas(pq_files)

    print(f"[2/4] Running full-row dataset_compiler verify on all {len(jsonl_files)} shards...", flush=True)
    verified = []
    for jf in jsonl_files:
        pf = parquet_dir / (jf.stem + ".parquet")
        if not pf.exists():
            raise FileNotFoundError(f"Expected compiled Parquet missing: {pf}")
        exact_rows = count_nonempty_lines(jf)
        vcmd = [
            str(compiler),
            "verify",
            str(jf),
            str(pf),
            "--rows", str(exact_rows),
        ]
        vres = subprocess.run(vcmd, check=False)
        if vres.returncode != 0:
            raise RuntimeError(f"dataset_compiler full-row verify FAILED on {jf.name} ({exact_rows} rows)!")
        verified.append({"jsonl": jf.name, "parquet": pf.name, "exact_rows_verified": exact_rows})
    return verified


def _unify_parquet_sft_schemas(pq_files: list[Path]) -> None:
    """If shards have differing `conversations` struct fields, pad missing utf8 fields with nulls."""
    if len(pq_files) <= 1:
        return
    canonical_order = ["role", "content", "reasoning_content", "tools", "tool_calls"]
    shard_fields: list[list[str]] = []
    all_fields: set[str] = set()
    for pf in pq_files:
        schema = pq.ParquetFile(pf).schema_arrow
        if "conversations" not in schema.names:
            return
        conv_type = schema.field("conversations").type
        if not pa.types.is_list(conv_type) or not pa.types.is_struct(conv_type.value_type):
            return
        names = [f.name for f in conv_type.value_type]
        shard_fields.append(names)
        all_fields.update(names)

    target_order = [k for k in canonical_order if k in all_fields] + sorted(all_fields - set(canonical_order))
    if all(sf == target_order for sf in shard_fields):
        return

    target_struct = pa.struct([(name, pa.string()) for name in target_order])
    target_list = pa.list_(target_struct)

    for pf, sf in zip(pq_files, shard_fields):
        if sf == target_order:
            continue
        tbl = pq.read_table(pf)
        conv_col = tbl["conversations"].combine_chunks()
        struct_vals = conv_col.values
        n_vals = len(struct_vals)
        arrays = []
        for name in target_order:
            if name in sf:
                arrays.append(struct_vals.field(name))
            else:
                arrays.append(pa.nulls(n_vals, type=pa.string()))
        new_struct = pa.StructArray.from_arrays(arrays, fields=[pa.field(n, pa.string()) for n in target_order])
        new_list = pa.ListArray.from_arrays(conv_col.offsets, new_struct, type=target_list)
        col_idx = tbl.schema.get_field_index("conversations")
        tbl = tbl.set_column(col_idx, "conversations", new_list)
        pq.write_table(tbl, pf, compression="zstd")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit_arrow_stream_shards(
    shard_paths: list[Path],
    bos_id: list[int],
    empty_think_ids: list[int],
    think_open_id: int,
    think_close_id: int,
) -> dict:
    total_blocks = 0
    total_valid_tokens = 0
    total_supervised_tokens = 0
    max_docs_seen = 0
    min_block_width = 1 << 30
    max_block_width = 0
    supervised_empty_think = 0
    unsupervised_empty_think = 0
    answer_supervised_after_empty = 0
    nonempty_think_blocks = 0

    b_len = len(bos_id)
    et_len = len(empty_think_ids)

    for sp in shard_paths:
        with pa.memory_map(str(sp), "r") as mapped:
            tbl = ipc.open_stream(mapped).read_all()
        ids_col = tbl["input_ids"].to_pylist()
        mask_col = tbl["loss_mask"].to_pylist()
        segs_col = tbl["segment_lengths"].to_pylist()
        valid_col = tbl["valid_tokens"].to_pylist()
        width_col = tbl["block_length"].to_pylist()
        train_col = tbl["train_tokens"].to_pylist() if "train_tokens" in tbl.column_names else None

        for idx in range(tbl.num_rows):
            total_blocks += 1
            ids = ids_col[idx]
            mask = mask_col[idx]
            segs = segs_col[idx]
            valid = int(valid_col[idx])
            width = int(width_col[idx])
            total_valid_tokens += valid
            if train_col is not None:
                total_supervised_tokens += int(train_col[idx])
            else:
                total_supervised_tokens += sum(1 for m in mask[:valid] if m)
            max_docs_seen = max(max_docs_seen, len(segs))
            min_block_width = min(min_block_width, width)
            max_block_width = max(max_block_width, width)

            # Scan assistant prefixes within valid prefix
            i = 0
            limit = valid - b_len
            while i <= limit:
                if ids[i:i + b_len] == bos_id:
                    start = i + b_len
                    if start + et_len <= valid and ids[start:start + et_len] == empty_think_ids:
                        if any(mask[start:start + et_len]):
                            supervised_empty_think += 1
                        else:
                            unsupervised_empty_think += 1
                            if start + et_len < valid and mask[start + et_len]:
                                answer_supervised_after_empty += 1
                        i = start + et_len
                        continue
                    elif start < valid and ids[start] == think_open_id:
                        # Non-empty thinking block
                        nonempty_think_blocks += 1
                    i = start
                else:
                    i += 1

    return {
        "total_blocks": total_blocks,
        "total_valid_tokens": total_valid_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "supervised_ratio": total_supervised_tokens / max(1, total_valid_tokens),
        "min_block_width": min_block_width if total_blocks else 0,
        "max_block_width": max_block_width,
        "max_docs_per_block_seen": max_docs_seen,
        "supervised_empty_thinking_blocks": supervised_empty_think,
        "unsupervised_empty_thinking_blocks": unsupervised_empty_think,
        "answer_supervised_after_empty_think": answer_supervised_after_empty,
        "nonempty_thinking_blocks": nonempty_think_blocks,
    }


def load_teacher_logps_sidecar(path: Path) -> dict[str, tuple[int, int, list[float]]]:
    """Load `score_muse_offpolicy_logprobs.py` sidecar keyed by document `input_sha256`."""
    out: dict[str, tuple[int, int, list[float]]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") != "ok":
                continue
            sha = rec.get("input_sha256")
            lps = rec.get("teacher_logps")
            if isinstance(sha, str) and isinstance(lps, list):
                out[sha] = (int(rec["comp_start"]), int(rec["comp_len"]), [float(x) for x in lps])
    return out


def attach_teacher_logps_column(
    arrow_table: pa.Table,
    sidecar: dict[str, tuple[int, int, list[float]]],
) -> tuple[pa.Table, dict]:
    """Match packed SFT documents by cryptographic `input_sha256` and append `teacher_logps`."""
    ids_col = arrow_table["input_ids"].to_pylist()
    segs_col = arrow_table["segment_lengths"].to_pylist()
    width_col = arrow_table["block_length"].to_pylist()
    mask_col = arrow_table["loss_mask"].to_pylist()

    tlp_rows: list[np.ndarray] = []
    docs_total = 0
    docs_matched = 0
    sup_total = 0
    sup_calibrated = 0
    for ids, segs, width, mask in zip(ids_col, segs_col, width_col, mask_col):
        arr = np.full(int(width), 1.0, dtype=np.float16)  # +1.0 = missing sentinel (standard CE)
        off = 0
        for dlen in segs:
            dlen = int(dlen)
            docs_total += 1
            doc_ids = ids[off : off + dlen]
            doc_sha = hashlib.sha256(struct.pack(f"<{dlen}i", *doc_ids)).hexdigest()
            hit = sidecar.get(doc_sha)
            if hit is not None:
                comp_start, comp_len, lps = hit
                if comp_start >= 0 and comp_start + comp_len <= dlen and len(lps) == comp_len:
                    arr[off + comp_start : off + comp_start + comp_len] = np.asarray(lps, dtype=np.float16)
                    docs_matched += 1
            off += dlen
        for k in range(off):
            if mask[k]:
                sup_total += 1
                if float(arr[k]) <= 0.0:
                    sup_calibrated += 1
        tlp_rows.append(arr)

    tlp_arr = pa.array([r.tolist() for r in tlp_rows], type=pa.list_(pa.float16()))
    new_table = arrow_table.append_column("teacher_logps", tlp_arr)
    stats = {
        "sidecar_entries": len(sidecar),
        "docs_total": docs_total,
        "docs_matched": docs_matched,
        "doc_match_ratio": round(docs_matched / max(docs_total, 1), 4),
        "supervised_tokens_total": sup_total,
        "supervised_tokens_calibrated": sup_calibrated,
        "supervised_calibrated_ratio": round(sup_calibrated / max(sup_total, 1), 4),
    }
    return new_table, stats


def export_packed_sft_v2(
    sft_ds: SFTDataset,
    out_dir: Path,
    native_tok: NativeTokenizer,
    max_length: int,
    num_export_shards: int,
    source_tag: str,
    teacher_logps_sidecar: Path | None = None,
) -> tuple[list[dict], dict, dict | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale arrow shards if re-packing into an existing directory
    for stale in out_dir.glob("part-*.arrow"):
        stale.unlink()

    hf_ds = sft_ds.samples
    total_rows = len(hf_ds)
    if total_rows == 0:
        raise RuntimeError("Packed SFTDataset has 0 blocks!")

    shards = max(1, min(num_export_shards, total_rows))
    rows_per_shard = (total_rows + shards - 1) // shards
    file_entries = []
    shard_paths = []
    shard_hashes = []

    arrow_table = hf_ds.data.table  # zero-copy pyarrow Table backing HF Dataset
    required_cols = ["input_ids", "loss_mask", "segment_lengths", "valid_tokens", "train_tokens", "block_length"]
    present_cols = [c for c in required_cols if c in arrow_table.column_names]
    arrow_table = arrow_table.select(present_cols)

    tlp_stats: dict | None = None
    if teacher_logps_sidecar is not None:
        print(f"[4/4] Attaching teacher_logps from sidecar {teacher_logps_sidecar}...", flush=True)
        sidecar = load_teacher_logps_sidecar(teacher_logps_sidecar)
        arrow_table, tlp_stats = attach_teacher_logps_column(arrow_table, sidecar)
        print(f"[4/4] teacher_logps attached: {tlp_stats}", flush=True)

    for s in range(shards):
        start = s * rows_per_shard
        length = min(rows_per_shard, total_rows - start)
        if length <= 0:
            break
        sub = arrow_table.slice(start, length).combine_chunks()
        fname = f"part-{s:05d}.arrow"
        fpath = out_dir / fname
        with pa.OSFile(str(fpath), "wb") as sink:
            with ipc.new_stream(sink, sub.schema) as writer:
                writer.write_table(sub)
        fbytes = fpath.stat().st_size
        file_entries.append({"name": fname, "bytes": fbytes})
        shard_paths.append(fpath)
        shard_hashes.append({"name": fname, "rows": length, "bytes": fbytes, "sha256": sha256_file(fpath)})

    manifest = {
        "bucket_ranges": [
            {
                "start": 0,
                "end": total_rows,
                "max_length": max_length,
                "blocks": total_rows,
                "raw_samples": int(getattr(sft_ds, "raw_sample_count", total_rows)),
            }
        ],
        "full_raw_sample_count": int(getattr(sft_ds, "full_raw_sample_count", getattr(sft_ds, "raw_sample_count", total_rows))),
        "raw_sample_count": int(getattr(sft_ds, "raw_sample_count", total_rows)),
        "packing_mode": "fixed",
        "discarded_long_sample_count": int(getattr(sft_ds, "discarded_long_sample_count", 0)),
        "max_docs_per_block": int(getattr(sft_ds, "max_docs_per_block", 48) or 48),
        "files": file_entries,
        "identity": {
            "kind": "sft",
            "source": hashlib.sha256(source_tag.encode("utf-8")).hexdigest(),
            "options": hashlib.sha256(
                json.dumps(
                    {
                        "max_length": max_length,
                        "packing_mode": "fixed",
                        "max_docs_per_block": getattr(sft_ds, "max_docs_per_block", 48),
                        "empty_think_ratio": 1.0,
                        "mask_empty_think": True,
                        "add_system_ratio": 0.0,
                        "discard_overlength": True,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:16],
            "format": 2,
            "code": "v3_fixed_16k_frost48_masked_empty_think",
        },
        "native_tokenizer_namespace": native_tok.cache_namespace,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return shard_hashes, manifest, tlp_stats


def main() -> None:
    os.environ.setdefault("INSTINCT_DATA_CACHE_MAX_GB", "0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True, help="JSONL file or directory of shards")
    parser.add_argument("--parquet-dir", type=Path, required=True, help="Output directory for compiled Parquet shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for compact v2 Arrow IPC Stream cache")
    parser.add_argument("--tokenizer", type=Path, default=Path("model_v3"))
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--max-docs-per-block", type=int, default=48)
    parser.add_argument("--packing-batch-size", type=int, default=4096)
    parser.add_argument("--num-export-shards", type=int, default=16)
    parser.add_argument("--compiler-threads", type=int, default=16)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--skip-compile", action="store_true", help="Reuse already-verified Parquet directory")
    parser.add_argument("--allow-discarded-long", action="store_true", help="Do not fail if discarded_long_sample_count > 0")
    parser.add_argument("--teacher-logps-sidecar", type=Path, default=None, help="Optional JSONL sidecar from score_muse_offpolicy_logprobs.py to attach per-token FP16 teacher_logps")
    args = parser.parse_args()

    t0 = time.time()
    verified_shards: list[dict] = []
    if not args.skip_compile:
        compiler = find_dataset_compiler()
        verified_shards = compile_and_verify_parquet(
            compiler, args.input_jsonl, args.parquet_dir, args.compiler_threads
        )

    print(f"[3/4] Loading {args.tokenizer} tokenizer & packing fixed-{args.max_length} SFT cache...", flush=True)
    hf_tok = AutoTokenizer.from_pretrained(str(args.tokenizer))
    native_tok = NativeTokenizer(str(args.tokenizer))

    bos_id = hf_tok(f"{hf_tok.bos_token}assistant\n", add_special_tokens=False).input_ids
    eos_id = hf_tok(f"{hf_tok.eos_token}\n", add_special_tokens=False).input_ids
    empty_think_ids = hf_tok("<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
    think_open_id = hf_tok.convert_tokens_to_ids("<think>")
    think_close_id = hf_tok.convert_tokens_to_ids("</think>")

    assert bos_id == EXPECTED_V3_BOS, f"Unexpected model_v3 bos_id: {bos_id} != {EXPECTED_V3_BOS}"
    assert eos_id == EXPECTED_V3_EOS, f"Unexpected model_v3 eos_id: {eos_id} != {EXPECTED_V3_EOS}"
    assert empty_think_ids == EXPECTED_V3_EMPTY_THINK, (
        f"Unexpected model_v3 empty_think_ids: {empty_think_ids} != {EXPECTED_V3_EMPTY_THINK}"
    )

    sft_ds = SFTDataset(
        str(args.parquet_dir),
        hf_tok,
        max_length=args.max_length,
        packing=True,
        packing_mode="fixed",
        packing_batch_size=args.packing_batch_size,
        packing_num_proc=args.num_proc,
        empty_think_ratio=1.0,
        mask_empty_think=True,
        add_system_ratio=0.0,
        discard_overlength=True,
        max_docs_per_block=args.max_docs_per_block,
    )

    discarded = int(getattr(sft_ds, "discarded_long_sample_count", 0))
    if discarded > 0 and not args.allow_discarded_long:
        raise RuntimeError(
            f"discarded_long_sample_count={discarded} > 0! Fix upstream length caps or pass --allow-discarded-long."
        )

    print(f"[4/4] Exporting Arrow IPC Stream shards + auditing every packed block...", flush=True)
    shard_hashes, manifest, tlp_stats = export_packed_sft_v2(
        sft_ds,
        args.out_dir,
        native_tok,
        args.max_length,
        args.num_export_shards,
        str(args.parquet_dir.resolve()),
        teacher_logps_sidecar=args.teacher_logps_sidecar,
    )

    shard_paths = [args.out_dir / x["name"] for x in shard_hashes]
    audit = audit_arrow_stream_shards(
        shard_paths, bos_id, empty_think_ids, think_open_id, think_close_id
    )
    assert audit["supervised_empty_thinking_blocks"] == 0, (
        f"INVARIANT VIOLATION: supervised_empty_thinking_blocks={audit['supervised_empty_thinking_blocks']}"
    )
    assert audit["max_docs_per_block_seen"] <= args.max_docs_per_block, (
        f"INVARIANT VIOLATION: max_docs_per_block_seen={audit['max_docs_per_block_seen']} > {args.max_docs_per_block}"
    )
    assert audit["max_block_width"] == args.max_length, (
        f"INVARIANT VIOLATION: max_block_width={audit['max_block_width']} != {args.max_length}"
    )

    # Native PackedSFT round-trip validation
    packed = PackedSFT(args.out_dir, native_tok, max_length=args.max_length)
    assert len(packed) == audit["total_blocks"]
    sample_indices = [0] if len(packed) == 1 else [0, len(packed) - 1]
    batch_out = packed.batch(sample_indices)
    ids_b, labels_b, segs_b = batch_out[:3]
    assert ids_b.shape == (len(sample_indices), args.max_length)
    assert labels_b.shape == (len(sample_indices), args.max_length)
    assert segs_b.shape == (len(sample_indices), args.max_length)
    if args.teacher_logps_sidecar is not None:
        assert packed.has_teacher_logps and len(batch_out) == 4
        assert batch_out[3].shape == (len(sample_indices), args.max_length)

    report = {
        "tool": "pack_v3_sft_16k",
        "elapsed_sec": round(time.time() - t0, 2),
        "tokenizer": str(args.tokenizer.resolve()),
        "native_tokenizer_namespace": native_tok.cache_namespace,
        "token_ids": {
            "bos_id": bos_id,
            "eos_id": eos_id,
            "empty_think_ids": empty_think_ids,
        },
        "discarded_long_sample_count": discarded,
        "parquet_verified": verified_shards,
        "audit": audit,
        "teacher_logps_stats": tlp_stats,
        "packed_sft_fingerprint": packed.fingerprint,
        "shards": shard_hashes,
    }
    rep_path = args.out_dir / "packing.report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["audit"], indent=2), flush=True)
    print(f"[pack-done] wrote {rep_path} ({report['elapsed_sec']}s, blocks={audit['total_blocks']}, valid_tok={audit['total_valid_tokens']/1e6:.2f}M)", flush=True)


if __name__ == "__main__":
    main()

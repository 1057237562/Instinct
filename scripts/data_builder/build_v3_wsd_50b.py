#!/usr/bin/env python3
"""Resumable end-to-end orchestrator for building the Instinct V3 50B WSD corpus.

Outputs (under dataset/):
  - dataset/pretrain_v3_wsd_stable_40b.parquet  (40.0B V3 tokens, aligned 1GiB row groups)
  - dataset/pretrain_v3_wsd_decay_10b.parquet   (10.0B V3 tokens, aligned 1GiB row groups)
  - Matching .report.json, .parquet.report.json, and pretrain_v3_wsd_50b.summary.json

All CPU/I/O-intensive parsing, V3 tokenization, 13-gram holdout decontamination,
identity filtering, global deduplication, 128-bit external shuffling, and Parquet
compilation execute in multithreaded Rust (v3_wsd_builder + dataset_compiler).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "dataset/v3_wsd_50b"
PLAN_PATH = WORK / "plan.json"
RAW_DIR = WORK / "raw"
CLEAN_DIR = WORK / "clean"
STAGING_DIR = WORK / "staging"
PAUSE_FILE = WORK / ".pause_request"

V3_BUILDER_EXE = ROOT / "scripts/data_builder/v3_wsd_builder/target/release/v3_wsd_builder.exe"
COMPILER_EXE = ROOT / "dataset_compiler/target/release/dataset_compiler.exe"
USER_AGENT = "Instinct-V3-WSD-Builder/1.0"


LOG_PATH = WORK / "build.log"


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def slug(comp_id: str) -> str:
    return comp_id.replace(":", "__")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb", buffering=8 * 1024 * 1024) as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pause() -> None:
    if PAUSE_FILE.exists():
        raise SystemExit(
            f"[PAUSED] Found {PAUSE_FILE}. All completed shards are saved; delete the file and re-run to resume."
        )


def download_shard_resumable(
    repo: str,
    revision: str,
    upstream_path: str,
    expected_size: int,
    expected_sha256: str,
    dest: Path,
    endpoints: list[str],
    timeout: int = 120,
    retries: int = 8,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_size:
        if not expected_sha256 or sha256_file(dest) == expected_sha256:
            return dest
        log(f"[warn] SHA/size mismatch on existing {dest.name}, re-downloading")
        dest.unlink(missing_ok=True)

    part = Path(str(dest) + ".part")
    encoded_path = quote(upstream_path, safe="/")
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        check_pause()
        for ep in endpoints:
            url = f"{ep}/datasets/{repo}/resolve/{revision}/{encoded_path}"
            existing = part.stat().st_size if part.exists() else 0
            if existing > expected_size:
                part.unlink(missing_ok=True)
                existing = 0
            headers = {"User-Agent": USER_AGENT}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            try:
                req = Request(url, headers=headers)
                with urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    if existing > 0 and status == 200:
                        # Server ignored Range; restart from 0
                        existing = 0
                        mode = "wb"
                    else:
                        mode = "ab" if existing > 0 else "wb"
                    with part.open(mode, buffering=4 * 1024 * 1024) as out_f:
                        while True:
                            chunk = resp.read(2 * 1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                got_size = part.stat().st_size
                if expected_size > 0 and got_size != expected_size:
                    raise IOError(f"Incomplete download {dest.name}: {got_size} != {expected_size}")
                if expected_sha256:
                    got_sha = sha256_file(part)
                    if got_sha != expected_sha256:
                        part.unlink(missing_ok=True)
                        raise IOError(f"SHA256 mismatch on {dest.name}: {got_sha} != {expected_sha256}")
                os.replace(part, dest)
                return dest
            except Exception as exc:
                last_err = exc
                log(f"[dl-retry {attempt}/{retries}] {dest.name} @ {ep}: {type(exc).__name__}: {str(exc)[:180]}")
        if attempt < retries:
            time.sleep(min(20, 2 * attempt))
    raise RuntimeError(f"Failed to download {repo}/{upstream_path}: {last_err}")


def load_component_progress(comp: dict) -> tuple[dict[str, dict], int]:
    cdir = CLEAN_DIR / slug(comp["id"])
    done: dict[str, dict] = {}
    total_tokens = 0
    if not cdir.exists():
        return done, 0
    for sf in sorted(cdir.glob("*.stats.json")):
        try:
            st = json.loads(sf.read_text(encoding="utf-8"))
            zst = Path(st["output_zst"])
            if zst.exists() and zst.stat().st_size > 0:
                done[st["upstream_path"]] = st
                total_tokens += int(st["kept_tokens"])
        except Exception:
            continue
    return done, total_tokens


def run_cmd(cmd: list[str], desc: str) -> None:
    log(f"[run] {desc}: {' '.join(cmd)}")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{desc} failed with exit code {rc}")


def acquire_stage(
    plan: dict,
    stage: str,
    effective_quotas: dict[str, int],
    endpoints: list[str],
    dl_workers: int,
    rust_threads: int,
    headroom: float,
    delete_raw: bool,
    dry_run: bool,
) -> dict[str, list[Path]]:
    comps = [c for c in plan["components"] if c["stage"] == stage]
    selected_zsts: dict[str, list[Path]] = {}

    for comp in comps:
        cid = comp["id"]
        quota = effective_quotas[cid]
        target_with_headroom = int(quota * headroom)
        done_map, collected = load_component_progress(comp)
        log(
            f"[stage:{stage}] Component {cid:22s} | collected={collected/1e9:.4f}B / "
            f"quota={quota/1e9:.4f}B (target={target_with_headroom/1e9:.4f}B, done_shards={len(done_map)}/{len(comp['shards'])})"
        )

        if dry_run:
            selected_zsts[cid] = [Path(done_map[s["path"]]["output_zst"]) for s in comp["shards"] if s["path"] in done_map]
            continue

        remaining_shards = [s for s in comp["shards"] if s["path"] not in done_map]
        cursor = 0
        wave_idx = 0

        while collected < target_with_headroom and cursor < len(remaining_shards):
            check_pause()
            # Estimate how many shards to fetch in this wave (bounded 1..dl_workers)
            deficit = target_with_headroom - collected
            if len(done_map) > 0:
                avg_tok = max(1, collected // len(done_map))
                need_shards = max(1, (deficit + avg_tok - 1) // avg_tok)
                wave_n = min(dl_workers, need_shards, len(remaining_shards) - cursor)
            else:
                # Start conservatively (1-2 shards for small quotas, up to dl_workers for large quotas)
                wave_n = min(dl_workers, 2 if quota < 500_000_000 else dl_workers, len(remaining_shards) - cursor)

            wave = remaining_shards[cursor : cursor + wave_n]
            cursor += wave_n
            wave_idx += 1
            wave_gb = sum(s["size"] for s in wave) / 1e9
            log(f"  [wave {wave_idx}] {cid}: downloading {len(wave)} shard(s) ({wave_gb:.2f} GB)...")

            raw_paths: list[tuple[dict, Path]] = []
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futs = {}
                for s in wave:
                    raw_p = RAW_DIR / slug(cid) / Path(s["path"]).name
                    fut = pool.submit(
                        download_shard_resumable,
                        comp["repo"],
                        comp["revision"],
                        s["path"],
                        int(s["size"]),
                        str(s.get("sha256") or ""),
                        raw_p,
                        endpoints,
                    )
                    futs[fut] = (s, raw_p)
                for fut in as_completed(futs):
                    s, raw_p = futs[fut]
                    fut.result()
                    raw_paths.append((s, raw_p))

            # Build Rust process-batch job manifest
            jobs = []
            cdir = CLEAN_DIR / slug(cid)
            cdir.mkdir(parents=True, exist_ok=True)
            for s, raw_p in raw_paths:
                stem = raw_p.name.replace(".parquet", "").replace(".json.gz", "").replace(".jsonl", "")
                jobs.append({
                    "input_path": str(raw_p),
                    "output_zst": str(cdir / f"{stem}.jsonl.zst"),
                    "stats_json": str(cdir / f"{stem}.stats.json"),
                    "component_id": cid,
                    "stage": comp["stage"],
                    "domain": comp["domain"],
                    "adapter": comp["adapter"],
                    "lang": comp["lang"],
                    "repo": comp["repo"],
                    "revision": comp["revision"],
                    "upstream_path": s["path"],
                    "license": comp["license"],
                    "min_tokens": int(comp["min_tokens"]),
                    "max_tokens": int(plan["max_tokens"]),
                    "min_quality": float(comp["min_quality"]),
                })

            batch_file = WORK / f"_batch_{slug(cid)}_{wave_idx}.json"
            batch_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
            run_cmd(
                [
                    str(V3_BUILDER_EXE),
                    "--threads",
                    str(rust_threads),
                    "process-batch",
                    "--jobs-json",
                    str(batch_file),
                    "--tokenizer",
                    str(ROOT / plan["tokenizer_path"]),
                    "--holdouts",
                    str(ROOT / plan["holdouts_path"]),
                ],
                f"Rust process-batch {cid} wave {wave_idx}",
            )
            batch_file.unlink(missing_ok=True)

            # Update progress & optionally delete raw files after verified clean output
            for s, raw_p in raw_paths:
                stem = raw_p.name.replace(".parquet", "").replace(".json.gz", "").replace(".jsonl", "")
                sf = cdir / f"{stem}.stats.json"
                st = json.loads(sf.read_text(encoding="utf-8"))
                done_map[s["path"]] = st
                collected += int(st["kept_tokens"])
                if delete_raw and Path(st["output_zst"]).exists():
                    raw_p.unlink(missing_ok=True)

            log(f"  [progress] {cid}: {collected/1e9:.4f}B / {quota/1e9:.4f}B V3 tokens ({100.0*collected/max(quota,1):.1f}%)")

        # Handle overflow rollover if upstream pool exhausted below quota
        if collected < quota:
            shortfall = quota - collected
            overflow_id = comp.get("overflow_to")
            if overflow_id and overflow_id in effective_quotas:
                log(
                    f"[overflow] {cid} exhausted all {len(comp['shards'])} shards at {collected/1e9:.4f}B "
                    f"(shortfall {shortfall/1e9:.4f}B) -> rolling shortfall into {overflow_id}"
                )
                effective_quotas[cid] = collected
                effective_quotas[overflow_id] += shortfall
            else:
                raise RuntimeError(
                    f"Component {cid} exhausted all {len(comp['shards'])} shards with {collected:,} < {quota:,} tokens and no overflow target!"
                )

        # Preserve deterministic shard order for assembly
        selected_zsts[cid] = [
            Path(done_map[s["path"]]["output_zst"])
            for s in comp["shards"]
            if s["path"] in done_map
        ]

    return selected_zsts


def assemble_and_compile_stage(
    plan: dict,
    stage: str,
    effective_quotas: dict[str, int],
    selected_zsts: dict[str, list[Path]],
    rust_threads: int,
    sort_concurrency: int,
    export_fp128: Path | None,
    exclude_fp128: Path | None,
    keep_jsonl: bool,
) -> dict:
    st_cfg = plan["stages"][stage]
    out_jsonl = ROOT / st_cfg["output_jsonl"]
    out_parquet = ROOT / st_cfg["output_parquet"]
    report_json = out_parquet.with_suffix(".report.json")
    verify_flag = WORK / f"{stage}.verified.json"

    if out_parquet.exists() and verify_flag.exists():
        log(f"[skip] Stage {stage} already compiled and verified: {out_parquet}")
        return json.loads(report_json.read_text(encoding="utf-8"))

    if not out_jsonl.exists() or not report_json.exists():
        comps_manifest = []
        for comp in plan["components"]:
            if comp["stage"] != stage:
                continue
            cid = comp["id"]
            comps_manifest.append({
                "component_id": cid,
                "domain": comp["domain"],
                "quota": int(effective_quotas[cid]),
                "shard_zsts": [str(p) for p in selected_zsts[cid]],
            })
        manifest = {
            "stage_name": f"pretrain_v3_wsd_{stage}",
            "seed": int(st_cfg["shuffle_seed"]),
            "output_jsonl": str(out_jsonl),
            "bucket_dir": str(STAGING_DIR / f"buckets_{stage}"),
            "report_json": str(report_json),
            "export_fp128": str(export_fp128) if export_fp128 else None,
            "exclude_fp128": str(exclude_fp128) if exclude_fp128 else None,
            "sort_concurrency": sort_concurrency,
            "components": comps_manifest,
        }
        manifest_path = STAGING_DIR / f"assemble_{stage}.manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        run_cmd(
            [
                str(V3_BUILDER_EXE),
                "--threads",
                str(rust_threads),
                "assemble",
                "--manifest",
                str(manifest_path),
            ],
            f"Rust global dedup + 128-bit shuffle ({stage})",
        )

    # Compile to aligned 1GiB Parquet using existing dataset_compiler
    run_cmd(
        [
            str(COMPILER_EXE),
            "compile",
            "-i",
            str(out_jsonl),
            "-o",
            str(out_parquet),
            "--format",
            "pretrain",
            "--align-chunk-bytes",
            "1GiB",
            "--threads",
            str(min(16, rust_threads)),
            "--overwrite",
        ],
        f"dataset_compiler compile ({stage})",
    )

    # Independent verification (total row count + 10,000-row value audit)
    run_cmd(
        [
            str(COMPILER_EXE),
            "verify",
            str(out_jsonl),
            str(out_parquet),
            "--rows",
            "10000",
        ],
        f"dataset_compiler verify ({stage})",
    )

    verify_flag.write_text(
        json.dumps(
            {
                "stage": stage,
                "parquet": str(out_parquet),
                "verified_rows_sampled": 10000,
                "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if not keep_jsonl and out_jsonl.exists():
        log(f"[cleanup] Removing intermediate uncompressed JSONL {out_jsonl} (Parquet verified)")
        out_jsonl.unlink()

    return json.loads(report_json.read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["both", "decay", "stable"], default="both")
    p.add_argument("--download-workers", type=int, default=4, help="Concurrent HTTP shard downloads per wave")
    p.add_argument("--rust-threads", type=int, default=24, help="Rayon threads for v3_wsd_builder")
    p.add_argument("--sort-concurrency", type=int, default=4, help="Parallel 64-bucket in-memory sorts (keep <=4 for 50GB RAM)")
    p.add_argument("--headroom", type=float, default=1.03, help="Collection safety margin over quota for cross-shard dedup")
    p.add_argument("--delete-raw-after-clean", action="store_true", help="Delete raw downloaded shard after verified .jsonl.zst creation")
    p.add_argument("--keep-jsonl", action="store_true", help="Keep intermediate uncompressed .jsonl after Parquet verification")
    p.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    p.add_argument("--dry-run", action="store_true", help="Run preflight & print current progress without downloading")
    args = p.parse_args()

    for req_p in (PLAN_PATH, V3_BUILDER_EXE, COMPILER_EXE, ROOT / "model_v3/tokenizer.json"):
        if not req_p.exists():
            raise FileNotFoundError(f"Required asset missing: {req_p}")

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    log(f"Instinct V3 50B WSD Builder | Free disk: {free_gb:.1f} GB | rust_threads={args.rust_threads} | dl_workers={args.download_workers}")
    if free_gb < 350 and not args.dry_run:
        log("[WARNING] Less than 350 GB free disk space; ensure --delete-raw-after-clean is enabled.")

    # Preflight: 100% recall check on all 2,916 benchmark holdouts
    run_cmd(
        [
            str(V3_BUILDER_EXE),
            "self-test-holdouts",
            "--holdouts",
            str(ROOT / plan["holdouts_path"]),
        ],
        "Holdout 13-gram self-test (LCB v6 + HE+ + MBPP+ + GSM8K)",
    )

    endpoints = list(dict.fromkeys([
        args.hf_endpoint.rstrip("/"),
        "https://hf-mirror.com",
        "https://huggingface.co",
    ]))

    effective_quotas = {c["id"]: int(c["quota"]) for c in plan["components"]}
    decay_fp = STAGING_DIR / "decay_fp128.bin"
    reports = {}

    # Always process Decay (10B) before Stable (40B) when running 'both' so decay_fp128.bin
    # guarantees 0 cross-stage duplicates during Stable assembly.
    stages_to_run = ["decay", "stable"] if args.stage == "both" else [args.stage]

    for stage in stages_to_run:
        log(f"================ STAGE: {stage.upper()} ================")
        zsts = acquire_stage(
            plan=plan,
            stage=stage,
            effective_quotas=effective_quotas,
            endpoints=endpoints,
            dl_workers=args.download_workers,
            rust_threads=args.rust_threads,
            headroom=args.headroom,
            delete_raw=args.delete_raw_after_clean,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            continue
        rep = assemble_and_compile_stage(
            plan=plan,
            stage=stage,
            effective_quotas=effective_quotas,
            selected_zsts=zsts,
            rust_threads=args.rust_threads,
            sort_concurrency=args.sort_concurrency,
            export_fp128=decay_fp if stage == "decay" else None,
            exclude_fp128=decay_fp if stage == "stable" and decay_fp.exists() else None,
            keep_jsonl=args.keep_jsonl,
        )
        reports[stage] = rep

    if not args.dry_run and reports:
        summary_path = ROOT / "dataset/pretrain_v3_wsd_50b.summary.json"
        summary = {
            "name": "instinct_v3_wsd_50b",
            "tokenizer": plan["tokenizer_path"],
            "max_tokens": plan["max_tokens"],
            "holdouts": plan["holdouts_path"],
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stages": reports,
            "total_tokens": sum(int(r["total_tokens"]) for r in reports.values()),
            "total_rows": sum(int(r["total_rows"]) for r in reports.values()),
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log(f"[ALL DONE] Summary written to {summary_path} | Total V3 tokens: {summary['total_tokens']/1e9:.4f}B")


if __name__ == "__main__":
    main()

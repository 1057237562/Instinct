#!/usr/bin/env python3
"""Resumable Rust-powered orchestrator for Instinct V3 Block 1 (3.0B Forensic CPT).

Executes `dataset/v3_wsd_50b/plan_cpt_algo_3b.json` using the repository's existing
multithreaded Rust `v3_wsd_builder` + `dataset_compiler` + `pack_xz_shards.py`:

  1. `--local-only`: Immediately processes all on-disk local CPT components
     (`commitpackft_py`, `cf_editorials_py`, `kodcode_typed_py`, `numinamath_valid_yes`)
     with ZERO network traffic.
  2. `--fetch-remote`: Fetches only the exact untouched shards needed (with 1.35x token
     headroom) from HF (`wikimedia/wikipedia`, `HuggingFaceTB/smollm-corpus/cosmopedia-v2`,
     and untouched catalog shards for `ocr2`, `ultradata_l3:py`, `ultradata_math_l3`,
     `finemath_4plus`, `fineweb_edu_en`, `chinese_fineweb_edu`), runs `v3_wsd_builder
     process-batch`, and removes raw shards once verified `.jsonl.zst` outputs exist.
  3. `--assemble`: Calls `v3_wsd_builder assemble` with `exclude_fp128.bin`
     (`stable_fp128 + decay_fp128`), compiles Parquet via Rust `dataset_compiler` + full-row
     `verify`, and packs 16K `.bin.xz` shards via `scripts/pack_xz_shards.py`.

Run from the repository root::

    python scripts/data_builder/build_v3_cpt_algo_3b.py --local-only
    python scripts/data_builder/build_v3_cpt_algo_3b.py --fetch-remote --workers 4
    python scripts/data_builder/build_v3_cpt_algo_3b.py --assemble
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_builder.build_v3_wsd_50b import (
    WaveSpeedMeter,
    download_wave_work_queue,
)
from scripts.data_builder.fetch_v3_sft_sources import (
    DEFAULT_ENDPOINT,
    fetch_tree_files,
    get_hf_token,
)

PLAN_PATH = ROOT / "dataset/v3_wsd_50b/plan_cpt_algo_3b.json"
CPT_WORK = ROOT / "dataset/v3_wsd_50b/cpt_algo_3b"
V3_BUILDER_EXE = ROOT / "scripts/data_builder/v3_wsd_builder/target/release/v3_wsd_builder.exe"
COMPILER_EXE = ROOT / "dataset_compiler/target/release/dataset_compiler.exe"


def _cid_dir(cid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", cid)


def _adapter_for_comp(comp: dict) -> str:
    if comp.get("adapter"):
        return str(comp["adapter"])
    src = comp["source"]
    if src == "commitpackft_python":
        return "commitpackft_py"
    if src == "cf_cots_editorials_py":
        return "codeforces_cots"
    if src == "kodcode_sft_4o":
        return "kodcode_4o"
    if src == "numinamath_1.5":
        return "numinamath_valid"
    if src in ("wikimedia_wikipedia_en", "smollm_cosmopedia_v2"):
        return "fineweb_en"
    raise ValueError(f"Cannot infer v3_wsd_builder adapter for component {comp['id']} ({src})")


def _lang_for_comp(comp: dict) -> str:
    dom = comp.get("domain", "")
    if "zh" in dom:
        return "zh"
    if "code" in dom:
        return "py"
    return "en"


def _run_process_batch(jobs: list[dict], plan: dict, threads: int) -> None:
    if not jobs:
        return
    jobs_file = CPT_WORK / "staging/_batch_jobs.json"
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    jobs_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    cmd = [
        str(V3_BUILDER_EXE),
        "--threads", str(threads),
        "process-batch",
        "--jobs-json", str(jobs_file),
        "--tokenizer", str(ROOT / plan["tokenizer_path"]),
        "--holdouts", str(ROOT / plan["holdouts_path"]),
        "--ocr-questions", str(ROOT / plan["ocr_questions_path"]),
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"v3_wsd_builder process-batch failed with code {res.returncode}")


def _clean_tokens_for_comp(comp: dict) -> tuple[int, list[Path]]:
    cdir = CPT_WORK / "clean" / _cid_dir(comp["id"])
    if not cdir.exists():
        return 0, []
    total_toks = 0
    zsts: list[Path] = []
    for sp in sorted(cdir.glob("*.stats.json")):
        zp = sp.with_name(sp.name[: -len(".stats.json")] + ".jsonl.zst")
        if zp.exists():
            st = json.loads(sp.read_text(encoding="utf-8"))
            total_toks += int(st.get("kept_tokens", 0))
            zsts.append(zp)
    return total_toks, zsts


def run_local_components(plan: dict, threads: int) -> None:
    jobs: list[dict] = []
    for comp in plan["components"]:
        if comp["source_kind"] not in ("local_jsonl", "local_parquet_dir"):
            continue
        loc = ROOT / comp["local_path"]
        files = [loc] if loc.is_file() else sorted(loc.glob("*.parquet"))
        cdir = CPT_WORK / "clean" / _cid_dir(comp["id"])
        adapter = _adapter_for_comp(comp)
        lang = _lang_for_comp(comp)
        for fp in files:
            stem = fp.stem
            out_zst = cdir / f"{stem}.jsonl.zst"
            stats_json = cdir / f"{stem}.stats.json"
            if out_zst.exists() and stats_json.exists():
                continue
            job = {
                "input_path": str(fp.resolve()),
                "output_zst": str(out_zst.resolve()),
                "stats_json": str(stats_json.resolve()),
                "component_id": comp["id"],
                "stage": "cpt_algo_3b",
                "domain": comp["domain"],
                "adapter": adapter,
                "lang": lang,
                "repo": comp.get("repo", "local"),
                "revision": comp.get("revision", "local"),
                "upstream_path": fp.name,
                "license": comp["license"],
                "min_tokens": int(comp.get("min_tokens", 64)),
                "max_tokens": int(comp.get("max_tokens", 4096)),
                "min_quality": float(comp.get("min_quality", 0.0)),
            }
            if comp.get("cot_loop_threshold") is not None:
                job["cot_loop_global_threshold"] = float(comp["cot_loop_threshold"])
            jobs.append(job)

    if not jobs:
        print("[cpt-local] all local CPT components already processed!", flush=True)
    else:
        print(f"[cpt-local] processing {len(jobs)} local CPT files via v3_wsd_builder...", flush=True)
        _run_process_batch(jobs, plan, threads)

    for comp in plan["components"]:
        if comp["source_kind"] in ("local_jsonl", "local_parquet_dir"):
            toks, zsts = _clean_tokens_for_comp(comp)
            print(
                f"  {comp['id']:30s} kept={toks/1e6:6.2f}M / quota={comp['quota']/1e6:6.1f}M ({len(zsts)} clean shards)",
                flush=True,
            )


def run_remote_components(
    plan: dict,
    *,
    endpoint: str,
    workers: int,
    threads: int,
    headroom: float,
    keep_raw: bool,
) -> None:
    token = get_hf_token()
    # Account for local-component shortfall overflow before determining remote fetch targets
    eff_quotas: dict[str, int] = {c["id"]: int(c["quota"]) for c in plan["components"]}
    for c in plan["components"]:
        if c["source_kind"] in ("local_jsonl", "local_parquet_dir"):
            avail, _ = _clean_tokens_for_comp(c)
            if avail < eff_quotas[c["id"]] and c.get("overflow_to") in eff_quotas:
                shortfall = eff_quotas[c["id"]] - avail
                eff_quotas[c["id"]] = avail
                eff_quotas[c["overflow_to"]] += shortfall
                print(
                    f"[cpt-remote] local overflow {c['id']} -> {c['overflow_to']} (+{shortfall/1e6:.1f}M -> "
                    f"effective quota {eff_quotas[c['overflow_to']]/1e6:.1f}M)",
                    flush=True,
                )

    for comp in plan["components"]:
        kind = comp["source_kind"]
        if kind in ("local_jsonl", "local_parquet_dir"):
            continue
        target_need = int(eff_quotas[comp["id"]] * headroom)
        have_toks, _ = _clean_tokens_for_comp(comp)
        if have_toks >= target_need:
            print(
                f"[cpt-remote] {comp['id']} already satisfied: {have_toks/1e6:.1f}M >= {target_need/1e6:.1f}M",
                flush=True,
            )
            continue

        # Resolve shard list (pinned HF tree for hf_pinned, or pre-planned untouched list for catalog)
        if kind == "hf_pinned":
            tree = fetch_tree_files(endpoint, comp["repo"], comp["revision"], comp.get("subpath", ""), token)
            shards = sorted(
                [m for m in tree.values() if m["path"].endswith(".parquet")],
                key=lambda x: x["path"],
            )
        else:
            shards = list(comp.get("shards", []))

        cdir = CPT_WORK / "clean" / _cid_dir(comp["id"])
        rdir = CPT_WORK / "raw" / _cid_dir(comp["id"])
        adapter = _adapter_for_comp(comp)
        lang = _lang_for_comp(comp)

        idx = 0
        while have_toks < target_need and idx < len(shards):
            # Estimate how many shards we actually need for the remaining token gap
            # so we don't over-download 2.3 GB FineWeb or 1.2 GB Cosmopedia shards.
            rem_toks = max(1, target_need - have_toks)
            next_sz = max(50_000_000, int(shards[idx].get("size", 300_000_000)))
            if comp["id"] == "cpt:anchor:long_non_cot_16k":
                tok_per_byte = 0.04
            elif comp["id"] in ("cpt:algo:ocr1_concise_py", "cpt:algo:ocr2_concise_py"):
                tok_per_byte = 0.14
            elif comp["id"] == "cpt:exec:py_trace_and_unittest":
                tok_per_byte = 0.25
            elif comp["id"] == "cpt:algo:megamath_code":
                tok_per_byte = 0.20
            else:
                tok_per_byte = 0.50
            est_toks_per_shard = max(12_000_000, int(next_sz * tok_per_byte))
            est_needed = max(1, (rem_toks + est_toks_per_shard - 1) // est_toks_per_shard)
            wave_size = max(1, min(workers, est_needed))
            wave = []
            while len(wave) < wave_size and idx < len(shards):
                sh = shards[idx]
                idx += 1
                safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", sh["path"]).strip("_")
                if safe_stem.endswith(".parquet"):
                    safe_stem = safe_stem[: -len(".parquet")]
                out_zst = cdir / f"{safe_stem}.jsonl.zst"
                stats_json = cdir / f"{safe_stem}.stats.json"
                if out_zst.exists() and stats_json.exists():
                    continue
                wave.append((sh, rdir / Path(sh["path"]).name, out_zst, stats_json))
            if not wave:
                break

            endpoints = [endpoint.rstrip("/")]
            if "huggingface.co" not in endpoints[0]:
                endpoints.append("https://huggingface.co")
            dl_items = [
                (
                    comp["repo"],
                    comp["revision"],
                    sh["path"],
                    int(sh.get("size", 0)),
                    str(sh.get("sha256") or ""),
                    raw_p,
                )
                for sh, raw_p, _, _ in wave
            ]
            wave_bytes = sum(it[3] for it in dl_items)
            dl_conns = max(8, workers * 6)
            print(
                f"[cpt-remote] {comp['id']}: fetching wave of {len(wave)} shards ({wave_bytes/1e9:.2f} GB, "
                f"{dl_conns} range conns; have {have_toks/1e6:.1f}M / need {target_need/1e6:.1f}M)...",
                flush=True,
            )
            meter = WaveSpeedMeter(comp["id"], len(dl_items), wave_bytes, interval=10.0)
            meter.start()
            try:
                download_wave_work_queue(
                    dl_items,
                    endpoints=endpoints,
                    dl_workers=dl_conns,
                    meter=meter,
                    piece_size=16 * 1024 * 1024,
                    timeout=120,
                    retries=8,
                )
                meter.finish(ok=True)
            except BaseException:
                meter.finish(ok=False)
                raise

            jobs = []
            for sh, raw_p, out_zst, stats_json in wave:
                job = {
                    "input_path": str(raw_p.resolve()),
                    "output_zst": str(out_zst.resolve()),
                    "stats_json": str(stats_json.resolve()),
                    "component_id": comp["id"],
                    "stage": "cpt_algo_3b",
                    "domain": comp["domain"],
                    "adapter": adapter,
                    "lang": lang,
                    "repo": comp["repo"],
                    "revision": comp["revision"],
                    "upstream_path": sh["path"],
                    "license": comp["license"],
                    "min_tokens": int(comp.get("min_tokens", 64)),
                    "max_tokens": int(comp.get("max_tokens", 4096)),
                    "min_quality": float(comp.get("min_quality", 0.0)),
                }
                if comp.get("cot_loop_threshold") is not None:
                    job["cot_loop_global_threshold"] = float(comp["cot_loop_threshold"])
                jobs.append(job)

            _run_process_batch(jobs, plan, threads)
            if not keep_raw:
                for _, raw_p, out_zst, stats_json in wave:
                    if out_zst.exists() and stats_json.exists():
                        raw_p.unlink(missing_ok=True)
            have_toks, _ = _clean_tokens_for_comp(comp)
            print(f"[cpt-remote] {comp['id']} progress: {have_toks/1e6:.2f}M / {target_need/1e6:.2f}M", flush=True)

        # If this remote pool exhausted its untouched shards below quota, roll shortfall to overflow_to
        if have_toks < eff_quotas[comp["id"]] and comp.get("overflow_to") in eff_quotas:
            shortfall = eff_quotas[comp["id"]] - have_toks
            eff_quotas[comp["id"]] = have_toks
            eff_quotas[comp["overflow_to"]] += shortfall
            print(
                f"[cpt-remote] remote overflow {comp['id']} ({have_toks/1e6:.1f}M) -> "
                f"{comp['overflow_to']} (+{shortfall/1e6:.1f}M -> effective quota "
                f"{eff_quotas[comp['overflow_to']]/1e6:.1f}M)",
                flush=True,
            )


def run_assemble(plan: dict, threads: int, pack_xz: bool) -> None:
    # Build assemble manifest with automatic overflow reassignment if a bounded local pool fell short
    comp_map = {c["id"]: dict(c) for c in plan["components"]}
    eff_quotas: dict[str, int] = {c["id"]: int(c["quota"]) for c in plan["components"]}
    comp_zsts: dict[str, list[str]] = {}
    comp_avail: dict[str, int] = {}

    for c in plan["components"]:
        toks, zsts = _clean_tokens_for_comp(c)
        comp_avail[c["id"]] = toks
        comp_zsts[c["id"]] = [str(z.resolve()) for z in zsts]

    # Multi-hop overflow reassignment (respecting a 3% cross-stage exclude_fp128 headroom on tight pools)
    extra_fallback = {
        "cpt:algo:ocr2_concise_py": ["cpt:algo:ocr1_concise_py", "cpt:exec:py_trace_and_unittest"],
        "cpt:anchor:long_non_cot_16k": ["cpt:anchor:ultradata_l3_py"],
    }
    for _pass in range(3):
        changed = False
        for c in plan["components"]:
            cid = c["id"]
            q = eff_quotas[cid]
            avail = comp_avail[cid]
            if avail < q:
                shortfall = q - avail
                eff_quotas[cid] = avail
                targets = []
                if cid in extra_fallback:
                    targets.extend(extra_fallback[cid])
                if c.get("overflow_to") and c["overflow_to"] not in targets:
                    targets.append(c["overflow_to"])
                rem = shortfall
                for tgt in targets:
                    if rem <= 0 or tgt not in eff_quotas:
                        continue
                    headroom_cap = max(eff_quotas[tgt], int(comp_avail[tgt] * 0.97))
                    room = max(0, headroom_cap - eff_quotas[tgt])
                    give = min(rem, room) if len(targets) > 1 else rem
                    if give > 0:
                        eff_quotas[tgt] += give
                        rem -= give
                        changed = True
                        print(
                            f"[cpt-assemble] overflow {cid} ({avail/1e6:.1f}M < {q/1e6:.1f}M) -> "
                            f"{tgt} (+{give/1e6:.1f}M -> {eff_quotas[tgt]/1e6:.1f}M)",
                            flush=True,
                        )
                if rem > 0 and targets and targets[-1] in eff_quotas:
                    eff_quotas[targets[-1]] += rem
                    changed = True
        if not changed:
            break

    manifest_comps = []
    for c in plan["components"]:
        cid = c["id"]
        if eff_quotas[cid] <= 0 or not comp_zsts[cid]:
            continue
        manifest_comps.append({
            "component_id": cid,
            "domain": c["domain"],
            "quota": eff_quotas[cid],
            "shard_zsts": comp_zsts[cid],
        })

    out_jsonl = CPT_WORK / "staging/pretrain_v3_cpt_algo_3b.jsonl"
    out_parquet = ROOT / "dataset/pretrain_v3_cpt_algo_3b.parquet"
    report_json = ROOT / "dataset/pretrain_v3_cpt_algo_3b.report.json"
    manifest_path = CPT_WORK / "staging/assemble_cpt_algo_3b.manifest.json"
    manifest = {
        "stage_name": "pretrain_v3_cpt_algo_3b",
        "seed": int(plan["seed"]) + 303,
        "output_jsonl": str(out_jsonl.resolve()),
        "bucket_dir": str((CPT_WORK / "staging/buckets_cpt").resolve()),
        "report_json": str(report_json.resolve()),
        "export_fp128": str((CPT_WORK / "staging/cpt_algo_3b_fp128.bin").resolve()),
        "exclude_fp128": str((ROOT / plan["exclude_fp128_path"]).resolve()),
        "sort_concurrency": 3,
        "components": manifest_comps,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[cpt-assemble] running v3_wsd_builder assemble (exclude_fp128={manifest['exclude_fp128']})...", flush=True)
    res = subprocess.run(
        [str(V3_BUILDER_EXE), "--threads", str(threads), "assemble", "--manifest", str(manifest_path)],
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"v3_wsd_builder assemble failed with code {res.returncode}")

    print("[cpt-assemble] compiling Parquet via Rust dataset_compiler + full-row verify...", flush=True)
    subprocess.run(
        [
            str(COMPILER_EXE), "compile",
            "-i", str(out_jsonl),
            "-o", str(out_parquet),
            "--format", "pretrain",
            "--align-chunk-bytes", "1GiB",
            "--threads", str(min(16, threads)),
            "--overwrite",
        ],
        check=True,
    )
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    exact_rows = int(rep.get("total_rows") or rep.get("rows") or 0)
    if exact_rows > 0:
        subprocess.run(
            [str(COMPILER_EXE), "verify", str(out_jsonl), str(out_parquet), "--rows", str(exact_rows)],
            check=True,
        )

    if pack_xz:
        xz_dir = ROOT / "dataset/cpt_v3_algo_3.0b_xz"
        print(f"[cpt-assemble] packing 16K .bin.xz shards (BOS=1, EOS=2, Rust tokenizer) into {xz_dir}...", flush=True)
        subprocess.run(
            [
                sys.executable, str(ROOT / "scripts/pack_xz_shards.py"),
                "--input", str(out_parquet),
                "--output", str(xz_dir),
                "--tokenizer", str(ROOT / "model_v3/tokenizer.json"),
                "--rust-tokenizer",
                "--tokenizer-threads", str(threads),
                "--vocab-size", "24576",
                "--bos-id", "1",
                "--eos-id", "2",
                "--eos-policy", "ensure",
                "--tokens-per-shard", "536870912",
                "--xz-level", "6",
                "--threads", str(threads),
                "--shard-workers", "2",
            ],
            check=True,
        )
        # Audit exact token conservation and shard byte sizes
        manifest = json.loads((xz_dir / "manifest.json").read_text(encoding="utf-8"))
        mt = int(manifest["total_tokens"])
        rt = int(rep.get("total_tokens", 0))
        if rt > 0 and mt != rt:
            raise RuntimeError(f"XZ token conservation mismatch: xz={mt:,} vs report={rt:,}")
        if int(manifest["eos_id"]) != 2 or int(manifest["vocab_size"]) != 24576:
            raise RuntimeError(f"Unexpected XZ manifest eos/vocab: {manifest['eos_id']}/{manifest['vocab_size']}")
        for sh in manifest["shards"]:
            sp = xz_dir / sh["filename"]
            if not sp.is_file() or sp.stat().st_size != int(sh["compressed_bytes"]):
                raise RuntimeError(f"Bad/missing XZ shard: {sp}")
        gb = sum(int(s["compressed_bytes"]) for s in manifest["shards"]) / (1024**3)
        print(
            f"[cpt-assemble] VERIFIED XZ: rows={exact_rows:,} | tokens={mt:,} ({mt/1e9:.3f}B, diff=0) | "
            f"shards={len(manifest['shards'])} | size={gb:.2f} GiB",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--fetch-remote", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--pack-xz", action="store_true")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--headroom", type=float, default=1.35)
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    t0 = time.time()
    if args.local_only or (not args.fetch_remote and not args.assemble):
        run_local_components(plan, args.threads)
    if args.fetch_remote:
        run_remote_components(
            plan,
            endpoint=args.endpoint,
            workers=args.workers,
            threads=args.threads,
            headroom=args.headroom,
            keep_raw=args.keep_raw,
        )
    if args.assemble:
        run_assemble(plan, args.threads, args.pack_xz)
    print(f"[cpt-builder] finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

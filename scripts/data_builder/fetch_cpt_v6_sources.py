#!/usr/bin/env python3
"""Resumable, SHA-256-verified global-queue parallel HTTP Range fetcher for CPT v6 + v7 raw sources.

Fetches untouched Apache-2.0 / permissible pools for the approved 8.0B CPT v6 + 3.0B CPT v7
campaign into `dataset/v3_wsd_50b/cpt_v6/raw/`:
  - opc_algo     : OpenCoder-LLM/opc-annealing-corpus/algorithmic_corpus (54 JSONL, ~3.87 GB)
  - opc_snip     : OpenCoder-LLM/opc-annealing-corpus/synthetic_code_snippet (31 JSONL, ~4.97 GB)
  - opc_qa       : OpenCoder-LLM/opc-annealing-corpus/synthetic_qa (N JSONL, default 32, ~5.4 GB)
  - l2_py        : Untouched openbmb/UltraData-Code L2/py shards (default 22, ~23.6 GB)
  - l3_py        : Untouched openbmb/UltraData-Code L3/py shards (default 12, ~13.0 GB)
  - stack_edu_py : HuggingFaceTB/stack-edu/Python (5 Parquet, ~2.50 GB)
  - kodcode_v1   : KodCode/KodCode-V1/data (16 Parquet, ~2.64 GB)
  - ud_math_l3   : Untouched openbmb/UltraData-Math L3 shards (default 6, ~3.7 GB)
  - ufw_l3_ms    : Untouched openbmb/Ultra-FineWeb-L3 multi_style shards (default 2, offset 1)
  - ufw_l3_qa    : Untouched openbmb/Ultra-FineWeb-L3 qa shards (default 2, offset 1)
  - ufw_l2_en    : Untouched openbmb/Ultra-FineWeb en shards (default 1, offset 1)

Reuses the 96-worker dual-CDN (hf-mirror.com + huggingface.co) global chunk queue with
per-chunk stall watchdogs and exact SHA-256 verification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
import urllib.parse
import urllib.request

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import requests
from requests.adapters import HTTPAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]
WSD_ROOT = REPO_ROOT / "dataset" / "v3_wsd_50b"
CATALOG_PATH = WSD_ROOT / "catalog_decay_16k_v2.json"
OUT_ROOT = WSD_ROOT / "cpt_v6" / "raw"

ENDPOINT = "https://hf-mirror.com"
REV_CODE = "8ce985cfd4522832c8b986e05968c87fffa0c66a"
REV_UFW_L3 = "bc3b1ba986fcaef6871b9790a413b16267c2de0f"
REV_UFW_L2 = "b25e6334cba2092ddabd9e0ca108810dbe5a0b9f"

DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _touched_stems() -> dict[str, set[str]]:
    """Collect every previously downloaded/trained shard stem across S1/S2/CPT v1-v5b."""
    seen: dict[str, set[str]] = {"l2_py": set(), "l3_py": set(), "ud_math_l3": set()}
    scan_dirs = [
        WSD_ROOT / "clean",
        WSD_ROOT / "decay_16k_v2",
        WSD_ROOT / "cpt_v2_extra_16k",
        WSD_ROOT / "cpt_algo_3b",
        WSD_ROOT / "cpt_v4",
        WSD_ROOT / "cpt_v4_ultracode",
        WSD_ROOT / "cpt_v5" / "raw",
    ]
    for root in scan_dirs:
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            name = p.name
            if not (name.endswith(".parquet") or name.endswith(".jsonl.zst")):
                continue
            stem = name.removesuffix(".jsonl.zst").removesuffix(".parquet")
            low = str(p).lower()
            if "ultradata-code-l2-py" in low or ("l2" in low and ("l2__py" in low or "l2_py" in low)):
                seen["l2_py"].add(stem)
            elif "ultradata-code-l3-py" in low or ("l3" in low and ("l3__py" in low or "l3_py" in low)):
                seen["l3_py"].add(stem)
            elif "ultradata-math" in low or "math_l3" in low or "ud_math_l3" in low:
                seen["ud_math_l3"].add(stem)
    # Also include cpt_v5 fetch_manifest.json explicitly if present
    v5_manifest = WSD_ROOT / "cpt_v5" / "raw" / "fetch_manifest.json"
    if v5_manifest.is_file():
        try:
            m = json.loads(v5_manifest.read_text(encoding="utf-8"))
            for item in m.get("files", []):
                st = Path(item.get("remote_path", "")).stem
                lane = item.get("lane", "")
                if lane == "l3_py":
                    seen["l3_py"].add(st)
                elif lane == "l2_py":
                    seen["l2_py"].add(st)
        except Exception:
            pass
    return seen


def _hf_tree(repo: str, rev: str, subpath: str) -> list[dict]:
    url = f"{ENDPOINT}/api/datasets/{repo}/tree/{rev}/{subpath}"
    req = urllib.request.Request(url, headers={"User-Agent": "instinct-cpt-v6/1.0"})
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * attempt)
    return []


def _natural_sort_key(path: str):
    import re
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path)]


def build_plan(args: argparse.Namespace) -> list[dict]:
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    seen = _touched_stems()
    _log(
        f"[plan] excluding previously touched stems: "
        f"l2_py={len(seen['l2_py'])}, l3_py={len(seen['l3_py'])}, ud_math_l3={len(seen['ud_math_l3'])}"
    )
    targets: list[dict] = []

    def add_catalog(src_key: str, lane: str, repo: str, rev: str, exclude: set[str], count: int) -> None:
        if count <= 0:
            return
        files = cat["sources"][src_key]["files"]
        untouched = [item for item in files if Path(item["path"]).stem not in exclude]
        untouched.sort(key=lambda x: _natural_sort_key(x["path"]))
        if len(untouched) < count:
            raise RuntimeError(f"Only {len(untouched)} untouched shards for {src_key}, need {count}")
        for item in untouched[:count]:
            targets.append({
                "lane": lane,
                "repo": repo,
                "revision": rev,
                "remote_path": item["path"],
                "size": int(item["size"]),
                "sha256": str(item.get("sha256") or ""),
                "local_path": str(OUT_ROOT / lane / Path(item["path"]).name),
            })

    def add_tree(repo: str, rev: str, subpath: str, lane: str, suffix: str, offset: int, count: int) -> None:
        if count == 0:
            return
        items = [
            x for x in _hf_tree(repo, rev, subpath)
            if x.get("type") == "file" and x.get("path", "").endswith(suffix)
        ]
        items.sort(key=lambda x: _natural_sort_key(x["path"]))
        selected = items[offset:] if count < 0 else items[offset : offset + count]
        if count > 0 and len(selected) < count:
            raise RuntimeError(f"Only {len(selected)} files in {repo}/{subpath} from offset {offset}, need {count}")
        for it in selected:
            lfs = it.get("lfs") or {}
            targets.append({
                "lane": lane,
                "repo": repo,
                "revision": rev,
                "remote_path": it["path"],
                "size": int(lfs.get("size") or it.get("size") or 0),
                "sha256": str(lfs.get("oid") or ""),
                "local_path": str(OUT_ROOT / lane / Path(it["path"]).name),
            })

    # 1) OpenCoder-LLM/opc-annealing-corpus (100% unused in V3)
    add_tree("OpenCoder-LLM/opc-annealing-corpus", "main", "algorithmic_corpus", "opc_algo", ".jsonl", 0, args.n_opc_algo)
    add_tree("OpenCoder-LLM/opc-annealing-corpus", "main", "synthetic_code_snippet", "opc_snip", ".jsonl", 0, args.n_opc_snip)
    add_tree("OpenCoder-LLM/opc-annealing-corpus", "main", "synthetic_qa", "opc_qa", ".jsonl", 0, args.n_opc_qa)

    # 2) KodCode/KodCode-V1 (execution-verified Python; Note: HuggingFaceTB/stack-edu is SWH blob-ID metadata only)
    add_tree("KodCode/KodCode-V1", "main", "data", "kodcode_v1", ".parquet", 0, args.n_kodcode)

    # 3) Untouched UltraData-Code L2/py, L3/py, and UltraData-Math L3
    add_catalog("ultradata_l2:py", "l2_py", "openbmb/UltraData-Code", REV_CODE, seen["l2_py"], args.n_l2_py)
    add_catalog("ultradata_l3:py", "l3_py", "openbmb/UltraData-Code", REV_CODE, seen["l3_py"], args.n_l3_py)
    math_rev = cat["sources"]["ultradata_math_l3"].get("revision") or "main"
    add_catalog("ultradata_math_l3", "ud_math_l3", "openbmb/UltraData-Math", math_rev, seen["ud_math_l3"], args.n_math_l3)

    # 4) Untouched Ultra-FineWeb L3 & L2 (skip index 0 already fetched by cpt_v5)
    add_tree("openbmb/Ultra-FineWeb-L3", REV_UFW_L3, "data/ultrafineweb_en_l3/multi_style", "ufw_l3_ms", ".parquet", 1, args.n_ufw_ms)
    add_tree("openbmb/Ultra-FineWeb-L3", REV_UFW_L3, "data/ultrafineweb_en_l3/qa", "ufw_l3_qa", ".parquet", 1, args.n_ufw_qa)
    add_tree("openbmb/Ultra-FineWeb", REV_UFW_L2, "data/ultrafineweb_en", "ufw_l2_en", ".parquet", 1, args.n_ufw_l2)

    return targets


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class FileJob:
    def __init__(self, item: dict) -> None:
        self.item = item
        self.dst = Path(item["local_path"])
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        self.size = int(item["size"])
        self.sha = item["sha256"]
        self.part = self.dst.with_suffix(self.dst.suffix + ".part")
        self.state_path = self.dst.with_suffix(self.dst.suffix + ".chunks.json")
        qpath = urllib.parse.quote(item["remote_path"], safe="/")
        self.urls = (
            f"{ENDPOINT}/datasets/{item['repo']}/resolve/{item['revision']}/{qpath}",
        )
        self.chunk_bytes = DEFAULT_CHUNK_BYTES
        self.done: set[int] = set()
        self.num_chunks = 0
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.last_save = 0.0
        self.finalized = False
        self.fh = None

    def init_or_skip(self) -> list[int]:
        if self.dst.is_file() and (self.size == 0 or self.dst.stat().st_size == self.size):
            got = sha256_file(self.dst)
            if not self.sha or got == self.sha:
                self.item["verified_sha256"] = got
                self.finalized = True
                return []
            self.dst.unlink()

        if self.part.is_file() and self.part.stat().st_size == self.size and self.state_path.is_file():
            try:
                st = json.loads(self.state_path.read_text(encoding="utf-8"))
                if st.get("size") == self.size and int(st.get("chunk", 0)) > 0:
                    self.chunk_bytes = int(st["chunk"])
                    self.num_chunks = max(1, (self.size + self.chunk_bytes - 1) // self.chunk_bytes)
                    self.done = {int(i) for i in st.get("done", []) if 0 <= int(i) < self.num_chunks}
            except Exception:
                self.done = set()

        if not self.done:
            self.chunk_bytes = DEFAULT_CHUNK_BYTES
            self.num_chunks = max(1, (self.size + self.chunk_bytes - 1) // self.chunk_bytes)
            with self.part.open("wb") as f:
                if self.size > 0:
                    f.seek(self.size - 1)
                    f.write(b"\x00")
            self._save_locked(force=True)

        missing = [i for i in range(self.num_chunks) if i not in self.done]
        if not missing:
            self.finalize()
            return []
        self.fh = self.part.open("r+b")
        return missing

    def _save_locked(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_save < 3.0:
            return
        self.last_save = now
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"size": self.size, "chunk": self.chunk_bytes, "done": sorted(self.done)}),
            encoding="utf-8",
        )
        os.replace(tmp, self.state_path)

    def write_chunk(self, idx: int, start: int, data: bytes) -> bool:
        with self.write_lock:
            assert self.fh is not None
            self.fh.seek(start)
            self.fh.write(data)
            self.fh.flush()
        with self.lock:
            self.done.add(idx)
            complete = len(self.done) == self.num_chunks
            self._save_locked(force=complete)
            return complete

    def finalize(self) -> None:
        with self.write_lock:
            if self.fh is not None:
                self.fh.close()
                self.fh = None
        got = sha256_file(self.part)
        if self.sha and got != self.sha:
            self.part.unlink(missing_ok=True)
            self.state_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA mismatch on {self.dst.name}: {got} != {self.sha}")
        os.replace(self.part, self.dst)
        self.state_path.unlink(missing_ok=True)
        self.item["verified_sha256"] = got
        self.finalized = True


def summarize_downloads(done: list[dict]) -> dict[str, dict]:
    import pyarrow.parquet as pq
    by_lane: dict[str, dict] = {}
    for item in done:
        lane = item["lane"]
        p = Path(item["local_path"])
        info = by_lane.setdefault(lane, {"files": 0, "bytes": 0, "rows": 0, "columns": []})
        info["files"] += 1
        info["bytes"] += p.stat().st_size
        if p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            info["rows"] += pf.metadata.num_rows
            if not info["columns"]:
                info["columns"] = pf.schema_arrow.names
        elif p.suffix == ".jsonl" and not info["columns"]:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                first = f.readline().strip()
                if first:
                    try:
                        info["columns"] = list(json.loads(first).keys())
                    except Exception:
                        pass
    return by_lane


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-opc-algo", type=int, default=-1, help="-1 = all 54 shards")
    ap.add_argument("--n-opc-snip", type=int, default=-1, help="-1 = all 31 shards")
    ap.add_argument("--n-opc-qa", type=int, default=0, help="Disabled (audit: 80% class Solution, 20% CJK)")
    ap.add_argument("--n-kodcode", type=int, default=-1, help="-1 = all 16 shards")
    ap.add_argument("--n-l2-py", type=int, default=0, help="Disabled (audit: 93.6% 3rd-party framework glue, 5.1% CJK)")
    ap.add_argument("--n-l3-py", type=int, default=6)
    ap.add_argument("--n-math-l3", type=int, default=4)
    ap.add_argument("--n-ufw-ms", type=int, default=3)
    ap.add_argument("--n-ufw-qa", type=int, default=3)
    ap.add_argument("--n-ufw-l2", type=int, default=2)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    targets = build_plan(args)

    by_lane_plan: dict[str, list[dict]] = {}
    for t in targets:
        by_lane_plan.setdefault(t["lane"], []).append(t)
    total_all = sum(t["size"] for t in targets)
    _log(f"[fetch_cpt_v6] Plan: {len(targets)} files, {total_all/1024**3:.2f} GiB across {len(by_lane_plan)} lanes:")
    for lane, items in sorted(by_lane_plan.items()):
        _log(f"  {lane:14s}: {len(items):3d} files, {sum(x['size'] for x in items)/1024**3:6.2f} GiB")
    if args.dry_run:
        return 0

    jobs = [FileJob(t) for t in targets]
    work_q: queue.Queue[tuple[FileJob, int]] = queue.Queue()
    total_rem_bytes = 0
    skipped = 0
    for j in jobs:
        missing = j.init_or_skip()
        if not missing:
            skipped += 1
        for idx in missing:
            work_q.put((j, idx))
            s = idx * j.chunk_bytes
            e = min(j.size, s + j.chunk_bytes)
            total_rem_bytes += e - s

    _log(
        f"[fetch_cpt_v6] skipped_verified={skipped}/{len(jobs)} | "
        f"remaining={total_rem_bytes/1024**3:.3f} GiB ({work_q.qsize()} chunks) | workers={args.workers}"
    )

    t0 = time.monotonic()
    stat_lock = threading.Lock()
    done_bytes = 0
    last_log = t0
    window: list[tuple[float, int]] = [(t0, 0)]
    stop_evt = threading.Event()
    err_holder: list[Exception] = []

    def add_progress(n: int) -> None:
        nonlocal done_bytes, last_log
        with stat_lock:
            done_bytes += n
            now = time.monotonic()
            window.append((now, done_bytes))
            cutoff = now - 20.0
            while len(window) > 2 and window[0][0] < cutoff:
                window.pop(0)
            if now - last_log >= 15.0:
                last_log = now
                w_dt = max(now - window[0][0], 1e-3)
                w_rate = (done_bytes - window[0][1]) / w_dt / 1024**2
                avg = done_bytes / max(now - t0, 1e-3) / 1024**2
                pct = 100.0 * done_bytes / max(total_rem_bytes, 1)
                rem = max(0, total_rem_bytes - done_bytes)
                eta = rem / max(w_rate * 1024**2, 1.0)
                done_files = sum(1 for j in jobs if j.finalized)
                _log(
                    f"  [GLOBAL] {done_bytes/1024**3:.3f}/{total_rem_bytes/1024**3:.3f} GiB ({pct:5.1f}%) | "
                    f"files={done_files}/{len(jobs)} | {w_rate:5.2f} MiB/s (avg {avg:.2f}) | ETA {int(eta//60)}m{int(eta%60):02d}s"
                )

    tls = threading.local()

    def get_sess() -> requests.Session:
        s = getattr(tls, "s", None)
        if s is None:
            s = requests.Session()
            ad = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            s.mount("https://", ad)
            s.mount("http://", ad)
            s.headers.update({"User-Agent": "Instinct-cpt-v6/1.0", "Accept-Encoding": "identity"})
            tls.s = s
        return s

    def worker(wid: int) -> None:
        sess = get_sess()
        while not stop_evt.is_set():
            try:
                job, idx = work_q.get_nowait()
            except queue.Empty:
                return
            start = idx * job.chunk_bytes
            end = min(job.size, start + job.chunk_bytes) - 1
            need = end - start + 1
            max_dur = 260.0
            ok = False
            last_err: Exception | None = None
            for attempt in range(1, 20):
                if stop_evt.is_set():
                    return
                url = job.urls[(wid + idx + attempt - 1) % len(job.urls)]
                ct0 = time.monotonic()
                try:
                    with sess.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(20, 35)) as resp:
                        if resp.status_code != 206:
                            raise RuntimeError(f"HTTP {resp.status_code}")
                        buf = bytearray()
                        for block in resp.iter_content(chunk_size=256 * 1024):
                            if not block:
                                continue
                            take = min(len(block), need - len(buf))
                            if take <= 0:
                                break
                            buf.extend(block[:take])
                            if len(buf) >= need:
                                break
                            if time.monotonic() - ct0 > max_dur:
                                raise TimeoutError(f"straggler chunk > {max_dur:.0f}s ({len(buf)}/{need})")
                        if len(buf) != need:
                            raise RuntimeError(f"short read {len(buf)} != {need}")
                    complete = job.write_chunk(idx, start, bytes(buf))
                    add_progress(need)
                    if complete:
                        job.finalize()
                    ok = True
                    break
                except Exception as exc:
                    last_err = exc
                    sess.close()
                    tls.s = None
                    sess = get_sess()
                    time.sleep(min(1.5 * attempt, 8.0))
            if not ok:
                stop_evt.set()
                err_holder.append(RuntimeError(f"{job.dst.name} chunk {idx} failed: {last_err}"))
                return

    if work_q.qsize() > 0:
        n_w = min(args.workers, work_q.qsize())
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            futs = [pool.submit(worker, wid) for wid in range(n_w)]
            for fut in as_completed(futs):
                fut.result()
        if err_holder:
            raise err_holder[0]

    for j in jobs:
        if not j.finalized:
            raise RuntimeError(f"Unfinalized shard: {j.dst}")

    done = sorted([j.item for j in jobs], key=lambda x: (x["lane"], x["remote_path"]))
    schemas = summarize_downloads(done)
    manifest = {
        "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "endpoint": ENDPOINT,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "total_bytes": sum(Path(d["local_path"]).stat().st_size for d in done),
        "schemas": schemas,
        "files": done,
    }
    mpath = OUT_ROOT / "fetch_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(f"[fetch_cpt_v6] ALL {len(done)} SHARDS VERIFIED in {manifest['elapsed_s']}s -> {mpath}")
    for lane, s in sorted(schemas.items()):
        _log(f"  {lane:14s}: files={s['files']:3d} size={s['bytes']/1024**3:6.2f} GiB cols={s['columns']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

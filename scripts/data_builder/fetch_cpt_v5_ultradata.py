#!/usr/bin/env python3
"""Resumable, SHA-256-verified global-queue parallel HTTP Range fetcher for CPT v5 UltraData shards.

Uses a single global work queue across all pending shards with 96 dual-CDN workers
(hf-mirror.com + huggingface.co), 4 MiB chunks for new shards (preserving any existing
16 MiB .chunks.json state), and per-chunk speed/stall watchdogs to eliminate tail stragglers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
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
OUT_ROOT = WSD_ROOT / "cpt_v5" / "raw"

ENDPOINT = "https://hf-mirror.com"
REV_CODE = "8ce985cfd4522832c8b986e05968c87fffa0c66a"
REV_UFW_L3 = "bc3b1ba986fcaef6871b9790a413b16267c2de0f"
REV_UFW_L2 = "b25e6334cba2092ddabd9e0ca108810dbe5a0b9f"

DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _cached_code_stems() -> tuple[set[str], set[str]]:
    seen_py: set[str] = set()
    seen_cpp: set[str] = set()
    for sub in ("clean", "decay_16k_v2/clean", "cpt_v2_extra_16k/clean", "cpt_algo_3b/clean"):
        d = WSD_ROOT / sub
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_dir():
                continue
            name = p.name
            if "l3__py" in name or "ultradata_l3_py" in name:
                for f in p.glob("*.zst"):
                    seen_py.add(f.name.removesuffix(".jsonl.zst"))
            elif "l3__cpp" in name:
                for f in p.glob("*.zst"):
                    seen_cpp.add(f.name.removesuffix(".jsonl.zst"))
    return seen_py, seen_cpp


def _hf_tree(repo: str, rev: str, subpath: str) -> list[dict]:
    url = f"{ENDPOINT}/api/datasets/{repo}/tree/{rev}/{subpath}"
    req = urllib.request.Request(url, headers={"User-Agent": "instinct-cpt-v5/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_plan(n_py: int, n_cpp: int, n_ms: int, n_qa: int, n_l2: int) -> list[dict]:
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    seen_py, seen_cpp = _cached_code_stems()
    targets: list[dict] = []

    def add_catalog_code(src_key: str, lane: str, seen: set[str], count: int) -> None:
        files = cat["sources"][src_key]["files"]
        untouched = [item for item in files if Path(item["path"]).stem not in seen]
        untouched.sort(key=lambda x: x["path"])
        if len(untouched) < count:
            raise RuntimeError(f"Only {len(untouched)} untouched shards for {src_key}, need {count}")
        for item in untouched[:count]:
            targets.append({
                "lane": lane,
                "repo": "openbmb/UltraData-Code",
                "revision": REV_CODE,
                "license": "Apache-2.0",
                "remote_path": item["path"],
                "size": int(item["size"]),
                "sha256": str(item["sha256"]),
                "local_path": str(OUT_ROOT / lane / Path(item["path"]).name),
            })

    add_catalog_code("ultradata_l3:py", "l3_py", seen_py, n_py)
    add_catalog_code("ultradata_l3:cpp", "l3_cpp", seen_cpp, n_cpp)

    def add_tree(repo: str, rev: str, subpath: str, lane: str, count: int) -> None:
        items = [x for x in _hf_tree(repo, rev, subpath) if x.get("type") == "file" and x.get("path", "").endswith(".parquet")]
        items.sort(key=lambda x: x["path"])
        if len(items) < count:
            raise RuntimeError(f"Only {len(items)} parquet shards in {repo}/{subpath}, need {count}")
        for it in items[:count]:
            lfs = it.get("lfs") or {}
            targets.append({
                "lane": lane,
                "repo": repo,
                "revision": rev,
                "license": "Apache-2.0",
                "remote_path": it["path"],
                "size": int(lfs.get("size") or it.get("size") or 0),
                "sha256": str(lfs.get("oid") or ""),
                "local_path": str(OUT_ROOT / lane / Path(it["path"]).name),
            })

    add_tree("openbmb/Ultra-FineWeb-L3", REV_UFW_L3, "data/ultrafineweb_en_l3/multi_style", "ufw_l3_ms", n_ms)
    add_tree("openbmb/Ultra-FineWeb-L3", REV_UFW_L3, "data/ultrafineweb_en_l3/qa", "ufw_l3_qa", n_qa)
    add_tree("openbmb/Ultra-FineWeb", REV_UFW_L2, "data/ultrafineweb_en", "ufw_l2_en", n_l2)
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
            f"https://huggingface.co/datasets/{item['repo']}/resolve/{item['revision']}/{qpath}",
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
                _log(f"[SKIP] {self.item['lane']}/{self.dst.name} verified ({got[:16]}...)")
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
        _log(f"[OK] {self.item['lane']}/{self.dst.name} ({self.size/1024**2:.1f} MiB) sha={got[:16]}...")


def inspect_schemas(targets: list[dict]) -> dict[str, dict]:
    import pyarrow.parquet as pq

    by_lane: dict[str, dict] = {}
    for item in targets:
        lane = item["lane"]
        p = Path(item["local_path"])
        pf = pq.ParquetFile(p)
        info = by_lane.setdefault(lane, {"files": 0, "rows": 0, "bytes": 0, "columns": pf.schema_arrow.names})
        info["files"] += 1
        info["rows"] += pf.metadata.num_rows
        info["bytes"] += p.stat().st_size
    return by_lane


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-py", type=int, default=8)
    ap.add_argument("--n-cpp", type=int, default=2)
    ap.add_argument("--n-ms", type=int, default=1)
    ap.add_argument("--n-qa", type=int, default=1)
    ap.add_argument("--n-l2", type=int, default=1)
    ap.add_argument("--workers", type=int, default=96)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stale_aria = OUT_ROOT / "_aria2_urls.txt"
    stale_aria.unlink(missing_ok=True)

    targets = build_plan(args.n_py, args.n_cpp, args.n_ms, args.n_qa, args.n_l2)
    jobs = [FileJob(t) for t in targets]

    work_q: queue.Queue[tuple[FileJob, int]] = queue.Queue()
    total_rem_bytes = 0
    total_all_bytes = sum(j.size for j in jobs)
    for j in jobs:
        missing = j.init_or_skip()
        for idx in missing:
            work_q.put((j, idx))
            s = idx * j.chunk_bytes
            e = min(j.size, s + j.chunk_bytes)
            total_rem_bytes += e - s

    _log(
        f"[fetch_cpt_v5] {len(jobs)} shards ({total_all_bytes/1024**3:.2f} GiB total), "
        f"remaining={total_rem_bytes/1024**3:.3f} GiB ({work_q.qsize()} chunks), workers={args.workers}"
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
            if now - last_log >= 12.0:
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
            s.headers.update({"User-Agent": "Instinct-cpt-v5/1.0", "Accept-Encoding": "identity"})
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
            max_dur = 260.0 if job.chunk_bytes <= 4 * 1024 * 1024 else 420.0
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
                    # Force fresh TCP connection on retry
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
    schemas = inspect_schemas(done)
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
    _log(f"[fetch_cpt_v5] ALL {len(done)} SHARDS VERIFIED in {manifest['elapsed_s']}s -> {mpath}")
    for lane, s in sorted(schemas.items()):
        _log(f"  {lane:12s}: files={s['files']} rows={s['rows']:,} size={s['bytes']/1024**3:.2f} GiB cols={s['columns']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

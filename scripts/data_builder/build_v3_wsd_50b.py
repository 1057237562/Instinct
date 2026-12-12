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
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "dataset/v3_wsd_50b"
PLAN_PATH = WORK / "plan.json"
RAW_DIR = WORK / "raw"
CLEAN_DIR = WORK / "clean"
STAGING_DIR = WORK / "staging"
PAUSE_FILE = WORK / ".pause_request"
DEFAULT_OCR_QUESTIONS = STAGING_DIR / "ocr_hydrate" / "ocr_questions.jsonl"

V3_BUILDER_EXE = ROOT / "scripts/data_builder/v3_wsd_builder/target/release/v3_wsd_builder.exe"
COMPILER_EXE = ROOT / "dataset_compiler/target/release/dataset_compiler.exe"
USER_AGENT = "Instinct-V3-WSD-Builder/1.0"
LENGTH_BUCKET_ORDER = ("0-4k", "4k-8k", "8k-16k", ">16k")


LOG_PATH = WORK / "build.log"
_LOG_TO_FILE = True
_ACTIVE_METER_LOCK = threading.Lock()
_ACTIVE_METER: "WaveSpeedMeter | None" = None


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def stage_dirs(plan: dict, stage: str) -> dict[str, Path]:
    """Return isolated working directories for ``stage``, falling back to legacy globals."""
    st_cfg = (plan.get("stages") or {}).get(stage) or {}
    work_dir = _resolve_repo_path(st_cfg["work_dir"]) if st_cfg.get("work_dir") else WORK
    raw_dir = _resolve_repo_path(st_cfg["raw_dir"]) if st_cfg.get("raw_dir") else RAW_DIR
    clean_dir = _resolve_repo_path(st_cfg["clean_dir"]) if st_cfg.get("clean_dir") else CLEAN_DIR
    staging_dir = _resolve_repo_path(st_cfg["staging_dir"]) if st_cfg.get("staging_dir") else STAGING_DIR
    return {
        "work_dir": work_dir,
        "raw_dir": raw_dir,
        "clean_dir": clean_dir,
        "staging_dir": staging_dir,
        "log_path": (work_dir / "build.log") if st_cfg.get("work_dir") else LOG_PATH,
    }


def stage_max_tokens(plan: dict, stage: str, comp: dict | None = None) -> int:
    """Resolve effective whole-document ``max_tokens`` for a stage or component."""
    st_cfg = (plan.get("stages") or {}).get(stage) or {}
    by_stage = plan.get("max_tokens_by_stage") or {}
    for cand in (
        comp.get("max_tokens") if comp else None,
        st_cfg.get("max_tokens"),
        by_stage.get(stage),
        plan.get("max_tokens"),
    ):
        if cand is not None:
            val = int(cand)
            if val <= 0:
                raise ValueError(f"Invalid max_tokens={val} for stage={stage!r}")
            return val
    raise ValueError(f"Plan is missing max_tokens for stage={stage!r}")


def resolve_summary_path(plan: dict, stages_to_run: list[str]) -> Path:
    """Return versioned summary JSON path without ever clobbering the legacy 50B summary."""
    stages_cfg = plan.get("stages") or {}
    if len(stages_to_run) == 1:
        custom = (stages_cfg.get(stages_to_run[0]) or {}).get("summary_json")
        if custom:
            return _resolve_repo_path(custom)
    for st in stages_to_run:
        custom = (stages_cfg.get(st) or {}).get("summary_json")
        if custom:
            return _resolve_repo_path(custom)
    if int(plan.get("schema_version") or 1) >= 2:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(plan.get("name") or "v3_wsd_v2"))
        return ROOT / f"dataset/{name}.summary.json"
    return ROOT / "dataset/pretrain_v3_wsd_50b.summary.json"


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000.0 or unit == "TB":
            return f"{n:.2f} {unit}" if unit not in ("B", "KB") else f"{n:.0f} {unit}"
        n /= 1000.0
    return f"{n:.2f} TB"


def _fmt_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


class WaveSpeedMeter:
    """Thread-safe live network speed meter (10s rolling + wave average + ETA)."""

    def __init__(self, label: str, total_shards: int, total_bytes: int, interval: float = 1.0) -> None:
        self.label = label
        self.total_shards = total_shards
        self.total_bytes = max(1, total_bytes)
        self.interval = interval
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.samples: deque[tuple[float, int]] = deque()
        self.wire_bytes = 0
        self.resumed_bytes = 0
        self.done_shards = 0
        self.active_conns = 0
        self._last_line_len = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        global _ACTIVE_METER
        with _ACTIVE_METER_LOCK:
            _ACTIVE_METER = self
        self._thread.start()

    def add_resumed(self, n: int) -> None:
        if n <= 0:
            return
        with self.lock:
            self.resumed_bytes += n

    def add_wire(self, n: int) -> None:
        if n <= 0:
            return
        now = time.monotonic()
        with self.lock:
            self.wire_bytes += n
            self.samples.append((now, n))
            cutoff = now - 10.0
            while self.samples and self.samples[0][0] < cutoff:
                self.samples.popleft()

    def conn_enter(self) -> None:
        with self.lock:
            self.active_conns += 1

    def conn_exit(self) -> None:
        with self.lock:
            self.active_conns = max(0, self.active_conns - 1)

    def mark_shard_done(self) -> None:
        with self.lock:
            self.done_shards += 1

    def _snapshot(self) -> tuple[int, int, int, int, float, float, float]:
        now = time.monotonic()
        with self.lock:
            cutoff = now - 10.0
            while self.samples and self.samples[0][0] < cutoff:
                self.samples.popleft()
            elapsed = max(1e-6, now - self.started)
            avg_bps = self.wire_bytes / elapsed
            if self.samples:
                win_bytes = sum(b for _, b in self.samples)
                win_span = max(1.0, min(10.0, elapsed))
                roll_bps = win_bytes / win_span
            else:
                roll_bps = 0.0
            done_bytes = min(self.total_bytes, self.resumed_bytes + self.wire_bytes)
            rem_bytes = max(0, self.total_bytes - done_bytes)
            eta = rem_bytes / roll_bps if roll_bps > 1024 else (rem_bytes / avg_bps if avg_bps > 1024 else -1.0)
            return self.done_shards, done_bytes, self.wire_bytes, self.active_conns, roll_bps, avg_bps, eta

    def clear_line_unlocked(self) -> None:
        if self._last_line_len > 0:
            sys.stdout.write("\r" + " " * self._last_line_len + "\r")
            sys.stdout.flush()
            self._last_line_len = 0

    def _render(self) -> None:
        done_s, done_b, _, active, roll_bps, avg_bps, eta = self._snapshot()
        pct = 100.0 * done_b / self.total_bytes
        roll_mb = roll_bps / 1e6
        roll_mbps = roll_bps * 8.0 / 1e6
        avg_mb = avg_bps / 1e6
        line = (
            f"  [dl] {done_s}/{self.total_shards} shards | "
            f"{done_b/1e9:.2f}/{self.total_bytes/1e9:.2f} GB ({pct:5.1f}%) | "
            f"{roll_mb:6.2f} MB/s ({roll_mbps:6.1f} Mbps, avg {avg_mb:6.2f} MB/s) | "
            f"conns={active:2d} | ETA {_fmt_eta(eta)}"
        )
        with _ACTIVE_METER_LOCK:
            pad = max(0, self._last_line_len - len(line))
            sys.stdout.write("\r" + line + (" " * pad))
            sys.stdout.flush()
            self._last_line_len = len(line)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._render()

    def finish(self, ok: bool = True) -> None:
        global _ACTIVE_METER
        self._stop.set()
        self._thread.join(timeout=2.0)
        elapsed = max(1e-6, time.monotonic() - self.started)
        done_s, done_b, wire_b, _, _, avg_bps, _ = self._snapshot()
        with _ACTIVE_METER_LOCK:
            self.clear_line_unlocked()
            if _ACTIVE_METER is self:
                _ACTIVE_METER = None
        status = "done" if ok else "stopped"
        log(
            f"  [dl {status}] {self.label}: {done_s}/{self.total_shards} shards | "
            f"{done_b/1e9:.2f}/{self.total_bytes/1e9:.2f} GB (wire {_fmt_bytes(wire_b)}) "
            f"in {elapsed:.1f}s | avg {avg_bps/1e6:.2f} MB/s ({avg_bps*8/1e6:.1f} Mbps)"
        )


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    with _ACTIVE_METER_LOCK:
        if _ACTIVE_METER is not None:
            _ACTIVE_METER.clear_line_unlocked()
        print(line, flush=True)
    if _LOG_TO_FILE:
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


class _RangeUnsupported(Exception):
    """Raised when the remote server returns 200 instead of 206 for a ranged slice."""


_BMP_MAGIC = b"V3PC"
_BMP_HDR_FMT = "<4sQQI"
_BMP_HDR_SIZE = struct.calcsize(_BMP_HDR_FMT)


def _win_retry(fn, attempts: int = 60, delay: float = 0.1):
    """Retry transient Windows file-sharing errors (WinError 32/33/5 from AV/indexers)."""
    for i in range(attempts):
        try:
            return fn()
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if winerr in (5, 32, 33) and i + 1 < attempts:
                time.sleep(delay)
                continue
            raise


def _fetch_range_bytes(
    url: str,
    start: int,
    end: int,
    meter: WaveSpeedMeter | None,
    timeout: int = 120,
) -> bytes:
    """Fetch an exact byte range using stdlib urllib (uses Windows system CA trust & proxy)."""
    expected_len = end - start + 1
    headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
    buf = bytearray()
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 206:
            raise _RangeUnsupported(f"HTTP {status} for Range bytes={start}-{end}")
        # Verify Content-Range header when present so a misbehaving proxy/CDN can never corrupt offsets
        cr = resp.headers.get("Content-Range") if hasattr(resp, "headers") and resp.headers else None
        if cr and cr.startswith("bytes "):
            rng_part = cr[6:].split("/", 1)[0].strip()
            if rng_part != f"{start}-{end}":
                raise IOError(f"Content-Range mismatch: got {cr!r}, expected bytes {start}-{end}/*")
        remaining = expected_len
        while remaining > 0:
            chunk = resp.read(min(256 * 1024, remaining))
            if not chunk:
                break
            buf.extend(chunk)
            remaining -= len(chunk)
            if meter:
                meter.add_wire(len(chunk))
    if len(buf) != expected_len:
        raise IOError(f"Short range read: got {len(buf)} != expected {expected_len}")
    return bytes(buf)


def _download_single_stream(
    url_endpoints: list[str],
    expected_size: int,
    expected_sha256: str,
    dest: Path,
    meter: WaveSpeedMeter | None,
    timeout: int = 120,
    retries: int = 8,
    resumed_already_reported: bool = False,
) -> Path:
    part = Path(str(dest) + ".part")
    last_err: Exception | None = None
    resumed_reported = resumed_already_reported
    for attempt in range(1, retries + 1):
        check_pause()
        for url in url_endpoints:
            existing = part.stat().st_size if part.exists() else 0
            if existing > expected_size:
                _win_retry(lambda: part.unlink(missing_ok=True))
                existing = 0
            if existing > 0 and not resumed_reported and meter:
                meter.add_resumed(existing)
                resumed_reported = True
            headers = {"User-Agent": USER_AGENT}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            if meter:
                meter.conn_enter()
            try:
                req = Request(url, headers=headers)
                with urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "wb" if (existing > 0 and status == 200) else ("ab" if existing > 0 else "wb")
                    with _win_retry(lambda: part.open(mode, buffering=4 * 1024 * 1024)) as out_f:
                        while True:
                            chunk = resp.read(512 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            if meter:
                                meter.add_wire(len(chunk))
                got_size = part.stat().st_size
                if expected_size > 0 and got_size != expected_size:
                    raise IOError(f"Incomplete download {dest.name}: {got_size} != {expected_size}")
                if expected_sha256:
                    got_sha = _win_retry(lambda: sha256_file(part))
                    if got_sha != expected_sha256:
                        _win_retry(lambda: part.unlink(missing_ok=True))
                        raise IOError(f"SHA256 mismatch on {dest.name}: {got_sha} != {expected_sha256}")
                _win_retry(lambda: os.replace(part, dest))
                if meter:
                    meter.mark_shard_done()
                return dest
            except Exception as exc:
                last_err = exc
                log(f"[dl-retry {attempt}/{retries}] {dest.name}: {type(exc).__name__}: {str(exc)[:180]}")
            finally:
                if meter:
                    meter.conn_exit()
        if attempt < retries:
            time.sleep(min(20, 2 * attempt))
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


class _ShardPieceState:
    """Tracks fixed-size Range pieces for one shard inside a continuous work-queue wave.

    Uses a single lock-protected open file handle per shard so Windows NTFS never sees
    concurrent multi-handle Valid-Data-Length extensions or WinError 32 handle storms.
    """

    def __init__(
        self,
        dest: Path,
        url_endpoints: list[str],
        expected_size: int,
        expected_sha256: str,
        piece_size: int,
    ) -> None:
        self.dest = dest
        self.part_path = Path(str(dest) + ".part")
        self.bmp_path = Path(str(dest) + ".pieces.bin")
        self.url_endpoints = url_endpoints
        self.expected_size = expected_size
        self.expected_sha256 = expected_sha256
        self.piece_size = piece_size
        self.num_pieces = max(1, (expected_size + piece_size - 1) // piece_size)
        self.bitmap = bytearray(self.num_pieces)
        self.lock = threading.Lock()
        self._fh = None
        self.remaining = self.num_pieces
        self.range_unsupported = False
        self.fallback_claimed = False
        self.finished = False

    def close_handle(self) -> None:
        with self.lock:
            self._close_handle_unlocked()

    def _close_handle_unlocked(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def prepare(self, meter: WaveSpeedMeter | None) -> list[tuple[int, int, int]]:
        """Initialize or resume .part + .pieces.bin and return pending (idx, start, end) pieces."""
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        # Already complete?
        if self.dest.exists() and self.dest.stat().st_size == self.expected_size:
            if not self.expected_sha256 or sha256_file(self.dest) == self.expected_sha256:
                self.finished = True
                self.remaining = 0
                if meter:
                    meter.add_resumed(self.expected_size)
                    meter.mark_shard_done()
                return []
            log(f"[warn] SHA/size mismatch on existing {self.dest.name}, re-downloading")
            _win_retry(lambda: self.dest.unlink(missing_ok=True))

        # Resume from existing piece bitmap?
        loaded_bmp = False
        if self.bmp_path.exists() and self.part_path.exists() and self.part_path.stat().st_size == self.expected_size:
            raw = _win_retry(lambda: self.bmp_path.read_bytes())
            if len(raw) == _BMP_HDR_SIZE + self.num_pieces:
                magic, sz, psz, n_p = struct.unpack(_BMP_HDR_FMT, raw[:_BMP_HDR_SIZE])
                if magic == _BMP_MAGIC and sz == self.expected_size and psz == self.piece_size and n_p == self.num_pieces:
                    self.bitmap = bytearray(raw[_BMP_HDR_SIZE:])
                    loaded_bmp = True

        if not loaded_bmp:
            prefix_done = 0
            if self.part_path.exists():
                p_sz = self.part_path.stat().st_size
                if p_sz == self.expected_size:
                    if not self.expected_sha256 or sha256_file(self.part_path) == self.expected_sha256:
                        _win_retry(lambda: os.replace(self.part_path, self.dest))
                        _win_retry(lambda: self.bmp_path.unlink(missing_ok=True))
                        self.finished = True
                        self.remaining = 0
                        if meter:
                            meter.add_resumed(self.expected_size)
                            meter.mark_shard_done()
                        return []
                    _win_retry(lambda: self.part_path.unlink(missing_ok=True))
                elif 0 < p_sz < self.expected_size:
                    # Preserve all complete leading pieces from a legacy single-stream .part file
                    prefix_done = p_sz // self.piece_size
                    with _win_retry(lambda: self.part_path.open("r+b")) as f:
                        f.truncate(self.expected_size)
                else:
                    _win_retry(lambda: self.part_path.unlink(missing_ok=True))

            if not self.part_path.exists():
                with _win_retry(lambda: self.part_path.open("wb")) as f:
                    f.truncate(self.expected_size)
            self.bitmap = bytearray(self.num_pieces)
            for idx in range(prefix_done):
                self.bitmap[idx] = 1
            self._save_bitmap_unlocked()

        pending: list[tuple[int, int, int]] = []
        resumed = 0
        for idx in range(self.num_pieces):
            start = idx * self.piece_size
            end = min(self.expected_size - 1, start + self.piece_size - 1)
            if self.bitmap[idx] == 1:
                resumed += end - start + 1
            else:
                pending.append((idx, start, end))
        self.remaining = len(pending)
        if resumed > 0 and meter:
            meter.add_resumed(resumed)
        if self.remaining == 0:
            self.finalize(meter)
        else:
            self._fh = _win_retry(lambda: self.part_path.open("r+b"))
        return pending

    def _save_bitmap_unlocked(self) -> None:
        payload = struct.pack(_BMP_HDR_FMT, _BMP_MAGIC, self.expected_size, self.piece_size, self.num_pieces) + bytes(self.bitmap)
        _win_retry(lambda: self.bmp_path.write_bytes(payload))

    def write_and_mark_done(self, idx: int, start: int, data: bytes, meter: WaveSpeedMeter | None) -> None:
        should_finalize = False
        with self.lock:
            if self.finished or self.range_unsupported:
                return
            if self._fh is None:
                self._fh = _win_retry(lambda: self.part_path.open("r+b"))
            self._fh.seek(start)
            self._fh.write(data)
            if self.bitmap[idx] == 0:
                self.bitmap[idx] = 1
                self.remaining -= 1
                self._save_bitmap_unlocked()
                if self.remaining == 0:
                    self._close_handle_unlocked()
                    should_finalize = True
        if should_finalize:
            self.finalize(meter)

    def finalize(self, meter: WaveSpeedMeter | None) -> None:
        self.close_handle()
        got_size = self.part_path.stat().st_size
        if got_size != self.expected_size:
            raise IOError(f"Final size mismatch on {self.dest.name}: {got_size} != {self.expected_size}")
        if self.expected_sha256:
            got_sha = _win_retry(lambda: sha256_file(self.part_path))
            if got_sha != self.expected_sha256:
                _win_retry(lambda: self.part_path.unlink(missing_ok=True))
                _win_retry(lambda: self.bmp_path.unlink(missing_ok=True))
                raise IOError(f"SHA256 mismatch on {self.dest.name}: {got_sha} != {self.expected_sha256}")
        _win_retry(lambda: os.replace(self.part_path, self.dest))
        _win_retry(lambda: self.bmp_path.unlink(missing_ok=True))
        with self.lock:
            self.finished = True
        if meter:
            meter.mark_shard_done()


def download_wave_work_queue(
    items: list[tuple[str, str, str, int, str, Path]],
    endpoints: list[str],
    dl_workers: int,
    meter: WaveSpeedMeter | None,
    piece_size: int = 16 * 1024 * 1024,
    timeout: int = 120,
    retries: int = 8,
) -> None:
    """Download all shards in a wave using a continuous fixed-size Range piece work queue.

    Every worker immediately grabs the next pending piece when a piece finishes, keeping
    all `dl_workers` connections saturated until the final pieces of the wave.
    """
    total_bytes = sum(it[3] for it in items)
    # Use smaller pieces on small waves so all workers stay saturated
    eff_piece = piece_size
    if total_bytes > 0 and total_bytes < dl_workers * piece_size * 2:
        eff_piece = max(4 * 1024 * 1024, min(piece_size, total_bytes // max(1, dl_workers * 2)))
        eff_piece = (eff_piece // (1024 * 1024)) * (1024 * 1024) or (4 * 1024 * 1024)

    work_q: queue.Queue[tuple[_ShardPieceState, int, int, int] | None] = queue.Queue()
    states: list[_ShardPieceState] = []
    small_single: list[_ShardPieceState] = []

    for repo, revision, upstream_path, expected_size, expected_sha256, dest in items:
        encoded_path = quote(upstream_path, safe="/")
        urls = [f"{ep}/datasets/{repo}/resolve/{revision}/{encoded_path}" for ep in endpoints]
        if expected_size < 8 * 1024 * 1024:
            st = _ShardPieceState(dest, urls, expected_size, expected_sha256, max(1, expected_size))
            small_single.append(st)
            continue
        st = _ShardPieceState(dest, urls, expected_size, expected_sha256, eff_piece)
        states.append(st)
        for p_idx, s_off, e_off in st.prepare(meter):
            work_q.put((st, p_idx, s_off, e_off))

    for st in small_single:
        if st.dest.exists() and st.dest.stat().st_size == st.expected_size:
            if not st.expected_sha256 or sha256_file(st.dest) == st.expected_sha256:
                if meter:
                    meter.add_resumed(st.expected_size)
                    meter.mark_shard_done()
                continue
        work_q.put((st, -1, 0, st.expected_size - 1))

    if work_q.empty():
        return

    n_workers = min(max(1, dl_workers), work_q.qsize())
    stop_err: list[BaseException] = []
    err_lock = threading.Lock()

    def worker() -> None:
        while True:
            with err_lock:
                if stop_err:
                    return
            try:
                task = work_q.get_nowait()
            except queue.Empty:
                return
            if task is None:
                return
            st, p_idx, s_off, e_off = task
            try:
                if p_idx == -1:
                    _download_single_stream(
                        st.url_endpoints, st.expected_size, st.expected_sha256, st.dest, meter, timeout, retries
                    )
                    continue

                with st.lock:
                    if st.range_unsupported:
                        if not st.fallback_claimed:
                            st.fallback_claimed = True
                            do_fallback = True
                        else:
                            do_fallback = False
                    else:
                        do_fallback = None

                if do_fallback is False:
                    continue
                if do_fallback is True:
                    st.close_handle()
                    _win_retry(lambda: st.bmp_path.unlink(missing_ok=True))
                    _win_retry(lambda: st.part_path.unlink(missing_ok=True))
                    _download_single_stream(
                        st.url_endpoints, st.expected_size, st.expected_sha256, st.dest, meter, timeout, retries,
                        resumed_already_reported=True,
                    )
                    continue

                last_exc: Exception | None = None
                data: bytes | None = None
                for attempt in range(1, retries + 1):
                    check_pause()
                    with err_lock:
                        if stop_err:
                            return
                    with st.lock:
                        if st.range_unsupported:
                            break
                    for url in st.url_endpoints:
                        if meter:
                            meter.conn_enter()
                        try:
                            data = _fetch_range_bytes(url, s_off, e_off, meter, timeout=timeout)
                            break
                        except _RangeUnsupported:
                            with st.lock:
                                st.range_unsupported = True
                                claim = not st.fallback_claimed
                                if claim:
                                    st.fallback_claimed = True
                            if claim:
                                st.close_handle()
                                _win_retry(lambda: st.bmp_path.unlink(missing_ok=True))
                                _win_retry(lambda: st.part_path.unlink(missing_ok=True))
                                _download_single_stream(
                                    st.url_endpoints, st.expected_size, st.expected_sha256, st.dest, meter, timeout, retries,
                                    resumed_already_reported=True,
                                )
                            data = None
                            last_exc = None
                            break
                        except Exception as exc:
                            last_exc = exc
                            log(
                                f"[dl-retry {attempt}/{retries}] {st.dest.name}[p{p_idx}]: "
                                f"{type(exc).__name__}: {str(exc)[:150]}"
                            )
                        finally:
                            if meter:
                                meter.conn_exit()
                    if data is not None:
                        break
                    with st.lock:
                        if st.range_unsupported:
                            break
                    if attempt < retries:
                        time.sleep(min(20, 2 * attempt))

                if data is not None:
                    st.write_and_mark_done(p_idx, s_off, data, meter)
                elif last_exc is not None:
                    raise RuntimeError(f"Failed piece {p_idx} of {st.dest.name}: {last_exc}")
            except BaseException as exc:
                log(f"[worker-error] {st.dest.name}[p{p_idx}]: {type(exc).__name__}: {exc}")
                with err_lock:
                    if not stop_err:
                        stop_err.append(exc)
                return

    try:
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for st in states:
            st.close_handle()

    if stop_err:
        raise stop_err[0]


def download_shard_resumable(
    repo: str,
    revision: str,
    upstream_path: str,
    expected_size: int,
    expected_sha256: str,
    dest: Path,
    endpoints: list[str],
    meter: WaveSpeedMeter | None = None,
    conns_per_file: int = 1,
    slice_pool: ThreadPoolExecutor | None = None,
    timeout: int = 120,
    retries: int = 8,
) -> Path:
    """Convenience single-shard wrapper backed by the continuous work-queue downloader."""
    download_wave_work_queue(
        [(repo, revision, upstream_path, expected_size, expected_sha256, dest)],
        endpoints=endpoints,
        dl_workers=max(1, conns_per_file),
        meter=meter,
        timeout=timeout,
        retries=retries,
    )
    return dest


def load_component_progress(comp: dict, clean_dir: Path | None = None) -> tuple[dict[str, dict], int]:
    cdir = (clean_dir or CLEAN_DIR) / slug(comp["id"])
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


def aggregate_stage_filter_audit(
    plan: dict,
    stage: str,
    clean_dir: Path | None = None,
) -> dict:
    """Aggregate per-shard `.stats.json` filter, hygiene, and length-bucket metrics for a stage."""
    base_clean = clean_dir if clean_dir is not None else stage_dirs(plan, stage)["clean_dir"]
    comps = [c for c in plan.get("components", []) if c.get("stage") == stage]

    pinned_revisions: dict[str, dict] = {}
    comp_summaries: dict[str, dict] = {}
    rej_total: dict[str, int] = {}
    lb_by_domain: dict[str, dict[str, int]] = {}
    lbt_by_domain: dict[str, dict[str, int]] = {}
    total_shards = 0
    total_in = 0
    total_kept = 0
    total_toks = 0
    total_hydrated = 0
    code_comp_in = 0

    def _ordered_buckets(raw: dict[str, int]) -> dict[str, int]:
        out = {k: int(raw.get(k, 0)) for k in LENGTH_BUCKET_ORDER}
        for k in sorted(raw):
            if k not in out:
                out[k] = int(raw[k])
        return out

    for comp in comps:
        cid = comp["id"]
        domain = comp["domain"]
        pinned_revisions[cid] = {
            "repo": comp["repo"],
            "revision": comp["revision"],
            "adapter": comp["adapter"],
            "domain": domain,
            "license": comp.get("license", ""),
            "quota": int(comp["quota"]),
            "max_tokens": stage_max_tokens(plan, stage, comp),
            **({"weight_bps": int(comp["weight_bps"])} if "weight_bps" in comp else {}),
        }
        c_in = 0
        c_kept = 0
        c_toks = 0
        c_hyd = 0
        c_shards = 0
        c_rej: dict[str, int] = {}
        c_lb: dict[str, int] = {}
        c_lbt: dict[str, int] = {}
        cdir = base_clean / slug(cid)
        if cdir.exists():
            for sf in sorted(cdir.glob("*.stats.json")):
                try:
                    st = json.loads(sf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                c_shards += 1
                c_in += int(st.get("input_rows") or 0)
                c_kept += int(st.get("kept_rows") or 0)
                c_toks += int(st.get("kept_tokens") or 0)
                c_hyd += int(st.get("hydrated_rows") or 0)
                for rk, rv in (st.get("rejections") or {}).items():
                    iv = int(rv)
                    c_rej[rk] = c_rej.get(rk, 0) + iv
                    rej_total[rk] = rej_total.get(rk, 0) + iv
                for bk, bv in (st.get("length_buckets") or {}).items():
                    iv = int(bv)
                    c_lb[bk] = c_lb.get(bk, 0) + iv
                    dom_m = lb_by_domain.setdefault(domain, {})
                    dom_m[bk] = dom_m.get(bk, 0) + iv
                for bk, bv in (st.get("length_bucket_tokens") or {}).items():
                    iv = int(bv)
                    c_lbt[bk] = c_lbt.get(bk, 0) + iv
                    dom_m = lbt_by_domain.setdefault(domain, {})
                    dom_m[bk] = dom_m.get(bk, 0) + iv

        total_shards += c_shards
        total_in += c_in
        total_kept += c_kept
        total_toks += c_toks
        total_hydrated += c_hyd
        if domain == "code_comp":
            code_comp_in += c_in
        comp_summaries[cid] = {
            "repo": comp["repo"],
            "revision": comp["revision"],
            "domain": domain,
            "adapter": comp["adapter"],
            "shards_processed": c_shards,
            "input_rows": c_in,
            "kept_rows": c_kept,
            "kept_tokens": c_toks,
            "hydrated_rows": c_hyd,
            "rejections": dict(sorted(c_rej.items())),
            "length_buckets": _ordered_buckets(c_lb),
            "length_bucket_tokens": _ordered_buckets(c_lbt),
        }

    cot_loop_drops = sum(v for k, v in rej_total.items() if k.startswith("cot_loop_"))
    cot_loop_rate = round(cot_loop_drops / code_comp_in, 6) if code_comp_in > 0 else 0.0
    return {
        "stage": stage,
        "stage_max_tokens": stage_max_tokens(plan, stage),
        "shards_processed": total_shards,
        "input_rows": total_in,
        "kept_rows": total_kept,
        "kept_tokens": total_toks,
        "hydrated_rows": total_hydrated,
        "cot_loop_drops": cot_loop_drops,
        "cot_loop_drop_rate_on_code_comp": cot_loop_rate,
        "benchmark_13gram_overlap_drops": int(rej_total.get("benchmark_13gram_overlap", 0)),
        "foreign_identity_claim_drops": int(rej_total.get("foreign_identity_claim", 0)),
        "placeholder_question_drops": int(rej_total.get("placeholder_question", 0)),
        "failed_verification_drops": int(rej_total.get("failed_verification", 0)),
        "rejections_total": dict(sorted(rej_total.items())),
        "length_buckets_by_domain": {d: _ordered_buckets(m) for d, m in sorted(lb_by_domain.items())},
        "length_bucket_tokens_by_domain": {d: _ordered_buckets(m) for d, m in sorted(lbt_by_domain.items())},
        "pinned_revisions": pinned_revisions,
        "components": comp_summaries,
    }


def run_cmd(cmd: list[str], desc: str) -> None:
    log(f"[run] {desc}: {' '.join(cmd)}")
    lf = None
    if _LOG_TO_FILE:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        lf = LOG_PATH.open("a", encoding="utf-8")
    try:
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
            if lf is not None:
                lf.write(line)
                lf.flush()
        rc = proc.wait()
    finally:
        if lf is not None:
            lf.close()
    if rc != 0:
        raise RuntimeError(f"{desc} failed with exit code {rc}")


_EST_V3_TOK_PER_BYTE = {
    "ultradata_l2": 0.28,
    "ultradata_l3": 0.20,
    "ultradata_math_l3": 0.28,
    "stackv2_edu": 0.20,
    "finemath": 0.30,
    "megamath": 0.25,
    "fineweb_en": 0.25,
    "fineweb_zh": 0.25,
    "opencodereasoning": 0.08,
    "opencodereasoning_2": 0.045,
    "codeforces_cots": 0.01,
    "rstar_coder": 0.14,
    "kodcode_v1": 0.08,
}


def _estimate_wave_shards(
    comp: dict,
    deficit: int,
    done_count: int,
    collected: int,
    remaining_shards: list[dict],
    cursor: int,
    dl_workers: int,
    max_tokens: int = 4096,
) -> int:
    avail = len(remaining_shards) - cursor
    if avail <= 0:
        return 0
    if done_count > 0:
        avg_tok = max(1, collected // done_count)
        need_shards = max(1, (deficit + avg_tok - 1) // avg_tok)
        return min(dl_workers, need_shards, avail)
    # Estimate shards needed from actual byte size so 32 workers never over-downloads huge shards
    tpb = _EST_V3_TOK_PER_BYTE.get(comp["adapter"], 0.20)
    if comp["adapter"] == "ultradata_l2" and float(comp.get("min_quality", 0.0)) >= 6.0:
        tpb *= 0.55
    if max_tokens >= 16384 and comp["adapter"] in (
        "opencodereasoning",
        "opencodereasoning_2",
        "codeforces_cots",
    ):
        tpb *= 3.5
    first_sz = max(1_000_000, int(remaining_shards[cursor].get("size") or 500_000_000))
    est_tok = max(1_000_000, int(first_sz * tpb))
    need_shards = max(1, (deficit + est_tok - 1) // est_tok)
    return min(dl_workers, need_shards, avail)


def shard_local_name(upstream_path: str) -> str:
    """Return a collision-free local filename preserving subdirectory provenance."""
    norm = upstream_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p and p != "."]
    if len(parts) <= 1:
        return parts[0] if parts else "shard"
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
    parent = re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(parts[:-1])).strip("_")
    if len(parent) > 48:
        parent = parent[-48:]
    return f"{parent}__{digest}__{parts[-1]}"


def shard_clean_stem(upstream_path: str) -> str:
    """Return a collision-free clean shard stem for .jsonl.zst / .stats.json outputs."""
    name = shard_local_name(upstream_path)
    for suffix in (".parquet", ".jsonl.zst", ".jsonl.gz", ".json.gz", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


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
    extra_targets: dict[str, int] | None = None,
    *,
    ocr_questions: Path | None = None,
    cot_loop_threshold: float | None = None,
) -> dict[str, list[Path]]:
    dirs = stage_dirs(plan, stage)
    work_dir = dirs["work_dir"]
    raw_dir = dirs["raw_dir"]
    clean_dir = dirs["clean_dir"]
    comps = [c for c in plan["components"] if c["stage"] == stage]
    selected_zsts: dict[str, list[Path]] = {}
    st_max_tok = stage_max_tokens(plan, stage)
    log(
        f"[stage:{stage}] max_tokens={st_max_tok} | work_dir={work_dir} | "
        f"clean_dir={clean_dir} | output={_resolve_repo_path(plan['stages'][stage]['output_parquet'])}"
    )

    for comp in comps:
        cid = comp["id"]
        comp_max_tok = stage_max_tokens(plan, stage, comp)
        quota = effective_quotas[cid]
        target_with_headroom = int(quota * headroom)
        if extra_targets and cid in extra_targets:
            target_with_headroom = max(target_with_headroom, int(extra_targets[cid]))
        done_map, collected = load_component_progress(comp, clean_dir=clean_dir)
        log(
            f"[stage:{stage}] Component {cid:22s} | collected={collected/1e9:.4f}B / "
            f"quota={quota/1e9:.4f}B (target={target_with_headroom/1e9:.4f}B, "
            f"max_tok={comp_max_tok}, rev={comp['revision'][:10]}, "
            f"done_shards={len(done_map)}/{len(comp['shards'])})"
        )

        if dry_run:
            selected_zsts[cid] = [Path(done_map[s["path"]]["output_zst"]) for s in comp["shards"] if s["path"] in done_map]
            continue

        remaining_shards = [s for s in comp["shards"] if s["path"] not in done_map]
        cursor = 0
        wave_idx = 0

        while collected < target_with_headroom and cursor < len(remaining_shards):
            check_pause()
            deficit = target_with_headroom - collected
            wave_n = _estimate_wave_shards(
                comp,
                deficit,
                len(done_map),
                collected,
                remaining_shards,
                cursor,
                dl_workers,
                max_tokens=comp_max_tok,
            )

            wave = remaining_shards[cursor : cursor + wave_n]
            cursor += wave_n
            wave_idx += 1
            wave_bytes = sum(int(s["size"]) for s in wave)
            raw_paths = [(s, raw_dir / slug(cid) / shard_local_name(s["path"])) for s in wave]
            pending_shards = sum(
                1 for s, raw_p in raw_paths
                if not (raw_p.exists() and raw_p.stat().st_size == int(s["size"]))
            )
            log(
                f"  [wave {wave_idx}] {cid}: downloading {len(wave)} shard(s) ({pending_shards} pending, "
                f"{wave_bytes/1e9:.2f} GB, continuous 16 MiB piece queue, {dl_workers} workers)..."
            )

            wave_items = [
                (
                    comp["repo"],
                    comp["revision"],
                    s["path"],
                    int(s["size"]),
                    str(s.get("sha256") or ""),
                    raw_p,
                )
                for s, raw_p in raw_paths
            ]
            for wave_try in range(1, 4):
                label = f"{cid} wave {wave_idx}" if wave_try == 1 else f"{cid} wave {wave_idx} (retry {wave_try}/3)"
                meter = WaveSpeedMeter(label, len(wave), wave_bytes, interval=1.0)
                meter.start()
                dl_ok = False
                try:
                    download_wave_work_queue(
                        wave_items,
                        endpoints=endpoints,
                        dl_workers=dl_workers,
                        meter=meter,
                    )
                    dl_ok = True
                    break
                except SystemExit:
                    raise
                except Exception as exc:
                    log(f"[wave-retry {wave_try}/3] {cid} wave {wave_idx}: {type(exc).__name__}: {exc}")
                    if wave_try == 3:
                        raise
                    time.sleep(3)
                finally:
                    meter.finish(ok=dl_ok)

            # Build Rust process-batch job manifest
            jobs = []
            cdir = clean_dir / slug(cid)
            cdir.mkdir(parents=True, exist_ok=True)
            for s, raw_p in raw_paths:
                stem = shard_clean_stem(s["path"])
                job = {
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
                    "max_tokens": comp_max_tok,
                    "min_quality": float(comp["min_quality"]),
                }
                if cot_loop_threshold is not None and comp["domain"] == "code_comp":
                    job["cot_loop_global_threshold"] = float(cot_loop_threshold)
                jobs.append(job)

            work_dir.mkdir(parents=True, exist_ok=True)
            batch_file = work_dir / f"_batch_{slug(cid)}_{wave_idx}.json"
            batch_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
            proc_cmd = [
                str(V3_BUILDER_EXE),
                "--threads",
                str(rust_threads),
                "process-batch",
                "--jobs-json",
                str(batch_file),
                "--tokenizer",
                str(_resolve_repo_path(plan["tokenizer_path"])),
                "--holdouts",
                str(_resolve_repo_path(plan["holdouts_path"])),
            ]
            if comp["adapter"] == "opencodereasoning_2" and ocr_questions is not None and ocr_questions.exists():
                proc_cmd.extend(["--ocr-questions", str(ocr_questions)])
            run_cmd(proc_cmd, f"Rust process-batch {cid} wave {wave_idx}")
            batch_file.unlink(missing_ok=True)

            # Update progress & optionally delete raw files after verified clean output
            for s, raw_p in raw_paths:
                stem = shard_clean_stem(s["path"])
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


def _run_stage_assemble(
    plan: dict,
    stage: str,
    effective_quotas: dict[str, int],
    selected_zsts: dict[str, list[Path]],
    rust_threads: int,
    sort_concurrency: int,
    export_fp128: Path | None,
    exclude_fp128: Path | None,
    out_jsonl: Path,
    report_json: Path,
) -> dict:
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
    dirs = stage_dirs(plan, stage)
    staging_dir = dirs["staging_dir"]
    st_cfg = plan["stages"][stage]
    stage_label = str(st_cfg.get("version_prefix") or f"pretrain_v3_wsd_{stage}")
    manifest = {
        "stage_name": stage_label,
        "seed": int(st_cfg["shuffle_seed"]),
        "output_jsonl": str(out_jsonl),
        "bucket_dir": str(staging_dir / f"buckets_{stage}"),
        "report_json": str(report_json),
        "export_fp128": str(export_fp128) if export_fp128 else None,
        "exclude_fp128": str(exclude_fp128) if exclude_fp128 else None,
        "sort_concurrency": sort_concurrency,
        "components": comps_manifest,
    }
    manifest_path = staging_dir / f"assemble_{stage}.manifest.json"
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
    return json.loads(report_json.read_text(encoding="utf-8"))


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
    *,
    endpoints: list[str] | None = None,
    dl_workers: int = 32,
    headroom: float = 1.12,
    delete_raw: bool = False,
    max_backfill_rounds: int = 2,
    ocr_questions: Path | None = None,
    cot_loop_threshold: float | None = None,
) -> dict:
    dirs = stage_dirs(plan, stage)
    work_dir = dirs["work_dir"]
    clean_dir = dirs["clean_dir"]
    staging_dir = dirs["staging_dir"]
    st_cfg = plan["stages"][stage]
    out_jsonl = _resolve_repo_path(st_cfg["output_jsonl"])
    out_parquet = _resolve_repo_path(st_cfg["output_parquet"])
    report_json = out_parquet.with_suffix(".report.json")
    verify_flag = work_dir / f"{stage}.verified.json"

    if out_parquet.exists() and verify_flag.exists():
        log(f"[skip] Stage {stage} already compiled and verified: {out_parquet}")
        return json.loads(report_json.read_text(encoding="utf-8"))

    if not out_jsonl.exists() or not report_json.exists():
        rep = _run_stage_assemble(
            plan, stage, effective_quotas, selected_zsts,
            rust_threads, sort_concurrency, export_fp128, exclude_fp128,
            out_jsonl, report_json,
        )
        # Post-dedup backfill: if cross-shard or cross-stage dedup created quota deficits
        # and upstream still has uncollected shards for those components, fetch extra shards
        # and re-assemble before compiling Parquet.
        comp_by_id = {c["id"]: c for c in plan["components"] if c["stage"] == stage}
        for bf_round in range(1, max(0, max_backfill_rounds) + 1):
            deficits = rep.get("quota_deficits") or {}
            if not deficits:
                break
            extra_targets: dict[str, int] = {}
            rolled_any = False
            for cid, deficit_tok in deficits.items():
                comp = comp_by_id.get(cid)
                if comp is None or deficit_tok <= 0:
                    continue
                done_map, collected = load_component_progress(comp, clean_dir=clean_dir)
                if len(done_map) < len(comp["shards"]):
                    extra_targets[cid] = max(
                        extra_targets.get(cid, 0),
                        collected + int(max(deficit_tok, 1) * 1.25),
                    )
                    continue
                # Component shards are exhausted: roll post-dedup deficit along overflow_to chain.
                target_id = comp.get("overflow_to")
                visited = {cid}
                while target_id and target_id not in visited and target_id in comp_by_id:
                    visited.add(target_id)
                    ov_comp = comp_by_id[target_id]
                    ov_done, ov_collected = load_component_progress(ov_comp, clean_dir=clean_dir)
                    if len(ov_done) < len(ov_comp["shards"]) or ov_collected >= effective_quotas[target_id] + deficit_tok:
                        log(
                            f"[backfill overflow] {cid} exhausted after dedup (deficit {deficit_tok/1e6:.1f}M) "
                            f"-> rolling post-dedup quota into {target_id}"
                        )
                        effective_quotas[cid] = max(0, int(effective_quotas[cid]) - int(deficit_tok))
                        effective_quotas[target_id] = int(effective_quotas[target_id]) + int(deficit_tok)
                        rolled_any = True
                        if len(ov_done) < len(ov_comp["shards"]):
                            needed = max(int(effective_quotas[target_id] * headroom), ov_collected + int(deficit_tok * 1.25))
                            extra_targets[target_id] = max(extra_targets.get(target_id, 0), needed)
                        break
                    target_id = ov_comp.get("overflow_to")
            if not extra_targets and not rolled_any:
                break
            if extra_targets and endpoints:
                log(
                    f"[backfill round {bf_round}/{max_backfill_rounds}] {stage}: acquiring extra shards for "
                    f"{len(extra_targets)} deficit component(s): "
                    + ", ".join(f"{k}(target={extra_targets[k]/1e9:.3f}B)" for k in sorted(extra_targets))
                )
                selected_zsts = acquire_stage(
                    plan=plan,
                    stage=stage,
                    effective_quotas=effective_quotas,
                    endpoints=endpoints,
                    dl_workers=dl_workers,
                    rust_threads=rust_threads,
                    headroom=headroom,
                    delete_raw=delete_raw,
                    dry_run=False,
                    extra_targets=extra_targets,
                    ocr_questions=ocr_questions,
                    cot_loop_threshold=cot_loop_threshold,
                )
            elif not rolled_any:
                break
            out_jsonl.unlink(missing_ok=True)
            report_json.unlink(missing_ok=True)
            bucket_dir = staging_dir / f"buckets_{stage}"
            if bucket_dir.exists():
                shutil.rmtree(bucket_dir, ignore_errors=True)
            rep = _run_stage_assemble(
                plan, stage, effective_quotas, selected_zsts,
                rust_threads, sort_concurrency, export_fp128, exclude_fp128,
                out_jsonl, report_json,
            )

    # Compile to aligned 1GiB Parquet using existing dataset_compiler
    # v3_wsd_builder emits a uniform 9-column schema on every row, so --pre-scan false
    # avoids a redundant full-file JSON parse pass while still producing exact 1GiB
    # aligned row groups and footer metadata in a single pass.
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
            "--pre-scan",
            "false",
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

    # Enrich .report.json atomically with per-stage max_tokens, pinned revisions,
    # decontamination/hygiene/loop filter stats, length-bucket histograms, and Parquet SHA-256
    # BEFORE writing verify_flag so an interrupt during hashing never leaves an un-enriched report skipped.
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    rep["max_tokens"] = stage_max_tokens(plan, stage)
    rep["tokenizer_path"] = plan["tokenizer_path"]
    rep["holdouts_path"] = plan["holdouts_path"]
    if st_cfg.get("version_prefix"):
        rep["version_prefix"] = st_cfg["version_prefix"]
    if cot_loop_threshold is not None:
        rep["cot_loop_global_threshold"] = float(cot_loop_threshold)
    if out_parquet.exists():
        rep["output_parquet"] = str(out_parquet)
        rep["output_parquet_bytes"] = out_parquet.stat().st_size
        rep["output_parquet_sha256"] = sha256_file(out_parquet)
    rep["filter_audit"] = aggregate_stage_filter_audit(plan, stage, clean_dir=clean_dir)
    rep_tmp = Path(str(report_json) + ".tmp")
    rep_tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _win_retry(lambda: os.replace(rep_tmp, report_json))

    work_dir.mkdir(parents=True, exist_ok=True)
    vf_tmp = Path(str(verify_flag) + ".tmp")
    vf_tmp.write_text(
        json.dumps(
            {
                "stage": stage,
                "parquet": str(out_parquet),
                "output_parquet_sha256": rep.get("output_parquet_sha256"),
                "verified_rows_sampled": 10000,
                "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _win_retry(lambda: os.replace(vf_tmp, verify_flag))

    if not keep_jsonl and out_jsonl.exists():
        log(f"[cleanup] Removing intermediate uncompressed JSONL {out_jsonl} (Parquet verified)")
        out_jsonl.unlink()

    return rep


def main() -> None:
    global LOG_PATH, _LOG_TO_FILE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN_PATH, help="Plan JSON path (default: dataset/v3_wsd_50b/plan.json)")
    p.add_argument("--stage", choices=["both", "decay", "stable"], default="both")
    p.add_argument("--download-workers", type=int, default=32, help="Concurrent HTTP download workers per wave (shards x range slices)")
    p.add_argument("--rust-threads", type=int, default=24, help="Rayon threads for v3_wsd_builder")
    p.add_argument("--sort-concurrency", type=int, default=4, help="Parallel 64-bucket in-memory sorts (keep <=4 for 50GB RAM)")
    p.add_argument("--headroom", type=float, default=1.12, help="Collection safety margin over quota for cross-shard/cross-stage dedup")
    p.add_argument("--max-backfill-rounds", type=int, default=2, help="Maximum post-dedup backfill rounds for components with remaining upstream shards")
    p.add_argument("--delete-raw-after-clean", action="store_true", help="Delete raw downloaded shard after verified .jsonl.zst creation")
    p.add_argument("--keep-jsonl", action="store_true", help="Keep intermediate uncompressed .jsonl after Parquet verification")
    p.add_argument("--hf-endpoint", default="https://hf-mirror.com", help="Primary HuggingFace mirror/endpoint (default: https://hf-mirror.com)")
    p.add_argument("--allow-hf-fallback", action="store_true", help="Fallback to https://huggingface.co if the primary endpoint fails")
    p.add_argument(
        "--ocr-questions",
        type=Path,
        default=None,
        help="Optional JSONL question bank for inline OCR2 hydration (auto-uses ocr_questions.jsonl when present)",
    )
    p.add_argument(
        "--exclude-fp128",
        type=Path,
        default=None,
        help="Optional 128-bit fingerprint exclusion file (e.g. stable_fp128.bin exported from frozen Stable 40B)",
    )
    p.add_argument(
        "--cot-loop-threshold",
        type=float,
        default=None,
        help="Optional override for global unique 5-gram ratio floor on code_comp (default: calibrated 0.72 global + 0.70 window)",
    )
    p.add_argument("--dry-run", action="store_true", help="Run preflight & print current progress without downloading")
    args = p.parse_args()

    plan_path = _resolve_repo_path(args.plan)
    if not plan_path.exists():
        raise FileNotFoundError(f"Plan file missing: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    for req_p in (
        V3_BUILDER_EXE,
        COMPILER_EXE,
        _resolve_repo_path(plan["tokenizer_path"]),
        _resolve_repo_path(plan["holdouts_path"]),
    ):
        if not req_p.exists():
            raise FileNotFoundError(f"Required asset missing: {req_p}")

    ocr_questions: Path | None = None
    if args.ocr_questions is not None:
        ocr_questions = _resolve_repo_path(args.ocr_questions)
        if not ocr_questions.exists():
            raise FileNotFoundError(f"OCR question bank missing: {ocr_questions}")
    elif DEFAULT_OCR_QUESTIONS.exists():
        ocr_questions = DEFAULT_OCR_QUESTIONS

    exclude_fp_override: Path | None = None
    if args.exclude_fp128 is not None:
        exclude_fp_override = _resolve_repo_path(args.exclude_fp128)
        if not exclude_fp_override.exists():
            raise FileNotFoundError(f"exclude_fp128 file missing: {exclude_fp_override}")

    stages_to_run = ["decay", "stable"] if args.stage == "both" else [args.stage]
    if len(stages_to_run) == 1:
        LOG_PATH = stage_dirs(plan, stages_to_run[0])["log_path"]
    _LOG_TO_FILE = not args.dry_run

    free_gb = shutil.disk_usage(ROOT).free / 1e9
    endpoints = [args.hf_endpoint.rstrip("/")]
    if args.allow_hf_fallback and "https://huggingface.co" not in endpoints:
        endpoints.append("https://huggingface.co")
    max_tok_map = {st: stage_max_tokens(plan, st) for st in plan.get("stages", {})}
    log(
        f"Instinct V3 WSD Builder | plan={plan_path.name} | Free disk: {free_gb:.1f} GB | "
        f"max_tokens={max_tok_map} | rust_threads={args.rust_threads} | dl_workers={args.download_workers} | "
        f"endpoints={endpoints} | ocr_questions={ocr_questions or 'none'} | "
        f"exclude_fp128={exclude_fp_override or 'auto'} | cot_loop_threshold={args.cot_loop_threshold or 'default(0.72/0.70)'}"
    )
    if free_gb < 350 and not args.dry_run:
        log("[WARNING] Less than 350 GB free disk space; ensure --delete-raw-after-clean is enabled.")

    # Preflight: 100% recall check on all 2,916 benchmark holdouts
    run_cmd(
        [
            str(V3_BUILDER_EXE),
            "self-test-holdouts",
            "--holdouts",
            str(_resolve_repo_path(plan["holdouts_path"])),
        ],
        "Holdout 13-gram self-test (LCB v6 + HE+ + MBPP+ + GSM8K)",
    )

    effective_quotas = {c["id"]: int(c["quota"]) for c in plan["components"]}
    reports = {}

    # Always process Decay before Stable when running 'both' so decay_fp128.bin
    # guarantees 0 cross-stage duplicates during Stable assembly.
    for stage in stages_to_run:
        dirs = stage_dirs(plan, stage)
        decay_fp = stage_dirs(plan, "decay")["staging_dir"] / "decay_fp128.bin"
        log(f"================ STAGE: {stage.upper()} (max_tokens={stage_max_tokens(plan, stage)}) ================")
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
            ocr_questions=ocr_questions,
            cot_loop_threshold=args.cot_loop_threshold,
        )
        if args.dry_run:
            audit = aggregate_stage_filter_audit(plan, stage, clean_dir=dirs["clean_dir"])
            log(
                f"[dry-run:{stage}] shards_processed={audit['shards_processed']} | "
                f"kept_rows={audit['kept_rows']:,} | kept_tokens={audit['kept_tokens']/1e9:.4f}B | "
                f"target_tokens={int(plan['stages'][stage]['target_tokens'])/1e9:.4f}B | "
                f"summary_json={resolve_summary_path(plan, stages_to_run)}"
            )
            continue
        stage_exclude_fp = exclude_fp_override
        if stage_exclude_fp is None and stage == "stable" and decay_fp.exists():
            stage_exclude_fp = decay_fp
        rep = assemble_and_compile_stage(
            plan=plan,
            stage=stage,
            effective_quotas=effective_quotas,
            selected_zsts=zsts,
            rust_threads=args.rust_threads,
            sort_concurrency=args.sort_concurrency,
            export_fp128=decay_fp if stage == "decay" else None,
            exclude_fp128=stage_exclude_fp,
            keep_jsonl=args.keep_jsonl,
            endpoints=endpoints,
            dl_workers=args.download_workers,
            headroom=args.headroom,
            delete_raw=args.delete_raw_after_clean,
            max_backfill_rounds=args.max_backfill_rounds,
            ocr_questions=ocr_questions,
            cot_loop_threshold=args.cot_loop_threshold,
        )
        reports[stage] = rep

    if not args.dry_run and reports:
        summary_path = resolve_summary_path(plan, stages_to_run)
        summary = {
            "name": plan.get("name", "instinct_v3_wsd_50b"),
            "plan_path": str(plan_path),
            "tokenizer": plan["tokenizer_path"],
            "max_tokens": plan["max_tokens"],
            "max_tokens_by_stage": {st: stage_max_tokens(plan, st) for st in plan.get("stages", {})},
            "holdouts": plan["holdouts_path"],
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stages": reports,
            "total_tokens": sum(int(r["total_tokens"]) for r in reports.values()),
            "total_rows": sum(int(r["total_rows"]) for r in reports.values()),
        }
        summary_tmp = Path(str(summary_path) + ".tmp")
        summary_tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        _win_retry(lambda: os.replace(summary_tmp, summary_path))
        log(f"[ALL DONE] Summary written to {summary_path} | Total V3 tokens: {summary['total_tokens']/1e9:.4f}B")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        log(f"[FATAL] {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise

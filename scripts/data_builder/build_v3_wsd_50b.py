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

V3_BUILDER_EXE = ROOT / "scripts/data_builder/v3_wsd_builder/target/release/v3_wsd_builder.exe"
COMPILER_EXE = ROOT / "dataset_compiler/target/release/dataset_compiler.exe"
USER_AGENT = "Instinct-V3-WSD-Builder/1.0"


LOG_PATH = WORK / "build.log"
_ACTIVE_METER_LOCK = threading.Lock()
_ACTIVE_METER: "WaveSpeedMeter | None" = None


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


_EST_V3_TOK_PER_BYTE = {
    "ultradata_l2": 0.28,
    "ultradata_l3": 0.20,
    "stackv2_edu": 0.20,
    "finemath": 0.30,
    "megamath": 0.25,
    "fineweb_en": 0.25,
    "fineweb_zh": 0.25,
    "opencodereasoning": 0.08,
    "opencodereasoning_2": 0.045,
    "codeforces_cots": 0.01,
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
) -> dict[str, list[Path]]:
    comps = [c for c in plan["components"] if c["stage"] == stage]
    selected_zsts: dict[str, list[Path]] = {}

    for comp in comps:
        cid = comp["id"]
        quota = effective_quotas[cid]
        target_with_headroom = int(quota * headroom)
        if extra_targets and cid in extra_targets:
            target_with_headroom = max(target_with_headroom, int(extra_targets[cid]))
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
            deficit = target_with_headroom - collected
            wave_n = _estimate_wave_shards(comp, deficit, len(done_map), collected, remaining_shards, cursor, dl_workers)

            wave = remaining_shards[cursor : cursor + wave_n]
            cursor += wave_n
            wave_idx += 1
            wave_bytes = sum(int(s["size"]) for s in wave)
            raw_paths = [(s, RAW_DIR / slug(cid) / shard_local_name(s["path"])) for s in wave]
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
            cdir = CLEAN_DIR / slug(cid)
            cdir.mkdir(parents=True, exist_ok=True)
            for s, raw_p in raw_paths:
                stem = shard_clean_stem(s["path"])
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
    manifest = {
        "stage_name": f"pretrain_v3_wsd_{stage}",
        "seed": int(plan["stages"][stage]["shuffle_seed"]),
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
            if not deficits or not endpoints:
                break
            extra_targets: dict[str, int] = {}
            for cid, deficit_tok in deficits.items():
                comp = comp_by_id.get(cid)
                if comp is None:
                    continue
                done_map, collected = load_component_progress(comp)
                if len(done_map) >= len(comp["shards"]):
                    continue
                extra_targets[cid] = collected + int(max(deficit_tok, 1) * 1.25)
            if not extra_targets:
                break
            log(
                f"[backfill round {bf_round}/{max_backfill_rounds}] {stage}: acquiring extra shards for "
                f"{len(extra_targets)} deficit component(s): "
                + ", ".join(f"{k}(-{deficits[k]/1e6:.1f}M)" for k in sorted(extra_targets))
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
            )
            out_jsonl.unlink(missing_ok=True)
            report_json.unlink(missing_ok=True)
            bucket_dir = STAGING_DIR / f"buckets_{stage}"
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
    p.add_argument("--download-workers", type=int, default=32, help="Concurrent HTTP download workers per wave (shards x range slices)")
    p.add_argument("--rust-threads", type=int, default=24, help="Rayon threads for v3_wsd_builder")
    p.add_argument("--sort-concurrency", type=int, default=4, help="Parallel 64-bucket in-memory sorts (keep <=4 for 50GB RAM)")
    p.add_argument("--headroom", type=float, default=1.12, help="Collection safety margin over quota for cross-shard/cross-stage dedup")
    p.add_argument("--max-backfill-rounds", type=int, default=2, help="Maximum post-dedup backfill rounds for components with remaining upstream shards")
    p.add_argument("--delete-raw-after-clean", action="store_true", help="Delete raw downloaded shard after verified .jsonl.zst creation")
    p.add_argument("--keep-jsonl", action="store_true", help="Keep intermediate uncompressed .jsonl after Parquet verification")
    p.add_argument("--hf-endpoint", default="https://hf-mirror.com", help="Primary HuggingFace mirror/endpoint (default: https://hf-mirror.com)")
    p.add_argument("--allow-hf-fallback", action="store_true", help="Fallback to https://huggingface.co if the primary endpoint fails")
    p.add_argument("--dry-run", action="store_true", help="Run preflight & print current progress without downloading")
    args = p.parse_args()

    for req_p in (PLAN_PATH, V3_BUILDER_EXE, COMPILER_EXE, ROOT / "model_v3/tokenizer.json"):
        if not req_p.exists():
            raise FileNotFoundError(f"Required asset missing: {req_p}")

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    endpoints = [args.hf_endpoint.rstrip("/")]
    if args.allow_hf_fallback and "https://huggingface.co" not in endpoints:
        endpoints.append("https://huggingface.co")
    log(
        f"Instinct V3 50B WSD Builder | Free disk: {free_gb:.1f} GB | "
        f"rust_threads={args.rust_threads} | dl_workers={args.download_workers} | endpoints={endpoints}"
    )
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
            endpoints=endpoints,
            dl_workers=args.download_workers,
            headroom=args.headroom,
            delete_raw=args.delete_raw_after_clean,
            max_backfill_rounds=args.max_backfill_rounds,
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
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        log(f"[FATAL] {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise

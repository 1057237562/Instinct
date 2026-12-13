#!/usr/bin/env python3
"""Parallel, resumable, SHA-256-verified downloader for remote Instinct checkpoints.

Supports three interchangeable download channels sharing the same 8 MiB chunk state
(switch channels or worker counts mid-download without losing a single verified chunk):

  1. ``jupyter`` (FAST — AutoDL JupyterLab HTTPS parallel HTTP Range streams):
     Pass ``--jupyter-url "https://<host>/lab?token=..."`` (copy straight from AutoDL
     Console -> JupyterLab) or set ``INSTINCT_JUPYTER_URL``. Can also auto-discover via
     ``data_relay/config.toml`` when a valid AutoDL token is present.
     Bypasses AutoDL's throttled SSH jump gateway (~0.1 MiB/s) and streams 16-32
     parallel HTTPS Range connections directly from JupyterLab's ``/files/`` handler.

  2. ``push`` (FAST — AutoDL outbound parallel HTTP push -> local chunk receiver):
     Pass ``--push-url "http(s)://<public-tunnel-host:port>"`` (e.g. SakuraFrp or any
     public tunnel forwarding to ``--listen-port 7801``) or set ``INSTINCT_PUSH_URL``.
     Starts a local multithreaded HTTP chunk receiver guarded by a one-time random
     256-bit Bearer token + per-chunk SHA-256 check, and launches 16 parallel outbound
     push workers on the remote server over the SSH control channel.

  3. ``ssh`` (Fallback — parallel SSH byte-range workers, works with SSH password only).

Security & safety:
- Never stores SSH passwords or Jupyter/AutoDL tokens on disk.
- Verifies exact full-file SHA-256 against remote ``SHA256SUMS.json`` before atomically
  replacing the destination file.
- Strictly read-only on the remote host (never touches running training processes).
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HOST = "connect.westc.seetacloud.com"
DEFAULT_PORT = 11015
DEFAULT_USER = "root"

STAGE_PRESETS = {
    "stage1": {
        "remote_dir": "/root/autodl-tmp/stage1_final",
        "weights_name": "pretrain_v3_wsd_stable_ckpt5_1536.npz",
        "resume_name": "pretrain_v3_wsd_stable_ckpt5_1536_resume.npz",
        "weights_dst": "out/pretrain_v3_wsd_stable_ckpt5_1536.npz",
        "resume_dst": "checkpoints/pretrain_v3_wsd_stable_ckpt5_1536_resume.npz",
        "manifest_dst": "checkpoints/pretrain_v3_wsd_stable_ckpt5_1536.SHA256SUMS.json",
    },
    "stage2": {
        "remote_dir": "/root/instinct-runtime",
        "weights_name": "out/pretrain_v3_wsd_decay_16k_v2_1536.npz",
        "resume_name": "checkpoints/pretrain_v3_wsd_decay_16k_v2_1536_resume.npz",
        "weights_dst": "out/pretrain_v3_wsd_decay_16k_v2_1536.npz",
        "resume_dst": "checkpoints/pretrain_v3_wsd_decay_16k_v2_1536_resume.npz",
        "manifest_dst": "checkpoints/pretrain_v3_wsd_decay_16k_v2_1536.SHA256SUMS.json",
    },
}


# ---------------------------------------------------------------------------
# SSH helpers (Windows PowerShell 5.1 safe: always base64-encoded UTF-8 LF)
# ---------------------------------------------------------------------------

def _make_ssh_env(password: Optional[str]) -> tuple[dict[str, str], Optional[Path]]:
    env = dict(os.environ)
    if not password:
        return env, None
    env["INSTINCT_SSH_PW"] = password
    if os.name == "nt":
        fd, name = tempfile.mkstemp(prefix="instinct_dl_askpass_", suffix=".cmd")
        os.close(fd)
        ask = Path(name)
        ask.write_text(
            "@python -c \"import os,sys; sys.stdout.write(os.environ['INSTINCT_SSH_PW'] + '\\n')\"\r\n",
            encoding="ascii",
        )
    else:
        fd, name = tempfile.mkstemp(prefix="instinct_dl_askpass_", suffix=".sh")
        os.close(fd)
        ask = Path(name)
        ask.write_text("#!/bin/sh\nprintf '%s\\n' \"$INSTINCT_SSH_PW\"\n", encoding="ascii")
        os.chmod(ask, 0o700)
    env["SSH_ASKPASS"] = str(ask)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env.setdefault("DISPLAY", "dummy:0")
    return env, ask


def _ssh_base(user: str, host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "BatchMode=no",
        "-o",
        "PubkeyAuthentication=no",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "Compression=no",
        f"{user}@{host}",
    ]


def _ssh_run_script(
    user: str,
    host: str,
    port: int,
    script: str,
    env: dict[str, str],
    *,
    timeout: Optional[int] = 60,
) -> bytes:
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    res = subprocess.run(
        [*_ssh_base(user, host, port), f"printf %s {b64} | base64 -d | bash"],
        env=env,
        capture_output=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Remote SSH command failed (rc={res.returncode}): {err}")
    return res.stdout


# ---------------------------------------------------------------------------
# AutoDL Jupyter URL parsing & optional auto-discovery from data_relay/config.toml
# ---------------------------------------------------------------------------

def parse_jupyter_url(raw_url: str) -> tuple[str, str]:
    """Extract (https://host[:port][subpath], token) from any pasted AutoDL JupyterLab URL."""
    url = raw_url.strip()
    if not url:
        raise ValueError("Empty Jupyter URL")
    if "://" not in url:
        url = "https://" + url
    parsed = urllib.parse.urlsplit(url)
    if not parsed.netloc:
        raise ValueError(f"Invalid Jupyter URL (missing host): {raw_url!r}")
    qs = urllib.parse.parse_qs(parsed.query)
    token = (qs.get("token") or [""])[0].strip()
    path = parsed.path or ""
    for marker in ("/lab", "/tree", "/files", "/api/"):
        pos = path.find(marker)
        if pos >= 0:
            path = path[:pos]
            break
    path = path.rstrip("/")
    base = f"{parsed.scheme or 'https'}://{parsed.netloc}{path}"
    return base.rstrip("/"), token


def discover_jupyter_from_relay_config(
    config_path: Path,
    *,
    match_host: str = DEFAULT_HOST,
    match_port: int = DEFAULT_PORT,
) -> Optional[tuple[str, str]]:
    """Try AutoDL API via data_relay/config.toml without logging any tokens."""
    if not config_path.is_file():
        return None
    try:
        import tomllib
        cfg = tomllib.loads(config_path.read_text(encoding="utf-8")).get("autodl", {})
    except Exception:
        return None

    trials: list[tuple[str, str, dict[str, str]]] = []
    if cfg.get("console_token"):
        trials.append((
            "console",
            "https://www.autodl.com/api/v1/instance",
            {"Authorization": str(cfg["console_token"]), "AppVersion": "0.0.0"},
        ))
    if cfg.get("dev_token"):
        trials.append((
            "pro",
            "https://api.autodl.com/api/v1/dev/instance/pro/list",
            {"Authorization": str(cfg["dev_token"])},
        ))

    for _, url, headers in trials:
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps({"page_index": 1, "page_size": 50}).encode("utf-8"),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if body.get("code") != "Success":
                continue
            data = body.get("data") or {}
            items = data.get("list") if isinstance(data, dict) else data
            if not isinstance(items, list):
                continue
            for item in items:
                if item.get("status") != "running":
                    continue
                ssh_port = str(item.get("ssh_port") or "")
                ssh_cmd = str(item.get("ssh_command") or "")
                proxy_host = str(item.get("proxy_host") or "")
                if str(match_port) in (ssh_port, ssh_cmd) or (match_host and match_host in proxy_host):
                    domain = str(item.get("jupyter_domain") or "").strip()
                    token = str(item.get("jupyter_token") or "").strip()
                    if domain and token:
                        base = domain if "://" in domain else f"https://{domain}"
                        return base.rstrip("/"), token
        except Exception:
            continue
    return None


def _jupyter_rel_candidates(remote_path: str) -> list[str]:
    """Map an absolute Linux path (e.g. /root/autodl-tmp/stage1_final/x.npz) to Jupyter /files/ paths."""
    clean = remote_path.lstrip("/")
    cands: list[str] = []
    if clean.startswith("root/"):
        cands.append(clean[len("root/"):])
    if clean.startswith("root/autodl-tmp/"):
        cands.append(clean[len("root/autodl-tmp/"):])
    cands.append(clean)
    seen: set[str] = set()
    out: list[str] = []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def fetch_jupyter_token_via_ssh(
    ssh_user: str,
    ssh_host: str,
    ssh_port: int,
    ssh_env: dict[str, str],
) -> str:
    """Read the running JupyterLab server token over SSH (no secrets stored on disk)."""
    import re
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cat /root/.local/share/jupyter/runtime/jpserver-*.json 2>/dev/null || true\n"
        "echo ''\n"
        "cat /init/jupyter/jupyter_config.py 2>/dev/null || true\n"
    )
    txt = _ssh_run_script(ssh_user, ssh_host, ssh_port, script, ssh_env, timeout=30).decode("utf-8", errors="replace")
    m = re.search(r'"token"\s*:\s*"([^"]+)"', txt)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"token\s*=\s*['\"]([^'\"]+)['\"]", txt)
    if m2:
        return m2.group(1).strip()
    return ""


def build_jupyter_file_url(base: str, token: str, rel_path: str) -> str:
    quoted = urllib.parse.quote(rel_path.lstrip("/"), safe="/")
    if token:
        return f"{base.rstrip('/')}/files/{quoted}?token={urllib.parse.quote(token)}"
    return f"{base.rstrip('/')}/files/{quoted}"


def resolve_jupyter_file_url(base: str, token: str, remote_path: str) -> tuple[str, Optional[int]]:
    """Probe Jupyter /files/ candidates and verify byte-range serving."""
    last_err = None
    headers = {"Range": "bytes=0-0"}
    if token:
        headers["Authorization"] = f"token {token}"
    for rel in _jupyter_rel_candidates(remote_path):
        url = build_jupyter_file_url(base, token, rel)
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                resp.read(1)
                cr = resp.headers.get("Content-Range") or ""
                total = None
                if "/" in cr:
                    try:
                        total = int(cr.rsplit("/", 1)[1])
                    except ValueError:
                        total = None
                if total is None:
                    cl = resp.headers.get("Content-Length")
                    if cl and resp.status == 200:
                        total = int(cl)
                return url, total
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        f"Could not access {remote_path} via JupyterLab at {base}: {last_err}\n"
        "Verify the JupyterLab URL/token from AutoDL Console -> JupyterLab."
    )


# ---------------------------------------------------------------------------
# Shared resumable 8 MiB chunk state & SHA-256 verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ChunkState:
    """Thread-safe persistent chunk bitmap shared across all download channels."""

    def __init__(
        self,
        local_dst: Path,
        expected_bytes: int,
        expected_sha256: Optional[str],
        chunk_bytes: int,
    ) -> None:
        self.local_dst = local_dst
        self.part_path = local_dst.with_suffix(local_dst.suffix + ".part")
        self.state_path = local_dst.with_suffix(local_dst.suffix + ".chunks.json")
        self.expected_bytes = expected_bytes
        self.expected_sha256 = expected_sha256
        self.chunk_bytes = chunk_bytes
        self.num_chunks = max(1, (expected_bytes + chunk_bytes - 1) // chunk_bytes)
        self.done: set[int] = set()
        self._lock = threading.Lock()
        self._last_save = 0.0
        self._load_or_init()

    def _load_or_init(self) -> None:
        self.local_dst.parent.mkdir(parents=True, exist_ok=True)
        loaded = False
        if self.part_path.is_file() and self.part_path.stat().st_size == self.expected_bytes:
            if self.state_path.is_file():
                try:
                    raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                    if (
                        raw.get("expected_bytes") == self.expected_bytes
                        and raw.get("chunk_bytes") == self.chunk_bytes
                        and (not self.expected_sha256 or raw.get("expected_sha256") == self.expected_sha256)
                    ):
                        self.done = {int(i) for i in raw.get("done", []) if 0 <= int(i) < self.num_chunks}
                        loaded = True
                except Exception:
                    loaded = False
            # Also import progress from legacy .ranges.json if present!
            legacy_ranges = self.local_dst.with_suffix(self.local_dst.suffix + ".ranges.json")
            if not loaded and legacy_ranges.is_file():
                try:
                    raw = json.loads(legacy_ranges.read_text(encoding="utf-8"))
                    if raw.get("expected_bytes") == self.expected_bytes:
                        imported: set[int] = set()
                        for s in raw.get("stripes", []):
                            st, cur = int(s["start"]), int(s["cur"])
                            for idx in range(st // self.chunk_bytes, self.num_chunks):
                                c_start = idx * self.chunk_bytes
                                c_end = min(self.expected_bytes, c_start + self.chunk_bytes)
                                if c_start >= st and c_end <= cur:
                                    imported.add(idx)
                        if imported:
                            self.done = imported
                            loaded = True
                            print(
                                f"[RESUME] Imported {len(imported)} completed chunks "
                                f"({self.completed_bytes() / 1024**2:.1f} MiB) from previous .ranges.json",
                                flush=True,
                            )
                except Exception:
                    pass

        if not loaded:
            with self.part_path.open("wb") as f:
                if self.expected_bytes > 0:
                    f.seek(self.expected_bytes - 1)
                    f.write(b"\x00")
            self.done = set()
        self.save(force=True)

    def chunk_bounds(self, idx: int) -> tuple[int, int]:
        start = idx * self.chunk_bytes
        end = min(self.expected_bytes, start + self.chunk_bytes)
        return start, end

    def missing_chunks(self) -> list[int]:
        with self._lock:
            return [i for i in range(self.num_chunks) if i not in self.done]

    def completed_bytes(self) -> int:
        with self._lock:
            total = 0
            for idx in self.done:
                s, e = self.chunk_bounds(idx)
                total += e - s
            return total

    def mark_done(self, idx: int) -> None:
        with self._lock:
            self.done.add(idx)
            self._save_locked(force=False)

    def save(self, force: bool = False) -> None:
        with self._lock:
            self._save_locked(force=force)

    def _save_locked(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_save) < 3.0:
            return
        self._last_save = now
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({
                "expected_bytes": self.expected_bytes,
                "expected_sha256": self.expected_sha256,
                "chunk_bytes": self.chunk_bytes,
                "done": sorted(self.done),
            }),
            encoding="utf-8",
        )
        os.replace(tmp, self.state_path)

    def finalize(self) -> str:
        self.save(force=True)
        if len(self.done) != self.num_chunks:
            raise RuntimeError(
                f"Incomplete download for {self.local_dst.name}: "
                f"{len(self.done)}/{self.num_chunks} chunks done"
            )
        t0 = time.monotonic()
        got = sha256_file(self.part_path)
        if self.expected_sha256 and got != self.expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch on {self.part_path}: got {got}, expected {self.expected_sha256}"
            )
        os.replace(self.part_path, self.local_dst)
        self.state_path.unlink(missing_ok=True)
        legacy = self.local_dst.with_suffix(self.local_dst.suffix + ".ranges.json")
        legacy.unlink(missing_ok=True)
        print(
            f"[OK] {self.local_dst} ({self.expected_bytes / 1024**3:.3f} GiB) "
            f"SHA-256 verified ({got[:16]}...) in {time.monotonic() - t0:.1f}s hash check.",
            flush=True,
        )
        return got


class ProgressMeter:
    def __init__(self, label: str, expected_bytes: int, initial_bytes: int, workers: int) -> None:
        self.label = label
        self.expected_bytes = expected_bytes
        self.initial_bytes = initial_bytes
        self.session_bytes = 0
        self.workers = workers
        self.t0 = time.monotonic()
        self.last_log = self.t0
        self._lock = threading.Lock()
        self._window: list[tuple[float, int]] = [(self.t0, 0)]

    def add(self, n: int, *, force_log: bool = False) -> None:
        with self._lock:
            self.session_bytes += n
            now = time.monotonic()
            self._window.append((now, self.session_bytes))
            cutoff = now - 15.0
            while len(self._window) > 2 and self._window[0][0] < cutoff:
                self._window.pop(0)
            if not force_log and (now - self.last_log) < 5.0:
                return
            self.last_log = now
            done = min(self.expected_bytes, self.initial_bytes + self.session_bytes)
            w_dt = max(now - self._window[0][0], 1e-3)
            w_bytes = self.session_bytes - self._window[0][1]
            rate = w_bytes / w_dt
            avg = self.session_bytes / max(now - self.t0, 1e-3)
            eff = rate if w_dt >= 2.0 else avg
            pct = 100.0 * done / max(self.expected_bytes, 1)
            rem = max(0, self.expected_bytes - done)
            eta = rem / max(eff, 1.0)
            eta_s = f"{int(eta // 60)}m{int(eta % 60):02d}s" if eta >= 60 else f"{eta:.0f}s"
            print(
                f"  [{self.label}] {done / 1024**3:.3f}/{self.expected_bytes / 1024**3:.3f} GiB "
                f"({pct:5.1f}%) | {eff / 1024**2:6.2f} MiB/s (avg {avg / 1024**2:.2f}) | ETA {eta_s}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Channel 1: JupyterLab HTTPS parallel Range downloader (keep-alive pool)
# ---------------------------------------------------------------------------

def download_via_jupyter(
    file_url: str,
    state: ChunkState,
    *,
    token: str = "",
    workers: int = 16,
    max_retries: int = 6,
) -> None:
    import requests
    from requests.adapters import HTTPAdapter

    missing = state.missing_chunks()
    if not missing:
        return

    meter = ProgressMeter(state.local_dst.name, state.expected_bytes, state.completed_bytes(), workers)
    work_q: queue.Queue[int] = queue.Queue()
    for idx in missing:
        work_q.put(idx)

    tls_local = threading.local()

    def get_session() -> requests.Session:
        sess = getattr(tls_local, "sess", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=workers + 4, pool_maxsize=workers + 4)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            tls_local.sess = sess
        return sess

    def worker() -> None:
        sess = get_session()
        with state.part_path.open("r+b") as fh:
            while True:
                try:
                    idx = work_q.get_nowait()
                except queue.Empty:
                    return
                start, end = state.chunk_bounds(idx)
                expected_len = end - start
                last_err: Optional[Exception] = None
                for attempt in range(1, max_retries + 1):
                    try:
                        headers = {"Range": f"bytes={start}-{end - 1}"}
                        if token:
                            headers["Authorization"] = f"token {token}"
                        with sess.get(file_url, headers=headers, stream=True, timeout=(15, 60)) as resp:
                            if resp.status_code not in (200, 206):
                                raise RuntimeError(f"HTTP {resp.status_code} for chunk {idx}")
                            if resp.status_code == 200 and start != 0:
                                raise RuntimeError(
                                    "Server ignored HTTP Range header (returned 200 instead of 206); "
                                    "cannot use parallel Range channel on this endpoint."
                                )
                            fh.seek(start)
                            got = 0
                            for block in resp.iter_content(chunk_size=256 * 1024):
                                if not block:
                                    continue
                                take = min(len(block), expected_len - got)
                                if take <= 0:
                                    break
                                fh.write(block[:take])
                                got += take
                                meter.add(take)
                                if got >= expected_len:
                                    break
                            if got != expected_len:
                                raise RuntimeError(f"Short read on chunk {idx}: {got} != {expected_len}")
                        fh.flush()
                        state.mark_done(idx)
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        time.sleep(min(1.5 * attempt, 8.0))
                if last_err is not None:
                    raise RuntimeError(f"Chunk {idx} failed after {max_retries} retries: {last_err}") from last_err

    print(
        f"[JUPYTER] {state.local_dst.name}: {len(missing)}/{state.num_chunks} chunks remaining "
        f"({(state.expected_bytes - state.completed_bytes()) / 1024**3:.3f} GiB), workers={workers}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=min(workers, len(missing))) as pool:
        futs = [pool.submit(worker) for _ in range(min(workers, len(missing)))]
        for fut in as_completed(futs):
            fut.result()
    meter.add(0, force_log=True)


# ---------------------------------------------------------------------------
# Channel 2: AutoDL Outbound Parallel HTTP Push -> Local Multithreaded Receiver
# ---------------------------------------------------------------------------

REMOTE_PUSH_SCRIPT = r'''
import concurrent.futures, hashlib, json, os, sys, time, urllib.request

cfg = json.loads(sys.stdin.read())
remote_path = cfg["remote_path"]
push_url = cfg["push_url"].rstrip("/")
token = cfg["token"]
chunk_bytes = int(cfg["chunk_bytes"])
expected_bytes = int(cfg["expected_bytes"])
chunks = list(cfg["chunks"])
workers = max(1, min(int(cfg["workers"]), len(chunks)))


def push_one(idx: int) -> int:
    start = idx * chunk_bytes
    end = min(expected_bytes, start + chunk_bytes)
    length = end - start
    with open(remote_path, "rb") as f:
        f.seek(start)
        data = f.read(length)
    if len(data) != length:
        raise RuntimeError(f"Short local read on chunk {idx}: {len(data)} != {length}")
    digest = hashlib.sha256(data).hexdigest()
    url = f"{push_url}/chunk/{idx}"
    last_err = None
    for attempt in range(1, 7):
        req = urllib.request.Request(
            url,
            data=data,
            method="PUT",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(length),
                "X-Chunk-SHA256": digest,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status in (200, 201, 204):
                    return length
                last_err = RuntimeError(f"HTTP {resp.status}")
        except Exception as exc:
            last_err = exc
            time.sleep(min(1.5 * attempt, 8.0))
    raise RuntimeError(f"Failed pushing chunk {idx}: {last_err}")


with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    futs = [pool.submit(push_one, idx) for idx in chunks]
    for fut in concurrent.futures.as_completed(futs):
        fut.result()
print("PUSH_COMPLETE")
'''


def download_via_push(
    remote_path: str,
    state: ChunkState,
    *,
    push_url: str,
    listen_host: str,
    listen_port: int,
    ssh_user: str,
    ssh_host: str,
    ssh_port: int,
    ssh_env: dict[str, str],
    workers: int = 16,
    remote_launcher: Optional[Callable[[dict[str, Any]], None]] = None,
) -> None:
    missing = state.missing_chunks()
    if not missing:
        return

    token = secrets.token_urlsafe(32)
    meter = ProgressMeter(state.local_dst.name, state.expected_bytes, state.completed_bytes(), workers)
    write_lock = threading.Lock()
    part_path = state.part_path

    class ChunkReceiver(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

        def do_PUT(self) -> None:
            auth = self.headers.get("Authorization") or ""
            if not secrets.compare_digest(auth, f"Bearer {token}"):
                self.send_response(403)
                self.end_headers()
                return
            parts = self.path.strip("/").split("/")
            if len(parts) != 2 or parts[0] != "chunk" or not parts[1].isdigit():
                self.send_response(400)
                self.end_headers()
                return
            idx = int(parts[1])
            if not (0 <= idx < state.num_chunks):
                self.send_response(400)
                self.end_headers()
                return
            start, end = state.chunk_bounds(idx)
            expected_len = end - start
            try:
                content_len = int(self.headers.get("Content-Length") or -1)
            except ValueError:
                content_len = -1
            if content_len != expected_len:
                self.send_response(400)
                self.end_headers()
                return
            data = self.rfile.read(content_len)
            if len(data) != expected_len:
                self.send_response(400)
                self.end_headers()
                return
            want_sha = (self.headers.get("X-Chunk-SHA256") or "").strip().lower()
            if want_sha and hashlib.sha256(data).hexdigest() != want_sha:
                self.send_response(422)
                self.end_headers()
                return
            with write_lock:
                with part_path.open("r+b") as fh:
                    fh.seek(start)
                    fh.write(data)
            state.mark_done(idx)
            meter.add(expected_len)
            self.send_response(204)
            self.end_headers()

    server = ThreadingHTTPServer((listen_host, listen_port), ChunkReceiver)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(
        f"[PUSH] Receiver listening on http://{listen_host}:{listen_port} (public: {push_url}); "
        f"{len(missing)}/{state.num_chunks} chunks remaining, workers={workers}",
        flush=True,
    )
    push_cfg = {
        "remote_path": remote_path,
        "push_url": push_url.rstrip("/"),
        "token": token,
        "chunk_bytes": state.chunk_bytes,
        "expected_bytes": state.expected_bytes,
        "chunks": missing,
        "workers": workers,
    }
    try:
        if remote_launcher is not None:
            remote_launcher(push_cfg)
        else:
            py_b64 = base64.b64encode(REMOTE_PUSH_SCRIPT.encode("utf-8")).decode("ascii")
            cfg_b64 = base64.b64encode(json.dumps(push_cfg).encode("utf-8")).decode("ascii")
            bash_script = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "export CUDA_VISIBLE_DEVICES=\n"
                "PY=/root/instinct-runtime/venv/bin/python\n"
                "[ -x \"$PY\" ] || PY=python3\n"
                "tmp_py=$(mktemp /tmp/instinct_push_XXXXXX.py)\n"
                "trap 'rm -f \"$tmp_py\"' EXIT\n"
                f"printf %s {py_b64} | base64 -d > \"$tmp_py\"\n"
                f"printf %s {cfg_b64} | base64 -d | nice -n 15 \"$PY\" \"$tmp_py\"\n"
            )
            out = _ssh_run_script(ssh_user, ssh_host, ssh_port, bash_script, ssh_env, timeout=None)
            if b"PUSH_COMPLETE" not in out:
                raise RuntimeError(f"Remote push exited without PUSH_COMPLETE: {out.decode('utf-8', errors='replace')}")
    finally:
        server.shutdown()
        server.server_close()
    meter.add(0, force_log=True)


# ---------------------------------------------------------------------------
# Channel 3: Parallel SSH byte-range fallback (shared 8 MiB chunk queue)
# ---------------------------------------------------------------------------

def download_via_ssh(
    remote_path: str,
    state: ChunkState,
    *,
    ssh_user: str,
    ssh_host: str,
    ssh_port: int,
    ssh_env: dict[str, str],
    workers: int = 8,
    max_retries: int = 6,
) -> None:
    missing = state.missing_chunks()
    if not missing:
        return

    meter = ProgressMeter(state.local_dst.name, state.expected_bytes, state.completed_bytes(), workers)
    # Partition missing chunks into `workers` contiguous runs so we only open `workers` SSH sessions total
    n_workers = max(1, min(workers, len(missing)))
    buckets: list[list[int]] = [[] for _ in range(n_workers)]
    chunk_per = (len(missing) + n_workers - 1) // n_workers
    for w in range(n_workers):
        buckets[w] = missing[w * chunk_per:(w + 1) * chunk_per]

    def run_bucket(wid: int, bucket: list[int]) -> None:
        if not bucket:
            return
        time.sleep(0.25 * wid)
        # Group adjacent chunks into contiguous ranges
        ranges: list[list[int]] = []
        for idx in bucket:
            if ranges and idx == ranges[-1][-1] + 1:
                ranges[-1].append(idx)
            else:
                ranges.append([idx])
        with state.part_path.open("r+b") as fh:
            for group in ranges:
                pos = 0
                while pos < len(group):
                    sub = group[pos:]
                    start = state.chunk_bounds(sub[0])[0]
                    end = state.chunk_bounds(sub[-1])[1]
                    total_rem = end - start
                    ok = False
                    last_err = ""
                    for attempt in range(1, max_retries + 1):
                        script = (
                            "#!/usr/bin/env bash\n"
                            "set -euo pipefail\n"
                            f"exec nice -n 15 dd if={remote_path} bs=1048576 "
                            f"iflag=skip_bytes,count_bytes,fullblock skip={start} count={total_rem} status=none\n"
                        )
                        b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
                        proc = subprocess.Popen(
                            [*_ssh_base(ssh_user, ssh_host, ssh_port), f"printf %s {b64} | base64 -d | bash"],
                            env=ssh_env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                        try:
                            assert proc.stdout is not None
                            cur_pos = pos
                            while cur_pos < len(group):
                                idx = group[cur_pos]
                                c_start, c_end = state.chunk_bounds(idx)
                                need = c_end - c_start
                                buf = bytearray()
                                while len(buf) < need:
                                    part_b = proc.stdout.read(min(256 * 1024, need - len(buf)))
                                    if not part_b:
                                        break
                                    buf.extend(part_b)
                                    meter.add(len(part_b))
                                if len(buf) != need:
                                    break
                                fh.seek(c_start)
                                fh.write(buf)
                                fh.flush()
                                state.mark_done(idx)
                                cur_pos += 1
                            pos = cur_pos
                        finally:
                            rc = proc.wait()
                            last_err = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
                        if pos >= len(group):
                            ok = True
                            break
                        start = state.chunk_bounds(group[pos])[0]
                        total_rem = end - start
                        time.sleep(min(2.0 * attempt, 10.0))
                    if not ok:
                        raise RuntimeError(f"SSH worker {wid} failed at chunk {group[pos]}: {last_err}")

    print(
        f"[SSH] {state.local_dst.name}: {len(missing)}/{state.num_chunks} chunks remaining "
        f"({(state.expected_bytes - state.completed_bytes()) / 1024**3:.3f} GiB), workers={n_workers}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(run_bucket, wid, b) for wid, b in enumerate(buckets)]
        for fut in as_completed(futs):
            fut.result()
    meter.add(0, force_log=True)


# ---------------------------------------------------------------------------
# Manifest discovery & CLI orchestration
# ---------------------------------------------------------------------------

def load_remote_manifest(
    *,
    preset_cfg: dict[str, str],
    channel: str,
    jupyter_base: Optional[str],
    jupyter_token: str,
    ssh_user: str,
    ssh_host: str,
    ssh_port: int,
    ssh_env: Optional[dict[str, str]],
) -> dict[str, Any]:
    remote_sha = f"{preset_cfg['remote_dir'].rstrip('/')}/SHA256SUMS.json"
    local_manifest = REPO_ROOT / preset_cfg["manifest_dst"]

    if channel == "jupyter" and jupyter_base:
        try:
            url, _ = resolve_jupyter_file_url(jupyter_base, jupyter_token, remote_sha)
            with urllib.request.urlopen(url, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            local_manifest.parent.mkdir(parents=True, exist_ok=True)
            local_manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return data
        except Exception:
            pass

    if ssh_env is not None:
        try:
            raw = _ssh_run_script(
                ssh_user, ssh_host, ssh_port,
                f"#!/usr/bin/env bash\nset -euo pipefail\ncat {remote_sha}\n",
                ssh_env, timeout=30,
            )
            data = json.loads(raw.decode("utf-8"))
            local_manifest.parent.mkdir(parents=True, exist_ok=True)
            local_manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return data
        except Exception:
            pass

    if local_manifest.is_file():
        print(f"[INFO] Using cached local checksum manifest: {local_manifest}", flush=True)
        return json.loads(local_manifest.read_text(encoding="utf-8"))

    raise RuntimeError(f"Could not fetch {remote_sha} and no cached {local_manifest} exists.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--stage", choices=sorted(STAGE_PRESETS), default="stage1",
                   help="Checkpoint preset to download (default: stage1)")
    p.add_argument("--files", choices=("weights", "resume", "both"), default="both",
                   help="Download inference weights (~2.15 GiB), full resume (~6.15 GiB), or both (default: both)")
    p.add_argument("--channel", choices=("auto", "jupyter", "push", "ssh"), default="auto",
                   help="Transfer channel: auto (jupyter -> push -> ssh), jupyter (HTTPS Range), push (HTTP push), ssh")
    p.add_argument("--workers", type=int, default=16, help="Parallel streams/workers (default: 16)")
    p.add_argument("--chunk-mb", type=int, default=8, help="Chunk size in MiB for dynamic work-stealing & resume (default: 8)")
    p.add_argument("--jupyter-url", default=os.environ.get("INSTINCT_JUPYTER_URL", ""),
                   help="AutoDL JupyterLab URL (with or without ?token=...; or set INSTINCT_JUPYTER_URL)")
    p.add_argument("--jupyter-token", default=os.environ.get("INSTINCT_JUPYTER_TOKEN", ""),
                   help="Optional JupyterLab token (auto-fetched via SSH if omitted from --jupyter-url)")
    p.add_argument("--push-url", default=os.environ.get("INSTINCT_PUSH_URL", ""),
                   help="Public HTTP(S) URL reaching --listen-port on this machine (e.g. SakuraFrp URL)")
    p.add_argument("--listen-host", default="0.0.0.0", help="Local bind address for --channel push (default: 0.0.0.0)")
    p.add_argument("--listen-port", type=int, default=7801, help="Local bind port for --channel push (default: 7801)")
    p.add_argument("--host", default=DEFAULT_HOST, help=f"SSH host (default: {DEFAULT_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"SSH port (default: {DEFAULT_PORT})")
    p.add_argument("--user", default=DEFAULT_USER, help=f"SSH user (default: {DEFAULT_USER})")
    p.add_argument("--relay-config", default=str(REPO_ROOT / "data_relay/config.toml"),
                   help="Optional data_relay/config.toml for automatic Jupyter URL discovery")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    preset = STAGE_PRESETS[args.stage]
    chunk_bytes = max(1, int(args.chunk_mb)) * 1024 * 1024

    # Resolve transfer channel
    channel = args.channel
    jupyter_base: Optional[str] = None
    jupyter_token = ""

    if args.jupyter_url:
        jupyter_base, jupyter_token = parse_jupyter_url(args.jupyter_url)
        if args.jupyter_token and not jupyter_token:
            jupyter_token = args.jupyter_token.strip()
        if channel == "auto":
            channel = "jupyter"
    elif channel in ("auto", "jupyter"):
        discovered = discover_jupyter_from_relay_config(
            Path(args.relay_config), match_host=args.host, match_port=args.port,
        )
        if discovered:
            jupyter_base, jupyter_token = discovered
            channel = "jupyter"
            print(f"[AUTO] Discovered AutoDL JupyterLab HTTPS endpoint: {jupyter_base}", flush=True)

    if channel == "auto" and args.push_url:
        channel = "push"

    if channel == "auto":
        print(
            "[TIP] AutoDL throttles SSH egress to ~0.1 MiB/s. For 10-50+ MiB/s:\n"
            "      - Pass --jupyter-url \"<AutoDL Console JupyterLab URL>\" (recommended), OR\n"
            "      - Pass --push-url \"http(s)://<your-SakuraFrp-URL>\" --listen-port 7801.\n"
            "      Falling back to --channel ssh...",
            flush=True,
        )
        channel = "ssh"

    if channel == "jupyter" and not jupyter_base:
        pasted = input("Paste AutoDL JupyterLab URL (from Console -> JupyterLab, with ?token=...): ").strip()
        jupyter_base, jupyter_token = parse_jupyter_url(pasted)
    if channel == "push" and not args.push_url:
        args.push_url = input("Enter public Push URL pointing to local port "
                              f"{args.listen_port} (e.g. https://xxx.natfrp.cloud): ").strip()
        if not args.push_url:
            raise ValueError("--push-url is required for --channel push")

    ssh_env: Optional[dict[str, str]] = None
    askpass_file: Optional[Path] = None
    need_ssh = channel in ("push", "ssh") or (channel == "jupyter" and not jupyter_token)
    if need_ssh:
        pw = os.environ.get("INSTINCT_SSH_PW") or getpass.getpass(f"SSH password for {args.user}@{args.host}:{args.port}: ")
        ssh_env, askpass_file = _make_ssh_env(pw)

    try:
        if channel == "jupyter" and not jupyter_token and ssh_env is not None:
            jupyter_token = fetch_jupyter_token_via_ssh(args.user, args.host, args.port, ssh_env)
            if jupyter_token:
                print("[JUPYTER] Auto-fetched JupyterLab token via SSH.", flush=True)
        manifest = load_remote_manifest(
            preset_cfg=preset,
            channel=channel,
            jupyter_base=jupyter_base,
            jupyter_token=jupyter_token,
            ssh_user=args.user,
            ssh_host=args.host,
            ssh_port=args.port,
            ssh_env=ssh_env,
        )
        files_meta = manifest.get("files") or {}
        targets: list[tuple[str, Path]] = []
        if args.files in ("weights", "both"):
            targets.append((preset["weights_name"], REPO_ROOT / preset["weights_dst"]))
        if args.files in ("resume", "both"):
            targets.append((preset["resume_name"], REPO_ROOT / preset["resume_dst"]))

        print(f"=== Instinct Checkpoint Downloader | stage={args.stage} | channel={channel} | workers={args.workers} ===", flush=True)
        for fname, local_dst in targets:
            info = files_meta.get(fname)
            if not info:
                raise KeyError(f"{fname} not found in SHA256SUMS.json (available: {list(files_meta)})")
            expected_bytes = int(info["bytes"])
            expected_sha256 = str(info["sha256"])
            remote_path = f"{preset['remote_dir'].rstrip('/')}/{fname}"

            if local_dst.is_file() and local_dst.stat().st_size == expected_bytes:
                got = sha256_file(local_dst)
                if got == expected_sha256:
                    print(f"[SKIP] {local_dst} already complete and SHA-256 verified ({got[:16]}...)", flush=True)
                    continue
                print(f"[WARN] {local_dst} failed SHA-256; re-downloading.", flush=True)

            state = ChunkState(local_dst, expected_bytes, expected_sha256, chunk_bytes)
            if channel == "jupyter":
                assert jupyter_base is not None
                file_url, probed_len = resolve_jupyter_file_url(jupyter_base, jupyter_token, remote_path)
                if probed_len is not None and probed_len != expected_bytes:
                    raise RuntimeError(f"Remote size mismatch via Jupyter: {probed_len} != {expected_bytes}")
                download_via_jupyter(file_url, state, token=jupyter_token, workers=args.workers)
            elif channel == "push":
                assert ssh_env is not None
                download_via_push(
                    remote_path, state,
                    push_url=args.push_url,
                    listen_host=args.listen_host,
                    listen_port=args.listen_port,
                    ssh_user=args.user,
                    ssh_host=args.host,
                    ssh_port=args.port,
                    ssh_env=ssh_env,
                    workers=args.workers,
                )
            else:
                assert ssh_env is not None
                download_via_ssh(
                    remote_path, state,
                    ssh_user=args.user,
                    ssh_host=args.host,
                    ssh_port=args.port,
                    ssh_env=ssh_env,
                    workers=args.workers,
                )
            state.finalize()
        print("ALL_DOWNLOADS_VERIFIED_OK", flush=True)
        return 0
    finally:
        if askpass_file is not None:
            askpass_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())

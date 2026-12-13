"""Unit tests for scripts/download_remote_checkpoint.py (parallel Range, HTTP Push, resume, SHA-256)."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from scripts import download_remote_checkpoint as dl


def test_parse_jupyter_url_variants():
    assert dl.parse_jupyter_url("https://u123.westc.seetacloud.com:8443/lab?token=abc123") == (
        "https://u123.westc.seetacloud.com:8443",
        "abc123",
    )
    assert dl.parse_jupyter_url("https://u123.westc.seetacloud.com:8443/jupyter/lab/tree?token=tok_x") == (
        "https://u123.westc.seetacloud.com:8443/jupyter",
        "tok_x",
    )
    assert dl.parse_jupyter_url("u123.westc.seetacloud.com:8443/?token=t1") == (
        "https://u123.westc.seetacloud.com:8443",
        "t1",
    )


def test_jupyter_parallel_range_download_and_resume(tmp_path: Path):
    payload = os.urandom(512 * 1024 + 137)  # non-multiple of chunk size
    expected_sha = hashlib.sha256(payload).hexdigest()
    token = "secret_jup_tok"

    class FakeJupyter(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.headers.get("Authorization") != f"token {token}" and f"token={token}" not in self.path:
                self.send_response(403)
                self.end_headers()
                return
            if not self.path.startswith("/files/autodl-tmp/stage1_final/test.npz"):
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                s_str, e_str = rng[6:].split("-", 1)
                s = int(s_str)
                e = int(e_str) if e_str else len(payload) - 1
                chunk = payload[s : e + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeJupyter)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        url, total = dl.resolve_jupyter_file_url(base, token, "/root/autodl-tmp/stage1_final/test.npz")
        assert total == len(payload)

        dst = tmp_path / "out" / "test.npz"
        chunk_bytes = 64 * 1024
        # Pre-seed chunk 0 and chunk 2 to test exact mid-file resume
        state = dl.ChunkState(dst, len(payload), expected_sha, chunk_bytes)
        with state.part_path.open("r+b") as f:
            for idx in (0, 2):
                s, e = state.chunk_bounds(idx)
                f.seek(s)
                f.write(payload[s:e])
                state.mark_done(idx)
        state.save(force=True)

        # Reload state from disk and finish remaining chunks across 6 parallel workers
        state2 = dl.ChunkState(dst, len(payload), expected_sha, chunk_bytes)
        assert state2.done == {0, 2}
        dl.download_via_jupyter(url, state2, token=token, workers=6)
        got_sha = state2.finalize()
        assert got_sha == expected_sha
        assert dst.read_bytes() == payload
        assert not state2.part_path.exists()
        assert not state2.state_path.exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_push_channel_end_to_end_and_legacy_ranges_import(tmp_path: Path):
    src = tmp_path / "remote_src.npz"
    payload = os.urandom(300 * 1024 + 55)
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    dst = tmp_path / "local" / "weights.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    chunk_bytes = 64 * 1024

    # Seed legacy .part + .ranges.json with first 128 KiB complete (chunks 0 and 1)
    part = dst.with_suffix(".npz.part")
    with part.open("wb") as f:
        f.write(payload[: 128 * 1024] + b"\x00" * (len(payload) - 128 * 1024))
    dst.with_suffix(".npz.ranges.json").write_text(
        json.dumps({
            "expected_bytes": len(payload),
            "expected_sha256": expected_sha,
            "stripes": [{"id": 0, "start": 0, "end": len(payload), "cur": 128 * 1024}],
        }),
        encoding="utf-8",
    )

    state = dl.ChunkState(dst, len(payload), expected_sha, chunk_bytes)
    assert state.done == {0, 1}

    # Find a free loopback port
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        listen_port = sock.getsockname()[1]

    def local_remote_launcher(push_cfg: dict) -> None:
        # Execute the exact REMOTE_PUSH_SCRIPT locally against our loopback receiver
        assert push_cfg["chunks"] == [2, 3, 4]
        res = subprocess.run(
            [sys.executable, "-c", dl.REMOTE_PUSH_SCRIPT],
            input=json.dumps(push_cfg).encode("utf-8"),
            capture_output=True,
            check=True,
            timeout=30,
        )
        assert b"PUSH_COMPLETE" in res.stdout

    dl.download_via_push(
        str(src),
        state,
        push_url=f"http://127.0.0.1:{listen_port}",
        listen_host="127.0.0.1",
        listen_port=listen_port,
        ssh_user="root",
        ssh_host="unused",
        ssh_port=22,
        ssh_env={},
        workers=4,
        remote_launcher=local_remote_launcher,
    )
    got_sha = state.finalize()
    assert got_sha == expected_sha
    assert dst.read_bytes() == payload
    assert not dst.with_suffix(".npz.ranges.json").exists()

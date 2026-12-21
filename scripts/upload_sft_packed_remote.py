#!/usr/bin/env python3
"""Byte-level resumable, SHA-256-verified uploader for compact v2 packed SFT Arrow caches.

Uploads a local ``native_packed_16k/`` directory (``part-XXXXX.arrow`` shards +
``packing.report.json`` + ``manifest.json``) to a remote Linux GPU server (e.g. AutoDL):

- Skips any shard already present on remote with matching byte size & SHA-256.
- Resumes interrupted uploads mid-file from the exact byte offset of ``.<name>.tmp``.
- Verifies exact remote ``sha256sum`` before atomic ``mv`` into place.
- Uploads ``manifest.json`` LAST so a handoff watcher never observes a partial dataset.
- Runs remote ``PackedSFT`` load verification after upload completes.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015
CHUNK_BYTES = 256 * 1024

STAGE_PRESETS = {
    "sft_s1": (
        "dataset/instinctv3_sft_s1/native_packed_16k",
        "/root/autodl-tmp/dataset/instinctv3_sft_s1_packed_16k",
    ),
    "sft_s2": (
        "dataset/instinctv3_sft_s2/native_packed_16k",
        "/root/autodl-tmp/dataset/instinctv3_sft_s2_packed_16k",
    ),
}


def _ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-p",
        str(port),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "Compression=no",
        host,
    ]


def ssh_exec_bash_b64(host: str, port: int, script_lf: str) -> str:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    res = subprocess.run(
        [*_ssh_base(host, port), f"printf %s {b64} | base64 -d | bash"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Remote bash failed (rc={res.returncode})\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ProgressTracker:
    def __init__(self, total_files: int, total_bytes: int) -> None:
        self.total_files = total_files
        self.total_bytes = total_bytes
        self.done_files = 0
        self.sent_bytes = 0
        self.skipped_bytes = 0
        self.t0 = time.perf_counter()
        self.lock = threading.Lock()

    def add_skipped(self, nbytes: int) -> None:
        with self.lock:
            self.skipped_bytes += nbytes
            self.done_files += 1

    def add_sent(self, nbytes: int) -> None:
        with self.lock:
            self.sent_bytes += nbytes

    def mark_file_done(self, name: str, size: int, dt: float) -> None:
        with self.lock:
            self.done_files += 1
            elapsed = max(1e-6, time.perf_counter() - self.t0)
            avg_mbs = (self.sent_bytes / 1e6) / elapsed
            prog = self.sent_bytes + self.skipped_bytes
            pct = 100.0 * prog / max(1, self.total_bytes)
            print(
                f"[{self.done_files:2d}/{self.total_files}] {name} ({size/1e6:.1f} MB in {dt:.1f}s) | "
                f"total {prog/1e9:.2f}/{self.total_bytes/1e9:.2f} GB ({pct:.1f}%) | avg {avg_mbs:.2f} MB/s",
                flush=True,
            )


def upload_one(
    local_file: Path,
    remote_dir: str,
    expected_sha: str,
    host: str,
    port: int,
    tracker: ProgressTracker,
    max_retries: int = 6,
) -> tuple[str, bool]:
    name = local_file.name
    size = local_file.stat().st_size
    final_remote = f"{remote_dir}/{name}"
    tmp_remote = f"{remote_dir}/.{name}.tmp"
    t0 = time.perf_counter()

    # Fast skip check: if final exists with exact size & SHA-256, do not re-upload (preserves mtime!)
    check_script = (
        "set -euo pipefail\n"
        f"dst={json.dumps(final_remote)}\n"
        "if [ -f \"$dst\" ]; then\n"
        "  sz=$(stat -c%s \"$dst\")\n"
        f"  if [ \"$sz\" -eq {size} ]; then\n"
        "    got=$(sha256sum \"$dst\" | awk '{print $1}')\n"
        f"    if [ \"$got\" = \"{expected_sha}\" ]; then echo SKIP_OK; exit 0; fi\n"
        "  fi\n"
        "fi\n"
        f"tmp={json.dumps(tmp_remote)}\n"
        "if [ -f \"$tmp\" ]; then stat -c%s \"$tmp\"; else echo 0; fi\n"
    )

    for attempt in range(1, max_retries + 1):
        try:
            out = ssh_exec_bash_b64(host, port, check_script).strip()
            if out == "SKIP_OK":
                tracker.add_skipped(size)
                print(f"[skip] {name} already verified on remote ({size/1e6:.1f} MB)", flush=True)
                return name, False
            offset = int(out) if out.isdigit() else 0
            if offset > size:
                ssh_exec_bash_b64(host, port, f"rm -f {json.dumps(tmp_remote)}\n")
                offset = 0
            if offset < size:
                remote_cmd = f"cat >> '{tmp_remote}'" if offset > 0 else f"cat > '{tmp_remote}'"
                proc = subprocess.Popen(
                    [*_ssh_base(host, port), remote_cmd],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                assert proc.stdin is not None
                try:
                    with local_file.open("rb") as fh:
                        if offset > 0:
                            fh.seek(offset)
                        while True:
                            chunk = fh.read(CHUNK_BYTES)
                            if not chunk:
                                break
                            proc.stdin.write(chunk)
                            tracker.add_sent(len(chunk))
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"stream rc={rc}: {err.strip()}")

            verify_script = (
                "set -euo pipefail\n"
                f"tmp={json.dumps(tmp_remote)}\n"
                f"dst={json.dumps(final_remote)}\n"
                "sz=$(stat -c%s \"$tmp\")\n"
                f"if [ \"$sz\" -ne {size} ]; then echo \"SIZE_MISMATCH:$sz\"; exit 2; fi\n"
                "got=$(sha256sum \"$tmp\" | awk '{print $1}')\n"
                f"if [ \"$got\" != \"{expected_sha}\" ]; then rm -f \"$tmp\"; echo \"SHA_MISMATCH:$got\"; exit 3; fi\n"
                "chmod 0644 \"$tmp\"\n"
                "mv -f \"$tmp\" \"$dst\"\n"
                "echo VERIFIED_OK\n"
            )
            vout = ssh_exec_bash_b64(host, port, verify_script).strip()
            if vout != "VERIFIED_OK":
                raise RuntimeError(f"remote verify failed: {vout!r}")
            tracker.mark_file_done(name, size, time.perf_counter() - t0)
            return name, True
        except Exception as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Failed uploading {name} after {max_retries} attempts: {exc}") from exc
            wait_s = min(15, 2 * attempt)
            print(f"[retry {attempt}/{max_retries}] {name}: {exc} (sleeping {wait_s}s)", flush=True)
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=sorted(STAGE_PRESETS), default="sft_s1")
    p.add_argument("--local-dir", default=None)
    p.add_argument("--remote-dir", default=None)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-remote-load-check", action="store_true")
    args = p.parse_args()

    default_local, default_remote = STAGE_PRESETS[args.stage]
    local_dir = Path(args.local_dir or default_local).resolve()
    remote_dir = args.remote_dir or default_remote

    manifest_path = local_dir / "manifest.json"
    report_path = local_dir / "packing.report.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    sha_map: dict[str, str] = {}
    if report_path.is_file():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        for item in rep.get("shards") or []:
            if item.get("name") and item.get("sha256"):
                sha_map[item["name"]] = item["sha256"]

    shard_jobs: list[tuple[Path, str]] = []
    for item in manifest["files"]:
        fp = local_dir / item["name"]
        if not fp.is_file():
            raise FileNotFoundError(f"missing local shard {fp}")
        if fp.stat().st_size != int(item["bytes"]):
            raise RuntimeError(f"local shard size mismatch for {fp.name}")
        expected_sha = sha_map.get(fp.name) or sha256_file(fp)
        shard_jobs.append((fp, expected_sha))

    tail_files: list[tuple[Path, str]] = []
    if report_path.is_file():
        tail_files.append((report_path, sha256_file(report_path)))
    # Upload manifest.json LAST so watchers never observe a partial cache
    tail_files.append((manifest_path, sha256_file(manifest_path)))

    total_bytes = sum(fp.stat().st_size for fp, _ in shard_jobs) + sum(fp.stat().st_size for fp, _ in tail_files)
    print(
        f"[upload-sft] {local_dir} -> {args.host}:{args.port}:{remote_dir} "
        f"({len(shard_jobs)} shards + {len(tail_files)} metadata, {total_bytes/1e9:.3f} GB, workers={args.workers})",
        flush=True,
    )

    ssh_exec_bash_b64(args.host, args.port, f"mkdir -p {json.dumps(remote_dir)}\n")
    tracker = ProgressTracker(len(shard_jobs) + len(tail_files), total_bytes)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(upload_one, fp, remote_dir, sha, args.host, args.port, tracker)
            for fp, sha in shard_jobs
        ]
        for fut in as_completed(futs):
            fut.result()

    for fp, sha in tail_files:
        upload_one(fp, remote_dir, sha, args.host, args.port, tracker)

    if not args.skip_remote_load_check:
        verify_py = (
            "set -euo pipefail\n"
            "/root/instinct-runtime/venv/bin/python - <<'PY'\n"
            "import sys\n"
            "sys.path.insert(0, '/root/autodl-tmp')\n"
            "from model.dense_cublas.data import Tokenizer\n"
            "from model.dense_cublas.sft_data import PackedSFT\n"
            "tok = Tokenizer('/root/autodl-tmp/model_v3')\n"
            f"ds = PackedSFT({remote_dir!r}, tok, 16384)\n"
            "ids, labels, segs = ds.batch([0])\n"
            "print(f'REMOTE_PACKED_SFT_OK blocks={len(ds):,} valid_tok={ds.total_tokens:,} sup_tok={ds.total_supervised_tokens:,} fp={ds.fingerprint[:16]} shape={ids.shape}')\n"
            "PY\n"
        )
        print(ssh_exec_bash_b64(args.host, args.port, verify_py).strip(), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Byte-level resumable, SHA-256 verified XZ shard uploader over SSH.

Uploads a local ``instinct-u16-bshuf-xz-v1`` shard directory (``manifest.json``
+ ``shard_XXXX.bin.xz``) to a remote Linux GPU server (e.g. AutoDL):

- Skips any shard already present on the remote host with matching byte size.
- Resumes interrupted uploads mid-shard from the exact byte offset of the
  remote ``.shard_XXXX.bin.xz.tmp`` file (no lost progress on disconnects).
- Verifies exact remote ``sha256sum`` against ``manifest.json``'s
  ``compressed_sha256`` before atomically ``mv``-ing ``.tmp`` into place so a
  running ``ShardedXZReader`` never sees a partial file.
- Displays live transfer speed (MB/s), per-shard progress, and overall ETA.
- Never stores passwords on disk (reads ``INSTINCT_SSH_PW`` or prompts).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

STAGE_PRESETS = {
    "stable": (
        "dataset/pretrain_v3_wsd_stable_40b_xz",
        "/root/autodl-tmp/dataset/pretrain_v3_wsd_stable_40b_xz",
    ),
    "decay": (
        "dataset/pretrain_v3_wsd_decay_16k_v2_xz",
        "/root/autodl-tmp/dataset/pretrain_v3_wsd_decay_16k_v2_xz",
    ),
    "decay_16k_v2": (
        "dataset/pretrain_v3_wsd_decay_16k_v2_xz",
        "/root/autodl-tmp/dataset/pretrain_v3_wsd_decay_16k_v2_xz",
    ),
    "decay_10b": (
        "dataset/pretrain_v3_wsd_decay_10b_xz",
        "/root/autodl-tmp/dataset/pretrain_v3_wsd_decay_10b_xz",
    ),
    "cpt_algo_3b": (
        "dataset/cpt_v3_algo_3.0b_xz",
        "/root/autodl-tmp/dataset/pretrain_v3_cpt_algo_3b_xz",
    ),
}

CHUNK_BYTES = 256 * 1024  # 256 KiB streaming chunks for smooth live speed meter


def _make_ssh_env(password: Optional[str]) -> tuple[dict[str, str], Optional[Path]]:
    env = dict(os.environ)
    if not password:
        return env, None
    env["INSTINCT_SSH_PW"] = password
    if os.name == "nt":
        fd, name = tempfile.mkstemp(prefix="instinct_askpass_", suffix=".cmd")
        os.close(fd)
        ask = Path(name)
        ask.write_text(
            '@python -c "import os,sys; sys.stdout.write(os.environ[\'INSTINCT_SSH_PW\'] + \'\\n\')"',
            encoding="ascii",
        )
    else:
        fd, name = tempfile.mkstemp(prefix="instinct_askpass_", suffix=".sh")
        os.close(fd)
        ask = Path(name)
        ask.write_text("#!/bin/sh\nprintf '%s\\n' \"$INSTINCT_SSH_PW\"\n", encoding="ascii")
        os.chmod(ask, 0o700)
    env["SSH_ASKPASS"] = str(ask)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env.setdefault("DISPLAY", "1")
    return env, ask


def _ssh_base(host: str, port: int) -> list[str]:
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
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "Compression=no",
        host,
    ]


def _ssh_run(host: str, port: int, remote_cmd: str, env: dict[str, str]) -> str:
    res = subprocess.run(
        [*_ssh_base(host, port), remote_cmd],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


class SpeedMeter:
    def __init__(self, total_shards: int, total_bytes: int, already_done_shards: int) -> None:
        self.total_shards = total_shards
        self.total_bytes = total_bytes
        self.already_done_shards = already_done_shards
        self._lock = threading.Lock()
        self._session_bytes = 0
        self._resumed_bytes = 0
        self._done_shards = 0
        self._active: dict[str, tuple[int, int]] = {}
        self._t0 = time.perf_counter()
        self._win_t = self._t0
        self._win_b = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        sys.stdout.write("\n")
        sys.stdout.flush()

    def set_active(self, name: str, sent: int, total: int, resumed_delta: int = 0) -> None:
        with self._lock:
            self._active[name] = (sent, total)
            if resumed_delta > 0:
                self._resumed_bytes += resumed_delta

    def add_bytes(self, name: str, delta: int) -> None:
        with self._lock:
            self._session_bytes += delta
            self._win_b += delta
            if name in self._active:
                cur, tot = self._active[name]
                self._active[name] = (cur + delta, tot)

    def mark_done(self, name: str) -> None:
        with self._lock:
            self._active.pop(name, None)
            self._done_shards += 1

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                now = time.perf_counter()
                dt_win = max(1e-6, now - self._win_t)
                inst_mbs = (self._win_b / 1e6) / dt_win
                if dt_win >= 3.0:
                    self._win_t = now
                    self._win_b = 0
                dt_all = max(1e-6, now - self._t0)
                avg_mbs = (self._session_bytes / 1e6) / dt_all
                prog_bytes = self._session_bytes + self._resumed_bytes
                rem_bytes = max(0, self.total_bytes - prog_bytes)
                eta_min = (rem_bytes / max(1.0, self._session_bytes / dt_all)) / 60.0 if self._session_bytes > 0 else 0.0
                done_tot = self.already_done_shards + self._done_shards
                n_act = len(self._active)
                act_mb = sum(v[0] for v in self._active.values()) / 1e6
                act_tot_mb = sum(v[1] for v in self._active.values()) / 1e6
                line = (
                    f"\r[upload] shards {done_tot}/{self.total_shards} | "
                    f"active={n_act} ({act_mb:.0f}/{act_tot_mb:.0f} MB) | "
                    f"{prog_bytes/1e9:.2f}/{self.total_bytes/1e9:.2f} GB | "
                    f"speed={inst_mbs:.2f} MB/s (avg {avg_mbs:.2f}) | "
                    f"ETA={eta_min:.1f}m"
                )
            sys.stdout.write(line[:150].ljust(150))
            sys.stdout.flush()


def upload_file_resumable(
    local_file: Path,
    remote_dir: str,
    expected_sha256: Optional[str],
    host: str,
    port: int,
    env: dict[str, str],
    meter: Optional[SpeedMeter] = None,
    max_retries: int = 8,
) -> tuple[str, int, float]:
    name = local_file.name
    size = local_file.stat().st_size
    tmp_remote = f"{remote_dir}/.{name}.tmp"
    final_remote = f"{remote_dir}/{name}"
    t0 = time.perf_counter()

    for attempt in range(1, max_retries + 1):
        try:
            # Query current remote .tmp offset for exact byte-level resume
            out = _ssh_run(
                host,
                port,
                f"if [ -f '{tmp_remote}' ]; then stat -c%s '{tmp_remote}'; else echo 0; fi",
                env,
            ).strip()
            offset = int(out) if out.isdigit() else 0
            if offset > size:
                _ssh_run(host, port, f"rm -f '{tmp_remote}'", env)
                offset = 0

            if meter is not None:
                meter.set_active(name, offset, size, resumed_delta=offset if attempt == 1 else 0)

            if offset < size:
                remote_append = f"cat >> '{tmp_remote}'" if offset > 0 else f"cat > '{tmp_remote}'"
                proc = subprocess.Popen(
                    [*_ssh_base(host, port), remote_append],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env=env,
                )
                assert proc.stdin is not None
                try:
                    with local_file.open("rb") as f:
                        if offset > 0:
                            f.seek(offset)
                        while True:
                            chunk = f.read(CHUNK_BYTES)
                            if not chunk:
                                break
                            proc.stdin.write(chunk)
                            if meter is not None:
                                meter.add_bytes(name, len(chunk))
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"ssh stream failed (rc={rc}): {stderr.strip()}")

            # Verify exact size + SHA-256 on remote before atomic mv
            verify_cmd = (
                f"sz=$(stat -c%s '{tmp_remote}' 2>/dev/null || echo 0); "
                f"if [ \"$sz\" -ne {size} ]; then echo SIZE_MISMATCH:$sz; exit 2; fi; "
            )
            if expected_sha256:
                verify_cmd += (
                    f"sha=$(sha256sum '{tmp_remote}' | awk '{{print $1}}'); "
                    f"if [ \"$sha\" != '{expected_sha256.lower()}' ]; then "
                    f"rm -f '{tmp_remote}'; echo SHA_MISMATCH:$sha; exit 3; fi; "
                )
            verify_cmd += f"mv -f '{tmp_remote}' '{final_remote}' && echo OK"
            vres = _ssh_run(host, port, verify_cmd, env).strip()
            if not vres.endswith("OK"):
                raise RuntimeError(f"remote verify unexpected output: {vres}")

            if meter is not None:
                meter.mark_done(name)
            return name, size, max(1e-6, time.perf_counter() - t0)
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"failed uploading {name} after {max_retries} attempts: {exc}") from exc
            sys.stdout.write(
                f"\n[retry {attempt}/{max_retries}] {name}: {exc} (retrying from remote offset in {min(15, 2*attempt)}s)\n"
            )
            sys.stdout.flush()
            time.sleep(min(15, 2 * attempt))
    raise AssertionError("unreachable")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=list(STAGE_PRESETS.keys()),
        default="stable",
        help="Preset WSD XZ stage to upload (default: stable; decay = decay_16k_v2 12B 16K; decay_10b = legacy 10B 4K)",
    )
    p.add_argument("--local-dir", default=None, help="Override local XZ shard directory")
    p.add_argument("--remote-dir", default=None, help="Override remote destination directory")
    p.add_argument("--host", default="root@connect.westc.seetacloud.com", help="SSH user@host")
    p.add_argument("--port", type=int, default=11015, help="SSH port")
    p.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Concurrent SSH shard streams (default: 16)",
    )
    p.add_argument("--start-shard", type=int, default=0, help="First shard index to upload")
    p.add_argument("--end-shard", type=int, default=None, help="Exclusive upper shard index")
    p.add_argument("--max-retries", type=int, default=8, help="Retries per shard on network drops")
    args = p.parse_args()

    default_local, default_remote = STAGE_PRESETS[args.stage]
    local_dir = Path(args.local_dir or default_local).resolve()
    remote_dir = args.remote_dir or default_remote

    manifest_path = local_dir / "manifest.json"
    if not manifest_path.is_file():
        hint = ""
        if args.stage in ("decay", "decay_16k_v2") and not args.local_dir:
            hint = (
                "\nBuild & pack it first with `start_build_v3_decay_16k_v2.bat` "
                "(or pass `--stage decay_10b` to upload the legacy 10B 4K shards)."
            )
        raise SystemExit(f"manifest.json not found under {local_dir}{hint}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    password = os.environ.get("INSTINCT_SSH_PW")
    if password is None and sys.stdin.isatty():
        password = getpass.getpass(f"SSH password for {args.host}:{args.port} (leave empty for SSH key): ")
        if not password:
            password = None

    env, ask_path = _make_ssh_env(password)
    try:
        print(f"Checking remote directory {args.host}:{args.port} -> {remote_dir} ...", flush=True)
        existing_out = _ssh_run(
            args.host,
            args.port,
            f"mkdir -p '{remote_dir}' && find '{remote_dir}' -maxdepth 1 -type f -printf '%f %s\\n'",
            env,
        )
        existing: dict[str, int] = {}
        for line in existing_out.splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[1].isdigit():
                existing[parts[0]] = int(parts[1])

        if existing.get("manifest.json") != manifest_path.stat().st_size:
            upload_file_resumable(
                manifest_path, remote_dir, None, args.host, args.port, env, meter=None, max_retries=args.max_retries
            )
            print("[upload] manifest.json uploaded & verified", flush=True)

        shards = manifest["shards"]
        end_idx = len(shards) if args.end_shard is None else min(len(shards), args.end_shard)
        selected = shards[args.start_shard:end_idx]

        todo: list[tuple[Path, str]] = []
        skipped = 0
        for s in selected:
            fname = s["filename"]
            fp = local_dir / fname
            if not fp.is_file():
                raise SystemExit(f"missing local shard: {fp}")
            if existing.get(fname) == int(s["compressed_bytes"]):
                skipped += 1
                continue
            todo.append((fp, str(s["compressed_sha256"])))

        total_todo_bytes = sum(fp.stat().st_size for fp, _ in todo)
        print(
            f"[upload] stage={args.stage} | local={local_dir}\n"
            f"[upload] remote={args.host}:{args.port}:{remote_dir}\n"
            f"[upload] total={len(selected)} shards | already_done={skipped} | "
            f"remaining={len(todo)} ({total_todo_bytes/1e9:.2f} GB) | workers={args.workers}",
            flush=True,
        )
        if not todo:
            print("[upload] All selected shards are already uploaded and verified!", flush=True)
            return 0

        meter = SpeedMeter(len(selected), total_todo_bytes, skipped)
        meter.start()
        try:
            n_workers = max(1, args.workers)
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = []
                for i, (fp, sha) in enumerate(todo):
                    futs.append(
                        pool.submit(
                            upload_file_resumable,
                            fp,
                            remote_dir,
                            sha,
                            args.host,
                            args.port,
                            env,
                            meter,
                            args.max_retries,
                        )
                    )
                    # Gently stagger initial SSH handshakes to avoid sshd MaxStartups drops
                    if i < n_workers - 1:
                        time.sleep(0.25)
                for fut in as_completed(futs):
                    name, sz, dt = fut.result()
                    sys.stdout.write(
                        f"\n[done] {name} ({sz/1e6:.1f} MB, SHA-256 verified, {dt:.1f}s)\n"
                    )
                    sys.stdout.flush()
        finally:
            meter.stop()
        print("[upload] ALL SHARDS UPLOADED & SHA-256 VERIFIED!", flush=True)
        return 0
    finally:
        if ask_path is not None:
            ask_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())

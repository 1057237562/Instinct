#!/usr/bin/env python3
"""Stage and launch Instinct V3 Stage 2.5 Balanced True-16K CPT v2 (`pretrain_v3_cpt_v2_16k_bal_3b`) on AutoDL.

Distinct paths/tags from earlier runs:
- Dataset  : /root/autodl-tmp/dataset/pretrain_v3_cpt_v2_16k_bal_3b_xz (balanced Python/Math/EN/ZH 4K-16K + H4-H6 sanitized)
- Weight   : pretrain_v3_cpt_v2_16k_bal_3b
- Init     : /root/autodl-tmp/stage2_final/pretrain_v3_wsd_decay_16k_v2_1536.npz (SHA-256 verified)
- Soup dir : /root/autodl-tmp/cpt_v2_16k_bal_3b_soup (milestones 0.85, 0.90, 0.95 + 4-way soup)
- Final dir: /root/autodl-tmp/cpt_v2_16k_bal_3b_final
- XZ cache : /dev/shm/instinct_xz_cpt_v2_16k_bal_3b
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import py_compile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        host,
    ]


def ssh_exec(host: str, port: int, cmd: str) -> str:
    res = subprocess.run([*_ssh_base(host, port), cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"SSH command failed (rc={res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def ssh_exec_bash_b64(host: str, port: int, script_lf: str) -> str:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    return ssh_exec(host, port, f"printf %s {b64} | base64 -d | bash")


def ssh_write_file(host: str, port: int, remote_path: str, content: bytes, mode: str = "0644") -> str:
    expected_sha = _sha256_bytes(content)
    tmp_path = f"{remote_path}.tmp.stage"
    parent = remote_path.rsplit("/", 1)[0]
    ssh_exec(host, port, f"mkdir -p {parent}")
    res = subprocess.run([*_ssh_base(host, port), f"cat > {tmp_path}"], input=content, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed streaming {remote_path} (rc={res.returncode}): {res.stderr.decode('utf-8', errors='replace')}")
    verify_script = (
        "set -euo pipefail\n"
        f"tmp={json.dumps(tmp_path)}\n"
        f"dst={json.dumps(remote_path)}\n"
        f"chmod {mode} \"$tmp\"\n"
        "got=$(sha256sum \"$tmp\" | awk '{print $1}')\n"
        f"if [ \"$got\" != \"{expected_sha}\" ]; then rm -f \"$tmp\"; echo \"SHA_MISMATCH:$got\"; exit 3; fi\n"
        "mv -f \"$tmp\" \"$dst\"\n"
        "echo \"OK:$got\"\n"
    )
    out = ssh_exec_bash_b64(host, port, verify_script).strip()
    if not out.endswith(f"OK:{expected_sha}"):
        raise RuntimeError(f"Failed verifying {remote_path}: out={out!r}")
    return expected_sha


def _adapt_from_v2(text: str) -> str:
    repls = [
        ("pretrain_v3_cpt_v2_3b_xz", "pretrain_v3_cpt_v2_16k_bal_3b_xz"),
        ("pretrain_v3_cpt_v2_3b", "pretrain_v3_cpt_v2_16k_bal_3b"),
        ("instinct_xz_cpt_v2_3b", "instinct_xz_cpt_v2_16k_bal_3b"),
        ("cpt_v2_3b_soup", "cpt_v2_16k_bal_3b_soup"),
        ("cpt_v2_3b_final", "cpt_v2_16k_bal_3b_final"),
        ("instinct_v3_cpt_v2_3b_soup_w4", "instinct_v3_cpt_v2_16k_bal_3b_soup_w4"),
        ("instinct_v3_1b_dense_cpt_v2_3b", "instinct_v3_1b_dense_cpt_v2_16k_bal_3b"),
        ("v3_cpt_v2_3b", "v3_cpt_v2_16k_bal_3b"),
        ("v3_cpt_v2_status_reporter", "v3_cpt_v2_16k_bal_status_reporter"),
        ("v3_cpt_v2_reporter", "v3_cpt_v2_16k_bal_reporter"),
        ("start_v3_cpt_v2_watcher", "start_v3_cpt_v2_16k_bal_watcher"),
        (".disable_cpt_v2_autostart", ".disable_cpt_v2_16k_bal_autostart"),
        ("CPT v2 3B", "CPT v2 16K-Bal 3B"),
    ]
    for a, b in repls:
        text = text.replace(a, b)
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stage-only", action="store_true")
    p.add_argument("--arm", action="store_true")
    args = p.parse_args()
    if not (args.dry_run or args.stage_only or args.arm):
        args.dry_run = True

    sys.path.insert(0, str(ROOT / "scripts"))
    import install_v3_cpt_v2_remote as base_mod

    scripts_map = {
        "run_v3_cpt_v2_16k_bal_3b.sh": (_adapt_from_v2(base_mod.render_run_cpt_v2_sh()).encode("utf-8"), "0755"),
        "v3_cpt_v2_16k_bal_status_reporter.py": (_adapt_from_v2(base_mod.render_cpt_v2_status_reporter_py()).encode("utf-8"), "0755"),
        "v3_cpt_v2_16k_bal_3b_watcher.py": (_adapt_from_v2(base_mod.render_cpt_v2_watcher_py()).encode("utf-8"), "0755"),
        "start_v3_cpt_v2_16k_bal_watcher.sh": (_adapt_from_v2(base_mod.render_start_cpt_v2_watcher_sh()).encode("utf-8"), "0755"),
    }

    preview_dir = ROOT / "tmp/cpt_v2_16k_bal_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, (payload, _) in scripts_map.items():
        fp = preview_dir / name
        fp.write_bytes(payload)
        if name.endswith(".py"):
            py_compile.compile(str(fp), doraise=True)
    print(f"[cpt-v2-16k-bal] locally compiled & verified {len(scripts_map)} scripts under {preview_dir}", flush=True)
    if args.dry_run:
        return 0

    for name, (payload, mode) in scripts_map.items():
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", payload, mode=mode)
    print("[cpt-v2-16k-bal] all runtime scripts uploaded & SHA-256 verified.", flush=True)

    preflight = (
        "set -euo pipefail\n"
        "PY=/root/instinct-runtime/venv/bin/python\n"
        "$PY -m py_compile /root/instinct-runtime/v3_cpt_v2_16k_bal_3b_watcher.py "
        "/root/instinct-runtime/v3_cpt_v2_16k_bal_status_reporter.py\n"
        "bash -n /root/instinct-runtime/run_v3_cpt_v2_16k_bal_3b.sh\n"
        "bash -n /root/instinct-runtime/start_v3_cpt_v2_16k_bal_watcher.sh\n"
        "echo PREFLIGHT_16K_BAL_OK\n"
    )
    print(ssh_exec_bash_b64(args.host, args.port, preflight), flush=True)

    if args.arm:
        arm_out = ssh_exec(args.host, args.port, "/root/instinct-runtime/start_v3_cpt_v2_16k_bal_watcher.sh")
        print(f"[cpt-v2-16k-bal] {arm_out.strip()}", flush=True)
        check_script = (
            "set -euo pipefail\n"
            "sleep 3\n"
            "/root/instinct-runtime/start_v3_cpt_v2_16k_bal_watcher.sh --status\n"
            "echo '--- WATCHER LOG ---'\n"
            "tail -n 12 /root/instinct-runtime/logs/v3_cpt_v2_16k_bal_3b_watcher.log || true\n"
        )
        print(ssh_exec_bash_b64(args.host, args.port, check_script), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

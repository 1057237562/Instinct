#!/usr/bin/env python3
"""Pull a remote `.npz` or `.pth` milestone checkpoint to local disk and probe it on local RTX 5070 Ti.

Allows continuous zero-downtime milestone probing on the local 16 GiB RTX 5070 Ti while the
remote RTX 5090 continues training uninterrupted.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015


def _ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh", "-p", str(port), "-n",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        host,
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pull_file_verified(host: str, port: int, remote_path: str, local_path: Path) -> str:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    r_sha = subprocess.run(
        [*_ssh_base(host, port), f"sha256sum {remote_path}"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()[0]

    if local_path.is_file() and sha256_file(local_path) == r_sha:
        print(f"[pull] Cached {local_path.name} matches SHA {r_sha[:16]}...", flush=True)
        return r_sha

    t0 = time.perf_counter()
    tmp = local_path.with_suffix(local_path.suffix + ".part")
    print(f"[pull] Streaming {remote_path} -> {local_path}...", flush=True)
    proc = subprocess.Popen(
        [*_ssh_base(host, port), f"cat {remote_path}"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    h = hashlib.sha256()
    nbytes = 0
    with tmp.open("wb") as out:
        while True:
            chunk = proc.stdout.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
            nbytes += len(chunk)
    _, err = proc.communicate()
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Pull failed rc={proc.returncode}: {err.decode('utf-8', 'replace')}")
    got = h.hexdigest()
    if got != r_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Pull SHA mismatch: got={got} expected={r_sha}")
    tmp.replace(local_path)
    dt = time.perf_counter() - t0
    print(f"[pull] Verified {nbytes / (1024**2):.1f} MiB in {dt:.1f}s ({nbytes / (1024**2) / max(dt, 1e-3):.1f} MiB/s)", flush=True)
    return got


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remote_path", required=True, help="Remote .npz or .pth checkpoint path")
    p.add_argument("--tag", required=True, help="Use a fresh local probe tag when changing batch sizes")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--split", choices=["latest175", "full"], default="latest175")
    p.add_argument("--modes", default="nothink,think16k")
    p.add_argument("--temperature", type=float, default=None, help="Override temperature for all modes (legacy)")
    p.add_argument("--nothink_temp", type=float, default=0.0)
    p.add_argument("--think_temp", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--wasi_workers", type=int, default=10)
    p.add_argument("--ctx_think32k", type=int, default=32768)
    p.add_argument("--ctx_think64k", type=int, default=65536)
    p.add_argument("--batch_nothink", type=int, default=64, help="Local 4K slots (default 64)")
    p.add_argument("--batch_think16k", type=int, default=32,
                   help="RTX 5070 Ti 16K slots (default 32, use 48 for SSP Stage 1 comparisons)")
    p.add_argument("--batch_think32k", type=int, default=12)
    p.add_argument("--batch_think64k", type=int, default=6)
    p.add_argument("--config_path", default="trainer/config_instinct_v3_32k.json")
    p.add_argument("--keep_weights", action="store_true", help="Keep local .npz after converting to .pth")
    args = p.parse_args()
    if args.batch_nothink < 1 or args.batch_think16k < 1:
        p.error("--batch_nothink and --batch_think16k must be positive")

    probe_dir = ROOT / "out/live_probes" / args.tag
    remote_name = Path(args.remote_path).name
    local_file = probe_dir / remote_name
    pull_file_verified(args.host, args.port, args.remote_path, local_file)

    # Also pull sibling .json if it exists on remote (for .pth checkpoints from RLVR/OPD)
    cfg_arg = args.config_path
    if local_file.suffix == ".pth":
        remote_json = str(Path(args.remote_path).with_suffix(".json")).replace("\\", "/")
        chk = subprocess.run(
            [*_ssh_base(args.host, args.port), f"test -f {remote_json} && echo OK || echo NO"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        if "OK" in chk.stdout:
            local_json = local_file.with_suffix(".json")
            pull_file_verified(args.host, args.port, remote_json, local_json)
            cfg_arg = str(local_json)

    wrapper = (
        "import importlib.abc, importlib.machinery, importlib.util, runpy, sys\n"
        "from pathlib import Path\n"
        f"ROOT = Path({str(ROOT)!r})\n"
        "class _F(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if '.' in fullname: return None\n"
        "        d = ROOT / fullname\n"
        "        if (d / '__init__.py').is_file():\n"
        "            return importlib.util.spec_from_file_location(fullname, str(d / '__init__.py'), submodule_search_locations=[str(d)])\n"
        "        if d.is_dir():\n"
        "            s = importlib.machinery.ModuleSpec(fullname, None, is_package=True); s.submodule_search_locations = [str(d)]; return s\n"
        "        f = ROOT / f'{fullname}.py'\n"
        "        if f.is_file(): return importlib.util.spec_from_file_location(fullname, str(f))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _F())\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    nothink_modes = [m for m in modes if m == "nothink"]
    think_modes = [m for m in modes if m != "nothink"]
    nt_temp = args.temperature if args.temperature is not None else args.nothink_temp
    th_temp = args.temperature if args.temperature is not None else args.think_temp

    base_args = [
        sys.executable, "-u", "-c", wrapper, str(ROOT / "scripts/eval_lcbv6.py"),
        "--weights", str(local_file),
        "--tokenizer", "model_v3",
        "--config_path", cfg_arg,
        "--out_prefix", str(ROOT / "eval/livecodebench" / args.tag),
        "--split", args.split,
        "--top_p", str(args.top_p),
        "--ctx_nothink", "4096",
        "--ctx_think", "8192",
        "--ctx_think16k", "16384",
        "--ctx_think32k", str(args.ctx_think32k),
        "--ctx_think64k", str(args.ctx_think64k),
        "--batch_nothink", str(args.batch_nothink),
        "--batch_think", "16",
        "--batch_think16k", str(args.batch_think16k),
        "--batch_think32k", str(args.batch_think32k),
        "--batch_think64k", str(args.batch_think64k),
        "--seed", "42",
        "--wasi_workers", str(args.wasi_workers),
        "--skip_existing",
    ]
    if args.temperature is not None or not (nothink_modes and think_modes):
        t_use = nt_temp if not think_modes else th_temp
        cmd = [*base_args, "--modes", ",".join(modes), "--temperature", str(t_use)]
        print(f"[probe] Running eval_lcbv6.py ({modes}, T={t_use}) for {args.tag}", flush=True)
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    else:
        for sub_modes, t_use in [(nothink_modes, nt_temp), (think_modes, th_temp)]:
            cmd = [*base_args, "--modes", ",".join(sub_modes), "--temperature", str(t_use)]
            print(f"[probe] Running eval_lcbv6.py ({sub_modes}, T={t_use}) for {args.tag}", flush=True)
            res = subprocess.run(cmd, cwd=str(ROOT))
            if res.returncode != 0:
                raise SystemExit(res.returncode)
        # Write combined union summary across nothink + think modes
        union_cmd = [*base_args, "--modes", ",".join(modes), "--score_only"]
        res = subprocess.run(union_cmd, cwd=str(ROOT))
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    if local_file.suffix == ".npz" and not args.keep_weights:
        local_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

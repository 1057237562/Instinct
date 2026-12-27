#!/usr/bin/env python3
"""Convert remote `.npz` checkpoints to `.pth` if needed and create an FP32-averaged model soup on remote CPU."""
from __future__ import annotations

import argparse
import base64
import subprocess

DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015


def ssh_run_b64(host: str, port: int, script_lf: str) -> None:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    r = subprocess.run(
        [
            "ssh", "-p", str(port), "-n",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            host,
            f"printf %s {b64} | base64 -d | bash",
        ],
        stdin=subprocess.DEVNULL,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Remote soup command failed rc={r.returncode}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True, help="Remote path to checkpoint A (.npz or .pth)")
    p.add_argument("--b", required=True, help="Remote path to checkpoint B (.npz or .pth)")
    p.add_argument("--alpha", type=float, default=0.5, help="Weight on A (B gets 1-alpha)")
    p.add_argument("--out", required=True, help="Remote output .pth path")
    p.add_argument("--config_path", default="/root/instinct-runtime/config_instinct_v3_16k.json")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args()

    py = f"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
import torch

def ensure_pth(p_str: str) -> Path:
    p = Path(p_str)
    if p.suffix == ".pth":
        return p
    pth = p.with_suffix(".pth")
    if not pth.is_file() or pth.stat().st_mtime < p.stat().st_mtime:
        print(f"[convert] {{p}} -> {{pth}}", flush=True)
        subprocess.run(
            ["/root/miniconda3/bin/python", "/root/autodl-tmp/scripts/convert_cublas_checkpoint.py",
             "--input", str(p), "--output", str(pth)],
            check=True,
        )
    return pth

pa = ensure_pth({args.a!r})
pb = ensure_pth({args.b!r})
out = Path({args.out!r})
out.parent.mkdir(parents=True, exist_ok=True)
alpha = float({args.alpha!r})
beta = 1.0 - alpha

print(f"[soup] Loading {{pa}} (w={{alpha}}) + {{pb}} (w={{beta}})", flush=True)
sa = torch.load(pa, map_location="cpu", weights_only=True)
sb = torch.load(pb, map_location="cpu", weights_only=True)
if isinstance(sa, dict) and "model" in sa:
    sa = sa["model"]
if isinstance(sb, dict) and "model" in sb:
    sb = sb["model"]
assert set(sa.keys()) == set(sb.keys()), f"Key mismatch: {{len(sa)}} vs {{len(sb)}}"

merged = {{}}
max_abs = 0.0
for k in sa:
    ta, tb = sa[k], sb[k]
    if torch.is_floating_point(ta):
        m = (ta.float() * alpha + tb.float() * beta).to(ta.dtype)
        ma = float(m.abs().max().item())
        if ma > max_abs:
            max_abs = ma
        assert torch.isfinite(m).all(), f"Non-finite tensor in {{k}}"
        merged[k] = m
    else:
        merged[k] = ta.clone()

tmp = out.with_suffix(".pth.tmp")
torch.save(merged, tmp)
tmp.replace(out)
cfg_src = Path({args.config_path!r})
if cfg_src.is_file():
    shutil.copyfile(cfg_src, out.with_suffix(".json"))
sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"[soup] Saved {{out}} ({{len(merged)}} tensors, max_abs={{max_abs:.4f}}, sha256={{sha}})", flush=True)
"""
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "export CUDA_VISIBLE_DEVICES=\"\"\n"
        "export PYTHONUTF8=1\n"
        "export PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp\n"
        "/root/miniconda3/bin/python - <<'PY'\n"
        + py
        + "\nPY\n"
    )
    ssh_run_b64(args.host, args.port, script)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

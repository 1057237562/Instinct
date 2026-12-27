#!/usr/bin/env python3
"""Upload packed `instinctv3_sft_budget16k_v5` Arrow shards and launch Stage 1 SFT from `m10.npz` on remote RTX 5090."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015
M10_EXPECTED_SHA = "afa6fd8fc3d012602eab84635f5b9c97c28421cc71b9f8b389f80032cc580546"


def _ssh_base(host: str, port: int, *, stdin_null: bool = True) -> list[str]:
    cmd = [
        "ssh", "-p", str(port),
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
    ]
    if stdin_null:
        cmd.append("-n")
    cmd.append(host)
    return cmd


def ssh_bash_b64(host: str, port: int, script_lf: str) -> str:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    r = subprocess.run(
        [*_ssh_base(host, port, stdin_null=True), f"printf %s {b64} | base64 -d | bash"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"SSH rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r.stdout


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_packed_dir(host: str, port: int, local_dir: Path, remote_dir: str) -> None:
    files = sorted(p for p in local_dir.iterdir() if p.is_file())
    if not files or not (local_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Packed SFT dir incomplete: {local_dir}")

    local_hashes = {p.name: (p.stat().st_size, sha256_file(p)) for p in files}
    total_mb = sum(sz for sz, _ in local_hashes.values()) / (1024 * 1024)
    print(f"[upload] {len(files)} files ({total_mb:.1f} MiB) -> {remote_dir}", flush=True)

    # Check which files already match SHA-256 on remote so re-runs are resumable
    check_sh = f"mkdir -p {remote_dir}\nsha256sum {remote_dir}/* 2>/dev/null || true\n"
    remote_hashes: dict[str, str] = {}
    for line in ssh_bash_b64(host, port, check_sh).splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            remote_hashes[Path(parts[1]).name] = parts[0]

    to_send = [p for p in files if remote_hashes.get(p.name) != local_hashes[p.name][1]]
    if not to_send:
        print("[upload] All files already present and SHA-256 verified on remote!", flush=True)
        return

    print(f"[upload] Streaming {len(to_send)}/{len(files)} files via gzip-compressed SSH tar...", flush=True)
    t0 = time.perf_counter()
    # Stream tar.gz directly from Python pipe into remote `tar -xzf - -C remote_dir`
    proc = subprocess.Popen(
        [*_ssh_base(host, port, stdin_null=False), f"tar -xzf - -C {remote_dir}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|gz", compresslevel=1) as tf:
            for idx, p in enumerate(to_send, 1):
                tf.add(p, arcname=p.name)
                if idx % 4 == 0 or idx == len(to_send):
                    print(f"  [upload] queued {idx}/{len(to_send)} ({p.name})", flush=True)
    finally:
        proc.stdin.close()
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"tar upload failed rc={proc.returncode}: {err.decode('utf-8', 'replace')}")

    # Verify every file SHA-256 on remote
    verify_out = ssh_bash_b64(host, port, f"sha256sum {remote_dir}/*")
    got_hashes: dict[str, str] = {}
    for line in verify_out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            got_hashes[Path(parts[1]).name] = parts[0]
    for name, (_, expected) in local_hashes.items():
        got = got_hashes.get(name)
        if got != expected:
            raise RuntimeError(f"Remote SHA mismatch for {name}: got={got} expected={expected}")
    print(f"[upload] Verified {len(files)} files in {time.perf_counter() - t0:.1f}s!", flush=True)


def render_run_sh(remote_data_dir: str, lr: float, accum: int, seed: int) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{CUDA_VISIBLE_DEVICES:-}}" ]; then unset CUDA_VISIBLE_DEVICES; fi
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export INSTINCT_THINK_STATS=1
export PATH="/root/instinct-runtime/venv/bin:$PATH"

cd /root/autodl-tmp
OUT_DIR=/root/autodl-tmp/sft_budget16k_v5_out
MS_DIR=/root/autodl-tmp/sft_budget16k_v5_milestones
CKPT_DIR=/dev/shm/sft_budget16k_v5_ckpt
mkdir -p "$OUT_DIR" "$MS_DIR" "$CKPT_DIR" /root/instinct-runtime/logs

echo "===== [Stage 1 SFT budget16k_v5 from m10.npz] $(date '+%Y-%m-%d %H:%M:%S') ====="
M10_SHA=$(sha256sum /root/autodl-tmp/cpt_m10_pilot/m10.npz | awk '{{print $1}}')
echo "m10.npz sha256=$M10_SHA"
test "$M10_SHA" = "{M10_EXPECTED_SHA}"

exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \\
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \\
  --tokenizer_path ./model_v3 \\
  --train_type full_sft \\
  --from_weight /root/autodl-tmp/cpt_m10_pilot/m10.npz \\
  --from_resume 0 \\
  --data_path {remote_data_dir}/manifest.json \\
  --dtype bfloat16 \\
  --param_dtype bf16 \\
  --fp8 1 \\
  --fp8_filter auto \\
  --compute_profile v3_mxfp8_sft_16k \\
  --fused_ops \\
  --attention_backend cudnn \\
  --attention_cudnn_min_seq 4096 \\
  --optimizer muon \\
  --muon_mantissa 1 \\
  --muon_momentum_dtype fp32 \\
  --muon_batch_size 16 \\
  --muon_workspace_mb 512 \\
  --muon_gemm_backend cublas \\
  --allocator_backend async \\
  --allocator_cache_mib 128 \\
  --allocator_release_mib 30720 \\
  --use_grad_checkpoint 5 \\
  --ckpt5_hybrid_layers 24 \\
  --batch_size 1 \\
  --max_seq_len 16384 \\
  --sequence_buckets 16384 \\
  --loss_chunk_size 2048 \\
  --accumulation_steps {accum} \\
  --epochs 1 \\
  --seed {seed} \\
  --learning_rate {lr} \\
  --lr_schedule cosine \\
  --lr_warmup_ratio 0.03 \\
  --lr_init_ratio 0.10 \\
  --lr_min_ratio 0.05 \\
  --weight_decay 0.01 \\
  --adam_beta1 0.9 \\
  --adam_beta2 0.95 \\
  --z_loss_coef 1e-4 \\
  --grad_clip 1.0 \\
  --packing \\
  --packed_attention \\
  --copy_prefetch \\
  --async_checkpoint \\
  --tune \\
  --num_workers 4 \\
  --save_dir "$OUT_DIR" \\
  --checkpoint_dir "$CKPT_DIR" \\
  --save_weight instinctv3_sft_budget16k_v5 \\
  --milestone_dir "$MS_DIR" \\
  --milestone_fracs 0.20,0.40,0.60,0.80 \\
  --log_interval 32 \\
  --save_interval 5000
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--local_data", type=Path, default=ROOT / "dataset/instinctv3_sft_budget16k_v5/native_packed_16k")
    p.add_argument("--remote_data", default="/root/autodl-tmp/dataset/instinctv3_sft_budget16k_v5_packed_16k")
    p.add_argument("--lr", type=float, default=2.0e-5)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--upload_only", action="store_true")
    args = p.parse_args()

    upload_packed_dir(args.host, args.port, args.local_data, args.remote_data)
    if args.upload_only:
        return 0

    run_sh = render_run_sh(args.remote_data, args.lr, args.accum, args.seed)
    b64_sh = base64.b64encode(run_sh.encode("utf-8")).decode("ascii")
    launch = f"""set -euo pipefail
printf %s {b64_sh} | base64 -d > /root/instinct-runtime/run_v3_sft_budget16k_v5.sh
chmod +x /root/instinct-runtime/run_v3_sft_budget16k_v5.sh
rm -f /dev/shm/sft_budget16k_v5_ckpt/.pause_request
nohup bash /root/instinct-runtime/run_v3_sft_budget16k_v5.sh > /root/instinct-runtime/logs/v3_sft_budget16k_v5.log 2>&1 < /dev/null &
echo $! > /root/instinct-runtime/logs/v3_sft_budget16k_v5.pid
sleep 5
PID=$(cat /root/instinct-runtime/logs/v3_sft_budget16k_v5.pid)
echo "LAUNCHED_PID=$PID"
ps -fp "$PID"
tail -n 20 /root/instinct-runtime/logs/v3_sft_budget16k_v5.log || true
"""
    print(ssh_bash_b64(args.host, args.port, launch), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

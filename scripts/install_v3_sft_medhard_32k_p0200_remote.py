#!/usr/bin/env python3
"""Stage and launch 32K Hard-Algorithm CoT SFT (`instinctv3_sft_best_medhard_32k`) from Stage 1 `p0200` on remote RTX 5090."""
from __future__ import annotations

import argparse
import base64
import subprocess

DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015


def ssh_bash_b64(host: str, port: int, script_lf: str) -> str:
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
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"SSH rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r.stdout


def render_sh(args: argparse.Namespace) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{CUDA_VISIBLE_DEVICES:-}}" ]; then unset CUDA_VISIBLE_DEVICES; fi
cd /root/autodl-tmp
mkdir -p /root/instinct-runtime/logs \\
         /dev/shm/{args.run_name}_ckpt \\
         /root/autodl-tmp/{args.run_name}_out \\
         /root/autodl-tmp/{args.run_name}_milestones

eval "$(/root/instinct-runtime/venv/bin/python -c '
import json, shlex
env = json.load(open("/root/instinct-runtime/runtime_environment.json"))
for k, v in env.items():
    print(f"export {{k}}={{shlex.quote(str(v))}}")
')"

export INSTINCT_THINK_STATS=1

echo "===== [32K Hard-Algo CoT SFT {args.run_name} (989.5M tok, 30950x32K) from {args.from_weight}] $(date '+%Y-%m-%d %H:%M:%S') ====="
sha256sum "{args.from_weight}"

exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \\
  --config_path /root/instinct-runtime/config_instinct_v3_32k.json \\
  --tokenizer_path ./model_v3 \\
  --train_type full_sft \\
  --from_weight "{args.from_weight}" \\
  --from_resume {args.from_resume} \\
  --data_path "{args.data_manifest}" \\
  --dtype bfloat16 --param_dtype bf16 --fp8 1 --fp8_filter auto \\
  --compute_profile v3_mxfp8_sft_32k \\
  --fused_ops \\
  --attention_backend cudnn --attention_cudnn_min_seq 4096 \\
  --optimizer muon --muon_mantissa 1 --muon_momentum_dtype bf16 --muon_batch_size 16 --muon_workspace_mb 512 --muon_gemm_backend cublas \\
  --allocator_backend async --allocator_cache_mib 128 \\
  --batch_size 1 --max_seq_len 32768 --sequence_buckets 32768 \\
  --use_grad_checkpoint 4 --selective_cache_mib 6144 --loss_chunk_size 2048 --allocator_release_mib 30720 \\
  --accumulation_steps 4 --epochs 1 --seed {args.seed} \\
  --learning_rate {args.lr} --lr_schedule cosine --lr_warmup_ratio 0.03 --lr_init_ratio 0.15 --lr_min_ratio 0.08 \\
  --weight_decay 0.01 --adam_beta1 0.9 --adam_beta2 0.95 --z_loss_coef 0.0001 --grad_clip 1.0 \\
  --packing --packed_attention --copy_prefetch --async_checkpoint --tune \\
  --num_workers 4 \\
  --save_dir /root/autodl-tmp/{args.run_name}_out \\
  --checkpoint_dir /dev/shm/{args.run_name}_ckpt \\
  --save_weight {args.run_name} \\
  --milestone_dir /root/autodl-tmp/{args.run_name}_milestones \\
  --milestone_fracs {args.milestone_fracs} \\
  --log_interval 16 --save_interval 4000
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--from_weight",
        default="/root/autodl-tmp/sft_budget16k_v5_milestones/instinctv3_sft_budget16k_v5_1536_p0200_step8568.npz",
    )
    p.add_argument(
        "--data_manifest",
        default="/root/autodl-tmp/dataset/instinctv3_sft_best_medhard_32k_packed/manifest.json",
    )
    p.add_argument("--run_name", default="instinctv3_sft_medhard_32k_p0200")
    p.add_argument("--lr", type=float, default=1.0e-5)
    p.add_argument("--milestone_fracs", default="0.20,0.40,0.60,0.75,0.90")
    p.add_argument("--from_resume", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args()

    sh = render_sh(args)
    b64 = base64.b64encode(sh.encode("utf-8")).decode("ascii")
    launch = f"""set -euo pipefail
printf %s {b64} | base64 -d > /root/instinct-runtime/run_{args.run_name}.sh
chmod +x /root/instinct-runtime/run_{args.run_name}.sh
rm -f /dev/shm/{args.run_name}_ckpt/.pause_request
nohup bash /root/instinct-runtime/run_{args.run_name}.sh > /root/instinct-runtime/logs/{args.run_name}.log 2>&1 < /dev/null &
echo $! > /root/instinct-runtime/logs/{args.run_name}.pid
sleep 8
PID=$(cat /root/instinct-runtime/logs/{args.run_name}.pid)
echo "SFT32K_PID=$PID"
ps -fp "$PID"
tail -n 25 /root/instinct-runtime/logs/{args.run_name}.log || true
"""
    print(ssh_bash_b64(args.host, args.port, launch), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

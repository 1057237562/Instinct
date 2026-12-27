#!/usr/bin/env python3
"""Stage and launch Stage 2 DAPO+MGPO WASI RLVR (10.2K/12.3K budget) on remote RTX 5090."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path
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


def render_rlvr_sh(args: argparse.Namespace) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{CUDA_VISIBLE_DEVICES:-}}" ]; then unset CUDA_VISIBLE_DEVICES; fi
cd /root/autodl-tmp
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export INSTINCT_JUDGE_BACKEND=linux_subprocess
export PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp
export INSTINCT_PACKED_ATTENTION_BACKEND=flex
export INSTINCT_CAUSAL_ATTENTION_BACKEND=flex
export INSTINCT_MUON_BACKEND=batched
export INSTINCT_MUON_MANTISSA=1
export INSTINCT_MUON_MOMENTUM_DTYPE=bf16
export INSTINCT_MUON_FUSED_UPDATES=1
export INSTINCT_MUON_NS_BACKEND=triton
export INSTINCT_FLEX_AUTOTUNE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SAVE_DIR=/root/autodl-tmp/{args.run_name}_out
CKPT_DIR=/dev/shm/{args.run_name}_ckpt
mkdir -p "$SAVE_DIR" "$CKPT_DIR" /root/instinct-runtime/logs

echo "===== [Stage 2 RLVR {args.run_name} from {args.init_pth}] $(date '+%Y-%m-%d %H:%M:%S') ====="
sha256sum "{args.init_pth}"

exec /root/miniconda3/bin/python -u trainer/train_code_rlvr.py \\
  --init_weights "{args.init_pth}" \\
  --config_path "{args.config_path}" \\
  --tokenizer_path /root/autodl-tmp/model_v3 \\
  --train_data "{args.train_data}" \\
  --val_data "{args.val_data}" \\
  --save_name "{args.run_name}" \\
  --save_dir "$SAVE_DIR" \\
  --ckpt_dir "$CKPT_DIR" \\
  --difficulties easy,medium,hard,unknown \\
  --steps {args.steps} \\
  --problems_per_step {args.problems_per_step} \\
  --num_generations {args.num_generations} \\
  --rollout_batch_size {args.rollout_batch_size} \\
  --continuous_rollouts 1 \\
  --kv_budget_gb {args.kv_budget_gb} \\
  --check_interval 16 \\
  --grad_checkpoint 2 \\
  --compile_update 1 \\
  --lm_head_chunk_size 1024 \\
  --pack_update_tokens 12288 \\
  --max_new_tokens {args.max_new_tokens} \\
  --max_total_len {args.max_total_len} \\
  --temperature 0.85 \\
  --top_p 0.95 \\
  --think_ratio {args.think_ratio} \\
  --lr {args.lr} \\
  --min_lr {args.min_lr} \\
  --epsilon_low 0.20 \\
  --epsilon_high 0.28 \\
  --ppo_epochs 1 \\
  --ppo_minibatches 4 \\
  --advantage_mode dapo_centered \\
  --neg_ratio 0.45 \\
  --mask_truncated_nonloop 1 \\
  --length_norm_neg 1 \\
  --entropy_coef 0.004 \\
  --target_entropy 0.34 \\
  --entropy_floor 0.22 \\
  --overlong_buffer_frac 0.15 \\
  --overlong_penalty 0.15 \\
  --pass_len_bonus {args.pass_len_bonus} \\
  --curriculum_mode mgpo \\
  --platform_balance 1 \\
  --min_informative_probs 8 \\
  --max_oversample_waves 2 \\
  --val_temperature 0.6 \\
  --eval_interval {args.eval_interval} \\
  --save_interval {args.save_interval} \\
  --wasi_workers 48 \\
  --from_resume {args.from_resume} \\
  --seed {args.seed}
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init_pth", required=True)
    p.add_argument("--config_path", default="/root/instinct-runtime/config_instinct_v3_16k.json")
    p.add_argument("--train_data", default="/root/autodl-tmp/dataset/instinctv3_rlvr_v3/code_train.jsonl")
    p.add_argument("--val_data", default="/root/autodl-tmp/dataset/instinctv3_rlvr_v3/code_val_verified.jsonl")
    p.add_argument("--run_name", default="instinctv3_rlvr_v4_m10")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--problems_per_step", type=int, default=16)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--rollout_batch_size", type=int, default=64)
    p.add_argument("--kv_budget_gb", type=float, default=13.0)
    p.add_argument("--max_new_tokens", type=int, default=10240)
    p.add_argument("--max_total_len", type=int, default=12288)
    p.add_argument("--think_ratio", type=float, default=0.85)
    p.add_argument("--pass_len_bonus", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1.5e-6)
    p.add_argument("--min_lr", type=float, default=4e-7)
    p.add_argument("--eval_interval", type=int, default=25)
    p.add_argument("--save_interval", type=int, default=25)
    p.add_argument("--from_resume", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args()

    sh = render_rlvr_sh(args)
    b64 = base64.b64encode(sh.encode("utf-8")).decode("ascii")
    launch = f"""set -euo pipefail
printf %s {b64} | base64 -d > /root/instinct-runtime/run_{args.run_name}.sh
chmod +x /root/instinct-runtime/run_{args.run_name}.sh
rm -f /dev/shm/{args.run_name}_ckpt/.pause_request
nohup bash /root/instinct-runtime/run_{args.run_name}.sh > /root/instinct-runtime/logs/{args.run_name}.log 2>&1 < /dev/null &
echo $! > /root/instinct-runtime/logs/{args.run_name}.pid
sleep 6
PID=$(cat /root/instinct-runtime/logs/{args.run_name}.pid)
echo "RLVR_PID=$PID"
ps -fp "$PID"
tail -n 25 /root/instinct-runtime/logs/{args.run_name}.log || true
"""
    print(ssh_bash_b64(args.host, args.port, launch), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

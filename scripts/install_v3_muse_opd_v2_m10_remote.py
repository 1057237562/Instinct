#!/usr/bin/env python3
"""Stage and launch Stage 3 Length-Guarded Muse-Glimmer-1.5-30B-NVFP4 On-Policy OPD + WASI CISPO RLVR on remote RTX 5090."""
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


def render_vllm_sh(max_model_len: int) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH
export PYTHONUTF8=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_ATTENTION_BACKEND=FLASHINFER
exec /root/autodl-tmp/vllm-venv/bin/vllm serve /dev/shm/muse_models/Muse-Glimmer-1.5-30B-NVFP4 \\
    --served-model-name Muse-Glimmer-1.5-30B-NVFP4 \\
    --host 127.0.0.1 \\
    --port 8000 \\
    --max-model-len {max_model_len} \\
    --max-num-seqs 24 \\
    --max-num-batched-tokens 8192 \\
    --gpu-memory-utilization 0.85 \\
    --enable-sleep-mode \\
    --limit-mm-per-prompt '{{"image": 0, "video": 0}}' \\
    --enable-prefix-caching
"""


def render_opd_sh(args: argparse.Namespace) -> str:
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
export INSTINCT_FLEX_AUTOTUNE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SAVE_DIR=/root/autodl-tmp/{args.run_name}_out
CKPT_DIR=/dev/shm/{args.run_name}_ckpt
mkdir -p "$SAVE_DIR" "$CKPT_DIR" /root/instinct-runtime/logs

# Ensure vLLM Muse-30B server is healthy on 127.0.0.1:8000
if ! curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "[vLLM] Starting Muse-Glimmer-1.5-30B-NVFP4 sleep-mode server..."
  nohup bash /root/instinct-runtime/run_muse_vllm_opd_16k.sh > /root/instinct-runtime/logs/muse_vllm_opd_16k.log 2>&1 < /dev/null &
  echo $! > /root/instinct-runtime/logs/muse_vllm_opd_16k.pid
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "[vLLM] Ready after $((i*3))s"
      break
    fi
    sleep 3
  done
  curl -sf http://127.0.0.1:8000/health >/dev/null
fi

echo "===== [Stage 3 Muse-30B OPD+RLVR {args.run_name} from {args.init_pth}] $(date '+%Y-%m-%d %H:%M:%S') ====="
sha256sum "{args.init_pth}"

exec /root/miniconda3/bin/python -u trainer/train_opd.py \\
  --init_weights "{args.init_pth}" \\
  --config_path "{args.config_path}" \\
  --tokenizer_path /root/autodl-tmp/model_v3 \\
  --teacher_backend http \\
  --teacher_url http://127.0.0.1:8000 \\
  --teacher_model Muse-Glimmer-1.5-30B-NVFP4 \\
  --teacher_tokenizer_path /dev/shm/muse_models/Muse-Glimmer-1.5-30B-NVFP4 \\
  --teacher_vllm_sleep 1 \\
  --teacher_http_concurrency 16 \\
  --teacher_http_timeout 300 \\
  --teacher_reasoning_effort "{args.effort}" \\
  --local_files_only 1 \\
  --teacher_temperature 1.0 \\
  --train_data "{args.train_data}" \\
  --val_data "{args.val_data}" \\
  --save_name "{args.run_name}" \\
  --save_dir "$SAVE_DIR" \\
  --ckpt_dir "$CKPT_DIR" \\
  --steps {args.steps} \\
  --problems_per_step {args.problems_per_step} \\
  --num_generations {args.num_generations} \\
  --rollout_batch_size {args.rollout_batch_size} \\
  --continuous_rollouts 1 \\
  --kv_budget_gb {args.kv_budget_gb} \\
  --check_interval 32 \\
  --max_new_tokens {args.max_new_tokens} \\
  --max_total_len {args.max_total_len} \\
  --temperature 0.85 \\
  --top_p 0.95 \\
  --think_ratio {args.think_ratio} \\
  --use_mxfp8_cache 1 \\
  --keep_kv_cache 1 \\
  --use_grad_checkpoint 2 \\
  --max_span_tokens 16 \\
  --span_adv_mode exact \\
  --align_eos 1 \\
  --skip_unclosed_think 1 \\
  --opd_think_only {args.opd_think_only} \\
  --opd_weight {args.opd_weight} \\
  --rlvr_weight {args.rlvr_weight} \\
  --strict_pass_gate 1 \\
  --rlvr_skip_zero_pass 1 \\
  --rlvr_skip_all_pass 1 \\
  --opd_clamp_failed_pos 1 \\
  --pass_len_bonus {args.pass_len_bonus} \\
  --mask_truncated_nonloop 0 \\
  --nonloop_rep_thresh 0.68 \\
  --length_norm_neg 1 \\
  --overlong_buffer_frac 0.20 \\
  --overlong_penalty {args.overlong_penalty} \\
  --loop_tail_penalty 0.30 \\
  --loop_tail_frac 0.35 \\
  --loop_rep_thresh 0.68 \\
  --unclosed_think_penalty {args.unclosed_think_penalty} \\
  --curriculum_mode mgpo \\
  --loss_type cispo \\
  --cispo_eps_high 5.0 \\
  --adv_norm {args.adv_norm} \\
  --adv_clip 4.0 \\
  --neg_ratio 0.50 \\
  --ref_kl_beta 0.0 \\
  --optimizer adamw \\
  --param_dtype bf16 \\
  --fp32_master_weights 1 \\
  --lr {args.lr} \\
  --min_lr {args.min_lr} \\
  --weight_decay 0.01 \\
  --ppo_epochs 1 \\
  --entropy_floor 0.18 \\
  --pack_update_tokens 16384 \\
  --student_chunk_size 256 \\
  --wasi_workers 48 \\
  --wasi_timeout_s 2 \\
  --eval_interval {args.eval_interval} \\
  --save_interval {args.save_interval} \\
  --from_resume {args.from_resume} \\
  --skip_init_val 1 \\
  --seed {args.seed}
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init_pth", required=True)
    p.add_argument("--config_path", default="/root/instinct-runtime/config_instinct_v3_16k.json")
    p.add_argument("--train_data", default="/root/autodl-tmp/dataset/instinctv3_rlvr_v3/code_train_opd_medhard_v3.jsonl")
    p.add_argument("--val_data", default="/root/autodl-tmp/dataset/instinctv3_rlvr_v3/code_val_verified.jsonl")
    p.add_argument("--run_name", default="instinctv3_muse_opd_v2_m10")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="low")
    p.add_argument("--adv_norm", choices=["whiten", "seg_whiten", "seg_center", "group_center"], default="seg_whiten")
    p.add_argument("--opd_think_only", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--problems_per_step", type=int, default=8)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--rollout_batch_size", type=int, default=32)
    p.add_argument("--kv_budget_gb", type=float, default=14.0)
    p.add_argument("--max_new_tokens", type=int, default=12288)
    p.add_argument("--max_total_len", type=int, default=14336)
    p.add_argument("--think_ratio", type=float, default=0.85)
    p.add_argument("--opd_weight", type=float, default=0.25)
    p.add_argument("--rlvr_weight", type=float, default=1.00)
    p.add_argument("--pass_len_bonus", type=float, default=0.20)
    p.add_argument("--overlong_penalty", type=float, default=0.25)
    p.add_argument("--unclosed_think_penalty", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=1.5e-6)
    p.add_argument("--min_lr", type=float, default=4e-7)
    p.add_argument("--eval_interval", type=int, default=25)
    p.add_argument("--save_interval", type=int, default=25)
    p.add_argument("--from_resume", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args()

    vllm_sh = render_vllm_sh(max_model_len=max(16384, args.max_total_len + 2048))
    opd_sh = render_opd_sh(args)
    b64_v = base64.b64encode(vllm_sh.encode("utf-8")).decode("ascii")
    b64_o = base64.b64encode(opd_sh.encode("utf-8")).decode("ascii")
    launch = f"""set -euo pipefail
printf %s {b64_v} | base64 -d > /root/instinct-runtime/run_muse_vllm_opd_16k.sh
chmod +x /root/instinct-runtime/run_muse_vllm_opd_16k.sh
printf %s {b64_o} | base64 -d > /root/instinct-runtime/run_{args.run_name}.sh
chmod +x /root/instinct-runtime/run_{args.run_name}.sh
rm -f /dev/shm/{args.run_name}_ckpt/.pause_request
nohup bash /root/instinct-runtime/run_{args.run_name}.sh > /root/instinct-runtime/logs/{args.run_name}.log 2>&1 < /dev/null &
echo $! > /root/instinct-runtime/logs/{args.run_name}.pid
sleep 5
PID=$(cat /root/instinct-runtime/logs/{args.run_name}.pid)
echo "OPD_PID=$PID"
ps -fp "$PID"
tail -n 20 /root/instinct-runtime/logs/{args.run_name}.log || true
"""
    print(ssh_bash_b64(args.host, args.port, launch), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

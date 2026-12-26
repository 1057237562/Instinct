#!/usr/bin/env python3
"""Stage, preflight, and start Instinct V3 CPT v7 Cooldown (3.0B, 72/14/14, 5e-6 cosine -> 2e-7) on AutoDL."""
from __future__ import annotations

import argparse
from pathlib import Path
import py_compile

from install_v3_cpt_v6_remote import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ROOT,
    ssh_bash_b64,
    ssh_write_file,
)


def render_run_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PATH="/root/instinct-runtime/venv/bin:$PATH"

cd /root/autodl-tmp
mkdir -p /root/autodl-tmp/cpt_v7_3b_out /root/autodl-tmp/cpt_v7_3b_soup /dev/shm/cpt_v7_3b_ckpt /dev/shm/instinct_xz_cpt_v7_3b /root/instinct-runtime/logs

echo "===== [CPT v7 3.0B Cooldown 72/14/14 cosine 5e-6->2e-7 embed_scale=0.25] $(date '+%Y-%m-%d %H:%M:%S') ====="
exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \\
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \\
  --tokenizer_path ./model_v3 \\
  --train_type pretrain \\
  --data_path /root/autodl-tmp/dataset/cpt_v3_v7_3b_cooldown_clean_xz \\
  --dtype bfloat16 \\
  --param_dtype bf16 \\
  --fp8 1 \\
  --fp8_filter auto \\
  --compute_profile v2_mxfp8_16k \\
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
  --batch_size 1 \\
  --max_seq_len 16384 \\
  --sequence_buckets 16384 \\
  --accumulation_steps 6 \\
  --epochs 1 \\
  --learning_rate 5e-6 \\
  --adam_embed_lr_scale 0.25 \\
  --lr_schedule cosine \\
  --lr_warmup_ratio 0.03 \\
  --lr_init_ratio 0.10 \\
  --lr_min_ratio 0.04 \\
  --weight_decay 0.05 \\
  --adam_beta2 0.95 \\
  --z_loss_coef 1e-4 \\
  --grad_clip 1.0 \\
  --packing \\
  --packed_attention \\
  --copy_prefetch \\
  --async_checkpoint \\
  --tune \\
  --xz_cache_dir /dev/shm/instinct_xz_cpt_v7_3b \\
  --xz_prefetch_shards 2 \\
  --delete_consumed_xz_shards \\
  --save_weight pretrain_v3_cpt_v7_3b \\
  --save_dir /root/autodl-tmp/cpt_v7_3b_out \\
  --checkpoint_dir /dev/shm/cpt_v7_3b_ckpt \\
  --milestone_dir /root/autodl-tmp/cpt_v7_3b_soup \\
  --milestone_fracs 0.50,0.85,0.92,0.96 \\
  --log_interval 24 \\
  --save_interval 3000 \\
  "$@"
"""


def render_supervisor_py() -> str:
    src = (ROOT / "scripts/install_v3_cpt_v6_remote.py").read_text(encoding="utf-8")
    # Reuse the battle-tested v6 supervisor template cleanly with v7 paths & planned steps (183,105)
    body = src.split("def render_supervisor_py() -> str:\n    return r'''", 1)[1].split("'''\n\n\ndef render_start_sh", 1)[0]
    repls = [
        ("CPT v6 8.0B (68/16/16, 1.5e-5 cosine -> 1.5e-6", "CPT v7 3.0B Cooldown (72/14/14, 5e-6 cosine -> 2e-7"),
        ("pretrain_v3_cpt_v6_8b", "pretrain_v3_cpt_v7_3b"),
        ("PLANNED_STEPS = 488282", "PLANNED_STEPS = 183105"),
        ("cpt_v3_v6_8b_clean_xz", "cpt_v3_v7_3b_cooldown_clean_xz"),
        ("cpt_v6_8b_out", "cpt_v7_3b_out"),
        ("init_cpt_v6_anchor.npz", "init_cpt_v7_anchor.npz"),
        ("cpt_v6_8b_ckpt", "cpt_v7_3b_ckpt"),
        ("cpt_v6_8b_soup", "cpt_v7_3b_soup"),
        ("instinct_v3_cpt_v6_8b_soup_w4.npz", "instinct_v3_cpt_v7_3b_soup_w4.npz"),
        ("run_v3_cpt_v6_8b.sh", "run_v3_cpt_v7_3b.sh"),
        ("v3_cpt_v6_8b.log", "v3_cpt_v7_3b.log"),
        ("v3_cpt_v6_8b.pid", "v3_cpt_v7_3b.pid"),
        ("v3_cpt_v6_supervisor", "v3_cpt_v7_supervisor"),
        (".disable_cpt_v6_autostart", ".disable_cpt_v7_autostart"),
        ("v6_final_vs_soup_selector", "v7_final_vs_soup_selector"),
        ("RUNNING_CPT_V6", "RUNNING_CPT_V7"),
        ("BUILDING_V6_SOUP", "BUILDING_V7_SOUP"),
        ('("p0880", "p0940", "p0970")', '("p0850", "p0920", "p0960")'),
        ("cpt_v6_", "cpt_v7_"),
        ("CPT v6", "CPT v7"),
    ]
    for a, b in repls:
        body = body.replace(a, b)
    return body


def render_start_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail
RUNTIME=/root/instinct-runtime
PID_FILE="$RUNTIME/v3_cpt_v7_supervisor.pid"
STATE_FILE="$RUNTIME/v3_cpt_v7_supervisor_state.json"

if [ "${1:-}" = "--status" ]; then
  if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "SUPERVISOR_RUNNING pid=$(cat "$PID_FILE")"
  else
    echo "SUPERVISOR_STOPPED"
  fi
  [ -f "$STATE_FILE" ] && cat "$STATE_FILE"
  exit 0
fi

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "ALREADY_RUNNING pid=$(cat "$PID_FILE")"
  exit 0
fi

mkdir -p "$RUNTIME/logs"
nohup "$RUNTIME/venv/bin/python" -u "$RUNTIME/v3_cpt_v7_supervisor.py" >> "$RUNTIME/logs/v3_cpt_v7_supervisor.stdout.log" 2>&1 < /dev/null &
sleep 2
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "STARTED pid=$(cat "$PID_FILE")"
else
  echo "START_FAILED"
  tail -n 20 "$RUNTIME/logs/v3_cpt_v7_supervisor.stdout.log" || true
  exit 1
fi
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--start", action="store_true")
    args = ap.parse_args()

    files = [
        ("run_v3_cpt_v7_3b.sh", render_run_sh(), "0755"),
        ("v3_cpt_v7_supervisor.py", render_supervisor_py(), "0755"),
        ("start_v3_cpt_v7_supervisor.sh", render_start_sh(), "0755"),
    ]
    preview = ROOT / "tmp/cpt_v7_preview"
    preview.mkdir(parents=True, exist_ok=True)
    for name, body, mode in files:
        lp = preview / name
        lp.write_bytes(body.replace("\r\n", "\n").encode("utf-8"))
        if name.endswith(".py"):
            py_compile.compile(str(lp), doraise=True)
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", lp.read_bytes(), mode=mode)

    check = ssh_bash_b64(args.host, args.port, """set -e
bash -n /root/instinct-runtime/run_v3_cpt_v7_3b.sh
bash -n /root/instinct-runtime/start_v3_cpt_v7_supervisor.sh
/root/instinct-runtime/venv/bin/python -m py_compile /root/instinct-runtime/v3_cpt_v7_supervisor.py
echo "PREFLIGHT_CPT_V7_OK"
""").strip()
    print(check, flush=True)

    if args.start:
        out = ssh_bash_b64(args.host, args.port, """set -e
rm -f /dev/shm/cpt_v7_3b_ckpt/.pause_request /root/instinct-runtime/.disable_cpt_v7_autostart
/root/instinct-runtime/start_v3_cpt_v7_supervisor.sh
sleep 25
/root/instinct-runtime/start_v3_cpt_v7_supervisor.sh --status
""")
        print(out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

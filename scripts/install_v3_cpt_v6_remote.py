#!/usr/bin/env python3
"""Stage, sync `--adam_embed_lr_scale`, preflight, and start Instinct V3 CPT v6 (8.0B, 68/16/16) on AutoDL."""
from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import py_compile
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh", "-p", str(port), "-n",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        host,
    ]


def ssh_exec(host: str, port: int, cmd: str) -> str:
    res = subprocess.run([*_ssh_base(host, port), cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"SSH failed rc={res.returncode}: {cmd}\n{res.stdout}\n{res.stderr}")
    return res.stdout


def ssh_bash_b64(host: str, port: int, script_lf: str) -> str:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    return ssh_exec(host, port, f"printf %s {b64} | base64 -d | bash")


def ssh_write_file(host: str, port: int, remote_path: str, content: bytes, mode: str = "0755") -> str:
    expected = _sha256_bytes(content)
    tmp = f"{remote_path}.tmp.stage"
    parent = remote_path.rsplit("/", 1)[0]
    ssh_exec(host, port, f"mkdir -p {parent}")
    ssh_stream = [a for a in _ssh_base(host, port) if a != "-n"]
    res = subprocess.run([*ssh_stream, f"cat > {tmp}"], input=content, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"stream failed for {remote_path}: {res.stderr.decode('utf-8', 'replace')}")
    got = ssh_bash_b64(
        host,
        port,
        f"set -e\nsha=$(sha256sum {tmp} | awk '{{print $1}}')\nchmod {mode} {tmp}\nmv -f {tmp} {remote_path}\necho $sha\n",
    ).strip()
    if got != expected:
        raise RuntimeError(f"SHA mismatch on {remote_path}: {got} != {expected}")
    return got


def render_run_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PATH="/root/instinct-runtime/venv/bin:$PATH"

cd /root/autodl-tmp
mkdir -p /root/autodl-tmp/cpt_v6_8b_out /root/autodl-tmp/cpt_v6_8b_soup /dev/shm/cpt_v6_8b_ckpt /dev/shm/instinct_xz_cpt_v6_8b /root/instinct-runtime/logs

echo "===== [CPT v6 8.0B 68/16/16 cosine 1.5e-5->1.5e-6 embed_scale=0.25] $(date '+%Y-%m-%d %H:%M:%S') ====="
exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \\
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \\
  --tokenizer_path ./model_v3 \\
  --train_type pretrain \\
  --data_path /root/autodl-tmp/dataset/cpt_v3_v6_8b_clean_xz \\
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
  --learning_rate 1.5e-5 \\
  --adam_embed_lr_scale 0.25 \\
  --lr_schedule cosine \\
  --lr_warmup_ratio 0.02 \\
  --lr_init_ratio 0.10 \\
  --lr_min_ratio 0.10 \\
  --weight_decay 0.05 \\
  --adam_beta2 0.95 \\
  --z_loss_coef 1e-4 \\
  --grad_clip 1.0 \\
  --packing \\
  --packed_attention \\
  --copy_prefetch \\
  --async_checkpoint \\
  --tune \\
  --xz_cache_dir /dev/shm/instinct_xz_cpt_v6_8b \\
  --xz_prefetch_shards 2 \\
  --delete_consumed_xz_shards \\
  --save_weight pretrain_v3_cpt_v6_8b \\
  --save_dir /root/autodl-tmp/cpt_v6_8b_out \\
  --checkpoint_dir /dev/shm/cpt_v6_8b_ckpt \\
  --milestone_dir /root/autodl-tmp/cpt_v6_8b_soup \\
  --milestone_fracs 0.25,0.50,0.75,0.88,0.94,0.97 \\
  --log_interval 24 \\
  --save_interval 3000 \\
  "$@"
"""


def render_supervisor_py() -> str:
    return r'''#!/usr/bin/env python3
"""Supervisor for CPT v6 8.0B (68/16/16, 1.5e-5 cosine -> 1.5e-6, adam_embed_lr_scale=0.25):
- Verifies XZ shard manifest + init anchor weights before launch.
- Supports `--delete_consumed_xz_shards` so 16 shards (~8.5 GiB) never fill /root/autodl-tmp.
- Supervises training with 7-tier OOM ladder and resume safety.
- Upon completion (`steps >= 488282` or `epoch >= 1`), builds 4-way late-decay soup
  (`p0880`+`p0940`+`p0970`+`final`), runs `eval_cpt_selector.py`, and exits cleanly (no shutdown).
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import zipfile

import numpy as np

RUNTIME = Path("/root/instinct-runtime")
REPO = Path("/root/autodl-tmp")
PYTHON = str(RUNTIME / "venv/bin/python")
LOGS = RUNTIME / "logs"

TAG = "pretrain_v3_cpt_v6_8b"
PLANNED_STEPS = 488282
DATASET_DIR = REPO / "dataset/cpt_v3_v6_8b_clean_xz"
OUT_DIR = REPO / "cpt_v6_8b_out"
INIT_NPZ = OUT_DIR / "init_cpt_v6_anchor.npz"
FINAL_NPZ = OUT_DIR / f"{TAG}_1536.npz"
CKPT_DIR = Path("/dev/shm/cpt_v6_8b_ckpt")
RESUME_NPZ = CKPT_DIR / f"{TAG}_1536_resume.npz"
PAUSE_FLAG = CKPT_DIR / ".pause_request"
SOUP_DIR = REPO / "cpt_v6_8b_soup"
SOUP_NPZ = SOUP_DIR / "instinct_v3_cpt_v6_8b_soup_w4.npz"
SOUP_SHA = SOUP_DIR / "SHA256SUMS.json"

RUNNER = RUNTIME / "run_v3_cpt_v6_8b.sh"
TRAIN_LOG = LOGS / "v3_cpt_v6_8b.log"
TRAIN_PID = RUNTIME / "v3_cpt_v6_8b.pid"
LOCK_PATH = RUNTIME / "v3_cpt_v6_supervisor.lock"
PID_PATH = RUNTIME / "v3_cpt_v6_supervisor.pid"
STATE_PATH = RUNTIME / "v3_cpt_v6_supervisor_state.json"
SUP_LOG = LOGS / "v3_cpt_v6_supervisor.log"
DISABLE_FLAG = RUNTIME / ".disable_cpt_v6_autostart"
SELECTOR_REPORT = LOGS / "v6_final_vs_soup_selector.json"
SELECTOR_LOG = LOGS / "v6_final_vs_soup_selector.log"

SELECTOR_SCRIPT = RUNTIME / "eval_cpt_selector.py"
EVAL_HUMANEVAL = RUNTIME / "eval_data/HumanEval.jsonl.gz"
EVAL_MBPP = RUNTIME / "eval_data/MbppPlus-v0.2.0.parquet"

POLL_SECONDS = 20
LADDER = [
    {"tier": 0, "args": ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "24", "--loss_chunk_size", "2048", "--allocator_release_mib", "30720"]},
    {"tier": 1, "args": ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "28", "--loss_chunk_size", "2048", "--allocator_release_mib", "29696"]},
    {"tier": 2, "args": ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "32", "--loss_chunk_size", "1024", "--allocator_release_mib", "28672"]},
    {"tier": 3, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "8192", "--loss_chunk_size", "1024", "--allocator_release_mib", "29696"]},
    {"tier": 4, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "6144", "--loss_chunk_size", "1024", "--allocator_release_mib", "28672"]},
    {"tier": 5, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "4096", "--loss_chunk_size", "1024", "--allocator_release_mib", "26624"]},
    {"tier": 6, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "1792", "--loss_chunk_size", "1024", "--allocator_release_mib", "24576"]},
]
OOM_RE = re.compile(r"(cuda_error_out_of_memory|out of memory|cuMemAlloc(?:Async)?[^\n]*error 2)", re.IGNORECASE)
STOP = False


def _on_signal(signum, _frame):
    global STOP
    STOP = True
    log_msg(f"Received signal {signum}; exiting supervisor cleanly.")


def log_msg(msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with SUP_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


def atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"phase": "PREFLIGHT", "tier_idx": 0}


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    state["supervisor_pid"] = os.getpid()
    atomic_write_json(STATE_PATH, state)


def find_procs(tokens: tuple[str, ...]) -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
            if all(t in cmd for t in tokens):
                pids.append(pid)
        except OSError:
            continue
    return sorted(pids)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_npz_progress(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path, "r") as zf:
            raw = zf.read("__metadata__.npy")
        meta = json.loads(str(np.load(io.BytesIO(raw), allow_pickle=False).item()))
        return meta.get("progress") or {}
    except Exception:
        return None


def verify_dataset(start_shard_idx: int = 0) -> tuple[bool, str]:
    mp = DATASET_DIR / "manifest.json"
    if not mp.is_file():
        return False, f"missing {mp}"
    m = json.loads(mp.read_text(encoding="utf-8"))
    shards = m.get("shards") or []
    verified = 0
    for s in shards:
        if int(s["index"]) < start_shard_idx:
            continue
        sp = DATASET_DIR / s["filename"]
        if not sp.is_file() or sp.stat().st_size != int(s["compressed_bytes"]):
            return False, f"missing/size mismatch {s['filename']}"
        if sha256_file(sp) != s["compressed_sha256"]:
            return False, f"SHA mismatch {s['filename']}"
        verified += 1
    return True, f"verified {verified}/{len(shards)} remaining XZ shards ({int(m.get('total_tokens', 0)):,} tokens)"


def avg_script() -> Path:
    for p in (REPO / "scripts/average_cublas_checkpoints.py", RUNTIME / "average_cublas_checkpoints.py"):
        if p.is_file():
            return p
    raise FileNotFoundError("average_cublas_checkpoints.py not found")


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("CPT v6 supervisor already running.", flush=True)
        return 0
    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")

    state = load_state()
    log_msg(f"Started CPT v6 supervisor (PID {os.getpid()}, phase={state.get('phase')}).")
    save_state(state)

    while not STOP:
        phase = state.get("phase", "PREFLIGHT")
        if phase in ("COMPLETED", "PAUSED"):
            log_msg(f"Phase={phase}; exiting cleanly.")
            return 0
        if DISABLE_FLAG.exists():
            time.sleep(POLL_SECONDS)
            continue

        if phase == "PREFLIGHT":
            if find_procs(("trainer/train_cublas.py",)):
                time.sleep(POLL_SECONDS)
                continue
            res_prog = read_npz_progress(RESUME_NPZ)
            start_shard = int((res_prog.get("xz_cursor") or [0, 0])[0]) if res_prog else 0
            if not res_prog and not INIT_NPZ.is_file():
                log_msg(f"Waiting for init anchor {INIT_NPZ}...")
                time.sleep(POLL_SECONDS)
                continue
            ok, msg = verify_dataset(start_shard)
            if not ok:
                log_msg(f"Waiting for dataset: {msg}")
                time.sleep(POLL_SECONDS)
                continue
            init_desc = f"resume step={res_prog.get('steps')}" if res_prog else f"init={INIT_NPZ.name} sha={sha256_file(INIT_NPZ)[:16]}..."
            log_msg(f"[PREFLIGHT] {msg} | {init_desc}")
            state["init_weights"] = str(INIT_NPZ)
            state["phase"] = "RUNNING_CPT_V6"
            save_state(state)
            continue

        if phase == "RUNNING_CPT_V6":
            if find_procs(("trainer/train_cublas.py", TAG)):
                time.sleep(POLL_SECONDS)
                continue
            prog = read_npz_progress(FINAL_NPZ)
            if prog is not None and (int(prog.get("steps", 0)) >= PLANNED_STEPS or int(prog.get("epoch", 0)) >= 1):
                log_msg(f"CPT v6 completed cleanly: {prog}")
                state["phase"] = "BUILDING_V6_SOUP"
                save_state(state)
                continue
            if PAUSE_FLAG.exists():
                log_msg("Detected .pause_request; marking PAUSED.")
                state["phase"] = "PAUSED"
                save_state(state)
                return 0

            tier_idx = int(state.get("tier_idx", 0))
            if tier_idx >= len(LADDER):
                log_msg("ERROR: Exhausted all 7 OOM tiers.")
                state["phase"] = "ERROR"
                save_state(state)
                return 1
            tier = LADDER[tier_idx]
            res_prog = read_npz_progress(RESUME_NPZ)
            if res_prog is not None and int(res_prog.get("steps", 0)) > 0:
                launch_args = ["--from_weight", "none", "--from_resume", "1", *tier["args"]]
                log_msg(f"Resuming CPT v6 at step {res_prog.get('steps')} (tier {tier['tier']})...")
            else:
                launch_args = ["--from_weight", str(INIT_NPZ), *tier["args"]]
                log_msg(f"Starting CPT v6 fresh from {INIT_NPZ.name} (tier {tier['tier']})...")

            log_pos = TRAIN_LOG.stat().st_size if TRAIN_LOG.is_file() else 0
            lf = TRAIN_LOG.open("ab")
            try:
                proc = subprocess.Popen(
                    ["nohup", str(RUNNER), *launch_args],
                    stdin=subprocess.DEVNULL,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                lf.close()
            TRAIN_PID.write_text(f"{proc.pid}\n", encoding="utf-8")
            log_msg(f"Launched CPT v6 PID {proc.pid}; monitoring...")

            while not STOP:
                time.sleep(POLL_SECONDS)
                if not find_procs(("trainer/train_cublas.py", TAG)):
                    break

            new_log = ""
            if TRAIN_LOG.is_file():
                with TRAIN_LOG.open("rb") as f:
                    f.seek(min(log_pos, TRAIN_LOG.stat().st_size))
                    new_log = f.read().decode("utf-8", errors="replace")
            if "Native training paused:" in new_log or PAUSE_FLAG.exists():
                log_msg("Trainer exited via clean pause; marking PAUSED.")
                state["phase"] = "PAUSED"
                save_state(state)
                return 0
            if OOM_RE.search(new_log):
                state["tier_idx"] = tier_idx + 1
                save_state(state)
                log_msg(f"Detected OOM; advancing to tier {state['tier_idx']}.")
                continue
            prog = read_npz_progress(FINAL_NPZ)
            if prog is not None and (int(prog.get("steps", 0)) >= PLANNED_STEPS or int(prog.get("epoch", 0)) >= 1):
                state["phase"] = "BUILDING_V6_SOUP"
                save_state(state)
                continue
            log_msg("Trainer exited unexpectedly; retrying after 30s...")
            time.sleep(30)
            continue

        if phase == "BUILDING_V6_SOUP":
            inputs = []
            for tag in ("p0880", "p0940", "p0970"):
                cands = sorted(SOUP_DIR.glob(f"{TAG}_1536_{tag}_step*.npz"))
                if cands:
                    inputs.append(cands[-1])
            if len(inputs) == 3 and FINAL_NPZ.is_file():
                inputs.append(FINAL_NPZ)
                log_msg(f"Building 4-way CPT v6 soup from {[p.name for p in inputs]}...")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
                res = subprocess.run(
                    [PYTHON, "-u", str(avg_script()), "--inputs", *[str(p) for p in inputs], "--output", str(SOUP_NPZ)],
                    cwd=str(REPO), env=env, capture_output=True, text=True,
                )
                if res.returncode == 0 and SOUP_NPZ.is_file():
                    sha = sha256_file(SOUP_NPZ)
                    atomic_write_json(SOUP_SHA, {
                        SOUP_NPZ.name: {"bytes": SOUP_NPZ.stat().st_size, "sha256": sha},
                        "inputs": [p.name for p in inputs],
                    })
                    log_msg(f"Built {SOUP_NPZ.name} sha={sha[:16]}...; running eval_cpt_selector.py...")
                    with SELECTOR_LOG.open("a", encoding="utf-8") as lf:
                        subprocess.run(
                            [
                                PYTHON, "-u", str(SELECTOR_SCRIPT),
                                "--candidate", f"cpt_v6_final={FINAL_NPZ}",
                                "--candidate", f"cpt_v6_soup_w4={SOUP_NPZ}",
                                "--tokenizer", str(REPO / "model_v3/tokenizer.json"),
                                "--humaneval", str(EVAL_HUMANEVAL),
                                "--mbpp", str(EVAL_MBPP),
                                "--out-json", str(SELECTOR_REPORT),
                                "--batch-size", "32", "--max-new-tokens", "384", "--workers", "16",
                            ],
                            stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                        )
            state["phase"] = "COMPLETED"
            save_state(state)
            log_msg("CPT v6 8.0B pipeline COMPLETED cleanly (no shutdown).")
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_start_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail
RUNTIME=/root/instinct-runtime
PID_FILE="$RUNTIME/v3_cpt_v6_supervisor.pid"
STATE_FILE="$RUNTIME/v3_cpt_v6_supervisor_state.json"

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
nohup "$RUNTIME/venv/bin/python" -u "$RUNTIME/v3_cpt_v6_supervisor.py" >> "$RUNTIME/logs/v3_cpt_v6_supervisor.stdout.log" 2>&1 < /dev/null &
sleep 2
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "STARTED pid=$(cat "$PID_FILE")"
else
  echo "START_FAILED"
  tail -n 20 "$RUNTIME/logs/v3_cpt_v6_supervisor.stdout.log" || true
  exit 1
fi
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--sync-code", action="store_true", help="Sync updated optim.py/graph.py/train_cublas.py (--adam_embed_lr_scale)")
    ap.add_argument("--start", action="store_true", help="Launch supervisor immediately after staging")
    args = ap.parse_args()

    if args.sync_code:
        for rel in ("model/dense_cublas/optim.py", "model/dense_cublas/graph.py", "trainer/train_cublas.py"):
            lp = ROOT / rel
            sha = ssh_write_file(args.host, args.port, f"/root/autodl-tmp/{rel}", lp.read_bytes(), mode="0644")
            print(f"[sync] {rel} -> sha={sha[:16]}...", flush=True)

    files = [
        ("run_v3_cpt_v6_8b.sh", render_run_sh(), "0755"),
        ("v3_cpt_v6_supervisor.py", render_supervisor_py(), "0755"),
        ("start_v3_cpt_v6_supervisor.sh", render_start_sh(), "0755"),
    ]
    preview = ROOT / "tmp/cpt_v6_preview"
    preview.mkdir(parents=True, exist_ok=True)
    for name, body, mode in files:
        lp = preview / name
        lp.write_bytes(body.replace("\r\n", "\n").encode("utf-8"))
        if name.endswith(".py"):
            py_compile.compile(str(lp), doraise=True)
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", lp.read_bytes(), mode=mode)

    check = ssh_bash_b64(args.host, args.port, """set -e
bash -n /root/instinct-runtime/run_v3_cpt_v6_8b.sh
bash -n /root/instinct-runtime/start_v3_cpt_v6_supervisor.sh
/root/instinct-runtime/venv/bin/python -m py_compile /root/instinct-runtime/v3_cpt_v6_supervisor.py
cd /root/autodl-tmp && /root/instinct-runtime/venv/bin/python -c "from trainer.train_cublas import parser; a=parser().parse_args(['--adam_embed_lr_scale','0.25']); assert abs(a.adam_embed_lr_scale-0.25)<1e-9; print('EMBED_LR_SCALE_CLI_OK')"
echo "PREFLIGHT_CPT_V6_OK"
""").strip()
    print(check, flush=True)

    if args.start:
        out = ssh_bash_b64(args.host, args.port, """set -e
rm -f /dev/shm/cpt_v6_8b_ckpt/.pause_request /root/instinct-runtime/.disable_cpt_v6_autostart
/root/instinct-runtime/start_v3_cpt_v6_supervisor.sh
sleep 25
/root/instinct-runtime/start_v3_cpt_v6_supervisor.sh --status
echo "--- SUP_LOG ---"
tail -n 10 /root/instinct-runtime/logs/v3_cpt_v6_supervisor.log || true
echo "--- V6_LOG ---"
tail -n 8 /root/instinct-runtime/logs/v3_cpt_v6_8b.log || true
echo "--- GPU ---"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
""")
        print(out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

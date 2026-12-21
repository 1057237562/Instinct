#!/usr/bin/env python3
"""Stage and optionally arm Instinct V3 Stage 1 16K Packed SFT (`instinctv3_sft_s1`) on AutoDL.

Safety invariants:
- Pure Python subprocess SSH with base64-encoded UTF-8 LF transfers (never passes
  complex quotes/pipes through Windows PowerShell 5.1).
- NEVER kills or signals any training process directly. The detached handoff watcher
  waits until:
    1. No competing `trainer/train_cublas.py` process is active,
    2. `v3_cpt_v3_verified_3b_watcher.py` and `average_cublas_checkpoints.py` have exited,
    3. The selected init weights file exists, is a valid native `.npz` checkpoint, and
       matches the expected upstream SHA-256 (e.g. CPT v3 watcher's `cpt_soup_sha256`),
    4. The packed 16K SFT Arrow cache passes `manifest.json` + shard byte-size checks,
    5. Both the checkpoint/output filesystem (`--checkpoint-dir`, default
       `/root/autodl-tmp/sft_s1_checkpoints`, `>= 18 GiB` free for atomic 8.1 GiB
       resume replacement + 2.15 GiB final weights) and the milestone filesystem
       (`--milestone-dir`, default `/root/instinct-runtime/sft_s1_milestones`,
       `>= 12 GiB` free for 5× 2.15 GiB milestones) have sufficient free space.
- Never overwrites an existing SFT S1 resume checkpoint with `steps > 0` (automatically
  resumes with `--from_weight none --from_resume 1`).
- Multi-epoch safe: checks `epoch >= TARGET_EPOCHS` (not hardcoded `epoch >= 1`).
- NEVER invokes system shutdown/poweroff on AutoDL; archives final weights with SHA-256
  on completion and stays safely powered on.
- Creating `/root/instinct-runtime/.disable_sft_s1_autostart` inhibits launch.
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

STAGE2_FINAL_SHA256 = "9f86f00812d0a9631b31cd8558e38af889fbfe10860fede9cf068871cf14690b"

INIT_PRESETS = {
    "auto_cpt_v3": {
        "weights_path": "/root/instinct-runtime/cpt_v3_verified_3b_final/pretrain_v3_cpt_v3_verified_3b_1536.npz",
        "soup_weights_path": "/root/autodl-tmp/cpt_v3_verified_3b_soup/instinct_v3_cpt_v3_verified_3b_soup_w4.npz",
        "wait_watcher_state": "/root/instinct-runtime/v3_cpt_v3_verified_3b_watcher_state.json",
        "wait_watcher_proc": "v3_cpt_v3_verified_3b_watcher.py",
        "state_sha_key": "cpt_soup_sha256",
        "expected_sha256": "",
        "auto_select": True,
        "label": "Auto-select CPT v3 Final vs 4-way Soup (HumanEval+MBPP)",
    },
    "cpt_v3_soup": {
        "weights_path": "/root/autodl-tmp/cpt_v3_verified_3b_soup/instinct_v3_cpt_v3_verified_3b_soup_w4.npz",
        "soup_weights_path": "",
        "wait_watcher_state": "/root/instinct-runtime/v3_cpt_v3_verified_3b_watcher_state.json",
        "wait_watcher_proc": "v3_cpt_v3_verified_3b_watcher.py",
        "state_sha_key": "cpt_soup_sha256",
        "expected_sha256": "",
        "auto_select": False,
        "label": "CPT v3 Verified 3B 4-way Soup",
    },
    "cpt_v3_final": {
        "weights_path": "/root/instinct-runtime/cpt_v3_verified_3b_final/pretrain_v3_cpt_v3_verified_3b_1536.npz",
        "soup_weights_path": "",
        "wait_watcher_state": "/root/instinct-runtime/v3_cpt_v3_verified_3b_watcher_state.json",
        "wait_watcher_proc": "v3_cpt_v3_verified_3b_watcher.py",
        "state_sha_key": "",
        "expected_sha256": "",
        "auto_select": False,
        "label": "CPT v3 Verified 3B Final",
    },
    "stage2_final": {
        "weights_path": "/root/autodl-tmp/stage2_final/pretrain_v3_wsd_decay_16k_v2_1536.npz",
        "soup_weights_path": "",
        "wait_watcher_state": "",
        "wait_watcher_proc": "",
        "state_sha_key": "",
        "expected_sha256": STAGE2_FINAL_SHA256,
        "auto_select": False,
        "label": "Stage 2 Decay 16K Final",
    },
}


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
        raise RuntimeError(
            f"SSH command failed (rc={res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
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
        raise RuntimeError(
            f"Failed streaming {remote_path} (rc={res.returncode}): {res.stderr.decode('utf-8', errors='replace')}"
        )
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


def render_run_sft_s1_sh(cfg: dict) -> str:
    milestone_flags = ""
    if cfg["milestone_fracs"]:
        milestone_flags = (
            f"  --milestone_dir {cfg['milestone_dir']} \\\n"
            f"  --milestone_fracs {cfg['milestone_fracs']} \\\n"
        )
    return f'''#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{CUDA_VISIBLE_DEVICES:-}}" ]; then unset CUDA_VISIBLE_DEVICES; fi
cd /root/autodl-tmp
mkdir -p /root/instinct-runtime/logs {cfg['checkpoint_dir']} {cfg['save_dir']} {cfg['milestone_dir']}

eval "$(/root/instinct-runtime/venv/bin/python -c '
import json, shlex
env = json.load(open("/root/instinct-runtime/runtime_environment.json"))
for k, v in env.items():
    print(f"export {{k}}={{shlex.quote(str(v))}}")
')"

export INSTINCT_THINK_STATS=1

# Caller (v3_sft_s1_watcher.py) passes --from_weight / --from_resume + OOM ladder args via "$@"
exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \\
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \\
  --tokenizer_path ./model_v3 \\
  --train_type full_sft \\
  --data_path {cfg['dataset_dir']}/manifest.json \\
  --dtype bfloat16 --param_dtype bf16 --fp8 1 --fp8_filter auto \\
  --compute_profile v3_mxfp8_sft_16k \\
  --fused_ops \\
  --attention_backend cudnn --attention_cudnn_min_seq 4096 \\
  --optimizer muon --muon_mantissa 1 --muon_momentum_dtype fp32 --muon_batch_size 16 --muon_workspace_mb 512 --muon_gemm_backend cublas \\
  --allocator_backend async --allocator_cache_mib 128 \\
  --batch_size 1 --max_seq_len 16384 --sequence_buckets 16384 \\
  --accumulation_steps {cfg['accumulation_steps']} --epochs {cfg['epochs']} --seed {cfg['seed']} \\
  --learning_rate {cfg['learning_rate']} --lr_schedule {cfg['lr_schedule']} --lr_warmup_ratio {cfg['lr_warmup_ratio']} --lr_init_ratio {cfg['lr_init_ratio']} --lr_min_ratio {cfg['lr_min_ratio']} \\
  --weight_decay {cfg['weight_decay']} --adam_beta1 {cfg['adam_beta1']} --adam_beta2 {cfg['adam_beta2']} --z_loss_coef {cfg['z_loss_coef']} --grad_clip {cfg['grad_clip']} \\
  --packing --packed_attention --copy_prefetch --async_checkpoint --tune \\
  --num_workers 4 \\
  --save_dir {cfg['save_dir']} --checkpoint_dir {cfg['checkpoint_dir']} \\
  --save_weight {cfg['weight_tag']} \\
{milestone_flags}  --log_interval {cfg['log_interval']} --save_interval {cfg['save_interval']} \\
  "$@"
'''


def render_sft_s1_status_reporter_py(cfg: dict) -> str:
    return f'''#!/usr/bin/env python3
"""Lightweight status publisher for Instinct V3 Stage 1 16K Packed SFT."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

RUNTIME = Path("/root/instinct-runtime")
LOG_PATH = RUNTIME / "logs/v3_sft_s1.log"
STATUS_PATH = RUNTIME / "logs/v3_sft_s1.status.json"
MANIFEST_PATH = Path({cfg['dataset_dir']!r}) / "manifest.json"
RESUME_PATH = {cfg['checkpoint_dir'] + '/' + cfg['weight_tag'] + '_1536_resume.npz'!r}

WEIGHT_TAG = {cfg['weight_tag']!r}
TOKENS_PER_BLOCK = 16384
ACCUM_STEPS = {cfg['accumulation_steps']}
TARGET_EPOCHS = {cfg['epochs']}

METRIC_RE = re.compile(
    r"Epoch:\\[(\\d+)/(\\d+)\\]\\((\\d+)/(\\d+)\\),\\s*loss:\\s*([^\\s,]+),\\s*learning_rate:\\s*([^\\s,]+)(?:.*?tokens/s:\\s*([^\\s,]+))?"
)
THINK_RE = re.compile(
    r"ThinkStats:\\s*batches=(\\d+)\\s+sup_tokens=(\\d+)\\s+think_share=([0-9.]+)\\s+answer_share=([0-9.]+)\\s+think_blocks=(\\d+)\\s+closed=(\\d+)\\s+close_rate=([0-9.]+)"
)
PAUSED_RE = re.compile(r"Native training paused: verified full state at step (\\d+)\\.")
COMPLETED_RE = re.compile(r"\\{{'weights':.*'steps':\\s*(\\d+)\\}}")


def boot_time() -> float:
    for line in Path("/proc/stat").read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    return 0.0


BTIME = boot_time()
CLK_TCK = os.sysconf("SC_CLK_TCK")


def planned_blocks_per_epoch() -> int:
    try:
        if MANIFEST_PATH.is_file():
            m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            return sum(int(item.get("blocks", 0)) for item in (m.get("bucket_ranges") or []))
    except Exception:
        pass
    return 52420


def find_trainer_proc():
    best = None
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\\x00", " ")
            if "trainer/train_cublas.py" not in cmdline or f"--save_weight {{WEIGHT_TAG}}" not in cmdline:
                continue
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            fields = stat_text[rparen + 2 :].split()
            start_ticks = int(fields[19])
            created = BTIME + start_ticks / CLK_TCK
            pid = int(entry.name)
            if best is None or created > best[1]:
                best = (pid, created)
        except OSError:
            continue
    return best


def read_tail(path: Path, max_bytes: int = 131072) -> str:
    if not path.is_file():
        return ""
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        return f.read().decode("utf-8", errors="replace")


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\\n", encoding="utf-8")
    os.replace(tmp, path)


def build_status(prev: dict) -> dict:
    proc = find_trainer_proc()
    tail = read_tail(LOG_PATH)
    steps = prev.get("steps", 0)
    cur_epoch = prev.get("epoch", 0)
    total_epochs = TARGET_EPOCHS
    blocks_per_epoch = planned_blocks_per_epoch()
    loss = (prev.get("result") or {{}}).get("loss")
    lr = (prev.get("result") or {{}}).get("learning_rate")
    tok_s = (prev.get("result") or {{}}).get("tokens_per_second")
    think_stats = prev.get("think_stats")
    last_paused = None
    last_completed = None

    for line in tail.splitlines():
        m = METRIC_RE.search(line)
        if m:
            cur_epoch = int(m.group(1))
            total_epochs = int(m.group(2))
            in_epoch = int(m.group(3))
            blocks_per_epoch = int(m.group(4))
            steps = (cur_epoch - 1) * blocks_per_epoch + in_epoch
            try:
                v = float(m.group(5))
                if v == v:
                    loss = v
                lr = float(m.group(6))
                if m.group(7):
                    tok_s = float(m.group(7))
            except ValueError:
                pass
        tm = THINK_RE.search(line)
        if tm:
            think_stats = {{
                "sup_tokens_window": int(tm.group(2)),
                "think_share": float(tm.group(3)),
                "answer_share": float(tm.group(4)),
                "think_blocks": int(tm.group(5)),
                "closed": int(tm.group(6)),
                "close_rate": float(tm.group(7)),
            }}
        pm = PAUSED_RE.search(line)
        if pm:
            last_paused = int(pm.group(1))
        if "'paused': True" not in line:
            cm = COMPLETED_RE.search(line)
            if cm:
                last_completed = int(cm.group(1))

    now = time.time()
    if proc is not None:
        pid, created = proc
        phase = "running" if steps > 0 else "starting"
    else:
        pid = prev.get("pid")
        created = prev.get("process_created")
        if (last_completed is not None and last_completed >= steps
                and (last_paused is None or last_completed > last_paused)):
            steps = last_completed
            phase = "completed"
        elif last_paused is not None and last_paused >= steps:
            steps = last_paused
            phase = "paused"
        elif prev.get("status") in ("paused", "completed"):
            phase = prev["status"]
        else:
            phase = "waiting" if steps == 0 else "interrupted"

    total_planned_steps = blocks_per_epoch * total_epochs
    res = {{}}
    if loss is not None:
        res["loss"] = loss
    if lr is not None:
        res["learning_rate"] = lr
    if tok_s is not None:
        res["tokens_per_second"] = tok_s
    out = {{
        "status": phase,
        "pid": pid,
        "target": "instinct_v3_1b_dense_sft_s1_16k",
        "epoch": cur_epoch,
        "total_epochs": total_epochs,
        "steps": steps,
        "total_planned_steps": total_planned_steps,
        "progress_pct": round(100.0 * steps / max(total_planned_steps, 1), 2),
        "updates": steps // ACCUM_STEPS,
        "accumulated": steps % ACCUM_STEPS if phase == "running" else 0,
        "processed_slot_tokens": steps * TOKENS_PER_BLOCK,
        "planned_slot_tokens": total_planned_steps * TOKENS_PER_BLOCK,
        "updated_at": now,
        "process_created": created,
        "resume_path": RESUME_PATH,
        "result": res,
    }}
    if think_stats is not None:
        out["think_stats"] = think_stats
    return out


def main() -> None:
    prev = {{}}
    if STATUS_PATH.is_file():
        try:
            prev = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev = {{}}
    while True:
        try:
            cur = build_status(prev)
            atomic_write_json(STATUS_PATH, cur)
            prev = cur
        except Exception:
            pass
        time.sleep(5)


if __name__ == "__main__":
    main()
'''


def render_sft_s1_watcher_py(cfg: dict) -> str:
    return f'''#!/usr/bin/env python3
"""Detached handoff supervisor for Instinct V3 Stage 1 16K Packed SFT (`{cfg['weight_tag']}`).

Safety invariants:
- Never interrupts, signals, or touches any other trainer or upstream watcher process.
- Waits until:
    1. No competing `trainer/train_cublas.py` process is running,
    2. Upstream watcher / checkpoint averaging (`average_cublas_checkpoints.py`) has exited,
    3. Init weights exist, pass `.npz` metadata check, and match upstream SHA-256 (when configured),
    4. Packed 16K SFT Arrow manifest + all 16 shard sizes match,
    5. Both `/` overlay and milestone filesystem meet free-space minimums (waits cleanly if low).
- Never overwrites an existing SFT S1 resume checkpoint with `steps > 0`.
- Multi-epoch safe (`epoch >= TARGET_EPOCHS`).
- Never invokes system power-off commands; archives final weights with SHA-256 on completion.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import zipfile

import numpy as np

RUNTIME = Path("/root/instinct-runtime")
REPO = Path("/root/autodl-tmp")
PYTHON = str(RUNTIME / "venv/bin/python")
LOGS = RUNTIME / "logs"
CKPT_DIR = Path({cfg['checkpoint_dir']!r})
OUT_DIR = Path({cfg['save_dir']!r})

LOCK_PATH = RUNTIME / "v3_sft_s1_watcher.lock"
PID_PATH = RUNTIME / "v3_sft_s1_watcher.pid"
STATE_PATH = RUNTIME / "v3_sft_s1_watcher_state.json"
WATCHER_LOG = LOGS / "v3_sft_s1_watcher.log"
DISABLE_FLAG = RUNTIME / ".disable_sft_s1_autostart"
PAUSE_REQUEST = CKPT_DIR / ".pause_request"
LEGACY_PAUSE_REQUEST = RUNTIME / "checkpoints/.pause_request"

INIT_LABEL = {cfg['init_label']!r}
INIT_WEIGHTS = Path({cfg['init_weights']!r})
SOUP_WEIGHTS = Path({cfg['soup_weights']!r}) if {cfg['soup_weights']!r} else None
AUTO_SELECT_INIT = {cfg['auto_select']!r}
INIT_EXPECTED_SHA256 = {cfg['init_expected_sha256']!r}
UPSTREAM_STATE_PATH = Path({cfg['wait_watcher_state']!r}) if {cfg['wait_watcher_state']!r} else None
UPSTREAM_WATCHER_PROC = {cfg['wait_watcher_proc']!r}
UPSTREAM_SHA_KEY = {cfg['state_sha_key']!r}
SELECTOR_SCRIPT = RUNTIME / "eval_cpt_selector.py"
SELECTOR_REPORT = LOGS / "v3_cpt_selector_report.json"
SELECTOR_LOG = LOGS / "v3_cpt_selector.log"
EVAL_HUMANEVAL = RUNTIME / "eval_data/HumanEval.jsonl.gz"
EVAL_MBPP = RUNTIME / "eval_data/MbppPlus-v0.2.0.parquet"

SFT_TAG = {cfg['weight_tag']!r}
TARGET_EPOCHS = {cfg['epochs']}
SFT_LOG = LOGS / "v3_sft_s1.log"
SFT_RESUME = CKPT_DIR / f"{{SFT_TAG}}_1536_resume.npz"
SFT_WEIGHTS = OUT_DIR / f"{{SFT_TAG}}_1536.npz"
SFT_PID_PATH = RUNTIME / "v3_sft_s1.pid"
SFT_REPORTER = RUNTIME / "v3_sft_s1_status_reporter.py"
SFT_REPORTER_PID = RUNTIME / "v3_sft_s1_reporter.pid"
SFT_DATASET = Path({cfg['dataset_dir']!r})
SFT_RUNNER = RUNTIME / "run_v3_sft_s1.sh"
SFT_MILESTONE_DIR = Path({cfg['milestone_dir']!r})
SFT_FINAL_SHA = OUT_DIR / "SHA256SUMS.json"

POLL_SECONDS = 15
MIN_CKPT_FREE_BYTES = int({cfg['min_ckpt_free_gib']} * 1024**3)
MIN_MILESTONE_FREE_BYTES = int({cfg['min_milestone_free_gib']} * 1024**3)
COPY_CHUNK = 16 * 1024**2

# Proven 7-tier OOM fallback ladder for SM120 32,607 MiB (`v3_mxfp8_sft_16k`, B=1, seq=16384).
LADDER = [
    {{"tier": 0, "ckpt": 5, "hybrid": 24, "cache_mib": None, "lc": 2048, "release_mib": 30720}},
    {{"tier": 1, "ckpt": 5, "hybrid": 28, "cache_mib": None, "lc": 2048, "release_mib": 29696}},
    {{"tier": 2, "ckpt": 5, "hybrid": 32, "cache_mib": None, "lc": 1024, "release_mib": 28672}},
    {{"tier": 3, "ckpt": 4, "hybrid": None, "cache_mib": 8192, "lc": 1024, "release_mib": 29696}},
    {{"tier": 4, "ckpt": 4, "hybrid": None, "cache_mib": 6144, "lc": 1024, "release_mib": 28672}},
    {{"tier": 5, "ckpt": 4, "hybrid": None, "cache_mib": 4096, "lc": 1024, "release_mib": 26624}},
    {{"tier": 6, "ckpt": 4, "hybrid": None, "cache_mib": 1792, "lc": 1024, "release_mib": 24576}},
]

METRIC_RE = re.compile(
    r"Epoch:\\[(\\d+)/(\\d+)\\]\\((\\d+)/(\\d+)\\),\\s*loss:\\s*([^\\s,]+),\\s*learning_rate:\\s*([^\\s,]+)"
)
PAUSED_RE = re.compile(r"Native training paused: verified full state at step (\\d+)\\.")
COMPLETED_RE = re.compile(r"\\{{'weights':.*'steps':\\s*(\\d+)\\}}")
OOM_RE = re.compile(
    r"(cuda_error_out_of_memory|out of memory|cuMemAlloc(?:Async)?[^\\n]*error 2|\\berror 2\\b)",
    re.IGNORECASE,
)

STOP_WATCHER = False


def _on_signal(signum, _frame):
    global STOP_WATCHER
    STOP_WATCHER = True
    log_msg(f"Received signal {{signum}}; SFT S1 watcher exiting cleanly without affecting any running trainer.")


def log_msg(msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with WATCHER_LOG.open("a", encoding="utf-8") as f:
            f.write(f"[{{ts}}] {{msg}}\\n")
    except OSError:
        pass


def atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\\n", encoding="utf-8")
    os.replace(tmp, path)


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {{"phase": "PREFLIGHT", "tier_idx": 0}}


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    state["watcher_pid"] = os.getpid()
    atomic_write_json(STATE_PATH, state)


def find_procs(must_contain: tuple[str, ...]) -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            if not raw:
                continue
            cmd = raw.decode("utf-8", errors="ignore").replace("\\x00", " ")
            if all(tok in cmd for tok in must_contain):
                pids.append(pid)
        except OSError:
            continue
    return sorted(pids)


def find_blocking_procs() -> list[tuple[str, list[int]]]:
    blockers = []
    all_t = set(find_procs(("trainer/train_cublas.py",)))
    own = set(find_procs(("trainer/train_cublas.py", SFT_TAG)))
    other_t = sorted(all_t - own)
    if other_t:
        blockers.append(("other_train_cublas", other_t))
    if UPSTREAM_WATCHER_PROC:
        uw = find_procs((UPSTREAM_WATCHER_PROC,))
        if uw:
            blockers.append((UPSTREAM_WATCHER_PROC, uw))
    avg = find_procs(("average_cublas_checkpoints.py",))
    if avg:
        blockers.append(("average_cublas_checkpoints.py", avg))
    return blockers


def parse_log_markers(text: str) -> tuple[int | None, int | None, int | None]:
    last_metric = None
    last_paused = None
    last_completed = None
    for line in text.splitlines():
        m = METRIC_RE.search(line)
        if m:
            last_metric = (int(m.group(1)) - 1) * int(m.group(4)) + int(m.group(3))
        pm = PAUSED_RE.search(line)
        if pm:
            last_paused = int(pm.group(1))
        if "'paused': True" not in line:
            cm = COMPLETED_RE.search(line)
            if cm:
                last_completed = int(cm.group(1))
    return last_metric, last_paused, last_completed


def read_npz_meta(path: Path) -> tuple[dict, list[str]]:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        if "__metadata__.npy" not in names:
            raise ValueError(f"missing __metadata__.npy in {{path}}")
        raw = zf.read("__metadata__.npy")
    meta = json.loads(str(np.load(io.BytesIO(raw), allow_pickle=False).item()))
    return meta, names


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(COPY_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_copy(src: Path, dst: Path) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    src_size = src.stat().st_size
    src_h = hashlib.sha256()
    try:
        with src.open("rb") as in_f, tmp.open("wb") as out_f:
            for chunk in iter(lambda: in_f.read(COPY_CHUNK), b""):
                src_h.update(chunk)
                out_f.write(chunk)
            out_f.flush()
            os.fsync(out_f.fileno())
        src_digest = src_h.hexdigest()
        dst_size = tmp.stat().st_size
        if dst_size != src_size:
            raise RuntimeError(f"size mismatch copying {{src.name}}: {{dst_size}} != {{src_size}}")
        dst_digest = sha256_file(tmp)
        if dst_digest != src_digest:
            raise RuntimeError(f"SHA-256 mismatch copying {{src.name}}: {{dst_digest}} != {{src_digest}}")
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)
        return {{"bytes": dst_size, "sha256": dst_digest}}
    finally:
        if tmp.exists():
            tmp.unlink()


def check_dataset_ready() -> tuple[bool, str]:
    mp = SFT_DATASET / "manifest.json"
    if not mp.is_file():
        return False, f"missing {{mp}}"
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        ident = m.get("identity") or {{}}
        if ident.get("kind") != "sft" or ident.get("format") != 2:
            return False, f"unexpected manifest identity: {{ident}}"
        files = m.get("files") or []
        if not files:
            return False, "manifest has zero shards"
        total_bytes = 0
        for item in files:
            sp = SFT_DATASET / item["name"]
            if not sp.is_file():
                return False, f"missing shard {{item['name']}}"
            sz = sp.stat().st_size
            if sz != int(item["bytes"]):
                return False, f"size mismatch on {{item['name']}}: {{sz}} != {{item['bytes']}}"
            total_bytes += sz
        blocks = sum(int(b.get("blocks", 0)) for b in (m.get("bucket_ranges") or []))
        return True, f"verified {{len(files)}} shards ({{total_bytes / 1024**3:.2f}} GiB), {{blocks:,}} packed 16K blocks"
    except Exception as exc:
        return False, f"invalid manifest: {{exc}}"


def check_init_ready(state: dict) -> tuple[bool, str, Path | None, str]:
    expected_sha = INIT_EXPECTED_SHA256
    ustate = {{}}
    if UPSTREAM_STATE_PATH is not None:
        if not UPSTREAM_STATE_PATH.is_file():
            return False, f"waiting for upstream state {{UPSTREAM_STATE_PATH}}", None, ""
        try:
            ustate = json.loads(UPSTREAM_STATE_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"unreadable upstream state: {{exc}}", None, ""
        phase = ustate.get("phase")
        if phase != "COMPLETED":
            return False, f"waiting for upstream phase=COMPLETED (currently {{phase}})", None, ""

    if not AUTO_SELECT_INIT:
        if UPSTREAM_SHA_KEY:
            expected_sha = str(ustate.get(UPSTREAM_SHA_KEY) or "")
            if not expected_sha:
                return False, f"upstream COMPLETED but missing {{UPSTREAM_SHA_KEY}} in {{UPSTREAM_STATE_PATH}}", None, ""
        if not INIT_WEIGHTS.is_file():
            return False, f"waiting for init weights {{INIT_WEIGHTS}}", None, ""
        try:
            read_npz_meta(INIT_WEIGHTS)
        except Exception as exc:
            return False, f"init weights not yet readable ({{INIT_WEIGHTS.name}}): {{exc}}", None, ""
        got_sha = sha256_file(INIT_WEIGHTS)
        if expected_sha and got_sha != expected_sha:
            return False, f"init weights SHA-256 mismatch: {{got_sha[:16]}} != {{expected_sha[:16]}}", None, ""
        return True, f"{{INIT_LABEL}} verified ({{INIT_WEIGHTS.name}}, sha256={{got_sha[:16]}}...)", INIT_WEIGHTS, got_sha

    # Auto-select between CPT v3 Final and CPT v3 4-way Soup via fast remote HumanEval + MBPP base greedy.
    # NOTE: Only runs once at CPT -> SFT handoff; SFT S1 milestones are verified locally, never by this watcher.
    if not INIT_WEIGHTS.is_file():
        return False, f"waiting for CPT final weights {{INIT_WEIGHTS}}", None, ""
    try:
        read_npz_meta(INIT_WEIGHTS)
    except Exception as exc:
        return False, f"CPT final weights unreadable: {{exc}}", None, ""
    final_sha = sha256_file(INIT_WEIGHTS)

    soup_ok = False
    soup_sha = ""
    if SOUP_WEIGHTS is not None and SOUP_WEIGHTS.is_file():
        try:
            read_npz_meta(SOUP_WEIGHTS)
            soup_sha = sha256_file(SOUP_WEIGHTS)
            exp_soup = str(ustate.get(UPSTREAM_SHA_KEY) or "") if UPSTREAM_SHA_KEY else ""
            if exp_soup and soup_sha != exp_soup:
                return False, f"CPT soup SHA-256 mismatch: {{soup_sha[:16]}} != {{exp_soup[:16]}}", None, ""
            soup_ok = True
        except Exception as exc:
            return False, f"CPT soup weights unreadable: {{exc}}", None, ""

    if not soup_ok:
        log_msg(f"CPT soup not present at {{SOUP_WEIGHTS}}; falling back to CPT final {{INIT_WEIGHTS.name}}.")
        return True, f"CPT v3 Final (no soup present, sha256={{final_sha[:16]}}...)", INIT_WEIGHTS, final_sha

    # Reuse cached selector report if exact candidate SHA-256s match (idempotent across watcher restarts)
    if SELECTOR_REPORT.is_file():
        try:
            rep = json.loads(SELECTOR_REPORT.read_text(encoding="utf-8"))
            cands = {{c["name"]: c["sha256"] for c in (rep.get("candidates") or [])}}
            if cands.get("cpt_v3_final") == final_sha and cands.get("cpt_v3_soup_w4") == soup_sha:
                w = rep["winner"]
                wpath = Path(w["path"])
                if wpath.is_file():
                    state["cpt_selector"] = rep
                    msg = (
                        f"Cached CPT selector winner={{w['name']}} "
                        f"(HE={{w['humaneval_pass1']*100:.2f}}%, MBPP={{w['mbpp_base_pass1']*100:.2f}}%, "
                        f"Combined={{w['combined_pass1']*100:.2f}}%, sha256={{w['sha256'][:16]}}...)"
                    )
                    return True, msg, wpath, w["sha256"]
        except Exception:
            pass

    if not (SELECTOR_SCRIPT.is_file() and EVAL_HUMANEVAL.is_file() and EVAL_MBPP.is_file()):
        raise FileNotFoundError(
            f"Missing selector files: script={{SELECTOR_SCRIPT.is_file()}} "
            f"he={{EVAL_HUMANEVAL.is_file()}} mbpp={{EVAL_MBPP.is_file()}}"
        )

    log_msg(
        f"Running remote HumanEval(164)+MBPP(378) CPT selector: "
        f"cpt_v3_final ({{final_sha[:12]}}) vs cpt_v3_soup_w4 ({{soup_sha[:12]}})..."
    )
    state["phase"] = "SELECTING_CPT_INIT"
    save_state(state)

    env = dict(os.environ)
    if not env.get("CUDA_VISIBLE_DEVICES"):
        env.pop("CUDA_VISIBLE_DEVICES", None)
    cmd = [
        PYTHON, "-u", str(SELECTOR_SCRIPT),
        "--candidate", f"cpt_v3_final={{INIT_WEIGHTS}}",
        "--candidate", f"cpt_v3_soup_w4={{SOUP_WEIGHTS}}",
        "--tokenizer", str(REPO / "model_v3/tokenizer.json"),
        "--humaneval", str(EVAL_HUMANEVAL),
        "--mbpp", str(EVAL_MBPP),
        "--out-json", str(SELECTOR_REPORT),
        "--batch-size", "32",
        "--max-new-tokens", "384",
        "--workers", "16",
    ]
    with SELECTOR_LOG.open("a", encoding="utf-8") as lf:
        lf.write(f"\\n===== [CPT Selector] {{time.strftime('%Y-%m-%d %H:%M:%S')}} =====\\n")
        lf.flush()
        res = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, check=False)
    if res.returncode != 0 or not SELECTOR_REPORT.is_file():
        raise RuntimeError(f"CPT selector failed (rc={{res.returncode}}); see {{SELECTOR_LOG}}")

    rep = json.loads(SELECTOR_REPORT.read_text(encoding="utf-8"))
    state["cpt_selector"] = rep
    for c in rep.get("candidates") or []:
        log_msg(
            f"[CPT Selector] {{c['name']:15}} | "
            f"HumanEval={{c['humaneval_pass1']*100:.2f}}% ({{c.get('humaneval_passed')}}/{{c.get('humaneval_total')}}) | "
            f"MBPP={{c['mbpp_base_pass1']*100:.2f}}% ({{c.get('mbpp_base_passed')}}/{{c.get('mbpp_base_total')}}) | "
            f"Combined={{c['combined_pass1']*100:.2f}}%"
        )
    w = rep["winner"]
    wpath = Path(w["path"])
    msg = (
        f"CPT selector winner={{w['name']}} "
        f"(HE={{w['humaneval_pass1']*100:.2f}}%, MBPP={{w['mbpp_base_pass1']*100:.2f}}%, "
        f"Combined={{w['combined_pass1']*100:.2f}}%, sha256={{w['sha256'][:16]}}...)"
    )
    return True, msg, wpath, w["sha256"]


def check_disk_headroom(resuming: bool) -> tuple[bool, str]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SFT_MILESTONE_DIR.mkdir(parents=True, exist_ok=True)
    free_ckpt = shutil.disk_usage(CKPT_DIR).free
    free_ms = shutil.disk_usage(SFT_MILESTONE_DIR).free
    # On resume, SFT_RESUME already occupies ~8.0 GiB on CKPT_DIR fs, so atomic replacement needs >= 10 GiB free
    need_ckpt = (10 * 1024**3) if resuming else MIN_CKPT_FREE_BYTES
    if free_ckpt < need_ckpt:
        return False, (
            f"insufficient free space on {{CKPT_DIR}} ({{free_ckpt / 1024**3:.2f}} GiB < {{need_ckpt / 1024**3:.1f}} GiB)"
        )
    if not resuming and free_ms < MIN_MILESTONE_FREE_BYTES:
        return False, (
            f"insufficient free space on {{SFT_MILESTONE_DIR}} "
            f"({{free_ms / 1024**3:.2f}} GiB < {{MIN_MILESTONE_FREE_BYTES / 1024**3:.1f}} GiB)"
        )
    return True, f"disk ok (ckpt fs free={{free_ckpt / 1024**3:.2f}} GiB, milestone fs free={{free_ms / 1024**3:.2f}} GiB)"


def ensure_reporter() -> None:
    existing = find_procs(("v3_sft_s1_status_reporter.py",))
    if existing:
        return
    with open(os.devnull, "wb") as devnull:
        proc = subprocess.Popen(
            [PYTHON, str(SFT_REPORTER)],
            stdin=devnull,
            stdout=devnull,
            stderr=devnull,
            start_new_session=True,
            close_fds=True,
        )
    SFT_REPORTER_PID.write_text(f"{{proc.pid}}\\n", encoding="utf-8")
    log_msg(f"Started v3_sft_s1_status_reporter.py (pid={{proc.pid}})")


def sft_resume_info() -> tuple[bool, int, int, dict | None]:
    if not SFT_RESUME.is_file():
        return False, 0, 0, None
    meta, _ = read_npz_meta(SFT_RESUME)
    prog = meta.get("progress") or {{}}
    return True, int(prog.get("epoch", 0)), int(prog.get("steps", 0)), meta.get("config") or {{}}


def align_tier_to_existing(cfg: dict, current_idx: int) -> int:
    ckpt = cfg.get("use_grad_checkpoint")
    if ckpt == 5:
        return current_idx if (0 <= current_idx < len(LADDER) and LADDER[current_idx]["ckpt"] == 5) else 0
    if ckpt == 4:
        cache = cfg.get("selective_cache_mib")
        for i, entry in enumerate(LADDER):
            if entry["ckpt"] == 4 and entry["cache_mib"] == cache:
                return i
        return 3
    return current_idx


def tier_cli_args(tier: dict, release_override: int | None = None) -> list[str]:
    release = release_override if release_override is not None else tier["release_mib"]
    args = [
        "--use_grad_checkpoint", str(tier["ckpt"]),
        "--loss_chunk_size", str(tier["lc"]),
        "--allocator_release_mib", str(release),
    ]
    if tier["hybrid"] is not None:
        args += ["--ckpt5_hybrid_layers", str(tier["hybrid"])]
    if tier["cache_mib"] is not None:
        args += ["--selective_cache_mib", str(tier["cache_mib"])]
    return args


def finalize_sft_artifacts(state: dict) -> None:
    if not SFT_WEIGHTS.is_file():
        log_msg(f"Warning: SFT S1 final weights missing at {{SFT_WEIGHTS}}; skipping SHA256SUMS.")
        return
    digest = sha256_file(SFT_WEIGHTS)
    size = SFT_WEIGHTS.stat().st_size
    atomic_write_json(
        SFT_FINAL_SHA,
        {{"archived_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {{SFT_WEIGHTS.name: {{"bytes": size, "sha256": digest}}}}}},
    )
    state["sft_final_weights"] = str(SFT_WEIGHTS)
    state["sft_final_sha256"] = digest
    log_msg(f"Verified SFT S1 final weights in-place -> {{SFT_WEIGHTS}} ({{size:,}} B, sha256={{digest[:16]}}...)")


def wait_for_existing_sft() -> bool:
    live = find_procs(("trainer/train_cublas.py", SFT_TAG))
    if not live:
        return False
    log_msg(f"Detected already-running SFT S1 trainer pids={{live}}; monitoring until exit...")
    while not STOP_WATCHER:
        if not find_procs(("trainer/train_cublas.py", SFT_TAG)):
            return True
        time.sleep(10)
    return True


def run_sft_loop(state: dict) -> int:
    ensure_reporter()
    if wait_for_existing_sft() and STOP_WATCHER:
        return 0

    tier_idx = int(state.get("tier_idx", 0))
    release_override = state.get("release_override")
    frag_retry_step = state.get("frag_retry_step")
    last_wait_msg = None

    while not STOP_WATCHER:
        if DISABLE_FLAG.exists():
            log_msg(f"Stop flag {{DISABLE_FLAG}} present before SFT S1 launch; stopping watcher.")
            state["phase"] = "DISABLED"
            save_state(state)
            return 0
        if PAUSE_REQUEST.exists() or LEGACY_PAUSE_REQUEST.exists():
            log_msg("Pause request present before SFT S1 launch; stopping watcher.")
            state["phase"] = "PAUSED"
            save_state(state)
            return 0

        blockers = find_blocking_procs()
        if blockers:
            msg = f"Waiting for upstream process(es) to finish: {{blockers}}"
            if msg != last_wait_msg:
                log_msg(msg)
                state["last_check"] = {{"code": "WAITING_UPSTREAM_PROC", "detail": msg}}
                save_state(state)
                last_wait_msg = msg
            time.sleep(POLL_SECONDS)
            continue

        exists, epoch, steps, existing_cfg = sft_resume_info()
        if exists and epoch >= TARGET_EPOCHS and steps > 0:
            log_msg(f"SFT S1 already completed (epoch={{epoch}}/{{TARGET_EPOCHS}}, steps={{steps}}); finalizing & staying powered on.")
            finalize_sft_artifacts(state)
            state["phase"] = "COMPLETED"
            state["completed_steps"] = steps
            save_state(state)
            return 0

        resuming = bool(exists and steps > 0 and existing_cfg is not None)
        disk_ok, disk_msg = check_disk_headroom(resuming=resuming)
        if not disk_ok:
            if disk_msg != last_wait_msg:
                log_msg(f"[HANDOFF WAIT] {{disk_msg}}")
                state["last_check"] = {{"code": "WAITING_DISK_SPACE", "detail": disk_msg}}
                save_state(state)
                last_wait_msg = disk_msg
            time.sleep(POLL_SECONDS)
            continue

        if resuming:
            tier_idx = align_tier_to_existing(existing_cfg, tier_idx)
            tier = LADDER[tier_idx]
            mode_args = ["--from_weight", "none", "--from_resume", "1"]
            log_msg(f"Resuming persisted SFT S1 checkpoint at epoch={{epoch}} steps={{steps}} with tier {{tier_idx}} ({{disk_msg}}).")
        else:
            if tier_idx >= len(LADDER):
                log_msg("All 7 SFT S1 fallback tiers exhausted; stopping watcher.")
                state["phase"] = "FAILED"
                state["error"] = "all 7 fallback tiers exhausted"
                save_state(state)
                return 1
            init_ok, init_msg, selected_weights, got_sha = check_init_ready(state)
            if not init_ok or selected_weights is None:
                if init_msg != last_wait_msg:
                    log_msg(f"[HANDOFF WAIT] {{init_msg}}")
                    state["last_check"] = {{"code": "WAITING_INIT_WEIGHTS", "detail": init_msg}}
                    save_state(state)
                    last_wait_msg = init_msg
                time.sleep(POLL_SECONDS)
                continue
            state["init_weights"] = str(selected_weights)
            state["init_weights_sha256"] = got_sha
            tier = LADDER[tier_idx]
            mode_args = ["--from_weight", str(selected_weights), "--from_resume", "0"]
            log_msg(f"Starting fresh SFT S1 from {{init_msg}} with tier {{tier_idx}} ({{disk_msg}}).")

        last_wait_msg = None
        extra = [*mode_args, *tier_cli_args(tier, release_override)]
        LOGS.mkdir(parents=True, exist_ok=True)
        log_offset = SFT_LOG.stat().st_size if SFT_LOG.is_file() else 0
        banner = (
            f"\\n===== [SFT S1 Watcher] {{time.strftime('%Y-%m-%d %H:%M:%S')}} | "
            f"tier={{tier['tier']}} ckpt={{tier['ckpt']}} hybrid={{tier['hybrid']}} "
            f"cache_mib={{tier['cache_mib']}} lc={{tier['lc']}} "
            f"release_mib={{release_override or tier['release_mib']}} resume_steps={{steps}} =====\\n"
        )
        with SFT_LOG.open("a", encoding="utf-8") as lf:
            lf.write(banner)
            lf.flush()
            with open(os.devnull, "rb") as devnull:
                proc = subprocess.Popen(
                    ["bash", str(SFT_RUNNER), *extra],
                    stdin=devnull,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )

        SFT_PID_PATH.write_text(f"{{proc.pid}}\\n", encoding="utf-8")
        state.update(
            phase="RUNNING_SFT_S1",
            tier_idx=tier_idx,
            tier=tier,
            release_override=release_override,
            frag_retry_step=frag_retry_step,
            sft_pid=proc.pid,
            launch_steps=steps,
        )
        save_state(state)
        log_msg(f"Launched SFT S1 pid={{proc.pid}} tier={{tier['tier']}} args={{' '.join(extra)}}")

        rc = None
        while not STOP_WATCHER:
            rc = proc.poll()
            if rc is not None:
                break
            time.sleep(5)

        if STOP_WATCHER and rc is None:
            log_msg(f"Watcher exiting on signal while SFT S1 pid={{proc.pid}} remains running safely.")
            return 0

        attempt_text = ""
        if SFT_LOG.is_file():
            with SFT_LOG.open("rb") as lf:
                lf.seek(min(log_offset, SFT_LOG.stat().st_size))
                data = lf.read()
                if len(data) > 524288:
                    data = data[-524288:]
                attempt_text = data.decode("utf-8", errors="replace")

        _, last_paused, last_completed = parse_log_markers(attempt_text)
        _, post_epoch, post_steps, _ = sft_resume_info()
        log_msg(
            f"SFT S1 pid={{proc.pid}} exited rc={{rc}} "
            f"(post_epoch={{post_epoch}}/{{TARGET_EPOCHS}}, post_steps={{post_steps}}, paused={{last_paused}}, completed={{last_completed}})"
        )

        if rc == 0 and last_completed is not None and post_epoch >= TARGET_EPOCHS:
            log_msg(f"SFT S1 COMPLETED cleanly at step={{post_steps}}! Archiving final weights & staying powered on.")
            finalize_sft_artifacts(state)
            state.update(phase="COMPLETED", completed_steps=post_steps, last_rc=rc)
            save_state(state)
            return 0

        if rc == 42 or last_paused is not None:
            log_msg(f"SFT S1 PAUSED cleanly at step={{last_paused or post_steps}}; stopping watcher.")
            state.update(phase="PAUSED", paused_steps=last_paused or post_steps, last_rc=rc)
            save_state(state)
            return 0

        is_oom = bool(OOM_RE.search(attempt_text))
        if not is_oom:
            tail_lines = "\\n".join(attempt_text.splitlines()[-30:])
            log_msg(f"SFT S1 exited with non-OOM failure (rc={{rc}}); stopping watcher.\\n--- TAIL ---\\n{{tail_lines}}\\n--- END ---")
            state.update(phase="FAILED", last_rc=rc, error=f"non-OOM exit rc={{rc}}")
            save_state(state)
            return 1

        if post_steps == 0:
            tier_idx += 1
            release_override = None
            state.update(tier_idx=tier_idx, release_override=None, last_oom_tier=tier["tier"], last_rc=rc)
            save_state(state)
            if tier_idx >= len(LADDER):
                log_msg("CUDA OOM on final tier 6; stopping watcher.")
                state.update(phase="FAILED", error="CUDA OOM on all 7 tiers")
                save_state(state)
                return 1
            log_msg(f"CUDA OOM before first checkpoint on tier {{tier['tier']}}; advancing to tier {{tier_idx}} after 10s...")
            time.sleep(10)
            continue

        if tier["ckpt"] == 5 and tier_idx < 2:
            tier_idx += 1
            release_override = None
            state.update(tier_idx=tier_idx, release_override=None, last_oom_step=post_steps, last_rc=rc)
            save_state(state)
            log_msg(f"Mid-run CUDA OOM at steps={{post_steps}}; resuming with ckpt5 tier {{tier_idx}} after 10s...")
            time.sleep(10)
            continue

        if frag_retry_step != post_steps:
            base_rel = release_override if release_override is not None else tier["release_mib"]
            release_override = max(14336, base_rel - 1024)
            frag_retry_step = post_steps
            state.update(release_override=release_override, frag_retry_step=frag_retry_step, last_oom_step=post_steps, last_rc=rc)
            save_state(state)
            log_msg(f"Mid-run CUDA OOM at steps={{post_steps}}; fragmentation retry with release_mib={{release_override}} after 15s...")
            time.sleep(15)
            continue

        log_msg(f"Repeated mid-run CUDA OOM at steps={{post_steps}}; preserving SFT S1 checkpoint and stopping watcher.")
        state.update(phase="FAILED", last_rc=rc, error=f"repeated mid-run OOM at step {{post_steps}}")
        save_state(state)
        return 1

    return 0


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        existing = PID_PATH.read_text(encoding="utf-8").strip() if PID_PATH.is_file() else "unknown"
        print(f"SFT S1 watcher already running (pid={{existing}}).")
        os.close(lock_fd)
        return 0

    PID_PATH.write_text(f"{{os.getpid()}}\\n", encoding="utf-8")
    state = load_state()
    if state.get("phase") == "COMPLETED":
        log_msg("SFT S1 watcher started but state is already COMPLETED; exiting.")
        return 0
    if state.get("phase") in ("FAILED", "PAUSED", "DISABLED"):
        state["phase"] = "PREFLIGHT"
    save_state(state)
    log_msg(f"SFT S1 watcher started (pid={{os.getpid()}}, phase={{state['phase']}}, init={{INIT_LABEL}}, epochs={{TARGET_EPOCHS}}).")

    try:
        if state["phase"] == "PREFLIGHT":
            last_msg = None
            while not STOP_WATCHER:
                if DISABLE_FLAG.exists():
                    state["phase"] = "DISABLED"
                    save_state(state)
                    return 0
                ok, msg = check_dataset_ready()
                if ok:
                    log_msg(f"SFT S1 dataset verified: {{msg}}")
                    state["dataset_verified"] = msg
                    state["phase"] = "WAITING_HANDOFF"
                    save_state(state)
                    break
                if msg != last_msg:
                    log_msg(f"[PREFLIGHT] {{msg}}")
                    state["last_check"] = {{"code": "WAITING_DATASET", "detail": msg}}
                    save_state(state)
                    last_msg = msg
                time.sleep(POLL_SECONDS)

        if STOP_WATCHER:
            return 0

        if state["phase"] in ("WAITING_HANDOFF", "SELECTING_CPT_INIT", "RUNNING_SFT_S1"):
            return run_sft_loop(state)
        return 0
    except Exception as exc:
        log_msg(f"FATAL SFT S1 watcher error in phase={{state.get('phase')}}: {{exc}}")
        state["phase"] = "FAILED"
        state["error"] = str(exc)
        save_state(state)
        return 1
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_start_sft_s1_watcher_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
RUNTIME=/root/instinct-runtime
PYTHON="$RUNTIME/venv/bin/python"
WATCHER="$RUNTIME/v3_sft_s1_watcher.py"
LOCK="$RUNTIME/v3_sft_s1_watcher.lock"
PIDFILE="$RUNTIME/v3_sft_s1_watcher.pid"
LOG="$RUNTIME/logs/v3_sft_s1_watcher.log"

mkdir -p "$RUNTIME/logs"

if [ "${1:-}" = "--status" ]; then
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    echo "pidfile: $pid"
    ps -fp "$pid" || echo "(not running)"
  else
    echo "pidfile: (none)"
  fi
  if [ -f "$RUNTIME/v3_sft_s1_watcher_state.json" ]; then
    cat "$RUNTIME/v3_sft_s1_watcher_state.json"
  fi
  exit 0
fi

if "$PYTHON" -c "
import fcntl, os, sys
fd = os.open('$LOCK', os.O_CREAT | os.O_RDWR, 0o600)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(fd, fcntl.LOCK_UN)
    sys.exit(0)
except BlockingIOError:
    sys.exit(1)
finally:
    os.close(fd)
"; then
  nohup setsid "$PYTHON" -u "$WATCHER" >> "$LOG" 2>&1 < /dev/null &
  sleep 1
  echo "Started SFT S1 watcher (pid=$(cat "$PIDFILE" 2>/dev/null || echo $!))"
else
  echo "SFT S1 watcher already running (pid=$(cat "$PIDFILE" 2>/dev/null || echo unknown))"
fi
'''


def validate_sft_profile_args(cfg: dict, python_exe: str, repo_root: str, config_path: str) -> str:
    """CPU-only validation that all 7 ladder tiers pass `v3_mxfp8_sft_16k` validation."""
    code = f"""
import sys
sys.path.insert(0, {repo_root!r})
from trainer.train_cublas import parser, read_config
from model.dense_cublas.optim import scheduled_lr

ladder = [
    (5, 24, None, 2048),
    (5, 28, None, 2048),
    (5, 32, None, 1024),
    (4, None, 8192, 1024),
    (4, None, 6144, 1024),
    (4, None, 4096, 1024),
    (4, None, 1792, 1024),
]
for ckpt, h, cache, lc in ladder:
    argv = [
        "--config_path", {config_path!r},
        "--tokenizer_path", "./model_v3",
        "--train_type", "full_sft",
        "--data_path", {cfg['dataset_dir'] + '/manifest.json'!r},
        "--dtype", "bfloat16", "--param_dtype", "bf16",
        "--fp8", "1", "--fp8_filter", "auto",
        "--compute_profile", "v3_mxfp8_sft_16k",
        "--fused_ops", "--loss_chunk_size", str(lc),
        "--attention_backend", "cudnn", "--attention_cudnn_min_seq", "4096",
        "--optimizer", "muon", "--muon_mantissa", "1",
        "--muon_momentum_dtype", "fp32", "--muon_batch_size", "16",
        "--muon_workspace_mb", "512", "--muon_gemm_backend", "cublas",
        "--allocator_backend", "async", "--allocator_cache_mib", "128",
        "--batch_size", "1", "--max_seq_len", "16384", "--sequence_buckets", "16384",
        "--accumulation_steps", {str(cfg['accumulation_steps'])!r}, "--epochs", {str(cfg['epochs'])!r},
        "--seed", {str(cfg['seed'])!r},
        "--learning_rate", {str(cfg['learning_rate'])!r}, "--lr_schedule", {cfg['lr_schedule']!r},
        "--lr_warmup_ratio", {str(cfg['lr_warmup_ratio'])!r}, "--lr_init_ratio", {str(cfg['lr_init_ratio'])!r},
        "--lr_min_ratio", {str(cfg['lr_min_ratio'])!r},
        "--weight_decay", {str(cfg['weight_decay'])!r}, "--adam_beta1", {str(cfg['adam_beta1'])!r},
        "--adam_beta2", {str(cfg['adam_beta2'])!r}, "--z_loss_coef", {str(cfg['z_loss_coef'])!r},
        "--grad_clip", {str(cfg['grad_clip'])!r},
        "--packing", "--packed_attention", "--copy_prefetch", "--async_checkpoint", "--tune",
        "--num_workers", "4",
        "--save_dir", {cfg['save_dir']!r}, "--checkpoint_dir", {cfg['checkpoint_dir']!r},
        "--save_weight", {cfg['weight_tag']!r},
        "--log_interval", {str(cfg['log_interval'])!r}, "--save_interval", {str(cfg['save_interval'])!r},
        "--use_grad_checkpoint", str(ckpt),
    ]
    if {cfg['milestone_fracs']!r}:
        argv += ["--milestone_dir", {cfg['milestone_dir']!r}, "--milestone_fracs", {cfg['milestone_fracs']!r}]
    if h is not None:
        argv += ["--ckpt5_hybrid_layers", str(h)]
    if cache is not None:
        argv += ["--selective_cache_mib", str(cache)]
    args = parser().parse_args(argv)
    read_config(args)

lr0 = scheduled_lr(0, 52420 * {cfg['epochs']}, {cfg['learning_rate']}, {cfg['lr_schedule']!r}, {cfg['lr_min_ratio']}, warmup_ratio={cfg['lr_warmup_ratio']}, init_ratio={cfg['lr_init_ratio']})
lr_peak = scheduled_lr(int(52420 * {cfg['epochs']} * {cfg['lr_warmup_ratio']}), 52420 * {cfg['epochs']}, {cfg['learning_rate']}, {cfg['lr_schedule']!r}, {cfg['lr_min_ratio']}, warmup_ratio={cfg['lr_warmup_ratio']}, init_ratio={cfg['lr_init_ratio']})
lr_end = scheduled_lr(52420 * {cfg['epochs']}, 52420 * {cfg['epochs']}, {cfg['learning_rate']}, {cfg['lr_schedule']!r}, {cfg['lr_min_ratio']}, warmup_ratio={cfg['lr_warmup_ratio']}, init_ratio={cfg['lr_init_ratio']})
assert "torch" not in sys.modules
print(f"SFT_S1_PROFILE_VALIDATION_OK: 7/7 tiers passed v3_mxfp8_sft_16k | lr init={{lr0:.2e}} peak={{lr_peak:.2e}} end={{lr_end:.2e}}")
"""
    return code


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--init-source", choices=sorted(INIT_PRESETS), default="auto_cpt_v3")
    p.add_argument("--init-weights", default=None, help="Override remote init weights .npz path")
    p.add_argument("--dataset-dir", default="/root/autodl-tmp/dataset/instinctv3_sft_s1_packed_16k")
    p.add_argument("--weight-tag", default="instinctv3_sft_s1")
    p.add_argument("--checkpoint-dir", default="/root/autodl-tmp/sft_s1_checkpoints")
    p.add_argument("--save-dir", default="/root/autodl-tmp/sft_s1_out")
    p.add_argument("--milestone-dir", default="/root/instinct-runtime/sft_s1_milestones")
    p.add_argument("--milestone-fracs", default="0.10,0.25,0.50,0.75,0.90")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3.5e-5)
    p.add_argument("--lr-schedule", default="cosine", choices=["cosine", "linear", "sqrt", "constant"])
    p.add_argument("--lr-warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-init-ratio", type=float, default=0.10)
    p.add_argument("--lr-min-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.95)
    p.add_argument("--z-loss-coef", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=16)
    p.add_argument("--save-interval", type=int, default=2400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-ckpt-free-gib", type=float, default=18.0)
    p.add_argument("--min-milestone-free-gib", type=float, default=12.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stage-only", action="store_true")
    p.add_argument("--arm", action="store_true")
    args = p.parse_args()

    if not (args.dry_run or args.stage_only or args.arm):
        args.dry_run = True

    preset = INIT_PRESETS[args.init_source]
    cfg = {
        "init_label": preset["label"] if not args.init_weights else f"custom:{Path(args.init_weights).name}",
        "init_weights": args.init_weights or preset["weights_path"],
        "soup_weights": "" if args.init_weights else preset["soup_weights_path"],
        "auto_select": False if args.init_weights else bool(preset["auto_select"]),
        "init_expected_sha256": "" if args.init_weights else preset["expected_sha256"],
        "wait_watcher_state": "" if args.init_weights else preset["wait_watcher_state"],
        "wait_watcher_proc": "" if args.init_weights else preset["wait_watcher_proc"],
        "state_sha_key": "" if args.init_weights else preset["state_sha_key"],
        "dataset_dir": args.dataset_dir,
        "weight_tag": args.weight_tag,
        "checkpoint_dir": args.checkpoint_dir,
        "save_dir": args.save_dir,
        "milestone_dir": args.milestone_dir,
        "milestone_fracs": args.milestone_fracs.strip(),
        "epochs": args.epochs,
        "accumulation_steps": args.accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_schedule": args.lr_schedule,
        "lr_warmup_ratio": args.lr_warmup_ratio,
        "lr_init_ratio": args.lr_init_ratio,
        "lr_min_ratio": args.lr_min_ratio,
        "weight_decay": args.weight_decay,
        "adam_beta1": args.adam_beta1,
        "adam_beta2": args.adam_beta2,
        "z_loss_coef": args.z_loss_coef,
        "grad_clip": args.grad_clip,
        "log_interval": args.log_interval,
        "save_interval": args.save_interval,
        "seed": args.seed,
        "min_ckpt_free_gib": args.min_ckpt_free_gib,
        "min_milestone_free_gib": args.min_milestone_free_gib if args.milestone_fracs.strip() else 1.0,
    }

    selector_src = ROOT / "scripts/eval_cpt_selector_remote.py"
    he_src = ROOT / "dataset/humaneval/HumanEval.jsonl.gz"
    mbpp_src = ROOT / "dataset/mbpp/MbppPlus-v0.2.0.parquet"
    for req in (selector_src, he_src, mbpp_src):
        if not req.is_file():
            raise FileNotFoundError(f"missing required selector asset: {req}")

    scripts_map = {
        "run_v3_sft_s1.sh": (render_run_sft_s1_sh(cfg).encode("utf-8"), "0755"),
        "v3_sft_s1_status_reporter.py": (render_sft_s1_status_reporter_py(cfg).encode("utf-8"), "0755"),
        "v3_sft_s1_watcher.py": (render_sft_s1_watcher_py(cfg).encode("utf-8"), "0755"),
        "start_v3_sft_s1_watcher.sh": (render_start_sft_s1_watcher_sh().encode("utf-8"), "0755"),
        "eval_cpt_selector.py": (selector_src.read_bytes(), "0755"),
    }

    preview_dir = ROOT / "tmp/sft_s1_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, (payload, _) in scripts_map.items():
        fp = preview_dir / name
        fp.write_bytes(payload)
        if name.endswith(".py"):
            py_compile.compile(str(fp), doraise=True)

    # Local CPU-only validation of all 7 ladder tiers against v3_mxfp8_sft_16k
    local_root_accessible = True
    try:
        list(ROOT.iterdir())
    except PermissionError as exc:
        local_root_accessible = False
        print(f"[sft-s1] note: skipping local import check due to Windows root handle lock ({exc}); remote preflight will still validate all 7 tiers.", flush=True)
    if local_root_accessible:
        local_val = subprocess.run(
            [sys.executable, "-c", validate_sft_profile_args(cfg, sys.executable, str(ROOT), str(ROOT / "trainer/config_instinct_v3_16k.json"))],
            capture_output=True,
            text=True,
        )
        if local_val.returncode != 0:
            raise RuntimeError(f"Local profile validation failed:\n{local_val.stdout}\n{local_val.stderr}")
        print(f"[sft-s1] {local_val.stdout.strip()}", flush=True)
    print(f"[sft-s1] locally compiled & verified {len(scripts_map)} scripts under {preview_dir}", flush=True)

    if args.dry_run:
        return 0

    for name, (payload, mode) in scripts_map.items():
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", payload, mode=mode)
    ssh_write_file(args.host, args.port, "/root/instinct-runtime/eval_data/HumanEval.jsonl.gz", he_src.read_bytes(), mode="0644")
    ssh_write_file(args.host, args.port, "/root/instinct-runtime/eval_data/MbppPlus-v0.2.0.parquet", mbpp_src.read_bytes(), mode="0644")
    print("[sft-s1] all runtime scripts + HumanEval/MBPP eval data uploaded & SHA-256 verified.", flush=True)

    remote_val_code = validate_sft_profile_args(
        cfg,
        "/root/instinct-runtime/venv/bin/python",
        "/root/autodl-tmp",
        "/root/instinct-runtime/config_instinct_v3_16k.json",
    )
    preflight = (
        "set -euo pipefail\n"
        "PY=/root/instinct-runtime/venv/bin/python\n"
        "$PY -m py_compile /root/instinct-runtime/v3_sft_s1_watcher.py "
        "/root/instinct-runtime/v3_sft_s1_status_reporter.py "
        "/root/instinct-runtime/eval_cpt_selector.py\n"
        "bash -n /root/instinct-runtime/run_v3_sft_s1.sh\n"
        "bash -n /root/instinct-runtime/start_v3_sft_s1_watcher.sh\n"
        "CUDA_VISIBLE_DEVICES='' $PY - <<'PY'\n"
        f"{remote_val_code}\n"
        "import importlib.util\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('eval_cpt_selector', '/root/instinct-runtime/eval_cpt_selector.py')\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "he = mod.load_humaneval(Path('/root/instinct-runtime/eval_data/HumanEval.jsonl.gz'))\n"
        "mb = mod.load_mbpp_base(Path('/root/instinct-runtime/eval_data/MbppPlus-v0.2.0.parquet'))\n"
        "tok = mod.Tokenizer.from_file('/root/autodl-tmp/model_v3/tokenizer.json')\n"
        "assert len(he) == 164 and len(mb) == 378 and tok.get_vocab_size() == 24576\n"
        "print(f'CPT_SELECTOR_PREFLIGHT_OK: HumanEval={len(he)} MBPP={len(mb)} vocab={tok.get_vocab_size()}')\n"
        "PY\n"
        "echo PREFLIGHT_SFT_S1_OK\n"
    )
    print(ssh_exec_bash_b64(args.host, args.port, preflight).strip(), flush=True)

    if args.arm:
        arm_out = ssh_exec(args.host, args.port, "/root/instinct-runtime/start_v3_sft_s1_watcher.sh")
        print(f"[sft-s1] {arm_out.strip()}", flush=True)
        check_script = (
            "set -euo pipefail\n"
            "sleep 3\n"
            "/root/instinct-runtime/start_v3_sft_s1_watcher.sh --status\n"
            "echo '--- WATCHER LOG ---'\n"
            "tail -n 15 /root/instinct-runtime/logs/v3_sft_s1_watcher.log || true\n"
        )
        print(ssh_exec_bash_b64(args.host, args.port, check_script).strip(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

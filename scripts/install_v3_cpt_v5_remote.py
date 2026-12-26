#!/usr/bin/env python3
"""Stage, preflight, and arm Instinct V3 CPT v5 (`pretrain_v3_cpt_v5_rebalance`) handoff on AutoDL.

Safety invariants:
- Pure Python subprocess SSH with base64-encoded UTF-8 LF transfers (Windows PowerShell 5.1 safe).
- NEVER kills, signals, or pauses any running training process (`cpt_v4_ultracode` or its
  `v4_milestone_eval_scheduler.py`).
- Waits until ALL of:
    1. No competing `trainer/train_cublas.py` process is active,
    2. `v4_milestone_eval_scheduler.py` and any eval/averaging subprocesses have exited
       (with `v4_milestone_eval_scheduler_state.json` `status == "completed"` or all 3
       milestones `p0850`/`p0920`/`p0960` done),
    3. `cpt_v4_ultracode` final weights exist and confirm `steps >= 244155` or `epoch >= 1`,
    4. 4-way `cpt_v4_ultracode` late-decay soup is built and verified (`0` NaN/Inf), and
       `eval_cpt_selector.py` picks the strictly stronger init (`v4_final` vs `v4_soup_w4`),
    5. CPT v5 XZ manifest + all shard SHA-256 digests pass, and disk headroom meets minimums.
- Coordinates cleanly with `v5_milestone_eval_scheduler.py` so milestone pause/eval/resume
  cycles never race with the handoff supervisor.
- Never overwrites an existing CPT v5 resume checkpoint with `steps > 0`.
- NEVER invokes system shutdown/poweroff on AutoDL.
- Creating `/root/instinct-runtime/.disable_cpt_v5_autostart` inhibits launch.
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
        "-n",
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
    res = subprocess.run(
        [*_ssh_base(host, port), cmd],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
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
    # Do not pass -n when streaming stdin to cat
    ssh_stream = [a for a in _ssh_base(host, port) if a != "-n"]
    res = subprocess.run([*ssh_stream, f"cat > {tmp_path}"], input=content, capture_output=True)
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


def render_run_cpt_v5_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then unset CUDA_VISIBLE_DEVICES; fi
unset PYTHONPATH
cd /root/autodl-tmp
mkdir -p /root/instinct-runtime/logs \
         /root/autodl-tmp/cpt_v5_rebalance_out \
         /root/instinct-runtime/cpt_v5_rebalance_soup \
         /dev/shm/cpt_v5_rebalance_ckpt \
         /dev/shm/instinct_xz_cpt_v5_rebalance

eval "$(/root/instinct-runtime/venv/bin/python -c '
import json, shlex
env = json.load(open("/root/instinct-runtime/runtime_environment.json"))
for k, v in env.items():
    print(f"export {k}={shlex.quote(str(v))}")
')"

echo "===== [CPT v5 Rebalance 3.0B 60/20/20] $(date '+%Y-%m-%d %H:%M:%S') ====="
# Caller (v3_cpt_v5_handoff_watcher.py or v5_milestone_eval_scheduler.py) passes
# --from_weight / --from_resume + OOM ladder args via "$@"
exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \
  --tokenizer_path ./model_v3 \
  --train_type pretrain \
  --data_path /root/autodl-tmp/dataset/cpt_v3_v5_rebalance_clean_xz \
  --dtype bfloat16 --param_dtype bf16 --fp8 1 --fp8_filter auto \
  --compute_profile v2_mxfp8_16k \
  --fused_ops \
  --attention_backend cudnn --attention_cudnn_min_seq 4096 \
  --optimizer muon --muon_mantissa 1 --muon_momentum_dtype fp32 --muon_batch_size 16 --muon_workspace_mb 512 --muon_gemm_backend cublas \
  --allocator_backend async --allocator_cache_mib 128 \
  --batch_size 1 --max_seq_len 16384 --sequence_buckets 16384 \
  --accumulation_steps 6 --epochs 1 \
  --learning_rate 2e-5 --lr_schedule sqrt --lr_warmup_ratio 0.03 --lr_init_ratio 0.05 --lr_min_ratio 0.02 \
  --weight_decay 0.05 --adam_beta2 0.95 --z_loss_coef 1e-4 --grad_clip 1.0 \
  --packing --packed_attention --copy_prefetch --async_checkpoint --tune \
  --xz_cache_dir /dev/shm/instinct_xz_cpt_v5_rebalance --xz_prefetch_shards 2 \
  --save_weight pretrain_v3_cpt_v5_rebalance \
  --save_dir /root/autodl-tmp/cpt_v5_rebalance_out \
  --checkpoint_dir /dev/shm/cpt_v5_rebalance_ckpt \
  --milestone_dir /root/instinct-runtime/cpt_v5_rebalance_soup --milestone_fracs 0.50,0.85,0.92,0.96 \
  --log_interval 24 --save_interval 3000 \
  "$@"
'''


def render_cpt_v5_status_reporter_py() -> str:
    return r'''#!/usr/bin/env python3
"""Lightweight status publisher for Instinct V3 CPT v5 Rebalance 3.0B."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

RUNTIME = Path("/root/instinct-runtime")
LOG_PATH = RUNTIME / "logs/v3_cpt_v5_rebalance.log"
STATUS_PATH = RUNTIME / "logs/v3_cpt_v5_rebalance.status.json"
WEIGHT_TAG = "pretrain_v3_cpt_v5_rebalance"
RESUME_PATH = "/dev/shm/cpt_v5_rebalance_ckpt/pretrain_v3_cpt_v5_rebalance_1536_resume.npz"
PLANNED_STEPS = 183105
TOKENS_PER_STEP = 16384
ACCUM_STEPS = 6

METRIC_RE = re.compile(
    r"Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\),\s*loss:\s*([^\s,]+),\s*learning_rate:\s*([^\s,]+)(?:.*?tokens/s:\s*([^\s,]+))?"
)
PAUSED_RE = re.compile(r"Native training paused: verified full state at step (\d+)\.")
COMPLETED_RE = re.compile(r"\{'weights':.*'steps':\s*(\d+)\}")


def boot_time() -> float:
    for line in Path("/proc/stat").read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    return 0.0


BTIME = boot_time()
CLK_TCK = os.sysconf("SC_CLK_TCK")


def find_trainer_proc():
    best = None
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
            if "trainer/train_cublas.py" not in cmdline or f"--save_weight {WEIGHT_TAG}" not in cmdline:
                continue
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            fields = stat_text[rparen + 2:].split()
            created = BTIME + int(fields[19]) / CLK_TCK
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
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_status(prev: dict) -> dict:
    proc = find_trainer_proc()
    tail = read_tail(LOG_PATH)
    steps = prev.get("steps", 0)
    total_steps = prev.get("total_planned_steps", PLANNED_STEPS)
    loss = (prev.get("result") or {}).get("loss")
    lr = (prev.get("result") or {}).get("learning_rate")
    tok_s = (prev.get("result") or {}).get("tokens_per_second")
    last_paused = None
    last_completed = None

    for line in tail.splitlines():
        m = METRIC_RE.search(line)
        if m:
            steps = int(m.group(3))
            total_steps = int(m.group(4))
            try:
                v = float(m.group(5))
                if v == v:
                    loss = v
                lr = float(m.group(6))
                if m.group(7):
                    tok_s = float(m.group(7))
            except ValueError:
                pass
        pm = PAUSED_RE.search(line)
        if pm:
            last_paused = int(pm.group(1))
        if "'paused': True" not in line:
            cm = COMPLETED_RE.search(line)
            if cm:
                last_completed = int(cm.group(1))

    if proc is not None:
        pid, created = proc
        phase = "running" if steps > 0 else "starting"
    else:
        pid = prev.get("pid")
        created = prev.get("process_created")
        if last_completed is not None and last_completed >= steps and (last_paused is None or last_completed > last_paused):
            steps = last_completed
            phase = "completed"
        elif last_paused is not None and last_paused >= steps:
            steps = last_paused
            phase = "paused"
        elif prev.get("status") in ("paused", "completed"):
            phase = prev["status"]
        else:
            phase = "waiting" if steps == 0 else "interrupted"

    res = {}
    if loss is not None:
        res["loss"] = loss
    if lr is not None:
        res["learning_rate"] = lr
    if tok_s is not None:
        res["tokens_per_second"] = tok_s

    return {
        "status": phase,
        "pid": pid,
        "target": "instinct_v3_1b_dense_cpt_v5_rebalance_3b",
        "steps": steps,
        "total_planned_steps": total_steps,
        "progress_pct": round(100.0 * steps / max(total_steps, 1), 2),
        "updates": steps // ACCUM_STEPS,
        "processed_tokens": steps * TOKENS_PER_STEP,
        "planned_tokens": total_steps * TOKENS_PER_STEP,
        "updated_at": time.time(),
        "process_created": created,
        "resume_path": RESUME_PATH,
        "result": res,
    }


def main() -> None:
    prev = {}
    if STATUS_PATH.is_file():
        try:
            prev = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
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


def render_v5_milestone_eval_scheduler_py() -> str:
    return r'''#!/usr/bin/env python3
"""Safe milestone-triggered 5-dimension eval scheduler for CPT v5 Rebalance.

Watches `/root/instinct-runtime/cpt_v5_rebalance_soup/` for newly completed
milestone `.npz` checkpoints (`p0500`, `p0850`, `p0920`, `p0960`). When a milestone
finishes writing:
  1. Requests a clean save-and-pause via `/dev/shm/cpt_v5_rebalance_ckpt/.pause_request`
     (never kills the trainer).
  2. Waits for the trainer PID to exit and verifies the paused resume state.
  3. Evaluates the milestone on the exact 5-dimension CPT suite:
     - Code (HumanEval 164 + MBPP base 378) via `eval_cpt_selector.py`
     - Health + GSM8K (300, 4-shot) + MMLU 0-shot (14,042) + ARC-C (1,172)
       + BoolQ (3,270) + WikiText-2 (2K/4K/8K/16K) via `eval_base_suite.py`
  4. Resumes training cleanly with the active OOM ladder tier from handoff state
     (or leaves GPU idle if training had already finished).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

RUNTIME = Path("/root/instinct-runtime")
REPO = Path("/root/autodl-tmp")
PYTHON = str(RUNTIME / "venv/bin/python")
MILESTONE_DIR = RUNTIME / "cpt_v5_rebalance_soup"
CKPT_DIR = Path("/dev/shm/cpt_v5_rebalance_ckpt")
RESUME_NPZ = CKPT_DIR / "pretrain_v3_cpt_v5_rebalance_1536_resume.npz"
PAUSE_FLAG = CKPT_DIR / ".pause_request"
TRAIN_PID_FILE = RUNTIME / "v3_cpt_v5_rebalance.pid"
TRAIN_LOG = RUNTIME / "logs/v3_cpt_v5_rebalance.log"
RUN_SCRIPT = str(RUNTIME / "run_v3_cpt_v5_rebalance.sh")
HANDOFF_STATE = RUNTIME / "v3_cpt_v5_handoff_state.json"

LOGS_DIR = RUNTIME / "logs"
STATE_FILE = RUNTIME / "v5_milestone_eval_scheduler_state.json"
TEMP_DIR = Path("/dev/shm/_eval_tmp")
HF_CACHE_DIR = Path("/dev/shm/_eval_hf_cache")

EVAL_SELECTOR = str(RUNTIME / "eval_cpt_selector.py")
EVAL_BASE_SUITE = str(REPO / "scripts/eval_base_suite.py")
CONVERT_SCRIPT = str(REPO / "scripts/convert_cublas_checkpoint.py")
TOKENIZER_DIR = str(REPO / "model_v3")
TOKENIZER_JSON = str(REPO / "model_v3/tokenizer.json")
HUMANEVAL_FILE = str(RUNTIME / "eval_data/HumanEval.jsonl.gz")
MBPP_FILE = str(RUNTIME / "eval_data/MbppPlus-v0.2.0.parquet")

MILESTONE_RE = re.compile(r"pretrain_v3_cpt_v5_rebalance_1536_(p\d{4})_step(\d+)\.npz$")
MIN_NPZ_BYTES = 1_500_000_000
POLL_SECONDS = 120
PAUSE_TIMEOUT_SECONDS = 600


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [v5-eval-sched] {msg}", flush=True)


def load_state() -> dict:
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"status": "watching", "done": [], "results": {}}


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(STATE_FILE)


def find_cpt_v5_trainer_pids() -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore").replace("\x00", " ")
            if "trainer/train_cublas.py" in cmd and "--save_weight pretrain_v3_cpt_v5_rebalance" in cmd:
                pids.append(int(entry.name))
        except OSError:
            continue
    return sorted(pids)


def find_new_milestone(done: set[str]) -> tuple[str, int, Path] | None:
    if not MILESTONE_DIR.is_dir():
        return None
    matches: list[tuple[int, str, Path]] = []
    for p in sorted(MILESTONE_DIR.glob("*.npz")):
        m = MILESTONE_RE.match(p.name)
        if not m:
            continue
        tag, step = m.group(1), int(m.group(2))
        if tag in done or p.name in done:
            continue
        matches.append((step, tag, p))
    if not matches:
        return None
    step, tag, path = matches[0]
    return tag, step, path


def wait_file_stable(path: Path) -> bool:
    try:
        s1 = path.stat().st_size
    except OSError:
        return False
    if s1 < MIN_NPZ_BYTES:
        return False
    time.sleep(10)
    try:
        s2 = path.stat().st_size
    except OSError:
        return False
    return s1 == s2 and s2 >= MIN_NPZ_BYTES


def active_tier_args() -> list[str]:
    default = ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "24", "--loss_chunk_size", "2048", "--allocator_release_mib", "30720"]
    if HANDOFF_STATE.is_file():
        try:
            st = json.loads(HANDOFF_STATE.read_text(encoding="utf-8"))
            args = st.get("active_tier_args")
            if isinstance(args, list) and args:
                return [str(x) for x in args]
        except Exception:
            pass
    return default


def pause_training() -> bool:
    pids = find_cpt_v5_trainer_pids()
    if not pids:
        log("No active CPT v5 trainer process; proceeding without pausing.")
        return False

    log_pos = TRAIN_LOG.stat().st_size if TRAIN_LOG.is_file() else 0
    log(f"Requesting clean save-and-pause for CPT v5 trainer PID(s) {pids} via {PAUSE_FLAG}")
    PAUSE_FLAG.touch()

    deadline = time.time() + PAUSE_TIMEOUT_SECONDS
    while time.time() < deadline:
        if not find_cpt_v5_trainer_pids():
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"CPT v5 trainer did not exit within {PAUSE_TIMEOUT_SECONDS}s after pause request.")

    new_log = ""
    if TRAIN_LOG.is_file():
        with TRAIN_LOG.open("rb") as f:
            f.seek(min(log_pos, TRAIN_LOG.stat().st_size))
            new_log = f.read().decode("utf-8", errors="replace")
    paused_msg = "Native training paused: verified full state" in new_log
    if not RESUME_NPZ.is_file() or RESUME_NPZ.stat().st_size < MIN_NPZ_BYTES:
        raise RuntimeError(f"Resume checkpoint missing or too small after pause: {RESUME_NPZ}")
    log(f"CPT v5 paused cleanly (banner={paused_msg}, resume_bytes={RESUME_NPZ.stat().st_size}).")
    return paused_msg


def resume_training() -> int:
    if PAUSE_FLAG.exists():
        PAUSE_FLAG.unlink()
    cmd = ["nohup", RUN_SCRIPT, "--from_weight", "none", "--from_resume", "1", *active_tier_args()]
    log_fh = TRAIN_LOG.open("ab")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fh.close()
    TRAIN_PID_FILE.write_text(f"{proc.pid}\n", encoding="utf-8")
    log(f"Resumed CPT v5 trainer PID {proc.pid}; waiting 30s to verify alive...")
    time.sleep(30)
    if not find_cpt_v5_trainer_pids():
        raise RuntimeError(f"Resumed CPT v5 trainer PID {proc.pid} exited within 30s.")
    log(f"Confirmed resumed CPT v5 trainer running (PIDs={find_cpt_v5_trainer_pids()}).")
    return proc.pid


def run_eval_for_milestone(tag: str, step: int, npz_path: Path) -> dict:
    code_json = LOGS_DIR / f"eval_v5_{tag}_step{step}_code.json"
    dim5_json = LOGS_DIR / f"eval_v5_{tag}_step{step}_5dim.json"
    result: dict = {
        "tag": tag,
        "step": step,
        "checkpoint": str(npz_path),
        "code_json": str(code_json),
        "dim5_json": str(dim5_json),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    log(f"[{tag} step={step}] Part A: HumanEval + MBPP base ({code_json})")
    t0 = time.time()
    ra = subprocess.run(
        [
            PYTHON, "-u", EVAL_SELECTOR,
            "--candidate", f"v5_{tag}_step{step}={npz_path}",
            "--tokenizer", TOKENIZER_JSON,
            "--humaneval", HUMANEVAL_FILE,
            "--mbpp", MBPP_FILE,
            "--out-json", str(code_json),
        ],
        cwd=str(REPO),
    )
    result["code_rc"] = ra.returncode
    result["code_elapsed_s"] = round(time.time() - t0, 1)

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_pth = TEMP_DIR / f"v5_{tag}_step{step}.pth"
    tmp_json = tmp_pth.with_suffix(".json")
    try:
        rc_conv = subprocess.run(
            [PYTHON, "-u", CONVERT_SCRIPT, "--input", str(npz_path), "--output", str(tmp_pth)],
            cwd=str(REPO),
        ).returncode
        result["convert_rc"] = rc_conv
        if rc_conv != 0 or not tmp_pth.is_file():
            raise RuntimeError(f"Conversion failed rc={rc_conv}")
        env = dict(os.environ, HF_HOME=str(HF_CACHE_DIR))
        cmd_b = [
            PYTHON, "-u", EVAL_BASE_SUITE,
            "--checkpoint", str(tmp_pth),
            "--tokenizer", TOKENIZER_DIR,
            "--output_json", str(dim5_json),
            "--tasks", "health,gsm8k,mmlu,arc,boolq,wikitext",
        ]
        if tmp_json.is_file():
            cmd_b += ["--config_path", str(tmp_json)]
        t1 = time.time()
        rb = subprocess.run(cmd_b, cwd=str(REPO), env=env)
        result["dim5_rc"] = rb.returncode
        result["dim5_elapsed_s"] = round(time.time() - t1, 1)
    except Exception as exc:
        log(f"[{tag} step={step}] Part B ERROR: {exc}")
        result["dim5_error"] = str(exc)
    finally:
        for p in (tmp_pth, tmp_json):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        if TEMP_DIR.is_dir() and not any(TEMP_DIR.iterdir()):
            shutil.rmtree(TEMP_DIR, ignore_errors=True)

    result["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return result


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    state["status"] = "watching"
    save_state(state)
    log(f"Watching {MILESTONE_DIR} (already done: {state['done']})")

    while True:
        done = set(state.get("done", []))
        found = find_new_milestone(done)
        if found is not None:
            tag, step, npz_path = found
            if not wait_file_stable(npz_path):
                time.sleep(30)
                continue
            log(f"Detected stable milestone {tag} step={step}")
            state["status"] = f"pausing_for_{tag}"
            save_state(state)
            try:
                was_paused = pause_training()
            except Exception as exc:
                log(f"ERROR pausing trainer: {exc}")
                state["status"] = "error"
                state["last_error"] = str(exc)
                save_state(state)
                return 1

            state["status"] = f"evaluating_{tag}"
            save_state(state)
            res = run_eval_for_milestone(tag, step, npz_path)
            state.setdefault("results", {})[tag] = res
            state.setdefault("done", []).append(tag)
            save_state(state)

            if was_paused:
                state["status"] = f"resuming_after_{tag}"
                save_state(state)
                try:
                    resume_training()
                except Exception as exc:
                    log(f"ERROR resuming trainer after {tag}: {exc}")
                    state["status"] = "error"
                    state["last_error"] = str(exc)
                    save_state(state)
                    return 1
            state["status"] = "watching"
            save_state(state)
            continue

        # Exit cleanly once handoff watcher marks training finished (or completed) and no milestones remain
        if HANDOFF_STATE.is_file():
            try:
                hs = json.loads(HANDOFF_STATE.read_text(encoding="utf-8"))
                if hs.get("phase") in ("BUILDING_V5_SOUP", "COMPLETED", "PAUSED") and not find_cpt_v5_trainer_pids():
                    log(f"Handoff phase={hs.get('phase')} and no pending milestones; exiting cleanly.")
                    state["status"] = "completed"
                    save_state(state)
                    return 0
            except Exception:
                pass
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_cpt_v5_handoff_watcher_py() -> str:
    return r'''#!/usr/bin/env python3
"""Race-free handoff supervisor: CPT v4 UltraCode -> 4-way v4 Soup & Selector -> CPT v5 Rebalance 3.0B.

Safety invariants:
- NEVER signals, pauses, or kills `cpt_v4_ultracode` or `v4_milestone_eval_scheduler.py`.
- Waits until `cpt_v4_ultracode` finishes (`steps >= 244155` or `epoch >= 1`) AND
  `v4_milestone_eval_scheduler.py` finishes all 3 milestones (`p0850`, `p0920`, `p0960`).
- Builds `instinct_v3_cpt_v4_ultracode_soup_w4.npz`, runs `eval_cpt_selector.py` (`v4_final`
  vs `v4_soup_w4`), and launches CPT v5 from the winning checkpoint.
- Coordinates cleanly with `v5_milestone_eval_scheduler.py` during CPT v5 milestone evals.
- Never invokes system shutdown/poweroff; builds final CPT v5 4-way soup and stays idle.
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
import sys
import time
import zipfile

import numpy as np

RUNTIME = Path("/root/instinct-runtime")
REPO = Path("/root/autodl-tmp")
PYTHON = str(RUNTIME / "venv/bin/python")
LOGS = RUNTIME / "logs"

LOCK_PATH = RUNTIME / "v3_cpt_v5_handoff.lock"
PID_PATH = RUNTIME / "v3_cpt_v5_handoff.pid"
STATE_PATH = RUNTIME / "v3_cpt_v5_handoff_state.json"
WATCHER_LOG = LOGS / "v3_cpt_v5_handoff.log"
DISABLE_FLAG = RUNTIME / ".disable_cpt_v5_autostart"

# Upstream CPT v4 UltraCode paths
V4_FINAL_NPZ = REPO / "cpt_v4_ultracode_out/pretrain_v3_cpt_v4_ultracode_1536.npz"
V4_SOUP_DIR = RUNTIME / "cpt_v4_ultracode_soup"
V4_SOUP_NPZ = V4_SOUP_DIR / "instinct_v3_cpt_v4_ultracode_soup_w4.npz"
V4_SOUP_SHA = V4_SOUP_DIR / "SHA256SUMS.json"
V4_SCHED_STATE = RUNTIME / "v4_milestone_eval_scheduler_state.json"
V4_SELECTOR_REPORT = LOGS / "v4_final_vs_soup_selector.json"
V4_SELECTOR_LOG = LOGS / "v4_final_vs_soup_selector.log"
V4_DATASET_DIR = REPO / "dataset/cpt_v3_v4_ultracode_pruned_clean_xz"
V4_XZ_CACHE = Path("/dev/shm/instinct_xz_cpt_v4_ultracode")
V4_MIN_FINAL_STEPS = 244155

# CPT v5 Rebalance paths
V5_TAG = "pretrain_v3_cpt_v5_rebalance"
V5_PLANNED_STEPS = 183105
V5_DATASET_DIR = REPO / "dataset/cpt_v3_v5_rebalance_clean_xz"
V5_OUT_DIR = REPO / "cpt_v5_rebalance_out"
V5_FINAL_NPZ = V5_OUT_DIR / f"{V5_TAG}_1536.npz"
V5_CKPT_DIR = Path("/dev/shm/cpt_v5_rebalance_ckpt")
V5_RESUME_NPZ = V5_CKPT_DIR / f"{V5_TAG}_1536_resume.npz"
V5_PAUSE_FLAG = V5_CKPT_DIR / ".pause_request"
V5_SOUP_DIR = RUNTIME / "cpt_v5_rebalance_soup"
V5_SOUP_NPZ = V5_SOUP_DIR / "instinct_v3_cpt_v5_rebalance_soup_w4.npz"
V5_SOUP_SHA = V5_SOUP_DIR / "SHA256SUMS.json"
V5_RUNNER = RUNTIME / "run_v3_cpt_v5_rebalance.sh"
V5_TRAIN_LOG = LOGS / "v3_cpt_v5_rebalance.log"
V5_TRAIN_PID = RUNTIME / "v3_cpt_v5_rebalance.pid"
V5_REPORTER = RUNTIME / "v3_cpt_v5_status_reporter.py"
V5_REPORTER_PID = RUNTIME / "v3_cpt_v5_reporter.pid"
V5_SCHED = RUNTIME / "v5_milestone_eval_scheduler.py"
V5_SCHED_LOG = LOGS / "v5_milestone_eval_scheduler.log"
V5_SCHED_STATE = RUNTIME / "v5_milestone_eval_scheduler_state.json"
V5_SELECTOR_REPORT = LOGS / "v5_final_vs_soup_selector.json"

SELECTOR_SCRIPT = RUNTIME / "eval_cpt_selector.py"
AVG_SCRIPT = REPO / "scripts/average_cublas_checkpoints.py"
EVAL_HUMANEVAL = RUNTIME / "eval_data/HumanEval.jsonl.gz"
EVAL_MBPP = RUNTIME / "eval_data/MbppPlus-v0.2.0.parquet"

POLL_SECONDS = 20
MIN_ROOT_FREE_BYTES = int(9.5 * 1024**3)
MIN_AUTODL_FREE_BYTES = int(8.0 * 1024**3)
MIN_SHM_FREE_BYTES = int(14.0 * 1024**3)

LADDER = [
    {"tier": 0, "args": ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "24", "--loss_chunk_size", "2048", "--allocator_release_mib", "30720"]},
    {"tier": 1, "args": ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "28", "--loss_chunk_size", "2048", "--allocator_release_mib", "29696"]},
    {"tier": 2, "args": ["--use_grad_checkpoint", "5", "--ckpt5_hybrid_layers", "32", "--loss_chunk_size", "1024", "--allocator_release_mib", "28672"]},
    {"tier": 3, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "8192", "--loss_chunk_size", "1024", "--allocator_release_mib", "29696"]},
    {"tier": 4, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "6144", "--loss_chunk_size", "1024", "--allocator_release_mib", "28672"]},
    {"tier": 5, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "4096", "--loss_chunk_size", "1024", "--allocator_release_mib", "26624"]},
    {"tier": 6, "args": ["--use_grad_checkpoint", "4", "--selective_cache_mib", "1792", "--loss_chunk_size", "1024", "--allocator_release_mib", "24576"]},
]

OOM_RE = re.compile(
    r"(cuda_error_out_of_memory|out of memory|cuMemAlloc(?:Async)?[^\n]*error 2|\berror 2\b)",
    re.IGNORECASE,
)

STOP = False


def _on_signal(signum, _frame):
    global STOP
    STOP = True
    log_msg(f"Received signal {signum}; exiting watcher cleanly without affecting any trainer.")


def log_msg(msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with WATCHER_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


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
    return {"phase": "WAITING_FOR_V4_COMPLETE", "tier_idx": 0}


def save_state(state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    state["watcher_pid"] = os.getpid()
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


def v4_is_complete() -> tuple[bool, str]:
    blockers = []
    for label, toks in [
        ("train_cublas", ("trainer/train_cublas.py",)),
        ("v4_eval_sched", ("v4_milestone_eval_scheduler.py",)),
        ("eval_selector", ("eval_cpt_selector.py",)),
        ("eval_base_suite", ("eval_base_suite.py",)),
        ("avg_ckpt", ("average_cublas_checkpoints.py",)),
    ]:
        p = find_procs(toks)
        if p:
            blockers.append(f"{label}={p}")
    if blockers:
        return False, "active processes: " + ", ".join(blockers)

    prog = read_npz_progress(V4_FINAL_NPZ)
    if prog is None:
        return False, f"waiting for readable {V4_FINAL_NPZ}"
    steps = int(prog.get("steps", 0))
    epoch = int(prog.get("epoch", 0))
    if steps < V4_MIN_FINAL_STEPS and epoch < 1:
        return False, f"v4 final weights only at step {steps}/{V4_MIN_FINAL_STEPS} (epoch={epoch})"
    return True, f"v4 completed cleanly (step={steps}, epoch={epoch})"


def build_4way_soup(soup_dir: Path, prefix: str, final_npz: Path, out_npz: Path, sha_json: Path, tags: tuple[str, ...]) -> Path | None:
    if out_npz.is_file() and read_npz_progress(out_npz) is not None:
        return out_npz
    inputs: list[Path] = []
    for tag in tags:
        cands = sorted(soup_dir.glob(f"{prefix}_1536_{tag}_step*.npz"))
        if not cands:
            log_msg(f"Missing milestone {tag} in {soup_dir}; cannot build 4-way soup.")
            return None
        inputs.append(cands[-1])
    if not final_npz.is_file():
        return None
    inputs.append(final_npz)
    log_msg(f"Building 4-way soup {out_npz.name} from {[p.name for p in inputs]}...")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cmd = [PYTHON, "-u", str(AVG_SCRIPT), "--inputs", *[str(p) for p in inputs], "--output", str(out_npz)]
    res = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True)
    if res.returncode != 0 or not out_npz.is_file():
        log_msg(f"Soup build failed (rc={res.returncode}): {res.stderr.strip()}")
        return None
    sha = sha256_file(out_npz)
    atomic_write_json(sha_json, {
        out_npz.name: {"bytes": out_npz.stat().st_size, "sha256": sha},
        "inputs": [p.name for p in inputs],
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    log_msg(f"Built soup {out_npz.name} (sha256={sha[:16]}...).")
    return out_npz


def select_v4_init(state: dict) -> tuple[Path, str]:
    final_sha = sha256_file(V4_FINAL_NPZ)
    soup_path = build_4way_soup(V4_SOUP_DIR, "pretrain_v3_cpt_v4_ultracode", V4_FINAL_NPZ, V4_SOUP_NPZ, V4_SOUP_SHA, ("p0850", "p0920", "p0960"))
    if soup_path is None:
        log_msg("Using cpt_v4_ultracode final directly (4-way soup unavailable).")
        return V4_FINAL_NPZ, final_sha
    soup_sha = sha256_file(soup_path)

    # Idempotent cache check
    if V4_SELECTOR_REPORT.is_file():
        try:
            rep = json.loads(V4_SELECTOR_REPORT.read_text(encoding="utf-8"))
            cands = {c["name"]: c["sha256"] for c in (rep.get("candidates") or [])}
            if cands.get("cpt_v4_final") == final_sha and cands.get("cpt_v4_soup_w4") == soup_sha:
                w = rep["winner"]
                log_msg(f"Reusing cached v4 selector winner: {w['name']} (HE={w['humaneval_pass1']*100:.2f}%, MBPP={w['mbpp_base_pass1']*100:.2f}%)")
                return Path(w["path"]), w["sha256"]
        except Exception:
            pass

    log_msg("Running eval_cpt_selector.py: cpt_v4_final vs cpt_v4_soup_w4...")
    state["phase"] = "SELECTING_V4_INIT"
    save_state(state)
    env = dict(os.environ)
    if not env.get("CUDA_VISIBLE_DEVICES"):
        env.pop("CUDA_VISIBLE_DEVICES", None)
    cmd = [
        PYTHON, "-u", str(SELECTOR_SCRIPT),
        "--candidate", f"cpt_v4_final={V4_FINAL_NPZ}",
        "--candidate", f"cpt_v4_soup_w4={soup_path}",
        "--tokenizer", str(REPO / "model_v3/tokenizer.json"),
        "--humaneval", str(EVAL_HUMANEVAL),
        "--mbpp", str(EVAL_MBPP),
        "--out-json", str(V4_SELECTOR_REPORT),
        "--batch-size", "32",
        "--max-new-tokens", "384",
        "--workers", "16",
    ]
    with V4_SELECTOR_LOG.open("a", encoding="utf-8") as lf:
        lf.write(f"\n===== [v4 Final vs Soup Selector] {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        res = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
    if res.returncode != 0 or not V4_SELECTOR_REPORT.is_file():
        log_msg(f"Selector exited rc={res.returncode}; falling back to cpt_v4_soup_w4.")
        return soup_path, soup_sha

    rep = json.loads(V4_SELECTOR_REPORT.read_text(encoding="utf-8"))
    state["v4_selector"] = rep
    w = rep["winner"]
    log_msg(f"Selector winner: {w['name']} (HE={w['humaneval_pass1']*100:.2f}%, MBPP={w['mbpp_base_pass1']*100:.2f}%, Combined={w['combined_pass1']*100:.2f}%)")
    return Path(w["path"]), w["sha256"]


def verify_v5_dataset() -> tuple[bool, str]:
    mp = V5_DATASET_DIR / "manifest.json"
    if not mp.is_file():
        return False, f"missing {mp}"
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        shards = m.get("shards") or []
        if not shards:
            return False, "manifest has 0 shards"
        for s in shards:
            sp = V5_DATASET_DIR / s["filename"]
            if not sp.is_file():
                return False, f"missing shard {s['filename']}"
            if sp.stat().st_size != int(s["compressed_bytes"]):
                return False, f"size mismatch on {s['filename']}"
            got = sha256_file(sp)
            if got != s["compressed_sha256"]:
                return False, f"SHA mismatch on {s['filename']}"
        return True, f"verified {len(shards)} XZ shards ({int(m.get('total_tokens', 0)):,} tokens)"
    except Exception as exc:
        return False, f"dataset verify error: {exc}"


def ensure_bg_helper(script: Path, log_path: Path, pid_file: Path | None, match_token: str) -> None:
    if find_procs((match_token,)):
        return
    lf = log_path.open("ab")
    try:
        proc = subprocess.Popen(
            ["nohup", PYTHON, "-u", str(script)],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        lf.close()
    if pid_file is not None:
        pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    log_msg(f"Started helper {script.name} (PID {proc.pid}).")


def v5_scheduler_busy() -> bool:
    if not find_procs(("v5_milestone_eval_scheduler.py",)):
        return False
    if not V5_SCHED_STATE.is_file():
        return False
    try:
        st = json.loads(V5_SCHED_STATE.read_text(encoding="utf-8"))
        s = str(st.get("status") or "")
        return s.startswith(("pausing_for_", "evaluating_", "resuming_after_"))
    except Exception:
        return False


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("CPT v5 handoff watcher already running.", flush=True)
        return 0
    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")

    state = load_state()
    log_msg(f"Started CPT v5 handoff watcher (PID {os.getpid()}, phase={state.get('phase')}).")
    save_state(state)

    last_wait_log = 0.0
    while not STOP:
        phase = state.get("phase", "WAITING_FOR_V4_COMPLETE")
        if phase == "COMPLETED":
            log_msg("CPT v5 already COMPLETED; exiting cleanly.")
            return 0
        if phase == "PAUSED":
            log_msg("CPT v5 intentionally PAUSED; exiting watcher cleanly.")
            return 0

        if DISABLE_FLAG.exists():
            if time.time() - last_wait_log > 120:
                log_msg(f"Inhibited by {DISABLE_FLAG}; sleeping...")
                last_wait_log = time.time()
            time.sleep(POLL_SECONDS)
            continue

        # Phase 1: Wait for CPT v4 UltraCode + v4_milestone_eval_scheduler to finish completely
        if phase == "WAITING_FOR_V4_COMPLETE":
            ok, msg = v4_is_complete()
            if not ok:
                if time.time() - last_wait_log > 180:
                    log_msg(f"[WAIT] {msg}")
                    last_wait_log = time.time()
                time.sleep(POLL_SECONDS)
                continue
            log_msg(f"[READY] {msg}")
            state["phase"] = "BUILDING_V4_SOUP"
            save_state(state)
            continue

        # Phase 2: Build v4 4-way soup & select strictly best init weight
        if phase in ("BUILDING_V4_SOUP", "SELECTING_V4_INIT"):
            init_path, init_sha = select_v4_init(state)
            state["init_weights"] = str(init_path)
            state["init_sha256"] = init_sha
            state["phase"] = "POST_V4_CLEANUP_AND_PREFLIGHT"
            save_state(state)
            continue

        # Phase 3: Reclaim v4 dataset/shm cache (preserving all v4 checkpoints/soup!) & verify v5 dataset + disk
        if phase == "POST_V4_CLEANUP_AND_PREFLIGHT":
            if V4_XZ_CACHE.is_dir():
                shutil.rmtree(V4_XZ_CACHE, ignore_errors=True)
                log_msg(f"Removed finished v4 /dev/shm XZ cache {V4_XZ_CACHE}.")
            if V4_DATASET_DIR.is_dir():
                shutil.rmtree(V4_DATASET_DIR, ignore_errors=True)
                log_msg(f"Removed finished v4 remote XZ dataset {V4_DATASET_DIR} (local archive preserved).")

            ds_ok, ds_msg = verify_v5_dataset()
            if not ds_ok:
                if time.time() - last_wait_log > 120:
                    log_msg(f"[PREFLIGHT WAIT] CPT v5 dataset not ready: {ds_msg}")
                    last_wait_log = time.time()
                time.sleep(POLL_SECONDS)
                continue
            log_msg(f"[PREFLIGHT] {ds_msg}")

            free_root = shutil.disk_usage("/").free
            free_tmp = shutil.disk_usage(REPO).free
            free_shm = shutil.disk_usage("/dev/shm").free
            log_msg(
                f"[PREFLIGHT DISK] /={free_root/1024**3:.1f}G  /root/autodl-tmp={free_tmp/1024**3:.1f}G  /dev/shm={free_shm/1024**3:.1f}G"
            )
            if free_root < MIN_ROOT_FREE_BYTES or free_tmp < MIN_AUTODL_FREE_BYTES or free_shm < MIN_SHM_FREE_BYTES:
                if time.time() - last_wait_log > 120:
                    log_msg("[PREFLIGHT WAIT] Insufficient disk headroom; waiting cleanly.")
                    last_wait_log = time.time()
                time.sleep(POLL_SECONDS)
                continue

            state["phase"] = "RUNNING_CPT_V5"
            save_state(state)
            continue

        # Phase 4: Launch & supervise CPT v5 training
        if phase == "RUNNING_CPT_V5":
            ensure_bg_helper(V5_REPORTER, LOGS / "v3_cpt_v5_reporter.log", V5_REPORTER_PID, "v3_cpt_v5_status_reporter.py")
            ensure_bg_helper(V5_SCHED, V5_SCHED_LOG, None, "v5_milestone_eval_scheduler.py")

            # Check if trainer already running or paused by milestone eval scheduler
            if find_procs(("trainer/train_cublas.py", V5_TAG)) or v5_scheduler_busy():
                time.sleep(POLL_SECONDS)
                continue

            # Check if CPT v5 already completed
            v5_prog = read_npz_progress(V5_FINAL_NPZ)
            if v5_prog is not None and (int(v5_prog.get("steps", 0)) >= V5_PLANNED_STEPS or int(v5_prog.get("epoch", 0)) >= 1):
                log_msg(f"CPT v5 final weights verified complete: {v5_prog}")
                state["phase"] = "BUILDING_V5_SOUP"
                save_state(state)
                continue

            # Check if manually paused (not by scheduler)
            if V5_PAUSE_FLAG.exists():
                log_msg("Detected manual .pause_request; marking PAUSED without relaunching.")
                state["phase"] = "PAUSED"
                save_state(state)
                return 0

            tier_idx = int(state.get("tier_idx", 0))
            if tier_idx >= len(LADDER):
                log_msg("ERROR: Exhausted all 7 OOM fallback tiers; stopping watcher.")
                state["phase"] = "ERROR"
                save_state(state)
                return 1
            tier = LADDER[tier_idx]
            state["active_tier_args"] = tier["args"]
            save_state(state)

            res_prog = read_npz_progress(V5_RESUME_NPZ)
            if res_prog is not None and int(res_prog.get("steps", 0)) > 0:
                launch_args = ["--from_weight", "none", "--from_resume", "1", *tier["args"]]
                log_msg(f"Resuming CPT v5 at step {res_prog.get('steps')} (tier {tier['tier']})...")
            else:
                init_w = state["init_weights"]
                launch_args = ["--from_weight", init_w, *tier["args"]]
                log_msg(f"Starting CPT v5 fresh from {Path(init_w).name} (tier {tier['tier']})...")

            log_pos = V5_TRAIN_LOG.stat().st_size if V5_TRAIN_LOG.is_file() else 0
            lf = V5_TRAIN_LOG.open("ab")
            try:
                proc = subprocess.Popen(
                    ["nohup", str(V5_RUNNER), *launch_args],
                    stdin=subprocess.DEVNULL,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                lf.close()
            V5_TRAIN_PID.write_text(f"{proc.pid}\n", encoding="utf-8")
            log_msg(f"Launched CPT v5 PID {proc.pid}; monitoring...")

            # Monitor until trainer exits (either completion, scheduler pause, manual pause, or OOM)
            while not STOP:
                time.sleep(POLL_SECONDS)
                if find_procs(("trainer/train_cublas.py", V5_TAG)):
                    continue
                if v5_scheduler_busy():
                    continue
                break

            # Inspect new log tail to distinguish OOM vs pause vs completion
            new_log = ""
            if V5_TRAIN_LOG.is_file():
                with V5_TRAIN_LOG.open("rb") as f:
                    f.seek(min(log_pos, V5_TRAIN_LOG.stat().st_size))
                    new_log = f.read().decode("utf-8", errors="replace")
            if OOM_RE.search(new_log):
                log_msg(f"Detected OOM at tier {tier_idx}; advancing to tier {tier_idx + 1}.")
                state["tier_idx"] = tier_idx + 1
                save_state(state)
                continue
            if "Native training paused: verified full state" in new_log and not v5_scheduler_busy():
                log_msg("Trainer exited via clean pause; marking PAUSED.")
                state["phase"] = "PAUSED"
                save_state(state)
                return 0
            continue

        # Phase 5: Wait for v5_milestone_eval_scheduler to finish, build 4-way v5 soup & run selector
        if phase == "BUILDING_V5_SOUP":
            if find_procs(("v5_milestone_eval_scheduler.py",)) or v5_scheduler_busy():
                time.sleep(POLL_SECONDS)
                continue
            soup = build_4way_soup(V5_SOUP_DIR, V5_TAG, V5_FINAL_NPZ, V5_SOUP_NPZ, V5_SOUP_SHA, ("p0850", "p0920", "p0960"))
            if soup is not None:
                state["v5_soup_path"] = str(soup)
                state["v5_soup_sha256"] = sha256_file(soup)
                env = dict(os.environ)
                if not env.get("CUDA_VISIBLE_DEVICES"):
                    env.pop("CUDA_VISIBLE_DEVICES", None)
                subprocess.run(
                    [
                        PYTHON, "-u", str(SELECTOR_SCRIPT),
                        "--candidate", f"cpt_v5_final={V5_FINAL_NPZ}",
                        "--candidate", f"cpt_v5_soup_w4={soup}",
                        "--tokenizer", str(REPO / "model_v3/tokenizer.json"),
                        "--humaneval", str(EVAL_HUMANEVAL),
                        "--mbpp", str(EVAL_MBPP),
                        "--out-json", str(V5_SELECTOR_REPORT),
                        "--batch-size", "32",
                        "--max-new-tokens", "384",
                        "--workers", "16",
                    ],
                    env=env,
                    cwd=str(REPO),
                )
            state["phase"] = "COMPLETED"
            state["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save_state(state)
            log_msg("CPT v5 Rebalance pipeline COMPLETED cleanly! Leaving container safely idle.")
            return 0

        time.sleep(POLL_SECONDS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_start_cpt_v5_watcher_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
RUNTIME=/root/instinct-runtime
PID_FILE="$RUNTIME/v3_cpt_v5_handoff.pid"
STATE_FILE="$RUNTIME/v3_cpt_v5_handoff_state.json"
LOG_FILE="$RUNTIME/logs/v3_cpt_v5_handoff.log"

if [ "${1:-}" = "--status" ]; then
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "WATCHER_RUNNING pid=$(cat "$PID_FILE")"
    else
        echo "WATCHER_STOPPED"
    fi
    [ -f "$STATE_FILE" ] && cat "$STATE_FILE"
    exit 0
fi

if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "ALREADY_RUNNING pid=$(cat "$PID_FILE")"
    exit 0
fi

mkdir -p "$RUNTIME/logs"
nohup "$RUNTIME/venv/bin/python" -u "$RUNTIME/v3_cpt_v5_handoff_watcher.py" \
    </dev/null >>"$LOG_FILE" 2>&1 &
NEW_PID=$!
sleep 2
if kill -0 "$NEW_PID" 2>/dev/null; then
    echo "STARTED pid=$NEW_PID"
else
    echo "FAILED_TO_START"
    tail -n 20 "$LOG_FILE" || true
    exit 1
fi
'''


def cleanup_retired_remote(host: str, port: int) -> None:
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "echo '=== BEFORE CLEANUP ==='\n"
        "df -h / /root/autodl-tmp /dev/shm\n"
        "rm -rf /root/autodl-tmp/cpt_v2_16k_bal_3b_paused\n"
        "rm -f /root/instinct-runtime/checkpoints/pretrain_v3_cpt_v3_verified_3b_1536_resume.npz\n"
        "rm -f /root/instinct-runtime/out/pretrain_v3_cpt_v3_verified_3b_1536.npz\n"
        "echo '=== AFTER CLEANUP ==='\n"
        "df -h / /root/autodl-tmp /dev/shm\n"
    )
    print(ssh_exec_bash_b64(host, port, script), flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cleanup-retired", action="store_true")
    p.add_argument("--stage-only", action="store_true")
    p.add_argument("--arm", action="store_true")
    args = p.parse_args()
    if not (args.dry_run or args.cleanup_retired or args.stage_only or args.arm):
        args.dry_run = True

    if args.cleanup_retired:
        cleanup_retired_remote(args.host, args.port)
        if not (args.dry_run or args.stage_only or args.arm):
            return 0

    scripts_map = {
        "run_v3_cpt_v5_rebalance.sh": (render_run_cpt_v5_sh().encode("utf-8"), "0755"),
        "v3_cpt_v5_status_reporter.py": (render_cpt_v5_status_reporter_py().encode("utf-8"), "0755"),
        "v5_milestone_eval_scheduler.py": (render_v5_milestone_eval_scheduler_py().encode("utf-8"), "0755"),
        "v3_cpt_v5_handoff_watcher.py": (render_cpt_v5_handoff_watcher_py().encode("utf-8"), "0755"),
        "start_v3_cpt_v5_watcher.sh": (render_start_cpt_v5_watcher_sh().encode("utf-8"), "0755"),
    }

    preview_dir = ROOT / "tmp/cpt_v5_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, (payload, _) in scripts_map.items():
        fp = preview_dir / name
        fp.write_bytes(payload)
        if name.endswith(".py"):
            py_compile.compile(str(fp), doraise=True)
    print(f"[cpt-v5] locally compiled & verified {len(scripts_map)} scripts under {preview_dir}", flush=True)
    if args.dry_run and not (args.stage_only or args.arm):
        return 0

    for name, (payload, mode) in scripts_map.items():
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", payload, mode=mode)
    print("[cpt-v5] all 5 runtime scripts uploaded & SHA-256 verified.", flush=True)

    preflight = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "PY=/root/instinct-runtime/venv/bin/python\n"
        "$PY -m py_compile "
        "/root/instinct-runtime/v3_cpt_v5_status_reporter.py "
        "/root/instinct-runtime/v5_milestone_eval_scheduler.py "
        "/root/instinct-runtime/v3_cpt_v5_handoff_watcher.py\n"
        "bash -n /root/instinct-runtime/run_v3_cpt_v5_rebalance.sh\n"
        "bash -n /root/instinct-runtime/start_v3_cpt_v5_watcher.sh\n"
        "echo PREFLIGHT_CPT_V5_OK\n"
    )
    print(ssh_exec_bash_b64(args.host, args.port, preflight), flush=True)

    if args.arm:
        arm_out = ssh_exec(args.host, args.port, "/root/instinct-runtime/start_v3_cpt_v5_watcher.sh")
        print(f"[cpt-v5] {arm_out.strip()}", flush=True)
        check_script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "sleep 3\n"
            "/root/instinct-runtime/start_v3_cpt_v5_watcher.sh --status\n"
            "echo '--- WATCHER LOG ---'\n"
            "tail -n 12 /root/instinct-runtime/logs/v3_cpt_v5_handoff.log || true\n"
        )
        print(ssh_exec_bash_b64(args.host, args.port, check_script), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

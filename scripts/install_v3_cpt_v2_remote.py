#!/usr/bin/env python3
"""Stage and launch Instinct V3 Stage 2.5 CPT v2 (3.0B Clean Local Redesign) on AutoDL.

Safety invariants:
- Uses pure Python subprocess SSH with base64-encoded UTF-8 LF transfers (never passes
  complex quotes/pipes through PowerShell 5.1).
- NEVER kills or signals any training process directly. The detached watcher waits until
  no competing `trainer/train_cublas.py` process is active, verifies Stage 2 Final
  weights SHA-256 (`9f86f00812d0a963...`), verifies all CPT v2 `.bin.xz` shards, and
  checks `/` overlay headroom (`>= 18 GiB`) before launching.
- Never overwrites an existing CPT v2 resume checkpoint with `steps > 0` (automatically
  resumes with `--from_weight none --from_resume 1`).
- NEVER invokes system shutdown/poweroff on AutoDL; builds the 4-way CPT v2 soup on
  completion and stays safely powered on.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import py_compile
import subprocess

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015
STAGE2_FINAL_EXPECTED_SHA256 = "9f86f00812d0a9631b31cd8558e38af889fbfe10860fede9cf068871cf14690b"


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
    res = subprocess.run(
        [*_ssh_base(host, port), f"cat > {tmp_path}"],
        input=content,
        capture_output=True,
    )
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


def render_run_cpt_v2_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then unset CUDA_VISIBLE_DEVICES; fi
cd /root/autodl-tmp
mkdir -p /root/instinct-runtime/logs /dev/shm/instinct_xz_cpt_v2_3b /root/autodl-tmp/cpt_v2_3b_soup

eval "$(/root/instinct-runtime/venv/bin/python -c '
import json, shlex
env = json.load(open("/root/instinct-runtime/runtime_environment.json"))
for k, v in env.items():
    print(f"export {k}={shlex.quote(str(v))}")
')"

# Caller (v3_cpt_v2_3b_watcher.py) passes --from_weight / --from_resume + OOM ladder args via "$@"
exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \
  --tokenizer_path ./model_v3 \
  --train_type pretrain \
  --data_path /root/autodl-tmp/dataset/pretrain_v3_cpt_v2_3b_xz \
  --dtype bfloat16 --param_dtype bf16 --fp8 1 --fp8_filter auto \
  --compute_profile v2_mxfp8_16k \
  --fused_ops \
  --attention_backend cudnn --attention_cudnn_min_seq 4096 \
  --optimizer muon --muon_mantissa 1 --muon_momentum_dtype fp32 --muon_batch_size 16 --muon_workspace_mb 512 --muon_gemm_backend cublas \
  --allocator_backend async --allocator_cache_mib 128 \
  --batch_size 1 --max_seq_len 16384 --sequence_buckets 16384 \
  --accumulation_steps 6 --epochs 1 \
  --learning_rate 7e-5 --lr_schedule sqrt --lr_warmup_ratio 0.03 --lr_init_ratio 0.05 --lr_min_ratio 0.02 \
  --weight_decay 0.05 --adam_beta2 0.95 --z_loss_coef 1e-4 --grad_clip 1.0 \
  --packing --packed_attention --copy_prefetch --async_checkpoint --tune \
  --xz_cache_dir /dev/shm/instinct_xz_cpt_v2_3b --xz_prefetch_shards 2 \
  --save_weight pretrain_v3_cpt_v2_3b \
  --milestone_dir /root/autodl-tmp/cpt_v2_3b_soup --milestone_fracs 0.85,0.90,0.95 \
  --log_interval 12 --save_interval 3000 \
  "$@"
'''


def render_cpt_v2_status_reporter_py() -> str:
    return r'''#!/usr/bin/env python3
"""Lightweight status publisher for Instinct V3 Stage 2.5 3.0B Clean CPT v2."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

RUNTIME = Path("/root/instinct-runtime")
LOG_PATH = RUNTIME / "logs/v3_cpt_v2_3b.log"
STATUS_PATH = RUNTIME / "logs/v3_cpt_v2_3b.status.json"
MANIFEST_PATH = Path("/root/autodl-tmp/dataset/pretrain_v3_cpt_v2_3b_xz/manifest.json")
RESUME_PATH = "/root/autodl-tmp/checkpoints/pretrain_v3_cpt_v2_3b_1536_resume.npz"

WEIGHT_TAG = "pretrain_v3_cpt_v2_3b"
TOKENS_PER_MICROSTEP = 16384
ACCUM_STEPS = 6
SHARD_TOKENS = 536_870_912

METRIC_RE = re.compile(
    r"Epoch:\[\d+/\d+\]\((\d+)/(\d+)\),\s*loss:\s*([^\s,]+),\s*learning_rate:\s*([^\s,]+)"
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


def planned_tokens() -> int:
    try:
        if MANIFEST_PATH.is_file():
            return int(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("total_tokens") or 3_000_000_000)
    except Exception:
        pass
    return 3_000_000_000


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
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_status(prev: dict) -> dict:
    proc = find_trainer_proc()
    tail = read_tail(LOG_PATH)
    steps = prev.get("steps", 0)
    loss = (prev.get("result") or {}).get("loss")
    lr = (prev.get("result") or {}).get("learning_rate")
    last_paused = None
    last_completed = None
    for line in tail.splitlines():
        m = METRIC_RE.search(line)
        if m:
            steps = int(m.group(1))
            try:
                v = float(m.group(3))
                if v == v:
                    loss = v
                lr = float(m.group(4))
            except ValueError:
                pass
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

    tokens = steps * TOKENS_PER_MICROSTEP
    res = {}
    if loss is not None:
        res["loss"] = loss
    if lr is not None:
        res["learning_rate"] = lr
    return {
        "status": phase,
        "pid": pid,
        "target": "instinct_v3_1b_dense_cpt_v2_3b",
        "steps": steps,
        "updates": steps // ACCUM_STEPS,
        "accumulated": steps % ACCUM_STEPS if phase == "running" else 0,
        "processed_valid_tokens": tokens,
        "planned_source_tokens": planned_tokens(),
        "parquet_cursor": {
            "group": tokens // SHARD_TOKENS,
            "batch": steps,
            "valid_tokens": TOKENS_PER_MICROSTEP,
            "useful_targets": TOKENS_PER_MICROSTEP - 1,
        },
        "updated_at": now,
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


def render_cpt_v2_watcher_py() -> str:
    return r'''#!/usr/bin/env python3
"""Detached supervisor for Instinct V3 Stage 2.5 3.0B Clean CPT v2.

Safety invariants:
- Never interrupts, signals, or touches any other trainer process; waits until no
  other `trainer/train_cublas.py` process is running.
- Verifies Stage 2 Final weights SHA-256 (`9f86f00812d0a963...`) and CPT v2 `.bin.xz`
  manifest + shard byte sizes before launching.
- Never overwrites an existing CPT v2 resume checkpoint with `steps > 0`.
- Never invokes system power-off commands; builds the 4-way CPT v2 soup on completion
  and stays safely powered on.
- Creating `/root/instinct-runtime/.disable_cpt_v2_autostart` inhibits launch.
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
CKPT_DIR = RUNTIME / "checkpoints"
OUT_DIR = RUNTIME / "out"

LOCK_PATH = RUNTIME / "v3_cpt_v2_3b_watcher.lock"
PID_PATH = RUNTIME / "v3_cpt_v2_3b_watcher.pid"
STATE_PATH = RUNTIME / "v3_cpt_v2_3b_watcher_state.json"
WATCHER_LOG = LOGS / "v3_cpt_v2_3b_watcher.log"
DISABLE_FLAG = RUNTIME / ".disable_cpt_v2_autostart"
PAUSE_REQUEST = CKPT_DIR / ".pause_request"

STAGE2_FINAL_WEIGHTS = REPO / "stage2_final/pretrain_v3_wsd_decay_16k_v2_1536.npz"
STAGE2_EXPECTED_SHA256 = "9f86f00812d0a9631b31cd8558e38af889fbfe10860fede9cf068871cf14690b"

CPT_TAG = "pretrain_v3_cpt_v2_3b"
CPT_LOG = LOGS / "v3_cpt_v2_3b.log"
CPT_RESUME = CKPT_DIR / "pretrain_v3_cpt_v2_3b_1536_resume.npz"
CPT_WEIGHTS = OUT_DIR / "pretrain_v3_cpt_v2_3b_1536.npz"
CPT_PID_PATH = RUNTIME / "v3_cpt_v2_3b.pid"
CPT_REPORTER = RUNTIME / "v3_cpt_v2_status_reporter.py"
CPT_REPORTER_PID = RUNTIME / "v3_cpt_v2_reporter.pid"
CPT_DATASET = REPO / "dataset/pretrain_v3_cpt_v2_3b_xz"
CPT_RUNNER = RUNTIME / "run_v3_cpt_v2_3b.sh"
CPT_SOUP_DIR = REPO / "cpt_v2_3b_soup"
CPT_SOUP_OUT = CPT_SOUP_DIR / "instinct_v3_cpt_v2_3b_soup_w4.npz"
CPT_FINAL_DIR = REPO / "cpt_v2_3b_final"
CPT_FINAL_WEIGHTS = CPT_FINAL_DIR / CPT_WEIGHTS.name
CPT_FINAL_SHA = CPT_FINAL_DIR / "SHA256SUMS.json"
AVERAGE_SCRIPT = RUNTIME / "average_cublas_checkpoints.py"

POLL_SECONDS = 15
MIN_ROOT_FREE_BYTES = 18 * 1024**3
COPY_CHUNK = 16 * 1024**2

# Proven 7-tier OOM fallback ladder (B=1, seq=16384, accum=6, RTX 5090 32,607 MiB).
LADDER = [
    {"tier": 0, "ckpt": 5, "hybrid": 24, "cache_mib": None, "lc": 2048, "release_mib": 30720},
    {"tier": 1, "ckpt": 5, "hybrid": 28, "cache_mib": None, "lc": 2048, "release_mib": 29696},
    {"tier": 2, "ckpt": 5, "hybrid": 32, "cache_mib": None, "lc": 1024, "release_mib": 28672},
    {"tier": 3, "ckpt": 4, "hybrid": None, "cache_mib": 8192, "lc": 1024, "release_mib": 29696},
    {"tier": 4, "ckpt": 4, "hybrid": None, "cache_mib": 6144, "lc": 1024, "release_mib": 28672},
    {"tier": 5, "ckpt": 4, "hybrid": None, "cache_mib": 4096, "lc": 1024, "release_mib": 26624},
    {"tier": 6, "ckpt": 4, "hybrid": None, "cache_mib": 1792, "lc": 1024, "release_mib": 24576},
]

METRIC_RE = re.compile(
    r"Epoch:\[\d+/\d+\]\((\d+)/(\d+)\),\s*loss:\s*([^\s,]+),\s*learning_rate:\s*([^\s,]+)"
)
PAUSED_RE = re.compile(r"Native training paused: verified full state at step (\d+)\.")
COMPLETED_RE = re.compile(r"\{'weights':.*'steps':\s*(\d+)\}")
OOM_RE = re.compile(
    r"(cuda_error_out_of_memory|out of memory|cuMemAlloc(?:Async)?[^\n]*error 2|\berror 2\b)",
    re.IGNORECASE,
)

STOP_WATCHER = False


def _on_signal(signum, _frame):
    global STOP_WATCHER
    STOP_WATCHER = True
    log_msg(f"Received signal {signum}; CPT v2 watcher exiting cleanly without affecting any running trainer.")


def log_msg(msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with WATCHER_LOG.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except OSError:
        pass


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
            cmd = raw.decode("utf-8", errors="ignore").replace("\x00", " ")
            if all(tok in cmd for tok in must_contain):
                pids.append(pid)
        except OSError:
            continue
    return sorted(pids)


def find_other_trainers() -> list[int]:
    all_t = set(find_procs(("trainer/train_cublas.py",)))
    own = set(find_procs(("trainer/train_cublas.py", CPT_TAG)))
    return sorted(all_t - own)


def parse_log_markers(text: str) -> tuple[int | None, int | None, int | None]:
    last_metric = None
    last_paused = None
    last_completed = None
    for line in text.splitlines():
        m = METRIC_RE.search(line)
        if m:
            last_metric = int(m.group(1))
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
            raise ValueError(f"missing __metadata__.npy in {path}")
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
            raise RuntimeError(f"size mismatch copying {src.name}: {dst_size} != {src_size}")
        dst_digest = sha256_file(tmp)
        if dst_digest != src_digest:
            raise RuntimeError(f"SHA-256 mismatch copying {src.name}: {dst_digest} != {src_digest}")
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst)
        return {"bytes": dst_size, "sha256": dst_digest}
    finally:
        if tmp.exists():
            tmp.unlink()


def check_dataset_ready() -> tuple[bool, str]:
    mp = CPT_DATASET / "manifest.json"
    if not mp.is_file():
        return False, f"missing {mp}"
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        shards = m.get("shards") or []
        if not shards:
            return False, "manifest has zero shards"
        for s in shards:
            sp = CPT_DATASET / s["filename"]
            if not sp.is_file():
                return False, f"missing shard {s['filename']}"
            if sp.stat().st_size != int(s["compressed_bytes"]):
                return False, f"size mismatch on {s['filename']}"
        return True, f"verified {len(shards)} shards, {int(m.get('total_tokens', 0)):,} tokens"
    except Exception as exc:
        return False, f"invalid manifest: {exc}"


def ensure_reporter() -> None:
    existing = find_procs(("v3_cpt_v2_status_reporter.py",))
    if existing:
        return
    with open(os.devnull, "wb") as devnull:
        proc = subprocess.Popen(
            [PYTHON, str(CPT_REPORTER)],
            stdin=devnull,
            stdout=devnull,
            stderr=devnull,
            start_new_session=True,
            close_fds=True,
        )
    CPT_REPORTER_PID.write_text(f"{proc.pid}\n", encoding="utf-8")
    log_msg(f"Started v3_cpt_v2_status_reporter.py (pid={proc.pid})")


def cpt_resume_info() -> tuple[bool, int, int, dict | None]:
    if not CPT_RESUME.is_file():
        return False, 0, 0, None
    meta, _ = read_npz_meta(CPT_RESUME)
    prog = meta.get("progress") or {}
    return True, int(prog.get("epoch", 0)), int(prog.get("steps", 0)), meta.get("config") or {}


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


def finalize_cpt_artifacts(state: dict) -> None:
    if not CPT_WEIGHTS.is_file():
        log_msg(f"Warning: CPT v2 final weights missing at {CPT_WEIGHTS}; skipping post-CPT archival/soup.")
        return
    CPT_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    info = verified_copy(CPT_WEIGHTS, CPT_FINAL_WEIGHTS)
    atomic_write_json(CPT_FINAL_SHA, {"archived_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {CPT_FINAL_WEIGHTS.name: info}})
    log_msg(f"Archived CPT v2 final weights -> {CPT_FINAL_WEIGHTS} ({info['bytes']:,} B, sha256={info['sha256'][:16]}...)")

    snaps: list[Path] = []
    if CPT_SOUP_DIR.is_dir():
        for tag in ("p0850", "p0900", "p0950"):
            cands = sorted(CPT_SOUP_DIR.glob(f"{CPT_TAG}_1536_{tag}_step*.npz"))
            if cands:
                try:
                    read_npz_meta(cands[-1])
                    snaps.append(cands[-1])
                except Exception:
                    pass
    if snaps:
        all_inputs = [*snaps, CPT_FINAL_WEIGHTS]
        mix_w = ["0.10", "0.20", "0.30", "0.40"] if len(all_inputs) == 4 else [str(i + 1) for i in range(len(all_inputs))]
        cmd = [
            PYTHON, str(AVERAGE_SCRIPT),
            "--inputs", *[str(p) for p in all_inputs],
            "--weights", *mix_w,
            "--output", str(CPT_SOUP_OUT),
            "--force",
        ]
        log_msg(f"Building {len(all_inputs)}-way CPT v2 Model Soup ({mix_w}) -> {CPT_SOUP_OUT}...")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and CPT_SOUP_OUT.is_file():
            state["cpt_soup_path"] = str(CPT_SOUP_OUT)
            state["cpt_soup_sha256"] = sha256_file(CPT_SOUP_OUT)
            log_msg(f"Built CPT v2 soup successfully: {CPT_SOUP_OUT} (sha256={state['cpt_soup_sha256'][:16]}...)")
        else:
            log_msg(f"Warning: CPT v2 soup build failed (rc={res.returncode}): {res.stderr.strip()}")


def wait_for_existing_cpt() -> bool:
    live = find_procs(("trainer/train_cublas.py", CPT_TAG))
    if not live:
        return False
    log_msg(f"Detected already-running CPT v2 trainer pids={live}; monitoring until exit...")
    while not STOP_WATCHER:
        if not find_procs(("trainer/train_cublas.py", CPT_TAG)):
            return True
        time.sleep(10)
    return True


def run_cpt_loop(state: dict) -> int:
    ensure_reporter()
    if wait_for_existing_cpt() and STOP_WATCHER:
        return 0

    tier_idx = int(state.get("tier_idx", 0))
    release_override = state.get("release_override")
    frag_retry_step = state.get("frag_retry_step")

    while not STOP_WATCHER:
        if DISABLE_FLAG.exists():
            log_msg(f"Stop flag {DISABLE_FLAG} present before CPT v2 launch; stopping watcher.")
            state["phase"] = "DISABLED"
            save_state(state)
            return 0
        if PAUSE_REQUEST.exists():
            log_msg(f"Pause request {PAUSE_REQUEST} present before CPT v2 launch; stopping watcher.")
            state["phase"] = "PAUSED"
            save_state(state)
            return 0

        others = find_other_trainers()
        if others:
            log_msg(f"Waiting for other trainer process(es) pids={others} to exit before launching CPT v2...")
            time.sleep(POLL_SECONDS)
            continue

        exists, epoch, steps, existing_cfg = cpt_resume_info()
        if exists and epoch >= 1 and steps > 0:
            log_msg(f"CPT v2 already completed (epoch={epoch}, steps={steps}); finalizing artifacts and staying powered on.")
            finalize_cpt_artifacts(state)
            state["phase"] = "COMPLETED"
            state["completed_steps"] = steps
            save_state(state)
            return 0

        if exists and steps > 0 and existing_cfg is not None:
            tier_idx = align_tier_to_existing(existing_cfg, tier_idx)
            tier = LADDER[tier_idx]
            mode_args = ["--from_weight", "none", "--from_resume", "1"]
            log_msg(f"Resuming persisted CPT v2 checkpoint at steps={steps} with tier {tier_idx} ({tier}).")
        else:
            if tier_idx >= len(LADDER):
                log_msg("All 7 CPT v2 fallback tiers exhausted; stopping watcher.")
                state["phase"] = "FAILED"
                state["error"] = "all 7 fallback tiers exhausted"
                save_state(state)
                return 1
            free_root = shutil.disk_usage(RUNTIME).free
            if free_root < MIN_ROOT_FREE_BYTES:
                raise RuntimeError(f"insufficient free space on /: {free_root / 1024**3:.2f} GiB < {MIN_ROOT_FREE_BYTES / 1024**3:.1f} GiB")
            if not STAGE2_FINAL_WEIGHTS.is_file():
                raise FileNotFoundError(f"missing Stage 2 Final weights: {STAGE2_FINAL_WEIGHTS}")
            got_sha = sha256_file(STAGE2_FINAL_WEIGHTS)
            if got_sha != STAGE2_EXPECTED_SHA256:
                raise RuntimeError(f"Stage 2 Final SHA-256 mismatch: {got_sha} != {STAGE2_EXPECTED_SHA256}")
            state["init_weights"] = str(STAGE2_FINAL_WEIGHTS)
            state["init_weights_sha256"] = got_sha
            tier = LADDER[tier_idx]
            mode_args = ["--from_weight", str(STAGE2_FINAL_WEIGHTS), "--from_resume", "0"]
            log_msg(f"Starting fresh CPT v2 from Stage 2 Final ({STAGE2_FINAL_WEIGHTS.name}, sha256={got_sha[:16]}...) with tier {tier_idx}.")

        extra = [*mode_args, *tier_cli_args(tier, release_override)]
        LOGS.mkdir(parents=True, exist_ok=True)
        log_offset = CPT_LOG.stat().st_size if CPT_LOG.is_file() else 0
        banner = (
            f"\n===== [CPT v2 3B Watcher] {time.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"tier={tier['tier']} ckpt={tier['ckpt']} hybrid={tier['hybrid']} "
            f"cache_mib={tier['cache_mib']} lc={tier['lc']} "
            f"release_mib={release_override or tier['release_mib']} resume_steps={steps} =====\n"
        )
        with CPT_LOG.open("a", encoding="utf-8") as lf:
            lf.write(banner)
            lf.flush()
            with open(os.devnull, "rb") as devnull:
                proc = subprocess.Popen(
                    ["bash", str(CPT_RUNNER), *extra],
                    stdin=devnull,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )

        CPT_PID_PATH.write_text(f"{proc.pid}\n", encoding="utf-8")
        state.update(
            phase="RUNNING_CPT_V2",
            tier_idx=tier_idx,
            tier=tier,
            release_override=release_override,
            frag_retry_step=frag_retry_step,
            cpt_pid=proc.pid,
            launch_steps=steps,
        )
        save_state(state)
        log_msg(f"Launched CPT v2 pid={proc.pid} tier={tier['tier']} args={' '.join(extra)}")

        rc = None
        while not STOP_WATCHER:
            rc = proc.poll()
            if rc is not None:
                break
            time.sleep(5)

        if STOP_WATCHER and rc is None:
            log_msg(f"Watcher exiting on signal while CPT v2 pid={proc.pid} remains running safely.")
            return 0

        attempt_text = ""
        if CPT_LOG.is_file():
            with CPT_LOG.open("rb") as lf:
                lf.seek(min(log_offset, CPT_LOG.stat().st_size))
                data = lf.read()
                if len(data) > 524288:
                    data = data[-524288:]
                attempt_text = data.decode("utf-8", errors="replace")

        _, last_paused, last_completed = parse_log_markers(attempt_text)
        _, post_epoch, post_steps, _ = cpt_resume_info()
        log_msg(
            f"CPT v2 pid={proc.pid} exited rc={rc} "
            f"(post_epoch={post_epoch}, post_steps={post_steps}, paused={last_paused}, completed={last_completed})"
        )

        if rc == 0 and last_completed is not None and post_epoch >= 1:
            log_msg(f"CPT v2 COMPLETED cleanly at step={post_steps}! Building CPT v2 soup & staying powered on.")
            finalize_cpt_artifacts(state)
            state.update(phase="COMPLETED", completed_steps=post_steps, last_rc=rc)
            save_state(state)
            return 0

        if rc == 42 or last_paused is not None:
            log_msg(f"CPT v2 PAUSED cleanly at step={last_paused or post_steps}; stopping watcher.")
            state.update(phase="PAUSED", paused_steps=last_paused or post_steps, last_rc=rc)
            save_state(state)
            return 0

        is_oom = bool(OOM_RE.search(attempt_text))
        if not is_oom:
            tail_lines = "\n".join(attempt_text.splitlines()[-30:])
            log_msg(f"CPT v2 exited with non-OOM failure (rc={rc}); stopping watcher.\n--- TAIL ---\n{tail_lines}\n--- END ---")
            state.update(phase="FAILED", last_rc=rc, error=f"non-OOM exit rc={rc}")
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
            log_msg(f"CUDA OOM before first checkpoint on tier {tier['tier']}; advancing to tier {tier_idx} after 10s...")
            time.sleep(10)
            continue

        if tier["ckpt"] == 5 and tier_idx < 2:
            tier_idx += 1
            release_override = None
            state.update(tier_idx=tier_idx, release_override=None, last_oom_step=post_steps, last_rc=rc)
            save_state(state)
            log_msg(f"Mid-run CUDA OOM at steps={post_steps}; resuming with ckpt5 tier {tier_idx} after 10s...")
            time.sleep(10)
            continue

        if frag_retry_step != post_steps:
            base_rel = release_override if release_override is not None else tier["release_mib"]
            release_override = max(14336, base_rel - 1024)
            frag_retry_step = post_steps
            state.update(release_override=release_override, frag_retry_step=frag_retry_step, last_oom_step=post_steps, last_rc=rc)
            save_state(state)
            log_msg(f"Mid-run CUDA OOM at steps={post_steps}; fragmentation retry with release_mib={release_override} after 15s...")
            time.sleep(15)
            continue

        log_msg(f"Repeated mid-run CUDA OOM at steps={post_steps}; preserving CPT v2 checkpoint and stopping watcher.")
        state.update(phase="FAILED", last_rc=rc, error=f"repeated mid-run OOM at step {post_steps}")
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
        print(f"CPT v2 watcher already running (pid={existing}).")
        os.close(lock_fd)
        return 0

    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")
    state = load_state()
    if state.get("phase") == "COMPLETED":
        log_msg("CPT v2 watcher started but state is already COMPLETED; exiting.")
        return 0
    if state.get("phase") in ("FAILED", "PAUSED", "DISABLED"):
        state["phase"] = "PREFLIGHT"
    save_state(state)
    log_msg(f"CPT v2 3B watcher started (pid={os.getpid()}, phase={state['phase']}, poll={POLL_SECONDS}s).")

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
                    log_msg(f"CPT v2 dataset verified: {msg}")
                    state["dataset_verified"] = msg
                    state["phase"] = "RUNNING_CPT_V2"
                    save_state(state)
                    break
                if msg != last_msg:
                    log_msg(f"[PREFLIGHT] {msg}")
                    state["last_check"] = {"code": "WAITING_DATASET", "detail": msg}
                    save_state(state)
                    last_msg = msg
                time.sleep(POLL_SECONDS)

        if STOP_WATCHER:
            return 0

        if state["phase"] == "RUNNING_CPT_V2":
            return run_cpt_loop(state)
        return 0
    except Exception as exc:
        log_msg(f"FATAL CPT v2 watcher error in phase={state.get('phase')}: {exc}")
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


def render_start_cpt_v2_watcher_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
RUNTIME=/root/instinct-runtime
PYTHON="$RUNTIME/venv/bin/python"
WATCHER="$RUNTIME/v3_cpt_v2_3b_watcher.py"
LOCK="$RUNTIME/v3_cpt_v2_3b_watcher.lock"
PIDFILE="$RUNTIME/v3_cpt_v2_3b_watcher.pid"
LOG="$RUNTIME/logs/v3_cpt_v2_3b_watcher.log"

mkdir -p "$RUNTIME/logs"

if [ "${1:-}" = "--status" ]; then
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    echo "pidfile: $pid"
    ps -fp "$pid" || echo "(not running)"
  else
    echo "pidfile: (none)"
  fi
  if [ -f "$RUNTIME/v3_cpt_v2_3b_watcher_state.json" ]; then
    cat "$RUNTIME/v3_cpt_v2_3b_watcher_state.json"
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
  echo "Started CPT v2 3B watcher (pid=$(cat "$PIDFILE" 2>/dev/null || echo $!))"
else
  echo "CPT v2 3B watcher already running (pid=$(cat "$PIDFILE" 2>/dev/null || echo unknown))"
fi
'''


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--dry-run", action="store_true", help="Write preview scripts to tmp/cpt_v2_preview and py_compile")
    p.add_argument("--stage-only", action="store_true", help="Upload scripts & verify syntax without starting watcher")
    p.add_argument("--arm", action="store_true", help="Upload scripts AND start detached CPT v2 watcher")
    args = p.parse_args()

    if not (args.dry_run or args.stage_only or args.arm):
        args.dry_run = True

    scripts_map = {
        "run_v3_cpt_v2_3b.sh": (render_run_cpt_v2_sh().encode("utf-8"), "0755"),
        "v3_cpt_v2_status_reporter.py": (render_cpt_v2_status_reporter_py().encode("utf-8"), "0755"),
        "v3_cpt_v2_3b_watcher.py": (render_cpt_v2_watcher_py().encode("utf-8"), "0755"),
        "start_v3_cpt_v2_watcher.sh": (render_start_cpt_v2_watcher_sh().encode("utf-8"), "0755"),
    }

    preview_dir = ROOT / "tmp/cpt_v2_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, (payload, _) in scripts_map.items():
        fp = preview_dir / name
        fp.write_bytes(payload)
        if name.endswith(".py"):
            py_compile.compile(str(fp), doraise=True)
    print(f"[cpt-v2] locally compiled & verified {len(scripts_map)} scripts under {preview_dir}", flush=True)

    if args.dry_run:
        return 0

    for name, (payload, mode) in scripts_map.items():
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", payload, mode=mode)
    print("[cpt-v2] all runtime scripts uploaded & SHA-256 verified.", flush=True)

    preflight = (
        "set -euo pipefail\n"
        "PY=/root/instinct-runtime/venv/bin/python\n"
        "$PY -m py_compile /root/instinct-runtime/v3_cpt_v2_3b_watcher.py "
        "/root/instinct-runtime/v3_cpt_v2_status_reporter.py\n"
        "bash -n /root/instinct-runtime/run_v3_cpt_v2_3b.sh\n"
        "bash -n /root/instinct-runtime/start_v3_cpt_v2_watcher.sh\n"
        "echo PREFLIGHT_OK\n"
    )
    print(ssh_exec_bash_b64(args.host, args.port, preflight), flush=True)

    if args.arm:
        arm_out = ssh_exec(args.host, args.port, "/root/instinct-runtime/start_v3_cpt_v2_watcher.sh")
        print(f"[cpt-v2] {arm_out.strip()}", flush=True)
        check_script = (
            "set -euo pipefail\n"
            "sleep 3\n"
            "/root/instinct-runtime/start_v3_cpt_v2_watcher.sh --status\n"
            "echo '--- WATCHER LOG ---'\n"
            "tail -n 12 /root/instinct-runtime/logs/v3_cpt_v2_3b_watcher.log || true\n"
        )
        print(ssh_exec_bash_b64(args.host, args.port, check_script), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

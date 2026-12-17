#!/usr/bin/env python3
"""Stage and arm the automatic Stage 2 Decay -> Stage 2.5 3.0B CPT handoff on AutoDL.

Safety invariants:
- Uses pure Python subprocess SSH with base64-encoded UTF-8 LF transfers (never passes
  complex quotes/pipes through PowerShell 5.1).
- NEVER sends signals to, pauses, or modifies files read by the live Stage 2 Decay
  process (`pretrain_v3_wsd_decay_16k_v2`).
- Stages updated trainer files (`optim.py`, `training_profile.py`, `train_cublas.py`)
  into `/root/instinct-runtime/cpt_staging/` with SHA-256 pre/post verification and
  ONLY applies them inside the detached watcher AFTER Stage 2 passes all 6 completion
  checks.
- NEVER invokes system shutdown/poweroff on AutoDL; stays safely powered on after CPT.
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

PATCH_FILES = [
    ("model/dense_cublas/optim.py", "optim.py"),
    ("model/dense_cublas/training_profile.py", "training_profile.py"),
    ("trainer/train_cublas.py", "train_cublas.py"),
]


def _lf_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    return raw.replace(b"\r\n", b"\n")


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
    res = subprocess.run([*_ssh_base(host, port), cmd], capture_output=True, text=True)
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
    # 1. Ensure parent dir exists
    parent = remote_path.rsplit("/", 1)[0]
    ssh_exec(host, port, f"mkdir -p {parent}")
    # 2. Stream raw content directly to .tmp via stdin (no command-line size limit, no stdin conflict)
    res = subprocess.run(
        [*_ssh_base(host, port), f"cat > {tmp_path}"],
        input=content,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed streaming {remote_path} (rc={res.returncode}): {res.stderr.decode('utf-8', errors='replace')}"
        )
    # 3. Atomically chmod, verify exact SHA-256, and mv into place via base64-encoded bash script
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


def render_apply_cpt_patch_py() -> str:
    return r'''#!/usr/bin/env python3
"""Atomically apply staged Stage 2.5 CPT dense_cublas patches with SHA-256 verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile

STAGING_DIR = Path(__file__).resolve().parent
PATCHES_DIR = STAGING_DIR / "patches"
MANIFEST_PATH = STAGING_DIR / "manifest.json"
DEFAULT_TARGET = Path("/root/autodl-tmp")
DEFAULT_BACKUP = STAGING_DIR / "backup"
DEFAULT_CONFIG_16K = Path("/root/instinct-runtime/config_instinct_v3_16k.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = dst.stat().st_mode if dst.exists() else 0o644
    fd, tmp_name = tempfile.mkstemp(prefix=dst.name + ".", suffix=".tmp", dir=dst.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_f, src.open("rb") as in_f:
            shutil.copyfileobj(in_f, out_f, 1024 * 1024)
            out_f.flush()
            os.fsync(out_f.fileno())
        os.chmod(tmp, mode & 0o777)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def clear_pyc(target: Path) -> None:
    cache_dir = target.parent / "__pycache__"
    if not cache_dir.is_dir():
        return
    stem = target.stem + "."
    for item in cache_dir.iterdir():
        if item.name.startswith(stem) and item.suffix == ".pyc":
            try:
                item.unlink()
            except OSError:
                pass


def validate_cpt_and_sft(target_root: Path, config_16k: Path) -> None:
    code = r"""
import math, sys
root, cfg_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
from model.dense_cublas import training_profile as tp
from model.dense_cublas.optim import scheduled_lr
from trainer.train_cublas import parser, read_config

assert "v2_mxfp8_16k" in tp.PROFILES
assert "v3_mxfp8_sft_16k" in tp.PROFILES

# Verify dimensionless warmup_ratio & init_ratio on sqrt + cosine (including min_ratio=0.10 guard)
assert math.isclose(scheduled_lr(0, 1000, 7e-5, 'sqrt', 0.02, warmup_ratio=0.03, init_ratio=0.05), 7e-5 * 0.05, rel_tol=1e-6)
assert math.isclose(scheduled_lr(30, 1000, 7e-5, 'sqrt', 0.02, warmup_ratio=0.03, init_ratio=0.05), 7e-5, rel_tol=1e-6)
assert math.isclose(scheduled_lr(1000, 1000, 7e-5, 'sqrt', 0.02, warmup_ratio=0.03, init_ratio=0.05), 7e-5 * 0.02, rel_tol=1e-6)
assert math.isclose(scheduled_lr(0, 1000, 3.5e-5, 'cosine', 0.10, warmup_ratio=0.03, init_ratio=0.10), 3.5e-6, rel_tol=1e-6)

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
        "--config_path", cfg_path,
        "--train_type", "pretrain",
        "--dtype", "bfloat16", "--param_dtype", "bf16",
        "--fp8", "1", "--fp8_filter", "auto",
        "--compute_profile", "v2_mxfp8_16k",
        "--fused_ops", "--loss_chunk_size", str(lc),
        "--attention_backend", "cudnn",
        "--optimizer", "muon", "--muon_mantissa", "1",
        "--muon_momentum_dtype", "fp32", "--muon_gemm_backend", "cublas",
        "--adam_beta2", "0.95", "--z_loss_coef", "1e-4", "--weight_decay", "0.05",
        "--use_grad_checkpoint", str(ckpt),
        "--allocator_backend", "async",
        "--batch_size", "1", "--max_seq_len", "16384",
        "--sequence_buckets", "16384", "--accumulation_steps", "6",
        "--learning_rate", "7e-5", "--lr_schedule", "sqrt",
        "--lr_warmup_ratio", "0.03", "--lr_init_ratio", "0.05", "--lr_min_ratio", "0.02",
        "--milestone_dir", "/root/autodl-tmp/cpt_algo_3b_soup",
        "--milestone_fracs", "0.85,0.90,0.95",
        "--packing", "--packed_attention",
    ]
    if h is not None:
        argv += ["--ckpt5_hybrid_layers", str(h)]
    if cache is not None:
        argv += ["--selective_cache_mib", str(cache)]
    args = parser().parse_args(argv)
    cfg = read_config(args)
    assert cfg["use_grad_checkpoint"] == ckpt
    assert cfg["max_position_embeddings"] == 16384
    assert cfg["rope_theta"] == 1000000.0
    assert args.lr_warmup_ratio == 0.03
    assert args.lr_init_ratio == 0.05
    assert args.milestone_fracs == "0.85,0.90,0.95"

assert "torch" not in sys.modules
print("CPT_PATCH_VALIDATION_OK: 7/7 CPT ladder tiers + warmup + milestones + v3_mxfp8_sft_16k passed (no torch)")
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run(
        [sys.executable, "-c", code, str(target_root), str(config_16k)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"CPT patch validation failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    print(res.stdout.strip(), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target-root", default=str(DEFAULT_TARGET))
    p.add_argument("--backup-dir", default=str(DEFAULT_BACKUP))
    p.add_argument("--config-16k", default=str(DEFAULT_CONFIG_16K))
    p.add_argument("--validate-ladder", action="store_true")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args(argv)

    target_root = Path(args.target_root).resolve()
    backup_dir = Path(args.backup_dir).resolve()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    statuses = {}
    for rel, info in manifest["files"].items():
        dst = target_root / rel
        patch_src = PATCHES_DIR / info["patch_file"]
        if not dst.is_file():
            raise FileNotFoundError(f"target file missing: {dst}")
        if not patch_src.is_file():
            raise FileNotFoundError(f"staged patch missing: {patch_src}")
        patch_hash = sha256_file(patch_src)
        if patch_hash != info["post_sha256"]:
            raise RuntimeError(f"staged patch corrupted for {rel}: {patch_hash} != {info['post_sha256']}")
        cur_hash = sha256_file(dst)
        if cur_hash == info["pre_sha256"]:
            statuses[rel] = "needs_patch"
        elif cur_hash == info["post_sha256"]:
            statuses[rel] = "already_patched"
        else:
            raise RuntimeError(
                f"unexpected SHA-256 on {dst}: {cur_hash} "
                f"(expected pre={info['pre_sha256']} or post={info['post_sha256']})"
            )

    if args.check_only:
        print(json.dumps({"target_root": str(target_root), "statuses": statuses}, indent=2, sort_keys=True))
        return 0

    applied = []
    for rel, state in statuses.items():
        dst = target_root / rel
        if state == "needs_patch":
            info = manifest["files"][rel]
            bkp = backup_dir / rel
            if not bkp.exists():
                atomic_copy(dst, bkp)
            atomic_copy(PATCHES_DIR / info["patch_file"], dst)
            if sha256_file(dst) != info["post_sha256"]:
                raise RuntimeError(f"post-write SHA-256 mismatch on {dst}")
            clear_pyc(dst)
            applied.append(rel)
        py_compile.compile(str(dst), doraise=True)

    print(json.dumps({"target_root": str(target_root), "applied": applied, "statuses": statuses}, sort_keys=True), flush=True)
    if args.validate_ladder:
        validate_cpt_and_sft(target_root, Path(args.config_16k).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_run_cpt_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then unset CUDA_VISIBLE_DEVICES; fi
cd /root/autodl-tmp
mkdir -p /root/instinct-runtime/logs /dev/shm/instinct_xz_cpt_3b /root/autodl-tmp/cpt_algo_3b_soup

eval "$(/root/instinct-runtime/venv/bin/python -c '
import json, shlex
env = json.load(open("/root/instinct-runtime/runtime_environment.json"))
for k, v in env.items():
    print(f"export {k}={shlex.quote(str(v))}")
')"

# Caller (v3_cpt_algo_3b_watcher.py) passes --from_weight / --from_resume + OOM ladder args via "$@"
exec /root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py \
  --config_path /root/instinct-runtime/config_instinct_v3_16k.json \
  --tokenizer_path ./model_v3 \
  --train_type pretrain \
  --data_path /root/autodl-tmp/dataset/pretrain_v3_cpt_algo_3b_xz \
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
  --xz_cache_dir /dev/shm/instinct_xz_cpt_3b --xz_prefetch_shards 2 \
  --save_weight pretrain_v3_cpt_algo_3b \
  --milestone_dir /root/autodl-tmp/cpt_algo_3b_soup --milestone_fracs 0.85,0.90,0.95 \
  --log_interval 12 --save_interval 3000 \
  "$@"
'''


def render_cpt_status_reporter_py() -> str:
    return r'''#!/usr/bin/env python3
"""Lightweight status publisher for Instinct V3 Stage 2.5 3.0B Algorithmic CPT."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time

RUNTIME = Path("/root/instinct-runtime")
LOG_PATH = RUNTIME / "logs/v3_cpt_algo_3b.log"
STATUS_PATH = RUNTIME / "logs/v3_cpt_algo_3b.status.json"
MANIFEST_PATH = Path("/root/autodl-tmp/dataset/pretrain_v3_cpt_algo_3b_xz/manifest.json")
RESUME_PATH = "/root/autodl-tmp/checkpoints/pretrain_v3_cpt_algo_3b_1536_resume.npz"

WEIGHT_TAG = "pretrain_v3_cpt_algo_3b"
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
            if "trainer/train_cublas.py" not in cmdline or WEIGHT_TAG not in cmdline:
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
        "target": "instinct_v3_1b_dense_cpt_algo_3b",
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


def render_cpt_watcher_py() -> str:
    return r'''#!/usr/bin/env python3
"""Detached Stage 2 Decay -> Stage 2.5 3.0B Algo CPT automatic handoff watcher.

Safety invariants:
- Never interrupts, signals, or touches the live Stage 2 Decay trainer (`pretrain_v3_wsd_decay_16k_v2`).
- Never patches `/root/autodl-tmp/` until Stage 2 passes all 6 completion checks.
- Archives Stage 2 final weights (`stage2_final/`) + verifies SHA-256 before freeing `/` overlay.
- Builds 4-way recency-weighted Stage 2 Model Soup (`0.10/0.20/0.30/0.40`) if 85/90/95%
  soup snapshots exist, falling back cleanly to archived Stage 2 final weights otherwise.
- Never overwrites an existing CPT resume checkpoint with `steps > 0` (automatically switches
  from `--from_weight <init> --from_resume 0` to `--from_weight none --from_resume 1`).
- Never calls system power-off commands; after CPT finishes, automatically builds the 4-way
  CPT soup (`cpt_algo_3b_soup/instinct_v3_cpt_algo_3b_soup_w4.npz`) and stays powered on.
- Creating `/root/instinct-runtime/.disable_cpt_autostart` inhibits transition/launch.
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
CKPT_DIR = RUNTIME / "checkpoints"
OUT_DIR = RUNTIME / "out"

LOCK_PATH = RUNTIME / "v3_cpt_algo_3b_watcher.lock"
PID_PATH = RUNTIME / "v3_cpt_algo_3b_watcher.pid"
STATE_PATH = RUNTIME / "v3_cpt_algo_3b_watcher_state.json"
WATCHER_LOG = LOGS / "v3_cpt_algo_3b_watcher.log"
DISABLE_FLAG = RUNTIME / ".disable_cpt_autostart"
PAUSE_REQUEST = CKPT_DIR / ".pause_request"

STAGE2_TAG = "pretrain_v3_wsd_decay_16k_v2"
STAGE2_LOG = LOGS / "v3_decay_16k_v2.log"
STAGE2_RESUME = CKPT_DIR / "pretrain_v3_wsd_decay_16k_v2_1536_resume.npz"
STAGE2_WEIGHTS = OUT_DIR / "pretrain_v3_wsd_decay_16k_v2_1536.npz"
STAGE2_ARCHIVE_DIR = REPO / "stage2_final"
STAGE2_ARCHIVE_WEIGHTS = STAGE2_ARCHIVE_DIR / STAGE2_WEIGHTS.name
STAGE2_SHA_JSON = STAGE2_ARCHIVE_DIR / "SHA256SUMS.json"
STAGE2_SOUP_DIR = REPO / "stage2_soup"
STAGE2_SOUP_MANIFEST = STAGE2_SOUP_DIR / "soup_manifest.json"
STAGE2_SOUP_OUT = STAGE2_SOUP_DIR / "instinct_v3_stage2_soup_w4.npz"
STAGE2_DATASET = REPO / "dataset/pretrain_v3_wsd_decay_16k_v2_xz"

CPT_TAG = "pretrain_v3_cpt_algo_3b"
CPT_LOG = LOGS / "v3_cpt_algo_3b.log"
CPT_RESUME = CKPT_DIR / "pretrain_v3_cpt_algo_3b_1536_resume.npz"
CPT_WEIGHTS = OUT_DIR / "pretrain_v3_cpt_algo_3b_1536.npz"
CPT_PID_PATH = RUNTIME / "v3_cpt_algo_3b.pid"
CPT_REPORTER = RUNTIME / "v3_cpt_status_reporter.py"
CPT_REPORTER_PID = RUNTIME / "v3_cpt_reporter.pid"
CPT_DATASET = REPO / "dataset/pretrain_v3_cpt_algo_3b_xz"
CPT_RUNNER = RUNTIME / "run_v3_cpt_algo_3b.sh"
CPT_SOUP_DIR = REPO / "cpt_algo_3b_soup"
CPT_SOUP_OUT = CPT_SOUP_DIR / "instinct_v3_cpt_algo_3b_soup_w4.npz"
CPT_FINAL_DIR = REPO / "cpt_algo_3b_final"
CPT_FINAL_WEIGHTS = CPT_FINAL_DIR / CPT_WEIGHTS.name
CPT_FINAL_SHA = CPT_FINAL_DIR / "SHA256SUMS.json"
APPLY_PATCH = RUNTIME / "cpt_staging/apply_cpt_patch.py"
AVERAGE_SCRIPT = RUNTIME / "average_cublas_checkpoints.py"

POLL_SECONDS = 30
HEARTBEAT_SECONDS = 1800
MIN_ROOT_FREE_BYTES = 18 * 1024**3
PRUNE_STAGE2_XZ_THRESHOLD_BYTES = 18 * 1024**3
COPY_CHUNK = 16 * 1024**2

# 7-tier OOM fallback ladder (B=1, seq=16384, accum=6, RTX 5090 32,607 MiB).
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
    log_msg(f"Received signal {signum}; CPT watcher exiting cleanly without affecting any running trainer.")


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
    return {"phase": "WAITING_STAGE2", "tier_idx": 0}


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


def read_tail(path: Path, max_bytes: int = 262144) -> str:
    if not path.is_file():
        return ""
    sz = path.stat().st_size
    with path.open("rb") as f:
        if sz > max_bytes:
            f.seek(sz - max_bytes)
        return f.read().decode("utf-8", errors="replace")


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


def has_tmp_files(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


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


def check_cpt_dataset_ready() -> tuple[bool, str]:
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


def check_stage2_ready() -> tuple[str, str, int | None]:
    if DISABLE_FLAG.exists():
        return "DISABLED", f"disabled by {DISABLE_FLAG}", None

    if STAGE2_SHA_JSON.is_file() and STAGE2_ARCHIVE_WEIGHTS.is_file():
        if not find_procs(("trainer/train_cublas.py", STAGE2_TAG)):
            return "ALREADY_ARCHIVED", "stage2_final archive already present", None

    live = find_procs(("trainer/train_cublas.py", STAGE2_TAG))
    if live:
        last_m, _, _ = parse_log_markers(read_tail(STAGE2_LOG, 32768))
        return "RUNNING", f"Stage 2 Decay active pids={live} step={last_m}", None

    if PAUSE_REQUEST.exists():
        return "PAUSE_MARKER", f"{PAUSE_REQUEST} present", None

    tmps = has_tmp_files(CKPT_DIR) + has_tmp_files(OUT_DIR)
    if tmps:
        return "TMP_FILES", f"pending .tmp checkpoint writes: {tmps}", None

    last_metric, last_paused, last_completed = parse_log_markers(read_tail(STAGE2_LOG))
    if last_completed is None:
        if last_paused is not None:
            return "PAUSED", f"Stage 2 paused at step={last_paused}; waiting for completion", None
        return "STOPPED_INCOMPLETE", f"Stage 2 absent without completion marker (last_metric={last_metric})", None

    if last_paused is not None and last_paused >= last_completed:
        return "PAUSED", f"Stage 2 paused at step={last_paused} (>= completed={last_completed})", None
    if last_metric is not None and last_completed < last_metric:
        return "STOPPED_INCOMPLETE", f"completed={last_completed} < last_metric={last_metric}", None

    if not STAGE2_RESUME.is_file() or not STAGE2_WEIGHTS.is_file():
        return "MISSING_CKPT", "Stage 2 final resume or weights file missing", None

    try:
        rmeta, rnames = read_npz_meta(STAGE2_RESUME)
        wmeta, _ = read_npz_meta(STAGE2_WEIGHTS)
    except Exception as exc:
        return "BAD_ZIP", f"could not read Stage 2 archive metadata: {exc}", None

    rprog = rmeta.get("progress") or {}
    wprog = wmeta.get("progress") or {}
    opt = (rmeta.get("optimizers") or {}).get("model") or {}
    grads = [n for n in rnames if n.startswith("gradient/")]

    if int(rprog.get("epoch", 0)) < 1:
        return "EPOCH_INCOMPLETE", f"resume epoch={rprog.get('epoch')} (< 1), step={rprog.get('steps')}", None
    if int(rprog.get("steps", -1)) != last_completed:
        return "STEP_MISMATCH", f"resume steps={rprog.get('steps')} != log completed={last_completed}", None
    if int(wprog.get("steps", -1)) != last_completed:
        return "WEIGHT_STEP_MISMATCH", f"weights steps={wprog.get('steps')} != log completed={last_completed}", None
    if int(opt.get("accumulated", -1)) != 0 or opt.get("present") or grads:
        return (
            "PENDING_GRADS",
            f"accumulated={opt.get('accumulated')}, present={len(opt.get('present') or [])}, grads={len(grads)}",
            None,
        )

    # Ensure previous Stage 2 watcher is not mid-restart
    time.sleep(2)
    if find_procs(("trainer/train_cublas.py", STAGE2_TAG)):
        return "RUNNING", "Stage 2 restarted during verification window", None

    return "READY", f"verified Stage 2 Decay completion at step={last_completed} epoch={rprog.get('epoch')}", last_completed


def archive_stage2_and_build_soup(state: dict) -> Path:
    # 1. Verify or create weights-only archive under /root/autodl-tmp/stage2_final/
    need_copy = True
    if STAGE2_SHA_JSON.is_file() and STAGE2_ARCHIVE_WEIGHTS.is_file():
        try:
            rec = json.loads(STAGE2_SHA_JSON.read_text(encoding="utf-8"))
            info = (rec.get("files") or {}).get(STAGE2_ARCHIVE_WEIGHTS.name)
            if info and STAGE2_ARCHIVE_WEIGHTS.stat().st_size == info.get("bytes") and sha256_file(STAGE2_ARCHIVE_WEIGHTS) == info.get("sha256"):
                need_copy = False
                log_msg("Stage 2 final weights archive already verified; skipping copy.")
        except Exception:
            need_copy = True

    if need_copy:
        if not STAGE2_WEIGHTS.is_file():
            raise FileNotFoundError(f"Stage 2 final weights missing: {STAGE2_WEIGHTS}")
        STAGE2_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        info = verified_copy(STAGE2_WEIGHTS, STAGE2_ARCHIVE_WEIGHTS)
        manifest = {
            "archived_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "files": {STAGE2_ARCHIVE_WEIGHTS.name: info},
        }
        atomic_write_json(STAGE2_SHA_JSON, manifest)
        log_msg(f"Archived Stage 2 final weights -> {STAGE2_ARCHIVE_WEIGHTS} ({info['bytes']:,} B, sha256={info['sha256'][:16]}...)")

    # 2. Free / overlay by removing archived Stage 2 weights + dead end-of-decay resume.npz
    for old in (STAGE2_WEIGHTS, STAGE2_RESUME):
        if old.is_file():
            old.unlink()
            log_msg(f"Freed root overlay checkpoint: {old}")

    # 3. Build 4-way recency-weighted Stage 2 soup if late-Decay snapshots exist
    soup_inputs: list[Path] = []
    if STAGE2_SOUP_MANIFEST.is_file():
        try:
            sm = json.loads(STAGE2_SOUP_MANIFEST.read_text(encoding="utf-8"))
            snaps = sm.get("snapshots") or {}
            for m_key in ("85", "90", "95"):
                entry = snaps.get(m_key)
                if entry and entry.get("path"):
                    sp = Path(entry["path"])
                    if sp.is_file():
                        read_npz_meta(sp)
                        soup_inputs.append(sp)
        except Exception as exc:
            log_msg(f"Warning inspecting Stage 2 soup_manifest.json ({exc}); will use available snapshots.")

    init_weights = STAGE2_ARCHIVE_WEIGHTS
    if soup_inputs:
        all_inputs = [*soup_inputs, STAGE2_ARCHIVE_WEIGHTS]
        if len(all_inputs) == 4:
            mix_w = ["0.10", "0.20", "0.30", "0.40"]
        else:
            mix_w = [str(i + 1) for i in range(len(all_inputs))]
        cmd = [
            PYTHON, str(AVERAGE_SCRIPT),
            "--inputs", *[str(p) for p in all_inputs],
            "--weights", *mix_w,
            "--output", str(STAGE2_SOUP_OUT),
            "--force",
        ]
        log_msg(f"Building {len(all_inputs)}-way Stage 2 Model Soup ({mix_w}) -> {STAGE2_SOUP_OUT}...")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and STAGE2_SOUP_OUT.is_file():
            read_npz_meta(STAGE2_SOUP_OUT)
            init_weights = STAGE2_SOUP_OUT
            log_msg(f"Built Stage 2 soup successfully: {STAGE2_SOUP_OUT} ({STAGE2_SOUP_OUT.stat().st_size / 1024**3:.2f} GiB)")
        else:
            log_msg(f"Warning: Stage 2 soup averaging failed (rc={res.returncode}: {res.stderr.strip()}); falling back to {STAGE2_ARCHIVE_WEIGHTS}")
    else:
        log_msg(f"No 85/90/95% Stage 2 soup snapshots found; initializing CPT from archived final weights {STAGE2_ARCHIVE_WEIGHTS}.")

    # 4. Ensure ample headroom on /root/autodl-tmp for CPT milestones (3 x 2.15 GiB) + CPT soup (2.15 GiB)
    free_tmp = shutil.disk_usage(REPO).free
    if free_tmp < PRUNE_STAGE2_XZ_THRESHOLD_BYTES and STAGE2_DATASET.is_dir():
        log_msg(
            f"/root/autodl-tmp free={free_tmp / 1024**3:.2f} GiB < {PRUNE_STAGE2_XZ_THRESHOLD_BYTES / 1024**3:.1f} GiB; "
            f"pruning consumed Stage 2 XZ shards {STAGE2_DATASET} (archived locally on workstation)..."
        )
        shutil.rmtree(STAGE2_DATASET, ignore_errors=True)
    log_msg(
        f"Post-archive disk free: /={shutil.disk_usage(RUNTIME).free / 1024**3:.2f} GiB, "
        f"/root/autodl-tmp={shutil.disk_usage(REPO).free / 1024**3:.2f} GiB"
    )
    state["init_weights"] = str(init_weights)
    state["init_weights_sha256"] = sha256_file(init_weights)
    return init_weights


def apply_code_patch() -> None:
    log_msg("Applying staged CPT dense_cublas patch and validating all 7 ladder tiers + warmup + milestones...")
    res = subprocess.run(
        [PYTHON, str(APPLY_PATCH), "--validate-ladder"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.stdout.strip():
        log_msg(f"[apply_cpt_patch] {res.stdout.strip()}")
    if res.returncode != 0:
        raise RuntimeError(f"apply_cpt_patch.py failed (rc={res.returncode}): {res.stderr.strip()}")


def ensure_cpt_reporter() -> None:
    existing = find_procs(("v3_cpt_status_reporter.py",))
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
    log_msg(f"Started v3_cpt_status_reporter.py (pid={proc.pid})")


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
        log_msg(f"Warning: CPT final weights missing at {CPT_WEIGHTS}; skipping post-CPT archival/soup.")
        return
    CPT_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    info = verified_copy(CPT_WEIGHTS, CPT_FINAL_WEIGHTS)
    atomic_write_json(CPT_FINAL_SHA, {"archived_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {CPT_FINAL_WEIGHTS.name: info}})
    log_msg(f"Archived CPT final weights -> {CPT_FINAL_WEIGHTS} ({info['bytes']:,} B, sha256={info['sha256'][:16]}...)")

    # Build 4-way CPT Model Soup from milestone snapshots (p0850, p0900, p0950) + final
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
        log_msg(f"Building {len(all_inputs)}-way CPT Model Soup ({mix_w}) -> {CPT_SOUP_OUT}...")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and CPT_SOUP_OUT.is_file():
            state["cpt_soup_path"] = str(CPT_SOUP_OUT)
            state["cpt_soup_sha256"] = sha256_file(CPT_SOUP_OUT)
            log_msg(f"Built CPT soup successfully: {CPT_SOUP_OUT} (sha256={state['cpt_soup_sha256'][:16]}...)")
        else:
            log_msg(f"Warning: CPT soup build failed (rc={res.returncode}): {res.stderr.strip()}")


def wait_for_existing_cpt() -> bool:
    live = find_procs(("trainer/train_cublas.py", CPT_TAG))
    if not live:
        return False
    log_msg(f"Detected already-running CPT trainer pids={live}; monitoring until exit...")
    while not STOP_WATCHER:
        if not find_procs(("trainer/train_cublas.py", CPT_TAG)):
            return True
        time.sleep(10)
    return True


def run_cpt_loop(state: dict) -> int:
    ensure_cpt_reporter()
    if wait_for_existing_cpt() and STOP_WATCHER:
        return 0

    tier_idx = int(state.get("tier_idx", 0))
    release_override = state.get("release_override")
    frag_retry_step = state.get("frag_retry_step")
    init_weights = Path(state.get("init_weights") or STAGE2_SOUP_OUT)
    if not init_weights.is_file():
        init_weights = STAGE2_ARCHIVE_WEIGHTS

    while not STOP_WATCHER:
        if DISABLE_FLAG.exists():
            log_msg(f"Stop flag {DISABLE_FLAG} present before CPT launch; stopping watcher.")
            state["phase"] = "DISABLED"
            save_state(state)
            return 0
        if PAUSE_REQUEST.exists():
            log_msg(f"Pause request {PAUSE_REQUEST} present before CPT launch; stopping watcher.")
            state["phase"] = "PAUSED"
            save_state(state)
            return 0

        exists, epoch, steps, existing_cfg = cpt_resume_info()
        if exists and epoch >= 1 and steps > 0:
            log_msg(f"CPT already completed (epoch={epoch}, steps={steps}); finalizing artifacts and staying powered on.")
            finalize_cpt_artifacts(state)
            state["phase"] = "COMPLETED"
            state["completed_steps"] = steps
            save_state(state)
            return 0

        if exists and steps > 0 and existing_cfg is not None:
            tier_idx = align_tier_to_existing(existing_cfg, tier_idx)
            tier = LADDER[tier_idx]
            mode_args = ["--from_weight", "none", "--from_resume", "1"]
            log_msg(f"Resuming persisted CPT checkpoint at steps={steps} with tier {tier_idx} ({tier}).")
        else:
            if tier_idx >= len(LADDER):
                log_msg("All 7 CPT fallback tiers exhausted; stopping watcher.")
                state["phase"] = "FAILED"
                state["error"] = "all 7 fallback tiers exhausted"
                save_state(state)
                return 1
            free_root = shutil.disk_usage(RUNTIME).free
            if free_root < MIN_ROOT_FREE_BYTES:
                raise RuntimeError(f"insufficient free space on /: {free_root / 1024**3:.2f} GiB < {MIN_ROOT_FREE_BYTES / 1024**3:.1f} GiB")
            tier = LADDER[tier_idx]
            mode_args = ["--from_weight", str(init_weights), "--from_resume", "0"]
            log_msg(f"Starting fresh CPT from {init_weights.name} with tier {tier_idx} ({tier}).")

        extra = [*mode_args, *tier_cli_args(tier, release_override)]
        LOGS.mkdir(parents=True, exist_ok=True)
        log_offset = CPT_LOG.stat().st_size if CPT_LOG.is_file() else 0
        banner = (
            f"\n===== [CPT Algo 3B Watcher] {time.strftime('%Y-%m-%d %H:%M:%S')} | "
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
            phase="RUNNING_CPT",
            tier_idx=tier_idx,
            tier=tier,
            release_override=release_override,
            frag_retry_step=frag_retry_step,
            cpt_pid=proc.pid,
            launch_steps=steps,
        )
        save_state(state)
        log_msg(f"Launched CPT pid={proc.pid} tier={tier['tier']} args={' '.join(extra)}")

        rc = None
        while not STOP_WATCHER:
            rc = proc.poll()
            if rc is not None:
                break
            time.sleep(5)

        if STOP_WATCHER and rc is None:
            log_msg(f"Watcher exiting on signal while CPT pid={proc.pid} remains running safely.")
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
            f"CPT pid={proc.pid} exited rc={rc} "
            f"(post_epoch={post_epoch}, post_steps={post_steps}, paused={last_paused}, completed={last_completed})"
        )

        if rc == 0 and last_completed is not None and post_epoch >= 1:
            log_msg(f"CPT COMPLETED cleanly at step={post_steps}! Building CPT soup & staying powered on.")
            finalize_cpt_artifacts(state)
            state.update(phase="COMPLETED", completed_steps=post_steps, last_rc=rc)
            save_state(state)
            return 0

        if rc == 42 or last_paused is not None:
            log_msg(f"CPT PAUSED cleanly at step={last_paused or post_steps}; stopping watcher.")
            state.update(phase="PAUSED", paused_steps=last_paused or post_steps, last_rc=rc)
            save_state(state)
            return 0

        is_oom = bool(OOM_RE.search(attempt_text))
        if not is_oom:
            tail_lines = "\n".join(attempt_text.splitlines()[-30:])
            log_msg(f"CPT exited with non-OOM failure (rc={rc}); stopping watcher.\n--- TAIL ---\n{tail_lines}\n--- END ---")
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

        log_msg(f"Repeated mid-run CUDA OOM at steps={post_steps}; preserving CPT checkpoint and stopping watcher.")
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
        print(f"CPT watcher already running (pid={existing}).")
        os.close(lock_fd)
        return 0

    PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")
    state = load_state()
    if state.get("phase") == "COMPLETED":
        log_msg("CPT watcher started but state is already COMPLETED; exiting.")
        return 0
    if state.get("phase") in ("FAILED", "PAUSED", "DISABLED"):
        state["phase"] = "PATCHING_CODE" if STAGE2_SHA_JSON.is_file() else "WAITING_STAGE2"
    save_state(state)
    log_msg(f"CPT Algo 3B watcher started (pid={os.getpid()}, phase={state['phase']}, poll={POLL_SECONDS}s).")

    last_code = None
    last_hb = 0.0
    try:
        if state["phase"] == "WAITING_STAGE2":
            while not STOP_WATCHER:
                code, detail, completed_step = check_stage2_ready()
                now = time.time()
                if code in ("READY", "ALREADY_ARCHIVED"):
                    log_msg(f"Stage 2 Decay gate passed ({code}): {detail}")
                    if code == "READY":
                        log_msg("Waiting for Stage 2 status reporter and Stage 2 watcher to finish cleanly...")
                        time.sleep(15)
                        for _ in range(12):
                            if not find_procs(("v3_stage2_watcher.py",)):
                                break
                            time.sleep(5)
                    state["phase"] = "WAITING_DATASET"
                    if completed_step is not None:
                        state["stage2_completed_steps"] = completed_step
                    save_state(state)
                    break
                if code != last_code or (now - last_hb) >= HEARTBEAT_SECONDS:
                    log_msg(f"[WAITING_STAGE2] {code}: {detail}")
                    state["last_check"] = {"code": code, "detail": detail}
                    save_state(state)
                    last_code = code
                    last_hb = now
                time.sleep(POLL_SECONDS)

        if STOP_WATCHER:
            return 0

        if state["phase"] == "WAITING_DATASET":
            last_ds_msg = None
            while not STOP_WATCHER:
                if DISABLE_FLAG.exists():
                    state["phase"] = "DISABLED"
                    save_state(state)
                    return 0
                ok, msg = check_cpt_dataset_ready()
                if ok:
                    log_msg(f"CPT dataset verified: {msg}")
                    state["dataset_verified"] = msg
                    state["phase"] = "ARCHIVING_STAGE2"
                    save_state(state)
                    break
                if msg != last_ds_msg:
                    log_msg(f"[WAITING_DATASET] {msg}")
                    state["last_check"] = {"code": "WAITING_DATASET", "detail": msg}
                    save_state(state)
                    last_ds_msg = msg
                time.sleep(POLL_SECONDS)

        if STOP_WATCHER:
            return 0

        if state["phase"] == "ARCHIVING_STAGE2":
            archive_stage2_and_build_soup(state)
            state["phase"] = "PATCHING_CODE"
            save_state(state)

        if state["phase"] == "PATCHING_CODE":
            apply_code_patch()
            state["phase"] = "RUNNING_CPT"
            save_state(state)

        if state["phase"] == "RUNNING_CPT":
            return run_cpt_loop(state)

        return 0
    except Exception as exc:
        log_msg(f"FATAL CPT watcher error in phase={state.get('phase')}: {exc}")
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


def render_start_cpt_watcher_sh() -> str:
    return r'''#!/usr/bin/env bash
set -euo pipefail
RUNTIME=/root/instinct-runtime
PYTHON="$RUNTIME/venv/bin/python"
WATCHER="$RUNTIME/v3_cpt_algo_3b_watcher.py"
LOCK="$RUNTIME/v3_cpt_algo_3b_watcher.lock"
PIDFILE="$RUNTIME/v3_cpt_algo_3b_watcher.pid"
LOG="$RUNTIME/logs/v3_cpt_algo_3b_watcher.log"

mkdir -p "$RUNTIME/logs"

if [ "${1:-}" = "--status" ]; then
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    echo "pidfile: $pid"
    ps -fp "$pid" || echo "(not running)"
  else
    echo "pidfile: (none)"
  fi
  if [ -f "$RUNTIME/v3_cpt_algo_3b_watcher_state.json" ]; then
    cat "$RUNTIME/v3_cpt_algo_3b_watcher_state.json"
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
  echo "Started CPT Algo 3B watcher (pid=$(cat "$PIDFILE" 2>/dev/null || echo $!))"
else
  echo "CPT Algo 3B watcher already running (pid=$(cat "$PIDFILE" 2>/dev/null || echo unknown))"
fi
'''


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--dry-run", action="store_true", help="Write preview scripts to tmp/cpt_handoff_preview and py_compile")
    p.add_argument("--stage-only", action="store_true", help="Upload scripts & staged patches without starting watcher")
    p.add_argument("--arm", action="store_true", help="Upload scripts & staged patches AND start detached CPT watcher")
    args = p.parse_args()

    if not (args.dry_run or args.stage_only or args.arm):
        args.dry_run = True

    scripts_map = {
        "apply_cpt_patch.py": (render_apply_cpt_patch_py().encode("utf-8"), "0755"),
        "run_v3_cpt_algo_3b.sh": (render_run_cpt_sh().encode("utf-8"), "0755"),
        "v3_cpt_status_reporter.py": (render_cpt_status_reporter_py().encode("utf-8"), "0755"),
        "v3_cpt_algo_3b_watcher.py": (render_cpt_watcher_py().encode("utf-8"), "0755"),
        "start_v3_cpt_watcher.sh": (render_start_cpt_watcher_sh().encode("utf-8"), "0755"),
    }

    # Always syntax-check all generated Python scripts locally first!
    preview_dir = ROOT / "tmp/cpt_handoff_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, (payload, _) in scripts_map.items():
        fp = preview_dir / name
        fp.write_bytes(payload)
        if name.endswith(".py"):
            py_compile.compile(str(fp), doraise=True)
    print(f"[cpt-handoff] locally compiled & verified {len(scripts_map)} scripts under {preview_dir}", flush=True)

    if args.dry_run:
        return 0

    # 1. Inspect current remote SHA-256 of the 3 trainer files (read-only) to build exact manifest
    manifest_files: dict[str, dict] = {}
    staged_payloads: list[tuple[str, bytes]] = []
    for rel, patch_name in PATCH_FILES:
        local_bytes = _lf_bytes(ROOT / rel)
        post_sha = _sha256_bytes(local_bytes)
        r_out = ssh_exec(args.host, args.port, f"sha256sum /root/autodl-tmp/{rel}").strip()
        pre_sha = r_out.split()[0]
        manifest_files[rel] = {
            "patch_file": patch_name,
            "pre_sha256": pre_sha,
            "post_sha256": post_sha,
            "bytes": len(local_bytes),
        }
        staged_payloads.append((f"/root/instinct-runtime/cpt_staging/patches/{patch_name}", local_bytes))
        print(f"[cpt-handoff] diff-sha {rel}: pre={pre_sha[:12]} -> post={post_sha[:12]} ({len(local_bytes)} B)", flush=True)

    manifest_bytes = (json.dumps({"stage": "v3_cpt_algo_3b", "files": manifest_files}, indent=2, sort_keys=True) + "\n").encode("utf-8")

    # 2. Upload staged patches + manifest + scripts atomically with SHA-256 verification
    for rpath, payload in staged_payloads:
        ssh_write_file(args.host, args.port, rpath, payload, mode="0644")
    ssh_write_file(args.host, args.port, "/root/instinct-runtime/cpt_staging/manifest.json", manifest_bytes, mode="0644")
    ssh_write_file(args.host, args.port, "/root/instinct-runtime/cpt_staging/apply_cpt_patch.py", scripts_map["apply_cpt_patch.py"][0], mode="0755")

    for name in ("run_v3_cpt_algo_3b.sh", "v3_cpt_status_reporter.py", "v3_cpt_algo_3b_watcher.py", "start_v3_cpt_watcher.sh"):
        payload, mode = scripts_map[name]
        ssh_write_file(args.host, args.port, f"/root/instinct-runtime/{name}", payload, mode=mode)
    print("[cpt-handoff] all staged patches and runtime scripts uploaded & SHA-256 verified.", flush=True)

    # 3. Run read-only pre-flight checks on remote (py_compile + bash -n + apply_cpt_patch --check-only)
    preflight = (
        "set -euo pipefail\n"
        "PY=/root/instinct-runtime/venv/bin/python\n"
        "$PY -m py_compile /root/instinct-runtime/v3_cpt_algo_3b_watcher.py "
        "/root/instinct-runtime/v3_cpt_status_reporter.py "
        "/root/instinct-runtime/cpt_staging/apply_cpt_patch.py\n"
        "bash -n /root/instinct-runtime/run_v3_cpt_algo_3b.sh\n"
        "bash -n /root/instinct-runtime/start_v3_cpt_watcher.sh\n"
        "$PY /root/instinct-runtime/cpt_staging/apply_cpt_patch.py --check-only\n"
    )
    print(ssh_exec_bash_b64(args.host, args.port, preflight), flush=True)

    if args.arm:
        arm_out = ssh_exec(args.host, args.port, "/root/instinct-runtime/start_v3_cpt_watcher.sh")
        print(f"[cpt-handoff] {arm_out.strip()}", flush=True)
        # Wait 2s and read watcher status + confirm Stage 2 trainer is untouched
        check_script = (
            "set -euo pipefail\n"
            "sleep 2\n"
            "/root/instinct-runtime/start_v3_cpt_watcher.sh --status\n"
            "echo '--- WATCHER LOG ---'\n"
            "tail -n 10 /root/instinct-runtime/logs/v3_cpt_algo_3b_watcher.log || true\n"
        )
        print(ssh_exec_bash_b64(args.host, args.port, check_script), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

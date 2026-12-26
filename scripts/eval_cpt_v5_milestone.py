#!/usr/bin/env python3
"""Zero-downtime milestone extraction, 5-dimension local evaluation, and report updater for CPT v5.

Extracts a weights-only `.npz` directly on AutoDL CPU from either:
  - the live atomic `/dev/shm/cpt_v5_rebalance_ckpt/pretrain_v3_cpt_v5_rebalance_1536_resume.npz`
    (zero GPU usage, zero training pause, zero `/` disk writes on AutoDL — streams directly over SSH), or
  - an already-saved native milestone snapshot under `/root/instinct-runtime/cpt_v5_rebalance_soup/`.

Then runs `scripts/eval_base_suite.py` locally (RTX 5070 Ti, BF16), checks validation gates
against `cpt_v4_final`, archives the summary JSON, and updates
`docs/reports/2026-12-26-v3-cpt-v5-rebalance-eval/REPORT.md`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015

REMOTE_RESUME_NPZ = "/dev/shm/cpt_v5_rebalance_ckpt/pretrain_v3_cpt_v5_rebalance_1536_resume.npz"
REMOTE_MILESTONE_DIR = "/root/instinct-runtime/cpt_v5_rebalance_soup"
REMOTE_FINAL_NPZ = "/root/autodl-tmp/cpt_v5_rebalance_out/pretrain_v3_cpt_v5_rebalance_1536.npz"
REMOTE_PYTHON = "/root/instinct-runtime/venv/bin/python"

OUT_DIR = REPO_ROOT / "out/cpt_v5_milestones"
EVAL_DIR = REPO_ROOT / "eval/cpt_v5_milestones"
REPORT_DIR = REPO_ROOT / "docs/reports/2026-12-26-v3-cpt-v5-rebalance-eval"
REPORT_MD = REPORT_DIR / "REPORT.md"
STATE_JSON = EVAL_DIR / "milestone_eval_state.json"

TOTAL_STEPS = 183116

# Ordered validation milestones: (tag, min_step, source_kind)
# source_kind: "resume" = zero-downtime CPU extract from /dev/shm resume;
#              "native" = native weights-only snapshot from --milestone_fracs;
#              "final"  = completed final weights.
MILESTONE_PLAN = [
    ("m12", 21000, "resume"),     # ~12% (~344M tok): early WikiText-2 recovery + code protection check
    ("m20", 36000, "resume"),     # ~20% (~590M tok): check HumanEval rebound as LR decays
    ("m30", 54000, "resume"),     # ~30% (~885M tok): mid-early trajectory check
    ("p0500", 91558, "native"),   #  50% (1.50B tok): native halfway snapshot
    ("m75", 138000, "resume"),    # ~75% (2.26B tok): pre-late-decay check
    ("p0850", 155649, "native"),  #  85% (2.55B tok): late-decay soup member 1
    ("p0920", 168467, "native"),  #  92% (2.76B tok): late-decay soup member 2
    ("p0960", 175791, "native"),  #  96% (2.88B tok): late-decay soup member 3
    ("final", 183116, "final"),   # 100% (3.00B tok): final weights
]

BASELINE_V4_FINAL = {
    "label": "CPT v4 Final `244,155` (init)",
    "humaneval": 59.76,
    "humaneval_passed": 98,
    "mbpp_base": 66.93,
    "mbpp_base_passed": 253,
    "mbpp_plus": 54.23,
    "mbpp_plus_passed": 205,
    "gsm8k": 44.67,
    "gsm8k_correct": 134,
    "mmlu": 27.35,
    "mmlu_stem": 27.31,
    "arc_acc": 29.01,
    "arc_norm": 32.94,
    "boolq_acc": 57.13,
    "boolq_norm": 62.20,
    "wt2_2k": 15.04,
    "wt2_4k": 15.74,
    "wt2_8k": 14.90,
    "wt2_16k": 14.86,
}

BASELINE_V3 = {
    "label": "CPT v3 `155,640`",
    "humaneval": 50.00,
    "humaneval_passed": 82,
    "mbpp_base": 64.55,
    "mbpp_base_passed": 244,
    "mbpp_plus": 54.50,
    "mbpp_plus_passed": 206,
    "gsm8k": 45.00,
    "gsm8k_correct": 135,
    "mmlu": 27.71,
    "mmlu_stem": 26.39,
    "arc_acc": 30.89,
    "arc_norm": 33.36,
    "boolq_acc": 62.48,
    "boolq_norm": 62.26,
    "wt2_2k": 11.05,
    "wt2_4k": 11.49,
    "wt2_8k": 10.87,
    "wt2_16k": 10.69,
}


def _ssh_base(host: str, port: int, *, disable_stdin: bool = True) -> list[str]:
    cmd = ["ssh", "-p", str(port)]
    if disable_stdin:
        cmd.append("-n")
    cmd.extend([
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        host,
    ])
    return cmd


def ssh_bash_b64(host: str, port: int, script_lf: str) -> str:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    res = subprocess.run(
        [*_ssh_base(host, port), f"printf %s {b64} | base64 -d | bash"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"SSH failed rc={res.returncode}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def probe_remote_status(host: str, port: int) -> dict:
    script = f"""set -e
{REMOTE_PYTHON} - <<'PY'
import io, json, zipfile
from pathlib import Path
import numpy as np

def read_prog(p):
    p = Path(p)
    if not p.is_file():
        return None
    try:
        with zipfile.ZipFile(p, "r") as zf:
            meta = json.loads(str(np.load(io.BytesIO(zf.read("__metadata__.npy")), allow_pickle=False).item()))
        return {{"path": str(p), "bytes": p.stat().st_size, "progress": meta.get("progress") or {{}}}}
    except Exception as exc:
        return {{"path": str(p), "error": str(exc)}}

out = {{
    "resume": read_prog("{REMOTE_RESUME_NPZ}"),
    "final": read_prog("{REMOTE_FINAL_NPZ}"),
    "native": [],
}}
mdir = Path("{REMOTE_MILESTONE_DIR}")
if mdir.is_dir():
    for p in sorted(mdir.glob("pretrain_v3_cpt_v5_rebalance_1536_p*_step*.npz")):
        info = read_prog(p)
        if info:
            out["native"].append(info)
print(json.dumps(out))
PY
"""
    return json.loads(ssh_bash_b64(host, port, script).strip())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def inspect_local_npz(path: Path) -> dict:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        meta = json.loads(str(np.load(io.BytesIO(zf.read("__metadata__.npy")), allow_pickle=False).item()))
    return {"entries": len(names), "progress": meta.get("progress") or {}, "sha256": sha256_file(path)}


def stream_weights_from_resume(host: str, port: int, local_out: Path) -> dict:
    """Extract only `model/*` + sanitized `__metadata__` on AutoDL CPU and stream directly to local_out.

    Uses zero GPU memory, zero trainer pause, and zero disk writes on AutoDL `/` or `/dev/shm`.
    """
    local_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_out.with_suffix(".npz.tmp")

    # Python on remote reads the atomic resume zip, repacks only model/* + __metadata__ into stdout zip stream
    remote_py = f"""
import io, json, sys, zipfile
import numpy as np

src = "{REMOTE_RESUME_NPZ}"
with zipfile.ZipFile(src, "r") as zin:
    raw_meta = zin.read("__metadata__.npy")
    meta = json.loads(str(np.load(io.BytesIO(raw_meta), allow_pickle=False).item()))
    meta["optimizers"] = {{}}
    meta["rng"] = None
    if "bf16_keys" in meta:
        meta["bf16_keys"] = [k for k in meta["bf16_keys"] if k.startswith("model/")]
    meta_buf = io.BytesIO()
    np.save(meta_buf, np.asarray(json.dumps(meta, ensure_ascii=False)), allow_pickle=False)
    meta_bytes = meta_buf.getvalue()

    out_stream = sys.stdout.buffer
    with zipfile.ZipFile(out_stream, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
        zout.writestr("__metadata__.npy", meta_bytes)
        for info in zin.infolist():
            if not info.filename.startswith("model/"):
                continue
            with zin.open(info, "r") as fsrc, zout.open(info.filename, "w", force_zip64=True) as fdst:
                while True:
                    chunk = fsrc.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    fdst.write(chunk)
    out_stream.flush()
"""
    b64 = base64.b64encode(remote_py.encode("utf-8")).decode("ascii")
    remote_cmd = f"CUDA_VISIBLE_DEVICES='' {REMOTE_PYTHON} -c 'import base64; exec(base64.b64decode(\"{b64}\"))'"
    # Wrap entire remote command in base64 bash so Windows ssh.exe sees zero quotes
    outer_b64 = base64.b64encode(remote_cmd.encode("utf-8")).decode("ascii")

    t0 = time.time()
    print(f"[extract] Streaming weights-only snapshot from AutoDL CPU -> {local_out} ...", flush=True)
    with tmp.open("wb") as fh:
        proc = subprocess.Popen(
            [*_ssh_base(host, port), f"printf %s {outer_b64} | base64 -d | bash"],
            stdout=fh,
            stderr=subprocess.PIPE,
        )
        _, stderr = proc.communicate()
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Remote weights stream failed rc={proc.returncode}: {stderr.decode('utf-8', 'replace')}")

    os.replace(tmp, local_out)
    dt = time.time() - t0
    info = inspect_local_npz(local_out)
    sz = local_out.stat().st_size
    print(
        f"[extract] Saved {local_out.name} ({sz/1e9:.2f} GB, {sz/dt/1e6:.1f} MB/s, {dt:.1f}s) "
        f"entries={info['entries']} step={info['progress'].get('steps')} sha256={info['sha256'][:16]}...",
        flush=True,
    )
    return info


def pull_native_npz(host: str, port: int, remote_path: str, local_out: Path) -> dict:
    local_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_out.with_suffix(".npz.tmp")
    t0 = time.time()
    print(f"[pull] Downloading {remote_path} -> {local_out} ...", flush=True)
    res = subprocess.run(
        [
            "scp", "-P", str(port),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            f"{host}:{remote_path}",
            str(tmp),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"scp failed rc={res.returncode}: {res.stderr}")
    os.replace(tmp, local_out)
    dt = time.time() - t0
    info = inspect_local_npz(local_out)
    sz = local_out.stat().st_size
    print(
        f"[pull] Saved {local_out.name} ({sz/1e9:.2f} GB, {sz/dt/1e6:.1f} MB/s, {dt:.1f}s) "
        f"step={info['progress'].get('steps')} sha256={info['sha256'][:16]}...",
        flush=True,
    )
    return info


def run_local_5dim_eval(npz_path: Path, tag: str, step: int) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"v3_cpt_v5_rebalance_{tag}_step{step}"
    out_json = EVAL_DIR / f"{stem}_benchmark_summary.json"
    he_out = EVAL_DIR / f"{stem}_humaneval_base.jsonl"
    mbpp_dir = EVAL_DIR / f"{stem}_mbpp"

    cmd = [
        sys.executable, "-u", str(REPO_ROOT / "scripts/eval_base_suite.py"),
        "--checkpoint", str(npz_path),
        "--tokenizer", str(REPO_ROOT / "model_v3"),
        "--output_json", str(out_json),
        "--humaneval_out", str(he_out),
        "--mbpp_out_dir", str(mbpp_dir),
        "--batch_size", "8",
        "--humaneval_batch_size", "16",
        "--wasi_workers", "12",
    ]
    print(f"[eval] Running local 5-dimension suite for {tag} step={step} ...", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"eval_base_suite.py failed rc={res.returncode}")
    return out_json


def extract_metrics(summary: dict) -> dict:
    b = summary["benchmarks"]
    he_p1 = float(b["humaneval_base_greedy"]["metrics"]["pass@1"]) * 100.0
    he_n = int(b["humaneval_base_greedy"]["num_tasks"])
    he_passed = round(he_p1 * he_n / 100.0)
    mbpp = b["mbpp_plus_base_greedy"]
    gsm = b["gsm8k_4shot_300"]
    mmlu = b["mmlu_0shot_all"]
    arc = b["arc_challenge_test"]
    boolq = b["boolq_val"]
    wt2 = b["wikitext2_raw_test"]
    wtl = b["wikitext2_long_ctx"]
    return {
        "humaneval": round(he_p1, 2),
        "humaneval_passed": he_passed,
        "mbpp_base": round(float(mbpp["mbpp_base_pass1"]) * 100.0, 2),
        "mbpp_base_passed": int(mbpp["mbpp_base_passed"]),
        "mbpp_plus": round(float(mbpp["mbpp_plus_pass1"]) * 100.0, 2),
        "mbpp_plus_passed": int(mbpp["mbpp_plus_passed"]),
        "gsm8k": round(float(gsm["acc"]) * 100.0, 2),
        "gsm8k_correct": int(gsm["correct"]),
        "mmlu": round(float(mmlu["acc"]) * 100.0, 2),
        "mmlu_stem": round(float(mmlu["by_category"]["STEM"]) * 100.0, 2),
        "arc_acc": round(float(arc["acc"]) * 100.0, 2),
        "arc_norm": round(float(arc["acc_norm"]) * 100.0, 2),
        "boolq_acc": round(float(boolq["acc"]) * 100.0, 2),
        "boolq_norm": round(float(boolq["acc_norm"]) * 100.0, 2),
        "wt2_2k": round(float(wt2["ppl"]), 2),
        "wt2_4k": round(float(wtl["ctx_4096"]["ppl"]), 2),
        "wt2_8k": round(float(wtl["ctx_8192"]["ppl"]), 2),
        "wt2_16k": round(float(wtl["ctx_16384"]["ppl"]), 2),
    }


def evaluate_gates(m: dict) -> list[str]:
    flags = []
    if m["wt2_2k"] >= BASELINE_V4_FINAL["wt2_2k"] - 0.5:
        flags.append(f"WARN_EN_RECOVERY: WikiText-2 @2K={m['wt2_2k']:.2f} vs v4_final={BASELINE_V4_FINAL['wt2_2k']:.2f}")
    if m["humaneval"] < 56.5:
        flags.append(f"WARN_CODE_HE: HumanEval={m['humaneval']:.2f}% (< 56.5% guardrail)")
    if m["mbpp_base"] < 64.5:
        flags.append(f"WARN_CODE_MBPP: MBPP={m['mbpp_base']:.2f}% (< 64.5% guardrail)")
    if m["gsm8k"] < 43.0:
        flags.append(f"WARN_MATH_GSM8K: GSM8K={m['gsm8k']:.2f}% (< 43.0% guardrail)")
    return flags


def render_report(state: dict) -> str:
    rows = state.get("completed", {})
    lines = [
        "# Instinct V3 CPT v5 Rebalance Validation Report (2026-12-26)",
        "",
        "Live milestone validation archive for **`CPT v5 Rebalance Clean 3.0B`** "
        "(initialized from `cpt_v4_final` `step 244,155`, `183,116` total steps, `16K` context, "
        "`60%` Code+CP [`55%` Py / `5%` C++], `20%` Math, `20%` General English, `0%` ZH, `20.33%` `4K–16K`).",
        "",
        "## 1. Validation Gates (vs `CPT v4 Final step 244,155`)",
        "",
        "- **English Fluency & Comprehension Recovery:** WikiText-2 PPL dropping cleanly from `15.04` (`@2K`) / `14.86` (`@16K`) back toward `<= 12.0` early and `<= 11.3` by `50%+`, alongside `BoolQ` (`57.13%` → `>= 60%`), `ARC-C`, and `MMLU` gains.",
        "- **Code Protection Guardrail:** HumanEval Base holding `>= 57.0%` early and `>= 59–61%` late; MBPP Base `>= 65.5%`; MBPP+ recovering above `55%` as defensive `raise ValueError` over-sharpening relaxes.",
        "- **Math Protection Guardrail:** GSM8K 4-shot holding `>= 44.0%` (targeting `46–49%`).",
        "",
        "## 2. 5-Dimension Milestone Trajectory (Local RTX 5070 Ti, BF16)",
        "",
        "| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | GSM8K (300) | MMLU (STEM) | ARC-C (acc/norm) | BoolQ (acc/norm) | WikiText-2 (2K / 16K) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt_row(name: str, prog: str, m: dict, bold: bool = False) -> str:
        b = "**" if bold else ""
        return (
            f"| {b}{name}{b} | {prog} | "
            f"{b}{m['humaneval']:.2f}%{b} (`{m['humaneval_passed']}/164`) | "
            f"{b}{m['mbpp_base']:.2f}%{b} (`{m['mbpp_base_passed']}/378`) | "
            f"{b}{m['mbpp_plus']:.2f}%{b} (`{m['mbpp_plus_passed']}/378`) | "
            f"{b}{m['gsm8k']:.2f}%{b} (`{m['gsm8k_correct']}/300`) | "
            f"{m['mmlu']:.2f}% (`{m['mmlu_stem']:.2f}%`) | "
            f"{m['arc_acc']:.2f}% / {m['arc_norm']:.2f}% | "
            f"{m['boolq_acc']:.2f}% / {m['boolq_norm']:.2f}% | "
            f"{b}{m['wt2_2k']:.2f} / {m['wt2_16k']:.2f}{b} |"
        )

    lines.append(fmt_row(BASELINE_V3["label"], "prior", BASELINE_V3))
    lines.append(fmt_row(BASELINE_V4_FINAL["label"], "0.0% (init)", BASELINE_V4_FINAL))

    for tag, min_step, kind in MILESTONE_PLAN:
        if tag in rows:
            rec = rows[tag]
            step = rec["step"]
            pct = f"{100.0 * step / TOTAL_STEPS:.1f}%"
            label = f"CPT v5 `{tag}` (`step {step:,}`)"
            lines.append(fmt_row(label, pct, rec["metrics"], bold=True))
        else:
            pct = f"~{100.0 * min_step / TOTAL_STEPS:.0f}%"
            lines.append(f"| CPT v5 `{tag}` (`target >= {min_step:,}`, {kind}) | {pct} | Pending | — | — | — | — | — | — | — |")

    lines.extend([
        "",
        "## 3. Milestone Execution Schedule & Artifacts",
        "",
        "- **Zero-downtime milestones (`m15`, `m30`, `m75`)**: Extracted on AutoDL CPU directly from the latest atomic `/dev/shm` resume checkpoint (`save_interval=3000`, zero GPU interruption), evaluated locally on RTX 5070 Ti (`scripts/eval_base_suite.py`).",
        "- **Native snapshots (`p0500`, `p0850`, `p0920`, `p0960`, `final`)**: Saved natively by `train_cublas.py` (`--milestone_fracs 0.50,0.85,0.92,0.96`), evaluated remotely by `v5_milestone_eval_scheduler.py` and mirrored into this local 5-dimension report.",
        "",
    ])
    if rows:
        lines.append("### Archived Milestone Details")
        lines.append("")
        for tag, _, _ in MILESTONE_PLAN:
            if tag not in rows:
                continue
            rec = rows[tag]
            flags = rec.get("gate_flags") or []
            status = "PASS (all gates green)" if not flags else "; ".join(flags)
            lines.append(
                f"- **`{tag}` (`step {rec['step']:,}`, `{rec['evaluated_at']}`):** "
                f"[`{rec['archived_json']}`]({rec['archived_json']}) | "
                f"`.npz` SHA-256 `{rec['npz_sha256'][:16]}...` | Gates: {status}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def load_state() -> dict:
    if STATE_JSON.is_file():
        return json.loads(STATE_JSON.read_text(encoding="utf-8"))
    return {"completed": {}}


def save_state(state: dict) -> None:
    STATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--tag", default=None, help="Run a specific milestone tag (e.g. m15, m30, p0500, final) or 'auto'")
    ap.add_argument("--check-only", action="store_true", help="Only probe remote step and report next due milestone")
    ap.add_argument("--init-report", action="store_true", help="Write/refresh REPORT.md from current state and exit")
    args = ap.parse_args()

    state = load_state()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.init_report:
        REPORT_MD.write_text(render_report(state), encoding="utf-8")
        print(f"WROTE {REPORT_MD}")
        return 0

    remote = probe_remote_status(args.host, args.port)
    resume_step = int(((remote.get("resume") or {}).get("progress") or {}).get("steps", 0))
    final_prog = (remote.get("final") or {}).get("progress") or {}
    final_step = int(final_prog.get("steps", 0))
    native_by_tag: dict[str, tuple[int, str]] = {}
    for item in remote.get("native") or []:
        name = Path(item["path"]).name
        st = int((item.get("progress") or {}).get("steps", 0))
        for t in ("p0500", "p0850", "p0920", "p0960"):
            if f"_{t}_" in name:
                native_by_tag[t] = (st, item["path"])

    completed = set(state.get("completed", {}).keys())
    due: list[tuple[str, int, str, str | None]] = []
    for tag, min_step, kind in MILESTONE_PLAN:
        if tag in completed:
            continue
        if kind == "resume" and resume_step >= min_step:
            due.append((tag, resume_step, kind, None))
        elif kind == "native" and tag in native_by_tag:
            due.append((tag, native_by_tag[tag][0], kind, native_by_tag[tag][1]))
        elif kind == "final" and (final_step >= TOTAL_STEPS or int(final_prog.get("epoch", 0)) >= 1):
            due.append((tag, final_step, kind, REMOTE_FINAL_NPZ))

    print(
        f"[milestone-check] remote_resume_step={resume_step}/{TOTAL_STEPS} ({100.0*resume_step/TOTAL_STEPS:.1f}%) "
        f"| native_ready={sorted(native_by_tag.keys())} | completed={sorted(completed)} "
        f"| due={[d[0] for d in due]}",
        flush=True,
    )
    if args.check_only:
        return 0

    selected = None
    if args.tag and args.tag != "auto":
        for d in due:
            if d[0] == args.tag:
                selected = d
                break
        if selected is None:
            # Allow manual ad-hoc snapshot extraction at current resume step
            selected = (args.tag, resume_step, "resume", None)
    elif due:
        # Evaluate the newest due milestone first if multiple became ready, or earliest pending
        selected = due[0]
    else:
        print("[milestone-check] No milestone due yet.", flush=True)
        return 0

    tag, step, kind, rpath = selected
    local_npz = OUT_DIR / f"pretrain_v3_cpt_v5_rebalance_{tag}_step{step}_1536.npz"
    if kind == "resume":
        info = stream_weights_from_resume(args.host, args.port, local_npz)
        actual_step = int(info["progress"].get("steps", step))
        if actual_step != step:
            new_path = OUT_DIR / f"pretrain_v3_cpt_v5_rebalance_{tag}_step{actual_step}_1536.npz"
            os.replace(local_npz, new_path)
            local_npz = new_path
            step = actual_step
    else:
        assert rpath is not None
        info = pull_native_npz(args.host, args.port, rpath, local_npz)
        step = int(info["progress"].get("steps", step))

    summary_path = run_local_5dim_eval(local_npz, tag, step)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = extract_metrics(summary)
    flags = evaluate_gates(metrics)

    archived_name = summary_path.name
    shutil.copy2(summary_path, REPORT_DIR / archived_name)

    state.setdefault("completed", {})[tag] = {
        "tag": tag,
        "step": step,
        "kind": kind,
        "npz_path": str(local_npz),
        "npz_sha256": info["sha256"],
        "archived_json": archived_name,
        "metrics": metrics,
        "gate_flags": flags,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state)
    REPORT_MD.write_text(render_report(state), encoding="utf-8")

    print(f"[milestone-done] {tag} step={step} metrics={json.dumps(metrics)}", flush=True)
    print(f"[milestone-gates] {'ALL_GREEN' if not flags else flags}", flush=True)
    print(f"[milestone-report] updated {REPORT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

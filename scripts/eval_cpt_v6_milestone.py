#!/usr/bin/env python3
"""Zero-downtime milestone extractor, local 5-dim + MBPP 3-shot/diagnostic evaluator, and report updater for CPT v6 8.0B."""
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

REMOTE_RESUME_NPZ = "/dev/shm/cpt_v6_8b_ckpt/pretrain_v3_cpt_v6_8b_1536_resume.npz"
REMOTE_MILESTONE_DIR = "/root/autodl-tmp/cpt_v6_8b_soup"
REMOTE_FINAL_NPZ = "/root/autodl-tmp/cpt_v6_8b_out/pretrain_v3_cpt_v6_8b_1536.npz"
REMOTE_SOUP_NPZ = "/root/autodl-tmp/cpt_v6_8b_soup/instinct_v3_cpt_v6_8b_soup_w4.npz"
REMOTE_PYTHON = "/root/instinct-runtime/venv/bin/python"

OUT_DIR = REPO_ROOT / "out/cpt_v6_milestones"
EVAL_DIR = REPO_ROOT / "eval/cpt_v6_milestones"
REPORT_DIR = REPO_ROOT / "docs/reports/2026-12-27-v3-cpt-v6-8b-eval"
REPORT_MD = REPORT_DIR / "REPORT.md"
STATE_JSON = EVAL_DIR / "milestone_eval_state.json"

TOTAL_STEPS = 488282

MILESTONE_PLAN = [
    ("p0250", 122070, "native", False),  # 25% (2.0B tok): early gate
    ("p0500", 244141, "native", True),   # 50% (4.0B tok): mid gate + 3-shot MBPP parity
    ("p0750", 366211, "native", False),  # 75% (6.0B tok): pre-decay gate
    ("p0880", 429688, "native", False),  # 88% (7.04B tok): soup member 1
    ("p0940", 458985, "native", False),  # 94% (7.52B tok): soup member 2
    ("p0970", 473633, "native", False),  # 97% (7.76B tok): soup member 3
    ("final", 488282, "final", True),    # 100% (8.00B tok): final + 3-shot parity
    ("soup_w4", 488282, "soup", True),   # 100% 4-way soup + 3-shot parity
]


def _ssh_base(host: str, port: int) -> list[str]:
    return [
        "ssh", "-p", str(port), "-n",
        "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
        host,
    ]


def ssh_bash_b64(host: str, port: int, script_lf: str) -> str:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    res = subprocess.run([*_ssh_base(host, port), f"printf %s {b64} | base64 -d | bash"], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"SSH failed rc={res.returncode}:\n{res.stdout}\n{res.stderr}")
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
    "soup": read_prog("{REMOTE_SOUP_NPZ}"),
    "native": [],
}}
mdir = Path("{REMOTE_MILESTONE_DIR}")
if mdir.is_dir():
    for p in sorted(mdir.glob("pretrain_v3_cpt_v6_8b_1536_p*_step*.npz")):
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


def pull_remote_npz(host: str, port: int, remote_path: str, local_out: Path) -> dict:
    local_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_out.with_suffix(".npz.tmp")
    t0 = time.time()
    res = subprocess.run([
        "scp", "-P", str(port),
        "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
        f"{host}:{remote_path}", str(tmp),
    ], capture_output=True, text=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"scp failed rc={res.returncode}: {res.stderr}")
    os.replace(tmp, local_out)
    info = inspect_local_npz(local_out)
    print(f"[pull] Saved {local_out.name} ({local_out.stat().st_size/1e9:.2f} GB, {time.time()-t0:.1f}s) step={info['progress'].get('steps')} sha={info['sha256'][:16]}...", flush=True)
    return info


def run_local_eval(npz_path: Path, tag: str, step: int, include_3shot: bool) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"v3_cpt_v6_8b_{tag}_step{step}"
    out_json = EVAL_DIR / f"{stem}_benchmark_summary.json"
    he_out = EVAL_DIR / f"{stem}_humaneval_base.jsonl"
    mbpp_dir = EVAL_DIR / f"{stem}_mbpp"
    tasks = "health,humaneval,mbpp,gsm8k,mmlu,arc,boolq,wikitext"
    if include_3shot:
        tasks += ",mbpp3shot"
    res = subprocess.run([
        sys.executable, "-u", str(REPO_ROOT / "scripts/eval_base_suite.py"),
        "--checkpoint", str(npz_path),
        "--tokenizer", str(REPO_ROOT / "model_v3"),
        "--output_json", str(out_json),
        "--humaneval_out", str(he_out),
        "--mbpp_out_dir", str(mbpp_dir),
        "--tasks", tasks,
        "--batch_size", "8", "--humaneval_batch_size", "16", "--wasi_workers", "12",
    ], cwd=str(REPO_ROOT))
    if res.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"eval_base_suite failed rc={res.returncode}")
    return out_json


def extract_metrics(summary: dict) -> dict:
    b = summary["benchmarks"]
    he_p1 = float(b["humaneval_base_greedy"]["metrics"]["pass@1"]) * 100.0
    he_n = int(b["humaneval_base_greedy"]["num_tasks"])
    mbpp = b["mbpp_plus_base_greedy"]
    mbpp3 = b.get("mbpp_plus_3shot_greedy")
    gsm = b["gsm8k_4shot_300"]
    mmlu = b["mmlu_0shot_all"]
    arc = b["arc_challenge_test"]
    boolq = b["boolq_val"]
    wt2 = b["wikitext2_raw_test"]
    wtl = b["wikitext2_long_ctx"]
    diag = mbpp.get("diagnostics") or {}
    return {
        "humaneval": round(he_p1, 2), "humaneval_passed": round(he_p1 * he_n / 100.0),
        "mbpp_base": round(float(mbpp["mbpp_base_pass1"]) * 100.0, 2), "mbpp_base_passed": int(mbpp["mbpp_base_passed"]),
        "mbpp_plus": round(float(mbpp["mbpp_plus_pass1"]) * 100.0, 2), "mbpp_plus_passed": int(mbpp["mbpp_plus_passed"]),
        "mbpp_3shot": round(float(mbpp3["mbpp_base_pass1"]) * 100.0, 2) if mbpp3 else None,
        "mbpp_raise_pct": round(float(diag.get("defensive_raise_rate", 0.0)) * 100.0, 1),
        "gsm8k": round(float(gsm["acc"]) * 100.0, 2), "gsm8k_correct": int(gsm["correct"]),
        "mmlu": round(float(mmlu["acc"]) * 100.0, 2), "mmlu_stem": round(float(mmlu["by_category"]["STEM"]) * 100.0, 2),
        "arc_acc": round(float(arc["acc"]) * 100.0, 2), "arc_norm": round(float(arc["acc_norm"]) * 100.0, 2),
        "boolq_acc": round(float(boolq["acc"]) * 100.0, 2), "boolq_norm": round(float(boolq["acc_norm"]) * 100.0, 2),
        "wt2_2k": round(float(wt2["ppl"]), 2), "wt2_16k": round(float(wtl["ctx_16384"]["ppl"]), 2),
    }


def render_report(state: dict) -> str:
    rows = state.get("completed", {})
    lines = [
        "# Instinct V3 CPT v6 (8.0B, 68/16/16) Validation Report",
        "",
        "Milestone evaluation archive for **`CPT v6 8.0B`** (`68%` concise Python/CP + `16%` Math + `16%` English, "
        "`1.5e-5 -> 1.5e-6` cosine, `--adam_embed_lr_scale 0.25`, `488,282` microsteps @ 16K).",
        "",
        "| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | MBPP 3-shot | Raise% | GSM8K (300) | MMLU (STEM) | BoolQ norm | WT2 (2K/16K) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, min_step, kind, _ in MILESTONE_PLAN:
        if tag in rows:
            rec = rows[tag]
            m = rec["metrics"]
            pct = f"{100.0 * rec['step'] / TOTAL_STEPS:.1f}%"
            m3 = f"{m['mbpp_3shot']:.2f}%" if m.get("mbpp_3shot") is not None else "—"
            lines.append(
                f"| **CPT v6 `{tag}` (`step {rec['step']:,}`)** | {pct} | "
                f"**{m['humaneval']:.2f}%** (`{m['humaneval_passed']}/164`) | "
                f"**{m['mbpp_base']:.2f}%** (`{m['mbpp_base_passed']}/378`) | "
                f"**{m['mbpp_plus']:.2f}%** (`{m['mbpp_plus_passed']}/378`) | "
                f"{m3} | {m['mbpp_raise_pct']:.1f}% | "
                f"**{m['gsm8k']:.2f}%** (`{m['gsm8k_correct']}/300`) | "
                f"{m['mmlu']:.2f}% (`{m['mmlu_stem']:.2f}%`) | {m['boolq_norm']:.2f}% | "
                f"**{m['wt2_2k']:.2f} / {m['wt2_16k']:.2f}** |"
            )
        else:
            pct = f"~{100.0 * min_step / TOTAL_STEPS:.0f}%"
            lines.append(f"| CPT v6 `{tag}` (`target >= {min_step:,}`, {kind}) | {pct} | Pending | — | — | — | — | — | — | — | — |")
    lines.append("")
    return "\n".join(lines) + "\n"


def load_state() -> dict:
    return json.loads(STATE_JSON.read_text(encoding="utf-8")) if STATE_JSON.is_file() else {"completed": {}}


def save_state(state: dict) -> None:
    STATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--init-report", action="store_true")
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
    soup_ok = remote.get("soup") is not None and "error" not in (remote.get("soup") or {})
    native_by_tag: dict[str, tuple[int, str]] = {}
    for item in remote.get("native") or []:
        name = Path(item["path"]).name
        st = int((item.get("progress") or {}).get("steps", 0))
        for t in ("p0250", "p0500", "p0750", "p0880", "p0940", "p0970"):
            if f"_{t}_" in name:
                native_by_tag[t] = (st, item["path"])

    completed = set(state.get("completed", {}).keys())
    due = []
    for tag, min_step, kind, inc3 in MILESTONE_PLAN:
        if tag in completed:
            continue
        if kind == "native" and tag in native_by_tag:
            due.append((tag, native_by_tag[tag][0], kind, native_by_tag[tag][1], inc3))
        elif kind == "final" and (final_step >= TOTAL_STEPS or int(final_prog.get("epoch", 0)) >= 1):
            due.append((tag, final_step, kind, REMOTE_FINAL_NPZ, inc3))
        elif kind == "soup" and soup_ok:
            due.append((tag, TOTAL_STEPS, kind, REMOTE_SOUP_NPZ, inc3))

    print(
        f"[v6-milestone] remote_resume_step={resume_step}/{TOTAL_STEPS} ({100.0*resume_step/TOTAL_STEPS:.1f}%) "
        f"| native_ready={sorted(native_by_tag.keys())} | soup_ready={soup_ok} "
        f"| completed={sorted(completed)} | due={[d[0] for d in due]}",
        flush=True,
    )
    if args.check_only or not due:
        return 0

    selected = next((d for d in due if d[0] == args.tag), due[0]) if args.tag and args.tag != "auto" else due[0]
    tag, step, kind, rpath, inc3 = selected
    local_npz = OUT_DIR / f"pretrain_v3_cpt_v6_8b_{tag}_step{step}_1536.npz"
    info = pull_remote_npz(args.host, args.port, rpath, local_npz)
    step = int(info["progress"].get("steps", step))

    summary_path = run_local_eval(local_npz, tag, step, include_3shot=inc3)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = extract_metrics(summary)
    shutil.copy2(summary_path, REPORT_DIR / summary_path.name)

    state.setdefault("completed", {})[tag] = {
        "tag": tag, "step": step, "kind": kind,
        "npz_path": str(local_npz), "npz_sha256": info["sha256"],
        "archived_json": summary_path.name, "metrics": metrics,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state)
    REPORT_MD.write_text(render_report(state), encoding="utf-8")
    print(f"[v6-done] {tag} step={step} metrics={json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Zero-downtime pilot-gate & milestone evaluator for Instinct V3 CPT v6-Fast (1.50B Pure Algorithmic)."""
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

REMOTE_RESUME_NPZ = "/dev/shm/cpt_v6_fast_ckpt/pretrain_v3_cpt_v6_fast_1536_resume.npz"
REMOTE_MILESTONE_DIR = "/root/autodl-tmp/cpt_v6_fast_soup"
REMOTE_FINAL_NPZ = "/root/autodl-tmp/cpt_v6_fast_out/pretrain_v3_cpt_v6_fast_1536.npz"
REMOTE_SOUP_NPZ = "/root/autodl-tmp/cpt_v6_fast_soup/instinct_v3_cpt_v6_fast_soup_w4.npz"
REMOTE_PYTHON = "/root/instinct-runtime/venv/bin/python"

OUT_DIR = REPO_ROOT / "out/cpt_v6_fast_milestones"
EVAL_DIR = REPO_ROOT / "eval/cpt_v6_fast_milestones"
REPORT_DIR = REPO_ROOT / "docs/reports/2026-12-26-v3-cpt-v6-fast-1500m-eval"
REPORT_MD = REPORT_DIR / "REPORT.md"
STATE_JSON = EVAL_DIR / "milestone_eval_state.json"

TOTAL_STEPS = 91558

# (tag, min_step, kind, fast_pilot_only)
MILESTONE_PLAN = [
    ("p03k", 3000, "resume", True),       # ~3.3% (49M tok, ~23m): ULTRA-EARLY SANITY GATE (HE+MBPP+WT2)
    ("p06k", 6000, "resume", True),       # ~6.6% (98M tok, ~47m): FAST PILOT GATE (HE+MBPP+WT2)
    ("p12k", 12000, "resume", False),     # ~13.1% (197M tok, ~94m): FULL 5-DIM SECOND PILOT GATE
    ("m20", 18000, "resume", True),       # ~19.7% (295M tok): FAST CODE+WT2 WATCHPOINT
    ("m33", 30000, "resume", False),      # ~32.8% (492M tok): FULL 5-DIM
    ("m46", 42000, "resume", True),       # ~45.9% (688M tok): FAST CODE+WT2 WATCHPOINT
    ("m60", 54000, "resume", False),      # ~59.0% (885M tok): FULL 5-DIM
    ("m75", 69000, "resume", True),       # ~75.4% (1.13B tok): FAST CODE+WT2 WATCHPOINT
    ("m88", 81000, "resume", True),       # ~88.5% (1.33B tok): FAST CODE+WT2 WATCHPOINT
    ("final", 91558, "final", False),     # 100% (1.50B tok): FULL 5-DIM
    ("soup_w4", 91558, "soup", False),    # 100% 4-way late-decay soup: FULL 5-DIM
]

BASELINE_V4 = {
    "label": "Init `CPT v4 Final` (`244k`)",
    "humaneval": 59.76, "humaneval_passed": 98,
    "mbpp_base": 66.93, "mbpp_base_passed": 253,
    "mbpp_plus": 54.23, "mbpp_plus_passed": 205,
    "gsm8k": 44.67, "gsm8k_correct": 134,
    "mmlu": 27.35, "mmlu_stem": 27.31,
    "arc_acc": 29.01, "arc_norm": 32.94,
    "boolq_acc": 57.13, "boolq_norm": 62.20,
    "wt2_2k": 15.04, "wt2_16k": 14.86,
}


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
    for p in sorted(mdir.glob("pretrain_v3_cpt_v6_fast_1536_p*_step*.npz")):
        info = read_prog(p)
        if info:
            out["native"].append(info)
print(json.dumps(out))
PY"""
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
    local_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_out.with_suffix(".npz.tmp")
    remote_py = f"""
import io, json, sys, zipfile
import numpy as np
src = "{REMOTE_RESUME_NPZ}"
with zipfile.ZipFile(src, "r") as zin:
    meta = json.loads(str(np.load(io.BytesIO(zin.read("__metadata__.npy")), allow_pickle=False).item()))
    meta["optimizers"] = {{}}
    meta["rng"] = None
    if "bf16_keys" in meta:
        meta["bf16_keys"] = [k for k in meta["bf16_keys"] if k.startswith("model/")]
    mbuf = io.BytesIO()
    np.save(mbuf, np.asarray(json.dumps(meta, ensure_ascii=False)), allow_pickle=False)
    out = sys.stdout.buffer
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
        zout.writestr("__metadata__.npy", mbuf.getvalue())
        for info in zin.infolist():
            if not info.filename.startswith("model/"):
                continue
            with zin.open(info, "r") as fsrc, zout.open(info.filename, "w", force_zip64=True) as fdst:
                while True:
                    ch = fsrc.read(8 * 1024 * 1024)
                    if not ch:
                        break
                    fdst.write(ch)
    out.flush()
"""
    b64 = base64.b64encode(remote_py.encode("utf-8")).decode("ascii")
    outer = base64.b64encode(f"CUDA_VISIBLE_DEVICES='' {REMOTE_PYTHON} -c 'import base64; exec(base64.b64decode(\"{b64}\"))'".encode("utf-8")).decode("ascii")
    t0 = time.time()
    print(f"[extract] Streaming CPT v6-Fast weights-only snapshot -> {local_out} ...", flush=True)
    with tmp.open("wb") as fh:
        proc = subprocess.Popen([*_ssh_base(host, port), f"printf %s {outer} | base64 -d | bash"], stdout=fh, stderr=subprocess.PIPE)
        _, stderr = proc.communicate()
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"stream failed rc={proc.returncode}: {stderr.decode('utf-8', 'replace')}")
    os.replace(tmp, local_out)
    info = inspect_local_npz(local_out)
    print(f"[extract] Saved {local_out.name} ({local_out.stat().st_size/1e9:.2f} GB, {time.time()-t0:.1f}s) step={info['progress'].get('steps')} sha={info['sha256'][:16]}...", flush=True)
    return info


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


def run_local_eval(npz_path: Path, tag: str, step: int, fast_pilot: bool) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"v3_cpt_v6_fast_{tag}_step{step}"
    out_json = EVAL_DIR / f"{stem}_benchmark_summary.json"
    he_out = EVAL_DIR / f"{stem}_humaneval_base.jsonl"
    mbpp_dir = EVAL_DIR / f"{stem}_mbpp"
    tasks = "health,humaneval,mbpp,wikitext" if fast_pilot else "health,humaneval,mbpp,gsm8k,mmlu,arc,boolq,wikitext"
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
    diag = mbpp.get("diagnostics") or {}
    gsm = b.get("gsm8k_4shot_300")
    mmlu = b.get("mmlu_0shot_all")
    arc = b.get("arc_challenge_test")
    boolq = b.get("boolq_val")
    wt2 = b["wikitext2_raw_test"]
    wtl = b["wikitext2_long_ctx"]
    return {
        "humaneval": round(he_p1, 2), "humaneval_passed": round(he_p1 * he_n / 100.0),
        "mbpp_base": round(float(mbpp["mbpp_base_pass1"]) * 100.0, 2), "mbpp_base_passed": int(mbpp["mbpp_base_passed"]),
        "mbpp_plus": round(float(mbpp["mbpp_plus_pass1"]) * 100.0, 2), "mbpp_plus_passed": int(mbpp["mbpp_plus_passed"]),
        "mbpp_raise_pct": round(float(diag.get("defensive_raise_rate", 0.0)) * 100.0, 1),
        "mbpp_avg_doc": float(diag.get("avg_doc_chars", 0.0)),
        "mbpp_san_empty": int(diag.get("sanitized_empty_count", 0)),
        "gsm8k": round(float(gsm["acc"]) * 100.0, 2) if gsm else None,
        "gsm8k_correct": int(gsm["correct"]) if gsm else None,
        "mmlu": round(float(mmlu["acc"]) * 100.0, 2) if mmlu else None,
        "mmlu_stem": round(float(mmlu["by_category"]["STEM"]) * 100.0, 2) if mmlu else None,
        "arc_acc": round(float(arc["acc"]) * 100.0, 2) if arc else None,
        "arc_norm": round(float(arc["acc_norm"]) * 100.0, 2) if arc else None,
        "boolq_acc": round(float(boolq["acc"]) * 100.0, 2) if boolq else None,
        "boolq_norm": round(float(boolq["acc_norm"]) * 100.0, 2) if boolq else None,
        "wt2_2k": round(float(wt2["ppl"]), 2),
        "wt2_16k": round(float(wtl["ctx_16384"]["ppl"]), 2),
    }


def evaluate_gates(tag: str, m: dict) -> list[str]:
    flags = []
    if tag == "p03k":
        if m["humaneval"] < 57.0:
            flags.append(f"ABORT_PILOT_HE: HumanEval={m['humaneval']:.2f}% (< 57.0%)")
        if m["mbpp_base"] < 66.0:
            flags.append(f"ABORT_PILOT_MBPP: MBPP={m['mbpp_base']:.2f}% (< 66.0%)")
        if m["wt2_2k"] > 14.8:
            flags.append(f"WARN_PILOT_WT2: WT2@2K={m['wt2_2k']:.2f} (> 14.8)")
    elif tag == "p06k":
        if m["humaneval"] < 56.5:
            flags.append(f"ABORT_PILOT_HE: HumanEval={m['humaneval']:.2f}% (< 56.5%)")
        if m["mbpp_base"] < 66.5:
            flags.append(f"ABORT_PILOT_MBPP: MBPP={m['mbpp_base']:.2f}% (< 66.5%)")
        if m["wt2_2k"] > 14.2:
            flags.append(f"WARN_PILOT_WT2: WT2@2K={m['wt2_2k']:.2f} (> 14.2)")
    elif tag == "p12k":
        if m["humaneval"] < 57.5:
            flags.append(f"ABORT_PILOT_HE: HumanEval={m['humaneval']:.2f}% (< 57.5%)")
        if m["mbpp_base"] < 67.5:
            flags.append(f"ABORT_PILOT_MBPP: MBPP={m['mbpp_base']:.2f}% (< 67.5%)")
        if m["wt2_2k"] > 13.5:
            flags.append(f"WARN_PILOT_WT2: WT2@2K={m['wt2_2k']:.2f} (> 13.5)")
    else:
        if m["humaneval"] < 58.5:
            flags.append(f"WARN_HE: HumanEval={m['humaneval']:.2f}% (< 58.5%)")
        if m["mbpp_base"] < 69.0:
            flags.append(f"WARN_MBPP: MBPP={m['mbpp_base']:.2f}% (< 69.0%)")
        if m["wt2_2k"] > 12.8:
            flags.append(f"WARN_WT2: WT2@2K={m['wt2_2k']:.2f} (> 12.8)")
    return flags


def render_report(state: dict) -> str:
    rows = state.get("completed", {})
    lines = [
        "# Instinct V3 CPT v6-Fast (1.50B Pure Algorithmic Python + Math + EN) Validation Report",
        "",
        "Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), "
        "`91,558` microsteps (`1.50B` tok @ 16K), **`5e-6 -> 2.5e-7` cosine**, **`--adam_embed_lr_scale 0.15`**, "
        "`70%` Pure Algorithmic Python (`opc_snip + kodcode_v1 + rstar_py + opc_algo + clean l3_py + cp_py + codeio`; "
        "**`0% l2_py`, `0% opc_qa`, `0` CJK, `0` 3rd-party imports, `0` `raise ValueError`**) + `15%` Math + `15%` Clean English.",
        "",
        "## 5-Dimension Trajectory (Local RTX 5070 Ti, BF16)",
        "",
        "| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Raise% / Empty | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt_row(name: str, prog: str, m: dict, bold: bool = False) -> str:
        b = "**" if bold else ""
        gsm = f"{m['gsm8k']:.2f}%" if m.get("gsm8k") is not None else "—"
        mmlu = f"{m['mmlu']:.2f}%" if m.get("mmlu") is not None else "—"
        bq = f"{m['boolq_norm']:.2f}%" if m.get("boolq_norm") is not None else "—"
        re_s = f"{m['mbpp_raise_pct']:.1f}% / {m.get('mbpp_san_empty', 0)}" if m.get("mbpp_raise_pct") is not None else "18.0% / 8"
        return (
            f"| {b}{name}{b} | {prog} | "
            f"{b}{m['humaneval']:.2f}%{b} (`{m['humaneval_passed']}/164`) | "
            f"{b}{m['mbpp_base']:.2f}%{b} (`{m['mbpp_base_passed']}/378`) | "
            f"{b}{m['mbpp_plus']:.2f}%{b} (`{m['mbpp_plus_passed']}/378`) | "
            f"{re_s} | {gsm} | {mmlu} | {bq} | "
            f"{b}{m['wt2_2k']:.2f} / {m['wt2_16k']:.2f}{b} |"
        )

    lines.append(fmt_row(BASELINE_V4["label"], "0.0% (init)", BASELINE_V4))
    for tag, min_step, kind, _ in MILESTONE_PLAN:
        if tag in rows:
            rec = rows[tag]
            pct = f"{100.0 * rec['step'] / TOTAL_STEPS:.1f}%"
            lines.append(fmt_row(f"CPT v6-Fast `{tag}` (`step {rec['step']:,}`)", pct, rec["metrics"], bold=True))
        else:
            pct = f"~{100.0 * min_step / TOTAL_STEPS:.0f}%"
            lines.append(f"| CPT v6-Fast `{tag}` (`target >= {min_step:,}`, {kind}) | {pct} | Pending | — | — | — | — | — | — | — |")

    if rows:
        lines.extend(["", "## Archived Milestones", ""])
        for tag, _, _, _ in MILESTONE_PLAN:
            if tag not in rows:
                continue
            rec = rows[tag]
            flags = rec.get("gate_flags") or []
            status = "PASS (all gates green)" if not flags else "; ".join(flags)
            lines.append(f"- **`{tag}` (`step {rec['step']:,}`, `{rec['evaluated_at']}`):** [`{rec['archived_json']}`]({rec['archived_json']}) | `.npz` SHA `{rec['npz_sha256'][:16]}...` | Gates: {status}")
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
        for t in ("p0850", "p0920", "p0960"):
            if f"_{t}_" in name:
                native_by_tag[t] = (st, item["path"])

    completed = set(state.get("completed", {}).keys())
    due = []
    for tag, min_step, kind, fast_pilot in MILESTONE_PLAN:
        if tag in completed:
            continue
        if kind == "resume" and resume_step >= min_step:
            due.append((tag, resume_step, kind, None, fast_pilot))
        elif kind == "final" and (final_step >= TOTAL_STEPS or int(final_prog.get("epoch", 0)) >= 1):
            due.append((tag, final_step, kind, REMOTE_FINAL_NPZ, fast_pilot))
        elif kind == "soup" and soup_ok:
            due.append((tag, TOTAL_STEPS, kind, REMOTE_SOUP_NPZ, fast_pilot))

    print(
        f"[v6fast-milestone] remote_resume_step={resume_step}/{TOTAL_STEPS} ({100.0*resume_step/TOTAL_STEPS:.1f}%) "
        f"| native_ready={sorted(native_by_tag.keys())} | soup_ready={soup_ok} "
        f"| completed={sorted(completed)} | due={[d[0] for d in due]}",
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
            selected = (args.tag, resume_step, "resume", None, args.tag == "p06k")
    elif due:
        selected = due[0]
    else:
        return 0

    tag, step, kind, rpath, fast_pilot = selected
    local_npz = OUT_DIR / f"pretrain_v3_cpt_v6_fast_{tag}_step{step}_1536.npz"
    if kind == "resume":
        info = stream_weights_from_resume(args.host, args.port, local_npz)
        actual_step = int(info["progress"].get("steps", step))
        if actual_step != step:
            new_p = OUT_DIR / f"pretrain_v3_cpt_v6_fast_{tag}_step{actual_step}_1536.npz"
            os.replace(local_npz, new_p)
            local_npz = new_p
            step = actual_step
    else:
        assert rpath is not None
        info = pull_remote_npz(args.host, args.port, rpath, local_npz)
        step = int(info["progress"].get("steps", step))

    summary_path = run_local_eval(local_npz, tag, step, fast_pilot)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = extract_metrics(summary)
    flags = evaluate_gates(tag, metrics)
    shutil.copy2(summary_path, REPORT_DIR / summary_path.name)

    state.setdefault("completed", {})[tag] = {
        "tag": tag, "step": step, "kind": kind,
        "npz_path": str(local_npz), "npz_sha256": info["sha256"],
        "archived_json": summary_path.name, "metrics": metrics,
        "gate_flags": flags, "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state)
    REPORT_MD.write_text(render_report(state), encoding="utf-8")
    print(f"[v6fast-done] {tag} step={step} metrics={json.dumps(metrics)}", flush=True)
    print(f"[v6fast-gates] {'ALL_GREEN' if not flags else flags}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

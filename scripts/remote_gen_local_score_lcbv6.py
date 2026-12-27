#!/usr/bin/env python3
"""Generate LiveCodeBench release_v6 responses on remote RTX 5090 and WASI-score locally.

Runs `scripts/eval_lcbv6.py --generate_only` on the remote 5090 using `/root/miniconda3/bin/python`
(Triton 3.7.1 + CUDA 13.0), pulls the compact `generations.json`, `inference.json`, and
`responses.jsonl` artifacts back locally, and runs local multi-threaded WASI grading (`--score_only`)
plus union summary generation.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@connect.westc.seetacloud.com"
DEFAULT_PORT = 11015

MODE_META = {
    "nothink": ("nothink", "ctx_nothink"),
    "think": ("think", "ctx_think"),
    "think16k": ("think", "ctx_think16k"),
    "think32k": ("think", "ctx_think32k"),
    "think64k": ("think", "ctx_think64k"),
}


def ssh_run_b64(host: str, port: int, script_lf: str, *, stream: bool = True) -> None:
    b64 = base64.b64encode(script_lf.encode("utf-8")).decode("ascii")
    cmd = [
        "ssh", "-p", str(port), "-n",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        host,
        f"printf %s {b64} | base64 -d | bash",
    ]
    if stream:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise RuntimeError(f"Remote command failed rc={r.returncode}")
    else:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Remote command failed rc={r.returncode}\n{r.stdout}\n{r.stderr}")


def pull_remote_dir_tar(host: str, port: int, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    script = f"set -euo pipefail\ntar -czf - -C {remote_dir} .\n"
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    cmd = [
        "ssh", "-p", str(port), "-n",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        host,
        f"printf %s {b64} | base64 -d | bash",
    ]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"Pull tar failed rc={r.returncode}: {r.stderr.decode('utf-8', 'replace')}")
    with tarfile.open(fileobj=io.BytesIO(r.stdout), mode="r:gz") as tf:
        tf.extractall(local_dir)


def local_eval_lcbv6(args_list: list[str]) -> None:
    wrapper = (
        "import importlib.abc, importlib.machinery, importlib.util, runpy, sys\n"
        "from pathlib import Path\n"
        f"ROOT = Path({str(ROOT)!r})\n"
        "class _F(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if '.' in fullname: return None\n"
        "        d = ROOT / fullname\n"
        "        if (d / '__init__.py').is_file():\n"
        "            return importlib.util.spec_from_file_location(fullname, str(d / '__init__.py'), submodule_search_locations=[str(d)])\n"
        "        if d.is_dir():\n"
        "            s = importlib.machinery.ModuleSpec(fullname, None, is_package=True); s.submodule_search_locations = [str(d)]; return s\n"
        "        f = ROOT / f'{fullname}.py'\n"
        "        if f.is_file(): return importlib.util.spec_from_file_location(fullname, str(f))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _F())\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    cmd = [sys.executable, "-u", "-c", wrapper, str(ROOT / "scripts/eval_lcbv6.py"), *args_list]
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"Local eval_lcbv6.py failed rc={r.returncode}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remote_weights", required=True, help="Remote .npz or .pth checkpoint path")
    p.add_argument("--remote_config", default="/root/instinct-runtime/config_instinct_v3_16k.json")
    p.add_argument("--tag", required=True, help="Output prefix name under eval/livecodebench/")
    p.add_argument("--split", choices=["latest175", "full"], default="latest175")
    p.add_argument("--modes", default="nothink,think16k")
    p.add_argument("--nothink_temp", type=float, default=0.0)
    p.add_argument("--think_temp", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--k", default="1,4,8")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ctx_nothink", type=int, default=4096)
    p.add_argument("--ctx_think", type=int, default=8192)
    p.add_argument("--ctx_think16k", type=int, default=16384)
    p.add_argument("--ctx_think32k", type=int, default=32768)
    p.add_argument("--ctx_think64k", type=int, default=65536)
    p.add_argument("--batch_nothink", type=int, default=105)
    p.add_argument("--batch_think", type=int, default=70)
    p.add_argument("--batch_think16k", type=int, default=48)
    p.add_argument("--batch_think32k", type=int, default=32)
    p.add_argument("--batch_think64k", type=int, default=16)
    p.add_argument("--wasi_workers", type=int, default=16)
    p.add_argument("--skip_remote_gen", action="store_true")
    p.add_argument("--skip_local_score", action="store_true")
    p.add_argument("--cleanup_remote", action="store_true", help="Remove /dev/shm remote eval outputs after pulling")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    split_tag = "full1055" if args.split == "full" else "latest175"
    remote_prefix = f"/dev/shm/lcb_gen/{args.tag}"
    local_prefix = ROOT / "eval/livecodebench" / args.tag

    nothink_modes = [m for m in modes if m == "nothink"]
    think_modes = [m for m in modes if m != "nothink"]

    t0 = time.perf_counter()
    if not args.skip_remote_gen:
        cmds = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "if [ -z \"${CUDA_VISIBLE_DEVICES:-}\" ]; then unset CUDA_VISIBLE_DEVICES; fi",
            "cd /root/autodl-tmp",
            "export PYTHONUTF8=1",
            "export PYTHONUNBUFFERED=1",
            "export TOKENIZERS_PARALLELISM=false",
            "export PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp",
            "mkdir -p /dev/shm/lcb_gen",
        ]
        common = (
            f"--weights {args.remote_weights} "
            f"--tokenizer /root/autodl-tmp/model_v3 "
            f"--config_path {args.remote_config} "
            f"--out_prefix {remote_prefix} "
            f"--split {args.split} "
            f"--top_p {args.top_p} "
            f"--num_samples {args.num_samples} "
            f"--k {args.k} "
            f"--seed {args.seed} "
            f"--ctx_nothink {args.ctx_nothink} "
            f"--ctx_think {args.ctx_think} "
            f"--ctx_think16k {args.ctx_think16k} "
            f"--ctx_think32k {args.ctx_think32k} "
            f"--ctx_think64k {args.ctx_think64k} "
            f"--batch_nothink {args.batch_nothink} "
            f"--batch_think {args.batch_think} "
            f"--batch_think16k {args.batch_think16k} "
            f"--batch_think32k {args.batch_think32k} "
            f"--batch_think64k {args.batch_think64k} "
            f"--generate_only"
        )
        if nothink_modes:
            nt = args.nothink_temp
            if args.num_samples > 1 and nt <= 0.0:
                nt = args.think_temp
            cmds.append(
                f"/root/miniconda3/bin/python -u scripts/eval_lcbv6.py {common} "
                f"--modes {','.join(nothink_modes)} --temperature {nt}"
            )
        if think_modes:
            cmds.append(
                f"/root/miniconda3/bin/python -u scripts/eval_lcbv6.py {common} "
                f"--modes {','.join(think_modes)} --temperature {args.think_temp}"
            )
        print(f"[remote-gen] Launching {args.tag} ({args.split}, modes={modes}) on RTX 5090...", flush=True)
        ssh_run_b64(args.host, args.port, "\n".join(cmds) + "\n", stream=True)
        print(f"[remote-gen] Done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Pull each mode directory
    for m in modes:
        tag_m, ctx_attr = MODE_META[m]
        ctx = getattr(args, ctx_attr)
        suffix = f"_{tag_m}_ctx{ctx}_{split_tag}"
        rdir = f"{remote_prefix}{suffix}"
        ldir = Path(f"{local_prefix}{suffix}")
        print(f"[pull] {rdir} -> {ldir}", flush=True)
        pull_remote_dir_tar(args.host, args.port, rdir, ldir)
        if args.cleanup_remote:
            ssh_run_b64(args.host, args.port, f"rm -rf {rdir}\n", stream=False)

    if not args.skip_local_score:
        print(f"[score] WASI scoring {args.tag} ({args.split}, modes={modes}) locally...", flush=True)
        local_eval_lcbv6([
            "--weights", "UNUSED",
            "--out_prefix", str(local_prefix),
            "--split", args.split,
            "--modes", ",".join(modes),
            "--num_samples", str(args.num_samples),
            "--k", args.k,
            "--ctx_nothink", str(args.ctx_nothink),
            "--ctx_think", str(args.ctx_think),
            "--ctx_think16k", str(args.ctx_think16k),
            "--ctx_think32k", str(args.ctx_think32k),
            "--ctx_think64k", str(args.ctx_think64k),
            "--score_only",
            "--skip_existing",
            "--wasi_workers", str(args.wasi_workers),
        ])

    # Print compact summary table
    file_prefix = "full" if args.split == "full" else "latest"
    print(f"\n=== SUMMARY: {args.tag} ({split_tag}) ===", flush=True)
    for m in modes:
        tag_m, ctx_attr = MODE_META[m]
        ctx = getattr(args, ctx_attr)
        ldir = Path(f"{local_prefix}_{tag_m}_ctx{ctx}_{split_tag}")
        mp = ldir / f"{file_prefix}.metrics.json"
        if mp.is_file():
            d = json.loads(mp.read_text(encoding="utf-8"))
            met = d["metrics"]
            bd = d.get("breakdown", {}).get("difficulty", d.get("by_difficulty", {}))
            rc = d.get("response_counts", d.get("inference", {}).get("response_counts", {}))
            rd = d.get("repetition_diagnostics", d.get("inference", {}).get("repetition_diagnostics", {}))
            if args.num_samples > 1:
                pk = {k: v for k, v in met.items() if k.startswith("pass@")}
                ep = bd["easy"].get("tasks_passed", bd["easy"].get("passed"))
                mp_ = bd["medium"].get("tasks_passed", bd["medium"].get("passed"))
                hp = bd["hard"].get("tasks_passed", bd["hard"].get("passed"))
                print(
                    f"  {m:9s} (ctx={ctx}): {pk} tasks_passed={met.get('tasks_passed')}/{met.get('tasks')} "
                    f"E={ep}/{bd['easy']['tasks']} "
                    f"M={mp_}/{bd['medium']['tasks']} "
                    f"H={hp}/{bd['hard']['tasks']} "
                    f"code={rc.get('has_final_code')} closed={rc.get('closed_thinking')}",
                    flush=True,
                )
            else:
                p1 = met.get("pass@1", met.get("pass1", 0.0))
                print(
                    f"  {m:9s} (ctx={ctx}): {met['passed']}/{met['tasks']} ({100*p1:.2f}%) "
                    f"E={bd['easy']['passed']}/{bd['easy']['tasks']} "
                    f"M={bd['medium']['passed']}/{bd['medium']['tasks']} "
                    f"H={bd['hard']['passed']}/{bd['hard']['tasks']} "
                    f"code={rc.get('has_final_code')} closed={rc.get('closed_thinking')} "
                    f"capped={rc.get('reached_context_limit')} u5={rd.get('capped_median_uniq5')}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare one SSP 32K RLVR arm on AutoDL. Only explicit start/resume may launch.

Run with /root/miniconda3/bin/python. The default action is a CPU-only check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/root/miniconda3/bin/python"
DATA = ROOT / "dataset/instinctv3_rlvr_v4"
TRAIN = DATA / "code_train_preverified.jsonl"
VAL = DATA / "code_val_verified.jsonl"
TOKENIZER = ROOT / "model_v3"
PINNED = {
    TRAIN: "2f448eab6cd74714078d8478826d6f26df4aa4bb843b760d7ce41c42b0686d40",
    VAL: "c9806f5820f03bbe4b2f84537bf8cdb652b0afac609d00e0a947d80b12b1808a",
    TOKENIZER / "tokenizer.json": "4774457d1de929f330bfad5d1ff5f05b66126f648cc70b2ef3e48dc3192f929b",
    TOKENIZER / "tokenizer_config.json": "8751b7e2ac36575b9a460d14ff9121c46417de4c8f7c357c3b181412c14eebe3",
}
STEM = "instinctv3_sft_ssp_v6_32k_1536"
STEPS = {"p0330": 15168, "p0670": 30796, "final": 45963}
GiB = 1 << 30
COMMON = """
--steps 16 --seed 20261230 --difficulties easy,medium,hard --val_difficulties all --platform_balance 1
--advantage_mode dapo_centered --strict_pass_gate 1 --skip_all_pass 1 --per_problem_norm 1
--pass_len_bonus 0 --length_norm_pos 0 --length_norm_neg 1 --overlong_penalty 0
--mask_truncated_nonloop 1 --neg_ratio 0.40
--fp32_master_weights 1 --optimizer adamw --lr 8e-7 --min_lr 3e-7 --weight_decay 0.01
--epsilon_low 0.20 --epsilon_high 0.28 --ppo_epochs 1 --ppo_minibatches 4
--problems_per_step 4 --num_generations 12 --min_informative_probs 0 --max_oversample_waves 0
--think_ratio 0.85 --temperature 0.90 --top_p 0.95 --top_k 0
--entropy_floor 0.22 --entropy_coef 0.005 --target_entropy 0.25
--max_new_tokens 28672 --max_total_len 32768 --rollout_batch_size 12 --pack_update_tokens 16384
--keep_kv_cache 1 --continuous_rollouts 1 --wasi_workers 12 --save_interval 8 --eval_interval 8
--kv_budget_gb 10 --check_interval 32 --grad_checkpoint 2 --compile_update 0 --lm_head_chunk_size 512
--skip_init_val 1 --val_temperature 0
""".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def source_path(tag):
    if tag == "final":
        return ROOT / "sft_ssp_v6_32k_out" / (STEM + ".npz")
    return ROOT / "sft_ssp_v6_32k_milestones" / f"{STEM}_{tag}_step{STEPS[tag]}.npz"


def validate_meta(meta, tag):
    cfg, prog = meta["config"], meta["progress"]
    shape = (32768, 1536, 32, 4, 16, 96, 5504, 24576)
    fields = ("max_position_embeddings", "hidden_size", "num_hidden_layers", "num_key_value_heads",
              "num_attention_heads", "head_dim", "intermediate_size", "vocab_size")
    require(tuple(cfg.get(k) for k in fields) == shape and not cfg.get("use_moe"), "wrong 32K topology")
    require(prog["steps"] == STEPS[tag] and prog["dataset_size"] == 45963 and prog["train_type"] == "full_sft"
            and Path(prog["dataset_path"]).parent.name == "instinctv3_sft_ssp_v6_32k_clean_packed",
            "wrong Stage 2 checkpoint or dataset")
    require((prog["epoch"], prog["cursor"]) == ((1, 0) if tag == "final" else (0, STEPS[tag])),
            "unexpected checkpoint cursor")


def options(arm, name, init, out, ckpt, resume=False, replay=None):
    flags = [*COMMON, "--init_weights", str(init), "--config_path", str(init.with_suffix(".json")),
             "--tokenizer_path", str(TOKENIZER), "--train_data", str(TRAIN), "--val_data", str(VAL),
             "--save_dir", str(out), "--ckpt_dir", str(ckpt), "--save_name", name,
             "--from_resume", str(int(resume)), "--curriculum_mode", "mgpo" if arm == "P0" else "frontier",
             "--budget_mix", "0.65,0.25,0.10" if arm == "P2" else "1,0,0"]
    if arm == "P2":
        require(replay is not None, "P2 requires the matching P1 plan")
        flags.extend(["--replay_groups", str(replay)])
    return flags


def training_env():
    return dict(os.environ,
                PYTHONPATH="/root/miniconda3/lib/python3.12/site-packages:"
                           "/root/instinct-runtime/venv/lib/python3.12/site-packages:" + str(ROOT),
                PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                INSTINCT_JUDGE_BACKEND="wasi", INSTINCT_PACKED_ATTENTION_BACKEND="flex",
                INSTINCT_CAUSAL_ATTENTION_BACKEND="flex", INSTINCT_FLEX_AUTOTUNE="0",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def busy_reasons():
    jobs = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = p.read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        for arg in cmd[:6]:
            if re.fullmatch(r"(train|eval)_\w+\.py", Path(arg).name):
                jobs.append(f"{p.parent.name} {Path(arg).name}")
    gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    if gpu:
        jobs.append(f"GPU PIDs {gpu}")
    return jobs


def guard_idle():
    jobs = busy_reasons()
    require(not jobs, f"GPU or trainer busy: {jobs}")
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free",
                                    "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    require(len(info) == 1 and "5090" in info[0] and int(info[0].rsplit(",", 1)[1]) >= 28000,
            f"expected an idle 32 GiB 5090: {info}")


def run_dirs(series, arm):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", series), "invalid series name")
    name = f"ssp32_{series}_{arm}"
    # AutoDL's out/ links to the runtime filesystem, separate from the checked data disk.
    base = ROOT / "ssp32_rlvr_out" / series
    return name, base / arm, Path("/dev/shm") / (name + "_ckpt")


def steps_in_log(path):
    with path.open(encoding="utf8") as f:
        return [row for row in map(json.loads, f) if "val_think" not in row]


def verify_saved(out, ckpt, name, policy, *, final=False):
    """Verify the exact state pair, including optimizer payload and logged cursor."""
    import torch
    path = ckpt / (name + "_resume.pth")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    step = state["step"]
    require(step == 16 if final else 0 < step <= 16, "invalid saved step")
    prefix = out / f"{name}_step{step:05d}"
    meta = read(prefix.with_suffix(".meta.json"))
    rows = steps_in_log(out / "rlvr_metrics.jsonl")
    require([r["step"] for r in rows] == list(range(1, step + 1)) and
            state["meta"] == rows[-1] and meta["step"] == step and
            state["meta"]["policy"] == meta["policy"] == policy, "resume, policy or metrics mismatch")
    opt = state["optimizer"]
    require(opt.get("fp32_master_weights") and opt["master_params"] and opt["inner_optimizer"]["param_groups"]
            and state["rng_state"] and state["prob_stats"], "incomplete FP32 optimizer or sampling state")
    require(read(prefix.with_suffix(".json"))["max_position_embeddings"] == 32768, "bad sidecar")
    exported = torch.load(prefix.with_suffix(".pth"), map_location="cpu", mmap=True, weights_only=True)
    require(exported.keys() == state["model"].keys() and all(
        torch.equal(v, state["model"][key].to(v.dtype)) for key, v in exported.items()),
        "resume and exported weights differ")
    return step


def check_plan(path, parent):
    manifest = read(parent / "run.json")
    require(manifest["arm"] == "P1", "missing P1 provenance")
    require((parent / "exit").read_text().strip() == "0", "P1 must have completed successfully")
    rows = steps_in_log(path)
    require([x["step"] for x in rows] == list(range(1, 17)), "P1 must contain steps 1 through 16")
    require(all(x["policy"] == manifest["policy"] for x in rows),
            "P1 metrics disagree with manifest")
    return digest(path)

def cpu_check(src, init, flags, run, *, write_init=False):
    import datasets  # noqa: F401, before torch
    import numpy as np
    import torch
    from scripts.convert_cublas_checkpoint import load_npz_weights, npz_to_pth
    from trainer import train_code_rlvr as tr
    from trainer.train_opd import FP32MasterWeightOptimizer  # noqa: F401

    args = tr.build_parser().parse_args(flags)
    tr.rlvr_policy.validate_policy(args)
    train = tr.load_problems(args.train_data, set(args.difficulties.split(",")))
    val = tr.load_problems(args.val_data)
    tr.validate_eval_pool(train, val)
    require((len(train), len(val)) == (11339, 103), "unexpected training or validation pool")
    _, _, policy = tr.rlvr_policy.prepare_policy(args, train)
    for sample in (val[0], next(x for x in train if x["is_fn_call"] and x.get("ref_solution"))):
        result = tr.judge_code_wasi(sample, sample["ref_solution"], timeout_s=3)
        require(result["passed"], f"WASI reference failed: {sample['id']} {result['status']}")
    print("Verified pools and two WASI reference programs.", flush=True)
    with np.load(src, allow_pickle=False) as z:
        validate_meta(json.loads(str(z["__metadata__"])), run["source"])
    state, cfg = load_npz_weights(src)
    require(len(state) == 355 and cfg["max_position_embeddings"] == 32768, "incomplete native export")
    model = tr.InstinctForCausalLM(tr.InstinctConfig(**cfg))
    tr._load_state_dict_checked(model, state, source=str(src))
    tok = tr.AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    require(tok.encode("</think>", add_special_tokens=False) == [26], "unexpected thinking delimiter")
    require("</think>" not in tr.format_prompt(tok, train[0], thinking=True).split("<|im_start|>assistant")[-1],
            "bad thinking prompt")
    del model
    # Checks use temporary storage only. Launches share a single verified export across arms.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        target = init if init.exists() else Path(tmp) / "initial.pth"
        if not target.exists():
            npz_to_pth(src, target)
        exported = torch.load(target, map_location="cpu", weights_only=True, mmap=True)
        require(read(target.with_suffix(".json")) == cfg and exported.keys() == state.keys()
                and all(v.dtype == exported[k].dtype and torch.equal(v, exported[k]) for k, v in state.items()),
                "exported PTH or config does not match selected native checkpoint")
        del exported
        if write_init and target != init:
            init.parent.mkdir(parents=True, exist_ok=True)
            require(not init.exists() and not init.with_suffix(".json").exists(), "initial export collision")
            target.with_suffix(".json").replace(init.with_suffix(".json"))
            target.replace(init)
    print("Verified 355 tensors, 32768 context, tokenizer and strict CPU model loading.", flush=True)
    return policy


def running(out):
    if (out / "exit").exists() or not (out / "pid").exists():
        return False
    pid = int((out / "pid").read_text())
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return os.fsencode(ROOT / "trainer/train_code_rlvr.py") in cmd and os.fsencode(out) in cmd


def inspect_run(action, out, ckpt, name):
    require((out / "run.json").is_file(), "no run manifest")
    run = read(out / "run.json")
    if action == "pause":
        require(running(out), "no matching trainer is active")
        resume = ckpt / (name + "_resume.pth")
        before = resume.stat().st_mtime_ns if resume.exists() else None
        (ckpt / ".pause_request").touch(exist_ok=True)
        print("Pause requested. Waiting for the current update and full save.", flush=True)
        while not (out / "exit").exists():
            time.sleep(3)
            if not running(out) and not (out / "exit").exists():
                time.sleep(2)
                require((out / "exit").exists(), "monitor status unavailable, inspect train.log")
        require((out / "exit").read_text().strip() == "42", "check trainer log for final state")
        require(resume.stat().st_mtime_ns != before, "pause did not produce a fresh resume file")
    if running(out):
        print("Running", (out / "pid").read_text().strip(), out / "train.log")
        return
    require((out / "exit").exists(), "exit status unavailable, inspect train.log")
    rc = int((out / "exit").read_text())
    require(rc in (0, 42), f"trainer exited {rc}, inspect {out}/train.log")
    step = verify_saved(out, ckpt, name, run["policy"], final=rc == 0)
    print("Verified", "pause" if rc == 42 else "completion", "at step", step, "resume in", ckpt)


def dispatch(command, out, env, lock):
    # The monitor retains the exclusive lock across SSH disconnects and records exit 42.
    monitor = """
import os, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
proc = subprocess.Popen(sys.argv[2:])
(out / 'pid').write_text(str(proc.pid))
rc = proc.wait()
temp = out / 'exit.tmp'
temp.write_text(str(rc))
temp.replace(out / 'exit')
sys.exit(rc)
"""
    with (out / "train.log").open("ab") as log:
        proc = subprocess.Popen([PYTHON, "-c", monitor, str(out), *command], cwd=ROOT, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(lock.fileno(),))
    print(f"Dispatched monitor {proc.pid}. Check {out}/train.log for trainer progress.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("check", "start", "resume", "status", "pause"), nargs="?", default="check")
    ap.add_argument("--arm", choices=("P0", "P1", "P2"), default="P0")
    ap.add_argument("--series", required=True, help="Shared ID for the three isolated runs")
    ap.add_argument("--source", choices=STEPS, help="Required for check/start. Resume uses the saved selection.")
    ap.add_argument("--sha256", help="Full independently verified Stage 2 NPZ digest, required to start")
    args = ap.parse_args()
    require(sys.platform == "linux" and Path(sys.executable).samefile(PYTHON), f"run on AutoDL via {PYTHON}")
    os.chdir(ROOT)
    env = training_env()
    os.environ.update(env)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    sys.path[:0] = env["PYTHONPATH"].split(":")
    name, out, ckpt = run_dirs(args.series, args.arm)
    require(out.resolve() == out and ckpt.resolve() == ckpt, "redirected run directory")
    if args.action in ("status", "pause"):
        inspect_run(args.action, out, ckpt, name)
        return

    launch = args.action != "check"
    resume = args.action == "resume"
    if not resume:
        require(args.source, "--source is required")
    if launch:
        import fcntl
        require(env.get("CUDA_VISIBLE_DEVICES", "0") not in ("", "-1"), "GPU hidden in launch environment")
        lock = (ROOT / ".ssp32_rlvr.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard_idle()
        if not resume:
            require(args.sha256, "pin the selected original checkpoint with --sha256")
            require(not out.exists() and not ckpt.exists(), "existing run, choose resume or a fresh series")
    else:
        print("CPU check only. Current GPU/trainer users:", busy_reasons(), flush=True)
    manifest = out / "run.json"
    if resume:
        saved = read(manifest)
        require(not args.source or args.source == saved["source"], "source changed on resume")
        args.source = saved["source"]
        require(not args.sha256 or args.sha256 == saved["sha256"], "source digest changed on resume")
        args.sha256 = saved["sha256"]
        require((out / "exit").read_text().strip() == "42" and not (ckpt / ".pause_request").exists(),
                "resume requires a verified save-and-pause")
    src = source_path(args.source)
    require(src.is_file() and not src.is_symlink(), f"completed source required: {src}")
    expected = digest(src)
    require(not args.sha256 or args.sha256.lower() == expected, "source SHA-256 mismatch")
    for path, ref in PINNED.items():
        require(digest(path) == ref, f"digest mismatch: {path}")
    init = out.parent / "initial.pth"
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in [
        ROOT / "trainer/train_code_rlvr.py", ROOT / "trainer/rlvr_policy.py", ROOT / "trainer/train_opd.py",
        ROOT / "model/mxfp8_cache.py", ROOT / "scripts/wasi_lcb_judge.py"]}
    common = dict(source=args.source, sha256=expected, series=args.series, inputs=inputs, recipe=COMMON)
    replay = None
    replay_hash = None
    if args.arm in ("P1", "P2"):
        parent = out.parent / ("P0" if args.arm == "P1" else "P1")
        prev = read(parent / "run.json")
        require(all(prev.get(k) == v for k, v in common.items()), "control source or recipe changed")
        require((parent / "exit").read_text().strip() == "0", "finish and review the prior arm first")
    if args.arm == "P2":
        replay = out / "p1.frozen.jsonl" if resume else parent / "rlvr_metrics.jsonl"
        replay_hash = check_plan(replay, parent)
    print(f"Source {src.name} SHA-256 {expected}", flush=True)
    # Allow the new weights, an extra pause save and the transient full resume write.
    require(shutil.disk_usage(ROOT).free >= (8 if init.exists() else 10)*GiB, "insufficient output disk")
    required_shm = 16 if resume else 30
    require(shutil.disk_usage("/dev/shm").free >= required_shm*GiB, "archive old resume states first")
    flags = options(args.arm, name, init, out, ckpt, resume, replay)
    policy = cpu_check(src, init, flags, common, write_init=launch and not resume)
    run = dict(**common, arm=args.arm, policy=policy, replay_sha256=replay_hash)
    if args.arm == "P2":
        flags = options(args.arm, name, init, out, ckpt, resume, out / "p1.frozen.jsonl")
    command = [PYTHON, "-u", str(ROOT / "trainer/train_code_rlvr.py"), *flags]
    if not launch:
        print("CPU preflight passed. No training launched.", json.dumps(run, indent=2))
        return
    require(init.is_file(), "missing series initialization")
    if resume:
        require(saved == run, "run manifest no longer matches")
        require(verify_saved(out, ckpt, name, policy) < 16, "already at final step")
    guard_idle()
    if resume:
        (out / "exit").rename(out / f"prior_exit_{time.time_ns()}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        ckpt.mkdir(parents=True, exist_ok=False)
        if replay:
            frozen = out / "p1.frozen.jsonl"
            shutil.copyfile(replay, frozen)
            require(digest(frozen) == replay_hash, "P1 metrics changed during freeze")
        put(manifest, run)
    put(out / "command.json", command)
    dispatch(command, out, env, lock)


if __name__ == "__main__":
    main()

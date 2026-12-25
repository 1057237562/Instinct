"""Shared WASI Python sandbox judge for LiveCodeBench / competitive-coding RLVR & verification.

Consolidates the duplicated WASI guest wrapper, digit-normalized repetition detector,
transient Windows sandbox retry logic, and trajectory reward scorer into one module.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
_WASI_ENV = os.environ.get("WASI_PYTHON_CACHE", "").strip()
if os.environ.get("WASI_USE_DEFAULT_CACHE") == "1":
    WASI_CACHE: Path | None = None
elif _WASI_ENV:
    WASI_CACHE = Path(_WASI_ENV)
    WASI_CACHE.mkdir(parents=True, exist_ok=True)
else:
    WASI_CACHE = ROOT / "dataset/eval_runtime/wasi_cache"
    WASI_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WASI_PYTHON_CACHE", str(WASI_CACHE))

for _wasi_deps in (ROOT / "dataset/eval_runtime/wasi_deps", ROOT / "tmp/humaneval_wasi_deps"):
    if _wasi_deps.is_dir():
        if str(_wasi_deps) not in sys.path:
            sys.path.insert(0, str(_wasi_deps))
        break

from eval_llm import extract_livecodebench_code  # noqa: E402

_JUDGE_SRC_CACHE: str | None = None

WASI_GUEST = """
import json, signal, sys, os
judge, sample, code, timeout = json.load(sys.stdin)
if not hasattr(os, "register_at_fork"):
    os.register_at_fork = lambda **k: None
signal.alarm = lambda s: None
space = {"__name__": "wasi_rlvr_judge"}
exec(compile(judge, "<judge>", "exec"), space)
sys.set_int_max_str_digits(50000)
try:
    res, meta = space["run_test"](sample, test=code, timeout=timeout)
    out = [res, meta]
except BaseException as e:
    out = [[-4], {"error": str(e)[:200]}]
print("RESULT:" + json.dumps(out, default=lambda v: v.item()), flush=True)
"""

CHECK_GUEST = """
import json, signal, sys, os
prelude, code, test_code, entry_point, timeout = json.load(sys.stdin)
if not hasattr(os, "register_at_fork"):
    os.register_at_fork = lambda **k: None
_use_alarm = hasattr(signal, "alarm") and hasattr(signal, "SIGALRM")
if _use_alarm:
    def _alarm_handler(signum, frame):
        raise TimeoutError("Time Limit Exceeded")
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(max(1, int(timeout)))
else:
    signal.alarm = lambda s: None
sys.set_int_max_str_digits(50000)
space = {"__name__": "check_rlvr_judge"}
try:
    if prelude:
        exec(compile(prelude, "<prelude>", "exec"), space)
    exec(compile(code, "<solution>", "exec"), space)
    exec(compile(test_code, "<tests>", "exec"), space)
    cand = eval(entry_point, space)
    space["check"](cand)
    out = [[True], {}]
except TimeoutError as e:
    out = [[-3], {"error": str(e)[:200]}]
except AssertionError as e:
    out = [[False], {"error": str(e)[:200]}]
except BaseException as e:
    out = [[-4], {"error": f"{type(e).__name__}: {str(e)[:200]}"}]
finally:
    if _use_alarm:
        signal.alarm(0)
print("RESULT:" + json.dumps(out), flush=True)
"""


def load_testing_util() -> str:
    global _JUDGE_SRC_CACHE
    if _JUDGE_SRC_CACHE is None:
        judge_path = (
            ROOT
            / "eval/livecodebench/native_sft_longrope128k_step1568_release_v6/upstream/lcb_runner/evaluation/testing_util.py"
        )
        _JUDGE_SRC_CACHE = judge_path.read_text(encoding="utf-8")
    return _JUDGE_SRC_CACHE


def unique_5gram_ratio(text: str) -> float:
    """Digit-normalized unique 5-gram ratio; detects both sentence loops and counter loops."""
    norm = re.sub(r"\d+", "#", text.lower())
    words = re.findall(r"[a-zA-Z_#]+", norm)
    if len(words) < 30:
        return 1.0
    total = len(words) - 4
    grams = {tuple(words[i : i + 5]) for i in range(total)}
    return len(grams) / total


def _judge_code_linux_subprocess(
    payload: bytes,
    n_tests: int,
    eff_deadline: int,
    *,
    guest_src: str | None = None,
) -> dict:
    """Isolated POSIX subprocess judge (opt-in via INSTINCT_JUDGE_BACKEND=linux_subprocess)."""
    import resource

    linux_guest = guest_src or (
        'import json, signal, sys, os\n'
        'judge, sample, code, timeout = json.load(sys.stdin)\n'
        'if not hasattr(os, "register_at_fork"):\n'
        '    os.register_at_fork = lambda **k: None\n'
        'space = {"__name__": "linux_rlvr_judge"}\n'
        'exec(compile(judge, "<judge>", "exec"), space)\n'
        'sys.set_int_max_str_digits(50000)\n'
        'try:\n'
        '    res, meta = space["run_test"](sample, test=code, timeout=timeout)\n'
        '    out = [res, meta]\n'
        'except BaseException as e:\n'
        '    out = [[-4], {"error": str(e)[:200]}]\n'
        'print("RESULT:" + json.dumps(out, default=lambda v: v.item()), flush=True)\n'
    )

    def _limits() -> None:
        mem = 2 * 1024 * 1024 * 1024  # 2 GiB virtual cap (allows numpy/OpenBLAS mmap on 208-core hosts)
        cpu = max(int(eff_deadline), 4)
        fsize = 16 * 1024 * 1024
        for lim, val in (
            (resource.RLIMIT_AS, (mem, mem)),
            (resource.RLIMIT_CPU, (cpu, cpu)),
            (resource.RLIMIT_FSIZE, (fsize, fsize)),
        ):
            try:
                resource.setrlimit(lim, val)
            except Exception:
                pass

    sb_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
    }

    with tempfile.TemporaryDirectory(prefix="rlvr_sb_") as td:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", linux_guest],
                input=payload,
                cwd=td,
                env=sb_env,
                capture_output=True,
                timeout=eff_deadline + 1,
                preexec_fn=_limits,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "passed": False, "tests_passed": 0, "tests": n_tests}
        except Exception:
            return {"status": "runtime_err", "passed": False, "tests_passed": 0, "tests": n_tests}
    if proc.returncode != 0:
        return {"status": "runtime_err", "passed": False, "tests_passed": 0, "tests": n_tests}
    for line in proc.stdout.decode(errors="replace").splitlines():
        if line.startswith("RESULT:"):
            try:
                verdicts, _ = json.loads(line[7:])
            except Exception:
                return {"status": "parse_err", "passed": False, "tests_passed": 0, "tests": n_tests}
            if not isinstance(verdicts, list):
                return {"status": "failed", "passed": False, "tests_passed": 0, "tests": n_tests}
            passed_cnt = sum(v is True for v in verdicts)
            all_pass = passed_cnt == n_tests and len(verdicts) == n_tests
            return {
                "status": "passed" if all_pass else ("timeout" if -3 in verdicts else "failed"),
                "passed": all_pass,
                "tests_passed": passed_cnt,
                "tests": n_tests,
            }
    return {"status": "no_result", "passed": False, "tests_passed": 0, "tests": n_tests}


def judge_code_wasi(
    problem: dict,
    code: str,
    timeout_s: int = 2,
    deadline_s: int | None = None,
    retries: int = 3,
) -> dict:
    """Execute `code` against `problem`'s unit tests (`inputs`/`outputs` or `test_code`) in WASI or Linux subprocess."""
    test_code = problem.get("test_code")
    if test_code:
        n_tests = 1
        if not code or not code.strip():
            return {"status": "no_code", "passed": False, "tests_passed": 0, "tests": n_tests}
        eff_deadline = deadline_s if deadline_s is not None else max(4, int(timeout_s) + 2)
        payload = json.dumps([
            problem.get("test_prelude") or "",
            code,
            test_code,
            problem.get("entry_point") or "",
            max(1, int(timeout_s)),
        ]).encode()
        guest_code = CHECK_GUEST
    else:
        ins = problem["inputs"]
        outs = problem["outputs"]
        n_tests = len(ins)
        if not code or not code.strip():
            return {"status": "no_code", "passed": False, "tests_passed": 0, "tests": n_tests}

        sample = {
            "input_output": json.dumps(
                {"inputs": ins, "outputs": outs, "fn_name": problem.get("fn_name")}
            )
        }
        judge_src = load_testing_util()
        eff_deadline = deadline_s if deadline_s is not None else min(8, (timeout_s + 1) * n_tests + 3)
        payload = json.dumps([judge_src, sample, code, timeout_s]).encode()
        guest_code = WASI_GUEST

    if os.name == "posix" and os.environ.get("INSTINCT_JUDGE_BACKEND", "wasi").strip().lower() == "linux_subprocess":
        return _judge_code_linux_subprocess(
            payload, n_tests, eff_deadline, guest_src=(CHECK_GUEST if test_code else None)
        )

    from wasi_python import run as wasi_run

    res = None
    for attempt in range(retries):
        try:
            wasi_kwargs = {"cache_dir": WASI_CACHE} if WASI_CACHE is not None else {}
            res = wasi_run(
                ["-c", guest_code],
                stdin=payload,
                root=False,
                deadline_s=eff_deadline,
                memory_bytes=512 * 1024 * 1024,
                **wasi_kwargs,
            )
        except Exception:
            if attempt + 1 < retries:
                time.sleep(0.05 * (attempt + 1))
                continue
            return {"status": "wasi_err", "passed": False, "tests_passed": 0, "tests": n_tests}
        if res.trapped:
            return {"status": "timeout", "passed": False, "tests_passed": 0, "tests": n_tests}
        if res.exit_code != 0:
            err_txt = res.stderr.decode(errors="replace") if getattr(res, "stderr", None) else ""
            if attempt + 1 < retries and (
                "PermissionError" in err_txt or "python315.zip" in err_txt or not err_txt.strip()
            ):
                time.sleep(0.05 * (attempt + 1))
                continue
            return {"status": "runtime_err", "passed": False, "tests_passed": 0, "tests": n_tests}
        break

    if res is None:
        return {"status": "wasi_err", "passed": False, "tests_passed": 0, "tests": n_tests}
    for line in res.stdout.decode(errors="replace").splitlines():
        if line.startswith("RESULT:"):
            try:
                verdicts, _ = json.loads(line[7:])
            except Exception:
                return {"status": "parse_err", "passed": False, "tests_passed": 0, "tests": n_tests}
            if not isinstance(verdicts, list):
                return {"status": "failed", "passed": False, "tests_passed": 0, "tests": n_tests}
            passed_cnt = sum(v is True for v in verdicts)
            all_pass = passed_cnt == n_tests and len(verdicts) == n_tests
            return {
                "status": "passed" if all_pass else ("timeout" if -3 in verdicts else "failed"),
                "passed": all_pass,
                "tests_passed": passed_cnt,
                "tests": n_tests,
            }
    return {"status": "no_result", "passed": False, "tests_passed": 0, "tests": n_tests}


def score_trajectory(
    problem: dict,
    raw_text: str,
    thinking: bool,
    reached_cap: bool,
    timeout_s: int = 2,
) -> dict:
    """Parse `<think>...</think>`, extract final fenced code, judge in WASI, and compute shaped reward."""
    n_tests_default = 1 if problem.get("test_code") else len(problem.get("inputs", []))
    if thinking:
        thought, closing, final = raw_text.partition("</think>")
        if not closing:
            return {
                "reward": -0.50,
                "passed": False,
                "status": "unclosed_think",
                "tests_passed": 0,
                "tests": n_tests_default,
                "code": "",
                "thought": thought,
                "rep_ratio": unique_5gram_ratio(thought),
            }
        code = extract_livecodebench_code(final)
        rep = unique_5gram_ratio(thought)
    else:
        thought = ""
        code = extract_livecodebench_code(raw_text)
        rep = 1.0

    if not code:
        return {
            "reward": -0.30,
            "passed": False,
            "status": "no_code",
            "tests_passed": 0,
            "tests": n_tests_default,
            "code": "",
            "thought": thought,
            "rep_ratio": rep,
        }

    verdict = judge_code_wasi(problem, code, timeout_s=timeout_s)
    empty_think = thinking and not thought.strip()
    if verdict["passed"]:
        r = 1.0
        if empty_think:
            r = 0.50
        elif thinking and rep < 0.50:
            # Digit-normalized 5-gram ratio naturally sits around 0.60-0.85 on clean
            # long coding CoTs (index/example tracing), so only discount genuinely
            # degenerate repetition loops while keeping passing rewards >> failed.
            r -= 0.15
    else:
        frac = verdict["tests_passed"] / max(verdict["tests"], 1)
        # Keep wrong closed answers strictly negative ([-0.35, -0.25]) so short
        # plausible wrong answers never outrank group baselines in mixed groups.
        r = -0.35 + 0.10 * frac
        if empty_think:
            r -= 0.15
        elif thinking and rep < 0.65:
            r -= 0.15
        if reached_cap:
            r -= 0.10
    return {
        "reward": float(r),
        "passed": verdict["passed"],
        "status": verdict["status"],
        "tests_passed": verdict["tests_passed"],
        "tests": verdict["tests"],
        "code": code,
        "thought": thought,
        "rep_ratio": rep,
    }

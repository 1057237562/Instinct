"""Standardized LiveCodeBench release_v6 (latest-175, test6.jsonl) generator + WASI judge.

Uses the shared MXFP8 E4M3 static KV cache (`model/mxfp8_cache.py`) and the upstream
LiveCodeBench `testing_util.py` judge inside isolated WASI guests with host-enforced
per-test wall-clock timeouts.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import secrets
import subprocess
import sys
import threading
from time import monotonic, perf_counter, sleep
import zlib

__package__ = "scripts"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for _wasi_deps in (REPO_ROOT / "dataset/eval_runtime/wasi_deps", REPO_ROOT / "tmp/humaneval_wasi_deps"):
    if _wasi_deps.is_dir():
        if str(_wasi_deps) not in sys.path:
            sys.path.insert(0, str(_wasi_deps))
        break
if not os.environ.get("WASI_PYTHON_CACHE", "").strip() and os.environ.get("WASI_USE_DEFAULT_CACHE") != "1":
    _wasi_cache = REPO_ROOT / "dataset/eval_runtime/wasi_cache"
    _wasi_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WASI_PYTHON_CACHE", str(_wasi_cache))

LCB_DIR = REPO_ROOT / "eval/livecodebench/native_sft_longrope128k_step1568_release_v6"
DATASET_META_PATH = LCB_DIR / "dataset.json"
TEST6_PATH = LCB_DIR / "dataset_direct/test6.jsonl"
TEST6_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
TIMEOUT = 6

GUEST = """
import json
import signal
import sys
import os
from time import monotonic

judge, sample, code, timeout, nonce = json.load(sys.stdin)
response = sys.stdout
diagnostic = sys.stderr
limit_started = None
def alarm(seconds):
    global limit_started
    now = monotonic()
    previous = limit_started
    limit_started = now if seconds else None
    print(nonce + (' start' if seconds else ' stop'), file=diagnostic, flush=True)
    if previous is not None and now - previous >= timeout:
        raise TimeoutError('Time Limit Exceeded')

if not hasattr(os, 'register_at_fork'):
    os.register_at_fork = lambda **callbacks: None
signal.alarm = alarm
space = {'__name__': 'livecodebench_wasi_judge'}
exec(compile(judge, '<upstream LiveCodeBench judge>', 'exec'), space)
sys.set_int_max_str_digits(50000)
try:
    results, metadata = space['run_test'](sample, test=code, timeout=timeout)
    payload = [results, metadata]
except TimeoutError as error:
    payload = [[-3], {'error_message': str(error), 'error_code': -3}]
except BaseException as error:
    payload = [[-4], {'error_message': type(error).__name__, 'error': str(error)[:500], 'error_code': -4}]
print(nonce + ' ' + json.dumps(payload, default=lambda v: v.item()), file=response, flush=True)
"""


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("LiveCodeBench payload must contain plain data")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def unique_5gram_ratio(text: str) -> float:
    norm = re.sub(r"\d+", "#", text.lower())
    words = re.findall(r"[a-zA-Z_#]+", norm)
    if len(words) < 30:
        return 1.0
    total = len(words) - 4
    return len({tuple(words[i : i + 5]) for i in range(total)}) / total


def ensure_pth(weights_path: Path) -> Path:
    if weights_path.suffix == ".pth":
        return weights_path
    pth = weights_path.with_suffix(".pth")
    if not pth.is_file() or pth.stat().st_mtime < weights_path.stat().st_mtime:
        print(f"[convert] {weights_path} -> {pth}", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/convert_cublas_checkpoint.py"),
                "--input", str(weights_path),
                "--output", str(pth),
            ],
            check=True,
            env=env,
        )
    return pth


def _resolve_and_index_shards(split: str):
    """Verify shard SHA-256s and build a low-RAM byte-offset index `{qid: (shard, path, off, length)}`."""
    if split == "latest175":
        shard_specs = [("test6.jsonl", TEST6_SHA256)]
        expected_n = 175
        file_prefix = "latest"
    elif split == "full":
        meta = json.loads(DATASET_META_PATH.read_text(encoding="utf-8"))
        shard_specs = [(name, meta["sha256"][name]) for name in meta["rows"]]
        expected_n = sum(meta["rows"].values())
        file_prefix = "full"
    else:
        raise ValueError(f"Unknown split: {split!r}")

    verified_sha = {}
    index: dict[str, tuple[str, Path, int, int]] = {}
    qid_pat = re.compile(rb'"question_id"\s*:\s*"([^"]+)"')
    for name, expected_sha in shard_specs:
        sp = LCB_DIR / "dataset_direct" / name
        assert sp.is_file(), f"Missing shard: {sp}"
        h = hashlib.sha256()
        with sp.open("rb") as sf:
            off = 0
            for raw_line in sf:
                h.update(raw_line)
                n_bytes = len(raw_line)
                if raw_line.strip():
                    m = qid_pat.search(raw_line[:4096])
                    if m is not None:
                        qid = m.group(1).decode("utf-8")
                    else:
                        qid = str(json.loads(raw_line)["question_id"])
                    index[qid] = (name, sp, off, n_bytes)
                off += n_bytes
        got = h.hexdigest()
        assert got == expected_sha, f"Corrupt shard {sp}: expected {expected_sha}, got {got}"
        verified_sha[name] = expected_sha
    assert len(index) == expected_n, f"Expected {expected_n} indexed tasks, got {len(index)}"
    return index, verified_sha, expected_n, file_prefix


def _evaluate_one_wasi(wasi_run, judge_src: str, active: set, active_lock: threading.Lock, sample, tests: int, code: str):
    if not code:
        return {"status": "no_code", "passed": False, "tests": tests, "tests_passed": 0}
    nonce = secrets.token_hex(16)
    start_line, stop_line = (f"{nonce} {w}".encode() for w in ("start", "stop"))
    cancel = threading.Event()
    lock = threading.Lock()
    deadline = None
    pending_buf = b""

    def report_cb(chunk):
        nonlocal pending_buf, deadline
        if chunk.stream != "stderr":
            return
        parts = (pending_buf + chunk.data).split(b"\n")
        pending_buf = parts.pop()[-1024:]
        for line in parts:
            if line == start_line:
                with lock:
                    if deadline is None:
                        deadline = monotonic() + TIMEOUT
            elif line == stop_line:
                with lock:
                    deadline = None

    def watch():
        with lock:
            if deadline is not None and monotonic() > deadline:
                cancel.set()

    with active_lock:
        active.add(watch)
    try:
        payload = json.dumps([judge_src, sample, code, TIMEOUT, nonce]).encode()
        result = None
        for attempt in range(5):
            try:
                with lock:
                    deadline = None
                cancel.clear()
                pending_buf = b""
                result = wasi_run(
                    ["-c", GUEST],
                    stdin=payload,
                    root=False,
                    deadline_s=(TIMEOUT + 1) * tests + 5,
                    memory_bytes=1024**3,
                    output_bytes=64 * 1024,
                    output_keep="tail",
                    cancel=cancel,
                    on_output=report_cb,
                )
                break
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(0.15 * (attempt + 1))
    finally:
        with active_lock:
            active.remove(watch)
    if result.trapped:
        st = "timeout" if result.trapped in ("deadline", "cancelled") else "wasi_trap"
        return dict(status=st, passed=False, tests=tests, tests_passed=None, detail=result.trapped)
    prefix = (nonce + " ").encode()
    matching = [ln[len(prefix):] for ln in result.stdout.splitlines() if ln.startswith(prefix)]
    if result.exit_code or len(matching) != 1:
        return dict(status="judge_err", passed=False, tests=tests, tests_passed=0)
    verdicts, metadata = json.loads(matching[0])
    if not isinstance(verdicts, list):
        return dict(status="failed", passed=False, tests=tests, tests_passed=0, detail=metadata)
    cnt = sum(v is True for v in verdicts)
    passed = cnt == tests and len(verdicts) == tests
    st = "passed" if passed else ("timeout" if -3 in verdicts else "failed")
    return dict(status=st, passed=passed, tests=tests, tests_passed=cnt, detail=metadata)


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) pass@k estimator."""
    if n < k or k < 1:
        raise ValueError(f"Invalid pass@k parameters: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def parse_k(value: str) -> list[int]:
    ks = sorted({int(part) for part in value.replace(",", " ").split() if part.strip()})
    if not ks or min(ks) < 1:
        raise ValueError(f"Invalid --k list: {value!r}")
    return ks


def _aggregate_sample_records(sample_records: list[dict], num_samples: int) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in sample_records:
        grouped[str(rec["question_id"])].append(rec)
    task_records: list[dict] = []
    for qid in sorted(grouped):
        rows = sorted(grouped[qid], key=lambda r: int(r["sample"]))
        samples_seen = [int(r["sample"]) for r in rows]
        if samples_seen != list(range(num_samples)):
            raise ValueError(
                f"Task {qid} has incomplete/duplicate sample indices: expected 0..{num_samples - 1}, got {samples_seen}"
            )
        first = rows[0]
        passed_samples = sum(1 for r in rows if r["passed"])
        task_records.append({
            "question_id": qid,
            "platform": first["platform"],
            "difficulty": first["difficulty"],
            "contest_date": first["contest_date"],
            "shard": first["shard"],
            "num_samples": num_samples,
            "passed_samples": passed_samples,
            "passed": passed_samples > 0,
            "statuses": [r["status"] for r in rows],
            "tests": first["tests"],
            "tests_passed_list": [r["tests_passed"] for r in rows],
        })
    return task_records


def _write_metrics_report(
    out_dir: Path,
    split: str,
    file_prefix: str,
    inference: dict,
    verified_sha: dict,
    records: list[dict],
    scoring_seconds: float,
    *,
    num_samples: int = 1,
    ks: list[int] | None = None,
) -> dict:
    if num_samples > 1:
        sample_records = sorted(records, key=lambda r: (str(r["question_id"]), int(r["sample"])))
        sample_results_path = out_dir / f"{file_prefix}.sample_results.jsonl"
        sample_results_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_records) + "\n",
            encoding="utf-8",
        )
        task_records = _aggregate_sample_records(sample_records, num_samples)
        eligible_ks = sorted({k for k in (ks or [1, 5, 10]) if 1 <= k <= num_samples})
        if num_samples not in eligible_ks:
            eligible_ks.append(num_samples)
        if 1 not in eligible_ks:
            eligible_ks.insert(0, 1)

        def summarize(rows):
            n_tasks = len(rows)
            total_samples = sum(int(r["num_samples"]) for r in rows)
            passed_samples = sum(int(r["passed_samples"]) for r in rows)
            tasks_passed = sum(1 for r in rows if r["passed"])
            out = {
                "tasks": n_tasks,
                "samples": total_samples,
                "passed_samples": passed_samples,
                "tasks_passed": tasks_passed,
            }
            for k in eligible_ks:
                out[f"pass@{k}"] = (
                    sum(estimate_pass_at_k(int(r["num_samples"]), int(r["passed_samples"]), k) for r in rows)
                    / max(n_tasks, 1)
                )
            out["sample_outcomes"] = dict(Counter(st for r in rows for st in r["statuses"]))
            out["solved_count_histogram"] = {
                str(c): sum(1 for r in rows if int(r["passed_samples"]) == c)
                for c in range(num_samples + 1)
                if any(int(r["passed_samples"]) == c for r in rows)
            }
            return out
    else:
        task_records = sorted(records, key=lambda r: str(r["question_id"]))

        def summarize(rows):
            n = len(rows)
            c = sum(r["passed"] for r in rows)
            return {"tasks": n, "passed": c, "pass@1": c / n, "outcomes": dict(Counter(r["status"] for r in rows))}

    results_path = out_dir / f"{file_prefix}.results.jsonl"
    results_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in task_records) + "\n", encoding="utf-8")

    groups = {}
    group_fields = ("difficulty", "platform", "shard") if split == "full" else ("difficulty", "platform")
    for field in group_fields:
        g = defaultdict(list)
        for r in task_records:
            g[r[field]].append(r)
        groups[field] = {k: summarize(v) for k, v in sorted(g.items())}

    report = {
        **inference,
        "benchmark": "LiveCodeBench code generation",
        "release": "v6",
        "split": split,
        "dataset_sha256": verified_sha,
        "metrics": summarize(task_records),
        "breakdown": groups,
        "scoring_seconds": scoring_seconds,
    }
    (out_dir / f"{file_prefix}.metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== LCBv6 RESULTS ({out_dir.name}) ===", flush=True)
    print(json.dumps({
        "metrics": report["metrics"],
        "breakdown": report["breakdown"],
        "response_counts": report["response_counts"],
        "repetition_diagnostics": report["repetition_diagnostics"],
    }, indent=2), flush=True)
    return report


class StreamingWasiScorer:
    """Overlaps CPU WASI grading with GPU continuous-batching generation (low-RAM seek index)."""

    def __init__(
        self,
        split: str,
        workers: int = 8,
        *,
        num_samples: int = 1,
        ks: list[int] | None = None,
        cache_max_items: int = 64,
        cache_max_bytes: int = 256 * 1024 * 1024,
    ):
        self.split = split
        self.workers = workers
        self.num_samples = num_samples
        self.ks = ks or [1, 5, 10]
        self.index, self.verified_sha, self.expected_n, self.file_prefix = _resolve_and_index_shards(split)
        self.expected_total = self.expected_n * self.num_samples
        self.judge_src = (LCB_DIR / "upstream/lcb_runner/evaluation/testing_util.py").read_text(encoding="utf-8")
        self._active = set()
        self._active_lock = threading.Lock()
        self._stop = threading.Event()
        self._futures: dict = {}
        self._submitted: set[tuple[str, int]] = set()
        self._records: list[dict] = []
        self._pool: ThreadPoolExecutor | None = None
        self._watchdog: threading.Thread | None = None
        self._wasi_run = None
        self._t0 = 0.0
        self._cache: OrderedDict[str, tuple[dict, dict, int, int]] = OrderedDict()
        self._cache_bytes = 0
        self._cache_max_items = cache_max_items
        self._cache_max_bytes = cache_max_bytes
        self._cache_lock = threading.Lock()
        self._io_lock = threading.Lock()

    def __enter__(self):
        from wasi_python import run as wasi_run
        self._wasi_run = wasi_run
        self._t0 = monotonic()
        self._watchdog = threading.Thread(target=self._watch_jobs, daemon=True)
        self._watchdog.start()
        self._pool = ThreadPoolExecutor(max_workers=self.workers)
        return self

    def _watch_jobs(self):
        while not self._stop.wait(0.05):
            with self._active_lock:
                for fn in list(self._active):
                    fn()

    def _load_problem(self, qid: str) -> tuple[dict, dict, int]:
        with self._cache_lock:
            cached = self._cache.get(qid)
            if cached is not None:
                self._cache.move_to_end(qid)
                return cached[0], cached[1], cached[2]
        shard_name, shard_path, off, n_bytes = self.index[qid]
        raw_line = b""
        for attempt in range(6):
            try:
                with self._io_lock:
                    with shard_path.open("rb") as sf:
                        sf.seek(off)
                        raw_line = sf.read(n_bytes)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                sleep(0.05 * (attempt + 1))
        prob = json.loads(raw_line)
        sample, tests = unpack_tests(prob)
        fields = {k: prob[k] for k in ("question_id", "platform", "difficulty", "contest_date")}
        fields["shard"] = shard_name
        entry_bytes = len(sample["input_output"])
        if entry_bytes <= self._cache_max_bytes // 2:
            with self._cache_lock:
                if qid not in self._cache:
                    while self._cache and (
                        len(self._cache) >= self._cache_max_items
                        or self._cache_bytes + entry_bytes > self._cache_max_bytes
                    ):
                        _, evicted = self._cache.popitem(last=False)
                        self._cache_bytes -= evicted[3]
                    self._cache[qid] = (fields, sample, tests, entry_bytes)
                    self._cache_bytes += entry_bytes
        return fields, sample, tests

    def _grade_sample(self, qid: str, sample_idx: int, code: str) -> dict:
        fields, sample, tests = self._load_problem(qid)
        verdict = _evaluate_one_wasi(
            self._wasi_run, self.judge_src, self._active, self._active_lock, sample, tests, code
        )
        out = {**fields, **verdict}
        if self.num_samples > 1:
            out["sample"] = sample_idx
        return out

    def submit(self, qid: str, code: str, sample_idx: int = 0) -> None:
        slot = (qid, sample_idx)
        if slot in self._submitted:
            return
        self._submitted.add(slot)
        fut = self._pool.submit(self._grade_sample, qid, sample_idx, code)
        self._futures[fut] = slot
        # Opportunistically harvest completed futures to keep memory flat.
        done_futs = [f for f in list(self._futures) if f.done()]
        for f in done_futs:
            self._futures.pop(f)
            self._records.append(f.result())

    def finish(self, out_dir: Path, inference: dict) -> dict:
        t_drain = monotonic()
        remaining = len(self._futures)
        step = 100 if self.num_samples > 1 else 25
        if remaining:
            print(
                f"[score:{self.split}] draining {remaining} remaining WASI jobs "
                f"({len(self._records)}/{self.expected_total} already done)...",
                flush=True,
            )
        for fut in as_completed(list(self._futures)):
            self._futures.pop(fut, None)
            self._records.append(fut.result())
            if len(self._records) % step == 0 or len(self._records) == self.expected_total:
                print(f"[score:{self.split}] {len(self._records)}/{self.expected_total}", flush=True)
        assert len(self._records) == self.expected_total, (
            f"Expected {self.expected_total} graded records, got {len(self._records)}"
        )
        drain_s = monotonic() - t_drain
        print(f"[score:{self.split}] pipelined drain finished in {drain_s:.1f}s", flush=True)
        return _write_metrics_report(
            out_dir,
            self.split,
            self.file_prefix,
            inference,
            self.verified_sha,
            self._records,
            drain_s,
            num_samples=self.num_samples,
            ks=self.ks,
        )

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=exc_type is not None)
        finally:
            self._stop.set()
            if self._watchdog is not None:
                self._watchdog.join()


def run_generation(
    pth: Path,
    tokenizer_path: Path,
    config_path: Path,
    out_dir: Path,
    *,
    thinking: bool,
    context: int,
    batch_size: int,
    split: str = "latest175",
    num_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 0,
    seed: int = 42,
    check_interval: int = 32,
    continuous: bool = True,
    paged: bool = True,
    scorer: StreamingWasiScorer | None = None,
    model_backend: str = "instinct",
) -> dict:
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if num_samples > 1 and temperature <= 0.0:
        raise ValueError("num_samples > 1 requires temperature > 0.0")
    # Windows DLL order: datasets before torch
    import datasets  # noqa: F401
    import torch
    import eval_llm
    import eval_batch
    import eval_report
    from model.inference_runtime import release_unfused_eval_projections
    from model.mxfp8_cache import generate_continuous, install

    out_dir.mkdir(parents=True, exist_ok=True)
    args = eval_llm.build_parser().parse_args([
        "--benchmark", "livecodebench",
        "--load_from", str(tokenizer_path),
        "--checkpoint_path", str(pth),
        "--config_path", str(config_path),
        "--device", "cuda",
        "--lcb_release_version", "release_v6",
        "--lcb_batch_size", str(batch_size),
        "--lcb_num_samples", str(num_samples),
        "--lcb_seed", str(seed),
        "--lcb_prompt_style", "chat",
        "--open_thinking", "1" if thinking else "0",
        "--temperature", str(temperature),
        "--top_p", str(top_p),
        "--max_new_tokens", str(context),
        "--lcb_dataset_path", str(LCB_DIR / "prompts.jsonl"),
    ])

    prompt_files = (LCB_DIR / "prompts.jsonl", LCB_DIR / "latest_prompts.jsonl")
    full = eval_llm.load_livecodebench_problems(args)
    assert len(full) == 1055
    if split == "latest175":
        selected_ids = {str(r["question_id"]) for r in read_jsonl(prompt_files[1])}
        assert len(selected_ids) == 175
        file_prefix = "latest"
    elif split == "full":
        selected_ids = {str(p["question_id"]) for p in full}
        assert len(selected_ids) == 1055
        file_prefix = "full"
    else:
        raise ValueError(f"Unknown split: {split!r} (expected latest175 or full)")

    t_load = perf_counter()
    eos_ids: list[int] = []
    if model_backend == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok_src = str(tokenizer_path) if tokenizer_path.is_dir() else str(pth)
        tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(pth),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
        ).to("cuda").eval()
        # Collect ALL EOS token IDs from generation_config and tokenizer (e.g. [1, 130073] for MiniCPM5-2B)
        raw_eos = []
        gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if isinstance(gc_eos, (list, tuple)):
            raw_eos.extend(int(x) for x in gc_eos)
        elif gc_eos is not None:
            raw_eos.append(int(gc_eos))
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            raw_eos.extend(int(x) for x in tokenizer.eos_token_id)
        elif tokenizer.eos_token_id is not None:
            raw_eos.append(int(tokenizer.eos_token_id))
        eos_ids = sorted(set(raw_eos))
        if tokenizer.pad_token_id is None and eos_ids:
            tokenizer.pad_token_id = eos_ids[0]
        tokenizer.padding_side = "left"
        torch.cuda.synchronize()
        load_seconds = perf_counter() - t_load
        max_pos = int(getattr(model.config, "max_position_embeddings", context) or context)
        assert max_pos >= context, f"Context {context} exceeds HF model max_position_embeddings {max_pos}"
        continuous = False
        clear_mxfp8 = lambda: None
        print(f"[Eval HF] Loaded {pth} (eos_ids={eos_ids}, pad_id={tokenizer.pad_token_id}, max_pos={max_pos})", flush=True)
    else:
        model, tokenizer = eval_llm.init_model(args)
        freed_bytes = release_unfused_eval_projections(model)
        if freed_bytes:
            print(f"[Eval] Released {freed_bytes / 2**30:.2f} GiB redundant unfused QKV/GateUp weights", flush=True)
        torch.cuda.synchronize()
        load_seconds = perf_counter() - t_load
        assert getattr(model, "_static_cache_ok", False), "Static cache must be enabled"
        assert model.config.max_position_embeddings >= context, (
            f"Context {context} exceeds model max_position_embeddings {model.config.max_position_embeddings}"
        )
        if not continuous:
            clear_mxfp8 = install(model, context, context)
        else:
            clear_mxfp8 = lambda: None
    prefix = "<think>"
    selected_problems = []
    jobs = []
    for idx, problem in enumerate(full):
        qid = str(problem["question_id"])
        if qid not in selected_ids:
            continue
        selected_problems.append(qid)
        text = eval_llm._livecodebench_input_text(args, tokenizer, problem)
        if thinking and not text.rstrip().endswith(prefix):
            raise ValueError("Chat template did not open <think>")
        if not thinking and text.rstrip().endswith(prefix):
            raise ValueError("Chat template unexpectedly opened <think>")
        width = len(tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"])
        if not 0 < width < context:
            raise ValueError(f"Question {qid} has {width} prompt tokens >= {context}")
        for sample_idx in range(num_samples):
            jobs.append(dict(
                task_id=qid,
                sample=sample_idx,
                index=idx * num_samples + sample_idx,
                text=text,
                prompt_tokens=width,
            ))
    by_slot = {(j["task_id"], j["sample"]): j for j in jobs}
    print(
        f"[gen:{split}:{'think' if thinking else 'nothink'}@{context}] "
        f"{len(selected_problems)} tasks x {num_samples} sample(s) = {len(jobs)} jobs, "
        f"T={temperature}, top_p={top_p}, seed={seed}, "
        f"max_prompt={max(j['prompt_tokens'] for j in jobs)}, "
        f"{'continuous_slots' if continuous else 'batch'}={batch_size}",
        flush=True,
    )

    if model_backend != "hf" and not continuous:
        model._static_cache_decode_headroom = context
        model_generate = model.generate
        context_width = decode_budget = 0

        def generate_in_context(*positional, **keywords):
            nonlocal context_width, decode_budget
            context_width = keywords["inputs"].shape[1]
            decode_budget = context - context_width
            if decode_budget <= 0:
                raise ValueError(f"Batch width {context_width} exceeds context {context}")
            keywords["max_new_tokens"] = decode_budget
            return model_generate(*positional, **keywords)

        model.generate = generate_in_context

    raw_path = out_dir / "responses.jsonl"
    completed: dict[tuple[str, int], dict] = {}
    if raw_path.is_file():
        saved_bytes = raw_path.read_bytes()
        if saved_bytes and not saved_bytes.endswith(b"\n"):
            boundary_byte = saved_bytes.rfind(b"\n") + 1
            (out_dir / "interrupted_response_tail.txt").write_bytes(saved_bytes[boundary_byte:])
            raw_path.write_bytes(saved_bytes[:boundary_byte])
        for row in read_jsonl(raw_path):
            slot = (str(row["question_id"]), int(row.get("sample", 0)))
            if slot in by_slot and row["prompt_tokens"] == by_slot[slot]["prompt_tokens"]:
                completed[slot] = row
        print(f"[gen] resumed {len(completed)}/{len(jobs)}", flush=True)
        if scorer is not None:
            for (qid, sample_idx), row in completed.items():
                scorer.submit(qid, row["code"], sample_idx)

    initial_slots = set(completed)
    pending = [j for j in jobs if (j["task_id"], j["sample"]) not in completed]
    log_every = 64 if num_samples > 1 else 32
    t0 = perf_counter()
    def _hf_generate_batches():
        sorted_jobs = sorted(pending, key=lambda j: j["prompt_tokens"])
        eos_set = set(eos_ids)
        for start in range(0, len(sorted_jobs), batch_size):
            batch_jobs = sorted_jobs[start : start + batch_size]
            enc = tokenizer(
                [j["text"] for j in batch_jobs],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to("cuda")
            attn_mask = enc["attention_mask"].to("cuda")
            ctx_w = int(input_ids.shape[1])
            budget = context - ctx_w
            if budget <= 0:
                raise ValueError(f"HF batch width {ctx_w} exceeds context {context}")
            gen_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=budget,
                do_sample=(temperature > 0.0),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tokenizer.eos_token_id),
                use_cache=True,
            )
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                if top_k > 0:
                    gen_kwargs["top_k"] = top_k
            torch.manual_seed(seed + start)
            torch.cuda.manual_seed_all(seed + start)
            with torch.inference_mode():
                out_ids = model.generate(**gen_kwargs)
            for bi, job in enumerate(batch_jobs):
                gen_toks = out_ids[bi, ctx_w:].tolist()
                # Trim at first stop token (any EOS ID) for exact token accounting,
                # and exclude the stop token itself when decoding so non-special
                # chat-stop tokens (e.g. MiniCPM5 <|im_end|>=130073) don't leak into text.
                cut_incl = len(gen_toks)
                cut_excl = len(gen_toks)
                for ti, tid in enumerate(gen_toks):
                    if tid in eos_set:
                        cut_excl = ti
                        cut_incl = ti + 1
                        break
                resp = tokenizer.decode(gen_toks[:cut_excl], skip_special_tokens=True)
                yield job, resp, cut_incl, ctx_w, budget

    if pending:
        with raw_path.open("a", encoding="utf-8") as raw:
            if model_backend == "hf":
                stream = _hf_generate_batches()
            elif continuous:
                stream = (
                    (job, response, count, job["prompt_tokens"], budget)
                    for job, response, count, budget in generate_continuous(
                        model,
                        tokenizer,
                        pending,
                        context=context,
                        batch_size=batch_size,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        check_interval=check_interval,
                        paged=paged,
                    )
                )
            else:
                stream = (
                    (job, response, count, context_width, decode_budget)
                    for job, response, count in eval_batch.generate_batches(
                        args, model, tokenizer, pending, batch_size, seed
                    )
                )
            for job, response, count, row_ctx_w, row_budget in stream:
                key = job["task_id"]
                sample_idx = int(job["sample"])
                slot = (key, sample_idx)
                thought, closing_tag, final = response.partition("</think>")
                thought = thought.replace(prefix, "").strip() if thinking else ""
                if thinking:
                    code = eval_llm.extract_livecodebench_code(final) if closing_tag else ""
                else:
                    code = eval_llm.extract_livecodebench_code(response)
                row = dict(
                    question_id=key,
                    sample=sample_idx,
                    prompt_tokens=job["prompt_tokens"],
                    batch_prompt_tokens=row_ctx_w,
                    token_budget=row_budget,
                    generated_tokens=count,
                    reached_context_limit=count == row_budget,
                    nonempty_thinking=bool(thought),
                    closed_thinking=bool(closing_tag),
                    has_final_code=bool(code),
                    code=code,
                    raw_response=response,
                )
                completed[slot] = row
                raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                raw.flush()
                if scorer is not None:
                    scorer.submit(key, code, sample_idx)
                if len(completed) % log_every == 0 or len(completed) == len(jobs):
                    dt = perf_counter() - t0
                    toks = sum(r["generated_tokens"] for s, r in completed.items() if s not in initial_slots)
                    print(
                        f"[gen:{'think' if thinking else 'nothink'}@{context}] "
                        f"{len(completed)}/{len(jobs)} ({toks/max(dt,1e-3):.0f} tok/s, {dt:.0f}s)",
                        flush=True,
                    )
        torch.cuda.synchronize()
    decode_time = perf_counter() - t0

    assert set(completed) == set(by_slot)
    generation = out_dir / f"{file_prefix}.generations.json"
    answers = [
        dict(
            question_id=qid,
            code_list=[completed[(qid, s)]["code"] for s in range(num_samples)],
        )
        for qid in selected_problems
    ]
    eval_llm._write_json_atomic(generation, answers)
    eval_report.compress_output(generation)

    total_tokens = sum(r["generated_tokens"] for r in completed.values())
    current_tokens = sum(r["generated_tokens"] for s, r in completed.items() if s not in initial_slots)
    outcomes = Counter()
    cap_u5, cls_u5 = [], []
    for r in completed.values():
        if r["nonempty_thinking"]:
            outcomes["nonempty_thinking"] += 1
        if r["closed_thinking"]:
            outcomes["closed_thinking"] += 1
            if thinking:
                cls_u5.append(unique_5gram_ratio(r["raw_response"].partition("</think>")[0]))
        if r["closed_thinking"] and r["nonempty_thinking"]:
            outcomes["nonempty_closed_thinking"] += 1
        if r["has_final_code"]:
            outcomes["has_final_code"] += 1
        if r["reached_context_limit"]:
            outcomes["reached_context_limit"] += 1
            cap_u5.append(unique_5gram_ratio(r["raw_response"]))

    peak_mem = torch.cuda.max_memory_allocated()
    report = {
        "checkpoint": str(pth),
        "checkpoint_sha256": digest(pth) if pth.is_file() else digest(config_path),
        "model_config": str(config_path),
        "model_config_sha256": digest(config_path),
        "tokenizer": str(tokenizer_path),
        "generation": dict(
            samples_per_task=num_samples,
            temperature=temperature,
            top_p=top_p if temperature > 0.0 else 1.0,
            open_thinking=thinking,
            prompt_style="chat",
            context_tokens=context,
            batch_size=batch_size,
            continuous_batching=continuous,
            paged_kv_cache=paged if continuous else False,
            kv_cache=(
                "HF DynamicCache (BF16)"
                if model_backend == "hf"
                else "MXFP8 E4M3 with one UE8M0 scale per 32 values (model/mxfp8_cache.py)"
            ),
            seed=seed,
            dtype=str(next(model.parameters()).dtype).removeprefix("torch."),
            gpu=torch.cuda.get_device_name(),
            extraction=("last fenced block after first </think>" if thinking else "last fenced block"),
        ),
        "generation_sha256": digest(generation),
        "responses_sha256": digest(raw_path),
        "model_load_seconds": load_seconds,
        "generation_seconds": decode_time,
        "generated_tokens": total_tokens,
        "generated_tokens_per_second": current_tokens / decode_time if decode_time else None,
        "token_limit_hits": outcomes["reached_context_limit"],
        "response_counts": dict(outcomes),
        "repetition_diagnostics": {
            "capped_severe_loop_lt_0_70": sum(u < 0.70 for u in cap_u5),
            "capped_median_uniq5": round(sorted(cap_u5)[len(cap_u5) // 2], 4) if cap_u5 else None,
            "closed_median_uniq5": round(sorted(cls_u5)[len(cls_u5) // 2], 4) if cls_u5 else None,
        },
        "prompt_tokens_min": min(j["prompt_tokens"] for j in jobs),
        "prompt_tokens_max": max(j["prompt_tokens"] for j in jobs),
        "peak_gpu_allocated_bytes": peak_mem,
    }
    (out_dir / "inference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    clear_mxfp8()
    if hasattr(model, "_decode_states_batched"):
        model._decode_states_batched.clear()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return report


def unpack_tests(row):
    value = row["private_test_cases"]
    if not value.lstrip().startswith("["):
        data = zlib.decompress(base64.b64decode(value))
        value = DataOnlyUnpickler(io.BytesIO(data)).load()
        if not isinstance(value, str):
            raise ValueError("Expected JSON string for private tests")
    tests = json.loads(row["public_test_cases"]) + json.loads(value)
    name = json.loads(row["metadata"]).get("func_name")
    return {
        "input_output": json.dumps(dict(
            inputs=[t["input"] for t in tests],
            outputs=[t["output"] for t in tests],
            fn_name=name,
        ))
    }, len(tests)


def score_wasi(
    out_dir: Path,
    workers: int = 8,
    split: str = "latest175",
    *,
    ks: list[int] | None = None,
) -> dict:
    from wasi_python import run as wasi_run

    judge_src = (LCB_DIR / "upstream/lcb_runner/evaluation/testing_util.py").read_text(encoding="utf-8")
    if split == "latest175":
        shard_specs = [("test6.jsonl", TEST6_SHA256)]
        expected_n = 175
        file_prefix = "latest"
    elif split == "full":
        meta = json.loads(DATASET_META_PATH.read_text(encoding="utf-8"))
        shard_specs = [(name, meta["sha256"][name]) for name in meta["rows"]]
        expected_n = sum(meta["rows"].values())
        file_prefix = "full"
    else:
        raise ValueError(f"Unknown split: {split!r}")

    shard_paths = []
    verified_sha = {}
    for name, expected_sha in shard_specs:
        sp = LCB_DIR / "dataset_direct" / name
        assert sp.is_file() and digest(sp) == expected_sha, f"Missing/corrupt {sp}"
        shard_paths.append((name, sp))
        verified_sha[name] = expected_sha

    generation = out_dir / f"{file_prefix}.generations.json"
    inference = json.loads((out_dir / "inference.json").read_bytes())
    answers = json.loads(generation.read_text(encoding="utf-8"))
    code_lists = {str(r["question_id"]): list(r["code_list"]) for r in answers}
    assert len(code_lists) == expected_n, f"Expected {expected_n} generations, got {len(code_lists)}"
    sample_counts = {len(v) for v in code_lists.values()}
    assert len(sample_counts) == 1, f"Inconsistent samples per task: {sample_counts}"
    num_samples = next(iter(sample_counts))
    expected_total = expected_n * num_samples

    active = set()
    active_lock = threading.Lock()
    stop = threading.Event()
    max_in_flight = 2 * workers

    def watch_jobs():
        while not stop.wait(0.05):
            with active_lock:
                for fn in list(active):
                    fn()

    watchdog = threading.Thread(target=watch_jobs, daemon=True)
    watchdog.start()
    t0 = monotonic()
    records = []
    step = 100 if num_samples > 1 else 25
    try:
        pending = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for shard_name, shard_path in shard_paths:
                with shard_path.open("rb") as sf:
                    for raw_line in sf:
                        if not raw_line.strip():
                            continue
                        prob = json.loads(raw_line)
                        qid = str(prob["question_id"])
                        sample, tests = unpack_tests(prob)
                        base_fields = {k: prob[k] for k in ("question_id", "platform", "difficulty", "contest_date")}
                        base_fields["shard"] = shard_name
                        for sample_idx, code in enumerate(code_lists[qid]):
                            fields = dict(base_fields)
                            if num_samples > 1:
                                fields["sample"] = sample_idx
                            fut = pool.submit(
                                _evaluate_one_wasi,
                                wasi_run,
                                judge_src,
                                active,
                                active_lock,
                                sample,
                                tests,
                                code,
                            )
                            pending[fut] = fields
                            if len(pending) >= max_in_flight:
                                done_fut = next(as_completed(pending))
                                records.append({**pending.pop(done_fut), **done_fut.result()})
                                if len(records) % step == 0:
                                    print(f"[score:{split}] {len(records)}/{expected_total}", flush=True)
            for fut in as_completed(pending):
                records.append({**pending[fut], **fut.result()})
                if len(records) % step == 0 or len(records) == expected_total:
                    print(f"[score:{split}] {len(records)}/{expected_total}", flush=True)
    finally:
        stop.set()
        watchdog.join()

    return _write_metrics_report(
        out_dir,
        split,
        file_prefix,
        inference,
        verified_sha,
        records,
        monotonic() - t0,
        num_samples=num_samples,
        ks=ks,
    )


def write_union_summary(
    out_prefix: str,
    mode_dirs: dict[str, Path],
    split: str = "latest175",
    *,
    num_samples: int = 1,
    expected_tasks: int | None = None,
) -> None:
    if len(mode_dirs) < 2:
        return
    file_prefix = "full" if split == "full" else "latest"
    per_mode = {}
    per_mode_metrics = {}
    meta_by_id = {}
    per_mode_ids = {}
    for m, d in mode_dirs.items():
        rows = read_jsonl(d / f"{file_prefix}.results.jsonl")
        per_mode[m] = {r["question_id"] for r in rows if r["passed"]}
        per_mode_ids[m] = {r["question_id"] for r in rows}
        for r in rows:
            meta_by_id[r["question_id"]] = (r["difficulty"], r["platform"])
        metrics_path = d / f"{file_prefix}.metrics.json"
        if metrics_path.is_file():
            per_mode_metrics[m] = json.loads(metrics_path.read_text(encoding="utf-8")).get("metrics", {})
    id_sets = list(per_mode_ids.values())
    if not id_sets or any(len(s) == 0 for s in id_sets) or any(s != id_sets[0] for s in id_sets[1:]):
        counts_str = {m: len(s) for m, s in per_mode_ids.items()}
        raise RuntimeError(
            f"Incomplete or mismatched mode task ID sets for split={split!r}: {counts_str}"
        )
    if expected_tasks is not None and len(id_sets[0]) != expected_tasks:
        raise RuntimeError(
            f"Incomplete split={split!r} task count: got {len(id_sets[0])}, expected {expected_tasks}"
        )
    total_n = len(id_sets[0])
    union = set().union(*per_mode.values())
    platforms = sorted({v[1] for v in meta_by_id.values()})
    summary = {
        "split": split,
        "tasks": total_n,
        "samples_per_task_per_mode": num_samples,
        "modes": {m: len(s) for m, s in per_mode.items()},
        "union_passed": len(union),
        "union_pass_rate" if num_samples > 1 else "union_pass1": round(len(union) / max(total_n, 1), 4),
        "by_difficulty": {
            diff: {
                "passed": sum(1 for k in union if meta_by_id[k][0] == diff),
                "tasks": sum(1 for v in meta_by_id.values() if v[0] == diff),
            }
            for diff in ("easy", "medium", "hard")
        },
        "by_platform": {
            plat: {
                "passed": sum(1 for k in union if meta_by_id[k][1] == plat),
                "tasks": sum(1 for v in meta_by_id.values() if v[1] == plat),
            }
            for plat in platforms
        },
    }
    if num_samples > 1 and per_mode_metrics:
        summary["mode_pass_k"] = {
            m: {k: v for k, v in met.items() if k.startswith("pass@") or k in ("tasks_passed", "passed_samples")}
            for m, met in per_mode_metrics.items()
        }
    p = Path(f"{out_prefix}_full1055_union_summary.json" if split == "full" else f"{out_prefix}_union_summary.json")
    p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== LCBv6 UNION SUMMARY ({p.name}) ===\n{json.dumps(summary, indent=2)}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, help="Path to `.npz`/`.pth` weights (or HF model directory when --model_backend hf)")
    p.add_argument("--model_backend", choices=["instinct", "hf"], default="instinct", help="Model loader backend (default: instinct; use hf for external teachers like MiniCPM5-2B)")
    p.add_argument("--tokenizer", default="model_v3", help="Tokenizer directory (default: model_v3)")
    p.add_argument("--config_path", default=None, help="Model JSON config (auto-detected from sibling .json if omitted)")
    p.add_argument("--out_prefix", required=True, help="Output directory prefix under eval/livecodebench/")
    p.add_argument("--split", choices=["latest175", "full"], default="latest175",
                   help="Dataset split: latest175 (test6.jsonl, 175 tasks) or full (all 6 shards, 1,055 tasks)")
    p.add_argument("--modes", default="nothink,think", help="Comma-separated modes: nothink, think, think16k, think32k, think64k")
    p.add_argument("--num_samples", type=int, default=1, help="Samples per task (e.g. 10 for pass@10)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0=greedy; required >0 when --num_samples > 1)")
    p.add_argument("--top_p", type=float, default=0.95, help="Nucleus sampling top_p (used when --temperature > 0)")
    p.add_argument("--top_k", type=int, default=0, help="Optional top_k cap before top_p sampling (0 = exact full-vocab top_p)")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed for sampled generation")
    p.add_argument("--k", default="1,5,10", help="Comma-separated pass@K values to report when --num_samples > 1")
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
    p.add_argument("--check_interval", type=int, default=32, help="Decode tokens between host EOS/refill checks in continuous batching")
    p.add_argument("--no_continuous", action="store_true", help="Disable continuous slot-refill batching (use legacy static batches)")
    p.add_argument("--no_paged", action="store_true", help="Disable paged MXFP8 KV cache (use fixed-slab static continuous pool)")
    p.add_argument("--no_pipeline_wasi", action="store_true", help="Disable overlapping CPU WASI grading with GPU generation")
    p.add_argument("--score_only", action="store_true", help="Skip generation and re-score existing generations.json files")
    p.add_argument("--generate_only", action="store_true", help="Run generation only and save generations.json/responses.jsonl without WASI scoring")
    p.add_argument("--skip_existing", action="store_true", help="Skip modes whose metrics JSON is already complete")
    p.add_argument("--wasi_workers", type=int, default=8)
    return p


def main():
    args = build_parser().parse_args()
    if args.num_samples < 1:
        raise ValueError(f"--num_samples must be >= 1, got {args.num_samples}")
    if args.num_samples > 1 and args.temperature <= 0.0 and not args.score_only:
        raise ValueError("--num_samples > 1 requires --temperature > 0.0")
    if args.temperature < 0.0:
        raise ValueError(f"--temperature must be >= 0.0, got {args.temperature}")
    if not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top_p must be in (0, 1], got {args.top_p}")
    ks = parse_k(args.k)

    pth = (
        ensure_pth(Path(args.weights))
        if (not args.score_only and args.model_backend != "hf")
        else Path(args.weights)
    )
    tok_path = Path(args.tokenizer)
    if not tok_path.is_absolute():
        tok_path = REPO_ROOT / tok_path
    cfg_path = Path(args.config_path) if args.config_path else (pth / "config.json" if args.model_backend == "hf" else pth.with_suffix(".json"))
    if not args.score_only and not cfg_path.is_file():
        raise FileNotFoundError(f"Model config JSON not found: {cfg_path}; pass --config_path explicitly")
    weights_sig = digest(pth) if pth.is_file() else digest(cfg_path)

    split_tag = "full1055" if args.split == "full" else "latest175"
    file_prefix = "full" if args.split == "full" else "latest"
    continuous = not args.no_continuous
    paged = not args.no_paged
    pipeline_wasi = not args.no_pipeline_wasi
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    mode_cfg = {
        "nothink": (False, args.ctx_nothink, args.batch_nothink),
        "think": (True, args.ctx_think, args.batch_think),
        "think16k": (True, args.ctx_think16k, args.batch_think16k),
        "think32k": (True, args.ctx_think32k, args.batch_think32k),
        "think64k": (True, args.ctx_think64k, args.batch_think64k),
    }
    mode_dirs = {}
    for m in modes:
        if m not in mode_cfg:
            raise ValueError(f"Unknown mode: {m!r} (expected nothink, think, think16k, think32k, think64k)")
        thinking, ctx, bsz = mode_cfg[m]
        tag = "think" if thinking else "nothink"
        out_dir = Path(f"{args.out_prefix}_{tag}_ctx{ctx}_{split_tag}")
        expected_sig = {
            "weights_sig": weights_sig,
            "model_backend": args.model_backend,
            "tokenizer": str(tok_path.name),
            "split": args.split,
            "thinking": thinking,
            "context": ctx,
            "num_samples": args.num_samples,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
        }
        sig_path = out_dir / f"{file_prefix}.run_signature.json"
        can_reuse = False
        if args.skip_existing and (out_dir / f"{file_prefix}.metrics.json").is_file() and sig_path.is_file():
            try:
                can_reuse = json.loads(sig_path.read_text(encoding="utf-8")) == expected_sig
            except Exception:
                can_reuse = False
            if not can_reuse:
                raise RuntimeError(
                    f"--skip_existing refused: signature mismatch in {sig_path}; use a fresh --out_prefix"
                )
        if can_reuse:
            print(f"[skip_existing] verified & reusing {out_dir / f'{file_prefix}.metrics.json'}", flush=True)
        elif args.score_only:
            score_wasi(out_dir, workers=args.wasi_workers, split=args.split, ks=ks)
        elif args.generate_only:
            run_generation(
                pth, tok_path, cfg_path, out_dir,
                thinking=thinking, context=ctx, batch_size=bsz,
                split=args.split, num_samples=args.num_samples,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
                check_interval=args.check_interval,
                continuous=continuous, paged=paged,
                model_backend=args.model_backend,
            )
            sig_path.write_text(json.dumps(expected_sig, indent=2), encoding="utf-8")
        elif pipeline_wasi:
            with StreamingWasiScorer(args.split, workers=args.wasi_workers, num_samples=args.num_samples, ks=ks) as scorer:
                inference = run_generation(
                    pth, tok_path, cfg_path, out_dir,
                    thinking=thinking, context=ctx, batch_size=bsz,
                    split=args.split, num_samples=args.num_samples,
                    temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
                    check_interval=args.check_interval,
                    continuous=continuous, paged=paged, scorer=scorer,
                    model_backend=args.model_backend,
                )
                scorer.finish(out_dir, inference)
            sig_path.write_text(json.dumps(expected_sig, indent=2), encoding="utf-8")
        else:
            run_generation(
                pth, tok_path, cfg_path, out_dir,
                thinking=thinking, context=ctx, batch_size=bsz,
                split=args.split, num_samples=args.num_samples,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
                check_interval=args.check_interval,
                continuous=continuous, paged=paged,
                model_backend=args.model_backend,
            )
            score_wasi(out_dir, workers=args.wasi_workers, split=args.split, ks=ks)
            sig_path.write_text(json.dumps(expected_sig, indent=2), encoding="utf-8")
        mode_dirs[m] = out_dir

    if not args.generate_only:
        write_union_summary(
            args.out_prefix,
            mode_dirs,
            split=args.split,
            num_samples=args.num_samples,
            expected_tasks=(1055 if args.split == "full" else 175),
        )


if __name__ == "__main__":
    main()

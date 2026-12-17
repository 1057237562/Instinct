"""Standardized LiveCodeBench release_v6 (latest-175, test6.jsonl) generator + WASI judge.

Uses the shared MXFP8 E4M3 static KV cache (`model/mxfp8_cache.py`) and the upstream
LiveCodeBench `testing_util.py` judge inside isolated WASI guests with host-enforced
per-test wall-clock timeouts.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import re
import secrets
import subprocess
import sys
import threading
from time import monotonic, perf_counter
import zlib

__package__ = "scripts"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_WASI_DEPS = REPO_ROOT / "tmp/humaneval_wasi_deps"
if _WASI_DEPS.is_dir() and str(_WASI_DEPS) not in sys.path:
    sys.path.insert(0, str(_WASI_DEPS))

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


def _write_metrics_report(out_dir: Path, split: str, file_prefix: str, inference: dict, verified_sha: dict, records: list[dict], scoring_seconds: float) -> dict:
    results_path = out_dir / f"{file_prefix}.results.jsonl"
    results_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    def summarize(rows):
        n = len(rows)
        c = sum(r["passed"] for r in rows)
        return {"tasks": n, "passed": c, "pass@1": c / n, "outcomes": dict(Counter(r["status"] for r in rows))}

    groups = {}
    group_fields = ("difficulty", "platform", "shard") if split == "full" else ("difficulty", "platform")
    for field in group_fields:
        g = defaultdict(list)
        for r in records:
            g[r[field]].append(r)
        groups[field] = {k: summarize(v) for k, v in sorted(g.items())}

    report = {
        **inference,
        "benchmark": "LiveCodeBench code generation",
        "release": "v6",
        "split": split,
        "dataset_sha256": verified_sha,
        "metrics": summarize(records),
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

    def __init__(self, split: str, workers: int = 8):
        self.split = split
        self.workers = workers
        self.index, self.verified_sha, self.expected_n, self.file_prefix = _resolve_and_index_shards(split)
        self.judge_src = (LCB_DIR / "upstream/lcb_runner/evaluation/testing_util.py").read_text(encoding="utf-8")
        self._active = set()
        self._active_lock = threading.Lock()
        self._stop = threading.Event()
        self._futures: dict = {}
        self._submitted: set[str] = set()
        self._records: list[dict] = []
        self._pool: ThreadPoolExecutor | None = None
        self._watchdog: threading.Thread | None = None
        self._wasi_run = None
        self._t0 = 0.0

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

    def _grade_qid(self, qid: str, code: str) -> dict:
        shard_name, shard_path, off, n_bytes = self.index[qid]
        with shard_path.open("rb") as sf:
            sf.seek(off)
            raw_line = sf.read(n_bytes)
        prob = json.loads(raw_line)
        sample, tests = unpack_tests(prob)
        fields = {k: prob[k] for k in ("question_id", "platform", "difficulty", "contest_date")}
        fields["shard"] = shard_name
        verdict = _evaluate_one_wasi(
            self._wasi_run, self.judge_src, self._active, self._active_lock, sample, tests, code
        )
        return {**fields, **verdict}

    def submit(self, qid: str, code: str) -> None:
        if qid in self._submitted:
            return
        self._submitted.add(qid)
        fut = self._pool.submit(self._grade_qid, qid, code)
        self._futures[fut] = qid
        # Opportunistically harvest completed futures to keep memory flat.
        done_futs = [f for f in list(self._futures) if f.done()]
        for f in done_futs:
            self._futures.pop(f)
            self._records.append(f.result())

    def finish(self, out_dir: Path, inference: dict) -> dict:
        t_drain = monotonic()
        remaining = len(self._futures)
        if remaining:
            print(f"[score:{self.split}] draining {remaining} remaining WASI jobs...", flush=True)
        for fut in as_completed(list(self._futures)):
            self._futures.pop(fut, None)
            self._records.append(fut.result())
            if len(self._records) % 25 == 0 or len(self._records) == self.expected_n:
                print(f"[score:{self.split}] {len(self._records)}/{self.expected_n}", flush=True)
        assert len(self._records) == self.expected_n, (
            f"Expected {self.expected_n} graded records, got {len(self._records)}"
        )
        drain_s = monotonic() - t_drain
        print(f"[score:{self.split}] pipelined drain finished in {drain_s:.1f}s", flush=True)
        return _write_metrics_report(
            out_dir, self.split, self.file_prefix, inference, self.verified_sha, self._records, drain_s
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
    continuous: bool = True,
    paged: bool = True,
    scorer: StreamingWasiScorer | None = None,
) -> dict:
    # Windows DLL order: datasets before torch
    import datasets  # noqa: F401
    import torch
    import eval_llm
    import eval_batch
    import eval_report
    from model.inference_runtime import release_unfused_eval_projections
    from model.mxfp8_cache import generate_continuous_greedy, install

    out_dir.mkdir(parents=True, exist_ok=True)
    args = eval_llm.build_parser().parse_args([
        "--benchmark", "livecodebench",
        "--load_from", str(tokenizer_path),
        "--checkpoint_path", str(pth),
        "--config_path", str(config_path),
        "--device", "cuda",
        "--lcb_release_version", "release_v6",
        "--lcb_batch_size", str(batch_size),
        "--lcb_num_samples", "1",
        "--lcb_seed", "42",
        "--lcb_prompt_style", "chat",
        "--open_thinking", "1" if thinking else "0",
        "--temperature", "0",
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
    jobs = []
    for idx, problem in enumerate(full):
        qid = str(problem["question_id"])
        if qid not in selected_ids:
            continue
        text = eval_llm._livecodebench_input_text(args, tokenizer, problem)
        if thinking and not text.rstrip().endswith(prefix):
            raise ValueError("Chat template did not open <think>")
        if not thinking and text.rstrip().endswith(prefix):
            raise ValueError("Chat template unexpectedly opened <think>")
        width = len(tokenizer(text, truncation=False)["input_ids"])
        if not 0 < width < context:
            raise ValueError(f"Question {qid} has {width} prompt tokens >= {context}")
        jobs.append(dict(task_id=qid, index=idx, text=text, prompt_tokens=width))
    by_id = {j["task_id"]: j for j in jobs}
    print(
        f"[gen:{split}:{'think' if thinking else 'nothink'}@{context}] {len(jobs)} prompts, "
        f"max_prompt={max(j['prompt_tokens'] for j in jobs)}, "
        f"{'continuous_slots' if continuous else 'batch'}={batch_size}",
        flush=True,
    )

    if not continuous:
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
    completed = {}
    if raw_path.is_file():
        for row in read_jsonl(raw_path):
            k = row["question_id"]
            if k in by_id and row["prompt_tokens"] == by_id[k]["prompt_tokens"]:
                completed[k] = row
        print(f"[gen] resumed {len(completed)}/{len(jobs)}", flush=True)
        if scorer is not None:
            for k, row in completed.items():
                scorer.submit(k, row["code"])

    initial_ids = set(completed)
    pending = [j for j in jobs if j["task_id"] not in completed]
    t0 = perf_counter()
    if pending:
        with raw_path.open("a", encoding="utf-8") as raw:
            if continuous:
                stream = (
                    (job, response, count, job["prompt_tokens"], budget)
                    for job, response, count, budget in generate_continuous_greedy(
                        model, tokenizer, pending, context=context, batch_size=batch_size,
                        check_interval=16, paged=paged,
                    )
                )
            else:
                stream = (
                    (job, response, count, context_width, decode_budget)
                    for job, response, count in eval_batch.generate_batches(
                        args, model, tokenizer, pending, batch_size, 42
                    )
                )
            for job, response, count, row_ctx_w, row_budget in stream:
                key = job["task_id"]
                thought, closing_tag, final = response.partition("</think>")
                thought = thought.replace(prefix, "").strip() if thinking else ""
                if thinking:
                    code = eval_llm.extract_livecodebench_code(final) if closing_tag else ""
                else:
                    code = eval_llm.extract_livecodebench_code(response)
                row = dict(
                    question_id=key,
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
                completed[key] = row
                raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                raw.flush()
                if scorer is not None:
                    scorer.submit(key, code)
                if len(completed) % 32 == 0 or len(completed) == len(jobs):
                    dt = perf_counter() - t0
                    toks = sum(r["generated_tokens"] for k, r in completed.items() if k not in initial_ids)
                    print(
                        f"[gen:{'think' if thinking else 'nothink'}@{context}] "
                        f"{len(completed)}/{len(jobs)} ({toks/max(dt,1e-3):.0f} tok/s, {dt:.0f}s)",
                        flush=True,
                    )
        torch.cuda.synchronize()
    decode_time = perf_counter() - t0

    assert set(completed) == set(by_id)
    generation = out_dir / f"{file_prefix}.generations.json"
    answers = [dict(question_id=j["task_id"], code_list=[completed[j["task_id"]]["code"]]) for j in jobs]
    eval_llm._write_json_atomic(generation, answers)
    eval_report.compress_output(generation)

    total_tokens = sum(r["generated_tokens"] for r in completed.values())
    current_tokens = sum(r["generated_tokens"] for k, r in completed.items() if k not in initial_ids)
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
        "checkpoint_sha256": digest(pth),
        "model_config": str(config_path),
        "model_config_sha256": digest(config_path),
        "tokenizer": str(tokenizer_path),
        "generation": dict(
            samples_per_task=1,
            temperature=0.0,
            open_thinking=thinking,
            prompt_style="chat",
            context_tokens=context,
            batch_size=batch_size,
            continuous_batching=continuous,
            paged_kv_cache=paged if continuous else False,
            kv_cache="MXFP8 E4M3 with one UE8M0 scale per 32 values (model/mxfp8_cache.py)",
            seed=42,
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


def score_wasi(out_dir: Path, workers: int = 8, split: str = "latest175") -> dict:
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
    codes = {r["question_id"]: r["code_list"][0] for r in answers}
    assert len(codes) == expected_n, f"Expected {expected_n} generations, got {len(codes)}"

    active = set()
    active_lock = threading.Lock()
    stop = threading.Event()
    max_in_flight = 2 * workers

    def watch_jobs():
        while not stop.wait(0.05):
            with active_lock:
                for fn in list(active):
                    fn()

    def evaluate_one(sample, tests, code):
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

    watchdog = threading.Thread(target=watch_jobs, daemon=True)
    watchdog.start()
    t0 = monotonic()
    records = []
    try:
        pending = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for shard_name, shard_path in shard_paths:
                with shard_path.open("rb") as sf:
                    for raw_line in sf:
                        if not raw_line.strip():
                            continue
                        prob = json.loads(raw_line)
                        qid = prob["question_id"]
                        sample, tests = unpack_tests(prob)
                        fields = {k: prob[k] for k in ("question_id", "platform", "difficulty", "contest_date")}
                        fields["shard"] = shard_name
                        pending[pool.submit(evaluate_one, sample, tests, codes[qid])] = fields
                        if len(pending) >= max_in_flight:
                            fut = next(as_completed(pending))
                            records.append({**pending.pop(fut), **fut.result()})
                            if len(records) % 25 == 0:
                                print(f"[score:{split}] {len(records)}/{expected_n}", flush=True)
            for fut in as_completed(pending):
                records.append({**pending[fut], **fut.result()})
                if len(records) % 25 == 0 or len(records) == expected_n:
                    print(f"[score:{split}] {len(records)}/{expected_n}", flush=True)
    finally:
        stop.set()
        watchdog.join()

    results_path = out_dir / f"{file_prefix}.results.jsonl"
    results_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    def summarize(rows):
        n = len(rows)
        c = sum(r["passed"] for r in rows)
        return {"tasks": n, "passed": c, "pass@1": c / n, "outcomes": dict(Counter(r["status"] for r in rows))}

    groups = {}
    group_fields = ("difficulty", "platform", "shard") if split == "full" else ("difficulty", "platform")
    for field in group_fields:
        g = defaultdict(list)
        for r in records:
            g[r[field]].append(r)
        groups[field] = {k: summarize(v) for k, v in sorted(g.items())}

    report = {
        **inference,
        "benchmark": "LiveCodeBench code generation",
        "release": "v6",
        "split": split,
        "dataset_sha256": verified_sha,
        "metrics": summarize(records),
        "breakdown": groups,
        "scoring_seconds": monotonic() - t0,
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


def write_union_summary(out_prefix: str, mode_dirs: dict[str, Path], split: str = "latest175") -> None:
    if len(mode_dirs) < 2:
        return
    file_prefix = "full" if split == "full" else "latest"
    per_mode = {}
    meta_by_id = {}
    for m, d in mode_dirs.items():
        rows = read_jsonl(d / f"{file_prefix}.results.jsonl")
        per_mode[m] = {r["question_id"] for r in rows if r["passed"]}
        for r in rows:
            meta_by_id[r["question_id"]] = (r["difficulty"], r["platform"])
    total_n = len(meta_by_id)
    union = set().union(*per_mode.values())
    platforms = sorted({v[1] for v in meta_by_id.values()})
    summary = {
        "split": split,
        "tasks": total_n,
        "modes": {m: len(s) for m, s in per_mode.items()},
        "union_passed": len(union),
        "union_pass1": round(len(union) / max(total_n, 1), 4),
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
    p = Path(f"{out_prefix}_full1055_union_summary.json" if split == "full" else f"{out_prefix}_union_summary.json")
    p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== LCBv6 UNION SUMMARY ({p.name}) ===\n{json.dumps(summary, indent=2)}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, help="Path to `.npz` or `.pth` weights")
    p.add_argument("--tokenizer", default="model_v3", help="Tokenizer directory (default: model_v3)")
    p.add_argument("--config_path", default=None, help="Model JSON config (auto-detected from sibling .json if omitted)")
    p.add_argument("--out_prefix", required=True, help="Output directory prefix under eval/livecodebench/")
    p.add_argument("--split", choices=["latest175", "full"], default="latest175",
                   help="Dataset split: latest175 (test6.jsonl, 175 tasks) or full (all 6 shards, 1,055 tasks)")
    p.add_argument("--modes", default="nothink,think", help="Comma-separated modes: nothink, think, think16k")
    p.add_argument("--ctx_nothink", type=int, default=4096)
    p.add_argument("--ctx_think", type=int, default=8192)
    p.add_argument("--ctx_think16k", type=int, default=16384)
    p.add_argument("--batch_nothink", type=int, default=105)
    p.add_argument("--batch_think", type=int, default=105)
    p.add_argument("--batch_think16k", type=int, default=70)
    p.add_argument("--no_continuous", action="store_true", help="Disable continuous slot-refill batching (use legacy static batches)")
    p.add_argument("--no_paged", action="store_true", help="Disable paged MXFP8 KV cache (use fixed-slab static continuous pool)")
    p.add_argument("--no_pipeline_wasi", action="store_true", help="Disable overlapping CPU WASI grading with GPU generation")
    p.add_argument("--skip_existing", action="store_true", help="Skip modes whose metrics JSON is already complete")
    p.add_argument("--wasi_workers", type=int, default=8)
    return p


def main():
    args = build_parser().parse_args()
    pth = ensure_pth(Path(args.weights))
    tok_path = Path(args.tokenizer)
    if not tok_path.is_absolute():
        tok_path = REPO_ROOT / tok_path
    cfg_path = Path(args.config_path) if args.config_path else pth.with_suffix(".json")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Model config JSON not found: {cfg_path}; pass --config_path explicitly")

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
    }
    mode_dirs = {}
    for m in modes:
        if m not in mode_cfg:
            raise ValueError(f"Unknown mode: {m!r} (expected nothink, think, think16k)")
        thinking, ctx, bsz = mode_cfg[m]
        tag = "think" if thinking else "nothink"
        out_dir = Path(f"{args.out_prefix}_{tag}_ctx{ctx}_{split_tag}")
        if args.skip_existing and (out_dir / f"{file_prefix}.metrics.json").is_file():
            print(f"[skip_existing] reusing {out_dir / f'{file_prefix}.metrics.json'}", flush=True)
        elif pipeline_wasi:
            with StreamingWasiScorer(args.split, workers=args.wasi_workers) as scorer:
                inference = run_generation(
                    pth, tok_path, cfg_path, out_dir,
                    thinking=thinking, context=ctx, batch_size=bsz,
                    split=args.split, continuous=continuous, paged=paged, scorer=scorer,
                )
                scorer.finish(out_dir, inference)
        else:
            run_generation(
                pth, tok_path, cfg_path, out_dir,
                thinking=thinking, context=ctx, batch_size=bsz,
                split=args.split, continuous=continuous, paged=paged,
            )
            score_wasi(out_dir, workers=args.wasi_workers, split=args.split)
        mode_dirs[m] = out_dir

    write_union_summary(args.out_prefix, mode_dirs, split=args.split)


if __name__ == "__main__":
    main()

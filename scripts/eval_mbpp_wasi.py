"""Permanent WASI-sandboxed MBPP / MBPP+ v0.2.0 loader and EvalPlus grader.

Keeps all evaluation code, pinned EvalPlus v0.2.0 sources, reference oracles,
and WASI runtime dependencies in permanent repo/dataset paths (never `tmp/`).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_humaneval import read_jsonl  # noqa: E402

MBPP_DIR = REPO_ROOT / "dataset/mbpp"
EVAL_RUNTIME_DIR = REPO_ROOT / "dataset/eval_runtime"

DATASET_GZ_SHA256 = "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"
DATASET_PARQUET_SHA256 = "dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b"
REFERENCES_SHA256 = "98b059ffa28f7972004ffd58dfc5c2f3834184101fcac7a12bf70ac1c7890f65"

EVALPLUS_REVISION = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
EVALPLUS_PINNED_SHA256 = {
    "evalplus/sanitize.py": "0269b69cb27199bfd56d7a00aedc17df5c72f7e60f9d60281a958d9d3dbc50f0",
    "evalplus/syncheck.py": "3f9309720878e5bbed17ba5c75f8634cd28b0f7ddda69fb515b083fd5a64610e",
    "evalplus/eval/__init__.py": "3c833c39b842e33f251c83db4347e0a95191909f23b390c12d73ab29a28a4daf",
    "evalplus/eval/_special_oracle.py": "92b126b907ee493121b55de06f6a34058b6e18adc8cf1c48737eedcd83f24cdd",
    "evalplus/data/mbpp.py": "186e09b7b14dcf12ed259dfca1d6644a1c266c1bbac41c917fd3c0449a734b24",
}

SUITES = ("base", "plus")

GUEST_IMPORTS = """
from base64 import b64decode, b64encode
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from time import perf_counter
import json, pickle, sys
import numpy as np

class Sink:
    def write(self, text):
        return len(text)
    def flush(self):
        pass

sink = Sink()
"""

CHECK_BODY = """
entry_point, code, payload, atol, reference_code = json.load(sys.stdin)
inputs, expected, limits = pickle.loads(b64decode(payload))
index = None
try:
    with redirect_stdout(sink), redirect_stderr(sink):
        if reference_code:
            reference_namespace = {}
            exec(compile(reference_code, '<reference>', 'exec'), reference_namespace)
            reference_fn = reference_namespace[entry_point]
        namespace = {}
        exec(compile(code, '<candidate>', 'exec'), namespace)
        fn = namespace[entry_point]
        for index, (inp, limit) in enumerate(zip(inputs, limits)):
            if reference_code:
                exp = reference_fn(*deepcopy(inp))
                if entry_point in MBPP_OUTPUT_NOT_NONE_TASKS:
                    exp = exp is not None
            else:
                exp = expected[index]
            start = perf_counter()
            out = fn(*inp)
            if perf_counter() - start > limit:
                raise TimeoutError('Per-input time limit exceeded')
            atol = compare(entry_point, inp, out, exp, atol)
            del out, exp
except BaseException as error:
    print(json.dumps(dict(result='timed out' if isinstance(error, TimeoutError) else 'failed',
                          input=index, error_type=type(error).__name__, message=str(error)[:500])))
    sys.exit(1)
print(json.dumps({'result': 'passed'}))
"""

_ASSERTION_CALL_RE = re.compile(
    r"assertion\(\s*([A-Za-z_][A-Za-z0-9_]*)\(\*inp\),\s*[^,]+,\s*([0-9eE.+-]+)\s*\)"
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_wasi_deps_dir() -> Path | None:
    """Resolve permanent WASI runtime deps dir (preferring dataset/eval_runtime over legacy tmp/)."""
    candidates = [
        EVAL_RUNTIME_DIR / "wasi_deps",
        REPO_ROOT / "tmp/humaneval_wasi_deps",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return None


def resolve_wasi_cache_dir() -> Path | None:
    """Resolve persistent WASI compilation cache dir outside tmp/."""
    env_dir = os.environ.get("WASI_PYTHON_CACHE", "").strip()
    if os.environ.get("WASI_USE_DEFAULT_CACHE") == "1":
        return None
    if env_dir:
        cache = Path(env_dir)
    else:
        cache = EVAL_RUNTIME_DIR / "wasi_cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WASI_PYTHON_CACHE", str(cache))
    return cache


def ensure_wasi_on_path() -> None:
    deps = resolve_wasi_deps_dir()
    if deps is not None and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))


def run_wasi(
    argv: list[str],
    *,
    stdin: bytes | None = None,
    root: bool = False,
    deadline_s: float | None = None,
    memory_bytes: int | None = None,
    output_bytes: int | None = None,
    output_keep: str = "head",
):
    ensure_wasi_on_path()
    from wasi_python import run as wasi_run  # type: ignore

    cache_dir = resolve_wasi_cache_dir()
    kwargs: dict[str, Any] = {
        "stdin": stdin,
        "root": root,
        "deadline_s": deadline_s,
        "output_keep": output_keep,
    }
    if memory_bytes is not None:
        kwargs["memory_bytes"] = memory_bytes
    if output_bytes is not None:
        kwargs["output_bytes"] = output_bytes
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    return wasi_run(argv, **kwargs)


def invoke(code: str, value: Any, deadline: float, output_bytes: int, memory_mib: int = 512):
    return run_wasi(
        ["-c", code],
        stdin=json.dumps(value).encode("utf-8"),
        root=False,
        deadline_s=deadline,
        memory_bytes=memory_mib * 1024**2,
        output_bytes=output_bytes,
        output_keep="tail",
    )


def _resolve_references_path() -> Path:
    candidates = [
        MBPP_DIR / "references.jsonl",
        REPO_ROOT / "eval/mbpp-plus/step1776005_sft_full_pass10/references.jsonl",
    ]
    for path in candidates:
        if path.is_file():
            if sha256_file(path) != REFERENCES_SHA256:
                raise ValueError(f"Unexpected MBPP+ references checksum at {path}")
            return path
    raise FileNotFoundError(
        f"MBPP+ references.jsonl not found in {[str(p) for p in candidates]}"
    )


def load_mbpp_references() -> dict[str, dict[str, Any]]:
    refs_path = _resolve_references_path()
    refs = {row["task_id"]: row["suites"] for row in read_jsonl(refs_path)}
    if len(refs) != 378:
        raise ValueError(f"Expected 378 MBPP+ reference tasks, got {len(refs)}")
    return refs


def load_mbpp_plus_problems() -> dict[str, dict[str, Any]]:
    """Load all 378 official MBPP+ v0.2.0 tasks with exact EvalPlus v0.2.0 prompts."""
    gz_candidates = [
        MBPP_DIR / "MbppPlus-v0.2.0.jsonl.gz",
        REPO_ROOT / "tmp/MbppPlus-v0.2.0.jsonl.gz",
    ]
    for gz_path in gz_candidates:
        if gz_path.is_file():
            if sha256_file(gz_path) != DATASET_GZ_SHA256:
                raise ValueError(f"Unexpected MBPP+ dataset checksum at {gz_path}")
            rows = read_jsonl(gz_path)
            tasks = {row["task_id"]: row for row in rows}
            if len(rows) != 378 or len(tasks) != 378:
                raise ValueError(f"Expected 378 official MBPP+ v0.2.0 tasks, got {len(tasks)}")
            return tasks

    pq_path = MBPP_DIR / "MbppPlus-v0.2.0.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(
            f"MBPP+ v0.2.0 dataset not found at {MBPP_DIR / 'MbppPlus-v0.2.0.jsonl.gz'} "
            f"or {pq_path}"
        )
    if sha256_file(pq_path) != DATASET_PARQUET_SHA256:
        raise ValueError(f"Unexpected MBPP+ parquet checksum at {pq_path}")

    import pyarrow.parquet as pq

    rows = pq.read_table(pq_path).to_pylist()
    tasks: dict[str, dict[str, Any]] = {}
    for row in rows:
        raw_id = str(row["task_id"])
        task_id = raw_id if raw_id.startswith("Mbpp/") else f"Mbpp/{raw_id}"
        clean_desc = re.sub(r"https?://\S+", "", row["prompt"])
        prompt = f'"""\n{clean_desc}\n{row["test_list"][0]}\n"""\n'
        m_call = _ASSERTION_CALL_RE.search(row["test"])
        if not m_call:
            raise ValueError(f"Could not extract entry_point/atol from {task_id}")
        entry_point = m_call.group(1)
        atol = float(m_call.group(2))
        tasks[task_id] = {
            "task_id": task_id,
            "prompt": prompt,
            "entry_point": entry_point,
            "canonical_solution": row["code"],
            "atol": atol,
        }
    if len(tasks) != 378:
        raise ValueError(f"Expected 378 official MBPP+ v0.2.0 tasks, got {len(tasks)}")
    return tasks


def _resolve_evalplus_root() -> Path:
    candidates = [
        MBPP_DIR / "evalplus_26d6d00b",
        REPO_ROOT / "tmp/mbpp_evalplus_upstream",
    ]
    for root in candidates:
        if all((root / rel).is_file() for rel in EVALPLUS_PINNED_SHA256):
            for rel, expected_sha in EVALPLUS_PINNED_SHA256.items():
                got = sha256_file(root / rel)
                if got != expected_sha:
                    raise ValueError(
                        f"EvalPlus source checksum mismatch for {root / rel}: {got} != {expected_sha}"
                    )
            return root
    raise FileNotFoundError(
        f"Pinned EvalPlus ({EVALPLUS_REVISION}) source files not found in {[str(p) for p in candidates]}"
    )


def _ast_function(module: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def load_official_evalplus_code():
    """Extract EvalPlus v0.2.0 sanitizer, comparator, and input deserializer from pinned sources."""
    upstream = _resolve_evalplus_root()

    def parse_rel(rel: str) -> ast.Module:
        return ast.parse((upstream / rel).read_text(encoding="utf-8"))

    sanitizer_source = parse_rel("evalplus/sanitize.py")
    imports = [
        node
        for node in sanitizer_source.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and (
            (isinstance(node, ast.Import) and node.names[0].name in {"re", "tree_sitter_python"})
            or (isinstance(node, ast.ImportFrom) and node.module in {"typing", "tree_sitter"})
        )
    ]
    helper_defs = [
        node
        for node in sanitizer_source.body
        if isinstance(node, (ast.FunctionDef, ast.Assign))
        and getattr(node, "name", "") not in ("script", "main")
    ]
    sanitizer = ast.Module(
        body=[
            ast.Import(names=[ast.alias(name="ast")]),
            *imports,
            _ast_function(parse_rel("evalplus/syncheck.py"), "syntax_check"),
            *helper_defs,
        ],
        type_ignores=[],
    )
    scope: dict[str, Any] = {}
    exec(compile(ast.fix_missing_locations(sanitizer), "<official EvalPlus sanitizer>", "exec"), scope)

    evaluator = parse_rel("evalplus/eval/__init__.py")
    evaluator_body = _ast_function(evaluator, "unsafe_execute")
    check_loop = next(
        node
        for node in ast.walk(evaluator_body)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "(i, inp)"
    )
    statements = check_loop.body[0].body
    start = next(
        i
        for i, statement in enumerate(statements)
        if isinstance(statement, ast.Assign)
        and ast.unparse(statement.targets[0]) == "exact_match"
    )
    comparator = ast.parse(
        'def compare(entry_point, inp, out, exp, atol):\n    dataset = "mbpp"\n    return atol'
    ).body[0]
    comparator.body[1:1] = [
        node
        for node in statements[start:]
        if not (isinstance(node, ast.If) and ast.unparse(node.test) == "dataset == 'humaneval'")
    ]
    common = "\n\n".join(
        ast.unparse(node)
        for node in (
            parse_rel("evalplus/eval/_special_oracle.py"),
            _ast_function(evaluator, "is_floats"),
            comparator,
        )
    )
    deserialize = ast.unparse(_ast_function(parse_rel("evalplus/data/mbpp.py"), "mbpp_deserialize_inputs"))
    return scope["sanitize"], common, deserialize


def grade_mbpp_solution(
    problem: dict[str, Any],
    solution: str,
    task_refs: dict[str, Any],
    judge: str,
) -> dict[str, Any]:
    """Grade one sanitized MBPP/MBPP+ solution inside isolated WASI."""
    grades: dict[str, Any] = {}
    for suite in SUITES:
        if suite == "plus" and grades["base"]["result"] != "passed":
            grades[suite] = {"result": "skipped"}
            continue
        if not solution.strip():
            grades[suite] = {"result": "no code"}
            continue
        ref = task_refs[suite]
        streaming = ref.get("streaming", False)
        ref_code = problem["prompt"] + "\n" + problem["canonical_solution"] if streaming else None
        payload = [problem["entry_point"], solution, ref["payload"], problem["atol"], ref_code]
        res = invoke(judge, payload, ref["deadline"], 16 * 1024, 2048 if streaming else 512)
        if res.trapped:
            grades[suite] = {
                "result": "timed out" if res.trapped == "deadline" else "failed",
                "error_type": "WASI trap",
                "message": res.trapped,
            }
            continue
        try:
            diag = json.loads(res.stdout.decode("utf-8").splitlines()[-1])
        except (ValueError, IndexError):
            diag = {
                "result": "failed",
                "error_type": "guest exit",
                "message": res.stderr.decode(errors="replace")[-500:],
            }
        grades[suite] = diag
    return grades

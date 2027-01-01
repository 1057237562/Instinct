"""24-worker Python 3 AST validator invoked by Rust `compcode_builder --v3` before lane selection.

Reads a JSONL file of `{"idx": int, "strict_last": bool, "content": str}` rows, validates
extracted Python fenced blocks with `ast.parse()`, and writes one bad `idx` per line to the
output file.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import warnings


def _check_stdlib_only(code: str) -> bool:
    try:
        tree = ast.parse(code)
        compile(tree, "<check>", "exec")
    except Exception:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return False
            names = [node.module or ""]
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
        ):
            return False
        else:
            continue
        if any(name.split(".")[0] not in sys.stdlib_module_names for name in names):
            return False
    return True


def _extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    in_b = False
    lang = ""
    buf: list[str] = []
    for line in text.splitlines():
        t = line.strip()
        if t.startswith("```"):
            if in_b:
                blocks.append((lang, "\n".join(buf)))
                in_b = False
                lang = ""
                buf = []
            else:
                in_b = True
                lang = t.lstrip("`").strip().lower()
                buf = []
        elif in_b:
            buf.append(line)
    return blocks


def _check_chunk(task: tuple[list[str], bool]) -> list[int]:
    lines, stdlib_only = task
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    bad: list[int] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        idx = int(obj["idx"])
        strict_last = bool(obj.get("strict_last", True))
        content = obj.get("content", "")
        old_code = obj.get("old_code")

        # Optional old_code check (e.g., CommitPackFT Python 2 inputs)
        if old_code is not None:
            try:
                ast.parse(old_code)
            except Exception:
                bad.append(idx)
                continue

        blocks = _extract_fenced_blocks(content)
        if not blocks:
            bad.append(idx)
            continue

        if strict_last:
            last_lang, last_code = blocks[-1]
            if last_lang not in ("python", "py", "python3", ""):
                bad.append(idx)
                continue
            if not last_code.strip():
                bad.append(idx)
                continue
            if stdlib_only:
                if not _check_stdlib_only(last_code):
                    bad.append(idx)
                    continue
            else:
                try:
                    ast.parse(last_code)
                except Exception:
                    bad.append(idx)
                    continue
        else:
            # General Python lane: require at least one valid explicit/untagged Python block,
            # and every explicit python/py/python3 block must parse cleanly.
            py_blocks = [(lg, cd) for lg, cd in blocks if lg in ("python", "py", "python3")]
            if not py_blocks:
                # Fallback to untagged blocks
                py_blocks = [(lg, cd) for lg, cd in blocks if lg == ""]
            if not py_blocks:
                bad.append(idx)
                continue
            ok_any = False
            ok_all = True
            for _, cd in py_blocks:
                if not cd.strip():
                    ok_all = False
                    break
                if stdlib_only:
                    if not _check_stdlib_only(cd):
                        ok_all = False
                        break
                    ok_any = True
                else:
                    try:
                        ast.parse(cd)
                        ok_any = True
                    except Exception:
                        ok_all = False
                        break
            if not (ok_any and ok_all):
                bad.append(idx)
                continue
    return bad


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_jsonl", type=Path)
    p.add_argument("output_bad_txt", type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--chunk-size", type=int, default=4000)
    p.add_argument("--stdlib-only", action="store_true", help="Also reject non-stdlib, relative, or dynamic imports")
    args = p.parse_args()

    t0 = time.time()
    chunks: list[list[str]] = []
    cur: list[str] = []
    total = 0
    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cur.append(line)
                total += 1
                if len(cur) >= args.chunk_size:
                    chunks.append(cur)
                    cur = []
        if cur:
            chunks.append(cur)

    bad_all: list[int] = []
    if chunks:
        workers = max(1, min(args.workers, len(chunks)))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for b in ex.map(_check_chunk, [(c, args.stdlib_only) for c in chunks]):
                bad_all.extend(b)

    bad_all.sort()
    args.output_bad_txt.parent.mkdir(parents=True, exist_ok=True)
    with args.output_bad_txt.open("w", encoding="utf-8") as out:
        for idx in bad_all:
            out.write(f"{idx}\n")

    print(
        f"[ast_check_batch] checked={total} bad={len(bad_all)} ({100.0*len(bad_all)/max(1,total):.2f}%) "
        f"elapsed={time.time()-t0:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

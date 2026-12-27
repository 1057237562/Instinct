"""Build Python-only AST views of KodCode, then check literal examples in WASI.

Run as python -m scripts.data_builder.cpt_m10_examples following branch-source.
No source code runs in the host interpreter. The Rust builder handles the corpus,
tokenization, identity, holdouts, historical dedup, sampling and publication.
"""
import ast
import collections
import json
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORK = Path("tmp/cpt_m10")
IMPORTS = set("typing math re collections itertools string functools operator statistics heapq "
              "bisect fractions decimal datetime calendar array copy random dataclasses".split())
GUEST = """
import json, sys
def check(code):
    try:
        exec(code, {})
        return True
    except BaseException:
        return False
print(json.dumps([check(code) for code in json.load(sys.stdin)]))
"""


def cases(test, name):
    """Keep distinct standalone calls with literal positional inputs and outputs."""
    found = {}
    for node in ast.walk(ast.parse(test)):
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        cmp = node.test
        call = cmp.left
        if (len(cmp.ops) != 1 or not isinstance(cmp.ops[0], ast.Eq)
                or not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != name or call.keywords):
            continue
        try:
            for arg in [*call.args, cmp.comparators[0]]:
                ast.literal_eval(arg)
        except (ValueError, TypeError):
            continue
        text = ast.unparse(cmp)
        if len(text) <= 180 and "\\" not in text and '"""' not in text:
            found[ast.unparse(call)] = (text, ast.unparse(cmp.comparators[0]))
    return found


def prepare(row):
    q, sol = row["q"].strip(), row["sol"].strip()
    if row["result"] != "Pass" or row["reason"] or row["style"] not in {"complete", "instruct"}:
        return "source_filter"
    if row["similarity"] is None or not 0 <= row["similarity"] < 0.80:
        return "source_similarity"
    if len(sol) > 1800 or len(q) > 1800 or len(row["test"]) > 16000:
        return "length"
    if re.search(r"\.\.\.|\braise\b|\b(?:exec|eval|print|open|input|__import__)\s*\(|__\w+__|~~~|" + chr(96)*3, sol):
        return "style"
    tree = ast.parse(sol)
    if not tree.body or not isinstance(tree.body[-1], ast.FunctionDef):
        return "shape"
    fn = tree.body[-1]
    if fn.decorator_list or not any(isinstance(x, ast.Return) for x in ast.walk(fn)):
        return "shape"
    for node in tree.body[:-1]:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            return "shape"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name not in IMPORTS for a in node.names):
            return "import"
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in IMPORTS):
            return "import"
    tests = cases(row["test"], fn.name)
    if len(tests) < 3 or len({v[1] for v in tests.values()}) < 2:
        return "few_cases"
    # Never use unverified doctests embedded in the source question.
    if row["style"] == "complete":
        doc = ast.get_docstring(fn)
        if (not doc or len(doc) < 35 or ">>>" in doc or "'''" in doc or '"""' in doc
                or "\\" in doc or len(fn.body) < 2 or fn.body[1].lineno <= fn.body[0].end_lineno):
            return "doc"
        lines = sol.splitlines()
        examples = []
        for call, (_, answer) in list(tests.items())[:2]:
            examples.extend([">>> " + call, answer])
        lines[fn.body[0].lineno - 1:fn.body[0].end_lineno] = [
            '    """' + "\n    ".join([doc.replace("\n", "\n    "), "", *examples]) + '\n    """'
        ]
        text = "\n".join(lines)
        lane = "doctest"
        spec = doc
    else:
        if (not 35 <= len(q) <= 600 or '"""' in q or "\\" in q or "..." in q
                or chr(96)*3 in q or "assert " in q or q.startswith("#") or ">>>" in q):
            return "question"
        example = next(iter(tests.values()))[0]
        text = f'"""\n{q}\nassert {example}\n"""\n{sol}'
        lane = "example"
        spec = q
    compile(text, "<exercise>", "exec", dont_inherit=True)
    return dict(text=text, component_id=lane, source_id=row["id"], subset=row["subset"],
                chosen_trial=row["trial"], similarity=row["similarity"], checks=len(tests),
                spec=spec, code=sol, assertions=[v[0] for v in tests.values()])


def verify(batch):
    from scripts.eval_mbpp_wasi import invoke
    payload = [r["text"] + "".join("\nassert " + a for a in r["assertions"]) for r in batch]
    res = invoke(GUEST, payload, 3.0, 16384, 256)
    if not res.trapped:
        try:
            flags = json.loads(res.stdout)
            if isinstance(flags, list) and len(flags) == len(batch) and all(type(f) is bool for f in flags):
                return flags
        except ValueError:
            pass
    if len(batch) == 1:
        return [False]
    mid = len(batch) // 2
    return verify(batch[:mid]) + verify(batch[mid:])


def process(part):
    warnings.simplefilter("ignore", SyntaxWarning)
    stats = collections.Counter()
    batch = []
    with part.open(encoding="utf8") as src, part.with_suffix(".checked").open("w", encoding="utf8") as dst:
        def flush():
            for row, ok in zip(batch, verify(batch), strict=True):
                if ok:
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats[row["component_id"]] += 1
                else:
                    stats["wasi_failed"] += 1
            batch.clear()
        for line in src:
            raw = json.loads(line)
            try:
                row = prepare(raw)
            except (SyntaxError, ValueError, RecursionError, OverflowError):
                stats["syntax"] += 1
                continue
            if isinstance(row, str):
                stats[row] += 1
                continue
            batch.append(row)
            if len(batch) == 48:
                flush()
        if batch:
            flush()
    print(part, stats, flush=True)
    return stats


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        counts = list(pool.map(process, [WORK / f"{i:02}.raw" for i in range(15)]))
    (WORK / "cases.json").write_text(json.dumps(counts, indent=2), encoding="utf8")


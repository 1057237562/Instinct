"""Validate V3 Python solutions without executing dataset code. Run after cpt_v4_build."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import warnings

from ast_check_batch import _extract_fenced_blocks

WORK = Path("dataset/v3_wsd_50b/cpt_v4")


def validate(path):
    warnings.simplefilter("ignore", SyntaxWarning)
    bad = set()
    total = 0
    with path.open(encoding="utf8") as src:
        for line in src:
            record = json.loads(line)
            assert record["idx"] == total
            blocks = _extract_fenced_blocks(record["content"])
            try:
                if len(blocks) != 1 or blocks[0][0] not in ("python", "py", "python3", ""):
                    raise ValueError("expected a single Python solution")
                compile(blocks[0][1], "<solution>", "exec", dont_inherit=True)
            except (SyntaxError, ValueError, OverflowError, RecursionError):
                bad.add(total)
            total += 1
    path.with_suffix(".bad").write_text("".join(f"{i}\n" for i in sorted(bad)), encoding="ascii")
    return total, len(bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    WORK = args.work
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for tag in args.tags:
            folder = WORK / tag
            valid = json.loads((folder / "valid.json").read_text(encoding="utf8"))
            paths = [folder / f"{i:04}.ast" for i in range(len(valid["parts"]))]
            counts = list(pool.map(validate, paths))
            assert [n for n, _ in counts] == [p["kept"] if p.get("py", True) else 0 for p in valid["parts"]]
            report = dict(checked=sum(n for n, _ in counts), failed=sum(b for _, b in counts))
            (folder / "ast.json").write_text(json.dumps(report))
            print(tag, report, flush=True)


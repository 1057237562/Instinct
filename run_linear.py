"""Run a trainer with the linear-attention backbone from the repository root."""
import importlib
import os
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python run_linear.py trainer/train_x.py [arguments]")
    repo_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)  # Keep relative ./dataset/ ./out/ paths rooted at repo root.
    import datasets  # noqa: F401  # Must precede torch imports on Windows.
    import trainer.compile_cache  # noqa: F401  # Configure Inductor before loading the backbone.

    sys.modules["model.model_instinct"] = importlib.import_module(
        "model.model_instinct_linear"
    )
    target = str(Path(sys.argv[1]).resolve())
    sys.argv = [target, *sys.argv[2:]]
    runpy.run_path(target, run_name="__main__")

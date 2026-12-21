"""Regression checks ensuring evaluation harnesses resolve permanent paths outside `tmp/`."""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _is_under_tmp(path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(REPO_ROOT.resolve())
    except ValueError:
        return False
    return bool(rel.parts) and rel.parts[0].lower() == "tmp"


def test_mbpp_wasi_assets_outside_tmp():
    from scripts import eval_mbpp_wasi

    deps = eval_mbpp_wasi.resolve_wasi_deps_dir()
    assert deps is not None and deps.is_dir()
    assert not _is_under_tmp(deps), f"WASI deps resolved inside tmp/: {deps}"

    cache = eval_mbpp_wasi.resolve_wasi_cache_dir()
    assert cache is not None and cache.is_dir()
    assert not _is_under_tmp(cache), f"WASI cache resolved inside tmp/: {cache}"

    evalplus_root = eval_mbpp_wasi._resolve_evalplus_root()
    assert not _is_under_tmp(evalplus_root), f"EvalPlus sources resolved inside tmp/: {evalplus_root}"

    refs_path = eval_mbpp_wasi._resolve_references_path()
    assert not _is_under_tmp(refs_path), f"MBPP+ references resolved inside tmp/: {refs_path}"

    tasks = eval_mbpp_wasi.load_mbpp_plus_problems()
    assert len(tasks) == 378
    assert "Mbpp/2" in tasks and "Mbpp/255" in tasks

    sanitize, common, _ = eval_mbpp_wasi.load_official_evalplus_code()
    sample = "def add(a, b):\n    return a + b\n"
    assert "def add" in sanitize(sample, entrypoint="add")
    assert "def compare(" in common


def test_wasi_lcb_and_fast_sft_probe_defaults_outside_tmp():
    from scripts import run_v3_fast_sft_probe, wasi_lcb_judge

    assert wasi_lcb_judge.WASI_CACHE is not None
    assert not _is_under_tmp(wasi_lcb_judge.WASI_CACHE)

    probe_args = run_v3_fast_sft_probe.build_parser().parse_args(["--save_weight", "dummy_probe"])
    probe_path = (REPO_ROOT / probe_args.data_path).resolve()
    assert not _is_under_tmp(probe_path), f"Fast SFT probe defaulted to tmp/: {probe_args.data_path}"
    assert probe_path.is_file(), f"Missing permanent fast SFT probe manifest: {probe_path}"

    from trainer import train_cublas
    from model.dense_cublas.selective import recipe_plan

    argv = run_v3_fast_sft_probe.build_train_argv(probe_args)
    parsed = train_cublas.parser().parse_args(argv)
    assert parsed.selective_cache_mib == 1024
    assert parsed.allocator_release_mib == 12288
    assert parsed.copy_prefetch is True
    assert parsed.tune is True
    assert parsed.accumulation_steps == 4
    assert parsed.embed_cpu_offload is True

    parsed.config_path = str((REPO_ROOT / parsed.config_path).resolve())
    cfg = train_cublas.read_config(parsed)
    assert cfg["use_grad_checkpoint"] == 4
    assert cfg["selective_cache_mib"] == 1024
    plans = [
        recipe_plan(cfg, (1, 16384, cfg["hidden_size"]), "bf16", i, auxiliary_kv=True, attention_min_seq=1)
        for i in range(cfg["num_hidden_layers"])
    ]
    assert sum(p.attention for p in plans) == 20
    assert sum(any("k_proj" in n for n in p.linear_names) for p in plans) == 1

    override_args = run_v3_fast_sft_probe.build_parser().parse_args([
        "--save_weight", "dummy_probe",
        "--selective_cache_mib", "1536",
        "--allocator_release_mib", "10240",
        "--no_copy_prefetch",
        "--no_tune",
    ])
    override_parsed = train_cublas.parser().parse_args(run_v3_fast_sft_probe.build_train_argv(override_args))
    assert override_parsed.selective_cache_mib == 1536
    assert override_parsed.allocator_release_mib == 10240
    assert override_parsed.copy_prefetch is False
    assert override_parsed.tune is False


def test_eval_base_suite_no_tmp_or_legacy_score_import():
    src = (REPO_ROOT / "scripts/eval_base_suite.py").read_text(encoding="utf-8")
    assert "step1776005_sft_full_pass10" not in src
    assert "eval_mbpp_wasi" in src

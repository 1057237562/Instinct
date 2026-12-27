#!/usr/bin/env python3
"""Controlled 5-arm local GPU ablation for Stage 0 ECHS (Elastic Cross-Fade Hot-Swap).

Tests real native `trainer/train_cublas.py` (`muon_mantissa=1`, `fp32` momentum,
`ShardedXZPretrain`, `copy_prefetch=True`, `packed_attention=True`, LR strictly held
unchanged) on a ~28M Instinct Dense model transitioning from real `l3_py` Python code
(Domain A) to real `en_prose` English text (Domain B).

Arms (all initialized from the exact same warm `ckpt_A` at update 150, identical LR curve):
  0. cold_restart         : --from_weight ckpt_A on Domain B (wipes Muon m + AdamW m,v)
  1. naive_hard_swap      : ECHS fade=0, damp=1.0 (stale momentum fights Domain B)
  2. damped_hard_swap_auto: ECHS fade=0, damp="auto" (curvature-preserving alignment damp)
  3. echs_fade32_nodamp   : ECHS fade=32, damp=1.0 (cosine cross-fade alone)
  4. echs_fade32_auto     : ECHS fade=32, damp="auto" (full ECHS: cross-fade + alignment damp)

Writes full quantitative comparison to `experiments/results/echs_ablation_report.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for _base in (Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"), Path(sys.prefix) / "Lib/site-packages/nvidia"):
        if _base.is_dir():
            for _sub in (*_base.glob("v*/bin/x64"), *_base.glob("v*/bin"), *_base.glob("*/bin")):
                if _sub.is_dir():
                    try:
                        os.add_dll_directory(str(_sub))
                    except OSError:
                        pass

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from model.dense_cublas.autograd import Engine
from model.dense_cublas.hotswap import atomic_write_json, request_file, ack_file
from model.dense_cublas.memory import TrainingBackend
from model.dense_cublas.backend import ScheduleConfig
from model.dense_cublas.model import Model
from model.dense_cublas import checkpoint as cublas_ckpt
from model.dense_cublas.optim import scheduled_lr
from scripts.pack_xz_shards import pack_token_stream
from trainer.train_cublas import parser as cublas_parser, train as cublas_train


WORK_DIR = REPO_ROOT / "tmp" / "echs_ablation"
RESULT_JSON = REPO_ROOT / "experiments" / "results" / "echs_ablation_report.json"
SRC_JSONL = REPO_ROOT / "dataset/v3_wsd_50b/cpt_v6_l3cot_v2/pretrain_v3_cpt_v6_l3cot_v2_500m_clean.jsonl"
TOKENIZER_JSON = REPO_ROOT / "model_v3/tokenizer.json"

SEQ_LEN = 512
BATCH_SIZE = 4
ACCUM = 4  # 8,192 tokens per optimizer update
BASE_UPDATES = 150       # 600 microsteps = 1,228,800 tokens on Domain A
POST_UPDATES = 120       # 480 microsteps = 983,040 tokens transitioning to Domain B
DOM_A_TRAIN_TOK = 2_621_440   # ~320 updates horizon (swap happens cleanly near 47% cosine)
DOM_B_TRAIN_TOK = 2_621_440
VAL_SEQS = 128           # 128 * 512 = 65,536 held-out validation tokens per domain
PEAK_LR = 1.5e-3
MIN_RATIO = 0.1
WARMUP_RATIO = 0.1
INIT_RATIO = 0.1

MODEL_CFG = {
    "vocab_size": 24576,
    "hidden_size": 384,
    "intermediate_size": 1024,
    "num_hidden_layers": 6,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "max_position_embeddings": SEQ_LEN,
    "use_moe": False,
    "flash_attn": True,
    "dropout": 0.0,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}


def prepare_real_domain_shards() -> tuple[Path, Path, Path, Path]:
    """Extract real l3_py (Domain A) and English prose (Domain B) .bin.xz + val arrays."""
    dir_a = WORK_DIR / "dom_a_l3py_xz"
    dir_b = WORK_DIR / "dom_b_en_xz"
    val_a = WORK_DIR / "val_a_l3py.npy"
    val_b = WORK_DIR / "val_b_en.npy"
    if (dir_a / "manifest.json").is_file() and (dir_b / "manifest.json").is_file() and val_a.is_file() and val_b.is_file():
        print("[prep] reusing cached real domain shards in", WORK_DIR, flush=True)
        return dir_a, dir_b, val_a, val_b

    from tokenizers import Tokenizer as HFTokenizer
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tok = HFTokenizer.from_file(str(TOKENIZER_JSON))
    need_a = DOM_A_TRAIN_TOK + VAL_SEQS * SEQ_LEN + 4096
    need_b = DOM_B_TRAIN_TOK + VAL_SEQS * SEQ_LEN + 4096
    buf_a: list[int] = []
    buf_b: list[int] = []
    print(f"[prep] tokenizing real l3_py & en_prose shards from {SRC_JSONL.name}...", flush=True)
    with SRC_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            if len(buf_a) >= need_a and len(buf_b) >= need_b:
                break
            row = json.loads(line)
            lane = row.get("component_id", "")
            if lane == "l3_py" and len(buf_a) < need_a:
                ids = tok.encode(row["text"]).ids
                buf_a.append(1)
                buf_a.extend(ids)
                buf_a.append(2)
            elif lane in ("en_prose", "ufw_l3_ms", "ufw_l3_qa", "en_wiki_cosmo") and len(buf_b) < need_b:
                ids = tok.encode(row["text"]).ids
                buf_b.append(1)
                buf_b.extend(ids)
                buf_b.append(2)
    assert len(buf_a) >= need_a and len(buf_b) >= need_b, f"insufficient tokens: a={len(buf_a)} b={len(buf_b)}"
    arr_a = np.asarray(buf_a, dtype=np.uint16)
    arr_b = np.asarray(buf_b, dtype=np.uint16)
    va = arr_a[: VAL_SEQS * SEQ_LEN].reshape(VAL_SEQS, SEQ_LEN)
    vb = arr_b[: VAL_SEQS * SEQ_LEN].reshape(VAL_SEQS, SEQ_LEN)
    tr_a = arr_a[VAL_SEQS * SEQ_LEN : VAL_SEQS * SEQ_LEN + DOM_A_TRAIN_TOK]
    tr_b = arr_b[VAL_SEQS * SEQ_LEN : VAL_SEQS * SEQ_LEN + DOM_B_TRAIN_TOK]
    np.save(val_a, va)
    np.save(val_b, vb)
    pack_token_stream(iter([tr_a]), dir_a, tokens_per_shard=DOM_A_TRAIN_TOK, xz_level=1, vocab_size=24576, eos_id=2, use_xz_cli=False, verify=True)
    pack_token_stream(iter([tr_b]), dir_b, tokens_per_shard=DOM_B_TRAIN_TOK, xz_level=1, vocab_size=24576, eos_id=2, use_xz_cli=False, verify=True)
    print(f"[prep] ready: dom_a={len(tr_a):,} tok, dom_b={len(tr_b):,} tok, val={VAL_SEQS}x{SEQ_LEN} each", flush=True)
    return dir_a, dir_b, val_a, val_b


def eval_val_ppl(model: Model, val_arr: np.ndarray, batch_size: int = 8) -> float:
    """Compute exact held-out cross-entropy perplexity directly on the live native cuBLAS model."""
    e = model.e
    b = e.backend
    prior_training = model.training
    model.training = False
    nll_sum = 0.0
    tok_count = 0
    try:
        with e.no_grad():
            for i in range(0, len(val_arr), batch_size):
                mark = b.mark()
                chunk = np.ascontiguousarray(val_arr[i : i + batch_size], dtype=np.int64)
                labels = chunk.copy()
                # Mask BOS/EOS boundary targets matching pretrain convention
                labels[:, 0] = -100
                out = model(chunk, labels)
                loss_val = float(e.item(out.loss))
                n_valid = int(np.count_nonzero(labels[:, 1:] != -100))
                nll_sum += loss_val * n_valid
                tok_count += n_valid
                b.release_since(mark)
    finally:
        model.training = prior_training
    mean_nll = nll_sum / max(tok_count, 1)
    return float(math.exp(min(mean_nll, 20.0)))


def snapshot_weight_norms(model: Model) -> dict[str, np.ndarray]:
    e = model.e
    return {name: e.numpy(p).astype(np.float32, copy=True) for name, p in model.params.items()}


def compute_drift(base_w: dict[str, np.ndarray], cur_w: dict[str, np.ndarray]) -> dict[str, float]:
    emb_d = emb_n = trk_d = trk_n = 0.0
    for k, a in base_w.items():
        b = cur_w[k]
        dn = float(np.sum((b - a) ** 2, dtype=np.float64))
        nn = float(np.sum(a ** 2, dtype=np.float64))
        if "embed_tokens" in k or "lm_head" in k:
            emb_d += dn
            emb_n += nn
        else:
            trk_d += dn
            trk_n += nn
    return {
        "embed_drift_pct": round(100.0 * math.sqrt(emb_d / max(emb_n, 1e-12)), 4),
        "trunk_drift_pct": round(100.0 * math.sqrt(trk_d / max(trk_n, 1e-12)), 4),
    }


def make_train_args(
    cfg_path: Path,
    data_dir: Path,
    save_dir: Path,
    ckpt_dir: Path,
    *,
    from_weight: str,
    from_resume: int,
    max_steps: int,
    seed: int = 42,
) -> argparse.Namespace:
    argv = [
        "--config_path", str(cfg_path),
        "--train_type", "pretrain",
        "--data_path", str(data_dir),
        "--dtype", "bfloat16", "--param_dtype", "bf16", "--fp8", "0",
        "--optimizer", "muon", "--muon_mantissa", "1", "--muon_momentum_dtype", "fp32",
        "--muon_batch_size", "16", "--muon_workspace_mb", "256",
        "--batch_size", str(BATCH_SIZE), "--max_seq_len", str(SEQ_LEN),
        "--accumulation_steps", str(ACCUM),
        "--packing", "--packed_attention", "--copy_prefetch",
        "--learning_rate", str(PEAK_LR), "--lr_schedule", "cosine",
        "--lr_min_ratio", str(MIN_RATIO), "--lr_warmup_ratio", str(WARMUP_RATIO),
        "--lr_init_ratio", str(INIT_RATIO),
        "--weight_decay", "0.05", "--grad_clip", "1.0",
        "--adam_embed_lr_scale", "0.25",
        "--save_dir", str(save_dir), "--checkpoint_dir", str(ckpt_dir),
        "--save_weight", "echs_exp", "--save_interval", "100000", "--log_interval", "40",
        "--from_weight", from_weight, "--from_resume", str(from_resume),
        "--max_steps", str(max_steps), "--seed", str(seed),
        "--xz_prefetch_shards", "1",
    ]
    return cublas_parser().parse_args(argv)


class _DummyTok:
    pad = 0
    eos = 2
    cache_namespace = "model_v3"


def run_ablation() -> int:
    dir_a, dir_b, val_a_p, val_b_p = prepare_real_domain_shards()
    val_a = np.load(val_a_p)
    val_b = np.load(val_b_p)
    cfg_path = WORK_DIR / "model_cfg.json"
    cfg_path.write_text(json.dumps(MODEL_CFG, indent=2), encoding="utf-8")

    base_out = WORK_DIR / "base_out"
    base_ckpt = WORK_DIR / "base_ckpt"
    base_steps = BASE_UPDATES * ACCUM
    total_steps = (BASE_UPDATES + POST_UPDATES) * ACCUM

    base_weights_cache: dict[str, np.ndarray] = {}
    base_metrics: dict[str, float] = {}

    with TrainingBackend(0, ScheduleConfig(workspace_mib=32, candidates=4, tune=False), pool_limit_mib=256, pin_memory=True) as backend:
        # Phase 0: Train shared warm Domain A checkpoint (exact same init for all 5 arms)
        if base_out.exists():
            shutil.rmtree(base_out)
        if base_ckpt.exists():
            shutil.rmtree(base_ckpt)

        class _BaseObs:
            def start(self, *a, **kw): pass
            def step(self, backend, model, optimizer, progress, batch, tokens, elapsed):
                if int(progress["steps"]) == base_steps and optimizer.accumulated == 0:
                    base_metrics["val_a_ppl"] = round(eval_val_ppl(model, val_a), 4)
                    base_metrics["val_b_ppl"] = round(eval_val_ppl(model, val_b), 4)
                    base_metrics["processed_tokens"] = int(progress["processed_tokens"])
                    base_metrics["lr_total_tokens"] = int(progress["lr_total_tokens"])
                    base_weights_cache.update(snapshot_weight_norms(model))

        print(f"\n=== Phase 0: Pretraining shared warm base on Domain A (l3_py) for {BASE_UPDATES} updates ===", flush=True)
        t0 = time.perf_counter()
        res_base = cublas_train(
            make_train_args(cfg_path, dir_a, base_out, base_ckpt, from_weight="none", from_resume=0, max_steps=base_steps),
            backend=backend, tokenizer=_DummyTok(), observer=_BaseObs(),
        )
        base_metrics["wall_s"] = round(time.perf_counter() - t0, 2)
        base_metrics["final_train_loss"] = round(float(res_base["loss"]), 4)
        print(f"[Base ckpt_A] val_A={base_metrics['val_a_ppl']:.2f} | val_B={base_metrics['val_b_ppl']:.2f} | wall={base_metrics['wall_s']}s", flush=True)

        base_resume_file = Path(res_base["resume"])
        base_weight_file = Path(res_base["weights"])
        base_tokens = base_metrics["processed_tokens"]
        pinned_horizon = base_metrics["lr_total_tokens"]

        arms = [
            {"name": "0_cold_restart", "mode": "cold"},
            {"name": "1_naive_hard_swap", "mode": "echs", "op": "swap", "fade_updates": 0, "momentum_damp": 1.0},
            {"name": "2_damped_hard_025_both", "mode": "echs", "op": "swap", "fade_updates": 0, "momentum_damp": 0.25},
            {"name": "3_damped_hard_auto_v2", "mode": "echs", "op": "swap", "fade_updates": 0},
            {"name": "4_echs_fade16_default", "mode": "echs", "op": "swap", "fade_updates": 16},
            {"name": "5_echs_fade32_default", "mode": "echs", "op": "swap", "fade_updates": 32},
            {"name": "6_echs_inject30_fade32", "mode": "echs", "op": "inject", "weight": 0.30, "fade_updates": 32},
        ]

        results = {"config": MODEL_CFG, "schedule": dict(base_updates=BASE_UPDATES, post_updates=POST_UPDATES, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, accum=ACCUM, peak_lr=PEAK_LR), "base_ckpt_a": base_metrics, "arms": {}}

        for arm in arms:
            aname = arm["name"]
            print(f"\n=== Running Arm: {aname} ===", flush=True)
            arm_out = WORK_DIR / f"arm_{aname}_out"
            arm_ckpt = WORK_DIR / f"arm_{aname}_ckpt"
            for d in (arm_out, arm_ckpt):
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True, exist_ok=True)

            step_losses: list[float] = []
            eval_trace: dict[str, dict[str, float]] = {}
            arm_extra: dict[str, object] = {}

            is_cold = arm["mode"] == "cold"
            if not is_cold:
                shutil.copy2(base_resume_file, arm_ckpt / base_resume_file.name)
                # Drop the hot-swap request right at the start so it fires on the very first boundary (step base_steps + ACCUM -> Wait: we want it AT step base_steps before update 151!
                # Since train_cublas checks hot-swap after step k when accum==0, write request before starting or at step base_steps+ACCUM;
                # To ensure ALL ECHS arms swap at the EXACT same step (step base_steps + ACCUM = update 151), let's run 1 warmup update? No:
                # Even cleaner: copy resume, drop request BEFORE resume -> fires at step base_steps + ACCUM (after 1st resumed update), OR give every arm identical swap step = base_steps + ACCUM and run POST_UPDATES after swap!
                pass

            # Align ALL arms identically:
            # - ECHS arms resume from base_resume_file; observer drops request on step base_steps + ACCUM (update 151),
            #   then runs POST_UPDATES updates after swap (ending at step base_steps + ACCUM + POST_UPDATES*ACCUM).
            # - Wait: even better, for cold_restart we start directly at update 150 with exact matching LR schedule
            #   and evaluate at relative updates +10, +32, +120 after swap!
            swap_offset_updates = 0 if is_cold else 1  # ECHS triggers cleanly at end of first resumed update boundary
            target_steps = (POST_UPDATES * ACCUM) if is_cold else ((BASE_UPDATES + 1 + POST_UPDATES) * ACCUM)

            class _ArmObs:
                def __init__(self):
                    self.rel_updates = 0
                    self.swapped = is_cold
                    self.start_step = 0 if is_cold else (BASE_UPDATES + 1) * ACCUM

                def start(self, *a, **kw): pass

                def step(self, backend, model, optimizer, progress, batch, tokens, elapsed):
                    s = int(progress["steps"])
                    if not is_cold and s == base_steps + ACCUM - 1:
                        # Drop request right before the boundary microstep completes so maybe_handle_hotswap
                        # commits at exact step = base_steps + ACCUM (optimizer.accumulated == 0)!
                        req_payload = {
                            "op": arm["op"],
                            "request_id": f"ablation_{aname}",
                            "source": str(dir_b),
                            "name": "dom_b",
                            "fade_updates": int(arm["fade_updates"]),
                            "snapshot_before_swap": False,
                        }
                        if "momentum_damp" in arm:
                            req_payload["momentum_damp"] = arm["momentum_damp"]
                        if arm["op"] == "inject":
                            req_payload["weight"] = float(arm["weight"])
                            req_payload["on_exhaust"] = "cycle"
                        atomic_write_json(request_file(arm_ckpt), req_payload)
                    if not self.swapped and s >= self.start_step:
                        self.swapped = True
                    if self.swapped and s > self.start_step and optimizer.accumulated == 0:
                        self.rel_updates += 1
                        if optimizer.last_hotswap_alignment and "alignment" not in arm_extra:
                            arm_extra["alignment"] = dict(optimizer.last_hotswap_alignment)
                        if self.rel_updates in (1, 2, 3, 5, 10, 20, 32, 64, POST_UPDATES):
                            va_ppl = eval_val_ppl(model, val_a)
                            vb_ppl = eval_val_ppl(model, val_b)
                            eval_trace[f"u+{self.rel_updates:03d}"] = {"val_a_ppl": round(va_ppl, 4), "val_b_ppl": round(vb_ppl, 4)}
                            if self.rel_updates <= 10:
                                step_losses.append(vb_ppl)
                            if self.rel_updates == POST_UPDATES:
                                arm_extra["drift"] = compute_drift(base_weights_cache, snapshot_weight_norms(model))

            # For cold restart, pin the EXACT same cosine LR trajectory as the resumed arms
            cold_lr_fn = None
            if is_cold:
                tokens_per_step = BATCH_SIZE * SEQ_LEN
                aligned_base_tok = base_tokens + ACCUM * tokens_per_step
                def cold_lr_fn(step_idx: int) -> float:
                    tok_so_far = aligned_base_tok + (step_idx + 1) * tokens_per_step
                    return scheduled_lr(tok_so_far, pinned_horizon, PEAK_LR, "cosine", MIN_RATIO, 0.4, warmup_ratio=WARMUP_RATIO, init_ratio=INIT_RATIO)

            t_arm = time.perf_counter()
            res_arm = cublas_train(
                make_train_args(
                    cfg_path,
                    dir_b if is_cold else dir_a,
                    arm_out,
                    arm_ckpt,
                    from_weight=str(base_weight_file) if is_cold else "none",
                    from_resume=0 if is_cold else 1,
                    max_steps=target_steps,
                ),
                backend=backend,
                tokenizer=_DummyTok(),
                observer=_ArmObs(),
                learning_rate_schedule=cold_lr_fn,
            )
            wall_s = round(time.perf_counter() - t_arm, 2)
            ack_data = json.loads(ack_file(arm_ckpt).read_text(encoding="utf-8")) if ack_file(arm_ckpt).is_file() else None
            va_fin = eval_trace.get(f"u+{POST_UPDATES:03d}", {}).get("val_a_ppl")
            vb_fin = eval_trace.get(f"u+{POST_UPDATES:03d}", {}).get("val_b_ppl")
            gmean_fin = round(math.sqrt(va_fin * vb_fin), 4) if (va_fin and vb_fin) else None
            arm_summary = {
                "wall_s": wall_s,
                "final_train_loss": round(float(res_arm["loss"]), 4),
                "eval_trace": eval_trace,
                "val_b_u01": eval_trace.get("u+001", {}).get("val_b_ppl"),
                "val_b_u10": eval_trace.get("u+010", {}).get("val_b_ppl"),
                "val_b_u32": eval_trace.get("u+032", {}).get("val_b_ppl"),
                "val_b_final": vb_fin,
                "val_a_u01": eval_trace.get("u+001", {}).get("val_a_ppl"),
                "val_a_u10": eval_trace.get("u+010", {}).get("val_a_ppl"),
                "val_a_u32": eval_trace.get("u+032", {}).get("val_a_ppl"),
                "val_a_final": va_fin,
                "gmean_ab_final": gmean_fin,
                "drift": arm_extra.get("drift"),
                "alignment": arm_extra.get("alignment"),
                "ack_status": None if ack_data is None else ack_data.get("status"),
                "ack_lr_total_tokens": None if ack_data is None else ack_data.get("lr_total_tokens"),
            }
            results["arms"][aname] = arm_summary
            print(
                f"[{aname}] val_B: u+1={arm_summary['val_b_u01']} -> u+10={arm_summary['val_b_u10']} -> u+32={arm_summary['val_b_u32']} -> final={vb_fin} "
                f"| val_A: u+1={arm_summary['val_a_u01']} -> u+10={arm_summary['val_a_u10']} -> final={va_fin} "
                f"| gmean={gmean_fin} | drift={arm_summary['drift']} | align={arm_summary['alignment']} | wall={wall_s}s",
                flush=True,
            )

    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== ECHS ABLATION SUMMARY ===", flush=True)
    print(f"Base ckpt_A: val_A={base_metrics['val_a_ppl']:.2f} | val_B={base_metrics['val_b_ppl']:.2f}", flush=True)
    for aname, s in results["arms"].items():
        d = s.get("drift") or {}
        al = s.get("alignment") or {}
        print(
            f"  {aname:24s} | valB u+1={str(s['val_b_u01']):>7} u+10={str(s['val_b_u10']):>7} u+32={str(s['val_b_u32']):>7} fin={str(s['val_b_final']):>7} "
            f"| valA u+10={str(s['val_a_u10']):>6} fin={str(s['val_a_final']):>6} | gmean={str(s['gmean_ab_final']):>6} "
            f"| emb={d.get('embed_drift_pct', '-'):>5}% trk={d.get('trunk_drift_pct', '-'):>5}% | cos={al.get('rho', '-')}",
            flush=True,
        )
    print(f"\nWROTE {RESULT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_ablation())

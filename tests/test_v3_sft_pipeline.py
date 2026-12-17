"""CPU-only unit tests for Instinct V3 CPT/SFT/RLVR pipeline fixes."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from datasets.fingerprint import Hasher
from transformers import AutoTokenizer

from model.dense_cublas import optim as native_optim
from model.dense_cublas import training_profile as native_profile
from model.dense_cublas.data import Tokenizer as NativeTokenizer
from model.dense_cublas.sft_data import PackedSFT
from scripts.data_loader.lm_dataset import (
    SFTDataset,
    _best_fit_pack,
    _generate_sft_labels,
)
from trainer.train_code_rlvr import (
    _chunked_lm_head_logps_and_ent,
    build_rlvr_step_trajectories,
)
from trainer.train_cublas import parser as cublas_parser, read_config as cublas_read_config

ROOT = Path(__file__).resolve().parents[1]
MODEL_V3 = ROOT / "model_v3"


# ---------------------------------------------------------------------------
# 1. Optimizer dimensionless warmup & cosine min_ratio=0.1 guard
# ---------------------------------------------------------------------------

def test_scheduled_lr_warmup_with_default_min_ratio_not_bypassed():
    # Regression guard: min_ratio=0.1 shortcut must NOT bypass warmup_ratio > 0.
    lr0 = native_optim.scheduled_lr(
        0, 1000, 1.0e-4, schedule="cosine", min_ratio=0.1, warmup_ratio=0.1, init_ratio=0.2
    )
    assert math.isclose(lr0, 2.0e-5, rel_tol=1e-9)
    lr_mid = native_optim.scheduled_lr(
        50, 1000, 1.0e-4, schedule="cosine", min_ratio=0.1, warmup_ratio=0.1, init_ratio=0.2
    )
    assert math.isclose(lr_mid, 6.0e-5, rel_tol=1e-9)
    lr_peak = native_optim.scheduled_lr(
        100, 1000, 1.0e-4, schedule="cosine", min_ratio=0.1, warmup_ratio=0.1, init_ratio=0.2
    )
    assert math.isclose(lr_peak, 1.0e-4, rel_tol=1e-9)
    lr_end = native_optim.scheduled_lr(
        1000, 1000, 1.0e-4, schedule="cosine", min_ratio=0.1, warmup_ratio=0.1, init_ratio=0.2
    )
    assert math.isclose(lr_end, 1.0e-5, rel_tol=1e-9)


def test_scheduled_lr_unit_invariance_between_cpt_tokens_and_sft_steps():
    # Same fractional progress u=0.015 (inside 3% warmup) and u=0.50 (post-warmup)
    for frac in (0.0, 0.015, 0.03, 0.50, 1.0):
        lr_tok = native_optim.scheduled_lr(
            int(frac * 3_000_000_000),
            3_000_000_000,
            7.0e-5,
            schedule="sqrt",
            min_ratio=0.02,
            warmup_ratio=0.03,
            init_ratio=0.05,
        )
        lr_step = native_optim.scheduled_lr(
            int(frac * 100_000),
            100_000,
            7.0e-5,
            schedule="sqrt",
            min_ratio=0.02,
            warmup_ratio=0.03,
            init_ratio=0.05,
        )
        assert math.isclose(lr_tok, lr_step, rel_tol=1e-7)

    # Backward compatibility when warmup_ratio=0
    for s in (0, 250, 500, 1000):
        assert math.isclose(
            native_optim.scheduled_lr(s, 1000, 3e-4, schedule="cosine", min_ratio=0.1),
            native_optim.cosine_lr(s, 1000, 3e-4),
            rel_tol=1e-12,
        )


# ---------------------------------------------------------------------------
# 2. training_profile & train_cublas CLI contract for RTX 5090 16K SFT
# ---------------------------------------------------------------------------

def _v3_sft_cli_args(*extra: str):
    base = [
        "--train_type", "full_sft",
        "--config_path", "trainer/config_instinct_v3.json",
        "--max_position_embeddings", "16384",
        "--compute_profile", "v3_mxfp8_sft_16k",
        "--fp8", "1",
        "--fp8_filter", "auto",
        "--dtype", "bfloat16",
        "--param_dtype", "bf16",
        "--fused_ops",
        "--attention_backend", "cudnn",
        "--optimizer", "muon",
        "--muon_mantissa", "1",
        "--muon_gemm_backend", "cublas",
        "--allocator_backend", "async",
        "--batch_size", "1",
        "--max_seq_len", "16384",
        "--sequence_buckets", "16384",
        "--packing",
        "--packed_attention",
        "--loss_chunk_size", "1024",
        "--lr_warmup_ratio", "0.03",
        "--lr_init_ratio", "0.10",
        "--milestone_fracs", "0.85,0.90,0.95",
        *extra,
    ]
    return cublas_parser().parse_args(base)


def test_v2_mxfp8_sft_accepts_both_5070ti_and_5090_recipes():
    # Local 5070 Ti: ckpt=4, bf16 momentum, chunk=1024
    args_local = _v3_sft_cli_args("--use_grad_checkpoint", "4", "--muon_momentum_dtype", "bf16")
    cfg_local = cublas_read_config(args_local)
    assert cfg_local["use_grad_checkpoint"] == 4

    # Remote 5090: ckpt=5, fp32 momentum, chunk=2048
    args_5090 = _v3_sft_cli_args(
        "--use_grad_checkpoint", "5",
        "--muon_momentum_dtype", "fp32",
        "--loss_chunk_size", "2048",
    )
    cfg_5090 = cublas_read_config(args_5090)
    assert cfg_5090["use_grad_checkpoint"] == 5

    # Still rejects invalid ckpt=2 and invalid warmup_ratio >= 1
    with pytest.raises(ValueError):
        cublas_read_config(_v3_sft_cli_args("--use_grad_checkpoint", "2"))
    with pytest.raises(ValueError):
        cublas_read_config(_v3_sft_cli_args("--use_grad_checkpoint", "5", "--lr_warmup_ratio", "1.0"))
    with pytest.raises(ValueError):
        cublas_read_config(_v3_sft_cli_args("--use_grad_checkpoint", "5", "--milestone_fracs", "1.2"))


# ---------------------------------------------------------------------------
# 3. _best_fit_pack max_docs_per_block=48 Frost cap
# ---------------------------------------------------------------------------

def test_best_fit_pack_enforces_max_docs_per_block():
    # 200 tiny 20-token docs would pack into 1 block without a cap;
    # max_docs_per_block=48 must split them into ceil(200/48) = 5 blocks.
    seqs = [[10 + (i % 5)] * 20 for i in range(200)]
    labs = [[-100] * 10 + [10 + (i % 5)] * 10 for i in range(200)]
    packed = _best_fit_pack(seqs, labs, max_length=16384, pad_token_id=0, max_docs_per_block=48)
    assert len(packed["input_ids"]) == 5
    for seq_ids in packed["sequence_ids"]:
        real_docs = {s for s in seq_ids if s >= 0}
        assert 1 <= len(real_docs) <= 48
    assert sum(packed["valid_tokens"]) == 200 * 20


# ---------------------------------------------------------------------------
# 4. SFTDataset empty-think masking, malformed whitespace guard, tool turns & PackedSFT
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not MODEL_V3.is_dir(), reason="model_v3 tokenizer not present")
def test_sft_dataset_model_v3_empty_think_mask_tools_and_packed_sft_roundtrip(tmp_path: Path):
    tok = AutoTokenizer.from_pretrained(MODEL_V3, local_files_only=True)
    bos_id = tok(f"{tok.bos_token}assistant\n", add_special_tokens=False).input_ids
    eos_id = tok(f"{tok.eos_token}\n", add_special_tokens=False).input_ids
    empty_think_ids = tok("<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
    assert bos_id == [1, 430, 9879, 46]
    assert eos_id == [2, 46]
    assert empty_think_ids == [25, 307, 26, 307]

    # Malformed whitespace-only <think>\n   \n</think>\n\n must raise when mask_empty_think=True
    bad_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n   \n</think>\n\nhello<|im_end|>\n"
    bad_ids = tok(bad_prompt, add_special_tokens=False).input_ids
    with pytest.raises(ValueError, match="Malformed whitespace-only"):
        _generate_sft_labels(
            bad_ids, bos_id, eos_id, 512,
            empty_think_ids=empty_think_ids, think_open_id=25, think_close_id=26, tokenizer=tok,
        )

    # Build a small mixed JSONL: (1) no-think code, (2) think code, (3) no-think tool call, (4) overlength drop
    tools_json = json.dumps([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get city weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }])
    tc_json = json.dumps([{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}])
    rows = [
        {"conversations": [
            {"role": "user", "content": "Write a function add(a, b) returning a + b."},
            {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
        ]},
        {"conversations": [
            {"role": "user", "content": "Compute 2 + 2."},
            {"role": "assistant", "reasoning_content": "Two plus two equals four.", "content": "4"},
        ]},
        {"conversations": [
            {"role": "system", "content": "You are Instinct.", "tools": tools_json},
            {"role": "user", "content": "Weather in Tokyo?"},
            {"role": "assistant", "content": "", "tool_calls": tc_json},
            {"role": "tool", "content": '{"temp_c": 18}'},
            {"role": "assistant", "content": "It is 18C in Tokyo."},
        ]},
        {"conversations": [
            {"role": "user", "content": "long " * 400},
            {"role": "assistant", "content": "reply " * 400},
        ]},
    ]
    jsonl_path = tmp_path / "mini_v3_sft.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    ds = SFTDataset(
        str(jsonl_path),
        tok,
        max_length=512,
        packing=True,
        packing_mode="fixed",
        packing_batch_size=16,
        empty_think_ratio=1.0,
        mask_empty_think=True,
        add_system_ratio=0.0,
        discard_overlength=True,
        max_docs_per_block=48,
    )
    assert ds.discarded_long_sample_count == 1
    assert len(ds.samples) == 1

    # Verify zero supervised empty-think blocks and answer tokens remain supervised
    row = ds.samples[0]
    ids = list(row["input_ids"])
    mask = list(row["loss_mask"])
    sup_empty = unsup_empty = nonempty_sup = 0
    i = 0
    while i < len(ids) - len(bos_id) - 4:
        if ids[i : i + len(bos_id)] == bos_id:
            st = i + len(bos_id)
            if ids[st : st + 4] == empty_think_ids:
                if any(mask[st : st + 4]):
                    sup_empty += 1
                else:
                    unsup_empty += 1
                assert mask[st + 4] is True, "First answer/tool token after empty think must be supervised"
            elif ids[st] == 25:
                assert mask[st] is True and mask[st + 1] is True
                nonempty_sup += 1
            i = st + 1
        else:
            i += 1
    assert sup_empty == 0
    # 1 no-think code + 2 no-think assistant turns in tool conversation = 3 empty-think blocks
    assert unsup_empty == 3
    assert nonempty_sup == 1

    # Verify managed_cache options hash distinguishes mask_empty_think / add_system_ratio / max_docs_per_block
    h_masked = Hasher.hash({"mask_empty_think": True, "add_system_ratio": 0.0, "max_docs_per_block": 48})
    h_unmasked = Hasher.hash({"mask_empty_think": False, "add_system_ratio": 0.0, "max_docs_per_block": 48})
    h_sys = Hasher.hash({"mask_empty_think": True, "add_system_ratio": 0.2, "max_docs_per_block": 48})
    assert len({h_masked, h_unmasked, h_sys}) == 3

    # Verify Arrow IPC Stream export + PackedSFT native_v3 round-trip
    out_dir = tmp_path / "native_packed_16k"
    out_dir.mkdir()
    src_arrow = Path(ds.samples.cache_files[0]["filename"])
    dst_arrow = out_dir / "part-00000.arrow"
    dst_arrow.write_bytes(src_arrow.read_bytes())
    ns = hashlib.sha256(
        (MODEL_V3 / "tokenizer.json").read_bytes()
        + (MODEL_V3 / "tokenizer_config.json").read_bytes()
    ).hexdigest()
    manifest = {
        "full_raw_sample_count": 4,
        "raw_sample_count": 4,
        "packing_mode": "fixed",
        "discarded_long_sample_count": ds.discarded_long_sample_count,
        "bucket_ranges": ds.bucket_ranges,
        "files": [{"name": "part-00000.arrow", "bytes": dst_arrow.stat().st_size}],
        "identity": {"kind": "sft", "format": 2, "source": "test", "options": "test", "code": "test"},
        "native_tokenizer_namespace": ns,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    native_tok = NativeTokenizer(str(MODEL_V3))
    psft = PackedSFT(out_dir, native_tok, max_length=512)
    assert len(psft) == 1
    b_ids, b_labels, b_segs = psft.batch([0])
    assert b_ids.shape == (1, 512)
    assert int((b_labels != -100).sum()) > 0
    assert int((b_segs >= 0).sum()) == row["valid_tokens"]


# ---------------------------------------------------------------------------
# 5. RLVR checkpointed chunked LM-head parity & online dynamic boundary filter
# ---------------------------------------------------------------------------

def test_rlvr_checkpointed_lm_head_matches_exact_gradients():
    torch.manual_seed(0)
    B, C, H, V = 1, 600, 32, 128
    h_ref = torch.randn(B, C, H, requires_grad=True)
    w_ref = torch.randn(V, H, requires_grad=True)
    targets = torch.randint(0, V, (B, C))

    logits_ref = F.linear(h_ref, w_ref)
    log_probs_ref = F.log_softmax(logits_ref, dim=-1)
    lp_ref = log_probs_ref.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ent_ref = -(log_probs_ref.exp() * log_probs_ref).sum(dim=-1)
    loss_ref = -lp_ref.mean()
    loss_ref.backward()

    h_ck = h_ref.detach().clone().requires_grad_(True)
    w_ck = w_ref.detach().clone().requires_grad_(True)
    lp_ck, ent_ck = _chunked_lm_head_logps_and_ent(h_ck, targets, w_ck, chunk_size=128)
    loss_ck = -lp_ck.mean()
    loss_ck.backward()

    assert torch.allclose(lp_ck, lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_ck, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_ck.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_ck.grad, w_ref.grad, atol=1e-5, rtol=1e-5)


def test_rlvr_online_skip_all_pass_and_per_problem_mass_norm():
    # 3 problems x G=4 rollouts:
    # P0: 4/4 pass (trivial -> skipped!)
    # P1: 1/4 pass (short passing trace: 100 tok) + 1 unclosed_think (200 tok)
    # P2: 1/4 pass (long passing trace: 1000 tok)
    G = 4
    gens = []
    scored = []
    # P0: all 4 pass
    for _ in range(G):
        gens.append(([1, 2, 3], [10] * 50, False))
        scored.append({"passed": True, "rep_ratio": 0.99, "status": "passed"})
    # P1: 1 short pass (100 tok), 1 unclosed_think (200 tok), 2 failed
    gens.append(([1, 2, 3], [11] * 100, False))
    scored.append({"passed": True, "rep_ratio": 0.95, "status": "passed"})
    gens.append(([1, 2, 3], [12] * 200, True))
    scored.append({"passed": False, "rep_ratio": 0.90, "status": "unclosed_think"})
    for _ in range(2):
        gens.append(([1, 2, 3], [13] * 100, False))
        scored.append({"passed": False, "rep_ratio": 0.95, "status": "failed"})
    # P2: 1 long pass (1000 tok), 3 failed
    gens.append(([1, 2, 3], [21] * 1000, False))
    scored.append({"passed": True, "rep_ratio": 0.95, "status": "passed"})
    for _ in range(3):
        gens.append(([1, 2, 3], [22] * 100, False))
        scored.append({"passed": False, "rep_ratio": 0.95, "status": "failed"})

    active, pass_rates = build_rlvr_step_trajectories(
        gens, scored,
        problems_per_step=3, num_generations=G, max_total_len=4096,
        neg_ratio=0.05, skip_all_pass=True, per_problem_norm=True,
    )
    assert pass_rates == [1.0, 0.25, 0.25]
    # Only P1 pass (100 tok), P2 pass (1000 tok), and P1 unclosed_think neg (200 tok) should remain
    pos = [(p, c, w) for p, c, w in active if w > 0]
    neg = [(p, c, w) for p, c, w in active if w < 0]
    assert len(pos) == 2  # P0 (4/4 trivial) was skipped!
    assert len(neg) == 1
    # Equal token-weighted positive mass for P1 (100 tok) and P2 (1000 tok)!
    mass_p1 = len(pos[0][1]) * pos[0][2]
    mass_p2 = len(pos[1][1]) * pos[1][2]
    assert math.isclose(mass_p1, mass_p2, rel_tol=1e-6)
    # Negative mass strictly capped to <= 0.05 * total positive mass
    tot_pos_mass = mass_p1 + mass_p2
    tot_neg_mass = sum(len(c) * abs(w) for _, c, w in neg)
    assert tot_neg_mass <= 0.05 * tot_pos_mass + 1e-6


# ---------------------------------------------------------------------------
# 6. End-to-end pack_v3_sft_16k.py (Rust dataset_compiler + Arrow IPC Stream)
#    and build_identity_anchors --v3 hygiene
# ---------------------------------------------------------------------------

def test_v3_identity_anchors_zero_legacy_leak():
    import random
    from scripts.data_builder.build_identity_anchors import build_v3

    rows, stats = build_v3(random.Random(20261217), target_rows=240)
    assert len(rows) == 240
    assert stats["by_lang"]["zh"] > 60 and stats["by_lang"]["en"] > 60
    assert stats["think_rows"] > 40 and stats["nothink_rows"] > 80
    blob = json.dumps(rows, ensure_ascii=False).lower()
    assert "instinct" in blob and "l1bra" in blob
    assert "minicpm" in blob or "openbmb" in blob
    assert "instinctv2" not in blob and "instinctv1" not in blob


def test_pack_v3_sft_16k_end_to_end_with_dataset_compiler(tmp_path):
    import subprocess
    import sys

    compiler_candidates = [
        ROOT / "dataset_compiler/target/release/dataset_compiler.exe",
        ROOT / "dataset_compiler/target/release/dataset_compiler",
    ]
    if not any(p.exists() for p in compiler_candidates):
        pytest.skip("dataset_compiler release binary not built")
    if not (MODEL_V3 / "tokenizer.json").exists():
        pytest.skip("model_v3 tokenizer not available")

    jsonl_dir = tmp_path / "train_jsonl"
    jsonl_dir.mkdir()
    pq_dir = tmp_path / "train_parquet"
    out_dir = tmp_path / "native_packed_16k"

    tools_json = json.dumps([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather by city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ])
    tc_json = json.dumps([
        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}
    ])

    shard0 = [
        {
            "conversations": [
                {"role": "user", "content": "Add two integers a and b in Python."},
                {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "Compute 19 * 21 step by step."},
                {
                    "role": "assistant",
                    "reasoning_content": "19 * 21 = (20 - 1)(20 + 1) = 400 - 1 = 399.",
                    "content": "The answer is 399.",
                },
            ]
        },
    ]
    shard1 = [
        {
            "conversations": [
                {"role": "system", "content": "You are a helpful AI assistant.", "tools": tools_json},
                {"role": "user", "content": "Check weather in Tokyo."},
                {
                    "role": "assistant",
                    "reasoning_content": "I should call get_weather with city=Tokyo.",
                    "content": "",
                    "tool_calls": tc_json,
                },
                {"role": "tool", "content": '{"city":"Tokyo","temp":18}'},
                {"role": "assistant", "content": "Tokyo is currently 18C."},
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "I am Instinct, trained from scratch by L1bra."},
            ]
        },
    ]
    (jsonl_dir / "part-00.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in shard0) + "\n", encoding="utf-8"
    )
    (jsonl_dir / "part-01.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in shard1) + "\n", encoding="utf-8"
    )

    cmd = [
        sys.executable,
        str(ROOT / "scripts/data_builder/pack_v3_sft_16k.py"),
        "--input-jsonl", str(jsonl_dir),
        "--parquet-dir", str(pq_dir),
        "--out-dir", str(out_dir),
        "--tokenizer", str(MODEL_V3),
        "--max-length", "1024",
        "--max-docs-per-block", "48",
        "--num-export-shards", "2",
        "--compiler-threads", "2",
        "--num-proc", "1",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"pack_v3_sft_16k failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    rep = json.loads((out_dir / "packing.report.json").read_text(encoding="utf-8"))
    audit = rep["audit"]
    assert audit["supervised_empty_thinking_blocks"] == 0
    assert audit["unsupervised_empty_thinking_blocks"] == 3
    assert audit["nonempty_thinking_blocks"] == 2
    assert audit["max_docs_per_block_seen"] <= 48
    assert len(rep["parquet_verified"]) == 2
    assert sum(x["exact_rows_verified"] for x in rep["parquet_verified"]) == 4

    native_tok = NativeTokenizer(str(MODEL_V3))
    psft = PackedSFT(out_dir, native_tok, max_length=1024)
    assert len(psft) == audit["total_blocks"]


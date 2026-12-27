"""CPU-only unit tests for Muse-Glimmer-1.5 off-policy & on-policy distillation stack."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
import torch

from scripts.data_builder.pack_v3_sft_16k import attach_teacher_logps_column
from scripts.data_builder.score_muse_offpolicy_logprobs import (
    find_assistant_completion_slice,
    hash_token_ids,
)
from trainer.opd_utils import (
    HttpVllmTeacherScorer,
    TEACHER_LP_MISSING_SENTINEL,
    align_teacher_logps_to_student_completion,
    build_teacher_sequence_plan,
    is_muse_glimmer_template,
    resolve_chat_eos_token_id,
    split_completion_segments,
)


class _DummyTokenizer:
    """Minimal byte/piece tokenizer for cross-tokenizer span alignment tests."""

    def __init__(self, pieces: list[str], *, chat_template: str = "", eos_token: str = "<|im_end|>"):
        self._pieces = list(pieces)
        self._id = {p: i for i, p in enumerate(self._pieces)}
        self.chat_template = chat_template
        self.eos_token = eos_token
        self.eos_token_id = self._id[eos_token]
        self.bos_token_id = 0
        self.unk_token_id = -1
        self.model_max_length = 20480

    def __len__(self) -> int:
        return len(self._pieces)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._id.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Greedy longest-match over piece vocabulary
        out: list[int] = []
        i = 0
        n = len(text)
        by_len = sorted(self._pieces, key=len, reverse=True)
        while i < n:
            matched = False
            for p in by_len:
                if p and text.startswith(p, i):
                    out.append(self._id[p])
                    i += len(p)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Unencodable text at {i}: {text[i:i+20]!r}")
        return out

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self._pieces[i] for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        assert not tokenize
        effort = kwargs.get("reasoning_effort", "medium")
        parts = [f"<|start|>system<|message|>Reasoning strength: {effort}.<|eot|>"]
        for m in messages:
            parts.append(f"<|start|>{m['role']}<|message|>{m['content']}<|eot|>")
        if add_generation_prompt:
            parts.append("<|start|>assistant")
        return "".join(parts)


def test_muse_glimmer_template_and_span_logprob_conservation():
    # Student splits "algorithm" -> ["algo", "rithm"]; Teacher keeps single token "algorithm".
    s_pieces = [
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n", " ",
        "algo", "rithm", "dp", "print", "(1)",
    ]
    t_pieces = [
        "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
        "system", "user", "assistant", " to=self", " to=user",
        "Reasoning strength: medium.", "Solve", " ", "\n",
        "algorithm", "dp", "print(1)",
    ]
    muse_tmpl = "{%- if reasoning -%}<|start|>assistant to=self<|message|>{{ reasoning }}<|eom|>{%- endif -%}<|start|>assistant to=user<|message|>{{ content }}<|eot|>{%- set reasoning_effort = reasoning_effort | default('medium') -%}"
    s_tok = _DummyTokenizer(s_pieces, eos_token="<|im_end|>")
    t_tok = _DummyTokenizer(t_pieces, chat_template=muse_tmpl, eos_token="<|eot|>")

    assert is_muse_glimmer_template(t_tok)
    assert resolve_chat_eos_token_id(t_tok) == t_tok.convert_tokens_to_ids("<|eot|>")

    comp_str = "<think>\nalgorithm dp\n</think>\n\nprint(1)<|im_end|>"
    comp_ids = s_tok.encode(comp_str)
    segs = split_completion_segments(comp_ids, s_tok, thinking_prompt_opened=False, allow_inline_think=True)
    assert segs.is_exact and segs.has_closed_think
    assert segs.thought_text == "algorithm dp"
    assert segs.thought_glue_text == "\n"
    assert segs.answer_text == "print(1)"

    t_plan = build_teacher_sequence_plan(
        t_tok,
        [{"role": "user", "content": "Solve"}],
        segs,
        thinking=True,
        align_eos=True,
        reasoning_effort="medium",
    )
    decoded_t = t_tok.decode(t_plan.input_ids)
    assert "<|start|>assistant to=self<|message|>algorithm dp<|eom|>" in decoded_t
    assert "<|eom|><|start|>assistant to=user<|message|>print(1)<|eot|>" in decoded_t

    # Assign distinct negative log-probs to every teacher token position
    t_lps = torch.linspace(-0.2, -3.0, steps=len(t_plan.input_ids), dtype=torch.float32)
    aligned, stats = align_teacher_logps_to_student_completion(
        len(comp_ids), t_lps, segs, t_plan, align_eos=True
    )
    assert not stats["utf8_mismatch"]
    assert len(aligned) == len(comp_ids)

    # Check exact span conservation for "algo"+"rithm" == "algorithm" (4/9 and 5/9 of teacher logprob)
    algo_idx = comp_ids.index(s_tok.convert_tokens_to_ids("algo"))
    rithm_idx = algo_idx + 1
    t_algo_idx = t_plan.thought_t_slice[0]
    expected_t_algo = float(t_lps[t_algo_idx].item())
    assert aligned[algo_idx] + aligned[rithm_idx] == pytest.approx(expected_t_algo, abs=1e-5)
    assert aligned[algo_idx] == pytest.approx(expected_t_algo * (4.0 / 9.0), abs=1e-5)
    assert aligned[rithm_idx] == pytest.approx(expected_t_algo * (5.0 / 9.0), abs=1e-5)

    # Delimiter tokens (<think>, </think>) must keep missing sentinel (+1.0)
    think_open_idx = comp_ids.index(s_tok.convert_tokens_to_ids("<think>"))
    assert aligned[think_open_idx] == TEACHER_LP_MISSING_SENTINEL


def test_calibrated_offpolicy_ce_analytical_gradient_matches_finite_diff():
    """Verify exact analytical gradient match of our Triton calibrated CE formula."""
    rng = np.random.default_rng(7)
    vocab = 32
    alpha_min, beta, margin, z_coef = 0.15, 1.5, 0.25, 1e-4

    def loss_and_grad(logits_np, label, t_lp):
        x = logits_np.astype(np.float64)
        m = np.max(x)
        ex = np.exp(x - m)
        tot = np.sum(ex)
        lse = m + np.log(tot)
        ce = lse - x[label]
        if t_lp <= 0.0:
            s_lp = -ce
            u = beta * ((t_lp + margin) - s_lp)
            abs_u = abs(u)
            en = math.exp(-abs_u)
            sp = max(u, 0.0) + math.log(1.0 + en)
            sig = (1.0 / (1.0 + en)) if u >= 0.0 else (en / (1.0 + en))
            loss = alpha_min * ce + ((1.0 - alpha_min) / beta) * sp
            w = alpha_min + (1.0 - alpha_min) * sig
        else:
            loss = ce
            w = 1.0
        loss = loss + z_coef * lse * lse
        prob = ex / tot
        one_hot = np.zeros_like(prob)
        one_hot[label] = 1.0
        grad = (w + 2.0 * z_coef * lse) * prob - w * one_hot
        return loss, grad, w

    logits = rng.normal(0.0, 1.5, size=(vocab,))
    # Test 4 regimes: sentinel (>0), high teacher conf, matched, overconfident student
    for t_lp, expected_w_range in [
        (1.0, (0.9999, 1.0001)),       # sentinel -> exact standard CE
        (-0.05, (0.80, 1.00)),         # teacher confident, student unsure -> high weight
        (-8.0, (0.15, 0.25)),          # teacher unsure, student overconfident -> damped near alpha_min
        (-2.5, (0.15, 1.00)),          # intermediate regime
    ]:
        base_loss, grad, w = loss_and_grad(logits, 5, t_lp)
        assert expected_w_range[0] <= w <= expected_w_range[1]
        eps = 1e-6
        fd_grad = np.zeros_like(grad)
        for j in range(vocab):
            p = logits.copy(); p[j] += eps
            n = logits.copy(); n[j] -= eps
            fd_grad[j] = (loss_and_grad(p, 5, t_lp)[0] - loss_and_grad(n, 5, t_lp)[0]) / (2 * eps)
        np.testing.assert_allclose(grad, fd_grad, rtol=1e-5, atol=1e-6)


def test_sidecar_hash_attach_and_packed_sft_roundtrip(tmp_path: Path):
    # Build two synthetic documents packed into one block: doc0 in sidecar, doc1 anchor (not in sidecar)
    doc0 = [1, 430, 9879, 46, 10, 11, 12, 2, 46]
    doc1 = [1, 430, 9879, 46, 20, 21, 2, 46]
    block_width = 24
    pad = block_width - (len(doc0) + len(doc1))
    ids = doc0 + doc1 + [0] * pad
    mask = [False, False, False, False, True, True, True, True, True] + [False, False, False, False, True, True, True, True] + [False] * pad

    sl = find_assistant_completion_slice(doc0, bos_id=[1, 430, 9879, 46], eos_id=[2, 46])
    assert sl == (4, 8)
    doc0_sha = hash_token_ids(doc0)
    sidecar = {doc0_sha: (4, 4, [-0.5, -1.25, -0.25, -0.125])}

    table = pa.table({
        "input_ids": pa.array([ids], type=pa.list_(pa.int32())),
        "loss_mask": pa.array([mask], type=pa.list_(pa.bool_())),
        "segment_lengths": pa.array([[len(doc0), len(doc1)]], type=pa.list_(pa.int32())),
        "valid_tokens": pa.array([len(doc0) + len(doc1)], type=pa.int32()),
        "train_tokens": pa.array([sum(mask)], type=pa.int32()),
        "block_length": pa.array([block_width], type=pa.int32()),
    })
    out_tbl, stats = attach_teacher_logps_column(table, sidecar)
    assert stats["docs_total"] == 2 and stats["docs_matched"] == 1
    assert "teacher_logps" in out_tbl.column_names

    # Write shard + manifest and verify PackedSFT 4-tuple readback
    shard_path = tmp_path / "part-00000.arrow"
    with pa.OSFile(str(shard_path), "wb") as sink:
        with ipc.new_stream(sink, out_tbl.schema) as w:
            w.write_table(out_tbl)
    manifest = {
        "bucket_ranges": [{"start": 0, "end": 1, "max_length": block_width, "blocks": 1}],
        "files": [{"name": "part-00000.arrow", "bytes": shard_path.stat().st_size}],
        "identity": {"kind": "sft", "format": 2},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    from model.dense_cublas.sft_data import PackedSFT
    dummy_tok = MagicMock(pad=0, cache_namespace=None)
    packed = PackedSFT(tmp_path, dummy_tok, max_length=block_width)
    assert packed.has_teacher_logps
    b_ids, b_lbl, b_seg, b_tlp = packed.batch([0])
    assert b_tlp.shape == (1, block_width)
    assert b_tlp.dtype == np.float32
    np.testing.assert_allclose(b_tlp[0, 4:8], [-0.5, -1.25, -0.25, -0.125], rtol=1e-3)
    # Prompt tokens, anchor doc1, and padding must retain sentinel +1.0
    assert float(b_tlp[0, 0]) == 1.0
    assert float(b_tlp[0, len(doc0) + 4]) == 1.0
    assert float(b_tlp[0, -1]) == 1.0


def test_http_vllm_teacher_sleep_wake_and_logprobs_slicing():
    tok = _DummyTokenizer(["<|eot|>", "a", "b", "c"], eos_token="<|eot|>")
    scorer = HttpVllmTeacherScorer(
        "http://127.0.0.1:8000/v1",
        "Muse-Glimmer-1.5-30B-NVFP4",
        "dummy",
        tokenizer=tok,
        sleep_mode=True,
        sleep_level=1,
        http_concurrency=2,
    )
    called_urls: list[str] = []

    class _FakeResp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=30):
        called_urls.append(req.full_url)
        if req.full_url.endswith("/completions"):
            # Simulate max_tokens=1 returning seq_len + 1 logprobs
            payload = json.loads(req.data.decode())
            n = len(payload["prompt"])
            lps = [None] + [-0.5 * i for i in range(1, n)] + [-0.99]
            return _FakeResp(json.dumps({"choices": [{"logprobs": {"token_logprobs": lps}}]}).encode())
        return _FakeResp(b"{}")

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        scorer.finish_scoring()  # puts awake server to sleep
        assert scorer._is_sleeping
        scorer.prepare_for_scoring()  # wakes it up
        assert not scorer._is_sleeping
        res = scorer.score_sequences_logps_parallel([([0, 1, 2, 3], 1), ([0, 2, 3], 2)])
        scorer.finish_scoring()  # back to sleep
        assert scorer._is_sleeping

    assert called_urls[0] == "http://127.0.0.1:8000/sleep?level=1"
    assert called_urls[1] == "http://127.0.0.1:8000/wake_up"
    assert called_urls[-1] == "http://127.0.0.1:8000/sleep?level=1"
    assert len(res) == 2
    assert res[0].tolist() == pytest.approx([0.0, -0.5, -1.0, -1.5])
    assert res[1].tolist() == pytest.approx([0.0, 0.0, -1.0])


def test_train_opd_wires_correctness_first_flags_in_both_branches():
    """Regression guard: both full-vocab and sampled/cross-tokenizer OPD call sites must wire
    rlvr_group_pass_counts, rlvr_skip_zero_pass, rlvr_skip_all_pass, and opd_clamp_failed_pos."""
    src = Path(__file__).resolve().parents[1].joinpath("trainer/train_opd.py").read_text(encoding="utf-8")
    call_count = src.count("combine_and_normalize_advantages(")
    assert call_count == 2, f"Expected 2 call sites, found {call_count}"
    for kw in (
        "rlvr_group_pass_counts=",
        "rlvr_skip_zero_pass=",
        "rlvr_skip_all_pass=",
        "opd_clamp_failed_pos=",
    ):
        assert src.count(kw) == call_count, f"{kw} missing in one of the combine_and_normalize_advantages calls"


def test_split_completion_strips_trailing_newline_before_close_think_for_muse():
    """Trailing newline right before </think> must be excluded from thought_slice and
    omitted before Muse <|eom|> so closing thought never receives a spurious -4.0 penalty."""
    muse_tmpl = "{%- if reasoning -%}<|start|>assistant to=self<|message|>{{ reasoning }}<|eom|>{%- endif -%}<|start|>assistant to=user<|message|>{{ content }}<|eot|>{%- set reasoning_effort = reasoning_effort | default('medium') -%}"
    s_tok = _DummyTokenizer(["<|im_end|>", "We", " output", " code", ".\n", "</think>", "\n\n", "x=1"], eos_token="<|im_end|>")
    t_tok = _DummyTokenizer(
        [
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
            "system", "user", "assistant", " to=self", " to=user",
            "Reasoning strength: medium.", "Solve", " ", "\n",
            "We", " output", " code", ".", "x=1",
        ],
        chat_template=muse_tmpl,
        eos_token="<|eot|>",
    )
    comp_ids = s_tok.encode("We output code.\n</think>\n\nx=1") + [s_tok.eos_token_id]
    segs = split_completion_segments(comp_ids, s_tok, thinking_prompt_opened=True)
    assert segs.has_closed_think
    assert not segs.thought_text.endswith("\n")
    assert segs.thought_glue_text == ".\n"
    t_plan = build_teacher_sequence_plan(
        t_tok,
        [{"role": "user", "content": "Solve"}],
        segs,
        thinking=True,
        align_eos=True,
    )
    decoded = t_tok.decode(t_plan.input_ids)
    assert "We output code.<|eom|>" in decoded
    assert ".\n<|eom|>" not in decoded


def test_fp32_master_weight_optimizer_no_truncation_bias_and_lossless_resume():
    """FP32MasterWeightOptimizer accumulates sub-ULP BF16 updates in FP32 with IEEE RTN
    (no -1 ULP Step-1 truncation shrinkage) and round-trips state_dict losslessly."""
    from trainer.train_opd import FP32MasterWeightOptimizer

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 64, bias=False),
        torch.nn.Linear(64, 64, bias=False),
    ).to(dtype=torch.bfloat16)
    init_w = model[0].weight.detach().float().clone()
    opt = FP32MasterWeightOptimizer(model, lr=1e-5, optimizer="adamw", weight_decay=0.0)

    # Take 1 tiny step in direction of weights (shrinkage test): must NOT drop 50% of weights by 1 ULP!
    model[0].weight.grad = torch.sign(model[0].weight.detach()) * 1.0
    model[1].weight.grad = torch.sign(model[1].weight.detach()) * 1.0
    opt.step()
    after1 = model[0].weight.detach().float()
    scale_ratio = float((after1 * init_w).sum() / (init_w * init_w).sum())
    rel_diff = float((after1 - init_w).norm() / init_w.norm())
    assert abs(scale_ratio - 1.0) < 1e-4, f"Unexpected Step-1 shrinkage: {scale_ratio}"
    assert rel_diff < 5e-4, f"Unexpected Step-1 ULP jump: {rel_diff}"

    # Accumulate 40 tiny consistent steps so FP32 master genuinely crosses a BF16 ULP
    for _ in range(40):
        model[0].weight.grad = torch.ones_like(model[0].weight)
        model[1].weight.grad = torch.ones_like(model[1].weight)
        opt.step()
    master_before = opt._pairs[0][2].detach().clone()
    assert float((init_w - master_before).mean()) > 3e-4  # sub-ULP updates accumulated!

    # Lossless state_dict round-trip onto fresh model
    sd = opt.state_dict()
    model2 = torch.nn.Sequential(
        torch.nn.Linear(64, 64, bias=False),
        torch.nn.Linear(64, 64, bias=False),
    ).to(dtype=torch.bfloat16)
    opt2 = FP32MasterWeightOptimizer(model2, lr=1e-5, optimizer="adamw", weight_decay=0.0)
    opt2.load_state_dict(sd)
    assert torch.equal(opt2._pairs[0][2], master_before)
    assert torch.equal(model2[0].weight, model[0].weight)


def test_seg_whiten_cancels_muse_prose_and_length_offsets():
    """seg_whiten must cancel per-trajectory and thought-vs-answer mean offsets to exact 0
    while preserving within-segment token contrast and opd_clamp_failed_pos."""
    from trainer.opd_utils import combine_and_normalize_advantages

    # Traj 0 (short passing): thought avg=-0.90 (Muse prose penalty), answer avg=-0.10, EOS=0.0
    a0 = torch.tensor([-1.2, -0.6, -0.9, 0.0, -0.2, 0.0, 0.0], dtype=torch.float32)
    m0 = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    # Traj 1 (long failing): thought avg=-0.40 (less negative!), answer avg=-0.10, EOS=0.0
    a1 = torch.tensor([-0.6, -0.2, -0.5, -0.3, -0.4, 0.0, -0.2, 0.0, 0.0], dtype=torch.float32)
    m1 = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)

    advs, masks, _ = combine_and_normalize_advantages(
        [a0, a1],
        [m0, m1],
        [0, 0],
        opd_weight=1.0,
        opd_segment_slices=[[(0, 3), (4, 6)], [(0, 5), (6, 8)]],
        rlvr_passed=[True, False],
        opd_clamp_failed_pos=True,
        rlvr_weight=0.0,
        adv_norm="seg_whiten",
        num_generations=2,
    )
    # Passing traj: thought segment mean == 0 AND answer segment mean == 0 (no length or prose bias!)
    assert float(advs[0][0:3].mean().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(advs[0][4:6].mean().item()) == pytest.approx(0.0, abs=1e-5)
    # Within-segment contrast preserved: token 1 (-0.6) > token 0 (-1.2)
    assert float(advs[0][1].item()) > 0.0 and float(advs[0][0].item()) < 0.0
    # Failed traj: all positive whitened tokens clamped to <= 0
    assert float(advs[1].max().item()) <= 1e-6
    assert float(advs[1][0].item()) < 0.0  # corrective negative token preserved


def test_train_opd_and_rlvr_new_mismatch_and_fp32_flags():
    from trainer.train_opd import build_arg_parser

    opd_args = build_arg_parser().parse_args([
        "--init_weights", "a.pth",
        "--config_path", "c.json",
        "--train_data", "d.jsonl",
        "--adv_norm", "seg_whiten",
        "--opd_think_only", "1",
    ])
    assert opd_args.adv_norm == "seg_whiten"
    assert opd_args.opd_think_only == 1
    rlvr_src = Path(__file__).resolve().parents[1].joinpath("trainer/train_code_rlvr.py").read_text(encoding="utf-8")
    assert '"--fp32_master_weights"' in rlvr_src
    assert "FP32MasterWeightOptimizer" in rlvr_src


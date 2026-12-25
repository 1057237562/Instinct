"""Unit & integration tests for trainer/opd_utils.py and trainer/train_opd.py."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.model_instinct import InstinctConfig, InstinctForCausalLM
from trainer import opd_utils as opd
from trainer import train_opd


# ---------------------------------------------------------------------------
# Minimal mock tokenizers & causal LMs for deterministic CPU tests
# ---------------------------------------------------------------------------

class _PieceTokenizer:
    """Simple deterministic variable-chunk tokenizer (no HF download required)."""

    def __init__(self, pieces: list[str], *, eos_token: str = "<eos>") -> None:
        self.eos_token = eos_token
        self.vocab_list = [eos_token] + list(pieces)
        self.tok_to_id = {s: i for i, s in enumerate(self.vocab_list)}
        self.eos_token_id = 0
        self.bos_token_id = None
        self.pad_token_id = 0
        self.all_special_ids = [0]
        self.chat_template = None
        self.model_max_length = 4096

    def __len__(self) -> int:
        return len(self.vocab_list)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Longest-match greedy tokenization; falls back to single char pieces.
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for length in range(min(16, n - i), 0, -1):
                sub = text[i : i + length]
                tid = self.tok_to_id.get(sub)
                if tid is not None and tid != 0:
                    matched = (tid, length)
                    break
            assert matched is not None, f"Unencodable char {text[i]!r} in {text!r}"
            out.append(matched[0])
            i += matched[1]
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts = []
        for i in ids:
            if skip_special_tokens and i == self.eos_token_id:
                continue
            parts.append(self.vocab_list[i])
        return "".join(parts)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, *, softcap: float = 0.0, dim_model_base: int | None = None):
        super().__init__()
        self.softcap = softcap
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            max_position_embeddings=256,
            **({"dim_model_base": dim_model_base} if dim_model_base is not None else {}),
        )
        self.model = self._Backbone(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=True)

    class _Backbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = torch.tanh(self.proj(self.emb(input_ids)))
            return SimpleNamespace(last_hidden_state=h)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        logits = self.lm_head(h)
        dmb = getattr(self.config, "dim_model_base", None)
        if dmb is not None:
            logits = logits * (float(dmb) / float(self.config.hidden_size))
        if self.softcap > 0.0:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# 1. Byte-level decoding & byte-span alignment
# ---------------------------------------------------------------------------

def test_model_v3_byte_chunks_exact_across_code_cjk_emoji():
    tok_dir = ROOT / "model_v3"
    if not tok_dir.is_dir():
        pytest.skip("model_v3 tokenizer missing")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    samples = [
        "def solve(arr: list[int]) -> int:\n\treturn sum(x for x in arr if x > 0)\n",
        "#include <bits/stdc++.h>\nusing namespace std;\nint main(){ cout << (1<<20) << '\\n'; }\n",
        "动态规划状态转移方程：dp[i][j] = min(dp[i-1][j], dp[i][j-1]) + cost[i][j]。🚀🔥",
        "   leading spaces   and\r\nCRLF\n\n### Solution\n```python\nprint('hi')\n```",
    ]
    for s in samples:
        ids = tok.encode(s, add_special_tokens=False)
        chunks, full_b, exact = opd.tokens_to_byte_chunks(tok, ids)
        assert exact, f"Failed exact decode for {s!r}"
        assert len(chunks) == len(ids)
        assert full_b == s.encode("utf-8")
        assert b"".join(chunks) == s.encode("utf-8")


def test_align_byte_chunks_handles_subwords_cjk_zero_bytes_and_max_span():
    # Subword mismatch: ["enum", "erate", "()"] vs ["enumerate", "()"]
    res = opd.align_byte_chunks(
        [b"enum", b"erate", b"()"],
        [b"enumerate", b"()"],
        max_span_tokens=16,
    )
    assert not res.utf8_mismatch
    assert [(s.s_start, s.s_end, s.t_start, s.t_end) for s in res.spans] == [
        (0, 2, 0, 1),
        (2, 3, 1, 2),
    ]
    assert res.aligned_s_tokens == 3
    assert res.aligned_t_tokens == 2

    # Split multi-byte UTF-8 CJK char '中' (0xE4 0xB8 0xAD) MUST NOT split on continuation byte.
    cjk = opd.align_byte_chunks(
        [b"\xe4\xb8", b"\xad", b"!"],
        [b"\xe4", b"\xb8", b"\xad", b"!"],
        max_span_tokens=16,
    )
    assert not cjk.utf8_mismatch
    assert [(s.s_start, s.s_end, s.t_start, s.t_end) for s in cjk.spans] == [
        (0, 2, 0, 3),
        (2, 3, 3, 4),
    ]

    # Leading / interior zero-byte special tokens do not emit empty spans.
    zb = opd.align_byte_chunks(
        [b"", b"foo", b"", b"bar"],
        [b"foo", b"bar"],
    )
    assert not zb.utf8_mismatch
    assert len(zb.spans) == 2
    assert zb.spans[0].s_start == 0 and zb.spans[0].s_end == 3
    assert zb.spans[1].s_start == 3 and zb.spans[1].s_end == 4

    # Oversized span skipped when exceeding max_span_tokens.
    long_res = opd.align_byte_chunks(
        [b"a", b"b", b"c", b"d", b"!"],
        [b"abcd", b"!"],
        max_span_tokens=3,
    )
    assert long_res.skipped_too_long_spans == 1
    assert long_res.skipped_too_long_s_tokens == 4
    assert len(long_res.spans) == 1
    assert long_res.spans[0].s_start == 4 and long_res.spans[0].s_end == 5

    # Mismatched raw bytes rejected cleanly.
    bad = opd.align_byte_chunks([b"hello"], [b"Hello"])
    assert bad.utf8_mismatch
    assert bad.spans == []


# ---------------------------------------------------------------------------
# 2. <think> segmentation & cross-tokenizer span advantage parity
# ---------------------------------------------------------------------------

def test_split_completion_segments_closed_unclosed_nothink_and_eos():
    tok_dir = ROOT / "model_v3"
    if not tok_dir.is_dir():
        pytest.skip("model_v3 tokenizer missing")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    # Prompt-opened `<think>\n` (`open_thinking=True`)
    comp_text = "Check base case n=1.\nUse prefix sums.\n</think>\n\n```python\nprint(42)\n```"
    comp_ids = tok.encode(comp_text, add_special_tokens=False) + [tok.eos_token_id]
    seg = opd.split_completion_segments(comp_ids, tok, thinking_prompt_opened=True)
    assert seg.is_exact
    assert seg.has_closed_think
    assert seg.eos_index == len(comp_ids) - 1
    assert seg.thought_slice is not None and "prefix sums" in (seg.thought_text + seg.thought_glue_text)
    assert seg.answer_slice is not None and "print(42)" in (seg.answer_lead_glue + seg.answer_text)
    assert "</think>" not in seg.thought_text and "</think>" not in seg.answer_text

    # Unclosed `<think>` truncated mid-CJK byte token
    raw_cjk_ids = tok.encode("思考过程：中文", add_special_tokens=False)
    # Drop final byte token if '文' spans multiple byte tokens (always valid test either way)
    trunc_ids = raw_cjk_ids[:-1]
    seg_unc = opd.split_completion_segments(trunc_ids, tok, thinking_prompt_opened=True)
    assert seg_unc.is_exact
    assert not seg_unc.has_closed_think
    assert seg_unc.answer_slice is None
    assert seg_unc.eos_index is None
    seg_unc.thought_text.encode("utf-8")  # strictly valid UTF-8

    # No-think mode
    ans_ids = tok.encode("```python\nreturn x + 1\n```", add_special_tokens=False)
    seg_nt = opd.split_completion_segments(ans_ids, tok, thinking_prompt_opened=False)
    assert seg_nt.is_exact
    assert seg_nt.thought_slice is None
    assert seg_nt.answer_slice == (0, len(ans_ids))


def test_cross_tokenizer_span_advantages_zero_token_count_bias():
    # Student splits "enumerate" into ["enum", "erate"]; teacher uses ["enumerate"].
    chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n<>/:()_=-+.*#`|")
    s_tok = _PieceTokenizer(["enum", "erate", "()", "</think>"] + chars)
    t_tok = _PieceTokenizer(["enumerate", "()", "</think>"] + chars)
    assert not opd.tokenizers_identical(s_tok, t_tok)
    assert opd.tokenizers_identical(s_tok, s_tok)

    comp_ids = s_tok.encode("enumerate()\n</think>\n\nenumerate()") + [s_tok.eos_token_id]
    segs = opd.split_completion_segments(comp_ids, s_tok, thinking_prompt_opened=True)
    assert segs.has_closed_think
    msgs = [{"role": "user", "content": "hi"}]
    t_plan = opd.build_teacher_sequence_plan(t_tok, msgs, segs, thinking=True, align_eos=True)

    # Give student ["enum": -4.0, "erate": -0.2] (sum = -4.2) and teacher ["enumerate": -3.8].
    # True span difference = -3.8 - (-4.2) = +0.4 regardless of 2 vs 1 tokens!
    s_lp = torch.full((len(comp_ids),), -1.0)
    assert segs.thought_slice is not None and segs.answer_slice is not None
    ts0 = segs.thought_slice[0]
    s_lp[ts0] = -4.0
    s_lp[ts0 + 1] = -0.2
    s_lp[ts0 + 2] = -0.5  # "()"
    s_lp[segs.eos_index] = -0.3

    t_lp = torch.full((len(t_plan.input_ids),), -1.0)
    assert t_plan.thought_t_slice is not None and t_plan.eos_t_index is not None
    tt0 = t_plan.thought_t_slice[0]
    t_lp[tt0] = -3.8       # "enumerate"
    t_lp[tt0 + 1] = -0.5   # "()"
    t_lp[t_plan.eos_t_index] = -0.1

    res_exact = opd.compute_cross_tokenizer_span_advantages(
        s_lp, t_lp, segs, t_plan, adv_clip=5.0, span_adv_mode="exact", align_eos=True,
    )
    assert not res_exact.utf8_mismatch
    assert res_exact.advantages[ts0].item() == pytest.approx(0.4, abs=1e-5)
    assert res_exact.advantages[ts0 + 1].item() == pytest.approx(0.4, abs=1e-5)
    assert res_exact.advantages[ts0 + 2].item() == pytest.approx(0.0, abs=1e-5)
    assert res_exact.advantages[segs.eos_index].item() == pytest.approx(0.2, abs=1e-5)
    # Delimiter `</think>` tokens must remain strictly masked out.
    delim_start = segs.thought_slice[1]
    delim_end = segs.answer_slice[0]
    assert delim_end > delim_start
    assert torch.all(res_exact.mask[delim_start:delim_end] == 0.0)
    assert torch.all(res_exact.advantages[delim_start:delim_end] == 0.0)

    # `per_token` mode divides multi-token span diff by |S_u| = 2 -> +0.2 each.
    res_pt = opd.compute_cross_tokenizer_span_advantages(
        s_lp, t_lp, segs, t_plan, adv_clip=5.0, span_adv_mode="per_token", align_eos=True,
    )
    assert res_pt.advantages[ts0].item() == pytest.approx(0.2, abs=1e-5)
    assert res_pt.advantages[ts0 + 1].item() == pytest.approx(0.2, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. Advantage normalization, RLVR mixing, surrogate loss & full-vocab KL
# ---------------------------------------------------------------------------

def test_combine_and_normalize_advantages_modes_and_neg_ratio():
    advs = [
        torch.tensor([-2.0, -4.0, 99.0]),   # token 2 masked
        torch.tensor([0.0, -2.0]),
        torch.tensor([-6.0, -4.0]),
        torch.tensor([-2.0, -4.0]),
    ]
    masks = [
        torch.tensor([1.0, 1.0, 0.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
    ]
    gids = [0, 0, 1, 1]

    # Auto selects group_center when num_generations > 1: each group has exact zero mean.
    out_g, out_m, _ = opd.combine_and_normalize_advantages(
        advs, masks, gids, adv_norm="auto", num_generations=2,
    )
    g0_vals = torch.cat([out_g[0][out_m[0] > 0.5], out_g[1][out_m[1] > 0.5]])
    g1_vals = torch.cat([out_g[2][out_m[2] > 0.5], out_g[3][out_m[3] > 0.5]])
    assert g0_vals.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert g1_vals.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert out_g[0][2].item() == 0.0  # masked token stays 0

    # Whiten produces zero mean and unit std.
    out_w, _, _ = opd.combine_and_normalize_advantages(
        advs, masks, gids, adv_norm="whiten", num_generations=2,
    )
    all_w = torch.cat([a[m > 0.5] for a, m in zip(out_w, masks)])
    assert all_w.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert all_w.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-3)

    # neg_ratio cap scales down negative mass to <= 0.1 * pos_mass without changing positives.
    out_nr, m_nr, _ = opd.combine_and_normalize_advantages(
        [torch.tensor([1.0, -5.0, -5.0])],
        [torch.tensor([1.0, 1.0, 1.0])],
        [0],
        adv_norm="none",
        neg_ratio=0.1,
    )
    pos_mass = float(out_nr[0].clamp_min(0.0).sum().item())
    neg_mass = float((-out_nr[0]).clamp_min(0.0).sum().item())
    assert pos_mass == pytest.approx(1.0, abs=1e-6)
    assert neg_mass == pytest.approx(0.1, abs=1e-6)
    assert torch.all(m_nr[0] == 1.0)

    # Hybrid OPD + RLVR: group 0 has testable rewards (1.0 vs 0.0), group 1 has None (pure OPD).
    out_h, m_h, _ = opd.combine_and_normalize_advantages(
        advs, masks, gids,
        opd_weight=1.0,
        rlvr_rewards=[1.0, 0.0, None, None],
        rlvr_weight=0.5,
        adv_norm="group_center",
        num_generations=2,
    )
    # Masked token in traj 0 now receives pure RLVR outcome advantage (+0.5 * +1.0 = +0.5).
    assert m_h[0][2].item() == 1.0
    assert out_h[0][2].item() == pytest.approx(0.5, abs=1e-3)
    # Group 1 unaffected by RLVR.
    assert torch.allclose(out_h[2], out_g[2])


def test_cispo_vs_dapo_surrogate_loss_on_policy_and_clipped():
    old_lp = torch.tensor([-1.0, -2.0, -0.5, -1.5])
    adv = torch.tensor([1.5, -1.0, 2.0, -0.5])
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0])

    # On-policy (new_lp == old_lp -> ratio == 1.0): exact identical gradients.
    lp_c = old_lp.clone().requires_grad_(True)
    loss_c, clip_c = opd.compute_opd_surrogate_loss(lp_c, old_lp, adv, mask, loss_type="cispo")
    loss_c.sum().backward()

    lp_d = old_lp.clone().requires_grad_(True)
    loss_d, clip_d = opd.compute_opd_surrogate_loss(lp_d, old_lp, adv, mask, loss_type="dapo")
    loss_d.sum().backward()

    assert clip_c == 0 and clip_d == 0
    assert torch.allclose(lp_c.grad, lp_d.grad, atol=1e-6)
    assert lp_c.grad[3].item() == 0.0

    # Far off-policy positive shift: DAPO zeroes grad, CISPO preserves bounded grad.
    shifted = old_lp + torch.tensor([2.5, 0.0, 0.0, 0.0])
    lp_c2 = shifted.clone().requires_grad_(True)
    lc2, cc2 = opd.compute_opd_surrogate_loss(lp_c2, old_lp, adv, mask, loss_type="cispo", cispo_eps_high=5.0)
    lc2.sum().backward()
    lp_d2 = shifted.clone().requires_grad_(True)
    ld2, cd2 = opd.compute_opd_surrogate_loss(lp_d2, old_lp, adv, mask, loss_type="dapo", epsilon_high=0.28)
    ld2.sum().backward()
    assert cc2 == 1 and cd2 == 1
    assert lp_d2.grad[0].item() == pytest.approx(0.0, abs=1e-6)
    assert lp_c2.grad[0].item() == pytest.approx(-5.0 * 1.5, abs=1e-5)

    # ref_kl_beta == 0 at new_lp == ref_lp, strictly positive when shifted.
    l_same, _ = opd.compute_opd_surrogate_loss(old_lp, old_lp, torch.zeros_like(adv), mask, ref_lp=old_lp, ref_kl_beta=0.1)
    assert l_same.sum().item() == pytest.approx(0.0, abs=1e-6)
    l_diff, _ = opd.compute_opd_surrogate_loss(old_lp + 0.5, old_lp, torch.zeros_like(adv), mask, ref_lp=old_lp, ref_kl_beta=0.1)
    assert l_diff.sum().item() > 0.0


def test_chunked_full_vocab_reverse_kl_matches_naive_forward_and_backward():
    torch.manual_seed(7)
    hs = torch.randn(1, 17, 24, requires_grad=True)
    ws = torch.randn(48, 24, requires_grad=True)
    ht = torch.randn(1, 17, 16)
    wt = torch.randn(48, 16)
    temp = 1.5
    scale_t = 0.75

    kl_chk, ent_chk = opd.chunked_full_vocab_reverse_kl(
        hs, ws, ht, wt, temperature=temp, logit_scale_t=scale_t, chunk_size=5,
    )
    kl_chk.mean().backward()
    g_hs_chk = hs.grad.clone()
    g_ws_chk = ws.grad.clone()

    hs2 = hs.detach().clone().requires_grad_(True)
    ws2 = ws.detach().clone().requires_grad_(True)
    log_ps = F.log_softmax(F.linear(hs2, ws2) / temp, dim=-1)
    ps = log_ps.exp()
    log_pt = F.log_softmax((F.linear(ht, wt) * scale_t) / temp, dim=-1)
    kl_ref = (ps * (log_ps - log_pt)).sum(dim=-1) * (temp * temp)
    ent_ref = -(ps * log_ps).sum(dim=-1)
    kl_ref.mean().backward()

    assert torch.allclose(kl_chk.detach(), kl_ref.detach(), atol=1e-5)
    assert torch.allclose(ent_chk.detach(), ent_ref.detach(), atol=1e-5)
    assert torch.allclose(g_hs_chk, hs2.grad, atol=1e-5)
    assert torch.allclose(g_ws_chk, ws2.grad, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. TeacherScorer backends (Local HF chunked + softcap fallback, HTTP mock)
# ---------------------------------------------------------------------------

def test_local_hf_teacher_scorer_chunked_parity_and_softcap_fallback():
    torch.manual_seed(11)
    tok = _PieceTokenizer([chr(ord("a") + i) for i in range(63)])

    # Standard causal LM with muP dim_model_base scaling -> chunked fast path passes probe.
    m_mup = _TinyCausalLM(vocab=64, hidden=32, dim_model_base=16)
    scorer = opd.LocalHFTeacherScorer(
        "mock_mup", device="cpu", dtype=torch.float32, chunk_size=4, model=m_mup, tokenizer=tok,
    )
    assert scorer._use_chunked
    assert scorer.supports_full_vocab
    ids = [1, 5, 12, 3, 27, 41, 2, 9, 18, 6]
    got = scorer.score_sequence_logps(ids, start_pos=3, temperature=1.2)
    with torch.no_grad():
        logits = m_mup(torch.tensor([ids])).logits[:, 2:-1, :] / 1.2
        ref = F.log_softmax(logits, dim=-1).gather(-1, torch.tensor([ids[3:]]).unsqueeze(-1)).squeeze(-1).squeeze(0)
    assert torch.all(got[:3] == 0.0)
    assert torch.allclose(got[3:], ref, atol=1e-5)

    # Custom logit softcap -> parity probe catches mismatch and falls back to full logits cleanly!
    m_cap = _TinyCausalLM(vocab=64, hidden=32, softcap=1.5)
    with torch.no_grad():
        m_cap.lm_head.weight.mul_(4.0)
    scorer_cap = opd.LocalHFTeacherScorer(
        "mock_cap", device="cpu", dtype=torch.float32, chunk_size=4, model=m_cap, tokenizer=tok,
    )
    assert not scorer_cap._use_chunked
    got_cap = scorer_cap.score_sequence_logps(ids, start_pos=2)
    with torch.no_grad():
        logits_c = m_cap(torch.tensor([ids])).logits[:, 1:-1, :]
        ref_c = F.log_softmax(logits_c, dim=-1).gather(-1, torch.tensor([ids[2:]]).unsqueeze(-1)).squeeze(-1).squeeze(0)
    assert torch.allclose(got_cap[2:], ref_c, atol=1e-5)


def test_http_vllm_teacher_scorer_mock():
    tok = _PieceTokenizer(["a", "b", "c", "d"])
    seen_payloads = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            seen_payloads.append(body)
            n = len(body["prompt"])
            resp = {"choices": [{"logprobs": {"token_logprobs": [None] + [-0.25 * i for i in range(1, n)]}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        scorer = opd.HttpVllmTeacherScorer(f"http://127.0.0.1:{port}", "mock-teacher", "mock", tokenizer=tok)
        got = scorer.score_sequence_logps([1, 2, 3, 4], start_pos=2)
        assert got.tolist() == pytest.approx([0.0, 0.0, -0.5, -0.75], abs=1e-6)
        assert seen_payloads[0]["echo"] is True and seen_payloads[0]["max_tokens"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 5. Auto-detecting prompt dataset loader (JSONL + Parquet + filters)
# ---------------------------------------------------------------------------

def test_load_opd_prompts_auto_detects_all_schemas(tmp_path: Path):
    jsonl_p = tmp_path / "mixed.jsonl"
    rows = [
        # RLVR JSONL row with WASI tests
        {
            "id": "rlvr_1",
            "difficulty": "medium",
            "domain": "code",
            "system_prompt": "Solve in Python.",
            "user_prompt": "Sum two integers.",
            "is_fn_call": False,
            "inputs": ["1 2\n"],
            "outputs": ["3\n"],
        },
        # ChatML conversations (with trailing assistant turn stripped)
        {
            "id": "chat_1",
            "difficulty": "hard",
            "domain": "math",
            "conversations": [
                {"from": "human", "value": "Prove sqrt(2) is irrational."},
                {"from": "gpt", "value": "Suppose p/q..."},
            ],
        },
        # Plain rStar-style question + starter code
        {
            "question_id": "rstar_1",
            "difficulty": "easy",
            "domain": "code",
            "question": "Reverse a linked list.",
            "starter_code": "class Solution:\n    pass",
        },
        # test_code-style WASI-testable problem (e.g. PrimeIntellect / HumanEval-style check())
        {
            "id": "tc_1",
            "difficulty": "hard",
            "domain": "code",
            "user_prompt": "Implement solve(x).",
            "test_code": "def check(fn): assert fn(2) == 4",
            "entry_point": "solve",
        },
        # Unhydrated placeholder "-" must be skipped!
        {"id": "bad_1", "question": "-"},
    ]
    jsonl_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = opd.load_opd_prompts(jsonl_p)
    assert [r["id"] for r in loaded] == ["rlvr_1", "chat_1", "rstar_1", "tc_1"]
    assert loaded[0]["has_wasi_tests"] is True
    assert loaded[1]["has_wasi_tests"] is False
    assert loaded[3]["has_wasi_tests"] is True
    assert loaded[1]["messages"][-1]["role"] == "user"
    assert "Starter code:" in loaded[2]["user_prompt"]

    only_code = opd.load_opd_prompts(jsonl_p, domains={"code"}, difficulties={"medium"})
    assert [r["id"] for r in only_code] == ["rlvr_1"]

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq_p = tmp_path / "prompts.parquet"
    pq.write_table(
        pa.table({"id": ["p1", "p2"], "prompt": ["Find shortest path.", "Count primes up to n."], "domain": ["code", "math"]}),
        pq_p,
    )
    pq_loaded = opd.load_opd_prompts(pq_p, domains={"math"})
    assert len(pq_loaded) == 1 and pq_loaded[0]["id"] == "p2"


# ---------------------------------------------------------------------------
# 6. Packed vs unpacked InstinctForCausalLM backward parity & full-vocab step
# ---------------------------------------------------------------------------

def test_packed_opd_backward_matches_unpacked_on_tiny_instinct():
    torch.manual_seed(42)
    cfg = InstinctConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=96,
        max_position_embeddings=128,
        flash_attn=False,
        dropout=0.0,
        tie_word_embeddings=True,
    )
    m_packed = InstinctForCausalLM(cfg).eval()
    m_unpacked = InstinctForCausalLM(cfg).eval()
    m_unpacked.load_state_dict(m_packed.state_dict())

    t1 = train_opd.PackedOPDTrajectory(
        prompt_ids=[1, 5, 8, 12],
        comp_ids=[9, 14, 22, 31, 4],
        adv=torch.tensor([0.8, -0.4, 0.0, 1.2, -0.6]),
        mask=torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0]),
    )
    t2 = train_opd.PackedOPDTrajectory(
        prompt_ids=[2, 7, 19],
        comp_ids=[11, 25, 3, 18],
        adv=torch.tensor([-0.5, 0.9, 0.3, -0.7]),
        mask=torch.tensor([1.0, 1.0, 1.0, 1.0]),
    )
    total_active = float(t1.mask.sum() + t2.mask.sum())

    # Compare packed logps vs unpacked logps first
    lp_pack = train_opd.compute_packed_student_logps(
        m_packed, [(t1.prompt_ids, t1.comp_ids), (t2.prompt_ids, t2.comp_ids)],
        max_pack_tokens=64, pad_multiple=1, device="cpu",
    )
    lp_unp = train_opd.compute_packed_student_logps(
        m_unpacked, [(t1.prompt_ids, t1.comp_ids), (t2.prompt_ids, t2.comp_ids)],
        max_pack_tokens=0, pad_multiple=1, device="cpu",
    )
    assert torch.allclose(lp_pack[0], lp_unp[0], atol=1e-5)
    assert torch.allclose(lp_pack[1], lp_unp[1], atol=1e-5)

    # Compare backward gradients
    loss_p, ent_p, _ = train_opd.packed_opd_block_backward(
        m_packed, [(0, t1), (1, t2)], total_active,
        loss_type="cispo", pad_multiple=1, device="cpu",
    )
    loss_u1, ent_u1, _ = train_opd.packed_opd_block_backward(
        m_unpacked, [(0, t1)], total_active,
        loss_type="cispo", pad_multiple=1, device="cpu",
    )
    loss_u2, ent_u2, _ = train_opd.packed_opd_block_backward(
        m_unpacked, [(1, t2)], total_active,
        loss_type="cispo", pad_multiple=1, device="cpu",
    )
    assert loss_p == pytest.approx(loss_u1 + loss_u2, abs=1e-5)
    assert ent_p == pytest.approx(ent_u1 + ent_u2, abs=1e-5)
    for (n1, p1), (_, p2) in zip(m_packed.named_parameters(), m_unpacked.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch on {n1}"


def test_full_vocab_opd_update_reduces_kl():
    torch.manual_seed(99)
    cfg = InstinctConfig(
        hidden_size=48, intermediate_size=96, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=64, flash_attn=False, dropout=0.0,
    )
    student = InstinctForCausalLM(cfg)
    teacher_m = InstinctForCausalLM(cfg)
    with torch.no_grad():
        teacher_m.lm_head.weight.mul_(4.0)
    tok = _PieceTokenizer([chr(ord("a") + i) for i in range(63)])
    teacher = opd.LocalHFTeacherScorer(
        "tiny_t", device="cpu", dtype=torch.float32, chunk_size=4, model=teacher_m, tokenizer=tok,
    )
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
    traj = train_opd.PackedOPDTrajectory(
        prompt_ids=[1, 2, 3, 4],
        comp_ids=[5, 6, 7, 8, 9, 10],
        adv=torch.zeros(6),
        mask=torch.ones(6),
    )
    _, _, kl0 = train_opd.run_full_vocab_opd_update(
        student, opt, teacher, [traj],
        opd_weight=1.0, rlvr_weight=0.0, temperature=1.0,
        loss_type="cispo", epsilon_low=0.2, epsilon_high=0.28, cispo_eps_high=5.0,
        chunk_size=4, pad_id=0, device="cpu",
    )
    kl_last = kl0
    for _ in range(10):
        _, _, kl_last = train_opd.run_full_vocab_opd_update(
            student, opt, teacher, [traj],
            opd_weight=1.0, rlvr_weight=0.0, temperature=1.0,
            loss_type="cispo", epsilon_low=0.2, epsilon_high=0.28, cispo_eps_high=5.0,
            chunk_size=4, pad_id=0, device="cpu",
        )
    assert kl_last < kl0 * 0.5, f"Expected KL to drop strongly: {kl0:.4f} -> {kl_last:.4f}"


# ---------------------------------------------------------------------------
# 7. Real model_v3 <-> MiniCPM5-2B tokenizer alignment (runs when cached)
# ---------------------------------------------------------------------------

def test_resolve_teacher_model_path_and_missing_weight_check(tmp_path: Path):
    from scripts.download_opd_teacher import resolve_target_dir

    t_root = tmp_path / "teachers"
    model_dir = t_root / "openbmb" / "MiniCPM5-2B"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "model-00000-of-00001.safetensors"}}),
        encoding="utf-8",
    )

    resolved, local_dir = opd.resolve_teacher_model_path("openbmb/MiniCPM5-2B", teachers_dir=t_root)
    assert local_dir == model_dir.resolve()
    assert resolved == str(model_dir.resolve())
    assert opd._missing_weight_shards(model_dir) == ["model-00000-of-00001.safetensors"]

    with pytest.raises(FileNotFoundError, match="model-00000-of-00001.safetensors"):
        opd._load_hf_with_endpoint_fallback(
            lambda *a, **k: None,
            "openbmb/MiniCPM5-2B",
            teachers_dir=t_root,
            require_weights=True,
            local_files_only=True,
        )

    # Once shard exists, missing list becomes empty and loader resolves cleanly.
    (model_dir / "model-00000-of-00001.safetensors").write_bytes(b"ok")
    assert opd._missing_weight_shards(model_dir) == []
    assert resolve_target_dir("openbmb/MiniCPM5-2B", models_root=tmp_path) == model_dir
    assert resolve_target_dir("org/rm-1b", category="reward", models_root=tmp_path) == tmp_path / "reward" / "org" / "rm-1b"

    # Unregistered repo falls back to raw ID.
    raw_id, missing_dir = opd.resolve_teacher_model_path("unknown/model", teachers_dir=t_root)
    assert raw_id == "unknown/model" and missing_dir is None


def test_real_v3_and_minicpm5_2b_tokenizer_alignment():
    from transformers import AutoTokenizer

    v3_dir = ROOT / "model_v3"
    if not v3_dir.is_dir():
        pytest.skip("model_v3 tokenizer missing")
    _, local_dir = opd.resolve_teacher_model_path("openbmb/MiniCPM5-2B")
    if local_dir is None or not (local_dir / "tokenizer.json").is_file():
        pytest.skip("models/teachers/openbmb/MiniCPM5-2B tokenizer not present")
    t_tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True, trust_remote_code=True)

    s_tok = AutoTokenizer.from_pretrained(str(v3_dir), local_files_only=True)
    assert not opd.tokenizers_identical(s_tok, t_tok)

    comp_text = (
        "Let's analyze the time complexity: we can sort by end time and use a Fenwick tree.\n"
        "注意边界条件 n = 1 且所有元素相等的情况。\n"
        "</think>\n\n"
        "```python\nimport sys\n\ndef solve():\n    data = list(map(int, sys.stdin.read().split()))\n"
        "    print(sum(enumerate_val for enumerate_val in data))\n```\n"
    )
    comp_ids = s_tok.encode(comp_text, add_special_tokens=False) + [s_tok.eos_token_id]
    segs = opd.split_completion_segments(comp_ids, s_tok, thinking_prompt_opened=True)
    assert segs.is_exact and segs.has_closed_think
    msgs = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Given n integers, print their sum."},
    ]
    t_plan = opd.build_teacher_sequence_plan(t_tok, msgs, segs, thinking=True, align_eos=True)
    assert t_plan.thought_exact and t_plan.answer_exact
    assert t_plan.eos_t_index is not None
    assert t_plan.input_ids[t_plan.eos_t_index] == t_tok.convert_tokens_to_ids("<|im_end|>")

    s_lp = torch.zeros(len(comp_ids))
    t_lp = torch.zeros(len(t_plan.input_ids))
    res = opd.compute_cross_tokenizer_span_advantages(
        s_lp, t_lp, segs, t_plan, max_span_tokens=16, align_eos=True,
    )
    assert not res.utf8_mismatch
    cov = res.aligned_tokens / max(res.total_tokens, 1)
    assert cov > 0.85, f"Unexpectedly low V3<->MiniCPM5 alignment coverage: {cov:.3f}"


# ---------------------------------------------------------------------------
# 8. Regression tests for V3 config parity, lossless resume, OOM & downloader
# ---------------------------------------------------------------------------

def test_save_opd_checkpoint_preserves_fp32_and_v3_export_contract(tmp_path: Path):
    torch.manual_seed(123)
    # Mirror Instinct V3 topology (tied embeddings, head_dim=96, GQA, QK-norm, expanded max_pos).
    cfg = InstinctConfig(
        hidden_size=192,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=96,
        vocab_size=256,
        max_position_embeddings=5120,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        flash_attn=False,
        dropout=0.0,
    )
    model = InstinctForCausalLM(cfg)
    assert model.lm_head.weight is model.model.embed_tokens.weight

    # Apply sub-BF16-ULP FP32 delta (1e-5 on a magnitude ~1.0 weight would be erased by BF16!).
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight.fill_(1.0)
        model.model.layers[0].self_attn.q_proj.weight[0, 0] = 1.0 + 1e-5
        model.model.embed_tokens.weight.fill_(1.0)
        model.model.embed_tokens.weight[0, 0] = 1.0 + 1e-5
        model.model.norm.weight.fill_(1.0 + 1e-5)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-6)
    save_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"
    train_opd.save_opd_checkpoint(
        model, opt, 3, save_dir, ckpt_dir, "v3_test", cfg, tmp_path / "cfg.json",
        {"loss": 0.1}, rng_state=None, total_verified_saved=2, last_nonzero_ent=0.42,
        param_dtype="fp32", optimizer_name="adamw",
    )

    # 1. Resume checkpoint preserves bit-exact FP32 master weights + metadata + RNG states.
    ck = torch.load(ckpt_dir / "v3_test_resume.pth", map_location="cpu", weights_only=False)
    assert ck["last_nonzero_ent"] == pytest.approx(0.42)
    assert ck["param_dtype"] == "fp32"
    assert ck["optimizer_name"] == "adamw"
    assert ck["torch_rng_state"] is not None
    assert ck["model"]["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    assert ck["model"]["model.layers.0.self_attn.q_proj.weight"][0, 0].item() == pytest.approx(1.0 + 1e-5, rel=0.0, abs=1e-7)
    assert ck["model"]["model.embed_tokens.weight"][0, 0].item() == pytest.approx(1.0 + 1e-5, rel=0.0, abs=1e-7)
    assert ck["model"]["model.norm.weight"][0].item() == pytest.approx(1.0 + 1e-5, rel=0.0, abs=1e-7)

    # 2. Exported inference weights follow V3 native contract: 2D hidden linears BF16, embeds + norms FP32.
    exp = torch.load(save_dir / "v3_test_step00003.pth", map_location="cpu", weights_only=True)
    assert exp["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
    assert exp["model.layers.0.mlp.gate_proj.weight"].dtype == torch.bfloat16
    assert exp["model.embed_tokens.weight"].dtype == torch.float32
    assert exp["lm_head.weight"].dtype == torch.float32
    assert exp["model.norm.weight"].dtype == torch.float32
    if "model.layers.0.self_attn.q_norm.weight" in exp:
        assert exp["model.layers.0.self_attn.q_norm.weight"].dtype == torch.float32

    # 3. Matching JSON config sidecar persists expanded max_position_embeddings.
    sidecar = json.loads((save_dir / "v3_test_latest.json").read_text(encoding="utf-8"))
    assert sidecar["max_position_embeddings"] == 5120
    assert sidecar["head_dim"] == 96

    # 4. Checked state loader accepts omitted tied lm_head.weight, rejects truly missing parameter.
    fresh = InstinctForCausalLM(cfg)
    tied_sd = {k: v for k, v in ck["model"].items() if k != "lm_head.weight"}
    train_opd._load_state_dict_checked(fresh, tied_sd, label="test")
    assert fresh.lm_head.weight is fresh.model.embed_tokens.weight
    assert fresh.model.layers[0].self_attn.q_proj.weight[0, 0].item() == pytest.approx(1.0 + 1e-5, rel=0.0, abs=1e-7)

    broken_sd = {k: v for k, v in ck["model"].items() if k != "model.norm.weight"}
    with pytest.raises(RuntimeError, match="model.norm.weight"):
        train_opd._load_state_dict_checked(fresh, broken_sd, label="test_bad")

    # 5. Dropping and restoring plain-attribute fused decode buffers frees them and rebuilds exact values.
    attn = fresh.model.layers[0].self_attn
    mlp = fresh.model.layers[0].mlp
    attn._fused_qkv_w = torch.cat((attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data), dim=0).contiguous()
    mlp._fused_gate_up_w = torch.cat((mlp.gate_proj.weight.data, mlp.up_proj.weight.data), dim=0).contiguous()
    orig_qkv = attn._fused_qkv_w.clone()
    orig_gu = mlp._fused_gate_up_w.clone()
    dropped = train_opd._drop_student_fused_projections(fresh)
    assert len(dropped) == 2
    assert not hasattr(attn, "_fused_qkv_w") and not hasattr(mlp, "_fused_gate_up_w")
    train_opd._restore_student_fused_projections(dropped)
    assert torch.equal(attn._fused_qkv_w, orig_qkv)
    assert torch.equal(mlp._fused_gate_up_w, orig_gu)


def test_closed_think_mid_utf8_spontaneous_think_and_truncation_diag():
    v3_dir = ROOT / "model_v3"
    if not v3_dir.is_dir():
        pytest.skip("model_v3 tokenizer missing")
    from transformers import AutoTokenizer

    st = AutoTokenizer.from_pretrained(str(v3_dir), local_files_only=True)
    # 1. Closed `</think>` followed by mid-UTF-8 4-byte emoji cutoff keeps thought & valid answer prefix.
    full_ids = st.encode("step 1\n</think>\n\nanswer ok 🚀", add_special_tokens=False)
    emoji_ids = st.encode("🚀", add_special_tokens=False)
    if len(emoji_ids) >= 2:
        cut_ids = full_ids[:-1]
        seg = opd.split_completion_segments(cut_ids, st, thinking_prompt_opened=True)
        assert seg.is_exact and seg.has_closed_think
        assert "step 1" in seg.thought_text
        assert "answer ok" in seg.answer_text
        seg.answer_text.encode("utf-8")

    # 2. `thinking=False` with spontaneous `<think>...</think>` never produces unbalanced double `</think>`.
    spont_ids = st.encode("<think>\nsecret\n</think>\n\n42", add_special_tokens=False) + [st.eos_token_id]
    msgs = [{"role": "user", "content": "What is 6*7?"}]
    seg_no = opd.split_completion_segments(spont_ids, st, thinking_prompt_opened=False, allow_inline_think=False)
    assert seg_no.is_exact and not seg_no.has_closed_think and seg_no.thought_slice is None
    assert seg_no.answer_text == "<think>\nsecret\n</think>\n\n42"

    # Even if a direct caller supplies a parsed thought segment with thinking=False, prompt opens `<think>`.
    seg_yes = opd.split_completion_segments(spont_ids, st, thinking_prompt_opened=False, allow_inline_think=True)
    assert seg_yes.has_closed_think
    plan = opd.build_teacher_sequence_plan(st, msgs, seg_yes, thinking=False)
    decoded_plan = st.decode(plan.input_ids, skip_special_tokens=False)
    asst_part = decoded_plan.split("<|im_start|>assistant")[-1]
    assert asst_part.count("<think>") == asst_part.count("</think>") == 1

    # 3. Non-ChatML template (e.g. Gemma `model` header) still appends `<think>\n` when user quotes `</think>`.
    class _GemmaLikeTok(_PieceTokenizer):
        def __init__(self):
            chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n<>/:()_=-+.*#`|?")
            super().__init__(["<start_of_turn>", "<end_of_turn>", "<think>", "</think>"] + chars)
            self.chat_template = "custom"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            return f"<start_of_turn>user\n{messages[0]['content']}<end_of_turn>\n<start_of_turn>model\n"

    gtok = _GemmaLikeTok()
    g_segs = opd.split_completion_segments(gtok.encode("ok\n</think>\n\nyes"), gtok, thinking_prompt_opened=True)
    g_plan = opd.build_teacher_sequence_plan(
        gtok, [{"role": "user", "content": "explain </think> tag"}], g_segs, thinking=True,
    )
    assert gtok.decode(g_plan.input_ids).count("<think>") == 1

    # 4. Teacher-context tail truncation surfaces `utf8_mismatch=True` instead of being swallowed.
    trunc_plan = opd.build_teacher_sequence_plan(
        gtok, [{"role": "user", "content": "hi"}], g_segs, thinking=True, max_teacher_len=6,
    )
    assert not trunc_plan.answer_exact
    res = opd.compute_cross_tokenizer_span_advantages(
        torch.zeros(len(gtok.encode("ok\n</think>\n\nyes"))),
        torch.zeros(len(trunc_plan.input_ids)),
        g_segs,
        trunc_plan,
    )
    assert res.utf8_mismatch


def test_http_teacher_temperature_guard_and_tokenizer_only_download(tmp_path: Path, monkeypatch):
    tok = _PieceTokenizer(["a", "b"])
    scorer = opd.HttpVllmTeacherScorer("http://127.0.0.1:9", "m", "m", tokenizer=tok)
    with pytest.raises(ValueError, match="temperature"):
        scorer.score_sequence_logps([1, 2], temperature=1.5)

    captured: list[dict] = []

    def _fake_snapshot(**kwargs):
        captured.append(kwargs)
        Path(kwargs["local_dir"]).mkdir(parents=True, exist_ok=True)
        return kwargs["local_dir"]

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)
    opd._load_hf_with_endpoint_fallback(
        lambda d, **kw: d,
        "org/huge-teacher-32b",
        teachers_dir=tmp_path / "teachers",
        require_weights=False,
        allow_hf_fallback=False,
    )
    assert len(captured) == 1
    assert "allow_patterns" in captured[0]
    assert "*tokenizer*" in captured[0]["allow_patterns"]


def test_rlvr_full_group_normalization_and_single_survivor_guard():
    # Single surviving rollout in G=4 group uses full-group rewards when provided.
    advs, masks, _ = opd.combine_and_normalize_advantages(
        [torch.zeros(3)],
        [torch.zeros(3)],
        [0],
        opd_weight=0.0,
        rlvr_rewards=[1.0],
        rlvr_group_rewards={0: [1.0, 0.0, 0.0, 0.0]},
        rlvr_weight=1.0,
        adv_norm="none",
        num_generations=4,
    )
    expected = (1.0 - 0.25) / (((0.75**2 + 3 * 0.25**2) / 4.0) ** 0.5 + 1e-4)
    assert torch.allclose(advs[0], torch.full((3,), expected), atol=1e-4)
    assert torch.all(masks[0] == 1.0)

    # Without full-group rewards, G=4 single survivor does NOT inject raw uncentered reward.
    advs_no_grp, masks_no_grp, _ = opd.combine_and_normalize_advantages(
        [torch.zeros(3)],
        [torch.zeros(3)],
        [0],
        opd_weight=0.0,
        rlvr_rewards=[1.0],
        rlvr_weight=1.0,
        adv_norm="none",
        num_generations=4,
    )
    assert torch.all(advs_no_grp[0] == 0.0)
    assert torch.all(masks_no_grp[0] == 0.0)

    # G=1 keeps raw reward as single-sample REINFORCE.
    advs_g1, _, _ = opd.combine_and_normalize_advantages(
        [torch.zeros(3)],
        [torch.zeros(3)],
        [0],
        opd_weight=0.0,
        rlvr_rewards=[1.0],
        rlvr_weight=1.0,
        adv_norm="none",
        num_generations=1,
    )
    assert torch.allclose(advs_g1[0], torch.ones(3))


def test_sampled_temperature_full_vocab_ref_kl_and_resume_epoch():
    torch.manual_seed(55)
    # Non-multiple-of-256 max_position_embeddings verifies single-doc padding cap avoids RoPE OOB.
    cfg = InstinctConfig(
        hidden_size=48, intermediate_size=96, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=20, flash_attn=False, dropout=0.0,
    )
    student = InstinctForCausalLM(cfg)
    ref_m = InstinctForCausalLM(cfg)
    ref_m.load_state_dict(student.state_dict())
    with torch.no_grad():
        ref_m.lm_head.weight.add_(0.25)

    p_ids = [1, 2, 3, 4]
    c_ids = [5, 6, 7, 8, 9, 10]
    lp_t, lp_1 = train_opd.compute_packed_student_logps(
        student, [(p_ids, c_ids)], max_pack_tokens=64, pad_multiple=256,
        temperature=1.5, return_unscaled=True, device="cpu",
    )
    with torch.no_grad():
        ids = torch.tensor([p_ids + c_ids])
        logits = student(input_ids=ids).logits[:, len(p_ids) - 1 : -1, :].float()
        tgt = torch.tensor([c_ids]).unsqueeze(-1)
        ref_t = F.log_softmax(logits / 1.5, dim=-1).gather(-1, tgt).squeeze(-1).squeeze(0)
        ref_1 = F.log_softmax(logits, dim=-1).gather(-1, tgt).squeeze(-1).squeeze(0)
    assert torch.allclose(lp_t[0], ref_t, atol=1e-5)
    assert torch.allclose(lp_1[0], ref_1, atol=1e-5)

    # Full-vocab update honors `ref_kl_beta` and `ppo_epochs > 1`.
    ref_lp = train_opd.compute_packed_student_logps(
        ref_m, [(p_ids, c_ids)], max_pack_tokens=0, pad_multiple=1, device="cpu",
    )[0]
    tok = _PieceTokenizer([chr(ord("a") + i) for i in range(63)])
    teacher_m = InstinctForCausalLM(cfg)
    teacher_m.load_state_dict(student.state_dict())
    teacher = opd.LocalHFTeacherScorer(
        "self_t", device="cpu", dtype=torch.float32, chunk_size=4, model=teacher_m, tokenizer=tok,
    )
    traj = train_opd.PackedOPDTrajectory(
        prompt_ids=p_ids, comp_ids=c_ids, adv=torch.zeros(len(c_ids)),
        mask=torch.ones(len(c_ids)), old_logps=lp_1[0], ref_logps=ref_lp,
    )
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    step_count = [0]
    orig_step = opt.step

    def _counting_step(*a, **kw):
        step_count[0] += 1
        return orig_step(*a, **kw)

    opt.step = _counting_step  # type: ignore[assignment]
    loss_ref, _, _ = train_opd.run_full_vocab_opd_update(
        student, opt, teacher, [traj],
        opd_weight=0.0, rlvr_weight=0.0, temperature=1.0,
        loss_type="cispo", epsilon_low=0.2, epsilon_high=0.28, cispo_eps_high=5.0,
        chunk_size=4, pad_id=0, ppo_epochs=2, ref_kl_beta=0.5, device="cpu",
    )
    assert step_count[0] == 2
    assert loss_ref > 0.0

    # Sampled update resumes from `start_epoch` without re-running completed epochs.
    step_count[0] = 0
    done = [1]
    traj.adv = torch.ones(len(c_ids)) * 0.5
    train_opd.run_sampled_opd_update(
        student, opt, [traj], ppo_epochs=3, loss_type="cispo",
        epsilon_low=0.2, epsilon_high=0.28, cispo_eps_high=5.0, ref_kl_beta=0.0,
        pack_update_tokens=0, chunk_size=4, pad_id=0,
        start_epoch=1, completed_epochs_out=done, device="cpu",
    )
    assert step_count[0] == 2
    assert done[0] == 3


def test_download_opd_teacher_security_range_and_metadata(tmp_path: Path, monkeypatch):
    from scripts import download_opd_teacher as dl
    monkeypatch.setattr(dl.time, "sleep", lambda *_: None)

    # 1. Path traversal blocked.
    root = tmp_path / "model"
    root.mkdir()
    assert dl._safe_dest_path(root, "config.json") == root / "config.json"
    assert dl._safe_dest_path(root, "sub/tok.json") == root / "sub/tok.json"
    for bad in ("../escape.txt", "sub/../../escape.txt", "/etc/passwd", "a\\b.bin", "bad\x00name"):
        with pytest.raises(ValueError):
            dl._safe_dest_path(root, bad)

    # 2. Cross-host Authorization stripping.
    auth_hosts = {"hf-mirror.com"}
    h_same = dl._headers_for_url("https://hf-mirror.com/org/m/resolve/main/f", auth_hosts=auth_hosts, token="tok123")
    h_cdn = dl._headers_for_url("https://us.aws.cdn.hf.co/obj?X-Amz-Signature=abc", auth_hosts=auth_hosts, token="tok123")
    assert h_same.get("Authorization") == "Bearer tok123"
    assert "Authorization" not in h_cdn

    # 3. Missing size metadata != 0-byte file.
    empty_f = root / "empty.txt"
    empty_f.write_bytes(b"")
    nonempty_f = root / "data.txt"
    nonempty_f.write_bytes(b"abc")
    assert dl._extract_file_size({"path": "x"}) is None
    assert dl._extract_file_size({"path": "x", "size": 0}) == 0
    assert dl._is_file_present(empty_f, None) is False
    assert dl._is_file_present(empty_f, 0) is True
    assert dl._is_file_present(nonempty_f, 0) is False
    assert dl._is_file_present(nonempty_f, 3) is True

    # 4. Non-206 HTTP 200 response rejected without unbounded read.
    read_sizes: list[int] = []

    class _Fake200Resp:
        headers: dict[str, str] = {}

        def getcode(self):
            return 200

        def geturl(self):
            return "http://127.0.0.1/file"

        def read(self, n=-1):
            read_sizes.append(n)
            return b"X" * 16

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeOpener:
        def open(self, req, timeout=10):
            return _Fake200Resp()

    with pytest.raises(RuntimeError, match="expected HTTP 206"):
        dl._download_large_resumable(
            _FakeOpener(),
            ["http://127.0.0.1/file"],
            root / "big.bin",
            root / "_tmp",
            total_size=1024,
            expected_sha256="",
            label="big.bin",
            workers=1,
            piece_mb=1,
            timeout=1,
            token=None,
        )
    assert read_sizes == []  # Status check rejected HTTP 200 before calling read()!


def test_opd_strict_pass_gate_blocks_positive_rlvr_for_wrong_code():
    """When strict_pass_gate=True, a failed rollout with reward > group_mean (due to
    unclosed sibling rollouts) must NEVER receive positive RLVR advantage."""
    zeros = [torch.zeros(4) for _ in range(4)]
    masks = [torch.zeros(4) for _ in range(4)]
    gids = [0, 0, 0, 0]
    rewards = [1.0, 0.0, -0.5, -0.5]  # mean = 0.0; make mean negative with 3 unclosed
    zeros5 = [torch.zeros(4) for _ in range(5)]
    masks5 = [torch.zeros(4) for _ in range(5)]
    gids5 = [0] * 5
    rewards5 = [1.0, 0.0, -0.5, -0.5, -0.5]  # mean = -0.10 => wrong(0.0) has +z > 0 without gate!
    passed5 = [True, False, False, False, False]

    adv_ungated, _, _ = opd.combine_and_normalize_advantages(
        zeros5, masks5, gids5,
        opd_weight=0.0, rlvr_rewards=rewards5, rlvr_passed=passed5,
        strict_pass_gate=False, rlvr_weight=1.0, adv_norm="none", num_generations=5,
    )
    assert float(adv_ungated[1][0].item()) > 0.0

    adv_gated, _, _ = opd.combine_and_normalize_advantages(
        zeros5, masks5, gids5,
        opd_weight=0.0, rlvr_rewards=rewards5, rlvr_passed=passed5,
        strict_pass_gate=True, rlvr_weight=1.0, adv_norm="none", num_generations=5,
    )
    assert float(adv_gated[0][0].item()) > 0.0
    assert float(adv_gated[1][0].item()) == 0.0
    assert all(float(adv_gated[i][0].item()) < 0.0 for i in (2, 3, 4))


def test_opd_length_norm_neg_prevents_long_unclosed_from_swamping_neg_ratio():
    """With length_norm_neg=True, a 10x longer unclosed negative trajectory is scaled by
    avg_pos_len/L so its total negative token mass equals a short trajectory's mass."""
    short_pos = torch.zeros(10)
    long_neg = torch.zeros(100)
    masks = [torch.zeros(10), torch.zeros(100)]
    gids = [0, 0]
    rewards = [1.0, -0.5]
    passed = [True, False]

    adv_raw, _, _ = opd.combine_and_normalize_advantages(
        [short_pos, long_neg], masks, gids,
        opd_weight=0.0, rlvr_rewards=rewards, rlvr_passed=passed,
        strict_pass_gate=True, rlvr_weight=1.0, adv_norm="none", num_generations=2,
        length_norm_neg=False,
    )
    adv_norm, _, _ = opd.combine_and_normalize_advantages(
        [short_pos, long_neg], masks, gids,
        opd_weight=0.0, rlvr_rewards=rewards, rlvr_passed=passed,
        strict_pass_gate=True, rlvr_weight=1.0, adv_norm="none", num_generations=2,
        length_norm_neg=True,
    )
    # Without length_norm_neg, negative token mass is 10x positive token mass; with it, 1x.
    assert float((-adv_raw[1]).sum().item()) == pytest.approx(10.0 * float(adv_raw[0].sum().item()), rel=1e-3)
    assert float((-adv_norm[1]).sum().item()) == pytest.approx(float(adv_norm[0].sum().item()), rel=1e-3)


def test_opd_loop_tail_penalty_breaks_zero_variance_hard_loop_groups():
    """On an all-looping Hard group (std_r == 0), loop_tail_penalties must penalize ONLY the
    trailing loop_tail_frac of tokens while leaving the early reasoning prefix at 0.0."""
    # Group 0: 2 closed OPD rollouts (gives positive OPD mass so neg_ratio keeps tail penalties alive)
    # Group 1: 2 all-looping unclosed rollouts (identical reward -0.5 -> std_r == 0, OPD skipped!)
    advs = [torch.tensor([1.0, -0.2, 0.8, 0.4]), torch.tensor([0.5, 0.5, -0.5, 0.5]), torch.zeros(20), torch.zeros(20)]
    masks = [torch.ones(4), torch.ones(4), torch.zeros(20), torch.zeros(20)]
    gids = [0, 0, 1, 1]
    rewards = [1.0, 1.0, -0.5, -0.5]
    passed = [True, True, False, False]
    ltp = [0.0, 0.0, 0.25, 0.25]

    out_a, out_m, _ = opd.combine_and_normalize_advantages(
        advs, masks, gids,
        opd_weight=0.7, rlvr_rewards=rewards, rlvr_passed=passed,
        strict_pass_gate=True, rlvr_weight=0.8, adv_norm="whiten", num_generations=2,
        neg_ratio=0.5, length_norm_neg=True, loop_tail_penalties=ltp, loop_tail_frac=0.35,
    )
    # Group 1 prefix (first 13 tokens of 20) stays completely masked & zeroed; last 7 tokens negative!
    for idx in (2, 3):
        assert torch.all(out_m[idx][:13] == 0.0)
        assert torch.all(out_a[idx][:13] == 0.0)
        assert torch.all(out_m[idx][13:] == 1.0)
        assert torch.all(out_a[idx][13:] < 0.0)


def test_opd_never_rewards_short_wrong_over_long_correct_reasoning():
    """Verify all correctness-first invariants across mixed, 0-pass, and all-pass groups:
    1. Long correct passing reasoning ALWAYS gets >= 0 RLVR (never negative even vs shorter passes).
    2. Short wrong closed code gets strictly negative RLVR in mixed groups AND zero positive OPD
       tokens under opd_clamp_failed_pos=True (even when low-KL shallow text would whiten > 0).
    3. 0-pass groups skip relative RLVR contrast so short wrong never beats unclosed attempts,
       while loop_tail_penalties still trim degenerate looping tails.
    4. All-pass groups skip relative RLVR contrast so long passes are never punished vs short passes.
    """
    # Group 0 (mixed): [long_pass, short_wrong (high raw OPD = low KL!), loop_unclosed, loop_unclosed]
    # Group 1 (0/4 zero-pass): [short_wrong (low KL!), loop_unclosed, loop_unclosed]
    # Group 2 (all-pass): [short_pass, short_pass, long_pass (slightly lower r)]
    opd_advs = [
        torch.tensor([-0.30] * 12),          # G0[0]: long_pass (higher KL than batch mean -> negative if whitened alone)
        torch.tensor([-0.02] * 4),           # G0[1]: short_wrong (very low KL -> would whiten STRONGLY POSITIVE!)
        torch.zeros(20),                     # G0[2]: loop_unclosed (OPD skipped)
        torch.zeros(20),                     # G0[3]: loop_unclosed (OPD skipped)
        torch.tensor([-0.01] * 4),           # G1[0]: short_wrong in 0-pass group (very low KL!)
        torch.zeros(20),                     # G1[1]: loop_unclosed
        torch.zeros(20),                     # G1[2]: loop_unclosed
        torch.tensor([-0.15] * 4),           # G2[0]: short_pass
        torch.tensor([-0.15] * 4),           # G2[1]: short_pass
        torch.tensor([-0.25] * 10),          # G2[2]: long_pass
    ]
    opd_masks = [
        torch.ones(12), torch.ones(4), torch.zeros(20), torch.zeros(20),
        torch.ones(4), torch.zeros(20), torch.zeros(20),
        torch.ones(4), torch.ones(4), torch.ones(10),
    ]
    gids = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    # Realistic shaped rewards: pass=+1.0, wrong=-0.25, unclosed=-0.60; G2 has slight pass spread
    rewards = [1.0, -0.25, -0.60, -0.60, -0.25, -0.60, -0.60, 1.0, 1.0, 0.85]
    passed = [True, False, False, False, False, False, False, True, True, True]
    pass_counts = {0: (1, 4), 1: (0, 3), 2: (3, 3)}
    ltp = [0.0, 0.0, 0.25, 0.25, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0]

    out_a, out_m, _ = opd.combine_and_normalize_advantages(
        opd_advs, opd_masks, gids,
        opd_weight=0.70,
        rlvr_rewards=rewards,
        rlvr_group_pass_counts=pass_counts,
        rlvr_passed=passed,
        strict_pass_gate=True,
        rlvr_skip_zero_pass=True,
        rlvr_skip_all_pass=True,
        opd_clamp_failed_pos=True,
        rlvr_weight=0.80,
        adv_norm="whiten",
        num_generations=4,
        neg_ratio=0.50,
        length_norm_neg=True,
        loop_tail_penalties=ltp,
        loop_tail_frac=0.35,
    )

    # 1. Mixed group G0: long_pass must be strictly POSITIVE overall, short_wrong strictly NEGATIVE on every token!
    assert float(out_a[0].mean().item()) > 0.5
    assert torch.all(out_a[1] < 0.0), f"short_wrong in mixed group must be strictly negative, got {out_a[1]}"
    assert float(out_a[0].mean().item()) > float(out_a[1].mean().item())

    # 2. Zero-pass group G1: short_wrong must have ZERO positive tokens (opd_clamp_failed_pos + skip_zero_pass),
    #    and unclosed prefix stays 0.0 while only its looping tail gets penalized.
    assert torch.all(out_a[4] <= 0.0), f"short_wrong in 0-pass group got positive token adv: {out_a[4]}"
    assert torch.all(out_a[5][:13] == 0.0) and torch.all(out_a[5][13:] < 0.0)

    # 3. All-pass group G2: even without rlvr_skip_all_pass, strict_pass_gate floor prevents negative RLVR on long_pass.
    out_floor, _, _ = opd.combine_and_normalize_advantages(
        [torch.zeros(4), torch.zeros(4), torch.zeros(10)],
        [torch.zeros(4), torch.zeros(4), torch.zeros(10)],
        [0, 0, 0],
        opd_weight=0.0,
        rlvr_rewards=[1.0, 1.0, 0.55],
        rlvr_passed=[True, True, True],
        strict_pass_gate=True,
        rlvr_skip_all_pass=False,
        rlvr_weight=1.0,
        adv_norm="none",
        num_generations=3,
    )
    assert torch.all(out_floor[2] >= 0.0), f"passing trace got negative RLVR advantage: {out_floor[2]}"

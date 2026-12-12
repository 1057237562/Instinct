"""Tests for Instinct V3 24K tokenizer builder, V3 native recipe, and linear_ce fixes."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import datasets  # noqa: F401 - Windows DLL order before torch
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_v3_tokenizer_builder_train_corpus_uses_regex_split(tmp_path):
    from scripts.build_instinct_tokenizer_24k import build_from_corpus, PRE_TOKENIZER
    from tokenizers import Tokenizer

    pieces = [p[0] for p in PRE_TOKENIZER.pre_tokenize_str("map(int, 1000000007)")]
    assert pieces == ["map", "(", "int", ",", "Ġ", "1", "0", "0", "0", "0", "0", "0", "0", "0", "7", ")"]

    corpus = tmp_path / "mini.jsonl"
    rows = [
        {"text": "map(int, line) map(str, line) vector<int> vector<ll> 1000000007 998244353"},
        {"text": r"Given $n \le 2 \cdot 10^5$, compute \frac{a}{b} + \sqrt{c}."},
        {"text": "给你一个包含 200000 个节点的无向图，求最短路。\n    return ans\n"},
    ] * 20
    corpus.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    out_dir = tmp_path / "tok"
    tok_path, cfg_path = build_from_corpus(
        corpus_paths=[str(corpus)],
        instinct_tokenizer_path=ROOT / "model/tokenizer.json",
        instinct_config_path=ROOT / "model/tokenizer_config.json",
        output_dir=out_dir,
        vocab_size=512,
    )
    assert tok_path.is_file() and cfg_path.is_file()
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.token_to_id("<|endoftext|>") == 0
    assert tok.token_to_id("<think>") == 25
    assert tok.token_to_id("</think>") == 26
    assert len(tok.encode("1000000007", add_special_tokens=False).ids) == 10
    assert len(tok.encode("998244353", add_special_tokens=False).ids) == 9
    saved = json.loads(tok_path.read_text(encoding="utf-8"))
    assert "Regex" in saved["pre_tokenizer"]["pretokenizers"][0]["pattern"]


def test_model_v3_artifacts_and_native_tokenizer_load():
    from model.dense_cublas.data import Tokenizer as NativeTokenizer
    from scripts.build_instinct_tokenizer_24k import verify_tokenizer

    tok_dir = ROOT / "model_v3"
    tok_path = tok_dir / "tokenizer.json"
    if not tok_path.is_file():
        pytest.skip("model_v3/tokenizer.json not built")
    verify_tokenizer(tok_path, strict_qwen_checks=True)
    nt = NativeTokenizer(str(tok_dir))
    assert nt.raw.get_vocab_size() == 24576
    assert (nt.pad, nt.bos, nt.eos) == (0, 1, 2)
    prompt = nt.chat([{"role": "user", "content": "hi"}], generation=True, thinking=True)
    assert "<|im_start|>assistant\n<think>\n" in prompt


def test_v3_native_recipe_and_training_profile_validation():
    from model.dense_cublas import training_profile as profile
    from trainer.train_cublas import parser, read_config

    v3_recipe = json.loads((ROOT / "trainer/recipes/instinct_v3_native.json").read_text(encoding="utf-8"))
    v3_cfg = json.loads((ROOT / "trainer/config_instinct_v3.json").read_text(encoding="utf-8"))
    assert v3_cfg["vocab_size"] == 24576
    assert v3_recipe["loss_chunk_size"] == 1024
    assert v3_recipe["tokenizer_path"] == "./model_v3"

    cli = []
    for k, v in v3_recipe.items():
        if isinstance(v, bool):
            if v:
                cli.append("--" + k)
        else:
            cli.extend(["--" + k, str(ROOT / v) if k == "config_path" else str(v)])
    args = parser().parse_args(cli)
    checked = read_config(args)
    assert checked["vocab_size"] == 24576
    policy = profile.validate(args.compute_profile, args, checked)
    assert policy["compact_long_multiple"] == 512

    # Unvalidated chunk sizes must still be rejected for v2_mxfp8
    bad_args = SimpleNamespace(**vars(args))
    bad_args.loss_chunk_size = 64
    with pytest.raises(ValueError, match="loss_chunk_size"):
        profile.validate("v2_mxfp8", bad_args, checked)

    # V2 recipe (loss_chunk_size=0) must remain valid and untouched
    v2_cfg = json.loads((ROOT / "trainer/config_instinct_v2.json").read_text(encoding="utf-8"))
    assert v2_cfg["vocab_size"] == 6400


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="CPU interpreter")
def test_linear_ce_respects_auto_fp8_filter_and_tiled_ce_matches_torch():
    from model.dense_cublas.autograd import Engine
    from model.dense_triton import elementwise as ew
    from model.dense_cublas import tensor_kernels as tk
    from tests.test_cublas_training import HostBackend

    # 1) Verify linear_ce respects fp8_filter='auto' (lm_head stays non-FP8)
    backend = HostBackend()
    e = Engine(backend, fp8=True, fp8_filter="auto")
    fp8_calls = []
    orig_linear = e.ops.linear

    def spy_linear(x, w):
        fp8_calls.append(e.ops.fp8)
        return orig_linear(x, w)

    e.ops.linear = spy_linear
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=(2, 5, 16)).astype(np.float32)
    w_np = rng.normal(size=(32, 16)).astype(np.float32)
    labels_np = np.array([[1, -100, 7, 15, 31], [0, 3, -100, 12, 2]])
    x = e.array(x_np, requires_grad=True)
    w = e.array(w_np, requires_grad=True, name="lm_head.weight")
    loss = e.linear_ce(x, w, e.array(labels_np), chunk_size=3)
    grads = e.vjp(loss)
    assert fp8_calls and all(flag is False for flag in fp8_calls), f"lm_head used fp8: {fp8_calls}"
    assert e.ops.fp8 is True  # Restored after linear_ce

    tx = torch.tensor(x_np, requires_grad=True)
    tw = torch.tensor(w_np, requires_grad=True)
    ref = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(tx, tw).reshape(-1, 32),
        torch.tensor(labels_np).reshape(-1),
    )
    ref.backward()
    np.testing.assert_allclose(e.item(loss), ref.item(), atol=2e-5)
    np.testing.assert_allclose(e.numpy(grads[x]), tx.grad.numpy(), atol=2e-5, rtol=1e-4)
    np.testing.assert_allclose(e.numpy(grads[w]), tw.grad.numpy(), atol=2e-5, rtol=1e-4)

    # 2) Verify tiled online-softmax branch (VOCAB > BLOCK) in ew.cross_entropy & tk.cross_entropy_recompute
    vocab, block = 73, 16
    logits_np = rng.normal(scale=2.0, size=(4, vocab)).astype(np.float32)
    lbl_np = np.array([0, 72, -100, 37], dtype=np.int64)
    t_logits = torch.tensor(logits_np, requires_grad=True)
    t_lbl = torch.tensor(lbl_np)
    t_loss = torch.nn.functional.cross_entropy(t_logits, t_lbl, reduction="sum")
    t_loss.backward()

    logits_d = backend.from_numpy(logits_np)
    lbl_d = backend.from_numpy(lbl_np)
    losses_d = backend.empty((4,), "fp32")
    valid_d = backend.empty((4,), "fp32")
    dy_d = backend.empty((4, vocab), "fp32")
    # STORE_GRAD=False forward check
    backend.launch(ew.cross_entropy, (4,), (logits_d, lbl_d, losses_d, valid_d, losses_d),
                   VOCAB=vocab, BLOCK=block, STORE_GRAD=False)
    np.testing.assert_allclose(backend.to_numpy(losses_d).sum(), t_loss.item(), atol=2e-5)
    # STORE_GRAD=True backward check
    backend.launch(ew.cross_entropy, (4,), (logits_d, lbl_d, losses_d, valid_d, dy_d),
                   VOCAB=vocab, BLOCK=block, STORE_GRAD=True)
    np.testing.assert_allclose(backend.to_numpy(losses_d).sum(), t_loss.item(), atol=2e-5)
    np.testing.assert_allclose(backend.to_numpy(dy_d), t_logits.grad.numpy(), atol=2e-5, rtol=1e-4)

    # tk.cross_entropy_recompute tiled check
    losses_r = backend.empty((4,), "fp32")
    valid_r = backend.empty((4,), "fp32")
    dy_r = backend.empty((4, vocab), "fp32")
    g_one = backend.from_numpy(np.array([1.0], dtype=np.float32))
    denom_d = backend.from_numpy(np.array([3.0], dtype=np.float32))
    backend.launch(tk.cross_entropy_recompute, (4,),
                   (logits_d, lbl_d, losses_r, valid_r, dy_r, g_one, denom_d),
                   VOCAB=vocab, BLOCK=block, BACKWARD=False)
    backend.launch(tk.cross_entropy_recompute, (4,),
                   (logits_d, lbl_d, losses_r, valid_r, dy_r, g_one, denom_d),
                   VOCAB=vocab, BLOCK=block, BACKWARD=True)
    np.testing.assert_allclose(backend.to_numpy(losses_r).sum() / 3.0, t_loss.item() / 3.0, atol=2e-5)
    np.testing.assert_allclose(backend.to_numpy(dy_r), t_logits.grad.numpy() / 3.0, atol=2e-5, rtol=1e-4)


def test_ckpt0_to_ckpt4_5_resume_raises_explicit_error():
    from model.dense_cublas import checkpoint, training_profile

    base = dict(
        hidden_size=1536, num_hidden_layers=32, use_grad_checkpoint=0,
        native_fp8_recipe="mxfp8_experimental", native_mxfp8_gradient_dtype="fp8e4nv",
        native_mxfp8_small_projections=True, native_muon_gram_recurrence="fp16_restart3",
    )
    assert training_profile.checkpoint_profile(base) == "v2_mxfp8"
    for target_ckpt in (4, 5):
        target = {**base, "use_grad_checkpoint": target_ckpt, "native_mxfp8_cache_ffn": True}
        assert training_profile.checkpoint_profile(target) == "v2_mxfp8"
        with pytest.raises(ValueError, match="use_grad_checkpoint.*native_mxfp8_cache_ffn"):
            checkpoint.validate_resume_config(base, target)
        with pytest.raises(ValueError, match="use_grad_checkpoint.*native_mxfp8_cache_ffn"):
            checkpoint.validate_resume_config(target, base)


def test_released_tensor_sentinel_and_model_hint_cleanup():
    from types import SimpleNamespace
    from model.dense_cublas import ffn
    from model.dense_triton.runtime import CudaBackend, Tensor

    class FakeBackend:
        def __init__(self):
            self._live = {100, 200, 300}
            self._pinned = set()
            self.freed = []

        def release_owned(self, tensors):
            for t in tensors:
                self.freed.append(t.storage)
                self._live.discard(t.storage)

        def _check(self):
            pass

    b = FakeBackend()
    y = Tensor((4, 8), "bf16", 100, b)
    q = Tensor((4, 8), "fp8e4nv", 200, b)
    s = Tensor((4,), "u16", 300, b)
    q.transpose_data = Tensor((8, 4), "fp8e4nv", 400, b)
    y.mx32_quantized = (q, s)

    ffn._release_norm_forward(b, y)
    assert q.storage == 0
    assert getattr(q, "_released", False) is True
    assert set(b.freed) == {100, 200, 300}
    with pytest.raises(RuntimeError, match="released tensor storage"):
        CudaBackend._check_tensor(b, q, check_context=False)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="CPU interpreter")
def test_linear_ce_direct_fp32_dw_accum_and_double_backward_guard():
    from types import SimpleNamespace
    from model.dense_cublas.autograd import Engine
    from tests.test_cublas_training import HostBackend

    class DirectAccumHostBackend(HostBackend):
        def __init__(self):
            super().__init__()
            self.direct_layout = True
            self.native = SimpleNamespace(_run_accumulate=object())
            self._commands = None
            self.accum_dtypes = []

        def matmul(self, a, b, out, scale_a, scale_b, m, n, k, role="gemm",
                   transpose_a=True, transpose_b=False, accumulate=False):
            if role == "dW":
                self.accum_dtypes.append((out.dtype, accumulate))
            if not accumulate:
                return super().matmul(a, b, out, scale_a, scale_b, m, n, k, role=role,
                                      transpose_a=transpose_a, transpose_b=transpose_b)
            prev = out.storage.clone()
            super().matmul(a, b, out, scale_a, scale_b, m, n, k, role=role,
                           transpose_a=transpose_a, transpose_b=transpose_b)
            out.storage.add_(prev)

    backend = DirectAccumHostBackend()
    e = Engine(backend, fp8=False, seed=7)
    rng = np.random.default_rng(19)
    # 12 rows split into 4 chunks of 3, testing bf16 weight with FP32 dW accumulation
    x_np = rng.normal(0.0, 0.5, (2, 6, 16)).astype(np.float32)
    w_np = rng.normal(0.0, 0.1, (48, 16)).astype(np.float32)
    labels_np = rng.integers(0, 48, (2, 6), dtype=np.int64)
    labels_np[0, 2] = -100
    labels_np[1, 5] = -100

    x = e.array(x_np, dtype="bf16", requires_grad=True)
    w = e.array(w_np, dtype="bf16", requires_grad=True, name="lm_head.weight")
    loss = e.linear_ce(x, w, e.array(labels_np), chunk_size=3)
    # Verify dW accumulation ran in FP32 across all 4 chunks
    assert backend.accum_dtypes == [("fp32", False), ("fp32", True), ("fp32", True), ("fp32", True)]
    grads = e.vjp(loss)

    tx = torch.tensor(x_np, dtype=torch.bfloat16, requires_grad=True)
    tw = torch.tensor(w_np, dtype=torch.bfloat16, requires_grad=True)
    ref = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(tx, tw).float().reshape(-1, 48),
        torch.tensor(labels_np).reshape(-1),
    )
    ref.backward()
    np.testing.assert_allclose(e.item(loss), ref.item(), atol=1e-2, rtol=1e-3)
    np.testing.assert_allclose(e.numpy(grads[x]), tx.grad.float().numpy(), atol=5e-3, rtol=2e-2)
    np.testing.assert_allclose(e.numpy(grads[w]), tw.grad.float().numpy(), atol=5e-3, rtol=2e-2)

    # Calling vjp a second time must fail loudly instead of silently double-scaling in-place
    with pytest.raises(RuntimeError, match="already consumed"):
        e.vjp(loss)


def test_scheduled_lr_modes_and_cosine_parity():
    from model.dense_cublas.optim import cosine_lr, scheduled_lr

    peak = 3e-4
    for step in (0, 100, 500, 1000, 1200):
        assert scheduled_lr(step, 1000, peak, "cosine", 0.1) == cosine_lr(step, 1000, peak)
        assert scheduled_lr(step, 1000, peak, "constant", 0.1) == peak
    assert scheduled_lr(0, 1000, peak, "linear", 0.0) == pytest.approx(peak)
    assert scheduled_lr(500, 1000, peak, "linear", 0.0) == pytest.approx(0.5 * peak)
    assert scheduled_lr(1000, 1000, peak, "linear", 0.0) == pytest.approx(0.0)
    assert scheduled_lr(0, 1000, peak, "sqrt", 0.0) == pytest.approx(peak)
    assert scheduled_lr(250, 1000, peak, "sqrt", 0.0) == pytest.approx(0.5 * peak)
    assert scheduled_lr(1000, 1000, peak, "sqrt", 0.0) == pytest.approx(0.0)
    assert scheduled_lr(0, 1000, peak, "reciprocal", 0.0, decay_k=0.4) == pytest.approx(peak)
    assert scheduled_lr(500, 1000, peak, "reciprocal", 0.0, decay_k=0.4) == pytest.approx(peak * (0.2 / 0.9))
    assert scheduled_lr(1000, 1000, peak, "reciprocal", 0.0, decay_k=0.4) == pytest.approx(0.0)

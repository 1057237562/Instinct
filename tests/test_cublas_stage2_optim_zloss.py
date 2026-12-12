"""CPU-only tests for Instinct V3 Stage 2 cuBLAS optimizer, z-loss, and profile updates."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import datasets  # noqa: F401 - Windows DLL ordering before torch
import numpy as np
import pytest

from model.dense_cublas import checkpoint, training_profile as profile
from model.dense_cublas.autograd import Engine
from model.dense_cublas.model import Model
from model.dense_cublas.optim import Optimizer, _fp32_to_bf16_u16
from trainer.train_cublas import parser as cublas_parser, read_config, train


INTERPRET = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="CPU interpreter only (set TRITON_INTERPRET=1)",
)

SMALL_CFG = dict(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    vocab_size=37,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    max_position_embeddings=32,
    flash_attn=False,
    tie_word_embeddings=True,
    dropout=0.0,
)


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u16 = _fp32_to_bf16_u16(x)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _adamw_ref_step(
    w: np.ndarray,
    g: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    *,
    step: int,
    lr: float,
    decay: float,
    b1: float,
    b2: float,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w64 = w.astype(np.float64, copy=True)
    g64 = g.astype(np.float64)
    m64 = b1 * m.astype(np.float64) + (1.0 - b1) * g64
    v64 = b2 * v.astype(np.float64) + (1.0 - b2) * (g64 * g64)
    bc1 = 1.0 - (b1 ** step)
    bc2 = 1.0 - (b2 ** step)
    w64 = w64 * (1.0 - lr * decay) - lr * (m64 / bc1) / (np.sqrt(v64 / bc2) + eps)
    return w64.astype(np.float32), m64.astype(np.float32), v64.astype(np.float32)


def _ce_zloss_f64(
    x: np.ndarray,
    w: np.ndarray,
    labels: np.ndarray,
    z_loss_coef: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact float64 reference for linear_ce with optional PaLM logit z-loss."""
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    flat_x = x64.reshape(-1, x64.shape[-1])
    flat_y = labels.reshape(-1)
    logits = flat_x @ w64.T  # [R, V]
    vocab = w64.shape[0]
    valid = (flat_y >= 0) & (flat_y < vocab)
    denom = max(int(valid.sum()), 1)

    m = logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits - m)
    total = exp.sum(axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(total[:, 0])
    probs = exp / total

    row_losses = np.zeros(flat_x.shape[0], dtype=np.float64)
    dlogits = np.zeros_like(logits, dtype=np.float64)
    for r in range(flat_x.shape[0]):
        if not valid[r]:
            continue
        y = int(flat_y[r])
        row_losses[r] = (lse[r] - logits[r, y]) + z_loss_coef * (lse[r] ** 2)
        dlogits[r] = (1.0 + 2.0 * z_loss_coef * lse[r]) * probs[r]
        dlogits[r, y] -= 1.0
        dlogits[r] /= denom

    loss = float(row_losses.sum() / denom)
    dx = (dlogits @ w64).reshape(x64.shape)
    dw = dlogits.T @ flat_x
    return loss, dx, dw


def _stage2_args(cfg_path: Path, momentum_dtype: str = "fp32", ckpt: int = 5):
    return cublas_parser().parse_args([
        "--config_path", str(cfg_path),
        "--train_type", "pretrain",
        "--dtype", "bfloat16",
        "--param_dtype", "bf16",
        "--fp8", "1",
        "--fp8_filter", "auto",
        "--compute_profile", "v2_mxfp8_16k",
        "--fused_ops",
        "--loss_chunk_size", "2048",
        "--attention_backend", "cudnn",
        "--optimizer", "muon",
        "--muon_mantissa", "1",
        "--muon_momentum_dtype", momentum_dtype,
        "--muon_gemm_backend", "cublas",
        "--use_grad_checkpoint", str(ckpt),
        "--allocator_backend", "async",
        "--batch_size", "1",
        "--max_seq_len", "16384",
        "--sequence_buckets", "16384",
        "--accumulation_steps", "6",
        "--learning_rate", "0.0002657",
        "--lr_schedule", "sqrt",
        "--lr_min_ratio", "0.05",
        "--packing",
        "--packed_attention",
    ])


# ---------------------------------------------------------------------------
# 1. CLI defaults, validation, and training_profile (always run, no Triton)
# ---------------------------------------------------------------------------

def test_cli_defaults_and_validation_for_betas_and_z_loss():
    args = cublas_parser().parse_args([])
    assert args.adam_beta1 == pytest.approx(0.9)
    assert args.adam_beta2 == pytest.approx(0.95)
    assert args.z_loss_coef == 0.0
    assert not hasattr(args, "_explicit_args")
    read_config(args)

    custom = cublas_parser().parse_args(["--adam_beta1", "0.85", "--adam_beta2", "0.98", "--z_loss_coef", "1e-4"])
    assert custom.adam_beta1 == pytest.approx(0.85)
    assert custom.adam_beta2 == pytest.approx(0.98)
    assert custom.z_loss_coef == pytest.approx(1e-4)
    assert set(custom._explicit_args) == {"adam_beta1", "adam_beta2"}
    cfg = read_config(custom)
    assert "z_loss_coef" not in cfg
    assert "adam_beta2" not in cfg

    for bad_argv in (
        ["--adam_beta1=-0.1"],
        ["--adam_beta1", "1.0"],
        ["--adam_beta2=-0.01"],
        ["--adam_beta2", "1.0"],
        ["--adam_beta2", "nan"],
        ["--z_loss_coef=-1e-4"],
        ["--z_loss_coef", "inf"],
        ["--z_loss_coef", "nan"],
    ):
        with pytest.raises(ValueError):
            read_config(cublas_parser().parse_args(bad_argv))


def test_training_profile_v2_mxfp8_16k_accepts_fp32_and_bf16_momentum(tmp_path: Path):
    base = json.loads(Path("trainer/config_instinct_v3.json").read_text(encoding="utf-8"))
    base["max_position_embeddings"] = 16384
    cfg_path = tmp_path / "config_v3_16k.json"
    cfg_path.write_text(json.dumps(base), encoding="utf-8")

    for momentum_dtype in ("fp32", "bf16"):
        args = _stage2_args(cfg_path, momentum_dtype=momentum_dtype, ckpt=5)
        checked = read_config(args)
        policy = profile.validate("v2_mxfp8_16k", args, checked)
        assert policy["backend"]["activation_token_capacities"] == [16384]

    # Invalid momentum dtype must still be rejected for v2_mxfp8_16k
    bad_16k = _stage2_args(cfg_path, momentum_dtype="fp32", ckpt=5)
    bad_16k.muon_momentum_dtype = "fp16"
    with pytest.raises(ValueError, match="muon_momentum_dtype"):
        profile.validate("v2_mxfp8_16k", bad_16k, read_config(_stage2_args(cfg_path)))

    # v2_mxfp8 and v2_mxfp8_sft keep strict bf16 momentum contract
    from tests.test_native_training_profile import production_args
    prod = production_args()
    prod_cfg = read_config(prod)
    profile.validate("v2_mxfp8", prod, prod_cfg)
    prod_fp32 = SimpleNamespace(**vars(prod))
    prod_fp32.muon_momentum_dtype = "fp32"
    with pytest.raises(ValueError, match="muon_momentum_dtype"):
        profile.validate("v2_mxfp8", prod_fp32, prod_cfg)

    sft = SimpleNamespace(**vars(prod))
    sft.train_type = "full_sft"
    sft.batch_size = 1
    sft.max_seq_len = 16384
    sft.sequence_buckets = "16384"
    sft.loss_chunk_size = 1024
    sft.use_grad_checkpoint = 4
    sft_cfg = dict(prod_cfg, use_grad_checkpoint=4)
    profile.validate("v2_mxfp8_sft", sft, sft_cfg)
    sft_fp32 = SimpleNamespace(**vars(sft))
    sft_fp32.muon_momentum_dtype = "fp32"
    with pytest.raises(ValueError, match="muon_momentum_dtype"):
        profile.validate("v2_mxfp8_sft", sft_fp32, sft_cfg)


# ---------------------------------------------------------------------------
# 2. Optimizer weight_decay zeroing + beta2=0.95 (Triton CPU interpreter)
# ---------------------------------------------------------------------------

@INTERPRET
@pytest.mark.parametrize("embed_cpu_offload", [False, True])
@pytest.mark.parametrize("kind,use_reusing", [("adamw", False), ("adamw", True), ("muon", True)])
def test_weight_decay_zeroed_on_1d_and_embed_across_all_paths(embed_cpu_offload, kind, use_reusing):
    from tests.test_cublas_training import HostBackend
    from tests.test_native_optimization import ReusingBackend

    muon_mantissa = kind == "muon"
    backend = ReusingBackend() if use_reusing else HostBackend()
    e = Engine(backend)
    rng = np.random.default_rng(123)

    param_specs = [
        ("model.embed_tokens.weight", (24, 16), "bf16" if embed_cpu_offload else "fp32"),
        ("lm_head.weight", (24, 16), "bf16" if embed_cpu_offload else "fp32"),
        ("model.layers.0.self_attn.q_norm.weight", (8,), "fp32"),
        ("model.layers.0.self_attn.k_norm.weight", (8,), "fp32"),
        ("model.layers.0.input_layernorm.weight", (16,), "fp32"),
        ("model.norm.weight", (16,), "fp32"),
        ("model.layers.0.self_attn.q_proj.weight", (16, 16), "bf16" if muon_mantissa else "fp32"),
        ("model.layers.0.mlp.down_proj.weight", (16, 32), "bf16" if muon_mantissa else "fp32"),
    ]
    no_decay_names = {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.norm.weight",
    }
    params = []
    init_vals = {}
    for name, shape, dtype in param_specs:
        arr = rng.normal(1.0, 0.25, shape).astype(np.float32)
        if dtype == "bf16":
            arr = _bf16_round(arr)
        p = e.array(arr, dtype=dtype, requires_grad=True, name=name)
        params.append(p)
        init_vals[name] = arr.copy()

    lr, wd = 0.05, 0.1
    opt = Optimizer(
        e, params, kind=kind, lr=lr, weight_decay=wd, grad_clip=0.0,
        muon_mantissa=muon_mantissa,
        muon_momentum_dtype="fp32",
        ns_steps=0,  # Isolate decay & companion updates cleanly in interpreter
        embed_cpu_offload=embed_cpu_offload,
    )
    assert opt.betas == (0.9, 0.95)
    assert opt.param_options == {}
    if kind == "adamw" and use_reusing:
        assert opt.multi_tensor is not None
    if muon_mantissa:
        assert opt.muon_plan is not None
    if embed_cpu_offload:
        assert {p.name for p in opt.cpu_offload} == {"model.embed_tokens.weight", "lm_head.weight"}
    else:
        assert opt.cpu_offload == set()

    # Step 1: zero gradients -> pure weight-decay probe.
    # Every 1D norm & embed/lm_head must remain bit-exact unchanged;
    # every 2D hidden matrix must shrink by (1 - lr * wd).
    opt.accumulate({p: e.full(p.shape, 0.0, opt.gradients[p].dtype).data for p in params})
    res = opt.step()
    assert res["updated"]

    for p in params:
        if p in opt.cpu_offload:
            actual = opt.state[p]["master"]
        elif "mantissa" in opt.state[p]:
            hi = e.numpy(p).view(np.uint32) & np.uint32(0xFFFF0000)
            lo = e.numpy(opt.state[p]["mantissa"]).astype(np.uint32)
            actual = (hi | lo).view(np.float32)
        else:
            actual = e.numpy(p)
        if p.name in no_decay_names:
            np.testing.assert_array_equal(actual, init_vals[p.name], err_msg=f"{p.name} decayed unexpectedly")
        else:
            expected = init_vals[p.name] * np.float32(1.0 - lr * wd)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, err_msg=f"{p.name} did not decay")

    # Steps 2-3: nonzero gradients -> exact AdamW reference parity with decay=0 on 1D/embed and beta2=0.95!
    ref_w = {}
    ref_m = {}
    ref_v = {}
    for p in params:
        if "mantissa" in opt.state[p]:
            continue
        cur = opt.state[p]["master"].copy() if p in opt.cpu_offload else e.numpy(p).copy()
        ref_w[p.name] = cur
        ref_m[p.name] = np.zeros(p.shape, dtype=np.float32)
        ref_v[p.name] = np.zeros(p.shape, dtype=np.float32)

    for step_idx in (2, 3):
        grads = {}
        for p in params:
            g = rng.normal(0.0, 0.2, p.shape).astype(np.float32)
            if opt.gradients[p].dtype == "bf16":
                g = _bf16_round(g)
            grads[p] = e.array(g, opt.gradients[p].dtype).data
            if p.name in ref_w:
                eff_decay = 0.0 if p.name in no_decay_names else wd
                ref_w[p.name], ref_m[p.name], ref_v[p.name] = _adamw_ref_step(
                    ref_w[p.name], g, ref_m[p.name], ref_v[p.name],
                    step=step_idx, lr=lr, decay=eff_decay, b1=0.9, b2=0.95,
                )
        opt.accumulate(grads)
        assert opt.step()["updated"]

        for p in params:
            if p.name not in ref_w:
                continue
            actual = opt.state[p]["master"] if p in opt.cpu_offload else e.numpy(p)
            np.testing.assert_allclose(actual, ref_w[p.name], rtol=2e-5, atol=2e-5, err_msg=p.name)


@INTERPRET
def test_explicit_param_options_weight_decay_override_is_respected():
    """Legacy imported checkpoints storing explicit weight_decay in param_options keep exact behavior."""
    from tests.test_cublas_training import HostBackend

    e = Engine(HostBackend())
    norm = e.array(np.ones((8,), dtype=np.float32), requires_grad=True, name="model.norm.weight")
    emb = e.array(np.ones((4, 8), dtype=np.float32), requires_grad=True, name="model.embed_tokens.weight")
    opt = Optimizer(e, [norm, emb], kind="adamw", lr=0.1, weight_decay=0.05, grad_clip=0.0, embed_cpu_offload=True)
    opt.param_options["model.norm.weight"] = {"weight_decay": 0.2}
    opt.param_options["model.embed_tokens.weight"] = {"weight_decay": 0.3}

    opt.accumulate({norm: e.full(norm.shape, 0.0).data, emb: e.full(emb.shape, 0.0).data})
    assert opt.step()["updated"]
    np.testing.assert_allclose(e.numpy(norm), np.full((8,), 1.0 - 0.1 * 0.2, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(e.numpy(emb), np.full((4, 8), 1.0 - 0.1 * 0.3, dtype=np.float32), atol=1e-6)


@INTERPRET
def test_train_cublas_threads_adam_betas_and_resume_override(tmp_path: Path):
    from tests.test_cublas_training import HostBackend, ToyTokenizer

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(dict(
        hidden_size=8, num_hidden_layers=1, vocab_size=13,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        intermediate_size=12, max_position_embeddings=16, flash_attn=False,
    )), encoding="utf-8")
    data_path = tmp_path / "data.jsonl"
    data_path.write_text('{"text":"abc"}\n' * 4, encoding="utf-8")

    class CaptureObserver:
        def __init__(self):
            self.betas = None
            self.z_loss_coef = None

        def start(self, args, backend, model, optimizer, data, progress, rng=None):
            self.betas = tuple(optimizer.betas)
            self.z_loss_coef = model.z_loss_coef

        def step(self, *args, **kwargs):
            pass

    base_argv = [
        "--config_path", str(cfg_path),
        "--data_path", str(data_path),
        "--from_weight", "none",
        "--dtype", "fp32",
        "--fp8", "0",
        "--batch_size", "1",
        "--max_seq_len", "5",
        "--accumulation_steps", "1",
        "--num_workers", "0",
        "--loss_chunk_size", "2",
        "--save_dir", str(tmp_path / "out"),
        "--checkpoint_dir", str(tmp_path / "ckpt"),
        "--max_steps", "1",
    ]

    # 1) Default betas=(0.9, 0.95) and z_loss_coef=1e-4 threaded into Model & Optimizer
    obs1 = CaptureObserver()
    res1 = train(
        cublas_parser().parse_args(base_argv + ["--z_loss_coef", "1e-4"]),
        HostBackend(), ToyTokenizer(), observer=obs1,
    )
    assert obs1.betas == (0.9, 0.95)
    assert obs1.z_loss_coef == pytest.approx(1e-4)
    meta1 = checkpoint.metadata(res1["resume"])
    assert meta1["optimizers"]["model"]["betas"] == [0.9, 0.95]
    assert "z_loss_coef" not in meta1["config"]

    # 2) Simulate an older Stage 1 checkpoint saved with betas=[0.9, 0.999]
    legacy_ckpt = tmp_path / "stage1_0999_resume.npz"
    with np.load(res1["resume"], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta_old = json.loads(str(arrays["__metadata__"]))
    meta_old["optimizers"]["model"]["betas"] = [0.9, 0.999]
    arrays["__metadata__"] = np.asarray(json.dumps(meta_old, ensure_ascii=False))
    checkpoint.write(legacy_ckpt, arrays)

    # 2a) Resuming WITHOUT --adam_beta2 preserves checkpoint betas [0.9, 0.999]
    obs2 = CaptureObserver()
    train(
        cublas_parser().parse_args(base_argv + ["--from_resume", "1", "--resume_path", str(legacy_ckpt), "--max_steps", "2"]),
        HostBackend(), ToyTokenizer(), observer=obs2,
    )
    assert obs2.betas == (0.9, 0.999)

    # 2b) Re-write old checkpoint and resume WITH explicit --adam_beta2 0.95 -> overrides!
    checkpoint.write(legacy_ckpt, arrays)
    obs3 = CaptureObserver()
    res3 = train(
        cublas_parser().parse_args(
            base_argv + ["--from_resume", "1", "--resume_path", str(legacy_ckpt), "--adam_beta2", "0.95", "--max_steps", "2"]
        ),
        HostBackend(), ToyTokenizer(), observer=obs3,
    )
    assert obs3.betas == (0.9, 0.95)
    assert checkpoint.metadata(res3["resume"])["optimizers"]["model"]["betas"] == [0.9, 0.95]


# ---------------------------------------------------------------------------
# 3. Logit z-loss forward/backward parity & finite-difference checks
# ---------------------------------------------------------------------------

def _make_direct_backend():
    from tests.test_cublas_training import HostBackend

    class DirectAccumHostBackend(HostBackend):
        def __init__(self):
            super().__init__()
            self.direct_layout = True
            self.native = SimpleNamespace(_run_accumulate=object())
            self._commands = None

        def matmul(self, a, b, out, scale_a, scale_b, m, n, k, role="gemm",
                   transpose_a=True, transpose_b=False, accumulate=False):
            if not accumulate:
                return super().matmul(
                    a, b, out, scale_a, scale_b, m, n, k, role=role,
                    transpose_a=transpose_a, transpose_b=transpose_b,
                )
            prev = out.storage.clone()
            super().matmul(
                a, b, out, scale_a, scale_b, m, n, k, role=role,
                transpose_a=transpose_a, transpose_b=transpose_b,
            )
            out.storage.add_(prev)

    return DirectAccumHostBackend()


@INTERPRET
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("z_loss_coef", [0.0, 1e-4, 0.05])
@pytest.mark.parametrize("upstream_scale", [1.0, 2.5])
def test_linear_ce_z_loss_matches_float64_and_finite_differences(direct, z_loss_coef, upstream_scale):
    from tests.test_cublas_training import HostBackend

    rng = np.random.default_rng(71)
    x_np = rng.normal(0.0, 0.8, (2, 4, 8)).astype(np.float32)
    w_np = rng.normal(0.0, 0.6, (19, 8)).astype(np.float32)
    labels_np = np.array([[0, -100, 18, 5], [7, 11, -100, 2]], dtype=np.int64)

    backend = _make_direct_backend() if direct else HostBackend()
    e = Engine(backend, fp8=False)
    x = e.array(x_np, requires_grad=True)
    w = e.array(w_np, requires_grad=True, name="lm_head.weight")
    loss = e.linear_ce(x, w, e.array(labels_np), chunk_size=3, z_loss_coef=z_loss_coef)
    grads = e.vjp(loss, e.full((1,), upstream_scale).data)

    ref_loss, ref_dx, ref_dw = _ce_zloss_f64(x_np, w_np, labels_np, z_loss_coef)
    np.testing.assert_allclose(e.item(loss), ref_loss, rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(e.numpy(grads[x]), ref_dx * upstream_scale, rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(e.numpy(grads[w]), ref_dw * upstream_scale, rtol=2e-4, atol=2e-5)

    # Central finite-difference check in float64 on a sample of x and w entries
    if upstream_scale == 1.0:
        eps = 1e-6
        dx_actual = e.numpy(grads[x])
        for idx in [(0, 0, 0), (0, 1, 3), (0, 2, 7), (1, 3, 4)]:
            xp, xm = x_np.astype(np.float64), x_np.astype(np.float64)
            xp[idx] += eps
            xm[idx] -= eps
            fd = (_ce_zloss_f64(xp, w_np, labels_np, z_loss_coef)[0]
                  - _ce_zloss_f64(xm, w_np, labels_np, z_loss_coef)[0]) / (2.0 * eps)
            np.testing.assert_allclose(dx_actual[idx], fd, rtol=2e-4, atol=2e-5)
        dw_actual = e.numpy(grads[w])
        for idx in [(0, 0), (5, 3), (18, 7)]:
            wp, wm = w_np.astype(np.float64), w_np.astype(np.float64)
            wp[idx] += eps
            wm[idx] -= eps
            fd = (_ce_zloss_f64(x_np, wp, labels_np, z_loss_coef)[0]
                  - _ce_zloss_f64(x_np, wm, labels_np, z_loss_coef)[0]) / (2.0 * eps)
            np.testing.assert_allclose(dw_actual[idx], fd, rtol=2e-4, atol=2e-5)


@INTERPRET
def test_z_loss_zero_is_bitwise_identical_and_all_ignored_is_zero():
    from tests.test_cublas_training import HostBackend

    rng = np.random.default_rng(99)
    x_np = rng.normal(0.0, 0.7, (2, 3, 8)).astype(np.float32)
    w_np = rng.normal(0.0, 0.5, (23, 8)).astype(np.float32)
    labels_np = np.array([[1, -100, 22], [0, 10, -100]], dtype=np.int64)

    for direct in (False, True):
        e1 = Engine(_make_direct_backend() if direct else HostBackend(), fp8=False)
        x1, w1 = e1.array(x_np, requires_grad=True), e1.array(w_np, requires_grad=True, name="lm_head.weight")
        l1 = e1.linear_ce(x1, w1, e1.array(labels_np), chunk_size=2)
        g1 = e1.vjp(l1)

        e2 = Engine(_make_direct_backend() if direct else HostBackend(), fp8=False)
        x2, w2 = e2.array(x_np, requires_grad=True), e2.array(w_np, requires_grad=True, name="lm_head.weight")
        l2 = e2.linear_ce(x2, w2, e2.array(labels_np), chunk_size=2, z_loss_coef=0.0)
        g2 = e2.vjp(l2)

        np.testing.assert_array_equal(e1.numpy(l1), e2.numpy(l2))
        np.testing.assert_array_equal(e1.numpy(g1[x1]), e2.numpy(g2[x2]))
        np.testing.assert_array_equal(e1.numpy(g1[w1]), e2.numpy(g2[w2]))

        # All-ignored labels must return exact 0 loss and 0 gradients even with z_loss_coef > 0
        e3 = Engine(_make_direct_backend() if direct else HostBackend(), fp8=False)
        x3, w3 = e3.array(x_np, requires_grad=True), e3.array(w_np, requires_grad=True, name="lm_head.weight")
        all_ign = np.full_like(labels_np, -100)
        l3 = e3.linear_ce(x3, w3, e3.array(all_ign), chunk_size=2, z_loss_coef=1e-4)
        g3 = e3.vjp(l3)
        assert e3.item(l3) == 0.0
        np.testing.assert_array_equal(e3.numpy(g3[x3]), 0.0)
        np.testing.assert_array_equal(e3.numpy(g3[w3]), 0.0)


@INTERPRET
@pytest.mark.parametrize("z_loss_coef", [0.0, 1e-4, 0.05])
def test_cross_entropy_scaled_and_recompute_tiled_vocab_gt_block_with_z_loss(z_loss_coef):
    """Explicitly exercise the VOCAB > BLOCK tiled online-softmax branch (e.g. 24K vocab with BLOCK=4096)."""
    from model.dense_cublas import tensor_kernels as tk
    from model.dense_triton import elementwise as ew
    from tests.test_cublas_training import HostBackend

    backend = HostBackend()
    rng = np.random.default_rng(314)
    rows, vocab, block = 5, 73, 16
    logits_np = rng.normal(0.0, 2.5, (rows, vocab)).astype(np.float32)
    labels_np = np.array([0, 72, -100, 37, 15], dtype=np.int64)
    valid = (labels_np >= 0) & (labels_np < vocab)
    denom = float(valid.sum())

    # Exact float64 oracle
    z64 = logits_np.astype(np.float64)
    m = z64.max(axis=-1, keepdims=True)
    exp = np.exp(z64 - m)
    total = exp.sum(axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(total[:, 0])
    probs = exp / total
    exp_losses = np.zeros(rows, dtype=np.float64)
    exp_grads = np.zeros_like(z64)
    for r in range(rows):
        if valid[r]:
            y = int(labels_np[r])
            exp_losses[r] = (lse[r] - z64[r, y]) + z_loss_coef * (lse[r] ** 2)
            exp_grads[r] = ((1.0 + 2.0 * z_loss_coef * lse[r]) * probs[r] - (np.arange(vocab) == y)) / denom

    # 1) ew.cross_entropy_scaled (both separate DLOGITS and in-place DLOGITS == LOGITS)
    for inplace in (False, True):
        logits_d = backend.from_numpy(logits_np)
        labels_d = backend.from_numpy(labels_np)
        losses_d = backend.empty((rows,), "fp32")
        dy_d = logits_d if inplace else backend.empty((rows, vocab), "fp32")
        denom_d = backend.from_numpy(np.array([denom], dtype=np.float32))
        g_d = backend.from_numpy(np.array([1.0], dtype=np.float32))
        backend.launch(
            ew.cross_entropy_scaled, (rows,),
            (logits_d, labels_d, losses_d, dy_d, denom_d, g_d),
            VOCAB=vocab, BLOCK=block, STORE_GRAD=True, HAS_G=True, Z_LOSS_COEF=z_loss_coef,
        )
        np.testing.assert_allclose(backend.to_numpy(losses_d), exp_losses, rtol=1e-5, atol=2e-5)
        np.testing.assert_allclose(backend.to_numpy(dy_d), exp_grads, rtol=2e-4, atol=2e-5)

    # 2) tk.cross_entropy_recompute (VOCAB > BLOCK)
    logits_d = backend.from_numpy(logits_np)
    labels_d = backend.from_numpy(labels_np)
    losses_r = backend.empty((rows,), "fp32")
    valid_r = backend.empty((rows,), "fp32")
    dy_r = backend.empty((rows, vocab), "fp32")
    denom_d = backend.from_numpy(np.array([denom], dtype=np.float32))
    g_d = backend.from_numpy(np.array([1.0], dtype=np.float32))
    backend.launch(
        tk.cross_entropy_recompute, (rows,),
        (logits_d, labels_d, losses_r, valid_r, dy_r, g_d, denom_d),
        VOCAB=vocab, BLOCK=block, BACKWARD=False, Z_LOSS_COEF=z_loss_coef,
    )
    backend.launch(
        tk.cross_entropy_recompute, (rows,),
        (logits_d, labels_d, losses_r, valid_r, dy_r, g_d, denom_d),
        VOCAB=vocab, BLOCK=block, BACKWARD=True, Z_LOSS_COEF=z_loss_coef,
    )
    np.testing.assert_allclose(backend.to_numpy(losses_r), exp_losses, rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(backend.to_numpy(dy_r), exp_grads, rtol=2e-4, atol=2e-5)


@INTERPRET
def test_model_z_loss_runtime_attribute_parity_between_linear_ce_and_ce():
    from tests.test_cublas_training import HostBackend

    ids = np.array([[1, 5, 9, 12, 3, 7], [2, 8, 4, 15, 6, 11]], dtype=np.int64)
    labels = ids.copy()
    labels[0, 3] = -100
    labels[1, 5] = -100

    results = []
    for chunk_size in (0, 3):
        e = Engine(HostBackend())
        m = Model(e, SMALL_CFG, activation_dtype="fp32", seed=11)
        assert m.z_loss_coef == 0.0
        assert "z_loss_coef" not in m.config
        m.loss_chunk_size = chunk_size
        m.z_loss_coef = 1e-4
        out = m(ids, labels, return_logits=False)
        grads = e.vjp(out.loss)
        results.append((e.item(out.loss), {p.name: e.numpy(g) for p, g in grads.items()}, dict(m.config)))

    # Model.config stays untouched (Stage 1 resume compatibility)
    assert checkpoint.validate_resume_config(results[0][2], results[1][2]) is None
    assert "z_loss_coef" not in results[0][2]

    # Exact parity between chunked linear_ce and non-chunked ce with z_loss_coef=1e-4
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-5, atol=1e-5)
    assert results[0][1].keys() == results[1][1].keys()
    for name in results[0][1]:
        np.testing.assert_allclose(results[0][1][name], results[1][1][name], rtol=1e-3, atol=2e-5, err_msg=name)

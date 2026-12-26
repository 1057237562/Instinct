"""CPU-only tests for --adam_embed_lr_scale in dense_cublas Optimizer and train_cublas."""
from __future__ import annotations

import os

import datasets  # noqa: F401 - Windows DLL ordering before torch
import numpy as np
import pytest

from model.dense_cublas.autograd import Engine
from model.dense_cublas.optim import Optimizer, _fp32_to_bf16_u16, _is_embed_param
from trainer.train_cublas import parser as cublas_parser, read_config

INTERPRET = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="CPU interpreter only (set TRITON_INTERPRET=1)",
)


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u16 = _fp32_to_bf16_u16(x)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def test_embed_lr_scale_cli_default_and_validation():
    args = cublas_parser().parse_args([])
    assert args.adam_embed_lr_scale == pytest.approx(1.0)
    assert not hasattr(args, "_explicit_args")
    read_config(args)

    args_ok = cublas_parser().parse_args(["--adam_embed_lr_scale", "0.25"])
    assert args_ok.adam_embed_lr_scale == pytest.approx(0.25)
    assert "adam_embed_lr_scale" in args_ok._explicit_args
    read_config(args_ok)

    for bad in ("-0.1", "nan", "inf"):
        args_bad = cublas_parser().parse_args([f"--adam_embed_lr_scale={bad}"])
        with pytest.raises(ValueError, match="adam_embed_lr_scale"):
            read_config(args_bad)


@INTERPRET
@pytest.mark.parametrize("embed_cpu_offload", [False, True])
@pytest.mark.parametrize("kind", ["adamw", "muon"])
def test_embed_lr_scale_exact_ratio_all_paths(embed_cpu_offload: bool, kind: str):
    from tests.test_cublas_training import HostBackend
    from tests.test_native_optimization import ReusingBackend

    muon_mantissa = kind == "muon"

    def run_step(scale: float):
        backend = ReusingBackend() if muon_mantissa else HostBackend()
        e = Engine(backend)
        rng = np.random.default_rng(123)
        specs = [
            ("model.embed_tokens.weight", (24, 16), "bf16" if embed_cpu_offload else "fp32"),
            ("lm_head.weight", (24, 16), "bf16" if embed_cpu_offload else "fp32"),
            ("model.layers.0.input_layernorm.weight", (16,), "fp32"),
            ("model.norm.weight", (16,), "fp32"),
            ("model.layers.0.self_attn.q_proj.weight", (16, 16), "bf16" if muon_mantissa else "fp32"),
            ("model.layers.0.mlp.down_proj.weight", (16, 32), "bf16" if muon_mantissa else "fp32"),
        ]
        params = []
        before = {}
        for name, shape, dtype in specs:
            arr = rng.normal(0.5, 0.2, shape).astype(np.float32)
            if dtype == "bf16":
                arr = _bf16_round(arr)
            p = e.array(arr, dtype=dtype, requires_grad=True, name=name)
            params.append(p)
            before[name] = arr.astype(np.float64, copy=True)

        opt = Optimizer(
            e,
            params,
            kind=kind,
            lr=1e-2,
            weight_decay=0.05,
            grad_clip=0.0,
            betas=(0.9, 0.95),
            muon_mantissa=muon_mantissa,
            muon_momentum_dtype="fp32",
            ns_steps=0,
            embed_cpu_offload=embed_cpu_offload,
            adam_embed_lr_scale=scale,
        )
        grad_rng = np.random.default_rng(777)
        grads = {}
        for p in params:
            g = grad_rng.normal(0.0, 0.1, p.shape).astype(np.float32)
            gdtype = opt.gradients[p].dtype
            if gdtype == "bf16":
                g = _bf16_round(g)
            grads[p] = e.array(g, dtype=gdtype).data
        opt.accumulate(grads)
        res = opt.step()
        assert res["updated"] is True

        deltas = {}
        for p in params:
            if p in opt.cpu_offload:
                after = opt.state[p]["master"].astype(np.float64)
            elif "mantissa" in opt.state[p]:
                hi = e.numpy(p).view(np.uint32) & np.uint32(0xFFFF0000)
                lo = e.numpy(opt.state[p]["mantissa"]).astype(np.uint32)
                after = (hi | lo).view(np.float32).astype(np.float64)
            else:
                after = e.numpy(p).astype(np.float64)
            deltas[p.name] = float(np.linalg.norm(after - before[p.name]))
        return opt, deltas

    opt1, d1 = run_step(1.0)
    opt_q, dq = run_step(0.25)
    opt_z, dz = run_step(0.0)

    assert opt1.metadata()["adam_embed_lr_scale"] == pytest.approx(1.0)
    assert opt_q.metadata()["adam_embed_lr_scale"] == pytest.approx(0.25)
    assert opt_z.metadata()["adam_embed_lr_scale"] == pytest.approx(0.0)

    for p in opt1.parameters:
        if _is_embed_param(p):
            assert d1[p.name] > 0.0
            assert dq[p.name] == pytest.approx(0.25 * d1[p.name], rel=1e-4, abs=1e-6)
            assert dz[p.name] == pytest.approx(0.0, abs=1e-7)
        else:
            assert dq[p.name] == pytest.approx(d1[p.name], rel=1e-5, abs=1e-7)
            assert dz[p.name] == pytest.approx(d1[p.name], rel=1e-5, abs=1e-7)

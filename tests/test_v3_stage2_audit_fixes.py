"""Focused CPU-only regression tests for the V3 Stage 2 & post-training audit fixes."""
from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def test_v2_mxfp8_16k_attention_catalog_and_frost_limits():
    from model.dense_cublas import training_profile as tp

    p4k = tp.settings("v2_mxfp8")["backend"]
    p16k = tp.settings("v2_mxfp8_16k")["backend"]
    psft = tp.settings("v2_mxfp8_sft")["backend"]

    assert p4k["attention_plan_limit"] == 192
    assert p4k["attention_frost_max_docs"] == 24
    for p in (p16k, psft):
        assert p["attention_plan_limit"] >= 320
        assert p["attention_frost_max_docs"] >= 48


def test_attention_cost_anchors_cover_16k_and_preserve_4k():
    from model.dense_cublas.attention_cost import anchors

    geoms_4k = [(d, s) for d in range(1, 5) for s in range(256, 4097, 256) if d * s <= 12288]
    a4k = anchors(geoms_4k)
    assert len(a4k) == 9
    assert max(s for _, s in a4k) == 4096

    geoms_16k = [(d, s) for d in range(1, 5) for s in range(256, 16385, 256) if d * s <= 16384]
    assert len(geoms_16k) == 133
    a16k = anchors(geoms_16k)
    assert len(a16k) == 9
    assert (1, 16384) in a16k and (2, 8192) in a16k and (4, 4096) in a16k


def test_native_attention_prepare_and_warm_catalog_skip_unused_cudnn_backward():
    from collections import OrderedDict
    from contextlib import contextmanager
    from model.dense_cublas.vendor_attention import NativeAttention

    built = []
    frost_plans = []

    class FakeBackend:
        attention_plan_quantum = 256
        attention_docs_per_plan = 4
        attention_plan_limit = 320
        attention_local_maxima = True
        attention_frost_backward = True
        attention_frost_min_seq = 0
        attention_frost_min_plan_seq = 0
        attention_frost_documentwise = True
        attention_frost_max_docs = 48
        attention_tune = True
        attention_cost_model = "forward"
        attention_workspace_limit_mib = 1792
        _commands = None
        main_stream = 0

        def _check(self):
            pass

        def mark(self):
            return 0

        def release_since(self, _mark):
            pass

        def synchronize(self):
            pass

        def empty(self, shape, dtype, zero=False):
            return SimpleNamespace(shape=shape, dtype=dtype, storage=0)

        def time_call(self, fn, stream, repeats=1):
            fn()
            return 0.5

    class FakeLib:
        def __init__(self):
            self.plans = []
            self._next = 1

        def plan(self, docs, maximum, h, hk, d, backward, stream, total, tune=False, workspace_limit=0):
            built.append((docs, maximum, backward))
            handle = ct.c_void_p(self._next)
            self._next += 1
            self.plans.append(handle)
            return handle, 1024

        def candidates(self, _plan):
            # Also tests empty-candidate guard (must NOT crash tuning.race([]))
            return []

        def run(self, _plan, _buffers, _work):
            pass

    class FakeFrost:
        def plan(self, docs, seq, h, hk, d):
            frost_plans.append((docs, seq))

    native = NativeAttention.__new__(NativeAttention)
    native.b = FakeBackend()
    native.lib = FakeLib()
    native.plans = OrderedDict()
    native.tuned = {}
    native.frost = FakeFrost()
    native.metrics = {
        "plan_builds": 0,
        "plan_build_seconds": 0.0,
        "plan_evictions": 0,
        "max_workspace_bytes": 0,
        "plan_tuning": [],
        "workspace_fallbacks": 0,
        "prepare_seconds": 0.0,
        "descriptor_padded_tokens": 0,
        "global_descriptor_padded_tokens": 0,
    }
    native.upload_metadata = lambda host: [SimpleNamespace(dtype="i64", storage=0) for _ in host]

    native.warm_catalog(16384, 16384, 16, 4, 96)

    # All 133 forward geometries warmed, ZERO unused cuDNN backward plans built, all 64 FROST docs=1 plans compiled
    assert "catalog_warmup" in native.metrics
    assert native.metrics["catalog_warmup"]["geometries"] == 133
    assert len(built) == 133
    assert all(not bwd for _, _, bwd in built)
    assert len(frost_plans) == 64
    assert all(docs == 1 for docs, _ in frost_plans)
    assert native.metrics["plan_evictions"] == 0
    assert native.metrics["group_cost_model"]["enabled"] is True

    # Live prepare() with 31 documents (<= 48) also builds ZERO cuDNN backward plans
    built.clear()
    seq_ids = np.repeat(np.arange(31, dtype=np.int64), 529)[:16384].reshape(1, 16384)
    native.prepare(seq_ids.shape, seq_ids, 16, 4, 96)
    assert native.context is not None
    assert all(not bwd for _, _, bwd in built)

    # If docs > attention_frost_max_docs (e.g., 50 > 48), prepare() DOES build cuDNN backward plans
    built.clear()
    seq_ids_50 = np.repeat(np.arange(50, dtype=np.int64), 328)[:16384].reshape(1, 16384)
    native.prepare(seq_ids_50.shape, seq_ids_50, 16, 4, 96)
    assert any(bwd for _, _, bwd in built)


def test_triton_attention_backward_keeps_packed_skip_at_16k_and_reuses_doc_ends():
    from model.dense_triton.ops import DenseOps

    launches = []

    class FakeBackend:
        def empty(self, shape, dtype):
            return SimpleNamespace(shape=shape, dtype=dtype, numel=int(np.prod(shape)), owner=self)

        def launch(self, kernel, grid, args, **options):
            launches.append((kernel.__name__, args, options))

    backend = FakeBackend()
    ops = DenseOps(backend)
    for seq in (4096, 16384, 32768):
        q = SimpleNamespace(shape=(1, seq, 16, 96), dtype="bf16", owner=backend)
        k = SimpleNamespace(shape=(1, seq, 4, 96), dtype="bf16", owner=backend)
        v = SimpleNamespace(shape=(1, seq, 4, 96), dtype="bf16", owner=backend)
        out = SimpleNamespace(shape=(1, seq, 16, 96), dtype="bf16", owner=backend)
        lse = SimpleNamespace(shape=(1, 16, seq), dtype="fp32", owner=backend)
        opts = dict(
            SEQ=seq, HQ=16, HKV=4, DIM=96, SCALE=1.0, HAS_MASK=True,
            DROPOUT=0.0, BM=32, BN=32, BD=128, PACKED=True, PACKED_SKIP=True,
        )

        # Without precomputed packed_doc_ends, ops computes it once via packed_doc_ends.
        launches.clear()
        mask = SimpleNamespace(shape=(1, seq), dtype="i64", owner=backend)
        ops.attention_backward((q, k, v, mask, out, lse, opts, 0, 0), out)
        end_launches = [(a, o) for name, a, o in launches if name == "packed_doc_ends"]
        kv_launches = [(a, o) for name, a, o in launches if name == "backward_kv"]
        q_launches = [(a, o) for name, a, o in launches if name == "backward_q"]
        assert len(end_launches) == 1 and end_launches[0][1]["SEQ"] == seq
        assert len(kv_launches) == 1 and kv_launches[0][1]["PACKED_SKIP"] is True
        assert kv_launches[0][0][4] is end_launches[0][0][1]
        assert kv_launches[0][0][4].dtype == "i32"
        assert len(q_launches) == 1 and q_launches[0][1]["PACKED_SKIP"] is True

        # With precomputed packed_doc_ends attached by packing.metadata(), zero extra launches.
        launches.clear()
        precomputed = SimpleNamespace(shape=(1, seq), dtype="i32", numel=seq, owner=backend)
        mask.packed_doc_ends = precomputed
        ops.attention_backward((q, k, v, mask, out, lse, opts, 0, 0), out)
        assert not [name for name, _, _ in launches if name == "packed_doc_ends"]
        kv_launches = [(a, o) for name, a, o in launches if name == "backward_kv"]
        assert len(kv_launches) == 1 and kv_launches[0][1]["PACKED_SKIP"] is True
        assert kv_launches[0][0][4] is precomputed

        # Explicit PACKED_SKIP=False never runs packed_doc_ends.
        launches.clear()
        ops.attention_backward((q, k, v, mask, out, lse, opts | {"PACKED_SKIP": False}, 0, 0), out)
        assert not [name for name, _, _ in launches if name == "packed_doc_ends"]
        kv_launches = [(a, o) for name, a, o in launches if name == "backward_kv"]
        assert len(kv_launches) == 1 and kv_launches[0][1]["PACKED_SKIP"] is False


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="compile_kernel requires JIT mode, not TRITON_INTERPRET=1",
)
def test_triton_attention_backward_kv_compiles_for_sm120_at_16k():
    pytest.importorskip("triton")
    from model.dense_triton import attention as attn
    from model.dense_triton.runtime import compile_kernel

    k_ends = compile_kernel(attn.packed_doc_ends, ["i64", "i32"], {"SEQ": 16384, "BLOCK": 256}, arch=120)
    k_kv = compile_kernel(
        attn.backward_kv,
        ["bf16", "bf16", "bf16", "i64", "i32", "fp32", "fp32", "bf16", "bf16", "bf16", "scalar:i32", "scalar:i64"],
        dict(
            BM=32, BN=32, DROPOUT=0.0, SEQ=16384, HQ=16, HKV=4, DIM=96, SCALE=96 ** -0.5,
            HAS_MASK=True, BD=128, PACKED=True, PACKED_SKIP=True, PRECOMPUTED_DELTA=True, SPLIT_GROUP=False,
        ),
        arch=120,
    )
    for compiled in (k_ends, k_kv):
        meta = compiled.metadata
        assert meta.global_scratch_size == 0
        assert meta.num_ctas == 1
        assert not meta.launch_cooperative_grid
        assert not meta.tensordesc_meta
        assert not meta.launch_pdl


def test_train_cublas_explicit_wd_grad_clip_and_v3_configs_have_empty_early_exit():
    from model.model_instinct import InstinctConfig
    from trainer.train_cublas import parser

    a_default = parser().parse_args([])
    explicit_default = set(getattr(a_default, "_explicit_args", ()))
    assert "weight_decay" not in explicit_default and "grad_clip" not in explicit_default

    a_explicit = parser().parse_args(["--weight_decay", "0.05", "--grad_clip", "0.5"])
    explicit_set = set(getattr(a_explicit, "_explicit_args", ()))
    assert {"weight_decay", "grad_clip"} <= explicit_set
    assert a_explicit.weight_decay == pytest.approx(0.05)
    assert a_explicit.grad_clip == pytest.approx(0.5)

    for rel in ("trainer/config_instinct_v3.json", "trainer/config_instinct_v3_16k.json"):
        raw = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert raw.get("early_exit_layers") == []
        cfg = InstinctConfig(**raw)
        assert cfg.early_exit_layers == []


def test_build_optimizer_protects_norms_and_embeddings_and_checkpoint_preserves_bf16(tmp_path):
    from model.model_instinct import InstinctConfig, InstinctForCausalLM
    from trainer.trainer_utils import CombinedOptimizer, _write_checkpoint, build_optimizer

    cfg = InstinctConfig(
        hidden_size=64, num_hidden_layers=1, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=256, max_position_embeddings=128, early_exit_layers=[],
    )
    model = InstinctForCausalLM(cfg).float()

    # Muon companion AdamW must have wd=0.0 and betas=(0.9, 0.95)
    opt_muon = build_optimizer(model.named_parameters(), lr=1e-4, optimizer="muon")
    assert isinstance(opt_muon, CombinedOptimizer)
    adamw = opt_muon.optimizers[1]
    assert adamw.param_groups[0]["weight_decay"] == 0.0
    assert tuple(adamw.param_groups[0]["betas"]) == (0.9, 0.95)

    # Named AdamW must put norms & embeddings in wd=0.0 group
    opt_adamw = build_optimizer(model.named_parameters(), lr=1e-4, optimizer="adamw", weight_decay=0.1)
    assert len(opt_adamw.param_groups) == 2
    no_decay_ids = {id(p) for p in opt_adamw.param_groups[1]["params"]}
    assert opt_adamw.param_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert opt_adamw.param_groups[1]["weight_decay"] == 0.0
    assert id(model.model.embed_tokens.weight) in no_decay_ids
    assert id(model.model.norm.weight) in no_decay_ids
    assert id(model.model.layers[0].self_attn.q_norm.weight) in no_decay_ids
    assert id(model.model.layers[0].self_attn.q_proj.weight) not in no_decay_ids

    # _write_checkpoint preserves BF16 when snapshot contains BF16 weights
    model.model.layers[0].self_attn.q_proj.weight.data = model.model.layers[0].self_attn.q_proj.weight.data.to(torch.bfloat16)
    base = str(tmp_path / "ckpt_bf16")
    out_pth = str(tmp_path / "out_bf16.pth")
    snapshot = {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": {},
        "epoch": 0,
        "step": 1,
        "config": cfg.to_dict(),
    }
    _write_checkpoint(base, snapshot, output_path=out_pth)
    loaded_out = torch.load(out_pth, map_location="cpu", weights_only=True)
    assert all(t.dtype == torch.bfloat16 for t in loaded_out.values() if t.is_floating_point())


def test_convert_model_v3_export_sets_special_ids_preserves_bf16_and_eval_llm_routes_hf_dir(tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import eval_llm
    from model.model_instinct import InstinctConfig, InstinctForCausalLM
    from scripts.convert_model import convert_torch2transformers

    cfg = InstinctConfig(
        hidden_size=64, num_hidden_layers=1, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=24576, max_position_embeddings=16384, rope_theta=1000000.0,
        tie_word_embeddings=True, early_exit_layers=[],
    )
    model = InstinctForCausalLM(cfg).to(torch.bfloat16)
    pth = tmp_path / "v3_tiny.pth"
    sidecar = tmp_path / "v3_tiny.json"
    torch.save(model.state_dict(), pth)
    sidecar.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    # Directory name intentionally includes "model" to test eval_llm routing fix
    hf_dir = tmp_path / "exported_v3_model"
    convert_torch2transformers(str(pth), str(hf_dir))

    reloaded = AutoModelForCausalLM.from_pretrained(str(hf_dir))
    assert reloaded.config.vocab_size == 24576
    assert reloaded.config.head_dim == 16
    assert reloaded.config.max_position_embeddings == 16384
    assert reloaded.config.bos_token_id == 1
    assert reloaded.config.eos_token_id == 2
    assert reloaded.config.pad_token_id == 0
    assert next(reloaded.parameters()).dtype == torch.bfloat16

    tok_orig = AutoTokenizer.from_pretrained(str(ROOT / "model_v3"))
    tok_reloaded = AutoTokenizer.from_pretrained(str(hf_dir))
    assert len(tok_reloaded.all_special_tokens) == len(tok_orig.all_special_tokens)

    # eval_llm must classify HF directory with "model" in name as HF, not raw .pth
    assert eval_llm._is_hf_model_dir(str(hf_dir)) is True
    assert eval_llm._is_hf_model_dir(str(ROOT / "model_v3")) is False
    args_hf = SimpleNamespace(load_from=str(hf_dir), checkpoint_path=None, weight="pretrain", prompt_style="auto")
    assert eval_llm.resolve_auto_prompt_style(args_hf) == "chat"


def test_rlvr_save_checkpoint_preserves_fp32_norms_and_writes_sidecar(tmp_path):
    from model.model_instinct import InstinctConfig, InstinctForCausalLM
    from trainer.train_code_rlvr import _load_state_dict_checked, save_checkpoint

    cfg = InstinctConfig(
        hidden_size=64, num_hidden_layers=1, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=256, max_position_embeddings=256, early_exit_layers=[],
    )
    model = InstinctForCausalLM(cfg).float()
    model.model.layers[0].self_attn.q_proj.weight.data = model.model.layers[0].self_attn.q_proj.weight.data.to(torch.bfloat16)
    exact_norm = torch.linspace(0.5000123, 1.4999876, 64, dtype=torch.float32)
    model.model.norm.weight.data.copy_(exact_norm)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    save_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "checkpoints"
    save_checkpoint(model, opt, 5, save_dir, ckpt_dir, "rlvr_test", tmp_path / "cfg.json", {"val": 0.5})

    resume = torch.load(ckpt_dir / "rlvr_test_resume.pth", map_location="cpu", weights_only=False)
    assert resume["model"]["model.norm.weight"].dtype == torch.float32
    assert torch.equal(resume["model"]["model.norm.weight"], exact_norm)
    assert resume["model"]["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16

    weights = torch.load(save_dir / "rlvr_test_step00005.pth", map_location="cpu", weights_only=True)
    assert weights["model.norm.weight"].dtype == torch.bfloat16
    sidecar = save_dir / "rlvr_test_step00005.json"
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text(encoding="utf-8"))["use_grad_checkpoint"] == 0

    bad_sd = dict(weights)
    bad_sd.pop("model.norm.weight")
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        _load_state_dict_checked(model, bad_sd, source="bad.pth")

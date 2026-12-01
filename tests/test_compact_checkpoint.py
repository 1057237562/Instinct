"""Tests for lossless compact native checkpoints (zero-grad omission + 2-byte BF16 storage)."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from model.dense_cublas import checkpoint
from model.dense_cublas.autograd import Engine
from model.dense_cublas.model import Model
from model.dense_cublas.optim import Optimizer


SMALL_CFG = dict(
    hidden_size=16,
    num_hidden_layers=2,
    intermediate_size=32,
    vocab_size=24,
    head_dim=8,
    num_attention_heads=2,
    num_key_value_heads=1,
    max_position_embeddings=16,
    flash_attn=False,
)

INTERPRET = os.environ.get('TRITON_INTERPRET') == '1'
REQUIRES_NATIVE_BACKEND = pytest.mark.skipif(
    not INTERPRET and not torch.cuda.is_available(),
    reason='requires CUDA TrainingBackend or TRITON_INTERPRET=1',
)


@contextmanager
def _native_backend():
    """Yield a backend with integer pointer storage (TrainingBackend on CUDA, ReusingBackend on CPU)."""
    if not INTERPRET and torch.cuda.is_available():
        from model.dense_cublas.memory import TrainingBackend
        with TrainingBackend() as backend:
            yield backend
    else:
        from tests.test_native_optimization import ReusingBackend
        yield ReusingBackend()


def _build_muon_setup(backend, seed: int = 42, *, cfg=SMALL_CFG):
    e = Engine(backend, seed=seed)
    m = Model(e, cfg, param_dtype='bf16', activation_dtype='bf16', muon_mantissa=True, seed=seed)
    opt = Optimizer(
        e,
        m.parameters(),
        kind='muon',
        lr=1e-3,
        weight_decay=0.1,
        muon_mantissa=True,
        muon_momentum_dtype='bf16',
        muon_workspace_mb=1,
    )
    return e, m, opt


def _assert_all_state_equal(m_a, opt_a, m_b, opt_b):
    for name, p_a in m_a.params.items():
        p_b = m_b.params[name]
        np.testing.assert_array_equal(m_a.e.numpy(p_a), m_b.e.numpy(p_b), err_msg=f'param {name}')
    assert {p.name for p in opt_a.present} == {p.name for p in opt_b.present}
    for p_a, p_b in zip(opt_a.parameters, opt_b.parameters):
        assert p_a.name == p_b.name
        st_a, st_b = opt_a.state[p_a], opt_b.state[p_b]
        assert st_a['step'] == st_b['step']
        for k in st_a:
            if k == 'step':
                continue
            va, vb = st_a[k], st_b[k]
            arr_a = va if isinstance(va, np.ndarray) else opt_a.e.numpy(va)
            arr_b = vb if isinstance(vb, np.ndarray) else opt_b.e.numpy(vb)
            np.testing.assert_array_equal(arr_a, arr_b, err_msg=f'state {p_a.name}/{k}')
        np.testing.assert_array_equal(
            opt_a.e.numpy(opt_a.gradients[p_a]),
            opt_b.e.numpy(opt_b.gradients[p_b]),
            err_msg=f'grad {p_a.name}',
        )


@REQUIRES_NATIVE_BACKEND
@pytest.mark.parametrize('mid_accumulation', [False, True])
def test_compact_checkpoint_bitwise_parity_and_next_step(tmp_path: Path, mid_accumulation: bool):
    """Bitwise parity of weights, mantissa, bf16 momentum, AdamW m/v, gradients, and next-step loss/updates."""
    ids = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.int64)
    targets = np.array([[2, 3, 4, 5, 6, 7]], dtype=np.int64)
    ckpt_path = tmp_path / ('mid_accum.npz' if mid_accumulation else 'post_step.npz')

    with _native_backend() as backend:
        e, m, opt = _build_muon_setup(backend, seed=7)
        # First step so momentum, mantissa, and AdamW m/v are populated
        opt.backward(m(ids, targets).loss)
        opt.step()
        assert len(opt.present) == 0

        if mid_accumulation:
            opt.backward(m(ids, targets).loss)
            assert len(opt.present) > 0

        rng = np.random.default_rng(123)
        progress = dict(epoch=0, steps=1, cursor=6)
        checkpoint.save(ckpt_path, m, opt, progress, rng)

        # Verify mid-accumulation keeps present gradients in compact bf16/fp32 form
        with np.load(ckpt_path, allow_pickle=False) as z:
            grad_keys = [k for k in z.files if k.startswith('gradient/')]
            meta = json.loads(str(z['__metadata__']))
            if mid_accumulation:
                assert len(grad_keys) == len(opt.present)
                bf16_keys = set(meta.get('bf16_keys', ()))
                for p in opt.present:
                    gkey = f'gradient/model/{p.name}'
                    if opt.gradients[p].dtype == 'bf16':
                        assert z[gkey].dtype == np.uint16 and gkey in bf16_keys
                    else:
                        assert z[gkey].dtype == np.float32 and gkey not in bf16_keys
            else:
                assert grad_keys == []

        # Reload into a second model/optimizer with different initial seed
        e2, m2, opt2 = _build_muon_setup(backend, seed=999)
        rng2 = np.random.default_rng(999)
        restored = checkpoint.load(ckpt_path, m2, opt2, rng2)
        assert restored == progress
        _assert_all_state_equal(m, opt, m2, opt2)

        # Next backward + step must produce bitwise-identical loss and updated weights/state
        loss1 = m(ids, targets).loss
        loss2 = m2(ids, targets).loss
        np.testing.assert_array_equal(e.numpy(loss1), e2.numpy(loss2))
        opt.backward(loss1)
        opt2.backward(loss2)
        opt.step()
        opt2.step()
        _assert_all_state_equal(m, opt, m2, opt2)


@REQUIRES_NATIVE_BACKEND
def test_compact_checkpoint_size_and_layout(tmp_path: Path):
    """Post-step checkpoints omit gradient/*, store bf16 weights/momentum as uint16 in bf16_keys, and shrink bytes."""
    ids = np.array([[1, 4, 7, 2]], dtype=np.int64)
    targets = np.array([[4, 7, 2, 3]], dtype=np.int64)

    with _native_backend() as backend:
        _, m, opt = _build_muon_setup(backend, seed=11)
        opt.backward(m(ids, targets).loss)
        opt.step()
        assert len(opt.present) == 0

        arrays = checkpoint.snapshot(m, opt, {'steps': 1})
        meta = json.loads(str(arrays['__metadata__']))
        bf16_keys = set(meta.get('bf16_keys', ()))

        # 1. Zero gradients omitted completely after step
        assert [k for k in arrays if k.startswith('gradient/')] == []

        # 2. BF16 hidden weights and BF16 momentum stored as 2-byte uint16 and listed in bf16_keys
        bf16_param_keys = [f'model/{name}' for name, p in m.params.items() if p.dtype == 'bf16']
        fp32_param_keys = [f'model/{name}' for name, p in m.params.items() if p.dtype == 'fp32']
        assert len(bf16_param_keys) > 0 and len(fp32_param_keys) > 0
        for k in bf16_param_keys:
            assert arrays[k].dtype == np.uint16
            assert k in bf16_keys
        for k in fp32_param_keys:
            assert arrays[k].dtype == np.float32
            assert k not in bf16_keys

        # Momentum is bf16 -> uint16 in bf16_keys; mantissa is raw u16 -> uint16 NOT in bf16_keys
        mom_keys = [k for k in arrays if k.endswith('/momentum')]
        mant_keys = [k for k in arrays if k.endswith('/mantissa')]
        assert len(mom_keys) > 0 and len(mant_keys) > 0
        for k in mom_keys:
            assert arrays[k].dtype == np.uint16
            assert k in bf16_keys
        for k in mant_keys:
            assert arrays[k].dtype == np.uint16
            assert k not in bf16_keys

        # 3. Verify substantial byte reduction vs legacy all-FP32 + all-gradients snapshot
        compact_bytes = sum(a.nbytes for k, a in arrays.items() if k != '__metadata__')
        legacy_bytes = 0
        for _, p in m.params.items():
            legacy_bytes += p.size * 4
        for p, st in opt.state.items():
            for name, v in st.items():
                if name == 'step':
                    continue
                legacy_bytes += v.size * (2 if (not isinstance(v, np.ndarray) and v.dtype == 'u16') else 4)
            legacy_bytes += opt.gradients[p].size * 4
        assert compact_bytes < legacy_bytes * 0.65

        # 4. Standalone weights via _write_training keep only their matching bf16_keys subset
        resume_p = tmp_path / 'resume.npz'
        weights_p = tmp_path / 'weights.npz'
        with checkpoint.AsyncCheckpointer(enabled=False) as saver:
            saver.save_training(resume_p, m, opt, {'steps': 1}, np.random.default_rng(1), weights=weights_p)
        w_meta = checkpoint.metadata(weights_p)
        assert set(w_meta['bf16_keys']) == set(bf16_param_keys)

        _, m_inf, _ = _build_muon_setup(backend, seed=55)
        checkpoint.load(weights_p, m_inf)
        for name, p in m.params.items():
            np.testing.assert_array_equal(m_inf.e.numpy(m_inf.params[name]), m.e.numpy(p))


@REQUIRES_NATIVE_BACKEND
def test_dirty_optimizer_gradients_zeroed_when_omitted(tmp_path: Path):
    """Loading a post-step checkpoint (no gradient/* keys) into a dirty optimizer zeros all gradients."""
    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    targets = np.array([[2, 3, 4, 5]], dtype=np.int64)
    path = tmp_path / 'clean.npz'

    with _native_backend() as backend:
        _, m, opt = _build_muon_setup(backend, seed=3)
        opt.backward(m(ids, targets).loss)
        opt.step()
        assert len(opt.present) == 0
        checkpoint.save(path, m, opt, {'steps': 1})

        # Prepare destination optimizer with non-zero garbage gradients
        _, m_dirty, opt_dirty = _build_muon_setup(backend, seed=99)
        for p in opt_dirty.parameters:
            g = opt_dirty.gradients[p]
            m_dirty.e.copy(g, m_dirty.e.full(g.shape, 3.5, g.dtype))
            assert np.all(m_dirty.e.numpy(g) != 0)
        opt_dirty.present = set(opt_dirty.parameters)

        checkpoint.load(path, m_dirty, opt_dirty)
        assert len(opt_dirty.present) == 0
        for p in opt_dirty.parameters:
            np.testing.assert_array_equal(
                m_dirty.e.numpy(opt_dirty.gradients[p]),
                np.zeros(p.shape, dtype=np.float32),
                err_msg=f'dirty gradient not zeroed for {p.name}',
            )


@REQUIRES_NATIVE_BACKEND
def test_legacy_all_fp32_checkpoint_backward_compatibility(tmp_path: Path):
    """A legacy all-FP32 .npz without bf16_keys and with all gradient/* keys loads cleanly."""
    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    targets = np.array([[2, 3, 4, 5]], dtype=np.int64)
    legacy_path = tmp_path / 'legacy.npz'

    with _native_backend() as backend:
        e, m, opt = _build_muon_setup(backend, seed=21)
        opt.backward(m(ids, targets).loss)
        opt.step()

        legacy_arrays = {}
        meta = dict(
            format='instinct-cublas-v1',
            config=m.config,
            progress={'steps': 5},
            engine_rng={'seed': e.seed, 'counter': e.counter},
            rng=None,
            precision=dict(param_dtype=m.param_dtype, activation_dtype=m.activation_dtype, kv_cache_dtype=m.kv_cache_dtype),
            fp8=e.ops.fp8,
            fp8_filter=e.fp8_filter,
            optimizers={},
        )
        for name, p in m.params.items():
            legacy_arrays[f'model/{name}'] = e.numpy(p).astype(np.float32)
        info = opt.metadata()
        info['steps'] = {p.name: st['step'] for p, st in opt.state.items()}
        info['present'] = []
        for p, st in opt.state.items():
            for name, value in st.items():
                if name == 'step':
                    continue
                dtype = np.uint16 if (not isinstance(value, np.ndarray) and value.dtype == 'u16') else np.float32
                legacy_arrays[f'optimizer/model/{p.name}/{name}'] = e.numpy(value).astype(dtype)
            legacy_arrays[f'gradient/model/{p.name}'] = e.numpy(opt.gradients[p]).astype(np.float32)
        meta['optimizers']['model'] = info
        legacy_arrays['__metadata__'] = np.asarray(json.dumps(meta))
        checkpoint.write(legacy_path, legacy_arrays)

        _, m2, opt2 = _build_muon_setup(backend, seed=77)
        progress = checkpoint.load(legacy_path, m2, opt2)
        assert progress == {'steps': 5}
        _assert_all_state_equal(m, opt, m2, opt2)


def test_snapshot_synchronizes_once_and_preserves_direct_dtoh_bytes():
    """snapshot() must sync each CUDA backend once and preserve bf16/u16/fp32 bytes."""
    import ctypes as ct
    from types import SimpleNamespace

    class FakeTensor:
        def __init__(self, arr, dtype):
            self._buf = np.ascontiguousarray(arr)
            self.shape = self._buf.shape
            self.numel = self._buf.size
            self.dtype = dtype
            self.storage = self._buf.ctypes.data

    class FakeCudaBackend:
        def __init__(self):
            self.sync_calls = 0
            self.check_context_calls = 0
            self.dtoh_calls = 0
            self._context = None  # skip cuMemHostAlloc on CPU test

        def synchronize(self):
            self.sync_calls += 1

        def _check_tensor(self, tensor, *, check_context=True):
            if check_context:
                self.check_context_calls += 1

        def _dtoh(self, dst_addr, src_addr, nbytes):
            self.dtoh_calls += 1
            ct.memmove(dst_addr, src_addr, nbytes)

    backend = FakeCudaBackend()
    engine = SimpleNamespace(backend=backend, seed=42, counter=0, ops=SimpleNamespace(fp8=True), fp8_filter='auto')
    bf16_raw = np.array([[0x3F80, 0x4000], [0xC040, 0x3E80]], dtype=np.uint16)
    u16_raw = np.array([[123, 456], [789, 1024]], dtype=np.uint16)
    fp32_raw = np.array([1.25, -2.5, 3.75], dtype=np.float32)

    class FakeParam:
        def __init__(self, data, name):
            self.data = data
            self.name = name

    p_bf16 = FakeParam(FakeTensor(bf16_raw, 'bf16'), 'w_bf16')
    p_fp32 = FakeParam(FakeTensor(fp32_raw, 'fp32'), 'w_fp32')
    m_mom = SimpleNamespace(data=FakeTensor(bf16_raw ^ np.uint16(1), 'bf16'))
    m_man = SimpleNamespace(data=FakeTensor(u16_raw, 'u16'))

    model = SimpleNamespace(
        e=engine, config={'hidden_size': 2}, param_dtype='bf16', activation_dtype='bf16',
        kv_cache_dtype='fp32', params={'w_bf16': p_bf16, 'w_fp32': p_fp32},
    )
    opt = SimpleNamespace(
        e=engine, present=set(), gradients={},
        state={p_bf16: {'step': 1, 'momentum': m_mom, 'mantissa': m_man}},
        metadata=lambda: {'kind': 'muon', 'muon_mantissa': True, 'muon_momentum_dtype': 'bf16'},
    )

    slab_holder = [None]
    arrays = checkpoint.snapshot(model, opt, {'steps': 8}, _slab_holder=slab_holder)
    assert backend.sync_calls == 1
    assert backend.check_context_calls == 0
    assert backend.dtoh_calls == 4
    assert slab_holder[0] is not None
    np.testing.assert_array_equal(arrays['model/w_bf16'], bf16_raw)
    np.testing.assert_array_equal(arrays['model/w_fp32'], fp32_raw)
    np.testing.assert_array_equal(arrays['optimizer/model/w_bf16/momentum'], bf16_raw ^ np.uint16(1))
    np.testing.assert_array_equal(arrays['optimizer/model/w_bf16/mantissa'], u16_raw)
    meta = json.loads(str(arrays['__metadata__']))
    assert meta['bf16_keys'] == ['model/w_bf16', 'optimizer/model/w_bf16/momentum']
    assert [k for k in arrays if k.startswith('gradient/')] == []


"""Tests for opt-in CPU embedding optimizer & master-weight offloading (--embed_cpu_offload)."""
import os
import datasets  # Windows DLL ordering.
import numpy as np
import pytest

from model.dense_cublas import checkpoint
from model.dense_cublas.autograd import Engine
from model.dense_cublas.model import Model
from model.dense_cublas.optim import Optimizer, _fp32_to_bf16_u16
from trainer.train_cublas import parser as cublas_parser


SMALL_CONFIG = dict(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    vocab_size=64,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=32,
    flash_attn=False,
    tie_word_embeddings=True,
    dropout=0.0,
)


def _bf16_round(x):
    u16 = _fp32_to_bf16_u16(x)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def test_cli_flag_embed_cpu_offload_default_and_opt_in():
    p = cublas_parser()
    assert p.parse_args([]).embed_cpu_offload is False
    assert p.parse_args(['--embed_cpu_offload']).embed_cpu_offload is True


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='CPU interpreter only')
@pytest.mark.parametrize('tie_word_embeddings', [True, False])
@pytest.mark.parametrize('kind,param_dtype,activation_dtype,muon_mantissa', [
    ('adamw', 'fp32', 'bf16', False),
    ('adamw', 'bf16', 'bf16', False),
    ('muon', 'bf16', 'bf16', True),
])
def test_embed_cpu_offload_dtypes_and_host_buffers_cpu(
    tie_word_embeddings, kind, param_dtype, activation_dtype, muon_mantissa
):
    from tests.test_cublas_training import HostBackend

    cfg = SMALL_CONFIG | {'tie_word_embeddings': tie_word_embeddings}
    backend = HostBackend()
    e = Engine(backend)
    model = Model(
        e, cfg, param_dtype=param_dtype, activation_dtype=activation_dtype,
        seed=7, muon_mantissa=muon_mantissa, embed_cpu_offload=True,
    )
    opt = Optimizer(
        e, model.parameters(), kind=kind, lr=1e-3, weight_decay=0.01,
        muon_mantissa=muon_mantissa, embed_cpu_offload=True,
    )

    embed = model.params['model.embed_tokens.weight']
    expected_offload = {embed}
    if not tie_word_embeddings:
        expected_offload.add(model.params['lm_head.weight'])
    assert opt.cpu_offload == expected_offload

    for p in expected_offload:
        assert p.dtype == 'bf16'
        assert opt.gradients[p].dtype == 'bf16'
        state = opt.state[p]
        for key in ('master', 'm', 'v'):
            assert isinstance(state[key], np.ndarray)
            assert state[key].dtype == np.float32
            assert state[key].shape == p.shape

    for name, p in model.params.items():
        if len(p.shape) < 2:
            assert p.dtype == 'fp32', f'1D param {name} should stay fp32'
            assert p not in opt.cpu_offload
            assert not isinstance(opt.state[p]['m'], np.ndarray)

    # Disabled mode leaves behavior unchanged.
    backend_off = HostBackend()
    e_off = Engine(backend_off)
    model_off = Model(
        e_off, cfg, param_dtype=param_dtype, activation_dtype=activation_dtype,
        seed=7, muon_mantissa=muon_mantissa, embed_cpu_offload=False,
    )
    opt_off = Optimizer(
        e_off, model_off.parameters(), kind=kind, lr=1e-3, weight_decay=0.01,
        muon_mantissa=muon_mantissa, embed_cpu_offload=False,
    )
    assert opt_off.cpu_offload == set()
    embed_off = model_off.params['model.embed_tokens.weight']
    expected_embed_dtype = 'fp32' if muon_mantissa else param_dtype
    assert embed_off.dtype == expected_embed_dtype
    assert 'master' not in opt_off.state[embed_off]
    assert not isinstance(opt_off.state[embed_off]['m'], np.ndarray)


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='CPU interpreter only')
def test_embed_cpu_offload_adamw_parity_and_multitensor_cpu():
    from tests.test_native_optimization import ReusingBackend

    rng = np.random.default_rng(101)
    init_embed = _bf16_round(rng.normal(0.0, 0.2, (32, 16)).astype(np.float32))
    init_hidden = rng.normal(0.0, 0.2, (16, 16)).astype(np.float32)
    init_norm = np.ones((16,), dtype=np.float32)

    # Reference: GPU FP32 AdamW (embed_cpu_offload=False)
    b_ref = ReusingBackend()
    e_ref = Engine(b_ref)
    p_ref = [
        e_ref.array(init_embed, 'fp32', True, 'model.embed_tokens.weight'),
        e_ref.array(init_hidden, 'fp32', True, 'model.layers.0.mlp.down_proj.weight'),
        e_ref.array(init_norm, 'fp32', True, 'model.norm.weight'),
    ]
    opt_ref = Optimizer(e_ref, p_ref, kind='adamw', lr=2e-3, weight_decay=0.05, grad_clip=0.5, embed_cpu_offload=False)

    # Offloaded: BF16 GPU embed + FP32 CPU master/m/v (embed_cpu_offload=True)
    b_off = ReusingBackend()
    e_off = Engine(b_off)
    p_off = [
        e_off.array(init_embed, 'bf16', True, 'model.embed_tokens.weight'),
        e_off.array(init_hidden, 'fp32', True, 'model.layers.0.mlp.down_proj.weight'),
        e_off.array(init_norm, 'fp32', True, 'model.norm.weight'),
    ]
    p_off[0].data.quant_scale_valid = True
    opt_off = Optimizer(e_off, p_off, kind='adamw', lr=2e-3, weight_decay=0.05, grad_clip=0.5, embed_cpu_offload=True)

    assert opt_off.multi_tensor is not None
    assert p_off[0] not in opt_off.multi_tensor.gpu_params
    assert p_off[0] in opt_off.multi_tensor.offload_params
    assert opt_off.multi_tensor.gpu_params == p_off[1:]

    for step_idx in range(4):
        for accum_idx in range(2):
            # Use BF16-exact gradients for the embedding so BF16 accumulator matches FP32 reference tightly.
            g_emb = _bf16_round(rng.normal(0.0, 0.05, (32, 16)).astype(np.float32))
            g_hid = rng.normal(0.0, 0.05, (16, 16)).astype(np.float32)
            g_nrm = rng.normal(0.0, 0.05, (16,)).astype(np.float32)
            opt_ref.accumulate({p_ref[0]: e_ref.array(g_emb).data, p_ref[1]: e_ref.array(g_hid).data, p_ref[2]: e_ref.array(g_nrm).data})
            opt_off.accumulate({p_off[0]: e_off.array(g_emb).data, p_off[1]: e_off.array(g_hid).data, p_off[2]: e_off.array(g_nrm).data})

        p_off[0].data.quant_scale_valid = True
        r_ref = opt_ref.step()
        r_off = opt_off.step()
        assert r_ref['updated'] and r_off['updated']
        assert p_off[0].data.quant_scale_valid is False
        assert np.all(e_off.numpy(opt_off.gradients[p_off[0]]) == 0.0)
        np.testing.assert_allclose(r_off['grad_norm'], r_ref['grad_norm'], rtol=3e-3, atol=1e-4)

        np.testing.assert_allclose(opt_off.state[p_off[0]]['master'], e_ref.numpy(p_ref[0]), rtol=5e-3, atol=5e-4)
        np.testing.assert_allclose(e_off.numpy(p_off[0]), _bf16_round(opt_off.state[p_off[0]]['master']), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(opt_off.state[p_off[0]]['m'], e_ref.numpy(opt_ref.state[p_ref[0]]['m']), rtol=5e-3, atol=5e-4)
        np.testing.assert_allclose(opt_off.state[p_off[0]]['v'], e_ref.numpy(opt_ref.state[p_ref[0]]['v']), rtol=5e-3, atol=5e-4)
        np.testing.assert_allclose(e_off.numpy(p_off[1]), e_ref.numpy(p_ref[1]), rtol=3e-3, atol=1e-4)
        np.testing.assert_allclose(e_off.numpy(p_off[2]), e_ref.numpy(p_ref[2]), rtol=3e-3, atol=1e-4)


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='CPU interpreter only')
def test_embed_cpu_offload_prevents_bf16_ulp_underflow_cpu():
    from tests.test_cublas_training import HostBackend

    # At value 1.0, BF16 ULP is 2^-7 = 0.0078125 (half-ULP ~0.0039).
    # With lr=1e-4 per step, naive BF16 weights would freeze at 1.0 forever.
    init = np.ones((16, 8), dtype=np.float32)
    grad = np.ones((16, 8), dtype=np.float32) * 0.5

    b_ref = HostBackend()
    e_ref = Engine(b_ref)
    p_ref = e_ref.array(init, 'fp32', True, 'model.embed_tokens.weight')
    opt_ref = Optimizer(e_ref, [p_ref], kind='adamw', lr=1e-4, weight_decay=0.0, grad_clip=0.0, embed_cpu_offload=False)

    b_off = HostBackend()
    e_off = Engine(b_off)
    p_off = e_off.array(init, 'bf16', True, 'model.embed_tokens.weight')
    opt_off = Optimizer(e_off, [p_off], kind='adamw', lr=1e-4, weight_decay=0.0, grad_clip=0.0, embed_cpu_offload=True)

    for _ in range(60):
        opt_ref.accumulate({p_ref: e_ref.array(grad).data})
        opt_off.accumulate({p_off: e_off.array(grad).data})
        opt_ref.step()
        opt_off.step()

    # Master drifted by ~0.006 (> half-ULP of 1.0), so GPU BF16 weight moved below 1.0!
    master = opt_off.state[p_off]['master']
    expected = e_ref.numpy(p_ref)
    np.testing.assert_allclose(master, expected, rtol=1e-5, atol=1e-6)
    gpu_val = e_off.numpy(p_off)
    assert np.all(gpu_val < 1.0), f'expected BF16 weight to advance past ULP threshold, got {gpu_val[0, 0]}'
    np.testing.assert_array_equal(gpu_val, _bf16_round(master))


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='CPU interpreter only')
def test_embed_cpu_offload_muon_mantissa_and_checkpoint_toggle_cpu(tmp_path):
    from tests.test_native_optimization import ReusingBackend

    def make_stack(offload, kind='muon', muon_mantissa=True, param_dtype='bf16'):
        b = ReusingBackend()
        e = Engine(b)
        m = Model(
            e, SMALL_CONFIG, param_dtype=param_dtype, activation_dtype='bf16',
            seed=19, muon_mantissa=muon_mantissa, embed_cpu_offload=offload,
        )
        m.loss_chunk_size = 4
        opt = Optimizer(
            e, m.parameters(), kind=kind, lr=1e-3, weight_decay=0.01, grad_clip=1.0,
            muon_mantissa=muon_mantissa, muon_momentum_dtype='bf16' if muon_mantissa else 'fp32',
            muon_batch_size=2, embed_cpu_offload=offload,
        )
        return b, e, m, opt

    ids = np.array([[1, 5, 9, 12, 3, 7, 2, 4]], dtype=np.int64)
    labels = ids.copy()

    # 1) Run 2 steps with Muon mantissa + embed_cpu_offload=True and save checkpoint.
    _, e1, m1, opt1 = make_stack(offload=True, kind='muon', muon_mantissa=True, param_dtype='bf16')
    embed1 = m1.params['model.embed_tokens.weight']
    assert embed1.dtype == 'bf16'
    assert opt1.gradients[embed1].dtype == 'bf16'
    assert isinstance(opt1.state[embed1]['master'], np.ndarray)

    for _ in range(2):
        out = m1(ids, labels, return_logits=False)
        opt1.backward(out.loss)
        assert opt1.step()['updated']

    # Also test tiny-LR drift so master != bf16(master) before saving!
    opt1.lr = 1e-4
    for _ in range(3):
        out = m1(ids, labels, return_logits=False)
        opt1.backward(out.loss)
        assert opt1.step()['updated']

    saved_master = opt1.state[embed1]['master'].copy()
    saved_m = opt1.state[embed1]['m'].copy()
    saved_v = opt1.state[embed1]['v'].copy()
    # Ensure master actually differs from BF16 truncation so precision preservation is genuinely tested.
    assert not np.array_equal(saved_master, _bf16_round(saved_master))

    ckpt_offload = tmp_path / 'offload_resume.npz'
    checkpoint.save(ckpt_offload, m1, opt1, progress={'steps': 5})

    # 2) Round-trip: offloaded -> offloaded
    _, e2, m2, opt2 = make_stack(offload=True, kind='muon', muon_mantissa=True, param_dtype='bf16')
    progress = checkpoint.load(ckpt_offload, m2, opt2)
    assert progress['steps'] == 5
    assert opt2.embed_cpu_offload is True
    embed2 = m2.params['model.embed_tokens.weight']
    np.testing.assert_array_equal(opt2.state[embed2]['master'], saved_master)
    np.testing.assert_array_equal(opt2.state[embed2]['m'], saved_m)
    np.testing.assert_array_equal(opt2.state[embed2]['v'], saved_v)
    np.testing.assert_array_equal(e2.numpy(embed2), _bf16_round(saved_master))

    # 3) Cross-mode: offloaded -> non-offloaded (must restore full FP32 master without precision loss!)
    _, e3, m3, opt3 = make_stack(offload=False, kind='muon', muon_mantissa=True, param_dtype='bf16')
    checkpoint.load(ckpt_offload, m3, opt3)
    assert opt3.embed_cpu_offload is False
    assert opt3.cpu_offload == set()
    embed3 = m3.params['model.embed_tokens.weight']
    assert embed3.dtype == 'fp32'
    assert m3.params['lm_head.weight'] is embed3
    np.testing.assert_array_equal(e3.numpy(embed3), saved_master)
    np.testing.assert_array_equal(e3.numpy(opt3.state[embed3]['m']), saved_m)
    np.testing.assert_array_equal(e3.numpy(opt3.state[embed3]['v']), saved_v)

    # Save a non-offloaded (legacy FP32) checkpoint from m3/opt3 after one more step.
    out3 = m3(ids, labels, return_logits=False)
    opt3.backward(out3.loss)
    assert opt3.step()['updated']
    legacy_embed = e3.numpy(embed3).copy()
    legacy_m = e3.numpy(opt3.state[embed3]['m']).copy()
    legacy_v = e3.numpy(opt3.state[embed3]['v']).copy()
    ckpt_legacy = tmp_path / 'legacy_resume.npz'
    checkpoint.save(ckpt_legacy, m3, opt3, progress={'steps': 6})

    # 4) Cross-mode: legacy FP32 -> offloaded (must populate CPU master/m/v and sync BF16 GPU weight!)
    _, e4, m4, opt4 = make_stack(offload=True, kind='muon', muon_mantissa=True, param_dtype='bf16')
    progress4 = checkpoint.load(ckpt_legacy, m4, opt4)
    assert progress4['steps'] == 6
    assert opt4.embed_cpu_offload is True
    embed4 = m4.params['model.embed_tokens.weight']
    assert embed4.dtype == 'bf16'
    np.testing.assert_array_equal(opt4.state[embed4]['master'], legacy_embed)
    np.testing.assert_array_equal(opt4.state[embed4]['m'], legacy_m)
    np.testing.assert_array_equal(opt4.state[embed4]['v'], legacy_v)
    np.testing.assert_array_equal(e4.numpy(embed4), _bf16_round(legacy_embed))

    # Verify resumed offloaded model runs a clean step.
    out4 = m4(ids, labels, return_logits=False)
    opt4.backward(out4.loss)
    assert opt4.step()['updated']


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') == '1', reason='real CUDA only')
def test_embed_cpu_offload_cuda_parity_and_vram_savings(tmp_path):
    from model.dense_cublas.backend import ScheduleConfig
    from model.dense_cublas.memory import TrainingBackend

    rng = np.random.default_rng(77)
    init_embed = _bf16_round(rng.normal(0.0, 0.1, (2048, 64)).astype(np.float32))
    init_hidden = rng.normal(0.0, 0.1, (64, 64)).astype(np.float32)
    init_norm = np.ones((64,), dtype=np.float32)

    # 1) AdamW MultiTensorPlan + CPU offload parity on real CUDA
    with TrainingBackend(config=ScheduleConfig()) as b_ref, TrainingBackend(config=ScheduleConfig()) as b_off:
        e_ref, e_off = Engine(b_ref), Engine(b_off)
        p_ref = [
            e_ref.array(init_embed, 'fp32', True, 'model.embed_tokens.weight'),
            e_ref.array(init_hidden, 'fp32', True, 'model.layers.0.mlp.down_proj.weight'),
            e_ref.array(init_norm, 'fp32', True, 'model.norm.weight'),
        ]
        p_off = [
            e_off.array(init_embed, 'bf16', True, 'model.embed_tokens.weight'),
            e_off.array(init_hidden, 'fp32', True, 'model.layers.0.mlp.down_proj.weight'),
            e_off.array(init_norm, 'fp32', True, 'model.norm.weight'),
        ]
        before_allocs = len(b_off._allocations)
        opt_ref = Optimizer(e_ref, p_ref, kind='adamw', lr=1e-4, weight_decay=0.01, grad_clip=0.5, embed_cpu_offload=False)
        opt_off = Optimizer(e_off, p_off, kind='adamw', lr=1e-4, weight_decay=0.01, grad_clip=0.5, embed_cpu_offload=True)
        # Verify host CPU buffers and zero GPU optimizer state allocation for embed_tokens.
        assert isinstance(opt_off.state[p_off[0]]['master'], np.ndarray)
        assert isinstance(opt_off.state[p_off[0]]['m'], np.ndarray)
        assert isinstance(opt_off.state[p_off[0]]['v'], np.ndarray)
        assert opt_off.multi_tensor is not None
        assert p_off[0] not in opt_off.multi_tensor.gpu_params
        assert p_off[0] in opt_off.multi_tensor.offload_params
        # GPU optimizer allocations for offloaded embed must only be its BF16 gradient, not FP32 m/v.
        embed_bytes_off = sum(t.numel * (2 if t.dtype == 'bf16' else 4) for t in (p_off[0].data, opt_off.gradients[p_off[0]].data))
        embed_bytes_ref = sum(t.numel * 4 for t in (p_ref[0].data, opt_ref.gradients[p_ref[0]].data, opt_ref.state[p_ref[0]]['m'].data, opt_ref.state[p_ref[0]]['v'].data))
        assert embed_bytes_off == embed_bytes_ref // 4

        for _ in range(5):
            g_emb = _bf16_round(rng.normal(0.0, 0.05, (2048, 64)).astype(np.float32))
            g_hid = rng.normal(0.0, 0.05, (64, 64)).astype(np.float32)
            g_nrm = rng.normal(0.0, 0.05, (64,)).astype(np.float32)
            opt_ref.accumulate({p_ref[0]: e_ref.array(g_emb).data, p_ref[1]: e_ref.array(g_hid).data, p_ref[2]: e_ref.array(g_nrm).data})
            opt_off.accumulate({p_off[0]: e_off.array(g_emb).data, p_off[1]: e_off.array(g_hid).data, p_off[2]: e_off.array(g_nrm).data})
            r_ref = opt_ref.step()
            r_off = opt_off.step()
            assert r_ref['updated'] and r_off['updated']
            np.testing.assert_allclose(r_off['grad_norm'], r_ref['grad_norm'], rtol=1e-4, atol=1e-5)

        np.testing.assert_allclose(opt_off.state[p_off[0]]['master'], e_ref.numpy(p_ref[0]), rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(e_off.numpy(p_off[0]), _bf16_round(opt_off.state[p_off[0]]['master']))
        np.testing.assert_allclose(e_off.numpy(p_off[1]), e_ref.numpy(p_ref[1]), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(e_off.numpy(p_off[2]), e_ref.numpy(p_ref[2]), rtol=1e-5, atol=1e-6)

    # 2) Full Model + Muon mantissa + chunked linear_ce + checkpoint toggle on real CUDA
    with TrainingBackend(config=ScheduleConfig()) as backend:
        e = Engine(backend)
        m = Model(e, SMALL_CONFIG, param_dtype='bf16', activation_dtype='bf16', seed=31, muon_mantissa=True, embed_cpu_offload=True)
        m.loss_chunk_size = 4
        opt = Optimizer(e, m.parameters(), kind='muon', lr=5e-4, weight_decay=0.01, grad_clip=1.0,
                        muon_mantissa=True, muon_momentum_dtype='bf16', muon_batch_size=2, embed_cpu_offload=True)
        ids = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
        for _ in range(3):
            out = m(ids, ids, return_logits=False)
            opt.backward(out.loss)
            assert opt.step()['updated']
        embed = m.params['model.embed_tokens.weight']
        master_before = opt.state[embed]['master'].copy()
        ckpt = tmp_path / 'cuda_offload.npz'
        checkpoint.save(ckpt, m, opt, progress={'steps': 3})

        # Reload into non-offloaded Muon on CUDA and verify exact FP32 master restoration.
        m_no = Model(e, SMALL_CONFIG, param_dtype='bf16', activation_dtype='bf16', seed=99, muon_mantissa=True, embed_cpu_offload=False)
        m_no.loss_chunk_size = 4
        opt_no = Optimizer(e, m_no.parameters(), kind='muon', lr=5e-4, weight_decay=0.01, grad_clip=1.0,
                           muon_mantissa=True, muon_momentum_dtype='bf16', muon_batch_size=2, embed_cpu_offload=False)
        checkpoint.load(ckpt, m_no, opt_no)
        np.testing.assert_array_equal(e.numpy(m_no.params['model.embed_tokens.weight']), master_before)
        out_no = m_no(ids, ids, return_logits=False)
        opt_no.backward(out_no.loss)
        assert opt_no.step()['updated']

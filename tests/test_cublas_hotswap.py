"""CPU & Triton-interpret tests for Stage 0 ECHS (Elastic Cross-Fade Hot-Swap)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import datasets  # noqa: F401 - Windows DLL ordering before torch
import numpy as np
import pytest

from model.dense_cublas.autograd import Engine
from model.dense_cublas.hotswap import (
    HOTSWAP_VERSION,
    ElasticMixStream,
    HotSwapValidationError,
    PoolState,
    ack_file,
    atomic_write_json,
    cosine_alpha,
    request_file,
)
from model.dense_cublas.optim import Optimizer, _fp32_to_bf16_u16
from scripts.pack_xz_shards import pack_token_stream
from trainer.train_cublas import parser as cublas_parser, read_config, train

INTERPRET = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="CPU interpreter only (set TRITON_INTERPRET=1)",
)


class _FakeXZSource:
    """Deterministic in-memory stand-in for ShardedXZPretrain."""

    streaming = True
    is_xz_shards = True

    def __init__(self, name: str, num_batches: int, *, seq_len: int = 8, batch_size: int = 1, vocab_size: int = 64, tag: int = 1):
        self.name = name
        self.num_batches = int(num_batches)
        self.max_length = int(seq_len)
        self.batch_size = int(batch_size)
        self.packed_attention = True
        self.stride = max(1, self.max_length - 1)
        self.vocab_size = int(vocab_size)
        self.tag = int(tag)
        self.source = Path(f"/fake/{name}")
        self.relay_base_url = None
        self.logical_path = str(self.source)
        self.path = self.source
        self.group_end = 1
        self.prefetch_shards = 2
        self.rank = 0
        self.world_size = 1
        self.closed = False
        self.plan = {
            "format": "fake-xz",
            "tokens": self.num_batches * self.batch_size * self.max_length,
            "rows": self.num_batches,
            "shards": 1,
        }
        self.fingerprint = f"fp_{name}_{num_batches}_{seq_len}_{vocab_size}"

    def batches(self, epoch: int, cursor=None):
        start = int(cursor[1]) if cursor is not None else 0
        for idx in range(start, self.num_batches):
            val = self.tag * 1000 + idx
            ids = np.full((self.batch_size, self.max_length), val, dtype=np.int64)
            labels = ids.copy()
            segs = np.zeros_like(ids)
            after = {
                "shard_idx": 0,
                "token_offset": idx + 1,
                "group": 1 if idx + 1 >= self.num_batches else 0,
                "batch": idx + 1,
                "valid_tokens": int(ids.size),
                "useful_targets": int(ids.size - self.batch_size),
            }
            yield after, (ids, labels, segs)

    def __exit__(self, *exc):
        self.closed = True


def _bf16_round(x: np.ndarray) -> np.ndarray:
    u16 = _fp32_to_bf16_u16(x)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def test_deficit_scheduler_low_discrepancy_and_cosine_crossfade():
    src_a = _FakeXZSource("a", 200, tag=1)
    src_b = _FakeXZSource("b", 200, tag=2)
    src_c = _FakeXZSource("c", 200, tag=3)

    mix = ElasticMixStream(
        {
            "a": PoolState("a", src_a, weight=0.7),
            "b": PoolState("b", src_b, weight=0.2),
            "c": PoolState("c", src_c, weight=0.1),
        },
        prefetch_budget=6,
    )
    assert src_a.prefetch_shards == 2
    it = mix.batches(0)
    # Every 10-batch window must match (7, 2, 1) within +-1 batch (O(1) discrepancy)
    for _ in range(5):
        counts = {"a": 0, "b": 0, "c": 0}
        for _ in range(10):
            after, _ = next(it)
            counts[after["_pool_name"]] += 1
        assert abs(counts["a"] - 7) <= 1
        assert abs(counts["b"] - 2) <= 1
        assert abs(counts["c"] - 1) <= 1
    mix.__exit__(None, None, None)

    # Cosine homotopy boundary checks
    assert cosine_alpha(10, 10, 32) == pytest.approx(0.0)
    assert cosine_alpha(26, 10, 32) == pytest.approx(0.5)
    assert cosine_alpha(42, 10, 32) == pytest.approx(1.0)
    assert cosine_alpha(10, 10, 0) == pytest.approx(1.0)


def test_pushback_zero_skip_and_hard_swap_zero_leak():
    src_a = _FakeXZSource("a", 50, tag=1)
    src_b = _FakeXZSource("b", 50, tag=2)

    def factory(**kw):
        if kw.get("source") == "B":
            return src_b
        raise FileNotFoundError(kw.get("source"))

    # Case 1: Cross-fade preserves pushed-back batch with zero skipped or duplicated items
    mix = ElasticMixStream.from_single(src_a, name="main", prefetch_budget=2, source_factory=factory)
    it = mix.batches(0)
    consumed_a = []
    consumed_b = []

    b0 = next(it)
    consumed_a.append(int(b0[1][0][0, 0]))
    # Simulate DevicePrefetch having prefetched 1 batch ahead (index 1)
    lookahead = next(it)
    assert int(lookahead[1][0][0, 0]) == 1001

    tx = mix.validate_request({"op": "swap", "request_id": "s1", "source": "B", "name": "new_b", "fade_updates": 4})
    mix.push_back(lookahead)
    mix.commit_transaction(tx, update_idx=1, step=1, processed_tokens=8)

    # Walk across fade_updates=4 (updates 1..5): main must retire at update 5, and EVERY
    # consumed batch from main must be strictly consecutive with ZERO gaps/duplicates!
    for u in range(1, 10):
        mix.set_update_index(u)
        after, batch = next(it)
        val = int(batch[0][0, 0])
        if after["_pool_name"] == "main":
            consumed_a.append(val)
        else:
            consumed_b.append(val)

    assert "main" not in mix.pools
    assert src_a.closed is True
    assert consumed_a == list(range(1000, 1000 + len(consumed_a)))
    assert consumed_b == list(range(2000, 2000 + len(consumed_b)))
    assert len(consumed_a) >= 2 and len(consumed_b) >= 4

    # Case 2: Hard swap (fade_updates=0) drops lookahead batch and leaks ZERO old batches
    src_a2 = _FakeXZSource("a2", 50, tag=1)
    src_b2 = _FakeXZSource("b2", 50, tag=2)
    mix2 = ElasticMixStream.from_single(src_a2, name="main", prefetch_budget=2, source_factory=lambda **kw: src_b2)
    it2 = mix2.batches(0)
    _cur = next(it2)
    lookahead2 = next(it2)
    tx2 = mix2.validate_request({"op": "swap", "request_id": "s2", "source": "B", "name": "b2", "fade_updates": 0})
    mix2.push_back(lookahead2)
    mix2.commit_transaction(tx2, update_idx=1, step=1, processed_tokens=8)
    after_next, batch_next = next(it2)
    assert after_next["_pool_name"] == "b2"
    assert int(batch_next[0][0, 0]) == 2000
    assert src_a2.closed is True


def test_validation_rejection_preserves_live_stream_and_exhaustion_policies():
    src_a = _FakeXZSource("a", 3, tag=1)
    src_b = _FakeXZSource("b", 10, tag=2)

    def bad_factory(**kw):
        raise ValueError("manifest missing or vocab mismatch")

    mix = ElasticMixStream(
        {
            "a": PoolState("a", src_a, weight=0.5, on_exhaust="cycle"),
            "b": PoolState("b", src_b, weight=0.5, on_exhaust="retire"),
        },
        source_factory=bad_factory,
    )
    with pytest.raises(HotSwapValidationError):
        mix.validate_request({"op": "swap", "request_id": "bad1", "source": "/missing"})
    with pytest.raises(HotSwapValidationError):
        mix.validate_request({"op": "reweight", "request_id": "bad2", "weights": {"a": -1.0, "b": 1.0}})
    with pytest.raises(HotSwapValidationError):
        mix.validate_request({"op": "reweight", "request_id": "bad3", "weights": {"nope": 1.0}})
    # Live stream untouched
    assert set(mix.pools.keys()) == {"a", "b"}
    assert not src_a.closed and not src_b.closed

    # Cycling pool wraps cleanly while retire pool closes at EOF
    it = mix.batches(0)
    seen_a = []
    for _ in range(10):
        after, batch = next(it)
        if after["_pool_name"] == "a":
            seen_a.append(int(batch[0][0, 0]))
    assert seen_a[:4] == [1000, 1001, 1002, 1000]
    assert mix.pools["a"].pool_epoch >= 1
    assert mix.make_prune_callback(step=10, epoch_completed=False) is None


def test_ledger_roundtrip_bit_exact_mid_crossfade():
    sources = {}

    def make_src(name, tag):
        return _FakeXZSource(name, 40, tag=tag)

    def factory(**kw):
        src = kw["source"]
        if "a" in str(src):
            return make_src("a", 1)
        return make_src("b", 2)

    m1 = ElasticMixStream.from_single(make_src("a", 1), name="a", prefetch_budget=2, source_factory=factory)
    it1 = m1.batches(0)
    for _ in range(3):
        next(it1)
    tx = m1.validate_request({"op": "swap", "request_id": "r1", "source": "/fake/b", "name": "b", "fade_updates": 8})
    m1.commit_transaction(tx, update_idx=3, step=3, processed_tokens=24)
    # Advance partway through crossfade (updates 3..6)
    for u in range(3, 7):
        m1.set_update_index(u)
        next(it1)
    ledger = m1.to_ledger()
    assert ledger["hotswap_version"] == HOTSWAP_VERSION

    # Reconstruct m2 from ledger and compare exact remaining sequence!
    m2 = ElasticMixStream.from_ledger(
        ledger,
        seq_len=8,
        batch_size=1,
        packed_attention=True,
        cache_dir=None,
        prefetch_budget=2,
        rank=0,
        world_size=1,
        expected_vocab_size=64,
        source_factory=factory,
    )
    it2 = m2.batches(0)
    seq1, seq2 = [], []
    for u in range(7, 15):
        m1.set_update_index(u)
        m2.set_update_index(u)
        a1, b1 = next(it1)
        a2, b2 = next(it2)
        seq1.append((a1["_pool_name"], int(b1[0][0, 0])))
        seq2.append((a2["_pool_name"], int(b2[0][0, 0])))
    assert seq1 == seq2
    assert "a" not in m1.pools and "a" not in m2.pools


def test_fade_default_damp_and_deferred_auto_probe():
    src_a = _FakeXZSource("a", 50, tag=1)
    src_b = _FakeXZSource("b", 50, tag=2)
    mix = ElasticMixStream.from_single(src_a, name="a", prefetch_budget=2, source_factory=lambda **kw: src_b)

    # Empirical pruning rule: fade_updates > 0 defaults to momentum_damp=1.0 (no damping)
    tx_fade = mix.validate_request({"op": "swap", "request_id": "f1", "source": "B", "name": "b", "fade_updates": 32})
    assert tx_fade.momentum_damp == 1.0
    tx_fade.abort()

    # Hard swap / quarantine (fade_updates == 0) defaults to momentum_damp='auto'
    tx_hard = mix.validate_request({"op": "swap", "request_id": "h1", "source": "B", "name": "b", "fade_updates": 0})
    assert tx_hard.momentum_damp == "auto"
    tx_hard.abort()

    # Explicit fade_updates > 0 + momentum_damp='auto' must defer probe until alpha >= 0.25 (NOT u+1!)
    tx_exp = mix.validate_request({
        "op": "swap", "request_id": "f2", "source": "B", "name": "b",
        "fade_updates": 32, "momentum_damp": "auto",
    })
    mix.commit_transaction(tx_exp, update_idx=10, step=40, processed_tokens=320)
    assert mix.consume_deferred_auto_damp(11) is False  # u+1: alpha=0.0024 -> 0% new domain
    assert mix.consume_deferred_auto_damp(15) is False  # u+5: alpha=0.059
    assert mix.consume_deferred_auto_damp(20) is False  # u+10: alpha=0.222
    assert mix.consume_deferred_auto_damp(21) is True   # u+11: alpha=0.264 >= 0.25 -> fires once!
    assert mix.consume_deferred_auto_damp(22) is False  # one-shot cleared

    # Split dict damping validation
    tx_split = mix.validate_request({
        "op": "reweight", "request_id": "r_split",
        "weights": {"a": 0.2, "b": 0.8}, "fade_updates": 0,
        "momentum_damp": {"muon": 0.0, "adam": 0.5},
    })
    assert tx_split.momentum_damp == {"muon": 0.0, "adam": 0.5}


def test_copy_prefetch_committed_ledger_zero_skip_and_exact_update_alignment():
    """Simulate 1-batch-ahead DevicePrefetch lookahead during cross-fade and verify:
    1) to_ledger() after record_consumed(begin_k) saves batch k (NOT lookahead k+1),
       so pause+resume yields the EXACT same remaining sequence as an uninterrupted run.
    2) configure_accumulation aligns cross-fade pool selection bit-for-bit with/without prefetch.
    3) make_prune_callback uses committed shard index (never prunes a shard still in lookahead).
    """
    class _MultiShardFake(_FakeXZSource):
        def __init__(self, name: str, tag: int):
            super().__init__(name, 20, tag=tag)
            self.group_end = 4
            self.plan["shards"] = 4
            self.manifest = type("M", (), {"shards": [0, 1, 2, 3]})()
            self.pruned_cutoffs: list[int] = []
            self._active_reader = type("R", (), {"prefetch_shards": 2})()

        def batches(self, epoch: int, cursor=None):
            start = int(cursor[1]) if cursor is not None else 0
            for idx in range(start, self.num_batches):
                val = self.tag * 1000 + idx
                ids = np.full((self.batch_size, self.max_length), val, dtype=np.int64)
                labels = ids.copy()
                segs = np.zeros_like(ids)
                after = {
                    "shard_idx": (idx + 1) // 5,
                    "token_offset": idx + 1,
                    "group": self.group_end if idx + 1 >= self.num_batches else (idx + 1) // 5,
                    "batch": idx + 1,
                    "valid_tokens": int(ids.size),
                    "useful_targets": int(ids.size - self.batch_size),
                }
                yield after, (ids, labels, segs)

        def prune_consumed_shards(self, cutoff, *, step=None, quiet=False):
            self.pruned_cutoffs.append(int(cutoff))
            return [], 0

    def factory(**kw):
        src = Path(str(kw["source"])).name
        return _MultiShardFake("a", 1) if src == "a" else _MultiShardFake("b", 2)

    # Run 1: Uninterrupted WITHOUT lookahead (baseline exact sequence)
    s_a1 = _MultiShardFake("a", 1)
    m_base = ElasticMixStream.from_single(s_a1, name="a", prefetch_budget=2, source_factory=factory)
    m_base.configure_accumulation(2, updates=0, accumulated=0)
    it_base = m_base.batches(0)
    base_seq = []
    for step in range(1, 17):
        after, batch = next(it_base)
        m_base.record_consumed(after)
        base_seq.append((after["_pool_name"], int(batch[0][0, 0])))
        if step == 4:
            tx = m_base.validate_request({"op": "swap", "request_id": "sw", "source": "/fake/b", "name": "b", "fade_updates": 4})
            m_base.commit_transaction(tx, update_idx=2, step=4, processed_tokens=32)

    # Run 2: WITH 1-batch-ahead DevicePrefetch lookahead AND pause+resume mid-crossfade at step 8!
    s_a2 = _MultiShardFake("a", 1)
    m_pf = ElasticMixStream.from_single(s_a2, name="a", prefetch_budget=2, source_factory=factory)
    m_pf.configure_accumulation(2, updates=0, accumulated=0)
    it_pf = m_pf.batches(0)
    cur = next(it_pf)
    following = next(it_pf)
    pf_seq = []
    saved_ledger = None
    for step in range(1, 9):
        after, batch = cur
        m_pf.record_consumed(after)
        pf_seq.append((after["_pool_name"], int(batch[0][0, 0])))
        if step == 4:
            # At step 4, following (step 5) just crossed shard_idx=1 on s_a2 while step 4 is still at shard_idx=0!
            # Committed prune callback MUST NOT prune shard 0 yet!
            cb = m_pf.make_prune_callback(step=4, epoch_completed=False)
            assert cb is None
            tx = m_pf.validate_request({"op": "swap", "request_id": "sw", "source": "/fake/b", "name": "b", "fade_updates": 4})
            m_pf.push_back(following)
            following = None
            m_pf.commit_transaction(tx, update_idx=2, step=4, processed_tokens=32)
            # Active reader prefetch_shards must have shrunk immediately from 2 -> 1!
            assert s_a2._active_reader.prefetch_shards == 1
        if step == 8:
            # Pause while `following` (step 9) is ALREADY prefetched!
            assert following is not None
            saved_ledger = m_pf.to_ledger()
            break
        if following is None:
            cur = next(it_pf)
            following = next(it_pf)
        else:
            cur = following
            following = next(it_pf)

    # Resume from saved_ledger (discarding `following` just like process exit) and finish steps 9..16
    m_res = ElasticMixStream.from_ledger(
        saved_ledger, seq_len=8, batch_size=1, packed_attention=True,
        cache_dir=None, prefetch_budget=2, rank=0, world_size=1, expected_vocab_size=64,
        source_factory=factory,
    )
    m_res.configure_accumulation(2, updates=4, accumulated=0)
    it_res = m_res.batches(0)
    cur = next(it_res)
    following = next(it_res)
    for step in range(9, 17):
        after, batch = cur
        m_res.record_consumed(after)
        pf_seq.append((after["_pool_name"], int(batch[0][0, 0])))
        cur = following
        following = next(it_res, None)

    # Bit-exact match: ZERO skipped batches, ZERO duplicate batches, IDENTICAL pool selection!
    assert pf_seq == base_seq


def test_three_pool_mid_fade_exhaustion_and_single_retiring_eof():
    src_a = _FakeXZSource("a", 1, tag=1)  # exhausts after 1 batch
    src_b = _FakeXZSource("b", 20, tag=2)
    src_c = _FakeXZSource("c", 20, tag=3)

    mix = ElasticMixStream(
        {"a": PoolState("a", src_a, weight=0.5), "b": PoolState("b", src_b, weight=0.5)},
        source_factory=lambda **kw: src_c,
    )
    tx = mix.validate_request({"op": "inject", "request_id": "inj_c", "source": "C", "name": "c", "weight": 0.5, "fade_updates": 4})
    mix.commit_transaction(tx, update_idx=0, step=0, processed_tokens=0)
    it = mix.batches(0)
    # Consume a's only batch, then force a to exhaust mid-transition
    mix.set_update_index(1)
    for _ in range(5):
        next(it)
    assert "a" not in mix.pools
    # Both start_weights and target_weights must remain normalized after mid-fade retirement
    assert sum(mix.transition.start_weights.values()) == pytest.approx(1.0)
    assert sum(mix.transition.target_weights.values()) == pytest.approx(1.0)

    # Single remaining retiring pool after hot-swap must still signal last_batch (group >= group_end) at EOF
    src_x = _FakeXZSource("x", 10, tag=1)
    src_y = _FakeXZSource("y", 3, tag=2)
    m2 = ElasticMixStream.from_single(src_x, name="x", source_factory=lambda **kw: src_y)
    tx2 = m2.validate_request({"op": "swap", "request_id": "sy", "source": "Y", "name": "y", "fade_updates": 0})
    m2.commit_transaction(tx2, update_idx=0, step=0, processed_tokens=0)
    groups = [after["group"] for after, _ in m2.batches(0)]
    assert len(groups) == 3
    assert groups[-1] >= m2.group_end


@INTERPRET
@pytest.mark.parametrize("muon_mom_dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("embed_offload", [False, True])
def test_damp_momentum_preserves_curvature_and_mantissa(muon_mom_dtype: str, embed_offload: bool):
    from tests.test_native_optimization import ReusingBackend

    backend = ReusingBackend()
    e = Engine(backend)
    rng = np.random.default_rng(42)
    p_emb = e.array(_bf16_round(rng.normal(0, 0.2, (16, 16)).astype(np.float32)) if embed_offload else rng.normal(0, 0.2, (16, 16)).astype(np.float32),
                    dtype="bf16" if embed_offload else "fp32", requires_grad=True, name="model.embed_tokens.weight")
    p_hid = e.array(_bf16_round(rng.normal(0, 0.2, (16, 16)).astype(np.float32)), dtype="bf16", requires_grad=True, name="model.layers.0.self_attn.q_proj.weight")
    p_nrm = e.array(rng.normal(1.0, 0.05, (16,)).astype(np.float32), dtype="fp32", requires_grad=True, name="model.norm.weight")

    opt = Optimizer(
        e, [p_emb, p_hid, p_nrm], kind="muon", lr=1e-2, weight_decay=0.01, grad_clip=0.0,
        muon_mantissa=True, muon_momentum_dtype=muon_mom_dtype, ns_steps=1, embed_cpu_offload=embed_offload,
    )
    # Run 2 steps so momentum, mantissa, m, v, and step are all non-zero
    for s in range(2):
        grads = {
            p_emb: e.array(_bf16_round(rng.normal(0, 0.1, p_emb.shape).astype(np.float32)) if embed_offload else rng.normal(0, 0.1, p_emb.shape).astype(np.float32), dtype=opt.gradients[p_emb].dtype).data,
            p_hid: e.array(_bf16_round(rng.normal(0, 0.1, p_hid.shape).astype(np.float32)), dtype="bf16").data,
            p_nrm: e.array(rng.normal(0, 0.1, p_nrm.shape).astype(np.float32), dtype="fp32").data,
        }
        opt.accumulate(grads)
        assert opt.step()["updated"] is True

    # Snapshot all state before damping
    mom_before = e.numpy(opt.state[p_hid]["momentum"]).copy()
    man_before = e.numpy(opt.state[p_hid]["mantissa"]).copy()
    m_emb_before = opt.state[p_emb]["m"].copy() if embed_offload else e.numpy(opt.state[p_emb]["m"]).copy()
    v_emb_before = opt.state[p_emb]["v"].copy() if embed_offload else e.numpy(opt.state[p_emb]["v"]).copy()
    v_nrm_before = e.numpy(opt.state[p_nrm]["v"]).copy()
    steps_before = {p.name: opt.state[p]["step"] for p in opt.parameters}

    info = opt.damp_momentum(0.25, 0.5)
    assert info["muon_damped"] == 1 and info["adam_damped"] == 2

    # First-order buffers scaled; curvature (v), mantissa (u16), and steps BIT-IDENTICAL!
    mom_after = e.numpy(opt.state[p_hid]["momentum"])
    tol = 2e-2 if muon_mom_dtype == "bf16" else 1e-6
    np.testing.assert_allclose(mom_after, mom_before * 0.25, rtol=tol, atol=1e-5)
    np.testing.assert_array_equal(e.numpy(opt.state[p_hid]["mantissa"]), man_before)

    m_emb_after = opt.state[p_emb]["m"] if embed_offload else e.numpy(opt.state[p_emb]["m"])
    v_emb_after = opt.state[p_emb]["v"] if embed_offload else e.numpy(opt.state[p_emb]["v"])
    np.testing.assert_allclose(m_emb_after, m_emb_before * 0.5, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(v_emb_after, v_emb_before)
    np.testing.assert_array_equal(e.numpy(opt.state[p_nrm]["v"]), v_nrm_before)
    assert {p.name: opt.state[p]["step"] for p in opt.parameters} == steps_before


@INTERPRET
def test_alignment_gated_auto_damp_cosine_accuracy():
    from tests.test_native_optimization import ReusingBackend

    def run_case(direction: float):
        backend = ReusingBackend()
        e = Engine(backend)
        rng = np.random.default_rng(7)
        p_hid = e.array(_bf16_round(rng.normal(0, 0.2, (16, 16)).astype(np.float32)), dtype="bf16", requires_grad=True, name="model.layers.0.self_attn.q_proj.weight")
        opt = Optimizer(e, [p_hid], kind="muon", lr=1e-3, grad_clip=0.0, muon_mantissa=True, muon_momentum_dtype="fp32", ns_steps=0)
        g0 = _bf16_round(rng.normal(0, 0.2, (16, 16)).astype(np.float32))
        opt.accumulate({p_hid: e.array(g0, dtype="bf16").data})
        opt.step()

        # Construct second gradient with chosen alignment against saved momentum
        m_old = e.numpy(opt.state[p_hid]["momentum"]).copy()
        ortho = rng.normal(0, 0.2, (16, 16)).astype(np.float32)
        ortho -= (np.sum(ortho * m_old) / (np.sum(m_old * m_old) + 1e-12)) * m_old
        if direction > 0:
            g1 = _bf16_round(m_old.astype(np.float32))
        elif direction < 0:
            g1 = _bf16_round((-m_old).astype(np.float32))
        else:
            g1 = _bf16_round(ortho.astype(np.float32))

        opt.arm_alignment_damp(min_gamma=0.15, ref_cos=0.25)
        opt.accumulate({p_hid: e.array(g1, dtype="bf16").data})
        opt.step()
        return opt.last_hotswap_alignment

    aligned = run_case(+1.0)
    orthogonal = run_case(0.0)
    opposing = run_case(-1.0)
    assert aligned["rho"] > 0.95 and aligned["gamma"] == pytest.approx(1.0)
    assert abs(orthogonal["rho"]) < 0.05 and orthogonal["gamma"] == pytest.approx(0.15, abs=0.05)
    assert opposing["rho"] < -0.95 and opposing["gamma"] == pytest.approx(0.15)


@INTERPRET
def test_default_alignment_damp_muon_only_nesterov_compensated():
    from tests.test_native_optimization import ReusingBackend

    backend = ReusingBackend()
    e = Engine(backend)
    rng = np.random.default_rng(19)
    p_emb = e.array(rng.normal(0, 0.2, (16, 16)).astype(np.float32), dtype="fp32", requires_grad=True, name="model.embed_tokens.weight")
    p_hid = e.array(_bf16_round(rng.normal(0, 0.2, (16, 16)).astype(np.float32)), dtype="bf16", requires_grad=True, name="model.layers.0.self_attn.q_proj.weight")
    opt = Optimizer(e, [p_emb, p_hid], kind="muon", lr=1e-3, grad_clip=0.0, muon_mantissa=True, muon_momentum_dtype="fp32", ns_steps=0)

    g_emb0 = rng.normal(0, 0.1, p_emb.shape).astype(np.float32)
    g_hid0 = _bf16_round(rng.normal(0, 0.2, p_hid.shape).astype(np.float32))
    opt.accumulate({p_emb: e.array(g_emb0, dtype="fp32").data, p_hid: e.array(g_hid0, dtype="bf16").data})
    opt.step()

    # Construct orthogonal/opposing Muon gradient and zero AdamW gradient so any damping of AdamW m is immediately visible
    m_old = e.numpy(opt.state[p_hid]["momentum"]).copy()
    m_emb_before = e.numpy(opt.state[p_emb]["m"]).copy()
    v_emb_before = e.numpy(opt.state[p_emb]["v"]).copy()

    opt.arm_alignment_damp()  # default: min_gamma=0.0, nesterov_compensate=True, damp_adam_m=False
    opt.accumulate({
        p_emb: e.array(np.zeros_like(g_emb0), dtype="fp32").data,
        p_hid: e.array(_bf16_round((-m_old).astype(np.float32)), dtype="bf16").data,
    })
    opt.step()

    al = opt.last_hotswap_alignment
    assert al["rho"] < -0.95
    assert al["gamma_muon"] == pytest.approx(0.0)
    assert al["gamma_adam_m"] == pytest.approx(1.0)
    # With zero grad on step 2 and gamma_adam_m=1.0, AdamW m decays purely by beta1=0.9 (not damped to 0!)
    np.testing.assert_allclose(e.numpy(opt.state[p_emb]["m"]), m_emb_before * 0.9, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(e.numpy(opt.state[p_emb]["v"]), v_emb_before * 0.95, rtol=1e-6, atol=1e-7)


@INTERPRET
def test_e2e_train_cublas_hotswap_lr_invariant_and_resume(tmp_path: Path):
    from tests.test_native_optimization import ReusingBackend

    # Create 2 tiny real .bin.xz datasets of DIFFERENT sizes (domain_a=512 tok, domain_b=1536 tok)
    dir_a = tmp_path / "xz_a"
    dir_b = tmp_path / "xz_b"
    rng = np.random.default_rng(123)
    toks_a = rng.integers(3, 60, size=512, dtype=np.uint16)
    toks_a[31::32] = 2
    toks_b = rng.integers(3, 60, size=1536, dtype=np.uint16)
    toks_b[31::32] = 2
    pack_token_stream(iter([toks_a]), dir_a, tokens_per_shard=512, xz_level=1, vocab_size=64, eos_id=2, use_xz_cli=False, verify=True)
    pack_token_stream(iter([toks_b]), dir_b, tokens_per_shard=1536, xz_level=1, vocab_size=64, eos_id=2, use_xz_cli=False, verify=True)

    cfg_path = tmp_path / "tiny_cfg.json"
    cfg_path.write_text(json.dumps({
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
        "head_dim": 16, "max_position_embeddings": 64, "use_moe": False,
        "flash_attn": False, "dropout": 0.0,
    }), encoding="utf-8")

    save_dir = tmp_path / "out"
    ckpt_dir = tmp_path / "ckpt"

    class _SwapObserver:
        def __init__(self, target_dir: Path, swap_at_step: int, pause_at_step: int):
            self.target_dir = target_dir
            self.swap_at_step = swap_at_step
            self.pause_at_step = pause_at_step
            self.swapped = False
            self.steps_seen = []

        def start(self, *a, **kw): pass

        def step(self, backend, model, optimizer, progress, batch, tokens, elapsed):
            s = int(progress["steps"])
            self.steps_seen.append(s)
            if s == self.swap_at_step and not self.swapped:
                self.swapped = True
                atomic_write_json(request_file(ckpt_dir), {
                    "op": "swap", "request_id": "test_swap_1",
                    "source": str(self.target_dir), "name": "dom_b",
                    "fade_updates": 2, "momentum_damp": "auto",
                    "snapshot_before_swap": True,
                })
            if s == self.pause_at_step:
                (ckpt_dir / ".pause_request").write_text("", encoding="utf-8")

    class _DummyTok:
        pad = 0
        eos = 2
        cache_namespace = "dummy"

    def make_args(from_resume: int, max_steps: int):
        argv = [
            "--config_path", str(cfg_path),
            "--train_type", "pretrain",
            "--data_path", str(dir_a),
            "--dtype", "bfloat16", "--param_dtype", "bf16", "--fp8", "0",
            "--optimizer", "muon", "--muon_mantissa", "1", "--muon_momentum_dtype", "fp32",
            "--batch_size", "1", "--max_seq_len", "16", "--accumulation_steps", "2",
            "--packing",
            "--learning_rate", "1e-3", "--lr_schedule", "cosine", "--lr_min_ratio", "0.1",
            "--save_dir", str(save_dir), "--checkpoint_dir", str(ckpt_dir),
            "--save_weight", "tiny_echs", "--save_interval", "100", "--log_interval", "2",
            "--from_weight", "none", "--from_resume", str(from_resume),
            "--max_steps", str(max_steps), "--xz_prefetch_shards", "1",
        ]
        return cublas_parser().parse_args(argv)

    obs1 = _SwapObserver(dir_b, swap_at_step=2, pause_at_step=6)
    res1 = train(make_args(0, 20), backend=ReusingBackend(), tokenizer=_DummyTok(), observer=obs1)
    assert res1["paused"] is True and res1["steps"] == 8
    ack = json.loads(ack_file(ckpt_dir).read_text(encoding="utf-8"))
    assert ack["status"] == "applied"
    assert ack["request_id"] == "test_swap_1"
    # LR horizon must remain strictly pinned to initial domain_a's 512 tokens (NOT domain_b's 1536!)
    assert ack["lr_total_tokens"] == 512

    # Resume seamlessly from post-swap checkpoint (passing original --data_path dir_a!)
    res2 = train(make_args(1, 12), backend=ReusingBackend(), tokenizer=_DummyTok())
    assert res2["steps"] == 12
    assert not res2.get("paused", False)

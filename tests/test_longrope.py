import math

import pytest
import torch

from model.rope import (
    build_rope_caches,
    precompute_freqs_cis,
    select_rope_cache,
    validate_rope_scaling,
)
from scripts.search_longrope import (
    Candidate,
    install_candidate,
    make_rope_scaling,
    mutate_candidate,
    project_factors,
)


def _longrope_config(**overrides):
    config = {
        "type": "longrope",
        "factor": 4.0,
        "original_max_position_embeddings": 4,
        "short_factor": [1.0, 1.0, 1.0, 1.0],
        "long_factor": [1.0, 2.0, 3.0, 4.0],
        "short_retained_start_tokens": 0,
        "long_retained_start_tokens": 2,
        "attention_factor": 1.0,
    }
    config.update(overrides)
    return config


def test_longrope_uses_per_dimension_factors_and_retains_initial_positions():
    native_cos, native_sin = precompute_freqs_cis(8, 16, 10_000.0, None)
    long_cos, long_sin = precompute_freqs_cis(
        8, 16, 10_000.0, _longrope_config(), long_context=True
    )

    torch.testing.assert_close(long_cos[:2], native_cos[:2])
    torch.testing.assert_close(long_sin[:2], native_sin[:2])
    assert not torch.allclose(long_cos[2], native_cos[2])
    # lambda_0=1 remains unscaled while the remaining rotary pairs differ.
    torch.testing.assert_close(long_cos[2, 0], native_cos[2, 0])
    assert not torch.allclose(long_cos[2, 1:4], native_cos[2, 1:4])


def test_longrope_legacy_batch_mode_switches_whole_forward_at_original_context():
    scaling = _longrope_config(long_retained_start_tokens=0, switch_mode="batch")
    long_cos, long_sin, short_cos, short_sin = build_rope_caches(
        8, 16, 10_000.0, scaling
    )
    short = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=4,
    )
    long = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=5,
    )
    torch.testing.assert_close(short[0], short_cos[:4])
    torch.testing.assert_close(long[0], long_cos[:5])
    assert not torch.allclose(short_cos[3], long_cos[3])

    packed_positions = torch.tensor([[0, 1, 2, 3, 0, 1]])
    packed = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=6, position_ids=packed_positions,
    )
    torch.testing.assert_close(packed[0], short_cos[packed_positions])


def test_longrope_default_position_mode_is_position_unique():
    scaling = _longrope_config(long_retained_start_tokens=0)
    assert scaling.get("switch_mode") is None
    long_cos, long_sin, short_cos, short_sin = build_rope_caches(
        8, 16, 10_000.0, scaling
    )
    positions = torch.tensor([[0, 1, 2, 3, 4, 7]])
    cos, _ = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=6, position_ids=positions,
    )
    torch.testing.assert_close(cos[:, :4], short_cos[positions][:, :4])
    torch.testing.assert_close(cos[:, 4:], long_cos[positions][:, 4:])
    # A token's encoding depends only on its own position, not on the batch.
    alone = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=1, position_ids=torch.tensor([[3]]),
    )
    within = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=2, position_ids=torch.tensor([[3, 9]]),
    )
    torch.testing.assert_close(alone[0].reshape(-1, 8)[0], within[0].reshape(-1, 8)[0])
    torch.testing.assert_close(within[0].reshape(-1, 8)[0], short_cos[3])
    # Decoding across the boundary keeps the emitted prefix on the short table
    # and only encodes the new positions with the long table.
    prefill = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=0, seq_length=4,
    )
    torch.testing.assert_close(prefill[0], short_cos[:4])
    decode = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=4, seq_length=1,
    )
    torch.testing.assert_close(decode[0][0], long_cos[4])


def test_longrope_smooth_mode_is_continuous_and_keeps_prefix():
    smooth = _longrope_config(long_retained_start_tokens=0, switch_mode="smooth",
                              smooth_start=4, smooth_end=8)
    long_cos, long_sin, short_cos, _ = build_rope_caches(8, 16, 10_000.0, smooth)
    assert short_cos is None  # smooth mode is a single unified table
    native, _ = precompute_freqs_cis(8, 16, 10_000.0, None)
    torch.testing.assert_close(long_cos[:4], native[:4])
    batch = _longrope_config(long_retained_start_tokens=0, switch_mode="batch")
    long_ref, long_ref_sin, _, _ = build_rope_caches(8, 16, 10_000.0, batch)
    # Beyond smooth_end the phase runs parallel to the long table (a constant offset RoPE never
    # sees), so compare the relative rotation between positions rather than the table itself.
    for q, k in ((8, 8), (9, 8), (12, 9), (15, 8)):
        torch.testing.assert_close(long_cos[q] * long_cos[k] + long_sin[q] * long_sin[k],
                                   long_ref[q] * long_ref[k] + long_ref_sin[q] * long_ref_sin[k])
        torch.testing.assert_close(long_sin[q] * long_cos[k] - long_cos[q] * long_sin[k],
                                   long_ref_sin[q] * long_ref[k] - long_ref[q] * long_ref_sin[k])

    short_cos_ref, _ = precompute_freqs_cis(8, 16, 10_000.0, None, long_context=False)
    torch.testing.assert_close(long_cos[4], short_cos_ref[4])
    assert not torch.allclose(long_cos[4], long_ref[4])
    smooth_steps = torch.diff(long_cos, dim=0).abs().amax(dim=1)
    assert smooth_steps[3] <= 3.0 * max(float(smooth_steps[2]), float(smooth_steps[4]))


def test_longrope_smooth_mode_validation():
    scaling = validate_rope_scaling(
        _longrope_config(switch_mode="smooth", smooth_start=4, smooth_end=8),
        dim=8, max_position_embeddings=16,
    )
    assert scaling["switch_mode"] == "smooth"
    assert (scaling["smooth_start"], scaling["smooth_end"]) == (4, 8)
    with pytest.raises(ValueError, match="smooth_start"):
        validate_rope_scaling(
            _longrope_config(switch_mode="smooth", smooth_start=5, smooth_end=4),
            dim=8, max_position_embeddings=16,
        )


def test_longrope_switch_mode_validation():
    position = validate_rope_scaling(_longrope_config(), dim=8, max_position_embeddings=16)
    assert position["switch_mode"] == "position"
    batch = validate_rope_scaling(
        _longrope_config(switch_mode="batch"), dim=8, max_position_embeddings=16
    )
    assert batch["switch_mode"] == "batch"
    with pytest.raises(ValueError, match="switch_mode"):
        validate_rope_scaling(
            _longrope_config(switch_mode="token"), dim=8, max_position_embeddings=16
        )


def test_longrope_defaults_to_paper_attention_scaling():
    scaling = _longrope_config(
        attention_factor=None, long_retained_start_tokens=0
    )
    long_cos, _ = precompute_freqs_cis(
        8, 16, 10_000.0, scaling, long_context=True
    )
    expected = math.sqrt(1.0 + math.log(4.0) / math.log(4.0))
    torch.testing.assert_close(long_cos[0], torch.full((8,), expected))


@pytest.mark.parametrize(
    "module_name",
    [
        "model.model_instinct",
        "model.model_instinct_linear",
        "model.model_recurrsive_instinct",
    ],
)
def test_every_instinct_backbone_accepts_longrope(module_name):
    module = __import__(module_name, fromlist=["InstinctConfig"])
    config = module.InstinctConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=16,
        inference_rope_scaling=True,
        rope_scaling=_longrope_config(),
    )
    assert config.rope_scaling["type"] == "longrope"
    assert config.rope_scaling["rope_type"] == "longrope"
    assert config.rope_scaling["long_retained_start_tokens"] == 2


def test_longrope_rejects_wrong_factor_vector_length():
    with pytest.raises(ValueError, match="head_dim / 2 = 4"):
        validate_rope_scaling(
            _longrope_config(long_factor=[1.0, 2.0]),
            dim=8,
            max_position_embeddings=16,
        )


def test_longrope_search_projects_to_paper_monotonic_space():
    projected = project_factors([2.03, 1.01, 7.0, 3.0], scale=4.0, step=0.01)
    assert projected == (2.03, 2.03, 5.0, 5.0)


def test_longrope_search_emits_runtime_compatible_config():
    candidate = Candidate((1.0, 2.0, 3.0, 4.0), retained_start_tokens=16)
    scaling = make_rope_scaling(candidate, dim=8, original_max=32, target_length=128)
    assert scaling["long_factor"] == [1.0, 2.0, 3.0, 4.0]
    assert scaling["long_retained_start_tokens"] == 16
    assert scaling["short_factor"] == [1.0] * 4
    assert scaling["short_attention_factor"] == 1.0


def test_longrope_smooth_window_is_only_validated_in_smooth_mode():
    # Position/batch configs at the original context (or with stale smooth
    # fields) have no ramp, so the smooth window must not reject them.
    at_original = _longrope_config(factor=1.0, long_retained_start_tokens=0)
    for mode in ("position", "batch"):
        validate_rope_scaling(dict(at_original, switch_mode=mode), dim=8, max_position_embeddings=4)
        validate_rope_scaling(
            _longrope_config(switch_mode=mode, smooth_start=9, smooth_end=3),
            dim=8, max_position_embeddings=16,
        )
    build_rope_caches(8, 4, 10_000.0, at_original)
    with pytest.raises(ValueError, match="smooth_start"):
        validate_rope_scaling(dict(at_original, switch_mode="smooth"), dim=8, max_position_embeddings=4)


def test_longrope_smooth_prefix_matches_position_short_table():
    # Retained start tokens and an unset short amplitude must give the smooth
    # table exactly the prefix the position mode's short table uses.
    base = _longrope_config(attention_factor=None, short_retained_start_tokens=2,
                            long_retained_start_tokens=0)
    _, _, short_cos, short_sin = build_rope_caches(8, 16, 10_000.0, base)
    smooth_cos, smooth_sin, _, _ = build_rope_caches(
        8, 16, 10_000.0, dict(base, switch_mode="smooth", smooth_start=4, smooth_end=8)
    )
    torch.testing.assert_close(smooth_cos[:5], short_cos[:5])
    torch.testing.assert_close(smooth_sin[:5], short_sin[:5])
    native, _ = precompute_freqs_cis(8, 16, 10_000.0, None)
    torch.testing.assert_close(smooth_cos[:2], native[:2])


def test_longrope_position_mode_handles_boundary_slices_on_non_cpu_device():
    scaling = _longrope_config(long_retained_start_tokens=0)
    long_cos, long_sin, short_cos, short_sin = build_rope_caches(
        8, 16, 10_000.0, scaling
    )
    # Boundary-straddling, short-only, and long-only slices without position_ids.
    span_cos, span_sin = select_rope_cache(
        long_cos, long_sin, short_cos, short_sin, scaling,
        start_pos=2, seq_length=5,
    )
    torch.testing.assert_close(span_cos[:2], short_cos[2:4])
    torch.testing.assert_close(span_cos[2:], long_cos[4:7])
    torch.testing.assert_close(span_sin[:2], short_sin[2:4])
    torch.testing.assert_close(span_sin[2:], long_sin[4:7])

    # Meta tensors reproduce CUDA's device-mismatch error if a CPU mask is mixed
    # into torch.where, without requiring a GPU during unit tests.
    meta = [t.to("meta") for t in (long_cos, long_sin, short_cos, short_sin)]
    for start_pos, seq_length in ((0, 4), (2, 5), (4, 3)):
        out_cos, out_sin = select_rope_cache(
            *meta, scaling, start_pos=start_pos, seq_length=seq_length
        )
        assert out_cos.device.type == "meta" and out_cos.shape == (seq_length, 8)
        assert out_sin.device.type == "meta" and out_sin.shape == (seq_length, 8)
    for mode in ("position", "batch"):
        out_cos, out_sin = select_rope_cache(
            *meta, dict(scaling, switch_mode=mode),
            start_pos=0, seq_length=3,
            position_ids=torch.tensor([[1, 4, 6]], device="meta"),
        )
        assert out_cos.device.type == "meta" and out_sin.device.type == "meta"


def test_longrope_search_supports_smooth_mode_and_gates_retained_mutation():
    import numpy as np
    from model.model_instinct import InstinctConfig, InstinctForCausalLM

    config = InstinctConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=16,
    )
    model = InstinctForCausalLM(config)
    candidate = Candidate((1.0, 2.0, 3.0, 4.0), retained_start_tokens=0)
    smooth = make_rope_scaling(
        candidate, dim=8, original_max=4, target_length=16, switch_mode="smooth"
    )
    assert smooth["switch_mode"] == "smooth"
    install_candidate(model, smooth, target_length=16)
    assert model.model.freqs_cos_short is None
    assert model.model.freqs_sin_short is None

    rng = np.random.default_rng(0)
    for _ in range(20):
        mutated = mutate_candidate(
            candidate, rng, scale=4.0, step=0.01, probability=1.0, search_retained=False
        )
        assert mutated.retained_start_tokens == 0

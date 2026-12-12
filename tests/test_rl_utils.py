"""Unit tests for shared RL and trainer lifecycle utilities."""
from types import SimpleNamespace

import pytest
import torch

from trainer.rl_utils import (
    compute_group_advantages,
    compute_grpo_cispo_per_token_loss,
    parse_chat_messages,
    parse_tool_calls,
    rep_penalty,
    score_heuristic_response,
)
from trainer.trainer_cli import resolve_base_weight


def test_rep_penalty_distinguishes_unique_and_repetitive_text():
    assert rep_penalty("") == 0.0
    assert rep_penalty("one two") == 0.0
    assert rep_penalty("the quick brown fox jumps over a lazy dog") == 0.0
    assert rep_penalty("hello world " * 20) == pytest.approx(0.5)


def test_parse_chat_messages_extracts_chatml_turns():
    prompt = (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\n  What is 2+2?  <|im_end|>\n"
    )
    assert parse_chat_messages(prompt) == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 2+2?"},
    ]


def test_score_heuristic_response_handles_think_tags_and_lengths():
    score, answer = score_heuristic_response("short")
    assert score == pytest.approx(-0.5)
    assert answer == "short"

    score_agent, _ = score_heuristic_response("short", min_len=5)
    assert score_agent == pytest.approx(0.5)

    thought = "A" * 40
    response = f"{thought}</think>\nFinal answer here."
    score, answer = score_heuristic_response(response)
    assert score == pytest.approx(0.5 + 1.0 + 0.25)
    assert answer == "Final answer here."

    dup_think = f"{thought}</think>middle</think>end"
    score_dup, _ = score_heuristic_response(dup_think)
    assert score_dup == pytest.approx(0.5 + 1.0 - 0.25)


def test_parse_tool_calls_skips_invalid_and_non_dict_blocks():
    text = (
        '<tool_call>{"name": "calculate_math", "arguments": {"expression": "2+2"}}</tool_call>'
        "<tool_call>not json</tool_call>"
        "<tool_call>[1, 2, 3]</tool_call>"
    )
    assert parse_tool_calls(text) == [
        {"name": "calculate_math", "arguments": {"expression": "2+2"}}
    ]


def test_compute_group_advantages_and_losses():
    rewards = torch.tensor([1.0, 3.0, 2.0, 2.0])
    adv, grouped = compute_group_advantages(rewards, num_generations=2)
    assert grouped.shape == (2, 2)
    assert adv[0].item() < 0 < adv[1].item()
    assert adv[2].item() == pytest.approx(0.0)
    assert adv[3].item() == pytest.approx(0.0)

    logps = torch.zeros((4, 3))
    old_logps = torch.zeros((4, 3))
    ref_logps = torch.zeros((4, 3))
    grpo_loss = compute_grpo_cispo_per_token_loss(
        logps, old_logps, ref_logps, adv,
        loss_type="grpo", beta=0.1, epsilon=0.2, epsilon_high=5.0,
    )
    cispo_loss = compute_grpo_cispo_per_token_loss(
        logps, old_logps, ref_logps, adv,
        loss_type="cispo", beta=0.1, epsilon=0.2, epsilon_high=5.0,
    )
    assert grpo_loss.shape == (4, 3)
    assert cispo_loss.shape == (4, 3)
    assert torch.allclose(cispo_loss, torch.zeros_like(cispo_loss))


def test_resolve_base_weight():
    args = SimpleNamespace(from_weight="full_sft")
    assert resolve_base_weight(args, None) == ("full_sft", False)
    assert resolve_base_weight(args, {"model": {}}) == ("full_sft", False)
    assert resolve_base_weight(args, {"ref_model": {}}) == ("none", True)

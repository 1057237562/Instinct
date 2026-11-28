"""Shared RL reward, parsing, and policy-loss utilities for PPO / GRPO / Agent RL."""
import json
import re
from typing import List, Tuple

import torch

_CHAT_MESSAGE_PATTERN = re.compile(
    r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>",
    re.DOTALL,
)
_TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def rep_penalty(text: str, n: int = 3, cap: float = 0.5) -> float:
    """Compute an n-gram repetition penalty capped at ``cap``."""
    toks = re.findall(r"\w+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0


def parse_chat_messages(prompt: str) -> List[dict]:
    """Extract ChatML ``<|im_start|>role ...<|im_end|>`` turns from a prompt."""
    return [
        {"role": role, "content": content.strip()}
        for role, content in _CHAT_MESSAGE_PATTERN.findall(prompt)
    ]


def score_heuristic_response(
    response: str,
    *,
    min_len: int = 20,
    max_len: int = 800,
) -> Tuple[float, str]:
    """Score response length and optional ``</think>`` formatting.

    Returns ``(heuristic_score, answer_text)`` without applying ``rep_penalty``
    so callers can combine it with external reward-model scores in any order.
    """
    score = 0.5 if min_len <= len(response.strip()) <= max_len else -0.5
    answer = response
    if "</think>" in response:
        thinking_content, answer_content = response.split("</think>", 1)
        score += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
        score += 0.25 if response.count("</think>") == 1 else -0.25
        answer = answer_content.strip()
    return score, answer


def parse_tool_calls(text: str) -> List[dict]:
    """Parse ``<tool_call>{...}</tool_call>`` JSON blocks from model output."""
    calls: List[dict] = []
    for match in _TOOL_CALL_PATTERN.findall(text):
        try:
            parsed = json.loads(match.strip())
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            calls.append(parsed)
    return calls


def compute_group_advantages(
    rewards: torch.Tensor,
    num_generations: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize rewards within each prompt's generation group."""
    grouped_rewards = rewards.view(-1, num_generations)
    mean_r = grouped_rewards.mean(dim=1).repeat_interleave(num_generations)
    std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(num_generations)
    advantages = (rewards - mean_r) / (std_r + 1e-4)
    return advantages, grouped_rewards


def compute_grpo_cispo_per_token_loss(
    per_token_logps: torch.Tensor,
    old_per_token_logps: torch.Tensor,
    ref_per_token_logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    loss_type: str,
    beta: float,
    epsilon: float,
    epsilon_high: float,
) -> torch.Tensor:
    """Compute per-token GRPO or CISPO surrogate loss with KL penalty."""
    kl_div = ref_per_token_logps - per_token_logps
    per_token_kl = torch.exp(kl_div) - kl_div - 1
    ratio = torch.exp(per_token_logps - old_per_token_logps)
    if loss_type == "cispo":
        clamped_ratio = torch.clamp(ratio, max=epsilon_high).detach()
        return -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - beta * per_token_kl)
    clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
    per_token_loss1 = ratio * advantages.unsqueeze(1)
    per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
    return -(torch.min(per_token_loss1, per_token_loss2) - beta * per_token_kl)

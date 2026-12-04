"""Tests for V3 tokenizer/vocab validation, generate() context clamping, and auto prompt_style."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import datasets  # noqa: F401 - Windows DLL order before torch
import pytest
import torch

from eval_llm import resolve_auto_prompt_style
from model.model_instinct import InstinctConfig, InstinctForCausalLM
from trainer.trainer_utils import validate_tokenizer_vocab_size

ROOT = Path(__file__).resolve().parents[1]


def test_validate_tokenizer_vocab_size_catches_v2_v3_mismatch():
    from transformers import AutoTokenizer

    tok_v2 = AutoTokenizer.from_pretrained(ROOT / 'model', local_files_only=True)
    validate_tokenizer_vocab_size(tok_v2, 6400)
    with pytest.raises(ValueError, match='6400.*24576'):
        validate_tokenizer_vocab_size(tok_v2, 24576)

    if (ROOT / 'model_v3' / 'tokenizer.json').is_file():
        tok_v3 = AutoTokenizer.from_pretrained(ROOT / 'model_v3', local_files_only=True)
        validate_tokenizer_vocab_size(tok_v3, 24576)
        with pytest.raises(ValueError, match='24576.*6400'):
            validate_tokenizer_vocab_size(tok_v3, 6400)


@pytest.mark.parametrize('enable_static', [False, True])
def test_generate_clamps_max_new_tokens_to_max_position_embeddings(enable_static: bool):
    cfg = InstinctConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=16,
        flash_attn=False,
    )
    model = InstinctForCausalLM(cfg).eval()
    if enable_static:
        model._static_cache_ok = True
        model._decode_states = {}
        model._decode_states_batched = {}
        model._static_cache_decode_headroom = 4

    prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    out = model.generate(
        input_ids=prompt,
        max_new_tokens=100,
        do_sample=False,
        eos_token_id=None,
    )
    assert out.shape == (1, 16)

    # Exact-capacity prompt returns 0 new tokens without crashing
    full_prompt = torch.arange(1, 17, dtype=torch.long).unsqueeze(0)
    out_full = model.generate(input_ids=full_prompt, max_new_tokens=10, do_sample=False, eos_token_id=None)
    assert out_full.shape == (1, 16)

    # Oversized prompt fails loudly with a clear ValueError
    too_long = torch.arange(1, 18, dtype=torch.long).unsqueeze(0)
    with pytest.raises(ValueError, match='exceeds max_position_embeddings'):
        model.generate(input_ids=too_long, max_new_tokens=4, do_sample=False, eos_token_id=None)


def test_resolve_auto_prompt_style_supports_model_v3_and_checkpoint_path():
    assert resolve_auto_prompt_style(SimpleNamespace(load_from='model', weight='pretrain', prompt_style='auto')) == 'base'
    assert resolve_auto_prompt_style(SimpleNamespace(load_from='model_v3', weight='pretrain', prompt_style='auto')) == 'base'
    assert resolve_auto_prompt_style(
        SimpleNamespace(load_from='./model_v3', weight='full_sft', checkpoint_path='out/pretrain_v3_1536.pth', prompt_style='auto')
    ) == 'base'
    assert resolve_auto_prompt_style(SimpleNamespace(load_from='model_v3', weight='full_sft', prompt_style='auto')) == 'chat'
    assert resolve_auto_prompt_style(SimpleNamespace(load_from='./instinct-3', weight='pretrain', prompt_style='auto')) == 'chat'
    assert resolve_auto_prompt_style(SimpleNamespace(load_from='model_v3', weight='pretrain', prompt_style='chat')) == 'chat'


def test_v3_wsd_builder_shard_local_name_prevents_subdir_collisions():
    from scripts.data_builder.build_v3_wsd_50b import shard_clean_stem, shard_local_name

    a = shard_local_name('llama-3.3/part-000.parquet')
    b = shard_local_name('qwen-2.5/part-000.parquet')
    assert a != b
    assert shard_clean_stem('llama-3.3/part-000.parquet') != shard_clean_stem('qwen-2.5/part-000.parquet')
    assert shard_local_name('flat-000.parquet') == 'flat-000.parquet'
    assert shard_clean_stem('flat-000.parquet') == 'flat-000'

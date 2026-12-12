import os
import sys
import json

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_instinct import InstinctConfig, InstinctForCausalLM
from model.model_lora import apply_lora, merge_lora

warnings.filterwarnings('ignore', category=UserWarning)

def _resolve_tokenizer_path(config, tokenizer_path=None):
    if tokenizer_path:
        return tokenizer_path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if getattr(config, 'vocab_size', 6400) == 24576:
        v3_dir = os.path.join(repo_root, 'model_v3')
        if os.path.isdir(v3_dir):
            return v3_dir
    return os.path.join(repo_root, 'model')


def _resolve_lm_config(torch_path, config=None, config_path=None):
    if isinstance(config, InstinctConfig):
        return config
    if isinstance(config, dict):
        return InstinctConfig(**config)
    if config_path is None and torch_path:
        sidecar = os.path.splitext(str(torch_path))[0] + '.json'
        if os.path.isfile(sidecar):
            config_path = sidecar
    if config_path is not None:
        with open(config_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        return InstinctConfig(**raw)
    if 'lm_config' in globals() and globals()['lm_config'] is not None:
        return globals()['lm_config']
    raise ValueError(
        'No model config found; pass config=InstinctConfig(...), config_path=..., '
        'or place a matching <weights>.json sidecar alongside torch_path'
    )


def _select_export_dtype(state_dict, dtype):
    if dtype is not None:
        return dtype
    if any(isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype == torch.bfloat16 for v in state_dict.values()):
        return torch.bfloat16
    return torch.float16


def _clean_state_dict(state_dict):
    if isinstance(state_dict, dict) and isinstance(state_dict.get('model'), dict):
        state_dict = state_dict['model']
    return {
        (k[10:] if k.startswith('_orig_mod.') else k): v
        for k, v in state_dict.items()
    }


def _save_transformers_v5_compat(transformers_path, cfg, tokenizer):
    if int(transformers.__version__.split('.')[0]) < 5:
        return
    tokenizer_config_path = os.path.join(transformers_path, "tokenizer_config.json")
    config_path = os.path.join(transformers_path, "config.json")
    if os.path.isfile(tokenizer_config_path):
        with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
            tok_cfg = json.load(f)
        tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
            json.dump(tok_cfg, f, indent=2, ensure_ascii=False)
    if os.path.isfile(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            out_cfg = json.load(f)
        out_cfg['rope_theta'] = cfg.rope_theta
        if cfg.rope_scaling is not None:
            out_cfg['rope_scaling'] = cfg.rope_scaling
        for attr in ('bos_token_id', 'eos_token_id', 'pad_token_id'):
            val = getattr(tokenizer, attr, None)
            if val is None:
                val = getattr(cfg, attr, None)
            if val is not None:
                out_cfg[attr] = int(val)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(out_cfg, f, indent=2, ensure_ascii=False)


def convert_torch2transformers_instinct(torch_path, transformers_path, dtype=None, tokenizer_path=None, config=None, config_path=None):
    from trainer.trainer_utils import validate_tokenizer_vocab_size
    cfg = _resolve_lm_config(torch_path, config=config, config_path=config_path)
    InstinctConfig.register_for_auto_class()
    InstinctForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    tok_dir = _resolve_tokenizer_path(cfg, tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    validate_tokenizer_vocab_size(tokenizer, cfg.vocab_size, source='exported model')
    for attr in ('bos_token_id', 'eos_token_id', 'pad_token_id'):
        tok_val = getattr(tokenizer, attr, None)
        if tok_val is not None:
            setattr(cfg, attr, int(tok_val))
    lm_model = InstinctForCausalLM(cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = _clean_state_dict(torch.load(torch_path, map_location=device))
    export_dtype = _select_export_dtype(state_dict, dtype)
    lm_model.load_state_dict(state_dict, strict=True)
    lm_model = lm_model.to(export_dtype)  # 转换模型权重精度
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    lm_model.save_pretrained(transformers_path)
    tokenizer.save_pretrained(transformers_path)
    _save_transformers_v5_compat(transformers_path, cfg, tokenizer)
    print(f"模型已保存为 Transformers-Instinct 格式: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM结构兼容生态
def convert_torch2transformers(torch_path, transformers_path, dtype=None, tokenizer_path=None, config=None, config_path=None):
    from trainer.trainer_utils import validate_tokenizer_vocab_size
    cfg = _resolve_lm_config(torch_path, config=config, config_path=config_path)
    tok_dir = _resolve_tokenizer_path(cfg, tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    validate_tokenizer_vocab_size(tokenizer, cfg.vocab_size, source='exported model')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = _clean_state_dict(torch.load(torch_path, map_location=device))
    export_dtype = _select_export_dtype(state_dict, dtype)
    common_config = {
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads),
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_word_embeddings,
    }
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        tok_val = getattr(tokenizer, attr, None)
        if tok_val is None:
            tok_val = getattr(cfg, attr, None)
        if tok_val is not None:
            common_config[attr] = int(tok_val)
    if cfg.rope_scaling is not None:
        export_rope_scaling = dict(cfg.rope_scaling)
        if export_rope_scaling.get("type") == "longrope":
            retained = max(
                int(export_rope_scaling.get("retained_start_tokens", 0)),
                int(export_rope_scaling.get("short_retained_start_tokens", 0)),
                int(export_rope_scaling.get("long_retained_start_tokens", 0)),
            )
            if retained:
                raise ValueError(
                    "Qwen3's LongRoPE runtime does not implement the paper's retained "
                    "start-token threshold; use convert_torch2transformers_instinct "
                    "to preserve exact LongRoPE semantics"
                )
            short_attention = export_rope_scaling.get("short_attention_factor")
            long_attention = export_rope_scaling.get("long_attention_factor")
            if short_attention is not None or long_attention is not None:
                raise ValueError(
                    "Qwen3's LongRoPE runtime supports only one attention factor; "
                    "use convert_torch2transformers_instinct to preserve separate "
                    "short/long attention scaling"
                )
            export_rope_scaling.pop("retained_start_tokens", None)
            export_rope_scaling.pop("short_retained_start_tokens", None)
            export_rope_scaling.pop("long_retained_start_tokens", None)
            export_rope_scaling.pop("short_attention_factor", None)
            export_rope_scaling.pop("long_attention_factor", None)
        common_config["rope_scaling"] = export_rope_scaling
    if not cfg.use_moe:
        qwen_config = Qwen3Config(
            **common_config,
            use_sliding_window=False,
            sliding_window=None,
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            moe_intermediate_size=cfg.moe_intermediate_size,
            norm_topk_prob=cfg.norm_topk_prob,
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= transformers-5.0的兼容低版本写法 =======
        if int(transformers.__version__.split('.')[0]) >= 5:
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(cfg.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                new_sd[f'{p}.gate_up_proj'] = torch.cat([torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(cfg.num_experts)]), torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(cfg.num_experts)])], dim=1)
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(cfg.num_experts)])
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(export_dtype)  # 转换模型权重精度
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    tokenizer.save_pretrained(transformers_path)
    _save_transformers_v5_compat(transformers_path, cfg, tokenizer)
    print(f"模型已保存为 Transformers 格式: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path, dtype=None):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    sd = model.state_dict()
    export_dtype = _select_export_dtype(sd, dtype)
    torch.save({k: (v.cpu().to(export_dtype) if v.is_floating_point() else v.cpu()) for k, v in sd.items()}, torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")


def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path, config=None, config_path=None):
    cfg = _resolve_lm_config(base_torch_path, config=config, config_path=config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = InstinctForCausalLM(cfg).to(device)
    state_dict = _clean_state_dict(torch.load(base_torch_path, map_location=device))
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 已合并并保存为基模结构 PyTorch 格式: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    with open(jinja_path, 'r') as f: template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    with open(json_file_path, 'r') as f: config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w') as f: f.write(template)
    print(f"模板已保存为 jinja 文件: {output_path}")


if __name__ == '__main__':
    lm_config = InstinctConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=False)

    # convert torch to transformers
    torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    transformers_path = '../instinct-3'
    convert_torch2transformers(torch_path, transformers_path)

    # # merge lora
    # base_torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # lora_path = f"../out/lora_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # merged_torch_path = f"../out/merge_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path)

    # convert_transformers2torch(transformers_path, torch_path)
    # convert_json_to_jinja('../model/tokenizer_config.json', '../model/chat_template.jinja')
    # convert_jinja_to_json('../model/chat_template.jinja')

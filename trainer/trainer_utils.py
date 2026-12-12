"""
训练工具函数集合
"""
import os
import sys
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
import random
import math
import gc
import inspect
import importlib.metadata
import tempfile
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel
from model.model_instinct import InstinctForCausalLM, InstinctConfig


def _architecture_classes(architecture):
    """Import optional backbones only when selected (important for Windows workers)."""
    if architecture == 'linear':
        from model.model_instinct_linear import InstinctConfig as Config, InstinctForCausalLM as Model
        return Config, Model
    if architecture == 'recurrsive_instinct':
        from model.model_recurrsive_instinct import InstinctConfig as Config, InstinctForCausalLM as Model
        return Config, Model
    return InstinctConfig, InstinctForCausalLM


def prepare_lm_batch(batch, device):
    """Move an LM batch to device and surface packing metadata when needed.

    Plain datasets keep their historical ``(input_ids, labels)`` API. Packed
    datasets add ``sequence_ids``; blocks containing only one real example can
    still use the ordinary fused causal-attention path.
    """
    if len(batch) == 2:
        input_ids, labels = batch
        sequence_ids = None
    elif len(batch) == 3:
        input_ids, labels, sequence_ids = batch
        if not torch.any(sequence_ids > 0).item():
            sequence_ids = None
    else:
        raise ValueError(f"expected an LM batch with 2 or 3 tensors, got {len(batch)}")
    # DataLoaders pin CPU inputs. Enqueue their copies on the current CUDA
    # stream without waiting for the preceding training step after each tensor.
    # Stream ordering keeps model reads after the copies. CPU destinations must
    # remain blocking so callers can immediately inspect the returned tensors.
    non_blocking = torch.device(device).type == 'cuda'
    input_ids = input_ids.to(device, non_blocking=non_blocking)
    labels = labels.to(device, non_blocking=non_blocking)
    if sequence_ids is not None:
        sequence_ids = sequence_ids.to(device, non_blocking=non_blocking)
    return input_ids, labels, sequence_ids

def get_model_params(model: torch.nn.Module, config) -> None:
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


_TORCHAO_FP8_RECIPES = {"tensorwise", "rowwise", "rowwise_with_gw_hp"}
_TORCHAO_FP8_PROBE_CACHE = {}


def _fp8_linear_is_eligible(module: torch.nn.Module, fqn: str) -> bool:
    """Return whether a Linear has hardware-compatible FP8 GEMM dimensions.

    The language-model output projection stays in high precision for numerical
    stability (and because it shares its weight with the token embedding).
    LoRA adapters also stay high precision; only their base Linear is eligible.
    """
    if not isinstance(module, torch.nn.Linear):
        return False
    if fqn == "lm_head" or fqn.endswith(".lm_head") or ".lora." in fqn:
        return False
    return module.in_features % 16 == 0 and module.out_features % 16 == 0


def _torchao_fp8_config(recipe: str, config_cls):
    """Enable TorchAO's bounded padding for ragged-token FP8 GEMMs.

    Model feature dimensions are filtered to multiples of 16, but the GEMM K
    dimension in ``grad_weight`` is the number of input rows.  That row count
    is inherently irregular for a routed MoE expert (and can also be irregular
    in a final partial batch).  TorchAO pads only the affected matrix inner
    dimension to the next supported boundary and crops the mathematical output.
    """
    return replace(config_cls.from_recipe_name(recipe), pad_inner_dim=True)


def _probe_torchao_fp8_recipe(recipe: str, device: torch.device, config_cls, convert_fn):
    """Exercise one real FP8 forward/backward before converting the full model."""
    cache_key = (recipe, device.type, device.index)
    cached = _TORCHAO_FP8_PROBE_CACHE.get(cache_key)
    if cached is not None:
        if isinstance(cached, Exception):
            raise cached
        return

    try:
        with torch.cuda.device(device):
            probe = torch.nn.Sequential(
                torch.nn.Linear(64, 64, bias=False, device=device, dtype=torch.bfloat16)
            )
            convert_fn(probe, config=_torchao_fp8_config(recipe, config_cls))
            # Deliberately ragged: routed MoE experts rarely receive a row
            # count divisible by 16. This exercises grad_weight as well as fwd.
            x = torch.randn(17, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            probe(x).float().square().mean().backward()
            torch.cuda.synchronize(device)
            del probe, x
        _TORCHAO_FP8_PROBE_CACHE[cache_key] = True
    except Exception as exc:
        _TORCHAO_FP8_PROBE_CACHE[cache_key] = exc
        raise


def apply_torchao_fp8_training(model: torch.nn.Module, args, *, label: str = "model") -> torch.nn.Module:
    """Convert eligible Linear layers to TorchAO Float8Linear for training.

    Conversion is state-dict compatible: Float8Linear reuses the original
    Parameters and only changes the forward/backward GEMMs.  Call this after
    loading model/optimizer resume state and before DDP/torch.compile wrapping.
    """
    requested_recipe = getattr(args, "fp8_training", "off")
    if requested_recipe == "off":
        return model
    if requested_recipe not in _TORCHAO_FP8_RECIPES:
        raise ValueError(f"Unknown --fp8_training recipe: {requested_recipe}")
    if getattr(args, "dtype", "bfloat16") != "bfloat16":
        raise ValueError("TorchAO FP8 training requires --dtype bfloat16")
    if not torch.cuda.is_available() or not str(getattr(args, "device", "cuda")).startswith("cuda"):
        raise RuntimeError("TorchAO FP8 training requires a CUDA GPU")

    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"TorchAO FP8 training requires a CUDA model, got {device}")
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9):
        raise RuntimeError(
            f"TorchAO FP8 training requires NVIDIA compute capability >= 8.9, got {major}.{minor}"
        )

    try:
        import torchao
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError as exc:
        raise ImportError(
            "--fp8_training requires TorchAO. Install the project FP8 dependencies "
            "with: python -m pip install -r requirements-fp8.txt"
        ) from exc

    active_recipe = requested_recipe
    try:
        _probe_torchao_fp8_recipe(
            active_recipe, device, Float8LinearConfig, convert_to_float8_training
        )
    except Exception as exc:
        if active_recipe.startswith("rowwise"):
            Logger(
                f"[TorchAO FP8] {active_recipe} is unavailable on "
                f"{torch.cuda.get_device_name(device)} ({exc}); falling back to tensorwise"
            )
            active_recipe = "tensorwise"
            _probe_torchao_fp8_recipe(
                active_recipe, device, Float8LinearConfig, convert_to_float8_training
            )
        else:
            raise RuntimeError(f"TorchAO FP8 tensorwise preflight failed: {exc}") from exc

    filter_mode = getattr(args, "fp8_filter", "auto")
    auto_filter = None
    if filter_mode == "auto":
        try:
            from torchao.float8 import _auto_filter_for_recipe
            auto_filter = _auto_filter_for_recipe(active_recipe, filter_fqns=["lm_head"])
        except (ImportError, AttributeError):
            Logger("[TorchAO FP8] auto filter unavailable; using all eligible Linear layers")
    elif filter_mode != "eligible":
        raise ValueError(f"Unknown --fp8_filter mode: {filter_mode}")

    def module_filter_fn(module: torch.nn.Module, fqn: str) -> bool:
        if not _fp8_linear_is_eligible(module, fqn):
            return False
        return auto_filter(module, fqn) if auto_filter is not None else True

    converted_names = [
        name for name, module in model.named_modules() if module_filter_fn(module, name)
    ]
    if not converted_names and auto_filter is not None:
        Logger(
            f"[TorchAO FP8] auto filter selected no layers for {label}; "
            "falling back to all eligible Linear layers"
        )
        auto_filter = None
        converted_names = [
            name for name, module in model.named_modules() if module_filter_fn(module, name)
        ]
    if not converted_names:
        raise RuntimeError(
            f"TorchAO FP8 filter {filter_mode!r} selected no Linear layers for {label}; "
            "use --fp8_filter eligible or disable FP8"
        )

    config = _torchao_fp8_config(active_recipe, Float8LinearConfig)
    convert_to_float8_training(model, module_filter_fn=module_filter_fn, config=config)
    version = getattr(torchao, "__version__", importlib.metadata.version("torchao"))
    if getattr(args, "use_compile", 0) != 1:
        Logger("[TorchAO FP8] warning: torch.compile is disabled; FP8 may be slower than BF16")
    Logger(
        f"[TorchAO FP8] enabled for {label}: requested={requested_recipe}, "
        f"active={active_recipe}, filter={filter_mode}, linear_layers={len(converted_names)}, "
        f"ragged_inner_padding=on, torchao={version}"
    )
    grouped_expert_layers = sum('.experts.' in name for name in converted_names)
    if grouped_expert_layers and getattr(getattr(model, 'config', None), 'use_moe', False):
        Logger(
            f'[TorchAO FP8] coverage: {grouped_expert_layers} converted expert Linear layers '
            'are bypassed by the BF16 grouped MoE dispatch, which reads weights directly. '
            'Converted layer count is not executed FP8 GEMM coverage; verify the runtime trace.'
        )
    setattr(args, "fp8_training_active", active_recipe)
    model._instinct_fp8_recipe = active_recipe
    model._instinct_fp8_filter = filter_mode
    return model


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def config_from_args(args, **overrides):
    """从命令行参数（可选叠加 JSON 配置）构建模型配置。

    参数:
        args: argparse 解析出的命令行参数对象
        **overrides: 显式覆盖项（hidden_size / num_hidden_layers / use_moe / use_recurrsive 等）

    说明:
        - 指定 config_path 时，以 JSON 为基底再叠加命令行覆盖；
        - 按 model_architecture（兼容 use_recurrsive）选择 Dense / Linear / RecurrsiveInstinct 配置类。
    """
    overrides.setdefault('param_dtype', getattr(args, 'param_dtype', 'fp32'))
    overrides.setdefault('kv_cache_dtype', getattr(args, 'kv_cache_dtype', 'fp32'))
    overrides.setdefault("use_grad_checkpoint", int(getattr(args, "use_grad_checkpoint", 0)))
    for field in (
        "residual_type", "hc_mult", "hc_sinkhorn_iters", "hc_eps",
        "attnres_variant", "attnres_block_size",
        "loop_iters", "recurrent_layers", "prelude_layers", "coda_layers",
        "mean_backprop_depth", "recurrence_sampling",
        "recurrence_log_normal_sigma", "max_recurrence", "state_init_std",
        "embedding_scale", "use_input_injection",
    ):
        value = getattr(args, field, None)
        if value is not None:
            if field == "use_input_injection":
                value = bool(value)
            overrides.setdefault(field, value)
    hidden_size = overrides.pop('hidden_size', getattr(args, 'hidden_size', 768))
    num_hidden_layers = overrides.pop('num_hidden_layers', getattr(args, 'num_hidden_layers', 8))
    use_moe = overrides.pop('use_moe', bool(getattr(args, 'use_moe', 0)))
    use_recurrsive = overrides.pop('use_recurrsive', bool(getattr(args, 'use_recurrsive', 0)))
    architecture = getattr(args, 'model_architecture', None)
    if use_recurrsive:
        architecture = 'recurrsive_instinct'
    config_path = getattr(args, 'config_path', None)
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg_dict = json.load(f)
        cfg_dict['hidden_size'] = hidden_size
        cfg_dict['num_hidden_layers'] = num_hidden_layers
        cfg_dict['use_moe'] = use_moe
        cfg_dict.update(overrides)
        architecture = architecture or cfg_dict.get('model_architecture', 'standard')
        cfg_dict['model_architecture'] = architecture
        cfg_cls, _ = _architecture_classes(architecture)
        return cfg_cls(**cfg_dict)
    architecture = architecture or 'standard'
    cfg_cls, _ = _architecture_classes(architecture)
    # Fresh CLI models need a differentiable top-1 gate. Saved configs retain
    # their historical behavior; changing an existing gate requires opt-in.
    if use_moe:
        overrides.setdefault('norm_topk_prob', False)
    return cfg_cls(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        use_moe=use_moe,
        model_architecture=architecture,
        **overrides,
    )


_TOPOLOGY_CONFIG_FIELDS = (
    "model_architecture", "residual_type",
    "hc_mult", "hc_sinkhorn_iters", "hc_eps", "mhc_init_std",
    "attnres_variant", "attnres_block_size",
    "full_attention_interval", "linear_conv_kernel_dim",
    "linear_key_head_dim", "linear_value_head_dim",
    "linear_num_key_heads", "linear_num_value_heads",
    "loop_iters", "mean_recurrence", "recurrent_layers",
    "recurrent_block_layers", "prelude_layers", "coda_layers",
    "recurrent_architecture_version",
    "qk_bias", "qk_norm",
    "mean_backprop_depth", "recurrence_sampling",
    "recurrence_log_normal_sigma", "max_recurrence", "state_init_std",
    "embedding_scale", "use_input_injection",
)


def restore_config_from_checkpoint(current_config, checkpoint_data, *,
                                   config_key="config", fallback_topology_key=None):
    """Rebuild the model config before loading a resume checkpoint.

    Resume state is authoritative for architecture and residual topology. This
    prevents a refreshed WebUI/CLI config from constructing a Standard model
    and then trying to load mHC/AttnRes parameters into it.

    ``fallback_topology_key`` supports legacy distillation checkpoints that
    stored the student config but not a separate teacher config: teacher shape
    fields stay current while topology fields follow the saved student.
    """
    if not checkpoint_data:
        return current_config
    saved_config = checkpoint_data.get(config_key)
    if saved_config is None and fallback_topology_key:
        topology = checkpoint_data.get(fallback_topology_key)
        if topology is not None:
            saved_config = current_config.to_dict()
            for field in _TOPOLOGY_CONFIG_FIELDS:
                if field in topology:
                    saved_config[field] = topology[field]
    if saved_config is None:
        Logger(f"[Resume] checkpoint has no {config_key!r}; using current model config")
        return current_config

    saved_config = dict(saved_config)
    # Architecture comes from the checkpoint, while runtime precision choices
    # come from the current launch. This allows a low-precision run to resume
    # safely with FP32 master parameters without changing model topology.
    for field in ("param_dtype", "kv_cache_dtype", "use_grad_checkpoint"):
        if hasattr(current_config, field):
            saved_config[field] = getattr(current_config, field)
    architecture = saved_config.get(
        "model_architecture", getattr(current_config, "model_architecture", "standard")
    )
    saved_config["model_architecture"] = architecture
    config_cls, _ = _architecture_classes(architecture)
    restored = config_cls(**saved_config)
    Logger(
        f"[Resume] restored checkpoint config: architecture={architecture}, "
        f"residual={getattr(restored, 'residual_type', 'standard')}"
    )
    return restored


def restore_config_from_weight(current_config, from_weight: str, save_dir: str = './out'):
    """Restore model topology from the JSON belonging to a raw ``.pth`` base weight.

    A base checkpoint is just as topology-sensitive as a resume checkpoint.  The
    WebUI's current architecture controls must therefore not silently change GQA,
    layer count, or other tensor shapes while loading an existing weight file.
    Runtime precision choices remain current through
    :func:`restore_config_from_checkpoint`.
    """
    if not from_weight or from_weight == 'none':
        return current_config

    if from_weight.endswith('.pth'):
        weight_path = os.path.abspath(from_weight)
    else:
        moe_suffix = '_moe' if current_config.use_moe else ''
        weight_path = os.path.abspath(
            os.path.join(save_dir, f'{from_weight}_{current_config.hidden_size}{moe_suffix}.pth')
        )

    stem = os.path.splitext(os.path.basename(weight_path))[0]
    weight_dir = os.path.dirname(weight_path)
    parent_dir = os.path.dirname(weight_dir)
    candidates = [
        os.path.join(weight_dir, f'{stem}.json'),
        os.path.join(parent_dir, 'checkpoints', f'{stem}.json'),
        os.path.abspath(os.path.join('./checkpoints', f'{stem}.json')),
    ]
    config_path = next((path for path in candidates if os.path.isfile(path)), None)
    if config_path is None:
        Logger(
            f"[Base weight] no saved config JSON found for {weight_path}; "
            "using current model topology"
        )
        return current_config

    with open(config_path, 'r', encoding='utf-8') as config_file:
        saved_config = json.load(config_file)
    restored = restore_config_from_checkpoint(current_config, {'config': saved_config})
    Logger(f"[Base weight] restored model topology from {config_path}")
    return restored


def Logger(content: str) -> None:
    if is_main_process():
        print(content)


def release_compiled_cuda_memory(reason: str) -> None:
    """Destroy compiled graph objects and return their unused VRAM to CUDA.

    The live model parameters and optimizer state are intentionally retained:
    subsequent buckets continue training the exact same updated model.  Resetting
    the compiler drops shape-specialized CUDA Graph pools/static tensors; the
    next shape recompiles lazily and can reuse the persistent on-disk kernel
    cache.
    """
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    before_allocated = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    before_free, total = torch.cuda.mem_get_info()

    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    after_allocated = torch.cuda.memory_allocated()
    after_reserved = torch.cuda.memory_reserved()
    after_free, _ = torch.cuda.mem_get_info()
    gib = 1024 ** 3
    Logger(
        '[GPU Memory Release] '
        f'{reason}; allocated={before_allocated / gib:.2f}->{after_allocated / gib:.2f}GB, '
        f'reserved={before_reserved / gib:.2f}->{after_reserved / gib:.2f}GB, '
        f'device_free={before_free / gib:.2f}->{after_free / gib:.2f}GB/'
        f'{total / gib:.2f}GB'
    )


def get_lr(current_step: int, total_steps: int, lr: float, *,
           warmup_steps: int = 0, min_lr_ratio: float = 0.1) -> float:
    """Linear re-warm followed by cosine re-decay.

    ``warmup_steps=0`` preserves the historical cosine-only schedule. During
    warmup, LR rises linearly from zero to ``lr``; the remaining steps decay
    from ``lr`` to ``lr * min_lr_ratio``. Steps are micro-steps, matching the
    token-proportional schedule used by the training loops.
    """
    total_steps = int(total_steps)
    warmup_steps = int(warmup_steps)
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    step = max(0, min(int(current_step), total_steps))
    if warmup_steps and step <= warmup_steps:
        return lr * step / warmup_steps
    decay_steps = total_steps - warmup_steps
    decay_step = step - warmup_steps
    progress = decay_step / decay_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def init_distributed_mode() -> int:
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ═══════════════════════════════════════════════════════════════
# 优化器工厂: AdamW / Adafactor / Muon
# ═══════════════════════════════════════════════════════════════

def _zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Match ``torch.optim.Muon``'s quintic Newton-Schulz update."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / X.norm().clamp(min=eps)
    for _ in range(steps):
        A = X @ X.T
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a)
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class MuonOptimizer(torch.optim.Optimizer):
    """Fallback matching the public ``torch.optim.Muon`` algorithm.

    用于 torch < 2.10（此时 `torch.optim.Muon` 尚不存在）时的回退方案。
    和官方实现一样只接受隐藏层二维矩阵；embedding、输出头、Norm 等参数
    由 ``build_optimizer`` 分配给 AdamW。
    """

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95,
                 nesterov=True, ns_steps=5, eps=1e-7, adjust_lr_fn=None):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if ns_steps < 0:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        if adjust_lr_fn not in (None, 'original', 'match_rms_adamw'):
            raise ValueError(f"Invalid adjust_lr_fn value: {adjust_lr_fn}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                        nesterov=nesterov, ns_steps=ns_steps, eps=eps,
                        adjust_lr_fn=adjust_lr_fn)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group['params']:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D parameters, found shape {tuple(p.shape)}"
                    )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            eps = group['eps']
            adjust_lr_fn = group['adjust_lr_fn']
            weight_decay = group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError('Muon does not support sparse gradients')
                state = self.state[p]
                if momentum != 0:
                    if 'momentum_buffer' not in state:
                        state['momentum_buffer'] = torch.zeros_like(g)
                    buf = state['momentum_buffer']
                    buf.lerp_(g, 1 - momentum)
                    g = g.lerp(buf, momentum) if nesterov else buf
                g = _zeropower_via_newtonschulz5(g, ns_steps, eps)
                if adjust_lr_fn == 'match_rms_adamw':
                    scale = lr * 0.2 * math.sqrt(max(p.shape[:2]))
                else:  # None / "original"
                    scale = lr * math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)
                p.add_(g, alpha=-scale)
        return loss


class CombinedOptimizer(torch.optim.Optimizer):
    """将多个 PyTorch 优化器组合为一个 Optimizer-like 接口。

    背景：`torch.optim.Muon`（torch>=2.10 内置）只接受 2D 参数矩阵，
    模型中的 1D 参数（RMSNorm 权重、bias 等）必须交给 AdamW 处理。
    为保持训练脚本的调用方式不变（step / zero_grad / param_groups /
    state_dict / load_state_dict），把两个子优化器包成一个对外兼容的对象：

    - `param_groups` 直接拼接子优化器的 param_groups（同一 dict 对象），
      训练脚本里 `param_group['lr'] = lr` 的调度方式对子优化器透明生效；
    - `step` / `zero_grad` 依次转发给所有子优化器；
    - `state_dict` / `load_state_dict` 以 `{"optimizers": [...]}` 格式存取。
    """

    def __init__(self, optimizers):
        optimizers = list(optimizers)
        if not optimizers:
            raise ValueError("optimizers 不能为空")
        self.optimizers = optimizers
        # 拼接子优化器的 param_groups（共享 dict 对象），超参由子优化器各自管理
        param_groups = [g for opt in optimizers for g in opt.param_groups]
        super().__init__(param_groups, defaults={})

    def zero_grad(self, *args, **kwargs):
        for opt in self.optimizers:
            opt.zero_grad(*args, **kwargs)

    def step(self, closure=None):
        for opt in self.optimizers:
            if closure is None:
                opt.step()
            else:
                opt.step(closure)

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict):
        if "optimizers" not in state_dict:
            raise ValueError(
                "检查点中的优化器状态不是 CombinedOptimizer 格式（可能由旧版 "
                "MuonOptimizer 或其它优化器保存）。跨格式恢复 Muon 训练状态不受支持，"
                "请改用 --from_weight 从模型权重继续，而非 --from_resume。"
            )
        saved_optimizers = state_dict["optimizers"]
        from trainer.batched_muon import has_mantissa_state, reject_mantissa_state
        split_weights = has_mantissa_state(state_dict)
        if len(saved_optimizers) != len(self.optimizers):
            if split_weights:
                raise ValueError('Cannot discard Muon mantissa state after optimizer layout changed')
            Logger(
                "[Resume] optimizer layout changed; keeping fresh optimizer state "
                "while restoring model/progress"
            )
            return
        current_group_sizes = [
            [len(group["params"]) for group in opt.param_groups]
            for opt in self.optimizers
        ]
        saved_group_sizes = [
            [len(group["params"]) for group in sd.get("param_groups", [])]
            for sd in saved_optimizers
        ]
        if current_group_sizes != saved_group_sizes:
            if split_weights:
                raise ValueError('Cannot discard Muon mantissa state after parameter groups changed')
            Logger(
                "[Resume] optimizer parameter groups changed (for example, embeddings "
                "moved from Muon to AdamW); keeping fresh optimizer state while "
                "restoring model/progress"
            )
            return
        # Check every target before mutating any child optimizer.
        for opt, sd in zip(self.optimizers, saved_optimizers):
            if not getattr(opt, 'use_mantissa', False):
                reject_mantissa_state(opt, sd)
        for opt, sd in zip(self.optimizers, saved_optimizers):
            opt.load_state_dict(sd)
        self.param_groups = [g for opt in self.optimizers for g in opt.param_groups]


_OPTIMIZER_ALIASES = {
    'adamw': 'adamw',
    'adafactor': 'adafactor',
    'adafactory': 'adafactor',  # 兼容 "AdaFactory" 拼写
    'muon': 'muon',
}


def _muon_mantissa_enabled() -> bool:
    """Opt-in uint16-mantissa Muon updates (off unless INSTINCT_MUON_MANTISSA=1)."""
    setting = os.environ.get('INSTINCT_MUON_MANTISSA', '0').strip().lower()
    if setting not in ('0', 'false', 'no', '1', 'true', 'yes'):
        raise ValueError('INSTINCT_MUON_MANTISSA must be 0 or 1 (false/no or true/yes)')
    return setting in ('1', 'true', 'yes')


def _muon_momentum_dtype() -> str:
    setting = os.environ.get('INSTINCT_MUON_MOMENTUM_DTYPE', 'fp32').strip().lower()
    if setting not in ('fp32', 'bf16'):
        raise ValueError('INSTINCT_MUON_MOMENTUM_DTYPE must be fp32 or bf16')
    return setting


_LOW_PRECISION_LR_FLOORS = {
    torch.bfloat16: 1e-4,
    torch.float16: 1e-5,
}


def _materialize_named_params(params):
    """Return ``[(name, parameter)]`` for parameter or named-parameter inputs."""
    items = list(params)
    if items and isinstance(items[0], tuple):
        return [(str(name), param) for name, param in items if param.requires_grad]
    return [("", param) for param in items if param.requires_grad]


def _validate_optimizer_param_precision(named_params, lr: float) -> None:
    """Reject learning rates that deterministically vanish in direct low-precision weights."""
    dtypes = {param.dtype for _, param in named_params}
    unsafe = [
        (dtype, floor) for dtype, floor in _LOW_PRECISION_LR_FLOORS.items()
        if dtype in dtypes and lr <= floor
    ]
    if not unsafe:
        return
    dtype, floor = unsafe[0]
    raise ValueError(
        f"learning_rate={lr:g} is too small for directly updated {dtype} parameters "
        f"(safety floor: > {floor:g}); updates may round to zero. Use "
        "--param_dtype fp32 (recommended; compatible with BF16 autocast and TorchAO FP8), "
        "or deliberately choose a larger learning rate."
    )


def _is_muon_hidden_matrix(name: str, param: torch.nn.Parameter) -> bool:
    """Keep embeddings/output heads out of Muon, as required by the algorithm."""
    if param.ndim != 2:
        return False
    lowered = name.lower()
    return not any(part in lowered for part in ("embed", "embedding", "lm_head", "output_head"))


def cast_training_parameters(model, param_dtype):
    """Apply the requested storage dtype before optimizer/DDP construction.

    Experimental split-weight Muon only covers hidden matrices. Keep AdamW
    parameters (including tied embeddings and norms) in FP32 from initialization,
    so they do not silently lose small updates or low precision moment estimates.
    """
    if _muon_mantissa_enabled():
        if param_dtype != 'bf16':
            raise ValueError('INSTINCT_MUON_MANTISSA=1 requires --param_dtype bf16')
        for name, param in model.named_parameters():
            dtype = torch.bfloat16 if _is_muon_hidden_matrix(name, param) else torch.float32
            param.data = param.data.to(dtype)
        return model
    if param_dtype != 'fp32':
        return model.to({'bf16': torch.bfloat16, 'fp16': torch.float16}[param_dtype])
    return model


def estimate_training_persistent_bytes(model: torch.nn.Module, args, *, extra_models=()) -> int:
    """Estimate per-card tensors resident independently of batch/sequence size.

    Unlike active-parameter FLOPs, memory must include every routed expert.
    Optimizer state is estimated before its lazy first-step allocation so the
    initial bucket cannot fit and then OOM when Muon/AdamW creates state.
    """
    parameter_bytes = sum(
        param.numel() * param.element_size() for param in model.parameters()
    )
    parameter_bytes += sum(
        param.numel() * param.element_size()
        for extra in extra_models for param in extra.parameters()
    )
    named_trainable = [
        (name, param) for name, param in model.named_parameters()
        if param.requires_grad
    ]
    gradient_bytes = sum(
        param.numel() * param.element_size() for _, param in named_trainable
    )
    optimizer = str(getattr(args, 'optimizer', 'adamw')).strip().lower()
    if optimizer == 'muon':
        mantissa = _muon_mantissa_enabled()
        momentum_bytes = 2 if _muon_momentum_dtype() == 'bf16' else 4
        optimizer_bytes = 0
        for name, param in named_trainable:
            one_state = param.numel() * param.element_size()
            if _is_muon_hidden_matrix(name, param):
                if mantissa and param.dtype == torch.bfloat16:
                    # Selected momentum storage + uint16 low bits.
                    optimizer_bytes += param.numel() * (momentum_bytes + 2)
                else:
                    optimizer_bytes += one_state
            else:
                # Parameters excluded from Muon (embedding/head/norm/bias) use
                # AdamW and keep two moments.
                optimizer_bytes += 2 * one_state
    elif optimizer in {'adafactor', 'adafactory'}:
        # Factorized states are smaller for matrices, but one full-parameter
        # equivalent is a conservative model-independent upper bound.
        optimizer_bytes = gradient_bytes
    else:
        optimizer_bytes = 2 * gradient_bytes
    if dist.is_initialized() and dist.get_world_size() > 1:
        # Default DDP may transiently own gradient buckets in addition to .grad.
        optimizer_bytes += gradient_bytes
    return int(parameter_bytes + gradient_bytes + optimizer_bytes)


def _validated_bucket_memory_profile(model, args, extra_models=()):
    """No measured memory curve currently covers Attention-only mode 1.

    The historical V1 MoE profile was measured with FFN checkpointing. Reusing
    it after mode 1 stops replaying the FFN can overestimate the safe batch.
    Keep the curve available for historical analysis, but never auto-select it
    for the new execution path until it has been calibrated independently.
    """
    return None


def configure_bucket_memory_budget(
    model: torch.nn.Module, args, *, extra_models=(), checkpoint_data=None,
) -> int | None:
    """Resolve and attach the bucket token budget used by this training run.

    Packed checkpoints store a batch cursor.  Recomputing an automatic budget
    with newer calibration code can change batch boundaries even when the user
    changed no setting, making that cursor unsafe.  A packed resume therefore
    inherits its resolved budget and persistent-memory value.  A positive
    ``--bucket_token_budget`` remains an explicit override and is validated by
    the normal resume compatibility checks.
    """
    if not (
        bool(getattr(args, 'sequence_packing', 0))
        and str(getattr(args, 'sequence_packing_mode', 'fixed')) == 'bucket'
    ):
        return None
    from scripts.data_loader.sequence_bucket import bucket_token_budget

    explicit_budget = int(getattr(args, 'bucket_token_budget', 0) or 0)
    persistent_bytes = estimate_training_persistent_bytes(
        model, args, extra_models=extra_models,
    )
    gib = 1024 ** 3
    persistent_gb = persistent_bytes / gib
    compile_mode = (
        str(getattr(args, 'compile_mode', 'default'))
        if int(getattr(args, 'use_compile', 0)) else 'off'
    )
    bucket_count = int(getattr(args, 'seq_bucket', 1))
    target_gb = float(getattr(args, 'bucket_gpu_memory_gb', 16.0))
    from scripts.data_loader.sequence_bucket import BUCKET_MEMORY_SAFETY_GB
    resolved_allocator_gb = getattr(args, 'bucket_allocator_limit_gb', None)
    if resolved_allocator_gb is not None:
        # Respect the CLI's physical/driver cap on conservative paths as well.
        target_gb = min(target_gb, float(resolved_allocator_gb) + BUCKET_MEMORY_SAFETY_GB)
    memory_profile = _validated_bucket_memory_profile(model, args, extra_models)
    if memory_profile:
        # The configured target can exceed the physical card; allocator limits
        # are already resolved by the CLI. Never extrapolate the curve past it.
        device = next(model.parameters()).device
        physical_gb = torch.cuda.get_device_properties(device).total_memory / gib
        allocator_gb = float(getattr(args, 'bucket_allocator_limit_gb',
                                    physical_gb - BUCKET_MEMORY_SAFETY_GB))
        target_gb = min(target_gb, physical_gb,
                        allocator_gb + BUCKET_MEMORY_SAFETY_GB)
    gradient_gb = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad) / gib
    automatic_budget = bucket_token_budget(
        target_gb,
        persistent_memory_gb=persistent_gb,
        bucket_count=bucket_count,
        compile_mode=compile_mode,
        memory_profile=memory_profile, gradient_memory_gb=gradient_gb,
    )
    memory_budget = automatic_budget
    if memory_profile:
        # Local full-depth and real-corpus sweeps: filling the last GiB with a
        # larger batch decreased useful tokens/s. Keep the measured throughput
        # ceiling separate from the memory curve, and preserve explicit/resume
        # budgets below. This is a calibrated choice, not an online autotuner.
        automatic_budget = min(automatic_budget, 16384)
    token_budget = explicit_budget if explicit_budget > 0 else automatic_budget
    source = 'explicit' if explicit_budget > 0 else 'automatic'

    saved = (checkpoint_data or {}).get('data_config') or {}
    saved_active = bool(saved.get(
        'active_sequence_packing', saved.get('sequence_packing', False),
    ))
    saved_mode = str(saved.get('sequence_packing_mode', 'fixed'))
    saved_budget = int(saved.get('bucket_token_budget', 0) or 0)
    if (
        explicit_budget <= 0 and saved_active and saved_mode == 'bucket'
        and saved_budget > 0
    ):
        token_budget = saved_budget
        persistent_gb = float(saved.get(
            'bucket_persistent_memory_gb', persistent_gb,
        ))
        source = 'checkpoint'
    setattr(args, 'bucket_persistent_memory_gb', persistent_gb)
    setattr(args, 'bucket_token_budget', token_budget)
    Logger(
        '[Packing VRAM Budget] '
        f'target={target_gb:g}GiB, persistent={persistent_gb:.2f}GiB, '
        f'buckets={bucket_count}, compile_mode={compile_mode}, '
        f'token_budget={token_budget}, source={source}'
        f', memory_curve={memory_profile or "legacy_conservative"}'
        + (f', memory_capacity_tokens={memory_budget}, throughput_cap=16384'
           if memory_profile else '')
        + (
            f', current_auto_estimate={automatic_budget}'
            if source == 'checkpoint' and automatic_budget != token_budget else ''
        )
    )
    return token_budget


def configure_training_cpu_threads(args):
    """Avoid intra-op thread-pool overhead in the validated single-GPU loop.

    Called after model initialization, so CPU RNG/initial weights are unchanged.
    Tokenizers and Arrow own independent worker pools. Zero preserves the
    platform setting; an explicit positive value works on any device.
    """
    setting=os.environ.get('INSTINCT_TRAINING_CPU_THREADS','auto')
    if setting=='auto':
        from model.cuda_fastpath import blackwell_training_kernels
        count=1 if blackwell_training_kernels(torch.device(args.device)) else 0
    else:
        count=int(setting)
        if count<0:
            raise ValueError('INSTINCT_TRAINING_CPU_THREADS must be auto or a nonnegative integer')
    if count:
        previous=torch.get_num_threads()
        torch.set_num_threads(count)
        Logger(f'[Training CPU] PyTorch intra-op threads: {previous} -> {count}; tokenizer/Arrow pools unchanged')


def build_optimizer(params, lr: float, optimizer: str = 'adamw', **kwargs) -> torch.optim.Optimizer:
    """按名称统一构建优化器：AdamW / Adafactor / Muon。

    参数:
        params: 可迭代参数（model.parameters() 或 LoRA 参数列表）
        lr: 学习率
        optimizer: 优化器名（adamw / adafactor / muon）
        **kwargs: 透传给具体优化器的额外参数

    说明:
        - AdamW    -> torch.optim.AdamW（保持原有默认行为）
        - Adafactor-> torch.optim.Adafactor（显式 lr，关闭自动相对步长）
        - Muon     -> 隐藏层 2D 参数交给按形状分批的 BatchedMuon；
                      INSTINCT_MUON_BACKEND=native 可切回原实现。1D 参数等
                      交给 AdamW。两类都存在时组合为 CombinedOptimizer 返回。
    """
    named_params = _materialize_named_params(params)
    trainable_params = [param for _, param in named_params]
    name = _OPTIMIZER_ALIASES.get(str(optimizer).strip().lower(), str(optimizer).strip().lower())
    mantissa = bool(kwargs.get('use_mantissa', _muon_mantissa_enabled()))
    momentum_dtype = kwargs.get('momentum_dtype', _muon_momentum_dtype())
    if momentum_dtype == 'bf16' and not mantissa:
        raise ValueError('BF16 Muon momentum requires INSTINCT_MUON_MANTISSA=1')
    if mantissa:
        if name != 'muon' or os.environ.get('INSTINCT_MUON_BACKEND', 'batched').strip().lower() != 'batched':
            raise ValueError('Muon mantissa requires optimizer=muon and INSTINCT_MUON_BACKEND=batched')
        unprotected = [(n, p) for n, p in named_params if not _is_muon_hidden_matrix(n, p)]
        if any(p.dtype != torch.float32 for _, p in unprotected):
            raise ValueError(
                'Muon mantissa does not protect AdamW parameters; embeddings, heads, '
                'norms and biases must stay FP32. Use cast_training_parameters(model, "bf16") '
                'before building the optimizer (shared init_model already does this).'
            )
        _validate_optimizer_param_precision(unprotected, lr)
    else:
        _validate_optimizer_param_precision(named_params, lr)
    if name == 'adamw':
        adam_kwargs = dict(kwargs)
        wd = float(adam_kwargs.get('weight_decay', 0.01))
        has_names = any(bool(n) for n, _ in named_params)
        if has_names and wd > 0.0:
            decay_params, no_decay_params = [], []
            for param_name, param in named_params:
                lower = param_name.lower()
                if param.ndim < 2 or 'embed_tokens' in lower or 'lm_head' in lower or 'norm' in lower:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            if decay_params and no_decay_params:
                adam_kwargs.pop('weight_decay', None)
                return torch.optim.AdamW(
                    [
                        {'params': decay_params, 'weight_decay': wd},
                        {'params': no_decay_params, 'weight_decay': 0.0},
                    ],
                    lr=lr,
                    **adam_kwargs,
                )
        return torch.optim.AdamW(trainable_params, lr=lr, **adam_kwargs)
    if name == 'adafactor':
        if 'relative_step' in inspect.signature(torch.optim.Adafactor.__init__).parameters:
            # 旧版 API（torch < 2.8）：关闭 relative_step / scale_parameter，使 lr 显式生效
            defaults = dict(lr=lr, relative_step=False, scale_parameter=False, warmup_init=False)
            defaults.update(kwargs)
        else:
            # 新版 API（torch >= 2.8）：lr 直接生效，无需额外开关
            defaults = dict(lr=lr)
            defaults.update(kwargs)
        return torch.optim.Adafactor(trainable_params, **defaults)
    if name == 'muon':
        muon_base_kwargs = dict(kwargs)
        adam_betas = tuple(muon_base_kwargs.pop('adam_betas', (0.9, 0.95)))
        adam_weight_decay = float(muon_base_kwargs.pop('adam_weight_decay', 0.0))
        matrix_params = [
            param for param_name, param in named_params
            if _is_muon_hidden_matrix(param_name, param)
        ]
        matrix_ids = {id(param) for param in matrix_params}
        other_params = [param for param in trainable_params if id(param) not in matrix_ids]
        if not matrix_params:
            if mantissa:
                raise ValueError('Muon mantissa requires trainable hidden 2D parameters')
            return torch.optim.AdamW(other_params, lr=lr, betas=adam_betas, weight_decay=adam_weight_decay)
        muon_backend = os.environ.get('INSTINCT_MUON_BACKEND', 'batched').strip().lower()
        if muon_backend not in ('batched', 'native'):
            raise ValueError('INSTINCT_MUON_BACKEND must be batched or native')
        if muon_backend == 'batched':
            from trainer.batched_muon import BatchedMuon
            muon_kwargs = dict(muon_base_kwargs)
            muon_kwargs.setdefault('adjust_lr_fn', 'match_rms_adamw')
            muon_kwargs.setdefault('batch_size', int(os.environ.get('INSTINCT_MUON_BATCH_SIZE', '16')))
            from model.cuda_fastpath import blackwell_training_kernels
            workspace_default = ('256' if matrix_params[0].dtype == torch.float32
                                 and blackwell_training_kernels(matrix_params[0].device) else '64')
            muon_kwargs.setdefault('workspace_mb', float(os.environ.get('INSTINCT_MUON_WORKSPACE_MB', workspace_default)))
            muon_kwargs.setdefault('use_mantissa', _muon_mantissa_enabled())
            muon_kwargs.setdefault('momentum_dtype', momentum_dtype)
            muon_opt = BatchedMuon(matrix_params, lr=lr, **muon_kwargs)
            preallocate = os.environ.get('INSTINCT_MUON_PREALLOCATE', '0')
            if preallocate not in ('0', '1'):
                raise ValueError('INSTINCT_MUON_PREALLOCATE must be 0 or 1')
            if preallocate == '1':
                reserved = muon_opt.reserve_momentum()
                Logger(f'[Muon] preallocated zero momentum: {reserved / 2**30:.3f}GiB; no optimizer step')
            Logger(
                f'[Muon] shape-batched BF16 updates: batch_size<={muon_opt.batch_size}, '
                f'temporary workspace target={muon_opt.workspace_bytes / 2**20:g}MiB, '
                f"mantissa={'on' if muon_opt.use_mantissa else 'off'}, "
                f"momentum_storage={muon_opt.momentum_dtype if muon_opt.use_mantissa else matrix_params[0].dtype}"
            )
            if muon_opt.use_mantissa:
                Logger('[Muon] experimental split weights: BF16 high bits + uint16 low bits, '
                       f'{momentum_dtype} momentum storage with FP32 update arithmetic; '
                       'forward weights truncate toward zero. '
                       'Full-pretraining quality versus FP32 master weights is not established.')
            Logger(
                '[Muon] CUDA kernels: NS=' + os.environ.get('INSTINCT_MUON_NS_BACKEND', 'auto')
                + ', fused_updates=' + os.environ.get('INSTINCT_MUON_FUSED_UPDATES', 'auto')
                + '; auto selects validated Blackwell/PyTorch shapes, otherwise torch. '
                'NS graphs exclude LR, parameters and momentum.'
            )
        elif hasattr(torch.optim, 'Muon'):
            muon_kwargs = dict(muon_base_kwargs)
            if 'adjust_lr_fn' in inspect.signature(torch.optim.Muon.__init__).parameters:
                muon_kwargs.setdefault('adjust_lr_fn', 'match_rms_adamw')
            muon_opt = torch.optim.Muon(matrix_params, lr=lr, **muon_kwargs)
        else:
            muon_kwargs = dict(muon_base_kwargs)
            muon_kwargs.setdefault('adjust_lr_fn', 'match_rms_adamw')
            muon_opt = MuonOptimizer(matrix_params, lr=lr, **muon_kwargs)
        if muon_backend == 'native':
            from trainer.batched_muon import reject_mantissa_state
            muon_opt.register_load_state_dict_pre_hook(reject_mantissa_state)
        if not other_params:
            return muon_opt
        return CombinedOptimizer([
            muon_opt,
            torch.optim.AdamW(other_params, lr=lr, betas=adam_betas, weight_decay=adam_weight_decay),
        ])
    raise ValueError(f"未知优化器: {optimizer}，可选: adamw / adafactor / muon")


def _checkpoint_state(value):
    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
    raw_value = getattr(raw_value, '_orig_mod', raw_value)
    if isinstance(raw_value, torch.nn.Module):
        return raw_value.state_dict(keep_vars=True)
    return raw_value.state_dict()


def _checkpoint_to_cpu(value, tensors):
    # state_dict() can expose live tensors even when the model or optimizer is on CPU.
    if isinstance(value, torch.Tensor):
        key = id(value)
        if key not in tensors:
            # keep_vars=True lets tied parameters share one CPU copy.
            tensors[key] = value.detach().to(device='cpu', copy=True)
        return tensors[key]
    if isinstance(value, dict):
        result = copy(value)
        for key, item in value.items():
            result[key] = _checkpoint_to_cpu(item, tensors)
        if hasattr(value, '_metadata'):
            result._metadata = deepcopy(value._metadata)
        return result
    if isinstance(value, list):
        return [_checkpoint_to_cpu(item, tensors) for item in value]
    if type(value) is tuple:
        return tuple(_checkpoint_to_cpu(item, tensors) for item in value)
    return deepcopy(value)


def _checkpoint_snapshot(lm_config, model, optimizer, epoch, step, wandb, extra):
    run = wandb.get_run() if wandb and hasattr(wandb, 'get_run') else wandb
    data = {
        'model': dict(_checkpoint_state(model)),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'step': step,
        'world_size': dist.get_world_size() if dist.is_initialized() else 1,
        'wandb_id': getattr(run, 'id', None),
        'config': lm_config.to_dict(),
    }
    for key, value in extra.items():
        if value is not None:
            data[key] = _checkpoint_state(value) if hasattr(value, 'state_dict') else value
    return _checkpoint_to_cpu(data, {})


def _write_checkpoint(base_path, snapshot, output_path=None, lora_save=False):
    # Stage all files before publication. Replace the resume file last so a
    # failed serialization never overwrites the last resumable checkpoint.
    artifacts = []

    def stage(path, value, *, json_file=False):
        mode = 'w' if json_file else 'wb'
        encoding = 'utf-8' if json_file else None
        with tempfile.NamedTemporaryFile(
            mode=mode, encoding=encoding, dir=os.path.dirname(path),
            prefix=os.path.basename(path) + '.', suffix='.tmp', delete=False,
        ) as handle:
            artifacts.append((handle.name, path))
            if json_file:
                json.dump(value, handle, ensure_ascii=False, indent=2)
            else:
                torch.save(value, handle)

    try:
        export_dtype = (
            torch.bfloat16
            if any(t.is_floating_point() and t.dtype == torch.bfloat16 for t in snapshot['model'].values())
            else torch.float16
        )
        converted = {}
        weights = {}
        for key, tensor in snapshot['model'].items():
            if tensor.is_floating_point():
                if id(tensor) not in converted:
                    converted[id(tensor)] = tensor.to(export_dtype)
                tensor = converted[id(tensor)]
            weights[key] = tensor
        del converted
        checkpoint_weights = base_path + '.pth'
        stage(checkpoint_weights, weights)
        if output_path is not None and os.path.abspath(output_path) != os.path.abspath(checkpoint_weights):
            if lora_save:
                output_weights = {
                    key: (tensor.to(export_dtype) if tensor.is_floating_point() else tensor)
                    for key, tensor in weights.items()
                    if '.lora.' in key or key.startswith('lora.')
                }
            else:
                output_weights = {
                    key: (tensor.to(export_dtype) if tensor.is_floating_point() else tensor)
                    for key, tensor in weights.items()
                }
            stage(output_path, output_weights)
            del output_weights
        del weights
        stage(base_path + '.json', snapshot['config'], json_file=True)
        stage(base_path + '_resume.pth', snapshot)
        for temporary, path in artifacts:
            os.replace(temporary, path)
    finally:
        for temporary, _ in artifacts:
            try:
                os.remove(temporary)
            except FileNotFoundError:
                pass


def _checkpoint_name(lm_config, weight):
    moe_suffix = '_moe' if lm_config.use_moe else ''
    return f'{weight}_{lm_config.hidden_size}{moe_suffix}'


def lm_checkpoint(lm_config, weight: str = 'full_sft', model=None, optimizer=None, epoch: int = 0, step: int = 0, wandb=None, save_dir: str = './checkpoints', **kwargs):
    """Load a resume checkpoint, or synchronously save one for direct callers."""
    os.makedirs(save_dir, exist_ok=True)
    base_path = os.path.join(save_dir, _checkpoint_name(lm_config, weight))
    if model is not None:
        snapshot = _checkpoint_snapshot(lm_config, model, optimizer, epoch, step, wandb, kwargs)
        _write_checkpoint(base_path, snapshot)
        return

    resume_path = base_path + '_resume.pth'
    if not os.path.exists(resume_path):
        return None
    ckp_data = torch.load(resume_path, map_location='cpu')
    saved_ws = ckp_data.get('world_size', 1)
    current_ws = dist.get_world_size() if dist.is_initialized() else 1
    if saved_ws != current_ws:
        ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
        data_config = ckp_data.get('data_config')
        if data_config and data_config.get('epoch_steps'):
            data_config['epoch_steps'] = data_config['epoch_steps'] * saved_ws // current_ws
        Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
    return ckp_data


_checkpoint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint')
_pending_checkpoint = None


def wait_for_checkpoint():
    """Wait for the submitted checkpoint and propagate its write error."""
    global _pending_checkpoint
    if _pending_checkpoint is not None:
        future, _pending_checkpoint = _pending_checkpoint, None
        future.result()


def save_training_checkpoint(args, lm_config, *, weight, model, optimizer, epoch, step,
                             scaler=None, wandb=None, lora_save=False, wait=False, **extra):
    """Snapshot at the optimizer boundary, then write using one background worker."""
    global _pending_checkpoint
    # Bound host memory to one snapshot, even when disk is slower than training.
    try:
        wait_for_checkpoint()
    except Exception as exc:
        Logger(f'[Checkpoint] Previous save failed: {exc}. Saving epoch={epoch + 1}, step={step}.')
    os.makedirs('./checkpoints', exist_ok=True)
    name = _checkpoint_name(lm_config, weight)
    snapshot = _checkpoint_snapshot(lm_config, model, optimizer, epoch, step, wandb,
                                    dict(extra, scaler=scaler))
    _pending_checkpoint = _checkpoint_executor.submit(
        _write_checkpoint, os.path.abspath(f'./checkpoints/{name}'), snapshot,
        os.path.abspath(os.path.join(args.save_dir, name + '.pth')), lora_save,
    )
    if wait:
        wait_for_checkpoint()


def pause_save_checkpoint(args, lm_config, **state):
    """Publish the checkpoint for this pause before acknowledging the request."""
    save_training_checkpoint(args, lm_config, wait=True, **state)


def checkpoint_after_update(args, lm_config, profiler, *, periodic, **state):
    from trainer.trainer_cli import (
        PAUSE_EXIT_CODE, broadcast_pause_flag, clear_pause_request, pause_requested,
    )

    if pause_requested(args):
        saved = False
        if is_main_process():
            try:
                clear_pause_request(args)
                pause_save_checkpoint(args, lm_config, **state)
                saved = True
            except Exception as exc:
                Logger(f'[Checkpoint] Pause save failed: {exc}. Training will continue.')
        if broadcast_pause_flag(args, saved):
            profiler.finish()
            Logger('[PAUSED] Training paused \u2014 resume checkpoint saved.')
            sys.exit(PAUSE_EXIT_CODE)
    if periodic and is_main_process():
        save_training_checkpoint(args, lm_config, **state)


def checkpoint_due(args, step, start_step):
    """At an optimizer boundary, check whether this update crossed a save interval."""
    previous_step = max(start_step, step - args.accumulation_steps)
    return previous_step // args.save_interval < step // args.save_interval


def configure_moe_training_router(config, *, norm_topk_prob=None, top_k=None):
    """Apply an explicit new-stage migration after restoring the base config."""
    if norm_topk_prob is not None or top_k is not None:
        if not config.use_moe:
            raise ValueError('Router migration requires a MoE model')
        if top_k is not None and not 1 <= top_k <= config.num_experts:
            raise ValueError('Router top-k must be between 1 and the saved number of experts')
    if top_k is not None:
        previous_k = config.num_experts_per_tok
        config.num_experts_per_tok = top_k
        Logger(f'[MoE Router] explicit migration: top-k={previous_k} -> {top_k}')
    if norm_topk_prob is not None:
        previous = config.norm_topk_prob
        config.norm_topk_prob = bool(norm_topk_prob)
        Logger(
            f'[MoE Router] explicit migration: norm_topk_prob={previous}'
            f' -> {config.norm_topk_prob}; expert output scaling changes. '
            'Validate this new training stage before extending its budget.'
        )
    if (config.use_moe and config.num_experts_per_tok == 1
            and config.norm_topk_prob):
        Logger(
            '[MoE Router] WARNING: normalized top-1 weights are constant (p/p). '
            'The router receives effectively no language-model loss gradient. '
            'Keeping legacy checkpoint behavior. For a new pretrain/CPT/SFT '
            'stage, use --moe_router_norm_topk_prob 0 with --from_resume 0; '
            'use a new --save_weight and validate adaptation first.'
        )


def validate_tokenizer_vocab_size(tokenizer, vocab_size, *, source: str = 'model') -> None:
    """Reject tokenizer/model vocabulary mismatches before training or inference corrupts weights."""
    if vocab_size is None or tokenizer is None or isinstance(tokenizer, (str, bytes)):
        return
    tok_vocab = None
    raw = getattr(tokenizer, 'raw', None)
    if raw is not None and hasattr(raw, 'get_vocab_size'):
        tok_vocab = int(raw.get_vocab_size())
    elif hasattr(tokenizer, 'vocab_size') or hasattr(tokenizer, 'get_vocab'):
        if hasattr(tokenizer, '__len__'):
            tok_vocab = int(len(tokenizer))
        elif getattr(tokenizer, 'vocab_size', None) is not None:
            tok_vocab = int(tokenizer.vocab_size)
    if tok_vocab is not None and tok_vocab != int(vocab_size):
        raise ValueError(
            f"Tokenizer vocabulary size ({tok_vocab}) does not match {source} vocab_size ({int(vocab_size)}). "
            "Pass the matching --tokenizer_path / --load_from (e.g. ./model_v3 for 24576-vocab V3 models, "
            "./model for 6400-vocab V1/V2 models)."
        )


def init_model(lm_config, from_weight: str = 'pretrain', tokenizer_path: str = './model', save_dir: str = './out', device: str = 'cuda', *, router_norm_topk_prob=None, router_top_k=None) -> tuple:
    restored_config = restore_config_from_weight(lm_config, from_weight, save_dir=save_dir)
    if restored_config is not lm_config:
        if type(restored_config) is not type(lm_config):
            raise ValueError(
                "Base weight architecture differs from the selected model architecture; "
                "select the matching architecture before loading this checkpoint."
            )
        # Keep the object identity because training callers retain ``lm_config``
        # for checkpoint naming/saving after ``init_model`` returns.
        lm_config.__dict__.clear()
        lm_config.__dict__.update(restored_config.__dict__)
    configure_moe_training_router(lm_config, norm_topk_prob=router_norm_topk_prob, top_k=router_top_k)
    if getattr(lm_config, 'flash_attn', False):
        # An optional-package import failure inside a checkpoint region makes
        # Dynamo leave that region eager, including FP8 casts in every layer.
        # Resolve once in setup, before the trainer wraps the model in compile.
        from model.flash_attn_4 import resolve_flash_attn
        resolve_flash_attn()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    validate_tokenizer_vocab_size(tokenizer, getattr(lm_config, 'vocab_size', None), source='model')
    architecture = getattr(lm_config, 'model_architecture', 'standard')
    _, model_cls = _architecture_classes(architecture)
    model = model_cls(lm_config)

    if from_weight != 'none':
        if from_weight.endswith('.pth'):
            weight_path = from_weight
        else:
            moe_suffix = '_moe' if lm_config.use_moe else ''
            weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=device)
        if architecture == 'recurrsive_instinct':
            model.load_pretrained_weights(weights)
        else:
            model.load_state_dict(weights, strict=False)

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    param_dtype = getattr(lm_config, 'param_dtype', 'fp32')
    model = cast_training_parameters(model, param_dtype)
    return model.to(device), tokenizer


class SkipBatchSampler(Sampler):
    """断点续训采样器：跳过前 skip_batches 个 batch，从上次中断处继续产出。

    参数:
        sampler: 底层采样器（DistributedSampler 或索引列表）
        batch_size: 每个 batch 的样本数
        skip_batches: 需要跳过的 batch 数（由上次中断的 step 换算而来）
    """

    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


class LMForRewardModel:
    """通用对话模型奖励打分器（用于 PPO / GRPO 等 RL 阶段）。

    参数:
        model_path: HuggingFace 模型路径
        device: 运行设备
        dtype: 推理精度

    说明:
        get_score 拼接对话历史与回复后调用模型的 get_score 打分，
        并将结果裁剪到 [-3, 3] 区间。
    """

    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)

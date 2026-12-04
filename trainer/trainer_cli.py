"""
训练 CLI 公共工具：提取 8 个训练脚本中重复的参数解析 / 环境初始化 / 调度 / 更新样板代码。

集中管理训练脚本共用的 argparse 参数、分布式与随机种子初始化、混合精度上下文、
wandb（SwanLab）日志初始化、余弦 LR 调度、GradScaler 参数更新与 epoch 末尾的
残余梯度冲刷，供后续各 train_*.py 重构后统一调用，保证行为与现有内联代码完全一致。
"""
import os
import sys
import math

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import torch
import torch.distributed as dist
from contextlib import nullcontext
from trainer.trainer_utils import (
    Logger, get_lr, is_main_process, init_distributed_mode, setup_seed,
)

# 暂停退出码：与 0=成功 / 非0=失败 相区分，供 WebUI 识别“已暂停”状态。
PAUSE_EXIT_CODE: int = 42


def _apply_bucket_cuda_memory_limit(args) -> float | None:
    """Make the auto-bucket per-card setting an allocator limit, not a hint."""
    if not (
        bool(getattr(args, 'sequence_packing', 0))
        and str(getattr(args, 'sequence_packing_mode', 'fixed')) == 'bucket'
        and torch.cuda.is_available()
        and str(getattr(args, 'device', '')).startswith('cuda')
    ):
        return None
    from scripts.data_loader.sequence_bucket import BUCKET_MEMORY_SAFETY_GB

    device = torch.device(args.device)
    properties = torch.cuda.get_device_properties(device)
    total_bytes = int(properties.total_memory)
    target_gb = float(getattr(args, 'bucket_gpu_memory_gb', 16.0))
    if not math.isfinite(target_gb) or target_gb <= 0:
        raise ValueError('--bucket_gpu_memory_gb must be a positive finite number')
    requested_gb = target_gb
    gib = 1024 ** 3
    from trainer.windows_gpu_memory import local_memory_budget, training_memory_target
    driver_info = local_memory_budget(getattr(properties, 'name', None))
    if driver_info:
        target_gb = training_memory_target(target_gb, total_bytes,
            reserved_bytes=torch.cuda.memory_reserved(device), driver_info=driver_info,
            safety_gb=BUCKET_MEMORY_SAFETY_GB)
        setattr(args, 'bucket_driver_budget_gb', driver_info['budget'] / gib)
        Logger(f'[Packing WDDM Budget] process_budget={driver_info["budget"] / gib:.2f}GiB, '
               f'current_usage={driver_info["current_usage"] / gib:.2f}GiB; target={target_gb:.2f}GiB')
    if target_gb <= BUCKET_MEMORY_SAFETY_GB:
        raise RuntimeError('GPU memory budget is smaller than the training safety reserve')
    # Context/cuBLAS/NCCL allocations are not all controlled by the caching
    # allocator, so keep the same safety reserve used by the batch estimator.
    allocator_bytes = min(
        total_bytes,
        max(0.25, target_gb - BUCKET_MEMORY_SAFETY_GB) * gib,
    )
    fraction = min(1.0, allocator_bytes / total_bytes)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    limit_gb = allocator_bytes / gib
    setattr(args, 'bucket_allocator_limit_gb', limit_gb)
    Logger(
        f'[Packing VRAM Limit] device={device}, requested={requested_gb:g}GiB, '
        f'allocator_limit={limit_gb:.2f}GiB, physical={total_bytes / gib:.2f}GiB'
    )
    return limit_gb


def build_trainer_parser(description: str, *, defaults: dict | None = None) -> argparse.ArgumentParser:
    """构建训练脚本共用的命令行参数解析器。

    参数:
        description: argparse 描述文本（各训练脚本传入自己的名称）
        defaults: 各训练脚本的默认值覆盖（save_weight / epochs / batch_size / learning_rate 等按脚本不同）

    返回:
        已注册全部公共参数的 ArgumentParser；调用方随后自行 add_argument 脚本专属参数
        （如 --data_path / --beta / --lora_name / --student_hidden_size 等）并 parse_args。

    说明:
        公共参数与 train_pretrain.py 的登记保持一致（参数名 / 默认值 / choices / help 逐字照搬），
        训练脚本差异仅通过 defaults 覆盖默认值，不改变参数语义。
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--autotune_profile', default=None,
                        help='本机 pretrain profile.json（实测验收或手动固定配置）')
    parser.add_argument('--autotune_trial', default=None, help=argparse.SUPPRESS)
    parser.add_argument("--save_dir", type=str, default="./out", help="模型保存目录")
    parser.add_argument("--tokenizer_path", type=str, default="./model", help="分词器目录（V1/V2 默认 ./model，V3 传 ./model_v3）")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument(
        "--warmup_ratio", type=float, default=0.0,
        help="线性 LR warmup 占总 micro-steps 的比例；0 保持旧版无 warmup 行为",
    )
    parser.add_argument(
        "--warmup_steps", type=int, default=0,
        help="显式 warmup micro-steps；大于 0 时优先于 --warmup_ratio",
    )
    parser.add_argument(
        "--min_lr_ratio", type=float, default=0.1,
        help="余弦衰减末端 LR / peak LR（默认 0.1）",
    )
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adafactor", "muon"], help="优化器类型（adamw / adafactor / muon）")
    parser.add_argument('--muon_mantissa', type=int, choices=[0, 1], default=None,
                        help='可选 Muon BF16+uint16 补偿权重；需 param_dtype=bf16；省略时沿用环境变量')
    parser.add_argument('--muon_momentum_dtype', choices=['fp32', 'bf16'], default=None,
                        help='补偿权重模式的动量存储精度；默认 FP32，BF16 为可选项')
    parser.add_argument('--muon_batch_size', type=int, default=None,
                        help='Muon 每块矩阵数上限；0 或省略沿用环境变量/默认 16')
    parser.add_argument('--muon_workspace_mb', type=float, default=None,
                        help='Muon 临时工作区预算 MiB；0 或省略沿用环境变量/平台默认')
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="激活层计算精度（bfloat16/float16/fp32）")
    parser.add_argument("--param_dtype", type=str, default="fp32", choices=["fp32", "bf16", "fp16"], help="模型参数精度（fp32=主权重，bf16/fp16=训练时权重直接 cast）")
    parser.add_argument("--kv_cache_dtype", type=str, default="fp32", choices=["fp32", "bf16", "fp16", "fp8_e4m3", "fp8_e5m2"], help="KV Cache 精度（fp8 时缓存量化，decode 带宽减半）")
    parser.add_argument(
        "--fp8_training", type=str, default="off",
        choices=["off", "tensorwise", "rowwise", "rowwise_with_gw_hp"],
        help="TorchAO FP8 Linear 训练方案（off=关闭；tensorwise=最快；rowwise=更稳健）",
    )
    parser.add_argument(
        "--fp8_filter", type=str, default="auto", choices=["auto", "eligible"],
        help="FP8 Linear 筛选（auto=跳过预计无加速的小 GEMM；eligible=转换全部尺寸兼容层）",
    )
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument(
        '--bucket_loader_workers', default=-1, type=int,
        help='Bucket 训练 DataLoader 进程数（-1=自动；Windows 默认 0，避免每个 worker 重复提交 PyTorch 内存）',
    )
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument(
        '--seq_bucket', default=2, type=int,
        help='Sequence packing 自动长度桶数量；使用排序 + DP + 斜率优化求桶边界',
    )
    parser.add_argument(
        '--bucket_gpu_memory_gb', default=16.0, type=float,
        help='自动长度桶的单卡显存硬预算（GiB）；按匹配的实测曲线或保守模型估算，并保留编译/临时张量空间；续训继承已保存预算',
    )
    parser.add_argument(
        '--bucket_token_budget', default=0, type=int,
        help='每卡每步 packed token 硬上限（0=按模型和显存自动计算；正数=显式覆盖）',
    )
    parser.add_argument(
        '--bucket_max_seq_len', default=16384, type=int,
        help='自动长度桶允许的最大单样本 token 数；SFT 超限样本整条丢弃（默认 16384）',
    )
    parser.add_argument(
        '--bucket_large_threshold', default=8192, type=int,
        help='大桶集中训练阈值（token）；长度严格超过该值的桶会排在每个 epoch 开头，阶段结束后释放其专属 GPU 内存',
    )
    parser.add_argument(
        '--sequence_packing_mode', default='fixed', choices=['fixed', 'bucket'],
        help='Packing 形式：fixed=原固定长度；bucket=实验性自动长度桶',
    )
    parser.add_argument(
        '--sequence_packing', '--packing', dest='sequence_packing',
        default=0, type=int, choices=[0, 1],
        help='Pretrain/SFT 序列 packing（1=把完整样本装入定长 block，显著减少 padding）',
    )
    parser.add_argument(
        '--packing_batch_size', default=1000, type=int,
        help='首次构建 packing Arrow cache 时每批处理的原始样本数',
    )
    parser.add_argument(
        '--packing_num_proc', default=0, type=int,
        help='Bucket token 统计和桶内 packing 的并行进程数（0=自动；Windows 为避免提交内存耗尽，最多使用 4）',
    )
    parser.add_argument(
        '--data_cache_max_gb', default=float(os.environ.get('INSTINCT_DATA_CACHE_MAX_GB', 5.0)),
        type=float,
        help='可重建数据集/Arrow 缓存总上限（GB，默认 5；0=不限制）。超限时按 LRU 淘汰，允许重计算',
    )
    parser.add_argument(
        '--dataset_streaming', default='auto', choices=['auto', 'on', 'off'],
        help='大 JSONL 有界分片加载：auto=缓存预算无法容纳整库时启用；on/off=强制开关',
    )
    parser.add_argument(
        '--streaming_chunk_mb', default=1024, type=int,
        help='流式预训练每次展开的源 JSONL 分片大小（MiB，默认 1024）',
    )
    parser.add_argument(
        '--streaming_prefetch_chunks', default=1, type=int, choices=[0, 1],
        help='流式预训练时在后台线程 packing 下一分片（0=关，1=开；默认 1）',
    )
    parser.add_argument(
        '--cache_build_mode', default='inline', choices=['inline', 'spawn'],
        help='Arrow/packing 构建方式：inline=当前进程串行构建（Windows安全默认）；spawn=独立子进程',
    )
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--use_recurrsive', default=0, type=int, choices=[0, 1], help="是否使用RecurrsiveInstinct latent recurrent-depth架构（0=否，1=是）")
    parser.add_argument('--model_architecture', default=None, choices=['standard', 'linear', 'recurrsive_instinct'], help="模型主干（默认读取config；--use_recurrsive 1启用RecurrsiveInstinct）")
    parser.add_argument('--loop_iters', default=None, type=int, help="推理默认/训练目标平均递归次数 r-bar")
    parser.add_argument('--recurrent_layers', default=None, type=int, help="共享 recurrent core 内的 Transformer 层数")
    parser.add_argument('--prelude_layers', default=None, type=int, help="Prelude 独立层数")
    parser.add_argument('--coda_layers', default=None, type=int, help="Coda 独立层数")
    parser.add_argument('--mean_backprop_depth', default=None, type=int, help="仅对最后 k 次递归反向传播")
    parser.add_argument('--recurrence_sampling', default=None, choices=['lognormal_poisson', 'fixed'], help="训练递归深度采样分布")
    parser.add_argument('--recurrence_log_normal_sigma', default=None, type=float, help="log-normal Poisson 的 sigma")
    parser.add_argument('--max_recurrence', default=None, type=int, help="随机递归深度安全上限")
    parser.add_argument('--state_init_std', default=None, type=float, help="截断高斯 latent 初态标准差")
    parser.add_argument('--embedding_scale', default=None, type=float, help="token embedding 输出缩放；默认 sqrt(hidden_size)")
    parser.add_argument('--use_input_injection', default=None, type=int, choices=[0, 1], help="每轮通过拼接适配器重新注入 Prelude 表示")
    parser.add_argument('--residual_type', default=None, choices=['standard', 'mhc', 'attnres'], help="残差拓扑（默认读取config或standard）")
    parser.add_argument('--hc_mult', default=None, type=int, help="mHC并行残差流数量")
    parser.add_argument('--hc_sinkhorn_iters', default=None, type=int, help="mHC Sinkhorn-Knopp迭代次数")
    parser.add_argument('--hc_eps', default=None, type=float, help="mHC数值稳定项")
    parser.add_argument('--attnres_variant', default=None, choices=['full', 'block'], help="Attention Residuals变体")
    parser.add_argument('--attnres_block_size', default=None, type=int, help="Block AttnRes块大小（按Attention/MLP子层计）")
    parser.add_argument('--depth_reward', default=-1.0, type=float, help="已弃用的LoopUS参数；RecurrsiveInstinct忽略")
    parser.add_argument('--distill_weight', default=-1.0, type=float, help="已弃用的LoopUS参数；RecurrsiveInstinct忽略")
    parser.add_argument('--distill_temperature', default=2.0, type=float, help="自蒸馏温度T（软化教师/学生分布）")
    parser.add_argument('--teacher_stop_grad', default=1, type=int, choices=[0, 1], help="教师logits是否stop-grad（1=是，0=否）")
    parser.add_argument('--depth_gain_reward', default=0.0, type=float, help="已弃用的LoopUS参数；RecurrsiveInstinct忽略")
    parser.add_argument('--exit_in_training', default=-1, type=int, choices=[-1, 0, 1], help="已弃用的LoopUS参数；RecurrsiveInstinct忽略")
    parser.add_argument('--n_supervision', default=-1, type=int, help="已弃用的LoopUS参数；请使用--mean_backprop_depth")
    parser.add_argument('--early_exit', default=0, type=int, choices=[0, 1], help="启用Early Exit训练（0=否，1=是）")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="Instinct-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--use_grad_checkpoint", default=0, type=int, choices=[0, 1, 2, 3, 4], help="梯度检查点模式（0=关闭, 1=仅重算Attention核心, 2=整层, 3=Dense保留GEMM/融合Attention, 4=Dense预算selective：按桶保留Attention或KV及部分gate/up；3/4仅standard主干与残差）")
    parser.add_argument("--compile_mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"], help="torch.compile 模式（default=Triton 编译；reduce-overhead=叠加 CUDA graph，小模型首选；max-autotune=极限调优，编译极慢）")
    parser.add_argument(
        "--profile", type=str, default="off", choices=["off", "timing", "torch"],
        help="训练性能分析（timing=低开销阶段计时；torch=额外导出短窗口算子 trace）",
    )
    parser.add_argument("--profile_interval", type=int, default=100, help="timing profiler 汇总间隔")
    parser.add_argument("--profile_warmup", type=int, default=10, help="启动/续训后跳过的 profiler 预热步数")
    parser.add_argument("--profile_active_steps", type=int, default=5, help="torch profiler trace 采集步数")
    parser.add_argument("--profile_dir", type=str, default="./profiler_traces", help="PyTorch profiler trace 输出目录")
    parser.add_argument('--config_path', default='', type=str, help="JSON配置文件路径")
    parser.add_argument('--pause_file', type=str, default='./checkpoints/.pause_request', help='暂停请求标记文件；存在时在下个 step 边界保存检查点并退出(码42)')
    if defaults is not None:
        parser.set_defaults(**defaults)
    return parser


def add_moe_router_migration_arg(parser):
    """Pretrain/CPT and full SFT can explicitly adapt a legacy router."""
    parser.add_argument(
        '--moe_router_top_k', type=int, default=None,
        help='显式迁移基座的每token激活专家数；范围1到基座专家总数，仅用于新训练阶段',
    )
    parser.add_argument(
        '--moe_router_norm_topk_prob', type=int, choices=[0, 1], default=None,
        help='显式覆盖基座路由归一化；top-1新训练用0。改变专家输出幅度，仅用于新阶段，不能与from_resume=1同时使用',
    )


def validate_moe_router_migration(args):
    top_k = getattr(args, 'moe_router_top_k', None)
    if top_k is not None and top_k < 1:
        raise ValueError('--moe_router_top_k must be a positive integer')
    if ((getattr(args, 'moe_router_norm_topk_prob', None) is not None
         or getattr(args, 'moe_router_top_k', None) is not None)
            and args.from_resume):
        raise ValueError(
            'Router migration cannot use --from_resume 1. Start a new stage '
            'with --from_weight, --from_resume 0 and a new --save_weight; '
            'ordinary resume must preserve the saved routing semantics.'
        )


def broadcast_pause_flag(args, flag):
    """Use rank zero's decision at the same update boundary on every rank."""
    if not dist.is_initialized():
        return flag
    device = args.device if dist.get_backend() == 'nccl' else 'cpu'
    status = torch.tensor(flag, device=device)
    dist.broadcast(status, src=0)
    return bool(status.item())


def pause_requested(args) -> bool:
    """Read the pause request on rank zero and share it with all ranks."""
    requested = (not dist.is_initialized() or dist.get_rank() == 0) and os.path.exists(args.pause_file)
    return broadcast_pause_flag(args, requested)


def clear_pause_request(args) -> None:
    """删除暂停请求标记文件（--pause_file），防止残留标记在下次启动时误触发暂停。

    参数:
        args: argparse 解析出的命令行参数对象（需含 pause_file）

    说明:
        标记文件已不存在时静默通过（FileNotFoundError 忽略），保证重复清理 / 陈旧标记安全。
    """
    try:
        os.remove(args.pause_file)
    except FileNotFoundError:
        pass


def setup_dist_and_seed(args) -> int:
    """初始化分布式环境与随机种子，返回本地 rank（local_rank）。

    参数:
        args: argparse 解析出的命令行参数对象（DDP 时其 device 会被改写为 cuda:{local_rank}）

    返回:
        local_rank：非 DDP 模式为 0；DDP 模式下为当前进程的 LOCAL_RANK。

    说明:
        先 init_distributed_mode() 初始化进程组；已初始化时把 args.device 指向当前卡；
        随机种子 = 42 + 全局 rank，保证各进程采样一致。
    """
    from scripts.muon_controls import apply_cli_options
    apply_cli_options(args)
    from trainer.autotune_config import apply_profile
    apply_profile(args)
    if getattr(args, 'autotune_trial', None):
        from trainer.autotune_trial import prepare_trial
        prepare_trial(args)
    if getattr(args, 'use_compile', 0):
        from model.compile_policy import configure_compile_limits
        configure_compile_limits()
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    _apply_bucket_cuda_memory_limit(args)
    cache_max_gb = float(getattr(args, 'data_cache_max_gb', 5.0))
    if cache_max_gb < 0:
        raise ValueError('--data_cache_max_gb must be >= 0')
    os.environ['INSTINCT_DATA_CACHE_MAX_GB'] = str(cache_max_gb)
    os.environ['INSTINCT_CACHE_BUILD_MODE'] = str(
        getattr(args, 'cache_build_mode', 'inline')
    )
    if not dist.is_initialized() or dist.get_rank() == 0:
        from scripts.data_loader.cache_budget import GIB, enforce_cache_budget
        report = enforce_cache_budget(max_gb=cache_max_gb)
        if report['budget_bytes'] is not None:
            Logger(
                f"[Data cache] budget={report['budget_bytes'] / GIB:.2f} GiB, "
                f"usage={report['after_bytes'] / GIB:.2f} GiB, "
                f"evicted={report['removed_bytes'] / GIB:.2f} GiB"
            )
    if dist.is_initialized():
        dist.barrier()
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    return local_rank


def build_autocast_ctx(args):
    """按 args.device / args.dtype 构建混合精度上下文管理器。

    参数:
        args: argparse 解析出的命令行参数对象（需含 device / dtype）

    返回:
        CPU 或 fp32 时返回 nullcontext()，否则返回 torch.cuda.amp.autocast(dtype=dtype)。
    """
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'fp32': torch.float32}[args.dtype]
    return nullcontext() if device_type == "cpu" or args.dtype == "fp32" else torch.cuda.amp.autocast(dtype=dtype)


def init_wandb_logger(args, ckp_data=None, *, project=None, run_name=None):
    """按需初始化 wandb（SwanLab）日志器。

    参数:
        args: argparse 解析出的命令行参数对象（需含 use_wandb / wandb_project / epochs / batch_size / learning_rate）
        ckp_data: resume 检查点数据（含 'wandb_id' 时按 must 模式续跑同一实验）
        project: 覆盖 wandb_project 的显式项目名（默认 args.wandb_project）
        run_name: 覆盖默认实验名的显式名称（默认 Instinct-Epoch-{epochs}-BatchSize-{batch_size}-LearningRate-{learning_rate}）

    返回:
        未启用 wandb 或非主进程时返回 None；否则返回已 init 的 swanlab 模块对象。
    """
    if not args.use_wandb or not is_main_process():
        return None
    import swanlab as wandb
    wandb_id = ckp_data.get('wandb_id') if ckp_data else None
    resume = 'must' if wandb_id else None
    name = run_name or f"Instinct-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
    wandb.init(project=project or args.wandb_project, name=name, id=wandb_id, resume=resume)
    return wandb


def resolve_warmup_steps(total_steps: int, args) -> int:
    """Resolve explicit steps or a ratio into a valid global warmup length."""
    explicit = int(getattr(args, "warmup_steps", 0))
    ratio = float(getattr(args, "warmup_ratio", 0.0))
    if explicit < 0:
        raise ValueError("warmup_steps must be non-negative")
    if not 0.0 <= ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    warmup = explicit if explicit > 0 else round(total_steps * ratio)
    if warmup >= total_steps:
        raise ValueError("warmup must be shorter than the complete training schedule")
    return warmup


def set_cosine_lr(optimizer, epoch, step, iters, args) -> None:
    """余弦退火学习率调度：按全局步数更新优化器各参数组的 lr。

    参数:
        optimizer: 优化器（遍历其 param_groups 写回 'lr'）
        epoch: 当前轮数（从 0 起）
        step: 本 epoch 内步数（从 1 起）
        iters: 本 epoch 总步数（含断点续训跳过的步数）
        args: argparse 解析出的命令行参数对象（需含 epochs / learning_rate）
    """
    total_steps = args.epochs * iters
    warmup_steps = resolve_warmup_steps(total_steps, args)
    lr = get_lr(
        epoch * iters + step,
        total_steps,
        args.learning_rate,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(getattr(args, "min_lr_ratio", 0.1)),
    )
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def set_cosine_lr_progress(optimizer, progress: int, total: int, args) -> None:
    """Token-progress variant used when chunk counts are not materialized ahead.

    ``warmup_ratio`` maps naturally to tokens. Explicit ``warmup_steps`` keeps
    its historical micro-step meaning and is therefore rejected for this mode.
    """
    total = int(total)
    if total <= 0:
        raise ValueError("total progress must be positive")
    if int(getattr(args, "warmup_steps", 0)) > 0:
        raise ValueError(
            "--warmup_steps is step-based and cannot be used with dataset streaming; "
            "use --warmup_ratio instead"
        )
    ratio = float(getattr(args, "warmup_ratio", 0.0))
    if not 0.0 <= ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    warmup = round(total * ratio)
    lr = get_lr(
        progress, total, args.learning_rate,
        warmup_steps=warmup,
        min_lr_ratio=float(getattr(args, "min_lr_ratio", 0.1)),
    )
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def step_with_scaler(scaler, optimizer, params, grad_clip) -> None:
    """GradScaler 完整参数更新：反缩放 → 裁剪梯度 → 更新参数 → 清空梯度。

    参数:
        scaler: torch.cuda.amp.GradScaler
        optimizer: 优化器
        params: 参与梯度裁剪的参数（如 model.parameters() 或 lora_params）
        grad_clip: 梯度裁剪阈值
    """
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(params, grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def flush_remaining_grad(scaler, optimizer, params, grad_clip, last_step, start_step, accumulation_steps) -> None:
    """epoch 末尾冲刷未累积满的残余梯度。

    参数:
        scaler: torch.cuda.amp.GradScaler
        optimizer: 优化器
        params: 参与梯度裁剪的参数
        grad_clip: 梯度裁剪阈值
        last_step: 本 epoch 最后一个 step
        start_step: 断点续训的起始步数（跳过前 start_step 步）
        accumulation_steps: 梯度累积步数

    说明:
        守护式调用：仅当本 epoch 实际推进了步数（last_step > start_step）且最后一步
        未凑满 accumulation_steps 时，才冲刷残余梯度并更新参数；否则为 no-op。
    """
    if last_step > start_step and last_step % accumulation_steps != 0:
        step_with_scaler(scaler, optimizer, params, grad_clip)


def resolve_base_weight(args, ckp_data, *, ref_key: str = 'ref_model') -> tuple[str, bool]:
    """Return ``(base_weight, ref_from_ckp)`` for policy/reference trainers."""
    if ckp_data and ref_key in ckp_data:
        return 'none', True
    return args.from_weight, False


def compile_model_for_training(model, lm_config, args):
    """Apply ``torch.compile`` with the repository's compile policy."""
    from model.compile_policy import training_compile_kwargs

    compiled = torch.compile(
        model,
        **training_compile_kwargs(model, mode=args.compile_mode),
        dynamic=getattr(lm_config, 'residual_type', 'standard') == 'attnres',
    )
    Logger(f"torch.compile enabled; cache={os.environ['TORCHINDUCTOR_CACHE_DIR']}")
    return compiled


def wrap_model_for_training(model, lm_config, args, local_rank: int, *, allow_compile: bool = True):
    """Compile (when requested) and wrap a model in DDP if distributed."""
    from torch.nn.parallel import DistributedDataParallel

    if allow_compile and args.use_compile == 1:
        model = compile_model_for_training(model, lm_config, args)
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    return model


def build_sft_packing_plan(args, lm_config, tokenizer, ckp_data):
    """Create the shared ``SequencePackingPlan`` for SFT / LoRA / distillation."""
    from scripts.data_loader.lm_dataset import SFTDataset
    from trainer.packing_transition import SequencePackingPlan

    def _make_dataset(packing, sample_indices=None):
        max_len = (
            min(lm_config.max_position_embeddings, args.bucket_max_seq_len)
            if packing and args.sequence_packing_mode == 'bucket'
            else args.max_seq_len
        )
        return SFTDataset(
            args.data_path,
            tokenizer,
            max_length=max_len,
            packing=packing,
            packing_batch_size=args.packing_batch_size,
            packing_mode=args.sequence_packing_mode,
            seq_bucket=args.seq_bucket,
            packing_num_proc=args.packing_num_proc,
            bucket_gpu_memory_gb=args.bucket_gpu_memory_gb,
            bucket_token_budget_override=getattr(args, 'bucket_token_budget', None),
            sample_indices=sample_indices,
        )

    return SequencePackingPlan(args, ckp_data, _make_dataset)


def build_packed_epoch_loader(packing_plan, data_config, args, epoch: int, skip: int):
    """Build a packed/bucketed epoch DataLoader and its total step count."""
    from torch.utils.data import DataLoader

    train_ds, transition_batches, active_packing = packing_plan.epoch_data(
        epoch, skip, args.batch_size,
    )
    packing_plan.update_checkpoint_config(data_config, epoch=epoch, active=active_packing)
    if transition_batches is None:
        batch_sampler = packing_plan.batch_sampler(
            train_ds,
            active_packing=active_packing,
            epoch=epoch,
            batch_size=args.batch_size,
            skip_batches=skip,
        )
    else:
        batch_sampler = transition_batches
    loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=packing_plan.loader_num_workers(),
        pin_memory=True,
    )
    return loader, len(loader) + skip


def build_epoch_loader(train_ds, train_sampler, args, epoch: int, skip: int, *, collate_fn=None):
    """Build a shuffled/distributed epoch DataLoader supporting step skipping."""
    from torch.utils.data import DataLoader
    from trainer.trainer_utils import SkipBatchSampler

    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    setup_seed(42 + epoch)
    indices = torch.randperm(len(train_ds)).tolist()
    batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
    loader_kwargs = dict(
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    if collate_fn is not None:
        loader_kwargs['collate_fn'] = collate_fn
    loader = DataLoader(train_ds, **loader_kwargs)
    return loader, len(loader) + skip


def finalize_training(profiler, wandb=None) -> None:
    """Flush async checkpoints, emit final profiler stats, and tear down DDP."""
    from trainer.trainer_utils import wait_for_checkpoint

    wait_for_checkpoint()
    final_profile_metrics = profiler.finish()
    if final_profile_metrics and wandb:
        wandb.log(final_profile_metrics)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

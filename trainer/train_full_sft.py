"""
全量指令微调（Full SFT）脚本（Pipeline 第 2 阶段，必须）：在对话语料上微调预训练权重。

使用 sft_t2t(_mini).jsonl（OpenAI 对话格式，含工具调用样本）对
--from_weight pretrain 的基座做全参数微调，让模型学会遵循指令与工具调用，
输出 {save_weight}_{hidden_size}.pth，作为 LoRA / DPO / 蒸馏等阶段的基座。
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import trainer.compile_cache  # noqa: F401  # configure Inductor before torch import
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache", "huggingface"))
import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import time
import warnings
import torch
from torch.utils.data import DataLoader
from trainer.trainer_utils import (
    Logger, lm_checkpoint, checkpoint_after_update, checkpoint_due,
    init_model, config_from_args, build_optimizer,
    restore_config_from_checkpoint, apply_torchao_fp8_training,
    configure_bucket_memory_budget,
    prepare_lm_batch, release_compiled_cuda_memory,
)
from trainer.trainer_cli import (
    build_trainer_parser, setup_dist_and_seed, build_autocast_ctx,
    init_wandb_logger, set_cosine_lr, step_with_scaler,
    add_moe_router_migration_arg, validate_moe_router_migration,
    wrap_model_for_training, build_sft_packing_plan, build_packed_epoch_loader,
    finalize_training,
)
from trainer.packing_transition import packing_data_config
from trainer.training_profiler import TrainingProfiler

warnings.filterwarnings('ignore')


def train_epoch(epoch: int, loader: DataLoader, iters: int, start_step: int = 0,
                wandb=None, packing_plan=None) -> None:
    """执行一个 epoch 的全量微调循环。

    参数:
        epoch: 当前轮数（从 0 起）
        loader: 数据加载器
        iters: 本 epoch 总步数（含断点续训跳过的步数）
        start_step: 断点续训的起始步数（跳过前 start_step 步）
        wandb: 日志对象（swanlab / wandb，可选）

    说明:
        每个 step 依次完成：余弦 LR 调度 → 前向（autocast）→ 反向（GradScaler）
        → 按 accumulation_steps 累积后裁剪梯度并更新参数 → 周期性打日志 / 存检查点。
    """
    start_time = time.time()
    data_config['epoch_steps'] = int(iters)
    for step, batch in enumerate(loader, start=start_step + 1):
        bucket_status = packing_plan.observe_batch(
            batch, epoch=epoch, step=step,
        ) if packing_plan is not None else ''
        input_ids, labels = batch[:2]
        profiler.begin_step(tokens=input_ids.numel(), useful_tokens=(labels != -100).sum().item())
        with profiler.phase("data_transfer"):
            input_ids, labels, sequence_ids = prepare_lm_batch(batch, args.device)
        set_cosine_lr(optimizer, epoch, step, iters, args)

        with profiler.phase("forward"):
            with autocast_ctx:
                res = model(input_ids, labels=labels, sequence_ids=sequence_ids)
                loss = res.loss + res.aux_loss
                loss = loss / args.accumulation_steps

        with profiler.phase("backward"):
            scaler.scale(loss).backward()

        optimizer_boundary = step % args.accumulation_steps == 0 or step == iters
        if optimizer_boundary:
            with profiler.phase("optimizer"):
                step_with_scaler(scaler, optimizer, model.parameters(), args.grad_clip)

        profile_metrics = profiler.end_step()
        if profile_metrics and wandb:
            wandb.log(profile_metrics)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) / 60
            elapsed_min = spend_time / 60
            bucket_text = f', {bucket_status}' if bucket_status else ''
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}{bucket_text}, epoch_time: {eta_min:.1f}min, elapsed_time: {elapsed_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min, "elapsed_time": elapsed_min})

        del input_ids, labels, sequence_ids, res, loss

        if (
            args.use_compile == 1
            and packing_plan is not None
            and packing_plan.should_release_large_cuda_memory(epoch=epoch, step=step)
        ):
            release_compiled_cuda_memory(
                f'epoch={epoch + 1}, completed buckets >{args.bucket_large_threshold} tokens'
            )

        if optimizer_boundary:
            checkpoint_after_update(
                args, lm_config, profiler, periodic=step == iters or checkpoint_due(args, step, start_step),
                weight=args.save_weight, model=model, optimizer=optimizer,
                epoch=epoch, step=step, wandb=wandb,
                scaler=scaler, data_config=data_config,
            )


if __name__ == "__main__":
    parser = build_trainer_parser(
        description="Instinct Full SFT",
        defaults={
            'save_weight': 'full_sft',
            'batch_size': 16,
            'learning_rate': 1e-5,
            'accumulation_steps': 1,
            'max_seq_len': 768,
            'from_weight': 'pretrain',
            'wandb_project': 'Instinct-Full-SFT',
        },
    )
    parser.add_argument("--data_path", type=str, default="./dataset/sft_t2t_mini.jsonl", help="训练数据路径")
    add_moe_router_migration_arg(parser)
    args = parser.parse_args()
    validate_moe_router_migration(args)

    # 1. 初始化环境和随机种子
    local_rank = setup_dist_and_seed(args)
    # 2. 配置目录、模型参数、检查ckp
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = config_from_args(args)
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='./checkpoints') if args.from_resume==1 else None
    lm_config = restore_config_from_checkpoint(lm_config, ckp_data)

    # 3. 设置混合精度
    autocast_ctx = build_autocast_ctx(args)
    # 4. 配wandb
    wandb = init_wandb_logger(args, ckp_data, run_name=f"Instinct-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}")

    # 5. 定义模型、数据、优化器
    # Resume 检查点已包含完整模型状态，无需再加载 --from_weight 基础权重
    model, tokenizer = init_model(
        lm_config, 'none' if ckp_data else args.from_weight,
        tokenizer_path=args.tokenizer_path, device=args.device,
        router_norm_topk_prob=args.moe_router_norm_topk_prob,
        router_top_k=args.moe_router_top_k,
    )
    configure_bucket_memory_budget(model, args, checkpoint_data=ckp_data)
    data_config = packing_data_config(args)
    packing_plan = build_sft_packing_plan(args, lm_config, tokenizer, ckp_data)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = build_optimizer(model.named_parameters(), lr=args.learning_rate, optimizer=args.optimizer)

    # 6. 从ckp恢复状态
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    model = apply_torchao_fp8_training(model, args)

    # 7. 编译和分布式包装
    model = wrap_model_for_training(model, lm_config, args, local_rank)

    profiler = TrainingProfiler(args, name="full_sft")

    # 8. 开始训练
    for epoch in range(start_epoch, args.epochs):
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        loader, total_iters = build_packed_epoch_loader(
            packing_plan, data_config, args, epoch, skip,
        )
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
        train_epoch(epoch, loader, total_iters, skip, wandb, packing_plan)
        if (
            args.use_compile == 1
            and epoch + 1 < args.epochs
            and packing_plan.has_large_phase(epoch)
        ):
            release_compiled_cuda_memory(
                f'epoch={epoch + 1} complete, preparing next long-bucket phase'
            )

    finalize_training(profiler, wandb)

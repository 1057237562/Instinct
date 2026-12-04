"""
GRPO（Group Relative Policy Optimization）/ CISPO 训练脚本：无 critic 的组内相对策略优化。

- 每个 prompt 生成 num_generations 条响应，advantage 在同组内归一化：(r - mean) / (std + 1e-4)；
- 通过 per-token KL（相对 reference 模型）约束策略更新幅度；
- loss_type='grpo' 时对 importance ratio 做 PPO 式裁剪（1±epsilon）；
- loss_type='cispo' 时仅裁剪 ratio 上界（epsilon_high）并 detach，作为权重作用于 logp。
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import trainer.compile_cache  # noqa: F401  # configure Inductor before torch import
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache", "huggingface"))
import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import math
import warnings
from typing import List
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from scripts.data_loader.lm_dataset import RLAIFDataset
from trainer.trainer_utils import (
    Logger, is_main_process, lm_checkpoint, checkpoint_after_update, checkpoint_due,
    init_model, LMForRewardModel, config_from_args, build_optimizer,
    restore_config_from_checkpoint, apply_torchao_fp8_training,
)
from trainer.rollout_engine import create_rollout_engine
from trainer.trainer_cli import (
    build_trainer_parser, setup_dist_and_seed, build_autocast_ctx, init_wandb_logger,
    resolve_base_weight, wrap_model_for_training, build_epoch_loader, finalize_training,
)
from trainer.rl_utils import (
    rep_penalty, parse_chat_messages, score_heuristic_response,
    compute_group_advantages, compute_grpo_cispo_per_token_loss,
)
from trainer.training_profiler import TrainingProfiler

warnings.filterwarnings('ignore')


def calculate_rewards(prompts: List[str], responses: List[str], reward_model: LMForRewardModel) -> torch.Tensor:
    """计算整批响应的奖励（每个 prompt 生成 num_generations 条）。

    responses 按 [prompt_idx * num_generations + gen_idx] 排列，对每条施加：
    - 长度分：20~800 字符得 +0.5，否则 -0.5；
    - thinking 分：思考段 20~300 字符 +1.0、恰好一个 </think> 闭合 +0.25；
    - 重复惩罚 rep_penalty；
    - 外部 reward model 对 (messages, answer) 的打分。
    返回形状 [B * num_generations] 的奖励张量。
    """
    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []
        for i, prompt in enumerate(prompts):
            messages = parse_chat_messages(prompt)
            for j in range(args.num_generations):
                response_idx = i * args.num_generations + j
                response = responses[response_idx]
                heuristic, answer = score_heuristic_response(response)
                rewards[response_idx] += heuristic - rep_penalty(answer)
                reward_model_scores.append(reward_model.get_score(messages, answer))

        rewards += torch.tensor(reward_model_scores, device=args.device)

    return rewards


def grpo_train_epoch(epoch: int, loader, iters: int, rollout_engine, ref_model, reward_model, start_step: int = 0, wandb=None):
    """GRPO / CISPO 单 epoch 训练循环（无 critic，组内相对 advantage）。

    流程：
    1. 每个 prompt 用 rollout 引擎生成 num_generations 条响应；
    2. 组内归一化 advantage：(r - mean) / (std + 1e-4)，同一 prompt 的样本共享一组统计；
    3. 计算 per-token KL（ref 与当前策略之间）与 importance ratio：
       - loss_type='grpo'：PPO 式 min 裁剪（1±epsilon）；
       - loss_type='cispo'：仅裁剪 ratio 上界（epsilon_high）且 detach，作为权重乘 logp；
       两者均减去 beta * per_token_kl 作为 KL 惩罚；
    4. 按 completion mask 对响应 token 聚合求均值得到 policy loss，梯度累积更新。
    """
    for step, batch in enumerate(loader, start=start_step + 1):
        profiler.begin_step(tokens=0, useful_tokens=0)
        prompts = batch['prompt']  # list[str], length B
        prompt_inputs = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False,
                                  padding_side="left", add_special_tokens=False).to(args.device)
        if args.max_seq_len:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len:]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -args.max_seq_len:]

        with profiler.phase("rollout"):
            rollout_result = rollout_engine.rollout(
                prompt_ids=prompt_inputs["input_ids"],
                attention_mask=prompt_inputs["attention_mask"],
                num_generations=args.num_generations,
                max_new_tokens=args.max_gen_len,
                temperature=0.8,
            )
        outputs = rollout_result.output_ids
        completion_ids = rollout_result.completion_ids
        completions = rollout_result.completions
        old_per_token_logps = rollout_result.per_token_logps.to(args.device).detach()
        prompt_lens = rollout_result.prompt_lens.to(args.device)
        full_mask = (outputs != tokenizer.pad_token_id).long()
        logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=args.device).unsqueeze(0)

        with profiler.phase("reward"):
            rewards = calculate_rewards(prompts, completions, reward_model).to(args.device)  # [B*num_gen]

        model_unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
        with profiler.phase("policy_forward"):
            with autocast_ctx:
                res = model_unwrapped(outputs, attention_mask=full_mask)
                aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                per_token_logps = F.log_softmax(res.logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

        with profiler.phase("reference_forward"):
            with torch.no_grad():
                ref_per_token_logps = F.log_softmax(ref_model(outputs, attention_mask=full_mask).logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

        if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
            for i in range(len(prompts)):
                Logger(f"[DEBUG] step={step}, sample[{i}]")
                Logger('-'*100)
                Logger(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                Logger(prompts[i])
                Logger(f"{'=' * 31} [DEBUG] sample[{i}] CONTEXT_END {'=' * 31}")
                for j in range(args.num_generations):
                    idx = i * args.num_generations + j
                    Logger(f"{'=' * 28} [DEBUG] gen[{j}] RESPONSE_BEGIN {'=' * 28}")
                    Logger(completions[idx])
                    Logger(f"{'=' * 29} [DEBUG] gen[{j}] RESPONSE_END {'=' * 29}")
                    Logger(f"[DEBUG] gen[{j}] reward={rewards[idx].item():.4f}")
                Logger('='*100)

        advantages, grouped_rewards = compute_group_advantages(rewards, args.num_generations)

        completion_pad_mask = rollout_result.completion_mask.to(args.device).bool()
        is_eos = (completion_ids == tokenizer.eos_token_id) & completion_pad_mask  # [B*num_gen, R]
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=args.device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        completion_mask = ((torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)) & completion_pad_mask).int()  # [B*num_gen, R]
        # Dynamic rollouts are already padded to their batch maximum; avoid a
        # per-step .item() synchronization in the profiler hot path.
        profiler.set_tokens(outputs.numel(), outputs.numel())

        per_token_loss = compute_grpo_cispo_per_token_loss(
            per_token_logps, old_per_token_logps, ref_per_token_logps, advantages,
            loss_type=args.loss_type, beta=args.beta, epsilon=args.epsilon, epsilon_high=args.epsilon_high,
        )
        policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()
        loss = (policy_loss + aux_loss) / args.accumulation_steps  # scalar
        with profiler.phase("backward"):
            loss.backward()

        optimizer_boundary = step % args.accumulation_steps == 0 or step == iters
        if optimizer_boundary:
            with profiler.phase("optimizer"):
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        profile_metrics = profiler.end_step()
        if profile_metrics and wandb:
            wandb.log(profile_metrics)

        if step % args.log_interval == 0 or step == iters:
            policy_loss_val = loss.item() * args.accumulation_steps
            current_aux_loss = aux_loss.item()
            avg_reward_val = rewards.mean().item()
            avg_len_val = completion_mask.sum(dim=1).float().mean().item()
            kl_ref_val = ((ref_per_token_logps - per_token_logps) * completion_mask).sum().item() / max(completion_mask.sum().item(), 1)
            advantages_mean_val = advantages.mean().item()
            advantages_std_val = advantages.std().item()
            current_lr = optimizer.param_groups[0]['lr']

            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), '
                   f'Reward: {avg_reward_val:.4f}, KL_ref: {kl_ref_val:.4f}, '
                   f'Adv Std: {advantages_std_val:.4f}, Adv Mean: {advantages_mean_val:.4f}, '
                   f'Actor Loss: {policy_loss_val:.4f}, Avg Response Len: {avg_len_val:.2f}, Learning Rate: {current_lr:.8f}')

            if wandb and is_main_process():
                wandb.log({
                    "reward": avg_reward_val,
                    "kl_ref": kl_ref_val,
                    "advantages_std": advantages_std_val,
                    "advantages_mean": advantages_mean_val,
                    "policy_loss": policy_loss_val,
                    "avg_response_len": avg_len_val,
                    "learning_rate": current_lr
                })

        if step % args.save_interval == 0 or step == iters: rollout_engine.update_policy(model)

        del prompt_inputs, outputs, completion_ids, per_token_logps, ref_per_token_logps
        del completions, rewards, grouped_rewards, advantages, completion_mask, completion_pad_mask, prompt_lens, logp_pos

        if optimizer_boundary:
            checkpoint_after_update(
                args, lm_config, profiler, periodic=step == iters or checkpoint_due(args, step, start_step),
                weight=args.save_weight, model=model, optimizer=optimizer,
                epoch=epoch, step=step, wandb=wandb,
                scheduler=scheduler, ref_model=ref_model,
            )


if __name__ == "__main__":
    parser = build_trainer_parser(
        description="Instinct GRPO (Group Relative Policy Optimization)",
        defaults={
            'save_weight': 'grpo',
            'epochs': 1,
            'batch_size': 2,
            'learning_rate': 3e-7,
            'accumulation_steps': 1,
            'log_interval': 1,
            'save_interval': 10,
            'max_seq_len': 768,
            'from_weight': 'full_sft',
            'wandb_project': 'Instinct-GRPO',
        },
    )
    parser.add_argument("--max_gen_len", type=int, default=1024, help="生成的最大长度")
    parser.add_argument("--data_path", type=str, default="./dataset/rlaif.jsonl", help="RLAIF数据路径")
    parser.add_argument("--num_generations", type=int, default=6, help="每个prompt生成的样本数")
    parser.add_argument("--beta", type=float, default=0.1, help="KL惩罚系数")
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo"], help="loss类型")
    parser.add_argument("--epsilon", type=float, default=0.2, help="GRPO的PPO clip epsilon")
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="epsilon上界")
    parser.add_argument("--reward_model_path", type=str, default="../internlm2-1_8b-reward", help="Reward模型路径")
    parser.add_argument("--debug_mode", action="store_true", help="是否打印训练调试采样")
    parser.add_argument("--debug_interval", type=int, default=20, help="debug模式下每隔多少step打印一次采样")
    parser.add_argument("--thinking_ratio", type=float, default=0.9, help="按概率开启thinking（0.0~1.0）")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout引擎类型")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8998", help="SGLang服务器URL")
    parser.add_argument("--sglang_model_path", type=str, default="./model", help="SGLang tokenizer路径")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_grpo", help="SGLang共享存储路径")
    args = parser.parse_args()

    # 1. 初始化环境和随机种子
    local_rank = setup_dist_and_seed(args)

    # 2. 配置目录、模型参数、检查ckp
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = config_from_args(args, max_seq_len=args.max_seq_len + args.max_gen_len)
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='./checkpoints') if args.from_resume==1 else None
    lm_config = restore_config_from_checkpoint(lm_config, ckp_data)

    # 3. 设置混合精度
    autocast_ctx = build_autocast_ctx(args)

    # 4. 配wandb
    wandb = init_wandb_logger(args, ckp_data, run_name=f"Instinct-GRPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}")

    # 5. 初始化模型和数据
    base_weight, ref_from_ckp = resolve_base_weight(args, ckp_data)
    # Policy模型
    model, tokenizer = init_model(lm_config, base_weight, tokenizer_path=args.tokenizer_path, device=args.device)
    # Reference模型
    ref_model, _ = init_model(lm_config, base_weight, tokenizer_path=args.tokenizer_path, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)
    # Reward模型
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=torch.float16)
    # Rollout引擎（可插拔替换，只负责 policy 推理）
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    # 数据和优化器
    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len, thinking_ratio=args.thinking_ratio)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = build_optimizer(model.named_parameters(), lr=args.learning_rate, optimizer=args.optimizer)
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    total_optimizer_steps = math.ceil(iters / args.accumulation_steps) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)

    # 6. 从ckp恢复状态
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        if ref_from_ckp:
            ref_model.load_state_dict(ckp_data['ref_model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scheduler.load_state_dict(ckp_data['scheduler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    model = apply_torchao_fp8_training(model, args, label="policy")

    # 7. 编译和分布式包装
    model = wrap_model_for_training(model, lm_config, args, local_rank)
    rollout_engine.update_policy(model)

    profiler = TrainingProfiler(args, name="grpo")

    # 8. 开始训练
    for epoch in range(start_epoch, args.epochs):
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        loader, total_iters = build_epoch_loader(train_ds, train_sampler, args, epoch, skip)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
        grpo_train_epoch(epoch, loader, total_iters, rollout_engine, ref_model, reward_model, skip, wandb)

    finalize_training(profiler, wandb)

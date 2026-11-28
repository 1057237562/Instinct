#!/usr/bin/env bash
# Cloud TPU (v4 / v5e / v5p / v6e) launcher for Pure JAX Instinct V3 Pretraining.
#
# Usage (single-host TPU v5e-8 / v6e-8):
#   bash scripts/train_instinct_tpu.sh ./dataset/pretrain_coder_l2l3_24b.parquet
#
# Multi-host TPU pod (run on every worker via gcloud alpha compute tpus tpu-vm ssh --worker=all):
#   DISTRIBUTED=1 TP=2 bash scripts/train_instinct_tpu.sh /mnt/disks/data/pretrain.parquet
set -euo pipefail

DATA_PATH="${1:-./dataset/pretrain_x.parquet}"
CONFIG_PATH="${CONFIG_PATH:-trainer/config_instinct_v3.json}"
TOKENIZER_PATH="${TOKENIZER_PATH:-./model_v3}"
SAVE_WEIGHT="${SAVE_WEIGHT:-instinct_v3_jax_tpu}"
QUANT_MODE="${QUANT_MODE:-bf16}"       # bf16 | int8 | fp8_e4m3
TP="${TP:-1}"                          # Tensor-parallel axis (1 for v5e-8 FSDP-only; 2/4 for larger models)
FSDP="${FSDP:--1}"                     # -1 = auto fill remaining TPU chips
BATCH_SIZE="${BATCH_SIZE:-16}"         # Global micro-batch size (must be divisible by FSDP)
ACCUM="${ACCUM:-4}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
LR="${LR:-3e-4}"
TOTAL_STEPS="${TOTAL_STEPS:-100000}"
DISTRIBUTED="${DISTRIBUTED:-0}"

# Recommended Cloud TPU XLA compiler flags for Transformer / Splash Attention / FSDP overlap
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_enable_data_parallel_all_reduce_opt=true --xla_tpu_data_parallel_opt_different_sized_ops=true --xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-./tmp/jax_compile_cache}"

EXTRA_ARGS=()
if [[ "${DISTRIBUTED}" == "1" ]]; then
  EXTRA_ARGS+=(--distributed)
fi

python trainer/train_jax.py \
  --train_type pretrain \
  --config_path "${CONFIG_PATH}" \
  --tokenizer_path "${TOKENIZER_PATH}" \
  --data_path "${DATA_PATH}" \
  --save_weight "${SAVE_WEIGHT}" \
  --dtype bfloat16 \
  --param_dtype bf16 \
  --quant_mode "${QUANT_MODE}" \
  --attention_impl splash \
  --splash_block_size 128 \
  --remat_policy dots_saveable \
  --scan_layers 1 \
  --loss_chunk_size 1024 \
  --fsdp "${FSDP}" \
  --tp "${TP}" \
  --optimizer muon \
  --muon_mantissa 1 \
  --muon_momentum_dtype bf16 \
  --learning_rate "${LR}" \
  --weight_decay 0.1 \
  --lr_schedule wsd \
  --warmup_steps 500 \
  --batch_size "${BATCH_SIZE}" \
  --accumulation_steps "${ACCUM}" \
  --max_seq_len "${MAX_SEQ_LEN}" \
  --total_steps "${TOTAL_STEPS}" \
  --packing \
  --packed_attention \
  --async_checkpoint \
  "${EXTRA_ARGS[@]}"

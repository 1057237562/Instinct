# Pure JAX Cloud-TPU Implementation of Instinct

This branch (`feat/jax-optimized`) adds a **Pure JAX** (zero Flax/Optax runtime dependencies) training and inference engine under `model/jax_instinct/`, `trainer/train_jax.py`, `eval_jax.py`, and `scripts/convert_jax_checkpoint.py`, architected specifically for **Cloud TPU v4 / v5e / v5p / v6e** while remaining runnable on Linux GPUs and local Windows/macOS CPUs for numerical parity verification against PyTorch.

## Module Layout

| File | Purpose |
|---|---|
| `model/jax_instinct/config.py` | Frozen, hashable `JAXInstinctConfig` supporting all 4 backbones (`standard`, `moe`, `linear`, `recurrsive_instinct`, `looped_legacy`) and TPU runtime knobs |
| `model/jax_instinct/sharding.py` | 2D SPMD `Mesh(devices, ('fsdp', 'tp'))`, automatic Megatron/MaxText parameter `PartitionSpec` inference, activation constraints |
| `model/jax_instinct/quant.py` | Pure JAX TPU MXU quantization: native `bf16`, symmetric AQT-style `int8` (`dot_general` → `int32`), dynamic `fp8_e4m3` / `fp8_e5m2` with custom VJP, plus KV cache quantization |
| `model/jax_instinct/rope.py` | Exact port of default RoPE, YaRN, LongRoPE (`position`, `batch`, `smooth` accumulated phase), and packed `positions_from_sequence_ids` |
| `model/jax_instinct/attention.py` | Cloud TPU **Pallas Splash Attention** (causal + packed `SegmentIds` + 2D `shard_map`), XLA/cuDNN SDPA, exact GQA math fallback, and O(T) chunkwise / O(1) recurrent **GatedDeltaNet** via `jax.lax.scan` + `triangular_solve` |
| `model/jax_instinct/layers.py` | RMSNorm, RMSNormGated, SwiGLU, static-shape Top-K MoE (`jax.lax.ragged_dot` TPU fast path + exact einsum fallback), mHC (Sinkhorn), AttnRes (`full` & `block`), 4-norm sandwich Recurrsive blocks |
| `model/jax_instinct/model.py` | `init_params`, `forward` (`jax.lax.scan` over stacked layers + `jax.checkpoint` remat policies), and `chunked_cross_entropy` (never materializes `[B, T, V]` FP32 logits) |
| `model/jax_instinct/lora.py` | Pure JAX LoRA adapters for scanned and unrolled layers + `merge_lora_params` |
| `model/jax_instinct/optim.py` | Pure JAX **Muon** (vectorized `vmap` Newton-Schulz + bit-exact BF16/uint16 mantissa split + BF16 momentum), **AdamW**, **Adafactor**, Cosine & WSD schedules, and `jax.lax.scan` micro-batch gradient accumulation |
| `model/jax_instinct/objectives.py` | Pretrain/SFT (+ Early Exit), Knowledge Distillation, DPO, GRPO / DAPO (Clip-Higher), CISPO, Positive-Dominant Code RLVR, and PPO + GAE |
| `model/jax_instinct/inference.py` | JIT-compiled static KV-cache prefill + `lax.scan` decode loop (zero recompilation across steps) with KV quantization and temperature / top-k / top-p / repetition penalty |
| `model/jax_instinct/checkpoint.py` | Atomic `.npz` checkpoints (weights, full optimizer + mantissa state, PRNG key, data cursor) + exact bidirectional PyTorch `.pth` and native cuBLAS `.npz` interoperability |
| `trainer/train_jax.py` | Unified Cloud TPU trainer covering `pretrain`, `sft`, `lora`, `dpo`, `distill`, `grpo`, `cispo`, `ppo`, `code_rlvr` + `.pause_request` graceful save-and-exit (code 42) |
| `eval_jax.py` | CLI inference and warm-decode throughput benchmark |
| `scripts/convert_jax_checkpoint.py` | Bidirectional `.pth` ↔ `.npz` conversion utility |
| `scripts/train_instinct_tpu.sh` | Cloud TPU v4/v5e/v5p/v6e launch script with recommended `LIBTPU_INIT_ARGS` |

## Cloud TPU Setup & Launch

```bash
# On a Cloud TPU VM (v4 / v5e / v5p / v6e):
pip install "jax[tpu]>=0.4.35" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install pyarrow transformers tokenizers

# Launch Instinct V3 1B pretraining with 2D FSDP x TP, Splash Attention, Muon + BF16 mantissa, WSD schedule:
QUANT_MODE=bf16 TP=1 bash scripts/train_instinct_tpu.sh ./dataset/pretrain_coder_l2l3_24b.parquet

# Or use INT8 MXU quantization (2x throughput on TPU v5e/v5p/v6e) or FP8 E4M3 (TPU v5p/v6e):
QUANT_MODE=int8 TP=2 bash scripts/train_instinct_tpu.sh ./dataset/pretrain_coder_l2l3_24b.parquet
```

### Graceful Pause & Resume
Matches the repository safety contract:
```bash
touch checkpoints/.pause_request
# Trainer finishes the accumulated optimizer update, flushes full resume state, and exits with code 42.
# Resume with:
python trainer/train_jax.py --from_resume 1 ...
```

### Checkpoint Conversion (PyTorch ↔ JAX)
```bash
# Convert PyTorch .pth -> JAX .npz
python scripts/convert_jax_checkpoint.py -i out/instinct_v2.pth -o out/instinct_v2_jax.npz --config_path trainer/config_instinct_v3.json

# Convert JAX .npz -> PyTorch .pth (optionally merging LoRA)
python scripts/convert_jax_checkpoint.py -i out/jax_instinct_1536.npz -o out/jax_instinct_1536.pth --merge_lora
```

## Verification Tests (Local CPU)
```bash
python -m pytest tests/test_jax_parity.py -v
```

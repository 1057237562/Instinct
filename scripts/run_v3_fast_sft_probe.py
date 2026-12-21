"""Fast single-GPU (16 GiB RTX 5070 Ti) V3 16K SFT diagnostic probe via native train_cublas.py.

Trains 1 epoch (~33.1M verified Python model_v3 tokens, 2,025 fixed 16K blocks,
empty-think loss-masked, 0 LCBv6 13-gram overlap) from any Instinct V3 base/CPT
checkpoint to measure downstream LCBv6 thinking + no-think capability before full SFT.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

__package__ = "scripts"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_PROBE_DATA_PATH = "dataset/v3_fast_sft_probe/native_packed_16k/manifest.json"
LEGACY_PROBE_DATA_PATH = "tmp/v3_fast_sft_probe/native_packed_16k/manifest.json"


def _default_probe_data_path() -> str:
    if (REPO_ROOT / DEFAULT_PROBE_DATA_PATH).is_file():
        return DEFAULT_PROBE_DATA_PATH
    if (REPO_ROOT / LEGACY_PROBE_DATA_PATH).is_file():
        return LEGACY_PROBE_DATA_PATH
    return DEFAULT_PROBE_DATA_PATH


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from_weight", default="none", help="Input base/CPT weights (.npz or .pth; ignored when --from_resume 1)")
    p.add_argument("--from_resume", type=int, default=0, help="Resume from checkpoints/<save_weight>/*_resume.npz (0 or 1)")
    p.add_argument("--save_weight", required=True, help="Output weight stem (e.g. v3_step690k_fast_sft_probe)")
    p.add_argument("--data_path", default=_default_probe_data_path(),
                   help="Packed 16K compact v2 SFT manifest.json (model_v3, empty-think masked)")
    p.add_argument("--config_path", default="trainer/config_instinct_v3_16k.json")
    p.add_argument("--tokenizer_path", default="./model_v3")
    p.add_argument("--save_dir", default=None, help="Output dir (default: out/<save_weight>)")
    p.add_argument("--checkpoint_dir", default=None, help="Resume dir (default: checkpoints/<save_weight>)")
    p.add_argument("--learning_rate", type=float, default=3e-5)
    p.add_argument("--lr_min_ratio", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accumulation_steps", type=int, default=4)
    p.add_argument("--selective_cache_mib", type=int, default=1024,
                   help="ckpt4 selective activation cache budget in MiB (default: 1024 = 20/32 attn O/LSE + 1 K/V)")
    p.add_argument("--allocator_release_mib", type=int, default=12288,
                   help="Async CUDA mempool retention threshold in MiB (default: 12288)")
    p.add_argument("--no_copy_prefetch", action="store_true",
                   help="Disable async pinned-host DevicePrefetch HtoD stream")
    p.add_argument("--no_tune", action="store_true",
                   help="Disable bounded cuBLASLt GEMM autotuning")
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=1000)
    p.add_argument("--dry_run", action="store_true", help="Print resolved train_cublas argv and exit")
    return p


def build_train_argv(args: argparse.Namespace) -> list[str]:
    save_dir = args.save_dir or f"out/{args.save_weight}"
    ckpt_dir = args.checkpoint_dir or f"checkpoints/{args.save_weight}"

    argv = [
        "--train_type", "full_sft",
        "--compute_profile", "tensorwise",
        "--config_path", args.config_path,
        "--use_grad_checkpoint", "4",
        "--selective_cache_mib", str(args.selective_cache_mib),
        "--allocator_release_mib", str(args.allocator_release_mib),
        "--tokenizer_path", args.tokenizer_path,
        "--data_path", args.data_path,
        "--from_weight", args.from_weight,
        "--from_resume", str(args.from_resume),
        "--save_weight", args.save_weight,
        "--save_dir", save_dir,
        "--checkpoint_dir", ckpt_dir,
        "--dtype", "bfloat16",
        "--param_dtype", "bf16",
        "--optimizer", "muon",
        "--muon_mantissa", "1",
        "--muon_momentum_dtype", "bf16",
        "--muon_gemm_backend", "cublas",
        "--embed_cpu_offload",
        "--fp8", "auto",
        "--fp8_filter", "auto",
        "--fused_ops",
        "--packing",
        "--packed_attention",
        "--attention_backend", "triton",
        "--allocator_backend", "async",
        "--batch_size", "1",
        "--max_seq_len", "16384",
        "--sequence_buckets", "16384",
        "--loss_chunk_size", "1024",
        "--accumulation_steps", str(args.accumulation_steps),
        "--epochs", str(args.epochs),
        "--learning_rate", str(args.learning_rate),
        "--lr_schedule", "cosine",
        "--lr_min_ratio", str(args.lr_min_ratio),
        "--weight_decay", "0.01",
        "--adam_beta1", "0.9",
        "--adam_beta2", "0.999",
        "--grad_clip", "1.0",
        "--num_workers", "4",
        "--log_interval", str(args.log_interval),
        "--save_interval", str(args.save_interval),
        "--async_checkpoint",
    ]
    if not args.no_copy_prefetch:
        argv.append("--copy_prefetch")
    if not args.no_tune:
        argv.append("--tune")
    return argv


def main():
    args = build_parser().parse_args()
    os.chdir(REPO_ROOT)

    cuda_path = (
        os.environ.get("CUDA_PATH")
        or os.environ.get("CUDA_PATH_V13_1")
        or r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
    )
    if Path(cuda_path).is_dir():
        os.environ["CUDA_PATH"] = cuda_path
    os.environ["INSTINCT_THINK_STATS"] = "1"
    os.environ["PYTHONUTF8"] = "1"

    save_dir = args.save_dir or f"out/{args.save_weight}"
    ckpt_dir = args.checkpoint_dir or f"checkpoints/{args.save_weight}"
    argv = build_train_argv(args)
    if args.dry_run:
        print("python -u trainer/train_cublas.py " + " ".join(argv))
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    from trainer import train_cublas

    parsed = train_cublas.parser().parse_args(argv)
    result = train_cublas.train(parsed)
    print("SFT_COMPLETE:", result, flush=True)


if __name__ == "__main__":
    main()

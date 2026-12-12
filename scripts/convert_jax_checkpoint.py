"""Bidirectional checkpoint converter: PyTorch .pth <-> Native cuBLAS .npz <-> Pure JAX .npz."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from model.jax_instinct.checkpoint import (
    load_checkpoint,
    params_to_flat_dict,
    save_checkpoint,
)
from model.jax_instinct.config import JAXInstinctConfig
from model.jax_instinct.lora import merge_lora_params


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", "-i", type=str, required=True, help="Source .pth or .npz checkpoint")
    p.add_argument("--output", "-o", type=str, required=True, help="Destination .npz (JAX) or .pth (PyTorch)")
    p.add_argument("--config_path", type=str, default=None, help="Config JSON (required if source has no metadata)")
    p.add_argument("--merge_lora", action="store_true", help="Merge LoRA adapters into base weights before saving")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--param_dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--scan_layers", type=int, choices=[0, 1], default=1)
    args = p.parse_args()

    cfg = (
        JAXInstinctConfig.from_json(args.config_path, param_dtype=args.param_dtype, scan_layers=bool(args.scan_layers))
        if args.config_path
        else None
    )
    loaded = load_checkpoint(args.input, cfg=cfg)
    params = loaded["params"]
    cfg = loaded["config"]

    if args.merge_lora and loaded.get("lora_params") is not None:
        params = merge_lora_params(params, loaded["lora_params"], lora_scale=args.lora_scale)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".pth":
        import torch

        flat = params_to_flat_dict(params, cfg)
        dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        torch_dtype = dtype_map[args.param_dtype]
        sd = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(torch_dtype) for k, v in flat.items()}
        torch.save(sd, out_path)
        out_path.with_suffix(".json").write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Converted {args.input} -> PyTorch {out_path} ({len(sd)} tensors)")
    else:
        save_checkpoint(out_path, params, cfg, progress=loaded.get("progress"))
        print(f"Converted {args.input} -> JAX {out_path}")


if __name__ == "__main__":
    main()

"""Time RLVR top-up waves on one idle GPU, without a policy update or judge."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainer import train_code_rlvr as rl
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--kv_gib", type=float, default=4.0)
    p.add_argument("--warps", type=int, choices=[2, 4], default=None)
    p.add_argument("--full_wave_only", action="store_true")
    args = p.parse_args()
    cfg = rl.InstinctConfig(**json.loads(args.weights.with_suffix(".json").read_bytes()))
    tokenizer = rl.AutoTokenizer.from_pretrained(ROOT / "model_v3", local_files_only=True)
    model = rl.InstinctForCausalLM(cfg)
    sd = torch.load(args.weights, map_location="cpu", weights_only=True)
    rl._load_state_dict_checked(model, sd, source=str(args.weights))
    del sd
    model.cuda().eval()
    rl.cast_training_parameters(model, "bf16")
    rl.optimize_inference(model, "auto")
    engine = rl.PersistentPagedRolloutEngine(
        model, tokenizer, context=14336, batch_size=48, check_interval=32, kv_budget_gb=args.kv_gib,
        decode_warps=args.warps,
    )
    with args.data.open(encoding="utf-8") as f:
        prompts = [rl.format_prompt(tokenizer, json.loads(next(f)), thinking=True) for _ in range(12)]
    print(torch.cuda.get_device_name(), args.weights, "BF16, MXFP8 KV, G=12, T=0.90, p=0.95", flush=True)

    def run(size, tokens, seed):
        jobs = [prompt for prompt in prompts[:size] for _ in range(12)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = engine.generate_tokens(jobs, max_new_tokens=tokens, temperature=0.90, top_p=0.95, seed=seed)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(out) == len(jobs) and all(0 < len(x[1]) <= tokens for x in out)
        total = sum(len(x[1]) for x in out)
        digest = hashlib.sha256(json.dumps([x[1] for x in out]).encode()).hexdigest()
        print(json.dumps(dict(groups=size, tokens=total, cap=tokens, seed=seed, seconds=round(elapsed, 3),
                              sha256=digest, warps=args.warps,
                              tps=round(total / elapsed), restarts=engine.last_preemptions,
                              discarded=engine.last_discarded_tokens)), flush=True)

    try:
        # Capture the graph and warm all twelve prefill shapes before timing.
        run(12, 64, 42)
        sizes = [rl.rollout_wave_size(12, 12, 48, sampled=12, informative=i, target=6, adaptive=True)
                 for i in (3, 4, 5)]
        if args.full_wave_only:
            sizes = [12]
        for i in range(args.rounds):
            for size in (sizes if i % 2 == 0 else sizes[::-1]):
                run(size, args.tokens, 20261229 + i)
    finally:
        engine.clear()


if __name__ == "__main__":
    main()

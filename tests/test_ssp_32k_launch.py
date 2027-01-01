"""No CUDA training, SSH or live checkpoints needed for these contracts."""
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from scripts import run_ssp_32k_rlvr as run
from trainer import train_code_rlvr as tr
from trainer.train_opd import FP32MasterWeightOptimizer


@pytest.mark.parametrize("arm", ["P0", "P1", "P2"])
def test_pilot_arguments_and_guardrails(arm, tmp_path):
    name, out, ckpt = run.run_dirs("smoke", arm)
    flags = run.options(arm, name, tmp_path / "initial.pth", out, ckpt, replay=tmp_path / "plan.jsonl")
    args = tr.build_parser().parse_args(flags)
    tr.rlvr_policy.validate_policy(args)
    assert (args.curriculum_mode == "mgpo") == (arm == "P0")
    assert bool(args.replay_groups) == (arm == "P2")
    assert args.budget_mix == ((.65, .25, .1) if arm == "P2" else (1., 0., 0.))
    assert args.max_total_len == 32768 and args.max_new_tokens == 28672
    assert args.rollout_batch_size == args.num_generations == 12
    assert args.steps == 16 and args.save_interval == args.eval_interval == 8
    assert args.fp32_master_weights and args.continuous_rollouts
    assert args.skip_all_pass and not args.overlong_penalty and not args.pass_len_bonus
    assert not args.length_norm_pos and args.length_norm_neg
    assert 2 * 32 * 4 * (96 + 3) * args.max_total_len * args.rollout_batch_size <= args.kv_budget_gb * run.GiB
    assert args.from_resume == 0
    resumed = run.options(arm, name, tmp_path / "initial.pth", out, ckpt, True, tmp_path / "plan.jsonl")
    assert tr.build_parser().parse_args(resumed).from_resume == 1


def test_maximum_length_not_truncated_in_update():
    # The 16K packing parameter groups small rows. The 32K item must stand alone.
    long = ([1] * 4096, [2] * 28671 + [3], .75)
    short = ([1], [2, 3], -.2)
    blocks = tr.pack_trajectories([short, long], 16384)
    assert len(blocks) == 2
    x, seq, spans = tr._build_packed_block_tensors(
        blocks[0], pad_id=0, pad_multiple=256, device="cpu", fixed_buckets=tr.fixed_bucket_lens(16384))
    assert x.shape == seq.shape == (1, 32768)
    assert x[0, -1].item() == 3
    assert spans == [(0, 4096, 28672, 1, .75)]


def test_32k_policy_backward_with_minimal_trunk():
    # Exercise the actual packed reference and update losses without quadratic CPU attention.
    class Trunk(torch.nn.Embedding):
        def forward(self, input_ids, sequence_ids, use_cache):
            return super().forward(input_ids), None, None

    torch.manual_seed(32)
    model = torch.nn.Module()
    model.config = SimpleNamespace(use_moe=False)
    model.model = Trunk(16, 8)
    model.lm_head = torch.nn.Linear(8, 16, bias=False)
    old = model.lm_head.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    trajectories = [([1] * 4096, [2] * 28671 + [3], .75), ([1, 2], [4, 5], -.1)]
    metrics = tr._run_policy_update(
        model, opt, trajectories, ppo_epochs=1, epsilon_low=.2, epsilon_high=.28,
        pack_update_tokens=16384, pad_id=0, chunk_size=512, ppo_minibatches=2,
        entropy_coef=.005, device="cpu")
    assert torch.isfinite(torch.tensor(metrics)).all()
    assert not torch.equal(model.lm_head.weight, old)


@pytest.mark.skipif(sys.platform != "linux", reason="remote Linux monitor")
def test_monitor_records_exit_and_holds_lock(monkeypatch, tmp_path):
    import fcntl
    monkeypatch.setattr(run, "PYTHON", sys.executable)
    with (tmp_path/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run.dispatch([sys.executable, "-c", "import sys,time; time.sleep(.4); sys.exit(42)"],
                     tmp_path, os.environ.copy(), lock)
    with (tmp_path/"lock").open("a") as other:
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for _ in range(100):
        if (tmp_path/"exit").is_file():
            break
        time.sleep(.05)
    assert (tmp_path/"exit").read_text() == "42"
    assert int((tmp_path/"pid").read_text()) > 0


def test_reject_stale_context_and_wrong_step():
    meta = dict(config=dict(max_position_embeddings=32768, hidden_size=1536, num_hidden_layers=32,
                            num_key_value_heads=4, num_attention_heads=16, head_dim=96,
                            intermediate_size=5504, vocab_size=24576),
                progress=dict(steps=30796, dataset_size=45963, epoch=0, cursor=30796, train_type="full_sft",
                              dataset_path="/dataset/instinctv3_sft_ssp_v6_32k_clean_packed/manifest.json"))
    run.validate_meta(meta, "p0670")
    with pytest.raises(ValueError):
        run.validate_meta(meta, "final")
    meta["config"]["max_position_embeddings"] = 16384
    with pytest.raises(ValueError):
        run.validate_meta(meta, "p0670")


def test_fail_closed(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        run.run_dirs("../elsewhere", "P0")
    with pytest.raises(ValueError):
        run.options("P2", "ab", tmp_path/"a", tmp_path, tmp_path)
    monkeypatch.setattr(run, "busy_reasons", lambda: ["train_cublas.py"])
    with pytest.raises(ValueError, match="busy"):
        run.guard_idle()


def test_p2_requires_complete_p1(tmp_path):
    policy = {"seed": 42}
    run.put(tmp_path/"run.json", dict(arm="P1", policy=policy))
    (tmp_path/"exit").write_text("0")
    path = tmp_path/"rlvr_metrics.jsonl"
    rows = [dict(step=i, policy=policy) for i in range(1, 17)]
    path.write_text("".join(json.dumps(x)+"\n" for x in rows[:-1]))
    with pytest.raises(ValueError):
        run.check_plan(path, tmp_path)
    with path.open("a") as f:
        f.write(json.dumps(rows[-1])+"\n")
    assert run.check_plan(path, tmp_path) == run.digest(path)


def test_fp32_round_trip_and_mismatched_cursor(tmp_path):
    cfg = tr.InstinctConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, dropout=0.,
                            max_position_embeddings=32768, use_grad_checkpoint=0, flash_attn=False)
    model = tr.InstinctForCausalLM(cfg)
    opt = FP32MasterWeightOptimizer(model, lr=8e-7, optimizer="adamw", cpu_threads=1)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    policy = {"seed": 42}
    stats = {"train": [12, 1]}
    meta = dict(step=1, policy=policy, last_nonzero_ent=.3)
    rng = random.Random(42)
    out, ckpt = tmp_path/"out", tmp_path/"ckpt"
    tr.save_checkpoint(model, opt, 1, out, ckpt, "test", tmp_path/"cfg.json", meta,
                       rng_state=rng.getstate(), prob_stats=stats)
    path = out/"rlvr_metrics.jsonl"
    path.write_text(json.dumps(meta)+"\n")
    assert run.verify_saved(out, ckpt, "test", policy) == 1
    payload = torch.load(ckpt/"test_resume.pth", map_location="cpu", weights_only=True)
    restored = tr.InstinctForCausalLM(cfg)
    restored.load_state_dict(payload["model"])
    opt2 = FP32MasterWeightOptimizer(restored, lr=8e-7, optimizer="adamw", cpu_threads=1)
    opt2.load_state_dict(payload["optimizer"])
    for m, o in ((model, opt), (restored, opt2)):
        o.zero_grad()
        for p in m.parameters():
            p.grad = torch.full_like(p, -.25)
        o.step()
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(), restored.parameters()))
    assert payload["rng_state"] == rng.getstate() and payload["prob_stats"] == stats
    path.write_text(json.dumps(dict(meta, step=2))+"\n")
    with pytest.raises(ValueError, match="mismatch"):
        run.verify_saved(out, ckpt, "test", policy)

"""Standardized local Base / Pretrain / CPT benchmark suite (16 GiB VRAM safe).

Runs in fixed order against a weights-only `.pth` (or native `.npz`, auto-converted
on CPU via `scripts/convert_cublas_checkpoint.py`):
  0. Weight health check (NaN/Inf, max |w|, q_norm/k_norm RMS)
  1. HumanEval (prompt_style=base, greedy T=0, 164 tasks via `eval_humaneval.py`)
  2. MBPP / MBPP+ (all 378 official EvalPlus v0.2.0 tasks, base greedy, WASI-graded)
  3. GSM8K (first 300 test, 4-shot base CoT, greedy)
  4. MMLU (0-shot full test 14,042 across 57 subjects + 4-category breakdown)
  5. ARC-Challenge (0-shot full test 1,172, acc & acc_norm) + BoolQ (val 3,270)
  6. WikiText-2 raw test PPL/BPB (2K/1K + 4K/8K/16K non-overlapping + 16K buckets)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

__package__ = "scripts"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_direct_root_finder() -> bool:
    try:
        os.listdir(REPO_ROOT)
        return False
    except OSError:
        import importlib.util
        sc = REPO_ROOT / "scripts" / "_win_root_finder" / "sitecustomize.py"
        if sc.is_file():
            spec = importlib.util.spec_from_file_location("_win_root_finder_sc", sc)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
        return True


_NEED_ROOT_FINDER = _ensure_direct_root_finder()


def _child_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ, **extra)
    if _NEED_ROOT_FINDER:
        finder_dir = str(REPO_ROOT / "scripts" / "_win_root_finder")
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{finder_dir}{os.pathsep}{prev}" if prev else finder_dir
    return env

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# Windows DLL order: datasets before torch
from datasets import load_dataset  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import eval_llm  # noqa: E402
from eval_batch import generate_batches  # noqa: E402
from eval_gsm8k import extract_answer as gsm8k_extract_answer, load_problems as gsm8k_load_problems  # noqa: E402

# Official MMLU subject -> category mapping (Hendrycks et al.)
MMLU_SUBCATEGORIES = {
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_medicine": "Other",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "econometrics": "Social_Sciences",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "formal_logic": "Humanities",
    "global_facts": "Other",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_european_history": "Humanities",
    "high_school_geography": "Social_Sciences",
    "high_school_government_and_politics": "Social_Sciences",
    "high_school_macroeconomics": "Social_Sciences",
    "high_school_mathematics": "STEM",
    "high_school_microeconomics": "Social_Sciences",
    "high_school_physics": "STEM",
    "high_school_psychology": "Social_Sciences",
    "high_school_statistics": "STEM",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "human_aging": "Other",
    "human_sexuality": "Social_Sciences",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "machine_learning": "STEM",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "nutrition": "Other",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_accounting": "Other",
    "professional_law": "Humanities",
    "professional_medicine": "Other",
    "professional_psychology": "Social_Sciences",
    "public_relations": "Social_Sciences",
    "security_studies": "Social_Sciences",
    "sociology": "Social_Sciences",
    "us_foreign_policy": "Social_Sciences",
    "virology": "Other",
    "world_religions": "Humanities",
}

GSM8K_4SHOT_HASH_PREFIX = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6.\n#### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\n#### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
    "After eating 35, they had 74 - 35 = 39.\n#### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
    "How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
    "So he gave Denny 20 - 12 = 8.\n#### 8\n\n"
)

# Standard non-Markdown 4-shot delimiter ("The answer is <N>.") avoids collisions with
# Markdown H4 headings (`#### 1`, `#### 10`, `#### Solution`) present in STEM/code CPT corpora.
GSM8K_4SHOT_PREFIX = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6.\nThe answer is 6.\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\nThe answer is 5.\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
    "After eating 35, they had 74 - 35 = 39.\nThe answer is 39.\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
    "How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
    "So he gave Denny 20 - 12 = 8.\nThe answer is 8.\n\n"
)

_ANSWER_IS_RE = re.compile(
    r"(?i)the\s+answer\s+is\s+\$?([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+))\.?(?=\s|$)"
)


def extract_gsm8k_answer_is(text: str) -> str | None:
    """Strictly extract the final numeric value following `The answer is [$]<number>.`."""
    matches = list(_ANSWER_IS_RE.finditer(text))
    if not matches:
        return None
    raw = matches[-1].group(1).replace(",", "")
    try:
        value = Decimal(raw)
        return str(value) if value else "0"
    except InvalidOperation:
        return None


def strip_markdown_unit_tests(raw_response: str) -> str:
    """Strip trailing markdown `### Unit Tests` scaffolding (e.g. `from solution import ...`) before MBPP sanitize."""
    m = re.search(r"(?im)\r?\n```[ \t]*\r?\n+#{1,4}\s+Unit\s+Tests?\b|\r?\n#{1,4}\s+Unit\s+Tests?\b", raw_response)
    return raw_response[: m.start()] if m else raw_response


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_hf_dataset(*args, **kwargs):
    """Load a HuggingFace dataset, rebuilding stale Arrow caches from local downloads if missing."""
    try:
        return load_dataset(*args, **kwargs)
    except FileNotFoundError:
        return load_dataset(*args, download_mode="reuse_cache_if_exists", **kwargs)


def ensure_pth(weights_path: Path) -> Path:
    if weights_path.suffix == ".pth":
        return weights_path
    pth = weights_path.with_suffix(".pth")
    if not pth.is_file() or pth.stat().st_mtime < weights_path.stat().st_mtime:
        print(f"[convert] {weights_path} -> {pth}", flush=True)
        env = _child_env(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/convert_cublas_checkpoint.py"),
                "--input", str(weights_path),
                "--output", str(pth),
            ],
            check=True,
            env=env,
        )
    return pth


def run_humaneval_base(
    checkpoint_pth: Path,
    tokenizer: str,
    config_path: str | None,
    output_jsonl: Path,
    batch_size: int = 16,
    workers: int = 8,
    resume: bool = False,
) -> dict:
    """Invoke root eval_humaneval.py (prompt_style=base, greedy T=0, 164 tasks)."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "eval_humaneval.py"),
        "--mode", "all",
        "--load_from", tokenizer,
        "--checkpoint_path", str(checkpoint_pth),
        "--prompt_style", "base",
        "--temperature", "0",
        "--num_samples", "1",
        "--batch_size", str(batch_size),
        "--workers", str(workers),
        "--max_new_tokens", "512",
        "--inference_compile", "auto",
        "--output", str(output_jsonl),
    ]
    if resume:
        cmd.append("--resume")
    if config_path:
        cmd.extend(["--config_path", config_path])
    t0 = time.monotonic()
    env = _child_env(PYTHONUTF8="1")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)
    metrics_path = Path(str(output_jsonl) + "_metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["elapsed_s"] = round(time.monotonic() - t0, 1)
    metrics["output_jsonl"] = str(output_jsonl)
    metrics["metrics_json"] = str(metrics_path)
    return metrics


def check_weight_health(model: torch.nn.Module) -> dict:
    n_tensors = 0
    n_nan = 0
    n_inf = 0
    max_abs = 0.0
    max_abs_name = ""
    q_rms = []
    k_rms = []
    total_bytes = 0
    for name, p in model.named_parameters():
        n_tensors += 1
        total_bytes += p.numel() * p.element_size()
        t = p.detach().float()
        n_nan += int(torch.isnan(t).sum().item())
        n_inf += int(torch.isinf(t).sum().item())
        m = float(t.abs().max().item()) if t.numel() else 0.0
        if m > max_abs:
            max_abs = m
            max_abs_name = name
        if "q_norm" in name:
            q_rms.append(float(t.pow(2).mean().sqrt().item()))
        elif "k_norm" in name:
            k_rms.append(float(t.pow(2).mean().sqrt().item()))
    return {
        "tensors": n_tensors,
        "nan": n_nan,
        "inf": n_inf,
        "global_max_abs": round(max_abs, 4),
        "global_max_abs_tensor": max_abs_name,
        "q_norm_rms_range": [round(min(q_rms), 3), round(max(q_rms), 3)] if q_rms else [],
        "k_norm_rms_range": [round(min(k_rms), 3), round(max(k_rms), 3)] if k_rms else [],
        "vram_weights_gib": round(total_bytes / (1024**3), 2),
    }


@torch.inference_mode()
def eval_wikitext2(model, tokenizer, device: str) -> dict:
    t0 = time.monotonic()
    ds = load_hf_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"])
    utf8_bytes = len(text.encode("utf-8"))
    ids = tokenizer.encode(text, add_special_tokens=False)
    n_tokens = len(ids)
    input_ids_all = torch.tensor(ids, dtype=torch.long)

    def run_window(ctx: int, stride: int, bucket_size: int = 0):
        total_nll = 0.0
        total_tok = 0
        bucket_nll = defaultdict(float)
        bucket_tok = defaultdict(int)
        prev_end = 0
        for begin in range(0, n_tokens, stride):
            end = min(begin + ctx, n_tokens)
            trg_len = end - prev_end
            if trg_len <= 0 or end - begin < 2:
                break
            chunk = input_ids_all[begin:end].unsqueeze(0).to(device)
            logits = model(input_ids=chunk, use_cache=False).logits
            shift_logits = logits[0, :-1, :].float()
            shift_labels = chunk[0, 1:]
            losses = F.cross_entropy(shift_logits, shift_labels, reduction="none")
            start_idx = 0 if begin == 0 else max(0, (end - begin) - 1 - trg_len)
            valid_losses = losses[start_idx:]
            total_nll += float(valid_losses.sum().item())
            total_tok += int(valid_losses.numel())
            if bucket_size > 0:
                for offset in range(0, valid_losses.numel(), bucket_size):
                    sub = valid_losses[offset : offset + bucket_size]
                    pos_start = start_idx + 1 + offset
                    b = pos_start // bucket_size
                    bucket_nll[b] += float(sub.sum().item())
                    bucket_tok[b] += int(sub.numel())
            prev_end = end
            if end == n_tokens:
                break
        avg_nll = total_nll / max(total_tok, 1)
        ppl = math.exp(avg_nll)
        bpb = (total_nll / math.log(2.0)) / (utf8_bytes * (total_tok / max(n_tokens, 1)))
        res = {
            "ctx": ctx,
            "stride": stride,
            "scored_tokens": total_tok,
            "avg_nll": round(avg_nll, 4),
            "ppl": round(ppl, 3),
            "bpb": round(bpb, 4),
        }
        if bucket_size > 0:
            buckets = {}
            for b in sorted(bucket_tok):
                if bucket_tok[b] > 0:
                    bnll = bucket_nll[b] / bucket_tok[b]
                    buckets[f"{b*bucket_size//1024}k-{(b+1)*bucket_size//1024}k"] = {
                        "tokens": bucket_tok[b],
                        "ppl": round(math.exp(bnll), 3),
                        "avg_nll": round(bnll, 4),
                    }
            res["position_buckets"] = buckets
        return res

    std = run_window(2048, 1024)
    std["tokens"] = n_tokens
    std["utf8_bytes"] = utf8_bytes
    std["bytes_per_token"] = round(utf8_bytes / max(n_tokens, 1), 3)
    std["elapsed_s"] = round(time.monotonic() - t0, 1)
    print(f"[WikiText-2 ctx=2048/stride=1024] PPL={std['ppl']} BPB={std['bpb']} ({std['elapsed_s']}s)", flush=True)

    max_pos = int(getattr(model.config, "max_position_embeddings", 4096) or 4096)
    long_ctx = {}
    for ctx in (4096, 8192, 16384):
        if ctx > max_pos:
            continue
        t1 = time.monotonic()
        r = run_window(ctx, ctx, bucket_size=4096 if ctx == 16384 else 0)
        r["elapsed_s"] = round(time.monotonic() - t1, 1)
        long_ctx[f"ctx_{ctx}"] = r
        print(f"[WikiText-2 ctx={ctx}] PPL={r['ppl']} BPB={r['bpb']} ({r['elapsed_s']}s)", flush=True)
        if "position_buckets" in r:
            print(f"  16K buckets: {r['position_buckets']}", flush=True)
        torch.cuda.empty_cache()

    return {"wikitext2_raw_test": std, "wikitext2_long_ctx": long_ctx}


@torch.inference_mode()
def score_loglikelihood_pairs(
    model,
    tokenizer,
    items: list[tuple[str, str]],
    device: str,
    batch_size: int = 16,
    max_tokens_per_batch: int = 6144,
) -> list[float]:
    encoded = []
    for idx, (ctx, cont) in enumerate(items):
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        full_ids = tokenizer.encode(ctx + cont, add_special_tokens=False)
        if len(full_ids) <= len(ctx_ids):
            cont_ids = tokenizer.encode(cont, add_special_tokens=False)
            full_ids = ctx_ids + cont_ids
        if len(full_ids) > 4096:
            drop = len(full_ids) - 4096
            full_ids = full_ids[drop:]
            ctx_len = max(1, len(ctx_ids) - drop)
        else:
            ctx_len = len(ctx_ids)
        encoded.append((idx, full_ids, ctx_len))

    encoded.sort(key=lambda x: len(x[1]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    results = [0.0] * len(items)

    idx_pos = 0
    while idx_pos < len(encoded):
        batch = []
        max_len = 0
        while idx_pos < len(encoded) and len(batch) < batch_size:
            cand_len = len(encoded[idx_pos][1])
            new_max = max(max_len, cand_len)
            if batch and new_max * (len(batch) + 1) > max_tokens_per_batch:
                break
            batch.append(encoded[idx_pos])
            max_len = new_max
            idx_pos += 1
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for bi, (_, seq, _) in enumerate(batch):
            L = len(seq)
            input_ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        for bi, (orig_idx, seq, ctx_len) in enumerate(batch):
            L = len(seq)
            s = max(1, ctx_len)
            if s >= L:
                results[orig_idx] = -1e9
                continue
            target = input_ids[bi, s:L]
            lp = F.log_softmax(logits[bi, s - 1 : L - 1, :].float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            results[orig_idx] = float(lp.sum().item())
        del logits, input_ids, attn_mask
    torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def eval_arc_challenge(model, tokenizer, device: str, max_tokens_per_batch: int = 6144) -> dict:
    t0 = time.monotonic()
    ds = load_hf_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    pairs, meta = [], []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        gold_idx = labels.index(row["answerKey"])
        ctx = f"Question: {row['question']}\nAnswer:"
        start = len(pairs)
        for ctext in texts:
            pairs.append((ctx, " " + ctext))
        meta.append((start, len(texts), gold_idx, [max(1, len(ct.encode("utf-8"))) for ct in texts]))

    lls = score_loglikelihood_pairs(model, tokenizer, pairs, device, batch_size=32, max_tokens_per_batch=max_tokens_per_batch)
    correct = correct_norm = 0
    for start, n_c, gold_idx, lengths in meta:
        scores = lls[start : start + n_c]
        if max(range(n_c), key=lambda i: scores[i]) == gold_idx:
            correct += 1
        if max(range(n_c), key=lambda i: scores[i] / lengths[i]) == gold_idx:
            correct_norm += 1
    n = len(meta)
    res = {"n": n, "acc": round(correct / n, 4), "acc_norm": round(correct_norm / n, 4), "elapsed_s": round(time.monotonic() - t0, 1)}
    print(f"[ARC-Challenge] n={n} acc={res['acc']*100:.2f}% acc_norm={res['acc_norm']*100:.2f}% ({res['elapsed_s']}s)", flush=True)
    return res


@torch.inference_mode()
def eval_boolq(model, tokenizer, device: str, max_tokens_per_batch: int = 6144) -> dict:
    t0 = time.monotonic()
    ds = load_hf_dataset("google/boolq", split="validation")
    pairs, golds = [], []
    for row in ds:
        ctx = f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:"
        pairs.append((ctx, " no"))
        pairs.append((ctx, " yes"))
        golds.append(1 if row["answer"] else 0)
    lls = score_loglikelihood_pairs(model, tokenizer, pairs, device, batch_size=16, max_tokens_per_batch=max_tokens_per_batch)
    correct = correct_norm = 0
    for i, g in enumerate(golds):
        ll_no, ll_yes = lls[2 * i], lls[2 * i + 1]
        if (1 if ll_yes > ll_no else 0) == g:
            correct += 1
        if (1 if (ll_yes / 3.0) > (ll_no / 2.0) else 0) == g:
            correct_norm += 1
    n = len(golds)
    res = {"n": n, "acc": round(correct / n, 4), "acc_norm": round(correct_norm / n, 4), "elapsed_s": round(time.monotonic() - t0, 1)}
    print(f"[BoolQ] n={n} acc={res['acc']*100:.2f}% acc_norm={res['acc_norm']*100:.2f}% ({res['elapsed_s']}s)", flush=True)
    return res


@torch.inference_mode()
def eval_mmlu(model, tokenizer, device: str, max_tokens_per_batch: int = 6144) -> dict:
    t0 = time.monotonic()
    ds = load_hf_dataset("cais/mmlu", "all", split="test")
    choice_ids = []
    for letter in (" A", " B", " C", " D"):
        toks = tokenizer.encode(letter, add_special_tokens=False)
        assert len(toks) == 1, f"Expected 1 token for {letter!r}, got {toks}"
        choice_ids.append(toks[0])
    choice_ids_t = torch.tensor(choice_ids, dtype=torch.long, device=device)

    encoded = []
    for idx, row in enumerate(ds):
        subj = row["subject"]
        c = row["choices"]
        prompt = (
            f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
            f"{row['question']}\n"
            f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\n"
            f"Answer:"
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > 4096:
            ids = ids[-4096:]
        encoded.append((idx, ids, int(row["answer"]), subj))

    encoded.sort(key=lambda x: len(x[1]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    total_correct = 0
    cat_correct, cat_total = defaultdict(int), defaultdict(int)
    subj_correct, subj_total = defaultdict(int), defaultdict(int)

    idx_pos = 0
    while idx_pos < len(encoded):
        batch = []
        max_len = 0
        while idx_pos < len(encoded) and len(batch) < 16:
            cand_len = len(encoded[idx_pos][1])
            new_max = max(max_len, cand_len)
            if batch and new_max * (len(batch) + 1) > max_tokens_per_batch:
                break
            batch.append(encoded[idx_pos])
            max_len = new_max
            idx_pos += 1
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, (_, seq, _, _) in enumerate(batch):
            L = len(seq)
            input_ids[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1
            last_pos.append(L - 1)
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        pos_t = torch.tensor(last_pos, dtype=torch.long, device=device)
        batch_idx = torch.arange(len(batch), device=device)
        preds = logits[batch_idx, pos_t, :][:, choice_ids_t].argmax(dim=-1).tolist()
        del logits, input_ids, attn_mask
        for pred, (_, _, gold, subj) in zip(preds, batch):
            ok = int(pred == gold)
            total_correct += ok
            cat = MMLU_SUBCATEGORIES.get(subj, "Other")
            cat_correct[cat] += ok
            cat_total[cat] += 1
            subj_correct[subj] += ok
            subj_total[subj] += 1
    torch.cuda.empty_cache()

    n = len(encoded)
    by_cat = {cat: round(cat_correct[cat] / cat_total[cat], 4) for cat in sorted(cat_total)}
    subj_accs = sorted(
        [(s, round(subj_correct[s] / subj_total[s], 4), subj_total[s]) for s in subj_total],
        key=lambda x: x[1],
        reverse=True,
    )
    res = {
        "n": n,
        "acc": round(total_correct / n, 4),
        "by_category": by_cat,
        "top5_subjects": subj_accs[:5],
        "bottom5_subjects": subj_accs[-5:],
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"[MMLU 0-shot] n={n} acc={res['acc']*100:.2f}% by_cat={by_cat} ({res['elapsed_s']}s)", flush=True)
    return res


def eval_gsm8k_4shot(
    model,
    tokenizer,
    base_args,
    limit: int = 300,
    batch_size: int = 8,
    delimiter: str = "answer_is",
) -> dict:
    t0 = time.monotonic()
    problems = gsm8k_load_problems(limit=limit)
    prefix = GSM8K_4SHOT_HASH_PREFIX if delimiter == "hash" else GSM8K_4SHOT_PREFIX
    extractor = gsm8k_extract_answer if delimiter == "hash" else extract_gsm8k_answer_is
    jobs = []
    for idx, (task_id, prob) in enumerate(problems.items()):
        text = prefix + f"Question: {prob['question']}\nAnswer:"
        jobs.append({"task_id": task_id, "text": text, "index": idx, "gold": prob["gold_answer"], "q": prob["question"]})

    gen_args = argparse.Namespace(**vars(base_args))
    gen_args.temperature = 0.0
    gen_args.top_p = 1.0
    gen_args.max_new_tokens = 384

    correct = formatted = 0
    samples = []
    for job, response, _ in generate_batches(gen_args, model, tokenizer, jobs, batch_size, 42):
        cut = response
        for marker in ("\nQuestion:", "\n\nQuestion:"):
            if marker in cut:
                cut = cut.split(marker, 1)[0]
        pred = extractor(cut)
        if pred is not None:
            formatted += 1
        if pred is not None and Decimal(pred) == Decimal(job["gold"]):
            correct += 1
        if len(samples) < 5:
            samples.append({"q": job["q"][:140], "gold": job["gold"], "pred": pred, "out": cut[:240]})

    n = len(jobs)
    res = {
        "n": n,
        "delimiter": delimiter,
        "acc": round(correct / n, 4),
        "correct": correct,
        "format_rate": round(formatted / n, 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "samples": samples,
    }
    print(
        f"[GSM8K 4-shot base CoT ({delimiter})] n={n} acc={res['acc']*100:.2f}% ({correct}/{n}) "
        f"format={res['format_rate']*100:.1f}% ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


MBPP_3SHOT_PREFIX = (
    '"""\n'
    'Write a function to return the sum of all even integers in a given list.\n'
    'assert sum_even([1, 2, 3, 4]) == 6\n'
    '"""\n'
    'def sum_even(nums):\n'
    '    return sum(x for x in nums if x % 2 == 0)\n\n'
    '"""\n'
    'Write a python function to check whether a given string is a palindrome.\n'
    'assert is_pal("radar") == True\n'
    '"""\n'
    'def is_pal(s):\n'
    '    return s == s[::-1]\n\n'
    '"""\n'
    'Write a function to count how many times a target character appears in a string.\n'
    'assert count_char("banana", "a") == 3\n'
    '"""\n'
    'def count_char(text, ch):\n'
    '    return text.count(ch)\n\n'
)


def eval_mbpp_plus_base(
    model,
    tokenizer,
    base_args,
    out_dir: Path,
    batch_size: int = 8,
    workers: int = 8,
    *,
    max_new_tokens: int = 384,
    few_shot_prefix: str = "",
    tag: str = "MBPP / MBPP+ base greedy",
) -> dict:
    t0 = time.monotonic()
    from scripts import eval_mbpp_wasi

    tasks = eval_mbpp_wasi.load_mbpp_plus_problems()
    jobs = [
        {"task_id": key, "text": few_shot_prefix + prob["prompt"], "raw_prompt": prob["prompt"], "index": idx, "entry_point": prob["entry_point"]}
        for idx, (key, prob) in enumerate(tasks.items())
    ]

    gen_args = argparse.Namespace(**vars(base_args))
    gen_args.temperature = 0.0
    gen_args.top_p = 1.0
    gen_args.max_new_tokens = int(max_new_tokens)

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "mbpp_base_samples.jsonl"
    raw_rows = []
    for job, response, tok_count in generate_batches(gen_args, model, tokenizer, jobs, batch_size, 42):
        # For 3-shot base completion, cut before the next few-shot problem boundary if generated.
        cut_resp = response
        if few_shot_prefix:
            for marker in ('\n"""\nWrite a ', '\n"""\nwrite a '):
                if marker in cut_resp:
                    cut_resp = cut_resp.split(marker, 1)[0]
        raw_rows.append({
            "task_id": job["task_id"],
            "raw_response": job["raw_prompt"] + cut_resp,
            "completion": cut_resp,
            "generated_tokens": tok_count,
        })
    with samples_path.open("w", encoding="utf-8") as f:
        for r in raw_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    gen_s = time.monotonic() - t0
    print(f"[{tag}] Generated {len(raw_rows)} greedy completions (max_new={max_new_tokens}) in {gen_s:.1f}s; grading in WASI...", flush=True)

    t_grade = time.monotonic()
    sanitize, common, _ = eval_mbpp_wasi.load_official_evalplus_code()
    references = eval_mbpp_wasi.load_mbpp_references()
    judge = "\n".join((eval_mbpp_wasi.GUEST_IMPORTS, common, eval_mbpp_wasi.CHECK_BODY))

    def grade_one(row):
        key = row["task_id"]
        prob = tasks[key]
        cleaned_raw = strip_markdown_unit_tests(row["raw_response"])
        solution = sanitize(cleaned_raw, entrypoint=prob["entry_point"])
        grades = eval_mbpp_wasi.grade_mbpp_solution(prob, solution, references[key], judge)
        comp = row["completion"]
        m_doc = re.search(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', comp)
        doc_chars = len(m_doc.group(0)) if m_doc else 0
        has_gdoc = bool(re.search(r"(Args:|Parameters:|Returns:|Raises:|Examples:)", comp))
        has_raise = bool(re.search(r"raise\s+(ValueError|TypeError|IndexError|KeyError)\s*\(", solution))
        san_empty = (not solution.strip()) or (f"def {prob['entry_point']}" not in solution)
        return {
            "task_id": key,
            "base": grades["base"]["result"],
            "plus": grades["plus"]["result"],
            "grades": grades,
            "_diag": {
                "doc_chars": doc_chars,
                "has_gdoc": has_gdoc,
                "has_raise": has_raise,
                "san_empty": san_empty,
                "code_lines": len([ln for ln in solution.splitlines() if ln.strip()]),
            },
        }

    graded = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(grade_one, r) for r in raw_rows]):
            graded.append(fut.result())

    base_pass = sum(1 for g in graded if g["base"] == "passed")
    plus_pass = sum(1 for g in graded if g["base"] == "passed" and g["plus"] == "passed")
    n = len(graded)
    diag = {
        "avg_doc_chars": round(sum(g["_diag"]["doc_chars"] for g in graded) / max(n, 1), 1),
        "google_doc_rate": round(sum(1 for g in graded if g["_diag"]["has_gdoc"]) / max(n, 1), 4),
        "defensive_raise_rate": round(sum(1 for g in graded if g["_diag"]["has_raise"]) / max(n, 1), 4),
        "sanitized_empty_count": sum(1 for g in graded if g["_diag"]["san_empty"]),
        "avg_code_lines": round(sum(g["_diag"]["code_lines"] for g in graded) / max(n, 1), 1),
    }
    results_path = out_dir / "mbpp_base_results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for g in sorted(graded, key=lambda x: x["task_id"]):
            clean_g = {k: v for k, v in g.items() if k != "_diag"}
            f.write(json.dumps(clean_g, ensure_ascii=False) + "\n")

    res = {
        "n": n,
        "max_new_tokens": int(max_new_tokens),
        "few_shot": bool(few_shot_prefix),
        "mbpp_base_pass1": round(base_pass / n, 4),
        "mbpp_base_passed": base_pass,
        "mbpp_plus_pass1": round(plus_pass / n, 4),
        "mbpp_plus_passed": plus_pass,
        "diagnostics": diag,
        "gen_elapsed_s": round(gen_s, 1),
        "grade_elapsed_s": round(time.monotonic() - t_grade, 1),
    }
    print(
        f"[{tag}] n={n} MBPP={res['mbpp_base_pass1']*100:.2f}% ({base_pass}/{n}) | "
        f"MBPP+={res['mbpp_plus_pass1']*100:.2f}% ({plus_pass}/{n}) | "
        f"raise={diag['defensive_raise_rate']*100:.1f}% san_empty={diag['sanitized_empty_count']} "
        f"avg_doc={diag['avg_doc_chars']}c (gen {res['gen_elapsed_s']}s, grade {res['grade_elapsed_s']}s)",
        flush=True,
    )
    return res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="Path to weights `.pth` or native `.npz` (auto-converted on CPU)")
    p.add_argument("--tokenizer", default="model_v3", help="Tokenizer directory (default: model_v3)")
    p.add_argument("--config_path", default=None, help="Optional model JSON config (auto-resolved from sibling .json if omitted)")
    p.add_argument("--output_json", required=True, help="Destination benchmark summary JSON path")
    p.add_argument("--mbpp_out_dir", default=None, help="Directory for MBPP/MBPP+ samples and WASI results")
    p.add_argument("--humaneval_out", default=None, help="Output JSONL path for HumanEval base greedy run")
    p.add_argument("--resume_humaneval", action="store_true", help="Resume/grade existing HumanEval output JSONL")
    p.add_argument("--tasks", default="health,humaneval,mbpp,gsm8k,mmlu,arc,boolq,wikitext",
                   help="Comma-separated tasks to run in order")
    p.add_argument("--batch_size", type=int, default=8, help="Generation batch size for GSM8K and MBPP+")
    p.add_argument("--humaneval_batch_size", type=int, default=16, help="Generation batch size for HumanEval")
    p.add_argument("--max_tokens_per_batch", type=int, default=6144, help="Dynamic token cap for MC log-likelihood batching")
    p.add_argument("--wasi_workers", type=int, default=8, help="Parallel WASI workers for MBPP+ grading")
    p.add_argument("--gsm8k_delimiter", choices=("answer_is", "hash"), default="answer_is",
                   help="4-shot GSM8K final-answer delimiter (default: answer_is; hash = legacy ####)")
    return p


def main():
    args = build_parser().parse_args()
    raw_weights = Path(args.checkpoint)
    ckpt_pth = ensure_pth(raw_weights)
    cfg_path = args.config_path
    if cfg_path is None and ckpt_pth.with_suffix(".json").is_file():
        cfg_path = str(ckpt_pth.with_suffix(".json"))

    wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_path = Path(args.output_json)
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    summary.setdefault("benchmarks", {})

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Run HumanEval in its own clean subprocess BEFORE loading the in-process model (avoids double VRAM)
    if "humaneval" in wanted:
        he_out = Path(args.humaneval_out) if args.humaneval_out else out_path.with_name(out_path.stem + "_humaneval_base.jsonl")
        summary["benchmarks"]["humaneval_base_greedy"] = run_humaneval_base(
            ckpt_pth,
            args.tokenizer,
            cfg_path,
            he_out,
            batch_size=args.humaneval_batch_size,
            workers=args.wasi_workers,
            resume=args.resume_humaneval,
        )
        save()

    inproc_tasks = [t for t in wanted if t != "humaneval"]
    if not inproc_tasks:
        print("EVAL_SUITE_DONE", flush=True)
        return

    cli = ["--device", "cuda", "--load_from", args.tokenizer, "--checkpoint_path", str(ckpt_pth), "--inference_compile", "auto"]
    if cfg_path:
        cli.extend(["--config_path", cfg_path])
    llm_args = eval_llm.build_parser().parse_args(cli)
    model, tokenizer = eval_llm.init_model(llm_args)
    device = llm_args.device

    summary.update({
        "checkpoint_input": str(raw_weights),
        "checkpoint_pth": str(ckpt_pth),
        "checkpoint_pth_sha256": sha256_file(ckpt_pth),
        "config_path": cfg_path,
        "tokenizer": args.tokenizer,
        "gpu": torch.cuda.get_device_name(0),
        "precision": str(next(model.parameters()).dtype),
        "max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
        "rope_theta": getattr(model.config, "rope_theta", None),
    })
    if raw_weights.suffix == ".npz" and raw_weights.is_file():
        summary["checkpoint_npz_sha256"] = sha256_file(raw_weights)
    save()

    mbpp_dir = Path(args.mbpp_out_dir) if args.mbpp_out_dir else out_path.with_name(out_path.stem + "_mbpp")

    for task in inproc_tasks:
        if task == "health":
            summary["weight_health"] = check_weight_health(model)
            print("[Weight Health]", summary["weight_health"], flush=True)
        elif task == "mbpp":
            summary["benchmarks"]["mbpp_plus_base_greedy"] = eval_mbpp_plus_base(
                model, tokenizer, llm_args, mbpp_dir, batch_size=args.batch_size, workers=args.wasi_workers
            )
            torch.cuda.empty_cache()
        elif task == "mbpp512":
            summary["benchmarks"]["mbpp_plus_base_greedy_512"] = eval_mbpp_plus_base(
                model,
                tokenizer,
                llm_args,
                mbpp_dir.with_name(mbpp_dir.name + "_512"),
                batch_size=args.batch_size,
                workers=args.wasi_workers,
                max_new_tokens=512,
                tag="MBPP / MBPP+ base greedy (512 tok)",
            )
            torch.cuda.empty_cache()
        elif task == "mbpp3shot":
            summary["benchmarks"]["mbpp_plus_3shot_greedy"] = eval_mbpp_plus_base(
                model,
                tokenizer,
                llm_args,
                mbpp_dir.with_name(mbpp_dir.name + "_3shot"),
                batch_size=args.batch_size,
                workers=args.wasi_workers,
                max_new_tokens=384,
                few_shot_prefix=MBPP_3SHOT_PREFIX,
                tag="MBPP / MBPP+ 3-shot greedy",
            )
            torch.cuda.empty_cache()
        elif task == "gsm8k":
            summary["benchmarks"]["gsm8k_4shot_300"] = eval_gsm8k_4shot(
                model, tokenizer, llm_args, limit=300, batch_size=args.batch_size, delimiter=args.gsm8k_delimiter
            )
            torch.cuda.empty_cache()
        elif task == "mmlu":
            summary["benchmarks"]["mmlu_0shot_all"] = eval_mmlu(
                model, tokenizer, device, max_tokens_per_batch=args.max_tokens_per_batch
            )
        elif task == "arc":
            summary["benchmarks"]["arc_challenge_test"] = eval_arc_challenge(
                model, tokenizer, device, max_tokens_per_batch=args.max_tokens_per_batch
            )
        elif task == "boolq":
            summary["benchmarks"]["boolq_val"] = eval_boolq(
                model, tokenizer, device, max_tokens_per_batch=args.max_tokens_per_batch
            )
        elif task == "wikitext":
            summary["benchmarks"].update(eval_wikitext2(model, tokenizer, device))
        else:
            raise ValueError(f"Unknown base suite task: {task!r}")
        save()

    print("EVAL_SUITE_DONE", flush=True)


if __name__ == "__main__":
    main()

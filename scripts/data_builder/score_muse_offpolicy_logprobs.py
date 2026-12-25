"""One-shot offline Muse-Glimmer-1.5 teacher log-prob scorer for calibrated off-policy SFT.

Scores every WASI-verified trace in `verified_sft.jsonl` once against the live local vLLM server
(`Muse-Glimmer-1.5-30B-NVFP4`) using parallel `/v1/completions` prefill (`echo=True, logprobs=1`),
aligns Muse's 202,048-vocab token log-probs onto Instinct V3's exact 24,576-vocab `SFTDataset`
token IDs via UTF-8 byte-span matching (`align_teacher_logps_to_student_completion`), and writes a
compact resumable sidecar keyed by the cryptographic SHA-256 of each document's exact student
`input_ids`.

`pack_v3_sft_16k.py --teacher-logps-sidecar <out.jsonl>` then attaches the `teacher_logps` column
directly onto packed 16K/32K Arrow IPC Stream shards so `trainer/train_cublas.py` can run
teacher-calibrated off-policy distillation at full native cuBLAS speed with zero teacher VRAM
swapping during training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Windows safety (AGENTS.md): import datasets before torch if datasets is loaded indirectly.
try:
    import datasets  # noqa: F401
except Exception:
    pass

from transformers import AutoTokenizer

from scripts.data_loader.lm_dataset import (
    _create_chat_prompt,
    post_processing_chat,
    pre_processing_chat,
)
from trainer.opd_utils import (
    HttpVllmTeacherScorer,
    TEACHER_LP_MISSING_SENTINEL,
    align_teacher_logps_to_student_completion,
    build_teacher_sequence_plan,
    split_completion_segments,
)

EXPECTED_V3_BOS = [1, 430, 9879, 46]
EXPECTED_V3_EOS = [2, 46]


def hash_token_ids(ids: list[int]) -> str:
    """Stable cryptographic SHA-256 over a sequence of int32 token IDs."""
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def find_assistant_completion_slice(
    input_ids: list[int],
    bos_id: list[int] = EXPECTED_V3_BOS,
    eos_id: list[int] = EXPECTED_V3_EOS,
) -> tuple[int, int] | None:
    """Locate the `(comp_start, comp_end)` slice of the last assistant turn in `input_ids`.

    `comp_start` is the first token immediately after `<|im_start|>assistant\\n` (`bos_id`),
    and `comp_end` is inclusive of `<|im_end|>` (the first token of `eos_id`) so
    `split_completion_segments` sees the exact completion + EOS token.
    """
    n = len(input_ids)
    b_len = len(bos_id)
    e_len = len(eos_id)
    last_start = -1
    for i in range(n - b_len + 1):
        if input_ids[i : i + b_len] == bos_id:
            last_start = i + b_len
    if last_start < 0 or last_start >= n:
        return None
    end_pos = n
    for j in range(last_start, n - e_len + 1):
        if input_ids[j : j + e_len] == eos_id:
            # Include `<|im_end|>` (`eos_id[0]`) as the completion EOS token
            end_pos = j + 1
            break
    return last_start, end_pos


def tokenize_student_sft_doc(
    student_tok,
    conversations: list[dict[str, Any]],
    *,
    max_length: int,
) -> list[int] | None:
    """Reproduce `pack_v3_sft_16k.py`'s exact single-document student tokenization."""
    conv = pre_processing_chat(conversations, add_system_ratio=0.0)
    prompt = _create_chat_prompt(student_tok, conv)
    prompt = post_processing_chat(prompt, empty_think_ratio=1.0)
    ids = list(
        student_tok(
            prompt,
            max_length=max_length + 1,
            truncation=True,
        ).input_ids
    )
    if len(ids) > max_length:
        return None
    return ids


def score_single_sft_row(
    row: dict[str, Any],
    student_tok,
    teacher: HttpVllmTeacherScorer,
    *,
    max_length: int,
    max_teacher_len: int,
    max_span_tokens: int,
    bos_id: list[int],
    eos_id: list[int],
    default_effort: str = "medium",
) -> dict[str, Any] | None:
    """Compute student-aligned teacher log-probs for one ChatML SFT row."""
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    input_ids = tokenize_student_sft_doc(student_tok, convs, max_length=max_length)
    if input_ids is None:
        return {"status": "overlength", "id": str(row.get("id") or "")}

    doc_sha = hash_token_ids(input_ids)
    sl = find_assistant_completion_slice(input_ids, bos_id=bos_id, eos_id=eos_id)
    if sl is None:
        return {"status": "no_assistant_slice", "id": str(row.get("id") or ""), "input_sha256": doc_sha}
    comp_start, comp_end = sl
    comp_ids = input_ids[comp_start:comp_end]
    if not comp_ids:
        return {"status": "empty_comp", "id": str(row.get("id") or ""), "input_sha256": doc_sha}

    prompt_msgs: list[dict[str, str]] = []
    for turn in convs:
        role = str(turn.get("role") or "").strip().lower()
        if role in ("system", "user"):
            prompt_msgs.append({"role": role, "content": str(turn.get("content") or "")})
        elif role == "assistant":
            break

    segs = split_completion_segments(
        comp_ids,
        student_tok,
        thinking_prompt_opened=False,
        allow_inline_think=True,
    )
    thinking = bool(segs.has_closed_think or segs.thought_slice is not None)
    effort = str(row.get("reasoning_effort") or default_effort or "medium").strip().lower()
    if effort not in ("low", "medium", "high", "xhigh"):
        effort = default_effort

    t_plan = build_teacher_sequence_plan(
        teacher.tokenizer,
        prompt_msgs,
        segs,
        thinking=thinking,
        align_eos=True,
        max_teacher_len=max_teacher_len,
        reasoning_effort=effort,
    )
    t_start = len(t_plan.input_ids)
    if t_plan.thought_t_slice is not None:
        t_start = min(t_start, t_plan.thought_t_slice[0])
    if t_plan.answer_t_slice is not None:
        t_start = min(t_start, t_plan.answer_t_slice[0])
    if t_plan.eos_t_index is not None:
        t_start = min(t_start, t_plan.eos_t_index)

    t_seq_lp = teacher.score_sequence_logps(
        t_plan.input_ids,
        start_pos=max(1, t_start),
        temperature=1.0,
    )
    aligned_lps, stats = align_teacher_logps_to_student_completion(
        len(comp_ids),
        t_seq_lp,
        segs,
        t_plan,
        max_span_tokens=max_span_tokens,
        align_eos=True,
        missing_sentinel=TEACHER_LP_MISSING_SENTINEL,
    )
    # When prompt-echo was stripped from the start of `thought`, Muse's prior on the first
    # token(s) after `to=self<|message|>` expects `### Question:` (t_lp ~ -12 nats). Resetting
    # those boundary tokens to sentinel `+1.0` ensures full CE weight=1.0 teaches the student
    # to jump directly into algorithmic reasoning without prompt copying.
    if int(row.get("echo_stripped_chars") or 0) > 0 and segs.thought_slice is not None:
        th_st, th_en = segs.thought_slice
        for k in range(th_st, min(th_st + 4, th_en, len(aligned_lps))):
            if aligned_lps[k] < -5.0:
                aligned_lps[k] = TEACHER_LP_MISSING_SENTINEL
            else:
                break
    return {
        "status": "ok",
        "id": str(row.get("id") or ""),
        "input_sha256": doc_sha,
        "doc_len": len(input_ids),
        "comp_start": comp_start,
        "comp_len": len(comp_ids),
        "teacher_tokens": len(t_plan.input_ids),
        "coverage": round(float(stats["coverage"]), 4),
        "aligned_tokens": int(stats["aligned_tokens"]),
        "utf8_mismatch": bool(stats["utf8_mismatch"]),
        "teacher_logps": [round(float(x), 3) for x in aligned_lps],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="One-shot offline Muse-Glimmer-1.5 logprob scorer for calibrated SFT")
    ap.add_argument("--input_jsonl", type=Path, required=True, help="Input verified SFT JSONL file or directory")
    ap.add_argument("--output_sidecar", type=Path, required=True, help="Output JSONL sidecar keyed by input_sha256")
    ap.add_argument("--student_tokenizer", type=Path, default=ROOT / "model_v3")
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--teacher_tokenizer", default="/dev/shm/muse_models/Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--api_key", default="")
    ap.add_argument("--max_length", type=int, default=32768)
    ap.add_argument("--max_teacher_len", type=int, default=20480)
    ap.add_argument("--max_span_tokens", type=int, default=16)
    ap.add_argument("--default_effort", default="medium")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--http_timeout_s", type=float, default=300.0)
    ap.add_argument("--max_rows", type=int, default=0)
    args = ap.parse_args()

    student_tok = AutoTokenizer.from_pretrained(str(args.student_tokenizer), local_files_only=True)
    bos_id = list(student_tok("<|im_start|>assistant\n", add_special_tokens=False).input_ids)
    eos_id = list(student_tok("<|im_end|>\n", add_special_tokens=False).input_ids)
    teacher = HttpVllmTeacherScorer(
        args.base_url,
        args.model,
        args.teacher_tokenizer,
        api_key=args.api_key or None,
        timeout=args.http_timeout_s,
        local_files_only=True,
        http_concurrency=args.concurrency,
        reasoning_effort=args.default_effort,
    )
    print(
        f"[Muse ScoreLP] student_vocab={len(student_tok)} teacher_vocab={len(teacher.tokenizer)} "
        f"bos_id={bos_id} eos_id={eos_id} conc={args.concurrency}",
        flush=True,
    )

    # Load already-scored SHA-256 hashes for seamless resume
    done_shas: set[str] = set()
    args.output_sidecar.parent.mkdir(parents=True, exist_ok=True)
    if args.output_sidecar.exists():
        with args.output_sidecar.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("status") == "ok" and rec.get("input_sha256"):
                        done_shas.add(str(rec["input_sha256"]))
                except json.JSONDecodeError:
                    continue

    # Gather input rows and skip already-scored duplicates
    if args.input_jsonl.is_dir():
        files = sorted(p for p in args.input_jsonl.glob("*.jsonl") if not p.name.endswith(".report.json"))
    else:
        files = [args.input_jsonl]

    todo_rows: list[dict[str, Any]] = []
    seen_shas = set(done_shas)
    total_raw = 0
    for fpath in files:
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                total_raw += 1
                row = json.loads(line)
                convs = row.get("conversations")
                if not isinstance(convs, list):
                    continue
                ids = tokenize_student_sft_doc(student_tok, convs, max_length=args.max_length)
                if ids is None:
                    continue
                sha = hash_token_ids(ids)
                if sha in seen_shas:
                    continue
                seen_shas.add(sha)
                todo_rows.append(row)
                if args.max_rows > 0 and len(todo_rows) >= args.max_rows:
                    break
        if args.max_rows > 0 and len(todo_rows) >= args.max_rows:
            break

    print(
        f"[Muse ScoreLP] total_raw={total_raw} already_scored={len(done_shas)} todo={len(todo_rows)}",
        flush=True,
    )
    if not todo_rows:
        print("[Muse ScoreLP] Nothing left to score.", flush=True)
        return

    io_lock = threading.Lock()
    stats = {"done": 0, "ok": 0, "err": 0, "cov_sum": 0.0, "tok_sum": 0}
    t0 = time.perf_counter()

    def _run_one(row: dict[str, Any]) -> None:
        try:
            rec = score_single_sft_row(
                row,
                student_tok,
                teacher,
                max_length=args.max_length,
                max_teacher_len=args.max_teacher_len,
                max_span_tokens=args.max_span_tokens,
                bos_id=bos_id,
                eos_id=eos_id,
                default_effort=args.default_effort,
            )
            with io_lock:
                stats["done"] += 1
                if rec and rec.get("status") == "ok":
                    with args.output_sidecar.open("a", encoding="utf-8") as out_f:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["ok"] += 1
                    stats["cov_sum"] += float(rec["coverage"])
                    stats["tok_sum"] += int(rec["teacher_tokens"])
                else:
                    stats["err"] += 1
                d = stats["done"]
                if d % 50 == 0 or d == len(todo_rows):
                    dt = max(time.perf_counter() - t0, 1e-6)
                    avg_cov = stats["cov_sum"] / max(stats["ok"], 1)
                    print(
                        f"[ScoreLP {d:5d}/{len(todo_rows)}] ok={stats['ok']} err={stats['err']} "
                        f"avg_cov={100*avg_cov:.2f}% ({stats['tok_sum']/dt:.0f} prefill tok/s, {dt/60:.1f}m)",
                        flush=True,
                    )
        except Exception as exc:
            with io_lock:
                stats["done"] += 1
                stats["err"] += 1
                if stats["err"] <= 10 or stats["err"] % 25 == 0:
                    print(f"[ScoreLP ERR #{stats['err']}] {row.get('id')}: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as pool:
        futs = [pool.submit(_run_one, r) for r in todo_rows]
        for f in as_completed(futs):
            f.result()

    dt = max(time.perf_counter() - t0, 1e-6)
    avg_cov = stats["cov_sum"] / max(stats["ok"], 1)
    print(
        f"[ScoreLP DONE] ok={stats['ok']}/{len(todo_rows)} err={stats['err']} "
        f"avg_cov={100*avg_cov:.2f}% speed={stats['tok_sum']/dt:.0f} tok/s in {dt/60:.1f}m -> {args.output_sidecar}",
        flush=True,
    )


if __name__ == "__main__":
    main()

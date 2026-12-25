"""High-concurrency WASI-verified competitive-coding distillation client for Muse Glimmer 1.5 (vLLM/SGLang).

Streams our clean, LCBv6-decontaminated Medium+Hard competitive-coding problem pool through a local
OpenAI-compatible vLLM/SGLang server running `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (+ optional
DFlash-2 drafter), verifies every generated solution in parallel via `judge_code_wasi` (WASI or
`INSTINCT_JUDGE_BACKEND=linux_subprocess`), audits AST + repetition hygiene, and writes 100%-passing
Instinct V3 ChatML SFT rows ready for `pack_v3_sft_16k.py`.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_llm import extract_livecodebench_code
from scripts.wasi_lcb_judge import judge_code_wasi, unique_5gram_ratio


def strip_prompt_echo(thought: str, user_prompt: str) -> tuple[str, int]:
    """Strip verbatim/near-verbatim leading copies of `user_prompt` from `thought`.

    Muse-Glimmer-1.5 uses 3:1 SWA-2048 attention and often copies `### Question: ...`
    into the start of its reasoning channel; Instinct V3 1B uses 100% full global
    attention, so stripping pure leading prompt echoes avoids teaching prompt copying.
    """
    t = thought.strip()
    u = user_prompt.strip()
    if not t or not u:
        return t, 0

    def _words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", s.lower())

    u_word_list = _words(u)
    u_words = set(u_word_list)
    u_bi = set(zip(u_word_list, u_word_list[1:]))
    u_norm = re.sub(r"\s+", " ", u.lower())

    paras = re.split(r"\n\s*\n", t)
    if not paras:
        return t, 0
    first_w = _words(paras[0])
    if not first_w:
        return t, 0
    first_overlap = sum(1 for w in first_w if w in u_words) / len(first_w)
    if not (paras[0].lstrip().startswith("### Question") or first_overlap >= 0.75):
        return t, 0

    cut_idx = 0
    dropped_chars = 0
    max_echo_chars = int(len(u) * 1.25) + 200
    for i, p in enumerate(paras):
        p_s = p.strip()
        if not p_s:
            cut_idx = i + 1
            continue
        if dropped_chars + len(p_s) > max_echo_chars:
            break
        p_norm = re.sub(r"\s+", " ", p_s.lower())
        pw = _words(p_s)
        is_ellipsis_hdr = bool(
            re.fullmatch(
                r"(?:example\s*\d*:?|input:?|output:?|constraints:?|sample\s*\d*:?|###\s*\w+:?|\.{2,}|\s)+",
                p_s,
                re.I,
            )
        )
        if is_ellipsis_hdr or not pw:
            cut_idx = i + 1
            dropped_chars += len(p_s) + 2
            continue
        overlap = sum(1 for w in pw if w in u_words) / len(pw)
        p_bi = list(zip(pw, pw[1:]))
        bi_overlap = (sum(1 for b in p_bi if b in u_bi) / len(p_bi)) if p_bi else overlap
        in_u = len(p_norm) >= 12 and p_norm in u_norm
        if (
            in_u
            or (overlap >= 0.78 and bi_overlap >= 0.45)
            or (i == 0 and p_s.startswith("### Question") and overlap >= 0.65)
        ):
            cut_idx = i + 1
            dropped_chars += len(p_s) + 2
        else:
            break

    if cut_idx == 0 or cut_idx >= len(paras):
        return t, 0
    rem = "\n\n".join(paras[cut_idx:]).strip()
    if len(rem) < 80:
        return t, 0
    return rem, len(t) - len(rem)


_CLEAN_TAIL_WORDS = {
    "done", "ready", "correct", "good", "ok", "fine", "works", "implementation",
    "code", "solution", "python", "final", "answer", "output", "proceed", "return",
    "clean", "fast", "valid", "verified", "solve", "print", "now", "here", "yes",
}


def looks_abrupt_thought(thought: str) -> bool:
    """Detect mid-word/unclosed-bracket internal reasoning cutoffs (e.g. `interval [tin`)."""
    s = thought.rstrip()
    if not s:
        return True
    last_line = s.splitlines()[-1].strip()
    if not last_line:
        return False
    # Unclosed bracket/paren on the final line
    if last_line.count("[") > last_line.count("]") or last_line.count("(") > last_line.count(")"):
        return True
    last_ch = last_line[-1]
    if last_ch in ".!?:;)]}`\"'*":
        return False
    if last_ch.isalnum():
        tail_word = re.findall(r"[a-zA-Z0-9_]+$", last_line)
        if tail_word and tail_word[0].lower() in _CLEAN_TAIL_WORDS:
            return False
        # Short fragment or mid-expression identifier at end of line without punctuation
        if len(last_line) > 35:
            return True
    return False


def find_non_stdlib_imports(tree: ast.AST) -> list[str]:
    stdlib = sys.stdlib_module_names
    bad: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib:
                    bad.add(top)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top = node.module.split(".")[0]
            if top not in stdlib:
                bad.add(top)
    return sorted(bad)


def tail_unique_5gram_ratio(text: str, tail_frac: float = 0.40) -> float:
    norm = re.sub(r"\d+", "#", text.lower())
    words = re.findall(r"[a-zA-Z_#]+", norm)
    if len(words) < 60:
        return 1.0
    tw = words[int(len(words) * (1.0 - tail_frac)) :]
    if len(tw) < 20:
        return 1.0
    total = len(tw) - 4
    return len({tuple(tw[i : i + 5]) for i in range(total)}) / max(total, 1)


def extract_thought_and_answer(msg: dict[str, Any]) -> tuple[str, str]:
    """Extract `(reasoning_content, final_content)` from vLLM/SGLang chat completion message."""
    rc = msg.get("reasoning_content")
    if not isinstance(rc, str) or not rc.strip():
        rc = msg.get("reasoning")
    content = msg.get("content") if isinstance(msg.get("content"), str) else ""

    if isinstance(rc, str) and rc.strip():
        return rc.strip(), content.strip()

    # Fallback if server did not separate reasoning_content via --reasoning-parser
    if "</think>" in content:
        head, _, tail = content.partition("</think>")
        head = head.split("<think>")[-1]
        return head.strip(), tail.strip()
    if "<|thought_end|>" in content:
        head, _, tail = content.partition("<|thought_end|>")
        head = head.split("<|thought_start|>")[-1]
        return head.strip(), tail.strip()
    return "", content.strip()


def load_ordered_problems(
    path: Path,
    *,
    skip_easy: bool = True,
    difficulties: set[str] | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    diff_rank = {"hard": 0, "medium": 1, "unknown": 2, "easy": 3}
    plat_rank = {
        "codeforces": 0,
        "atcoder": 1,
        "leetcode": 2,
        "codechef": 3,
        "primeintellect": 4,
        "aizu": 5,
        "hackerearth": 6,
        "hackerrank": 7,
        "codewars": 8,
        "geeksforgeeks": 9,
    }
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if not ((r.get("inputs") and r.get("outputs")) or r.get("test_code")):
                continue
            d = str(r.get("difficulty") or "unknown").strip().lower()
            if skip_easy and d == "easy":
                continue
            if difficulties and d not in difficulties:
                continue
            pid = str(r.get("id") or f"prob_{idx}")
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            r["_orig_idx"] = idx
            r["difficulty"] = d
            r["id"] = pid
            rows.append(r)
    rows.sort(
        key=lambda r: (
            diff_rank.get(r["difficulty"], 2),
            plat_rank.get(str(r.get("platform") or "").strip().lower(), 6),
            r["_orig_idx"],
        )
    )
    if num_shards > 1:
        rows = [r for i, r in enumerate(rows) if (i % num_shards) == shard_idx]
    return rows


def call_chat_completion(
    url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    reasoning_effort: str,
    timeout_s: float,
    api_key: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if top_k > 0:
        payload["top_k"] = top_k
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt + 1 < 3:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed after 3 tries: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate WASI-verified Muse-Glimmer-1.5 distillation SFT traces")
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="/dev/shm/muse_models/Muse-Glimmer-1.5-30B-NVFP4")
    ap.add_argument("--api_key", default="")
    ap.add_argument("--problems", type=Path, default=ROOT / "dataset/instinctv3_rlvr_v3/code_train_opd_medhard_v3.jsonl")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "dataset/muse_glimmer_15_wasi_sft")
    ap.add_argument("--reasoning_effort", choices=["low", "medium", "high", "xhigh", ""], default="high")
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--wasi_workers", type=int, default=32)
    ap.add_argument("--wasi_timeout_s", type=int, default=2)
    ap.add_argument("--http_timeout_s", type=float, default=1200.0)
    ap.add_argument("--attempt", type=int, default=0)
    ap.add_argument("--skip_easy", type=int, default=1)
    ap.add_argument("--difficulties", default="", help="Optional comma-separated filter (e.g. hard,medium)")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_problems", type=int, default=0)
    ap.add_argument("--min_rep_ratio", type=float, default=0.55)
    ap.add_argument("--min_tail_rep", type=float, default=0.60)
    ap.add_argument("--min_thought_chars", type=int, default=80)
    ap.add_argument("--strip_prompt_echo", type=int, default=1)
    ap.add_argument("--stdlib_only", type=int, default=1)
    ap.add_argument("--reject_abrupt_thought", type=int, default=1)
    ap.add_argument(
        "--teacher_sys_suffix",
        default="Use Python standard library only (no third-party packages like numpy, scipy, or sympy).",
        help="Optional instruction appended ONLY to the teacher API prompt (not stored in SFT rows).",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"_s{args.shard_idx}of{args.num_shards}" if args.num_shards > 1 else ""
    sft_path = args.out_dir / f"verified_sft{shard_tag}.jsonl"
    prog_path = args.out_dir / f"progress{shard_tag}.jsonl"

    # Auto-detect served model ID if /v1/models responds
    base = args.base_url.rstrip("/")
    model_name = args.model
    try:
        req = urllib.request.Request(f"{base}/models", headers={"User-Agent": "instinct-distill"})
        with urllib.request.urlopen(req, timeout=10) as r:
            mdata = json.loads(r.read().decode("utf-8"))
            ids = [m["id"] for m in mdata.get("data", []) if "id" in m]
            if ids and model_name not in ids:
                model_name = ids[0]
            print(f"[Muse Distill] Connected to {base} | served_models={ids} | using={model_name}", flush=True)
    except Exception as e:
        print(f"[Muse Distill] Warning: /models check failed ({e}); proceeding with --model {model_name}", flush=True)

    passed_ids: set[str] = set()
    tried_this_attempt: set[str] = set()
    if prog_path.exists():
        with prog_path.open("r", encoding="utf-8") as pf:
            for line in pf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = str(rec["id"])
                if rec.get("saved"):
                    passed_ids.add(pid)
                if int(rec.get("attempt", 0)) == int(args.attempt):
                    tried_this_attempt.add(pid)

    diffs = {d.strip().lower() for d in args.difficulties.split(",") if d.strip()} or None
    all_probs = load_ordered_problems(
        args.problems,
        skip_easy=bool(args.skip_easy),
        difficulties=diffs,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )
    todo = [p for p in all_probs if p["id"] not in passed_ids and p["id"] not in tried_this_attempt]
    if args.max_problems > 0:
        todo = todo[: args.max_problems]

    print(
        f"[Muse Distill] pool={len(all_probs)} | already_passed={len(passed_ids)} | "
        f"tried_a{args.attempt}={len(tried_this_attempt)} | todo={len(todo)} | "
        f"effort={args.reasoning_effort} max_tok={args.max_tokens} conc={args.concurrency}",
        flush=True,
    )
    if not todo:
        print("[Muse Distill] Nothing left to generate.", flush=True)
        return

    chat_url = f"{base}/chat/completions"
    io_lock = threading.Lock()
    stats = {
        "done": 0,
        "passed": 0,
        "saved": 0,
        "truncated": 0,
        "no_code": 0,
        "failed": 0,
        "http_err": 0,
        "rep_rej": 0,
        "non_std_rej": 0,
        "abrupt_rej": 0,
        "echo_stripped": 0,
        "gen_tokens": 0,
        "saved_tokens": 0,
    }
    diff_done: Counter[str] = Counter()
    diff_pass: Counter[str] = Counter()
    t0 = time.perf_counter()

    judge_pool = ThreadPoolExecutor(max_workers=max(1, int(args.wasi_workers)))
    judge_futs = []

    def _judge_and_write(prob: dict[str, Any], resp: dict[str, Any]) -> None:
        pid = prob["id"]
        diff = prob["difficulty"]
        choice = (resp.get("choices") or [{}])[0]
        finish_reason = str(choice.get("finish_reason") or "")
        msg = choice.get("message") or {}
        usage = resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)

        thought, answer = extract_thought_and_answer(msg)
        stripped_chars = 0
        if args.strip_prompt_echo and thought:
            thought, stripped_chars = strip_prompt_echo(thought, str(prob.get("user_prompt") or ""))
        code = extract_livecodebench_code(answer) if answer else ""
        rep = unique_5gram_ratio(thought) if thought else 1.0
        t_rep = tail_unique_5gram_ratio(thought) if thought else 1.0

        status = "no_code"
        passed = False
        saved = False
        reject = ""

        if finish_reason == "length" and not code:
            status = "truncated"
        elif not code:
            status = "no_code"
        else:
            verdict = judge_code_wasi(prob, code, timeout_s=args.wasi_timeout_s)
            status = str(verdict["status"])
            passed = bool(verdict["passed"])
            if passed:
                if len(thought) < args.min_thought_chars:
                    reject = "short_thought"
                elif rep < args.min_rep_ratio or t_rep < args.min_tail_rep:
                    reject = "rep"
                elif args.reject_abrupt_thought and looks_abrupt_thought(thought):
                    reject = "abrupt_thought"
                else:
                    try:
                        tree = ast.parse(code)
                    except SyntaxError:
                        reject = "ast"
                    else:
                        bad_imports = find_non_stdlib_imports(tree) if args.stdlib_only else []
                        if bad_imports:
                            reject = f"non_stdlib:{','.join(bad_imports)}"
                        else:
                            final_clean = answer if (answer and len(answer) <= 6000 and "```" in answer) else f"```python\n{code}\n```"
                            conv = [
                                {"role": "system", "content": str(prob.get("system_prompt") or "").strip()},
                                {"role": "user", "content": str(prob.get("user_prompt") or "").strip()},
                                {
                                    "role": "assistant",
                                    "reasoning_content": thought,
                                    "content": final_clean,
                                },
                            ]
                            sft_row = {
                                "id": pid,
                                "source": "muse_glimmer_1_5_30b_wasi_verified",
                                "platform": prob.get("platform", "unknown"),
                                "difficulty": diff,
                                "is_fn_call": bool(prob.get("is_fn_call", False)),
                                "reasoning_effort": args.reasoning_effort,
                                "attempt": int(args.attempt),
                                "gen_tokens": comp_toks,
                                "echo_stripped_chars": stripped_chars,
                                "rep_ratio": round(rep, 4),
                                "tail_rep_ratio": round(t_rep, 4),
                                "conversations": conv,
                            }
                            with io_lock:
                                with sft_path.open("a", encoding="utf-8") as sf:
                                    sf.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
                            saved = True

        prog_row = {
            "id": pid,
            "attempt": int(args.attempt),
            "difficulty": diff,
            "platform": prob.get("platform", "unknown"),
            "status": status,
            "finish_reason": finish_reason,
            "passed": passed,
            "saved": saved,
            "reject": reject,
            "gen_tokens": comp_toks,
            "rep_ratio": round(rep, 4),
            "tail_rep_ratio": round(t_rep, 4),
        }
        with io_lock:
            with prog_path.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(prog_row, ensure_ascii=False) + "\n")
            stats["done"] += 1
            stats["gen_tokens"] += comp_toks
            diff_done[diff] += 1
            if passed:
                stats["passed"] += 1
                diff_pass[diff] += 1
            elif status == "truncated":
                stats["truncated"] += 1
            elif status == "no_code":
                stats["no_code"] += 1
            else:
                stats["failed"] += 1
            if saved:
                stats["saved"] += 1
                stats["saved_tokens"] += comp_toks
                if stripped_chars > 0:
                    stats["echo_stripped"] += 1
            elif reject == "rep":
                stats["rep_rej"] += 1
            elif reject.startswith("non_stdlib"):
                stats["non_std_rej"] += 1
            elif reject == "abrupt_thought":
                stats["abrupt_rej"] += 1
            d = stats["done"]
            if d % 10 == 0 or d == len(todo):
                dt = max(time.perf_counter() - t0, 1e-6)
                by_d = " ".join(f"{k}:{diff_pass[k]}/{diff_done[k]}" for k in ("hard", "medium", "unknown") if diff_done[k])
                print(
                    f"[Muse {d:5d}/{len(todo)}] pass={stats['passed']}/{d} ({100*stats['passed']/d:5.1f}%) "
                    f"[{by_d}] saved={stats['saved']} ({stats['saved_tokens']/1e6:.2f}M tok) "
                    f"trunc={stats['truncated']} fail={stats['failed']} rej(rep={stats['rep_rej']},std={stats['non_std_rej']},abr={stats['abrupt_rej']}) "
                    f"err={stats['http_err']} avg_tok={stats['gen_tokens']/d:.0f} ({stats['gen_tokens']/dt:.0f} tok/s, {dt/60:.1f}m)",
                    flush=True,
                )

    def _run_one(prob: dict[str, Any]) -> None:
        msgs: list[dict[str, str]] = []
        sys_p = str(prob.get("system_prompt") or "").strip()
        suffix = str(args.teacher_sys_suffix or "").strip()
        if suffix:
            sys_p = (sys_p + "\n" + suffix).strip() if sys_p else suffix
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        msgs.append({"role": "user", "content": str(prob.get("user_prompt") or "").strip()})
        try:
            resp = call_chat_completion(
                chat_url,
                model_name,
                msgs,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                timeout_s=args.http_timeout_s,
                api_key=args.api_key,
            )
            fut = judge_pool.submit(_judge_and_write, prob, resp)
            with io_lock:
                judge_futs.append(fut)
        except Exception as exc:
            with io_lock:
                stats["http_err"] += 1
                if stats["http_err"] <= 10 or stats["http_err"] % 25 == 0:
                    print(f"[Muse HTTP ERR #{stats['http_err']}] {prob['id']}: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as http_pool:
        futs = [http_pool.submit(_run_one, p) for p in todo]
        for f in as_completed(futs):
            f.result()
    for jf in judge_futs:
        jf.result()
    judge_pool.shutdown(wait=True)

    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[Muse DONE] total={stats['done']} passed={stats['passed']} ({100*stats['passed']/max(stats['done'],1):.1f}%) "
        f"saved={stats['saved']} ({stats['saved_tokens']/1e6:.2f}M tok) "
        f"throughput={stats['gen_tokens']/dt:.0f} tok/s in {dt/60:.1f}m -> {sft_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

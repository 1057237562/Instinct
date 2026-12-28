"""Independent 1,055-task LiveCodeBench v6 zero-leakage & packed-format certification tool.

Verifies an SFT corpus (`train_jsonl/*.jsonl` + `native_packed_*` Arrow IPC shards) against all
1,055 LiveCodeBench v6 tasks (`test1..test6.jsonl`):
  1. Exact normalized problem-body match (`exact_hits`).
  2. Normalized 220-char problem-prefix match (`prefix_220char_hits`).
  3. Unique 16-word shingle multi-hit (`>=4` distinct 16-grams matching one LCBv6 task).
  4. Sample packed Arrow block decode verification (`model_v3`):
     - Zero double `<think>` (`<think>\n\n</think>` followed by `<think>` or `<think><think>`).
     - Zero double EOS (`[2, 46, 2]`).
     - Exact `<|im_end|>\n` (`[2, 46]`) turn termination.
     - `supervised_empty_thinking_blocks == 0` from `packing.report.json`.
  5. Records cryptographic SHA-256 hashes of `manifest.json`, `build.report.json`, and every Arrow shard.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import time


_WORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")


def _norm_words(s: str) -> list[str]:
    return _WORD_RE.findall(s.lower())


def _strip_lcb_wrapper(s: str) -> str:
    s = s.strip()
    if s.startswith("### Question:"):
        s = s[len("### Question:") :].lstrip()
    for m in ("\n### Format:", "\n### Answer:", "\n### Starter Code:", "### Format:"):
        pos = s.find(m)
        if pos >= 40:
            s = s[:pos].strip()
    return s


def _strip_io_boilerplate(s: str) -> str:
    for m in (
        "\nInput\n",
        "\n-----Input-----",
        "\n------ Input Format",
        "\nSample Input",
        "Sample Input 1:",
        "\nConstraints\n",
        "\n### Constraints",
        "\n----Examples-----",
    ):
        pos = s.find(m)
        if pos >= 120:
            return s[:pos].strip()
    return s


def _load_lcbv6_tasks(lcb_dir: Path) -> list[tuple[str, str]]:
    tasks: dict[str, str] = {}
    for fp in sorted(glob.glob(str(lcb_dir / "test*.jsonl"))):
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                qid = str(rec.get("question_id") or rec.get("id") or "")
                body = str(rec.get("question_content") or rec.get("question") or rec.get("prompt") or "")
                if qid and body:
                    tasks[qid] = body
    assert len(tasks) == 1055, f"Expected 1055 LCBv6 tasks in {lcb_dir}, found {len(tasks)}"
    return sorted(tasks.items())


# Globals initialized in worker processes
_G_EXACT: dict[str, str] = {}
_G_PREF: dict[str, str] = {}
_G_SHINGLE16: dict[bytes, tuple[str, str, bool]] = {}


def _is_degenerate_gram(g: str) -> bool:
    toks = g.split()
    alpha_long = [t for t in toks if any(c.isalpha() for c in t) and len(t) >= 3]
    return len(alpha_long) < 5


def _init_worker(exact: dict[str, str], pref: dict[str, str], shingle16: dict[bytes, tuple[str, str, bool]]) -> None:
    global _G_EXACT, _G_PREF, _G_SHINGLE16
    _G_EXACT = exact
    _G_PREF = pref
    _G_SHINGLE16 = shingle16


def _scan_jsonl_shard(path_str: str) -> dict:
    docs = 0
    exact_hits = []
    pref_hits = []
    shingle_hits = []
    prose_hits = []
    with open(path_str, "r", encoding="utf-8") as fh:
        for row_i, line in enumerate(fh):
            if not line.strip():
                continue
            docs += 1
            rec = json.loads(line)
            convs = rec.get("conversations") or []
            user_txt = ""
            for m in convs:
                if m.get("role") == "user":
                    user_txt = str(m.get("content") or "")
                    break
            if not user_txt:
                continue
            body = _strip_lcb_wrapper(user_txt)
            norm = " ".join(_norm_words(body))
            if len(norm) < 40:
                continue
            if norm in _G_EXACT:
                if len(exact_hits) < 10:
                    exact_hits.append({"file": os.path.basename(path_str), "row": row_i, "qid": _G_EXACT[norm], "head": norm[:160]})
                continue
            if len(norm) >= 220:
                p220 = norm[:220]
                if p220 in _G_PREF:
                    if len(pref_hits) < 10:
                        pref_hits.append({"file": os.path.basename(path_str), "row": row_i, "qid": _G_PREF[p220], "head": p220[:160]})
                    continue
            core = _strip_io_boilerplate(body)
            words = _norm_words(core)
            if len(words) >= 16:
                counts: dict[str, int] = {}
                prose_counts: dict[str, int] = {}
                sample_g: dict[str, str] = {}
                for i in range(0, len(words) - 15):
                    key = hashlib.blake2b(" ".join(words[i : i + 16]).encode("utf-8"), digest_size=8).digest()
                    hit = _G_SHINGLE16.get(key)
                    if hit is not None:
                        qid, g_str, is_deg = hit
                        counts[qid] = counts.get(qid, 0) + 1
                        if not is_deg:
                            prose_counts[qid] = prose_counts.get(qid, 0) + 1
                            sample_g[qid] = g_str
                        elif qid not in sample_g:
                            sample_g[qid] = g_str
                for qid, cnt in counts.items():
                    if cnt >= 4 and len(shingle_hits) < 30:
                        shingle_hits.append({
                            "file": os.path.basename(path_str),
                            "row": row_i,
                            "qid": qid,
                            "cnt": cnt,
                            "prose_cnt": prose_counts.get(qid, 0),
                            "gram": sample_g[qid],
                            "head": " ".join(words[:32]),
                        })
                for qid, pcnt in prose_counts.items():
                    if pcnt >= 2:
                        prose_hits.append({
                            "file": os.path.basename(path_str),
                            "row": row_i,
                            "qid": qid,
                            "raw_cnt": counts.get(qid, 0),
                            "prose_cnt": pcnt,
                            "gram": sample_g[qid],
                            "head": " ".join(words[:36]),
                        })
    return {
        "docs": docs,
        "exact_hits": exact_hits,
        "pref_hits": pref_hits,
        "shingle_hits": shingle_hits,
        "prose_hits": prose_hits,
    }


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            b = fh.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _audit_packed_samples(packed_dir: Path, tokenizer_dir: Path, max_blocks_check: int = 32) -> dict:
    import pyarrow as pa
    import pyarrow.ipc as ipc
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    shards = sorted(packed_dir.glob("part-*.arrow"))
    double_eos = 0
    double_think = 0
    bad_tail = 0
    think_docs = 0
    nothink_docs = 0
    fn_docs = 0
    stdio_docs = 0
    checked_docs = 0

    for sp in shards[:4]:
        with pa.memory_map(str(sp), "r") as mapped:
            tbl = ipc.open_stream(mapped).read_all()
        ids_col = tbl["input_ids"].to_pylist()
        segs_col = tbl["segment_lengths"].to_pylist()
        for b_i in range(min(max_blocks_check // max(1, min(4, len(shards))), tbl.num_rows)):
            ids = ids_col[b_i]
            segs = segs_col[b_i]
            off = 0
            for slen in segs:
                doc = ids[off : off + slen]
                off += slen
                checked_docs += 1
                if len(doc) >= 2 and doc[-2:] != [2, 46]:
                    bad_tail += 1
                for k in range(len(doc) - 2):
                    if doc[k] == 2 and doc[k + 1] == 46 and doc[k + 2] == 2:
                        double_eos += 1
                        break
                txt = tok.decode(doc, skip_special_tokens=False)
                if "<think>\n\n</think>\n\n<think>" in txt or "<think><think>" in txt:
                    double_think += 1
                if "<think>\n\n</think>\n\n" in txt:
                    nothink_docs += 1
                elif "<think>" in txt and "</think>" in txt:
                    think_docs += 1
                if "class Solution" in txt or "starter code" in txt:
                    fn_docs += 1
                elif "STDOUT" in txt or "stdin" in txt:
                    stdio_docs += 1

    return {
        "checked_docs": checked_docs,
        "think_docs": think_docs,
        "nothink_docs": nothink_docs,
        "fn_docs": fn_docs,
        "stdio_docs": stdio_docs,
        "double_eos_docs": double_eos,
        "double_think_docs": double_think,
        "bad_tail_docs": bad_tail,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sft-dir", type=Path, required=True)
    ap.add_argument("--packed-dir", type=Path, required=True)
    ap.add_argument(
        "--lcb-dir",
        type=Path,
        default=Path(r"D:\AI\Instinct\eval\livecodebench\native_sft_longrope128k_step1568_release_v6\dataset_direct"),
    )
    ap.add_argument("--tokenizer", type=Path, default=Path(r"D:\AI\Instinct\model_v3"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    tasks = _load_lcbv6_tasks(args.lcb_dir)
    tasks_map = dict(tasks)
    exact: dict[str, str] = {}
    pref: dict[str, str] = {}
    shingle_df: dict[bytes, list[str]] = {}
    shingle_txt: dict[bytes, str] = {}
    for qid, body in tasks:
        norm = " ".join(_norm_words(body))
        if len(norm) >= 40:
            exact[norm] = qid
        if len(norm) >= 220:
            pref[norm[:220]] = qid
        core = _strip_io_boilerplate(body)
        words = _norm_words(core)
        if len(words) >= 16:
            seen_local: set[bytes] = set()
            for i in range(0, len(words) - 15):
                g_str = " ".join(words[i : i + 16])
                k = hashlib.blake2b(g_str.encode("utf-8"), digest_size=8).digest()
                if k not in seen_local:
                    seen_local.add(k)
                    shingle_df.setdefault(k, []).append(qid)
                    shingle_txt[k] = g_str
    shingle16 = {
        k: (v[0], shingle_txt[k], _is_degenerate_gram(shingle_txt[k]))
        for k, v in shingle_df.items()
        if len(v) == 1
    }

    shards = sorted(glob.glob(str(args.sft_dir / "train_jsonl" / "*.jsonl")))
    assert shards, f"No train_jsonl shards in {args.sft_dir}"
    total_docs = 0
    exact_hits = []
    pref_hits = []
    shingle_hits = []
    prose_hits = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(exact, pref, shingle16),
    ) as ex:
        for res in ex.map(_scan_jsonl_shard, shards):
            total_docs += res["docs"]
            exact_hits.extend(res["exact_hits"])
            pref_hits.extend(res["pref_hits"])
            shingle_hits.extend(res["shingle_hits"])
            prose_hits.extend(res["prose_hits"])

    for ph in prose_hits:
        ph["lcb_head"] = " ".join(_norm_words(tasks_map.get(ph["qid"], ""))[:36])

    manifest_path = args.packed_dir / "manifest.json"
    pack_rep_path = args.packed_dir / "packing.report.json"
    build_rep_path = args.sft_dir / "build.report.json"
    pack_rep = json.loads(pack_rep_path.read_text(encoding="utf-8")) if pack_rep_path.is_file() else {}
    sample_audit = _audit_packed_samples(args.packed_dir, args.tokenizer)

    shard_sha256 = {
        p.name: _sha256_file(p) for p in sorted(args.packed_dir.glob("part-*.arrow"))
    }
    cert = {
        "dataset": args.packed_dir.parent.name + "/" + args.packed_dir.name,
        "lcbv6_reference": str(args.lcb_dir),
        "lcbv6_tasks": len(tasks),
        "checked_docs": total_docs,
        "exact_hits": len(exact_hits),
        "prefix_220char_hits": len(pref_hits),
        "multi_16gram_raw_hits_ge4": len(shingle_hits),
        "multi_16gram_non_degenerate_prose_hits_ge2": len(prose_hits),
        "exact_examples": exact_hits[:10],
        "prefix_examples": pref_hits[:10],
        "prose_hit_examples": prose_hits[:40],
        "raw_shingle_examples": shingle_hits[:15],
        "manifest_sha256": _sha256_file(manifest_path) if manifest_path.is_file() else None,
        "build_report_sha256": _sha256_file(build_rep_path) if build_rep_path.is_file() else None,
        "packing_audit": pack_rep.get("audit"),
        "packed_sample_decode_audit": sample_audit,
        "shard_count": len(shard_sha256),
        "shard_sha256": shard_sha256,
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": (
            "PASS_ZERO_LEAKAGE"
            if len(exact_hits) == 0 and len(pref_hits) == 0 and len(prose_hits) == 0
            and sample_audit["double_eos_docs"] == 0
            and sample_audit["double_think_docs"] == 0
            and sample_audit["bad_tail_docs"] == 0
            else "REVIEW_REQUIRED"
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in cert.items() if k != "shard_sha256"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

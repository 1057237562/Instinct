"""Pure-PyTorch On-Policy Distillation (OPD) utilities: cross-tokenizer byte-span
alignment, `<think>` boundary segmentation, chunked teacher log-prob scoring,
advantage stabilization, surrogate policy losses, and flexible prompt loading.

Supports:
- Same-tokenizer exact 1:1 reverse KL (sampled REINFORCE/CISPO/DAPO or exact
  chunked full-vocab reverse KL without materializing `[B, T, V]` logits).
- Cross-tokenizer UTF-8 byte-span aligned sampled reverse KL (e.g., Instinct V3
  24,576 BPE <-> `openbmb/MiniCPM5-2B` 130,560 BPE), aligning reasoning and
  final-answer spans separately under each model's native chat template.
- Pluggable `TeacherScorer` backends: local HuggingFace `AutoModelForCausalLM`,
  frozen local `InstinctForCausalLM`, and OpenAI-compatible vLLM/SGLang HTTP.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_TEACHERS_DIR = DEFAULT_MODELS_DIR / "teachers"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
FALLBACK_HF_ENDPOINT = "https://huggingface.co"
DEFAULT_SYSTEM_PROMPT = "You are a helpful competitive programming and reasoning assistant."
_TOKENIZER_ALLOW_PATTERNS = [
    "*tokenizer*",
    "vocab.*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
    "config.json",
    "generation_config.json",
    "*.model",
    "*.tiktoken",
    "*.py",
]


# ---------------------------------------------------------------------------
# Managed `models/teachers/<org>/<name>` resolution & HuggingFace download
# ---------------------------------------------------------------------------

def _missing_weight_shards(model_dir: Path) -> list[str]:
    """Return missing shard names if `model_dir` lacks complete model weights."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        try:
            wm = (json.loads(idx_file.read_text(encoding="utf-8")) or {}).get("weight_map") or {}
            needed = sorted(set(str(v) for v in wm.values()))
            return [f for f in needed if not (model_dir / f).is_file()]
        except Exception:
            pass
    has_weights = (
        any(model_dir.glob("*.safetensors"))
        or any(model_dir.glob("pytorch_model*.bin"))
        or (model_dir / "model.safetensors").is_file()
    )
    return [] if has_weights else ["model.safetensors"]


def resolve_teacher_model_path(
    model_id_or_path: str | Path,
    *,
    teachers_dir: Path = DEFAULT_TEACHERS_DIR,
) -> tuple[str, Path | None]:
    """Resolve a teacher repo ID or path against `models/teachers/<org>/<name>/`.

    Returns ``(resolved_path_or_id, local_dir_or_none)``.
    Check order:
      1. Explicit existing path (absolute or relative to repo root).
      2. ``<teachers_dir>/<org>/<name>`` (canonical flat layout).
      3. ``<teachers_dir>/<name>`` (single-segment convenience folder).
      4. Otherwise returns original repo ID with ``None``.
    """
    raw = str(model_id_or_path).strip()
    p = Path(raw)
    if p.exists():
        rp = p.resolve()
        return str(rp), rp
    rel_p = ROOT / raw
    if rel_p.exists():
        rp = rel_p.resolve()
        return str(rp), rp
    parts = [seg for seg in raw.strip("/").split("/") if seg]
    if parts and not any(seg in (".", "..") for seg in parts):
        cand_nested = teachers_dir / Path(*parts)
        if cand_nested.is_dir():
            return str(cand_nested.resolve()), cand_nested.resolve()
        if len(parts) > 1:
            cand_flat = teachers_dir / parts[-1]
            if cand_flat.is_dir():
                return str(cand_flat.resolve()), cand_flat.resolve()
    return raw, None


def _canonical_teacher_dir(model_id: str, teachers_dir: Path = DEFAULT_TEACHERS_DIR) -> Path:
    parts = [seg for seg in model_id.strip().strip("/").split("/") if seg]
    if not parts or any(seg in (".", "..") for seg in parts):
        raise ValueError(f"Invalid teacher repo ID: {model_id!r}")
    return teachers_dir / Path(*parts)


def _load_hf_with_endpoint_fallback(
    loader_fn,
    model_id_or_path: str,
    *,
    teachers_dir: Path = DEFAULT_TEACHERS_DIR,
    require_weights: bool = False,
    hf_endpoint: str | None = None,
    allow_hf_fallback: bool = True,
    local_files_only: bool = False,
    **kwargs,
):
    """Load from `models/teachers/<org>/<name>/` first; if downloading, materialize
    flat files directly into `models/teachers/<org>/<name>/` (never `.cache/`).
    """
    resolved, local_dir = resolve_teacher_model_path(model_id_or_path, teachers_dir=teachers_dir)
    if local_dir is not None:
        missing = _missing_weight_shards(local_dir) if require_weights else []
        if not missing:
            return loader_fn(str(local_dir), local_files_only=True, **kwargs)
        if local_files_only or Path(model_id_or_path).exists() or (ROOT / model_id_or_path).exists():
            raise FileNotFoundError(
                f"Teacher directory {local_dir} is missing weight file(s): {missing}. "
                f"Run start_download_minicpm5_2b.bat or `python scripts/download_opd_teacher.py "
                f"--repo {model_id_or_path}` (or drop the shard directly into {local_dir})."
            )

    if local_files_only:
        expected = _canonical_teacher_dir(model_id_or_path, teachers_dir)
        raise FileNotFoundError(
            f"Teacher model {model_id_or_path!r} not found at {expected}. "
            f"Run `python scripts/download_opd_teacher.py --repo {model_id_or_path}` first."
        )

    target_dir = local_dir or _canonical_teacher_dir(model_id_or_path, teachers_dir)
    primary = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    endpoints = [primary]
    if allow_hf_fallback and FALLBACK_HF_ENDPOINT not in endpoints:
        endpoints.append(FALLBACK_HF_ENDPOINT)

    from huggingface_hub import snapshot_download
    prev_ep = os.environ.get("HF_ENDPOINT")
    last_exc: Exception | None = None
    try:
        for ep in endpoints:
            os.environ["HF_ENDPOINT"] = ep
            if "hf-mirror" in ep:
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                dl_kwargs: dict[str, Any] = {
                    "repo_id": model_id_or_path,
                    "endpoint": ep,
                    "local_dir": str(target_dir),
                    "ignore_patterns": ["*.gguf", "*.mlx*", "*original/*"],
                }
                if not require_weights:
                    dl_kwargs["allow_patterns"] = _TOKENIZER_ALLOW_PATTERNS
                snapshot_download(**dl_kwargs)
                return loader_fn(str(target_dir), local_files_only=True, **kwargs)
            except Exception as exc:
                last_exc = exc
                print(
                    f"[OPD HF] Failed loading {model_id_or_path} via {ep} into {target_dir} "
                    f"({type(exc).__name__}: {exc})",
                    flush=True,
                )
    finally:
        if prev_ep is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = prev_ep
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Exact O(N) per-token UTF-8 byte chunk extraction
# ---------------------------------------------------------------------------

def _build_gpt2_unicode_to_byte() -> dict[str, int]:
    """Inverse of standard GPT-2 / HuggingFace ByteLevel `bytes_to_unicode()`."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B: dict[str, int] = _build_gpt2_unicode_to_byte()


def _inspect_decoder_type(tokenizer) -> str:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return "unknown"
    try:
        dec = backend.decoder
        if dec is None:
            return "none"
        raw = json.loads(backend.to_str())
        d_cfg = raw.get("decoder") or {}
        d_type = str(d_cfg.get("type") or "")
        if d_type == "ByteLevel":
            if d_cfg.get("add_prefix_space") or d_cfg.get("trim_offsets"):
                return "byte_level_modified"
            return "byte_level"
        if d_type == "Sequence":
            sub = [str(x.get("type") or "") for x in (d_cfg.get("decoders") or [])]
            if sub == ["ByteLevel"]:
                return "byte_level"
            return "sequence:" + ",".join(sub)
        return d_type.lower() or "unknown"
    except Exception:
        return "unknown"


def _get_added_token_map(tokenizer) -> dict[int, tuple[bytes, bool]]:
    cache_attr = "_opd_added_token_map"
    cached = getattr(tokenizer, cache_attr, None)
    if cached is not None:
        return cached
    out: dict[int, tuple[bytes, bool]] = {}
    dec = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(dec, dict):
        for tid, obj in dec.items():
            content = getattr(obj, "content", str(obj))
            special = bool(getattr(obj, "special", False))
            out[int(tid)] = (content.encode("utf-8"), special)
    special_ids = set(getattr(tokenizer, "all_special_ids", None) or [])
    for sid in special_ids:
        if int(sid) not in out:
            out[int(sid)] = (b"", True)
    try:
        setattr(tokenizer, cache_attr, out)
    except Exception:
        pass
    return out


def _try_byte_level_chunks(tokenizer, token_ids: Sequence[int]) -> list[bytes] | None:
    """Fast O(N) exact byte decoding for HuggingFace ByteLevel BPE tokenizers."""
    added = _get_added_token_map(tokenizer)
    tok_strs = tokenizer.convert_ids_to_tokens(list(token_ids))
    if tok_strs is None or len(tok_strs) != len(token_ids):
        return None
    chunks: list[bytes] = []
    u2b = _GPT2_U2B
    for tid, ts in zip(token_ids, tok_strs):
        info = added.get(int(tid))
        if info is not None:
            content_b, is_special = info
            chunks.append(b"" if is_special else content_b)
            continue
        if ts is None:
            return None
        buf = bytearray()
        for ch in ts:
            b = u2b.get(ch)
            if b is None:
                return None
            buf.append(b)
        chunks.append(bytes(buf))
    return chunks


def _decode_no_cleanup(tokenizer, token_ids: Sequence[int]) -> str:
    """Decode skipping special tokens without collapsing tokenization spaces."""
    ids_list = list(token_ids)
    try:
        return tokenizer.decode(
            ids_list,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        return tokenizer.decode(ids_list, skip_special_tokens=True)


def _decode_generic_chunks(tokenizer, token_ids: Sequence[int], *, expected_bytes: bytes) -> list[bytes] | None:
    """Fallback O(N) differential byte decoder handling SentencePiece / Tiktoken / custom tokenizers."""
    n = len(token_ids)
    if n == 0:
        return []
    added = _get_added_token_map(tokenizer)
    # Try anchor-differential decoding first to preserve leading spaces in SentencePiece tokenizers.
    anchor_ids: list[int] = []
    anchor_str = ""
    try:
        cand = tokenizer.encode("A", add_special_tokens=False)
        if cand:
            cand_s = _decode_no_cleanup(tokenizer, cand)
            if cand_s:
                anchor_ids = list(cand)
                anchor_str = cand_s
    except Exception:
        pass

    chunks: list[bytes] = [b""] * n
    pending: list[int] = []
    pos_in_expected = 0
    for idx, tid in enumerate(token_ids):
        info = added.get(int(tid))
        if info is not None and info[1]:
            if pending:
                return None
            chunks[idx] = b""
            continue
        pending.append(int(tid))
        if anchor_ids and pos_in_expected > 0:
            dec_full = _decode_no_cleanup(tokenizer, anchor_ids + pending)
            piece = dec_full[len(anchor_str):] if dec_full.startswith(anchor_str) else _decode_no_cleanup(tokenizer, pending)
        else:
            piece = _decode_no_cleanup(tokenizer, pending)
        if "\uFFFD" in piece and len(pending) < 6:
            # Multi-byte UTF-8 character spans adjacent tokens; flush on the completing token.
            continue
        piece_b = piece.encode("utf-8")
        if expected_bytes[pos_in_expected : pos_in_expected + len(piece_b)] == piece_b:
            chunks[idx] = piece_b
            pos_in_expected += len(piece_b)
            pending.clear()
        elif anchor_ids and pos_in_expected > 0:
            # Retry without anchor (e.g., byte-level tokenizers right after punctuation/newline).
            piece2 = _decode_no_cleanup(tokenizer, pending).encode("utf-8")
            if expected_bytes[pos_in_expected : pos_in_expected + len(piece2)] == piece2:
                chunks[idx] = piece2
                pos_in_expected += len(piece2)
                pending.clear()
            elif len(pending) >= 8:
                return None
        elif len(pending) >= 8:
            return None

    if pending:
        return None
    if pos_in_expected != len(expected_bytes):
        return None
    return chunks


def tokens_to_byte_chunks(
    tokenizer,
    token_ids: Sequence[int],
    *,
    reference_text: str | None = None,
) -> tuple[list[bytes], bytes, bool]:
    """Map each token ID to its exact non-special UTF-8 byte slice.

    Returns ``(chunks, full_bytes, is_exact)``. For ByteLevel BPE tokenizers
    (such as `model_v3` and standard Qwen/Llama3/MiniCPM fast tokenizers), runs
    in O(N) without splitting multi-byte UTF-8 characters into U+FFFD.
    """
    n = len(token_ids)
    if n == 0:
        return [], b"", True

    dec_type = getattr(tokenizer, "_opd_decoder_type", None)
    if dec_type is None:
        dec_type = _inspect_decoder_type(tokenizer)
        try:
            setattr(tokenizer, "_opd_decoder_type", dec_type)
        except Exception:
            pass

    if dec_type in ("byte_level", "byte_level_modified"):
        chunks = _try_byte_level_chunks(tokenizer, token_ids)
        if chunks is not None:
            joined = b"".join(chunks)
            if reference_text is not None:
                ref_b = reference_text.encode("utf-8")
                if joined == ref_b:
                    return chunks, joined, True
            else:
                decoded = _decode_no_cleanup(tokenizer, token_ids)
                if joined.decode("utf-8", errors="replace") == decoded:
                    return chunks, joined, True

    # Generic fallback verified strictly against reference_text or full decode.
    full_text = (
        reference_text
        if reference_text is not None
        else _decode_no_cleanup(tokenizer, token_ids)
    )
    expected_b = full_text.encode("utf-8")
    gen = _decode_generic_chunks(tokenizer, token_ids, expected_bytes=expected_b)
    if gen is not None:
        return gen, expected_b, True

    # Last-resort fast offset mapping when reference_text is available.
    if reference_text is not None:
        try:
            enc = tokenizer(
                reference_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            if list(enc["input_ids"]) == list(token_ids) and "offset_mapping" in enc:
                offsets = enc["offset_mapping"]
                char_to_byte = [0] * (len(reference_text) + 1)
                acc = 0
                for ci, ch in enumerate(reference_text):
                    acc += len(ch.encode("utf-8"))
                    char_to_byte[ci + 1] = acc
                out: list[bytes] = []
                prev_b = 0
                ok = True
                for cs, ce in offsets:
                    bs, be = char_to_byte[cs], char_to_byte[ce]
                    if bs != prev_b or be < bs:
                        ok = False
                        break
                    out.append(expected_b[bs:be])
                    prev_b = be
                if ok and prev_b == len(expected_b):
                    return out, expected_b, True
        except Exception:
            pass

    return [b""] * n, expected_b, False


def tokenizers_identical(student_tok, teacher_tok) -> bool:
    """Heuristically verify whether two tokenizers share identical IDs & vocabulary."""
    if student_tok is teacher_tok:
        return True
    if len(student_tok) != len(teacher_tok):
        return False
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        if getattr(student_tok, attr, None) != getattr(teacher_tok, attr, None):
            return False
    probes = (
        "def solve(n: int) -> int:\n    return sum(i * i for i in range(n))\n",
        "#include <bits/stdc++.h>\nusing namespace std;\nint main() { return 0; }\n",
        "Let's check n <= 10^5, edge case 0, and Chinese 中文测试 12345.",
        "<think>\nCheck DP transition.\n</think>\n\n```python\nprint(42)\n```",
    )
    for text in probes:
        try:
            s_ids = student_tok.encode(text, add_special_tokens=False)
            t_ids = teacher_tok.encode(text, add_special_tokens=False)
        except Exception:
            return False
        if s_ids != t_ids:
            return False
    return True


# ---------------------------------------------------------------------------
# Minimal UTF-8 byte-span alignment & <think> segmentation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AlignedSpan:
    s_start: int
    s_end: int
    t_start: int
    t_end: int
    byte_start: int
    byte_end: int

    @property
    def s_len(self) -> int:
        return self.s_end - self.s_start

    @property
    def t_len(self) -> int:
        return self.t_end - self.t_start


@dataclass
class SpanAlignmentStats:
    spans: list[AlignedSpan] = field(default_factory=list)
    aligned_s_tokens: int = 0
    aligned_t_tokens: int = 0
    skipped_too_long_spans: int = 0
    skipped_too_long_s_tokens: int = 0
    utf8_mismatch: bool = False


def align_byte_chunks(
    s_chunks: Sequence[bytes],
    t_chunks: Sequence[bytes],
    *,
    max_span_tokens: int = 16,
) -> SpanAlignmentStats:
    """Find minimal non-overlapping spans where student & teacher UTF-8 bytes meet.

    Both token sequences must concatenate to the exact same UTF-8 byte string;
    otherwise returns ``utf8_mismatch=True`` and zero spans. Cuts are restricted
    to complete UTF-8 codepoint boundaries so multi-byte characters are never split.
    """
    m = len(s_chunks)
    k = len(t_chunks)
    if m == 0 or k == 0:
        if b"".join(s_chunks) != b"".join(t_chunks):
            return SpanAlignmentStats(utf8_mismatch=True)
        return SpanAlignmentStats()

    s_total = b"".join(s_chunks)
    t_total = b"".join(t_chunks)
    if s_total != t_total:
        return SpanAlignmentStats(utf8_mismatch=True)
    total_len = len(s_total)
    if total_len == 0:
        return SpanAlignmentStats()

    s_cum = [0] * (m + 1)
    for idx, ch in enumerate(s_chunks):
        s_cum[idx + 1] = s_cum[idx] + len(ch)
    t_cum = [0] * (k + 1)
    for idx, ch in enumerate(t_chunks):
        t_cum[idx + 1] = t_cum[idx] + len(ch)

    raw_spans: list[AlignedSpan] = []
    i = 1
    j = 1
    s_start = 0
    t_start = 0
    while i <= m and j <= k:
        sb = s_cum[i]
        tb = t_cum[j]
        if sb < tb:
            i += 1
        elif tb < sb:
            j += 1
        else:
            if sb == s_cum[s_start]:
                if i < m:
                    i += 1
                elif j < k:
                    j += 1
                else:
                    break
                continue
            while i < m and s_cum[i + 1] == sb:
                i += 1
            while j < k and t_cum[j + 1] == tb:
                j += 1
            if sb == total_len or (s_total[sb] & 0xC0) != 0x80:
                raw_spans.append(AlignedSpan(s_start, i, t_start, j, s_cum[s_start], sb))
                s_start = i
                t_start = j
                i += 1
                j += 1
            else:
                i += 1
                j += 1

    if s_start < m and t_start < k:
        raw_spans.append(AlignedSpan(s_start, m, t_start, k, s_cum[s_start], total_len))

    stats = SpanAlignmentStats()
    for sp in raw_spans:
        if max_span_tokens > 0 and (sp.s_len > max_span_tokens or sp.t_len > max_span_tokens):
            stats.skipped_too_long_spans += 1
            stats.skipped_too_long_s_tokens += sp.s_len
            continue
        stats.spans.append(sp)
        stats.aligned_s_tokens += sp.s_len
        stats.aligned_t_tokens += sp.t_len
    return stats


@dataclass
class CompletionSegments:
    """Clean separation of a student completion into reasoning, answer, and EOS index."""
    thought_slice: tuple[int, int] | None  # [start, end) indices inside comp_ids
    thought_text: str
    thought_chunks: list[bytes]
    thought_glue_text: str                 # tiny suffix inside merged `word</think>` token, if any
    answer_slice: tuple[int, int] | None   # [start, end) indices inside comp_ids
    answer_text: str
    answer_chunks: list[bytes]
    answer_lead_glue: str                  # tiny prefix inside merged `</think>word` token, if any
    has_closed_think: bool
    eos_index: int | None                  # index of trailing EOS token inside comp_ids
    is_exact: bool


def split_completion_segments(
    comp_ids: Sequence[int],
    student_tok,
    *,
    thinking_prompt_opened: bool,
    allow_inline_think: bool = True,
) -> CompletionSegments:
    """Split student completion tokens at `</think>` without modifying token indices.

    Works whether `</think>` is a single added token or multi-token BPE sequence,
    and whether `<think>\\n` was already emitted in the prompt (`model_v3` with
    `open_thinking=True`) or inside the completion itself. When ``allow_inline_think``
    is ``False`` (e.g., no-think rollouts where the prompt already emitted
    ``<think>\\n\\n</think>\\n\\n``), spontaneous ``<think>`` tags stay inside the
    answer segment so the teacher scores and penalizes them cleanly.
    """
    n = len(comp_ids)
    eos_candidates: set[int] = set()
    chat_eos = resolve_chat_eos_token_id(student_tok)
    if chat_eos is not None:
        eos_candidates.add(int(chat_eos))
    raw_eos = getattr(student_tok, "eos_token_id", None)
    if raw_eos is not None:
        if isinstance(raw_eos, (list, tuple, set)):
            eos_candidates.update(int(x) for x in raw_eos if x is not None)
        else:
            eos_candidates.add(int(raw_eos))
    eos_index: int | None = None
    body_end = n
    if body_end > 0 and eos_candidates and int(comp_ids[body_end - 1]) in eos_candidates:
        eos_index = body_end - 1
        body_end -= 1

    body_ids = list(comp_ids[:body_end])
    if not body_ids:
        return CompletionSegments(
            None, "", [], "", None, "", [], "", False, eos_index, True,
        )

    chunks, full_bytes, is_exact = tokens_to_byte_chunks(student_tok, body_ids)
    if not is_exact:
        return CompletionSegments(
            None, "", [], "", None, "", [], "", False, eos_index, False,
        )

    cum = [0] * (len(body_ids) + 1)
    for i, ch in enumerate(chunks):
        cum[i + 1] = cum[i] + len(ch)

    open_tag = b"<think>"
    close_tag = b"</think>"

    def _safe_utf8(b: bytes) -> str:
        return b.decode("utf-8", errors="strict")

    def _valid_cut_floor(byte_pos: int) -> int:
        idx = 0
        while idx < len(body_ids) and cum[idx + 1] <= byte_pos:
            idx += 1
        while idx > 0 and cum[idx] < len(full_bytes) and (full_bytes[cum[idx]] & 0xC0) == 0x80:
            idx -= 1
        return idx

    def _valid_cut_ceil(byte_pos: int) -> int:
        idx = 0
        while idx < len(body_ids) and cum[idx] < byte_pos:
            idx += 1
        while idx < len(body_ids) and cum[idx] < len(full_bytes) and (full_bytes[cum[idx]] & 0xC0) == 0x80:
            idx += 1
        return idx

    in_think = thinking_prompt_opened
    thought_start_tok = 0
    if not in_think and allow_inline_think:
        stripped_lead = len(full_bytes) - len(full_bytes.lstrip(b" \t\r\n"))
        if full_bytes[stripped_lead:].startswith(open_tag):
            in_think = True
            after_open = stripped_lead + len(open_tag)
            while after_open < len(full_bytes) and full_bytes[after_open : after_open + 1] in (b"\r", b"\n"):
                after_open += 1
            thought_start_tok = _valid_cut_ceil(after_open)

    close_pos = full_bytes.find(close_tag, cum[thought_start_tok]) if in_think else -1

    try:
        if in_think:
            if close_pos >= 0:
                # Keep trailing newlines before `</think>` outside the thought span when possible
                # so teachers whose closing delimiter omits a newline (e.g. Muse `<|eom|>`) do not
                # penalize the final token right before `</think>`.
                raw_thought_end = close_pos
                while (
                    raw_thought_end > cum[thought_start_tok]
                    and full_bytes[raw_thought_end - 1 : raw_thought_end] in (b"\r", b"\n")
                ):
                    raw_thought_end -= 1
                t_end_tok = _valid_cut_floor(raw_thought_end)
                t_start_tok = min(thought_start_tok, t_end_tok)
                t_bytes = full_bytes[cum[t_start_tok] : cum[t_end_tok]]
                t_glue_bytes = full_bytes[cum[t_end_tok] : close_pos]
                t_text = _safe_utf8(t_bytes)
                t_glue = _safe_utf8(t_glue_bytes)

                after_close = close_pos + len(close_tag)
                while after_close < len(full_bytes) and full_bytes[after_close : after_close + 1] in (b"\r", b"\n"):
                    after_close += 1
                a_start_tok = _valid_cut_ceil(after_close)
                a_lead_bytes = full_bytes[after_close : cum[a_start_tok]]
                a_lead = _safe_utf8(a_lead_bytes)
                # Trim incomplete trailing UTF-8 sequence if answer hit max_new_tokens mid-character.
                a_end_tok = body_end
                while a_end_tok > a_start_tok:
                    try:
                        a_text = _safe_utf8(full_bytes[cum[a_start_tok] : cum[a_end_tok]])
                        break
                    except UnicodeDecodeError:
                        a_end_tok -= 1
                else:
                    a_text = ""
                return CompletionSegments(
                    thought_slice=(t_start_tok, t_end_tok) if t_end_tok > t_start_tok else None,
                    thought_text=t_text,
                    thought_chunks=chunks[t_start_tok:t_end_tok],
                    thought_glue_text=t_glue,
                    answer_slice=(a_start_tok, a_end_tok) if a_end_tok > a_start_tok else None,
                    answer_text=a_text,
                    answer_chunks=chunks[a_start_tok:a_end_tok],
                    answer_lead_glue=a_lead,
                    has_closed_think=True,
                    eos_index=eos_index,
                    is_exact=True,
                )
            # Unclosed `<think>`: entire body is partial reasoning up to truncation.
            t_bytes = full_bytes[cum[thought_start_tok] :]
            # Trim incomplete trailing UTF-8 sequence if generation hit token cap mid-character.
            t_end_tok = body_end
            while t_end_tok > thought_start_tok:
                try:
                    t_text = _safe_utf8(full_bytes[cum[thought_start_tok] : cum[t_end_tok]])
                    break
                except UnicodeDecodeError:
                    t_end_tok -= 1
            else:
                t_text = ""
            return CompletionSegments(
                thought_slice=(thought_start_tok, t_end_tok) if t_end_tok > thought_start_tok else None,
                thought_text=t_text,
                thought_chunks=chunks[thought_start_tok:t_end_tok],
                thought_glue_text="",
                answer_slice=None,
                answer_text="",
                answer_chunks=[],
                answer_lead_glue="",
                has_closed_think=False,
                eos_index=eos_index,
                is_exact=True,
            )

        # No-think mode: entire body is final answer.
        a_end_tok = body_end
        while a_end_tok > 0:
            try:
                a_text = _safe_utf8(full_bytes[: cum[a_end_tok]])
                break
            except UnicodeDecodeError:
                a_end_tok -= 1
        else:
            a_text = ""
        return CompletionSegments(
            thought_slice=None,
            thought_text="",
            thought_chunks=[],
            thought_glue_text="",
            answer_slice=(0, a_end_tok) if a_end_tok > 0 else None,
            answer_text=a_text,
            answer_chunks=chunks[:a_end_tok],
            answer_lead_glue="",
            has_closed_think=False,
            eos_index=eos_index,
            is_exact=True,
        )
    except UnicodeDecodeError:
        return CompletionSegments(
            None, "", [], "", None, "", [], "", False, eos_index, False,
        )


def is_muse_glimmer_template(tokenizer) -> bool:
    """Return True if tokenizer uses Meta Muse-Glimmer-1.5 `to=self` / `to=user` channels."""
    tmpl = str(getattr(tokenizer, "chat_template", "") or "")
    return "assistant to=self<|message|>" in tmpl or "<|start|>assistant to=" in tmpl


def render_chat_prompt(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    thinking: bool,
    reasoning_effort: str = "medium",
) -> str:
    """Render generation prompt using a tokenizer's native chat template safely."""
    has_tmpl = bool(getattr(tokenizer, "chat_template", None))
    if has_tmpl and hasattr(tokenizer, "apply_chat_template"):
        # Try HuggingFace standard `enable_thinking` (MiniCPM5 / Qwen3), Instinct `open_thinking`,
        # or Meta Muse-Glimmer `reasoning_effort`.
        tmpl_str = str(getattr(tokenizer, "chat_template", ""))
        kw_candidates: list[dict[str, Any]] = []
        if "reasoning_effort" in tmpl_str:
            kw_candidates.append({"reasoning_effort": reasoning_effort or "medium"})
        if "open_thinking" in tmpl_str:
            kw_candidates.append({"open_thinking": thinking})
        if "enable_thinking" in tmpl_str:
            kw_candidates.append({"enable_thinking": thinking})
        kw_candidates.append({})
        for extra in kw_candidates:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **extra,
                )
            except TypeError:
                continue
    # ChatML fallback for tokenizers without a chat_template.
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n")
    if thinking:
        parts.append("<think>\n")
    return "".join(parts)


@dataclass
class TeacherSequencePlan:
    input_ids: list[int]
    thought_t_slice: tuple[int, int] | None  # indices inside `input_ids`
    thought_t_chunks: list[bytes]
    answer_t_slice: tuple[int, int] | None   # indices inside `input_ids`
    answer_t_chunks: list[bytes]
    eos_t_index: int | None                  # index inside `input_ids`
    thought_exact: bool
    answer_exact: bool


def resolve_chat_eos_token_id(tokenizer, prompt_str: str = "") -> int | None:
    """Return the assistant turn-stop token ID (prefers `<|eot|>` for Muse-Glimmer,
    `<|im_end|>` for ChatML models such as `openbmb/MiniCPM5-2B`, else `eos_token_id`).
    """
    tmpl_str = str(getattr(tokenizer, "chat_template", "") or "")
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if callable(conv):
        if is_muse_glimmer_template(tokenizer) or "<|eot|>" in prompt_str or "<|eot|>" in tmpl_str:
            try:
                eot_id = conv("<|eot|>")
                if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id:
                    return eot_id
            except Exception:
                pass
        if "<|im_start|>" in prompt_str or "<|im_end|>" in tmpl_str:
            try:
                im_end_id = conv("<|im_end|>")
                if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
                    return im_end_id
            except Exception:
                pass
    eos = getattr(tokenizer, "eos_token_id", None)
    return int(eos) if eos is not None else None


def build_teacher_sequence_plan(
    teacher_tok,
    messages: list[dict[str, str]],
    segments: CompletionSegments,
    *,
    thinking: bool,
    align_eos: bool = True,
    max_teacher_len: int = 0,
    reasoning_effort: str = "medium",
) -> TeacherSequencePlan:
    """Assemble teacher input_ids matching student's thought/answer segments in native template."""
    # If segments already split out a thought block (e.g. caller kept inline `<think>`), ensure the
    # teacher prompt opens its native thinking channel rather than emitting an unbalanced close.
    eff_thinking = bool(thinking or segments.has_closed_think or segments.thought_slice is not None)
    is_muse = is_muse_glimmer_template(teacher_tok)
    prompt_str = render_chat_prompt(
        teacher_tok,
        messages,
        thinking=eff_thinking,
        reasoning_effort=reasoning_effort,
    )
    if is_muse:
        # Muse-Glimmer `add_generation_prompt=True` ends with `<|start|>assistant`.
        # Open ` to=self<|message|>` for thought, or ` to=user<|message|>` for direct answer.
        if eff_thinking:
            if not prompt_str.endswith("to=self<|message|>"):
                prompt_str = prompt_str + " to=self<|message|>"
        else:
            if not prompt_str.endswith("to=user<|message|>"):
                prompt_str = prompt_str + " to=user<|message|>"
    elif eff_thinking:
        stripped = prompt_str.rstrip(" \t\r\n")
        if not stripped.endswith("<think>"):
            if stripped.endswith("</think>"):
                # Template forced an empty `<think>\s*</think>` close despite eff_thinking=True.
                before_close = stripped[: -len("</think>")].rstrip(" \t\r\n")
                if before_close.endswith("<think>") and (
                    segments.has_closed_think or segments.thought_slice is not None
                ):
                    prompt_str = before_close + "\n"
            else:
                prompt_str = prompt_str + "<think>\n"
    prompt_ids = list(teacher_tok.encode(prompt_str, add_special_tokens=False))
    if not prompt_ids:
        bos = getattr(teacher_tok, "bos_token_id", None)
        prompt_ids = [int(bos) if bos is not None else 0]

    seq: list[int] = list(prompt_ids)
    thought_t_slice: tuple[int, int] | None = None
    thought_t_chunks: list[bytes] = []
    thought_exact = True
    answer_t_slice: tuple[int, int] | None = None
    answer_t_chunks: list[bytes] = []
    answer_exact = True
    eos_t_index: int | None = None

    if segments.thought_slice is not None and segments.thought_text:
        t_ids = list(teacher_tok.encode(segments.thought_text, add_special_tokens=False))
        t_chunks, _, t_ok = tokens_to_byte_chunks(teacher_tok, t_ids, reference_text=segments.thought_text)
        st = len(seq)
        seq.extend(t_ids)
        thought_t_slice = (st, len(seq))
        thought_t_chunks = t_chunks
        thought_exact = t_ok

    if segments.thought_glue_text:
        glue_for_teacher = (
            segments.thought_glue_text.rstrip("\r\n")
            if (is_muse and segments.has_closed_think)
            else segments.thought_glue_text
        )
        if glue_for_teacher:
            seq.extend(teacher_tok.encode(glue_for_teacher, add_special_tokens=False))

    if segments.has_closed_think:
        if is_muse:
            close_delim = "<|eom|><|start|>assistant to=user<|message|>"
        else:
            lead_nl = "" if (segments.thought_text + segments.thought_glue_text).endswith("\n") else "\n"
            close_delim = f"{lead_nl}</think>\n\n"
        seq.extend(teacher_tok.encode(close_delim, add_special_tokens=False))

    if segments.answer_lead_glue:
        seq.extend(teacher_tok.encode(segments.answer_lead_glue, add_special_tokens=False))

    if segments.answer_slice is not None and segments.answer_text:
        a_ids = list(teacher_tok.encode(segments.answer_text, add_special_tokens=False))
        a_chunks, _, a_ok = tokens_to_byte_chunks(teacher_tok, a_ids, reference_text=segments.answer_text)
        st = len(seq)
        seq.extend(a_ids)
        answer_t_slice = (st, len(seq))
        answer_t_chunks = a_chunks
        answer_exact = a_ok

    t_eos = resolve_chat_eos_token_id(teacher_tok, prompt_str)
    if align_eos and segments.eos_index is not None and t_eos is not None:
        eos_t_index = len(seq)
        seq.append(int(t_eos))

    # If the combined sequence exceeds the teacher's context limit, left-trim only the prompt.
    if max_teacher_len > 0 and len(seq) > max_teacher_len:
        overflow = len(seq) - max_teacher_len
        trim = min(overflow, max(0, len(prompt_ids) - 1))
        if trim > 0:
            seq = seq[trim:]
            if thought_t_slice is not None:
                thought_t_slice = (thought_t_slice[0] - trim, thought_t_slice[1] - trim)
            if answer_t_slice is not None:
                answer_t_slice = (answer_t_slice[0] - trim, answer_t_slice[1] - trim)
            if eos_t_index is not None:
                eos_t_index -= trim
        if len(seq) > max_teacher_len:
            # Truncate tail cleanly and disable affected slice rather than indexing OOB.
            seq = seq[:max_teacher_len]
            if thought_t_slice is not None and thought_t_slice[1] > max_teacher_len:
                thought_t_slice = None
                thought_exact = False
            if answer_t_slice is not None and answer_t_slice[1] > max_teacher_len:
                answer_t_slice = None
                answer_exact = False
            if eos_t_index is not None and eos_t_index >= max_teacher_len:
                eos_t_index = None

    return TeacherSequencePlan(
        input_ids=seq,
        thought_t_slice=thought_t_slice,
        thought_t_chunks=thought_t_chunks,
        answer_t_slice=answer_t_slice,
        answer_t_chunks=answer_t_chunks,
        eos_t_index=eos_t_index,
        thought_exact=thought_exact,
        answer_exact=answer_exact,
    )


@dataclass
class TrajectoryOPDResult:
    """Raw (un-normalized, clipped) per-student-token reverse-KL advantages and diagnostics."""
    advantages: torch.Tensor   # float32 [comp_len], 0.0 on unaligned positions
    mask: torch.Tensor         # float32 [comp_len], 1.0 on aligned positions
    aligned_tokens: int
    total_tokens: int
    aligned_spans: int
    skipped_too_long_spans: int
    utf8_mismatch: bool
    raw_kl_sum: float          # sum(log p_S - log p_T) over aligned spans (exact sampled rev-KL)
    aligned_span_len_t: int
    segment_slices: tuple[tuple[int, int], ...] = ()


def compute_cross_tokenizer_span_advantages(
    student_logps: torch.Tensor,
    teacher_seq_logps: torch.Tensor,
    segments: CompletionSegments,
    t_plan: TeacherSequencePlan,
    *,
    max_span_tokens: int = 16,
    adv_clip: float = 5.0,
    span_adv_mode: str = "exact",
    align_eos: bool = True,
) -> TrajectoryOPDResult:
    """Compute span-aligned reverse-KL advantages `A_u = log p_T(u) - log p_S(u)`.

    `student_logps` has shape `[comp_len]` (for tokens `comp_ids[0..comp_len)`).
    `teacher_seq_logps` has shape `[len(t_plan.input_ids)]`, where index `k >= 1`
    stores `log p_T(input_ids[k] | input_ids[:k])` (index 0 unused).

    With `span_adv_mode="exact"`, every student token `s` inside span `u` receives
    `clip(A_u)` so summing `a_s * log p_S(s)` over `s in S_u` yields exact span
    policy gradient `clip(A_u) * grad log P_S(span_u)`. With `"per_token"`, each
    token receives `clip(A_u / |S_u|)` (lower variance on multi-token spans).
    """
    comp_len = int(student_logps.shape[0])
    s_lp = student_logps.detach().float().cpu().tolist()
    t_lp = teacher_seq_logps.detach().float().cpu().tolist()
    adv = [0.0] * comp_len
    mask = [0.0] * comp_len
    aligned_tok = 0
    aligned_t_tok = 0
    aligned_spans = 0
    skipped_long = 0
    utf8_bad = not segments.is_exact
    raw_kl_sum = 0.0

    def _apply_segment(
        s_slice: tuple[int, int] | None,
        s_chunks: list[bytes],
        t_slice: tuple[int, int] | None,
        t_chunks: list[bytes],
        t_exact: bool,
    ) -> None:
        nonlocal aligned_tok, aligned_t_tok, aligned_spans, skipped_long, utf8_bad, raw_kl_sum
        if s_slice is None:
            return
        if not t_exact:
            utf8_bad = True
            return
        if t_slice is None:
            return
        st_s, _ = s_slice
        st_t, en_t = t_slice
        if st_t < 1 or en_t > len(t_lp):
            utf8_bad = True
            return
        res = align_byte_chunks(s_chunks, t_chunks, max_span_tokens=max_span_tokens)
        skipped_long += res.skipped_too_long_spans
        if res.utf8_mismatch:
            utf8_bad = True
            return
        for sp in res.spans:
            sum_s = sum(s_lp[st_s + sp.s_start : st_s + sp.s_end])
            sum_t = sum(t_lp[st_t + sp.t_start : st_t + sp.t_end])
            diff = sum_t - sum_s  # log p_T(span) - log p_S(span)
            raw_kl_sum += -diff   # log p_S(span) - log p_T(span)
            if span_adv_mode == "per_token":
                val = diff / max(sp.s_len, 1)
            else:
                val = diff
            if adv_clip > 0.0:
                val = max(-adv_clip, min(adv_clip, val))
            for k_idx in range(st_s + sp.s_start, st_s + sp.s_end):
                adv[k_idx] = val
                mask[k_idx] = 1.0
            aligned_tok += sp.s_len
            aligned_t_tok += sp.t_len
            aligned_spans += 1

    if segments.is_exact:
        _apply_segment(
            segments.thought_slice,
            segments.thought_chunks,
            t_plan.thought_t_slice,
            t_plan.thought_t_chunks,
            t_plan.thought_exact,
        )
        _apply_segment(
            segments.answer_slice,
            segments.answer_chunks,
            t_plan.answer_t_slice,
            t_plan.answer_t_chunks,
            t_plan.answer_exact,
        )
        if (
            align_eos
            and segments.eos_index is not None
            and t_plan.eos_t_index is not None
            and 1 <= t_plan.eos_t_index < len(t_lp)
            and segments.eos_index < comp_len
        ):
            diff = t_lp[t_plan.eos_t_index] - s_lp[segments.eos_index]
            raw_kl_sum += -diff
            val = max(-adv_clip, min(adv_clip, diff)) if adv_clip > 0.0 else diff
            adv[segments.eos_index] = val
            mask[segments.eos_index] = 1.0
            aligned_tok += 1
            aligned_t_tok += 1
            aligned_spans += 1

    seg_slices: list[tuple[int, int]] = []
    if segments.thought_slice is not None and segments.thought_slice[1] > segments.thought_slice[0]:
        seg_slices.append(segments.thought_slice)
    if segments.answer_slice is not None and segments.answer_slice[1] > segments.answer_slice[0]:
        seg_slices.append(segments.answer_slice)

    return TrajectoryOPDResult(
        advantages=torch.tensor(adv, dtype=torch.float32),
        mask=torch.tensor(mask, dtype=torch.float32),
        aligned_tokens=aligned_tok,
        total_tokens=comp_len,
        aligned_spans=aligned_spans,
        skipped_too_long_spans=skipped_long,
        utf8_mismatch=utf8_bad,
        raw_kl_sum=raw_kl_sum,
        aligned_span_len_t=aligned_t_tok,
        segment_slices=tuple(seg_slices),
    )


TEACHER_LP_MISSING_SENTINEL = 1.0


def align_teacher_logps_to_student_completion(
    comp_len: int,
    teacher_seq_logps: torch.Tensor | Sequence[float],
    segments: CompletionSegments,
    t_plan: TeacherSequencePlan,
    *,
    max_span_tokens: int = 16,
    align_eos: bool = True,
    missing_sentinel: float = TEACHER_LP_MISSING_SENTINEL,
) -> tuple[list[float], dict[str, Any]]:
    """Map cross-tokenizer teacher sequence log-probs onto student completion positions.

    For each aligned UTF-8 byte span `u` covering student tokens `S_u` and teacher tokens
    `T_u`, `sum_t = sum(log P_T(t) for t in T_u)` is conserved across `S_u` proportionally
    to each student token's byte length (falling back to equal split if 0 bytes). Unaligned
    tokens (delimiters, prompt glue, or skipped long spans) receive `missing_sentinel` (`> 0`),
    telling calibrated CE to apply exact standard CE weight `1.0`.
    """
    t_lp = (
        teacher_seq_logps.detach().float().cpu().tolist()
        if isinstance(teacher_seq_logps, torch.Tensor)
        else [float(v) for v in teacher_seq_logps]
    )
    out = [float(missing_sentinel)] * comp_len
    aligned_tok = 0
    aligned_spans = 0
    skipped_long = 0
    utf8_bad = not segments.is_exact

    def _apply_seg(
        s_slice: tuple[int, int] | None,
        s_chunks: list[bytes],
        t_slice: tuple[int, int] | None,
        t_chunks: list[bytes],
        t_exact: bool,
    ) -> None:
        nonlocal aligned_tok, aligned_spans, skipped_long, utf8_bad
        if s_slice is None or t_slice is None:
            return
        if not t_exact:
            utf8_bad = True
            return
        st_s, _ = s_slice
        st_t, en_t = t_slice
        if st_t < 1 or en_t > len(t_lp):
            utf8_bad = True
            return
        res = align_byte_chunks(s_chunks, t_chunks, max_span_tokens=max_span_tokens)
        skipped_long += res.skipped_too_long_spans
        if res.utf8_mismatch:
            utf8_bad = True
            return
        for sp in res.spans:
            sum_t = sum(min(0.0, float(t_lp[st_t + k])) for k in range(sp.t_start, sp.t_end))
            byte_lens = [len(s_chunks[k]) for k in range(sp.s_start, sp.s_end)]
            total_b = sum(byte_lens)
            for idx_in_span, k_rel in enumerate(range(sp.s_start, sp.s_end)):
                pos = st_s + k_rel
                if 0 <= pos < comp_len:
                    frac = (byte_lens[idx_in_span] / total_b) if total_b > 0 else (1.0 / max(sp.s_len, 1))
                    out[pos] = min(0.0, sum_t * frac)
            aligned_tok += sp.s_len
            aligned_spans += 1

    if segments.is_exact:
        _apply_seg(
            segments.thought_slice,
            segments.thought_chunks,
            t_plan.thought_t_slice,
            t_plan.thought_t_chunks,
            t_plan.thought_exact,
        )
        _apply_seg(
            segments.answer_slice,
            segments.answer_chunks,
            t_plan.answer_t_slice,
            t_plan.answer_t_chunks,
            t_plan.answer_exact,
        )
        if (
            align_eos
            and segments.eos_index is not None
            and t_plan.eos_t_index is not None
            and 1 <= t_plan.eos_t_index < len(t_lp)
            and 0 <= segments.eos_index < comp_len
        ):
            out[segments.eos_index] = min(0.0, float(t_lp[t_plan.eos_t_index]))
            aligned_tok += 1
            aligned_spans += 1

    return out, {
        "aligned_tokens": aligned_tok,
        "total_tokens": comp_len,
        "coverage": aligned_tok / max(comp_len, 1),
        "aligned_spans": aligned_spans,
        "skipped_too_long_spans": skipped_long,
        "utf8_mismatch": utf8_bad,
    }


def compute_same_tokenizer_advantages(
    student_logps: torch.Tensor,
    teacher_comp_logps: torch.Tensor,
    *,
    adv_clip: float = 5.0,
) -> TrajectoryOPDResult:
    """Exact 1:1 token reverse-KL advantages when student & teacher share tokenizers."""
    s = student_logps.detach().float().cpu()
    t = teacher_comp_logps.detach().float().cpu()
    assert s.shape == t.shape, f"Shape mismatch: student {s.shape} vs teacher {t.shape}"
    diff = t - s
    raw_kl_sum = float((-diff).sum().item())
    if adv_clip > 0.0:
        diff = diff.clamp(-adv_clip, adv_clip)
    n = int(s.numel())
    return TrajectoryOPDResult(
        advantages=diff,
        mask=torch.ones(n, dtype=torch.float32),
        aligned_tokens=n,
        total_tokens=n,
        aligned_spans=n,
        skipped_too_long_spans=0,
        utf8_mismatch=False,
        raw_kl_sum=raw_kl_sum,
        aligned_span_len_t=n,
    )


# ---------------------------------------------------------------------------
# Advantage normalization, RLVR mixing & surrogate losses
# ---------------------------------------------------------------------------

def combine_and_normalize_advantages(
    opd_advs: Sequence[torch.Tensor],
    opd_masks: Sequence[torch.Tensor],
    group_ids: Sequence[int],
    *,
    opd_weight: float = 1.0,
    opd_segment_slices: Sequence[Sequence[tuple[int, int]]] | None = None,
    rlvr_rewards: Sequence[float | None] | None = None,
    rlvr_group_rewards: dict[int, Sequence[float]] | None = None,
    rlvr_group_pass_counts: dict[int, tuple[int, int]] | None = None,
    rlvr_passed: Sequence[bool | None] | None = None,
    strict_pass_gate: bool = False,
    rlvr_skip_zero_pass: bool = False,
    rlvr_skip_all_pass: bool = False,
    opd_clamp_failed_pos: bool = False,
    rlvr_weight: float = 0.0,
    adv_norm: str = "auto",
    num_generations: int = 1,
    neg_ratio: float = 0.0,
    length_norm_neg: bool = False,
    length_norm_pos: bool = False,
    loop_tail_penalties: Sequence[float] | None = None,
    loop_tail_frac: float = 0.35,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, float]]:
    """Center/normalize masked OPD reverse-KL advantages and optionally add RLVR.

    - ``adv_norm='auto'`` selects ``group_center`` when ``num_generations > 1``,
      otherwise ``batch_center``.
    - ``adv_norm='seg_center'`` / ``'seg_whiten'`` center each trajectory's
      ``(thought, answer)`` segments independently so cross-family teacher style
      offsets (e.g. Muse-30B telegraphic thought vs verbose prose, or short vs
      long traces) cancel to exact zero mean while preserving within-segment
      token-level error correction.
    - Subtracting a group/batch/segment mean baseline keeps sampled reverse-KL
      policy gradients unbiased while removing the negative ``-KL(p_S || p_T)``
      drift.
    - Masked (unaligned / delimiter) tokens remain strictly ``0.0`` for OPD.
    - When ``rlvr_weight > 0``, group-normalized outcome advantages are added
      across all completion tokens on trajectories with non-None RLVR reward.
    - When ``neg_ratio > 0`` (useful for BatchedMuon stability), total negative
      token-weighted advantage mass is scaled down to ``<= neg_ratio * pos_mass``.
    """
    n = len(opd_advs)
    if n == 0:
        return [], [], {"raw_adv_mean": 0.0, "raw_adv_std": 0.0, "final_adv_mean": 0.0, "final_adv_std": 0.0}

    mode = adv_norm
    if mode == "auto":
        mode = "group_center" if num_generations > 1 else "batch_center"
    if mode not in ("group_center", "batch_center", "whiten", "seg_center", "seg_whiten", "none"):
        raise ValueError(f"Unknown adv_norm={adv_norm!r}")

    norm_opd = [a.detach().float().clone() * m.detach().float() for a, m in zip(opd_advs, opd_masks)]
    masks_f = [m.detach().float().clone() for m in opd_masks]

    all_valid = [a[m > 0.5] for a, m in zip(norm_opd, masks_f) if (m > 0.5).any()]
    if all_valid:
        cat_raw = torch.cat(all_valid)
        raw_mean = float(cat_raw.mean().item())
        raw_std = float(cat_raw.std(unbiased=False).item())
    else:
        raw_mean = 0.0
        raw_std = 0.0

    if opd_weight != 0.0 and all_valid:
        if mode == "batch_center":
            for i in range(n):
                norm_opd[i] = (norm_opd[i] - raw_mean) * masks_f[i]
        elif mode == "whiten":
            denom = raw_std + 1e-4
            for i in range(n):
                norm_opd[i] = ((norm_opd[i] - raw_mean) / denom) * masks_f[i]
        elif mode in ("seg_center", "seg_whiten"):
            denom = (raw_std + 1e-4) if mode == "seg_whiten" else 1.0
            for i in range(n):
                a_i = norm_opd[i]
                m_i = masks_f[i]
                L = int(a_i.numel())
                if L == 0 or not (m_i > 0.5).any():
                    continue
                slices = (
                    list(opd_segment_slices[i])
                    if (opd_segment_slices is not None and i < len(opd_segment_slices) and opd_segment_slices[i])
                    else [(0, L)]
                )
                out_i = torch.zeros_like(a_i)
                covered = torch.zeros(L, dtype=torch.bool)
                for st, en in slices:
                    st_c = max(0, min(L, int(st)))
                    en_c = max(st_c, min(L, int(en)))
                    if en_c <= st_c:
                        continue
                    seg_m = m_i[st_c:en_c] > 0.5
                    if seg_m.any():
                        seg_mean = float(a_i[st_c:en_c][seg_m].mean().item())
                        out_i[st_c:en_c] = ((a_i[st_c:en_c] - seg_mean) / denom) * m_i[st_c:en_c]
                    covered[st_c:en_c] = True
                # Preserve aligned boundary tokens outside thought/answer (e.g. EOS) scaled by denom.
                rem = (m_i > 0.5) & (~covered)
                if rem.any():
                    out_i[rem] = a_i[rem] / denom
                norm_opd[i] = out_i * m_i
        elif mode == "group_center":
            by_gid: dict[int, list[int]] = {}
            for i, gid in enumerate(group_ids):
                by_gid.setdefault(int(gid), []).append(i)
            for idxs in by_gid.values():
                g_vals = [norm_opd[i][masks_f[i] > 0.5] for i in idxs if (masks_f[i] > 0.5).any()]
                if not g_vals:
                    continue
                g_mean = float(torch.cat(g_vals).mean().item())
                for i in idxs:
                    norm_opd[i] = (norm_opd[i] - g_mean) * masks_f[i]

    # When opd_clamp_failed_pos is enabled, WASI-verified wrong rollouts may only receive
    # negative (corrective) teacher token advantages — never positive reinforcement from
    # batch-whitened low-KL shallow wrong answers.
    if opd_clamp_failed_pos and opd_weight != 0.0 and rlvr_passed is not None:
        for i in range(n):
            if rlvr_passed[i] is False:
                norm_opd[i] = norm_opd[i].clamp_max(0.0)

    # Combine with optional group-normalized RLVR outcome advantages.
    final_advs: list[torch.Tensor] = []
    final_masks: list[torch.Tensor] = []
    rlvr_adv_scalar = [0.0] * n
    has_rlvr = [False] * n
    if rlvr_weight > 0.0 and rlvr_rewards is not None:
        by_gid_r: dict[int, list[tuple[int, float]]] = {}
        for i, (gid, r) in enumerate(zip(group_ids, rlvr_rewards)):
            if r is not None:
                by_gid_r.setdefault(int(gid), []).append((i, float(r)))
                has_rlvr[i] = True
        for gid, items in by_gid_r.items():
            # Optional GRPO/DAPO informative-group filter: skip group-relative RLVR contrast
            # on 0-pass groups (prevents favoring wrong short answers over unclosed attempts
            # when nobody solved the problem) and on all-pass groups (prevents penalizing a
            # long correct reasoning trace against shorter passing siblings).
            if rlvr_skip_zero_pass or rlvr_skip_all_pass:
                if rlvr_group_pass_counts is not None and gid in rlvr_group_pass_counts:
                    g_pass, g_tot = rlvr_group_pass_counts[gid]
                elif rlvr_passed is not None:
                    p_flags = [rlvr_passed[idx] for idx, _ in items if rlvr_passed[idx] is not None]
                    g_pass = sum(1 for f in p_flags if f)
                    g_tot = len(p_flags)
                else:
                    g_pass, g_tot = -1, 0
                if g_tot > 0:
                    if rlvr_skip_zero_pass and g_pass == 0:
                        continue
                    if rlvr_skip_all_pass and g_pass >= g_tot:
                        continue
            full_vals = (
                [float(v) for v in rlvr_group_rewards[gid]]
                if (rlvr_group_rewards is not None and gid in rlvr_group_rewards and rlvr_group_rewards[gid])
                else [rv for _, rv in items]
            )
            if len(full_vals) == 1:
                # Only treat a lone reward as raw REINFORCE when G == 1. When G > 1 and filtering
                # removed every sibling without full-group stats, skip uncentered scalar bias.
                if num_generations <= 1:
                    idx, rv = items[0]
                    rlvr_adv_scalar[idx] = rv
            else:
                mean_r = sum(full_vals) / len(full_vals)
                var_r = sum((rv - mean_r) ** 2 for rv in full_vals) / len(full_vals)
                std_r = math.sqrt(var_r)
                if std_r > 1e-6:
                    for idx, rv in items:
                        adv_s = (rv - mean_r) / (std_r + 1e-4)
                        if strict_pass_gate and rlvr_passed is not None:
                            if rlvr_passed[idx] is False and adv_s > 0.0:
                                adv_s = 0.0
                            elif rlvr_passed[idx] is True and adv_s < 0.0:
                                adv_s = 0.0
                        rlvr_adv_scalar[idx] = adv_s

    avg_pos_len = 0.0
    if length_norm_neg or length_norm_pos:
        pos_lens = [int(opd_advs[i].numel()) for i in range(n) if rlvr_adv_scalar[i] > 0.0]
        if not pos_lens:
            pos_lens = [int(opd_advs[i].numel()) for i in range(n) if (masks_f[i] > 0.5).any()]
        if not pos_lens:
            pos_lens = [int(opd_advs[i].numel()) for i in range(n)]
        avg_pos_len = sum(pos_lens) / max(len(pos_lens), 1)

    for i in range(n):
        comb = opd_weight * norm_opd[i]
        m = masks_f[i].clone()
        L = int(comb.numel())
        if rlvr_weight > 0.0 and has_rlvr[i] and rlvr_adv_scalar[i] != 0.0:
            s_val = rlvr_adv_scalar[i]
            if length_norm_pos and s_val > 0.0 and avg_pos_len > 0.0 and L > 0:
                s_val = s_val * min(2.0, avg_pos_len / L)
            elif length_norm_neg and s_val < 0.0 and avg_pos_len > 0.0 and L > 0:
                s_val = s_val * min(1.0, avg_pos_len / L)
            comb = comb + (rlvr_weight * s_val)
            m = torch.ones_like(m)
        else:
            comb = comb * m
        if loop_tail_penalties is not None and i < len(loop_tail_penalties):
            pen = float(loop_tail_penalties[i])
            if pen > 0.0 and L > 0:
                frac = max(0.05, min(1.0, float(loop_tail_frac)))
                tail_n = max(1, int(round(L * frac)))
                start = L - tail_n
                eff_pen = pen * min(1.0, avg_pos_len / tail_n) if (length_norm_neg and avg_pos_len > 0.0) else pen
                comb = comb.clone()
                comb[start:] = comb[start:] - eff_pen
                m[start:] = 1.0
        final_advs.append(comb)
        final_masks.append(m)

    if neg_ratio > 0.0:
        pos_mass = sum(float(a.clamp_min(0.0).mul(m).sum().item()) for a, m in zip(final_advs, final_masks))
        neg_mass = sum(float((-a).clamp_min(0.0).mul(m).sum().item()) for a, m in zip(final_advs, final_masks))
        if pos_mass > 0.0 and neg_mass > neg_ratio * pos_mass:
            scale = (neg_ratio * pos_mass) / max(neg_mass, 1e-8)
            for i in range(n):
                a = final_advs[i]
                final_advs[i] = torch.where(a < 0.0, a * scale, a)
        elif pos_mass == 0.0 and neg_mass > 0.0:
            for i in range(n):
                final_advs[i] = torch.zeros_like(final_advs[i])

    f_valid = [a[m > 0.5] for a, m in zip(final_advs, final_masks) if (m > 0.5).any()]
    if f_valid:
        cat_f = torch.cat(f_valid)
        f_mean = float(cat_f.mean().item())
        f_std = float(cat_f.std(unbiased=False).item())
    else:
        f_mean = 0.0
        f_std = 0.0

    stats = {
        "raw_adv_mean": raw_mean,
        "raw_adv_std": raw_std,
        "final_adv_mean": f_mean,
        "final_adv_std": f_std,
    }
    return final_advs, final_masks, stats


def compute_opd_surrogate_loss(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_type: str = "cispo",
    epsilon_low: float = 0.20,
    epsilon_high: float = 0.28,
    cispo_eps_high: float = 5.0,
    ref_lp: torch.Tensor | None = None,
    ref_kl_beta: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Compute per-token CISPO or DAPO surrogate loss (returns `(token_loss, clip_count)`)."""
    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    active = mask > 0.5
    if loss_type == "cispo":
        cap = max(1.0, cispo_eps_high)
        clamped = torch.clamp(ratio, max=cap).detach()
        tok_loss = -(clamped * adv * new_lp)
        clip_count = int(((ratio > cap) & active).sum().item())
    elif loss_type == "dapo":
        clipped = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
        surr1 = ratio * adv
        surr2 = clipped * adv
        tok_loss = -torch.minimum(surr1, surr2)
        clip_count = int(
            (((ratio < 1.0 - epsilon_low) | (ratio > 1.0 + epsilon_high)) & active).sum().item()
        )
    else:
        raise ValueError(f"Unsupported loss_type={loss_type!r}; expected 'cispo' or 'dapo'")

    tok_loss = tok_loss * mask
    if ref_lp is not None and ref_kl_beta > 0.0:
        delta = (ref_lp - new_lp).clamp(-20.0, 20.0)
        per_tok_kl = torch.exp(delta) - delta - 1.0
        tok_loss = tok_loss + ref_kl_beta * per_tok_kl * mask
    return tok_loss, clip_count


def chunked_full_vocab_reverse_kl(
    student_hidden: torch.Tensor,
    student_lm_head_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_lm_head_weight: torch.Tensor,
    *,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    temperature: float = 1.0,
    logit_scale_t: float = 1.0,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reverse KL `sum_v p_S(v) * (log p_S(v) - log p_T(v))` in token chunks.

    Never materializes `[B, T, V]` fp32 logits across the full sequence.
    Returns `(kl_per_token [B, T], entropy_per_token [B, T])`.
    """
    use_cuda_amp = student_hidden.device.type == "cuda"
    seq_len = student_hidden.shape[1]
    inv_t = 1.0 / max(temperature, 1e-6)
    kl_chunks = []
    ent_chunks = []
    for st in range(0, seq_len, chunk_size):
        en = min(seq_len, st + chunk_size)
        hs = student_hidden[:, st:en, :]
        ht = teacher_hidden[:, st:en, :]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            ls = F.linear(hs.to(student_lm_head_weight.dtype), student_lm_head_weight, student_bias).float()
        if inv_t != 1.0:
            ls = ls * inv_t
        log_ps = F.log_softmax(ls, dim=-1)
        ps = torch.exp(log_ps)
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=ht.device.type == "cuda"):
                lt = F.linear(ht.to(teacher_lm_head_weight.dtype), teacher_lm_head_weight, teacher_bias).float()
            if logit_scale_t != 1.0:
                lt = lt * logit_scale_t
            if inv_t != 1.0:
                lt = lt * inv_t
            log_pt = F.log_softmax(lt, dim=-1).to(log_ps.device)
        kl = (ps * (log_ps - log_pt)).sum(dim=-1)
        if temperature != 1.0:
            kl = kl * (temperature * temperature)
        with torch.no_grad():
            ent = -(ps * log_ps).sum(dim=-1)
        kl_chunks.append(kl)
        ent_chunks.append(ent)
    return torch.cat(kl_chunks, dim=1), torch.cat(ent_chunks, dim=1)


# ---------------------------------------------------------------------------
# TeacherScorer abstraction (Local HF, Local Instinct, HTTP vLLM/SGLang)
# ---------------------------------------------------------------------------

def _chunked_linear_target_logps(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float = 1.0,
    temperature: float = 1.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Stream `lm_head` over token chunks to compute exact target log-probs with tiny VRAM."""
    use_cuda_amp = hidden.device.type == "cuda"
    length = hidden.shape[1]
    inv_t = 1.0 / max(temperature, 1e-6)
    parts: list[torch.Tensor] = []
    for st in range(0, length, chunk_size):
        en = min(length, st + chunk_size)
        hc = hidden[:, st:en, :]
        tc = targets[:, st:en]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            logits = F.linear(hc.to(weight.dtype), weight, bias).float()
        if logit_scale != 1.0:
            logits = logits * logit_scale
        if inv_t != 1.0:
            logits = logits * inv_t
        lse = torch.logsumexp(logits, dim=-1)
        tgt = logits.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
        parts.append(tgt - lse)
    return torch.cat(parts, dim=1)


def _extract_backbone_and_head(model: torch.nn.Module):
    """Return `(backbone, head_module, logit_scale)` if standard causal LM."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    if head is None or not hasattr(head, "weight"):
        return None
    backbone = None
    for attr in ("model", "transformer", "gpt_neox"):
        cand = getattr(model, attr, None)
        if cand is not None and cand is not model:
            backbone = cand
            break
    if backbone is None:
        return None
    cfg = getattr(model, "config", None)
    scale = 1.0
    if cfg is not None:
        dmb = getattr(cfg, "dim_model_base", None)
        hs = getattr(cfg, "hidden_size", None)
        if dmb is not None and hs:
            scale = float(dmb) / float(hs)
    return backbone, head, scale


def _call_backbone_hidden(backbone: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run backbone returning last hidden state `[B, T, H]` across HF & Instinct models."""
    out = backbone(input_ids=input_ids, use_cache=False)
    if isinstance(out, tuple):
        return out[0]
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return out


class TeacherScorer(ABC):
    """Unified interface for scoring student rollout token log-probabilities."""

    tokenizer: Any
    max_context_len: int = 0
    supports_full_vocab: bool = False

    def prepare_for_scoring(self) -> None:
        """Move teacher onto active compute device if offloaded."""

    def finish_scoring(self) -> None:
        """Optionally offload teacher back to CPU to free GPU VRAM."""

    @abstractmethod
    def score_sequence_logps(
        self,
        input_ids: Sequence[int],
        *,
        start_pos: int = 1,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Return float32 CPU tensor `[len(input_ids)]` with `log p_T(id[k] | id[:k])`
        populated for every `k >= max(1, start_pos)` (earlier entries may be 0.0).
        """

    def hidden_for_full_vocab(self, input_ids: Sequence[int], start_pos: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
        raise NotImplementedError("This TeacherScorer does not expose hidden states for full-vocab KL.")


class LocalHFTeacherScorer(TeacherScorer):
    """Frozen local HuggingFace `AutoModelForCausalLM` with chunked `lm_head` log-probs."""

    def __init__(
        self,
        model_id_or_path: str,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        offload_to_cpu: bool = False,
        chunk_size: int = 256,
        teachers_dir: Path = DEFAULT_TEACHERS_DIR,
        hf_endpoint: str | None = None,
        allow_hf_fallback: bool = True,
        local_files_only: bool = False,
        model: torch.nn.Module | None = None,
        tokenizer: Any = None,
        trust_remote_code: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_to_cpu = bool(offload_to_cpu and self.device.type == "cuda")
        self.chunk_size = max(16, int(chunk_size))
        self._on_gpu = False
        resolved, _ = resolve_teacher_model_path(model_id_or_path, teachers_dir=teachers_dir)
        self.resolved_source = resolved

        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = _load_hf_with_endpoint_fallback(
                AutoTokenizer.from_pretrained,
                model_id_or_path,
                teachers_dir=teachers_dir,
                require_weights=False,
                hf_endpoint=hf_endpoint,
                allow_hf_fallback=allow_hf_fallback,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
        self.tokenizer = tokenizer

        if model is None:
            import transformers as _tf
            from transformers import AutoModelForCausalLM
            load_kw: dict[str, Any] = {
                "trust_remote_code": trust_remote_code,
                "low_cpu_mem_usage": True,
            }
            # transformers v5 deprecates `torch_dtype=` in favor of `dtype=` (accepted via **kwargs).
            tf_major = int(str(getattr(_tf, "__version__", "4")).split(".", 1)[0])
            load_kw["dtype" if tf_major >= 5 else "torch_dtype"] = dtype
            model = _load_hf_with_endpoint_fallback(
                AutoModelForCausalLM.from_pretrained,
                model_id_or_path,
                teachers_dir=teachers_dir,
                require_weights=True,
                hf_endpoint=hf_endpoint,
                allow_hf_fallback=allow_hf_fallback,
                local_files_only=local_files_only,
                **load_kw,
            )
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = getattr(self.model, "config", None)
        self.max_context_len = int(getattr(cfg, "max_position_embeddings", 0) or 0)
        self._chunked_parts = _extract_backbone_and_head(self.model)
        self._use_chunked = self._chunked_parts is not None
        self.supports_full_vocab = self._use_chunked

        # Place on initial device and run 16-token parity probe to guard against custom logit scaling/softcap.
        init_dev = torch.device("cpu") if self.offload_to_cpu else self.device
        self.model.to(device=init_dev, dtype=self.dtype)
        self._on_gpu = init_dev.type == "cuda"
        self._verify_chunked_parity(init_dev)

    @torch.no_grad()
    def _verify_chunked_parity(self, dev: torch.device) -> None:
        if not self._use_chunked or self._chunked_parts is None:
            return
        backbone, head, scale = self._chunked_parts
        weight = head.weight
        bias = getattr(head, "bias", None)
        vocab = int(weight.shape[0])
        if vocab < 4:
            self._use_chunked = False
            self.supports_full_vocab = False
            return
        sample = torch.arange(1, min(9, vocab), dtype=torch.long, device=dev).unsqueeze(0)
        if sample.shape[1] < 2:
            return
        try:
            use_amp = dev.type == "cuda"
            with torch.amp.autocast(device_type="cuda", dtype=self.dtype, enabled=use_amp):
                full_out = self.model(input_ids=sample, use_cache=False)
                full_logits = full_out.logits[:, :-1, :].float()
                ref_lp = F.log_softmax(full_logits, dim=-1).gather(-1, sample[:, 1:].unsqueeze(-1)).squeeze(-1)
                hidden = _call_backbone_hidden(backbone, sample)[:, :-1, :]
            chk_lp = _chunked_linear_target_logps(
                hidden, sample[:, 1:], weight, bias=bias, logit_scale=scale, chunk_size=4,
            )
            max_err = float((ref_lp - chk_lp).abs().max().item())
            if not math.isfinite(max_err) or max_err > 0.05:
                print(
                    f"[OPD Teacher] Chunked lm_head parity probe diff={max_err:.4f} > 0.05; "
                    f"falling back to full model logits (custom scaling/softcap detected).",
                    flush=True,
                )
                self._use_chunked = False
                self.supports_full_vocab = False
        except Exception as exc:
            print(f"[OPD Teacher] Chunked lm_head probe skipped ({exc}); using full logits.", flush=True)
            self._use_chunked = False
            self.supports_full_vocab = False

    def prepare_for_scoring(self) -> None:
        if self.device.type == "cuda" and not self._on_gpu:
            try:
                self.model.to(device=self.device)
                self._on_gpu = True
            except BaseException:
                # Roll back any partially transferred layers so CUDA VRAM isn't leaked after OOM.
                self._on_gpu = False
                if self.offload_to_cpu:
                    try:
                        self.model.to(device="cpu")
                    except Exception:
                        pass
                    gc.collect()
                    torch.cuda.empty_cache()
                raise

    def finish_scoring(self) -> None:
        if self.offload_to_cpu and self._on_gpu:
            self.model.to(device="cpu")
            self._on_gpu = False
            gc.collect()
            torch.cuda.empty_cache()

    @torch.no_grad()
    def score_sequence_logps(
        self,
        input_ids: Sequence[int],
        *,
        start_pos: int = 1,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        seq_len = len(input_ids)
        out = torch.zeros(seq_len, dtype=torch.float32)
        st = max(1, int(start_pos))
        if seq_len <= st:
            return out
        dev = self.device if (self._on_gpu or self.device.type != "cuda") else torch.device("cpu")
        ids_t = torch.tensor([list(input_ids)], dtype=torch.long, device=dev)
        use_amp = dev.type == "cuda"
        if self._use_chunked and self._chunked_parts is not None:
            backbone, head, scale = self._chunked_parts
            weight = head.weight
            bias = getattr(head, "bias", None)
            with torch.amp.autocast(device_type="cuda", dtype=self.dtype, enabled=use_amp):
                hidden = _call_backbone_hidden(backbone, ids_t)
            slice_h = hidden[:, st - 1 : seq_len - 1, :]
            targets = ids_t[:, st:seq_len]
            lp = _chunked_linear_target_logps(
                slice_h,
                targets,
                weight,
                bias=bias,
                logit_scale=scale,
                temperature=temperature,
                chunk_size=self.chunk_size,
            ).squeeze(0)
            out[st:] = lp.float().cpu()
            del hidden, slice_h, targets, lp
        else:
            with torch.amp.autocast(device_type="cuda", dtype=self.dtype, enabled=use_amp):
                logits = self.model(input_ids=ids_t, use_cache=False).logits[:, st - 1 : seq_len - 1, :].float()
            if temperature != 1.0:
                logits = logits / max(temperature, 1e-6)
            lse = torch.logsumexp(logits, dim=-1)
            tgt = logits.gather(-1, ids_t[:, st:seq_len].unsqueeze(-1)).squeeze(-1)
            out[st:] = (tgt - lse).squeeze(0).float().cpu()
            del logits, lse, tgt
        del ids_t
        return out

    @torch.no_grad()
    def hidden_for_full_vocab(
        self,
        input_ids: Sequence[int],
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
        if not (self._use_chunked and self._chunked_parts is not None):
            raise RuntimeError("Full-vocab chunked KL requires standard backbone + lm_head.")
        backbone, head, scale = self._chunked_parts
        weight = head.weight
        bias = getattr(head, "bias", None)
        dev = self.device if (self._on_gpu or self.device.type != "cuda") else torch.device("cpu")
        ids_t = torch.tensor([list(input_ids)], dtype=torch.long, device=dev)
        st = max(1, int(start_pos))
        with torch.amp.autocast(device_type="cuda", dtype=self.dtype, enabled=dev.type == "cuda"):
            hidden = _call_backbone_hidden(backbone, ids_t)
        return hidden[:, st - 1 : len(input_ids) - 1, :].detach(), weight, bias, scale


class InstinctTeacherScorer(LocalHFTeacherScorer):
    """Frozen local `InstinctForCausalLM` `.pth` teacher (same-vocab or cross-vocab)."""

    def __init__(
        self,
        weights_path: str | Path,
        config_path: str | Path,
        tokenizer_path: str | Path,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        offload_to_cpu: bool = False,
        chunk_size: int = 256,
        max_total_len: int = 0,
    ) -> None:
        from transformers import AutoTokenizer
        from model.model_instinct import InstinctConfig, InstinctForCausalLM

        cfg_dict = json.loads(Path(config_path).read_text(encoding="utf-8"))
        cfg_dict["use_grad_checkpoint"] = 0
        cfg_dict["dropout"] = 0.0
        if max_total_len > 0:
            req_max_pos = ((int(max_total_len) + 255) // 256) * 256
            if int(cfg_dict.get("max_position_embeddings", 0)) < req_max_pos:
                cfg_dict["max_position_embeddings"] = req_max_pos
        lm_cfg = InstinctConfig(**cfg_dict)
        tok = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        model = InstinctForCausalLM(lm_cfg)
        sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        tied = bool(getattr(lm_cfg, "tie_word_embeddings", False))
        real_missing = [
            k for k in missing
            if not (tied and k == "lm_head.weight" and "model.embed_tokens.weight" in sd)
        ]
        if tied and model.lm_head.weight is not model.model.embed_tokens.weight:
            model.lm_head.weight = model.model.embed_tokens.weight
        if unexpected:
            print(f"[OPD Teacher] Warning: {len(unexpected)} unexpected key(s) in {weights_path}: {unexpected[:5]}", flush=True)
        if real_missing:
            raise RuntimeError(f"Instinct teacher checkpoint {weights_path} missing required keys: {real_missing[:10]}")
        super().__init__(
            str(weights_path),
            device=device,
            dtype=dtype,
            offload_to_cpu=offload_to_cpu,
            chunk_size=chunk_size,
            local_files_only=True,
            model=model,
            tokenizer=tok,
        )


class HttpVllmTeacherScorer(TeacherScorer):
    """OpenAI-compatible `/v1/completions` teacher log-prob scorer (vLLM / SGLang) with optional
    vLLM sleep-mode VRAM swapping (`POST /sleep?level=1` / `POST /wake_up`) and parallel prefill.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        tokenizer_id_or_path: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        teachers_dir: Path = DEFAULT_TEACHERS_DIR,
        hf_endpoint: str | None = None,
        allow_hf_fallback: bool = True,
        local_files_only: bool = False,
        tokenizer: Any = None,
        sleep_mode: bool = False,
        sleep_level: int = 1,
        http_concurrency: int = 8,
        reasoning_effort: str = "medium",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Derive server root (strip trailing `/v1` or `/v1/completions`) for `/sleep` & `/wake_up`.
        root_url = self.base_url
        for suf in ("/v1/completions", "/v1"):
            if root_url.endswith(suf):
                root_url = root_url[: -len(suf)]
                break
        self.server_root = root_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.timeout = float(timeout)
        self.sleep_mode = bool(sleep_mode)
        self.sleep_level = int(sleep_level)
        self.http_concurrency = max(1, int(http_concurrency))
        self.reasoning_effort = str(reasoning_effort or "medium")
        self._is_sleeping = False
        self.supports_full_vocab = False
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = _load_hf_with_endpoint_fallback(
                AutoTokenizer.from_pretrained,
                tokenizer_id_or_path,
                teachers_dir=teachers_dir,
                require_weights=False,
                hf_endpoint=hf_endpoint,
                allow_hf_fallback=allow_hf_fallback,
                local_files_only=local_files_only,
                trust_remote_code=True,
            )
        self.tokenizer = tokenizer
        self.max_context_len = int(getattr(tokenizer, "model_max_length", 0) or 0)
        if self.max_context_len > 10_000_000:
            self.max_context_len = 0

    def _post_control(self, endpoint: str) -> None:
        import urllib.request

        url = f"{self.server_root}{endpoint}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp.read()

    def sleep(self, level: int | None = None) -> None:
        lvl = self.sleep_level if level is None else int(level)
        self._post_control(f"/sleep?level={lvl}")
        self._is_sleeping = True

    def wake_up(self) -> None:
        self._post_control("/wake_up")
        self._is_sleeping = False

    def prepare_for_scoring(self) -> None:
        if self.sleep_mode and self._is_sleeping:
            self.wake_up()

    def finish_scoring(self) -> None:
        if self.sleep_mode and not self._is_sleeping:
            self.sleep()

    def score_sequence_logps(
        self,
        input_ids: Sequence[int],
        *,
        start_pos: int = 1,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        import urllib.request

        if abs(float(temperature) - 1.0) > 1e-6:
            raise ValueError(
                f"HttpVllmTeacherScorer does not support temperature={temperature} != 1.0 "
                f"(OpenAI /v1/completions with echo=True ignores temperature on echoed prompt logprobs)."
            )
        ids_list = [int(x) for x in input_ids]
        seq_len = len(ids_list)
        out = torch.zeros(seq_len, dtype=torch.float32)
        if seq_len <= 1:
            return out
        if self.base_url.endswith("/completions"):
            url = self.base_url
        elif self.base_url.endswith("/v1"):
            url = f"{self.base_url}/completions"
        else:
            url = f"{self.base_url}/v1/completions"
        payload = {
            "model": self.model_name,
            "prompt": ids_list,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 1.0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = (data.get("choices") or [{}])[0]
        tok_lps = (choice.get("logprobs") or {}).get("token_logprobs")
        # `max_tokens=1, echo=True` returns `seq_len` (if EOS hit immediately) or `seq_len + 1`
        # entries; prompt token logprobs always occupy indices `0..seq_len-1`.
        if not isinstance(tok_lps, list) or len(tok_lps) < seq_len:
            raise RuntimeError(
                f"HTTP teacher returned invalid token_logprobs length "
                f"{None if tok_lps is None else len(tok_lps)} < {seq_len}"
            )
        st = max(1, int(start_pos))
        for k in range(st, seq_len):
            v = tok_lps[k]
            out[k] = 0.0 if v is None else float(v)
        return out

    def score_sequences_logps_parallel(
        self,
        items: Sequence[tuple[Sequence[int], int]],
        *,
        temperature: float = 1.0,
    ) -> list[torch.Tensor]:
        """Score multiple `(input_ids, start_pos)` sequences concurrently against vLLM."""
        if not items:
            return []
        if self.http_concurrency <= 1 or len(items) == 1:
            return [
                self.score_sequence_logps(ids, start_pos=st, temperature=temperature)
                for ids, st in items
            ]
        from concurrent.futures import ThreadPoolExecutor

        def _one(arg: tuple[Sequence[int], int]) -> torch.Tensor:
            ids, st = arg
            return self.score_sequence_logps(ids, start_pos=st, temperature=temperature)

        with ThreadPoolExecutor(max_workers=min(self.http_concurrency, len(items))) as ex:
            return list(ex.map(_one, items))


# ---------------------------------------------------------------------------
# Flexible prompt dataset loader (RLVR JSONL, ChatML JSONL/Parquet, raw QA)
# ---------------------------------------------------------------------------

def _iter_raw_rows(path: Path) -> Iterable[dict[str, Any]]:
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir()
            if p.is_file() and (p.suffix in (".jsonl", ".parquet")) and not p.name.endswith(".report.json")
        )
        for f in files:
            yield from _iter_raw_rows(f)
        return
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                yield row
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            yield json.loads(line)


def normalize_prompt_row(
    raw: dict[str, Any],
    idx: int,
    *,
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any] | None:
    """Auto-detect RLVR JSONL, ChatML `conversations`/`messages`, or plain QA row."""
    row_id = str(raw.get("id") or raw.get("question_id") or raw.get("problem_id") or f"row_{idx}")
    difficulty = str(raw.get("difficulty") or "unknown").strip().lower()
    domain = str(raw.get("domain") or raw.get("category") or "unknown").strip().lower()

    messages: list[dict[str, str]] | None = None
    # 1. RLVR JSONL format (`system_prompt` + `user_prompt`)
    if isinstance(raw.get("user_prompt"), str) and raw["user_prompt"].strip():
        sys_p = str(raw.get("system_prompt") or default_system_prompt).strip()
        messages = []
        if sys_p:
            messages.append({"role": "system", "content": sys_p})
        messages.append({"role": "user", "content": raw["user_prompt"].strip()})
    # 2. ChatML `conversations` / `messages` (strip trailing assistant turn(s))
    elif isinstance(raw.get("conversations"), list) or isinstance(raw.get("messages"), list):
        conv = raw.get("conversations") if isinstance(raw.get("conversations"), list) else raw["messages"]
        norm: list[dict[str, str]] = []
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").strip().lower()
            role = {"human": "user", "gpt": "assistant", "bot": "assistant"}.get(role, role)
            content = turn.get("content") if turn.get("content") is not None else turn.get("value")
            if role in ("system", "user", "assistant") and isinstance(content, str):
                norm.append({"role": role, "content": content})
        while norm and norm[-1]["role"] == "assistant":
            norm.pop()
        if any(m["role"] == "user" and m["content"].strip() for m in norm):
            if not any(m["role"] == "system" for m in norm) and default_system_prompt:
                norm.insert(0, {"role": "system", "content": default_system_prompt})
            messages = norm
    # 3. Plain prompt / question / problem / input
    else:
        prompt_text = None
        for key in ("prompt", "question", "problem", "description", "input"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip() and val.strip() != "-":
                prompt_text = val.strip()
                break
        if prompt_text is not None:
            starter = raw.get("starter_code")
            if isinstance(starter, str) and starter.strip():
                prompt_text = f"{prompt_text}\n\nStarter code:\n```\n{starter.strip()}\n```"
            sys_p = str(raw.get("system_prompt") or raw.get("system") or default_system_prompt).strip()
            messages = []
            if sys_p:
                messages.append({"role": "system", "content": sys_p})
            messages.append({"role": "user", "content": prompt_text})

    if not messages:
        return None

    has_wasi_tests = bool(
        (raw.get("inputs") and raw.get("outputs"))
        or raw.get("test_code")
        or raw.get("test_cases")
        or raw.get("public_tests")
        or raw.get("private_tests")
        or raw.get("tests")
    ) and ("user_prompt" in raw or "is_fn_call" in raw or "fn_name" in raw or "test_code" in raw)

    out = dict(raw)
    out["id"] = row_id
    out["difficulty"] = difficulty
    out["domain"] = domain
    out["messages"] = messages
    out["system_prompt"] = next((m["content"] for m in messages if m["role"] == "system"), "")
    out["user_prompt"] = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    out["has_wasi_tests"] = has_wasi_tests
    out["is_fn_call"] = bool(raw.get("is_fn_call", False))
    return out


def load_opd_prompts(
    path: str | Path,
    *,
    difficulties: set[str] | None = None,
    domains: set[str] | None = None,
    max_rows: int = 0,
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Load and normalize prompt records from JSONL, Parquet, or a directory of shards."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"OPD dataset path not found: {p}")
    diff_f = {d.strip().lower() for d in difficulties if d.strip()} if difficulties else None
    dom_f = {d.strip().lower() for d in domains if d.strip()} if domains else None
    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(_iter_raw_rows(p)):
        item = normalize_prompt_row(raw, idx, default_system_prompt=default_system_prompt)
        if item is None:
            continue
        if diff_f and item["difficulty"] not in diff_f:
            continue
        if dom_f and item["domain"] not in dom_f:
            continue
        rows.append(item)
        if max_rows > 0 and len(rows) >= max_rows:
            break
    return rows

#!/usr/bin/env python3
"""Self-contained remote GPU HumanEval + MBPP base-greedy selector for Instinct V3 `.npz` checkpoints.

Designed to run directly inside `/root/instinct-runtime/venv/bin/python` (requires only
`torch`, `numpy`, `tokenizers`, and `pyarrow` — no `transformers`, `datasets`, `tree_sitter`,
or `.npz -> .pth` disk conversion).

Compares 2+ candidate native `.npz` checkpoints (e.g. `cpt_v3_final` vs `cpt_v3_soup_w4`)
on:
  1. Weight health (NaN/Inf rejection + max |w|)
  2. Official HumanEval base greedy (164 tasks, T=0)
  3. Official EvalPlus MBPP v0.2.0 base greedy (378 tasks, T=0)

Outputs a deterministic JSON report selecting the winning checkpoint by:
  primary   : combined_pass1 = 0.5 * humaneval_pass1 + 0.5 * mbpp_base_pass1
  tie-break1: higher humaneval_pass1
  tie-break2: earlier candidate in CLI order (so put `final` first; soup must strictly beat final)
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pure-PyTorch Instinct V3 Dense model (exact parity with model_instinct.py)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * y).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q: (B, T, H, D), k: (B, T, HK, D), cos/sin: (B, T, 1, D)
    q_out = ((q * cos) + (_rotate_half(q) * sin)).to(q.dtype)
    k_out = ((k * cos) + (_rotate_half(k) * sin)).to(k.dtype)
    return q_out, k_out


class InstinctV3Layer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim") or (h // self.n_heads))
        eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.input_layernorm = RMSNorm(h, eps=eps)
        self.post_attention_layernorm = RMSNorm(h, eps=eps)
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_start: int,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, seqlen, self.n_kv, self.head_dim)
        v = self.v_proj(h).view(bsz, seqlen, self.n_kv, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _apply_rope(q, k, cos, sin)

        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)  # (B, HK, T, D)
        v = v.transpose(1, 2)

        pos_end = pos_start + seqlen
        k_cache[:bsz, :, pos_start:pos_end, :] = k
        v_cache[:bsz, :, pos_start:pos_end, :] = v

        k_all = k_cache[:bsz, :, :pos_end, :]
        v_all = v_cache[:bsz, :, :pos_end, :]
        attn_out = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=attn_mask, is_causal=False, enable_gqa=(self.n_heads != self.n_kv)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn_out)

        m = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return x


class InstinctV3Dense(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        h = int(cfg["hidden_size"])
        vocab = int(cfg["vocab_size"])
        n_layers = int(cfg["num_hidden_layers"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_layers = n_layers
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim") or (h // int(cfg["num_attention_heads"])))
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))

        self.embed_tokens = nn.Embedding(vocab, h)
        self.layers = nn.ModuleList([InstinctV3Layer(cfg) for _ in range(n_layers)])
        self.norm = RMSNorm(h, eps=eps)
        self.lm_head = nn.Linear(h, vocab, bias=False)

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: (B, T) int64
        freqs = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(2), emb.sin().unsqueeze(2)

    @torch.inference_mode()
    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        pos_start: int,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        cos, sin = self._rope_cos_sin(positions)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, k_caches[i], v_caches[i], pos_start, attn_mask)
        x = self.norm(x)
        return self.lm_head(x[:, -1:, :])  # only last token logits needed for greedy decode

    @torch.inference_mode()
    def forward_all_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence forward (used by parity verification tests)."""
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        dtype = self.embed_tokens.weight.dtype
        k_caches = [torch.empty((bsz, self.n_kv, seqlen, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((bsz, self.n_kv, seqlen, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        positions = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        causal = torch.tril(torch.ones((seqlen, seqlen), device=device, dtype=torch.bool)).view(1, 1, seqlen, seqlen)
        x = self.embed_tokens(input_ids)
        cos, sin = self._rope_cos_sin(positions)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, k_caches[i], v_caches[i], 0, causal)
        return self.lm_head(self.norm(x))


def load_npz_into_model(npz_path: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> tuple[InstinctV3Dense, dict]:
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["__metadata__"])) if "__metadata__" in z else {}
        cfg = meta.get("config") or {}
        if not cfg:
            raise ValueError(f"missing config metadata in {npz_path}")
        bf16_keys = set(meta.get("bf16_keys", ()))
        model = InstinctV3Dense(cfg)

        key_map: dict[str, str] = {
            "model.embed_tokens.weight": "embed_tokens.weight",
            "model.norm.weight": "norm.weight",
            "lm_head.weight": "lm_head.weight",
        }
        for i in range(int(cfg["num_hidden_layers"])):
            p_src = f"model.layers.{i}."
            p_dst = f"layers.{i}."
            for sub in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                key_map[p_src + sub] = p_dst + sub
            for sub in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"):
                key_map[p_src + "self_attn." + sub] = p_dst + sub
            for sub in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                key_map[p_src + "mlp." + sub] = p_dst + sub

        state: dict[str, torch.Tensor] = {}
        nan_count = inf_count = 0
        max_abs = 0.0
        for key in z.files:
            if not key.startswith("model/"):
                continue
            pname = key.removeprefix("model/")
            if pname not in key_map:
                continue
            raw = z[key]
            if key in bf16_keys:
                t = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.uint16).copy()).view(torch.bfloat16)
            else:
                t = torch.from_numpy(np.ascontiguousarray(raw).copy())
            if t.is_floating_point():
                tf = t.float()
                nan_count += int(torch.isnan(tf).sum().item())
                inf_count += int(torch.isinf(tf).sum().item())
                cur_max = float(tf.abs().max().item()) if tf.numel() else 0.0
                if cur_max > max_abs:
                    max_abs = cur_max
                t = t.to(dtype)
            state[key_map[pname]] = t

        if "lm_head.weight" not in state and "embed_tokens.weight" in state:
            state["lm_head.weight"] = state["embed_tokens.weight"]

        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")

    model.to(device=device, dtype=dtype)
    model.eval()
    health = {
        "tensors": len(state),
        "nan": nan_count,
        "inf": inf_count,
        "global_max_abs": round(max_abs, 4),
        "steps": int((meta.get("progress") or {}).get("steps", 0)),
    }
    return model, health


@torch.inference_mode()
def generate_greedy_batched(
    model: InstinctV3Dense,
    tokenizer: Tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 384,
    batch_size: int = 32,
    eos_ids: tuple[int, ...] = (0, 2),
    pad_id: int = 0,
    device: torch.device,
) -> list[str]:
    """Left-padded static-KV batched greedy generation with length-sorted batches."""
    encoded = [tokenizer.encode(p, add_special_tokens=False).ids for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
    outputs: list[str] = [""] * len(prompts)
    dtype = model.embed_tokens.weight.dtype
    eos_set = set(eos_ids)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        bsz = len(idxs)
        lens = [len(encoded[i]) for i in idxs]
        max_prompt = max(lens)
        max_total = max_prompt + max_new_tokens

        input_ids = torch.full((bsz, max_prompt), pad_id, dtype=torch.long, device=device)
        pad_lens = torch.empty((bsz,), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            l = len(encoded[i])
            pl = max_prompt - l
            pad_lens[row] = pl
            input_ids[row, pl:] = torch.tensor(encoded[i], dtype=torch.long, device=device)

        # Position IDs: 0 for pad slots, 0..l-1 for real tokens
        ar = torch.arange(max_prompt, device=device, dtype=torch.long).unsqueeze(0)
        prefill_pos = torch.clamp(ar - pad_lens.unsqueeze(1), min=0)

        # Prefill mask: (B, 1, P, P) causal AND key >= pad_len
        q_idx = torch.arange(max_prompt, device=device).view(1, 1, max_prompt, 1)
        k_idx = torch.arange(max_prompt, device=device).view(1, 1, 1, max_prompt)
        valid_k = k_idx >= pad_lens.view(bsz, 1, 1, 1)
        prefill_mask = (k_idx <= q_idx) & valid_k
        # Guard: ensure every query row (even pad rows) attends to at least one key to prevent NaN softmax
        prefill_mask = prefill_mask | (k_idx == q_idx)

        k_caches = [torch.empty((bsz, model.n_kv, max_total, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
        v_caches = [torch.empty((bsz, model.n_kv, max_total, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]

        logits = model.forward_with_cache(input_ids, prefill_pos, k_caches, v_caches, 0, prefill_mask)
        next_tok = logits[:, -1, :].argmax(dim=-1)

        gen_tokens: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        next_pos = torch.tensor(lens, dtype=torch.long, device=device)

        # Decode mask buffer: valid keys for step t are [pad_len .. max_prompt + t]
        all_k = torch.arange(max_total, device=device).view(1, 1, 1, max_total)
        valid_base = all_k >= pad_lens.view(bsz, 1, 1, 1)

        for step in range(max_new_tokens):
            tok_list = next_tok.tolist()
            all_done = True
            for r, tid in enumerate(tok_list):
                if not finished[r]:
                    if tid in eos_set:
                        finished[r] = True
                    else:
                        gen_tokens[r].append(tid)
                        all_done = False
            if all_done or step + 1 >= max_new_tokens:
                break
            cur_pos_slot = max_prompt + step
            decode_mask = valid_base[:, :, :, : cur_pos_slot + 1]
            logits = model.forward_with_cache(
                next_tok.unsqueeze(1),
                next_pos.unsqueeze(1),
                k_caches,
                v_caches,
                cur_pos_slot,
                decode_mask,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1)
            next_pos = next_pos + 1

        for r, i in enumerate(idxs):
            outputs[i] = tokenizer.decode(gen_tokens[r], skip_special_tokens=True)

        del k_caches, v_caches
    return outputs


# ---------------------------------------------------------------------------
# Completion extraction & sandboxed grading (HumanEval 164 + MBPP base 378)
# ---------------------------------------------------------------------------

def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    if len(node.test.ops) != 1 or not isinstance(node.test.ops[0], ast.Eq) or len(node.test.comparators) != 1:
        return False
    sides = (node.test.left, node.test.comparators[0])
    return any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides) and any(
        isinstance(s, ast.Constant) and s.value == "__main__" for s in sides
    )


def _is_top_level_test_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert) or _is_main_guard(node):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        if isinstance(node.value.func, ast.Name) and node.value.func.id == "print":
            return True
    return False


def _strip_top_level_tests(code: str) -> str:
    lines = code.splitlines(keepends=True)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        seen_def = False
        for idx, line in enumerate(lines):
            if re.match(r"^(?:async\s+)?def\s+\w+\(|^class\s+\w+", line):
                seen_def = True
            elif seen_def and re.match(r"^(?:assert\b|if\s+__name__\b|print\s*\()", line):
                cand = "".join(lines[:idx])
                try:
                    ast.parse(cand)
                    return _strip_top_level_tests(cand)
                except SyntaxError:
                    break
        return code
    kept, drop = set(), set()
    for node in tree.body:
        span = range(node.lineno, (node.end_lineno or node.lineno) + 1)
        if _is_top_level_test_node(node):
            drop.update(span)
        else:
            kept.update(span)
    remove = drop - kept
    if not remove:
        return code
    return "".join(line for idx, line in enumerate(lines, 1) if idx not in remove)


def _is_stub_body(body: str) -> bool:
    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return not lines or all(ln in ("pass", "...") for ln in lines)


def extract_humaneval_base(response: str, prompt: str, entry_point: str) -> str:
    body = re.split(r"\r?\n(?=[^\s])", response)[0]
    if _is_stub_body(body) and "```" in response:
        search_text = response
        sol_m = re.search(r"(?im)^#{1,4}\s+Solution\b[^\n]*\n", response)
        if sol_m:
            seg = response[sol_m.end():]
            ut_m = re.search(r"(?im)^#{1,4}\s+Unit\s+Tests?\b", seg)
            if ut_m:
                seg = seg[:ut_m.start()]
            if "```" in seg:
                search_text = seg
        blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", search_text, re.S)
        if blocks:
            ep_pat = re.compile(rf"^(?:async )?def {re.escape(entry_point)}\b", re.M)
            ep_blocks = [b for b in blocks if ep_pat.search(b)]
            code = ep_blocks[-1] if ep_blocks else blocks[-1]
            if re.search(r"^(?:async )?def \w+\(", code, re.M):
                code = _strip_top_level_tests(code)
            if code.startswith(prompt):
                return code[len(prompt):]
            if re.search(r"^(?:async )?def \w+\(", code, re.M):
                return "    pass\n\n" + code.lstrip("\r\n") + "\n"
    return body


def strip_markdown_unit_tests(raw_response: str) -> str:
    m = re.search(r"(?im)\r?\n```[ \t]*\r?\n+#{1,4}\s+Unit\s+Tests?\b|\r?\n#{1,4}\s+Unit\s+Tests?\b", raw_response)
    return raw_response[: m.start()] if m else raw_response


def extract_mbpp_base(raw_response: str, entry_point: str) -> str:
    """Stdlib AST sanitizer for MBPP base completions (zero tree-sitter dependency)."""
    cleaned = strip_markdown_unit_tests(raw_response)
    # 1. Check fenced python blocks first if present
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", cleaned, re.S)
    candidates: list[str] = []
    if blocks:
        ep_pat = re.compile(rf"^(?:async )?def {re.escape(entry_point)}\b", re.M)
        ep_blocks = [b for b in blocks if ep_pat.search(b)]
        if ep_blocks:
            candidates.append(ep_blocks[-1])
        else:
            candidates.extend(reversed(blocks))
    candidates.append(cleaned)

    for text in candidates:
        # Try direct parse first
        try:
            tree = ast.parse(text)
            stripped = _strip_top_level_tests(text)
            if re.search(rf"^(?:async )?def {re.escape(entry_point)}\b", stripped, re.M):
                return stripped
        except SyntaxError:
            pass
        # Otherwise scan line prefixes ending cleanly at a valid AST containing entry_point
        lines = text.splitlines()
        best = ""
        # Start from first import/def/class or line 0
        start_idxs = [0]
        for idx, ln in enumerate(lines):
            if re.match(r"^(?:from\s+|import\s+|def\s+|async\s+def\s+|class\s+)", ln):
                start_idxs.append(idx)
                break
        for s in start_idxs:
            for e in range(len(lines), s, -1):
                chunk = "\n".join(lines[s:e])
                if f"def {entry_point}" not in chunk:
                    continue
                try:
                    ast.parse(chunk)
                    best = _strip_top_level_tests(chunk)
                    break
                except SyntaxError:
                    continue
            if best:
                return best
    return _strip_top_level_tests(cleaned)


def _run_python_sandbox(code: str, timeout_s: float = 3.5) -> bool:
    """Execute a single HumanEval/MBPP test script in an isolated subprocess with rlimits."""
    preexec = None
    if os.name == "posix":
        import resource

        def _limits():
            mem = 1024 * 1024 * 1024  # 1 GiB virtual/data cap
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            except Exception:
                pass
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
            except Exception:
                pass

        preexec = _limits

    with tempfile.TemporaryDirectory(prefix="eval_sb_") as td:
        script = Path(td) / "check.py"
        script.write_text(code, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=td,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                preexec_fn=preexec,
            )
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            return False


def load_humaneval(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != 164:
        raise ValueError(f"Expected 164 HumanEval tasks, got {len(rows)}")
    return rows


_ASSERTION_CALL_RE = re.compile(r"assertion\(\s*([A-Za-z_][A-Za-z0-9_]*)\(\*inp\),\s*[^,]+,\s*([0-9eE.+-]+)\s*\)")


def load_mbpp_base(parquet_path: Path) -> list[dict[str, Any]]:
    rows = pq.read_table(parquet_path).to_pylist()
    tasks = []
    for row in rows:
        raw_id = str(row["task_id"])
        task_id = raw_id if raw_id.startswith("Mbpp/") else f"Mbpp/{raw_id}"
        clean_desc = re.sub(r"https?://\S+", "", row["prompt"])
        prompt = f'"""\n{clean_desc}\n{row["test_list"][0]}\n"""\n'
        m_call = _ASSERTION_CALL_RE.search(row["test"])
        if not m_call:
            raise ValueError(f"Could not extract entry_point from {task_id}")
        tasks.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "entry_point": m_call.group(1),
                "test_imports": list(row.get("test_imports") or []),
                "test_list": list(row.get("test_list") or []),
            }
        )
    if len(tasks) != 378:
        raise ValueError(f"Expected 378 MBPP tasks, got {len(tasks)}")
    return tasks


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_candidate(
    name: str,
    npz_path: Path,
    tokenizer: Tokenizer,
    he_tasks: list[dict],
    mbpp_tasks: list[dict],
    *,
    device: torch.device,
    batch_size: int,
    workers: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sha = sha256_file(npz_path)
    model, health = load_npz_into_model(npz_path, device=device, dtype=torch.bfloat16)
    load_s = time.perf_counter() - t0
    if health["nan"] > 0 or health["inf"] > 0:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "name": name,
            "path": str(npz_path),
            "sha256": sha,
            "health": health,
            "valid": False,
            "error": f"non-finite weights: nan={health['nan']} inf={health['inf']}",
            "humaneval_pass1": 0.0,
            "mbpp_base_pass1": 0.0,
            "combined_pass1": 0.0,
        }

    # 1. HumanEval (164)
    t_he = time.perf_counter()
    he_prompts = [t["prompt"] for t in he_tasks]
    he_raw = generate_greedy_batched(
        model, tokenizer, he_prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )
    he_gen_s = time.perf_counter() - t_he
    he_scripts = []
    for task, resp in zip(he_tasks, he_raw):
        comp = extract_humaneval_base(resp, task["prompt"], task["entry_point"])
        he_scripts.append(f"{task['prompt']}{comp}\n\n{task['test']}\n\ncheck({task['entry_point']})\n")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        he_results = list(ex.map(_run_python_sandbox, he_scripts))
    he_passed = sum(1 for ok in he_results if ok)
    he_pass1 = he_passed / len(he_tasks)
    he_total_s = time.perf_counter() - t_he

    # 2. MBPP base (378)
    t_mb = time.perf_counter()
    mb_prompts = [t["prompt"] for t in mbpp_tasks]
    mb_raw = generate_greedy_batched(
        model, tokenizer, mb_prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )
    mb_gen_s = time.perf_counter() - t_mb
    mb_scripts = []
    for task, resp in zip(mbpp_tasks, mb_raw):
        sol = extract_mbpp_base(task["prompt"] + resp, task["entry_point"])
        imports = "\n".join(task["test_imports"])
        tests = "\n".join(task["test_list"])
        mb_scripts.append(f"{imports}\n{sol}\n\n{tests}\n")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        mb_results = list(ex.map(_run_python_sandbox, mb_scripts))
    mb_passed = sum(1 for ok in mb_results if ok)
    mb_pass1 = mb_passed / len(mbpp_tasks)
    mb_total_s = time.perf_counter() - t_mb

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    combined = 0.5 * he_pass1 + 0.5 * mb_pass1
    res = {
        "name": name,
        "path": str(npz_path),
        "sha256": sha,
        "health": health,
        "valid": True,
        "humaneval_passed": he_passed,
        "humaneval_total": len(he_tasks),
        "humaneval_pass1": round(he_pass1, 4),
        "mbpp_base_passed": mb_passed,
        "mbpp_base_total": len(mbpp_tasks),
        "mbpp_base_pass1": round(mb_pass1, 4),
        "combined_pass1": round(combined, 4),
        "timing_s": {
            "load": round(load_s, 1),
            "humaneval_gen": round(he_gen_s, 1),
            "humaneval_total": round(he_total_s, 1),
            "mbpp_gen": round(mb_gen_s, 1),
            "mbpp_total": round(mb_total_s, 1),
            "total": round(time.perf_counter() - t0, 1),
        },
    }
    print(
        f"[selector] {name:16} | HumanEval={he_pass1*100:5.2f}% ({he_passed}/{len(he_tasks)}) | "
        f"MBPP={mb_pass1*100:5.2f}% ({mb_passed}/{len(mbpp_tasks)}) | "
        f"Combined={combined*100:5.2f}% | {res['timing_s']['total']:.1f}s",
        flush=True,
    )
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="Candidate spec `name=/path/to/weights.npz` (repeat for multiple candidates; earlier wins exact ties)",
    )
    p.add_argument("--tokenizer", default="/root/autodl-tmp/model_v3/tokenizer.json")
    p.add_argument("--humaneval", default="/root/instinct-runtime/eval_data/HumanEval.jsonl.gz")
    p.add_argument("--mbpp", default="/root/instinct-runtime/eval_data/MbppPlus-v0.2.0.parquet")
    p.add_argument("--out-json", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    candidates: list[tuple[str, Path]] = []
    for spec in args.candidate:
        if "=" not in spec:
            raise ValueError(f"--candidate must be name=path, got {spec!r}")
        name, raw_p = spec.split("=", 1)
        path = Path(raw_p)
        if not path.is_file():
            raise FileNotFoundError(f"candidate {name!r} missing: {path}")
        candidates.append((name.strip(), path))

    tok_path = Path(args.tokenizer)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    he_tasks = load_humaneval(Path(args.humaneval))
    mbpp_tasks = load_mbpp_base(Path(args.mbpp))
    device = torch.device(args.device)

    print(
        f"[selector] evaluating {len(candidates)} candidates on HumanEval({len(he_tasks)}) + MBPP({len(mbpp_tasks)}) "
        f"device={device} batch_size={args.batch_size} workers={args.workers}",
        flush=True,
    )
    results = []
    for name, path in candidates:
        results.append(
            evaluate_candidate(
                name,
                path,
                tokenizer,
                he_tasks,
                mbpp_tasks,
                device=device,
                batch_size=args.batch_size,
                workers=args.workers,
                max_new_tokens=args.max_new_tokens,
            )
        )

    valid = [r for r in results if r.get("valid")]
    if not valid:
        raise RuntimeError("No valid (finite-weight) candidates succeeded evaluation")

    # Sort by combined_pass1 desc, humaneval_pass1 desc, original CLI index asc (so final wins exact ties)
    indexed = list(enumerate(valid))
    winner_idx, winner = max(
        indexed,
        key=lambda item: (item[1]["combined_pass1"], item[1]["humaneval_pass1"], -item[0]),
    )
    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "selection_rule": "max(0.5*humaneval_pass1 + 0.5*mbpp_base_pass1, tie->humaneval_pass1, tie->first_candidate)",
        "winner": {
            "name": winner["name"],
            "path": winner["path"],
            "sha256": winner["sha256"],
            "humaneval_pass1": winner["humaneval_pass1"],
            "mbpp_base_pass1": winner["mbpp_base_pass1"],
            "combined_pass1": winner["combined_pass1"],
        },
        "candidates": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_p)
    print(
        f"[selector] WINNER: {winner['name']} ({Path(winner['path']).name}) | "
        f"HE={winner['humaneval_pass1']*100:.2f}% MBPP={winner['mbpp_base_pass1']*100:.2f}% "
        f"Combined={winner['combined_pass1']*100:.2f}% -> {out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

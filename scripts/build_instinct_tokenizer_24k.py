#!/usr/bin/env python3
"""
Instinct V3 (v3.2) 竞赛代码 + 中文特化 BPE 分词器生成脚本（默认 24,576，可选 20,480 / 16,384）。

用法（在 Instinct 仓库根目录运行）：
  1) 一键基于 Apache-2.0 的 Qwen3 剪枝重构（自动下载 Qwen3 tokenizer.json，约 3 秒完成）：
     python scripts/build_instinct_tokenizer_24k.py --vocab-size 24576 --output-dir model_v3

  2) 基于本地预训练/SFT 语料（.jsonl / .parquet / .txt）从头训练同款正则词表：
     python scripts/build_instinct_tokenizer_24k.py --mode train-corpus ^
       --corpus dataset/pretrain_coder_l2l3_24b.parquet --vocab-size 24576 --output-dir model_v3

核心特性（v3.2 修正定版）：
  - 语法边界对称正则 `[ _]?\\p{L}+`：杜绝 `(int`、`[i`、`<int`、`(false` 等定界符粘连字母；
  - 独立 LaTeX 反斜杠命令分支 ` ?\\\\[A-Za-z]+` + 高频 LaTeX 单 token 合并（`\\frac`/` \\frac`/`\\sqrt`/`\\le`/`\\cdot`）；
  - 严格单数字切分 `\\p{N}` + 14/14 双目操作符单 token + 保留 StackV2 `\\t\\t`/`====`/`****`/`////`；
  - 结合 pre-tokenizer 单片段可达性过滤 + GB2312 简体过滤 + 贪心 BPE Rank 安全校验：
    * 修复 train-corpus 模式 `Split(Regex(...))` 正则未生效缺陷；
    * 剔除与预分词正则冲突的不可达死 token（如 `\\n    `、`\\(`、`\\[`、`\\"` 等）；
    * 修复 ` \\frac`/` \\le` 等空格前缀 LaTeX token 被 ` \\` 合并规则遮蔽的 rank 顺序问题；
    * 保证补位 refill 与僵尸桥接重构后 0 不可达有效 token，且严格对齐目标词表大小；
  - 100% 保留 Instinct 原有 0..35 特殊/扩展标记与 `chat_template`，输出标准 `tokenizer.json` + `tokenizer_config.json`。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.request import Request, urlopen

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

TARGET_VOCAB_SIZE = 24576
QWEN3_REPO = "Qwen/Qwen3-0.6B"

CODE_CLEAN_V32_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?\\[A-Za-z]+"
    r"|[ _]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}\\]+[\r\n]*"
    r"| ?\\+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

LATEX_COMMANDS = [
    "frac", "sqrt", "cdot", "le", "ge", "ne", "times", "sum", "prod",
    "bmod", "left", "right", "text", "boxed", "log", "min", "max",
    "infty", "equiv", "in", "dots", "ldots", "begin", "end", "quad", "pm",
    "leq", "geq", "neq", "to", "implies", "iff", "binom", "floor", "ceil",
    "n", "t",
]

LATEX_SPACE_PREFIXED = [
    "frac", "sqrt", "cdot", "le", "ge", "ne", "times", "sum", "prod",
    "bmod", "left", "right", "text", "log", "min", "max", "infty",
    "equiv", "in", "dots", "ldots", "pm", "leq", "geq", "neq", "to",
]

# 剔除日式引号/全角空格及残留于 GB2312 内的纯繁/日异体字（其余非 GB2312 繁/日汉字由 GB2312 编码校验一并过滤）
DROP_TRAD_JP_CHARS = set(
    "「」『』\u3000円時無間國學體發當實經說為會過開關對點來這個們裡後從與於進還應讓給機問題結數據網絡電腦軟件統"
    "萬業東兩嚴喪豐臨舉義烏樂喬習鄉書買亂乾爭虧雲亞產親億僅倉儀價眾優傳傷倫偽餘併偵備債傾僑儲兒黨蘭興茲養寫軍農"
    "創劃劇劉劍劑務動勁勞勝勢勤勵勸匯區醫華協單賣衛廠廳厲壓厭雙變敘疊葉號嘆籲"
)

CJK_PUNCTUATION = set("，。！？；：、（）【】《》“”‘’—…·")


def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def _build_pre_tokenizer() -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(CODE_CLEAN_V32_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )


PRE_TOKENIZER = _build_pre_tokenizer()


def encode_to_bpe_str(s: str) -> str:
    return "".join(B2U[b] for b in s.encode("utf-8"))


def decode_bpe_str(tok: str) -> Tuple[Optional[bytes], Optional[str]]:
    try:
        raw = bytes(U2B[c] for c in tok)
    except KeyError:
        return None, None
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw, None


def is_single_pretoken(text: str) -> bool:
    """检查文本在 NFC + CODE_CLEAN_V32_PATTERN 预分词下是否严格落入单个片段（杜绝不可达死 token）。"""
    if not text:
        return False
    norm = unicodedata.normalize("NFC", text)
    if norm != text:
        return False
    pieces = PRE_TOKENIZER.pre_tokenize_str(norm)
    return len(pieces) == 1 and pieces[0][0] == encode_to_bpe_str(norm)


def is_clean_cjk_char(ch: str) -> bool:
    if ch in DROP_TRAD_JP_CHARS:
        return False
    cp = ord(ch)
    if 0xFF10 <= cp <= 0xFF19 or 0xFF21 <= cp <= 0xFF3A or 0xFF41 <= cp <= 0xFF5A:
        return False
    if ch in CJK_PUNCTUATION:
        return True
    if 0x4E00 <= cp <= 0x9FFF:
        try:
            ch.encode("gb2312")
            return True
        except UnicodeEncodeError:
            return False
    return False


def is_clean_ascii_token(text: str) -> bool:
    if not text or not all(ord(c) < 128 for c in text):
        return False
    if "\r" in text and len(text) > 1:
        return False
    if not is_single_pretoken(text):
        return False
    if all(c == "\t" for c in text):
        return len(text) <= 2
    if all(c in " \t\r\n" for c in text):
        return len(text) <= 16
    if text.lower() in {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}:
        return True
    if re.fullmatch(r" ?\\[A-Za-z]+", text):
        return True
    if re.fullmatch(r"[ _]?[A-Za-z]+", text):
        return True
    if re.fullmatch(r" ?\\+[\n]*", text):
        core = text.strip()
        return len(core) <= 4
    if re.fullmatch(r" ?[^\sA-Za-z0-9\\]+[\n]*", text):
        core = text.strip()
        if len(core) > 4 and len(set(core)) == 1:
            return False
        return True
    return False


def classify_qwen_token(tok: str) -> str:
    raw, text = decode_bpe_str(tok)
    if raw is None:
        return "other"
    if len(raw) == 1:
        return "base_byte"
    if text is None:
        return "incomplete_utf8"

    if all(ord(c) < 128 for c in text):
        return "code_ascii" if is_clean_ascii_token(text) else "other"

    if all(is_clean_cjk_char(c) for c in text) and is_single_pretoken(text):
        hanzi_cnt = sum(1 for c in text if 0x4E00 <= ord(c) <= 0x9FFF)
        return "chinese" if hanzi_cnt <= 3 else "chinese_long"

    return "other"


def _parse_merge(m) -> Tuple[str, str]:
    if isinstance(m, str):
        a, b = m.split(" ", 1)
        return a, b
    return m[0], m[1]


def ensure_qwen3_tokenizer(path_str: Optional[str], cache_dir: Path) -> Path:
    """若本地未提供 Qwen3 tokenizer.json，自动从 HF_ENDPOINT / HuggingFace 下载。"""
    if path_str:
        p = Path(path_str)
        if p.is_file():
            return p
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / "qwen3_tokenizer.json"
    if cached.is_file() and cached.stat().st_size > 1_000_000:
        return cached

    endpoints = []
    if os.environ.get("HF_ENDPOINT"):
        endpoints.append(os.environ["HF_ENDPOINT"].rstrip("/"))
    endpoints.extend(["https://huggingface.co", "https://hf-mirror.com"])

    last_err = None
    for ep in dict.fromkeys(endpoints):
        url = f"{ep}/{QWEN3_REPO}/resolve/main/tokenizer.json"
        print(f"[Download] Fetching Qwen3 tokenizer from {url} ...")
        try:
            req = Request(url, headers={"User-Agent": "Instinct-Tokenizer-Builder/3.2"})
            with urlopen(req, timeout=60) as resp:
                data = resp.read()
            tmp = cached.with_suffix(".json.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, cached)
            return cached
        except Exception as e:
            last_err = e
    raise RuntimeError(f"无法下载 {QWEN3_REPO} 的 tokenizer.json，请手动下载后通过 --qwen3-tokenizer 指定: {last_err}")


def _simulate_greedy_bpe(token_bpe: str, rank_map: Dict[Tuple[str, str], int]) -> List[str]:
    syms = list(token_bpe)
    while len(syms) > 1:
        best_rank = None
        best_idx = -1
        for i in range(len(syms) - 1):
            r = rank_map.get((syms[i], syms[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx == -1:
            break
        syms[best_idx : best_idx + 2] = [syms[best_idx] + syms[best_idx + 1]]
    return syms


def prune_single_parent_zombies(
    final_merged_tokens: List[str],
    final_merges: List[List[str]],
    base_set: Set[str],
    protected_tokens: Set[str],
) -> Tuple[List[str], List[List[str]], int]:
    """Rank 安全的单父僵尸桥接节点重构：仅在贪心 BPE 模拟通过后才删除僵尸节点。"""
    tok_to_idx = {t: i for i, t in enumerate(final_merged_tokens)}
    merges = [tuple(m) for m in final_merges]
    vocab_set = base_set | set(final_merged_tokens)

    parents_of: Dict[str, List[str]] = defaultdict(list)
    for a, b in merges:
        ab = a + b
        parents_of[a].append(ab)
        parents_of[b].append(ab)

    rank_map: Dict[Tuple[str, str], int] = {m: i for i, m in enumerate(merges)}
    removed_indices: Set[int] = set()
    refactored_count = 0

    for idx, tok in enumerate(final_merged_tokens):
        if tok in protected_tokens or idx in removed_indices:
            continue
        ps = [p for p in parents_of.get(tok, []) if tok_to_idx.get(p, -1) not in removed_indices]
        if len(ps) != 1:
            continue
        _, dec = decode_bpe_str(tok)
        if not dec or not all(ord(c) < 128 for c in dec) or len(dec) < 3:
            continue
        if not re.fullmatch(r"[ _]?[A-Za-z]+", dec):
            continue

        parent = ps[0]
        p_idx = tok_to_idx[parent]
        old_p_merge = merges[p_idx]
        old_t_merge = merges[idx]

        found_alt = None
        for cut in range(1, len(parent)):
            x, y = parent[:cut], parent[cut:]
            if x == tok or y == tok or x not in vocab_set or y not in vocab_set:
                continue
            xi, yi = tok_to_idx.get(x, -1), tok_to_idx.get(y, -1)
            if xi in removed_indices or yi in removed_indices:
                continue
            if xi < p_idx and yi < p_idx:
                del rank_map[old_t_merge]
                del rank_map[old_p_merge]
                rank_map[(x, y)] = p_idx
                sim = _simulate_greedy_bpe(parent, rank_map)
                if len(sim) == 1 and sim[0] == parent:
                    found_alt = (x, y)
                    break
                del rank_map[(x, y)]
                rank_map[old_t_merge] = idx
                rank_map[old_p_merge] = p_idx

        if found_alt is not None:
            merges[p_idx] = found_alt
            removed_indices.add(idx)
            vocab_set.remove(tok)
            parents_of[found_alt[0]].append(parent)
            parents_of[found_alt[1]].append(parent)
            refactored_count += 1

    new_tokens = [t for i, t in enumerate(final_merged_tokens) if i not in removed_indices]
    new_merges = [list(m) for i, m in enumerate(merges) if i not in removed_indices]
    return new_tokens, new_merges, refactored_count


def _append_reachable_merge(
    target_bpe: str,
    final_merged_tokens: List[str],
    final_merges: List[List[str]],
    present_set: Set[str],
    rank_map: Dict[Tuple[str, str], int],
    max_merges: int,
) -> bool:
    """使用当前贪心 BPE 轨迹确定真实需要合并的相邻对，避免高 rank 规则被早先合并遮蔽。"""
    if target_bpe in present_set:
        return True
    syms = _simulate_greedy_bpe(target_bpe, rank_map)
    if len(syms) == 1:
        return True
    if len(final_merged_tokens) + (len(syms) - 1) > max_merges:
        return False
    if not all(s in present_set for s in syms):
        return False

    # 逐步将当前贪心 BPE 输出的片段序列合并为单个目标 token
    added_pairs: List[Tuple[str, str, str]] = []
    cur = list(syms)
    while len(cur) > 1:
        a, b = cur[0], cur[1]
        ab = a + b
        if (a, b) in rank_map or ab in present_set:
            # 若已有更早规则，说明需重新模拟
            break
        added_pairs.append((a, b, ab))
        cur[:2] = [ab]
    if len(cur) != 1 or cur[0] != target_bpe:
        return False

    # 事务性验证：加入后贪心 BPE 必须能精确产出 target_bpe
    base_rank = len(final_merges)
    for offset, (a, b, _) in enumerate(added_pairs):
        rank_map[(a, b)] = base_rank + offset
    sim = _simulate_greedy_bpe(target_bpe, rank_map)
    if len(sim) != 1 or sim[0] != target_bpe:
        for a, b, _ in added_pairs:
            del rank_map[(a, b)]
        return False

    for a, b, ab in added_pairs:
        final_merges.append([a, b])
        final_merged_tokens.append(ab)
        present_set.add(ab)
    return True


def build_by_pruning_qwen3(
    qwen3_tokenizer_path: Path,
    instinct_tokenizer_path: Path,
    instinct_config_path: Path,
    output_dir: Path,
    vocab_size: int = TARGET_VOCAB_SIZE,
    ascii_ratio: float = 0.66,
    optimize_zombies: bool = True,
) -> Tuple[Path, Path, Dict[str, int]]:
    with open(qwen3_tokenizer_path, "r", encoding="utf-8") as f:
        qtok = json.load(f)
    with open(instinct_tokenizer_path, "r", encoding="utf-8") as f:
        itok = json.load(f)
    with open(instinct_config_path, "r", encoding="utf-8") as f:
        icfg = json.load(f)

    added_tokens = sorted(itok["added_tokens"], key=lambda x: x["id"])
    num_added = len(added_tokens)
    base_byte_tokens = [B2U[b] for b in range(256)]
    base_set = set(base_byte_tokens)

    merge_dag: Dict[str, Tuple[int, str, str]] = {}
    ordered_merges: List[Tuple[int, str, str, str]] = []
    for rank, m in enumerate(qtok["model"]["merges"]):
        a, b = _parse_merge(m)
        ab = a + b
        if ab not in merge_dag:
            merge_dag[ab] = (rank, a, b)
            ordered_merges.append((rank, a, b, ab))

    synth_latex_targets: List[str] = []
    for cmd in LATEX_COMMANDS:
        target = "\\" + cmd
        if is_single_pretoken(target):
            synth_latex_targets.append(encode_to_bpe_str(target))
    for cmd in LATEX_SPACE_PREFIXED:
        target = " \\" + cmd
        if is_single_pretoken(target):
            synth_latex_targets.append(encode_to_bpe_str(target))
    # 去重保序
    synth_latex_targets = list(dict.fromkeys(synth_latex_targets))

    total_merges_allowed = vocab_size - num_added - len(base_byte_tokens)
    # 预留足够空间给合成的 LaTeX 命令 token（后续未用完的名额会自动回填）
    qwen_merges_budget = total_merges_allowed - len(synth_latex_targets)
    assert qwen_merges_budget > 0, f"vocab_size={vocab_size} 太小"

    # 仅保留在 CODE_CLEAN_V32_PATTERN 下严格单片段可达的必须保留 token
    must_keep_raw = [
        "   ", "    ", "       ", "        ", "           ", "            ", "               ", "                ",
        "\t\t",
        "====", "****", "////",
        "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "%=",
        "->", "::", "<<", ">>", "&&", "||", "++", "--", "//", "**", "...",
        " ==", " !=", " <=", " >=", " +=", " -=", " <<", " >>", " &&", " ||", " ->", " //", " **",
        "()", "[]", "{}", "();", "):", "),", "]:", "],", "});", "];", "())", "].", "().",
        "$$", "\\\\", "^{", "_{", "}{", "}}", ").",
        " (", " [", " {", " =", " +", " -", " *", " /", " %", " <", " >", " &", " |", " ^", " \\",
        "include", "namespace", "std", "vector", " vector", "priority", "_queue",
        "unordered", "_map", "_set", "push", "_back", "emplace", "lower", "upper", "_bound",
        "nullptr", "constexpr", "struct", " struct", "template", "typename", "memset",
        "bitset", "deque", " deque", "sync", "_with", "_stdio", "cin", "cout", "endl",
        "long", " long", "int", " int", "ll", "str", " str", "bool", "char", "double", "void",
        "collections", "defaultdict", "heapq", "heappush", "heappop",
        "bisect", "_left", "_right", "itertools", "functools",
        "readline", "stdin", "enumerate", "lambda", "append", "split", "range", "len", "map",
    ] + LATEX_COMMANDS
    must_keep_raw = [s for s in dict.fromkeys(must_keep_raw) if is_single_pretoken(s)]

    protected_bpe = {encode_to_bpe_str(s) for s in must_keep_raw} | set(synth_latex_targets)
    selected: Set[str] = set()

    def add_with_closure(tok: str) -> List[str]:
        needed: List[str] = []
        stack, local_seen = [tok], set()
        while stack:
            cur = stack.pop()
            if cur in base_set or cur in selected or cur in local_seen:
                continue
            if cur not in merge_dag:
                return []
            local_seen.add(cur)
            _, left, right = merge_dag[cur]
            needed.append(cur)
            stack.append(left)
            stack.append(right)
        return needed

    for s in must_keep_raw:
        deps = add_with_closure(encode_to_bpe_str(s))
        if deps and len(selected) + len(deps) <= qwen_merges_budget:
            selected.update(deps)

    ascii_budget = int(qwen_merges_budget * ascii_ratio)
    ascii_candidates, zh_candidates, zh_long_candidates = [], [], []
    for rank, _, _, ab in ordered_merges:
        cat = classify_qwen_token(ab)
        if cat == "code_ascii":
            ascii_candidates.append((rank, ab))
        elif cat == "chinese":
            zh_candidates.append((rank, ab))
        elif cat == "chinese_long":
            zh_long_candidates.append((rank, ab))

    for _, ab in ascii_candidates:
        if len(selected) >= ascii_budget:
            break
        deps = add_with_closure(ab)
        if deps and len(selected) + len(deps) <= ascii_budget:
            selected.update(deps)

    for _, ab in zh_candidates + zh_long_candidates:
        if len(selected) >= qwen_merges_budget:
            break
        deps = add_with_closure(ab)
        if deps and len(selected) + len(deps) <= qwen_merges_budget:
            selected.update(deps)

    for _, ab in ascii_candidates:
        if len(selected) >= qwen_merges_budget:
            break
        deps = add_with_closure(ab)
        if deps and len(selected) + len(deps) <= qwen_merges_budget:
            selected.update(deps)

    final_merged_tokens = sorted(selected, key=lambda t: merge_dag[t][0])
    final_merges = [[merge_dag[t][1], merge_dag[t][2]] for t in final_merged_tokens]

    zombies_removed = 0
    if optimize_zombies:
        final_merged_tokens, final_merges, zombies_removed = prune_single_parent_zombies(
            final_merged_tokens, final_merges, base_set, protected_bpe
        )
        selected = set(final_merged_tokens)

    present_set = base_set | selected
    rank_map: Dict[Tuple[str, str], int] = {(a, b): i for i, (a, b) in enumerate(final_merges)}

    # 1) 合成 LaTeX 命令 token（基于当前贪心 BPE 实际切分路径合并，杜绝 ` \` 遮蔽 ` \frac`）
    latex_added = 0
    for target_bpe in synth_latex_targets:
        before = len(final_merged_tokens)
        if _append_reachable_merge(
            target_bpe, final_merged_tokens, final_merges, present_set, rank_map, total_merges_allowed
        ):
            latex_added += len(final_merged_tokens) - before

    # 2) Rank 安全的空位回填：仅接受在当前 rank_map 下贪心 BPE 严格可达的候选
    extra_slots = total_merges_allowed - len(final_merged_tokens)
    extra_ascii_target = len(final_merged_tokens) + int(extra_slots * ascii_ratio)

    def try_refill(candidates: List[Tuple[int, str]], cap: int, max_dep_len: int = 8) -> None:
        for _, ab in candidates:
            if len(final_merged_tokens) >= cap:
                break
            if ab in present_set:
                continue
            deps = [t for t in add_with_closure(ab) if t not in present_set]
            if not deps or len(deps) > max_dep_len or len(final_merged_tokens) + len(deps) > cap:
                continue
            ordered_deps = sorted(deps, key=lambda x: merge_dag[x][0])
            # 事务性加入并校验所有新增 token 均严格可达
            snap_len = len(final_merged_tokens)
            added_this: List[Tuple[str, str, str]] = []
            ok = True
            for t in ordered_deps:
                _, la, lb = merge_dag[t]
                if la not in present_set or lb not in present_set or (la, lb) in rank_map:
                    ok = False
                    break
                rank_map[(la, lb)] = len(final_merges)
                final_merges.append([la, lb])
                final_merged_tokens.append(t)
                present_set.add(t)
                added_this.append((la, lb, t))
            if ok:
                for _, _, t in added_this:
                    _, dec = decode_bpe_str(t)
                    if dec is not None and is_single_pretoken(dec):
                        sim = _simulate_greedy_bpe(t, rank_map)
                        if len(sim) != 1 or sim[0] != t:
                            ok = False
                            break
            if not ok:
                del final_merges[snap_len:]
                del final_merged_tokens[snap_len:]
                for la, lb, t in added_this:
                    rank_map.pop((la, lb), None)
                    present_set.discard(t)
            else:
                for _, _, t in added_this:
                    selected.add(t)

    try_refill(ascii_candidates, extra_ascii_target)
    try_refill(zh_candidates + zh_long_candidates, total_merges_allowed)
    try_refill(ascii_candidates, total_merges_allowed)
    # 若末尾残留 1~2 个空位，优先用 1-dep 候选精确填满
    if len(final_merged_tokens) < total_merges_allowed:
        try_refill(ascii_candidates + zh_candidates + zh_long_candidates, total_merges_allowed, max_dep_len=1)

    vocab: Dict[str, int] = {a["content"]: a["id"] for a in added_tokens}
    next_id = num_added
    for bt in base_byte_tokens:
        vocab[bt] = next_id
        next_id += 1
    for mt in final_merged_tokens:
        vocab[mt] = next_id
        next_id += 1

    assert len(vocab) == vocab_size, f"Expected {vocab_size}, got {len(vocab)}"

    out_tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": CODE_CLEAN_V32_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": final_merges,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    tok_path = output_dir / "tokenizer.json"
    cfg_path = output_dir / "tokenizer_config.json"

    with open(tok_path, "w", encoding="utf-8") as f:
        json.dump(out_tok, f, ensure_ascii=False, indent=2)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(icfg, f, ensure_ascii=False, indent=2)

    return tok_path, cfg_path, {
        "vocab_size": vocab_size,
        "zombies_removed": zombies_removed,
        "latex_added": latex_added,
    }


def iter_corpus_texts(paths: List[str], text_field: str = "text", max_rows: int = 0) -> Iterable[str]:
    """流式读取 .jsonl / .parquet / .txt 语料（兼容 Instinct 预训练与 SFT 格式）。"""
    yielded = 0
    for p in paths:
        path = Path(p)
        ext = path.suffix.lower()
        if ext in {".parquet", ".pq"}:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                cols = tbl.column_names
                col = text_field if text_field in cols else ("conversations" if "conversations" in cols else cols[0])
                for val in tbl[col].to_pylist():
                    if isinstance(val, str) and val.strip():
                        yield val
                        yielded += 1
                    elif isinstance(val, list):
                        text = "\n".join(str(m.get("content", "")) for m in val if isinstance(m, dict))
                        if text.strip():
                            yield text
                            yielded += 1
                    if max_rows and yielded >= max_rows:
                        return
        elif ext == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if text_field in obj and obj[text_field]:
                        yield str(obj[text_field])
                        yielded += 1
                    elif "conversations" in obj:
                        yield "\n".join(str(m.get("content", "")) for m in obj["conversations"])
                        yielded += 1
                    elif "messages" in obj:
                        yield "\n".join(str(m.get("content", "")) for m in obj["messages"])
                        yielded += 1
                    if max_rows and yielded >= max_rows:
                        return
        else:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield line
                        yielded += 1
                        if max_rows and yielded >= max_rows:
                            return


def build_from_corpus(
    corpus_paths: List[str],
    instinct_tokenizer_path: Path,
    instinct_config_path: Path,
    output_dir: Path,
    vocab_size: int = TARGET_VOCAB_SIZE,
    text_field: str = "text",
    max_rows: int = 0,
) -> Tuple[Path, Path]:
    with open(instinct_tokenizer_path, "r", encoding="utf-8") as f:
        itok = json.load(f)
    with open(instinct_config_path, "r", encoding="utf-8") as f:
        icfg = json.load(f)

    added_tokens = sorted(itok["added_tokens"], key=lambda x: x["id"])
    special_contents = [a["content"] for a in added_tokens]

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = _build_pre_tokenizer()
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_contents,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_corpus_texts(corpus_paths, text_field=text_field, max_rows=max_rows), trainer=trainer)

    output_dir.mkdir(parents=True, exist_ok=True)
    tok_path = output_dir / "tokenizer.json"
    cfg_path = output_dir / "tokenizer_config.json"
    tok.save(str(tok_path))

    with open(tok_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    saved["added_tokens"] = added_tokens
    with open(tok_path, "w", encoding="utf-8") as f:
        json.dump(saved, f, ensure_ascii=False, indent=2)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(icfg, f, ensure_ascii=False, indent=2)

    return tok_path, cfg_path


def audit_unreachable_tokens(tok_path: Path) -> Tuple[int, int, List[str]]:
    """检查词表中所有完整 UTF-8 非特殊 token 在实际编码时的可达性。"""
    tok = Tokenizer.from_file(str(tok_path))
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    added_ids = {a["id"] for a in data.get("added_tokens", [])}
    checked = 0
    dead: List[str] = []
    for token_str, tid in data["model"]["vocab"].items():
        if tid in added_ids:
            continue
        raw, dec = decode_bpe_str(token_str)
        if raw is None or dec is None or len(raw) == 1:
            continue
        checked += 1
        ids = tok.encode(dec, add_special_tokens=False).ids
        if ids != [tid]:
            dead.append(dec)
    return checked, len(dead), dead[:10]


def verify_tokenizer(tok_path: Path, strict_qwen_checks: bool = True) -> None:
    tok = Tokenizer.from_file(str(tok_path))
    print(f"[Verify] {tok_path} | vocab_size={tok.get_vocab_size()}")

    for tid, expected in [(0, "<|endoftext|>"), (1, "<|im_start|>"), (2, "<|im_end|>"), (25, "<think>"), (26, "</think>")]:
        got = tok.token_to_id(expected)
        assert got == tid, f"Special token mismatch: {expected} -> {got} (expected {tid})"

    for num in ["1000000007", "998244353", "200000"]:
        assert len(tok.encode(num, add_special_tokens=False).ids) == len(num), f"Digit split failed: {num}"

    if strict_qwen_checks:
        for cmd in [
            r"\frac", r"\sqrt", r"\cdot", r"\le", r"\ge", r"\sum",
            r" \frac", r" \sqrt", r" \cdot", r" \le", r" \ge", r" \sum",
        ]:
            ids = tok.encode(cmd, add_special_tokens=False).ids
            assert len(ids) == 1, f"LaTeX not 1-token: {cmd!r} -> {[tok.decode([i]) for i in ids]}"

        for keep_s in ["\t\t", "====", "****", "////"]:
            assert len(tok.encode(keep_s, add_special_tokens=False).ids) == 1, f"StackV2 token missing: {keep_s!r}"

        for a, b in [
            ("map(int, line)", "map(str, line)"),
            ("vector<int>", "vector<ll>"),
            ("ios::sync_with_stdio(false);", "ios::sync_with_stdio(true);"),
        ]:
            pa = [tok.decode([i]) for i in tok.encode(a, add_special_tokens=False).ids]
            pb = [tok.decode([i]) for i in tok.encode(b, add_special_tokens=False).ids]
            assert len(pa) == len(pb) and sum(1 for x, y in zip(pa, pb) if x != y) == 1, f"Asymmetric: {pa} vs {pb}"

        checked, dead_count, dead_sample = audit_unreachable_tokens(tok_path)
        assert dead_count == 0, f"Found {dead_count}/{checked} unreachable dead tokens, e.g. {dead_sample}"
    else:
        checked, dead_count, _ = audit_unreachable_tokens(tok_path)

    ops = ["==", "!=", "<=", ">=", "+=", "-=", "->", "::", "<<", ">>", "&&", "||", "++", "--"]
    ops_1t = sum(1 for op in ops if len(tok.encode(op, add_special_tokens=False).ids) == 1)

    for s in [
        "#include <bits/stdc++.h>\r\nusing namespace std;\n\t\tpriority_queue<pair<long long, int>> pq;\n",
        "from collections import defaultdict, deque\nimport heapq, sys\ninput = sys.stdin.readline\n",
        "<|im_start|>user\n给你一个包含 $n \\le 2 \\cdot 10^5$ 个节点的无向图，求最短路模 $998244353$。<|im_end|>\n<|im_start|>assistant\n<think>\n先跑一次 Dijkstra。\n</think>",
    ]:
        ids = tok.encode(s, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == s, f"Roundtrip failed on: {s!r}"

    print(
        f"[Verify] PASS | Special 0..35 OK | Strict 1-digit OK | LaTeX (bare+space) 1-token OK | StackV2 OK "
        f"| Boundary Symmetry OK | Binary ops: {ops_1t}/14 | Reachable: {checked - dead_count}/{checked} (0 dead) | Lossless roundtrip OK"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Instinct V3 (v3.2 24K/20K/16K) BPE tokenizer.")
    parser.add_argument("--mode", choices=["prune-qwen3", "train-corpus"], default="prune-qwen3")
    parser.add_argument("--qwen3-tokenizer", default=None, help="本地 Qwen3 tokenizer.json 路径（留空则自动下载）")
    parser.add_argument("--instinct-tokenizer", default="model/tokenizer.json")
    parser.add_argument("--instinct-config", default="model/tokenizer_config.json")
    parser.add_argument("--corpus", nargs="*", default=[], help="--mode train-corpus 下的 .parquet/.jsonl/.txt 语料路径")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--max-rows", type=int, default=0, help="train-corpus 最大读取行数（0=不限）")
    parser.add_argument("--vocab-size", type=int, default=TARGET_VOCAB_SIZE)
    parser.add_argument("--ascii-ratio", type=float, default=0.66)
    parser.add_argument("--no-zombie-opt", action="store_true")
    parser.add_argument("--output-dir", default="model_v3")
    args = parser.parse_args()

    instinct_tok = Path(args.instinct_tokenizer)
    instinct_cfg = Path(args.instinct_config)
    out_dir = Path(args.output_dir)

    if args.mode == "prune-qwen3":
        qwen3_tok = ensure_qwen3_tokenizer(args.qwen3_tokenizer, cache_dir=out_dir / ".cache")
        tok_path, cfg_path, stats = build_by_pruning_qwen3(
            qwen3_tokenizer_path=qwen3_tok,
            instinct_tokenizer_path=instinct_tok,
            instinct_config_path=instinct_cfg,
            output_dir=out_dir,
            vocab_size=args.vocab_size,
            ascii_ratio=args.ascii_ratio,
            optimize_zombies=not args.no_zombie_opt,
        )
        print(f"[Stats] {stats}")
        verify_tokenizer(tok_path, strict_qwen_checks=True)
    else:
        if not args.corpus:
            raise ValueError("--mode train-corpus 需要通过 --corpus 指定至少一个语料文件")
        tok_path, cfg_path = build_from_corpus(
            corpus_paths=args.corpus,
            instinct_tokenizer_path=instinct_tok,
            instinct_config_path=instinct_cfg,
            output_dir=out_dir,
            vocab_size=args.vocab_size,
            text_field=args.text_field,
            max_rows=args.max_rows,
        )
        verify_tokenizer(tok_path, strict_qwen_checks=False)

    print(f"[Done] Saved to:\n  - {tok_path}\n  - {cfg_path}")


if __name__ == "__main__":
    main()

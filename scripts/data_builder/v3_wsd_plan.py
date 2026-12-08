#!/usr/bin/env python3
"""Generate deterministic V3 WSD source & shard plans with immutable 40B Stable and scalable 16K Decay.

By default this writes a **versioned** plan (``dataset/v3_wsd_50b/plan_decay_16k_v2.json``)
targeting **12B tokens** and **16,384 max tokens** for Decay while keeping the existing
40B Stable plan (``dataset/v3_wsd_50b/plan.json``) strictly immutable and shard-disjoint.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "dataset/v3_wsd_50b"
DEFAULT_CATALOG_PATH = WORK / "catalog_decay_16k_v2.json"
LEGACY_CATALOG_PATH = WORK / "catalog.json"
LEGACY_PLAN_PATH = WORK / "plan.json"
DEFAULT_VERSION_PREFIX = "pretrain_v3_wsd_decay_16k_v2"
DEFAULT_PLAN_PATH = WORK / "plan_decay_16k_v2.json"
SEED = 20261128
STABLE_TARGET_TOKENS = 40_000_000_000
STABLE_MAX_TOKENS = 4096
DEFAULT_DECAY_TOKENS = 12_000_000_000
DEFAULT_DECAY_MAX_TOKENS = 16384

# ── Stage 1: Warmup + Stable (40,000,000,000 V3 tokens — IMMUTABLE) ──────────
STABLE_COMPONENTS: list[dict] = [
    # UltraData-Code L2: 12.0B (30% of Stable; s1:l2:py placed last as safe overflow sink)
    {"id": "s1:l2:cpp",  "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:cpp",  "lang": "cpp",  "quota": 4_560_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:java", "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:java", "lang": "java", "quota":   960_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:js",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:js",   "lang": "js",   "quota":   600_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:rs",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:rs",   "lang": "rs",   "quota":   480_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:go",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:go",   "lang": "go",   "quota":   360_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:cs",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:cs",   "lang": "cs",   "quota":   240_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:php",  "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:php",  "lang": "php",  "quota":   120_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:sh",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:sh",   "lang": "sh",   "quota":    60_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:rb",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:rb",   "lang": "rb",   "quota":    60_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s1:l2:py"},
    {"id": "s1:l2:py",   "stage": "stable", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:py",   "lang": "py",   "quota": 4_560_000_000, "min_tokens": 64,  "min_quality": 3.0, "license": "upstream-repo; UltraData Apache-2.0"},
    # StackV2-Edu-Filtered: 8.0B (20% of Stable)
    {"id": "s1:stackv2", "stage": "stable", "domain": "code_stackv2", "adapter": "stackv2_edu", "source": "stackv2_edu", "lang": "multi", "quota": 8_000_000_000, "min_tokens": 64, "min_quality": 3.0, "license": "per-file open license"},
    # Competitive Coding Base: 1.0B (2.5% of Stable)
    {"id": "s1:comp:kodcode", "stage": "stable", "domain": "code_comp", "adapter": "kodcode_v1",          "source": "kodcode_v1",          "lang": "py",    "quota":   300_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "Apache-2.0", "overflow_to": "s1:comp:ocr2"},
    {"id": "s1:comp:ocr2",    "stage": "stable", "domain": "code_comp", "adapter": "opencodereasoning_2", "source": "opencodereasoning_2", "lang": "multi", "quota":   700_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0", "overflow_to": "s1:l3:py"},
    # UltraData-Code L3: 7.0B (17.5% of Stable)
    {"id": "s1:l3:cpp",  "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:cpp",  "lang": "cpp",  "quota": 2_660_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:java", "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:java", "lang": "java", "quota":   560_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:js",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:js",   "lang": "js",   "quota":   350_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:rs",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:rs",   "lang": "rs",   "quota":   280_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:go",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:go",   "lang": "go",   "quota":   210_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:cs",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:cs",   "lang": "cs",   "quota":   140_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:php",  "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:php",  "lang": "php",  "quota":    70_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:sh",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:sh",   "lang": "sh",   "quota":    35_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:rb",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:rb",   "lang": "rb",   "quota":    35_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s1:l3:py",   "stage": "stable", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:py",   "lang": "py",   "quota": 2_660_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    # Math & Formal Reasoning: 5.6B (14.0% of Stable)
    {"id": "s1:math:finemath4",    "stage": "stable", "domain": "math", "adapter": "finemath", "source": "finemath_4plus",     "lang": "en", "quota": 2_400_000_000, "min_tokens": 64, "min_quality": 4.0, "license": "ODC-By-1.0", "overflow_to": "s1:math:megamath_web"},
    {"id": "s1:math:megamath_web", "stage": "stable", "domain": "math", "adapter": "megamath", "source": "megamath_web_pro",   "lang": "en", "quota": 2_000_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "ODC-By-1.0"},
    {"id": "s1:math:megamath_tc",  "stage": "stable", "domain": "math", "adapter": "megamath", "source": "megamath_text_code", "lang": "en", "quota": 1_200_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "ODC-By-1.0"},
    # Natural Language EN + ZH Edu: 6.4B (16.0% of Stable)
    {"id": "s1:nat:en", "stage": "stable", "domain": "natural_en", "adapter": "fineweb_en", "source": "fineweb_edu_en",      "lang": "en", "quota": 4_400_000_000, "min_tokens": 64, "min_quality": 4.0, "license": "ODC-By-1.0"},
    {"id": "s1:nat:zh", "stage": "stable", "domain": "natural_zh", "adapter": "fineweb_zh", "source": "chinese_fineweb_edu", "lang": "zh", "quota": 2_000_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "Apache-2.0"},
]

# Legacy 10B Decay effective weights (used ONLY when --base-plan is absent so Stable shard
# splits stay bit-identical to the original 40B/10B partition regardless of --decay-tokens).
LEGACY_DECAY_REF_EFFECTIVE_WEIGHT: dict[str, float] = {
    "ultradata_l3:py": 2_025_000_000.0,
    "ultradata_l3:cpp": 2_025_000_000.0,
    "ultradata_l3:java": 180_000_000.0,
    "ultradata_l3:rs": 135_000_000.0,
    "ultradata_l3:go": 90_000_000.0,
    "ultradata_l3:js": 45_000_000.0,
    "opencodereasoning_2": 1_200_000_000.0,
    "finemath_4plus": 750_000_000.0,
    "ultradata_l2:cpp": 450_000_000.0 * 2.0,
    "ultradata_l2:rs": 50_000_000.0 * 2.0,
    "ultradata_l2:java": 50_000_000.0 * 2.0,
    "ultradata_l2:py": 450_000_000.0 * 2.0,
    "fineweb_edu_en": 650_000_000.0,
    "chinese_fineweb_edu": 350_000_000.0,
}

# ── Stage 2: 16K LCB v6-Specialized Decay Mixture (proportional weights, exact sum = 1.0) ─
# 35% UltraData-Code-L3 (Py 65% = 22.75%, C++ 35% = 12.25%)
# 35% Competitive Coding Long-CoT (rStar-Coder 15%, OCR2 10%, OCR1 5%, cf_cots 5%)
# 20% Competition Math & Formal Reasoning (UltraData-Math-L3 8%, finemath4 6%, megamath_qa 6%)
# 10% Bilingual General Replay (EN 6.5%, ZH 3.5%)
DECAY_SPECS_V2: list[dict] = [
    # High-Purity Structured Algorithmic Code (35%)
    {"id": "s2:l3:py",  "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:py",  "lang": "py",  "weight_bps": 2275, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s2:l3:cpp", "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:cpp", "lang": "cpp", "weight_bps": 1225, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    # Competitive Coding Long-CoT (35%; overflow chain cf_cots -> rstar -> ocr2 -> ocr1)
    {"id": "s2:comp:cf_cots", "stage": "decay", "domain": "code_comp", "adapter": "codeforces_cots",     "source": "codeforces_cots_decontam", "lang": "multi", "weight_bps":  500, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0", "overflow_to": "s2:comp:rstar"},
    {"id": "s2:comp:rstar",   "stage": "decay", "domain": "code_comp", "adapter": "rstar_coder",         "source": "rstar_coder",              "lang": "multi", "weight_bps": 1500, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0", "overflow_to": "s2:comp:ocr2"},
    {"id": "s2:comp:ocr2",    "stage": "decay", "domain": "code_comp", "adapter": "opencodereasoning_2", "source": "opencodereasoning_2",      "lang": "multi", "weight_bps": 1000, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0", "overflow_to": "s2:comp:ocr1"},
    {"id": "s2:comp:ocr1",    "stage": "decay", "domain": "code_comp", "adapter": "opencodereasoning",   "source": "opencodereasoning",        "lang": "py",    "weight_bps":  500, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0"},
    # Competition Math & Formal Reasoning (20%; overflow chain finemath4 -> megamath_qa -> ultradata_l3)
    {"id": "s2:math:finemath4",    "stage": "decay", "domain": "math", "adapter": "finemath",          "source": "finemath_4plus",    "lang": "en", "weight_bps": 600, "min_tokens": 64, "min_quality": 4.0, "license": "ODC-By-1.0", "overflow_to": "s2:math:megamath_qa"},
    {"id": "s2:math:megamath_qa",  "stage": "decay", "domain": "math", "adapter": "megamath",          "source": "megamath_qa",       "lang": "en", "weight_bps": 600, "min_tokens": 64, "min_quality": 0.0, "license": "ODC-By-1.0", "overflow_to": "s2:math:ultradata_l3"},
    {"id": "s2:math:ultradata_l3", "stage": "decay", "domain": "math", "adapter": "ultradata_math_l3", "source": "ultradata_math_l3", "lang": "en", "weight_bps": 800, "min_tokens": 64, "min_quality": 0.0, "license": "Apache-2.0"},
    # Bilingual General Replay (10%)
    {"id": "s2:nat:en", "stage": "decay", "domain": "natural_en", "adapter": "fineweb_en", "source": "fineweb_edu_en",      "lang": "en", "weight_bps": 650, "min_tokens": 64, "min_quality": 4.0, "license": "ODC-By-1.0"},
    {"id": "s2:nat:zh", "stage": "decay", "domain": "natural_zh", "adapter": "fineweb_zh", "source": "chinese_fineweb_edu", "lang": "zh", "weight_bps": 350, "min_tokens": 64, "min_quality": 0.0, "license": "Apache-2.0"},
]

assert sum(c["weight_bps"] for c in DECAY_SPECS_V2) == 10_000, "Decay weights must sum to 10,000 bps (100%)"


def parse_token_count(raw: str | int) -> int:
    """Parse an integer token budget or human suffix such as ``12B``, ``15.5B``, ``500M``."""
    if isinstance(raw, int):
        val = raw
    else:
        s = str(raw).strip().replace("_", "").replace(",", "")
        m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([kKmMbBtT]?)", s)
        if not m:
            raise ValueError(f"Invalid token count {raw!r}; expected integer or suffix K/M/B/T (e.g. 12B, 20B)")
        num = float(m.group(1))
        mult = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000, "t": 1_000_000_000_000}[m.group(2).lower()]
        val = int(round(num * mult))
    if val <= 0:
        raise ValueError(f"Token count must be positive, got {val}")
    return val


def allocate_proportional_quotas(specs: list[dict], total_tokens: int) -> list[int]:
    """Allocate exact integer token quotas summing to ``total_tokens`` via largest remainder."""
    total_bps = sum(int(s["weight_bps"]) for s in specs)
    if total_bps <= 0:
        raise ValueError("weight_bps sum must be positive")
    floors = [(total_tokens * int(s["weight_bps"])) // total_bps for s in specs]
    remainders = [((total_tokens * int(s["weight_bps"])) % total_bps, -i) for i, s in enumerate(specs)]
    rem = total_tokens - sum(floors)
    for _, neg_i in sorted(remainders, reverse=True)[:rem]:
        floors[-neg_i] += 1
    assert sum(floors) == total_tokens
    return floors


def deterministic_shuffle(files: list[dict], salt: str, seed: int = SEED) -> list[dict]:
    return sorted(
        files,
        key=lambda f: hashlib.sha256(f"{seed}:{salt}:{f['path']}".encode("utf-8")).digest(),
    )


def _legacy_stable_shard_count(source_key: str, n_files: int, s1_quota: int) -> int:
    """Reproduce the original 40B/10B rounding split for a Stable component."""
    s2_ref_w = LEGACY_DECAY_REF_EFFECTIVE_WEIGHT.get(source_key)
    if s2_ref_w is None:
        return n_files
    weights = [float(s1_quota), float(s2_ref_w)]
    total_w = sum(weights)
    counts = [max(1, round(n_files * (w / total_w))) for w in weights]
    while sum(counts) > n_files:
        idx = max(range(len(counts)), key=lambda i: counts[i])
        counts[idx] -= 1
    while sum(counts) < n_files:
        idx = 0 if s1_quota >= s2_ref_w else 1
        counts[idx] += 1
    return counts[0]


def _filter_source_files(source_key: str, files: list[dict]) -> list[dict]:
    # Safety guard: even if loaded from an older catalog containing split_1, never schedule
    # unhydrated OpenCodeReasoning split_1 shards (input == "-", no dataset row index).
    if source_key == "opencodereasoning":
        return [f for f in files if not f["path"].startswith("split_1/")]
    return list(files)


def _derive_version_tag(version_prefix: str) -> str:
    tag = version_prefix
    if tag.startswith("pretrain_v3_wsd_"):
        tag = tag[len("pretrain_v3_wsd_"):]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", tag).strip("_") or "decay_v2"


def _strip_shard_suffix(name: str) -> str:
    for suf in (".parquet", ".jsonl.zst", ".jsonl.gz", ".json.gz", ".jsonl"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _shard_clean_stem(upstream_path: str) -> str:
    """Mirror `build_v3_wsd_50b.shard_clean_stem` without importing the full orchestrator."""
    norm = upstream_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p and p != "."]
    if len(parts) <= 1:
        local = parts[0] if parts else "shard"
    else:
        digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
        parent = re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(parts[:-1])).strip("_")
        if len(parent) > 48:
            parent = parent[-48:]
        local = f"{parent}__{digest}__{parts[-1]}"
    return _strip_shard_suffix(local)


def _load_consumed_stable_paths(manifest_path: Path, stable_components: list[dict]) -> dict[str, set[str]]:
    """Map source_key -> upstream shard paths actually consumed in assemble_stable.manifest.json."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    cid_to_comp = {c["id"]: c for c in stable_components}
    consumed: dict[str, set[str]] = {}
    for entry in man.get("components", []):
        cid = entry.get("component_id")
        comp = cid_to_comp.get(cid)
        if not comp:
            continue
        src = comp["source"]
        stems_used: set[str] = set()
        for zp in entry.get("shard_zsts", []):
            name = Path(zp).name
            if name.endswith(".jsonl.zst"):
                stems_used.add(name[: -len(".jsonl.zst")])
        # Keep legacy flat basename matching only for manifests whose stems omit `__` disambiguation.
        flat_stems = {st for st in stems_used if "__" not in st}
        for sh in comp.get("shards", []):
            sh_path = sh["path"]
            full_stem = _shard_clean_stem(sh_path)
            sh_base = _strip_shard_suffix(Path(sh_path).name)
            if full_stem in stems_used or sh_base in flat_stems:
                consumed.setdefault(src, set()).add(sh_path)
    return consumed


def build_plan(
    catalog: dict,
    *,
    decay_tokens: int = DEFAULT_DECAY_TOKENS,
    decay_max_tokens: int = DEFAULT_DECAY_MAX_TOKENS,
    version_prefix: str = DEFAULT_VERSION_PREFIX,
    base_plan: dict | None = None,
    consumed_stable_manifest: Path | None = None,
    seed: int = SEED,
) -> dict:
    """Build a versioned plan preserving Stable 40B bit-identically and disjointly from Decay."""
    if decay_tokens <= 0:
        raise ValueError(f"decay_tokens must be positive, got {decay_tokens}")
    if decay_max_tokens < 256:
        raise ValueError(f"decay_max_tokens must be >= 256, got {decay_max_tokens}")

    s1_total = sum(int(c["quota"]) for c in STABLE_COMPONENTS)
    assert s1_total == STABLE_TARGET_TOKENS, f"Stable total mismatch: {s1_total}"

    # 1. Freeze Stable 40B components verbatim from base_plan when provided, or via
    #    the legacy 40B:10B reference split (completely independent of decay_tokens).
    if base_plan is not None:
        stable_entries = [copy.deepcopy(c) for c in base_plan["components"] if c["stage"] == "stable"]
        base_s1_total = sum(int(c["quota"]) for c in stable_entries)
        if base_s1_total != STABLE_TARGET_TOKENS:
            raise ValueError(f"Base plan stable total {base_s1_total} != {STABLE_TARGET_TOKENS}")
        stable_stage_cfg = copy.deepcopy(base_plan["stages"]["stable"])
        stable_stage_cfg["max_tokens"] = int(stable_stage_cfg.get("max_tokens", STABLE_MAX_TOKENS))
    else:
        stable_entries = []
        for comp in STABLE_COMPONENTS:
            src_key = comp["source"]
            src_info = catalog["sources"][src_key]
            shuffled = deterministic_shuffle(src_info["files"], src_key, seed=seed)
            n_keep = _legacy_stable_shard_count(src_key, len(shuffled), int(comp["quota"]))
            entry = dict(comp)
            entry["repo"] = src_info["repo"]
            entry["revision"] = src_info["revision"]
            entry["shards"] = shuffled[:n_keep]
            stable_entries.append(entry)
        stable_stage_cfg = {
            "target_tokens": s1_total,
            "max_tokens": STABLE_MAX_TOKENS,
            "output_jsonl": "dataset/v3_wsd_50b/staging/pretrain_v3_wsd_stable_40b.jsonl",
            "output_parquet": "dataset/pretrain_v3_wsd_stable_40b.parquet",
            "shuffle_seed": seed + 101,
        }

    # Map reserved Stable shard paths per source (strictly disjoint guarantee).
    if consumed_stable_manifest is not None:
        reserved_by_source = _load_consumed_stable_paths(consumed_stable_manifest, stable_entries)
        partition_mode = "disjoint_from_stable_consumed_manifest"
    else:
        reserved_by_source = {}
        for comp in stable_entries:
            reserved_by_source.setdefault(comp["source"], set()).update(s["path"] for s in comp["shards"])
        partition_mode = "disjoint_from_stable_plan"

    # Also track repo-level reserved paths to guard against two source keys covering the same file.
    reserved_by_repo: dict[str, set[str]] = {}
    for comp in stable_entries:
        if consumed_stable_manifest is not None:
            paths = reserved_by_source.get(comp["source"], set())
        else:
            paths = {s["path"] for s in comp["shards"]}
        reserved_by_repo.setdefault(comp["repo"], set()).update(paths)

    # 2. Build scaled Decay components from strictly disjoint remaining shards.
    quotas = allocate_proportional_quotas(DECAY_SPECS_V2, decay_tokens)
    decay_entries: list[dict] = []
    for spec, quota in zip(DECAY_SPECS_V2, quotas):
        src_key = spec["source"]
        if src_key not in catalog["sources"] or catalog["sources"][src_key] is None:
            raise KeyError(
                f"Catalog is missing required Decay source {src_key!r}. "
                f"Run v3_wsd_catalog.py --merge-from dataset/v3_wsd_50b/catalog.json "
                f"--only rstar_coder,ultradata_math_l3 -o {DEFAULT_CATALOG_PATH}"
            )
        src_info = catalog["sources"][src_key]
        repo = src_info["repo"]
        eligible = _filter_source_files(src_key, src_info["files"])
        shuffled = deterministic_shuffle(eligible, src_key, seed=seed)
        reserved = reserved_by_source.get(src_key, set()) | reserved_by_repo.get(repo, set())
        free_shards = [f for f in shuffled if f["path"] not in reserved]
        if not free_shards:
            raise ValueError(
                f"No free shards left for Decay component {spec['id']!r} (source={src_key!r}) "
                f"after excluding {len(reserved)} Stable shards."
            )
        entry = {k: v for k, v in spec.items() if k != "weight_bps"}
        entry["weight"] = round(spec["weight_bps"] / 10_000.0, 6)
        entry["weight_bps"] = int(spec["weight_bps"])
        entry["quota"] = int(quota)
        entry["max_tokens"] = int(decay_max_tokens)
        entry["repo"] = repo
        entry["revision"] = src_info["revision"]
        entry["shards"] = free_shards
        decay_entries.append(entry)

    # 3. Final disjointness assertion across every repo shared by Stable and Decay.
    for dcomp in decay_entries:
        overlap = {s["path"] for s in dcomp["shards"]} & reserved_by_repo.get(dcomp["repo"], set())
        if overlap:
            raise AssertionError(
                f"Shard overlap detected between Stable and {dcomp['id']} on {dcomp['repo']}: {len(overlap)} file(s)"
            )

    tag = _derive_version_tag(version_prefix)
    decay_work_rel = f"dataset/v3_wsd_50b/{tag}"
    decay_stage_cfg = {
        "target_tokens": int(decay_tokens),
        "max_tokens": int(decay_max_tokens),
        "version_prefix": version_prefix,
        "work_dir": decay_work_rel,
        "raw_dir": f"{decay_work_rel}/raw",
        "clean_dir": f"{decay_work_rel}/clean",
        "staging_dir": f"{decay_work_rel}/staging",
        "output_jsonl": f"{decay_work_rel}/staging/{version_prefix}.jsonl",
        "output_parquet": f"dataset/{version_prefix}.parquet",
        "summary_json": f"dataset/{version_prefix}.summary.json",
        "shuffle_seed": seed + 202,
    }

    plan = {
        "name": f"instinct_v3_wsd_{tag}",
        "schema_version": 2,
        "tokenizer_path": "model_v3/tokenizer.json",
        "holdouts_path": "dataset/v3_wsd_50b/holdouts_v3.jsonl",
        # Per-stage limits decouple 4K Stable from 16K Decay; top-level kept for legacy tools.
        "max_tokens": STABLE_MAX_TOKENS,
        "max_tokens_by_stage": {
            "stable": STABLE_MAX_TOKENS,
            "decay": int(decay_max_tokens),
        },
        "partition_mode": partition_mode,
        "seed": seed,
        "endpoint": catalog.get("endpoint", "https://hf-mirror.com"),
        "stages": {
            "stable": stable_stage_cfg,
            "decay": decay_stage_cfg,
        },
        "components": stable_entries + decay_entries,
    }
    return plan


def verify_stable_identical(new_plan: dict, legacy_plan: dict) -> None:
    """Assert that every Stable 40B component & shard list matches ``legacy_plan`` verbatim."""
    new_s1 = [c for c in new_plan["components"] if c["stage"] == "stable"]
    old_s1 = [c for c in legacy_plan["components"] if c["stage"] == "stable"]
    if new_s1 != old_s1:
        raise AssertionError("Stable 40B components diverged from base plan!")
    for k in ("target_tokens", "output_jsonl", "output_parquet", "shuffle_seed"):
        if new_plan["stages"]["stable"][k] != legacy_plan["stages"]["stable"][k]:
            raise AssertionError(f"Stable stage field {k!r} diverged from base plan!")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG_PATH,
        help="Input catalog JSON (default: dataset/v3_wsd_50b/catalog_decay_16k_v2.json)",
    )
    p.add_argument(
        "--base-plan",
        type=Path,
        default=LEGACY_PLAN_PATH,
        help="Existing 40B Stable plan JSON to freeze verbatim (default: dataset/v3_wsd_50b/plan.json)",
    )
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_PLAN_PATH,
        help="Versioned output plan path (never overwrites plan.json unless explicitly forced)",
    )
    p.add_argument(
        "--version-prefix",
        default=DEFAULT_VERSION_PREFIX,
        help="Versioned artifact prefix for Decay outputs (default: pretrain_v3_wsd_decay_16k_v2)",
    )
    p.add_argument(
        "--decay-tokens",
        default="12B",
        help="Target Decay token budget, e.g. 10B, 12B, 15B, 20B or raw integer (default: 12B; no 10B cap)",
    )
    p.add_argument(
        "--decay-max-tokens",
        type=int,
        default=DEFAULT_DECAY_MAX_TOKENS,
        help="Per-document whole-record max token limit for Decay (default: 16384; Stable stays 4096)",
    )
    p.add_argument(
        "--exclude-stable-manifest",
        type=Path,
        default=None,
        help="Optional assemble_stable.manifest.json to free unconsumed Stable pool shards for very large Decay runs",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print scaled quotas and verify Stable immutability/disjointness without writing the plan file",
    )
    args = p.parse_args()

    if not args.dry_run and args.output.resolve() == LEGACY_PLAN_PATH.resolve():
        raise ValueError(
            f"Refusing to overwrite immutable legacy plan {LEGACY_PLAN_PATH}; pass a versioned --output path."
        )

    cat_path = args.catalog
    if not cat_path.exists():
        raise FileNotFoundError(f"Catalog not found: {cat_path}")
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))

    base_plan = None
    if args.base_plan and args.base_plan.exists():
        base_plan = json.loads(args.base_plan.read_text(encoding="utf-8"))

    decay_tokens = parse_token_count(args.decay_tokens)
    plan = build_plan(
        catalog,
        decay_tokens=decay_tokens,
        decay_max_tokens=args.decay_max_tokens,
        version_prefix=args.version_prefix,
        base_plan=base_plan,
        consumed_stable_manifest=args.exclude_stable_manifest,
    )
    if base_plan is not None:
        verify_stable_identical(plan, base_plan)

    s1_total = plan["stages"]["stable"]["target_tokens"]
    s2_total = plan["stages"]["decay"]["target_tokens"]
    if not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.output)
        print(f"Wrote {args.output}")
    else:
        print(f"[DRY-RUN] Would write {args.output}")

    print(
        f"Plan={plan['name']} | Stable={s1_total/1e9:.2f}B (max_tokens={plan['stages']['stable']['max_tokens']}) | "
        f"Decay={s2_total/1e9:.2f}B (max_tokens={plan['stages']['decay']['max_tokens']}) | "
        f"mode={plan['partition_mode']}"
    )
    dom_tot: dict[str, int] = {}
    for c in plan["components"]:
        if c["stage"] != "decay":
            continue
        dom_tot[c["domain"]] = dom_tot.get(c["domain"], 0) + int(c["quota"])
        gb = sum(int(s.get("size", 0)) for s in c["shards"]) / 1e9
        ov = f" -> {c['overflow_to']}" if c.get("overflow_to") else ""
        print(
            f"  {c['id']:22s} | {c['weight_bps']/100:5.2f}% | quota={c['quota']/1e9:6.3f}B | "
            f"pool={len(c['shards']):3d} shards ({gb:6.2f} GB) | adapter={c['adapter']}{ov}"
        )
    print("  Domain totals:", {k: f"{v/1e9:.3f}B ({v/s2_total*100:.2f}%)" for k, v in dom_tot.items()})
    if base_plan is not None:
        print("  Verified: Stable 40B components & shards are 100% bit-identical to base plan; 0 shard overlap.")


if __name__ == "__main__":
    main()

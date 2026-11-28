#!/usr/bin/env python3
"""Generate the exact, deterministic 50B V3 WSD source & shard plan (40B Stable + 10B Decay)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "dataset/v3_wsd_50b"
CATALOG_PATH = WORK / "catalog.json"
PLAN_PATH = WORK / "plan.json"
SEED = 20261128

# Exact 50,000,000,000 V3-token quotas (40B Stable + 10B Decay)
# Approved ratio: 71.0% Code (26% L2, 23% L3, 16% StackV2, 6% CompCode/CoT)
#                 14.2% Math
#                 14.8% Natural Language (EN + ZH Edu)
COMPONENTS = [
    # ── Stage 1: Warmup + Stable (40,000,000,000 V3 tokens = 80%) ──────────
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
    # Competitive Coding Base: 1.0B (2.5% of Stable; placed before s1:l3:py as safe overflow fallback)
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

    # ── Stage 2: Decay / Annealing (10,000,000,000 V3 tokens = 20%) ────────
    # UltraData-Code L3 (Py/C++ 90%): 4.5B (45% of Decay)
    {"id": "s2:l3:py",   "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:py",   "lang": "py",   "quota": 2_025_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s2:l3:cpp",  "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:cpp",  "lang": "cpp",  "quota": 2_025_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s2:l3:java", "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:java", "lang": "java", "quota":   180_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s2:l3:rs",   "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:rs",   "lang": "rs",   "quota":   135_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s2:l3:go",   "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:go",   "lang": "go",   "quota":    90_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    {"id": "s2:l3:js",   "stage": "decay", "domain": "code_l3", "adapter": "ultradata_l3", "source": "ultradata_l3:js",   "lang": "js",   "quota":    45_000_000, "min_tokens": 128, "min_quality": 0.0, "license": "Apache-2.0"},
    # Competitive Coding Reasoning & Editorials: 2.0B (20% of Decay; cf_cots -> ocr2 -> ocr1)
    {"id": "s2:comp:cf_cots", "stage": "decay", "domain": "code_comp", "adapter": "codeforces_cots",     "source": "codeforces_cots_decontam", "lang": "multi", "quota":   300_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0", "overflow_to": "s2:comp:ocr2"},
    {"id": "s2:comp:ocr2",    "stage": "decay", "domain": "code_comp", "adapter": "opencodereasoning_2", "source": "opencodereasoning_2",      "lang": "multi", "quota": 1_200_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0", "overflow_to": "s2:comp:ocr1"},
    {"id": "s2:comp:ocr1",    "stage": "decay", "domain": "code_comp", "adapter": "opencodereasoning",   "source": "opencodereasoning",        "lang": "py",    "quota":   500_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "CC-BY-4.0"},
    # High-Grade Math Annealing: 1.5B (15% of Decay)
    {"id": "s2:math:finemath4",   "stage": "decay", "domain": "math", "adapter": "finemath", "source": "finemath_4plus", "lang": "en", "quota": 750_000_000, "min_tokens": 64, "min_quality": 4.0, "license": "ODC-By-1.0", "overflow_to": "s2:math:megamath_qa"},
    {"id": "s2:math:megamath_qa", "stage": "decay", "domain": "math", "adapter": "megamath", "source": "megamath_qa",    "lang": "en", "quota": 750_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "ODC-By-1.0"},
    # Top-Quality L2 Replay (quality_score >= 6.0): 1.0B (10% of Decay; s2:l2:py placed last as safe overflow sink)
    {"id": "s2:l2:cpp",  "stage": "decay", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:cpp",  "lang": "cpp",  "quota": 450_000_000, "min_tokens": 64, "min_quality": 6.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s2:l2:py"},
    {"id": "s2:l2:rs",   "stage": "decay", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:rs",   "lang": "rs",   "quota":  50_000_000, "min_tokens": 64, "min_quality": 6.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s2:l2:py"},
    {"id": "s2:l2:java", "stage": "decay", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:java", "lang": "java", "quota":  50_000_000, "min_tokens": 64, "min_quality": 6.0, "license": "upstream-repo; UltraData Apache-2.0", "overflow_to": "s2:l2:py"},
    {"id": "s2:l2:py",   "stage": "decay", "domain": "code_l2", "adapter": "ultradata_l2", "source": "ultradata_l2:py",   "lang": "py",   "quota": 450_000_000, "min_tokens": 64, "min_quality": 6.0, "license": "upstream-repo; UltraData Apache-2.0"},
    # Natural EN + ZH Replay: 1.0B (10% of Decay)
    {"id": "s2:nat:en", "stage": "decay", "domain": "natural_en", "adapter": "fineweb_en", "source": "fineweb_edu_en",      "lang": "en", "quota": 650_000_000, "min_tokens": 64, "min_quality": 4.0, "license": "ODC-By-1.0"},
    {"id": "s2:nat:zh", "stage": "decay", "domain": "natural_zh", "adapter": "fineweb_zh", "source": "chinese_fineweb_edu", "lang": "zh", "quota": 350_000_000, "min_tokens": 64, "min_quality": 0.0, "license": "Apache-2.0"},
]


def deterministic_shuffle(files: list[dict], salt: str) -> list[dict]:
    return sorted(
        files,
        key=lambda f: hashlib.sha256(f"{SEED}:{salt}:{f['path']}".encode("utf-8")).digest(),
    )


def main():
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    s1_total = sum(c["quota"] for c in COMPONENTS if c["stage"] == "stable")
    s2_total = sum(c["quota"] for c in COMPONENTS if c["stage"] == "decay")
    assert s1_total == 40_000_000_000, f"Stable total mismatch: {s1_total}"
    assert s2_total == 10_000_000_000, f"Decay total mismatch: {s2_total}"

    # Partition each upstream source's deterministically shuffled shards DISJOINTLY
    # across all components sharing that source (proportional to quota, min 1 shard each).
    by_source: dict[str, list[dict]] = {}
    for comp in COMPONENTS:
        by_source.setdefault(comp["source"], []).append(comp)

    planned_components = []
    for source_key, comps in by_source.items():
        src_info = catalog["sources"][source_key]
        all_files = deterministic_shuffle(src_info["files"], source_key)
        n_files = len(all_files)
        if len(comps) == 1:
            splits = [all_files]
        else:
            # Allocate disjoint slices proportional to effective quota (2x weight for strict quality>=6 filters)
            weights = [c["quota"] * (2.0 if c["min_quality"] >= 6.0 else 1.0) for c in comps]
            total_w = sum(weights)
            counts = [max(1, round(n_files * (w / total_w))) for w in weights]
            # Adjust rounding so sum(counts) == n_files
            while sum(counts) > n_files:
                idx = max(range(len(counts)), key=lambda i: counts[i])
                counts[idx] -= 1
            while sum(counts) < n_files:
                idx = max(range(len(comps)), key=lambda i: comps[i]["quota"])
                counts[idx] += 1
            splits = []
            pos = 0
            for cnt in counts:
                splits.append(all_files[pos : pos + cnt])
                pos += cnt

        for comp, shard_list in zip(comps, splits):
            entry = dict(comp)
            entry["repo"] = src_info["repo"]
            entry["revision"] = src_info["revision"]
            entry["shards"] = shard_list
            planned_components.append(entry)

    # Keep original declarative order
    order = {c["id"]: i for i, c in enumerate(COMPONENTS)}
    planned_components.sort(key=lambda x: order[x["id"]])

    plan = {
        "name": "instinct_v3_wsd_50b",
        "tokenizer_path": "model_v3/tokenizer.json",
        "holdouts_path": "dataset/v3_wsd_50b/holdouts_v3.jsonl",
        "max_tokens": 4096,
        "seed": SEED,
        "endpoint": catalog["endpoint"],
        "stages": {
            "stable": {
                "target_tokens": s1_total,
                "output_jsonl": "dataset/v3_wsd_50b/staging/pretrain_v3_wsd_stable_40b.jsonl",
                "output_parquet": "dataset/pretrain_v3_wsd_stable_40b.parquet",
                "shuffle_seed": SEED + 101,
            },
            "decay": {
                "target_tokens": s2_total,
                "output_jsonl": "dataset/v3_wsd_50b/staging/pretrain_v3_wsd_decay_10b.jsonl",
                "output_parquet": "dataset/pretrain_v3_wsd_decay_10b.parquet",
                "shuffle_seed": SEED + 202,
            },
        },
        "components": planned_components,
    }

    tmp = PLAN_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, PLAN_PATH)
    print(f"Wrote {PLAN_PATH}: {len(planned_components)} components, Stable={s1_total/1e9:.2f}B, Decay={s2_total/1e9:.2f}B")
    for c in planned_components:
        gb = sum(s["size"] for s in c["shards"]) / 1e9
        print(f"  {c['id']:22s} | quota={c['quota']/1e9:5.3f}B | pool={len(c['shards']):3d} shards ({gb:6.2f} GB) | adapter={c['adapter']}")


if __name__ == "__main__":
    main()

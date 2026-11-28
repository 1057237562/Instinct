#!/usr/bin/env python3
"""Fetch and pin full upstream file catalogs for the Instinct V3 50B WSD corpus."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

EP = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
UA = "Instinct-V3-WSD-Catalog/1.0"
OUT = Path("dataset/v3_wsd_50b/catalog.json")


def fetch_json(url: str, timeout: int = 30, retries: int = 5):
    last_err = None
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": UA})
            with urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            last_err = e
            time.sleep(min(5, attempt + 1))
    raise last_err


def list_tree(repo: str, sha: str, subpath: str = ""):
    p = f"/{quote(subpath, safe='/')}" if subpath else ""
    url = f"{EP}/api/datasets/{repo}/tree/{sha}{p}?limit=1000"
    items = fetch_json(url)
    return [
        {
            "path": x["path"],
            "size": x.get("size", 0),
            "sha256": (x.get("lfs") or {}).get("oid") or x.get("oid", ""),
            "type": x.get("type"),
        }
        for x in items
    ]


def collect_recursive(repo: str, sha: str, subpaths: list[str], suffixes=(".parquet", ".json.gz", ".jsonl.gz", ".jsonl")):
    results = []
    queue = list(subpaths)
    while queue:
        sp = queue.pop(0)
        items = list_tree(repo, sha, sp)
        for it in items:
            if it["type"] == "directory":
                queue.append(it["path"])
            elif it["type"] == "file" and any(it["path"].endswith(s) for s in suffixes):
                results.append({"path": it["path"], "size": it["size"], "sha256": it["sha256"]})
    results.sort(key=lambda x: x["path"])
    return results


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    repos_to_pin = [
        "openbmb/UltraData-Code",
        "common-pile/stackv2_edu_filtered",
        "HuggingFaceTB/finemath",
        "LLM360/MegaMath",
        "nvidia/OpenCodeReasoning",
        "nvidia/OpenCodeReasoning-2",
        "open-r1/codeforces-cots",
        "KodCode/KodCode-V1",
        "HuggingFaceTB/smollm-corpus",
        "opencsg/chinese-fineweb-edu",
    ]
    shas = {}
    for r in repos_to_pin:
        try:
            info = fetch_json(f"{EP}/api/datasets/{r}")
            shas[r] = info["sha"]
            print(f"[pin] {r} -> {info['sha']}", flush=True)
        except Exception as e:
            print(f"[pin-skip] {r}: {e}", flush=True)

    langs = ["cpp", "cs", "go", "java", "js", "php", "py", "r", "rb", "rust", "sh"]

    jobs = []
    # UltraData-Code L2 & L3 per lang (L2 uses 'rust', L3 uses 'rs')
    for tier in ("L2", "L3"):
        for lang in langs:
            dir_name = "rs" if (tier == "L3" and lang == "rust") else lang
            key_lang = "rs" if lang == "rust" else lang
            jobs.append((f"ultradata_{tier.lower()}:{key_lang}", "openbmb/UltraData-Code", [f"data/UltraData-Code-{tier}/{dir_name}"]))

    jobs.extend([
        ("stackv2_edu", "common-pile/stackv2_edu_filtered", [""]),
        ("finemath_4plus", "HuggingFaceTB/finemath", ["finemath-4plus"]),
        ("finemath_3plus", "HuggingFaceTB/finemath", ["finemath-3plus"]),
        ("megamath_web_pro", "LLM360/MegaMath", ["megamath-web-pro"]),
        ("megamath_code", "LLM360/MegaMath", ["megamath-code"]),
        ("megamath_text_code", "LLM360/MegaMath", ["megamath-text-code-block"]),
        ("megamath_qa", "LLM360/MegaMath", ["megamath-qa"]),
        ("opencodereasoning", "nvidia/OpenCodeReasoning", ["split_0", "split_1"]),
        ("opencodereasoning_2", "nvidia/OpenCodeReasoning-2", [""]),
        ("codeforces_cots_decontam", "open-r1/codeforces-cots", ["solutions_decontaminated", "solutions_py_decontaminated", "solutions_w_editorials_decontaminated"]),
        ("kodcode_v1", "KodCode/KodCode-V1", ["data"]),
        ("fineweb_edu_en", "HuggingFaceTB/smollm-corpus", ["fineweb-edu-dedup"]),
        ("chinese_fineweb_edu", "opencsg/chinese-fineweb-edu", ["IndustryCorpus", "Skypile", "cci2", "map", "tele"]),
    ])

    catalog = {"endpoint": EP, "revisions": shas, "sources": {}}

    def run_job(job):
        key, repo, subpaths = job
        if repo not in shas:
            return key, None
        try:
            files = collect_recursive(repo, shas[repo], subpaths)
            gb = sum(f["size"] for f in files) / 1e9
            print(f"[cat] {key:28s} | {len(files):4d} files | {gb:7.2f} GB", flush=True)
            return key, {"repo": repo, "revision": shas[repo], "files": files, "total_bytes": sum(f["size"] for f in files)}
        except Exception as e:
            print(f"[cat-err] {key}: {e}", flush=True)
            return key, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, res in pool.map(run_job, jobs):
            if res is not None:
                catalog["sources"][key] = res

    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)
    print(f"[DONE] Saved catalog to {OUT} ({len(catalog['sources'])} sources)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch and pin full upstream file catalogs for the Instinct V3 WSD corpus.

Supports incremental updates via ``--merge-from`` and ``--only`` so existing pinned
Stable 40B revisions and file lists remain bit-identical while writing versioned
catalogs for new Decay recipes (e.g. ``catalog_decay_16k_v2.json``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_EP = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
UA = "Instinct-V3-WSD-Catalog/1.1"
DEFAULT_OUT = Path("dataset/v3_wsd_50b/catalog.json")


def fetch_json(
    path_or_url: str,
    *,
    endpoints: list[str] | None = None,
    timeout: int = 30,
    retries: int = 4,
):
    urls = (
        [path_or_url]
        if path_or_url.startswith(("http://", "https://"))
        else [f"{ep.rstrip('/')}{path_or_url}" for ep in (endpoints or [DEFAULT_EP])]
    )
    last_err = None
    for url in urls:
        for attempt in range(retries):
            try:
                req = Request(url, headers={"User-Agent": UA})
                with urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except Exception as e:
                last_err = e
                time.sleep(min(4, attempt + 1))
    raise last_err  # type: ignore[misc]


def _parse_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        segs = [s.strip() for s in part.split(";")]
        if len(segs) >= 2 and any(s.lower() == 'rel="next"' for s in segs[1:]):
            href = segs[0]
            if href.startswith("<") and href.endswith(">"):
                return href[1:-1]
    return None


def _fetch_json_with_headers(
    path_or_url: str,
    *,
    endpoints: list[str] | None = None,
    timeout: int = 30,
    retries: int = 3,
):
    urls = (
        [path_or_url]
        if path_or_url.startswith(("http://", "https://"))
        else [f"{ep.rstrip('/')}{path_or_url}" for ep in (endpoints or [DEFAULT_EP])]
    )
    last_err = None
    for url in urls:
        for attempt in range(retries):
            try:
                req = Request(url, headers={"User-Agent": UA})
                with urlopen(req, timeout=timeout) as r:
                    return json.load(r), r.headers.get("Link")
            except Exception as e:
                last_err = e
                time.sleep(min(4, attempt + 1))
    raise last_err  # type: ignore[misc]


def list_tree(repo: str, sha: str, subpath: str = "", *, endpoints: list[str]):
    p = f"/{quote(subpath, safe='/')}" if subpath else ""
    next_target: str | None = f"/api/datasets/{repo}/tree/{sha}{p}?limit=1000"
    out: list[dict] = []
    seen_urls: set[str] = set()
    while next_target and next_target not in seen_urls:
        seen_urls.add(next_target)
        items, link_hdr = _fetch_json_with_headers(next_target, endpoints=endpoints)
        for x in items:
            out.append(
                {
                    "path": x["path"],
                    "size": x.get("size", 0),
                    "sha256": (x.get("lfs") or {}).get("oid") or x.get("oid", ""),
                    "type": x.get("type"),
                }
            )
        next_target = _parse_next_link(link_hdr)
    return out


def collect_recursive(
    repo: str,
    sha: str,
    subpaths: list[str],
    *,
    endpoints: list[str],
    suffixes=(".parquet", ".json.gz", ".jsonl.gz", ".jsonl"),
):
    results = []
    queue = list(subpaths)
    while queue:
        sp = queue.pop(0)
        items = list_tree(repo, sha, sp, endpoints=endpoints)
        for it in items:
            if it["type"] == "directory":
                queue.append(it["path"])
            elif it["type"] == "file" and any(it["path"].endswith(s) for s in suffixes):
                results.append({"path": it["path"], "size": it["size"], "sha256": it["sha256"]})
    results.sort(key=lambda x: x["path"])
    return results


def catalog_jobs() -> tuple[list[str], list[tuple[str, str, list[str]]]]:
    repos_to_pin = [
        "openbmb/UltraData-Code",
        "openbmb/UltraData-Math",
        "common-pile/stackv2_edu_filtered",
        "HuggingFaceTB/finemath",
        "LLM360/MegaMath",
        "microsoft/rStar-Coder",
        "nvidia/OpenCodeReasoning",
        "nvidia/OpenCodeReasoning-2",
        "open-r1/codeforces-cots",
        "KodCode/KodCode-V1",
        "HuggingFaceTB/smollm-corpus",
        "opencsg/chinese-fineweb-edu",
    ]
    langs = ["cpp", "cs", "go", "java", "js", "php", "py", "r", "rb", "rust", "sh"]
    jobs: list[tuple[str, str, list[str]]] = []
    # UltraData-Code L2 & L3 per lang (L2 uses 'rust', L3 uses 'rs')
    for tier in ("L2", "L3"):
        for lang in langs:
            dir_name = "rs" if (tier == "L3" and lang == "rust") else lang
            key_lang = "rs" if lang == "rust" else lang
            jobs.append((
                f"ultradata_{tier.lower()}:{key_lang}",
                "openbmb/UltraData-Code",
                [f"data/UltraData-Code-{tier}/{dir_name}"],
            ))

    jobs.extend([
        ("ultradata_math_l3", "openbmb/UltraData-Math", ["data/UltraData-Math-L3"]),
        ("stackv2_edu", "common-pile/stackv2_edu_filtered", [""]),
        ("finemath_4plus", "HuggingFaceTB/finemath", ["finemath-4plus"]),
        ("finemath_3plus", "HuggingFaceTB/finemath", ["finemath-3plus"]),
        ("megamath_web_pro", "LLM360/MegaMath", ["megamath-web-pro"]),
        ("megamath_code", "LLM360/MegaMath", ["megamath-code"]),
        ("megamath_text_code", "LLM360/MegaMath", ["megamath-text-code-block"]),
        ("megamath_qa", "LLM360/MegaMath", ["megamath-qa"]),
        # Exclude raw *_testcase and RL splits from pretrain/decay; keep SFT reasoning subsets only.
        ("rstar_coder", "microsoft/rStar-Coder", ["seed_sft", "synthetic_sft"]),
        # split_1 ships unhydrated placeholder input "-" without a dataset row index.
        ("opencodereasoning", "nvidia/OpenCodeReasoning", ["split_0"]),
        ("opencodereasoning_2", "nvidia/OpenCodeReasoning-2", [""]),
        (
            "codeforces_cots_decontam",
            "open-r1/codeforces-cots",
            [
                "solutions_decontaminated",
                "solutions_py_decontaminated",
                "solutions_w_editorials_decontaminated",
            ],
        ),
        ("kodcode_v1", "KodCode/KodCode-V1", ["data"]),
        ("fineweb_edu_en", "HuggingFaceTB/smollm-corpus", ["fineweb-edu-dedup"]),
        (
            "chinese_fineweb_edu",
            "opencsg/chinese-fineweb-edu",
            ["IndustryCorpus", "Skypile", "cci2", "map", "tele"],
        ),
    ])
    return repos_to_pin, jobs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", "-o", type=Path, default=DEFAULT_OUT, help="Destination catalog JSON path")
    p.add_argument(
        "--merge-from",
        type=Path,
        default=None,
        help="Optional existing catalog JSON to keep unchanged for non-selected sources",
    )
    p.add_argument(
        "--only",
        default="",
        help="Optional comma-separated subset of source keys to refresh/add (e.g. rstar_coder,ultradata_math_l3)",
    )
    p.add_argument(
        "--endpoint",
        default=DEFAULT_EP,
        help="Primary HuggingFace endpoint (defaults to $HF_ENDPOINT or https://hf-mirror.com)",
    )
    p.add_argument(
        "--allow-hf-fallback",
        action="store_true",
        help="Fall back to https://huggingface.co if the primary endpoint fails",
    )
    p.add_argument("--workers", type=int, default=8, help="Concurrent tree-listing threads")
    args = p.parse_args()

    endpoints = [args.endpoint.rstrip("/")]
    if args.allow_hf_fallback and "https://huggingface.co" not in endpoints:
        endpoints.append("https://huggingface.co")

    only_keys = {k.strip() for k in args.only.split(",") if k.strip()}
    all_repos, all_jobs = catalog_jobs()
    if only_keys:
        valid_keys = {k for k, _, _ in all_jobs}
        unknown = sorted(only_keys - valid_keys)
        if unknown:
            raise ValueError(f"Unknown --only catalog source key(s): {', '.join(unknown)}")
        jobs = [j for j in all_jobs if j[0] in only_keys]
        needed_repos = {repo for _, repo, _ in jobs}
        repos_to_pin = [r for r in all_repos if r in needed_repos]
    else:
        jobs = all_jobs
        repos_to_pin = all_repos

    if args.merge_from and args.merge_from.exists():
        base = json.loads(args.merge_from.read_text(encoding="utf-8"))
        catalog = {
            "endpoint": base.get("endpoint", endpoints[0]),
            "revisions": dict(base.get("revisions", {})),
            "sources": dict(base.get("sources", {})),
        }
    else:
        catalog = {"endpoint": endpoints[0], "revisions": {}, "sources": {}}

    shas: dict[str, str] = {}
    for r in repos_to_pin:
        try:
            info = fetch_json(f"/api/datasets/{r}", endpoints=endpoints)
            shas[r] = info["sha"]
            catalog["revisions"][r] = info["sha"]
            print(f"[pin] {r} -> {info['sha']}", flush=True)
        except Exception as e:
            print(f"[pin-skip] {r}: {e}", flush=True)

    def run_job(job):
        key, repo, subpaths = job
        if repo not in shas:
            return key, None
        try:
            files = collect_recursive(repo, shas[repo], subpaths, endpoints=endpoints)
            gb = sum(f["size"] for f in files) / 1e9
            print(f"[cat] {key:28s} | {len(files):4d} files | {gb:7.2f} GB", flush=True)
            return key, {
                "repo": repo,
                "revision": shas[repo],
                "files": files,
                "total_bytes": sum(f["size"] for f in files),
            }
        except Exception as e:
            print(f"[cat-err] {key}: {e}", flush=True)
            return key, None

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for key, res in pool.map(run_job, jobs):
            if res is not None:
                catalog["sources"][key] = res

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.output)
    print(f"[DONE] Saved catalog to {args.output} ({len(catalog['sources'])} sources)", flush=True)


if __name__ == "__main__":
    main()

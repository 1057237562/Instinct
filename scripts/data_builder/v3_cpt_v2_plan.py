"""Reserve unique records for a 3B CPT redesign. Never modifies corpora or starts training.

Run the cpt_pool example first. File and line numbers in the selection are
zero-based positions in pool.json and its decompressed JSONL shards.
Polars performs the joins, sorting and cumulative sums in Rust.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

BUDGET = 3_000_000_000


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def take_exact(rows: pl.DataFrame, target: int) -> pl.DataFrame:
    """Complete a deterministic prefix with a bounded whole-row subset sum."""
    if target <= 0 or rows["tokens"].sum() < target:
        raise ValueError(f"Invalid quota or insufficient supply for {target:,} tokens")
    rows = rows.sort("text_id")
    cumulative = rows["tokens"].cast(pl.Int64).cum_sum()
    n = int(cumulative.search_sorted(target, side="right"))
    if n and cumulative[n - 1] == target:
        return rows.head(n)
    # Reserve three full records for flexibility. A bit per attainable sum
    # keeps this small even for the long-document partition.
    count = max(n - 3, 0)
    gap = target - (int(cumulative[count - 1]) if count else 0)
    reachable = 1
    mask = (1 << (gap + 1)) - 1
    history = []
    for idx, size in enumerate(rows["tokens"].slice(count, 2048)):
        size = int(size)
        next_sums = (reachable << size) & mask
        if not next_sums & ~reachable:
            continue
        history.append((idx + count, size, reachable))
        reachable |= next_sums
        if reachable >> gap:
            picked = []
            for pos, cost, before in reversed(history):
                if not (before >> gap) & 1:
                    picked.append(pos)
                    gap -= cost
            if gap != 0:
                raise RuntimeError("Invalid subset reconstruction")
            return pl.concat([rows.head(count), rows[sorted(picked)]])
    raise ValueError(f"Cannot fill {target:,} exactly within the 2,048-row tail")


def reserve(work: Path, recipe: Path, output: Path) -> None:
    mix = json.loads(recipe.read_text(encoding="utf-8"))
    for k in ("local", "target"):
        if sum(mix[k].values()) != BUDGET or any(x <= 0 for x in mix[k].values()):
            raise ValueError(f"Invalid {k} mix")
    paths = json.loads((work/"pool.json").read_text(encoding="utf-8"))["paths"]
    files = pl.DataFrame({"file": range(len(paths)), "shard": paths})
    long_lanes = [k for k in mix["local"] if k.endswith("_long")]
    ranked = (
        pl.scan_csv(work/"capacity.tsv", separator="\t",
                    schema_overrides={"text_id": pl.String, "problem": pl.String, "parent": pl.String})
        .filter((pl.col("reserved") == 0) & (pl.col("bank") == 0))
        .join(files.lazy(), on="file", how="inner")
        .filter(
            (pl.col("old") == 0) |
            ((pl.col("lane") == "python_long") & pl.col("shard").str.contains("long_non_cot_16k"))
        )
        .with_columns(
            pl.when((pl.col("lane") == "english") & (pl.col("tokens") > 4096)).then(pl.lit("english_long"))
            .when((pl.col("lane") == "chinese") & (pl.col("tokens") > 4096)).then(pl.lit("chinese_long"))
            .otherwise(pl.col("lane"))
            .alias("lane")
        )
        .filter(pl.col("lane").is_in(list(mix["local"])))
        .filter(~pl.col("text_id").is_in(mix.get("exclude_text_ids", [])))
        .filter(
            ((~pl.col("lane").is_in(long_lanes)) & pl.col("tokens").is_between(256, 4096)) |
            (pl.col("lane").is_in(long_lanes) & pl.col("tokens").is_between(4097, 16384))
        )
        .filter((pl.col("lane") != "math_discrete") |
                pl.col("shard").str.contains("ultradata|numina"))
        .filter((pl.col("lane") != "math_long") |
                pl.col("shard").str.contains("ultradata|finemath4"))
        .select("file", "line", "tokens", "lane", "problem", "text_id", "keyed")
        .collect(engine="streaming")
    )
    pieces = []
    supply = {}
    for name, quota in mix["local"].items():
        candidates = ranked.filter(pl.col("lane") == name)
        supply[name] = candidates["tokens"].sum()
        if supply[name] < quota:
            raise ValueError(f"{name}: only {supply[name]:,} eligible for {quota:,}")
        part = take_exact(candidates, quota)
        if part["tokens"].sum() != quota:
            raise ValueError(f"Wrong quota for {name}")
        pieces.append(part)
    selected = pl.concat(pieces).sort(["file", "line"])
    if (selected["tokens"].sum() != BUDGET or
            any(selected[k].n_unique() != selected.height for k in ("text_id", "problem")) or
            selected.select("file","line").n_unique() != selected.height):
        raise ValueError("Budget or uniqueness check failed")
    output.mkdir(parents=True, exist_ok=False)
    result = output/"selection.tsv"
    selected.write_csv(result, separator="\t")
    if not selected.equals(pl.read_csv(result, separator="\t", schema=selected.schema)):
        raise ValueError("Selection round-trip failed")
    by_shard = selected.group_by("file","lane").agg(
        pl.len().alias("rows"),pl.col("tokens").sum()
    ).join(files,on="file").sort("file","lane")
    by_shard.write_csv(output/"by_shard.csv")
    totals = selected.group_by("lane").agg(
        pl.len().alias("rows"), pl.col("tokens").sum(),
        pl.col("tokens").filter(pl.col("keyed")==1).sum().alias("prompt_or_proxy_tokens"),
        pl.col("tokens").filter(pl.col("tokens")<=2048).sum().alias("tokens_le_2048"),
        pl.col("tokens").filter(pl.col("tokens").is_between(4097, 8192)).sum().alias("tokens_4k_8k"),
        pl.col("tokens").filter(pl.col("tokens").is_between(8193, 12288)).sum().alias("tokens_8k_12k"),
        pl.col("tokens").filter(pl.col("tokens")>12288).sum().alias("tokens_12k_16k"),
    ).sort("lane").to_dicts()
    report = {
        "scope": "whole-row reservation only, in source order, no training artifacts",
        "tokens": BUDGET, "rows": selected.height, "polars": pl.__version__,
        "supply": supply, "selected": totals,
        "selection_sha256": digest(result), "recipe_sha256": digest(recipe),
        "pool_sha256": digest(work/"pool.json"), "capacity_sha256": digest(work/"capacity.tsv"),
    }
    (output/"reservation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--recipe",type=Path,default=Path(__file__).with_name("v3_cpt_v2_mix.json"))
    args = parser.parse_args()
    reserve(args.work,args.recipe,args.output)

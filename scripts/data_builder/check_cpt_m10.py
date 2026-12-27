"""CPU integration check for the m10 partitions and native training streams."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

from model.dense_cublas.xz_data import ShardedXZPretrain
from scripts.data_builder.cpt_m10_examples import verify

DATA = Path("dataset/v3_wsd_50b/cpt_m10")


def stream(arm, audit):
    path = Path(f"dataset/cpt_v3_m10_{arm}_clean_xz")
    tokens = np.memmap(DATA / f"{arm}_clean.u16", dtype="<u2", mode="r")
    assert tokens.size == audit[arm]["tokens"] == 3000 * 16383 + 1
    assert np.count_nonzero(tokens == 1) == np.count_nonzero(tokens == 2) == audit[arm]["rows"]
    # The default cache is process-wide. Both arms have a shard_0000.
    with ShardedXZPretrain(path, seq_len=16384, expected_vocab_size=24576,
                           cache_dir=Path("tmp/cpt_m10/cache") / arm) as data:
        targets = 0
        for n, (after, (ids, labels, segments)) in enumerate(data.batches(0), 1):
            pos = (n - 1) * 16383
            assert np.array_equal(ids[0], tokens[pos:pos + 16384])
            assert ids.shape == labels.shape == segments.shape == (1, 16384)
            targets += after["useful_targets"]
        assert n == len(data) == 3000 and after["group"] == data.group_end
        return {"windows": n, "useful_targets": targets}


def check_arm(arm, held):
    ids = {}
    with (DATA / f"{arm}_clean.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            assert row["text_id"] not in ids
            assert not row.keys() & {"assertions", "hidden", "reference_completion"}
            assert not held.intersection(re.findall(r"(?m)^[ \t]*def\s+(\w+)\s*\(", row["text"].lower()))
            ids[row["text_id"]] = row["token_count"]
    return ids


def check():
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf8"))
    held = set()
    rows = []
    for split in ("dev", "test"):
        with (DATA / f"{split}.jsonl").open(encoding="utf8") as f:
            parts = list(map(json.loads, f))
        assert Counter(p["component_id"] for p in parts) == {"example": 512, "doctest": 512}
        for p in parts:
            name = p["entry_point"].lower()
            assert name not in held and p["hidden"] and p["visible"]
            held.add(name)
            assert not set(p["hidden"]).intersection(p["visible"])
            rows.append({"text": p["prompt"] + p["reference_completion"],
                         "assertions": p["visible"] + p["hidden"]})
    with ThreadPoolExecutor(6) as pool:
        for flags in pool.map(verify, (rows[i:i+32] for i in range(0, len(rows), 32))):
            assert all(flags)
        arms = ["pilot", "control"]
        pilot, control = pool.map(lambda a: check_arm(a, held), arms)
        common = pilot.keys() & control.keys()
        assert len(common) == audit["common"]["rows"]
        assert sum(pilot[k] for k in common) == audit["common"]["tokens"]
        assert all(pilot[k] == control[k] for k in common)
        results = dict(zip(arms, pool.map(lambda a: stream(a, audit), arms)))
    return dict(results, held_names=len(held), shared_rows=len(common),
                reference_checks=sum(len(row["assertions"]) for row in rows))


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))

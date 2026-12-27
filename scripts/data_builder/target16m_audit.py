"""Verify the exact multiset of packed documents, provenance, execution and mask alignment."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import orjson
import pyarrow as pa
import pyarrow.ipc as ipc
import tokenizers

BASE = Path("dataset/instinctv3_target16m_s19")
TOKENIZER = tokenizers.Tokenizer.from_file("model_v3/tokenizer.json")


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<u2").tobytes()).digest()


def read(path):
    return orjson.loads(path.read_bytes())


def audit(name, expected, val, verdicts):
    folder = BASE/name
    selection = read(folder/"selection.json")
    assert digest(folder/"train.jsonl")==selection["train_sha256"]
    assert digest(folder/"provenance.jsonl")==selection["provenance_sha256"]
    report=read(folder/"packed/packing.report.json")
    manifest=read(folder/"packed/manifest.json")
    assert selection["tokens"]==expected==report["audit"]["total_valid_tokens"]
    assert selection["rows"]==manifest["raw_sample_count"]==report["parquet_verified"][0]["exact_rows_verified"]
    assert report["discarded_long_sample_count"]==0
    assert report["audit"]["supervised_empty_thinking_blocks"]==0
    assert report["audit"]["max_docs_per_block_seen"]<=48
    for lane,share in dict(teacher=35,student=25,repair=20,algorithm=10,direct=10).items():
        assert abs(selection["lane_tokens"][lane]/expected-share/100)<.005
    records=[]
    codes=set()
    evidence=Counter()
    families=Counter()
    templates=[]
    with open(folder/"train.jsonl","rb") as f,open(folder/"provenance.jsonl","rb") as g:
        for raw,meta in zip(f,g,strict=True):
            m = orjson.loads(meta)
            x = orjson.loads(raw)
            assert list(x)==["conversations"]
            c=x["conversations"]
            assert [a["role"] for a in c]==["system","user","assistant"]
            assert c[1]["content"] not in val and m["id"] not in val
            assert m["u5"]>=.70 and m["gen"]<=14000 and m["tokens"]<=16384
            assert m["ast_sha256"] not in codes
            codes.add(m["ast_sha256"])
            families[m["family"]]+=1
            if m["lane"]=="repair":
                z=m["failure_evidence"]
                assert (z["passes"]<z["attempts"] if "passes" in z else z["max_passes"]<z["minimum_attempts"])
                evidence[z["run"]]+=1
            if m["lane"]=="teacher":
                assert m["difficulty"] in ["medium","hard"]
            key=m["id"]+"|"+m["code"]
            assert (m["verdict"]["source"],key,m["verdict"]["tests"]) in verdicts
            thought=c[2].get("reasoning_content","")
            a=c[2]["content"]
            assert hashlib.sha256((thought+a).encode()).hexdigest()==m["trace_id"]
            templates.append("<|im_start|>system\n"+c[0]["content"]+"<|im_end|>\n<|im_start|>user\n"+c[1]["content"]+
                             "<|im_end|>\n<|im_start|>assistant\n<think>\n"+thought+"\n</think>\n\n"+a+"<|im_end|>\n")
            records.append(m)
    assert max(families.values()) <= (1 if name=="pilot4m" else 4)
    wanted=Counter()
    for i in range(0,len(templates),128):
        for j,enc in enumerate(TOKENIZER.encode_batch_fast(templates[i:i+128])):
            assert len(enc)==records[i+j]["tokens"]
            wanted[fingerprint(enc.ids)]+=1
    assert len(wanted)==selection["rows"]
    packed=Counter()
    train=0
    for shard in manifest["files"]:
        with pa.memory_map(str(folder/"packed"/shard["name"]),"r") as mm:
            table=ipc.open_stream(mm).read_all()
            for idx,lens in enumerate(table["segment_lengths"].to_pylist()):
                ids=table["input_ids"][idx].values.to_numpy()
                mask=table["loss_mask"][idx].values.to_numpy(zero_copy_only=False)
                assert sum(lens)==table["valid_tokens"][idx].as_py()
                assert not mask[sum(lens):].any()
                assert int(mask.sum())==table["train_tokens"][idx].as_py()
                train+=int(mask.sum())
                start=0
                for width in lens:
                    doc=ids[start:start+width]
                    packed[fingerprint(doc)]+=1
                    weights=mask[start:start+width]
                    assert not weights[0] and weights.any()
                    start+=width
    assert wanted==packed and train==report["audit"]["total_supervised_tokens"]
    return dict(rows=len(wanted),tokens=expected,supervised=train,blocks=report["audit"]["total_blocks"],
                exact_document_multiset=True,unique_program_asts=len(codes),
                max_solutions_per_family=max(families.values()),repair_evidence=evidence,
                sha256=digest(folder/"train.jsonl"))


def main():
    os.environ["TOKENIZERS_PARALLELISM"]="true"
    screen=read(BASE/"screen.json")
    assert screen["holdout_selftest"]==18299
    inputs=screen["inputs"]
    upper=screen["screen_units"]+sum(x["rows"] for x in inputs if x["basis"]=="byte_upper_bound")
    # Include auxiliary task banks at one token per raw byte as a conservative allowance.
    banks=[Path("dataset")/("instinctv3_rlvr_v"+v)/"code_train.jsonl" for v in ("2","3")]
    banks.extend([Path("dataset/instinctv3_rlvr_v3/code_train_opd_medhard_v3.jsonl"),
                  Path("dataset/instinctv3_rlvr_v3/code_val_verified.jsonl"),
                  Path("dataset/v3_sft_sources/holdouts_v3_sft.jsonl")])
    bound=upper+sum(f.stat().st_size for f in banks)
    assert bound<=2_000_000_000
    val=set()
    with banks[3].open("rb") as f:
        for r in map(orjson.loads,f):
            val.update((r["id"],r["user_prompt"]))
    verdicts=set()
    for name in ("additional","verdicts"):
        with (BASE/(name+".jsonl")).open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    z=orjson.loads(line)
                    if z.get("passed") and z["tests_passed"]==z["tests"]>0:
                        verdicts.add((name,z["key"],z["tests"]))
    result=dict(source_rows=sum(x["rows"] for x in inputs),source_budget_estimate=bound,
                screen_units=upper,bank_sha256={str(f):digest(f) for f in banks},
                holdout_selftest=18299,validation_rows_excluded=103,seed=20261228)
    for name,count in [("pilot4m",4_000_000),("full16m",16_000_000)]:
        result[name]=audit(name,count,val,verdicts)
        print(name,result[name],flush=True)
    for name in ("train.jsonl","provenance.jsonl"):
        pilot=(BASE/"pilot4m"/name).read_bytes()
        with open(BASE/"full16m"/name,"rb") as f:
            assert f.read(len(pilot))==pilot
    result["exact_pilot_prefix"]=True
    (BASE/"audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()


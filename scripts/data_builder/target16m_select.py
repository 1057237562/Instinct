"""Choose exact valid-token budgets from pre-screened, WASI-tested solutions.
Select with a sparse continuous LP, then round by lane and restore the exact
total via one-for-two and one-for-one direct-code swaps. No row truncation.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import orjson
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

BASE = Path("dataset/instinctv3_target16m_s19")
SHARES = dict(teacher=35, student=25, repair=20, algorithm=10, direct=10)
BINS = [20, 35, 30, 15]
SEED = 20261228


def items(p):
    with p.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield orjson.loads(line)


def lane(r, failures):
    if not r["thinking"]:
        return "direct"
    if r["kind"] in ("student", "sdpo"):
        return "student"
    if r["id"] in failures:
        return "repair"
    if r["difficulty"] in ("medium", "hard"):
        return "teacher"
    if r["algorithm"] and r["difficulty"] != "easy":
        return "algorithm"
    return None


def load(dry):
    verdicts = {}
    failed = set()
    for source in ["verdicts", "additional"]:
        for result in items(BASE/(source+".jsonl")):
            k = result["key"]
            if result.get("passed") and 0 < result["tests_passed"] == result["tests"]:
                verdicts[k] = dict(source=source, tests=result["tests"])
            elif result["status"] in ("failed", "syntax"):
                failed.add(k)
    if dry:
        import gzip
        for k,c in orjson.loads(gzip.open(BASE/"batch.gz").read()):
            verdicts.setdefault(k, {})
    failures = orjson.loads((BASE/"failures.json").read_bytes())
    keep = {}
    for r in items(BASE/"choices.jsonl"):
        k = r["id"]+"|"+r["code"]
        if k not in verdicts or k in failed or r["u5"] < .70:
            continue
        category = lane(r, failures)
        if not category:
            continue
        r["lane"] = category
        r["verdict"] = verdicts[k]
        if category == "repair":
            r["failure_evidence"] = failures[r["id"]]
        r["bucket"] = sum(r["gen"] >= b for b in [1000,4000,8000])
        priority = (0.35*r["u5"] + 0.03*r["plain"] +
                    0.18*("fp32" in r["file"]) + 0.08*(r["kind"]=="minicpm") +
                    0.07*(r["difficulty"] in ("medium","hard")) +
                    0.03*(r["platform"] in ("atcoder","leetcode")) +
                    0.02*int(r["line_sha256"][:4],16)/65536)
        r["priority"] = priority
        old = keep.get(r["code"])
        if old is None or (category=="repair",priority) > (old["lane"]=="repair",old["priority"]):
            keep[r["code"]] = r
    # Treat programs that differ only in comments/formatting as the same.
    unique = {}
    with (BASE/"pool.jsonl").open("rb") as source:
        for r in sorted(keep.values(),key=lambda x:(x["lane"]!="repair",-x["priority"])):
            source.seek(r["offset"])
            ans=orjson.loads(source.readline())["conversations"][-1]["content"]
            c=ans.split("```python")[1].split("```")[0].strip()
            assert hashlib.sha256(c.encode()).hexdigest()==r["code"]
            try:
                tree=ast.parse(c)
                compile(tree,"<screen>","exec")
            except (SyntaxError,ValueError,RecursionError):
                continue
            r["ast_sha256"]=hashlib.sha256(ast.dump(tree).encode()).hexdigest()
            unique.setdefault(r["ast_sha256"],r)
    data = list(unique.values())
    print("Available",dict(sums(data,"lane")),flush=True)
    return data


def sums(rows, key):
    a = Counter()
    for r in rows:
        a[r[key]] += r["tokens"]
    return a


def select(rows, budget, cap):
    # The first LP block enforces the five budgets. Penalize length-bin
    # deviations and favor a family's strongest candidate over repeats.
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["family"]].append(i)
    n = len(rows)
    multi = [ix for ix in groups.values() if len(ix)>cap]
    m = n+8
    cost = np.zeros(m)
    eq = np.zeros((9,m))
    goals = {k:budget*v//100 for k,v in SHARES.items()}
    for i,r in enumerate(rows):
        t = r["tokens"]/1000
        eq[list(SHARES).index(r["lane"]),i] = t
        eq[5+r["bucket"],i] = t
        cost[i] = -t*r["priority"] - .08
    for b in range(4):
        eq[5+b,m-8+2*b:m-6+2*b] = [1,-1]
    cost[-8:] = 3.
    for ix in groups.values():
        best=max(ix,key=lambda i:rows[i]["priority"])
        cost[best]-=.35
    ub, ids, cols, val = [],[],[],[]
    for j,ix in enumerate(multi):
        for i in ix:
            ids.append(j)
            cols.append(i)
            val.append(1)
        ub.append(cap)
    # Keep the small pilot representative of the full program at the
    # difficulty and source level, allowing for integral rounding.
    if cap==1:
        for field in ("difficulty","kind"):
            for label,total in sums(rows,field).items():
                for direction in (1,-1):
                    for i,r in enumerate(rows):
                        if r[field]==label:
                            ids.append(len(ub))
                            cols.append(i)
                            val.append(direction*r["tokens"]/1000)
                    ub.append(direction*total/4000+40)
    mat = coo_matrix((val,(ids,cols)),shape=(len(ub),m))
    res = linprog(cost, A_ub=mat, b_ub=ub, A_eq=eq,
                  b_eq=[v/1000 for v in goals.values()]+[budget*v/100000 for v in BINS],
                  bounds=[(0,1)]*(m-8)+[(0,None)]*8,method="highs-ipm")
    if not res.success:
        raise RuntimeError(res.message)
    order = sorted(range(n),key=lambda i:(-res.x[i],-rows[i]["priority"]))
    counts = Counter()
    chosen = []
    spare = []
    for i in order:
        r = rows[i]
        k = r["lane"]
        if r["tokens"]<=goals[k] and counts[r["family"]]<cap:
            chosen.append(r)
            counts[r["family"]] += 1
            goals[k] -= r["tokens"]
        else:
            spare.append(r)
    # A handful of integer tokens per quota can remain after whole-row rounding.
    diff = sum(goals.values())
    if diff:
        for k in ("direct","student","algorithm","teacher","repair"):
            avail = {}
            for a in spare:
                if a["lane"]==k and counts[a["family"]]<cap:
                    avail.setdefault(a["tokens"],a)
            for old in reversed(chosen):
                if old["lane"]!=k:
                    continue
                want = old["tokens"]+diff
                if want in avail:
                    chosen.remove(old)
                    chosen.append(avail[want])
                    diff = 0
                    break
                for size,a in avail.items():
                    other = avail.get(want-size)
                    if other and a["family"]!=other["family"]:
                        chosen.remove(old)
                        chosen.extend([a,other])
                        diff = 0
                        break
                if not diff:
                    break
            if not diff:
                break
    assert not diff and sum(r["tokens"] for r in chosen)==budget
    assert max(Counter(r["family"] for r in chosen).values())<=cap
    assert len({r["code"] for r in chosen})==len(chosen)
    return chosen


def summary(data):
    return dict(rows=len(data),tokens=sum(r["tokens"] for r in data),
                unique_problems=len(set(r["id"] for r in data)),
                max_per_problem=max(Counter(r["id"] for r in data).values()),
                lane_rows=Counter(r["lane"] for r in data),
                **{k+"_tokens":sums(data,k) for k in ("lane","difficulty","bucket","platform","kind")},
                max_tokens=max(r["tokens"] for r in data),
                test_cases=sum(r["verdict"].get("tests",0) for r in data),
                min_u5=min(r["u5"] for r in data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecast",action="store_true",help="Dry run only, never writes unverified data")
    ap.add_argument("--cap",type=int,default=4)
    args=ap.parse_args()
    choices=load(args.forecast)
    whole=select(choices,16_000_000,args.cap)
    small=select(whole,4_000_000,1)
    pilot={r["code"] for r in small}
    rest=[r for r in whole if r["code"] not in pilot]
    rng=random.Random(SEED)
    rng.shuffle(small)
    rng.shuffle(rest)
    for rows in [small,whole]:
        print(summary(rows))
    if args.forecast:
        return
    assert len({r["trace_id"] for r in whole})==len(whole)
    with (BASE/"pool.jsonl").open("rb") as source:
        for tag,rows in [("pilot4m",small),("full16m",small+rest)]:
            folder=BASE/tag
            folder.mkdir(exist_ok=True)
            with (folder/"train.jsonl").open("wb") as stream,(folder/"provenance.jsonl").open("wb") as meta:
                for r in rows:
                    source.seek(r["offset"])
                    row=orjson.loads(source.readline())
                    assert row["line_sha256"]==r["line_sha256"]
                    c=row["conversations"]
                    code=c[-1]["content"].split("```python")[1].split("```")[0].strip()
                    assert hashlib.sha256(code.encode()).hexdigest()==r["code"]
                    compile(ast.parse(code),"<selected>","exec")
                    assert r["verdict"]["tests"]>0
                    stream.write(orjson.dumps({"conversations":c})+b"\n")
                    meta.write(orjson.dumps(r)+b"\n")
            result=summary(rows)
            result["seed"]=SEED
            for name in ("train","provenance"):
                result[name+"_sha256"]=hashlib.sha256((folder/(name+".jsonl")).read_bytes()).hexdigest()
            (folder/"selection.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()


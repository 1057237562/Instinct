"""Run only WASI, deduplicate judgments, persist restartable receipts."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import ast, hashlib, orjson, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.wasi_lcb_judge import judge_code_wasi, unique_5gram_ratio

base = ROOT / "dataset/instinctv3_target16m_s19"
source = ROOT / "dataset/instinctv3_rlvr_v3/code_train.jsonl"
failures = orjson.loads((base/"failures.json").read_bytes())
assert hashlib.sha256(source.read_bytes()).hexdigest()=="463c6f8c24f91c3ffae5d71d0a97ecf1fb0b705311fcd85eb8627e540f9de0ab"


def lane(r):
    if not r["conversations"][-1].get("reasoning_content"):
        return "direct"
    if r["kind"] in ("student","sdpo"):
        return "student"
    if r["id"] in failures:
        return "repair"
    if r["difficulty"] in ("medium","hard"):
        return "teacher"
    return "algorithm"


def code(r):
    return r["conversations"][-1]["content"].split("```python")[1].split("```")[0].strip()


def key(r):
    return r["id"]+"|"+r["code"]


def groups():
    g=defaultdict(dict)
    for line in (base/"pool.jsonl").open("rb"):
        r=orjson.loads(line)
        kind=lane(r)
        ans=r["conversations"][-1]
        text=ans.get("reasoning_content","")
        if kind=="algorithm" and not re.search(r"(?i)complexity|\\?O\s*\(|invariant|dynamic programming|binary search|shortest path",text):
            continue
        if kind=="algorithm" and r["difficulty"]=="easy":continue
        if kind=="direct" and len(ans["content"])<100:continue
        group=g[kind,r["id"]]
        if r["code"] not in group or group[r["code"]]["tokens"] < r["tokens"]:
            group[r["code"]]=r
    return g


def main():
    tests={r["id"]:r for r in map(orjson.loads,source.open("rb"))}
    path=base/"verdicts.jsonl"
    seen=set()
    if path.exists():
        seen={r["key"] for r in map(orjson.loads,path.open("rb")) if r["status"]!="wasi_err"}
    tasks=[]
    g=groups()
    for (kind,q),rs in g.items():
        ordered=sorted(rs.values(),key=lambda r:(r["kind"]=="minicpm",r["tokens"],r["code"]),reverse=True)
        for rank,r in enumerate(ordered):
            if rank >= {"student":6,"teacher":4,"repair":6,"algorithm":1,"direct":1}[kind]:break
            if kind=="algorithm" and (r["family"][:2]>"73" or r["gen"]<1200):continue
            if kind=="direct" and (r["family"][:2]>"9f" or r["tokens"]<400):continue
            if key(r) in seen:continue
            seen.add(key(r))
            tasks.append((rank,r))
    tasks.sort(key=lambda x:(x[0],x[1]["line_sha256"]))
    print("Testing",len(tasks),Counter(lane(r) for i,r in tasks),flush=True)
    def check(item):
        _,r=item
        c=code(r)
        assert hashlib.sha256(c.encode()).hexdigest()==r["code"]
        thought=r["conversations"][-1].get("reasoning_content","")
        try:
            compile(ast.parse(c),"<candidate>","exec")
        except (SyntaxError, ValueError):
            return dict(key=key(r),status="syntax")
        res=judge_code_wasi(tests[r["id"]],c,timeout_s=4)
        return dict(key=key(r),**res)
    stats=Counter()
    start=time.monotonic()
    with path.open("ab") as f,ThreadPoolExecutor(max_workers=16) as pool:
        for i,result in enumerate(pool.map(check,tasks),1):
            stats[result["status"]]+=1
            f.write(orjson.dumps(result)+b"\n")
            if i%250==0 or i==len(tasks):
                f.flush()
                print(i,stats,round(i/(time.monotonic()-start),1),"tests/s",flush=True)
                if stats["wasi_err"]>150:raise RuntimeError("WASI unavailable")


if __name__=="__main__":
    main()


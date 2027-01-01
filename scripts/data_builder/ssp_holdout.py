"""Evaluation only. Keep public examples out of the prompt. Never execute references here."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import requests
from bs4 import BeautifulSoup

ROOT = Path("dataset/ssp_repair_sources")
SYSTEM = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."
STDIO = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
FN = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."


def build(qid, source, url, level, prompt, pairs, code, starter=None, method=None):
    pairs=list(dict.fromkeys(pairs))
    if len(pairs)<2 or len(prompt)<40 or len(prompt)>10000 or len(code)>20000:
        return None
    if re.search(r"(?i)any (one|valid|such)|in any order|relative error|absolute error|interactive problem|multiple (correct|valid)",prompt):
        return None
    compile(ast.parse(code),"<reference>","exec")
    user=f"### Question:\n{prompt.strip()}\n\n### Format: {FN if method else STDIO}\n```python\n{starter or '# YOUR CODE HERE'}\n```\n\n### Answer: (use the provided format with backticks)\n\n"
    return dict(id=qid,source=source,url=url,platform=qid.split("_")[0],difficulty=level,is_fn_call=bool(method),
                fn_name=method,system_prompt=SYSTEM,user_prompt=user,inputs=[x for x,y in pairs],
                outputs=[y for x,y in pairs],ref_solution=code,problem_hash=hashlib.sha256(prompt.encode()).hexdigest()[:16],
                wasi_preverified=False,tests_origin="public examples withheld from prompt")


def get(path):
    p=ROOT/"abc"/(path.replace("/","_")+".html")
    if not p.exists():
        time.sleep(.45)
        r=requests.get("https://atcoder.jp"+path+"?lang=en",timeout=20)
        r.raise_for_status()
        p.write_bytes(r.content)
    return BeautifulSoup(p.read_bytes(),"html.parser")


def abc(i):
    contest=f"/contests/abc{i}"
    result=[]
    try:
        page=get(contest+"/editorial")
    except requests.RequestException:
        return result
    for h in page.select("h3"):
        title=h.get_text(strip=True)
        if not re.match(r"[A-E] - ",title):
            continue
        label=title[0].lower()
        try:
            links=[x["href"] for x in h.find_next("ul").select("li a[href*='/editorial/']") if x.get_text(strip=True)=="Editorial" and "Official" in x.parent.get_text()]
            if not links: continue
            editorial=get(links[0])
            code=next((p.get_text() for p in editorial.select("pre") if "input(" in p.get_text() and "print(" in p.get_text() and "#include" not in p.get_text()),None)
            if not code: continue
            path=f"{contest}/tasks/abc{i}_{label}"
            sections=get(path).select("span.lang-en section")
            fields={sec.h3.get_text(strip=True):sec for sec in sections if sec.h3}
            prompt="\n".join(fields[k].get_text().strip() for k in ("Problem Statement","Constraints","Input","Output"))
            pairs=[(sec.pre.get_text().replace("\r",""),fields[k.replace("Input","Output")].pre.get_text().replace("\r","")) for k,sec in fields.items() if k.startswith("Sample Input")]
            r=build(f"atcoder_abc{i}_{label}","AtCoder ABC official editorial","https://atcoder.jp"+path,
                    "easy" if label in "ab" else "medium" if label=="c" else "hard",prompt,pairs,code)
            if r:
                r["editorial"]="https://atcoder.jp"+links[0]
                r["difficulty_basis"]="ABC position proxy A/B easy, C medium, D/E hard"
                result.append(r)
        except (requests.RequestException, AttributeError, KeyError, SyntaxError,ValueError):
            continue
    return result


def lc(p):
    text=p.read_text(encoding="utf8")
    if "🔒" in text or "description:start" not in text: return
    tag=re.search("difficulty: (Easy|Medium|Hard)",text)
    path=re.search(r"https://leetcode.com/problems/[a-z0-9-]+",text)
    if not tag or not path:return
    desc=text.split("description:start -->")[-1].split("<!-- description:end")[0]
    soup=BeautifulSoup(desc,"html.parser")
    for x in soup.find_all("sup"):x.insert_before("^")
    body=soup.get_text().replace("\u200b","").replace("\xa0"," ")
    prompt=re.split(r"Example\s*1:",body)[0].strip()
    if "Constraints:" in body:prompt+="\nConstraints:"+body.split("Constraints:")[-1]
    pairs=[]
    for inp,out in re.findall(r"Input:\s*([^\n]+)\s*Output:\s*([^\n]+)",body):
        try:
            call=ast.parse("f("+inp.strip()+")",mode="eval").body
            if not isinstance(call,ast.Call):continue
            xs=[ast.literal_eval(x) for x in call.args]+[ast.literal_eval(x.value) for x in call.keywords]
            y=json.loads(out.strip())
            pairs.append(("\n".join(json.dumps(x) for x in xs),json.dumps(y)))
        except (ValueError,SyntaxError,TypeError):continue
    for code in re.findall(r"```python\s*\n(.*?)\n```",text,re.S):
        try:
            sig=re.search(r"^    def (\w+)\(self,.*?:\s*$",code,re.M)
            if not sig or "class Solution:" not in code: continue
            starter="class Solution:\n"+sig.group(0).strip("\n")+"\n        pass"
            r=build("leetcode_"+path[0].split("/")[-1],"doocs/leetcode CC BY-SA 4.0",path[0],tag[1].lower(),prompt,pairs,code,starter,sig[1])
            if r:
                r["doocs_id"]=p.stem
                return r
        except (ValueError,SyntaxError):continue


if __name__=="__main__":
    (ROOT/"abc").mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=="abc":
        with ThreadPoolExecutor(3) as pool:
            with (ROOT/"abc_candidates.jsonl").open("w",encoding="utf8") as w:
                for i,rows in enumerate(pool.map(abc,range(450,411,-1))):
                    for r in rows: print(json.dumps(r,ensure_ascii=False),file=w,flush=True)
                    print(450-i,len(rows),flush=True)
    else:
        with (ROOT/"lc_candidates.jsonl").open("w",encoding="utf8") as w:
            for f in sorted((ROOT/"lc").glob("*.txt")):
                r=lc(f)
                if r:print(json.dumps(r,ensure_ascii=False),file=w)


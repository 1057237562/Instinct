// Scan V3 competitive-programming JSONL into deterministic, seekable candidate files.
// Run from the repository root. The companion cpt_v4_build example selects and packs them.
#[allow(dead_code)]
pub(crate) mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
use aho_corasick::AhoCorasickBuilder;
use anyhow::{ensure, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};
use v3::{
    decontam::{FlatWords, V3DecontamIndex},
    quality::*,
};
#[cfg(feature="pruned")]
pub(crate) const WORK:&str="dataset/v3_wsd_50b/cpt_v4_ultracode_pruned";
#[cfg(all(feature = "ultracode",not(feature="pruned")))]
pub(crate) const WORK: &str = "dataset/v3_wsd_50b/cpt_v4_ultracode";
#[cfg(not(feature = "ultracode"))]
pub(crate) const WORK: &str = "dataset/v3_wsd_50b/cpt_v4";
const SFT: &str = "dataset/v3_sft_sources";
pub(crate) fn hash(b: &[u8]) -> u128 {
    u128::from_be_bytes(Sha256::digest(b)[..16].try_into().unwrap())
}
pub(crate) fn norm(s: &str) -> u128 {
    hash(
        &s.bytes()
            .filter(|b| !b.is_ascii_whitespace() && !matches!(b, b'$' | b'\x60'))
            .map(|b| b.to_ascii_lowercase())
            .collect::<Vec<_>>(),
    )
}
pub(crate) fn body(s: &str) -> &str {
    let mut q = s.trim();
    for p in [
        "### Question:",
        "### Problem:",
        "### Problem\n",
        "Problem Description:",
        "Problem\n",
        "Problem:",
        "Write a Python program to solve the following problem:",
        "Solve the following coding problem using the programming language python:",
    ] {
        if let Some(x) = q.strip_prefix(p) {
            q = x.trim()
        }
    }
    for p in [
        "\n### Format:",
        "\n### Answer",
        "\n### Solution",
        "\n### Analysis",
        "\n### Starter Code",
        "\nWrite Python code to solve",
        "\nPlease place the solution code",
    ] {
        if let Some((x, _)) = q.split_once(p) {
            q = x.trim()
        }
    }
    q
}
pub(crate) fn key(s: &str) -> u64 {
    let w = FlatWords::from_text(body(s));
    w.hash_range(0, w.len().min(65))
}
// The range downloader preallocates zeros. Keep only complete JSONL lines
// wholly within a downloaded extent, and persist original byte offsets.
fn partial_infinibyte() -> Result<Vec<PathBuf>> {
    use std::io::Read;
    let src = format!("{WORK}/infinibyte.part_01.jsonl.ppart");
    let size = fs::metadata(&src)?.len();
    let mut paths = vec![PathBuf::from(
        "dataset/v3_wsd_50b/cpt_v3_verified_sources/infinibyte/raw/infinibyte_part00_5gib.jsonl",
    )];
    let mut ranges = vec![];
    for start in (0..size).step_by(64 << 20) {
        let mut f = File::open(&src)?;
        f.seek(SeekFrom::Start(start))?;
        let mut b = vec![];
        f.take(64 << 20).read_to_end(&mut b)?;
        let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
        if end == 0 {
            break;
        }
        let Some(hi) = b[..end].iter().rposition(|&x| x == 10) else {
            continue;
        };
        let lo = if start == 0 {
            0
        } else {
            b.iter().position(|&x| x == 10).unwrap() + 1
        };
        if lo >= hi {
            continue;
        }
        let path = PathBuf::from(format!("{WORK}/part01_{start}.jsonl"));
        fs::write(&path, &b[lo..=hi])?;
        ranges.push(json!({"start":start+lo as u64,"end":start+hi as u64+1,"sha256":format!("{:x}",Sha256::digest(&b[lo..=hi])),"path":path}));
        paths.push(path);
    }
    fs::write(
        format!("{WORK}/inf/ranges.json"),
        serde_json::to_vec_pretty(&ranges)?,
    )?;
    Ok(paths)
}
pub(crate) fn files(dir: &str) -> Result<Vec<PathBuf>> {
    let mut v = vec![];
    for f in fs::read_dir(dir)? {
        let p = f?.path();
        if p.extension().is_some_and(|s| s == "jsonl") {
            v.push(p)
        }
    }
    v.sort();
    ensure!(!v.is_empty(), "no input in {dir}");
    Ok(v)
}
pub(crate) fn load_holdouts() -> Result<V3DecontamIndex> {
    let p = PathBuf::from(format!("{WORK}/holdouts.jsonl"));
    if !p.exists() {
        let mut f = BufWriter::new(File::create(&p)?);
        let mut seen = HashSet::new();
        for src in [
            format!("{SFT}/holdouts_v3_sft.jsonl"),
            "dataset/v3_wsd_50b/holdouts_v3.jsonl".into(),
        ] {
            for l in BufReader::new(File::open(src)?).lines() {
                let v: Value = serde_json::from_str(&l?)?;
                if seen.insert(v["text"].as_str().unwrap().to_owned()) {
                    writeln!(f, "{v}")?;
                }
            }
        }
        for n in 1..=3 {
            for l in BufReader::new(File::open(format!(
                "dataset/instinctv3_rlvr_v{n}/code_val_verified.jsonl"
            ))?)
            .lines()
            {
                let v: Value = serde_json::from_str(&l?)?;
                let q = body(v["user_prompt"].as_str().unwrap());
                if seen.insert(q.to_owned()) {
                    writeln!(
                        f,
                        "{}",
                        json!({"suite":"rlvr_val","text":q,"id":v["id"].to_string()})
                    )?;
                }
            }
        }
        f.flush()?;
    }
    let idx = V3DecontamIndex::from_file(&p)?;
    let (n, hits, by) = idx.self_test(&p)?;
    eprintln!("Holdout control {hits}/{n} {by:?}");
    ensure!(n == hits && by["lcb_v6"].0 >= 1055 && by.contains_key("rlvr_val"));
    Ok(idx)
}
pub(crate) fn family(s: &str) -> &'static str {
    const GROUPS: &[(&str, &[&str])] = &[
        (
            "range",
            &[
                "segment tree",
                "segmenttree",
                "fenwick",
                "sparse table",
                "binary indexed",
                "lazy propagation",
                "sqrt decomposition",
                "segtree",
            ],
        ),
        (
            "graph",
            &[
                "dijkstra",
                "topological",
                "shortest path",
                "strongly connected",
                "union-find",
                "union find",
                "disjoint set",
                "max flow",
                "kruskal",
                "adjacency",
                "bipartite",
                "bellman-ford",
                "tarjan",
                "dsu",
                "floyd-warshall",
                "connected component",
            ],
        ),
        (
            "tree",
            &[
                "subtree",
                "binary lifting",
                "lowest common ancestor",
                "tree dp",
                "tree diameter",
                "centroid decomposition",
                "heavy-light",
                "binary tree",
            ],
        ),
        (
            "dp",
            &[
                "dynamic programming",
                "memoiz",
                "knapsack",
                "dp[",
                "dp =",
                "digit dp",
                "bitmask dp",
                "longest increasing subsequence",
                "recurrence relation",
            ],
        ),
        (
            "strings",
            &[
                "rolling hash",
                "suffix array",
                "kmp",
                "trie(",
                "trienode",
                "prefix function",
                "z-function",
                "manacher",
                "palindrom",
                "aho-corasick",
                "suffix automaton",
            ],
        ),
        (
            "number",
            &[
                "modular inverse",
                "prime factor",
                "sieve",
                "gcd(",
                "euler's totient",
                "modular exponent",
                "chinese remainder",
                "divisors",
                "combinator",
                "binomial coefficient",
                "factorial",
                "inclusion-exclusion",
            ],
        ),
        (
            "search",
            &[
                "binary search",
                "bisect",
                "lower_bound",
                "meet-in-the-middle",
                "ternary search",
                "two pointers",
                "two-pointer",
                "sliding window",
                "monotonic stack",
                "monotonic queue",
            ],
        ),
        (
            "geometry",
            &[
                "convex hull",
                "cross product",
                "line segment",
                "euclidean distance",
                "polygon",
                "collinear",
            ],
        ),
        (
            "traversal",
            &[
                "bfs",
                "dfs",
                "breadth-first",
                "depth-first",
                "backtrack",
                "flood fill",
                "permutations(",
                "combinations(",
            ],
        ),
        (
            "greedy",
            &[
                "greedy",
                "heapq",
                "priority queue",
                "sweep line",
                "line sweep",
                "exchange argument",
                "interval scheduling",
            ],
        ),
        (
            "prefix",
            &[
                "prefix sum",
                "difference array",
                "cumulative sum",
                "suffix sum",
                "prefix xor",
                "partial sum",
            ],
        ),
        (
            "bits",
            &[
                "bitmask",
                "bitwise",
                "bit_count(",
                "bit length",
                "bit_length(",
                " xor ",
            ],
        ),
        (
            "counting",
            &[
                "hash map",
                "hash table",
                "hashmap",
                "counter(",
                "defaultdict(",
                "frequency map",
                "deque(",
                ".sort(",
                "sorted(",
            ],
        ),
    ];
    static AC: OnceLock<(aho_corasick::AhoCorasick, Vec<&str>)> = OnceLock::new();
    let (ac, names) = AC.get_or_init(|| {
        let mut pats = vec![];
        let mut ids = vec![];
        for &(name, p) in GROUPS {
            for &x in p {
                pats.push(x);
                ids.push(name);
            }
        }
        (
            AhoCorasickBuilder::new()
                .ascii_case_insensitive(true)
                .build(pats)
                .unwrap(),
            ids,
        )
    });
    ac.find_iter(s)
        .map(|m| m.pattern().as_usize())
        .min()
        .map_or("other", |i| names[i])
}
pub(crate) fn forbidden(t: &str) -> bool {
    static AC: OnceLock<aho_corasick::AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "alibaba",
                "阿里巴巴",
                "通义实验室",
                "as an ai",
                "i am claude",
                "i'm claude",
                "as a language model",
                "<|",
                "<tts_",
                "<answer>",
                "</answer>",
                "livecodebench",
                "humaneval",
                "mbpp+",
                "as an llm",
                "my training data",
                "my knowledge cutoff",
                "cannot solve this",
                "unable to solve",
                "incomplete solution",
                "this code is incorrect",
                "the problem is ambiguous",
                "incorrect problem statement",
                "the sample is wrong",
                "the samples are wrong",
                "doesn't match the sample",
                "the sample is incorrect",
                "problem is inconsistent",
                "the problem is ill-posed",
                "no valid solution can be provided",
            ])
            .unwrap()
    })
    .is_match(t)
}
fn scan(
    v: &Value,
    id: &IdentityFilter,
    ho: &V3DecontamIndex,
) -> std::result::Result<Value, &'static str> {
    let (rawq, rawa, r, src) = if v["source"] == "IIGroup/X-Coder-SFT-376k" {
        let (q, a) = v["text"]
            .as_str()
            .ok_or("schema")?
            .split_once("\n### Solution\n")
            .ok_or("schema")?;
        if v["examples_passed"].as_u64().unwrap_or(0) == 0 && v["upstream_verified_split"] != true {
            return Err("untested");
        }
        (q, a, v["analysis"].as_str().unwrap_or(""), "xcoder")
    } else if let Some(m) = v["messages"].as_array() {
        if m.len() != 2 || m[0]["role"] != "user" || m[1]["role"] != "assistant" {
            return Err("schema");
        }
        let a = m[1]["content"].as_str().ok_or("schema")?;
        let (r, a) = a.split_once("</think>").map_or(
            (m[1]["reasoning_content"].as_str().unwrap_or(""), a),
            |(r, a)| (r.trim().trim_start_matches("<think>"), a),
        );
        (
            m[0]["content"].as_str().ok_or("schema")?,
            a,
            r,
            v["source"].as_str().unwrap_or("infinibyte"),
        )
    } else {
        let m = v["conversations"].as_array().ok_or("schema")?;
        if m.len() != 2 || m[0]["from"] != "human" || m[1]["info"]["verify_score"] != 1.0 {
            return Err("unverified_am");
        }
        let (r, a) = m[1]["value"]
            .as_str()
            .ok_or("schema")?
            .split_once("</think>")
            .ok_or("unclosed")?;
        (
            m[0]["value"].as_str().ok_or("schema")?,
            a,
            r.trim().trim_start_matches("<think>"),
            "am",
        )
    };
    if !matches!(
        src,
        "xcoder"
            | "infinibyte"
            | "am"
            | "OpenCodeReasoning"
            | "OpenCodeReasoning-2"
            | "rStar-Coder"
            | "OpenCodeInstruct-Reasoning"
            | "TACO"
            | "apps"
            | "OpenCodeInstruct"
            | "AM-Thinking-v1"
    ) {
        return Err("source");
    }
    let q = sanitize_ultradata_turn(rawq);
    let q = body(&q);
    let a = sanitize_crlf(
        rawa.trim()
            .trim_start_matches("<answer>")
            .trim_end_matches("</answer>"),
    );
    if !(80..=13500).contains(&q.len()) || !(135..=18000).contains(&a.len()) {
        return Err("length");
    }
    if !a.contains("\x60\x60\x60")
        || has_non_python_fence(&a, true)
        || has_code_stub_placeholder(&a)
    {
        return Err("python");
    }
    let (blocks, unclosed) = extract_fenced_blocks_with_lang(&a);
    if unclosed
        || blocks.len() != 1
        || !matches!(blocks[0].0.as_str(), "python" | "python3" | "py" | "")
    {
        return Err("fence");
    }
    let code = blocks[0].1.trim();
    let lines = code
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        .count();
    if lines < 6
        || code.len() < 130
        || !["def ", "input(", "stdin", "open(0"]
            .iter()
            .any(|s| code.contains(s))
        || [
            "NotImplemented",
            "import requests",
            "import subprocess",
            "os.system(",
            "# TODO",
            "sys.stdin = open",
            "import socket",
            "__import__('os')",
            "exec(",
            "eval(input",
            "import pandas",
            "import numpy",
            "import scipy",
            "import matplotlib",
            "import sklearn",
        ]
        .iter()
        .any(|s| code.contains(s))
    {
        return Err("stub_or_dependency");
    }
    let fam = family(&a);
    if (fam == "other" && lines < 15) || (fam == "counting" && lines < 10) {
        return Err("low_signal");
    }
    if id.is_contaminated(q, false)
        || id.is_contaminated(&a, false)
        || forbidden(q)
        || forbidden(&a)
    {
        return Err("identity_or_conflict");
    }
    if has_special_token_or_corrupt(q)
        || has_special_token_or_corrupt(&a)
        || has_image_or_diagram_dep(q, false)
        || has_refusal_or_missing_ctx(&a)
        || has_editorial_leak(&a)
        || has_unrequested_cjk_leak(q, &a)
        || has_content_repetition(&a)
        || has_unclosed_code_fence(q)
    {
        return Err("noise");
    }
    if ho.is_contaminated(q, None) {
        return Err("holdout_prompt");
    }
    let r = r.trim();
    let r = if (1000..=56000).contains(&r.len())
        && !has_special_token_or_corrupt(r)
        && !id.is_contaminated(r, false)
        && !forbidden(r)
        && !has_give_up_trace(r)
        && !has_editorial_leak(r)
        && !has_unclosed_code_fence(r)
        && !has_unrequested_cjk_leak(q, r)
    {
        let low = r.to_ascii_lowercase();
        let pivots: usize = [
            "wait,",
            "but wait",
            "hold on",
            "hmm",
            "let me re-read",
            "i'm confused",
            "actually,",
        ]
        .iter()
        .map(|x| low.matches(x).count())
        .sum();
        if pivots <= 16 && pivots * 1000 <= r.len() + 2000 && r.matches("\x60\x60\x60").count() <= 6
        {
            sanitize_crlf(r)
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    if r.is_empty() && a.len() < code.len() + 180 && lines < 15 {
        return Err("thin_solution");
    }
    let code_key = norm(
        &code
            .lines()
            .map(|l| l.split('#').next().unwrap())
            .collect::<String>(),
    );
    Ok(
        json!({"q":q,"a":a,"r":r,"src":src,"id":v["uid"].as_str().or(v["uuid"].as_str()).or(v["source_id"].as_str()).unwrap_or(""),"family":fam,"lines":lines,"prompt":format!("{:016x}",key(q)),"code":format!("{code_key:032x}"),"norm":format!("{:032x}",norm(q))}),
    )
}

fn rstar(ho: &V3DecontamIndex, id: &IdentityFilter, dir: &str) -> Result<()> {
    use arrow_array::{Array, BooleanArray, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as Builder;
    let mut parts = vec![];
    for sub in ["synthetic_sft", "seed_sft"] {
        let mut paths = vec![];
        for f in fs::read_dir(format!("{SFT}/rstar_coder/{sub}"))? {
            let p = f?.path();
            if p.extension().is_some_and(|s| s == "parquet") {
                paths.push(p)
            }
        }
        paths.sort();
        for p in paths {
            let n = Builder::try_new(File::open(&p)?)?
                .metadata()
                .num_row_groups();
            for rg in 0..n {
                parts.push((p.clone(), sub, rg))
            }
        }
    }
    let t = Instant::now();
    let count = AtomicUsize::new(0);
    let reports=parts.par_iter().enumerate().map(|(i,(p,sub,rg))|->Result<Value>{
        let reader=Builder::try_new(File::open(p)?)?.with_row_groups(vec![*rg]).with_batch_size(128).build()?;
        let mut out=BufWriter::new(File::create(format!("{dir}/{i:04}.pool"))?);
        let mut ix=BufWriter::new(File::create(format!("{dir}/{i:04}.idx"))?);
        let mut off=0;let mut drops=BTreeMap::new();let mut n=0;let mut kept=0;let mut deep=0;let mut bytes=0;
        for b in reader{
            let b=b?;
            for j in 0..b.num_rows(){
                let col=|name:&str|b.column_by_name(name).and_then(|c|c.as_any().downcast_ref::<StringArray>()).filter(|c|!c.is_null(j)).map_or("",|c|c.value(j));
                let flag=|name:&str|b.column_by_name(name).and_then(|c|c.as_any().downcast_ref::<BooleanArray>()).is_some_and(|c|!c.is_null(j)&&c.value(j));
                let sc=col("starter_code").trim();let seed=col("seed_question");let mut q=col("question").to_string();
                let rowno=n;n+=1;
                if *sub=="seed_sft" && !(flag("verified") && (flag("is_passed")||!sc.is_empty())){*drops.entry("verification").or_insert(0usize)+=1;continue;}
                if !seed.is_empty() && ho.is_contaminated(seed,None){*drops.entry("holdout_seed").or_insert(0usize)+=1;continue;}
                if !sc.is_empty(){q.push_str(&format!("\n\nStarter code:\n\x60\x60\x60python\n{sc}\n\x60\x60\x60"))}
                let resp=col("response");if !resp.contains("</think>"){*drops.entry("unclosed").or_insert(0usize)+=1;continue;}
                let row=json!({"source":"rStar-Coder","uid":format!("{sub}:{rg}:{rowno}"),"messages":[{"role":"user","content":q},{"role":"assistant","content":resp}]});
                match scan(&row,id,ho){
                    Ok(mut v)=>{
                        v["offset"]=json!(rowno);
                        let q=v["q"].as_str().unwrap().len();let a=v["a"].as_str().unwrap().len();let r=v["r"].as_str().unwrap().len();
                        let line=serde_json::to_vec(&v)?;
                        writeln!(ix,"{off}\t{}\t{}\t{}\t{}\t{}\t{}\t{q}\t{a}\t{r}",line.len(),v["prompt"].as_str().unwrap(),v["code"].as_str().unwrap(),v["norm"].as_str().unwrap(),v["family"].as_str().unwrap(),v["lines"])?;
                        out.write_all(&line)?;out.write_all(b"\n")?;off+=line.len()+1;kept+=1;deep+=usize::from(r>0);bytes+=q+a+r;
                    },
                    Err(reason)=>*drops.entry(reason).or_insert(0usize)+=1,
                }
            }
        }
        out.flush()?;ix.flush()?;
        let c=count.fetch_add(1,Ordering::Relaxed)+1;
        if c%100==0 || c==parts.len(){eprintln!("rstar {c}/{} {:.1}s",parts.len(),t.elapsed().as_secs_f64());}
        Ok(json!({"path":p,"row_group":rg,"rows":n,"kept":kept,"deep":deep,"bytes":bytes,"drop":drops}))
    }).collect::<Result<Vec<_>>>()?;
    fs::write(
        format!("{dir}/scan.json"),
        serde_json::to_vec_pretty(
            &json!({"parts":reports,"identity_hits":id.keyword_hit_report(),"elapsed":t.elapsed().as_secs_f64()}),
        )?,
    )?;
    Ok(())
}
// Recover only analyses tied to the exact reviewed final answer. A source ID
// alone is insufficient because the upstream table contains multiple solutions.
fn xcoder_raw() -> Result<Vec<PathBuf>> {
    use arrow_array::{Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as Builder;
    use std::collections::HashMap;
    let root = "dataset/v3_wsd_50b/cpt_fresh_1219";
    let mut inputs = BTreeMap::<String, HashMap<usize, Value>>::new();
    for line in BufReader::new(File::open(format!("{root}/contest.jsonl"))?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let (name, num) = row["source_id"].as_str().unwrap().split_once('/').unwrap();
        inputs
            .entry(name.to_owned())
            .or_default()
            .insert(num.parse()?, row);
    }
    inputs
        .into_par_iter()
        .map(|(name, mut rows)| -> Result<PathBuf> {
            let path = PathBuf::from(format!("{WORK}/xcplus/{name}.jsonl"));
            let mut file = BufWriter::new(File::create(&path)?);
            let mut idx = 0;
            let mut found = 0;
            let mut eligible = 0;
            let r = Builder::try_new(File::open(format!("{root}/raw/{name}.parquet"))?)?
                .with_batch_size(96)
                .build()?;
            for b in r {
                let b = b?;
                let c = b
                    .column_by_name("response")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                for i in 0..c.len() {
                    idx += 1;
                    let Some(mut row) = rows.remove(&(idx - 1)) else {
                        continue;
                    };
                    let response = c.value(i);
                    if let Some((r, a)) = response.split_once("</think>") {
                        found += 1;
                        let answer = row["text"]
                            .as_str()
                            .unwrap()
                            .split_once("\n### Solution\n")
                            .unwrap()
                            .1;
                        if norm(a) == norm(answer) {
                            eligible += 1;
                            row["analysis"] = json!(r.trim().trim_start_matches("<think>").trim());
                        }
                    }
                    writeln!(file, "{row}")?;
                }
            }
            file.flush()?;
            ensure!(rows.is_empty());
            eprintln!("{name} {idx} raw rows, {found} closed, {eligible} exact");
            Ok(path)
        })
        .collect()
}
fn clean_analysis(q: &str, r: &str, id: &IdentityFilter) -> String {
    let r = r.trim();
    if (1000..=56000).contains(&r.len())
        && !has_special_token_or_corrupt(r)
        && !id.is_contaminated(r, false)
        && !forbidden(r)
        && !has_give_up_trace(r)
        && !has_editorial_leak(r)
        && !has_unclosed_code_fence(r)
        && !has_unrequested_cjk_leak(q, r)
    {
        let low = r.to_ascii_lowercase();
        let pivots: usize = [
            "wait,",
            "but wait",
            "hold on",
            "hmm",
            "let me re-read",
            "i'm confused",
            "actually,",
        ]
        .iter()
        .map(|x| low.matches(x).count())
        .sum();
        if pivots <= 16 && pivots * 1000 <= r.len() + 2000 && r.matches("\x60\x60\x60").count() <= 6
        {
            return sanitize_crlf(r);
        }
    }
    String::new()
}

fn scan_cpp(
    v: &Value,
    id: &IdentityFilter,
    ho: &V3DecontamIndex,
) -> std::result::Result<Value, &'static str> {
    let m = v["messages"].as_array().ok_or("schema")?;
    if m.len() != 2 || m[0]["role"] != "user" || m[1]["role"] != "assistant" {
        return Err("schema");
    }
    let rawq = m[0]["content"].as_str().ok_or("schema")?;
    let raw_asst = m[1]["content"].as_str().ok_or("schema")?;
    let (r, rawa) = raw_asst.split_once("</think>").map_or(
        (m[1]["reasoning_content"].as_str().unwrap_or(""), raw_asst),
        |(r, a)| (r.trim().trim_start_matches("<think>"), a),
    );
    let q = sanitize_ultradata_turn(rawq);
    let q = body(&q);
    let a = sanitize_crlf(
        rawa.trim()
            .trim_start_matches("<answer>")
            .trim_end_matches("</answer>"),
    );
    if !(80..=13500).contains(&q.len()) || !(180..=20000).contains(&a.len()) {
        return Err("length");
    }
    if !a.contains("\x60\x60\x60") || has_code_stub_placeholder(&a) {
        return Err("cpp");
    }
    let (blocks, unclosed) = extract_fenced_blocks_with_lang(&a);
    if unclosed
        || blocks.len() != 1
        || !matches!(blocks[0].0.as_str(), "cpp" | "c++" | "cc" | "cxx")
    {
        return Err("fence");
    }
    let code = blocks[0].1.trim();
    let lines = code
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim().starts_with("//"))
        .count();
    if lines < 10
        || code.len() < 180
        || (!code.contains("main(") && !code.contains("class Solution"))
        || code.matches('{').count() != code.matches('}').count()
        || code.matches('{').count() < 2
        || ["TODO", "system(", "popen(", "freopen("]
            .iter()
            .any(|s| code.contains(s))
    {
        return Err("stub_or_dependency");
    }
    let fam = family(&a);
    if (fam == "other" && lines < 18) || (fam == "counting" && lines < 12) {
        return Err("low_signal");
    }
    if id.is_contaminated(q, false)
        || id.is_contaminated(&a, false)
        || forbidden(q)
        || forbidden(&a)
    {
        return Err("identity_or_conflict");
    }
    if has_special_token_or_corrupt(q)
        || has_special_token_or_corrupt(&a)
        || has_image_or_diagram_dep(q, false)
        || has_refusal_or_missing_ctx(&a)
        || has_editorial_leak(&a)
        || has_unrequested_cjk_leak(q, &a)
        || has_content_repetition(&a)
        || has_unclosed_code_fence(q)
    {
        return Err("noise");
    }
    if ho.is_contaminated(q, None) {
        return Err("holdout_prompt");
    }
    let r = clean_analysis(q, r, id);
    if r.is_empty() && a.len() < code.len() + 180 && lines < 20 {
        return Err("thin_solution");
    }
    let code_key = norm(
        &code
            .lines()
            .map(|l| l.split("//").next().unwrap())
            .collect::<String>(),
    );
    Ok(json!({
        "q": q, "a": a, "r": r,
        "src": v["source"].as_str().unwrap_or("ud_cpp"),
        "id": v["uid"].as_str().or(v["uuid"].as_str()).unwrap_or(""),
        "family": fam, "lines": lines,
        "prompt": format!("{:016x}", key(q)),
        "code": format!("{code_key:032x}"),
        "norm": format!("{:032x}", norm(q))
    }))
}

fn scan_codeio(
    v: &Value,
    id: &IdentityFilter,
    ho: &V3DecontamIndex,
) -> std::result::Result<Value, &'static str> {
    let fb1 = v["feedback_1"].as_str().unwrap_or("");
    if !matches!(fb1, "Correct output!" | "Feasible input!") {
        return Err("unverified_codeio");
    }
    let q = sanitize_crlf(v["prompt"].as_str().ok_or("schema")?.trim());
    let a = sanitize_crlf(v["turn_1"].as_str().ok_or("schema")?.trim());
    if !(150..=14000).contains(&q.len()) || !(250..=18000).contains(&a.len()) {
        return Err("length");
    }
    if id.is_contaminated(&q, false)
        || id.is_contaminated(&a, false)
        || forbidden(&q)
        || forbidden(&a)
    {
        return Err("identity_or_conflict");
    }
    if has_special_token_or_corrupt(&q)
        || has_special_token_or_corrupt(&a)
        || has_refusal_or_missing_ctx(&a)
        || has_unrequested_cjk_leak(&q, &a)
        || has_content_repetition(&a)
        || has_unclosed_code_fence(&q)
        || has_unclosed_code_fence(&a)
    {
        return Err("noise");
    }
    if ho.is_contaminated(&q, None) {
        return Err("holdout_prompt");
    }
    let fam = family(&q);
    let lines = a.lines().count().min(80);
    let code_key = norm(&a);
    Ok(json!({
        "q": q, "a": a, "r": "",
        "src": "CodeIO",
        "id": "",
        "family": fam, "lines": lines,
        "prompt": format!("{:016x}", key(&q)),
        "code": format!("{code_key:032x}"),
        "norm": format!("{:032x}", norm(&q))
    }))
}

fn scan_math(
    v: &Value,
    id: &IdentityFilter,
    ho: &V3DecontamIndex,
) -> std::result::Result<Value, &'static str> {
    let m = v["messages"].as_array().ok_or("schema")?;
    if m.len() != 2 || m[0]["role"] != "user" || m[1]["role"] != "assistant" {
        return Err("schema");
    }
    let rawq = m[0]["content"].as_str().ok_or("schema")?;
    let raw_asst = m[1]["content"].as_str().ok_or("schema")?;
    let (r, rawa) = raw_asst.split_once("</think>").map_or(
        (m[1]["reasoning_content"].as_str().unwrap_or(""), raw_asst),
        |(r, a)| (r.trim().trim_start_matches("<think>"), a),
    );
    let q = sanitize_ultradata_turn(rawq);
    let q = body(&q);
    let a = sanitize_crlf(rawa.trim());
    if !(60..=8000).contains(&q.len()) || !(120..=16000).contains(&a.len()) {
        return Err("length");
    }
    if id.is_contaminated(q, false)
        || id.is_contaminated(&a, false)
        || forbidden(q)
        || forbidden(&a)
    {
        return Err("identity_or_conflict");
    }
    if has_special_token_or_corrupt(q)
        || has_special_token_or_corrupt(&a)
        || has_image_or_diagram_dep(q, true)
        || has_refusal_or_missing_ctx(&a)
        || has_unrequested_cjk_leak(q, &a)
        || has_content_repetition(&a)
    {
        return Err("noise");
    }
    if ho.is_contaminated(q, None) {
        return Err("holdout_prompt");
    }
    let r = clean_analysis(q, r, id);
    let mut fam = family(q);
    if fam == "other" {
        fam = "discrete";
    }
    let code_key = norm(&a);
    let lines = a.lines().count().min(80);
    Ok(json!({
        "q": q, "a": a, "r": r,
        "src": v["source"].as_str().unwrap_or("ud_math"),
        "id": v["uid"].as_str().unwrap_or(""),
        "family": fam, "lines": lines,
        "prompt": format!("{:016x}", key(q)),
        "code": format!("{code_key:032x}"),
        "norm": format!("{:032x}", norm(q))
    }))
}

fn col_str<'a>(b: &'a arrow_array::RecordBatch, name: &str, row: usize) -> &'a str {
    use arrow_array::{Array, LargeStringArray, StringArray};
    let Some(c) = b.column_by_name(name) else { return "" };
    if c.is_null(row) { return ""; }
    if let Some(a) = c.as_any().downcast_ref::<StringArray>() {
        return a.value(row);
    }
    if let Some(a) = c.as_any().downcast_ref::<LargeStringArray>() {
        return a.value(row);
    }
    ""
}

fn oci(ho: &V3DecontamIndex, id: &IdentityFilter, dir: &str) -> Result<()> {
    use arrow_array::{Array, Float64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as Builder;
    use parquet::arrow::ProjectionMask;
    let mut parts = vec![];
    let mut paths = vec![];
    for f in fs::read_dir("dataset/v3_wsd_50b/cpt_v3_verified_sources/opencodeinstruct/raw")? {
        let p = f?.path();
        if p.extension().is_some_and(|s| s == "parquet") {
            paths.push(p);
        }
    }
    paths.sort();
    for p in paths {
        let n = Builder::try_new(File::open(&p)?)?.metadata().num_row_groups();
        for rg in 0..n {
            parts.push((p.clone(), rg));
        }
    }
    let t = Instant::now();
    let count = AtomicUsize::new(0);
    let reports = parts.par_iter().enumerate().map(|(i, (p, rg))| -> Result<Value> {
        let bld = Builder::try_new(File::open(p)?)?;
        let schema = bld.parquet_schema().clone();
        let proj = ProjectionMask::columns(&schema, ["id", "input", "output", "average_test_score"]);
        let reader = bld.with_projection(proj).with_row_groups(vec![*rg]).with_batch_size(512).build()?;
        let mut out = BufWriter::new(File::create(format!("{dir}/{i:04}.pool"))?);
        let mut ix = BufWriter::new(File::create(format!("{dir}/{i:04}.idx"))?);
        let mut off = 0; let mut drops = BTreeMap::new(); let mut n = 0; let mut kept = 0; let mut bytes = 0;
        for b in reader {
            let b = b?;
            let scores = b.column_by_name("average_test_score").and_then(|c| c.as_any().downcast_ref::<Float64Array>());
            for j in 0..b.num_rows() {
                let rowno = n; n += 1;
                let sc = scores.filter(|s| !s.is_null(j)).map_or(0.0, |s| s.value(j));
                if sc < 0.999 {
                    *drops.entry("test_score_lt_1").or_insert(0usize) += 1;
                    continue;
                }
                let q = col_str(&b, "input", j);
                let a = col_str(&b, "output", j);
                let uid = col_str(&b, "id", j);
                let row = json!({"source": "OpenCodeInstruct", "uid": uid, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]});
                match scan(&row, id, ho) {
                    Ok(mut v) => {
                        v["offset"] = json!(rowno);
                        let ql = v["q"].as_str().unwrap().len(); let al = v["a"].as_str().unwrap().len();
                        let line = serde_json::to_vec(&v)?;
                        writeln!(ix, "{off}\t{}\t{}\t{}\t{}\t{}\t{}\t{ql}\t{al}\t0", line.len(), v["prompt"].as_str().unwrap(), v["code"].as_str().unwrap(), v["norm"].as_str().unwrap(), v["family"].as_str().unwrap(), v["lines"])?;
                        out.write_all(&line)?; out.write_all(b"\n")?; off += line.len() + 1; kept += 1; bytes += ql + al;
                    }
                    Err(reason) => *drops.entry(reason).or_insert(0usize) += 1,
                }
            }
        }
        out.flush()?; ix.flush()?;
        let c = count.fetch_add(1, Ordering::Relaxed) + 1;
        if c % 30 == 0 || c == parts.len() { eprintln!("oci {c}/{} {:.1}s", parts.len(), t.elapsed().as_secs_f64()); }
        Ok(json!({"path": p, "row_group": rg, "rows": n, "kept": kept, "deep": 0, "bytes": bytes, "drop": drops}))
    }).collect::<Result<Vec<_>>>()?;
    fs::write(format!("{dir}/scan.json"), serde_json::to_vec_pretty(&json!({"parts": reports, "identity_hits": id.keyword_hit_report(), "elapsed": t.elapsed().as_secs_f64()}))?)?;
    Ok(())
}

fn synth2(ho: &V3DecontamIndex, id: &IdentityFilter, dir: &str) -> Result<()> {
    use arrow_array::{Array, Float64Array, ListArray, StringArray, StructArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as Builder;
    let mut parts = vec![];
    let mut paths = vec![];
    for f in fs::read_dir("dataset/v3_wsd_50b/cpt_v3_verified_sources/synthetic2_verified/raw")? {
        let p = f?.path();
        if p.extension().is_some_and(|s| s == "parquet") {
            paths.push(p);
        }
    }
    paths.sort();
    for p in paths {
        let n = Builder::try_new(File::open(&p)?)?.metadata().num_row_groups();
        for rg in 0..n {
            parts.push((p.clone(), rg));
        }
    }
    let t = Instant::now();
    let reports = parts.par_iter().enumerate().map(|(i, (p, rg))| -> Result<Value> {
        let reader = Builder::try_new(File::open(p)?)?.with_row_groups(vec![*rg]).with_batch_size(256).build()?;
        let mut out = BufWriter::new(File::create(format!("{dir}/{i:04}.pool"))?);
        let mut ix = BufWriter::new(File::create(format!("{dir}/{i:04}.idx"))?);
        let mut off = 0; let mut drops = BTreeMap::new(); let mut n = 0; let mut kept = 0; let mut deep = 0; let mut bytes = 0;
        for b in reader {
            let b = b?;
            let rewards = b.column_by_name("reward").and_then(|c| c.as_any().downcast_ref::<Float64Array>());
            let msgs = b.column_by_name("messages").unwrap().as_any().downcast_ref::<ListArray>().unwrap();
            for j in 0..b.num_rows() {
                let rowno = n; n += 1;
                if rewards.filter(|r| !r.is_null(j)).map_or(0.0, |r| r.value(j)) < 0.999 {
                    *drops.entry("reward_lt_1").or_insert(0usize) += 1;
                    continue;
                }
                if msgs.is_null(j) { *drops.entry("schema").or_insert(0usize) += 1; continue; }
                let arr = msgs.value(j);
                let sa = arr.as_any().downcast_ref::<StructArray>().unwrap();
                let roles = sa.column_by_name("role").unwrap().as_any().downcast_ref::<StringArray>().unwrap();
                let contents = sa.column_by_name("content").unwrap().as_any().downcast_ref::<StringArray>().unwrap();
                let mut u = None; let mut a = None;
                for k in 0..sa.len() {
                    if roles.is_null(k) || contents.is_null(k) { continue; }
                    match roles.value(k) {
                        "user" => u = Some(contents.value(k)),
                        "assistant" => a = Some(contents.value(k)),
                        _ => {}
                    }
                }
                let (Some(q), Some(resp)) = (u, a) else { *drops.entry("schema").or_insert(0usize) += 1; continue; };
                let uid = col_str(&b, "problem_id", j);
                let row = json!({"source": "OpenCodeReasoning", "uid": uid, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]});
                match scan(&row, id, ho) {
                    Ok(mut v) => {
                        v["offset"] = json!(rowno);
                        v["src"] = json!("SYNTHETIC-2");
                        let ql = v["q"].as_str().unwrap().len(); let al = v["a"].as_str().unwrap().len(); let rl = v["r"].as_str().unwrap().len();
                        let line = serde_json::to_vec(&v)?;
                        writeln!(ix, "{off}\t{}\t{}\t{}\t{}\t{}\t{}\t{ql}\t{al}\t{rl}", line.len(), v["prompt"].as_str().unwrap(), v["code"].as_str().unwrap(), v["norm"].as_str().unwrap(), v["family"].as_str().unwrap(), v["lines"])?;
                        out.write_all(&line)?; out.write_all(b"\n")?; off += line.len() + 1; kept += 1; deep += usize::from(rl > 0); bytes += ql + al + rl;
                    }
                    Err(reason) => *drops.entry(reason).or_insert(0usize) += 1,
                }
            }
        }
        out.flush()?; ix.flush()?;
        Ok(json!({"path": p, "row_group": rg, "rows": n, "kept": kept, "deep": deep, "bytes": bytes, "drop": drops}))
    }).collect::<Result<Vec<_>>>()?;
    eprintln!("synth2 {} parts {:.1}s", parts.len(), t.elapsed().as_secs_f64());
    fs::write(format!("{dir}/scan.json"), serde_json::to_vec_pretty(&json!({"parts": reports, "identity_hits": id.keyword_hit_report(), "elapsed": t.elapsed().as_secs_f64()}))?)?;
    Ok(())
}

fn cf_cots(ho: &V3DecontamIndex, id: &IdentityFilter, dir: &str) -> Result<()> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as Builder;
    use parquet::arrow::ProjectionMask;
    let mut parts = vec![];
    let mut paths = vec![];
    for sub in ["solutions_py", "solutions_py_decontaminated"] {
        let pdir = PathBuf::from(format!("{SFT}/codeforces_cots/{sub}"));
        if !pdir.exists() { continue; }
        for f in fs::read_dir(pdir)? {
            let p = f?.path();
            if p.extension().is_some_and(|s| s == "parquet") { paths.push(p); }
        }
    }
    if paths.is_empty() {
        for f in fs::read_dir(format!("{SFT}/codeforces_cots"))? {
            let p = f?.path();
            if p.is_dir() {
                for g in fs::read_dir(p)? {
                    let q = g?.path();
                    if q.extension().is_some_and(|s| s == "parquet") { paths.push(q); }
                }
            } else if p.extension().is_some_and(|s| s == "parquet") {
                paths.push(p);
            }
        }
    }
    paths.sort();
    for p in paths {
        let n = Builder::try_new(File::open(&p)?)?.metadata().num_row_groups();
        for rg in 0..n { parts.push((p.clone(), rg)); }
    }
    let t = Instant::now();
    let reports = parts.par_iter().enumerate().map(|(i, (p, rg))| -> Result<Value> {
        let bld = Builder::try_new(File::open(p)?)?;
        let schema = bld.parquet_schema().clone();
        let proj = ProjectionMask::columns(&schema, ["id", "prompt", "generation", "finish_reason"]);
        let reader = bld.with_projection(proj).with_row_groups(vec![*rg]).with_batch_size(256).build()?;
        let mut out = BufWriter::new(File::create(format!("{dir}/{i:04}.pool"))?);
        let mut ix = BufWriter::new(File::create(format!("{dir}/{i:04}.idx"))?);
        let mut off = 0; let mut drops = BTreeMap::new(); let mut n = 0; let mut kept = 0; let mut deep = 0; let mut bytes = 0;
        for b in reader {
            let b = b?;
            for j in 0..b.num_rows() {
                let rowno = n; n += 1;
                if col_str(&b, "finish_reason", j) != "stop" {
                    *drops.entry("not_stop").or_insert(0usize) += 1;
                    continue;
                }
                let q = col_str(&b, "prompt", j);
                let resp = col_str(&b, "generation", j);
                let uid = col_str(&b, "id", j);
                let row = json!({"source": "OpenCodeReasoning", "uid": uid, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]});
                match scan(&row, id, ho) {
                    Ok(mut v) => {
                        v["offset"] = json!(rowno);
                        v["src"] = json!("codeforces_cots");
                        let ql = v["q"].as_str().unwrap().len(); let al = v["a"].as_str().unwrap().len(); let rl = v["r"].as_str().unwrap().len();
                        let line = serde_json::to_vec(&v)?;
                        writeln!(ix, "{off}\t{}\t{}\t{}\t{}\t{}\t{}\t{ql}\t{al}\t{rl}", line.len(), v["prompt"].as_str().unwrap(), v["code"].as_str().unwrap(), v["norm"].as_str().unwrap(), v["family"].as_str().unwrap(), v["lines"])?;
                        out.write_all(&line)?; out.write_all(b"\n")?; off += line.len() + 1; kept += 1; deep += usize::from(rl > 0); bytes += ql + al + rl;
                    }
                    Err(reason) => *drops.entry(reason).or_insert(0usize) += 1,
                }
            }
        }
        out.flush()?; ix.flush()?;
        Ok(json!({"path": p, "row_group": rg, "rows": n, "kept": kept, "deep": deep, "bytes": bytes, "drop": drops}))
    }).collect::<Result<Vec<_>>>()?;
    eprintln!("cf_cots {} parts {:.1}s", parts.len(), t.elapsed().as_secs_f64());
    fs::write(format!("{dir}/scan.json"), serde_json::to_vec_pretty(&json!({"parts": reports, "identity_hits": id.keyword_hit_report(), "elapsed": t.elapsed().as_secs_f64()}))?)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let tag = &args[1];
    let t = Instant::now();
    let dir = format!("{WORK}/{tag}");
    fs::create_dir_all(&dir)?;
    let ho = load_holdouts()?;
    let id = IdentityFilter::new();
    if tag == "rstar" {
        return rstar(&ho, &id, &dir);
    }
    if tag == "oci" {
        return oci(&ho, &id, &dir);
    }
    if tag == "synth2" {
        return synth2(&ho, &id, &dir);
    }
    if tag == "cf_cots" {
        return cf_cots(&ho, &id, &dir);
    }
    let mut paths = match tag.as_str() {
        "xcplus" => xcoder_raw()?,
        "inf" => partial_infinibyte()?,
        "xc" => vec![PathBuf::from(
            "dataset/v3_wsd_50b/cpt_fresh_1219/contest.jsonl",
        )],
        "ud" | "ud_cpp" => files(&format!("{SFT}/ultradata_sft_2605/data/think/Code"))?,
        "ud_math" => files(&format!("{SFT}/ultradata_sft_2605/data/think/Math"))?,
        "codeio" => files("dataset/v3_wsd_50b/cpt_v3_verified_sources/codeio/raw")?,
        "short" => files(&format!("{SFT}/ultradata_sft_2605/data/no_think/Code"))?,
        "am" => files(&format!("{SFT}/am_thinking_code"))?,
        "cascade" => files(&format!("{SFT}/nemotron_cascade_sft2_code"))?,
        _ => args[2..].iter().map(PathBuf::from).collect(),
    };
    paths.sort();
    ensure!(!paths.is_empty());
    let mut parts = vec![];
    for p in paths {
        let size = fs::metadata(&p)?.len();
        for start in (0..size).step_by(256 << 20) {
            parts.push((p.clone(), start, size.min(start + (256 << 20))));
        }
    }
    let count = AtomicUsize::new(0);
    let reports=parts.par_iter().enumerate().map(|(i,(p,start,end))|->Result<Value>{
        let mut f=BufReader::with_capacity(2<<20,File::open(p)?);
        let mut pos=*start;
        if pos!=0{f.seek(SeekFrom::Start(pos-1))?;pos=pos-1+f.skip_until(b'\n')? as u64;}
        let mut out=BufWriter::with_capacity(1<<20,File::create(format!("{dir}/{i:04}.pool"))?);
        let mut ix=BufWriter::new(File::create(format!("{dir}/{i:04}.idx"))?);
        let mut off=0;let mut drops=BTreeMap::new();let mut n=0;let mut kept=0;let mut deep=0;let mut bytes=0;
        let mut buf=String::new();
        while pos<*end{
            buf.clear();let len=f.read_line(&mut buf)?;if len==0{break}
            let row:Value=serde_json::from_str(&buf)?;
            let scanned = match tag.as_str() {
                "ud_cpp" => scan_cpp(&row, &id, &ho),
                "codeio" => scan_codeio(&row, &id, &ho),
                "ud_math" => scan_math(&row, &id, &ho),
                _ => scan(&row, &id, &ho),
            };
            match scanned{
                Ok(mut v)=>{
                    v["offset"]=json!(pos);
                    let q=v["q"].as_str().unwrap().len();let a=v["a"].as_str().unwrap().len();let r=v["r"].as_str().unwrap().len();
                    let line=serde_json::to_vec(&v)?;
                    writeln!(ix,"{off}\t{}\t{}\t{}\t{}\t{}\t{}\t{q}\t{a}\t{r}",line.len(),v["prompt"].as_str().unwrap(),v["code"].as_str().unwrap(),v["norm"].as_str().unwrap(),v["family"].as_str().unwrap(),v["lines"])?;
                    out.write_all(&line)?;out.write_all(b"\n")?;off+=line.len()+1;kept+=1;deep+=usize::from(r>0);bytes+=q+a+r;
                },
                Err(reason)=>*drops.entry(reason).or_insert(0usize)+=1,
            }
            pos+=len as u64;n+=1;
        }
        out.flush()?;ix.flush()?;
        let c=count.fetch_add(1,Ordering::Relaxed)+1;
        if c%10==0 || c==parts.len(){eprintln!("{tag} {c}/{} {:.1}s {:.1} MiB/s",parts.len(),t.elapsed().as_secs_f64(),c as f64*256./t.elapsed().as_secs_f64());}
        Ok(json!({"path":p,"start":start,"end":end,"rows":n,"kept":kept,"deep":deep,"bytes":bytes,"drop":drops}))
    }).collect::<Result<Vec<_>>>()?;
    fs::write(
        format!("{dir}/scan.json"),
        serde_json::to_vec_pretty(
            &json!({"parts":reports,"identity_hits":id.keyword_hit_report(),"elapsed":t.elapsed().as_secs_f64()}),
        )?,
    )?;
    Ok(())
}

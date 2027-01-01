//! CPU-only follow-up to sft_ssp_v6. Never modifies the active corpus.
//! Run "screen" before "stage2". Only verified evaluation records are eligible.
#![allow(dead_code)]
#[path = "../src/v3/decontam.rs"]
mod decontam;
use anyhow::{ensure, Result};
use decontam::{FlatWords, V3DecontamIndex};
use rayon::prelude::*;
use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
const SOURCE: &str = "dataset/ssp_repair_sources";
const S1: &str = "dataset/instinctv3_sft_ssp_v6_16k";
const S2: &str = "dataset/instinctv3_sft_ssp_v6_32k";
const RL: &str = "dataset/instinctv3_rlvr_v4";
const NEW: &str = "dataset/instinctv3_rlvr_v5";
const HOLD: &str = "dataset/v3_sft_sources/holdouts_v3_sft.jsonl";
fn files(p: impl AsRef<Path>) -> Vec<PathBuf> {
    let mut files = fs::read_dir(p)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
        .collect::<Vec<_>>();
    files.sort();
    assert!(!files.is_empty());
    files
}
fn lines(p: impl AsRef<Path>) -> impl Iterator<Item = String> {
    BufReader::new(File::open(p).unwrap())
        .lines()
        .map(Result::unwrap)
}
fn parse(l: &str) -> V {
    serde_json::from_str(l).unwrap()
}
fn strv<'a>(v: &'a V, k: &str) -> &'a str {
    v[k].as_str().unwrap_or_default()
}
fn key(x: &[u8]) -> u64 {
    u64::from_le_bytes(Sha256::digest(x)[..8].try_into().unwrap())
}
fn body(s: &str) -> &str {
    let mut s = s.trim().trim_start_matches("### Question:").trim();
    for m in [
        "### Format:",
        "### Answer:",
        "### Starter Code:",
        "\x60\x60\x60python",
    ] {
        s = s.split(m).next().unwrap().trim_end();
    }
    s
}
fn users(v: &V) -> Vec<&str> {
    if let Some(s) = v["user_prompt"].as_str() {
        return vec![s];
    }
    v["conversations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "user")
        .map(|m| strv(m, "content"))
        .collect()
}
fn tests(v: &V) -> u64 {
    key(json!([v["inputs"], v["outputs"], v["test_code"]])
        .to_string()
        .as_bytes())
}
fn parts(s: &str) -> (u64, u64) {
    let w = FlatWords::from_text(body(s));
    (w.hash_range(0, w.len()), w.hash_range(0, w.len().min(32)))
}
#[derive(Default)]
struct Index {
    exact: HashMap<u64, Vec<usize>>,
    prefix: HashMap<u64, Vec<usize>>,
    gram: HashMap<u64, Vec<usize>>,
    tests: HashMap<u64, Vec<usize>>,
    ids: HashMap<String, Vec<usize>>,
    func: HashMap<String, Vec<usize>>,
}
impl Index {
    fn add(&mut self, i: usize, v: &V) {
        let s = strv(v, "user_prompt");
        let (a, b) = parts(s);
        self.exact.entry(a).or_default().push(i);
        self.prefix.entry(b).or_default().push(i);
        self.ids
            .entry(strv(v, "id").to_owned())
            .or_default()
            .push(i);
        self.tests.entry(tests(v)).or_default().push(i);
        if let Some(f) = v["fn_name"].as_str().filter(|f| f.len() >= 5) {
            self.func.entry(f.to_string()).or_default().push(i);
        }
        let w = FlatWords::from_text(body(s));
        for g in (12..w.len())
            .map(|j| w.hash_range(j - 12, j + 1))
            .collect::<HashSet<_>>()
        {
            self.gram.entry(g).or_default().push(i)
        }
    }
    fn collect(&self, v: &V, hits: &mut HashSet<usize>) {
        if v.get("inputs").is_some() {
            if let Some(ids) = self.tests.get(&tests(v)) {
                hits.extend(ids)
            }
            if let Some(ids) = self.ids.get(strv(v, "id")) {
                hits.extend(ids)
            }
            if let Some(ids) = self.func.get(strv(v, "fn_name")) {
                hits.extend(ids)
            }
        }
        for s in users(v) {
            for f in s.split("def ").skip(1) {
                if let Some(ids) = self.func.get(f.split('(').next().unwrap().trim()) {
                    hits.extend(ids)
                }
            }
            let w = FlatWords::from_text(body(s));
            if let Some(ids) = self.exact.get(&w.hash_range(0, w.len())) {
                hits.extend(ids)
            }
            if let Some(ids) = self.prefix.get(&w.hash_range(0, w.len().min(32))) {
                hits.extend(ids)
            }
            let mut matched = HashMap::new();
            for j in 12..w.len() {
                let g = w.hash_range(j - 12, j + 1);
                if let Some(ids) = self.gram.get(&g).filter(|ids| ids.len() <= 2) {
                    for &i in ids {
                        if *matched.entry(i).or_insert(g) != g {
                            hits.insert(i);
                        }
                    }
                }
            }
        }
    }
}
fn guard() -> Result<V3DecontamIndex> {
    let g = V3DecontamIndex::from_file(Path::new(HOLD))?;
    let (ok, n, _) = g.self_test(Path::new(HOLD))?;
    ensure!(ok == n && n == 18299);
    Ok(g)
}
fn screen() -> Result<()> {
    let g = guard()?;
    let mut cand = vec![];
    let mut idx = Index::default();
    let mut raw = 0;
    for src in ["abc", "lc", "apps"] {
        let path = Path::new(SOURCE).join(src).join("verified.jsonl");
        for l in lines(&path) {
            raw += 1;
            let r = parse(&l);
            let q = strv(&r, "user_prompt");
            ensure!(r["wasi_preverified"] == true && !strv(&r, "ref_solution").is_empty());
            if g.is_contaminated(q, None) || g.is_contaminated_assistant(strv(&r, "ref_solution")) {
                continue;
            }
            let mut matches = HashSet::new();
            idx.collect(&r, &mut matches);
            if !matches.is_empty() {
                continue;
            }
            idx.add(cand.len(), &r);
            cand.push(r)
        }
    }
    let mut paths = vec![];
    for d in fs::read_dir("dataset")? {
        let d = d?.path();
        if d.file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("instinctv3_sft_")
            && d.join("train_jsonl").is_dir()
        {
            paths.extend(files(d.join("train_jsonl")));
        }
    }
    for i in 1..=4 {
        let d = PathBuf::from(format!("dataset/instinctv3_rlvr_v{i}"));
        paths.extend(files(d).into_iter().filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("code_")
        }));
    }
    for p in [
        "dataset/instinctv3_sft_pilot8m_16k/train.jsonl",
        "dataset/muse_glimmer_15_wasi_sft/verified_sft.jsonl",
        "dataset/instinctv3_sdpo_v1/sdpo_audited_clean.jsonl",
        "dataset/instinctv2_rlvr_compcode_v1/train_verified.jsonl",
        "dataset/instinctv3_target16m_s19/pool.jsonl",
    ] {
        if Path::new(p).exists() {
            paths.push(PathBuf::from(p))
        }
    }
    for d in fs::read_dir("eval")? {
        let p = d?.path().join("verified_passing_traces.jsonl");
        if p.exists() {
            paths.push(p)
        }
    }
    for d in [S1, S2] {
        ensure!(paths.iter().any(|p| p.starts_with(d)))
    }
    paths.sort();
    let start = Instant::now();
    let stats: Vec<_> = paths
        .par_iter()
        .map(|p| {
            let mut hits = HashSet::new();
            let mut n = 0;
            for s in lines(p) {
                let r = parse(&s);
                idx.collect(&r, &mut hits);
                n += 1;
            }
            (n, hits)
        })
        .collect();
    let rejected: HashSet<_> = stats.iter().flat_map(|x| x.1.iter().copied()).collect();
    let mut kept = vec![];
    let mut counts = BTreeMap::new();
    for (i, r) in cand.iter().enumerate() {
        if !rejected.contains(&i) {
            kept.push(r);
            *counts
                .entry(format!("{}/{}", r["platform"], r["difficulty"]))
                .or_insert(0) += 1
        }
    }
    println!(
        "raw {raw} screened {} kept {} {counts:?} in {:.2}s",
        cand.len(),
        kept.len(),
        start.elapsed().as_secs_f64()
    );
    let d = Path::new(SOURCE);
    let mut w = BufWriter::new(File::create(d.join("clean.jsonl"))?);
    for r in kept {
        writeln!(w, "{r}")?
    }
    w.flush()?;
    fs::write(
        d.join("overlap.json"),
        serde_json::to_vec_pretty(
            &json!({"raw":raw,"holdout_self_test":18299,"after_benchmark_and_internal_dedup":cand.len(),"removed_overlaps":rejected.len(),"supply":counts,"compared":paths.iter().zip(stats).map(|(p,(n,h))|json!({"path":p,"rows":n,"matches":h.len()})).collect::<Vec<_>>()}),
        )?,
    )?;
    Ok(())
}
fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("screen") => screen(),
        _ => anyhow::bail!("expected screen"),
    }
}

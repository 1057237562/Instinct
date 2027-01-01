//! Audit post-prune transfer from Stage 1 by payload, prompt and response content.
//! Run from repo root. Use a new output directory under tmp/. The .cases files contain raw prompts and code.
#![recursion_limit = "256"]
#[allow(dead_code, unused_attributes, unused_imports)]
#[path = "audit_stage2_ssp.rs"]
mod audit;
use anyhow::{ensure, Context, Result};
use clap::Parser;
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "dataset/instinctv3_sft_ssp_v6_16k")]
    prior: PathBuf,
    #[arg(long)]
    source: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 20)]
    threads: usize,
}
fn lines(path: &Path) -> Result<impl Iterator<Item = std::io::Result<String>>> {
    Ok(BufReader::with_capacity(1 << 20, File::open(path)?).lines())
}
type Key = [u8; 32];
fn hash(s: &str) -> Key {
    Sha256::digest(s.as_bytes()).into()
}
fn canonical(s: &str) -> String {
    let mut t = audit::extract_question_body(s.trim());
    for suffix in [
        "Now solve the problem by providing the code.",
        "The input will be given via stdin and the output should be printed to stdout by your code.",
        "Now solve the problem and return the code.",
    ] {
        t = t.strip_suffix(suffix).unwrap_or(t).trim();
    }
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}
fn shards(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = fs::read_dir(root.join("train_jsonl"))?
        .map(|f| f.map(|x| x.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|p| p.extension().is_some_and(|s| s == "jsonl"));
    files.sort();
    ensure!(!files.is_empty(), "empty source");
    Ok(files)
}
fn fields(v: &Value) -> Result<(&str, &str, &str)> {
    let a = v["conversations"].as_array().context("chat")?;
    let last = a.last().context("empty")?;
    let u = a
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .and_then(|x| x["content"].as_str())
        .unwrap_or("");
    Ok((
        u,
        last["reasoning_content"].as_str().unwrap_or(""),
        last["content"].as_str().unwrap_or(""),
    ))
}
fn main() -> Result<()> {
    let args = Args::parse();
    fs::create_dir(&args.out)?;
    let t = std::time::Instant::now();
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    let all: Vec<_> = shards(&args.prior)?
        .par_iter()
        .map(|f| -> Result<_> {
            let mut part = Vec::new();
            for l in lines(f)? {
                let l = l?;
                let v: Value = serde_json::from_str(&l)?;
                let (u, r, a) = fields(&v)?;
                let code = audit::extract_last_python_code(a);
                part.push((
                    hash(&l),
                    hash(&canonical(u)),
                    hash(r.trim()),
                    hash(code.trim()),
                ));
            }
            Ok(part)
        })
        .collect::<Result<_>>()?;
    let n: usize = all.iter().map(Vec::len).sum();
    let expected: Value =
        serde_json::from_reader(File::open(args.prior.join("build.report.json"))?)?;
    ensure!(expected["selected_rows"] == n, "incomplete prior");
    let (mut raw, mut questions, mut rc, mut codes) = (
        HashSet::new(),
        HashSet::new(),
        HashSet::new(),
        HashSet::new(),
    );
    for (a, b, c, d) in all.into_iter().flatten() {
        raw.insert(a);
        questions.insert(b);
        rc.insert(c);
        codes.insert(d);
    }
    eprintln!(
        "{n} prior records, {} distinct in {:?}",
        raw.len(),
        t.elapsed()
    );
    let totals: Vec<_> = shards(&args.source)?
        .par_iter()
        .map(|f| -> Result<_> {
            let name = f.file_name().unwrap();
            let mut meta = lines(&args.source.join("provenance").join(name))?;
            let mut w = BufWriter::new(File::create(args.out.join(name))?);
            let mut cases =
                BufWriter::new(File::create(args.out.join(name).with_extension("cases"))?);
            let mut cnt = 0;
            for l in lines(f)? {
                let l = l?;
                let v: Value = serde_json::from_str(&l)?;
                let p: Value = serde_json::from_str(&meta.next().context("missing provenance")??)?;
                let (u, r, a) = fields(&v)?;
                let code = audit::extract_last_python_code(a);
                let h = hash(&l);
                let q = canonical(u);
                let qh = hash(&q);
                let lane = p["lane"].as_str().context("lane")?;
                let coding = lane.starts_with("compcode_") || lane.starts_with("onpolicy_");
                let sha = format!("{:x}", Sha256::digest(l.as_bytes()));
                if let Some(s) = p["sha256"].as_str() {
                    ensure!(sha == s, "provenance mismatch {:?} {cnt}", f);
                }
                let words = audit::tokenize_digit_norm_words(r);
                let tail = audit::digit_norm_u5(&words[words.len().saturating_sub(1024)..]);
                let piv = audit::restart_pivot_ac().find_iter(r).count();
                let out = json!({
                    "sha": sha,
                    "raw": raw.contains(&h),
                    "question": questions.contains(&qh),
                    "same_rc": !r.trim().is_empty() && rc.contains(&hash(r.trim())),
                    "same_code": !code.trim().is_empty() && codes.contains(&hash(code.trim())),
                    "question_key": format!("{:x}", Sha256::digest(q.as_bytes())),
                    "code_sha": format!("{:x}", Sha256::digest(code.as_bytes())),
                    "tail": (tail * 10000.).floor() as u32,
                    "pivots": piv,
                    "has_rc": !r.trim().is_empty(),
                    "has_code": !code.is_empty(),
                    "last_role": v["conversations"].as_array().unwrap().last().unwrap()["role"]
                });
                writeln!(w, "{out}")?;
                if coding && !lane.contains("debug") {
                    let case = json!({
                        "sha": sha, "user": u, "code": code, "lane": lane,
                        "source": p["source"], "fn": p["is_fn"]
                    });
                    writeln!(cases, "{case}")?;
                }
                cnt += 1;
            }
            ensure!(meta.next().is_none(), "extra provenance");
            w.flush()?;
            cases.flush()?;
            Ok(cnt)
        })
        .collect::<Result<_>>()?;
    eprintln!(
        "{} records in {:?}",
        totals.iter().sum::<usize>(),
        t.elapsed()
    );
    Ok(())
}

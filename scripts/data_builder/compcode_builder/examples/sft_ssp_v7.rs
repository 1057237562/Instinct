//! Inventory and select a separate Stage 2 pilot. All inputs are immutable.
//! Run from the repository root. See the Stage 2 repair report for commands.
#![recursion_limit = "256"]
#[allow(dead_code, unused_attributes)]
#[path = "audit_stage2_ssp.rs"]
mod audit;
use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Instant,
};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 20)]
    threads: usize,
    #[command(subcommand)]
    cmd: Cmd,
}
#[derive(Subcommand)]
enum Cmd {
    Build {
        #[arg(long)]
        original: PathBuf,
        #[arg(long)]
        fresh: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        budget: usize,
        #[arg(long, default_value_t = 20270101)]
        seed: u64,
    },
    Index {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "dataset/instinctv3_sft_ssp_v6_16k")]
        prior: PathBuf,
    },
}
fn lines(p: &Path) -> Result<impl Iterator<Item = std::io::Result<String>>> {
    Ok(BufReader::with_capacity(
        1 << 20,
        File::open(p).with_context(|| p.display().to_string())?,
    )
    .lines())
}
fn shards(p: &Path) -> Result<Vec<PathBuf>> {
    let mut v = fs::read_dir(p)?
        .map(|x| x.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    v.retain(|p| p.extension().is_some_and(|s| s == "jsonl"));
    v.sort();
    ensure!(!v.is_empty(), "empty input {:?}", p);
    Ok(v)
}
fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
#[derive(Deserialize)]
struct Prov {
    lane: String,
    source: String,
    tokens: usize,
    reasoning_tokens: usize,
    is_fn: bool,
    problem_hash: String,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
struct Row {
    file: String,
    line: usize,
    sha: String,
    ph: String,
    source: String,
    lane: String,
    tokens: usize,
    rc: usize,
    is_fn: bool,
    seen: bool,
    prior: usize,
    tier: u8,
    cf: i32,
    origin: String,
    pivots: usize,
    tail: u32,
    gate: String,
    test: Option<String>,
}
#[derive(Default)]
struct Prior {
    hashes: HashSet<String>,
    counts: HashMap<String, usize>,
}
fn load_prior(dir: &Path) -> Result<Prior> {
    let files = shards(&dir.join("train_jsonl"))?;
    let mut all = Prior::default();
    let parts: Vec<_> = files
        .par_iter()
        .map(|p| -> Result<_> {
            let mut h = vec![];
            let mut pv = lines(&dir.join("provenance").join(p.file_name().unwrap()))?;
            for l in lines(p)? {
                let pr: Prov = serde_json::from_str(&pv.next().context("missing provenance")??)?;
                h.push((digest(l?.as_bytes()), pr.problem_hash));
            }
            ensure!(pv.next().is_none(), "extra provenance");
            Ok(h)
        })
        .collect::<Result<_>>()?;
    let mut n = 0;
    for (h, ph) in parts.into_iter().flatten() {
        all.hashes.insert(h);
        *all.counts.entry(ph).or_default() += 1;
        n += 1;
    }
    let report: Value = serde_json::from_reader(File::open(dir.join("build.report.json"))?)?;
    ensure!(report["selected_rows"] == n, "Stage 1 incomplete");
    eprintln!("Stage 1: {n} rows, {} distinct SHA256", all.hashes.len());
    Ok(all)
}
fn hygiene(u: &str, code: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    let interactive=R.get_or_init(||Regex::new(r"(?i)\binteractive (task|problem|challenge|question)|\b(problem|task) is interactive|interaction protocol|interactor|flush (the |your )?output|after (each|every) query.{0,50}flush").unwrap());
    !interactive.is_match(u) && !code.contains("flush=True") && !code.contains("stdout.flush(")
}
fn limit(rc: usize) -> usize {
    match rc {
        0..=4500 => 4,
        4501..=8500 => 6,
        8501..=14500 => 8,
        _ => 10,
    }
}
fn body(s: &str) -> &str {
    let t = audit::extract_question_body(s.trim());
    let t = t
        .strip_suffix("Now solve the problem by providing the code.")
        .unwrap_or(t)
        .trim();
    let t=t.strip_suffix("The input will be given via stdin and the output should be printed to stdout by your code.").unwrap_or(t).trim();
    let mut t = t;
    for marker in [
        "Please place the solution code in the following format:",
        "Write Python code to solve the problem.",
        "Your solution should implemented in the function ",
        "Now solve the problem and return the code.",
        "Use the provided function signature.",
    ] {
        if let Some((a, b)) = t.rsplit_once(marker) {
            if b.len() < 240 && a.len() > 60 {
                t = a.trim();
            }
        }
    }
    t
}
fn question_key(s: &str) -> String {
    digest(
        body(s)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .as_bytes(),
    )
}
fn norm_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
fn strip_io(text: &str) -> &str {
    for marker in [
        "\nInput\n",
        "\n-----Input-----",
        "\n------ Input Format",
        "\nSample Input",
        "Sample Input 1:",
        "\nConstraints\n",
        "\n### Constraints",
        "\n----Examples-----",
    ] {
        if let Some(pos) = text.find(marker) {
            let prefix = text[..pos].trim();
            if prefix.len() >= 120 {
                return prefix;
            }
        }
    }
    text
}
struct ValGuard {
    exact: HashSet<String>,
    prefix: HashSet<String>,
    ng13: HashSet<String>,
}
impl ValGuard {
    fn from_paths(paths: &[&Path]) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut prefix = HashSet::new();
        let mut seen_cores = HashSet::new();
        let mut df: HashMap<String, usize> = HashMap::new();
        for p in paths {
            if !p.is_file() {
                continue;
            }
            for l in lines(p)? {
                let l = l?;
                if l.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&l)?;
                for key in ["user_prompt", "prompt", "question", "question_content", "text"] {
                    if let Some(raw) = v.get(key).and_then(|x| x.as_str()) {
                        let b = body(raw);
                        let ws = norm_words(b);
                        if ws.len() >= 6 {
                            let joined = ws.join(" ");
                            exact.insert(digest(joined.as_bytes()));
                            if joined.len() >= 200 {
                                prefix.insert(joined[..200].to_owned());
                            }
                        }
                        let cws = norm_words(strip_io(b));
                        if cws.len() >= 13 && seen_cores.insert(digest(cws.join(" ").as_bytes())) {
                            let mut doc_g = HashSet::new();
                            for w in cws.windows(13) {
                                doc_g.insert(digest(w.join(" ").as_bytes()));
                            }
                            for g in doc_g {
                                *df.entry(g).or_default() += 1;
                            }
                        }
                    }
                }
            }
        }
        let ng13 = df
            .into_iter()
            .filter_map(|(g, c)| (c == 1).then_some(g))
            .collect();
        Ok(Self {
            exact,
            prefix,
            ng13,
        })
    }
    fn hits(&self, user: &str) -> bool {
        let b = body(user);
        let ws = norm_words(b);
        if ws.len() >= 6 {
            let joined = ws.join(" ");
            if self.exact.contains(&digest(joined.as_bytes())) {
                return true;
            }
            if joined.len() >= 200 && self.prefix.contains(&joined[..200]) {
                return true;
            }
        }
        let cws = norm_words(strip_io(b));
        cws.windows(13)
            .any(|w| self.ng13.contains(&digest(w.join(" ").as_bytes())))
    }
}
fn index(dir: &Path, prior: &Path, out: &Path) -> Result<()> {
    let now = Instant::now();
    fs::create_dir(out)?;
    let prev = load_prior(prior)?;
    let oracle = audit::load_external_oracle(Path::new("."))?;
    let val_guard = ValGuard::from_paths(&[
        Path::new("dataset/instinctv3_rlvr_v4/code_val_verified.jsonl"),
        Path::new("dataset/ssp_repair_sources/clean.jsonl"),
    ])?;
    eprintln!(
        "ValGuard: {} exact, {} prefix, {} unique 13-grams",
        val_guard.exact.len(),
        val_guard.prefix.len(),
        val_guard.ng13.len()
    );
    let mut tests = HashMap::new();
    for l in lines(Path::new(
        "dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl",
    ))? {
        let v: Value = serde_json::from_str(&l?)?;
        let k = (
            question_key(v["user_prompt"].as_str().context("prompt")?),
            v["is_fn_call"] == true,
        );
        let id = v["id"].as_str().context("id")?.to_owned();
        tests.entry(k).and_modify(|v| *v = None).or_insert(Some(id));
    }
    let files = shards(&dir.join("train_jsonl"))?;
    let stats:Vec<_>=files.par_iter().map(|p|->Result<_>{
 let name=p.file_name().unwrap().to_str().unwrap();
 let mut pv=lines(&dir.join("provenance").join(name))?;
 let mut w=BufWriter::new(File::create(out.join(name))?);
 let mut codes=BufWriter::new(File::create(out.join(format!("{name}.code")))?);
 let mut n=0;let mut toks=0;
 for (line,l) in lines(p)?.enumerate(){
 let raw=l?;let pr:Prov=serde_json::from_str(&pv.next().context("missing provenance")??)?;
 let sha=digest(raw.as_bytes());
 let prior=prev.counts.get(&pr.problem_hash).copied().unwrap_or(0);
 let mut r=Row{file:name.into(),line,seen:prev.hashes.contains(&sha),sha,prior,ph:pr.problem_hash,
 source:pr.source,lane:pr.lane,tokens:pr.tokens,rc:pr.reasoning_tokens,is_fn:pr.is_fn,
 tier:0,cf:0,origin:"unknown".into(),pivots:0,tail:10000,gate:String::new(),test:None};
 let v:Value=serde_json::from_str(&raw)?;
 let msgs=v["conversations"].as_array().context("chat")?;
 let last=msgs.last().context("empty chat")?;
 let user=msgs.iter().rev().find(|m|m["role"]=="user").and_then(|m|m["content"].as_str()).unwrap_or("");
 let rc=last["reasoning_content"].as_str().unwrap_or("");
 let ans=last["content"].as_str().unwrap_or("");
 let is_code=r.lane.starts_with("compcode_")||r.lane=="onpolicy_verified_rlvr_sdpo";
 let is_problem=is_code && !r.lane.contains("debug");
 if !rc.is_empty(){
 let words=audit::tokenize_digit_norm_words(rc);
 r.tail=(10000.0*audit::digit_norm_u5(&words[words.len().saturating_sub(1024)..])).floor() as u32;
 r.pivots=audit::restart_pivot_ac().find_iter(rc).count();
 }
 if is_problem{
 let (tier,cf,origin)=oracle.full_match(body(user),&r.ph);
 r.tier=tier;r.cf=cf;r.origin=origin.into();
 r.test=tests.get(&(question_key(user),r.is_fn)).cloned().flatten();
 }
 let code=audit::extract_last_python_code(ans);
 r.gate=if is_code && val_guard.hits(user) {"val_leak"}
 else if is_code && prior>=6 {"prior_cap"}
 else if r.lane.starts_with("compcode_think") && (rc.is_empty()||r.rc==0) {"missing_thought"}
 else if is_code && !hygiene(user,&code) {"interactive"}
 else if is_problem && code.trim().is_empty() {"missing_code"}
 else if r.rc>26000 || (!is_code && r.rc>2500) {"overlength"}
 else if r.pivots>limit(r.rc) {"pivots"}
 else if r.tail<8500 {"tail"}
 else if r.cf>=2500 || r.tier==5 {"too_hard"}
 else if r.rc>4500 && r.tier==1 {"long_easy"}
 else if r.rc>4500 && r.source=="r1_0528:opc-sft-stage2" {"long_opc"}
 else if r.rc>8500 && r.source=="ud_think:rStar-Coder" && r.tier==0 {"long_unmatched"}
 else {""}.into();
 if r.gate.is_empty() && is_code {
 writeln!(codes,"{}",json!({"sha":r.sha,"test":r.test,"code":code,"ph":r.ph,"is_fn":r.is_fn,"lane":r.lane,"tier":r.tier,"rc":r.rc,"seen":r.seen,"source":r.source}))?;
 }
 writeln!(w,"{}",serde_json::to_string(&r)?)?;
 n+=1;toks+=r.tokens;
 }
 ensure!(pv.next().is_none(),"extra provenance");
 w.flush()?;codes.flush()?;Ok((n,toks))
 }).collect::<Result<_>>()?;
    let n: usize = stats.iter().map(|x| x.0).sum();
    let toks: usize = stats.iter().map(|x| x.1).sum();
    let rep: Value = serde_json::from_reader(File::open(dir.join("build.report.json"))?)?;
    ensure!(
        rep["selected_rows"] == n && rep["selected_tokens"] == toks,
        "source totals mismatch"
    );
    fs::write(
        out.join("complete.json"),
        json!({"dir":dir,"rows":n,"tokens":toks,"seconds":now.elapsed().as_secs_f64()}).to_string(),
    )?;
    eprintln!(
        "indexed {n} documents / {toks} tokens in {:?}",
        now.elapsed()
    );
    Ok(())
}
fn main() -> Result<()> {
    let a = Args::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads)
        .build_global()?;
    match a.cmd {
        Cmd::Index { source, prior, out } => index(&source, &prior, &out),
        Cmd::Build {
            original,
            fresh,
            output,
            budget,
            seed,
        } => build(&original, &fresh, &output, budget, seed),
    }
}

#[derive(Clone)]
struct Pick {
    row: Row,
    root: PathBuf,
    bucket: String,
    evidence: &'static str,
    rank: String,
}
fn bucket(r: &Row) -> &'static str {
    if r.lane == "onpolicy_verified_rlvr_sdpo" {
        return "onpolicy";
    }
    if !r.lane.starts_with("compcode_") {
        return "anchor";
    }
    match r.rc {
        0 => "direct",
        1..=4500 => "short",
        4501..=8500 => "deep",
        8501..=14500 => "long",
        _ => "extreme",
    }
}
fn sibling_ok(n: usize, min: usize) -> bool {
    n * 2 <= min * 3 && !(n > 8500 && min <= 4500)
}
fn eligible(r: &Row, fresh: bool, pass: bool) -> Option<&'static str> {
    if !r.gate.is_empty() {
        return None;
    }
    if bucket(r) == "anchor" {
        return Some("retention");
    }
    if r.lane.contains("debug") {
        return None;
    }
    if r.rc > 8500 && !(2..=4).contains(&r.tier) {
        return None;
    }
    if r.rc > 14500 && !pass {
        return None;
    }
    if pass {
        return Some("wasi");
    }
    if r.test.is_some() {
        return None;
    }
    if fresh && r.source == "rstar:seed_passed" {
        return Some("source_pass");
    }
    if fresh && r.source == "synthetic2:prime_rl_code" {
        return Some("source_reward");
    }
    None
}
fn load_index(
    index: &Path,
    fresh: bool,
    seed: u64,
    prior_min: &mut HashMap<String, usize>,
) -> Result<Vec<Pick>> {
    let meta: Value = serde_json::from_reader(File::open(index.join("complete.json"))?)?;
    let dir = PathBuf::from(meta["dir"].as_str().context("input")?);
    let mut checks = HashSet::new();
    let mut pass = HashMap::new();
    let tests = digest(&fs::read(
        "dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl",
    )?);
    for l in lines(&index.join("verdicts.jsonl"))? {
        let v: Value = serde_json::from_str(&l?)?;
        ensure!(v["tests_sha"] == tests, "test suite changed");
        if v["passed"] == true
            && v["status"] == "passed"
            && v["tests"] == v["tests_passed"]
            && v["tests"].as_u64().unwrap_or(0) > 0
        {
            pass.insert(
                v["sha"].as_str().context("sha")?.to_owned(),
                v["problem"].as_str().context("test")?.to_owned(),
            );
        }
    }
    let mut rows = vec![];
    let mut tokens = 0;
    for file in shards(index)?.into_iter().filter(|p| {
        p.file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("part-")
    }) {
        for l in lines(&file.with_extension("jsonl.checks"))? {
            let l = l?;
            if let Some(id) = l.strip_suffix(" ok") {
                checks.insert(id.to_owned());
            }
        }
        for l in lines(&file)? {
            let row: Row = serde_json::from_str(&l?)?;
            tokens += row.tokens;
            let passed = pass
                .get(&row.sha)
                .is_some_and(|id| Some(id) == row.test.as_ref());
            let evidence = if checks.contains(&row.sha) || bucket(&row) == "anchor" {
                eligible(&row, fresh, passed).unwrap_or("excluded")
            } else {
                "excluded"
            };
            if row.rc > 0
                && (passed
                    || (fresh
                        && matches!(
                            row.source.as_str(),
                            "rstar:seed_passed" | "synthetic2:prime_rl_code"
                        )
                        && row.test.is_none()))
            {
                let m = prior_min.entry(row.ph.clone()).or_insert(row.rc);
                *m = (*m).min(row.rc);
            }
            let rank = digest(format!("{}:{}", seed, row.sha).as_bytes());
            rows.push(Pick {
                bucket: bucket(&row).into(),
                row,
                root: dir.clone(),
                evidence,
                rank,
            });
        }
    }
    ensure!(
        meta["rows"] == rows.len() && meta["tokens"] == tokens,
        "incomplete inventory"
    );
    Ok(rows)
}
fn summary(rows: &[Pick]) -> Value {
    let sums = |f: fn(&Pick) -> bool| {
        rows.iter()
            .filter(|p| f(p))
            .map(|p| p.row.tokens)
            .sum::<usize>()
    };
    let mut sources: BTreeMap<&str, usize> = BTreeMap::new();
    let mut lanes: BTreeMap<&str, usize> = BTreeMap::new();
    let mut checks: BTreeMap<&str, usize> = BTreeMap::new();
    for x in rows {
        *sources.entry(&x.row.source).or_default() += x.row.tokens;
        *lanes.entry(&x.bucket).or_default() += x.row.tokens;
        *checks.entry(x.evidence).or_default() += x.row.tokens;
    }
    json!({"rows":rows.len(),"unique_problems":rows.iter().map(|p|&p.row.ph).collect::<HashSet<_>>().len(),
 "tokens":sums(|_|true),"replay":sums(|p|p.row.seen),"previous_problem":sums(|p|p.row.prior!=0),
 "fn_tokens":sums(|p|p.row.is_fn),"rated_mh":sums(|p|(2..=4).contains(&p.row.tier)),
 "tokens_by_source":sources,"tokens_by_lane":lanes,"tokens_by_evidence":checks})
}
fn emit(dir: &Path, picks: &mut [Pick], seed: u64, budget: usize, control: bool) -> Result<()> {
    let jdir = dir.join("train_jsonl");
    let pdir = dir.join("provenance");
    fs::create_dir_all(&jdir)?;
    fs::create_dir_all(&pdir)?;
    let mut needed: BTreeMap<PathBuf, HashMap<usize, usize>> = BTreeMap::new();
    picks.sort_by(|a, b| a.rank.cmp(&b.rank));
    for (i, p) in picks.iter().enumerate() {
        let f = p.root.join("train_jsonl").join(&p.row.file);
        ensure!(
            needed.entry(f).or_default().insert(p.row.line, i).is_none(),
            "duplicate input"
        );
    }
    let result:Vec<Vec<_>>=needed.par_iter().map(|(file,want)|->Result<_>{
 let mut items=vec![];
 let mut provenance=lines(&file.parent().unwrap().parent().unwrap().join("provenance").join(file.file_name().unwrap()))?;
 for (idx,line) in lines(file)?.enumerate(){
 let l=line?;
 let raw_prov=provenance.next().context("missing provenance")??;
 if let Some(&n)=want.get(&idx){
 let p=&picks[n];
 ensure!(digest(l.as_bytes())==p.row.sha,"payload changed");
 let mut prov:Value=serde_json::from_str(&raw_prov)?;
 ensure!(prov["problem_hash"]==p.row.ph && prov["tokens"]==p.row.tokens,"provenance mismatch");
 prov["v7"]=json!({"source_dir":p.root,"file":p.row.file,"row_zero_based":idx,"sha256":p.row.sha,"lane":p.bucket,"verification":p.evidence,
 "test_id":p.row.test,"tier":audit::tier_name(p.row.tier),"origin":p.row.origin,"cf_rating":p.row.cf,"restart_markers":p.row.pivots,
 "tail_unique_5gram":p.row.tail as f64/10000.0,"stage1_same_payload":p.row.seen,"stage1_same_problem_rows":p.row.prior});
 items.push((n,l,prov));
 }
 }
 ensure!(items.len()==want.len(),"missing row"); Ok(items)
 }).collect::<Result<_>>()?;
    let mut flat: Vec<_> = result.into_iter().flatten().collect();
    flat.sort_unstable_by_key(|x| x.0);
    let count = 4;
    let mut hashes = BufWriter::new(File::create(dir.join("used_payload_hashes.txt"))?);
    let mut files = BTreeMap::new();
    for i in 0..count {
        let file = format!("part-{i:02}.jsonl");
        let mut jw = BufWriter::new(File::create(jdir.join(&file))?);
        let mut pw = BufWriter::new(File::create(pdir.join(&file))?);
        for (n, l, pr) in flat.iter().skip(i).step_by(count) {
            writeln!(jw, "{l}")?;
            writeln!(pw, "{pr}")?;
            let b = Sha256::digest(l.as_bytes());
            writeln!(hashes, "{:016x}", u64::from_le_bytes(b[..8].try_into()?))?;
            ensure!(picks[*n].row.sha == pr["v7"]["sha256"], "order mismatch");
        }
        jw.flush()?;
        pw.flush()?;
        for path in [jdir.join(&file), pdir.join(&file)] {
            files.insert(
                path.strip_prefix(dir)?.to_owned(),
                digest(&fs::read(&path)?),
            );
        }
    }
    hashes.flush()?;
    let mut report = summary(picks);
    report["selected_tokens"] = report["tokens"].clone();
    report["selected_rows"] = report["rows"].clone();
    report["control"] = json!(control);
    report["target_tokens"] = json!(budget);
    report["seed"] = json!(seed);
    report["shards"] = json!(files);
    let mut detail = BTreeMap::new();
    for k in picks
        .iter()
        .map(|x| x.bucket.clone())
        .collect::<HashSet<_>>()
    {
        let sub: Vec<_> = picks.iter().filter(|x| x.bucket == k).cloned().collect();
        detail.insert(k, summary(&sub));
    }
    report["selection"] = json!(detail);
    fs::write(
        dir.join("build.report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

// All budgets are in the source builder's token accounting. Actual packed
// valid and supervised token totals must be checked by the native packer.
fn build(original: &Path, fresh: &Path, output: &Path, budget: usize, seed: u64) -> Result<()> {
    ensure!(
        budget >= 1_000_000 && !output.exists(),
        "choose a fresh output and at least 1M tokens"
    );
    let mut shortest = HashMap::new();
    // Stage 1 attestations supply a conservative upper bound on useful sibling length.
    for file in shards(Path::new("dataset/instinctv3_sft_ssp_v6_16k/provenance"))? {
        for l in lines(&file)? {
            let pr: Prov = serde_json::from_str(&l?)?;
            if pr.reasoning_tokens > 0
                && (pr.lane.starts_with("onpolicy_")
                    || matches!(
                        pr.source.as_str(),
                        "rstar:seed_passed" | "synthetic2:prime_rl_code"
                    ))
            {
                let n = shortest
                    .entry(pr.problem_hash)
                    .or_insert(pr.reasoning_tokens);
                *n = (*n).min(pr.reasoning_tokens);
            }
        }
    }
    let old = load_index(original, false, seed, &mut shortest)?;
    let extra = load_index(fresh, true, seed, &mut shortest)?;
    let mut pool: Vec<_> = old
        .iter()
        .chain(extra.iter())
        .filter(|x| {
            let r = &x.row;
            x.evidence != "excluded"
                && (r.rc == 0 || shortest.get(&r.ph).is_none_or(|&m| sibling_ok(r.rc, m)))
        })
        .cloned()
        .collect();
    pool.sort_by_cached_key(|x| {
        (
            x.row.seen,
            x.row.tier < 2,
            x.evidence != "wasi",
            x.row.prior > 0,
            x.row.pivots,
            x.rank.clone(),
        )
    });
    let mut dup = HashSet::new();
    pool.retain(|p| dup.insert(p.row.sha.clone()));
    let mut pilot = Vec::new();
    let mut used = HashSet::new();
    let mut problem = HashMap::new();
    let mut replay = 0;
    let mut complete = true;
    for (bucket, percent, fn_percent) in [
        ("extreme", 10, 25),
        ("long", 20, 25),
        ("deep", 25, 35),
        ("short", 25, 63),
        ("direct", 10, 50),
        ("onpolicy", 5, 0),
        ("anchor", 5, 0),
    ] {
        let target = budget * percent / 100;
        let group: Vec<_> = pool.iter().filter(|x| x.bucket == bucket).collect();
        eprintln!(
            "{}: {} candidates, {} tokens, {} fn",
            bucket,
            group.len(),
            group.iter().map(|p| p.row.tokens).sum::<usize>(),
            group
                .iter()
                .filter(|x| x.row.is_fn)
                .map(|p| p.row.tokens)
                .sum::<usize>()
        );
        let mut total = 0;
        let mut func = 0;
        let mut anchor_counts = HashMap::<String, usize>::new();
        // Request the interface target first. Do not duplicate rows to fill it.
        for only_fn in [true, false] {
            for round in 1..=2 {
                for &x in &group {
                    let r = &x.row;
                    if only_fn && (!r.is_fn || func >= target * fn_percent / 100) {
                        continue;
                    }
                    if total >= target
                        || used.contains(&r.sha)
                        || (total + r.tokens).abs_diff(target) >= target - total
                    {
                        continue;
                    }
                    if r.seen && (replay + r.tokens) * 100 > budget * 29 {
                        continue;
                    }
                    let count = problem.get(&r.ph).copied().unwrap_or(0);
                    if count >= round || (bucket != "anchor" && count + r.prior >= 6) {
                        continue;
                    }
                    if bucket == "anchor" {
                        let share = match r.lane.as_str() {
                            "math_reasoning_combo" => 32,
                            "en_stem_and_if" => 22,
                            "zh_bilingual" => 22,
                            "tool_calling" => 22,
                            "identity_instinct" => 4,
                            _ => 0,
                        };
                        let assigned = anchor_counts.entry(r.lane.clone()).or_default();
                        if count > 0 || *assigned + r.tokens > target * share / 100 {
                            continue;
                        }
                        *assigned += r.tokens;
                    }
                    problem.insert(r.ph.clone(), count + 1);
                    total += r.tokens;
                    if r.seen {
                        replay += r.tokens;
                    }
                    if r.is_fn {
                        func += r.tokens;
                    }
                    used.insert(r.sha.clone());
                    pilot.push(x.clone());
                }
            }
        }
        complete &= total.abs_diff(target) * 20 <= target;
        eprintln!("picked {total}/{target}, fn {func}");
    }
    let mut control = vec![];
    let mut groups = BTreeMap::<String, Vec<Pick>>::new();
    for mut p in old {
        p.bucket = p.row.lane.clone();
        p.evidence = "original_control";
        groups.entry(p.bucket.clone()).or_default().push(p);
    }
    let total: usize = groups.values().flatten().map(|x| x.row.tokens).sum();
    let pilot_total: usize = pilot.iter().map(|p| p.row.tokens).sum();
    eprintln!("pilot {pilot_total}, replay {replay}, {} rows", pilot.len());
    ensure!(
        complete && pilot_total.abs_diff(budget) * 100 <= budget && replay * 10 <= pilot_total * 3,
        "not enough admissible supply for target, or excessive replay"
    );
    for (_, mut group) in groups {
        group.sort_by(|a, b| a.rank.cmp(&b.rank));
        let target = pilot_total * group.iter().map(|x| x.row.tokens).sum::<usize>() / total;
        let mut taken = 0;
        for p in group {
            if taken >= target {
                break;
            }
            if (taken + p.row.tokens).abs_diff(target) < target - taken {
                taken += p.row.tokens;
                control.push(p);
            }
        }
    }
    let control_total: usize = control.iter().map(|p| p.row.tokens).sum();
    ensure!(
        control_total.abs_diff(pilot_total) * 100 <= pilot_total,
        "control mismatch"
    );
    fs::create_dir(output)?;
    emit(&output.join("pilot"), &mut pilot, seed, budget, false)?;
    emit(&output.join("control"), &mut control, seed, budget, true)?;
    eprintln!(
        "saved {} pilot and {} control tokens",
        pilot_total, control_total
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thresholds() {
        assert_eq!(
            [4500, 4501, 8500, 8501, 14500, 14501].map(limit),
            [4, 6, 6, 8, 8, 10]
        );
        assert!(sibling_ok(6000, 4000));
        assert!(!sibling_ok(6001, 4000));
        assert!(!hygiene("This is an interactive problem.", "print(1)"));
        assert!(!hygiene("x", "print(x,flush=True)"));
    }
    #[test]
    fn full_prompt_identity() {
        let p="Solve this nontrivial example carefully using the following input and output requirements.";
        assert_eq!(
            question_key(p),
            question_key(&format!("### Question:\n{p}\n\n### Format: custom"))
        );
        assert_ne!(
            question_key(p),
            question_key(&format!("{p} Return the opposite answer."))
        );
    }
    #[test]
    fn val_guard_dedups_duplicate_files() {
        let tmp = std::env::temp_dir().join("sft_ssp_v7_val_guard_test.jsonl");
        let stmt = "Two bored soldiers are playing card war with a special deck numbered from one to n where every card value is unique.";
        fs::write(&tmp, format!("{{\"user_prompt\": \"### Question:\\n{stmt}\\n\\n### Format: stdio\"}}\n")).unwrap();
        let g = ValGuard::from_paths(&[tmp.as_path(), tmp.as_path()]).unwrap();
        let _ = fs::remove_file(&tmp);
        assert!(!g.ng13.is_empty(), "duplicate val files must not cancel 13-grams");
        assert!(g.hits(&format!("Title: Card War\nProblem Description: {stmt} Extra suffix.")));
        assert!(!g.hits("Completely unrelated graph coloring task with vertices and weighted edges."));
    }
}

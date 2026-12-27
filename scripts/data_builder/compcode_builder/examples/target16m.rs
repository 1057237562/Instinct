//! Run from the repo root with --manifest-path scripts/data_builder/compcode_builder/Cargo.toml.
//! Match archived solutions to real execution tests. Emit metadata, never tests, for selection.
#![allow(dead_code)]
#[path = "../src/v3/decontam.rs"]
mod decontam;
#[path = "../src/v3/quality.rs"]
mod quality;
use anyhow::{ensure, Result};
use quality::*;
use rayon::prelude::*;
use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tokenizers::Tokenizer;
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
fn lines(p: &Path) -> impl Iterator<Item = String> {
    BufReader::new(File::open(p).unwrap())
        .lines()
        .map(Result::unwrap)
}
fn files(p: &Path) -> Vec<PathBuf> {
    let mut f: Vec<_> = fs::read_dir(p)
        .unwrap()
        .map(|a| a.unwrap().path())
        .filter(|n| n.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    f.sort();
    f
}
fn key(s: &str) -> String {
    s.split("### Format:")
        .next()
        .unwrap()
        .split("\x60\x60\x60python")
        .next()
        .unwrap()
        .trim()
        .trim_start_matches("### Question:")
        .chars()
        .filter(|x| x.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .take(180)
        .collect()
}

// Project the candidate pool into small solver records. Keep large messages on
// disk and materialize only the chosen rows in the Python experiment driver.
fn metadata(root: &Path) -> Result<()> {
    let input = root.join("pool.jsonl");
    let mut output = BufWriter::new(File::create(root.join("choices.jsonl"))?);
    let mut reader = BufReader::new(File::open(&input)?);
    let mut offset = 0;
    let complexity = regex::Regex::new(
        r"(?i)complexity|\bO\s*\(|invariant|dynamic programming|binary search|shortest path",
    )
    .unwrap();
    let words = regex::Regex::new(r"[a-zA-Z_#]+").unwrap();
    let digits = regex::Regex::new(r"\d+").unwrap();
    loop {
        let mut batch = vec![];
        for _ in 0..1024 {
            let mut line = String::new();
            let size = reader.read_line(&mut line)?;
            if size == 0 {
                break;
            }
            batch.push((offset, line));
            offset += size;
        }
        if batch.is_empty() {
            break;
        }
        let compact: Vec<_> = batch
            .par_iter()
            .map(|(pos, line)| {
                let mut r: V = serde_json::from_str(line).unwrap();
                let c = r.as_object_mut().unwrap().remove("conversations").unwrap();
                let answer = &c[2];
                let thought = answer["reasoning_content"].as_str().unwrap_or("");
                let final_text = answer["content"].as_str().unwrap();
                let text = digits.replace_all(thought, "#").to_lowercase();
                let toks: Vec<_> = words.find_iter(&text).map(|w| w.as_str()).collect();
                let uniqueness = |t: &[&str]| -> f64 {
                    if t.len() < 30 {
                        return 1.;
                    }
                    let seen: HashSet<_> = t.windows(5).collect();
                    seen.len() as f64 / (t.len() - 4) as f64
                };
                let mut score = uniqueness(&toks);
                score = score.min(uniqueness(&toks[toks.len().saturating_sub(320)..]));
                r["u5"] = json!(score);
                r["offset"] = json!(pos);
                r["thinking"] = json!(!thought.is_empty());
                r["algorithm"] = json!(complexity.is_match(thought));
                r["plain"] = json!(
                    final_text.trim().starts_with("\x60\x60\x60python")
                        && final_text.ends_with("\x60\x60\x60")
                );
                r["trace_id"] = json!(format!(
                    "{:x}",
                    Sha256::digest(format!("{}{}", thought, final_text))
                ));
                r.to_string()
            })
            .collect();
        for row in compact {
            writeln!(output, "{row}")?;
        }
    }
    ensure!(offset as u64 == fs::metadata(&input)?.len());
    output.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    let start = Instant::now();
    let root = Path::new("dataset/instinctv3_target16m_s19");
    if std::env::args().nth(1).as_deref() == Some("metadata") {
        return metadata(root);
    }
    let hold = Path::new("dataset/v3_sft_sources/holdouts_v3_sft.jsonl");
    let tok = Tokenizer::from_file("model_v3/tokenizer.json").unwrap();
    let guard = decontam::V3DecontamIndex::from_file(hold)?;
    let (ok, n, _) = guard.self_test(hold)?;
    ensure!(ok == n && n == 18299);
    let identity = IdentityFilter::new();
    let read = |p: &str| {
        lines(Path::new(p))
            .map(|s| serde_json::from_str::<V>(&s).unwrap())
            .collect::<Vec<_>>()
    };
    let tests = read("dataset/instinctv3_rlvr_v3/code_train.jsonl");
    let val = read("dataset/instinctv3_rlvr_v3/code_val_verified.jsonl");
    let valkeys: HashSet<_> = val
        .iter()
        .map(|r| key(r["user_prompt"].as_str().unwrap()))
        .collect();
    let mut index = HashMap::new();
    let mut ambig = HashSet::new();
    for (i, r) in tests.iter().enumerate() {
        let k = key(r["user_prompt"].as_str().unwrap());
        if index.insert(k.clone(), i).is_some() {
            ambig.insert(k);
        }
    }
    let mut inputs = vec![];
    for d in [
        "instinctv3_sft_budget16k_v5",
        "instinctv3_sft_ultrahard_32k_v1",
    ] {
        let b = Path::new("dataset").join(d);
        for f in files(&b.join("train_jsonl")) {
            inputs.push((
                f.clone(),
                Some(b.join("provenance").join(f.file_name().unwrap())),
                "external",
            ))
        }
    }
    for f in files(&root.join("evidence")) {
        inputs.push((f, None, "student"))
    }
    let mut past: Vec<_> = fs::read_dir("eval")?
        .map(|d| d.unwrap().path().join("verified_passing_traces.jsonl"))
        .filter(|p| p.exists())
        .collect();
    past.sort();
    for f in past {
        inputs.push((f, None, "student"))
    }
    for (p, role) in [
        ("muse_glimmer_15_wasi_sft/verified_sft.jsonl", "muse"),
        ("minicpm5_wasi_distill_smoke/verified_sft.jsonl", "minicpm"),
        ("instinctv3_sdpo_v1/sdpo_audited_clean.jsonl", "sdpo"),
    ] {
        inputs.push((Path::new("dataset").join(p), None, role));
    }
    let mut out = BufWriter::new(File::create(root.join("pool.jsonl"))?);
    let mut audit = vec![];
    let mut total = 0;
    let process = |(p, prov, kind): &(PathBuf, Option<PathBuf>, &str)| {
        let mut records = vec![];
        let mut budget = 0usize;
        let mut rows = 0;
        let mut meta = prov.as_ref().map(|f| lines(f));
        let hash = |s: &str| format!("{:x}", Sha256::digest(s.as_bytes()));
        for (pos, line) in lines(p).enumerate() {
            rows += 1;
            let data: V = serde_json::from_str(&line).unwrap();
            let orig = if let Some(ref mut m) = meta {
                let v: V = serde_json::from_str(&m.next().unwrap()).unwrap();
                let n = v["tokens"].as_u64().unwrap() as usize;
                budget += n;
                if n > 16384
                    || v["source"].as_str().unwrap_or("").contains("onpolicy")
                    || v["source"].as_str().unwrap_or("").contains("muse")
                {
                    continue;
                }
                v
            } else {
                budget += line.len();
                let mut v = data.clone();
                v.as_object_mut().unwrap().remove("conversations");
                v
            };
            let Some(c) = data["conversations"].as_array() else {
                continue;
            };
            if c.len() != 3 || c[1]["role"] != "user" || c[2]["role"] != "assistant" {
                continue;
            }
            let question = c[1]["content"].as_str().unwrap();
            let k = key(question);
            let Some(&idx) = index.get(&k) else { continue };
            if k.len() < 35 || ambig.contains(&k) || valkeys.contains(&k) {
                continue;
            }
            let t = &tests[idx];
            let id = t["id"].as_str().unwrap();
            if orig
                .get("problem_id")
                .or(orig.get("id"))
                .is_some_and(|v| v != id)
            {
                continue;
            }
            if t["inputs"].as_array().unwrap().len() < 2
                && t["test_code"].as_str().unwrap_or("").is_empty()
            {
                continue;
            }
            let user = t["user_prompt"].as_str().unwrap();
            let sys = t["system_prompt"].as_str().unwrap();
            let a = c[2]["content"].as_str().unwrap().trim();
            let r = c[2]["reasoning_content"].as_str().unwrap_or("").trim();
            if a.matches("\x60\x60\x60").count() != 2
                || !a.contains("\x60\x60\x60python")
                || has_special_token_or_corrupt(a)
                || has_special_token_or_corrupt(r)
                || has_malformed_think_tag(r)
                || has_unclosed_code_fence(r)
                || has_give_up_trace(r)
                || has_content_repetition(r)
                || has_refusal_or_missing_ctx(a)
                || has_editorial_leak(r)
                || has_code_stub_placeholder(a)
            {
                continue;
            }
            if !r.is_empty() && (r.len() < 96 || check_reasoning_quality(r, false).is_err()) {
                continue;
            }
            let ans = format!("{r}\n{a}");
            if identity.is_contaminated(&ans, false)
                || identity.is_contaminated(user, false)
                || guard.is_contaminated(user, None)
                || guard.is_contaminated_assistant(&ans)
            {
                continue;
            }
            let text=format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n{r}\n</think>\n\n{a}<|im_end|>\n");
            let n = tok.encode(text, true).unwrap().len();
            if n > 16384 {
                continue;
            }
            let generated = tok.encode(ans, false).unwrap().len();
            if generated > 14000 {
                continue;
            }
            let mut assistant = json!({"role":"assistant","content":a});
            if !r.is_empty() {
                assistant["reasoning_content"] = json!(r)
            }
            let messages =
                json!([{"role":"system","content":sys},{"role":"user","content":user},assistant]);
            let code = a
                .split("\x60\x60\x60python")
                .nth(1)
                .unwrap()
                .split("\x60\x60\x60")
                .next()
                .unwrap()
                .trim();
            records.push(json!({
     "file":p,"row":pos+1,"kind":kind,"original":orig,"line_sha256":hash(&line),
     "id":id,"difficulty":t["difficulty"],"platform":t["platform"],"fn":t["is_fn_call"],
     "family":hash(&k),"code":hash(code),"tokens":n,"gen":generated,"conversations":messages
  }).to_string());
        }
        if let Some(mut x) = meta {
            assert!(x.next().is_none())
        }
        (
            json!({"file":p,"source_units":budget,"rows":rows,"eligible":records.len(),"basis":if prov.is_some(){"provenance_tokens"}else{"byte_upper_bound"}}),
            records,
        )
    };
    for chunk in inputs.chunks(16) {
        let res: Vec<_> = chunk.par_iter().map(process).collect();
        for (s, recs) in res {
            total += s["source_units"].as_u64().unwrap();
            ensure!(total <= 2000000000u64);
            audit.push(s);
            for row in recs {
                writeln!(out, "{row}")?
            }
        }
        eprintln!(
            "{} files, {} source units, {:.1}s",
            audit.len(),
            total,
            start.elapsed().as_secs_f32()
        );
    }
    out.flush()?;
    fs::write(
        root.join("screen.json"),
        serde_json::to_vec_pretty(
            &json!({"holdout_selftest":ok,"screen_units":total,"inputs":audit}),
        )?,
    )?;
    metadata(root)
}

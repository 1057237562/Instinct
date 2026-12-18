//! Expand an audited CPT selection into source-preserving parts for v3_wsd_builder assemble.
//! Write a compact identity review stream before assembly. Never edits the source.
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
};

struct Pick {
    line: usize,
    tokens: u64,
    lane: String,
    id: String,
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(
        args.len() == 3,
        "work (containing pool.json) selection-dir output-dir"
    );
    let (work, sel, out) = (&args[0], &args[1], &args[2]);
    let meta: Value = serde_json::from_reader(File::open(sel.join("reservation.json"))?)?;
    let audit: Value = serde_json::from_reader(File::open(sel.join("review.json"))?)?;
    ensure!(
        audit["rows"] == meta["rows"]
            && audit["tokens"] == meta["tokens"]
            && audit["matches"] == json!([]),
        "selection not cleared"
    );
    for (path, k) in [
        (work.join("pool.json"), "pool_sha256"),
        (sel.join("selection.tsv"), "selection_sha256"),
    ] {
        let mut h = Sha256::new();
        std::io::copy(&mut File::open(path)?, &mut h)?;
        ensure!(format!("{:x}", h.finalize()) == meta[k], "bad {k}");
    }
    let pool: Value = serde_json::from_reader(File::open(work.join("pool.json"))?)?;
    let paths = pool["paths"].as_array().context("paths")?;
    let mut picks: Vec<Vec<Pick>> = (0..paths.len()).map(|_| Vec::new()).collect();
    let mut seen = HashSet::new();
    for line in BufReader::new(File::open(sel.join("selection.tsv"))?)
        .lines()
        .skip(1)
    {
        let line = line?;
        let x: Vec<_> = line.split('\t').collect();
        ensure!(x.len() == 7 && x[3].bytes().all(|b| b.is_ascii_lowercase() || b == b'_'));
        ensure!(seen.insert(u128::from_str_radix(x[5], 16)?));
        picks[x[0].parse::<usize>()?].push(Pick {
            line: x[1].parse()?,
            tokens: x[2].parse()?,
            lane: x[3].into(),
            id: x[5].to_owned(),
        });
    }
    ensure!(seen.len() == meta["rows"].as_u64().unwrap() as usize);
    fs::create_dir(out)?;
    let parts = out.join("parts");
    fs::create_dir(&parts)?;
    let rx = Regex::new(
        r"(?i)qwen|通义|千问|阿里云|阿里巴巴|alibaba|chatgpt|deepseek|claude|gemini|openai|anthropic|mini[ -]?cpm|智谱|豆包|chatglm|文心一言|(?:i am|i'm|as an?|my name is|i was (?:created|developed|trained) by) (?:an? )?(?:ai assistant|language model|gpt|llama|mistral|google|microsoft|meta ai)|我是.{0,12}(?:人工智能|语言模型|智能助手)",
    )?;
    let sheets: Result<Vec<_>> = picks
        .into_par_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .map(|(file, vs)| -> Result<_> {
            let path = paths[file].as_str().context("path")?;
            let stream = BufReader::with_capacity(
                1 << 20,
                zstd::stream::read::Decoder::new(File::open(path)?)?,
            );
            let mut it = vs.into_iter().peekable();
            let mut writers = BTreeMap::new();
            let mut report = BTreeMap::new();
            let mut triage = Vec::new();
            let mut provenance = HashSet::new();
            for (line, data) in stream.lines().enumerate() {
                let data = data?;
                let Some(p) = it.peek() else { break };
                if line != p.line {
                    continue;
                }
                let mut rec: Value = serde_json::from_str(&data)?;
                ensure!(
                    rec["text_id"] == p.id && rec["token_count"] == p.tokens,
                    "invalid reference {file}/{line}"
                );
                let t = rec["text"].as_str().context("no text")?;
                if rx.is_match(t) {
                    triage.push(serde_json::to_string(
                        &json!({"file":file,"line":line,"text_id":p.id,"lane":p.lane,"response":t}),
                    )?);
                }
                provenance.insert((
                    rec["source"].as_str().context("source")?.to_owned(),
                    rec["source_revision"]
                        .as_str()
                        .context("revision")?
                        .to_owned(),
                ));
                let lane = &p.lane;
                let orig = rec["component_id"].take();
                rec["upstream_component"] = orig;
                let domain = rec["domain"].take();
                rec["upstream_domain"] = domain;
                let stage = rec["stage"].take();
                rec["upstream_stage"] = stage;
                rec["stage"] = json!("cpt_v2_local");
                rec["component_id"] = json!(lane);
                rec["domain"] = json!(lane);
                if !writers.contains_key(lane) {
                    let part = parts.join(format!("{lane}_{file:04}.jsonl.zst"));
                    writers.insert(
                        lane.clone(),
                        zstd::stream::write::Encoder::new(
                            BufWriter::new(File::create_new(&part)?),
                            1,
                        )?,
                    );
                    report.insert(lane.clone(), (part, 0u64, 0u64));
                }
                let wr = writers.get_mut(lane).unwrap();
                serde_json::to_writer(&mut *wr, &rec)?;
                wr.write_all(b"\n")?;
                let (_, n, tok) = report.get_mut(lane).unwrap();
                *n += 1;
                *tok += p.tokens;
                it.next();
            }
            ensure!(it.peek().is_none(), "missing pick in {path}");
            for (_, wr) in writers {
                wr.finish()?.flush()?;
            }
            eprintln!(
                "source {file} complete | {} review candidates",
                triage.len()
            );
            Ok((
                report,
                triage,
                json!({"source_file":path,"repo_revisions":provenance}),
            ))
        })
        .collect();
    let mut all = BTreeMap::<String, (Vec<PathBuf>, u64, u64)>::new();
    let mut review = BufWriter::new(File::create_new(out.join("identity.jsonl"))?);
    let mut hits = 0;
    let mut sources = Vec::new();
    for (s, lines, prov) in sheets? {
        sources.push(prov);
        for line in lines {
            writeln!(review, "{line}")?;
            hits += 1;
        }
        for (k, (p, r, t)) in s {
            let a = all.entry(k).or_default();
            a.0.push(p);
            a.1 += r;
            a.2 += t;
        }
    }
    review.flush()?;
    let mut components = vec![];
    for (k, (paths, rows, tokens)) in &all {
        let expect = meta["selected"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["lane"] == *k)
            .context("unknown quota")?;
        ensure!(expect["tokens"] == *tokens && expect["rows"] == *rows);
        components.push(json!({"component_id":k,"domain":k,"quota":tokens,"shard_zsts":paths}));
    }
    let name = "pretrain_v3_cpt_v2_clean";
    let manifest = json!({"stage_name":name,"seed":20261218,"output_jsonl":out.join(format!("{name}.jsonl")),
   "bucket_dir":out.join("buckets"),"report_json":out.join("assembly.json"),"sort_concurrency":4,
   "components":components});
    serde_json::to_writer_pretty(File::create_new(out.join("assemble.json"))?, &manifest)?;
    serde_json::to_writer_pretty(
        File::create_new(out.join("audit.json"))?,
        &json!({"sources":sources,"input":meta,"holdouts":audit,"identity_candidates":hits,"selection_metadata_changes":["stage","component_id","domain"],"text_rewrites":0,"dropped":0,"schema_length_rejects":0}),
    )?;
    Ok(())
}

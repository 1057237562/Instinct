//! Fast multithreaded Rust filter carving pure Medium+Hard `instinctv3_sft_medhard_v4`
//! from the already AST-verified, 18,299-holdout-decontaminated, 0-loop-audited
//! `dataset/instinctv3_sft_hard_v4/{train_jsonl,provenance}`.
//!
//! Drops:
//! - 100% of `compcode_think_crisp_2k` (Easy think)
//! - 100% of `compcode_nothink_fn` & `compcode_nothink_stdio` (Easy nothink)
//! - 100% of `r1_0528:opc-sft-stage2` & `ud_think:OpenCodeInstruct-Reasoning` (general/easy Python)
//! - 100% of `onpolicy:*:easy` & short `<800`-tok `unknown` on-policy traces
//! - Trims general anchor replay down to lean ~30M tokens (~3%) to preserve identity/tool/bilingual.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Result;
use clap::Parser;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_hard_v4")]
    src_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_medhard_v4")]
    out_dir: PathBuf,
    #[arg(long, default_value_t = 16)]
    threads: usize,
    #[arg(long, default_value_t = 96)]
    num_shards: usize,
}

fn is_pure_compcode_medhard(lane: &str, source: &str) -> bool {
    if !matches!(
        lane,
        "compcode_think_hard_14k" | "compcode_think_deep_8k" | "compcode_think_med_4k"
    ) {
        return false;
    }
    matches!(
        source,
        "r1_0528:OpenCodeReasoning"
            | "r1_0528:TACO"
            | "r1_0528:apps"
            | "ud_think:OpenCodeReasoning"
            | "ud_think:OpenCodeReasoning-2"
            | "ud_think:rStar-Coder"
            | "am_thinking:code"
    )
}

fn is_medhard_onpolicy(lane: &str, source: &str, rc_toks: usize) -> bool {
    if lane != "onpolicy_verified_rlvr_sdpo" {
        return false;
    }
    if source.contains(":easy") {
        return false;
    }
    if source.contains(":hard") || source.contains(":medium") {
        return true;
    }
    rc_toks >= 800
}

fn anchor_cap_tokens(lane: &str) -> Option<usize> {
    match lane {
        "identity_instinct" => Some(3_000_000),
        "tool_calling" => Some(8_000_000),
        "math_reasoning_combo" => Some(8_000_000),
        "en_stem_and_if" => Some(5_000_000),
        "zh_bilingual" => Some(6_000_000),
        _ => None,
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let t0 = Instant::now();

    let src_j = args.src_dir.join("train_jsonl");
    let src_p = args.src_dir.join("provenance");
    let mut shards: Vec<(PathBuf, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&src_j)? {
        let jp = entry?.path();
        if jp.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            let pp = src_p.join(jp.file_name().unwrap());
            if pp.is_file() {
                shards.push((jp, pp));
            }
        }
    }
    shards.sort();
    eprintln!("[medhard-v4] filtering {} paired shards from {:?}...", shards.len(), args.src_dir);

    // Per-shard caps for lean anchors (divided evenly across shards so shuffling stays uniform)
    let n_src = shards.len().max(1);

    let per_shard: Vec<(Vec<(String, String, String, String, usize, usize, bool)>, BTreeMap<String, usize>)> = shards
        .par_iter()
        .map(|(jp, pp)| {
            let mut kept = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut anchor_used: HashMap<&'static str, usize> = HashMap::new();

            let jf = File::open(jp).expect("open train shard");
            let pf = File::open(pp).expect("open prov shard");
            let mut jl = BufReader::with_capacity(4 << 20, jf).lines();
            let mut pl = BufReader::with_capacity(1 << 20, pf).lines();

            while let (Some(Ok(jline)), Some(Ok(pline))) = (jl.next(), pl.next()) {
                let Ok(pv) = serde_json::from_str::<Value>(&pline) else { continue; };
                let lane = pv.get("lane").and_then(|x| x.as_str()).unwrap_or("");
                let source = pv.get("source").and_then(|x| x.as_str()).unwrap_or("");
                let toks = pv.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let rc_toks = pv.get("reasoning_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let thinking = pv.get("thinking").and_then(|x| x.as_bool()).unwrap_or(false);

                let accept = if is_pure_compcode_medhard(lane, source) {
                    true
                } else if is_medhard_onpolicy(lane, source, rc_toks) {
                    true
                } else if let Some(cap_tot) = anchor_cap_tokens(lane) {
                    let shard_cap = (cap_tot + n_src - 1) / n_src;
                    let key: &'static str = match lane {
                        "identity_instinct" => "identity_instinct",
                        "tool_calling" => "tool_calling",
                        "math_reasoning_combo" => "math_reasoning_combo",
                        "en_stem_and_if" => "en_stem_and_if",
                        "zh_bilingual" => "zh_bilingual",
                        _ => "",
                    };
                    let u = anchor_used.entry(key).or_insert(0);
                    if *u < shard_cap {
                        *u += toks;
                        true
                    } else {
                        *drops.entry(format!("anchor_trimmed:{lane}")).or_insert(0) += 1;
                        false
                    }
                } else {
                    *drops.entry(format!("dropped:{lane}:{source}")).or_insert(0) += 1;
                    false
                };

                if accept {
                    kept.push((jline, pline, lane.to_string(), source.to_string(), toks, rc_toks, thinking));
                }
            }
            (kept, drops)
        })
        .collect();

    let out_j = args.out_dir.join("train_jsonl");
    let out_p = args.out_dir.join("provenance");
    if out_j.exists() { fs::remove_dir_all(&out_j)?; }
    if out_p.exists() { fs::remove_dir_all(&out_p)?; }
    fs::create_dir_all(&out_j)?;
    fs::create_dir_all(&out_p)?;

    let n = args.num_shards.max(1);
    let mut jw: Vec<BufWriter<File>> = (0..n)
        .map(|i| BufWriter::with_capacity(4 << 20, File::create(out_j.join(format!("part-{:02}.jsonl", i))).unwrap()))
        .collect();
    let mut pw: Vec<BufWriter<File>> = (0..n)
        .map(|i| BufWriter::with_capacity(1 << 20, File::create(out_p.join(format!("part-{:02}.jsonl", i))).unwrap()))
        .collect();

    let mut by_lane_tok: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_lane_rows: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_src_tok: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_rows = 0usize;
    let mut total_toks = 0usize;
    let mut think_toks = 0usize;
    let mut total_drops: BTreeMap<String, usize> = BTreeMap::new();

    for (rows, drops) in per_shard {
        for (k, v) in drops {
            *total_drops.entry(k).or_insert(0) += v;
        }
        for (jline, pline, lane, source, toks, _rc, thinking) in rows {
            let s = total_rows % n;
            jw[s].write_all(jline.as_bytes())?;
            jw[s].write_all(b"\n")?;
            pw[s].write_all(pline.as_bytes())?;
            pw[s].write_all(b"\n")?;
            *by_lane_tok.entry(lane.clone()).or_insert(0) += toks;
            *by_lane_rows.entry(lane).or_insert(0) += 1;
            *by_src_tok.entry(source).or_insert(0) += toks;
            total_rows += 1;
            total_toks += toks;
            if thinking {
                think_toks += toks;
            }
        }
    }
    for w in &mut jw { w.flush()?; }
    for w in &mut pw { w.flush()?; }

    let report = json!({
        "builder": "filter_sft_medhard_v4",
        "elapsed_sec": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "total_rows": total_rows,
        "total_tokens": total_toks,
        "total_tokens_m": (total_toks as f64 / 1e4).round() / 100.0,
        "think_token_share": (10000.0 * think_toks as f64 / total_toks.max(1) as f64).round() / 10000.0,
        "tokens_by_lane": by_lane_tok,
        "rows_by_lane": by_lane_rows,
        "tokens_by_source": by_src_tok,
    });
    fs::write(args.out_dir.join("build.report.json"), serde_json::to_string_pretty(&report)? + "\n")?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub mod decontam;
pub mod quality;
pub mod select;
pub mod sources;
pub mod tools;

use anyhow::{Context, Result};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use decontam::V3DecontamIndex;
use quality::IdentityFilter;
use select::{default_rules, select_and_write, summarize_supply, BuildStage, LaneRule};
use sources::{
    init_tokenizer_path, scan_authored_identity, scan_codeforces_cots, scan_commitpackft_python,
    scan_hermes_nothink_tools, scan_hermes_reasoning_tools, scan_kodcode_4o, scan_numinamath,
    scan_rstar_coder, scan_ultrachat_train_sft, scan_ultradata_sft, scan_v2_verified_survivors,
    scan_verified_math_3k, scan_vezora, ScanContext,
};

pub struct V3Config {
    pub root: PathBuf,
    pub sources_dir: PathBuf,
    pub holdouts: PathBuf,
    pub tokenizer: PathBuf,
    pub out_dir: PathBuf,
    pub stage: BuildStage,
    pub seed: u64,
    pub num_shards: usize,
    pub budget_scale: f64,
    pub global_max_per_prob: usize,
    pub self_test_holdouts: bool,
    pub dry_run_supply: bool,
    pub lane_overrides: Option<PathBuf>,
}

pub fn run(cfg: &V3Config) -> Result<()> {
    let t0 = Instant::now();
    eprintln!("[v3] loading holdouts from {:?}", cfg.holdouts);
    let decontam = V3DecontamIndex::from_file(&cfg.holdouts)?;
    eprintln!(
        "[v3] holdouts={} 13grams={} exempted_13grams={} short_8grams={} short_defs={}",
        decontam.holdout_count,
        decontam.total_13grams,
        decontam.exempted_common_13grams,
        decontam.total_8grams_short,
        decontam.short_def_count,
    );

    if cfg.self_test_holdouts {
        let (total, detected, by_suite) = decontam.self_test(&cfg.holdouts)?;
        println!(
            "[v3-self-test] holdouts recall = {}/{} ({:.2}%)",
            detected,
            total,
            if total > 0 { 100.0 * detected as f64 / total as f64 } else { 100.0 }
        );
        let mut suites: Vec<_> = by_suite.into_iter().collect();
        suites.sort_by(|a, b| a.0.cmp(&b.0));
        for (suite, (t, d)) in suites {
            println!("  suite={suite:18} detected={d}/{t}");
        }
        if detected != total {
            anyhow::bail!("Holdout self-test missed {} records!", total - detected);
        }
        return Ok(());
    }

    init_tokenizer_path(cfg.tokenizer.clone());
    let identity = IdentityFilter::new();
    let ctx = ScanContext::new(&decontam, &identity, cfg.seed);

    let mut all_items = Vec::new();
    let src_root = &cfg.sources_dir;
    let ds_root = cfg.root.join("dataset");

    // 1. Pinned HF V3 sources
    eprintln!("[v3] scanning rStar-Coder seed_sft & synthetic_sft...");
    all_items.extend(scan_rstar_coder(&src_root.join("rstar_coder/seed_sft"), "seed_sft", &ctx)?);
    all_items.extend(scan_rstar_coder(&src_root.join("rstar_coder/synthetic_sft"), "synthetic_sft", &ctx)?);

    eprintln!("[v3] scanning open-r1/codeforces-cots...");
    all_items.extend(scan_codeforces_cots(
        &src_root.join("codeforces_cots/solutions_py_decontaminated"),
        "solutions_py",
        &ctx,
    )?);
    all_items.extend(scan_codeforces_cots(
        &src_root.join("codeforces_cots/solutions_w_editorials_py_decontaminated"),
        "solutions_w_editorials_py",
        &ctx,
    )?);

    eprintln!("[v3] scanning openbmb/UltraData-SFT-2605 selective shards...");
    all_items.extend(scan_ultradata_sft(&src_root.join("ultradata_sft_2605"), &ctx)?);

    eprintln!("[v3] scanning Apache-2.0 Hermes tool calling (think + no-think)...");
    all_items.extend(scan_hermes_reasoning_tools(
        &src_root.join("tools/hermes_reasoning_tool_use/data/train-00000-of-00001.parquet"),
        &ctx,
    )?);
    all_items.extend(scan_hermes_nothink_tools(
        &src_root.join("tools/hermes_function_calling_v1"),
        &ctx,
    )?);

    // 2. Local on-disk pools
    eprintln!("[v3] scanning local pools (kodcode_4o, vezora, commitpackft, numinamath, vmath3k, ultrachat, v2_verified, identity_v3)...");
    all_items.extend(scan_kodcode_4o(
        &ds_root.join("quality_python_sft/raw/kodcode_sft_4o/data"),
        &ctx,
    )?);
    all_items.extend(scan_vezora(
        &ds_root.join("vezora-tested-python-22k/188k-Vezora-PyCode-Alpaca.json"),
        &ctx,
    )?);
    all_items.extend(scan_commitpackft_python(
        &ds_root.join("first_sft_sources/commitpackft/data/python/data.jsonl"),
        &ctx,
    )?);
    all_items.extend(scan_numinamath(&ds_root.join("numinamath-1.5/data"), &ctx)?);
    all_items.extend(scan_verified_math_3k(
        &ds_root.join("verified-math-reasoning-3k/data/train.jsonl"),
        &ctx,
    )?);
    all_items.extend(scan_ultrachat_train_sft(&ds_root.join("ultrachat-200k/data"), &ctx)?);
    all_items.extend(scan_v2_verified_survivors(&ds_root.join("instinctv2_sft_compcode_v2"), &ctx)?);
    all_items.extend(scan_authored_identity(
        &src_root.join("identity_anchors_v3.jsonl"),
        &ctx,
    )?);

    let supply_summary = summarize_supply(&all_items);
    let source_drops = ctx.stats_map.lock().unwrap().clone();
    let id_hits = identity.keyword_hit_report();
    let rstar_ct = ctx.rstar_crosstab_json();

    fs::create_dir_all(&cfg.out_dir).with_context(|| format!("create {:?}", cfg.out_dir))?;
    let audit_doc = json!({
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "tokenizer": cfg.tokenizer,
        "holdouts": cfg.holdouts,
        "holdout_count": decontam.holdout_count,
        "supply": supply_summary,
        "rstar_verification_crosstab": rstar_ct,
        "source_drop_histograms": source_drops,
        "identity_keyword_hits": id_hits,
    });

    if cfg.dry_run_supply {
        let audit_path = cfg.out_dir.join("supply_audit.json");
        fs::write(&audit_path, serde_json::to_string_pretty(&audit_doc)? + "\n")?;
        println!(
            "[v3-dry-run] wrote {:?} (elapsed {:.1}s, candidates={}, tokens={:.2}M)",
            audit_path,
            t0.elapsed().as_secs_f64(),
            all_items.len(),
            all_items.iter().map(|x| x.tokens).sum::<usize>() as f64 / 1e6,
        );
        return Ok(());
    }

    let mut rules: Vec<LaneRule> = default_rules(cfg.stage, cfg.budget_scale);
    if let Some(ref ov_path) = cfg.lane_overrides {
        let raw = fs::read_to_string(ov_path).with_context(|| format!("read {:?}", ov_path))?;
        let overrides: std::collections::HashMap<String, usize> = serde_json::from_str(&raw)?;
        for r in &mut rules {
            if let Some(&toks) = overrides.get(&r.lane) {
                r.target_tokens = toks;
            }
        }
    }

    eprintln!("[v3] selecting and shuffling shards into {:?}...", cfg.out_dir);
    let sel_report = select_and_write(
        &all_items,
        cfg.stage,
        &rules,
        &cfg.out_dir,
        cfg.seed,
        cfg.num_shards,
        cfg.global_max_per_prob,
    )?;

    let full_report = json!({
        "builder": "compcode_builder_v3",
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "tokenizer": cfg.tokenizer,
        "holdouts": cfg.holdouts,
        "holdout_count": decontam.holdout_count,
        "selection": sel_report,
        "supply": supply_summary,
        "rstar_verification_crosstab": rstar_ct,
        "source_drop_histograms": source_drops,
        "identity_keyword_hits": id_hits,
    });
    let rep_path = cfg.out_dir.join("build.report.json");
    fs::write(&rep_path, serde_json::to_string_pretty(&full_report)? + "\n")?;
    println!(
        "[v3-done] wrote {:?} (elapsed {:.1}s, selected_rows={}, selected_tokens={:.2}M)",
        rep_path,
        t0.elapsed().as_secs_f64(),
        sel_report["selected_rows"],
        sel_report["selected_tokens_m"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

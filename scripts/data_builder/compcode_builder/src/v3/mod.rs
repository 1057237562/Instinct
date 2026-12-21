pub mod decontam;
pub mod quality;
pub mod select;
pub mod sources;
pub mod tools;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use decontam::V3DecontamIndex;
use quality::IdentityFilter;
use select::{default_rules, select_and_write, summarize_supply, BuildStage, LaneRule, V3Item};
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
    pub s2_out_dir: Option<PathBuf>,
    pub stage: BuildStage,
    pub build_both: bool,
    pub seed: u64,
    pub num_shards: usize,
    pub budget_scale: f64,
    pub global_max_per_prob: usize,
    pub self_test_holdouts: bool,
    pub dry_run_supply: bool,
    pub lane_overrides: Option<PathBuf>,
    pub skip_python_ast: bool,
    pub ast_workers: usize,
}

fn run_python_ast_filter(
    items: &mut Vec<V3Item>,
    root: &PathBuf,
    tmp_dir: &PathBuf,
    workers: usize,
) -> Result<Value> {
    let t0 = Instant::now();
    fs::create_dir_all(tmp_dir)?;
    let in_path = tmp_dir.join("ast_check_in.jsonl");
    let bad_path = tmp_dir.join("ast_check_bad.txt");

    let mut checked = 0usize;
    {
        let mut wf = BufWriter::with_capacity(4 << 20, File::create(&in_path)?);
        for (idx, it) in items.iter().enumerate() {
            if let Some(ref content) = it.ast_content {
                checked += 1;
                let mut rec = json!({
                    "idx": idx,
                    "strict_last": it.ast_strict_last,
                    "content": content,
                });
                if let Some(ref old_c) = it.ast_old_code {
                    rec["old_code"] = json!(old_c);
                }
                writeln!(wf, "{}", rec)?;
            }
        }
        wf.flush()?;
    }

    if checked == 0 {
        let _ = fs::remove_file(&in_path);
        return Ok(json!({"checked": 0, "dropped": 0, "elapsed_sec": 0.0}));
    }

    let script = root.join("scripts/data_builder/ast_check_batch.py");
    eprintln!(
        "[v3] running {workers}-worker Python 3 AST check on {checked} code candidates..."
    );
    let status = Command::new("python")
        .arg(&script)
        .arg(&in_path)
        .arg(&bad_path)
        .arg("--workers")
        .arg(workers.to_string())
        .status()
        .with_context(|| format!("spawn python {:?}", script))?;
    if !status.success() {
        anyhow::bail!("ast_check_batch.py failed with status {}", status);
    }

    let mut bad_set: HashSet<usize> = HashSet::new();
    for line in BufReader::new(File::open(&bad_path)?).lines().map_while(Result::ok) {
        if let Ok(idx) = line.trim().parse::<usize>() {
            bad_set.insert(idx);
        }
    }

    let mut dropped_by_source: BTreeMap<String, usize> = BTreeMap::new();
    let mut dropped_by_lane: BTreeMap<String, usize> = BTreeMap::new();
    let mut kept_items = Vec::with_capacity(items.len().saturating_sub(bad_set.len()));
    for (idx, mut it) in std::mem::take(items).into_iter().enumerate() {
        it.ast_content = None;
        it.ast_old_code = None;
        if bad_set.contains(&idx) {
            *dropped_by_source.entry(it.source).or_insert(0) += 1;
            *dropped_by_lane.entry(it.lane).or_insert(0) += 1;
        } else {
            kept_items.push(it);
        }
    }
    *items = kept_items;
    let _ = fs::remove_file(&in_path);
    let _ = fs::remove_file(&bad_path);

    let dropped = bad_set.len();
    eprintln!(
        "[v3] Python 3 AST check done in {:.1}s: checked={} dropped={} ({:.2}%)",
        t0.elapsed().as_secs_f64(),
        checked,
        dropped,
        100.0 * dropped as f64 / checked.max(1) as f64
    );
    Ok(json!({
        "checked": checked,
        "dropped": dropped,
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "dropped_by_source": dropped_by_source,
        "dropped_by_lane": dropped_by_lane,
    }))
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

    let ast_report = if !cfg.skip_python_ast {
        run_python_ast_filter(&mut all_items, &cfg.root, &cfg.out_dir, cfg.ast_workers)?
    } else {
        for it in &mut all_items {
            it.ast_content = None;
            it.ast_old_code = None;
        }
        json!({"skipped": true})
    };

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
        "ast_validation": ast_report,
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

    let stages_to_build: Vec<(BuildStage, PathBuf)> = if cfg.build_both {
        let s2_dir = cfg
            .s2_out_dir
            .clone()
            .context("--s2-out is required when --stage both")?;
        vec![
            (BuildStage::S1, cfg.out_dir.clone()),
            (BuildStage::S2, s2_dir),
        ]
    } else {
        vec![(cfg.stage, cfg.out_dir.clone())]
    };

    for (st, target_dir) in stages_to_build {
        fs::create_dir_all(&target_dir).with_context(|| format!("create {:?}", target_dir))?;
        let mut rules: Vec<LaneRule> = default_rules(st, cfg.budget_scale);
        if let Some(ref ov_path) = cfg.lane_overrides {
            let raw = fs::read_to_string(ov_path).with_context(|| format!("read {:?}", ov_path))?;
            let overrides: std::collections::HashMap<String, usize> = serde_json::from_str(&raw)?;
            for r in &mut rules {
                if let Some(&toks) = overrides.get(&r.lane) {
                    r.target_tokens = toks;
                }
            }
        }

        eprintln!("[v3] selecting and shuffling {:?} shards into {:?}...", st, target_dir);
        let sel_report = select_and_write(
            &all_items,
            st,
            &rules,
            &target_dir,
            cfg.seed,
            cfg.num_shards,
            cfg.global_max_per_prob,
        )?;

        let full_report = json!({
            "builder": "compcode_builder_v3_denoised",
            "elapsed_sec": t0.elapsed().as_secs_f64(),
            "tokenizer": cfg.tokenizer,
            "holdouts": cfg.holdouts,
            "holdout_count": decontam.holdout_count,
            "ast_validation": ast_report,
            "selection": sel_report,
            "supply": supply_summary,
            "rstar_verification_crosstab": rstar_ct,
            "source_drop_histograms": source_drops,
            "identity_keyword_hits": id_hits,
        });
        let rep_path = target_dir.join("build.report.json");
        fs::write(&rep_path, serde_json::to_string_pretty(&full_report)? + "\n")?;
        println!(
            "[v3-done] stage={:?} wrote {:?} (elapsed {:.1}s, selected_rows={}, selected_tokens={:.2}M)",
            st,
            rep_path,
            t0.elapsed().as_secs_f64(),
            sel_report["selected_rows"],
            sel_report["selected_tokens_m"].as_f64().unwrap_or(0.0),
        );
    }
    Ok(())
}

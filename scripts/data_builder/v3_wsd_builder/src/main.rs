mod decontam;
mod process;
mod quality;
mod sanitize;
mod shuffle;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "v3_wsd_builder")]
#[command(about = "Multithreaded Rust processor, decontaminator, and external shuffler for Instinct V3 50B WSD")]
struct Cli {
    /// Rayon worker threads (0 = all logical cores)
    #[arg(long, default_value_t = 0)]
    threads: usize,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run 100% recall self-test on the unified benchmark holdout file
    SelfTestHoldouts {
        #[arg(long)]
        holdouts: PathBuf,
    },
    /// Process a JSON batch of downloaded upstream shards in parallel
    ProcessBatch {
        #[arg(long)]
        jobs_json: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        holdouts: PathBuf,
        /// Optional JSONL question bank (`dataset`, `split`, `index`, `question`) for inline OCR2 hydration
        #[arg(long)]
        ocr_questions: Option<PathBuf>,
    },
    /// Export deduplicated 128-bit little-endian text fingerprints from a frozen Parquet corpus
    ExportFp128 {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Deduplicate, enforce exact V3 token quotas, and globally shuffle a WSD stage
    Assemble {
        #[arg(long)]
        manifest: PathBuf,
    },
    /// Hydrate unhydrated placeholder `### Problem\n-\n\n` OCR `.jsonl.zst` shards in parallel
    HydrateOcr {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        index_map: PathBuf,
        #[arg(long)]
        questions: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        holdouts: PathBuf,
        #[arg(long, default_value_t = 64)]
        min_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        #[arg(long)]
        exclude_ids: Option<PathBuf>,
        /// Optional override for global unique 5-gram ratio floor on `code_comp` traces
        #[arg(long)]
        cot_loop_threshold: Option<f64>,
    },
    /// Sanitize cached UltraData-Code L3 Python `.jsonl.zst` shards in parallel (plan-before-code, unsolicited raise drop, docstring quote diversity)
    SanitizeL3 {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long, default_value_t = 128)]
        min_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        drop_unsolicited_raise: bool,
        /// Convert eligible `"""` docstrings to `'''` on 1-in-N rows (4 = 25%, 0 = disabled)
        #[arg(long, default_value_t = 4)]
        single_quote_mod: u64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global()?;
    }

    match cli.cmd {
        Cmd::SelfTestHoldouts { holdouts } => {
            let idx = decontam::DecontamIndex::from_file(&holdouts)?;
            let (total, detected, by_suite) = idx.self_test(&holdouts)?;
            println!(
                "[holdouts] loaded={} unique_13grams={} exempted_common={} | recall={}/{}",
                idx.holdout_count, idx.total_13grams, idx.exempted_common_13grams, detected, total
            );
            for (suite, (t, d)) in by_suite {
                println!("  suite={suite:16} detected={d}/{t}");
            }
            if detected != total {
                anyhow::bail!("Holdout self-test missed {} records!", total - detected);
            }
        }
        Cmd::ProcessBatch {
            jobs_json,
            tokenizer,
            holdouts,
            ocr_questions,
        } => {
            process::init_tokenizer_path(tokenizer);
            let loaded_q = process::init_ocr_questions(ocr_questions.as_deref())?;
            if loaded_q > 0 {
                eprintln!("[process-batch] loaded {loaded_q} OCR hydration questions");
            }
            let idx = decontam::DecontamIndex::from_file(&holdouts)?;
            let jobs: Vec<process::ShardJob> = serde_json::from_slice(&fs::read(&jobs_json)?)?;
            let stats = process::run_batch(&jobs, &idx)?;
            let tot_rows: u64 = stats.iter().map(|s| s.kept_rows).sum();
            let tot_toks: u64 = stats.iter().map(|s| s.kept_tokens).sum();
            let tot_hyd: u64 = stats.iter().map(|s| s.hydrated_rows).sum();
            println!(
                "[batch-done] shards={} kept_rows={} kept_tokens={} ({:.3}B) hydrated_rows={}",
                stats.len(),
                tot_rows,
                tot_toks,
                tot_toks as f64 / 1e9,
                tot_hyd
            );
        }
        Cmd::ExportFp128 { input, output } => {
            let count = process::export_fp128_from_parquet(&input, &output)?;
            println!(
                "[export-fp128-done] input={} output={} unique_fps={count}",
                input.display(),
                output.display()
            );
        }
        Cmd::Assemble { manifest } => {
            let rep = shuffle::run_assemble(&manifest)?;
            println!(
                "[assemble-done] stage={} rows={} tokens={} ({:.4}B) sha256={} mixing_ok={} (max_err={:.4}) elapsed={:.1}s",
                rep.stage_name,
                rep.total_rows,
                rep.total_tokens,
                rep.total_tokens as f64 / 1e9,
                rep.output_sha256,
                rep.mixing_audit_passed,
                rep.mixing_max_domain_error,
                rep.elapsed_secs
            );
        }
        Cmd::HydrateOcr {
            input_dir,
            output_dir,
            index_map,
            questions,
            tokenizer,
            holdouts,
            min_tokens,
            max_tokens,
            exclude_ids,
            cot_loop_threshold,
        } => {
            process::init_tokenizer_path(tokenizer);
            let idx = decontam::DecontamIndex::from_file(&holdouts)?;
            let summary = process::run_hydrate_ocr(
                &input_dir,
                &output_dir,
                &index_map,
                &questions,
                &idx,
                min_tokens,
                max_tokens,
                exclude_ids.as_deref(),
                cot_loop_threshold,
            )?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Cmd::SanitizeL3 {
            input_dir,
            output_dir,
            tokenizer,
            min_tokens,
            max_tokens,
            drop_unsolicited_raise,
            single_quote_mod,
        } => {
            sanitize::init_tokenizer_path(tokenizer);
            let summary = sanitize::run_sanitize_l3_dir(
                &input_dir,
                &output_dir,
                min_tokens,
                max_tokens,
                drop_unsolicited_raise,
                single_quote_mod,
            )?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }
    Ok(())
}

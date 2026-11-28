mod decontam;
mod process;
mod quality;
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
    },
    /// Deduplicate, enforce exact V3 token quotas, and globally shuffle a WSD stage
    Assemble {
        #[arg(long)]
        manifest: PathBuf,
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
        } => {
            process::init_tokenizer_path(tokenizer);
            let idx = decontam::DecontamIndex::from_file(&holdouts)?;
            let jobs: Vec<process::ShardJob> = serde_json::from_slice(&fs::read(&jobs_json)?)?;
            let stats = process::run_batch(&jobs, &idx)?;
            let tot_rows: u64 = stats.iter().map(|s| s.kept_rows).sum();
            let tot_toks: u64 = stats.iter().map(|s| s.kept_tokens).sum();
            println!(
                "[batch-done] shards={} kept_rows={} kept_tokens={} ({:.3}B)",
                stats.len(),
                tot_rows,
                tot_toks,
                tot_toks as f64 / 1e9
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
    }
    Ok(())
}

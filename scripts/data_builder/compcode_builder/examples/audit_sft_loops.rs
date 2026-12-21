//! Independent 24-core Rust CoT Loop, Backtracking, Code-Rewrite & Leak Auditor
//! for built SFT `train_jsonl` shards (or raw UltraData JSONL shards).
//!
//! Run BEFORE `pack_v3_sft_16k.py` & upload as a mandatory quality gate:
//!   audit_sft_loops --input-dir dataset/instinctv3_sft_ud_s1/train_jsonl --out-report dataset/instinctv3_sft_ud_s1/loop_audit.report.json
//!   audit_sft_loops --input-dir dataset/v3_sft_sources/ultradata_sft_2605/data/think/Code --raw-ultradata

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use anyhow::Result;
use clap::Parser;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use v3::decontam::FlatWords;
use v3::quality::{
    has_malformed_think_tag, has_special_token_or_corrupt, has_unclosed_code_fence, IdentityFilter,
};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input_dir: PathBuf,
    #[arg(long)]
    out_report: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    raw_ultradata: bool,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    /// Optional cap on rc chars (e.g. 60000) to compare raw UltraData <=14K slice fairly
    #[arg(long, default_value_t = 0)]
    max_rc_chars: usize,
}

fn hesit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:wait|hmm|actually|hold on|let me re-?read|mistake|contradiction|confused|wait a second|let me check again|let me double check|no,\s*that'?s wrong|oops|oh,\s*wait)\b",
        )
        .unwrap()
    })
}

fn pivot_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "but wait",
                "wait,",
                "wait a second",
                "actually, wait",
                "hold on,",
                "hmm,",
                "let me check again",
                "let me double check",
                "let me reconsider",
                "let's reconsider",
                "no, wait",
                "wait no",
                "oh wait",
                "sorry, wait",
            ])
            .unwrap()
    })
}

fn abrupt_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:wait[,.!?]*|hmm[,.!?]*|hold on[,.!?]*|let me check[,.!?]*|actually[,.!?]*|let's see[,.!?]*)\s*$")
            .unwrap()
    })
}

fn uniq_5gram_ratio(words: &FlatWords, start: usize, end: usize) -> f64 {
    let n = end.saturating_sub(start);
    if n < 5 {
        return 1.0;
    }
    let tot = n - 4;
    let mut seen: HashSet<u64> = HashSet::with_capacity(tot);
    for i in start..end - 4 {
        seen.insert(words.hash_range(i, i + 5));
    }
    seen.len() as f64 / tot as f64
}

fn max_sentence_repeat(rc: &str) -> (usize, String) {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut best = 1usize;
    let mut best_txt = String::new();
    for line in rc.lines() {
        for seg in line.split(['.', '!', '?']) {
            let norm: String = seg
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            if norm.len() >= 48 {
                let c = counts.entry(norm).or_insert(0);
                *c += 1;
                if *c > best {
                    best = *c;
                }
            }
        }
    }
    if best >= 3 {
        if let Some((k, _)) = counts.into_iter().find(|(_, v)| *v == best) {
            best_txt = k.chars().take(120).collect();
        }
    }
    (best, best_txt)
}

fn analyze_code_blocks_in_rc(rc: &str) -> (usize, bool) {
    let mut count = 0usize;
    let mut in_b = false;
    let mut dup = false;
    let mut cur = String::new();
    let mut seen: HashSet<String> = HashSet::new();
    for ln in rc.lines() {
        let t = ln.trim();
        if t.starts_with("```") {
            if in_b {
                let norm: String = cur
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if norm.len() >= 120 && !seen.insert(norm) {
                    dup = true;
                }
                count += 1;
                cur.clear();
                in_b = false;
            } else {
                in_b = true;
                cur.clear();
            }
        } else if in_b {
            cur.push_str(ln);
            cur.push('\n');
        }
    }
    (count, dup)
}

#[derive(Clone)]
struct WorstRow {
    file: String,
    row: usize,
    rc_chars: usize,
    tail_u5: f64,
    min_win_u5: f64,
    global_u5: f64,
    pivot_cnt: usize,
    hesit_rate: f64,
    max_sent_rep: usize,
    fence_blocks: usize,
    preview: String,
}

struct FileStats {
    total: usize,
    think_rows: usize,
    nothink_rows: usize,
    skipped_over_cap: usize,
    special_leaks: usize,
    vendor_leaks: usize,
    unclosed_fences: usize,
    flag_global_u5_lt_086: usize,
    flag_min_win_u5_lt_080: usize,
    flag_tail_u5_lt_080: usize,
    flag_sent_rep_ge_4: usize,
    flag_pivot_ge_25: usize,
    flag_hesit_gt_175: usize,
    flag_fence_ge_4: usize,
    flag_dup_code_block: usize,
    flag_abrupt_end: usize,
    hesit_rates: Vec<f64>,
    pivot_cnts: Vec<usize>,
    global_u5s: Vec<f64>,
    min_win_u5s: Vec<f64>,
    tail_u5s: Vec<f64>,
    rc_chars: Vec<usize>,
    worst_tail: Vec<WorstRow>,
    worst_pivots: Vec<WorstRow>,
    worst_rep: Vec<WorstRow>,
    worst_fences: Vec<WorstRow>,
}

fn keep_top_min(vec: &mut Vec<WorstRow>, item: WorstRow, key_fn: fn(&WorstRow) -> f64, k: usize) {
    if vec.len() < k || key_fn(&item) < key_fn(vec.last().unwrap()) {
        vec.push(item);
        vec.sort_by(|a, b| key_fn(a).total_cmp(&key_fn(b)));
        vec.truncate(k);
    }
}

fn keep_top_max_usize(vec: &mut Vec<WorstRow>, item: WorstRow, key_fn: fn(&WorstRow) -> usize, k: usize) {
    if vec.len() < k || key_fn(&item) > key_fn(vec.last().unwrap()) {
        vec.push(item);
        vec.sort_by(|a, b| key_fn(b).cmp(&key_fn(a)));
        vec.truncate(k);
    }
}

fn audit_file(path: &Path, raw_ultradata: bool, max_rc_chars: usize, id_filter: &IdentityFilter) -> FileStats {
    let mut st = FileStats {
        total: 0,
        think_rows: 0,
        nothink_rows: 0,
        skipped_over_cap: 0,
        special_leaks: 0,
        vendor_leaks: 0,
        unclosed_fences: 0,
        flag_global_u5_lt_086: 0,
        flag_min_win_u5_lt_080: 0,
        flag_tail_u5_lt_080: 0,
        flag_sent_rep_ge_4: 0,
        flag_pivot_ge_25: 0,
        flag_hesit_gt_175: 0,
        flag_fence_ge_4: 0,
        flag_dup_code_block: 0,
        flag_abrupt_end: 0,
        hesit_rates: Vec::new(),
        pivot_cnts: Vec::new(),
        global_u5s: Vec::new(),
        min_win_u5s: Vec::new(),
        tail_u5s: Vec::new(),
        rc_chars: Vec::new(),
        worst_tail: Vec::new(),
        worst_pivots: Vec::new(),
        worst_rep: Vec::new(),
        worst_fences: Vec::new(),
    };
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
    let f = match File::open(path) {
        Ok(x) => x,
        Err(_) => return st,
    };
    let reader = BufReader::with_capacity(4 << 20, f);
    for (row_idx, line_res) in reader.lines().enumerate() {
        let Ok(line) = line_res else { continue };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
        let key = if raw_ultradata { "messages" } else { "conversations" };
        let Some(msgs) = v.get(key).and_then(|x| x.as_array()) else { continue };
        st.total += 1;

        let mut u_txt = String::new();
        let mut a_txt = String::new();
        let mut rc_txt = String::new();
        for m in msgs {
            let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
            let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let rc = m.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
            if role == "user" {
                u_txt.push_str(c);
                u_txt.push('\n');
            } else if role == "assistant" {
                a_txt.push_str(c);
                a_txt.push('\n');
                rc_txt.push_str(rc);
                rc_txt.push('\n');
            }
        }
        let u_t = u_txt.trim();
        let a_t = a_txt.trim();
        let rc_t = rc_txt.trim();

        let is_authored_anchor = a_t.contains("Instinct")
            && (a_t.contains("L1bra") || a_t.contains("not Qwen") || a_t.contains("Instinct V3"));
        if has_malformed_think_tag(a_t)
            || has_malformed_think_tag(rc_t)
            || has_special_token_or_corrupt(a_t)
            || has_special_token_or_corrupt(rc_t)
        {
            st.special_leaks += 1;
        }
        if id_filter.is_contaminated(u_t, is_authored_anchor)
            || id_filter.is_contaminated(a_t, is_authored_anchor)
            || id_filter.is_contaminated(rc_t, is_authored_anchor)
        {
            st.vendor_leaks += 1;
        }
        if has_unclosed_code_fence(a_t) {
            st.unclosed_fences += 1;
        }
        if rc_t.is_empty() {
            st.nothink_rows += 1;
            continue;
        }
        if max_rc_chars > 0 && rc_t.len() > max_rc_chars {
            st.skipped_over_cap += 1;
            continue;
        }
        st.think_rows += 1;

        let kch = (rc_t.len() as f64 / 1000.0).max(0.25);
        let hesit_cnt = hesit_re().find_iter(rc_t).count();
        let hesit_rate = hesit_cnt as f64 / kch;
        let pivot_cnt = pivot_ac().find_iter(rc_t).count();

        let words = FlatWords::from_text(rc_t);
        let nw = words.len();
        let global_u5 = if nw >= 30 { uniq_5gram_ratio(&words, 0, nw) } else { 1.0 };
        let mut min_win_u5 = global_u5;
        let mut tail_u5 = global_u5;
        if nw >= 512 {
            let mut min_w = 1.0f64;
            let mut pos = 0usize;
            while pos + 512 <= nw {
                let u = uniq_5gram_ratio(&words, pos, pos + 512);
                if u < min_w {
                    min_w = u;
                }
                pos += 256;
            }
            tail_u5 = uniq_5gram_ratio(&words, nw - 512, nw);
            min_win_u5 = min_w.min(tail_u5);
        }
        let (max_sent_rep, dup_sent_txt) = max_sentence_repeat(rc_t);
        let (fence_blocks, dup_code_block) = analyze_code_blocks_in_rc(rc_t);
        let tail_slice = if rc_t.len() > 80 {
            &rc_t[rc_t.floor_char_boundary(rc_t.len() - 80)..]
        } else {
            rc_t
        };
        let abrupt_end = rc_t.len() >= 80 && abrupt_end_re().is_match(tail_slice);

        st.hesit_rates.push(hesit_rate);
        st.pivot_cnts.push(pivot_cnt);
        st.global_u5s.push(global_u5);
        st.min_win_u5s.push(min_win_u5);
        st.tail_u5s.push(tail_u5);
        st.rc_chars.push(rc_t.len());

        if global_u5 < 0.86 { st.flag_global_u5_lt_086 += 1; }
        if min_win_u5 < 0.80 { st.flag_min_win_u5_lt_080 += 1; }
        if tail_u5 < 0.80 { st.flag_tail_u5_lt_080 += 1; }
        if max_sent_rep >= 4 { st.flag_sent_rep_ge_4 += 1; }
        if pivot_cnt >= 25 { st.flag_pivot_ge_25 += 1; }
        if hesit_rate > 1.75 { st.flag_hesit_gt_175 += 1; }
        if fence_blocks >= 4 { st.flag_fence_ge_4 += 1; }
        if dup_code_block { st.flag_dup_code_block += 1; }
        if abrupt_end { st.flag_abrupt_end += 1; }

        let tail_prev: String = rc_t.chars().rev().take(240).collect::<Vec<_>>().into_iter().rev().collect();
        let make_row = |preview: String| WorstRow {
            file: fname.clone(),
            row: row_idx,
            rc_chars: rc_t.len(),
            tail_u5,
            min_win_u5,
            global_u5,
            pivot_cnt,
            hesit_rate,
            max_sent_rep,
            fence_blocks,
            preview,
        };
        if tail_u5 < 0.90 || st.worst_tail.len() < 8 {
            keep_top_min(&mut st.worst_tail, make_row(tail_prev.clone()), |r| r.tail_u5, 8);
        }
        if pivot_cnt >= 10 || st.worst_pivots.len() < 8 {
            keep_top_max_usize(&mut st.worst_pivots, make_row(tail_prev.clone()), |r| r.pivot_cnt, 8);
        }
        if max_sent_rep >= 3 || st.worst_rep.len() < 8 {
            keep_top_max_usize(&mut st.worst_rep, make_row(dup_sent_txt), |r| r.max_sent_rep, 8);
        }
        if fence_blocks >= 3 || st.worst_fences.len() < 8 {
            keep_top_max_usize(&mut st.worst_fences, make_row(tail_prev), |r| r.fence_blocks, 8);
        }
    }
    st
}

fn pct_f64(v: &[f64], p: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    let idx = ((v.len() as f64) * p).floor() as usize;
    v[idx.min(v.len() - 1)]
}

fn pct_usize(v: &[usize], p: f64) -> usize {
    if v.is_empty() { return 0; }
    let idx = ((v.len() as f64) * p).floor() as usize;
    v[idx.min(v.len() - 1)]
}

fn row_to_json(r: &WorstRow) -> Value {
    json!({
        "file": r.file,
        "row": r.row,
        "rc_chars": r.rc_chars,
        "tail_u5": (r.tail_u5 * 10000.0).round() / 10000.0,
        "min_win_u5": (r.min_win_u5 * 10000.0).round() / 10000.0,
        "global_u5": (r.global_u5 * 10000.0).round() / 10000.0,
        "pivot_cnt": r.pivot_cnt,
        "hesit_rate": (r.hesit_rate * 100.0).round() / 100.0,
        "max_sent_rep": r.max_sent_rep,
        "fence_blocks": r.fence_blocks,
        "preview": r.preview,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let id_filter = IdentityFilter::new();

    let mut files: Vec<PathBuf> = fs::read_dir(&args.input_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
                && !p.file_name().and_then(|n| n.to_str()).unwrap_or("").ends_with(".report.json")
        })
        .collect();
    files.sort();
    anyhow::ensure!(!files.is_empty(), "No .jsonl files in {:?}", args.input_dir);
    eprintln!("[audit-loops] auditing {} shards in {:?} (threads={})...", files.len(), args.input_dir, args.threads);

    let parts: Vec<FileStats> = files
        .par_iter()
        .map(|p| audit_file(p, args.raw_ultradata, args.max_rc_chars, &id_filter))
        .collect();

    let total: usize = parts.iter().map(|x| x.total).sum();
    let think_rows: usize = parts.iter().map(|x| x.think_rows).sum();
    let nothink_rows: usize = parts.iter().map(|x| x.nothink_rows).sum();
    let skipped_over_cap: usize = parts.iter().map(|x| x.skipped_over_cap).sum();
    let special_leaks: usize = parts.iter().map(|x| x.special_leaks).sum();
    let vendor_leaks: usize = parts.iter().map(|x| x.vendor_leaks).sum();
    let unclosed_fences: usize = parts.iter().map(|x| x.unclosed_fences).sum();

    let flags = json!({
        "global_u5_lt_086": parts.iter().map(|x| x.flag_global_u5_lt_086).sum::<usize>(),
        "min_win_u5_lt_080": parts.iter().map(|x| x.flag_min_win_u5_lt_080).sum::<usize>(),
        "tail_u5_lt_080": parts.iter().map(|x| x.flag_tail_u5_lt_080).sum::<usize>(),
        "sent_rep_ge_4": parts.iter().map(|x| x.flag_sent_rep_ge_4).sum::<usize>(),
        "pivot_ge_25": parts.iter().map(|x| x.flag_pivot_ge_25).sum::<usize>(),
        "hesit_gt_175": parts.iter().map(|x| x.flag_hesit_gt_175).sum::<usize>(),
        "fence_ge_4": parts.iter().map(|x| x.flag_fence_ge_4).sum::<usize>(),
        "dup_code_block": parts.iter().map(|x| x.flag_dup_code_block).sum::<usize>(),
        "abrupt_end": parts.iter().map(|x| x.flag_abrupt_end).sum::<usize>(),
    });

    let mut hesit_rates: Vec<f64> = parts.iter().flat_map(|x| x.hesit_rates.iter().copied()).collect();
    let mut pivot_cnts: Vec<usize> = parts.iter().flat_map(|x| x.pivot_cnts.iter().copied()).collect();
    let mut global_u5s: Vec<f64> = parts.iter().flat_map(|x| x.global_u5s.iter().copied()).collect();
    let mut min_win_u5s: Vec<f64> = parts.iter().flat_map(|x| x.min_win_u5s.iter().copied()).collect();
    let mut tail_u5s: Vec<f64> = parts.iter().flat_map(|x| x.tail_u5s.iter().copied()).collect();
    let mut rc_chars: Vec<usize> = parts.iter().flat_map(|x| x.rc_chars.iter().copied()).collect();

    hesit_rates.sort_by(|a, b| a.total_cmp(b));
    pivot_cnts.sort_unstable();
    global_u5s.sort_by(|a, b| a.total_cmp(b));
    min_win_u5s.sort_by(|a, b| a.total_cmp(b));
    tail_u5s.sort_by(|a, b| a.total_cmp(b));
    rc_chars.sort_unstable();

    let mut w_tail: Vec<WorstRow> = parts.iter().flat_map(|x| x.worst_tail.iter().cloned()).collect();
    w_tail.sort_by(|a, b| a.tail_u5.total_cmp(&b.tail_u5));
    w_tail.truncate(10);

    let mut w_piv: Vec<WorstRow> = parts.iter().flat_map(|x| x.worst_pivots.iter().cloned()).collect();
    w_piv.sort_by(|a, b| b.pivot_cnt.cmp(&a.pivot_cnt));
    w_piv.truncate(10);

    let mut w_rep: Vec<WorstRow> = parts.iter().flat_map(|x| x.worst_rep.iter().cloned()).collect();
    w_rep.sort_by(|a, b| b.max_sent_rep.cmp(&a.max_sent_rep));
    w_rep.truncate(10);

    let mut w_fences: Vec<WorstRow> = parts.iter().flat_map(|x| x.worst_fences.iter().cloned()).collect();
    w_fences.sort_by(|a, b| b.fence_blocks.cmp(&a.fence_blocks));
    w_fences.truncate(10);

    let elapsed = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let den = think_rows.max(1) as f64;
    let flag_rates = json!({
        "global_u5_lt_086_pct": ((flags["global_u5_lt_086"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "min_win_u5_lt_080_pct": ((flags["min_win_u5_lt_080"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "tail_u5_lt_080_pct": ((flags["tail_u5_lt_080"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "sent_rep_ge_4_pct": ((flags["sent_rep_ge_4"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "pivot_ge_25_pct": ((flags["pivot_ge_25"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "hesit_gt_175_pct": ((flags["hesit_gt_175"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "fence_ge_4_pct": ((flags["fence_ge_4"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "dup_code_block_pct": ((flags["dup_code_block"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
        "abrupt_end_pct": ((flags["abrupt_end"].as_u64().unwrap() as f64 * 100.0 / den) * 1000.0).round() / 1000.0,
    });

    let report = json!({
        "input_dir": args.input_dir,
        "elapsed_sec": elapsed,
        "files": files.len(),
        "total_rows": total,
        "think_rows": think_rows,
        "nothink_rows": nothink_rows,
        "skipped_over_cap": skipped_over_cap,
        "structural_leaks": {
            "special_or_think_tag_leaks": special_leaks,
            "vendor_identity_leaks": vendor_leaks,
            "unclosed_code_fences": unclosed_fences,
            "identity_keywords": id_filter.keyword_hit_report(),
        },
        "loop_flags": flags,
        "loop_flag_rates_pct": flag_rates,
        "quantiles": {
            "rc_chars": {"p50": pct_usize(&rc_chars, 0.5), "p90": pct_usize(&rc_chars, 0.9), "p99": pct_usize(&rc_chars, 0.99), "max": pct_usize(&rc_chars, 1.0)},
            "hesit_per_1kch": {"p50": (pct_f64(&hesit_rates, 0.5)*100.0).round()/100.0, "p90": (pct_f64(&hesit_rates, 0.9)*100.0).round()/100.0, "p95": (pct_f64(&hesit_rates, 0.95)*100.0).round()/100.0, "p99": (pct_f64(&hesit_rates, 0.99)*100.0).round()/100.0, "max": (pct_f64(&hesit_rates, 1.0)*100.0).round()/100.0},
            "pivot_count": {"p50": pct_usize(&pivot_cnts, 0.5), "p90": pct_usize(&pivot_cnts, 0.9), "p95": pct_usize(&pivot_cnts, 0.95), "p99": pct_usize(&pivot_cnts, 0.99), "max": pct_usize(&pivot_cnts, 1.0)},
            "global_u5": {"min": (pct_f64(&global_u5s, 0.0)*10000.0).round()/10000.0, "p01": (pct_f64(&global_u5s, 0.01)*10000.0).round()/10000.0, "p05": (pct_f64(&global_u5s, 0.05)*10000.0).round()/10000.0, "p50": (pct_f64(&global_u5s, 0.5)*10000.0).round()/10000.0},
            "min_win_u5": {"min": (pct_f64(&min_win_u5s, 0.0)*10000.0).round()/10000.0, "p01": (pct_f64(&min_win_u5s, 0.01)*10000.0).round()/10000.0, "p05": (pct_f64(&min_win_u5s, 0.05)*10000.0).round()/10000.0, "p50": (pct_f64(&min_win_u5s, 0.5)*10000.0).round()/10000.0},
            "tail_u5": {"min": (pct_f64(&tail_u5s, 0.0)*10000.0).round()/10000.0, "p01": (pct_f64(&tail_u5s, 0.01)*10000.0).round()/10000.0, "p05": (pct_f64(&tail_u5s, 0.05)*10000.0).round()/10000.0, "p50": (pct_f64(&tail_u5s, 0.5)*10000.0).round()/10000.0},
        },
        "worst_tail_u5_top10": w_tail.iter().map(row_to_json).collect::<Vec<_>>(),
        "worst_pivots_top10": w_piv.iter().map(row_to_json).collect::<Vec<_>>(),
        "worst_sent_rep_top10": w_rep.iter().map(row_to_json).collect::<Vec<_>>(),
        "worst_fences_top10": w_fences.iter().map(row_to_json).collect::<Vec<_>>(),
    });

    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(out_p) = args.out_report {
        if let Some(parent) = out_p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_p, serde_json::to_string_pretty(&report)?)?;
        eprintln!("[audit-loops] wrote report -> {:?}", out_p);
    }
    Ok(())
}

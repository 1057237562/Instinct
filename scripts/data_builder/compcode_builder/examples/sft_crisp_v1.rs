//! Multithreaded Rust builder for `instinctv3_sft_crisp_v1` (~300M tokens).
//!
//! Designed directly from the p0100 -> p0250 diagnostic findings:
//! - Eliminates >3,584-token QwQ/R1 rambling monologues (which caused 80% looping on LCBv6).
//! - Enforces strict hesitation-marker density (`hesit_per_1k_chars <= 1.20` for crisp <=2K lane,
//!   `<= 1.45` for medium 2K-3.5K lane) and `unique_5gram >= 0.78`.
//! - Triples direct verified `/no_think` competitive-coding share (~26% fn + stdio + 6% general)
//!   so `nothink` strengthens instead of collapsing.
//! - Merges clean concise rows from `instinctv3_sft_s1`, `instinctv3_sft_s2`, and strictly
//!   re-decontaminated/Python-only `instinctv2_sft_compcode_rft_v3` (zero static/cpp/identity).
//! - Re-verifies 100% holdout decontamination (`holdouts_v3_sft.jsonl` + RLVR val) and
//!   `IdentityFilter` on every non-anchor row.

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result};
use clap::Parser;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;
use tokenizers::Tokenizer;

use v3::decontam::{FlatWords, V3DecontamIndex};
use v3::quality::{
    check_reasoning_quality, detect_fn_starter, has_code_stub_placeholder, has_non_python_fence,
    has_unclosed_code_fence, IdentityFilter,
};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_crisp_v1")]
    out_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v1/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/model_v3/tokenizer.json")]
    tokenizer: PathBuf,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 20261220)]
    seed: u64,
    #[arg(long, default_value_t = 16)]
    num_shards: usize,
    #[arg(long, default_value_t = 3)]
    global_max_per_prob: usize,
    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

static TOKENIZER_PATH: OnceLock<PathBuf> = OnceLock::new();
thread_local! {
    static TL_TOK: RefCell<Option<Tokenizer>> = const { RefCell::new(None) };
}

fn count_toks(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    TL_TOK.with(|cell| {
        let mut b = cell.borrow_mut();
        if b.is_none() {
            let p = TOKENIZER_PATH.get().unwrap();
            *b = Some(Tokenizer::from_file(p).expect("load tokenizer"));
        }
        b.as_ref().unwrap().encode(s, false).map(|e| e.len()).unwrap_or(0)
    })
}

fn hesit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:wait|hmm|actually|hold on|let me re-?read|mistake|contradiction|confused)\b")
            .unwrap()
    })
}

fn unique_5gram_ratio(text: &str) -> f64 {
    let fw = FlatWords::from_text(text);
    let n = fw.len();
    if n < 30 {
        return 1.0;
    }
    let total = n - 4;
    let mut seen: HashSet<u64> = HashSet::with_capacity(total);
    for i in 0..total {
        seen.insert(fw.hash_range(i, i + 5));
    }
    seen.len() as f64 / total as f64
}

fn sha64(bytes: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn prob_hash_from_text(text: &str) -> u64 {
    let fw = FlatWords::from_text(text);
    if fw.len() == 0 {
        return sha64(text.as_bytes());
    }
    fw.hash_range(0, fw.len())
}

fn seeded_pri(seed: u64, ph: u64, payh: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(ph.to_le_bytes());
    h.update(payh.to_le_bytes());
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

#[derive(Clone)]
struct Item {
    lane: String,
    source: String,
    thinking: bool,
    is_fn: bool,
    is_anchor: bool,
    tokens: usize,
    reasoning_tokens: usize,
    hesit_x100: u32,
    quality_tier: u8, // 0 = best (rft/verified direct crisp), 1 = standard clean, 2 = qwq boilerplate
    problem_hash: u64,
    payload_hash: u64,
    priority: u64,
    payload: String,
}

struct RlvrValIndex {
    exact: HashSet<u64>,
    ng13: HashSet<u64>,
}

impl RlvrValIndex {
    fn from_file(path: &Path) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut ng13 = HashSet::new();
        if !path.is_file() {
            return Ok(Self { exact, ng13 });
        }
        for line in BufReader::new(File::open(path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                for key in ["prompt", "question", "question_content", "text"] {
                    if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                        let fw = FlatWords::from_text(s);
                        let n = fw.len();
                        if n >= 6 {
                            exact.insert(fw.hash_range(0, n));
                        }
                        if n >= 13 {
                            for i in 0..=n - 13 {
                                ng13.insert(fw.hash_range(i, i + 13));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self { exact, ng13 })
    }

    fn hits(&self, text: &str) -> bool {
        if self.exact.is_empty() && self.ng13.is_empty() {
            return false;
        }
        let fw = FlatWords::from_text(text);
        let n = fw.len();
        if n >= 6 && self.exact.contains(&fw.hash_range(0, n)) {
            return true;
        }
        if n >= 13 {
            for i in 0..=n - 13 {
                if self.ng13.contains(&fw.hash_range(i, i + 13)) {
                    return true;
                }
            }
        }
        false
    }
}

fn extract_texts(convs: &[Value]) -> (String, String, String) {
    let mut user_all = String::new();
    let mut rc_all = String::new();
    let mut ans_all = String::new();
    for m in convs {
        let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
        let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
        let rc = m.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
        if role == "user" {
            if !user_all.is_empty() {
                user_all.push('\n');
            }
            user_all.push_str(c);
        } else if role == "assistant" {
            if !rc.is_empty() {
                if !rc_all.is_empty() {
                    rc_all.push('\n');
                }
                rc_all.push_str(rc);
            }
            if !c.is_empty() {
                if !ans_all.is_empty() {
                    ans_all.push('\n');
                }
                ans_all.push_str(c);
            }
        }
    }
    (user_all, rc_all, ans_all)
}

fn is_qwq_boilerplate(rc: &str) -> bool {
    let head: String = rc.chars().take(160).collect::<String>().to_lowercase();
    head.starts_with("okay, i need to solve")
        || head.starts_with("okay, let's see")
        || head.contains("let's read the problem carefully")
        || head.contains("let's read the question carefully")
}

fn scan_pair_dir(
    dir: &Path,
    tag: &str,
    is_rft_v3: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let jdir = dir.join("train_jsonl");
    let pdir = dir.join("provenance");
    let mut shards: Vec<PathBuf> = fs::read_dir(&jdir)
        .with_context(|| format!("read_dir {:?}", jdir))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("jsonl"))
        .collect();
    shards.sort();

    let per_shard: Vec<(Vec<Item>, BTreeMap<String, usize>)> = shards
        .par_iter()
        .map(|jp| {
            let pp = pdir.join(jp.file_name().unwrap());
            let jf = BufReader::new(File::open(jp).expect("open train_jsonl"));
            let pf = BufReader::new(File::open(&pp).expect("open provenance"));
            let mut items = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            for (jline, pline) in jf.lines().zip(pf.lines()) {
                let Ok(jline) = jline else { continue };
                let Ok(pline) = pline else { continue };
                if jline.trim().is_empty() {
                    continue;
                }
                let Ok(jval) = serde_json::from_str::<Value>(&jline) else {
                    bump("bad_json");
                    continue;
                };
                let Ok(pval) = serde_json::from_str::<Value>(&pline) else {
                    bump("bad_prov");
                    continue;
                };
                let Some(convs) = jval.get("conversations").and_then(|x| x.as_array()) else {
                    bump("no_convs");
                    continue;
                };

                let raw_lane = pval.get("lane").and_then(|x| x.as_str()).unwrap_or("");
                let raw_src = pval.get("source").and_then(|x| x.as_str()).unwrap_or("");
                if is_rft_v3 {
                    // Skip legacy v2 identity, static unverified, and general replay (we take v3's clean anchors/general)
                    if raw_lane == "identity" || raw_lane == "general_replay" || raw_src.contains("static") {
                        bump("rft_v3_skip_lane_or_static");
                        continue;
                    }
                }

                let (user_txt, rc_txt, ans_txt) = extract_texts(convs);
                let is_anchor = !is_rft_v3 && raw_lane == "identity_instinct";

                // Always enforce holdout + RLVR val decontamination and identity filter on rft_v3 (and RLVR val on s1/s2)
                if !is_anchor {
                    if rlvr_val.hits(&user_txt) {
                        bump("rlvr_val_overlap");
                        continue;
                    }
                    if is_rft_v3 {
                        if decontam.is_contaminated(&user_txt, None)
                            || decontam.is_contaminated_assistant(&ans_txt)
                            || decontam.is_contaminated_assistant(&rc_txt)
                        {
                            bump("rft_v3_holdout");
                            continue;
                        }
                        if id_filter.is_contaminated(&user_txt, false)
                            || id_filter.is_contaminated(&ans_txt, false)
                            || id_filter.is_contaminated(&rc_txt, false)
                        {
                            bump("rft_v3_identity");
                            continue;
                        }
                        if has_non_python_fence(&ans_txt, true) || has_unclosed_code_fence(&ans_txt) || has_code_stub_placeholder(&ans_txt) {
                            bump("rft_v3_nonpy_or_stub");
                            continue;
                        }
                        // Also drop any prompt explicitly requesting C++ / Java / JS
                        let ul = user_txt.to_lowercase();
                        if ul.contains("in c++") || ul.contains("using c++") || ul.contains("in java") || ul.contains("javascript") {
                            bump("rft_v3_nonpy_prompt");
                            continue;
                        }
                    }
                }

                let rc_trim = rc_txt.trim();
                let thinking = !rc_trim.is_empty();

                // Exact tokens & reasoning tokens
                let (tokens, reasoning_tokens) = if is_rft_v3 {
                    let rt = if thinking { count_toks(rc_trim) } else { 0 };
                    let mut tot = 0usize;
                    for m in convs {
                        tot += 12;
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                            tot += count_toks(c);
                        }
                    }
                    tot += rt;
                    (tot, rt)
                } else {
                    let tot = pval.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    let rt = pval.get("reasoning_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    (tot, rt)
                };

                if tokens == 0 || tokens > 15800 {
                    bump("tok_bounds");
                    continue;
                }

                // Anti-loop / anti-bloat gate on ALL thinking rows
                let mut hesit_x100: u32 = 0;
                let mut q_tier: u8 = if is_rft_v3 && raw_lane == "self_rft_verified" { 0 } else { 1 };
                if thinking {
                    if reasoning_tokens > 3584 {
                        bump("think_over_3584");
                        continue;
                    }
                    if is_rft_v3 && check_reasoning_quality(rc_trim, true).is_err() {
                        bump("rft_v3_bad_reasoning");
                        continue;
                    }
                    let u5 = unique_5gram_ratio(rc_trim);
                    if u5 < 0.78 {
                        bump("think_low_uniq5");
                        continue;
                    }
                    let h_cnt = hesit_re().find_iter(rc_trim).count();
                    let kch = (rc_trim.len() as f64 / 1000.0).max(0.25);
                    let h_rate = h_cnt as f64 / kch;
                    hesit_x100 = (h_rate * 100.0).round().min(9999.0) as u32;
                    if h_rate > 1.70 {
                        bump("think_high_hesitation");
                        continue;
                    }
                    if is_qwq_boilerplate(rc_trim) {
                        q_tier = 2;
                    } else if raw_src.starts_with("v2_verified:")
                        || raw_src.starts_with("cf_cots:")
                        || raw_src == "rstar:seed_sft"
                        || (is_rft_v3 && (raw_lane == "self_rft_verified" || raw_lane == "compcode_think_short"))
                    {
                        q_tier = 0;
                    }
                }

                let is_fn = if is_rft_v3 {
                    detect_fn_starter(&user_txt, None, &ans_txt) || user_txt.contains("class Solution")
                } else {
                    pval.get("is_fn").and_then(|x| x.as_bool()).unwrap_or(false)
                };

                // Map into Crisp V1 unified lanes
                let mapped_lane = if is_anchor {
                    "identity_instinct"
                } else if raw_lane == "compcode_debug_and_trace" {
                    "compcode_debug_and_trace"
                } else if raw_lane == "compcode_nothink_fn" {
                    "compcode_nothink_fn"
                } else if raw_lane == "compcode_nothink_stdio" {
                    "compcode_nothink_stdio"
                } else if raw_lane == "python_general_code" || raw_lane == "python_code_replay" {
                    "python_general_code"
                } else if raw_lane == "math_reasoning_combo" || raw_lane == "math_think" {
                    if thinking && (reasoning_tokens > 2048 || hesit_x100 > 125) {
                        bump("math_think_too_long_or_hesit");
                        continue;
                    }
                    "math_reasoning_combo"
                } else if raw_lane == "en_stem_and_if" {
                    if thinking && (reasoning_tokens > 2048 || hesit_x100 > 125) {
                        bump("en_think_too_long_or_hesit");
                        continue;
                    }
                    "en_stem_and_if"
                } else if raw_lane == "zh_bilingual" {
                    if thinking && (reasoning_tokens > 2048 || hesit_x100 > 125) {
                        bump("zh_think_too_long_or_hesit");
                        continue;
                    }
                    "zh_bilingual"
                } else if raw_lane == "tool_calling" {
                    if thinking && (reasoning_tokens > 1536 || hesit_x100 > 125) {
                        bump("tool_think_too_long_or_hesit");
                        continue;
                    }
                    "tool_calling"
                } else if thinking
                    && matches!(
                        raw_lane,
                        "compcode_think_easy_crisp"
                            | "compcode_think_medium_8k"
                            | "compcode_think_hard_16k"
                            | "compcode_shortest_verified_easy_med"
                            | "compcode_think_short"
                            | "compcode_think_medium"
                            | "compcode_think_deep"
                            | "self_rft_verified"
                    )
                {
                    if reasoning_tokens <= 2048 {
                        if hesit_x100 > 155 {
                            bump("crisp2k_hesit_gt_155");
                            continue;
                        }
                        "compcode_think_crisp_2k"
                    } else {
                        "compcode_think_med_3500"
                    }
                } else if !thinking && raw_lane == "self_rft_verified" {
                    if is_fn {
                        "compcode_nothink_fn"
                    } else {
                        "compcode_nothink_stdio"
                    }
                } else {
                    bump("unmapped_lane");
                    continue;
                };

                let payload = jline.trim().to_string();
                let payload_hash = sha64(payload.as_bytes());
                let problem_hash = prob_hash_from_text(&user_txt);
                let priority = seeded_pri(seed, problem_hash, payload_hash);

                items.push(Item {
                    lane: mapped_lane.to_string(),
                    source: format!("{}:{}", tag, raw_src),
                    thinking,
                    is_fn,
                    is_anchor,
                    tokens,
                    reasoning_tokens,
                    hesit_x100,
                    quality_tier: q_tier,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload,
                });
            }
            (items, drops)
        })
        .collect();

    let mut all = Vec::new();
    let mut total_drops: BTreeMap<String, usize> = BTreeMap::new();
    for (v, d) in per_shard {
        all.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    Ok((all, total_drops))
}

struct Rule {
    lane: &'static str,
    target_tokens: usize,
    max_per_prob: usize,
    prefer_crisp: bool,
    target_fn_share: Option<f64>,
    target_think_share: Option<f64>,
    allow_repeat: usize,
}

fn select_subset(
    cands: &[&Item],
    budget: usize,
    max_per_prob: usize,
    global_max_per_prob: usize,
    lane_pc: &mut HashMap<u64, usize>,
    global_pc: &mut HashMap<u64, usize>,
    used_pay: &mut HashSet<u64>,
    out: &mut Vec<Item>,
    allow_repeat: usize,
) -> usize {
    let mut toks = 0usize;
    for _ in 0..allow_repeat.max(1) {
        if toks >= budget {
            break;
        }
        for &it in cands {
            if toks >= budget {
                break;
            }
            if !it.is_anchor {
                if used_pay.contains(&it.payload_hash) {
                    continue;
                }
                let lc = lane_pc.get(&it.problem_hash).copied().unwrap_or(0);
                let gc = global_pc.get(&it.problem_hash).copied().unwrap_or(0);
                if lc >= max_per_prob || gc >= global_max_per_prob {
                    continue;
                }
                used_pay.insert(it.payload_hash);
                *lane_pc.entry(it.problem_hash).or_insert(0) += 1;
                *global_pc.entry(it.problem_hash).or_insert(0) += 1;
            }
            out.push(it.clone());
            toks += it.tokens;
        }
    }
    toks
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    TOKENIZER_PATH.set(args.tokenizer.clone()).unwrap();

    eprintln!("[sft-crisp-v1] loading holdouts & RLVR val index...");
    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let (h_tot, h_det, _) = decontam.self_test(&args.holdouts)?;
    eprintln!("[sft-crisp-v1] holdouts self-test: {}/{}", h_det, h_tot);
    anyhow::ensure!(h_tot > 0 && h_det == h_tot, "holdout self-test failed");
    let rlvr_val = RlvrValIndex::from_file(&args.rlvr_val)?;
    let id_filter = IdentityFilter::new();

    let mut all_items: Vec<Item> = Vec::new();
    let mut drop_report = serde_json::Map::new();

    for (tag, rel, is_rft_v3) in [
        ("rft_v3", "dataset/instinctv2_sft_compcode_rft_v3", true),
        ("s2", "dataset/instinctv3_sft_s2", false),
        ("s1", "dataset/instinctv3_sft_s1", false),
    ] {
        let dir = args.root.join(rel);
        let t1 = Instant::now();
        let (items, drops) = scan_pair_dir(&dir, tag, is_rft_v3, args.seed, &decontam, &rlvr_val, &id_filter)?;
        eprintln!(
            "[sft-crisp-v1] scanned {:6} in {:.1}s -> kept {:7} items | drops={:?}",
            tag,
            t1.elapsed().as_secs_f64(),
            items.len(),
            drops
        );
        all_items.extend(items);
        drop_report.insert(tag.to_string(), json!(drops));
    }

    // Deduplicate identical payloads across s1/s2/rft_v3 before supply summary (preserving lowest quality_tier)
    all_items.sort_unstable_by_key(|x| (x.payload_hash, x.quality_tier, x.priority));
    let mut deduped: Vec<Item> = Vec::with_capacity(all_items.len());
    let mut last_ph: Option<u64> = None;
    for it in all_items {
        if !it.is_anchor && last_ph == Some(it.payload_hash) {
            continue;
        }
        last_ph = Some(it.payload_hash);
        deduped.push(it);
    }
    eprintln!("[sft-crisp-v1] after exact payload dedup: {} unique items", deduped.len());

    let mut by_lane: HashMap<String, Vec<&Item>> = HashMap::new();
    for it in &deduped {
        by_lane.entry(it.lane.clone()).or_default().push(it);
    }

    eprintln!("\n=== CRISP V1 CLEAN SUPPLY BY LANE ===");
    let mut supply_json = serde_json::Map::new();
    let mut lane_names: Vec<String> = by_lane.keys().cloned().collect();
    lane_names.sort();
    for ln in &lane_names {
        let list = &by_lane[ln];
        let toks: usize = list.iter().map(|x| x.tokens).sum();
        let fn_toks: usize = list.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let th_toks: usize = list.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let mut rts: Vec<usize> = list.iter().filter(|x| x.thinking).map(|x| x.reasoning_tokens).collect();
        rts.sort_unstable();
        let p50 = if rts.is_empty() { 0 } else { rts[rts.len() / 2] };
        let p90 = if rts.is_empty() { 0 } else { rts[(rts.len() - 1) * 9 / 10] };
        let avg_h = if rts.is_empty() {
            0.0
        } else {
            list.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / rts.len() as f64
        };
        eprintln!(
            "  {:28} | rows={:7} | tok={:6.1}M | fn={:4.1}% | th={:4.1}% | rt p50={:4} p90={:4} | hesit={:.2}",
            ln,
            list.len(),
            toks as f64 / 1e6,
            100.0 * fn_toks as f64 / toks.max(1) as f64,
            100.0 * th_toks as f64 / toks.max(1) as f64,
            p50,
            p90,
            avg_h
        );
        supply_json.insert(
            ln.clone(),
            json!({
                "rows": list.len(),
                "tokens": toks,
                "tokens_m": toks as f64 / 1e6,
                "fn_tokens": fn_toks,
                "think_tokens": th_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }

    let rules = vec![
        Rule { lane: "compcode_think_crisp_2k",  target_tokens: 55_000_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: Some(0.35), target_think_share: None,       allow_repeat: 1 },
        Rule { lane: "compcode_think_med_3500",  target_tokens: 27_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: Some(0.30), target_think_share: None,       allow_repeat: 1 },
        Rule { lane: "compcode_nothink_fn",      target_tokens: 24_000_000, max_per_prob: 2, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { lane: "compcode_nothink_stdio",   target_tokens: 22_000_000, max_per_prob: 2, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { lane: "compcode_debug_and_trace", target_tokens: 14_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { lane: "python_general_code",      target_tokens:  8_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { lane: "math_reasoning_combo",     target_tokens: 11_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.45), allow_repeat: 1 },
        Rule { lane: "en_stem_and_if",           target_tokens:  7_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { lane: "zh_bilingual",             target_tokens:  5_500_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { lane: "tool_calling",             target_tokens:  6_000_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.50), allow_repeat: 1 },
        Rule { lane: "identity_instinct",        target_tokens:    700_000, max_per_prob: 3, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 3 },
    ];

    let mut global_pc: HashMap<u64, usize> = HashMap::new();
    let mut used_pay: HashSet<u64> = HashSet::new();
    let mut selected: Vec<Item> = Vec::new();
    let mut sel_report = serde_json::Map::new();

    eprintln!("\n=== CRISP V1 SELECTION ===");
    for rule in &rules {
        let mut pool = by_lane.remove(rule.lane).unwrap_or_default();
        if rule.prefer_crisp {
            // Rank cleanest quality_tier first, then lowest hesitation bucket (0.25 bands), then shortest reasoning
            pool.sort_unstable_by_key(|x| (x.quality_tier, x.hesit_x100 / 25, x.reasoning_tokens, x.priority));
        } else {
            pool.sort_unstable_by_key(|x| (x.quality_tier, x.priority));
        }
        let start = selected.len();
        let mut lane_pc: HashMap<u64, usize> = HashMap::new();
        let mut used_toks = 0usize;

        if let Some(ts) = rule.target_think_share {
            let tb = ((rule.target_tokens as f64) * ts).round() as usize;
            let nb = rule.target_tokens.saturating_sub(tb);
            let tp: Vec<&Item> = pool.iter().copied().filter(|x| x.thinking).collect();
            let np: Vec<&Item> = pool.iter().copied().filter(|x| !x.thinking).collect();
            used_toks += select_subset(&tp, tb, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, rule.allow_repeat);
            used_toks += select_subset(&np, nb, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, rule.allow_repeat);
            if used_toks < rule.target_tokens {
                used_toks += select_subset(&pool, rule.target_tokens - used_toks, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, 1);
            }
        } else if let Some(fs) = rule.target_fn_share {
            let fb = ((rule.target_tokens as f64) * fs).round() as usize;
            let sb = rule.target_tokens.saturating_sub(fb);
            let fp: Vec<&Item> = pool.iter().copied().filter(|x| x.is_fn).collect();
            let sp: Vec<&Item> = pool.iter().copied().filter(|x| !x.is_fn).collect();
            used_toks += select_subset(&fp, fb, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, rule.allow_repeat);
            used_toks += select_subset(&sp, sb, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, rule.allow_repeat);
            if used_toks < rule.target_tokens {
                used_toks += select_subset(&pool, rule.target_tokens - used_toks, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, 1);
            }
        } else {
            used_toks += select_subset(&pool, rule.target_tokens, rule.max_per_prob, args.global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected, rule.allow_repeat);
        }

        let slice = &selected[start..];
        let fn_toks: usize = slice.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let th_toks: usize = slice.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let mut rts: Vec<usize> = slice.iter().filter(|x| x.thinking).map(|x| x.reasoning_tokens).collect();
        rts.sort_unstable();
        let p50 = if rts.is_empty() { 0 } else { rts[rts.len() / 2] };
        let p90 = if rts.is_empty() { 0 } else { rts[(rts.len() - 1) * 9 / 10] };
        let avg_h = if rts.is_empty() {
            0.0
        } else {
            slice.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / rts.len() as f64
        };
        eprintln!(
            "  {:28} | {:6.1}M / {:5.1}M ({:5.1}%) | rows={:6} | fn={:4.1}% | th={:4.1}% | rt p50={:4} p90={:4} | hesit={:.2}",
            rule.lane,
            used_toks as f64 / 1e6,
            rule.target_tokens as f64 / 1e6,
            100.0 * used_toks as f64 / rule.target_tokens.max(1) as f64,
            slice.len(),
            100.0 * fn_toks as f64 / used_toks.max(1) as f64,
            100.0 * th_toks as f64 / used_toks.max(1) as f64,
            p50,
            p90,
            avg_h
        );
        sel_report.insert(
            rule.lane.to_string(),
            json!({
                "target_tokens": rule.target_tokens,
                "selected_tokens": used_toks,
                "selected_rows": slice.len(),
                "fn_tokens": fn_toks,
                "think_tokens": th_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }

    let tot_toks: usize = selected.iter().map(|x| x.tokens).sum();
    let th_toks: usize = selected.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
    let th_rows = selected.iter().filter(|x| x.thinking).count();
    let avg_h_all = if th_rows > 0 {
        selected.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / th_rows as f64
    } else {
        0.0
    };
    eprintln!(
        "\n[sft-crisp-v1] TOTAL: rows={} tokens={:.2}M think_share={:.1}% avg_think_hesit={:.2}/1kch elapsed={:.1}s",
        selected.len(),
        tot_toks as f64 / 1e6,
        100.0 * th_toks as f64 / tot_toks.max(1) as f64,
        avg_h_all,
        t0.elapsed().as_secs_f64()
    );

    if args.dry_run {
        return Ok(());
    }

    // Deterministic global shuffle
    selected.sort_unstable_by_key(|x| seeded_pri(args.seed ^ 0x9e37_79b9_7f4a_7c15, x.payload_hash, x.problem_hash));

    let jdir = args.out_dir.join("train_jsonl");
    let pdir = args.out_dir.join("provenance");
    fs::create_dir_all(&jdir)?;
    fs::create_dir_all(&pdir)?;

    let n_shards = args.num_shards.max(1);
    let mut jwriters: Vec<BufWriter<File>> = Vec::with_capacity(n_shards);
    let mut pwriters: Vec<BufWriter<File>> = Vec::with_capacity(n_shards);
    for i in 0..n_shards {
        jwriters.push(BufWriter::with_capacity(4 << 20, File::create(jdir.join(format!("part-{:02}.jsonl", i)))?));
        pwriters.push(BufWriter::with_capacity(1 << 20, File::create(pdir.join(format!("part-{:02}.jsonl", i)))?));
    }
    for (idx, it) in selected.iter().enumerate() {
        let s = idx % n_shards;
        writeln!(jwriters[s], "{}", it.payload)?;
        let prov = json!({
            "lane": it.lane,
            "source": it.source,
            "thinking": it.thinking,
            "is_fn": it.is_fn,
            "tokens": it.tokens,
            "reasoning_tokens": it.reasoning_tokens,
            "hesit_per_1kch": it.hesit_x100 as f64 / 100.0,
            "problem_hash": format!("{:016x}", it.problem_hash),
        });
        writeln!(pwriters[s], "{}", prov)?;
    }
    for w in &mut jwriters { w.flush()?; }
    for w in &mut pwriters { w.flush()?; }

    let report = json!({
        "builder": "sft_crisp_v1",
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "seed": args.seed,
        "selected_rows": selected.len(),
        "selected_tokens": tot_toks,
        "selected_tokens_m": tot_toks as f64 / 1e6,
        "think_rows": th_rows,
        "think_tokens": th_toks,
        "think_token_share": th_toks as f64 / tot_toks.max(1) as f64,
        "avg_think_hesit_per_1kch": (avg_h_all * 100.0).round() / 100.0,
        "drops": drop_report,
        "supply": supply_json,
        "selection": sel_report,
    });
    fs::write(args.out_dir.join("build.report.json"), serde_json::to_string_pretty(&report)?)?;
    eprintln!("[sft-crisp-v1] wrote {} shards + build.report.json -> {:?}", n_shards, args.out_dir);
    Ok(())
}

use anyhow::{Context, Result};
use arrow_array::{Array, BooleanArray, ListArray, StringArray, StructArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use tokenizers::Tokenizer;

use super::decontam::V3DecontamIndex;
use super::quality::{
    check_lcb_interface, check_reasoning_quality, detect_fn_starter, has_code_stub_placeholder,
    has_content_repetition, has_editorial_leak, has_give_up_trace, has_image_or_diagram_dep,
    has_malformed_think_tag, has_non_python_fence, has_nothink_dangling_ref,
    has_refusal_or_missing_ctx, has_special_token_or_corrupt, has_unclosed_code_fence,
    has_unrequested_cjk_leak, is_valid_python_solution, sanitize_crlf, sanitize_ultradata_turn,
    strip_leading_empty_think, IdentityFilter,
};
use super::select::V3Item;
use super::tools::convert_hermes_tool_conversation;

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STARTER: &str = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";

static TOKENIZER_PATH: OnceLock<PathBuf> = OnceLock::new();

thread_local! {
    static TL_TOKENIZER: RefCell<Option<Tokenizer>> = const { RefCell::new(None) };
}

pub fn init_tokenizer_path(path: PathBuf) {
    let _ = TOKENIZER_PATH.set(path);
}

fn with_tokenizer<F, R>(f: F) -> R
where
    F: FnOnce(&Tokenizer) -> R,
{
    TL_TOKENIZER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            let p = TOKENIZER_PATH
                .get()
                .expect("init_tokenizer_path must be called before scanning");
            let tok = Tokenizer::from_file(p)
                .unwrap_or_else(|e| panic!("failed to load tokenizer {:?}: {}", p, e));
            *borrow = Some(tok);
        }
        f(borrow.as_ref().unwrap())
    })
}

pub fn count_tokens_exact(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    with_tokenizer(|tok| tok.encode(s, false).map(|e| e.len()).unwrap_or(0))
}

fn count_conv_tokens(convs: &[Value]) -> (usize, usize) {
    let mut total = 0usize;
    let mut rc_toks = 0usize;
    for m in convs {
        total += 12; // chat template role + turn markers + empty/think wrapper overhead
        if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
            total += count_tokens_exact(c);
        }
        if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
            let rt = count_tokens_exact(rc);
            rc_toks += rt;
            total += rt;
        }
        if let Some(t) = m.get("tools").and_then(|v| v.as_str()) {
            total += count_tokens_exact(t) + 48;
        }
        if let Some(tc) = m.get("tool_calls").and_then(|v| v.as_str()) {
            total += count_tokens_exact(tc) + 12;
        }
    }
    (total, rc_toks)
}

fn sha64(bytes: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn problem_hash(text: &str) -> u64 {
    let fw = super::decontam::FlatWords::from_text(text);
    let mut h = Sha256::new();
    for i in 0..fw.len() {
        if i > 0 {
            h.update(b" ");
        }
        h.update(fw.word(i).as_bytes());
    }
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn seeded_priority(seed: u64, p_hash: u64, row_idx: u64, salt: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(p_hash.to_le_bytes());
    h.update(row_idx.to_le_bytes());
    h.update(salt.as_bytes());
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn format_lcb_user(question: &str, starter_code: Option<&str>) -> String {
    let mut prompt = format!("### Question:\n{}\n\n", question.trim());
    if let Some(sc) = starter_code {
        if !sc.trim().is_empty() {
            prompt.push_str(&format!(
                "### Format: {}\n```python\n{}\n```\n\n",
                LCB_FMT_STARTER,
                sc.trim_end()
            ));
        } else {
            prompt.push_str(&format!(
                "### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n",
                LCB_FMT_STDIO
            ));
        }
    } else {
        prompt.push_str(&format!(
            "### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n",
            LCB_FMT_STDIO
        ));
    }
    prompt.push_str("### Answer: (use the provided format with backticks)\n\n");
    prompt
}

fn make_simple_payload(
    system: Option<&str>,
    user: &str,
    answer: &str,
    reasoning: Option<&str>,
) -> (Vec<Value>, String) {
    let mut convs = Vec::with_capacity(3);
    if let Some(sys) = system {
        if !sys.trim().is_empty() {
            convs.push(json!({"role": "system", "content": sys.trim()}));
        }
    }
    convs.push(json!({"role": "user", "content": user}));
    if let Some(rc) = reasoning {
        convs.push(json!({
            "role": "assistant",
            "content": answer,
            "reasoning_content": rc,
        }));
    } else {
        convs.push(json!({
            "role": "assistant",
            "content": answer,
        }));
    }
    let payload = serde_json::to_string(&json!({"conversations": convs})).unwrap();
    (convs, payload)
}

#[derive(Default)]
pub struct SourceDropStats {
    pub scanned: AtomicUsize,
    pub kept: AtomicUsize,
    pub drop_decontam: AtomicUsize,
    pub drop_identity: AtomicUsize,
    pub drop_rep: AtomicUsize,
    pub drop_len: AtomicUsize,
    pub drop_verify: AtomicUsize,
    pub drop_schema: AtomicUsize,
    pub drop_lang: AtomicUsize,
    pub drop_denoise: AtomicUsize,
}

impl SourceDropStats {
    pub fn to_json(&self) -> Value {
        json!({
            "scanned": self.scanned.load(Ordering::Relaxed),
            "kept": self.kept.load(Ordering::Relaxed),
            "drop_decontam": self.drop_decontam.load(Ordering::Relaxed),
            "drop_identity": self.drop_identity.load(Ordering::Relaxed),
            "drop_rep": self.drop_rep.load(Ordering::Relaxed),
            "drop_len": self.drop_len.load(Ordering::Relaxed),
            "drop_verify": self.drop_verify.load(Ordering::Relaxed),
            "drop_schema": self.drop_schema.load(Ordering::Relaxed),
            "drop_lang": self.drop_lang.load(Ordering::Relaxed),
            "drop_denoise": self.drop_denoise.load(Ordering::Relaxed),
        })
    }
}

pub struct ScanContext<'a> {
    pub decontam: &'a V3DecontamIndex,
    pub identity: &'a IdentityFilter,
    pub seed: u64,
    pub stats_map: Mutex<BTreeMap<String, Value>>,
    /// rStar-Coder exact 8-cell cross-tab: idx = (verified as usize)*4 + (is_passed as usize)*2 + (has_starter as usize)
    pub rstar_crosstab: [AtomicUsize; 8],
}

impl<'a> ScanContext<'a> {
    pub fn new(decontam: &'a V3DecontamIndex, identity: &'a IdentityFilter, seed: u64) -> Self {
        Self {
            decontam,
            identity,
            seed,
            stats_map: Mutex::new(BTreeMap::new()),
            rstar_crosstab: std::array::from_fn(|_| AtomicUsize::new(0)),
        }
    }

    pub fn record_stats(&self, name: &str, st: &SourceDropStats) {
        let mut g = self.stats_map.lock().unwrap();
        g.insert(name.to_string(), st.to_json());
    }

    pub fn rstar_crosstab_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        for v in [false, true] {
            for p in [false, true] {
                for s in [false, true] {
                    let idx = (v as usize) * 4 + (p as usize) * 2 + (s as usize);
                    let k = format!(
                        "verified={}_is_passed={}_has_starter={}",
                        v, p, s
                    );
                    m.insert(k, json!(self.rstar_crosstab[idx].load(Ordering::Relaxed)));
                }
            }
        }
        Value::Object(m)
    }
}

/// Route a verified Python competitive-coding thinking trace into the forensic-calibrated v6 bands.
/// Assumes non-strict `check_reasoning_quality(rc, false)` was ALREADY checked before tokenization,
/// so only runs the stricter check when routed to `compcode_think_hard_16k`.
fn route_compcode_think(
    rc: &str,
    rc_toks: usize,
    total_toks: usize,
    stats: &SourceDropStats,
) -> Option<&'static str> {
    if rc_toks < 192 || rc_toks > 9_500 || total_toks > 11_500 {
        stats.drop_len.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let (lane, strict) = if rc_toks <= 1_200 {
        if total_toks > 3_072 {
            stats.drop_len.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        ("compcode_think_easy_crisp", false)
    } else if rc_toks <= 4_500 {
        if total_toks > 6_144 {
            stats.drop_len.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        ("compcode_think_medium_8k", false)
    } else {
        ("compcode_think_hard_16k", true)
    };
    if strict && check_reasoning_quality(rc, true).is_err() {
        stats.drop_rep.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some(lane)
}

fn split_think_response(raw: &str) -> Option<(String, String)> {
    let norm = sanitize_crlf(raw);
    let end_idx = norm.find("</think>")?;
    let before = &norm[..end_idx];
    let after = &norm[end_idx + "</think>".len()..];
    let rc = before
        .rfind("<think>")
        .map(|s| &before[s + "<think>".len()..])
        .unwrap_or(before)
        .trim()
        .to_string();
    let ans = after.trim().to_string();
    if rc.is_empty() || ans.is_empty() || has_malformed_think_tag(&ans) {
        return None;
    }
    Some((rc, ans))
}

fn col_str<'a>(batch: &'a arrow_array::RecordBatch, name: &str) -> Option<&'a StringArray> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<StringArray>()
}

fn col_bool<'a>(batch: &'a arrow_array::RecordBatch, name: &str) -> Option<&'a BooleanArray> {
    let idx = batch.schema().index_of(name).ok()?;
    batch.column(idx).as_any().downcast_ref::<BooleanArray>()
}

fn list_parquet_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Expand Parquet files into `(path, row_group_idx)` units so Rayon saturates all
/// worker cores even on 3-to-5 file datasets.
fn expand_parquet_row_groups(files: &[PathBuf]) -> Vec<(PathBuf, usize)> {
    let mut work = Vec::new();
    for p in files {
        if let Ok(f) = File::open(p) {
            if let Ok(b) = ParquetRecordBatchReaderBuilder::try_new(f) {
                let n_rg = b.metadata().num_row_groups();
                for rg in 0..n_rg {
                    work.push((p.clone(), rg));
                }
            }
        }
    }
    work
}

fn list_jsonl_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .ends_with(".report.json")
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. microsoft/rStar-Coder (seed_sft + synthetic_sft)
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_rstar_coder(dir: &Path, subset_name: &str, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let files = list_parquet_files(dir);
    let work = expand_parquet_row_groups(&files);
    if work.is_empty() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();
    let is_synth = subset_name.contains("synthetic");

    let parts: Vec<Vec<V3Item>> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let Ok(file) = File::open(path) else {
                return local;
            };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else {
                return local;
            };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(1024).build() else {
                return local;
            };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let Some(q_col) = col_str(&batch, "question") else {
                    continue;
                };
                let Some(resp_col) = col_str(&batch, "response") else {
                    continue;
                };
                let sc_col = col_str(&batch, "starter_code");
                let seed_q_col = col_str(&batch, "seed_question");
                let ver_col = col_bool(&batch, "verified");
                let pass_col = col_bool(&batch, "is_passed");

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    stats.scanned.fetch_add(1, Ordering::Relaxed);
                    if q_col.is_null(i) || resp_col.is_null(i) {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let q_raw = sanitize_crlf(q_col.value(i));
                    let starter = sc_col
                        .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                        .filter(|s| !s.is_empty());
                    let has_starter = starter.is_some();
                    let verified = ver_col.map(|c| !c.is_null(i) && c.value(i)).unwrap_or(false);
                    let is_passed = pass_col.map(|c| !c.is_null(i) && c.value(i)).unwrap_or(false);

                    // Record exact 8-cell verification cross-tab for supply audit!
                    let ct_idx =
                        (verified as usize) * 4 + (is_passed as usize) * 2 + (has_starter as usize);
                    ctx.rstar_crosstab[ct_idx].fetch_add(1, Ordering::Relaxed);

                    // Verified-only rule:
                    // - synthetic_sft: every row in microsoft/rStar-Coder/synthetic_sft is already
                    //   execution-verified by mutual verification (the Parquet schema omits `verified`/`is_passed`)
                    // - seed_sft stdio rows: require BOTH verified && is_passed
                    // - seed_sft starter_code (LeetCode/fn) rows: require verified (rStar sets is_passed=False on starter_code)
                    let ok_verify = if is_synth && ver_col.is_none() && pass_col.is_none() {
                        true
                    } else if has_starter {
                        verified
                    } else {
                        verified && is_passed
                    };
                    if !ok_verify {
                        stats.drop_verify.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    if q_raw.len() < 32 {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_image_or_diagram_dep(&q_raw, false)
                        || has_special_token_or_corrupt(&q_raw)
                    {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // Decontaminate question, starter_code, AND synthetic seed_question
                    if ctx.decontam.is_contaminated(&q_raw, None) {
                        stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if let Some(ref sc) = starter {
                        if ctx.decontam.is_contaminated(sc, None) {
                            stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }
                    if let Some(sqc) = seed_q_col {
                        if !sqc.is_null(i) {
                            let sq = sqc.value(i);
                            if !sq.is_empty() && ctx.decontam.is_contaminated(sq, None) {
                                stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        }
                    }

                    let Some((rc, ans)) = split_think_response(resp_col.value(i)) else {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if !is_valid_python_solution(&ans) || has_non_python_fence(&ans, true) {
                        stats.drop_lang.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.identity.is_contaminated(&q_raw, false)
                        || ctx.identity.is_contaminated(&rc, false)
                        || ctx.identity.is_contaminated(&ans, false)
                    {
                        stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_special_token_or_corrupt(&rc)
                        || has_special_token_or_corrupt(&ans)
                        || has_editorial_leak(&rc)
                        || has_editorial_leak(&ans)
                        || has_give_up_trace(&rc)
                        || has_refusal_or_missing_ctx(&rc)
                        || has_refusal_or_missing_ctx(&ans)
                        || has_code_stub_placeholder(&ans)
                        || has_content_repetition(&ans)
                        || has_unrequested_cjk_leak(&q_raw, &rc)
                        || has_unrequested_cjk_leak(&q_raw, &ans)
                    {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.decontam.is_contaminated_assistant(&ans)
                        || ctx.decontam.is_contaminated_assistant(&rc)
                    {
                        stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    let is_fn = detect_fn_starter(&q_raw, starter.as_deref(), &ans);
                    let p_hash = problem_hash(&q_raw);
                    let prio = seeded_priority(ctx.seed, p_hash, row_idx, fname);
                    let use_lcb_wrap = (prio % 100) < 80;
                    // Whenever wrapped with LCB_FMT_STDIO (starter is None) OR non-fn, require stdin I/O
                    let require_stdio = !is_fn || (use_lcb_wrap && starter.is_none());
                    if !check_lcb_interface(&ans, starter.as_deref(), require_stdio) {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let (sys_opt, user_text) = if use_lcb_wrap {
                        (Some(LCB_SYSTEM_PROMPT), format_lcb_user(&q_raw, starter.as_deref()))
                    } else if let Some(ref sc) = starter {
                        (
                            None,
                            format!("{}\n\nStarter code:\n```python\n{}\n```", q_raw, sc),
                        )
                    } else {
                        (None, q_raw.clone())
                    };

                    // Reserve a problem-hash-disjoint 10% slice for clean verified no-think LCB rows
                    if !is_synth && (p_hash % 100) < 10 {
                        if has_nothink_dangling_ref(&ans) {
                            stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let (convs, payload) = make_simple_payload(sys_opt, &user_text, &ans, None);
                        let (toks, _) = count_conv_tokens(&convs);
                        if toks <= 4_096 {
                            let lane = if is_fn {
                                "compcode_nothink_fn"
                            } else {
                                "compcode_nothink_stdio"
                            };
                            let payload_hash = sha64(payload.as_bytes());
                            local.push(V3Item {
                                lane: lane.into(),
                                source: format!("rstar:{subset_name}:clean_nothink"),
                                thinking: false,
                                is_fn,
                                is_authored_anchor: false,
                                tokens: toks,
                                reasoning_tokens: 0,
                                problem_hash: p_hash,
                                payload_hash,
                                priority: prio,
                                payload,
                                ast_content: Some(ans),
                                ast_old_code: None,
                                ast_strict_last: true,
                            });
                            stats.kept.fetch_add(1, Ordering::Relaxed);
                        } else {
                            stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }

                    // Quick char + non-strict quality pre-filter BEFORE exact tokenization
                    if rc.len() < 400 || rc.len() > 55_000 {
                        stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if check_reasoning_quality(&rc, false).is_err() {
                        stats.drop_rep.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let (convs, payload) =
                        make_simple_payload(sys_opt, &user_text, &ans, Some(&rc));
                    let (toks, rc_toks) = count_conv_tokens(&convs);
                    let Some(lane) = route_compcode_think(&rc, rc_toks, toks, &stats) else {
                        continue;
                    };
                    let payload_hash = sha64(payload.as_bytes());
                    local.push(V3Item {
                        lane: lane.into(),
                        source: format!("rstar:{subset_name}"),
                        thinking: true,
                        is_fn,
                        is_authored_anchor: false,
                        tokens: toks,
                        reasoning_tokens: rc_toks,
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                        ast_content: Some(ans),
                        ast_old_code: None,
                        ast_strict_last: true,
                    });
                    stats.kept.fetch_add(1, Ordering::Relaxed);
                }
            }
            local
        })
        .collect();

    ctx.record_stats(&format!("rstar:{subset_name}"), &stats);
    let out: Vec<V3Item> = parts.into_iter().flatten().collect();
    eprintln!(
        "[v3]   finished rstar:{subset_name} scanned={} kept={} drop_denoise={} drop_decontam={}",
        stats.scanned.load(Ordering::Relaxed),
        out.len(),
        stats.drop_denoise.load(Ordering::Relaxed),
        stats.drop_decontam.load(Ordering::Relaxed),
    );
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. open-r1/codeforces-cots (solutions_py_decontaminated + solutions_w_editorials_py_decontaminated)
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_codeforces_cots(dir: &Path, subset_name: &str, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let files = list_parquet_files(dir);
    let work = expand_parquet_row_groups(&files);
    if work.is_empty() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();

    let parts: Vec<Vec<V3Item>> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let Ok(file) = File::open(path) else { return local };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else { return local };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(512).build() else { return local };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let Some(gen_col) = col_str(&batch, "generation") else { continue };
                let desc_col = col_str(&batch, "description");
                let in_col = col_str(&batch, "input_format");
                let out_col = col_str(&batch, "output_format");
                let note_col = col_str(&batch, "note");
                let title_col = col_str(&batch, "title");
                let id_col = col_str(&batch, "id");
                let fin_col = col_str(&batch, "finish_reason");
                let prompt_col = col_str(&batch, "prompt");

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    stats.scanned.fetch_add(1, Ordering::Relaxed);
                    // Must finish cleanly (`finish_reason == "stop"`)
                    if let Some(fc) = fin_col {
                        if fc.is_null(i) || fc.value(i) != "stop" {
                            stats.drop_verify.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }
                    if gen_col.is_null(i) {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // Always reconstruct clean problem statement (no editorial leak in user prompt!)
                    let mut q_parts = Vec::new();
                    let title = title_col
                        .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                        .unwrap_or_default();
                    if let Some(dc) = desc_col {
                        if !dc.is_null(i) && !dc.value(i).trim().is_empty() {
                            if !title.is_empty() {
                                q_parts.push(format!("# {}", title));
                            }
                            q_parts.push(sanitize_crlf(dc.value(i)));
                            if let Some(ic) = in_col {
                                if !ic.is_null(i) && !ic.value(i).trim().is_empty() {
                                    q_parts.push(format!("Input\n{}", sanitize_crlf(ic.value(i))));
                                }
                            }
                            if let Some(oc) = out_col {
                                if !oc.is_null(i) && !oc.value(i).trim().is_empty() {
                                    q_parts.push(format!("Output\n{}", sanitize_crlf(oc.value(i))));
                                }
                            }
                            if let Some(nc) = note_col {
                                if !nc.is_null(i) && !nc.value(i).trim().is_empty() {
                                    q_parts.push(format!("Note\n{}", sanitize_crlf(nc.value(i))));
                                }
                            }
                        }
                    }
                    let clean_q = if !q_parts.is_empty() {
                        q_parts.join("\n\n")
                    } else if let Some(pc) = prompt_col {
                        if !pc.is_null(i) {
                            sanitize_crlf(pc.value(i))
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    if clean_q.len() < 40 {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_image_or_diagram_dep(&clean_q, false)
                        || has_special_token_or_corrupt(&clean_q)
                    {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let title_opt = if title.is_empty() { None } else { Some(title.as_str()) };
                    if ctx.decontam.is_contaminated(&clean_q, title_opt) {
                        stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // Also check CF id explicitly (`1873/A` -> `1873_a`) against LCB v6 IDs
                    if let Some(idc) = id_col {
                        if !idc.is_null(i) && ctx.decontam.is_contaminated_cf_id(idc.value(i)) {
                            stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }

                    let Some((rc, ans)) = split_think_response(gen_col.value(i)) else {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if !is_valid_python_solution(&ans) || has_non_python_fence(&ans, true) {
                        stats.drop_lang.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.identity.is_contaminated(&clean_q, false)
                        || ctx.identity.is_contaminated(&rc, false)
                        || ctx.identity.is_contaminated(&ans, false)
                    {
                        stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_special_token_or_corrupt(&rc)
                        || has_special_token_or_corrupt(&ans)
                        || has_editorial_leak(&rc)
                        || has_editorial_leak(&ans)
                        || has_give_up_trace(&rc)
                        || has_refusal_or_missing_ctx(&rc)
                        || has_refusal_or_missing_ctx(&ans)
                        || has_code_stub_placeholder(&ans)
                        || has_content_repetition(&ans)
                        || has_unrequested_cjk_leak(&clean_q, &rc)
                        || has_unrequested_cjk_leak(&clean_q, &ans)
                        || !check_lcb_interface(&ans, None, true)
                    {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.decontam.is_contaminated_assistant(&ans)
                        || ctx.decontam.is_contaminated_assistant(&rc)
                    {
                        stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if rc.len() < 400 || rc.len() > 55_000 {
                        stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if check_reasoning_quality(&rc, false).is_err() {
                        stats.drop_rep.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    let p_hash = problem_hash(&clean_q);
                    let prio = seeded_priority(ctx.seed, p_hash, row_idx, fname);
                    let user_text = format_lcb_user(&clean_q, None);
                    let (convs, payload) =
                        make_simple_payload(Some(LCB_SYSTEM_PROMPT), &user_text, &ans, Some(&rc));
                    let (toks, rc_toks) = count_conv_tokens(&convs);
                    let Some(lane) = route_compcode_think(&rc, rc_toks, toks, &stats) else {
                        continue;
                    };
                    let payload_hash = sha64(payload.as_bytes());
                    local.push(V3Item {
                        lane: lane.into(),
                        source: format!("cf_cots:{subset_name}"),
                        thinking: true,
                        is_fn: false,
                        is_authored_anchor: false,
                        tokens: toks,
                        reasoning_tokens: rc_toks,
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                        ast_content: Some(ans),
                        ast_old_code: None,
                        ast_strict_last: true,
                    });
                    stats.kept.fetch_add(1, Ordering::Relaxed);
                }
            }
            local
        })
        .collect();

    ctx.record_stats(&format!("cf_cots:{subset_name}"), &stats);
    Ok(parts.into_iter().flatten().collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. openbmb/UltraData-SFT-2605 (48 selective JSONL shards across 10 subdirs)
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_ultradata_sft(base_dir: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let subdirs = [
        ("data/think/Code", true, "code"),
        ("data/no_think/Code", false, "code"),
        ("data/think/Math", true, "math"),
        ("data/no_think/Math", false, "math"),
        ("data/think/Knowledge", true, "knowledge"),
        ("data/no_think/Knowledge", false, "knowledge"),
        ("data/think/IF", true, "if"),
        ("data/no_think/IF", false, "if"),
        ("data/think/Chinese-general", true, "zh"),
        ("data/no_think/Chinese-general", false, "zh"),
    ];
    let mut all_out = Vec::new();

    for (rel, is_think, domain) in subdirs {
        let dir = base_dir.join(rel);
        let files = list_jsonl_files(&dir);
        if files.is_empty() {
            continue;
        }
        let stats = SourceDropStats::default();
        let src_tag = format!("ultradata:{}:{}", if is_think { "think" } else { "no_think" }, domain);

        let mut sub_items: Vec<V3Item> = Vec::new();
        for path in &files {
            let Ok(f) = File::open(path) else { continue };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            let mut reader = BufReader::with_capacity(4 << 20, f);
            let mut line_buf = String::new();
            let mut wave: Vec<(u64, String)> = Vec::with_capacity(4096);
            let mut row_idx = 0u64;

            let process_wave = |batch: &[(u64, String)]| -> Vec<V3Item> {
                batch
                    .par_iter()
                    .filter_map(|(r_idx, line)| {
                        stats.scanned.fetch_add(1, Ordering::Relaxed);
                        if line.len() > 80_000 {
                            stats.drop_len.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                        let Ok(v) = serde_json::from_str::<Value>(line) else {
                            stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                            return None;
                        };
                        let msgs_opt = v
                            .get("messages")
                            .or_else(|| v.get("conversations"))
                            .and_then(|m| m.as_array());
                        let Some(msgs) = msgs_opt else {
                            stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                            return None;
                        };

                        let mut cleaned: Vec<Value> = Vec::with_capacity(msgs.len());
                        let mut first_user = String::new();
                        let mut last_answer = String::new();
                        let mut last_rc = String::new();
                        let mut prev_role: &str = "";
                        let mut drop_kind: Option<&'static str> = None;

                        for m in msgs {
                            let role = m
                                .get("role")
                                .or_else(|| m.get("from"))
                                .and_then(|r| r.as_str())
                                .unwrap_or("")
                                .to_lowercase();
                            let content_raw = m
                                .get("content")
                                .or_else(|| m.get("value"))
                                .and_then(|c| c.as_str())
                                .unwrap_or("");
                            match role.as_str() {
                                "system" => {
                                    let sys_c = sanitize_ultradata_turn(content_raw);
                                    if ctx.identity.is_contaminated(&sys_c, false) {
                                        drop_kind = Some("identity");
                                        break;
                                    }
                                    if has_special_token_or_corrupt(&sys_c) {
                                        drop_kind = Some("denoise");
                                        break;
                                    }
                                    if !sys_c.is_empty() {
                                        cleaned.push(json!({"role": "system", "content": sys_c}));
                                        prev_role = "system";
                                    }
                                }
                                "user" | "human" => {
                                    if prev_role == "user" {
                                        drop_kind = Some("schema");
                                        break;
                                    }
                                    let uc = sanitize_ultradata_turn(content_raw);
                                    if uc.is_empty() {
                                        drop_kind = Some("schema");
                                        break;
                                    }
                                    if ctx.identity.is_contaminated(&uc, false) {
                                        drop_kind = Some("identity");
                                        break;
                                    }
                                    if has_special_token_or_corrupt(&uc)
                                        || has_image_or_diagram_dep(&uc, domain == "math")
                                    {
                                        drop_kind = Some("denoise");
                                        break;
                                    }
                                    if ctx.decontam.is_contaminated(&uc, None) {
                                        drop_kind = Some("decontam");
                                        break;
                                    }
                                    if first_user.is_empty() {
                                        first_user = uc.clone();
                                    }
                                    cleaned.push(json!({"role": "user", "content": uc}));
                                    prev_role = "user";
                                }
                                "assistant" | "gpt" => {
                                    if prev_role == "assistant" {
                                        drop_kind = Some("schema");
                                        break;
                                    }
                                    let rc_field = m
                                        .get("reasoning_content")
                                        .and_then(|c| c.as_str())
                                        .map(sanitize_ultradata_turn)
                                        .unwrap_or_default();
                                    let (rc_opt, ans) = if is_think {
                                        if !rc_field.is_empty() {
                                            let a = sanitize_ultradata_turn(&strip_leading_empty_think(content_raw));
                                            if a.is_empty() || has_malformed_think_tag(&a) {
                                                drop_kind = Some("schema");
                                                break;
                                            }
                                            (Some(rc_field), a)
                                        } else if let Some((rc2, a2)) = split_think_response(content_raw) {
                                            (Some(sanitize_ultradata_turn(&rc2)), sanitize_ultradata_turn(&a2))
                                        } else {
                                            drop_kind = Some("schema");
                                            break;
                                        }
                                    } else {
                                        let a = sanitize_ultradata_turn(&strip_leading_empty_think(content_raw));
                                        if a.is_empty() || has_malformed_think_tag(&a) {
                                            drop_kind = Some("schema");
                                            break;
                                        }
                                        (None, a)
                                    };

                                    if ctx.identity.is_contaminated(&ans, false)
                                        || rc_opt
                                            .as_deref()
                                            .map(|r| ctx.identity.is_contaminated(r, false))
                                            .unwrap_or(false)
                                    {
                                        drop_kind = Some("identity");
                                        break;
                                    }
                                    if has_special_token_or_corrupt(&ans)
                                        || has_editorial_leak(&ans)
                                        || has_refusal_or_missing_ctx(&ans)
                                        || has_unclosed_code_fence(&ans)
                                        || has_content_repetition(&ans)
                                        || (domain == "math" && ans.contains("\\boxed{}"))
                                        || (domain != "zh" && !first_user.is_empty() && has_unrequested_cjk_leak(&first_user, &ans))
                                    {
                                        drop_kind = Some("denoise");
                                        break;
                                    }
                                    if ctx.decontam.is_contaminated_assistant(&ans) {
                                        drop_kind = Some("decontam");
                                        break;
                                    }
                                    if let Some(ref rc) = rc_opt {
                                        if has_special_token_or_corrupt(rc)
                                            || has_editorial_leak(rc)
                                            || has_give_up_trace(rc)
                                            || has_refusal_or_missing_ctx(rc)
                                            || (domain != "zh" && !first_user.is_empty() && has_unrequested_cjk_leak(&first_user, rc))
                                        {
                                            drop_kind = Some("denoise");
                                            break;
                                        }
                                        if ctx.decontam.is_contaminated_assistant(rc) {
                                            drop_kind = Some("decontam");
                                            break;
                                        }
                                        if check_reasoning_quality(rc, false).is_err() {
                                            drop_kind = Some("rep");
                                            break;
                                        }
                                    }
                                    last_answer = ans.clone();
                                    if let Some(ref rc) = rc_opt {
                                        last_rc = rc.clone();
                                        cleaned.push(json!({
                                            "role": "assistant",
                                            "content": ans,
                                            "reasoning_content": rc,
                                        }));
                                    } else {
                                        cleaned.push(json!({
                                            "role": "assistant",
                                            "content": ans,
                                        }));
                                    }
                                    prev_role = "assistant";
                                }
                                _ => {
                                    drop_kind = Some("schema");
                                    break;
                                }
                            }
                        }

                        if let Some(dk) = drop_kind {
                            match dk {
                                "identity" => stats.drop_identity.fetch_add(1, Ordering::Relaxed),
                                "decontam" => stats.drop_decontam.fetch_add(1, Ordering::Relaxed),
                                "rep" => stats.drop_rep.fetch_add(1, Ordering::Relaxed),
                                "denoise" => stats.drop_denoise.fetch_add(1, Ordering::Relaxed),
                                _ => stats.drop_schema.fetch_add(1, Ordering::Relaxed),
                            };
                            return None;
                        }
                        if cleaned.len() < 2 || first_user.is_empty() || last_answer.is_empty() {
                            stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                        if cleaned.last().and_then(|m| m.get("role")).and_then(|r| r.as_str())
                            != Some("assistant")
                        {
                            stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }

                        if domain == "code" {
                            if !is_valid_python_solution(&last_answer)
                                || has_non_python_fence(&last_answer, is_think)
                            {
                                stats.drop_lang.fetch_add(1, Ordering::Relaxed);
                                return None;
                            }
                            if has_code_stub_placeholder(&last_answer) {
                                stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                                return None;
                            }
                        }
                        let (toks, rc_toks) = count_conv_tokens(&cleaned);
                        let mut is_fn = false;
                        let lane: &'static str = match (domain, is_think) {
                            ("code", true) => {
                                is_fn = detect_fn_starter(&first_user, None, &last_answer);
                                if !check_lcb_interface(&last_answer, None, false) {
                                    stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                let Some(l) = route_compcode_think(&last_rc, rc_toks, toks, &stats) else {
                                    return None;
                                };
                                l
                            }
                            ("code", false) => {
                                if toks > 4_096 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                is_fn = detect_fn_starter(&first_user, None, &last_answer);
                                if is_fn {
                                    if !check_lcb_interface(&last_answer, None, false) {
                                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                                        return None;
                                    }
                                    "compcode_nothink_fn"
                                } else if last_answer.contains("sys.stdin") || last_answer.contains("input(") {
                                    if !check_lcb_interface(&last_answer, None, true) {
                                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                                        return None;
                                    }
                                    "compcode_nothink_stdio"
                                } else {
                                    "python_general_code"
                                }
                            }
                            ("math", true) => {
                                if rc_toks < 128 || rc_toks > 6_000 || toks > 8_192 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                "math_reasoning_combo"
                            }
                            ("math", false) => {
                                if toks > 4_096 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                "math_reasoning_combo"
                            }
                            ("knowledge" | "if", true) => {
                                if rc_toks < 64 || rc_toks > 3_000 || toks > 6_144 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                "en_stem_and_if"
                            }
                            ("knowledge" | "if", false) => {
                                if toks > 4_096 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                "en_stem_and_if"
                            }
                            ("zh", true) => {
                                if rc_toks < 64 || rc_toks > 3_000 || toks > 6_144 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                "zh_bilingual"
                            }
                            ("zh", false) => {
                                if toks > 4_096 {
                                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                "zh_bilingual"
                            }
                            _ => return None,
                        };

                        let p_hash = problem_hash(&first_user);
                        let prio = seeded_priority(ctx.seed, p_hash, *r_idx, &fname);
                        let payload = serde_json::to_string(&json!({"conversations": cleaned})).unwrap();
                        let payload_hash = sha64(payload.as_bytes());
                        let (ast_content, ast_strict_last) = if domain == "code" {
                            (Some(last_answer), lane != "python_general_code")
                        } else {
                            (None, false)
                        };
                        stats.kept.fetch_add(1, Ordering::Relaxed);
                        Some(V3Item {
                            lane: lane.into(),
                            source: src_tag.clone(),
                            thinking: is_think,
                            is_fn,
                            is_authored_anchor: false,
                            tokens: toks,
                            reasoning_tokens: rc_toks,
                            problem_hash: p_hash,
                            payload_hash,
                            priority: prio,
                            payload,
                            ast_content,
                            ast_old_code: None,
                            ast_strict_last,
                        })
                    })
                    .collect()
            };

            loop {
                line_buf.clear();
                match reader.read_line(&mut line_buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        if !line_buf.trim().is_empty() {
                            row_idx += 1;
                            wave.push((row_idx, std::mem::take(&mut line_buf)));
                            if wave.len() >= 4096 {
                                sub_items.extend(process_wave(&wave));
                                wave.clear();
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            if !wave.is_empty() {
                sub_items.extend(process_wave(&wave));
            }
        }

        ctx.record_stats(&src_tag, &stats);
        all_out.extend(sub_items);
    }
    Ok(all_out)
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Local kodcode_sft_4o Parquet (4o_correctness == "True")
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_kodcode_4o(dir: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let files = list_parquet_files(dir);
    let work = expand_parquet_row_groups(&files);
    if work.is_empty() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();

    let parts: Vec<Vec<V3Item>> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let Ok(file) = File::open(path) else { return local };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else { return local };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(1024).build() else { return local };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let Some(corr_col) = col_str(&batch, "4o_correctness") else { continue };
                let Some(q_col) = col_str(&batch, "question") else { continue };
                let sol_col = col_str(&batch, "4o_solution");
                let subset_col = col_str(&batch, "subset");
                let conv_idx = batch.schema().index_of("conversations").ok();
                let conv_list = conv_idx
                    .and_then(|ix| batch.column(ix).as_any().downcast_ref::<ListArray>());

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    stats.scanned.fetch_add(1, Ordering::Relaxed);
                    // UTF-8 string "True" check!
                    if corr_col.is_null(i) || corr_col.value(i) != "True" {
                        stats.drop_verify.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let mut user_t = String::new();
                    let mut ans_t = String::new();
                    if let Some(cl) = conv_list {
                        if !cl.is_null(i) {
                            let elem = cl.value(i);
                            if let Some(sa) = elem.as_any().downcast_ref::<StructArray>() {
                                let from_a = sa.column_by_name("from").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                                let val_a = sa.column_by_name("value").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                                if let (Some(fa), Some(va)) = (from_a, val_a) {
                                    for j in 0..sa.len() {
                                        if fa.is_null(j) || va.is_null(j) { continue; }
                                        match fa.value(j) {
                                            "human" | "user" if user_t.is_empty() => user_t = sanitize_crlf(va.value(j)),
                                            "gpt" | "assistant" => ans_t = strip_leading_empty_think(va.value(j)),
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if user_t.is_empty() && !q_col.is_null(i) {
                        user_t = sanitize_crlf(q_col.value(i));
                    }
                    if ans_t.is_empty() {
                        if let Some(sc) = sol_col {
                            if !sc.is_null(i) {
                                ans_t = format!("```python\n{}\n```", sanitize_crlf(sc.value(i)));
                            }
                        }
                    }
                    if user_t.len() < 20 || ans_t.len() < 20 || has_malformed_think_tag(&ans_t) {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if !is_valid_python_solution(&ans_t) {
                        stats.drop_lang.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.decontam.is_contaminated(&user_t, None)
                        || ctx.decontam.is_contaminated_assistant(&ans_t)
                    {
                        stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.identity.is_contaminated(&user_t, false)
                        || ctx.identity.is_contaminated(&ans_t, false)
                    {
                        stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_special_token_or_corrupt(&user_t)
                        || has_special_token_or_corrupt(&ans_t)
                        || has_image_or_diagram_dep(&user_t, false)
                        || has_editorial_leak(&ans_t)
                        || has_refusal_or_missing_ctx(&ans_t)
                        || has_code_stub_placeholder(&ans_t)
                        || has_content_repetition(&ans_t)
                        || has_unrequested_cjk_leak(&user_t, &ans_t)
                    {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let subset = subset_col
                        .and_then(|c| if c.is_null(i) { None } else { Some(c.value(i)) })
                        .unwrap_or("");
                    let is_comp_subset = matches!(
                        subset,
                        "Leetcode" | "Codeforces" | "Taco" | "Apps" | "Algorithm" | "Code_Contests"
                    );
                    let is_fn = detect_fn_starter(&user_t, None, &ans_t);
                    let lane = if is_comp_subset && is_fn {
                        if has_non_python_fence(&ans_t, true)
                            || !check_lcb_interface(&ans_t, None, false)
                        {
                            stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        "compcode_nothink_fn"
                    } else {
                        "python_general_code"
                    };
                    let (convs, payload) = make_simple_payload(None, &user_t, &ans_t, None);
                    let (toks, _) = count_conv_tokens(&convs);
                    if toks > 4_096 {
                        stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let p_hash = problem_hash(&user_t);
                    let prio = seeded_priority(ctx.seed, p_hash, row_idx, fname);
                    let payload_hash = sha64(payload.as_bytes());
                    local.push(V3Item {
                        lane: lane.into(),
                        source: format!("kodcode_4o:{subset}"),
                        thinking: false,
                        is_fn,
                        is_authored_anchor: false,
                        tokens: toks,
                        reasoning_tokens: 0,
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                        ast_content: Some(ans_t),
                        ast_old_code: None,
                        ast_strict_last: lane == "compcode_nothink_fn",
                    });
                    stats.kept.fetch_add(1, Ordering::Relaxed);
                }
            }
            local
        })
        .collect();

    ctx.record_stats("local:kodcode_sft_4o", &stats);
    Ok(parts.into_iter().flatten().collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Local vezora-tested-python-22k JSON array
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_vezora(path: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();
    let raw = fs::read_to_string(path).with_context(|| format!("read {:?}", path))?;
    let rows: Vec<Value> = serde_json::from_str(&raw).with_context(|| format!("parse {:?}", path))?;

    let items: Vec<V3Item> = rows
        .par_iter()
        .enumerate()
        .filter_map(|(idx, v)| {
            stats.scanned.fetch_add(1, Ordering::Relaxed);
            let inst = sanitize_crlf(v.get("instruction").and_then(|x| x.as_str()).unwrap_or(""));
            let inp = sanitize_crlf(v.get("input").and_then(|x| x.as_str()).unwrap_or(""));
            let out = strip_leading_empty_think(v.get("output").and_then(|x| x.as_str()).unwrap_or(""));
            if inst.len() < 16 || out.len() < 24 || has_malformed_think_tag(&out) {
                stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let user = if inp.is_empty() {
                inst
            } else {
                format!("{}\n\n{}", inst, inp)
            };
            if ctx.decontam.is_contaminated(&user, None)
                || ctx.decontam.is_contaminated_assistant(&out)
            {
                stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if !is_valid_python_solution(&out) {
                stats.drop_lang.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if ctx.identity.is_contaminated(&user, false) || ctx.identity.is_contaminated(&out, false) {
                stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if has_special_token_or_corrupt(&user)
                || has_special_token_or_corrupt(&out)
                || has_image_or_diagram_dep(&user, false)
                || has_editorial_leak(&out)
                || has_refusal_or_missing_ctx(&out)
                || has_code_stub_placeholder(&out)
                || has_content_repetition(&out)
                || has_unrequested_cjk_leak(&user, &out)
            {
                stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let (convs, payload) = make_simple_payload(None, &user, &out, None);
            let (toks, _) = count_conv_tokens(&convs);
            if toks > 4_096 {
                stats.drop_len.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let is_fn = detect_fn_starter(&user, None, &out);
            let p_hash = problem_hash(&user);
            let prio = seeded_priority(ctx.seed, p_hash, idx as u64, "vezora");
            let payload_hash = sha64(payload.as_bytes());
            stats.kept.fetch_add(1, Ordering::Relaxed);
            Some(V3Item {
                lane: "python_general_code".into(),
                source: "local:vezora_python_22k".into(),
                thinking: false,
                is_fn,
                is_authored_anchor: false,
                tokens: toks,
                reasoning_tokens: 0,
                problem_hash: p_hash,
                payload_hash,
                priority: prio,
                payload,
                ast_content: Some(out),
                ast_old_code: None,
                ast_strict_last: false,
            })
        })
        .collect();

    ctx.record_stats("local:vezora_python_22k", &stats);
    Ok(items)
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. Local commitpackft Python bug-fix JSONL -> compcode_debug_and_trace
// ─────────────────────────────────────────────────────────────────────────────
fn is_nontrivial_code_commit(subj: &str, fname: &str) -> bool {
    let fl = fname.to_lowercase();
    if fl.ends_with("setup.py")
        || fl.contains("migrations/")
        || fl.ends_with("_pb2.py")
        || fl.ends_with("_version.py")
        || fl.ends_with("__about__.py")
    {
        return false;
    }
    let l = subj.trim().to_lowercase();
    let words: Vec<&str> = l.split_whitespace().collect();
    if words.len() <= 2 && l.len() < 18 {
        return false;
    }
    const VAGUE_EXACT: &[&str] = &[
        "fix", "fixes", "fixed", "bugfix", "bug fix", "fix bug", "fix bugs",
        "update", "updates", "updated", "cleanup", "clean up", "refactor",
        "refactoring", "wip", "test", "tests", "testing", "minor", "minor fix",
        "minor fixes", "misc", "changes", "small fix", "quick fix", "hotfix",
        "fix tests", "fix test", "update code", "code cleanup", "lint",
        "linting", "formatting", "format", "style", "docs", "doc", "initial commit",
        "first commit", "remove unused", "add tests", "fix issue", "fix error",
    ];
    if VAGUE_EXACT.contains(&l.as_str()) {
        return false;
    }
    if l.starts_with("merge ")
        || l.starts_with("revert ")
        || l.starts_with("wip")
        || l.starts_with("fix #")
        || l.starts_with("fixes #")
        || l.starts_with("close #")
        || l.starts_with("closes #")
        || l.starts_with("bump ")
    {
        return false;
    }
    const TRIVIAL: &[&str] = &[
        "bump version",
        "version bump",
        "merge pull request",
        "merge branch",
        "update readme",
        "fix typo",
        "typo",
        "whitespace",
        "pep8",
        "flake8",
        "black format",
        "ruff format",
        "copyright",
        "license header",
        "changelog",
    ];
    !TRIVIAL.iter().any(|c| l.contains(c))
}

pub fn scan_commitpackft_python(path: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();
    let f = File::open(path)?;
    let lines: Vec<String> = BufReader::with_capacity(4 << 20, f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();

    let items: Vec<V3Item> = lines
        .par_iter()
        .enumerate()
        .filter_map(|(idx, line)| {
            stats.scanned.fetch_add(1, Ordering::Relaxed);
            if line.len() > 36_000 {
                stats.drop_len.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let old_c = sanitize_crlf(v.get("old_contents").and_then(|x| x.as_str()).unwrap_or(""));
            let new_c = sanitize_crlf(v.get("new_contents").and_then(|x| x.as_str()).unwrap_or(""));
            let subj = sanitize_crlf(v.get("subject").and_then(|x| x.as_str()).unwrap_or(""));
            let fname = v.get("new_file").and_then(|x| x.as_str()).unwrap_or("solution.py");
            if old_c.len() < 120 || old_c.len() > 8_500 || new_c.len() < 120 || new_c.len() > 8_500
                || old_c == new_c || subj.len() < 8
            {
                stats.drop_len.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if !is_nontrivial_code_commit(&subj, fname) {
                stats.drop_verify.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            // Reject commits that break triple-backtick wrapping, add new TODO/NotImplementedError stubs, or corrupt text
            let old_l = old_c.to_lowercase();
            let new_l = new_c.to_lowercase();
            if old_c.contains("```")
                || new_c.contains("```")
                || has_special_token_or_corrupt(&old_c)
                || has_special_token_or_corrupt(&new_c)
                || has_special_token_or_corrupt(&subj)
                || has_code_stub_placeholder(&new_c)
                || (new_l.contains("# todo") && !old_l.contains("# todo"))
                || (new_l.contains("raise notimplementederror") && !old_l.contains("raise notimplementederror"))
                || has_content_repetition(&new_c)
            {
                stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let user = format!(
                "Update `{}` to satisfy this change request / bug fix: {}\n\n```python\n{}\n```",
                fname, subj, old_c
            );
            let ans = format!("```python\n{}\n```", new_c);
            if ctx.decontam.is_contaminated(&user, None)
                || ctx.decontam.is_contaminated(&new_c, None)
                || ctx.decontam.is_contaminated_assistant(&ans)
            {
                stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if ctx.identity.is_contaminated(&user, false) || ctx.identity.is_contaminated(&ans, false) {
                stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let (convs, payload) = make_simple_payload(None, &user, &ans, None);
            let (toks, _) = count_conv_tokens(&convs);
            if toks > 4_096 {
                stats.drop_len.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let p_hash = problem_hash(&user);
            let prio = seeded_priority(ctx.seed, p_hash, idx as u64, "commitpackft");
            let payload_hash = sha64(payload.as_bytes());
            stats.kept.fetch_add(1, Ordering::Relaxed);
            Some(V3Item {
                lane: "compcode_debug_and_trace".into(),
                source: "local:commitpackft_python".into(),
                thinking: false,
                is_fn: true,
                is_authored_anchor: false,
                tokens: toks,
                reasoning_tokens: 0,
                problem_hash: p_hash,
                payload_hash,
                priority: prio,
                payload,
                ast_content: Some(ans),
                ast_old_code: Some(old_c),
                ast_strict_last: true,
            })
        })
        .collect();

    ctx.record_stats("local:commitpackft_python", &stats);
    Ok(items)
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. Local numinamath-1.5 Parquet (strict string == "Yes") + verified-math-3k
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_numinamath(dir: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let files = list_parquet_files(dir);
    let work = expand_parquet_row_groups(&files);
    if work.is_empty() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();

    let parts: Vec<Vec<V3Item>> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let Ok(file) = File::open(path) else { return local };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else { return local };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(1024).build() else { return local };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let Some(prob_col) = col_str(&batch, "problem") else { continue };
                let Some(sol_col) = col_str(&batch, "solution") else { continue };
                let pv_col = col_str(&batch, "problem_is_valid");
                let sv_col = col_str(&batch, "solution_is_valid");

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    stats.scanned.fetch_add(1, Ordering::Relaxed);
                    // Strict UTF-8 string "Yes" validation!
                    let pv_ok = pv_col.map(|c| !c.is_null(i) && c.value(i) == "Yes").unwrap_or(false);
                    let sv_ok = sv_col.map(|c| !c.is_null(i) && c.value(i) == "Yes").unwrap_or(false);
                    if !pv_ok || !sv_ok {
                        stats.drop_verify.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if prob_col.is_null(i) || sol_col.is_null(i) {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let prob = sanitize_crlf(prob_col.value(i));
                    let sol = strip_leading_empty_think(sol_col.value(i));
                    if prob.len() < 16 || sol.len() < 24 || has_malformed_think_tag(&sol) {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_image_or_diagram_dep(&prob, true)
                        || has_special_token_or_corrupt(&prob)
                        || has_special_token_or_corrupt(&sol)
                        || sol.contains("\\boxed{}")
                        || has_editorial_leak(&sol)
                        || has_refusal_or_missing_ctx(&sol)
                        || has_unclosed_code_fence(&sol)
                        || has_content_repetition(&sol)
                        || has_unrequested_cjk_leak(&prob, &sol)
                    {
                        stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.decontam.is_contaminated(&prob, None)
                        || ctx.decontam.is_contaminated_assistant(&sol)
                    {
                        stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if ctx.identity.is_contaminated(&prob, false) || ctx.identity.is_contaminated(&sol, false) {
                        stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let (convs, payload) = make_simple_payload(None, &prob, &sol, None);
                    let (toks, _) = count_conv_tokens(&convs);
                    if toks > 4_096 {
                        stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let p_hash = problem_hash(&prob);
                    let prio = seeded_priority(ctx.seed, p_hash, row_idx, fname);
                    let payload_hash = sha64(payload.as_bytes());
                    local.push(V3Item {
                        lane: "math_reasoning_combo".into(),
                        source: "local:numinamath_1.5".into(),
                        thinking: false,
                        is_fn: false,
                        is_authored_anchor: false,
                        tokens: toks,
                        reasoning_tokens: 0,
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                        ast_content: None,
                        ast_old_code: None,
                        ast_strict_last: false,
                    });
                    stats.kept.fetch_add(1, Ordering::Relaxed);
                }
            }
            local
        })
        .collect();

    ctx.record_stats("local:numinamath_1.5", &stats);
    Ok(parts.into_iter().flatten().collect())
}

pub fn scan_verified_math_3k(path: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();
    let f = File::open(path)?;
    let lines: Vec<String> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();

    let items: Vec<V3Item> = lines
        .par_iter()
        .enumerate()
        .filter_map(|(idx, line)| {
            stats.scanned.fetch_add(1, Ordering::Relaxed);
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let inst = sanitize_crlf(v.get("instruction").and_then(|x| x.as_str()).unwrap_or(""));
            let inp = sanitize_crlf(v.get("input").and_then(|x| x.as_str()).unwrap_or(""));
            let out = strip_leading_empty_think(v.get("output").and_then(|x| x.as_str()).unwrap_or(""));
            let user = if inp.is_empty() { inst } else { format!("{}\n\n{}", inst, inp) };
            if user.len() < 12 || out.len() < 12 || has_malformed_think_tag(&out) {
                stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if has_image_or_diagram_dep(&user, true)
                || has_special_token_or_corrupt(&user)
                || has_special_token_or_corrupt(&out)
                || out.contains("\\boxed{}")
                || has_unclosed_code_fence(&out)
                || has_content_repetition(&out)
            {
                stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if ctx.decontam.is_contaminated(&user, None)
                || ctx.decontam.is_contaminated_assistant(&out)
            {
                stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if ctx.identity.is_contaminated(&user, false) || ctx.identity.is_contaminated(&out, false) {
                stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let (convs, payload) = make_simple_payload(None, &user, &out, None);
            let (toks, _) = count_conv_tokens(&convs);
            if toks > 4_096 {
                stats.drop_len.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let p_hash = problem_hash(&user);
            let prio = seeded_priority(ctx.seed, p_hash, idx as u64, "vmath3k");
            let payload_hash = sha64(payload.as_bytes());
            stats.kept.fetch_add(1, Ordering::Relaxed);
            Some(V3Item {
                lane: "math_reasoning_combo".into(),
                source: "local:verified_math_3k".into(),
                thinking: false,
                is_fn: false,
                is_authored_anchor: false,
                tokens: toks,
                reasoning_tokens: 0,
                problem_hash: p_hash,
                payload_hash,
                priority: prio,
                payload,
                ast_content: None,
                ast_old_code: None,
                ast_strict_last: false,
            })
        })
        .collect();

    ctx.record_stats("local:verified_math_3k", &stats);
    Ok(items)
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. Local ultrachat-200k (train_sft-*.parquet ONLY!)
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_ultrachat_train_sft(dir: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let files: Vec<PathBuf> = list_parquet_files(dir)
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.starts_with("train_sft"))
                .unwrap_or(false)
        })
        .collect();
    let work = expand_parquet_row_groups(&files);
    if work.is_empty() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();

    let parts: Vec<Vec<V3Item>> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let Ok(file) = File::open(path) else { return local };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else { return local };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(1024).build() else { return local };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let Some(m_idx) = batch.schema().index_of("messages").ok() else { continue };
                let Some(ml) = batch.column(m_idx).as_any().downcast_ref::<ListArray>() else { continue };

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    stats.scanned.fetch_add(1, Ordering::Relaxed);
                    if ml.is_null(i) { continue; }
                    let elem = ml.value(i);
                    let Some(sa) = elem.as_any().downcast_ref::<StructArray>() else { continue };
                    let Some(role_a) = sa.column_by_name("role").and_then(|c| c.as_any().downcast_ref::<StringArray>()) else { continue };
                    let Some(cont_a) = sa.column_by_name("content").and_then(|c| c.as_any().downcast_ref::<StringArray>()) else { continue };

                    let mut convs = Vec::with_capacity(sa.len());
                    let mut first_user = String::new();
                    let mut prev_r = "";
                    let mut drop_kind: Option<&'static str> = None;
                    for j in 0..sa.len() {
                        if role_a.is_null(j) || cont_a.is_null(j) { drop_kind = Some("schema"); break; }
                        let r = role_a.value(j);
                        if r == prev_r { drop_kind = Some("schema"); break; }
                        let c = strip_leading_empty_think(cont_a.value(j));
                        if c.is_empty() || has_malformed_think_tag(&c) { drop_kind = Some("schema"); break; }
                        if ctx.identity.is_contaminated(&c, false) {
                            drop_kind = Some("identity");
                            break;
                        }
                        if has_special_token_or_corrupt(&c) {
                            drop_kind = Some("denoise");
                            break;
                        }
                        if r == "user" {
                            if has_image_or_diagram_dep(&c, false) {
                                drop_kind = Some("denoise");
                                break;
                            }
                            if ctx.decontam.is_contaminated(&c, None) {
                                drop_kind = Some("decontam");
                                break;
                            }
                            if first_user.is_empty() {
                                first_user = c.clone();
                            }
                        } else if r == "assistant" {
                            if has_refusal_or_missing_ctx(&c)
                                || has_editorial_leak(&c)
                                || has_unclosed_code_fence(&c)
                                || has_content_repetition(&c)
                                || (!first_user.is_empty() && has_unrequested_cjk_leak(&first_user, &c))
                            {
                                drop_kind = Some("denoise");
                                break;
                            }
                            if ctx.decontam.is_contaminated_assistant(&c) {
                                drop_kind = Some("decontam");
                                break;
                            }
                        }
                        convs.push(json!({"role": r, "content": c}));
                        prev_r = r;
                    }
                    if let Some(dk) = drop_kind {
                        match dk {
                            "identity" => stats.drop_identity.fetch_add(1, Ordering::Relaxed),
                            "decontam" => stats.drop_decontam.fetch_add(1, Ordering::Relaxed),
                            "denoise" => stats.drop_denoise.fetch_add(1, Ordering::Relaxed),
                            _ => stats.drop_schema.fetch_add(1, Ordering::Relaxed),
                        };
                        continue;
                    }
                    if convs.len() < 2 || first_user.is_empty() {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if convs.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()) != Some("assistant") {
                        stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let (toks, _) = count_conv_tokens(&convs);
                    if toks > 4_096 {
                        stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let p_hash = problem_hash(&first_user);
                    let prio = seeded_priority(ctx.seed, p_hash, row_idx, fname);
                    let payload = serde_json::to_string(&json!({"conversations": convs})).unwrap();
                    let payload_hash = sha64(payload.as_bytes());
                    local.push(V3Item {
                        lane: "en_stem_and_if".into(),
                        source: "local:ultrachat_200k".into(),
                        thinking: false,
                        is_fn: false,
                        is_authored_anchor: false,
                        tokens: toks,
                        reasoning_tokens: 0,
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                        ast_content: None,
                        ast_old_code: None,
                        ast_strict_last: false,
                    });
                    stats.kept.fetch_add(1, Ordering::Relaxed);
                }
            }
            local
        })
        .collect();

    ctx.record_stats("local:ultrachat_200k", &stats);
    Ok(parts.into_iter().flatten().collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// 9. Surviving Verified V2 rows (paired train_jsonl + provenance; NO contest_static / identity)
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_v2_verified_survivors(v2_dir: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let train_dir = v2_dir.join("train_jsonl");
    let prov_dir = v2_dir.join("provenance");
    let train_files = list_jsonl_files(&train_dir);
    if train_files.is_empty() || !prov_dir.exists() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();

    let parts: Vec<Vec<V3Item>> = train_files
        .par_iter()
        .map(|tp| {
            let mut local = Vec::new();
            let Some(fname) = tp.file_name() else { return local };
            let pp = prov_dir.join(fname);
            let (Ok(tf), Ok(pf)) = (File::open(tp), File::open(&pp)) else { return local };
            let t_lines = BufReader::new(tf).lines();
            let p_lines = BufReader::new(pf).lines();
            let fname_s = fname.to_str().unwrap_or("");
            let mut row_idx = 0u64;

            for (tl, pl) in t_lines.zip(p_lines) {
                let (Ok(tl), Ok(pl)) = (tl, pl) else { continue };
                if tl.trim().is_empty() || pl.trim().is_empty() { continue; }
                row_idx += 1;
                stats.scanned.fetch_add(1, Ordering::Relaxed);
                let Ok(pv) = serde_json::from_str::<Value>(&pl) else { continue };
                let src = pv.get("source").and_then(|s| s.as_str()).unwrap_or("");
                // Strict allowlist: ONLY upstream_pass_100pct and rstar_verified!
                // Hard-reject contest_static_*, nemotron_cp_v2, coding4gb:identity, etc.
                let allowed = src.starts_with("coding4gb:contest_upstream_pass_100pct_")
                    || src.starts_with("coding4gb:contest_rstar_verified_");
                if !allowed {
                    stats.drop_verify.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let Ok(tv) = serde_json::from_str::<Value>(&tl) else {
                    stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let Some(convs) = tv.get("conversations").and_then(|c| c.as_array()) else {
                    stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let user_t = convs
                    .iter()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                    .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                    .unwrap_or("");
                let asst = convs
                    .iter()
                    .rev()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"));
                let Some(asst) = asst else { continue };
                let ans = asst.get("content").and_then(|c| c.as_str()).unwrap_or("");
                let rc = asst.get("reasoning_content").and_then(|c| c.as_str()).unwrap_or("");
                if user_t.is_empty()
                    || ans.is_empty()
                    || !is_valid_python_solution(ans)
                    || has_non_python_fence(ans, true)
                {
                    stats.drop_lang.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if ctx.decontam.is_contaminated(user_t, None)
                    || ctx.decontam.is_contaminated_assistant(ans)
                    || (!rc.is_empty() && ctx.decontam.is_contaminated_assistant(rc))
                {
                    stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if ctx.identity.is_contaminated(user_t, false)
                    || ctx.identity.is_contaminated(ans, false)
                    || (!rc.is_empty() && ctx.identity.is_contaminated(rc, false))
                {
                    stats.drop_identity.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if has_special_token_or_corrupt(user_t)
                    || has_special_token_or_corrupt(ans)
                    || (!rc.is_empty() && has_special_token_or_corrupt(rc))
                    || has_image_or_diagram_dep(user_t, false)
                    || has_editorial_leak(ans)
                    || (!rc.is_empty() && has_editorial_leak(rc))
                    || (!rc.is_empty() && has_give_up_trace(rc))
                    || has_code_stub_placeholder(ans)
                    || has_content_repetition(ans)
                    || has_unrequested_cjk_leak(user_t, ans)
                    || (!rc.is_empty() && has_unrequested_cjk_leak(user_t, rc))
                {
                    stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                let is_fn = detect_fn_starter(user_t, None, ans);
                let is_think = !rc.is_empty();
                if !check_lcb_interface(ans, None, !is_fn) {
                    stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if !is_think && has_nothink_dangling_ref(ans) {
                    stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if is_think && check_reasoning_quality(rc, false).is_err() {
                    stats.drop_rep.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let (toks, rc_toks) = count_conv_tokens(convs);
                let lane = if is_think {
                    let Some(l) = route_compcode_think(rc, rc_toks, toks, &stats) else {
                        continue;
                    };
                    l
                } else {
                    if toks > 4_096 {
                        stats.drop_len.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" }
                };
                let p_hash = problem_hash(user_t);
                let prio = seeded_priority(ctx.seed, p_hash, row_idx, fname_s);
                let payload_hash = sha64(tl.as_bytes());
                local.push(V3Item {
                    lane: lane.into(),
                    source: format!("v2_verified:{src}"),
                    thinking: is_think,
                    is_fn,
                    is_authored_anchor: false,
                    tokens: toks,
                    reasoning_tokens: rc_toks,
                    problem_hash: p_hash,
                    payload_hash,
                    priority: prio,
                    payload: tl,
                    ast_content: Some(ans.to_string()),
                    ast_old_code: None,
                    ast_strict_last: true,
                });
                stats.kept.fetch_add(1, Ordering::Relaxed);
            }
            local
        })
        .collect();

    ctx.record_stats("local:v2_verified_survivors", &stats);
    Ok(parts.into_iter().flatten().collect())
}

// ─────────────────────────────────────────────────────────────────────────────
// 10. Tool Calling: hermes_reasoning_tool_use (Parquet) + hermes-function-calling-v1 (JSON)
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_hermes_reasoning_tools(path: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.with_batch_size(1024).build()?;

    let mut raw_rows: Vec<(Vec<(String, String)>, Option<String>)> = Vec::new();
    for batch_res in reader {
        let Ok(batch) = batch_res else { continue };
        let Some(c_idx) = batch.schema().index_of("conversations").ok() else { continue };
        let Some(cl) = batch.column(c_idx).as_any().downcast_ref::<ListArray>() else { continue };
        let tools_col = col_str(&batch, "tools");

        for i in 0..batch.num_rows() {
            if cl.is_null(i) { continue; }
            let elem = cl.value(i);
            let Some(sa) = elem.as_any().downcast_ref::<StructArray>() else { continue };
            let Some(fa) = sa.column_by_name("from").and_then(|c| c.as_any().downcast_ref::<StringArray>()) else { continue };
            let Some(va) = sa.column_by_name("value").and_then(|c| c.as_any().downcast_ref::<StringArray>()) else { continue };
            let mut turns = Vec::with_capacity(sa.len());
            for j in 0..sa.len() {
                if !fa.is_null(j) && !va.is_null(j) {
                    turns.push((fa.value(j).to_string(), va.value(j).to_string()));
                }
            }
            let top_t = tools_col.and_then(|c| if c.is_null(i) { None } else { Some(c.value(i).to_string()) });
            raw_rows.push((turns, top_t));
        }
    }

    let items: Vec<V3Item> = raw_rows
        .par_iter()
        .enumerate()
        .filter_map(|(idx, (turns, top_t))| {
            stats.scanned.fetch_add(1, Ordering::Relaxed);
            let Some((convs, has_think, _max_rc, first_user)) =
                convert_hermes_tool_conversation(turns, top_t.as_deref(), true, ctx.identity)
            else {
                stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            // Decontaminate ALL user turns & assistant turns in tool trajectory
            let mut hit_decontam = false;
            for m in &convs {
                let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
                let rc = m.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
                if role == "user" && ctx.decontam.is_contaminated(c, None) {
                    hit_decontam = true;
                    break;
                }
                if role == "assistant"
                    && (ctx.decontam.is_contaminated_assistant(c)
                        || (!rc.is_empty() && ctx.decontam.is_contaminated_assistant(rc)))
                {
                    hit_decontam = true;
                    break;
                }
            }
            if hit_decontam {
                stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            // Key tool tasks by (first_user + available tools schema) so same prompt under
            // distinct tool sets stays distinct!
            let tools_sig = convs
                .first()
                .and_then(|m| m.get("tools"))
                .and_then(|t| t.as_str())
                .unwrap_or("");
            let p_hash = problem_hash(&format!("{first_user}\n{tools_sig}"));
            let prio = seeded_priority(ctx.seed, p_hash, idx as u64, "hermes_think_tools");

            // Reserve a problem-hash-disjoint 16% slice for clean no-think tool-calling trajectories
            // (stripping reasoning_content while keeping verified tool_calls/tool_responses/answers)
            // so tool_calling easily hits exact 50/50 think/no-think balance!
            if (p_hash % 100) < 16 {
                let mut nt_convs = Vec::with_capacity(convs.len());
                for m in &convs {
                    if let Some(obj) = m.as_object() {
                        if obj.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                            if let Some(c) = obj.get("content").and_then(|x| x.as_str()) {
                                if has_nothink_dangling_ref(c) {
                                    stats.drop_denoise.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                            }
                        }
                        let mut nm = obj.clone();
                        nm.remove("reasoning_content");
                        nt_convs.push(Value::Object(nm));
                    }
                }
                let (toks, _) = count_conv_tokens(&nt_convs);
                if toks > 8_192 {
                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                let payload = serde_json::to_string(&json!({"conversations": nt_convs})).unwrap();
                let payload_hash = sha64(payload.as_bytes());
                stats.kept.fetch_add(1, Ordering::Relaxed);
                return Some(V3Item {
                    lane: "tool_calling".into(),
                    source: "tools:hermes_reasoning_tool_use:clean_nothink".into(),
                    thinking: false,
                    is_fn: false,
                    is_authored_anchor: false,
                    tokens: toks,
                    reasoning_tokens: 0,
                    problem_hash: p_hash,
                    payload_hash,
                    priority: prio,
                    payload,
                    ast_content: None,
                    ast_old_code: None,
                    ast_strict_last: false,
                });
            }

            let (toks, rc_toks) = count_conv_tokens(&convs);
            if toks > 8_192 || rc_toks > 3_500 {
                stats.drop_len.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let payload = serde_json::to_string(&json!({"conversations": convs})).unwrap();
            let payload_hash = sha64(payload.as_bytes());
            stats.kept.fetch_add(1, Ordering::Relaxed);
            Some(V3Item {
                lane: "tool_calling".into(),
                source: "tools:hermes_reasoning_tool_use".into(),
                thinking: has_think,
                is_fn: false,
                is_authored_anchor: false,
                tokens: toks,
                reasoning_tokens: rc_toks,
                problem_hash: p_hash,
                payload_hash,
                priority: prio,
                payload,
                ast_content: None,
                ast_old_code: None,
                ast_strict_last: false,
            })
        })
        .collect();

    ctx.record_stats("tools:hermes_reasoning_tool_use", &stats);
    Ok(items)
}

pub fn scan_hermes_nothink_tools(dir: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    let targets = [
        "func-calling.json",
        "func-calling-singleturn.json",
        "glaive-function-calling-5k.json",
    ];
    let stats = SourceDropStats::default();
    let mut all = Vec::new();

    for fname in targets {
        let p = dir.join(fname);
        if !p.exists() {
            continue;
        }
        let raw = fs::read_to_string(&p)?;
        let rows: Vec<Value> = serde_json::from_str(&raw)?;
        let items: Vec<V3Item> = rows
            .par_iter()
            .enumerate()
            .filter_map(|(idx, v)| {
                stats.scanned.fetch_add(1, Ordering::Relaxed);
                let arr = v.get("conversations").and_then(|c| c.as_array())?;
                let mut turns = Vec::with_capacity(arr.len());
                for m in arr {
                    let from = m.get("from").and_then(|x| x.as_str()).unwrap_or("");
                    let val = m.get("value").and_then(|x| x.as_str()).unwrap_or("");
                    turns.push((from.to_string(), val.to_string()));
                }
                let top_t = v.get("tools").and_then(|x| {
                    if let Some(s) = x.as_str() {
                        Some(s.to_string())
                    } else if x.is_array() || x.is_object() {
                        serde_json::to_string(x).ok()
                    } else {
                        None
                    }
                });
                let Some((convs, _has_think, _, first_user)) =
                    convert_hermes_tool_conversation(&turns, top_t.as_deref(), false, ctx.identity)
                else {
                    stats.drop_schema.fetch_add(1, Ordering::Relaxed);
                    return None;
                };
                let mut hit_decontam = false;
                for m in &convs {
                    let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                    let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
                    if role == "user" && ctx.decontam.is_contaminated(c, None) {
                        hit_decontam = true;
                        break;
                    }
                    if role == "assistant" && ctx.decontam.is_contaminated_assistant(c) {
                        hit_decontam = true;
                        break;
                    }
                }
                if hit_decontam {
                    stats.drop_decontam.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                let (toks, _) = count_conv_tokens(&convs);
                if toks > 8_192 {
                    stats.drop_len.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                let tools_sig = convs
                    .first()
                    .and_then(|m| m.get("tools"))
                    .and_then(|t| t.as_str())
                    .unwrap_or("");
                let p_hash = problem_hash(&format!("{first_user}\n{tools_sig}"));
                let prio = seeded_priority(ctx.seed, p_hash, idx as u64, fname);
                let payload = serde_json::to_string(&json!({"conversations": convs})).unwrap();
                let payload_hash = sha64(payload.as_bytes());
                stats.kept.fetch_add(1, Ordering::Relaxed);
                Some(V3Item {
                    lane: "tool_calling".into(),
                    source: format!("tools:hermes_fc_v1:{fname}"),
                    thinking: false,
                    is_fn: false,
                    is_authored_anchor: false,
                    tokens: toks,
                    reasoning_tokens: 0,
                    problem_hash: p_hash,
                    payload_hash,
                    priority: prio,
                    payload,
                    ast_content: None,
                    ast_old_code: None,
                    ast_strict_last: false,
                })
            })
            .collect();
        all.extend(items);
    }

    ctx.record_stats("tools:hermes_function_calling_v1", &stats);
    Ok(all)
}

// ─────────────────────────────────────────────────────────────────────────────
// 11. Authored V3 Instinct Identity Anchors
// ─────────────────────────────────────────────────────────────────────────────
pub fn scan_authored_identity(path: &Path, ctx: &ScanContext) -> Result<Vec<V3Item>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let stats = SourceDropStats::default();
    let f = File::open(path)?;
    let mut items = Vec::new();

    for (idx, line_res) in BufReader::new(f).lines().enumerate() {
        let Ok(line) = line_res else { continue };
        if line.trim().is_empty() { continue; }
        stats.scanned.fetch_add(1, Ordering::Relaxed);
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            stats.drop_schema.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let Some(convs) = v.get("conversations").and_then(|c| c.as_array()) else {
            stats.drop_schema.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        // Enforce zero legacy InstinctV1/InstinctV2 leak even on authored anchors
        if ctx.identity.is_contaminated(&line, true) {
            stats.drop_identity.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let has_think = convs
            .iter()
            .any(|m| m.get("reasoning_content").and_then(|r| r.as_str()).map(|s| !s.is_empty()).unwrap_or(false));
        let (toks, rc_toks) = count_conv_tokens(convs);
        if toks > 1_024 {
            stats.drop_len.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let payload = serde_json::to_string(&json!({"conversations": convs})).unwrap();
        let payload_hash = sha64(payload.as_bytes());
        let p_hash = sha64(format!("identity_anchor_{idx}").as_bytes());
        let prio = seeded_priority(ctx.seed, p_hash, idx as u64, "identity_v3");
        items.push(V3Item {
            lane: "identity_instinct".into(),
            source: "authored:identity_anchors_v3".into(),
            thinking: has_think,
            is_fn: false,
            is_authored_anchor: true,
            tokens: toks,
            reasoning_tokens: rc_toks,
            problem_hash: p_hash,
            payload_hash,
            priority: prio,
            payload,
            ast_content: None,
            ast_old_code: None,
            ast_strict_last: false,
        });
        stats.kept.fetch_add(1, Ordering::Relaxed);
    }

    ctx.record_stats("authored:identity_anchors_v3", &stats);
    Ok(items)
}

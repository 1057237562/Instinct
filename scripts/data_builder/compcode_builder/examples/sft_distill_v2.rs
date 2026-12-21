//! Multithreaded Rust builder for `instinctv3_sft_distill_v2` (~2.15B tokens across 2 curriculum stages).
//!
//! Stage 1 (`s1_short4k`, ~700M tokens, <= 4,500 reasoning tokens):
//!   - Execution-verified DeepSeek-R1 Python traces from `nvidia/OpenCodeReasoning-2` (`pass_rate==1.0` & `judgement=="right"`)
//!   - Execution-verified `rStar-Coder/seed_sft` (`verified && is_passed` stdio, `verified` starter_code/LeetCode)
//!   - Clean `open-r1/codeforces-cots` Python + `instinctv2_sft_compcode_rft_v3` verified traces
//!   - Verified `/no_think` fn + stdio, debug/trace, general Python, concise math/tool/EN/ZH & V3 identity anchors
//!
//! Stage 2 (`s2_deep14k`, ~1.45B tokens, 4,501..14,000 reasoning tokens + 25% crisp/nothink/anchor replay):
//!   - Deep Medium & Hard verified algorithmic distillation up to 14,000 reasoning tokens (strict anti-loop gate)
//!   - Disjoint crisp <= 4.5K + verified `/no_think` + general/tool/identity replay to prevent closure/nothink regression
//!
//! Safety invariants:
//! - 100% holdout self-test (`holdouts_v3_sft.jsonl`, 18,299 holdouts incl. LCBv6 1,055) + RLVR val (103) decontamination.
//! - Zero unverified OCR-2 rows (`pass_rate >= 0.999` AND `judgement == "right"` strictly required).
//! - Strict `check_reasoning_quality` (global 5-gram, sliding 512w window + tail 5-gram, T6 dup code block, ping-pong cap)
//!   + hesitation-per-1k-chars ceiling + LCB interface check + `IdentityFilter`.

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result};
use arrow_array::{Array, BooleanArray, ListArray, StringArray, StructArray};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;
use tokenizers::Tokenizer;

use v3::decontam::{FlatWords, V3DecontamIndex};
use v3::quality::{
    check_lcb_interface, check_reasoning_quality, detect_fn_starter, has_code_stub_placeholder,
    has_content_repetition, has_editorial_leak, has_give_up_trace, has_image_or_diagram_dep,
    has_malformed_think_tag, has_non_python_fence, has_nothink_dangling_ref,
    has_refusal_or_missing_ctx, has_special_token_or_corrupt, has_unclosed_code_fence,
    has_unrequested_cjk_leak, is_valid_python_solution, sanitize_crlf, IdentityFilter,
};

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STARTER: &str = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_distill_v2_s1")]
    out_s1: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_distill_v2_s2")]
    out_s2: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v1/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/model_v3/tokenizer.json")]
    tokenizer: PathBuf,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 20261221)]
    seed: u64,
    #[arg(long, default_value_t = 32)]
    num_shards_s1: usize,
    #[arg(long, default_value_t = 64)]
    num_shards_s2: usize,
    #[arg(long, default_value_t = 0)]
    max_ocr2_shards: usize,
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

fn count_conv_tokens(convs: &[Value]) -> (usize, usize) {
    let mut total = 0usize;
    let mut rc_toks = 0usize;
    for m in convs {
        total += 12;
        if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
            total += count_toks(c);
        }
        if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
            let rt = count_toks(rc);
            rc_toks += rt;
            total += rt;
        }
        if let Some(t) = m.get("tools").and_then(|v| v.as_str()) {
            total += count_toks(t) + 48;
        }
        if let Some(tc) = m.get("tool_calls").and_then(|v| v.as_str()) {
            total += count_toks(tc) + 12;
        }
    }
    (total, rc_toks)
}

fn hesit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:wait|hmm|actually|hold on|let me re-?read|mistake|contradiction|confused)\b")
            .unwrap()
    })
}

fn hesit_x100(rc: &str) -> u32 {
    let cnt = hesit_re().find_iter(rc).count();
    let kch = (rc.len() as f64 / 1000.0).max(0.25);
    ((cnt as f64 / kch) * 100.0).round().min(9999.0) as u32
}

fn sha64(bytes: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn prob_hash_from_text(text: &str) -> u64 {
    let fw = FlatWords::from_text(text);
    if fw.is_empty() {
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

fn list_parquet_files(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if prefix.is_empty() || name.starts_with(prefix) {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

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
                for key in ["prompt", "user_prompt", "question", "question_content", "text"] {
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

#[derive(Clone)]
struct QuestionEntry {
    question: String,
    starter_code: Option<String>,
    cf_id: Option<String>,
    title: Option<String>,
}

struct QuestionTables {
    taco_train: Vec<QuestionEntry>,
    taco_test: Vec<QuestionEntry>,
    apps_train: Vec<QuestionEntry>,
    apps_test: Vec<QuestionEntry>,
    cc_train: Vec<QuestionEntry>,
    cc_valid: Vec<QuestionEntry>,
    cf_train: Vec<QuestionEntry>,
}

impl QuestionTables {
    fn get(&self, dataset: &str, split: &str, idx: usize) -> Option<&QuestionEntry> {
        let vec = match (dataset, split) {
            ("taco", "train") => &self.taco_train,
            ("taco", "test") => &self.taco_test,
            ("apps", "train") => &self.apps_train,
            ("apps", "test") => &self.apps_test,
            ("code_contests", "train") => &self.cc_train,
            ("code_contests", "valid") => &self.cc_valid,
            ("open-r1/codeforces", "train") => &self.cf_train,
            _ => return None,
        };
        vec.get(idx)
    }
}

fn load_taco_split(dir: &Path, prefix: &str) -> Result<Vec<QuestionEntry>> {
    let files = list_parquet_files(dir, prefix);
    let mut out = Vec::new();
    for path in files {
        let file = File::open(&path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?
            .with_batch_size(2048)
            .build()?;
        for batch_res in reader {
            let batch = batch_res?;
            let q_col = col_str(&batch, "question").context("taco missing question")?;
            let sc_col = col_str(&batch, "starter_code");
            let name_col = col_str(&batch, "name");
            for i in 0..batch.num_rows() {
                let q = if q_col.is_null(i) { String::new() } else { sanitize_crlf(q_col.value(i)) };
                let sc = sc_col
                    .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                    .filter(|s| !s.is_empty());
                let title = name_col
                    .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                    .filter(|s| !s.is_empty());
                out.push(QuestionEntry { question: q, starter_code: sc, cf_id: None, title });
            }
        }
    }
    Ok(out)
}

fn load_cc_split(dir: &Path, prefix: &str) -> Result<Vec<QuestionEntry>> {
    let files = list_parquet_files(dir, prefix);
    let mut out = Vec::new();
    for path in files {
        let file = File::open(&path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?
            .with_batch_size(1024)
            .build()?;
        for batch_res in reader {
            let batch = batch_res?;
            let d_col = col_str(&batch, "description").context("cc missing description")?;
            let n_col = col_str(&batch, "name");
            for i in 0..batch.num_rows() {
                let q = if d_col.is_null(i) { String::new() } else { sanitize_crlf(d_col.value(i)) };
                let title = n_col
                    .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                    .filter(|s| !s.is_empty());
                out.push(QuestionEntry { question: q, starter_code: None, cf_id: None, title });
            }
        }
    }
    Ok(out)
}

fn load_apps_jsonl(path: &Path) -> Result<Vec<QuestionEntry>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let reader = BufReader::with_capacity(4 << 20, File::open(path)?);
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line)?;
        let q = v.get("question").and_then(|x| x.as_str()).map(sanitize_crlf).unwrap_or_default();
        let sc = v
            .get("starter_code")
            .and_then(|x| x.as_str())
            .map(sanitize_crlf)
            .filter(|s| !s.is_empty());
        out.push(QuestionEntry { question: q, starter_code: sc, cf_id: None, title: None });
    }
    Ok(out)
}

fn load_open_r1_cf(dir: &Path) -> Result<Vec<QuestionEntry>> {
    let files = list_parquet_files(dir, "train-");
    let mut out = Vec::new();
    for path in files {
        let file = File::open(&path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?
            .with_batch_size(512)
            .build()?;
        for batch_res in reader {
            let batch = batch_res?;
            let id_col = col_str(&batch, "id");
            let title_col = col_str(&batch, "title");
            let desc_col = col_str(&batch, "description");
            let in_col = col_str(&batch, "input_format");
            let out_col = col_str(&batch, "output_format");
            let note_col = col_str(&batch, "note");
            let ex_col = batch
                .schema()
                .index_of("examples")
                .ok()
                .and_then(|idx| batch.column(idx).as_any().downcast_ref::<ListArray>());

            for i in 0..batch.num_rows() {
                let desc = desc_col
                    .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                    .unwrap_or_default();
                let mut q = desc;
                if !q.is_empty() {
                    if let Some(ic) = in_col {
                        if !ic.is_null(i) && !ic.value(i).trim().is_empty() {
                            q.push_str("\n\nInput\n\n");
                            q.push_str(&sanitize_crlf(ic.value(i)));
                        }
                    }
                    if let Some(oc) = out_col {
                        if !oc.is_null(i) && !oc.value(i).trim().is_empty() {
                            q.push_str("\n\nOutput\n\n");
                            q.push_str(&sanitize_crlf(oc.value(i)));
                        }
                    }
                    if let Some(ec) = ex_col {
                        if !ec.is_null(i) {
                            let arr = ec.value(i);
                            if let Some(st) = arr.as_any().downcast_ref::<StructArray>() {
                                if st.len() > 0 {
                                    let ein = st.column_by_name("input").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                                    let eout = st.column_by_name("output").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                                    q.push_str("\n\nExamples");
                                    for j in 0..st.len() {
                                        if let Some(c) = ein {
                                            if !c.is_null(j) {
                                                q.push_str("\n\nInput\n\n");
                                                q.push_str(c.value(j));
                                            }
                                        }
                                        if let Some(c) = eout {
                                            if !c.is_null(j) {
                                                q.push_str("\n\nOutput\n\n");
                                                q.push_str(c.value(j));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(nc) = note_col {
                        if !nc.is_null(i) && !nc.value(i).trim().is_empty() {
                            q.push_str("\n\nNote\n\n");
                            q.push_str(&sanitize_crlf(nc.value(i)));
                        }
                    }
                }
                let cf_id = id_col
                    .and_then(|c| if c.is_null(i) { None } else { Some(c.value(i).to_string()) })
                    .filter(|s| !s.is_empty());
                let title = title_col
                    .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                    .filter(|s| !s.is_empty());
                out.push(QuestionEntry { question: q, starter_code: None, cf_id, title });
            }
        }
    }
    Ok(out)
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
    /// 0 = DeepSeek-R1 OCR-2 pass_rate==1.0 / RFT-v3 / CF-CoTs; 1 = rStar verified; 2 = fallback/other
    quality_tier: u8,
    problem_hash: u64,
    payload_hash: u64,
    priority: u64,
    payload: String,
}

fn route_think_lane(rc_toks: usize, total_toks: usize) -> Option<&'static str> {
    if rc_toks < 192 || rc_toks > 14_000 || total_toks > 15_800 {
        return None;
    }
    if rc_toks <= 2_200 {
        if total_toks > 4_096 {
            return None;
        }
        Some("compcode_think_crisp_2k")
    } else if rc_toks <= 4_500 {
        if total_toks > 6_400 {
            return None;
        }
        Some("compcode_think_med_4k")
    } else if rc_toks <= 8_500 {
        if total_toks > 10_800 {
            return None;
        }
        Some("compcode_think_deep_8k")
    } else {
        Some("compcode_think_hard_14k")
    }
}

fn scan_ocr2_python(
    dir: &Path,
    tables: &QuestionTables,
    max_shards: usize,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let mut files = list_parquet_files(dir, "train-");
    if max_shards > 0 && files.len() > max_shards {
        files.truncate(max_shards);
    }
    let work = expand_parquet_row_groups(&files);
    eprintln!("[distill-v2] scanning OCR-2 Python: {} shards ({} row groups)...", files.len(), work.len());
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let parts: Vec<(Vec<Item>, BTreeMap<String, usize>)> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let Ok(file) = File::open(path) else { return (local, drops) };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else { return (local, drops) };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(1024).build() else { return (local, drops) };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let (Some(ds_c), Some(sp_c), Some(idx_c), Some(gen_c), Some(pr_c), Some(j_c)) = (
                    col_str(&batch, "dataset"),
                    col_str(&batch, "split"),
                    col_str(&batch, "index"),
                    col_str(&batch, "r1_generation"),
                    col_str(&batch, "pass_rate"),
                    col_str(&batch, "judgement"),
                ) else { continue };
                let src_c = col_str(&batch, "source");

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    scanned.fetch_add(1, Ordering::Relaxed);
                    if ds_c.is_null(i) || sp_c.is_null(i) || idx_c.is_null(i) || gen_c.is_null(i) || pr_c.is_null(i) || j_c.is_null(i) {
                        bump("null_col");
                        continue;
                    }
                    // STRICT 100% execution-verified PASS + QwQ critique confirmed!
                    let pr_val: f64 = pr_c.value(i).trim().parse().unwrap_or(-1.0);
                    if pr_val < 0.999 {
                        bump("not_pass1");
                        continue;
                    }
                    if !j_c.value(i).trim().eq_ignore_ascii_case("right") {
                        bump("judgement_not_right");
                        continue;
                    }
                    let ds_name = ds_c.value(i).trim();
                    let sp_name = sp_c.value(i).trim();
                    let Ok(q_idx) = idx_c.value(i).trim().parse::<usize>() else {
                        bump("bad_index");
                        continue;
                    };
                    let Some(qent) = tables.get(ds_name, sp_name, q_idx) else {
                        bump("missing_question_join");
                        continue;
                    };
                    let q_raw = &qent.question;
                    if q_raw.len() < 32 {
                        bump("short_question");
                        continue;
                    }
                    if has_image_or_diagram_dep(q_raw, false) || has_special_token_or_corrupt(q_raw) {
                        bump("denoise_q");
                        continue;
                    }
                    if let Some(ref cfid) = qent.cf_id {
                        if decontam.is_contaminated_cf_id(cfid) {
                            bump("decontam_cf_id");
                            continue;
                        }
                    }
                    if decontam.is_contaminated(q_raw, qent.title.as_deref()) || rlvr_val.hits(q_raw) {
                        bump("decontam_q");
                        continue;
                    }
                    if let Some(ref sc) = qent.starter_code {
                        if decontam.is_contaminated(sc, None) || rlvr_val.hits(sc) {
                            bump("decontam_starter");
                            continue;
                        }
                    }

                    let Some((rc, ans)) = split_think_response(gen_c.value(i)) else {
                        bump("bad_think_split");
                        continue;
                    };
                    if !is_valid_python_solution(&ans) || has_non_python_fence(&ans, true) {
                        bump("non_python");
                        continue;
                    }
                    if id_filter.is_contaminated(q_raw, false)
                        || id_filter.is_contaminated(&rc, false)
                        || id_filter.is_contaminated(&ans, false)
                    {
                        bump("identity");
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
                        || has_unrequested_cjk_leak(q_raw, &rc)
                        || has_unrequested_cjk_leak(q_raw, &ans)
                    {
                        bump("denoise_resp");
                        continue;
                    }
                    if decontam.is_contaminated_assistant(&ans) || decontam.is_contaminated_assistant(&rc) {
                        bump("decontam_resp");
                        continue;
                    }

                    let is_fn = detect_fn_starter(q_raw, qent.starter_code.as_deref(), &ans);
                    let p_hash = prob_hash_from_text(q_raw);
                    let prio = seeded_pri(seed, p_hash, row_idx ^ sha64(fname.as_bytes()));
                    let use_lcb_wrap = (prio % 100) < 80;
                    let require_stdio = !is_fn || (use_lcb_wrap && qent.starter_code.is_none());
                    if !check_lcb_interface(&ans, qent.starter_code.as_deref(), require_stdio) {
                        bump("lcb_interface");
                        continue;
                    }
                    let (sys_opt, user_text) = if use_lcb_wrap {
                        (Some(LCB_SYSTEM_PROMPT), format_lcb_user(q_raw, qent.starter_code.as_deref()))
                    } else if let Some(ref sc) = qent.starter_code {
                        (None, format!("{}\n\nStarter code:\n```python\n{}\n```", q_raw, sc))
                    } else {
                        (None, q_raw.clone())
                    };
                    let plat = src_c.and_then(|c| if c.is_null(i) { None } else { Some(c.value(i)) }).unwrap_or("unk");

                    // Reserve 8% of unique problems (disjoint by problem_hash) as verified /no_think solutions!
                    if (p_hash % 100) < 8 {
                        if has_nothink_dangling_ref(&ans) {
                            bump("nothink_dangling");
                            continue;
                        }
                        let (convs, payload) = make_simple_payload(sys_opt, &user_text, &ans, None);
                        let (toks, _) = count_conv_tokens(&convs);
                        if toks <= 4_096 {
                            let lane = if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" };
                            let payload_hash = sha64(payload.as_bytes());
                            local.push(Item {
                                lane: lane.into(),
                                source: format!("ocr2:{ds_name}:{plat}:nothink"),
                                thinking: false,
                                is_fn,
                                is_anchor: false,
                                tokens: toks,
                                reasoning_tokens: 0,
                                hesit_x100: 0,
                                quality_tier: 0,
                                problem_hash: p_hash,
                                payload_hash,
                                priority: prio,
                                payload,
                            });
                            kept.fetch_add(1, Ordering::Relaxed);
                        } else {
                            bump("nothink_len");
                        }
                        continue;
                    }

                    // Fast char prefilter before tokenization (~14K tok <= 68K chars)
                    if rc.len() < 400 || rc.len() > 68_000 {
                        bump("rc_char_len");
                        continue;
                    }
                    let hx = hesit_x100(&rc);
                    if hx > 215 {
                        bump("hesit_gt_215");
                        continue;
                    }
                    if check_reasoning_quality(&rc, false).is_err() {
                        bump("rep_non_strict");
                        continue;
                    }

                    let (convs, payload) = make_simple_payload(sys_opt, &user_text, &ans, Some(&rc));
                    let (toks, rc_toks) = count_conv_tokens(&convs);
                    let Some(lane) = route_think_lane(rc_toks, toks) else {
                        bump("tok_bounds");
                        continue;
                    };
                    if rc_toks <= 4_500 && hx > 190 {
                        bump("short_hesit_gt_190");
                        continue;
                    }
                    if rc_toks > 4_500 && check_reasoning_quality(&rc, true).is_err() {
                        bump("rep_strict_deep");
                        continue;
                    }

                    let payload_hash = sha64(payload.as_bytes());
                    local.push(Item {
                        lane: lane.into(),
                        source: format!("ocr2:{ds_name}:{plat}"),
                        thinking: true,
                        is_fn,
                        is_anchor: false,
                        tokens: toks,
                        reasoning_tokens: rc_toks,
                        hesit_x100: hx,
                        quality_tier: 0,
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                    });
                    kept.fetch_add(1, Ordering::Relaxed);
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in parts {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[distill-v2] finished OCR-2 Python: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        kept.load(Ordering::Relaxed),
        total_drops
    );
    Ok((out, total_drops))
}

fn scan_rstar_seed(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_parquet_files(dir, "");
    let work = expand_parquet_row_groups(&files);
    if work.is_empty() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    eprintln!("[distill-v2] scanning rStar-Coder seed_sft: {} files ({} row groups)...", files.len(), work.len());
    let parts: Vec<(Vec<Item>, BTreeMap<String, usize>)> = work
        .par_iter()
        .map(|(path, rg_idx)| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let Ok(file) = File::open(path) else { return (local, drops) };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else { return (local, drops) };
            let Ok(reader) = builder.with_row_groups(vec![*rg_idx]).with_batch_size(1024).build() else { return (local, drops) };
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let mut row_idx = (*rg_idx as u64) << 32;

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue };
                let (Some(q_col), Some(resp_col)) = (col_str(&batch, "question"), col_str(&batch, "response")) else { continue };
                let sc_col = col_str(&batch, "starter_code");
                let ver_col = col_bool(&batch, "verified");
                let pass_col = col_bool(&batch, "is_passed");

                for i in 0..batch.num_rows() {
                    row_idx += 1;
                    if q_col.is_null(i) || resp_col.is_null(i) {
                        bump("null");
                        continue;
                    }
                    let starter = sc_col
                        .and_then(|c| if c.is_null(i) { None } else { Some(sanitize_crlf(c.value(i))) })
                        .filter(|s| !s.is_empty());
                    let verified = ver_col.map(|c| !c.is_null(i) && c.value(i)).unwrap_or(false);
                    let is_passed = pass_col.map(|c| !c.is_null(i) && c.value(i)).unwrap_or(false);
                    let ok_v = if starter.is_some() { verified } else { verified && is_passed };
                    if !ok_v {
                        bump("unverified");
                        continue;
                    }
                    let q_raw = sanitize_crlf(q_col.value(i));
                    if q_raw.len() < 32 || has_image_or_diagram_dep(&q_raw, false) || has_special_token_or_corrupt(&q_raw) {
                        bump("denoise_q");
                        continue;
                    }
                    if decontam.is_contaminated(&q_raw, None) || rlvr_val.hits(&q_raw) {
                        bump("decontam");
                        continue;
                    }
                    if let Some(ref sc) = starter {
                        if decontam.is_contaminated(sc, None) || rlvr_val.hits(sc) {
                            bump("decontam");
                            continue;
                        }
                    }
                    let Some((rc, ans)) = split_think_response(resp_col.value(i)) else {
                        bump("split");
                        continue;
                    };
                    if !is_valid_python_solution(&ans) || has_non_python_fence(&ans, true) {
                        bump("non_py");
                        continue;
                    }
                    if id_filter.is_contaminated(&q_raw, false)
                        || id_filter.is_contaminated(&rc, false)
                        || id_filter.is_contaminated(&ans, false)
                    {
                        bump("identity");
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
                        bump("denoise_resp");
                        continue;
                    }
                    if decontam.is_contaminated_assistant(&ans) || decontam.is_contaminated_assistant(&rc) {
                        bump("decontam");
                        continue;
                    }
                    let is_fn = detect_fn_starter(&q_raw, starter.as_deref(), &ans);
                    let p_hash = prob_hash_from_text(&q_raw);
                    let prio = seeded_pri(seed, p_hash, row_idx ^ sha64(fname.as_bytes()));
                    let use_lcb_wrap = (prio % 100) < 80;
                    let require_stdio = !is_fn || (use_lcb_wrap && starter.is_none());
                    if !check_lcb_interface(&ans, starter.as_deref(), require_stdio) {
                        bump("lcb_iface");
                        continue;
                    }
                    let (sys_opt, user_text) = if use_lcb_wrap {
                        (Some(LCB_SYSTEM_PROMPT), format_lcb_user(&q_raw, starter.as_deref()))
                    } else if let Some(ref sc) = starter {
                        (None, format!("{}\n\nStarter code:\n```python\n{}\n```", q_raw, sc))
                    } else {
                        (None, q_raw.clone())
                    };
                    if rc.len() < 400 || rc.len() > 62_000 {
                        bump("char_len");
                        continue;
                    }
                    let hx = hesit_x100(&rc);
                    if hx > 195 {
                        bump("hesit_gt_195");
                        continue;
                    }
                    if check_reasoning_quality(&rc, false).is_err() {
                        bump("rep");
                        continue;
                    }
                    let (convs, payload) = make_simple_payload(sys_opt, &user_text, &ans, Some(&rc));
                    let (toks, rc_toks) = count_conv_tokens(&convs);
                    let Some(lane) = route_think_lane(rc_toks, toks) else {
                        bump("tok_bounds");
                        continue;
                    };
                    if rc_toks > 4_500 && check_reasoning_quality(&rc, true).is_err() {
                        bump("rep_strict");
                        continue;
                    }
                    let payload_hash = sha64(payload.as_bytes());
                    local.push(Item {
                        lane: lane.into(),
                        source: "rstar:seed_sft".into(),
                        thinking: true,
                        is_fn,
                        is_anchor: false,
                        tokens: toks,
                        reasoning_tokens: rc_toks,
                        hesit_x100: hx,
                        quality_tier: if is_fn { 0 } else { 1 }, // Prioritize scarce LeetCode/fn verified traces!
                        problem_hash: p_hash,
                        payload_hash,
                        priority: prio,
                        payload,
                    });
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in parts {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!("[distill-v2] finished rStar seed_sft: kept={} | drops={:?}", out.len(), total_drops);
    Ok((out, total_drops))
}

fn extract_texts(convs: &[Value]) -> (String, String, String) {
    let mut u = String::new();
    let mut rc = String::new();
    let mut a = String::new();
    for m in convs {
        let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
        let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
        let r = m.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
        if role == "user" {
            if !u.is_empty() { u.push('\n'); }
            u.push_str(c);
        } else if role == "assistant" {
            if !r.is_empty() {
                if !rc.is_empty() { rc.push('\n'); }
                rc.push_str(r);
            }
            if !c.is_empty() {
                if !a.is_empty() { a.push('\n'); }
                a.push_str(c);
            }
        }
    }
    (u, rc, a)
}

fn scan_existing_pair_dir(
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
    if !jdir.is_dir() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let mut shards: Vec<PathBuf> = fs::read_dir(&jdir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("jsonl"))
        .collect();
    shards.sort();

    let per_shard: Vec<(Vec<Item>, BTreeMap<String, usize>)> = shards
        .par_iter()
        .map(|jp| {
            let pp = pdir.join(jp.file_name().unwrap());
            let jf = BufReader::new(File::open(jp).expect("open jsonl"));
            let pf = BufReader::new(File::open(&pp).expect("open prov"));
            let mut items = Vec::new();
            let mut drops = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            for (jl, pl) in jf.lines().zip(pf.lines()) {
                let (Ok(jl), Ok(pl)) = (jl, pl) else { continue };
                if jl.trim().is_empty() { continue; }
                let (Ok(jv), Ok(pv)) = (serde_json::from_str::<Value>(&jl), serde_json::from_str::<Value>(&pl)) else {
                    bump("bad_json");
                    continue;
                };
                let Some(convs) = jv.get("conversations").and_then(|x| x.as_array()) else { continue };
                let raw_lane = pv.get("lane").and_then(|x| x.as_str()).unwrap_or("");
                let raw_src = pv.get("source").and_then(|x| x.as_str()).unwrap_or("");

                if is_rft_v3 {
                    if raw_lane == "identity" || raw_lane == "general_replay" || raw_src.contains("static") {
                        bump("skip_rft_lane");
                        continue;
                    }
                } else {
                    // From s1, take ALL clean non-compcode anchors + nothink + debug + cf_cots;
                    // skip noisy rstar synthetic_sft (we have 800K 100%-verified DeepSeek-R1 OCR-2 + rStar seed_sft!)
                    if raw_src.contains("rstar:synthetic_sft") || raw_src == "rstar:seed_sft" {
                        bump("skip_s1_rstar_dup");
                        continue;
                    }
                }

                let (u_txt, rc_txt, a_txt) = extract_texts(convs);
                let is_anchor = !is_rft_v3 && raw_lane == "identity_instinct";
                if !is_anchor {
                    if rlvr_val.hits(&u_txt) {
                        bump("rlvr_val");
                        continue;
                    }
                    if is_rft_v3 {
                        if decontam.is_contaminated(&u_txt, None)
                            || decontam.is_contaminated_assistant(&a_txt)
                            || decontam.is_contaminated_assistant(&rc_txt)
                        {
                            bump("decontam");
                            continue;
                        }
                        if id_filter.is_contaminated(&u_txt, false)
                            || id_filter.is_contaminated(&a_txt, false)
                            || id_filter.is_contaminated(&rc_txt, false)
                        {
                            bump("identity");
                            continue;
                        }
                        if has_non_python_fence(&a_txt, true) || has_unclosed_code_fence(&a_txt) || has_code_stub_placeholder(&a_txt) {
                            bump("nonpy");
                            continue;
                        }
                    }
                }

                let rc_trim = rc_txt.trim();
                let thinking = !rc_trim.is_empty();
                let (tokens, reasoning_tokens) = if is_rft_v3 {
                    count_conv_tokens(convs)
                } else {
                    let t = pv.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    let r = pv.get("reasoning_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    (t, r)
                };
                if tokens == 0 || tokens > 15_800 {
                    bump("tok_bounds");
                    continue;
                }

                let mut hx = 0u32;
                if thinking {
                    hx = hesit_x100(rc_trim);
                    if hx > 205 {
                        bump("hesit");
                        continue;
                    }
                    if is_rft_v3 && check_reasoning_quality(rc_trim, reasoning_tokens > 4_096).is_err() {
                        bump("rep");
                        continue;
                    }
                }

                let is_fn = if is_rft_v3 {
                    detect_fn_starter(&u_txt, None, &a_txt) || u_txt.contains("class Solution")
                } else {
                    pv.get("is_fn").and_then(|x| x.as_bool()).unwrap_or(false)
                };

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
                    if thinking && (reasoning_tokens > 2_500 || hx > 135) {
                        bump("math_trim");
                        continue;
                    }
                    "math_reasoning_combo"
                } else if raw_lane == "en_stem_and_if" {
                    if thinking && (reasoning_tokens > 2_048 || hx > 135) {
                        bump("en_trim");
                        continue;
                    }
                    "en_stem_and_if"
                } else if raw_lane == "zh_bilingual" {
                    if thinking && (reasoning_tokens > 2_048 || hx > 135) {
                        bump("zh_trim");
                        continue;
                    }
                    "zh_bilingual"
                } else if raw_lane == "tool_calling" {
                    if thinking && (reasoning_tokens > 1_536 || hx > 135) {
                        bump("tool_trim");
                        continue;
                    }
                    "tool_calling"
                } else if thinking {
                    let Some(l) = route_think_lane(reasoning_tokens, tokens) else {
                        bump("think_route");
                        continue;
                    };
                    if reasoning_tokens <= 4_500 && hx > 185 {
                        bump("short_hesit");
                        continue;
                    }
                    l
                } else if !thinking && raw_lane == "self_rft_verified" {
                    if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" }
                } else {
                    bump("unmapped");
                    continue;
                };

                let q_tier = if is_rft_v3 || raw_src.starts_with("cf_cots:") || raw_src.starts_with("rstar:seed_sft:clean_nothink") {
                    0
                } else {
                    1
                };
                let payload = jl.trim().to_string();
                let payload_hash = sha64(payload.as_bytes());
                let problem_hash = prob_hash_from_text(&u_txt);
                let priority = seeded_pri(seed, problem_hash, payload_hash);

                items.push(Item {
                    lane: mapped_lane.into(),
                    source: format!("{tag}:{raw_src}"),
                    thinking,
                    is_fn,
                    is_anchor,
                    tokens,
                    reasoning_tokens,
                    hesit_x100: hx,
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

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_shard {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!("[distill-v2] finished {tag}: kept={} | drops={:?}", out.len(), total_drops);
    Ok((out, total_drops))
}

struct Rule {
    out_lane: &'static str,
    src_lanes: &'static [&'static str],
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

fn select_stage(
    stage_name: &str,
    by_lane: &HashMap<String, Vec<&Item>>,
    rules: &[Rule],
    global_max_per_prob: usize,
    used_pay: &mut HashSet<u64>,
    allow_replay_on_shortfall: bool,
) -> (Vec<Item>, serde_json::Map<String, Value>) {
    let mut global_pc: HashMap<u64, usize> = HashMap::new();
    let mut selected: Vec<Item> = Vec::new();
    let mut report = serde_json::Map::new();

    eprintln!("\n=== {} SELECTION ===", stage_name);
    for rule in rules {
        let mut pool: Vec<&Item> = Vec::new();
        for &ln in rule.src_lanes {
            if let Some(v) = by_lane.get(ln) {
                pool.extend(v.iter().copied());
            }
        }
        // Prioritize highest quality_tier (0 = DeepSeek-R1 OCR-2 / RFT-v3 / CF-CoTs), then low hesitation band, then seeded diversity!
        if rule.prefer_crisp {
            pool.sort_unstable_by_key(|x| (x.quality_tier, x.hesit_x100 / 25, x.priority));
        } else {
            pool.sort_unstable_by_key(|x| (x.quality_tier, x.priority));
        }

        let start = selected.len();
        let mut lane_pc: HashMap<u64, usize> = HashMap::new();
        let mut used_toks = 0usize;

        let mut run_pass = |u_pay: &mut HashSet<u64>, rem_budget: usize, out_vec: &mut Vec<Item>| -> usize {
            if rem_budget == 0 { return 0; }
            let mut got = 0usize;
            if let Some(ts) = rule.target_think_share {
                let tb = ((rem_budget as f64) * ts).round() as usize;
                let nb = rem_budget.saturating_sub(tb);
                let tp: Vec<&Item> = pool.iter().copied().filter(|x| x.thinking).collect();
                let np: Vec<&Item> = pool.iter().copied().filter(|x| !x.thinking).collect();
                got += select_subset(&tp, tb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                got += select_subset(&np, nb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                if got < rem_budget {
                    got += select_subset(&pool, rem_budget - got, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, 1);
                }
            } else if let Some(fs) = rule.target_fn_share {
                let fb = ((rem_budget as f64) * fs).round() as usize;
                let sb = rem_budget.saturating_sub(fb);
                let fp: Vec<&Item> = pool.iter().copied().filter(|x| x.is_fn).collect();
                let sp: Vec<&Item> = pool.iter().copied().filter(|x| !x.is_fn).collect();
                got += select_subset(&fp, fb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                got += select_subset(&sp, sb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                if got < rem_budget {
                    got += select_subset(&pool, rem_budget - got, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, 1);
                }
            } else {
                got += select_subset(&pool, rem_budget, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
            }
            got
        };

        // Pass 1: strictly disjoint payloads not yet used in Stage 1
        used_toks += run_pass(used_pay, rule.target_tokens, &mut selected);
        // Pass 2 (Stage 2 replay lanes only): if disjoint pool ran short, allow clean replay from Stage 1
        if allow_replay_on_shortfall && used_toks < rule.target_tokens {
            let mut stage_local_pay: HashSet<u64> = selected[start..].iter().map(|x| x.payload_hash).collect();
            used_toks += run_pass(&mut stage_local_pay, rule.target_tokens - used_toks, &mut selected);
        }

        let slice = &selected[start..];
        let fn_toks: usize = slice.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let th_toks: usize = slice.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let ocr2_toks: usize = slice.iter().filter(|x| x.source.starts_with("ocr2:")).map(|x| x.tokens).sum();
        let mut rts: Vec<usize> = slice.iter().filter(|x| x.thinking).map(|x| x.reasoning_tokens).collect();
        rts.sort_unstable();
        let p50 = if rts.is_empty() { 0 } else { rts[rts.len() / 2] };
        let p90 = if rts.is_empty() { 0 } else { rts[(rts.len() - 1) * 9 / 10] };
        let avg_h = if rts.is_empty() {
            0.0
        } else {
            slice.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / rts.len() as f64
        };
        let uniq_probs: HashSet<u64> = slice.iter().map(|x| x.problem_hash).collect();
        eprintln!(
            "  {:28} | {:6.1}M / {:5.1}M ({:5.1}%) | rows={:6} | probs={:5} | ocr2={:4.1}% | fn={:4.1}% | rt p50={:5} p90={:5} | h={:.2}",
            rule.out_lane,
            used_toks as f64 / 1e6,
            rule.target_tokens as f64 / 1e6,
            100.0 * used_toks as f64 / rule.target_tokens.max(1) as f64,
            slice.len(),
            uniq_probs.len(),
            100.0 * ocr2_toks as f64 / used_toks.max(1) as f64,
            100.0 * fn_toks as f64 / used_toks.max(1) as f64,
            p50,
            p90,
            avg_h
        );
        report.insert(
            rule.out_lane.to_string(),
            json!({
                "target_tokens": rule.target_tokens,
                "selected_tokens": used_toks,
                "selected_rows": slice.len(),
                "unique_problems": uniq_probs.len(),
                "ocr2_tokens": ocr2_toks,
                "fn_tokens": fn_toks,
                "think_tokens": th_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }
    (selected, report)
}

fn write_stage(
    out_dir: &Path,
    stage_tag: &str,
    mut selected: Vec<Item>,
    num_shards: usize,
    seed: u64,
    drop_report: &serde_json::Map<String, Value>,
    supply_json: &serde_json::Map<String, Value>,
    sel_report: serde_json::Map<String, Value>,
    elapsed_sec: f64,
    dry_run: bool,
) -> Result<()> {
    let tot_toks: usize = selected.iter().map(|x| x.tokens).sum();
    let th_toks: usize = selected.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
    let th_rows = selected.iter().filter(|x| x.thinking).count();
    let ocr2_toks: usize = selected.iter().filter(|x| x.source.starts_with("ocr2:")).map(|x| x.tokens).sum();
    let avg_h = if th_rows > 0 {
        selected.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / th_rows as f64
    } else {
        0.0
    };
    let uniq_probs: HashSet<u64> = selected.iter().map(|x| x.problem_hash).collect();
    eprintln!(
        "[{}] TOTAL: rows={} uniq_probs={} tokens={:.2}M think={:.1}% ocr2={:.1}% avg_hesit={:.2}/1kch",
        stage_tag,
        selected.len(),
        uniq_probs.len(),
        tot_toks as f64 / 1e6,
        100.0 * th_toks as f64 / tot_toks.max(1) as f64,
        100.0 * ocr2_toks as f64 / tot_toks.max(1) as f64,
        avg_h
    );
    if dry_run {
        return Ok(());
    }

    selected.sort_unstable_by_key(|x| seeded_pri(seed, x.payload_hash, x.problem_hash));

    let jdir = out_dir.join("train_jsonl");
    let pdir = out_dir.join("provenance");
    if jdir.exists() { fs::remove_dir_all(&jdir)?; }
    if pdir.exists() { fs::remove_dir_all(&pdir)?; }
    fs::create_dir_all(&jdir)?;
    fs::create_dir_all(&pdir)?;

    let n = num_shards.max(1);
    let mut jw: Vec<BufWriter<File>> = Vec::with_capacity(n);
    let mut pw: Vec<BufWriter<File>> = Vec::with_capacity(n);
    for i in 0..n {
        jw.push(BufWriter::with_capacity(4 << 20, File::create(jdir.join(format!("part-{:02}.jsonl", i)))?));
        pw.push(BufWriter::with_capacity(1 << 20, File::create(pdir.join(format!("part-{:02}.jsonl", i)))?));
    }
    for (idx, it) in selected.iter().enumerate() {
        let s = idx % n;
        writeln!(jw[s], "{}", it.payload)?;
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
        writeln!(pw[s], "{}", prov)?;
    }
    for w in &mut jw { w.flush()?; }
    for w in &mut pw { w.flush()?; }

    let report = json!({
        "builder": stage_tag,
        "elapsed_sec": elapsed_sec,
        "seed": seed,
        "selected_rows": selected.len(),
        "unique_problems": uniq_probs.len(),
        "selected_tokens": tot_toks,
        "selected_tokens_m": tot_toks as f64 / 1e6,
        "think_rows": th_rows,
        "think_tokens": th_toks,
        "think_token_share": th_toks as f64 / tot_toks.max(1) as f64,
        "ocr2_token_share": ocr2_toks as f64 / tot_toks.max(1) as f64,
        "avg_think_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
        "drops": drop_report,
        "supply": supply_json,
        "selection": sel_report,
    });
    fs::write(out_dir.join("build.report.json"), serde_json::to_string_pretty(&report)?)?;
    eprintln!("[{}] wrote {} shards + build.report.json -> {:?}", stage_tag, n, out_dir);
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    TOKENIZER_PATH.set(args.tokenizer.clone()).unwrap();

    eprintln!("[distill-v2] loading holdouts & RLVR val index...");
    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let (h_tot, h_det, _) = decontam.self_test(&args.holdouts)?;
    eprintln!("[distill-v2] holdouts self-test: {}/{}", h_det, h_tot);
    anyhow::ensure!(h_tot > 0 && h_det == h_tot, "holdout self-test failed");
    let rlvr_val = RlvrValIndex::from_file(&args.rlvr_val)?;
    let id_filter = IdentityFilter::new();

    // Load all 4 question join tables for OpenCodeReasoning-2
    let t_q = Instant::now();
    let taco_dir = args.root.join("dataset/taco/_hf_raw/ALL");
    let cc_dir = args.root.join("dataset/code_contests/_hf_parquet/data");
    let apps_dir = args.root.join("dataset/v3_sft_sources/apps");
    let cf_dir = args.root.join("dataset/v3_sft_sources/open_r1_codeforces");
    let tables = QuestionTables {
        taco_train: load_taco_split(&taco_dir, "train-")?,
        taco_test: load_taco_split(&taco_dir, "test-")?,
        apps_train: load_apps_jsonl(&apps_dir.join("train.jsonl"))?,
        apps_test: load_apps_jsonl(&apps_dir.join("test.jsonl"))?,
        cc_train: load_cc_split(&cc_dir, "train-")?,
        cc_valid: load_cc_split(&cc_dir, "valid-")?,
        cf_train: load_open_r1_cf(&cf_dir)?,
    };
    eprintln!(
        "[distill-v2] loaded question tables in {:.1}s: taco={}/{}, apps={}/{}, cc={}/{}, open_r1_cf={}",
        t_q.elapsed().as_secs_f64(),
        tables.taco_train.len(), tables.taco_test.len(),
        tables.apps_train.len(), tables.apps_test.len(),
        tables.cc_train.len(), tables.cc_valid.len(),
        tables.cf_train.len()
    );

    let mut all_items: Vec<Item> = Vec::new();
    let mut drop_report = serde_json::Map::new();

    // 1. NVIDIA OpenCodeReasoning-2 Python (100% execution-verified DeepSeek-R1)
    let ocr2_dir = args.root.join("dataset/v3_sft_sources/open_code_reasoning_2_python");
    let (ocr2_items, ocr2_drops) = scan_ocr2_python(
        &ocr2_dir, &tables, args.max_ocr2_shards, args.seed, &decontam, &rlvr_val, &id_filter,
    )?;
    all_items.extend(ocr2_items);
    drop_report.insert("ocr2_python".into(), json!(ocr2_drops));

    // 2. Microsoft rStar-Coder seed_sft (strict verified + passed / LeetCode fn)
    let rstar_seed_dir = args.root.join("dataset/v3_sft_sources/rstar_coder/seed_sft");
    let (rstar_items, rstar_drops) = scan_rstar_seed(&rstar_seed_dir, args.seed, &decontam, &rlvr_val, &id_filter)?;
    all_items.extend(rstar_items);
    drop_report.insert("rstar_seed_sft".into(), json!(rstar_drops));

    // 3. instinctv2_sft_compcode_rft_v3 (verified on-policy RFT + compcode)
    let (rft_items, rft_drops) = scan_existing_pair_dir(
        &args.root.join("dataset/instinctv2_sft_compcode_rft_v3"),
        "rft_v3", true, args.seed, &decontam, &rlvr_val, &id_filter,
    )?;
    all_items.extend(rft_items);
    drop_report.insert("rft_v3".into(), json!(rft_drops));

    // 4. Clean anchors, debug/trace, nothink, CF-CoTs, math/tool/EN/ZH/V3-identity from s1
    let (s1_items, s1_drops) = scan_existing_pair_dir(
        &args.root.join("dataset/instinctv3_sft_s1"),
        "s1", false, args.seed, &decontam, &rlvr_val, &id_filter,
    )?;
    all_items.extend(s1_items);
    drop_report.insert("s1_clean".into(), json!(s1_drops));

    // Exact payload dedup across all sources (keeping lowest quality_tier first!)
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
    eprintln!("[distill-v2] after exact payload dedup: {} unique items", deduped.len());

    let mut by_lane: HashMap<String, Vec<&Item>> = HashMap::new();
    for it in &deduped {
        by_lane.entry(it.lane.clone()).or_default().push(it);
    }

    eprintln!("\n=== DISTILL V2 TOTAL CLEAN SUPPLY BY LANE ===");
    let mut supply_json = serde_json::Map::new();
    let mut lane_names: Vec<String> = by_lane.keys().cloned().collect();
    lane_names.sort();
    for ln in &lane_names {
        let list = &by_lane[ln];
        let toks: usize = list.iter().map(|x| x.tokens).sum();
        let fn_toks: usize = list.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let ocr2_toks: usize = list.iter().filter(|x| x.source.starts_with("ocr2:")).map(|x| x.tokens).sum();
        let uniq_p: HashSet<u64> = list.iter().map(|x| x.problem_hash).collect();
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
            "  {:28} | rows={:7} | probs={:6} | tok={:7.1}M | ocr2={:4.1}% | fn={:4.1}% | rt p50={:5} p90={:5} | h={:.2}",
            ln, list.len(), uniq_p.len(), toks as f64 / 1e6,
            100.0 * ocr2_toks as f64 / toks.max(1) as f64,
            100.0 * fn_toks as f64 / toks.max(1) as f64,
            p50, p90, avg_h
        );
        supply_json.insert(
            ln.clone(),
            json!({
                "rows": list.len(),
                "unique_problems": uniq_p.len(),
                "tokens": toks,
                "tokens_m": toks as f64 / 1e6,
                "ocr2_tokens": ocr2_toks,
                "fn_tokens": fn_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }

    // Stage 1: ~700M tokens, <= 4,500 reasoning tokens (crisp + medium curriculum foundation)
    let rules_s1 = vec![
        Rule { out_lane: "compcode_think_crisp_2k",  src_lanes: &["compcode_think_crisp_2k"],  target_tokens: 220_000_000, max_per_prob: 4, prefer_crisp: true,  target_fn_share: Some(0.25), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_med_4k",    src_lanes: &["compcode_think_med_4k"],    target_tokens: 240_000_000, max_per_prob: 4, prefer_crisp: true,  target_fn_share: Some(0.20), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_fn",      src_lanes: &["compcode_nothink_fn"],      target_tokens:  55_000_000, max_per_prob: 3, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_stdio",   src_lanes: &["compcode_nothink_stdio"],   target_tokens:  55_000_000, max_per_prob: 3, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_debug_and_trace", src_lanes: &["compcode_debug_and_trace"], target_tokens:  18_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "python_general_code",      src_lanes: &["python_general_code"],      target_tokens:  22_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "math_reasoning_combo",     src_lanes: &["math_reasoning_combo"],     target_tokens:  32_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.45), allow_repeat: 1 },
        Rule { out_lane: "en_stem_and_if",           src_lanes: &["en_stem_and_if"],           target_tokens:  20_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "zh_bilingual",             src_lanes: &["zh_bilingual"],             target_tokens:  16_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "tool_calling",             src_lanes: &["tool_calling"],             target_tokens:  18_000_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.50), allow_repeat: 1 },
        Rule { out_lane: "identity_instinct",        src_lanes: &["identity_instinct"],        target_tokens:   1_500_000, max_per_prob: 4, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 4 },
    ];

    // Stage 2: ~1.45B tokens, 4,501..14,000 deep algorithmic reasoning + 25% crisp/nothink/anchor replay
    let rules_s2 = vec![
        Rule { out_lane: "compcode_think_deep_8k",   src_lanes: &["compcode_think_deep_8k"],   target_tokens: 560_000_000, max_per_prob: 4, prefer_crisp: true,  target_fn_share: Some(0.15), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_hard_14k",  src_lanes: &["compcode_think_hard_14k"],  target_tokens: 520_000_000, max_per_prob: 4, prefer_crisp: true,  target_fn_share: Some(0.10), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_crisp_rep", src_lanes: &["compcode_think_crisp_2k", "compcode_think_med_4k"], target_tokens: 160_000_000, max_per_prob: 2, prefer_crisp: true, target_fn_share: Some(0.25), target_think_share: None, allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_fn",      src_lanes: &["compcode_nothink_fn"],      target_tokens:  50_000_000, max_per_prob: 2, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_stdio",   src_lanes: &["compcode_nothink_stdio"],   target_tokens:  50_000_000, max_per_prob: 2, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_debug_and_trace", src_lanes: &["compcode_debug_and_trace"], target_tokens:  15_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "python_general_code",      src_lanes: &["python_general_code"],      target_tokens:  15_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "math_reasoning_combo",     src_lanes: &["math_reasoning_combo"],     target_tokens:  30_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.45), allow_repeat: 1 },
        Rule { out_lane: "en_stem_and_if",           src_lanes: &["en_stem_and_if"],           target_tokens:  18_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "zh_bilingual",             src_lanes: &["zh_bilingual"],             target_tokens:  15_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "tool_calling",             src_lanes: &["tool_calling"],             target_tokens:  16_000_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.50), allow_repeat: 1 },
        Rule { out_lane: "identity_instinct",        src_lanes: &["identity_instinct"],        target_tokens:   3_000_000, max_per_prob: 5, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 6 },
    ];

    let mut used_pay: HashSet<u64> = HashSet::new();
    let (sel_s1, rep_s1) = select_stage("DISTILL V2 STAGE 1 (<=4.5K)", &by_lane, &rules_s1, 6, &mut used_pay, false);
    let (sel_s2, rep_s2) = select_stage("DISTILL V2 STAGE 2 (<=14K)", &by_lane, &rules_s2, 6, &mut used_pay, true);

    let elapsed = t0.elapsed().as_secs_f64();
    write_stage(
        &args.out_s1, "sft_distill_v2_s1", sel_s1, args.num_shards_s1,
        args.seed ^ 0x9e37_79b9_7f4a_7c15, &drop_report, &supply_json, rep_s1, elapsed, args.dry_run,
    )?;
    write_stage(
        &args.out_s2, "sft_distill_v2_s2", sel_s2, args.num_shards_s2,
        args.seed ^ 0xbf58_476d_1ce4_e5b9, &drop_report, &supply_json, rep_s2, elapsed, args.dry_run,
    )?;
    eprintln!("[distill-v2] ALL DONE in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

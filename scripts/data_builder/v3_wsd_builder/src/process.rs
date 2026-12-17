use crate::decontam::DecontamIndex;
use crate::quality::{check_cot_loop, check_text_quality, text_fingerprint_128, token_length_bucket};
use crate::shuffle::save_fp128_set;
use anyhow::{bail, Context, Result};
use arrow_array::{
    Array, BooleanArray, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    StructArray, UInt64Array,
};
use flate2::read::MultiGzDecoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokenizers::Tokenizer;

static TOKENIZER_PATH: OnceLock<PathBuf> = OnceLock::new();
static OCR_QUESTIONS: OnceLock<HashMap<(String, String, String), String>> = OnceLock::new();

pub fn init_tokenizer_path(path: PathBuf) {
    let _ = TOKENIZER_PATH.set(path);
}

pub fn init_ocr_questions(path: Option<&Path>) -> Result<usize> {
    let Some(p) = path else {
        return Ok(0);
    };
    let map = load_question_bank(p)?;
    let count = map.len();
    let _ = OCR_QUESTIONS.set(map);
    Ok(count)
}

fn encode_v3_token_count(text: &str) -> Option<usize> {
    use std::cell::OnceCell;
    thread_local! {
        static TOK: OnceCell<Tokenizer> = OnceCell::new();
    }
    TOK.with(|c| {
        let tok = c.get_or_init(|| {
            let p = TOKENIZER_PATH.get().expect("tokenizer path not set");
            Tokenizer::from_file(p).expect("failed to load model_v3 tokenizer.json")
        });
        tok.encode(text, false).ok().map(|e| e.len() + 2)
    })
}

#[derive(Debug, Deserialize, Clone)]
pub struct ShardJob {
    pub input_path: PathBuf,
    pub output_zst: PathBuf,
    pub stats_json: PathBuf,
    pub component_id: String,
    pub stage: String,
    pub domain: String,
    pub adapter: String,
    pub lang: String,
    pub repo: String,
    pub revision: String,
    pub upstream_path: String,
    pub license: String,
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub min_quality: f64,
    #[serde(default)]
    pub cot_loop_global_threshold: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ShardStats {
    pub component_id: String,
    pub stage: String,
    pub domain: String,
    pub adapter: String,
    pub upstream_path: String,
    pub output_zst: String,
    pub output_sha256: String,
    pub input_rows: u64,
    pub kept_rows: u64,
    pub kept_tokens: u64,
    #[serde(default)]
    pub hydrated_rows: u64,
    pub rejections: BTreeMap<String, u64>,
    #[serde(default)]
    pub length_buckets: BTreeMap<String, u64>,
    #[serde(default)]
    pub length_bucket_tokens: BTreeMap<String, u64>,
    pub elapsed_secs: f64,
}

const OCR_PLACEHOLDER_PREFIX: &str = "### Problem\n-\n\n";

/// Returns true for empty or unhydrated upstream placeholder problem statements
/// (e.g. `"-"` in NVIDIA OpenCodeReasoning `split_1` and OpenCodeReasoning-2).
pub(crate) fn is_placeholder_problem(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    let lower = t.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "-" | "--" | "---" | "n/a" | "na" | "none" | "null" | "nil" | "unknown" | "tbd" | "todo" | "." | ".." | "..."
    ) {
        return true;
    }
    if t.chars().count() < 16 {
        return true;
    }
    let alnum = t.chars().filter(|c| c.is_alphanumeric()).count();
    alnum < 4
}

fn get_str(col: Option<&Arc<dyn Array>>, row: usize) -> Option<&str> {
    let arr = col?;
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row));
    }
    None
}

fn get_f64(col: Option<&Arc<dyn Array>>, row: usize) -> Option<f64> {
    let arr = col?;
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row) as f64);
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(row) as f64);
    }
    None
}

fn get_i64(col: Option<&Arc<dyn Array>>, row: usize) -> Option<i64> {
    let arr = col?;
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(row) as i64);
    }
    None
}

fn get_bool(col: Option<&Arc<dyn Array>>, row: usize) -> Option<bool> {
    let arr = col?;
    if arr.is_null(row) {
        return None;
    }
    arr.as_any().downcast_ref::<BooleanArray>().map(|a| a.value(row))
}

fn get_str_or_int(col: Option<&Arc<dyn Array>>, row: usize) -> Option<String> {
    if let Some(s) = get_str(col, row) {
        return Some(s.to_string());
    }
    let arr = col?;
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(row).to_string());
    }
    None
}

fn format_think_split(reasoning: &str, answer: &str) -> String {
    let r = reasoning.trim();
    let a = answer.trim();
    if !r.is_empty() && !a.is_empty() {
        format!("### Analysis\n{r}\n\n### Solution\n{a}")
    } else if !a.is_empty() {
        a.to_string()
    } else if !r.is_empty() {
        format!("### Analysis\n{r}")
    } else {
        String::new()
    }
}

fn strip_think_tags(s: &str) -> String {
    // Convert SFT-style <think>...</think> (and omitted-opening-tag `reasoning</think>answer`
    // used by microsoft/rStar-Coder) into clean plain-text pretrain markdown.
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("<think>") {
        if let Some(idx) = rest.find("</think>") {
            return format_think_split(&rest[..idx], &rest[idx + "</think>".len()..]);
        }
    } else if let Some(idx) = s.find("</think>") {
        let before = &s[..idx];
        if !before.contains("<think>") {
            return format_think_split(before, &s[idx + "</think>".len()..]);
        }
    }
    s.replace("<think>", "### Analysis\n")
        .replace("</think>", "\n\n### Solution\n")
}

fn detect_rstar_lang(
    code: Option<&str>,
    starter_code: Option<&str>,
    response: Option<&str>,
) -> (&'static str, &'static str) {
    let has_cpp_tokens = |s: &str| s.contains("#include") || s.contains("std::");
    if let Some(c) = code.filter(|s| !s.trim().is_empty()) {
        return if has_cpp_tokens(c) {
            ("cpp", "cpp")
        } else {
            ("py", "python")
        };
    }
    if let Some(sc) = starter_code.filter(|s| !s.trim().is_empty()) {
        if has_cpp_tokens(sc) {
            return ("cpp", "cpp");
        }
    }
    if let Some(r) = response {
        let lower = r.to_ascii_lowercase();
        if lower.contains("```cpp") || lower.contains("```c++") || r.contains("#include <") {
            return ("cpp", "cpp");
        }
    }
    ("py", "python")
}

fn has_cpp_leak(text: &str) -> bool {
    text.contains("#include <")
        || text.contains("#include \"")
        || text.contains("using namespace std")
        || text.contains("std::vector<")
        || text.contains("std::cout")
        || text.contains("std::cin")
        || text.contains("int main(")
}

fn has_py_exec_or_test_signal(text: &str) -> bool {
    text.contains("assert ")
        || text.contains("assert(")
        || text.contains("def test_")
        || text.contains("unittest")
        || text.contains("pytest")
        || text.contains(">>> ")
        || text.contains("assertEqual(")
        || text.contains("assertTrue(")
        || text.contains("assertRaises(")
        || text.contains("# Output:")
        || text.contains("# Expected:")
        || text.contains("Traceback (most recent")
}

struct FinishedWriter {
    kept_rows: u64,
    kept_tokens: u64,
    rejections: BTreeMap<String, u64>,
    length_buckets: BTreeMap<String, u64>,
    length_bucket_tokens: BTreeMap<String, u64>,
    sha256: String,
}

struct RecordWriter {
    encoder: zstd::stream::write::Encoder<'static, BufWriter<File>>,
    hasher: Sha256,
    seen_fp: HashSet<u128>,
    kept_rows: u64,
    kept_tokens: u64,
    rejections: BTreeMap<String, u64>,
    length_buckets: BTreeMap<String, u64>,
    length_bucket_tokens: BTreeMap<String, u64>,
    tmp_path: PathBuf,
    final_path: PathBuf,
}

impl RecordWriter {
    fn new(final_path: &Path) -> Result<Self> {
        if let Some(p) = final_path.parent() {
            fs::create_dir_all(p)?;
        }
        let tmp_path = PathBuf::from(format!("{}.tmp", final_path.display()));
        let file = File::create(&tmp_path)
            .with_context(|| format!("create {:?}", tmp_path))?;
        let bw = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let encoder = zstd::stream::write::Encoder::new(bw, 3)?;
        Ok(Self {
            encoder,
            hasher: Sha256::new(),
            seen_fp: HashSet::new(),
            kept_rows: 0,
            kept_tokens: 0,
            rejections: BTreeMap::new(),
            length_buckets: BTreeMap::new(),
            length_bucket_tokens: BTreeMap::new(),
            tmp_path,
            final_path: final_path.to_path_buf(),
        })
    }

    fn reject(&mut self, reason: &str) {
        *self.rejections.entry(reason.to_string()).or_insert(0) += 1;
    }

    fn record_kept(&mut self, token_count: u64) {
        self.kept_rows += 1;
        self.kept_tokens += token_count;
        let lb = token_length_bucket(token_count);
        *self.length_buckets.entry(lb.to_string()).or_insert(0) += 1;
        *self.length_bucket_tokens.entry(lb.to_string()).or_insert(0) += token_count;
    }

    fn try_emit(
        &mut self,
        job: &ShardJob,
        decontam: &DecontamIndex,
        text: &str,
        title: Option<&str>,
        source_id: &str,
        lang: &str,
        license: &str,
        is_code: bool,
    ) -> Result<bool> {
        let trimmed = text.trim();
        if let Some(reason) = check_text_quality(trimmed, is_code) {
            self.reject(reason);
            return Ok(false);
        }
        if job.domain == "code_comp" {
            if let Some(reason) = check_cot_loop(trimmed, job.cot_loop_global_threshold) {
                self.reject(reason);
                return Ok(false);
            }
        }
        let fp = text_fingerprint_128(trimmed);
        if !self.seen_fp.insert(fp) {
            self.reject("within_shard_duplicate");
            return Ok(false);
        }
        let Some(token_count) = encode_v3_token_count(trimmed) else {
            self.reject("tokenize_error");
            return Ok(false);
        };
        if token_count < job.min_tokens {
            self.reject("below_min_tokens");
            return Ok(false);
        }
        if token_count > job.max_tokens {
            self.reject("above_max_tokens");
            return Ok(false);
        }
        if decontam.is_contaminated(trimmed, title) {
            self.reject("benchmark_13gram_overlap");
            return Ok(false);
        }

        let rec = json!({
            "text": trimmed,
            "token_count": token_count as u64,
            "text_id": format!("{fp:032x}"),
            "stage": job.stage,
            "domain": job.domain,
            "component_id": job.component_id,
            "language": lang,
            "source": format!("{}:{}", job.repo, job.adapter),
            "source_revision": job.revision,
            "upstream_shard": job.upstream_path,
            "source_id": source_id,
            "license": license,
        });
        let mut line = serde_json::to_vec(&rec)?;
        line.push(b'\n');
        self.encoder.write_all(&line)?;
        self.hasher.update(&line);
        self.record_kept(token_count as u64);
        Ok(true)
    }

    fn finish(self) -> Result<FinishedWriter> {
        let mut bw = self.encoder.finish()?;
        bw.flush()?;
        drop(bw);
        fs::rename(&self.tmp_path, &self.final_path)?;
        let sha256 = format!("{:x}", self.hasher.finalize());
        Ok(FinishedWriter {
            kept_rows: self.kept_rows,
            kept_tokens: self.kept_tokens,
            rejections: self.rejections,
            length_buckets: self.length_buckets,
            length_bucket_tokens: self.length_bucket_tokens,
            sha256,
        })
    }
}

fn process_stackv2_gz(job: &ShardJob, decontam: &DecontamIndex) -> Result<ShardStats> {
    let t0 = Instant::now();
    let f = File::open(&job.input_path)
        .with_context(|| format!("open {:?}", job.input_path))?;
    let gz = MultiGzDecoder::new(BufReader::with_capacity(2 * 1024 * 1024, f));
    let reader = BufReader::with_capacity(2 * 1024 * 1024, gz);

    const NON_CODE: &[&str] = &[
        "Markdown",
        "TeX",
        "reStructuredText",
        "RMarkdown",
        "JSON",
        "YAML",
        "Text",
        "CSV",
        "Jupyter Notebook",
    ];

    let mut writer = RecordWriter::new(&job.output_zst)?;
    let mut input_rows = 0u64;

    for (idx, line_res) in reader.lines().enumerate() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => {
                writer.reject("io_or_utf8_error");
                continue;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        input_rows += 1;
        let obj: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => {
                writer.reject("json_parse_error");
                continue;
            }
        };
        let score = obj.get("int_score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if score < job.min_quality {
            writer.reject("low_score");
            continue;
        }
        let meta = obj.get("metadata").and_then(|v| v.as_object());
        let lang = meta
            .and_then(|m| m.get("language"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if lang.is_empty() || NON_CODE.contains(&lang) {
            writer.reject("non_code_language");
            continue;
        }
        if meta.and_then(|m| m.get("is_vendor")).and_then(|v| v.as_bool()).unwrap_or(false)
            || meta.and_then(|m| m.get("is_generated")).and_then(|v| v.as_bool()).unwrap_or(false)
        {
            writer.reject("vendor_or_generated");
            continue;
        }
        let text = match obj.get("text").and_then(|v| v.as_str()) {
            Some(t) => t,
            None => {
                writer.reject("missing_text");
                continue;
            }
        };
        let sid = obj
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("{}:{}", job.upstream_path, idx));
        let lic = meta
            .and_then(|m| m.get("license"))
            .and_then(|v| v.as_str())
            .unwrap_or(&job.license);
        writer.try_emit(job, decontam, text, None, &sid, lang, lic, true)?;
    }

    let fin = writer.finish()?;
    Ok(ShardStats {
        component_id: job.component_id.clone(),
        stage: job.stage.clone(),
        domain: job.domain.clone(),
        adapter: job.adapter.clone(),
        upstream_path: job.upstream_path.clone(),
        output_zst: job.output_zst.display().to_string(),
        output_sha256: fin.sha256,
        input_rows,
        kept_rows: fin.kept_rows,
        kept_tokens: fin.kept_tokens,
        hydrated_rows: 0,
        rejections: fin.rejections,
        length_buckets: fin.length_buckets,
        length_bucket_tokens: fin.length_bucket_tokens,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn process_parquet(job: &ShardJob, decontam: &DecontamIndex) -> Result<ShardStats> {
    let t0 = Instant::now();
    let f = File::open(&job.input_path)
        .with_context(|| format!("open {:?}", job.input_path))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(f)?
        .with_batch_size(1024);
    let reader = builder.build()?;

    let mut writer = RecordWriter::new(&job.output_zst)?;
    let mut input_rows = 0u64;
    let mut hydrated_rows = 0u64;

    for batch_res in reader {
        let batch = batch_res?;
        let n = batch.num_rows();
        let schema = batch.schema();
        let col_by_name = |name: &str| -> Option<&Arc<dyn Array>> {
            schema.index_of(name).ok().map(|i| batch.column(i))
        };

        match job.adapter.as_str() {
            "ultradata_l2" => {
                let c_content = col_by_name("content");
                let c_uuid = col_by_name("uuid");
                let c_cat = col_by_name("category");
                let c_qual = col_by_name("quality_score");
                let c_rel = col_by_name("algo_rel_score");
                for i in 0..n {
                    input_rows += 1;
                    if get_str(c_cat, i) == Some("EXCLUDE") {
                        writer.reject("upstream_exclude");
                        continue;
                    }
                    let q = get_f64(c_qual, i).unwrap_or(-1.0);
                    let r = get_f64(c_rel, i).unwrap_or(-1.0);
                    if !q.is_finite() || !r.is_finite() || q < job.min_quality || q > 10.0 || !(0.0..=1.0).contains(&r) {
                        writer.reject("upstream_quality_gate");
                        continue;
                    }
                    let Some(text) = get_str(c_content, i) else {
                        writer.reject("missing_content");
                        continue;
                    };
                    let sid = get_str(c_uuid, i).unwrap_or("");
                    writer.try_emit(job, decontam, text, None, sid, &job.lang, &job.license, true)?;
                }
            }
            "ultradata_l3" => {
                let c_full = col_by_name("full_content");
                let c_content = col_by_name("content");
                let c_uuid = col_by_name("uuid");
                for i in 0..n {
                    input_rows += 1;
                    let text = get_str(c_full, i)
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| get_str(c_content, i));
                    let Some(text) = text else {
                        writer.reject("missing_content");
                        continue;
                    };
                    if job.lang == "py" && has_cpp_leak(text) {
                        writer.reject("cpp_leak");
                        continue;
                    }
                    let sid = get_str(c_uuid, i).unwrap_or("");
                    writer.try_emit(job, decontam, text, None, sid, &job.lang, &job.license, true)?;
                }
            }
            "ultradata_l3_unittest_trace" => {
                let c_full = col_by_name("full_content");
                let c_content = col_by_name("content");
                let c_uuid = col_by_name("uuid");
                for i in 0..n {
                    input_rows += 1;
                    let text = get_str(c_full, i)
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| get_str(c_content, i));
                    let Some(text) = text else {
                        writer.reject("missing_content");
                        continue;
                    };
                    if has_cpp_leak(text) {
                        writer.reject("cpp_leak");
                        continue;
                    }
                    if !has_py_exec_or_test_signal(text) {
                        writer.reject("no_exec_or_test_signal");
                        continue;
                    }
                    let sid = get_str(c_uuid, i).unwrap_or("");
                    writer.try_emit(job, decontam, text, None, sid, "py", &job.license, true)?;
                }
            }
            "finemath" => {
                let c_text = col_by_name("text");
                let c_score = col_by_name("int_score");
                let c_lang = col_by_name("language");
                let c_url = col_by_name("url");
                for i in 0..n {
                    input_rows += 1;
                    let score = get_f64(c_score, i).unwrap_or(0.0);
                    if score < job.min_quality {
                        writer.reject("low_score");
                        continue;
                    }
                    if let Some(lang) = get_str(c_lang, i) {
                        if !lang.is_empty() && lang != "en" {
                            writer.reject("wrong_language");
                            continue;
                        }
                    }
                    let Some(text) = get_str(c_text, i) else {
                        writer.reject("missing_text");
                        continue;
                    };
                    let sid = get_str(c_url, i).unwrap_or("");
                    writer.try_emit(job, decontam, text, None, sid, "en", &job.license, false)?;
                }
            }
            "megamath" => {
                let c_text = col_by_name("text");
                let c_lang = col_by_name("lang");
                let c_url = col_by_name("url");
                let py_only = job.lang == "py";
                for i in 0..n {
                    input_rows += 1;
                    if let Some(lang) = get_str(c_lang, i) {
                        if !lang.is_empty() && lang != "en" && (!py_only || lang != "python") {
                            writer.reject("wrong_language");
                            continue;
                        }
                    }
                    let Some(text) = get_str(c_text, i) else {
                        writer.reject("missing_text");
                        continue;
                    };
                    if py_only {
                        if has_cpp_leak(text) {
                            writer.reject("cpp_leak");
                            continue;
                        }
                        if !text.contains("def ") && !text.contains("import ") && !text.contains("print(") {
                            writer.reject("non_python_megamath");
                            continue;
                        }
                    }
                    let sid = get_str(c_url, i).unwrap_or("");
                    writer.try_emit(
                        job,
                        decontam,
                        text,
                        None,
                        sid,
                        if py_only { "py" } else { "en" },
                        &job.license,
                        py_only,
                    )?;
                }
            }
            "opencodereasoning" => {
                let c_id = col_by_name("id");
                let c_in = col_by_name("input");
                let c_out = col_by_name("output");
                let c_sol = col_by_name("solution");
                let c_lic = col_by_name("license");
                for i in 0..n {
                    input_rows += 1;
                    let Some(inp) = get_str(c_in, i).filter(|s| !s.trim().is_empty()) else {
                        writer.reject("missing_input");
                        continue;
                    };
                    if is_placeholder_problem(inp) {
                        writer.reject("placeholder_question");
                        continue;
                    }
                    let sid = get_str(c_id, i).unwrap_or("");
                    let lic = get_str(c_lic, i).filter(|s| !s.is_empty()).unwrap_or(&job.license);
                    let mut emitted = false;
                    let clean_out_opt = get_str(c_out, i)
                        .filter(|s| !s.trim().is_empty())
                        .map(strip_think_tags)
                        .filter(|s| !s.trim().is_empty());
                    if let Some(clean_out) = clean_out_opt {
                        let full = format!("### Problem\n{}\n\n{}", inp.trim(), clean_out);
                        if job.lang == "py" && has_cpp_leak(&full) {
                            writer.reject("cpp_leak");
                            continue;
                        }
                        // Check token budget before emitting; if reasoning trace > max_tokens, fall back to clean Problem + Solution
                        let len = encode_v3_token_count(full.as_str()).unwrap_or(usize::MAX);
                        if len <= job.max_tokens {
                            emitted = writer.try_emit(job, decontam, &full, None, sid, "py", lic, true)?;
                        } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                            let compact = format!("### Problem\n{}\n\n### Solution\n```python\n{}\n```", inp.trim(), sol.trim());
                            if job.lang == "py" && has_cpp_leak(&compact) {
                                writer.reject("cpp_leak");
                                continue;
                            }
                            emitted = writer.try_emit(job, decontam, &compact, None, sid, "py", lic, true)?;
                        } else {
                            writer.reject("above_max_tokens");
                        }
                    } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                        let compact = format!("### Problem\n{}\n\n### Solution\n```python\n{}\n```", inp.trim(), sol.trim());
                        if job.lang == "py" && has_cpp_leak(&compact) {
                            writer.reject("cpp_leak");
                            continue;
                        }
                        emitted = writer.try_emit(job, decontam, &compact, None, sid, "py", lic, true)?;
                    } else {
                        writer.reject("missing_output");
                    }
                    let _ = emitted;
                }
            }
            "opencodereasoning_2" => {
                let c_id = col_by_name("id");
                let c_q = col_by_name("question");
                let c_ds = col_by_name("dataset");
                let c_sp = col_by_name("split");
                let c_ix = col_by_name("index");
                let c_r1 = col_by_name("r1_generation");
                let c_sol = col_by_name("solution");
                let c_judge = col_by_name("judgement");
                let c_lic = col_by_name("license");
                let qbank = OCR_QUESTIONS.get();
                for i in 0..n {
                    input_rows += 1;
                    if let Some(j) = get_str(c_judge, i) {
                        let jl = j.to_ascii_lowercase();
                        if jl.contains("wrong") || jl.contains("incorrect") || jl.contains("fail") {
                            writer.reject("failed_judgement");
                            continue;
                        }
                    }
                    let raw_q = get_str(c_q, i).map(str::trim).filter(|s| !s.is_empty());
                    let q_owned: String;
                    let mut was_hydrated = false;
                    let q: &str = match raw_q {
                        Some(s) if !is_placeholder_problem(s) => s,
                        other => {
                            let looked_up = qbank.and_then(|bank| {
                                let ds = get_str(c_ds, i)?.to_string();
                                let sp = get_str(c_sp, i)?.to_string();
                                let ix = get_str_or_int(c_ix, i)?;
                                bank.get(&(ds, sp, ix)).cloned()
                            });
                            if let Some(hq) = looked_up {
                                q_owned = hq;
                                was_hydrated = true;
                                q_owned.as_str()
                            } else {
                                if other.is_none() {
                                    writer.reject("missing_question");
                                } else {
                                    writer.reject("placeholder_question");
                                }
                                continue;
                            }
                        }
                    };
                    let sid = get_str(c_id, i).unwrap_or("");
                    let lic = get_str(c_lic, i).filter(|s| !s.is_empty()).unwrap_or(&job.license);
                    let mut emitted = false;
                    let clean_r1_opt = get_str(c_r1, i)
                        .filter(|s| !s.trim().is_empty())
                        .map(strip_think_tags)
                        .filter(|s| !s.trim().is_empty());
                    let out_lang = if job.lang == "py" { "py" } else { "multi" };
                    if let Some(clean_r1) = clean_r1_opt {
                        let full = format!("### Problem\n{}\n\n{}", q.trim(), clean_r1);
                        if job.lang == "py" && has_cpp_leak(&full) {
                            writer.reject("cpp_leak");
                            continue;
                        }
                        let len = encode_v3_token_count(full.as_str()).unwrap_or(usize::MAX);
                        if len <= job.max_tokens {
                            emitted = writer.try_emit(job, decontam, &full, None, sid, out_lang, lic, true)?;
                        } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                            let compact = format!("### Problem\n{}\n\n### Solution\n{}", q.trim(), sol.trim());
                            if job.lang == "py" && has_cpp_leak(&compact) {
                                writer.reject("cpp_leak");
                                continue;
                            }
                            emitted = writer.try_emit(job, decontam, &compact, None, sid, out_lang, lic, true)?;
                        } else {
                            writer.reject("above_max_tokens");
                        }
                    } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                        let compact = format!("### Problem\n{}\n\n### Solution\n{}", q.trim(), sol.trim());
                        if job.lang == "py" && has_cpp_leak(&compact) {
                            writer.reject("cpp_leak");
                            continue;
                        }
                        emitted = writer.try_emit(job, decontam, &compact, None, sid, out_lang, lic, true)?;
                    } else {
                        writer.reject("missing_solution");
                    }
                    if emitted && was_hydrated {
                        hydrated_rows += 1;
                    }
                }
            }
            "rstar_coder" => {
                let c_qid = col_by_name("question_id");
                let c_q = col_by_name("question");
                let c_starter = col_by_name("starter_code");
                let c_resp = col_by_name("response");
                let c_code = col_by_name("code");
                let c_passed = col_by_name("is_passed");
                for i in 0..n {
                    input_rows += 1;
                    if c_passed.is_some() && get_bool(c_passed, i) != Some(true) {
                        writer.reject("failed_verification");
                        continue;
                    }
                    let Some(q) = get_str(c_q, i).filter(|s| !s.trim().is_empty()) else {
                        writer.reject("missing_question");
                        continue;
                    };
                    if is_placeholder_problem(q) {
                        writer.reject("placeholder_question");
                        continue;
                    }
                    let starter = get_str(c_starter, i).filter(|s| !s.trim().is_empty());
                    let resp = get_str(c_resp, i).filter(|s| !s.trim().is_empty());
                    let code = get_str(c_code, i).filter(|s| !s.trim().is_empty());
                    let (lang, fence) = detect_rstar_lang(code, starter, resp);
                    let sid_owned: String;
                    let sid: &str = match get_str(c_qid, i).filter(|s| !s.trim().is_empty()) {
                        Some(s) => s,
                        None => {
                            sid_owned = format!("{}:{}", job.upstream_path, input_rows);
                            sid_owned.as_str()
                        }
                    };
                    let header = match starter {
                        Some(sc) => format!(
                            "### Problem\n{}\n\n### Starter Code\n```{fence}\n{}\n```",
                            q.trim(),
                            sc.trim()
                        ),
                        None => format!("### Problem\n{}", q.trim()),
                    };
                    let compact_opt = code.map(|c| {
                        format!("{header}\n\n### Solution\n```{fence}\n{}\n```", c.trim())
                    });
                    let clean_r_opt = resp
                        .map(strip_think_tags)
                        .filter(|s| !s.trim().is_empty());
                    if let Some(clean_r) = clean_r_opt {
                        let full = if clean_r.starts_with("### Analysis\n")
                            && !clean_r.contains("\n\n### Solution\n")
                        {
                            if let Some(c) = code {
                                format!(
                                    "{header}\n\n{clean_r}\n\n### Solution\n```{fence}\n{}\n```",
                                    c.trim()
                                )
                            } else {
                                format!("{header}\n\n{clean_r}")
                            }
                        } else {
                            format!("{header}\n\n{clean_r}")
                        };
                        let len = encode_v3_token_count(full.as_str()).unwrap_or(usize::MAX);
                        if len <= job.max_tokens {
                            writer.try_emit(job, decontam, &full, None, sid, lang, &job.license, true)?;
                        } else if let Some(ref compact) = compact_opt {
                            writer.try_emit(job, decontam, compact, None, sid, lang, &job.license, true)?;
                        } else {
                            writer.reject("above_max_tokens");
                        }
                    } else if let Some(ref compact) = compact_opt {
                        writer.try_emit(job, decontam, compact, None, sid, lang, &job.license, true)?;
                    } else {
                        writer.reject("missing_output");
                    }
                }
            }
            "ultradata_math_l3" => {
                let c_content = col_by_name("content").or_else(|| col_by_name("text"));
                let c_uid = col_by_name("uid").or_else(|| col_by_name("id"));
                let lang = if job.lang.is_empty() { "en" } else { job.lang.as_str() };
                for i in 0..n {
                    input_rows += 1;
                    let Some(text) = get_str(c_content, i).filter(|s| !s.trim().is_empty()) else {
                        writer.reject("missing_content");
                        continue;
                    };
                    let sid_owned: String;
                    let sid: &str = match get_str(c_uid, i).filter(|s| !s.trim().is_empty()) {
                        Some(s) => s,
                        None => {
                            sid_owned = format!("{}:{}", job.upstream_path, input_rows);
                            sid_owned.as_str()
                        }
                    };
                    writer.try_emit(job, decontam, text, None, sid, lang, &job.license, false)?;
                }
            }
            "codeforces_cots" => {
                let c_id = col_by_name("id");
                let c_title = col_by_name("title");
                let c_prob = col_by_name("problem");
                let c_desc = col_by_name("description");
                let c_ed = col_by_name("editorial");
                let c_gen = col_by_name("generation");
                let c_fin = col_by_name("finish_reason");
                for i in 0..n {
                    input_rows += 1;
                    if let Some(fin) = get_str(c_fin, i) {
                        if !fin.is_empty() && fin != "stop" {
                            writer.reject("incomplete_generation");
                            continue;
                        }
                    }
                    let title = get_str(c_title, i);
                    let stmt = get_str(c_prob, i)
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| get_str(c_desc, i).filter(|s| !s.trim().is_empty()));
                    let Some(stmt) = stmt else {
                        writer.reject("missing_statement");
                        continue;
                    };
                    if is_placeholder_problem(stmt) {
                        writer.reject("placeholder_question");
                        continue;
                    }
                    let sid = get_str(c_id, i).unwrap_or("");
                    let header = match title.filter(|t| !t.trim().is_empty()) {
                        Some(t) => format!("### Problem: {}\n{}", t.trim(), stmt.trim()),
                        None => format!("### Problem\n{}", stmt.trim()),
                    };
                    let editorial = get_str(c_ed, i).filter(|s| !s.trim().is_empty());
                    let generation = get_str(c_gen, i).filter(|s| !s.trim().is_empty());
                    let clean_gen_opt = generation
                        .map(strip_think_tags)
                        .filter(|s| !s.trim().is_empty());
                    let mut chosen: Option<String> = None;
                    if let Some(ref clean_gen) = clean_gen_opt {
                        let cand = match editorial {
                            Some(ed) => format!("{header}\n\n### Editorial\n{}\n\n{clean_gen}", ed.trim()),
                            None => format!("{header}\n\n{clean_gen}"),
                        };
                        if encode_v3_token_count(cand.as_str()).unwrap_or(usize::MAX) <= job.max_tokens {
                            chosen = Some(cand);
                        } else {
                            let cand2 = format!("{header}\n\n{clean_gen}");
                            if encode_v3_token_count(cand2.as_str()).unwrap_or(usize::MAX) <= job.max_tokens {
                                chosen = Some(cand2);
                            }
                        }
                    }
                    if chosen.is_none() {
                        if let Some(ed) = editorial {
                            let cand3 = format!("{header}\n\n### Editorial\n{}", ed.trim());
                            if encode_v3_token_count(cand3.as_str()).unwrap_or(usize::MAX) <= job.max_tokens {
                                chosen = Some(cand3);
                            }
                        }
                    }
                    match chosen {
                        Some(text) => {
                            writer.try_emit(job, decontam, &text, title, sid, "multi", &job.license, true)?;
                        }
                        None => {
                            if clean_gen_opt.is_none() && editorial.is_none() {
                                writer.reject("missing_output");
                            } else {
                                writer.reject("above_max_tokens");
                            }
                        }
                    }
                }
            }
            "kodcode_v1" => {
                let c_id = col_by_name("question_id");
                let c_q = col_by_name("question");
                let c_sol = col_by_name("solution");
                let c_test = col_by_name("test");
                let c_pass = col_by_name("gpt_pass_percentage");
                let c_filter = col_by_name("filter_reason");
                for i in 0..n {
                    input_rows += 1;
                    if let Some(fr) = get_str(c_filter, i) {
                        if !fr.trim().is_empty() && fr != "None" {
                            writer.reject("upstream_filtered");
                            continue;
                        }
                    }
                    if let Some(p) = get_f64(c_pass, i) {
                        if p <= 0.0 {
                            writer.reject("zero_pass_rate");
                            continue;
                        }
                    }
                    let (Some(q), Some(sol)) = (
                        get_str(c_q, i).filter(|s| !s.trim().is_empty()),
                        get_str(c_sol, i).filter(|s| !s.trim().is_empty()),
                    ) else {
                        writer.reject("missing_q_or_sol");
                        continue;
                    };
                    if is_placeholder_problem(q) {
                        writer.reject("placeholder_question");
                        continue;
                    }
                    let sid = get_str(c_id, i).unwrap_or("");
                    let text = match get_str(c_test, i).filter(|s| !s.trim().is_empty()) {
                        Some(t) => format!("### Problem\n{}\n\n### Solution\n```python\n{}\n```\n\n### Unit Tests\n```python\n{}\n```", q.trim(), sol.trim(), t.trim()),
                        None => format!("### Problem\n{}\n\n### Solution\n```python\n{}\n```", q.trim(), sol.trim()),
                    };
                    writer.try_emit(job, decontam, &text, None, sid, "py", &job.license, true)?;
                }
            }
            "fineweb_en" => {
                let c_text = col_by_name("text");
                let c_id = col_by_name("id");
                let c_meta = col_by_name("metadata")
                    .and_then(|a| a.as_any().downcast_ref::<StructArray>());
                let m_score = c_meta.and_then(|s| s.column_by_name("int_score"));
                let m_lang = c_meta.and_then(|s| s.column_by_name("language"));
                for i in 0..n {
                    input_rows += 1;
                    if let Some(sc) = get_i64(m_score, i) {
                        if (sc as f64) < job.min_quality {
                            writer.reject("low_score");
                            continue;
                        }
                    }
                    if let Some(lang) = get_str(m_lang, i) {
                        if !lang.is_empty() && lang != "en" {
                            writer.reject("wrong_language");
                            continue;
                        }
                    }
                    let Some(text) = get_str(c_text, i) else {
                        writer.reject("missing_text");
                        continue;
                    };
                    let sid = get_str(c_id, i).unwrap_or("");
                    writer.try_emit(job, decontam, text, None, sid, "en", &job.license, false)?;
                }
            }
            "kodcode_4o" => {
                let c_id = col_by_name("question_id");
                let c_q = col_by_name("question");
                let c_sol = col_by_name("4o_solution").or_else(|| col_by_name("solution"));
                let c_test = col_by_name("test_code");
                let c_corr = col_by_name("4o_correctness");
                for i in 0..n {
                    input_rows += 1;
                    // Strict UTF-8 string "True" check
                    if get_str(c_corr, i) != Some("True") {
                        writer.reject("not_4o_correct");
                        continue;
                    }
                    let (Some(q), Some(sol)) = (
                        get_str(c_q, i).filter(|s| !s.trim().is_empty()),
                        get_str(c_sol, i).filter(|s| !s.trim().is_empty()),
                    ) else {
                        writer.reject("missing_q_or_sol");
                        continue;
                    };
                    if is_placeholder_problem(q) {
                        writer.reject("placeholder_question");
                        continue;
                    }
                    let sid = get_str(c_id, i).unwrap_or("");
                    let text = match get_str(c_test, i).filter(|s| !s.trim().is_empty()) {
                        Some(t) => format!(
                            "### Problem\n{}\n\n### Solution\n```python\n{}\n```\n\n### Unit Tests\n```python\n{}\n```",
                            q.trim(),
                            sol.trim(),
                            t.trim()
                        ),
                        None => format!(
                            "### Problem\n{}\n\n### Solution\n```python\n{}\n```",
                            q.trim(),
                            sol.trim()
                        ),
                    };
                    writer.try_emit(job, decontam, &text, None, sid, "py", &job.license, true)?;
                }
            }
            "numinamath_valid" => {
                let c_prob = col_by_name("problem");
                let c_sol = col_by_name("solution");
                let c_pv = col_by_name("problem_is_valid");
                let c_sv = col_by_name("solution_is_valid");
                let c_src = col_by_name("source");
                for i in 0..n {
                    input_rows += 1;
                    // Strict UTF-8 string "Yes" validation!
                    if get_str(c_pv, i) != Some("Yes") || get_str(c_sv, i) != Some("Yes") {
                        writer.reject("invalid_numinamath");
                        continue;
                    }
                    let (Some(prob), Some(sol)) = (
                        get_str(c_prob, i).filter(|s| !s.trim().is_empty()),
                        get_str(c_sol, i).filter(|s| !s.trim().is_empty()),
                    ) else {
                        writer.reject("missing_prob_or_sol");
                        continue;
                    };
                    let sid = format!("{}:{}", get_str(c_src, i).unwrap_or("numina"), input_rows);
                    let text = format!("### Problem\n{}\n\n### Solution\n{}", prob.trim(), sol.trim());
                    writer.try_emit(job, decontam, &text, None, &sid, "en", &job.license, false)?;
                }
            }
            "fineweb_zh" => {
                let c_text = col_by_name("text");
                for i in 0..n {
                    input_rows += 1;
                    let Some(text) = get_str(c_text, i) else {
                        writer.reject("missing_text");
                        continue;
                    };
                    let sid = format!("{}:{}", job.upstream_path, input_rows);
                    writer.try_emit(job, decontam, text, None, &sid, "zh", &job.license, false)?;
                }
            }
            other => bail!("Unknown adapter: {other}"),
        }
    }

    let fin = writer.finish()?;
    Ok(ShardStats {
        component_id: job.component_id.clone(),
        stage: job.stage.clone(),
        domain: job.domain.clone(),
        adapter: job.adapter.clone(),
        upstream_path: job.upstream_path.clone(),
        output_zst: job.output_zst.display().to_string(),
        output_sha256: fin.sha256,
        input_rows,
        kept_rows: fin.kept_rows,
        kept_tokens: fin.kept_tokens,
        hydrated_rows,
        rejections: fin.rejections,
        length_buckets: fin.length_buckets,
        length_bucket_tokens: fin.length_bucket_tokens,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn process_commitpackft_jsonl(job: &ShardJob, decontam: &DecontamIndex) -> Result<ShardStats> {
    let t0 = Instant::now();
    let f = File::open(&job.input_path)
        .with_context(|| format!("open {:?}", job.input_path))?;
    let reader = BufReader::with_capacity(4 * 1024 * 1024, f);
    let mut writer = RecordWriter::new(&job.output_zst)?;
    let mut input_rows = 0u64;

    for line_res in reader.lines() {
        let ln = line_res?;
        if ln.trim().is_empty() {
            continue;
        }
        input_rows += 1;
        let Ok(v) = serde_json::from_str::<Value>(&ln) else {
            writer.reject("bad_json");
            continue;
        };
        let old_c = v.get("old_contents").and_then(|x| x.as_str()).unwrap_or("").trim();
        let new_c = v.get("new_contents").and_then(|x| x.as_str()).unwrap_or("").trim();
        let subj = v.get("subject").and_then(|x| x.as_str()).unwrap_or("").trim();
        let fname = v.get("new_file").and_then(|x| x.as_str()).unwrap_or("module.py");
        let commit = v.get("commit").and_then(|x| x.as_str()).unwrap_or("");
        let lic = v.get("license").and_then(|x| x.as_str()).unwrap_or(&job.license);
        if old_c.len() < 80 || new_c.len() < 80 || old_c == new_c || subj.len() < 6 {
            writer.reject("trivial_commit");
            continue;
        }
        let text = format!(
            "### File: {fname}\n### Change Request\n{subj}\n\n### Before\n```python\n{old_c}\n```\n\n### After\n```python\n{new_c}\n```"
        );
        let sid = if commit.is_empty() {
            format!("cpft:{input_rows}")
        } else {
            commit.to_string()
        };
        writer.try_emit(job, decontam, &text, None, &sid, "py", lic, true)?;
    }

    let fin = writer.finish()?;
    Ok(ShardStats {
        component_id: job.component_id.clone(),
        stage: job.stage.clone(),
        domain: job.domain.clone(),
        adapter: job.adapter.clone(),
        upstream_path: job.upstream_path.clone(),
        output_zst: job.output_zst.display().to_string(),
        output_sha256: fin.sha256,
        input_rows,
        kept_rows: fin.kept_rows,
        kept_tokens: fin.kept_tokens,
        hydrated_rows: 0,
        rejections: fin.rejections,
        length_buckets: fin.length_buckets,
        length_bucket_tokens: fin.length_bucket_tokens,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub fn run_batch(jobs: &[ShardJob], decontam: &DecontamIndex) -> Result<Vec<ShardStats>> {
    let results: Vec<Result<ShardStats>> = jobs
        .par_iter()
        .map(|job| {
            let stats = match job.adapter.as_str() {
                "stackv2_edu" => process_stackv2_gz(job, decontam)?,
                "commitpackft_py" => process_commitpackft_jsonl(job, decontam)?,
                _ => process_parquet(job, decontam)?,
            };
            if let Some(p) = job.stats_json.parent() {
                fs::create_dir_all(p)?;
            }
            let tmp = PathBuf::from(format!("{}.tmp", job.stats_json.display()));
            fs::write(&tmp, serde_json::to_vec_pretty(&stats)?)?;
            fs::rename(&tmp, &job.stats_json)?;
            eprintln!(
                "[processed] {} | {} -> rows={} tokens={:.2}M ({:.1}s)",
                job.component_id,
                job.upstream_path,
                stats.kept_rows,
                stats.kept_tokens as f64 / 1e6,
                stats.elapsed_secs
            );
            Ok(stats)
        })
        .collect();

    let mut out = Vec::with_capacity(results.len());
    for r in results {
        out.push(r?);
    }
    Ok(out)
}

#[derive(Debug, Deserialize)]
struct QuestionRow {
    dataset: String,
    split: String,
    index: String,
    question: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct CleanRecord {
    text: String,
    token_count: u64,
    text_id: String,
    stage: String,
    domain: String,
    component_id: String,
    language: String,
    source: String,
    source_revision: String,
    upstream_shard: String,
    source_id: String,
    license: String,
}

#[derive(Debug, Serialize)]
pub struct HydrateSummary {
    pub shards: usize,
    pub input_rows: u64,
    pub kept_rows: u64,
    pub kept_tokens: u64,
    pub fallback_to_solution: u64,
    pub rejections: BTreeMap<String, u64>,
    pub length_buckets: BTreeMap<String, u64>,
    pub length_bucket_tokens: BTreeMap<String, u64>,
    pub elapsed_secs: f64,
}

fn load_question_bank(path: &Path) -> Result<HashMap<(String, String, String), String>> {
    let f = File::open(path).with_context(|| format!("open questions {:?}", path))?;
    let br = BufReader::with_capacity(4 * 1024 * 1024, f);
    let mut map = HashMap::new();
    for line in br.lines() {
        let ln = line?;
        if ln.trim().is_empty() {
            continue;
        }
        let row: QuestionRow = serde_json::from_str(&ln)?;
        if !is_placeholder_problem(&row.question) {
            map.insert((row.dataset, row.split, row.index), row.question.trim().to_string());
        }
    }
    Ok(map)
}

fn load_index_map(path: &Path) -> Result<HashMap<String, (String, String, String)>> {
    let f = File::open(path).with_context(|| format!("open index map {:?}", path))?;
    let br = BufReader::with_capacity(4 * 1024 * 1024, f);
    let mut map = HashMap::new();
    for line in br.lines() {
        let ln = line?;
        if ln.is_empty() {
            continue;
        }
        let mut it = ln.split('\t');
        let (Some(id), Some(ds), Some(sp), Some(ix)) = (it.next(), it.next(), it.next(), it.next()) else {
            continue;
        };
        map.insert(id.to_string(), (ds.to_string(), sp.to_string(), ix.to_string()));
    }
    Ok(map)
}

fn extract_problem_section(after_header: &str) -> &str {
    let mut end = after_header.len();
    for marker in ["\n\n### Analysis\n", "\n\n### Solution\n", "\n\n### Editorial\n", "\n\n### Unit Tests\n"] {
        if let Some(pos) = after_header.find(marker) {
            end = end.min(pos);
        }
    }
    after_header[..end].trim()
}

fn build_hydrated_candidates(body: &str, question: &str) -> (String, Option<String>) {
    let q = question.trim();
    let full = format!("### Problem\n{q}\n\n{body}");
    let fallback = if body.starts_with("### Analysis\n") {
        body.find("\n\n### Solution\n")
            .map(|pos| format!("### Problem\n{q}\n\n{}", &body[pos + 2..]))
    } else {
        None
    };
    (full, fallback)
}

fn load_exclude_ids(path: Option<&Path>) -> Result<HashSet<String>> {
    let mut set = HashSet::new();
    let Some(p) = path else {
        return Ok(set);
    };
    let f = File::open(p).with_context(|| format!("open exclude ids {:?}", p))?;
    for line in BufReader::new(f).lines() {
        let ln = line?;
        let t = ln.trim();
        if !t.is_empty() {
            set.insert(t.to_string());
        }
    }
    Ok(set)
}

/// Hydrate existing cleaned `.jsonl.zst` OCR shards in parallel, re-checking quality,
/// exact `model_v3` token counts, `max_tokens` (with `### Analysis -> ### Solution` fallback),
/// within-shard dedup, and 13-gram holdout decontamination.
#[allow(clippy::too_many_arguments)]
pub fn run_hydrate_ocr(
    input_dir: &Path,
    output_dir: &Path,
    index_map_path: &Path,
    questions_path: &Path,
    decontam: &DecontamIndex,
    min_tokens: usize,
    max_tokens: usize,
    exclude_ids_path: Option<&Path>,
    cot_loop_global_threshold: Option<f64>,
) -> Result<HydrateSummary> {
    let t0 = Instant::now();
    let questions = load_question_bank(questions_path)?;
    let index_map = load_index_map(index_map_path)?;
    let exclude_ids = load_exclude_ids(exclude_ids_path)?;
    eprintln!(
        "[hydrate-ocr] loaded {} questions, {} index entries, {} excluded source_ids ({:.1}s)",
        questions.len(),
        index_map.len(),
        exclude_ids.len(),
        t0.elapsed().as_secs_f64()
    );

    fs::create_dir_all(output_dir)?;
    let mut zsts: Vec<PathBuf> = fs::read_dir(input_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".jsonl.zst"))
                .unwrap_or(false)
        })
        .collect();
    zsts.sort();
    if zsts.is_empty() {
        bail!("No .jsonl.zst shards found in {:?}", input_dir);
    }

    let per_shard: Vec<Result<(ShardStats, u64)>> = zsts
        .par_iter()
        .map(|in_path| {
            let st0 = Instant::now();
            let fname = in_path
                .file_name()
                .and_then(|n| n.to_str())
                .context("invalid filename")?;
            let stem = fname.strip_suffix(".jsonl.zst").unwrap_or(fname);
            let out_zst = output_dir.join(fname);
            let out_stats = output_dir.join(format!("{stem}.stats.json"));

            let mut writer = RecordWriter::new(&out_zst)?;
            let mut input_rows: u64 = 0;
            let mut fallback_used: u64 = 0;
            let mut hydrated_rows: u64 = 0;
            let mut meta_comp = String::new();
            let mut meta_stage = String::new();
            let mut meta_domain = String::new();
            let mut meta_adapter = String::from("opencodereasoning_2");
            let mut meta_upstream = String::new();

            let f = File::open(in_path).with_context(|| format!("open {:?}", in_path))?;
            let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(2 * 1024 * 1024, f))?;
            let reader = BufReader::with_capacity(2 * 1024 * 1024, dec);

            for line in reader.lines() {
                let ln = line?;
                if ln.is_empty() {
                    continue;
                }
                input_rows += 1;
                let mut rec: CleanRecord = serde_json::from_str(&ln)?;
                if meta_comp.is_empty() {
                    meta_comp = rec.component_id.clone();
                    meta_stage = rec.stage.clone();
                    meta_domain = rec.domain.clone();
                    if let Some((_, ad)) = rec.source.split_once(':') {
                        meta_adapter = ad.to_string();
                    }
                    meta_upstream = rec.upstream_shard.clone();
                }

                if exclude_ids.contains(&rec.source_id) {
                    writer.reject("cross_stage_excluded_id");
                    continue;
                }

                let (chosen_text, chosen_tokens, used_fb, was_hydrated) =
                    if let Some(body) = rec.text.strip_prefix(OCR_PLACEHOLDER_PREFIX) {
                        let Some(key) = index_map.get(&rec.source_id) else {
                            writer.reject("missing_index_map");
                            continue;
                        };
                        let Some(q) = questions.get(key) else {
                            writer.reject("missing_or_placeholder_question");
                            continue;
                        };
                        let (full, fallback) = build_hydrated_candidates(body, q);
                        let full_trim = full.trim();
                        let full_len = encode_v3_token_count(full_trim).unwrap_or(usize::MAX);
                        if full_len <= max_tokens {
                            (full_trim.to_string(), full_len, false, true)
                        } else if let Some(fb) = fallback {
                            let fb_trim = fb.trim();
                            let fb_len = encode_v3_token_count(fb_trim).unwrap_or(usize::MAX);
                            if fb_len <= max_tokens {
                                (fb_trim.to_string(), fb_len, true, true)
                            } else {
                                writer.reject("above_max_tokens");
                                continue;
                            }
                        } else {
                            writer.reject("above_max_tokens");
                            continue;
                        }
                    } else if let Some(rest) = rec.text.strip_prefix("### Problem\n") {
                        let prob = extract_problem_section(rest);
                        if is_placeholder_problem(prob) {
                            writer.reject("placeholder_question");
                            continue;
                        }
                        let trimmed = rec.text.trim();
                        let len = encode_v3_token_count(trimmed).unwrap_or(usize::MAX);
                        if len > max_tokens {
                            writer.reject("above_max_tokens");
                            continue;
                        }
                        (trimmed.to_string(), len, false, false)
                    } else {
                        let trimmed = rec.text.trim();
                        let len = encode_v3_token_count(trimmed).unwrap_or(usize::MAX);
                        if len > max_tokens {
                            writer.reject("above_max_tokens");
                            continue;
                        }
                        (trimmed.to_string(), len, false, false)
                    };

                if chosen_tokens < min_tokens {
                    writer.reject("below_min_tokens");
                    continue;
                }
                if let Some(reason) = check_text_quality(&chosen_text, true) {
                    writer.reject(reason);
                    continue;
                }
                if rec.domain == "code_comp" {
                    if let Some(reason) = check_cot_loop(&chosen_text, cot_loop_global_threshold) {
                        writer.reject(reason);
                        continue;
                    }
                }
                let fp = text_fingerprint_128(&chosen_text);
                if !writer.seen_fp.insert(fp) {
                    writer.reject("within_shard_duplicate");
                    continue;
                }
                if decontam.is_contaminated(&chosen_text, None) {
                    writer.reject("benchmark_13gram_overlap");
                    continue;
                }

                if used_fb {
                    fallback_used += 1;
                }
                if was_hydrated {
                    hydrated_rows += 1;
                }
                rec.text = chosen_text;
                rec.token_count = chosen_tokens as u64;
                rec.text_id = format!("{fp:032x}");
                let mut out_line = serde_json::to_vec(&rec)?;
                out_line.push(b'\n');
                writer.encoder.write_all(&out_line)?;
                writer.hasher.update(&out_line);
                writer.record_kept(chosen_tokens as u64);
            }

            let fin = writer.finish()?;
            let stats = ShardStats {
                component_id: meta_comp,
                stage: meta_stage,
                domain: meta_domain,
                adapter: meta_adapter,
                upstream_path: meta_upstream,
                output_zst: out_zst.display().to_string(),
                output_sha256: fin.sha256,
                input_rows,
                kept_rows: fin.kept_rows,
                kept_tokens: fin.kept_tokens,
                hydrated_rows,
                rejections: fin.rejections,
                length_buckets: fin.length_buckets,
                length_bucket_tokens: fin.length_bucket_tokens,
                elapsed_secs: st0.elapsed().as_secs_f64(),
            };
            let tmp = PathBuf::from(format!("{}.tmp", out_stats.display()));
            fs::write(&tmp, serde_json::to_vec_pretty(&stats)?)?;
            fs::rename(&tmp, &out_stats)?;
            Ok((stats, fallback_used))
        })
        .collect();

    let mut total_in = 0u64;
    let mut total_kept = 0u64;
    let mut total_toks = 0u64;
    let mut total_fb = 0u64;
    let mut total_rej: BTreeMap<String, u64> = BTreeMap::new();
    let mut total_lb: BTreeMap<String, u64> = BTreeMap::new();
    let mut total_lb_tok: BTreeMap<String, u64> = BTreeMap::new();
    for item in per_shard {
        let (st, fb) = item?;
        total_in += st.input_rows;
        total_kept += st.kept_rows;
        total_toks += st.kept_tokens;
        total_fb += fb;
        for (k, v) in st.rejections {
            *total_rej.entry(k).or_insert(0) += v;
        }
        for (k, v) in st.length_buckets {
            *total_lb.entry(k).or_insert(0) += v;
        }
        for (k, v) in st.length_bucket_tokens {
            *total_lb_tok.entry(k).or_insert(0) += v;
        }
    }
    Ok(HydrateSummary {
        shards: zsts.len(),
        input_rows: total_in,
        kept_rows: total_kept,
        kept_tokens: total_toks,
        fallback_to_solution: total_fb,
        rejections: total_rej,
        length_buckets: total_lb,
        length_bucket_tokens: total_lb_tok,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Export deduplicated 128-bit little-endian text fingerprints from an existing frozen Parquet
/// corpus (e.g., `pretrain_v3_wsd_stable_40b.parquet`) for cross-stage `exclude_fp128` filtering.
/// Projects only `text_id` (falling back to `text` hashed via `text_fingerprint_128`) and decodes
/// bounded waves of row groups in parallel with Rayon.
pub fn export_fp128_from_parquet(input: &Path, output: &Path) -> Result<u64> {
    let t0 = Instant::now();
    let probe = File::open(input).with_context(|| format!("open parquet {:?}", input))?;
    let probe_builder = ParquetRecordBatchReaderBuilder::try_new(probe)?;
    let num_row_groups = probe_builder.metadata().num_row_groups();
    let total_rows = probe_builder.metadata().file_metadata().num_rows().max(0) as usize;
    let root_fields = probe_builder.parquet_schema().root_schema().get_fields();
    let (col_idx, use_text_id) = if let Some(i) = root_fields.iter().position(|f| f.name() == "text_id") {
        (i, true)
    } else if let Some(i) = root_fields.iter().position(|f| f.name() == "text") {
        (i, false)
    } else {
        bail!("Parquet {:?} has neither 'text_id' nor 'text' column", input);
    };
    drop(probe_builder);

    let mut seen: HashSet<u128> = HashSet::with_capacity(total_rows);
    let wave = rayon::current_num_threads().max(1);
    let mut processed_rgs;
    for start in (0..num_row_groups).step_by(wave) {
        let end = (start + wave).min(num_row_groups);
        let rgs: Vec<usize> = (start..end).collect();
        let results: Vec<Result<Vec<u128>>> = rgs
            .into_par_iter()
            .map(|rg| {
                let f = File::open(input)?;
                let b = ParquetRecordBatchReaderBuilder::try_new(f)?;
                let mask = ProjectionMask::roots(b.parquet_schema(), [col_idx]);
                let reader = b
                    .with_projection(mask)
                    .with_row_groups(vec![rg])
                    .with_batch_size(65536)
                    .build()?;
                let mut out = Vec::new();
                for batch_res in reader {
                    let batch = batch_res?;
                    let col = batch.column(0);
                    for row in 0..batch.num_rows() {
                        let Some(s) = get_str(Some(col), row) else {
                            continue;
                        };
                        let fp = if use_text_id {
                            u128::from_str_radix(s.trim(), 16)
                                .with_context(|| format!("invalid text_id hex: {s}"))?
                        } else {
                            text_fingerprint_128(s.trim())
                        };
                        out.push(fp);
                    }
                }
                Ok(out)
            })
            .collect();
        for res in results {
            for fp in res? {
                seen.insert(fp);
            }
        }
        processed_rgs = end;
        if processed_rgs == num_row_groups || processed_rgs % (wave * 4).max(1) == 0 {
            eprintln!(
                "[export-fp128] row_groups={}/{} unique_fps={} ({:.1}s)",
                processed_rgs,
                num_row_groups,
                seen.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    save_fp128_set(output, &seen)?;
    Ok(seen.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_problem_detection() {
        assert!(is_placeholder_problem(""));
        assert!(is_placeholder_problem("   "));
        assert!(is_placeholder_problem("-"));
        assert!(is_placeholder_problem(" - \n"));
        assert!(is_placeholder_problem("--"));
        assert!(is_placeholder_problem("N/A"));
        assert!(is_placeholder_problem("None"));
        assert!(is_placeholder_problem("null"));
        assert!(is_placeholder_problem("short"));
        assert!(is_placeholder_problem("----------------"));
        assert!(!is_placeholder_problem("Given an array of n integers, compute their sum."));
        assert!(!is_placeholder_problem("给定一个长度为n的整数数组，求所有元素的和。"));
    }

    #[test]
    fn hydrated_candidates_build_solution_fallback() {
        let body = "### Analysis\nThink about DP.\n\n### Solution\n```python\nprint(1)\n```";
        let (full, fb) = build_hydrated_candidates(body, "Given n, output 1.");
        assert_eq!(
            full,
            "### Problem\nGiven n, output 1.\n\n### Analysis\nThink about DP.\n\n### Solution\n```python\nprint(1)\n```"
        );
        assert_eq!(
            fb.as_deref(),
            Some("### Problem\nGiven n, output 1.\n\n### Solution\n```python\nprint(1)\n```")
        );

        let sol_only = "### Solution\nprint(1)";
        let (full2, fb2) = build_hydrated_candidates(sol_only, "Given n, output 1.");
        assert_eq!(full2, "### Problem\nGiven n, output 1.\n\n### Solution\nprint(1)");
        assert!(fb2.is_none());

        let multi_para = "Problem:\n\nGiven an array of integers, find the maximum.\n\n### Solution\n```python\nprint(max(a))\n```";
        assert!(!is_placeholder_problem(extract_problem_section(multi_para)));
        let dash_para = "-\n\n### Solution\nprint(1)";
        assert!(is_placeholder_problem(extract_problem_section(dash_para)));
    }

    #[test]
    fn strip_think_tags_handles_standard_and_omitted_opening_tag() {
        let standard = "<think>\nCheck n <= 10^5.\n</think>\n```python\nprint(1)\n```";
        assert_eq!(
            strip_think_tags(standard),
            "### Analysis\nCheck n <= 10^5.\n\n### Solution\n```python\nprint(1)\n```"
        );

        // microsoft/rStar-Coder omits opening `<think>` because it was in the prompt.
        let rstar = "Let us derive a DP recurrence.\n</think>\n```python\nprint(42)\n```";
        assert_eq!(
            strip_think_tags(rstar),
            "### Analysis\nLet us derive a DP recurrence.\n\n### Solution\n```python\nprint(42)\n```"
        );

        let rstar_empty_answer = "Only reasoning here.\n</think>\n   ";
        assert_eq!(
            strip_think_tags(rstar_empty_answer),
            "### Analysis\nOnly reasoning here."
        );

        let rstar_empty_reasoning = "</think>\n```cpp\nint main(){}\n```";
        assert_eq!(
            strip_think_tags(rstar_empty_reasoning),
            "```cpp\nint main(){}\n```"
        );

        let plain = "No tags at all.";
        assert_eq!(strip_think_tags(plain), "No tags at all.");

        assert_eq!(strip_think_tags("<think>  \n  </think>  "), "");
        assert_eq!(strip_think_tags("   </think>   "), "");
    }

    #[test]
    fn detect_rstar_lang_python_vs_cpp() {
        assert_eq!(
            detect_rstar_lang(Some("def solve():\n    return 1"), None, Some("In C++ we could use std::vector")),
            ("py", "python")
        );
        assert_eq!(
            detect_rstar_lang(Some("#include <bits/stdc++.h>\nint main(){}"), None, None),
            ("cpp", "cpp")
        );
        assert_eq!(
            detect_rstar_lang(Some("std::vector<int> f() { return {}; }"), None, None),
            ("cpp", "cpp")
        );
        assert_eq!(
            detect_rstar_lang(None, None, Some("Here:\n```cpp\nint main(){}\n```")),
            ("cpp", "cpp")
        );
        assert_eq!(detect_rstar_lang(None, None, None), ("py", "python"));
    }

    #[test]
    fn export_fp128_from_parquet_roundtrip_and_fallback() {
        use arrow_array::RecordBatch;
        use parquet::arrow::ArrowWriter;
        use std::sync::atomic::{AtomicU64, Ordering};
        static CTR: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "v3_exp_fp128_{}_{}",
            std::process::id(),
            CTR.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();

        // 1. text_id column with duplicate
        let pq_id = dir.join("with_id.parquet");
        let fp_a: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        let fp_b: u128 = 0x0000_0000_0000_0001_0000_0000_0000_0002;
        let ids = StringArray::from(vec![
            format!("{fp_a:032x}"),
            format!("{fp_b:032x}"),
            format!("{fp_a:032x}"),
        ]);
        let batch = RecordBatch::try_from_iter(vec![("text_id", Arc::new(ids) as Arc<dyn Array>)]).unwrap();
        let f = File::create(&pq_id).unwrap();
        let mut w = ArrowWriter::try_new(f, batch.schema(), None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();

        let out_id = dir.join("ids.bin");
        let cnt = export_fp128_from_parquet(&pq_id, &out_id).unwrap();
        assert_eq!(cnt, 2);
        let raw = fs::read(&out_id).unwrap();
        assert_eq!(raw.len(), 32);
        let got: HashSet<u128> = raw
            .chunks_exact(16)
            .map(|c| u128::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(got.contains(&fp_a) && got.contains(&fp_b));

        // 2. Fallback to hashing `text` column when `text_id` is absent
        let pq_txt = dir.join("with_text.parquet");
        let txts = StringArray::from(vec!["hello world", "second doc", "hello world"]);
        let b2 = RecordBatch::try_from_iter(vec![("text", Arc::new(txts) as Arc<dyn Array>)]).unwrap();
        let f2 = File::create(&pq_txt).unwrap();
        let mut w2 = ArrowWriter::try_new(f2, b2.schema(), None).unwrap();
        w2.write(&b2).unwrap();
        w2.close().unwrap();

        let out_txt = dir.join("txts.bin");
        let cnt2 = export_fp128_from_parquet(&pq_txt, &out_txt).unwrap();
        assert_eq!(cnt2, 2);
        let raw2 = fs::read(&out_txt).unwrap();
        let got2: HashSet<u128> = raw2
            .chunks_exact(16)
            .map(|c| u128::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(got2.contains(&text_fingerprint_128("hello world")));
        assert!(got2.contains(&text_fingerprint_128("second doc")));

        let _ = fs::remove_dir_all(&dir);
    }
}

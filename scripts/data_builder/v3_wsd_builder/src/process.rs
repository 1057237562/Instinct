use crate::decontam::DecontamIndex;
use crate::quality::{check_text_quality, text_fingerprint_128};
use anyhow::{bail, Context, Result};
use arrow_array::{
    Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray, StructArray,
};
use flate2::read::MultiGzDecoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokenizers::Tokenizer;

static TOKENIZER_PATH: OnceLock<PathBuf> = OnceLock::new();

pub fn init_tokenizer_path(path: PathBuf) {
    let _ = TOKENIZER_PATH.set(path);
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
    pub rejections: BTreeMap<String, u64>,
    pub elapsed_secs: f64,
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

fn strip_think_tags(s: &str) -> String {
    // Convert SFT-style <think>...</think> into clean plain-text pretrain markdown
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("<think>") {
        if let Some(idx) = rest.find("</think>") {
            let reasoning = rest[..idx].trim();
            let answer = rest[idx + "</think>".len()..].trim();
            if !reasoning.is_empty() && !answer.is_empty() {
                return format!("### Analysis\n{reasoning}\n\n### Solution\n{answer}");
            } else if !answer.is_empty() {
                return answer.to_string();
            }
        }
    }
    s.replace("<think>", "### Analysis\n")
        .replace("</think>", "\n\n### Solution\n")
}

struct RecordWriter {
    encoder: zstd::stream::write::Encoder<'static, BufWriter<File>>,
    hasher: Sha256,
    seen_fp: HashSet<u128>,
    kept_rows: u64,
    kept_tokens: u64,
    rejections: BTreeMap<String, u64>,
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
            tmp_path,
            final_path: final_path.to_path_buf(),
        })
    }

    fn reject(&mut self, reason: &str) {
        *self.rejections.entry(reason.to_string()).or_insert(0) += 1;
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
        self.kept_rows += 1;
        self.kept_tokens += token_count as u64;
        Ok(true)
    }

    fn finish(self) -> Result<(u64, u64, BTreeMap<String, u64>, String)> {
        let mut bw = self.encoder.finish()?;
        bw.flush()?;
        drop(bw);
        fs::rename(&self.tmp_path, &self.final_path)?;
        let sha = format!("{:x}", self.hasher.finalize());
        Ok((self.kept_rows, self.kept_tokens, self.rejections, sha))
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

    let (kept_rows, kept_tokens, rejections, sha) = writer.finish()?;
    Ok(ShardStats {
        component_id: job.component_id.clone(),
        stage: job.stage.clone(),
        domain: job.domain.clone(),
        adapter: job.adapter.clone(),
        upstream_path: job.upstream_path.clone(),
        output_zst: job.output_zst.display().to_string(),
        output_sha256: sha,
        input_rows,
        kept_rows,
        kept_tokens,
        rejections,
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
                    let sid = get_str(c_uuid, i).unwrap_or("");
                    writer.try_emit(job, decontam, text, None, sid, &job.lang, &job.license, true)?;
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
                for i in 0..n {
                    input_rows += 1;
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
                    let sid = get_str(c_id, i).unwrap_or("");
                    let lic = get_str(c_lic, i).filter(|s| !s.is_empty()).unwrap_or(&job.license);
                    let mut emitted = false;
                    if let Some(out) = get_str(c_out, i).filter(|s| !s.trim().is_empty()) {
                        let clean_out = strip_think_tags(out);
                        let full = format!("### Problem\n{}\n\n{}", inp.trim(), clean_out);
                        // Check token budget before emitting; if reasoning trace > max_tokens, fall back to clean Problem + Solution
                        let len = encode_v3_token_count(full.as_str()).unwrap_or(usize::MAX);
                        if len <= job.max_tokens {
                            emitted = writer.try_emit(job, decontam, &full, None, sid, "py", lic, true)?;
                        } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                            let compact = format!("### Problem\n{}\n\n### Solution\n```python\n{}\n```", inp.trim(), sol.trim());
                            emitted = writer.try_emit(job, decontam, &compact, None, sid, "py", lic, true)?;
                        } else {
                            writer.reject("above_max_tokens");
                        }
                    } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                        let compact = format!("### Problem\n{}\n\n### Solution\n```python\n{}\n```", inp.trim(), sol.trim());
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
                let c_r1 = col_by_name("r1_generation");
                let c_sol = col_by_name("solution");
                let c_judge = col_by_name("judgement");
                let c_lic = col_by_name("license");
                for i in 0..n {
                    input_rows += 1;
                    if let Some(j) = get_str(c_judge, i) {
                        let jl = j.to_ascii_lowercase();
                        if jl.contains("wrong") || jl.contains("incorrect") || jl.contains("fail") {
                            writer.reject("failed_judgement");
                            continue;
                        }
                    }
                    let Some(q) = get_str(c_q, i).filter(|s| !s.trim().is_empty()) else {
                        writer.reject("missing_question");
                        continue;
                    };
                    let sid = get_str(c_id, i).unwrap_or("");
                    let lic = get_str(c_lic, i).filter(|s| !s.is_empty()).unwrap_or(&job.license);
                    if let Some(r1) = get_str(c_r1, i).filter(|s| !s.trim().is_empty()) {
                        let clean_r1 = strip_think_tags(r1);
                        let full = format!("### Problem\n{}\n\n{}", q.trim(), clean_r1);
                        let len = encode_v3_token_count(full.as_str()).unwrap_or(usize::MAX);
                        if len <= job.max_tokens {
                            writer.try_emit(job, decontam, &full, None, sid, "multi", lic, true)?;
                        } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                            let compact = format!("### Problem\n{}\n\n### Solution\n{}", q.trim(), sol.trim());
                            writer.try_emit(job, decontam, &compact, None, sid, "multi", lic, true)?;
                        } else {
                            writer.reject("above_max_tokens");
                        }
                    } else if let Some(sol) = get_str(c_sol, i).filter(|s| !s.trim().is_empty()) {
                        let compact = format!("### Problem\n{}\n\n### Solution\n{}", q.trim(), sol.trim());
                        writer.try_emit(job, decontam, &compact, None, sid, "multi", lic, true)?;
                    } else {
                        writer.reject("missing_solution");
                    }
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
                    let sid = get_str(c_id, i).unwrap_or("");
                    let header = match title.filter(|t| !t.trim().is_empty()) {
                        Some(t) => format!("### Problem: {}\n{}", t.trim(), stmt.trim()),
                        None => format!("### Problem\n{}", stmt.trim()),
                    };
                    let editorial = get_str(c_ed, i).filter(|s| !s.trim().is_empty());
                    let generation = get_str(c_gen, i).filter(|s| !s.trim().is_empty());
                    let mut chosen: Option<String> = None;
                    if let Some(gen) = generation {
                        let clean_gen = strip_think_tags(gen);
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
                        None => writer.reject("above_max_tokens"),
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

    let (kept_rows, kept_tokens, rejections, sha) = writer.finish()?;
    Ok(ShardStats {
        component_id: job.component_id.clone(),
        stage: job.stage.clone(),
        domain: job.domain.clone(),
        adapter: job.adapter.clone(),
        upstream_path: job.upstream_path.clone(),
        output_zst: job.output_zst.display().to_string(),
        output_sha256: sha,
        input_rows,
        kept_rows,
        kept_tokens,
        rejections,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub fn run_batch(jobs: &[ShardJob], decontam: &DecontamIndex) -> Result<Vec<ShardStats>> {
    let results: Vec<Result<ShardStats>> = jobs
        .par_iter()
        .map(|job| {
            let stats = if job.adapter == "stackv2_edu" {
                process_stackv2_gz(job, decontam)?
            } else {
                process_parquet(job, decontam)?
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

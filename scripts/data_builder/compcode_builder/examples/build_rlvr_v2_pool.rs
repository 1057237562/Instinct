//! Multithreaded 24-core Rust builder for `dataset/instinctv3_rlvr_v2/candidates.jsonl`.
//!
//! Combines & decontaminates 7 local executable coding corpora into a unified LCB-format
//! RLVR problem pool:
//!   1. `newfacade/LeetCodeDataset` (`estimated_date < 2023-05-01`, `class Solution:` + `check(candidate)`)
//!   2. `dataset/instinctv2_rlvr_compcode_v1` (already WASI-verified train + val)
//!   3. `agentica-org/DeepCoder-Preview-Dataset/primeintellect` (`stdin_stdout` + `function_call`)
//!   4. `open-r1/codeforces` (`executable=true`, `generated_checker=null`, `interaction_format=null`)
//!   5. `dataset/taco/_hf_raw/ALL/*.parquet` (`AtCoder`, `LeetCode`, `Codeforces`, `Codewars`, `GFG`)
//!   6. `dataset/code_contests/_hf_parquet/data/*.parquet` (`AtCoder`, `Codeforces`, `CodeChef`, Python 3)
//!   7. `dataset/v3_sft_sources/apps/train.jsonl`
//!
//! Safety invariants:
//! - 100% holdout self-test against `holdouts_v3_sft.jsonl` (`18,299` rows incl. LCBv6 1,055).
//! - 100% separation from `code_val_verified.jsonl` (`103` rows, wrapper-stripped).
//! - Rejects interactive & special-judge/multiple-answer stdio problems (eliminates false negatives).
//! - Preserves `ref_solution` for downstream 24-core execution verification (`verify_rlvr_v2_pool.py`).

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result};
use arrow_array::{Array, BooleanArray, Int32Array, Int64Array, ListArray, StringArray, StructArray};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use v3::decontam::{FlatWords, V3DecontamIndex};

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STARTER: &str = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";

#[derive(Parser, Debug)]
struct Args {
    /// Extract only APPS evaluation candidates. No training outputs are written.
    #[arg(long)]
    apps_eval_source: Option<PathBuf>,
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v2")]
    out_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v1/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 16)]
    max_tests: usize,
    #[arg(long, default_value_t = 65536)]
    max_test_bytes: usize,
}

#[derive(Serialize, Deserialize, Clone)]
struct ProblemRow {
    id: String,
    source: String,
    platform: String,
    difficulty: String,
    is_fn_call: bool,
    fn_name: Option<String>,
    system_prompt: String,
    user_prompt: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_prelude: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry_point: Option<String>,
    ref_solution: String,
    problem_hash: String,
    wasi_preverified: bool,
    #[serde(skip)]
    priority: u8,
    #[serde(skip)]
    norm_hash: u64,
}

fn sha16(s: &str) -> String {
    let d = Sha256::digest(s.as_bytes());
    hex::encode(&d[..8])
}

mod hex {
    pub fn encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xf) as usize] as char);
        }
        out
    }
}

fn strip_lcb_wrapper(text: &str) -> &str {
    let mut s = text.trim();
    if let Some(rest) = s.strip_prefix("### Question:") {
        s = rest.trim_start();
    }
    if let Some(pos) = s.find("\n### Format:") {
        s = s[..pos].trim_end();
    }
    s
}

fn format_lcb_prompt(question: &str, starter_code: Option<&str>) -> String {
    let q = question.trim();
    if let Some(sc) = starter_code {
        let sc = sc.trim_end();
        if !sc.trim().is_empty() {
            return format!(
                "### Question:\n{}\n\n### Format: {}\n```python\n{}\n```\n\n### Answer: (use the provided format with backticks)\n\n",
                q, LCB_FMT_STARTER, sc
            );
        }
    }
    format!(
        "### Question:\n{}\n\n### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n",
        q, LCB_FMT_STDIO
    )
}

fn is_interactive_or_special_judge(text: &str, allow_multiple_outputs: bool) -> bool {
    let low = text.to_ascii_lowercase();
    for pat in [
        "this is an interactive problem",
        "interactive problem",
        "flush the output",
        "fflush(stdout)",
        "sys.stdout.flush",
        "cout.flush",
        "interactor",
        "interaction protocol",
        "hack the",
    ] {
        if low.contains(pat) {
            return true;
        }
    }
    if !allow_multiple_outputs {
        for pat in [
            "output any",
            "print any",
            "any valid",
            "any of them",
            "special judge",
            "if there are multiple",
            "multiple solutions",
            "multiple answers",
            "multiple valid",
            "any order",
            "absolute or relative error",
            "within 10^-",
            "within 10^{-",
            "error does not exceed",
        ] {
            if low.contains(pat) {
                return true;
            }
        }
    }
    false
}

fn extract_python_code(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(pos) = t.find("```") {
        let after = &t[pos + 3..];
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
        let rest = &after[body_start..];
        if let Some(end) = rest.find("```") {
            let code = rest[..end].trim();
            if !code.is_empty() {
                return Some(code.to_string());
            }
        }
    }
    // Plain code
    if !t.contains("#include") && !t.contains("public static void main") {
        return Some(t.to_string());
    }
    None
}

fn looks_like_python2(code: &str) -> bool {
    code.contains("raw_input(")
        || code.contains("xrange(")
        || code.contains("print \"")
        || code.contains("print '")
        || code.contains("\nprint ")
}

fn synthesize_fn_starter(code: &str, fn_name: &str) -> String {
    let needle = format!("def {}(", fn_name);
    for line in code.lines() {
        let t = line.trim();
        if t.starts_with(&needle) && t.ends_with(':') {
            if code.contains("class Solution") && (line.starts_with("    def ") || line.starts_with("\tdef ")) {
                return format!("class Solution:\n    {}\n        ", t);
            }
            return format!("{}\n    ", t);
        }
    }
    format!("def {}(*args):\n    ", fn_name)
}

fn infer_platform_from_text(text: &str, default_plat: &str) -> String {
    let low = text.to_ascii_lowercase();
    if low.contains("takahashi") || low.contains("snuke") || low.contains("aoki") || low.contains("atcoder") {
        return "atcoder".to_string();
    }
    if low.contains("codeforces") || low.contains("polycarp") || low.contains("monocarp") || low.contains("berland") {
        return "codeforces".to_string();
    }
    if low.contains("leetcode") {
        return "leetcode".to_string();
    }
    default_plat.to_string()
}

fn map_cf_rating(rating: i64) -> String {
    if rating <= 0 {
        "unknown".to_string()
    } else if rating <= 1300 {
        "easy".to_string()
    } else if rating <= 1900 {
        "medium".to_string()
    } else {
        "hard".to_string()
    }
}

struct ValIndex {
    exact: HashSet<u64>,
    gram13: HashSet<u64>,
}

impl ValIndex {
    fn from_file(path: &Path) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut gram13 = HashSet::new();
        if !path.is_file() {
            return Ok(Self { exact, gram13 });
        }
        let f = File::open(path)?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)?;
            let q = v.get("user_prompt").and_then(|x| x.as_str()).unwrap_or("");
            let body = strip_lcb_wrapper(q);
            let fw = FlatWords::from_text(body);
            if fw.len() >= 4 {
                exact.insert(fw.hash_range(0, fw.len()));
            }
            if fw.len() >= 13 {
                for i in 0..=fw.len() - 13 {
                    gram13.insert(fw.hash_range(i, i + 13));
                }
            }
        }
        Ok(Self { exact, gram13 })
    }

    fn overlaps(&self, body: &str) -> bool {
        let fw = FlatWords::from_text(body);
        if fw.len() >= 4 && self.exact.contains(&fw.hash_range(0, fw.len())) {
            return true;
        }
        if fw.len() >= 13 {
            for i in 0..=fw.len() - 13 {
                if self.gram13.contains(&fw.hash_range(i, i + 13)) {
                    return true;
                }
            }
        }
        false
    }
}

fn str_at(arr: &dyn Array, i: usize) -> Option<&str> {
    if arr.is_null(i) {
        return None;
    }
    arr.as_any().downcast_ref::<StringArray>().map(|a| a.value(i))
}

fn list_strings_at(arr: &dyn Array, i: usize) -> Vec<String> {
    if arr.is_null(i) {
        return Vec::new();
    }
    let Some(list) = arr.as_any().downcast_ref::<ListArray>() else {
        return Vec::new();
    };
    let val = list.value(i);
    let Some(sa) = val.as_any().downcast_ref::<StringArray>() else {
        return Vec::new();
    };
    (0..sa.len())
        .filter_map(|j| if sa.is_null(j) { None } else { Some(sa.value(j).to_string()) })
        .collect()
}

fn collect_leetcode(
    path: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    if !path.is_file() {
        return Ok((Vec::new(), stats));
    }
    let f = File::open(path)?;
    let lines: Vec<String> = BufReader::new(f).lines().collect::<std::io::Result<_>>()?;
    let rows: Vec<ProblemRow> = lines
        .par_iter()
        .filter_map(|line| {
            if line.trim().is_empty() {
                return None;
            }
            let v: Value = serde_json::from_str(line).ok()?;
            let est_date = v.get("estimated_date").and_then(|x| x.as_str()).unwrap_or("9999");
            // Strictly pre-LCBv6 (LCBv6 starts 2023-05-01)
            if est_date >= "2023-05-01" {
                return None;
            }
            let desc = v.get("problem_description").and_then(|x| x.as_str())?.trim();
            if desc.len() < 30 || desc.len() > 12000 {
                return None;
            }
            let starter = v.get("starter_code").and_then(|x| x.as_str())?.trim_end();
            let prelude = v.get("prompt").and_then(|x| x.as_str())?;
            let test_code = v.get("test").and_then(|x| x.as_str())?;
            let entry_point = v.get("entry_point").and_then(|x| x.as_str())?.trim();
            let comp = v.get("completion").and_then(|x| x.as_str())?.trim();
            if starter.is_empty() || test_code.is_empty() || test_code.len() > 98304 || entry_point.is_empty() || comp.is_empty() {
                return None;
            }
            let task_id = v.get("task_id").and_then(|x| x.as_str()).unwrap_or("lc");
            if decontam.is_contaminated(desc, Some(task_id)) || val_idx.overlaps(desc) {
                return None;
            }
            let diff = v.get("difficulty").and_then(|x| x.as_str()).unwrap_or("unknown").to_ascii_lowercase();
            let diff = match diff.as_str() {
                "easy" | "medium" | "hard" => diff,
                _ => "unknown".to_string(),
            };
            let fn_name = entry_point.rsplit('.').next().map(|s| s.to_string());
            let fw = FlatWords::from_text(desc);
            if fw.len() < 8 {
                return None;
            }
            let norm_hash = fw.hash_range(0, fw.len());
            Some(ProblemRow {
                id: format!("lcds_{}", task_id),
                source: "leetcode_dataset".to_string(),
                platform: "leetcode".to_string(),
                difficulty: diff,
                is_fn_call: true,
                fn_name,
                system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                user_prompt: format_lcb_prompt(desc, Some(starter)),
                inputs: Vec::new(),
                outputs: Vec::new(),
                test_prelude: Some(prelude.to_string()),
                test_code: Some(test_code.to_string()),
                entry_point: Some(entry_point.to_string()),
                ref_solution: comp.to_string(),
                problem_hash: sha16(&format!("lc:{}", norm_hash)),
                wasi_preverified: false,
                priority: 1,
                norm_hash,
            })
        })
        .collect();
    stats.insert("scanned".into(), lines.len());
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn collect_v2_verified(
    path: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    if !path.is_file() {
        return Ok((Vec::new(), stats));
    }
    let f = File::open(path)?;
    let lines: Vec<String> = BufReader::new(f).lines().collect::<std::io::Result<_>>()?;
    let rows: Vec<ProblemRow> = lines
        .par_iter()
        .filter_map(|line| {
            if line.trim().is_empty() {
                return None;
            }
            let v: Value = serde_json::from_str(line).ok()?;
            let user_prompt = v.get("user_prompt").and_then(|x| x.as_str())?;
            if user_prompt.len() > 14000 {
                return None;
            }
            let body = strip_lcb_wrapper(user_prompt);
            let is_fn = v.get("is_fn_call").and_then(|x| x.as_bool()).unwrap_or(false);
            if is_interactive_or_special_judge(body, is_fn) {
                return None;
            }
            if decontam.is_contaminated(body, None) || val_idx.overlaps(body) {
                return None;
            }
            let ins: Vec<String> = v
                .get("inputs")?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
            let outs: Vec<String> = v
                .get("outputs")?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect();
            if ins.len() < 2 || ins.len() != outs.len() {
                return None;
            }
            let fw = FlatWords::from_text(body);
            if fw.len() < 8 {
                return None;
            }
            let norm_hash = fw.hash_range(0, fw.len());
            Some(ProblemRow {
                id: v.get("id").and_then(|x| x.as_str()).unwrap_or("v2").to_string(),
                source: v.get("source").and_then(|x| x.as_str()).unwrap_or("v2_verified").to_string(),
                platform: v.get("platform").and_then(|x| x.as_str()).unwrap_or("unknown").to_string(),
                difficulty: v.get("difficulty").and_then(|x| x.as_str()).unwrap_or("unknown").to_string(),
                is_fn_call: is_fn,
                fn_name: v.get("fn_name").and_then(|x| x.as_str()).map(|s| s.to_string()),
                system_prompt: v.get("system_prompt").and_then(|x| x.as_str()).unwrap_or(LCB_SYSTEM_PROMPT).to_string(),
                user_prompt: user_prompt.to_string(),
                inputs: ins,
                outputs: outs,
                test_prelude: None,
                test_code: None,
                entry_point: None,
                ref_solution: v.get("ref_solution").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                problem_hash: sha16(&format!("v2:{}", norm_hash)),
                wasi_preverified: true,
                priority: 2,
                norm_hash,
            })
        })
        .collect();
    stats.insert("scanned".into(), lines.len());
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn collect_deepcoder_pi(
    dir: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("parquet"))
        .collect();
    files.sort();
    let per_file: Vec<(usize, Vec<ProblemRow>)> = files
        .par_iter()
        .map(|path| {
            let mut scanned = 0usize;
            let mut out = Vec::new();
            let Ok(f) = File::open(path) else { return (0, out); };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(f) else { return (0, out); };
            let Ok(reader) = builder.with_batch_size(512).build() else { return (0, out); };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("pi");
            for batch_res in reader {
                let Ok(batch) = batch_res else { continue; };
                let Some(prob_col) = batch.column_by_name("problem") else { continue; };
                let Some(sols_col) = batch.column_by_name("solutions") else { continue; };
                let Some(tests_col) = batch.column_by_name("tests") else { continue; };
                for i in 0..batch.num_rows() {
                    scanned += 1;
                    let Some(raw_prob) = str_at(prob_col.as_ref(), i) else { continue; };
                    let mut q = raw_prob.trim();
                    for pfx in [
                        "Solve the following coding problem using the programming language python:",
                        "Solve the following coding problem using the programming language python3:",
                    ] {
                        if let Some(rest) = q.strip_prefix(pfx) {
                            q = rest.trim();
                        }
                    }
                    if q.len() < 40 || q.len() > 12000 {
                        continue;
                    }
                    let Some(ts_str) = str_at(tests_col.as_ref(), i) else { continue; };
                    let Ok(ts_val) = serde_json::from_str::<Value>(ts_str) else { continue; };
                    let Some(arr) = ts_val.as_array() else { continue; };
                    if arr.len() < 2 {
                        continue;
                    }
                    let first_type = arr[0].get("type").and_then(|x| x.as_str()).unwrap_or("");
                    let is_fn = first_type == "function_call";
                    if !is_fn && first_type != "stdin_stdout" {
                        continue;
                    }
                    if is_interactive_or_special_judge(q, is_fn) {
                        continue;
                    }
                    if decontam.is_contaminated(q, None) || val_idx.overlaps(q) {
                        continue;
                    }
                    let sols = list_strings_at(sols_col.as_ref(), i);
                    let ref_code = sols
                        .iter()
                        .filter_map(|s| extract_python_code(s))
                        .find(|c| !looks_like_python2(c) && c.len() >= 15);
                    let Some(ref_code) = ref_code else { continue; };

                    let mut ins = Vec::new();
                    let mut outs = Vec::new();
                    let mut fn_name: Option<String> = None;
                    for item in arr {
                        if ins.len() >= max_tests {
                            break;
                        }
                        if is_fn {
                            if fn_name.is_none() {
                                fn_name = item.get("fn_name").and_then(|x| x.as_str()).map(|s| s.to_string());
                            }
                            // LCB testing_util.py expects JSON-encoded argument list per line for fn_call,
                            // OR raw JSON value; PrimeIntellect stores `input`: [arg1, arg2], `output`: [ret]
                            let Some(iv) = item.get("input") else { continue; };
                            let Some(ov) = item.get("output") else { continue; };
                            let iv_str = if let Some(a) = iv.as_array() {
                                a.iter().map(|e| serde_json::to_string(e).unwrap_or_default()).collect::<Vec<_>>().join("\n")
                            } else {
                                serde_json::to_string(iv).unwrap_or_default()
                            };
                            let ov_str = if let Some(a) = ov.as_array() {
                                if a.len() == 1 {
                                    serde_json::to_string(&a[0]).unwrap_or_default()
                                } else {
                                    serde_json::to_string(ov).unwrap_or_default()
                                }
                            } else {
                                serde_json::to_string(ov).unwrap_or_default()
                            };
                            if iv_str.len() + ov_str.len() <= max_test_bytes {
                                ins.push(iv_str);
                                outs.push(ov_str);
                            }
                        } else {
                            let Some(iv) = item.get("input").and_then(|x| x.as_str()) else { continue; };
                            let Some(ov) = item.get("output").and_then(|x| x.as_str()) else { continue; };
                            if iv.len() + ov.len() <= max_test_bytes {
                                ins.push(iv.to_string());
                                outs.push(ov.to_string());
                            }
                        }
                    }
                    if ins.len() < 2 || (is_fn && fn_name.is_none()) {
                        continue;
                    }
                    let starter = fn_name.as_deref().map(|f| synthesize_fn_starter(&ref_code, f));
                    let fw = FlatWords::from_text(q);
                    if fw.len() < 8 {
                        continue;
                    }
                    let norm_hash = fw.hash_range(0, fw.len());
                    let plat = infer_platform_from_text(q, "primeintellect");
                    out.push(ProblemRow {
                        id: format!("dcpi_{}_{}", stem, scanned),
                        source: "deepcoder_primeintellect".to_string(),
                        platform: plat,
                        difficulty: "unknown".to_string(),
                        is_fn_call: is_fn,
                        fn_name,
                        system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                        user_prompt: format_lcb_prompt(q, starter.as_deref()),
                        inputs: ins,
                        outputs: outs,
                        test_prelude: None,
                        test_code: None,
                        entry_point: None,
                        ref_solution: ref_code,
                        problem_hash: sha16(&format!("pi:{}", norm_hash)),
                        wasi_preverified: false,
                        priority: 3,
                        norm_hash,
                    });
                }
            }
            (scanned, out)
        })
        .collect();

    let mut total_scanned = 0usize;
    let mut rows = Vec::new();
    for (s, mut v) in per_file {
        total_scanned += s;
        rows.append(&mut v);
    }
    stats.insert("scanned".into(), total_scanned);
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn collect_or1_codeforces(
    dir: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("parquet"))
        .collect();
    files.sort();
    let per_file: Vec<(usize, Vec<ProblemRow>)> = files
        .par_iter()
        .map(|path| {
            let mut scanned = 0usize;
            let mut out = Vec::new();
            let Ok(f) = File::open(path) else { return (0, out); };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(f) else { return (0, out); };
            let Ok(reader) = builder.with_batch_size(256).build() else { return (0, out); };
            for batch_res in reader {
                let Ok(batch) = batch_res else { continue; };
                let id_col = batch.column_by_name("id");
                let title_col = batch.column_by_name("title");
                let desc_col = batch.column_by_name("description");
                let in_col = batch.column_by_name("input_format");
                let out_col = batch.column_by_name("output_format");
                let inter_col = batch.column_by_name("interaction_format");
                let note_col = batch.column_by_name("note");
                let rating_col = batch.column_by_name("rating");
                let mode_col = batch.column_by_name("input_mode");
                let chk_col = batch.column_by_name("generated_checker");
                let exec_col = batch.column_by_name("executable");
                let tests_col = batch.column_by_name("official_tests");
                let ex_col = batch.column_by_name("examples");

                for i in 0..batch.num_rows() {
                    scanned += 1;
                    // Strict non-interactive, non-special-judge stdio gate!
                    if let Some(ec) = exec_col {
                        if ec.is_null(i) || !ec.as_any().downcast_ref::<BooleanArray>().map(|a| a.value(i)).unwrap_or(false) {
                            continue;
                        }
                    }
                    if let Some(mc) = mode_col {
                        if str_at(mc.as_ref(), i) != Some("stdio") {
                            continue;
                        }
                    }
                    if let Some(ic) = inter_col {
                        if str_at(ic.as_ref(), i).map(|s| !s.trim().is_empty()).unwrap_or(false) {
                            continue;
                        }
                    }
                    if let Some(cc) = chk_col {
                        if str_at(cc.as_ref(), i).map(|s| !s.trim().is_empty()).unwrap_or(false) {
                            continue;
                        }
                    }
                    let Some(desc) = desc_col.and_then(|c| str_at(c.as_ref(), i)).map(|s| s.trim()) else { continue; };
                    if desc.len() < 40 {
                        continue;
                    }
                    let raw_id = id_col.and_then(|c| str_at(c.as_ref(), i)).unwrap_or("");
                    let title = title_col.and_then(|c| str_at(c.as_ref(), i)).unwrap_or("").trim();
                    let mut parts = Vec::new();
                    if !title.is_empty() {
                        parts.push(format!("# {}", title));
                    }
                    parts.push(desc.to_string());
                    if let Some(s) = in_col.and_then(|c| str_at(c.as_ref(), i)).map(|x| x.trim()).filter(|x| !x.is_empty()) {
                        parts.push(format!("Input\n{}", s));
                    }
                    if let Some(s) = out_col.and_then(|c| str_at(c.as_ref(), i)).map(|x| x.trim()).filter(|x| !x.is_empty()) {
                        parts.push(format!("Output\n{}", s));
                    }
                    if let Some(s) = note_col.and_then(|c| str_at(c.as_ref(), i)).map(|x| x.trim()).filter(|x| !x.is_empty()) {
                        parts.push(format!("Note\n{}", s));
                    }
                    let q = parts.join("\n\n");
                    if q.len() > 12000 || is_interactive_or_special_judge(&q, false) {
                        continue;
                    }
                    let cf_norm = raw_id.replace('/', "_");
                    if decontam.is_contaminated_cf_id(&cf_norm) || decontam.is_contaminated(&q, Some(title)) || val_idx.overlaps(&q) {
                        continue;
                    }

                    let mut ins = Vec::new();
                    let mut outs = Vec::new();
                    for tc_opt in [ex_col, tests_col] {
                        let Some(tc) = tc_opt else { continue; };
                        if tc.is_null(i) {
                            continue;
                        }
                        let Some(list) = tc.as_any().downcast_ref::<ListArray>() else { continue; };
                        let val = list.value(i);
                        let Some(st) = val.as_any().downcast_ref::<StructArray>() else { continue; };
                        let Some(ia) = st.column_by_name("input") else { continue; };
                        let Some(oa) = st.column_by_name("output") else { continue; };
                        for j in 0..st.len() {
                            if ins.len() >= max_tests {
                                break;
                            }
                            let (Some(iv), Some(ov)) = (str_at(ia.as_ref(), j), str_at(oa.as_ref(), j)) else { continue; };
                            if iv.len() + ov.len() <= max_test_bytes {
                                let iv_c = iv.replace("\r\n", "\n");
                                let ov_c = ov.replace("\r\n", "\n");
                                if !ins.contains(&iv_c) {
                                    ins.push(iv_c);
                                    outs.push(ov_c);
                                }
                            }
                        }
                    }
                    if ins.len() < 3 {
                        continue;
                    }
                    let rating = rating_col
                        .and_then(|c| if c.is_null(i) { None } else { c.as_any().downcast_ref::<Int64Array>().map(|a| a.value(i)) })
                        .unwrap_or(0);
                    let fw = FlatWords::from_text(&q);
                    if fw.len() < 8 {
                        continue;
                    }
                    let norm_hash = fw.hash_range(0, fw.len());
                    out.push(ProblemRow {
                        id: format!("or1cf_{}", cf_norm),
                        source: "open_r1_codeforces".to_string(),
                        platform: "codeforces".to_string(),
                        difficulty: map_cf_rating(rating),
                        is_fn_call: false,
                        fn_name: None,
                        system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                        user_prompt: format_lcb_prompt(&q, None),
                        inputs: ins,
                        outputs: outs,
                        test_prelude: None,
                        test_code: None,
                        entry_point: None,
                        ref_solution: String::new(),
                        problem_hash: sha16(&format!("or1cf:{}", norm_hash)),
                        wasi_preverified: false,
                        priority: 4,
                        norm_hash,
                    });
                }
            }
            (scanned, out)
        })
        .collect();
    let mut total_scanned = 0usize;
    let mut rows = Vec::new();
    for (s, mut v) in per_file {
        total_scanned += s;
        rows.append(&mut v);
    }
    stats.insert("scanned".into(), total_scanned);
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn collect_taco(
    dir: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("parquet"))
        .collect();
    files.sort();
    let per_file: Vec<(usize, Vec<ProblemRow>)> = files
        .par_iter()
        .map(|path| {
            let mut scanned = 0usize;
            let mut out = Vec::new();
            let Ok(f) = File::open(path) else { return (0, out); };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(f) else { return (0, out); };
            let Ok(reader) = builder.with_batch_size(512).build() else { return (0, out); };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("taco");
            for batch_res in reader {
                let Ok(batch) = batch_res else { continue; };
                let Some(q_col) = batch.column_by_name("question") else { continue; };
                let Some(sol_col) = batch.column_by_name("solutions") else { continue; };
                let Some(io_col) = batch.column_by_name("input_output") else { continue; };
                let sc_col = batch.column_by_name("starter_code");
                let diff_col = batch.column_by_name("difficulty");
                let src_col = batch.column_by_name("source");
                let tags_col = batch.column_by_name("raw_tags");
                let name_col = batch.column_by_name("name");

                for i in 0..batch.num_rows() {
                    scanned += 1;
                    let Some(q) = str_at(q_col.as_ref(), i).map(|s| s.trim()) else { continue; };
                    if q.len() < 40 || q.len() > 12000 {
                        continue;
                    }
                    if let Some(rt) = tags_col.and_then(|c| str_at(c.as_ref(), i)) {
                        if rt.to_ascii_lowercase().contains("interactive") {
                            continue;
                        }
                    }
                    let Some(io_str) = str_at(io_col.as_ref(), i) else { continue; };
                    let Ok(io_v) = serde_json::from_str::<Value>(io_str) else { continue; };
                    let fn_name = io_v.get("fn_name").and_then(|x| x.as_str()).filter(|s| !s.trim().is_empty()).map(|s| s.to_string());
                    let is_fn = fn_name.is_some();
                    if is_interactive_or_special_judge(q, is_fn) {
                        continue;
                    }
                    let title = name_col.and_then(|c| str_at(c.as_ref(), i));
                    if decontam.is_contaminated(q, title) || val_idx.overlaps(q) {
                        continue;
                    }
                    let Some(in_arr) = io_v.get("inputs").and_then(|x| x.as_array()) else { continue; };
                    let Some(out_arr) = io_v.get("outputs").and_then(|x| x.as_array()) else { continue; };
                    let mut ins = Vec::new();
                    let mut outs = Vec::new();
                    for (iv, ov) in in_arr.iter().zip(out_arr.iter()) {
                        if ins.len() >= max_tests {
                            break;
                        }
                        let iv_s = if is_fn {
                            if let Some(a) = iv.as_array() {
                                a.iter().map(|e| serde_json::to_string(e).unwrap_or_default()).collect::<Vec<_>>().join("\n")
                            } else if let Some(s) = iv.as_str() {
                                s.to_string()
                            } else {
                                serde_json::to_string(iv).unwrap_or_default()
                            }
                        } else {
                            match iv.as_str() {
                                Some(s) => s.to_string(),
                                None => continue,
                            }
                        };
                        let ov_s = if is_fn {
                            if let Some(s) = ov.as_str() {
                                s.to_string()
                            } else {
                                serde_json::to_string(ov).unwrap_or_default()
                            }
                        } else {
                            match ov.as_str() {
                                Some(s) => s.to_string(),
                                None => continue,
                            }
                        };
                        if iv_s.len() + ov_s.len() <= max_test_bytes {
                            ins.push(iv_s);
                            outs.push(ov_s);
                        }
                    }
                    if ins.len() < 2 {
                        continue;
                    }
                    let sol_str = str_at(sol_col.as_ref(), i).unwrap_or("[]");
                    let Ok(sol_arr) = serde_json::from_str::<Vec<String>>(sol_str) else { continue; };
                    let Some(ref_code) = sol_arr.into_iter().find(|c| c.trim().len() >= 15 && !looks_like_python2(c)) else { continue; };
                    let starter_raw = sc_col.and_then(|c| str_at(c.as_ref(), i)).map(|s| s.trim()).filter(|s| !s.is_empty());
                    let starter_owned = if is_fn && starter_raw.is_none() {
                        fn_name.as_deref().map(|f| synthesize_fn_starter(&ref_code, f))
                    } else {
                        starter_raw.map(|s| s.to_string())
                    };
                    let raw_diff = diff_col.and_then(|c| str_at(c.as_ref(), i)).unwrap_or("");
                    let diff = match raw_diff {
                        "EASY" => "easy",
                        "MEDIUM" | "MEDIUM_HARD" => "medium",
                        "HARD" | "VERY_HARD" => "hard",
                        _ => "unknown",
                    };
                    let plat = src_col.and_then(|c| str_at(c.as_ref(), i)).unwrap_or("taco").to_ascii_lowercase();
                    let fw = FlatWords::from_text(q);
                    if fw.len() < 8 {
                        continue;
                    }
                    let norm_hash = fw.hash_range(0, fw.len());
                    out.push(ProblemRow {
                        id: format!("tacov2_{}_{}", stem, scanned),
                        source: "taco".to_string(),
                        platform: plat,
                        difficulty: diff.to_string(),
                        is_fn_call: is_fn,
                        fn_name,
                        system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                        user_prompt: format_lcb_prompt(q, starter_owned.as_deref()),
                        inputs: ins,
                        outputs: outs,
                        test_prelude: None,
                        test_code: None,
                        entry_point: None,
                        ref_solution: ref_code,
                        problem_hash: sha16(&format!("taco:{}", norm_hash)),
                        wasi_preverified: false,
                        priority: 5,
                        norm_hash,
                    });
                }
            }
            (scanned, out)
        })
        .collect();
    let mut total_scanned = 0usize;
    let mut rows = Vec::new();
    for (s, mut v) in per_file {
        total_scanned += s;
        rows.append(&mut v);
    }
    stats.insert("scanned".into(), total_scanned);
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn collect_code_contests(
    dir: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("parquet"))
        .collect();
    files.sort();
    let per_file: Vec<(usize, Vec<ProblemRow>)> = files
        .par_iter()
        .map(|path| {
            let mut scanned = 0usize;
            let mut out = Vec::new();
            let Ok(f) = File::open(path) else { return (0, out); };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(f) else { return (0, out); };
            let Ok(reader) = builder.with_batch_size(128).build() else { return (0, out); };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("cc");
            for batch_res in reader {
                let Ok(batch) = batch_res else { continue; };
                let Some(desc_col) = batch.column_by_name("description") else { continue; };
                let Some(sols_col) = batch.column_by_name("solutions") else { continue; };
                let name_col = batch.column_by_name("name");
                let src_col = batch.column_by_name("source");
                let rating_col = batch.column_by_name("cf_rating");
                let pub_col = batch.column_by_name("public_tests");
                let priv_col = batch.column_by_name("private_tests");
                let gen_col = batch.column_by_name("generated_tests");
                let sols_st = sols_col.as_any().downcast_ref::<StructArray>();
                let lang_col = sols_st.and_then(|s| s.column_by_name("language"));
                let code_col = sols_st.and_then(|s| s.column_by_name("solution"));

                for i in 0..batch.num_rows() {
                    scanned += 1;
                    let Some(desc) = str_at(desc_col.as_ref(), i).map(|s| s.trim()) else { continue; };
                    if desc.len() < 40 || desc.len() > 12000 {
                        continue;
                    }
                    if is_interactive_or_special_judge(desc, false) {
                        continue;
                    }
                    let name = name_col.and_then(|c| str_at(c.as_ref(), i));
                    if decontam.is_contaminated(desc, name) || val_idx.overlaps(desc) {
                        continue;
                    }
                    // Find a Python 3 (language == 3) solution
                    let mut ref_code: Option<String> = None;
                    if let (Some(lc), Some(cc)) = (lang_col, code_col) {
                        if !lc.is_null(i) && !cc.is_null(i) {
                            if let (Some(ll), Some(cl)) = (
                                lc.as_any().downcast_ref::<ListArray>(),
                                cc.as_any().downcast_ref::<ListArray>(),
                            ) {
                                let lv = ll.value(i);
                                let cv = cl.value(i);
                                if let (Some(li), Some(cs)) = (
                                    lv.as_any().downcast_ref::<Int64Array>(),
                                    cv.as_any().downcast_ref::<StringArray>(),
                                ) {
                                    for j in 0..li.len().min(cs.len()) {
                                        if !li.is_null(j) && li.value(j) == 3 && !cs.is_null(j) {
                                            let c = cs.value(j).trim();
                                            if c.len() >= 15 && !looks_like_python2(c) {
                                                ref_code = Some(c.to_string());
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let Some(ref_code) = ref_code else { continue; };

                    let mut ins = Vec::new();
                    let mut outs = Vec::new();
                    for tc_opt in [pub_col, priv_col, gen_col] {
                        let Some(tc) = tc_opt else { continue; };
                        let Some(st) = tc.as_any().downcast_ref::<StructArray>() else { continue; };
                        let (Some(ic), Some(oc)) = (st.column_by_name("input"), st.column_by_name("output")) else { continue; };
                        let ivs = list_strings_at(ic.as_ref(), i);
                        let ovs = list_strings_at(oc.as_ref(), i);
                        for (iv, ov) in ivs.into_iter().zip(ovs.into_iter()) {
                            if ins.len() >= max_tests {
                                break;
                            }
                            if iv.len() + ov.len() <= max_test_bytes && !ins.contains(&iv) {
                                ins.push(iv);
                                outs.push(ov);
                            }
                        }
                    }
                    if ins.len() < 2 {
                        continue;
                    }
                    let src_id = src_col
                        .and_then(|c| if c.is_null(i) { None } else { c.as_any().downcast_ref::<Int64Array>().map(|a| a.value(i)) })
                        .unwrap_or(0);
                    let plat = match src_id {
                        1 => "codechef",
                        2 => "codeforces",
                        3 => "hackerearth",
                        4 => "codejam",
                        5 => "atcoder",
                        6 => "aizu",
                        _ => "code_contests",
                    };
                    let rating = rating_col
                        .and_then(|c| if c.is_null(i) { None } else { c.as_any().downcast_ref::<Int32Array>().map(|a| a.value(i) as i64) })
                        .unwrap_or(0);
                    let fw = FlatWords::from_text(desc);
                    if fw.len() < 8 {
                        continue;
                    }
                    let norm_hash = fw.hash_range(0, fw.len());
                    out.push(ProblemRow {
                        id: format!("ccv2_{}_{}", stem, scanned),
                        source: "code_contests".to_string(),
                        platform: plat.to_string(),
                        difficulty: map_cf_rating(rating),
                        is_fn_call: false,
                        fn_name: None,
                        system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                        user_prompt: format_lcb_prompt(desc, None),
                        inputs: ins,
                        outputs: outs,
                        test_prelude: None,
                        test_code: None,
                        entry_point: None,
                        ref_solution: ref_code,
                        problem_hash: sha16(&format!("cc:{}", norm_hash)),
                        wasi_preverified: false,
                        priority: 6,
                        norm_hash,
                    });
                }
            }
            (scanned, out)
        })
        .collect();
    let mut total_scanned = 0usize;
    let mut rows = Vec::new();
    for (s, mut v) in per_file {
        total_scanned += s;
        rows.append(&mut v);
    }
    stats.insert("scanned".into(), total_scanned);
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn collect_apps(
    path: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut stats: BTreeMap<String, usize> = BTreeMap::new();
    if !path.is_file() {
        return Ok((Vec::new(), stats));
    }
    let f = File::open(path)?;
    let lines: Vec<String> = BufReader::new(f).lines().collect::<std::io::Result<_>>()?;
    let rows: Vec<ProblemRow> = lines
        .par_iter()
        .enumerate()
        .filter_map(|(idx, line)| {
            if line.trim().is_empty() {
                return None;
            }
            let v: Value = serde_json::from_str(line).ok()?;
            let q = v.get("question").and_then(|x| x.as_str())?.trim();
            if q.len() < 40 || q.len() > 12000 {
                return None;
            }
            let io_str = v.get("input_output").and_then(|x| x.as_str())?;
            let io_v: Value = serde_json::from_str(io_str).ok()?;
            let fn_name = io_v.get("fn_name").and_then(|x| x.as_str()).filter(|s| !s.trim().is_empty()).map(|s| s.to_string());
            let is_fn = fn_name.is_some();
            if is_interactive_or_special_judge(q, is_fn) {
                return None;
            }
            if decontam.is_contaminated(q, None) || val_idx.overlaps(q) {
                return None;
            }
            let in_arr = io_v.get("inputs")?.as_array()?;
            let out_arr = io_v.get("outputs")?.as_array()?;
            let mut ins = Vec::new();
            let mut outs = Vec::new();
            for (iv, ov) in in_arr.iter().zip(out_arr.iter()) {
                if ins.len() >= max_tests {
                    break;
                }
                let iv_s = if is_fn {
                    if let Some(a) = iv.as_array() {
                        a.iter().map(|e| serde_json::to_string(e).unwrap_or_default()).collect::<Vec<_>>().join("\n")
                    } else if let Some(s) = iv.as_str() {
                        s.to_string()
                    } else {
                        serde_json::to_string(iv).unwrap_or_default()
                    }
                } else {
                    iv.as_str()?.to_string()
                };
                let ov_s = if is_fn {
                    if let Some(s) = ov.as_str() {
                        s.to_string()
                    } else {
                        serde_json::to_string(ov).unwrap_or_default()
                    }
                } else {
                    ov.as_str()?.to_string()
                };
                if iv_s.len() + ov_s.len() <= max_test_bytes {
                    ins.push(iv_s);
                    outs.push(ov_s);
                }
            }
            if ins.len() < 2 {
                return None;
            }
            let sol_str = v.get("solutions").and_then(|x| x.as_str()).unwrap_or("[]");
            let sol_arr: Vec<String> = serde_json::from_str(sol_str).ok()?;
            let ref_code = sol_arr.into_iter().find(|c| c.trim().len() >= 15 && !looks_like_python2(c))?;
            let starter_raw = v.get("starter_code").and_then(|x| x.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let starter_owned = if is_fn && starter_raw.is_none() {
                fn_name.as_deref().map(|f| synthesize_fn_starter(&ref_code, f))
            } else {
                starter_raw.map(|s| s.to_string())
            };
            let diff = match v.get("difficulty").and_then(|x| x.as_str()).unwrap_or("") {
                "introductory" => "easy",
                "interview" => "medium",
                "competition" => "hard",
                _ => "unknown",
            };
            let url = v.get("url").and_then(|x| x.as_str()).unwrap_or("");
            let plat = if url.contains("atcoder") {
                "atcoder".to_string()
            } else if url.contains("codeforces") {
                "codeforces".to_string()
            } else if url.contains("leetcode") {
                "leetcode".to_string()
            } else if url.contains("codechef") {
                "codechef".to_string()
            } else {
                infer_platform_from_text(q, "apps")
            };
            let fw = FlatWords::from_text(q);
            if fw.len() < 8 {
                return None;
            }
            let norm_hash = fw.hash_range(0, fw.len());
            Some(ProblemRow {
                id: format!("apps_{}", idx),
                source: "apps".to_string(),
                platform: plat,
                difficulty: diff.to_string(),
                is_fn_call: is_fn,
                fn_name,
                system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                user_prompt: format_lcb_prompt(q, starter_owned.as_deref()),
                inputs: ins,
                outputs: outs,
                test_prelude: None,
                test_code: None,
                entry_point: None,
                ref_solution: ref_code,
                problem_hash: sha16(&format!("apps:{}", norm_hash)),
                wasi_preverified: false,
                priority: 7,
                norm_hash,
            })
        })
        .collect();
    stats.insert("scanned".into(), lines.len());
    stats.insert("kept".into(), rows.len());
    Ok((rows, stats))
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let t0 = Instant::now();

    println!("[rlvr-v2] loading holdouts from {:?}...", args.holdouts);
    let decontam = V3DecontamIndex::from_file(&args.holdouts).context("load holdouts")?;
    let (passed, total, _) = decontam.self_test(&args.holdouts)?;
    anyhow::ensure!(passed == total, "Holdout self-test failed: {}/{}", passed, total);
    println!("[rlvr-v2] holdout self-test PASSED: {}/{} ({:.2}s)", passed, total, t0.elapsed().as_secs_f64());

    let val_idx = ValIndex::from_file(&args.rlvr_val)?;
    if let Some(path) = args.apps_eval_source.as_deref() {
        let (rows, stats) = collect_apps(path, &decontam, &val_idx, args.max_tests, args.max_test_bytes)?;
        fs::create_dir_all(&args.out_dir)?;
        let mut writer = BufWriter::new(File::create_new(args.out_dir.join("apps_candidates.jsonl"))?);
        for mut row in rows {
            row.id = format!("apps_eval_{}", row.id);
            serde_json::to_writer(&mut writer, &row)?;
            writeln!(writer)?;
        }
        writer.flush()?;
        println!("APPS evaluation candidates: {stats:?}");
        return Ok(());
    }
    println!("[rlvr-v2] loaded RLVR val index ({} exact, {} 13-grams)", val_idx.exact.len(), val_idx.gram13.len());

    let (lc_rows, lc_st) = collect_leetcode(&args.root.join("dataset/v3_rlvr_sources/leetcode_dataset/LeetCodeDataset-train.jsonl"), &decontam, &val_idx)?;
    println!("[rlvr-v2] leetcode_dataset: {:?}", lc_st);
    let (v2_rows, v2_st) = collect_v2_verified(&args.root.join("dataset/instinctv2_rlvr_compcode_v1/train_verified.jsonl"), &decontam, &val_idx)?;
    println!("[rlvr-v2] v2_verified: {:?}", v2_st);
    let (pi_rows, pi_st) = collect_deepcoder_pi(&args.root.join("dataset/v3_rlvr_sources/deepcoder_primeintellect"), &decontam, &val_idx, args.max_tests, args.max_test_bytes)?;
    println!("[rlvr-v2] deepcoder_primeintellect: {:?}", pi_st);
    let (cf_rows, cf_st) = collect_or1_codeforces(&args.root.join("dataset/v3_sft_sources/open_r1_codeforces"), &decontam, &val_idx, args.max_tests, args.max_test_bytes)?;
    println!("[rlvr-v2] open_r1_codeforces: {:?}", cf_st);
    let (taco_rows, taco_st) = collect_taco(&args.root.join("dataset/taco/_hf_raw/ALL"), &decontam, &val_idx, args.max_tests, args.max_test_bytes)?;
    println!("[rlvr-v2] taco: {:?}", taco_st);
    let (cc_rows, cc_st) = collect_code_contests(&args.root.join("dataset/code_contests/_hf_parquet/data"), &decontam, &val_idx, args.max_tests, args.max_test_bytes)?;
    println!("[rlvr-v2] code_contests: {:?}", cc_st);
    let (apps_rows, apps_st) = collect_apps(&args.root.join("dataset/v3_sft_sources/apps/train.jsonl"), &decontam, &val_idx, args.max_tests, args.max_test_bytes)?;
    println!("[rlvr-v2] apps: {:?}", apps_st);

    // Merge & deduplicate by normalized question hash (priority order already ascending 1..7)
    let mut all = Vec::new();
    for mut v in [lc_rows, v2_rows, pi_rows, cf_rows, taco_rows, cc_rows, apps_rows] {
        all.append(&mut v);
    }
    all.sort_by_key(|r| (r.priority, r.id.clone()));

    let mut seen: HashSet<u64> = HashSet::with_capacity(all.len());
    let mut deduped = Vec::with_capacity(all.len());
    let mut dup_dropped = 0usize;
    for r in all {
        if seen.insert(r.norm_hash) {
            deduped.push(r);
        } else {
            dup_dropped += 1;
        }
    }

    fs::create_dir_all(&args.out_dir)?;
    let cand_path = args.out_dir.join("candidates.jsonl");
    let mut w = BufWriter::new(File::create(&cand_path)?);
    let mut by_src: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_plat: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_diff: BTreeMap<String, usize> = BTreeMap::new();
    let mut fn_cnt = 0usize;
    let mut pre_cnt = 0usize;
    let mut has_ref_cnt = 0usize;
    for r in &deduped {
        *by_src.entry(r.source.clone()).or_insert(0) += 1;
        *by_plat.entry(r.platform.clone()).or_insert(0) += 1;
        *by_diff.entry(r.difficulty.clone()).or_insert(0) += 1;
        if r.is_fn_call { fn_cnt += 1; }
        if r.wasi_preverified { pre_cnt += 1; }
        if !r.ref_solution.trim().is_empty() { has_ref_cnt += 1; }
        serde_json::to_writer(&mut w, r)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;

    // Copy val set cleanly into out_dir
    if args.rlvr_val.is_file() {
        fs::copy(&args.rlvr_val, args.out_dir.join("code_val_verified.jsonl"))?;
    }

    let report = json!({
        "tool": "build_rlvr_v2_pool",
        "elapsed_sec": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "holdouts_self_test": format!("{}/{}", passed, total),
        "candidates_total": deduped.len(),
        "dup_dropped": dup_dropped,
        "fn_call_rows": fn_cnt,
        "stdio_rows": deduped.len() - fn_cnt,
        "already_wasi_preverified": pre_cnt,
        "has_ref_solution": has_ref_cnt,
        "by_source": by_src,
        "by_platform": by_plat,
        "by_difficulty": by_diff,
        "source_stats": {
            "leetcode_dataset": lc_st,
            "v2_verified": v2_st,
            "deepcoder_primeintellect": pi_st,
            "open_r1_codeforces": cf_st,
            "taco": taco_st,
            "code_contests": cc_st,
            "apps": apps_st,
        }
    });
    fs::write(
        args.out_dir.join("candidates.report.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

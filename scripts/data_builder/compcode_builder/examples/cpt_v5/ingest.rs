//! Parallel multi-lane ingestion, sanitization, holdout decontamination, and tokenization.
//! Supports both Parquet shards (UltraData-Code-L3, Ultra-FineWeb-L3/L2, FineWeb-Edu) and
//! local `.jsonl.zst` / `cpt_v4` staged `.pool` inputs.

use super::*;
use arrow_array::{Array, LargeStringArray, StringArray, StringViewArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[derive(Clone)]
struct IngestTask {
    lane: &'static str,
    kind: TaskKind,
    path: PathBuf,
    source: String,
    revision: String,
    license: String,
    language: &'static str,
    domain: &'static str,
    is_python_ast: bool,
    min_tok: usize,
    max_tok: usize,
    /// Optional token cap per input file (used for massive local raw FineWeb-Edu shards).
    soft_tok_cap: Option<usize>,
}

#[derive(Clone, Copy)]
enum TaskKind {
    ParquetCodeL3,
    ParquetUltraFineWebL3Ms,
    ParquetUltraFineWebL3Qa,
    ParquetEnglishRaw,
    CleanZst,
    CptV4Pool,
}

fn lane_dir(lane: &str) -> String {
    format!("{WORK}/lanes/{lane}")
}

fn col_str<'a>(col: &'a dyn Array, row: usize) -> Option<&'a str> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
        return Some(a.value(row));
    }
    None
}

fn find_col_idx(names: &[String], candidates: &[&str]) -> Option<usize> {
    for c in candidates {
        if let Some(idx) = names.iter().position(|n| n.eq_ignore_ascii_case(c)) {
            return Some(idx);
        }
    }
    None
}

fn collect_zst(dirs: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in dirs {
        let p = Path::new(d);
        if !p.is_dir() {
            continue;
        }
        if let Ok(rd) = fs::read_dir(p) {
            for e in rd.flatten() {
                let fp = e.path();
                if fp.extension().is_some_and(|s| s == "zst") {
                    out.push(fp);
                }
            }
        }
    }
    out.sort();
    out
}

fn collect_parquet(dir: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let p = Path::new(dir);
    if !p.is_dir() {
        return out;
    }
    if let Ok(rd) = fs::read_dir(p) {
        for e in rd.flatten() {
            let fp = e.path();
            if fp.extension().is_some_and(|s| s == "parquet") {
                out.push(fp);
            }
        }
    }
    out.sort();
    out
}

fn build_tasks_for_lane(lane: &str) -> Result<Vec<IngestTask>> {
    let mut tasks = Vec::new();
    match lane {
        "l3_py" => {
            for p in collect_parquet(&format!("{WORK}/raw/l3_py")) {
                tasks.push(IngestTask {
                    lane: "l3_py",
                    kind: TaskKind::ParquetCodeL3,
                    path: p,
                    source: "openbmb/UltraData-Code:ultradata_l3".into(),
                    revision: "8ce985cfd4522832c8b986e05968c87fffa0c66a".into(),
                    license: "Apache-2.0".into(),
                    language: "py",
                    domain: "code_l3_py",
                    is_python_ast: true,
                    min_tok: 256,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
            for p in collect_zst(&[
                "dataset/v3_wsd_50b/cpt_v2_extra_16k/clean/cpt_v2__l3__py",
                "dataset/v3_wsd_50b/decay_16k_v2/clean/s2__l3__py",
            ]) {
                tasks.push(IngestTask {
                    lane: "l3_py",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "openbmb/UltraData-Code:ultradata_l3".into(),
                    revision: "8ce985cfd4522832c8b986e05968c87fffa0c66a".into(),
                    license: "Apache-2.0".into(),
                    language: "py",
                    domain: "code_l3_py",
                    is_python_ast: true,
                    min_tok: 256,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "l3_cpp" => {
            for p in collect_parquet(&format!("{WORK}/raw/l3_cpp")) {
                tasks.push(IngestTask {
                    lane: "l3_cpp",
                    kind: TaskKind::ParquetCodeL3,
                    path: p,
                    source: "openbmb/UltraData-Code:ultradata_l3".into(),
                    revision: "8ce985cfd4522832c8b986e05968c87fffa0c66a".into(),
                    license: "Apache-2.0".into(),
                    language: "cpp",
                    domain: "code_l3_cpp",
                    is_python_ast: false,
                    min_tok: 256,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
            for p in collect_zst(&["dataset/v3_wsd_50b/decay_16k_v2/clean/s2__l3__cpp"]) {
                tasks.push(IngestTask {
                    lane: "l3_cpp",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "openbmb/UltraData-Code:ultradata_l3".into(),
                    revision: "8ce985cfd4522832c8b986e05968c87fffa0c66a".into(),
                    license: "Apache-2.0".into(),
                    language: "cpp",
                    domain: "code_l3_cpp",
                    is_python_ast: false,
                    min_tok: 256,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "l2_py" => {
            for p in collect_zst(&[
                "dataset/v3_wsd_50b/clean/s1__l2__py",
                "dataset/v3_wsd_50b/clean/s2__l2__py",
                "dataset/v3_wsd_50b/cpt_v2_extra_16k/clean/cpt_v2__l2__py",
            ]) {
                tasks.push(IngestTask {
                    lane: "l2_py",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "openbmb/UltraData-Code:ultradata_l2".into(),
                    revision: "8ce985cfd4522832c8b986e05968c87fffa0c66a".into(),
                    license: "Apache-2.0".into(),
                    language: "py",
                    domain: "code_l2_py",
                    is_python_ast: true,
                    min_tok: 256,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "cp_py" => {
            for (tag, src, rev, lic) in [
                ("inf", "nvidia/Nemotron-Competitive-Programming-v1", "d6e7c6b404ed5db6e1104b41d0f80a0c7dad7bf8", "CC-BY-4.0"),
                ("xcplus", "IIGroup/X-Coder-SFT-376k", "06a0ef70fd7ce864b28ca059a1d92246df26613c", "MIT"),
                ("oci", "nvidia/OpenCodeInstruct", "main", "CC-BY-4.0"),
            ] {
                let dir = PathBuf::from(format!("dataset/v3_wsd_50b/cpt_v4/{tag}"));
                if !dir.is_dir() {
                    continue;
                }
                let mut pools: Vec<PathBuf> = fs::read_dir(&dir)?
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|s| s == "pool"))
                    .collect();
                pools.sort();
                for p in pools {
                    tasks.push(IngestTask {
                        lane: "cp_py",
                        kind: TaskKind::CptV4Pool,
                        path: p,
                        source: src.into(),
                        revision: rev.into(),
                        license: lic.into(),
                        language: "py",
                        domain: "cp_spec_py",
                        is_python_ast: true,
                        min_tok: 256,
                        max_tok: 16384,
                        soft_tok_cap: None,
                    });
                }
            }
        }
        "codeio" => {
            let dir = PathBuf::from("dataset/v3_wsd_50b/cpt_v4/codeio");
            if dir.is_dir() {
                let mut pools: Vec<PathBuf> = fs::read_dir(&dir)?
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|s| s == "pool"))
                    .collect();
                pools.sort();
                for p in pools {
                    tasks.push(IngestTask {
                        lane: "codeio",
                        kind: TaskKind::CptV4Pool,
                        path: p,
                        source: "hkust-nlp/CodeIO-PyEdu-Reasoning".into(),
                        revision: "main".into(),
                        license: "Apache-2.0".into(),
                        language: "py",
                        domain: "execution_trace",
                        is_python_ast: false,
                        min_tok: 192,
                        max_tok: 16384,
                        soft_tok_cap: None,
                    });
                }
            }
            for p in collect_zst(&["dataset/v3_wsd_50b/cpt_algo_3b/clean/cpt__exec__py_trace_and_unittest"]) {
                tasks.push(IngestTask {
                    lane: "codeio",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "openbmb/UltraData-Code:py_trace_and_unittest".into(),
                    revision: "8ce985cfd4522832c8b986e05968c87fffa0c66a".into(),
                    license: "Apache-2.0".into(),
                    language: "py",
                    domain: "execution_trace",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "ud_math_l3" => {
            for p in collect_zst(&[
                "dataset/v3_wsd_50b/decay_16k_v2/clean/s2__math__ultradata_l3",
                "dataset/v3_wsd_50b/cpt_algo_3b/clean/cpt__math__ultradata_math_l3",
            ]) {
                tasks.push(IngestTask {
                    lane: "ud_math_l3",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "openbmb/UltraData-Math:ultradata_math_l3".into(),
                    revision: "fe10db8efd35597fd7fcff8ff576b5ec4ea5ff87".into(),
                    license: "Apache-2.0".into(),
                    language: "en",
                    domain: "math_ultradata_l3",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "finemath4" => {
            for p in collect_zst(&[
                "dataset/v3_wsd_50b/clean/s1__math__finemath4",
                "dataset/v3_wsd_50b/clean/s2__math__finemath4",
                "dataset/v3_wsd_50b/decay_16k_v2/clean/s2__math__finemath4",
                "dataset/v3_wsd_50b/cpt_algo_3b/clean/cpt__math__finemath4_and_megamath",
            ]) {
                tasks.push(IngestTask {
                    lane: "finemath4",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "HuggingFaceTB/finemath:finemath_4plus".into(),
                    revision: "e92b25a616738fe95dc186b64dfb19f9c8525594".into(),
                    license: "ODC-By-1.0".into(),
                    language: "en",
                    domain: "math_finemath4",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "ufw_l3_ms" => {
            for p in collect_parquet(&format!("{WORK}/raw/ufw_l3_ms")) {
                tasks.push(IngestTask {
                    lane: "ufw_l3_ms",
                    kind: TaskKind::ParquetUltraFineWebL3Ms,
                    path: p,
                    source: "openbmb/Ultra-FineWeb-L3:multi_style".into(),
                    revision: "bc3b1ba986fcaef6871b9790a413b16267c2de0f".into(),
                    license: "Apache-2.0".into(),
                    language: "en",
                    domain: "en_ultrafineweb_l3_ms",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: Some(500_000_000),
                });
            }
        }
        "ufw_l3_qa" => {
            for p in collect_parquet(&format!("{WORK}/raw/ufw_l3_qa")) {
                tasks.push(IngestTask {
                    lane: "ufw_l3_qa",
                    kind: TaskKind::ParquetUltraFineWebL3Qa,
                    path: p,
                    source: "openbmb/Ultra-FineWeb-L3:qa".into(),
                    revision: "bc3b1ba986fcaef6871b9790a413b16267c2de0f".into(),
                    license: "Apache-2.0".into(),
                    language: "en",
                    domain: "en_ultrafineweb_l3_qa",
                    is_python_ast: false,
                    min_tok: 128,
                    max_tok: 16384,
                    soft_tok_cap: Some(450_000_000),
                });
            }
        }
        "en_prose" => {
            for p in collect_parquet(&format!("{WORK}/raw/ufw_l2_en")) {
                tasks.push(IngestTask {
                    lane: "en_prose",
                    kind: TaskKind::ParquetEnglishRaw,
                    path: p,
                    source: "openbmb/Ultra-FineWeb:ultrafineweb_en".into(),
                    revision: "b25e6334cba2092ddabd9e0ca108810dbe5a0b9f".into(),
                    license: "Apache-2.0".into(),
                    language: "en",
                    domain: "en_natural_prose",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: Some(700_000_000),
                });
            }
            // Local untouched raw FineWeb-Edu shards (26 shards, 56.84 GiB on disk; read last 4 shards which Stage 1 never reached)
            let raw_en = collect_parquet("dataset/v3_wsd_50b/raw/s1__nat__en");
            for p in raw_en.into_iter().rev().take(4) {
                tasks.push(IngestTask {
                    lane: "en_prose",
                    kind: TaskKind::ParquetEnglishRaw,
                    path: p,
                    source: "HuggingFaceTB/smollm-corpus:fineweb_edu_en".into(),
                    revision: "3ba9d605774198c5868892d7a8deda78031a781f".into(),
                    license: "ODC-By-1.0".into(),
                    language: "en",
                    domain: "en_natural_prose",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: Some(250_000_000),
                });
            }
            for p in collect_zst(&[
                "dataset/v3_wsd_50b/clean/s1__nat__en",
                "dataset/v3_wsd_50b/decay_16k_v2/clean/s2__nat__en",
                "dataset/v3_wsd_50b/cpt_algo_3b/clean/cpt__en__fineweb_edu_untouched",
            ]) {
                tasks.push(IngestTask {
                    lane: "en_prose",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "HuggingFaceTB/smollm-corpus:fineweb_edu_en".into(),
                    revision: "3ba9d605774198c5868892d7a8deda78031a781f".into(),
                    license: "ODC-By-1.0".into(),
                    language: "en",
                    domain: "en_natural_prose",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        "en_wiki_cosmo" => {
            for p in collect_zst(&[
                "dataset/v3_wsd_50b/cpt_algo_3b/clean/cpt__en__wikipedia_en",
                "dataset/v3_wsd_50b/cpt_algo_3b/clean/cpt__en__cosmopedia_v2",
            ]) {
                tasks.push(IngestTask {
                    lane: "en_wiki_cosmo",
                    kind: TaskKind::CleanZst,
                    path: p,
                    source: "wikimedia/wikipedia+cosmopedia".into(),
                    revision: "3ba9d605774198c5868892d7a8deda78031a781f".into(),
                    license: "CC-BY-SA-4.0 / Apache-2.0".into(),
                    language: "en",
                    domain: "en_wiki_cosmo",
                    is_python_ast: false,
                    min_tok: 192,
                    max_tok: 16384,
                    soft_tok_cap: None,
                });
            }
        }
        other => anyhow::bail!("Unknown CPT v5 lane: {other}"),
    }
    Ok(tasks)
}

struct PartWriter {
    raw: BufWriter<File>,
    ix: BufWriter<File>,
    pool: BufWriter<File>,
    ast: BufWriter<File>,
    drops: BTreeMap<&'static str, usize>,
    total_tokens: usize,
    rows_in: usize,
    kept: usize,
    checks: usize,
    offset: usize,
    long_tokens: usize,
}

impl PartWriter {
    fn create(prefix: &str) -> Result<Self> {
        Ok(Self {
            raw: BufWriter::with_capacity(1 << 20, File::create(format!("{prefix}.u16"))?),
            ix: BufWriter::new(File::create(format!("{prefix}.valid"))?),
            pool: BufWriter::with_capacity(1 << 20, File::create(format!("{prefix}.pool"))?),
            ast: BufWriter::new(File::create(format!("{prefix}.ast"))?),
            drops: BTreeMap::new(),
            total_tokens: 0,
            rows_in: 0,
            kept: 0,
            checks: 0,
            offset: 0,
            long_tokens: 0,
        })
    }

    fn reject(&mut self, why: &'static str) {
        *self.drops.entry(why).or_insert(0) += 1;
    }

    fn flush(mut self) -> Result<Value> {
        self.raw.flush()?;
        self.ix.flush()?;
        self.pool.flush()?;
        self.ast.flush()?;
        Ok(json!({
            "rows_in": self.rows_in,
            "kept": self.kept,
            "tokens": self.total_tokens,
            "long_tokens": self.long_tokens,
            "tokenizer_checks": self.checks,
            "drops": self.drops,
        }))
    }
}

fn has_cpp_leak_py(s: &str) -> bool {
    s.contains("#include <") || s.contains("std::vector<") || s.contains("int main()")
}

fn process_candidate(
    w: &mut PartWriter,
    task: &IngestTask,
    text: &str,
    sol_opt: Option<&str>,
    source: &str,
    revision: &str,
    license: &str,
    source_id: &str,
    upstream_shard: &str,
    upstream_component: &str,
    exact_prior: &prior::ExactPrior,
    ho: &V3DecontamIndex,
    id_filter: &IdentityFilter,
    teach_ac: &AhoCorasick,
    tests_ac: &AhoCorasick,
    algo_ac: &AhoCorasick,
    discrete_ac: &AhoCorasick,
    web_spam_ac: &AhoCorasick,
) -> Result<bool> {
    let trimmed = text.trim();
    if trimmed.len() < 200 {
        w.reject("too_short_chars");
        return Ok(false);
    }
    let uid = hash(trimmed.as_bytes());
    if exact_prior.contains(uid) {
        w.reject("prior_fp128");
        return Ok(false);
    }

    // Hard global hygiene gates (all 11 lanes)
    if forbidden(trimmed)
        || has_special_token_or_corrupt(trimmed)
        || has_refusal_or_missing_ctx(trimmed)
        || has_unclosed_code_fence(trimmed)
    {
        w.reject("forbidden_or_corrupt");
        return Ok(false);
    }
    if id_filter.is_contaminated(trimmed, false) {
        w.reject("identity");
        return Ok(false);
    }
    if has_content_repetition(trimmed) {
        w.reject("content_repetition");
        return Ok(false);
    }

    let is_code_lane = matches!(task.lane, "l3_py" | "l3_cpp" | "l2_py" | "cp_py" | "codeio");
    let is_math_lane = matches!(task.lane, "ud_math_l3" | "finemath4");
    let is_en_lane = matches!(task.lane, "ufw_l3_ms" | "ufw_l3_qa" | "en_prose" | "en_wiki_cosmo");

    if (is_code_lane || is_math_lane) && has_chatter_or_scaffold(trimmed) {
        w.reject("chatter_or_scaffold");
        return Ok(false);
    }
    if (is_code_lane || is_math_lane) && has_image_or_diagram_dep(trimmed, is_math_lane) {
        w.reject("diagram_dep");
        return Ok(false);
    }
    if is_en_lane {
        if !is_mostly_english(trimmed) {
            w.reject("non_english");
            return Ok(false);
        }
        if web_spam_ac.is_match(trimmed) {
            w.reject("web_spam");
            return Ok(false);
        }
    }

    // Lane-specific structural gates
    let base_score: i32;
    let family: &str;
    let mut py_code_for_ast: Option<String> = None;
    let mut code_h: u128 = 0;

    if task.lane == "l3_py" {
        if has_cpp_leak_py(trimmed) || trimmed.contains("####") {
            w.reject("noise_or_cpp_leak");
            return Ok(false);
        }
        if !trimmed.contains("def ") || !trimmed.contains("return ") {
            w.reject("no_python_fn");
            return Ok(false);
        }
        family = algo_family(trimmed);
        if family == "fundamentals" && !algo_ac.is_match(trimmed) {
            w.reject("weak_algo");
            return Ok(false);
        }
        if !teach_ac.is_match(trimmed) && !tests_ac.is_match(trimmed) {
            w.reject("no_teach_or_test");
            return Ok(false);
        }
        let py_slice_opt = sol_opt
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.contains("def "))
            .map(str::to_string)
            .or_else(|| extract_python_slice(trimmed));
        let Some(py_slice) = py_slice_opt else {
            w.reject("no_python_slice");
            return Ok(false);
        };
        code_h = norm_code(&py_slice);
        py_code_for_ast = Some(py_slice);
        base_score = 10
            + if family != "fundamentals" { 10 } else { 0 }
            + if teach_ac.is_match(trimmed) { 4 } else { 0 }
            + if tests_ac.is_match(trimmed) { 2 } else { 0 };
    } else if task.lane == "l3_cpp" {
        if trimmed.contains("####") {
            w.reject("noise");
            return Ok(false);
        }
        let code_body = sol_opt.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(trimmed);
        if !code_body.contains('{')
            || !code_body.contains('}')
            || !code_body.contains("return")
            || code_body.matches('{').count() != code_body.matches('}').count()
        {
            w.reject("no_cpp_solution");
            return Ok(false);
        }
        family = algo_family(trimmed);
        if family == "fundamentals" && !algo_ac.is_match(trimmed) {
            w.reject("weak_algo");
            return Ok(false);
        }
        code_h = norm_code(code_body);
        base_score = 8
            + if family != "fundamentals" { 10 } else { 0 }
            + if teach_ac.is_match(trimmed) { 4 } else { 0 };
    } else if task.lane == "l2_py" {
        if has_cpp_leak_py(trimmed) || trimmed.contains("```") || trimmed.contains("####") {
            w.reject("noise_or_fence");
            return Ok(false);
        }
        if !trimmed.contains("def ") || !trimmed.contains("return ") {
            w.reject("no_python_fn");
            return Ok(false);
        }
        family = algo_family(trimmed);
        let Some(py_slice) = extract_python_slice(trimmed) else {
            w.reject("no_python_slice");
            return Ok(false);
        };
        code_h = norm_code(&py_slice);
        py_code_for_ast = Some(py_slice);
        base_score = 6
            + if family != "fundamentals" { 8 } else { 0 }
            + if algo_ac.is_match(trimmed) { 4 } else { 0 }
            + if trimmed.len() >= 12000 { 4 } else { 0 };
    } else if task.lane == "cp_py" {
        family = algo_family(trimmed);
        let Some(py_slice) = extract_python_slice(trimmed) else {
            w.reject("no_python_slice");
            return Ok(false);
        };
        code_h = norm_code(&py_slice);
        py_code_for_ast = Some(py_slice);
        base_score = 12 + if family != "fundamentals" { 8 } else { 0 };
    } else if task.lane == "codeio" {
        family = algo_family(trimmed);
        code_h = norm_text(trimmed);
        base_score = 10 + if family != "fundamentals" { 6 } else { 0 };
    } else if is_math_lane {
        if !trimmed.contains('=') {
            w.reject("no_equation");
            return Ok(false);
        }
        let is_disc = discrete_ac.is_match(trimmed);
        family = if is_disc { "discrete" } else { "math_general" };
        base_score = 6
            + if is_disc { 10 } else { 0 }
            + if trimmed.contains("Proof") || trimmed.contains("Theorem") || trimmed.contains("induction") {
                4
            } else {
                0
            };
    } else {
        // English comprehension & prose lanes
        family = if discrete_ac.is_match(trimmed) || algo_ac.is_match(trimmed) {
            "stem_en"
        } else {
            "general_en"
        };
        base_score = 6 + if family == "stem_en" { 5 } else { 0 };
    }

    // Holdout decontamination (all 18,814 controls)
    if ho.is_contaminated(trimmed, None) {
        w.reject("holdout");
        return Ok(false);
    }

    // Tokenize with exact V3 BPE + periodic oracle check
    let do_check = w.kept == 0 || w.rows_in % 2048 == 0;
    let ids = encode(trimmed, do_check);
    let nt = ids.len();
    if !(task.min_tok..=task.max_tok).contains(&nt) {
        w.reject("token_length");
        return Ok(false);
    }
    if ids[1..nt - 1].iter().any(|&x| !(36..24576).contains(&x)) {
        w.reject("special_token_id");
        return Ok(false);
    }
    if do_check {
        w.checks += 1;
    }

    let uid_hex = format!("{uid:032x}");
    let rec = json!({
        "text": trimmed,
        "token_count": nt,
        "text_id": uid_hex,
        "source": source,
        "source_revision": revision,
        "license": license,
        "source_id": source_id,
        "upstream_shard": upstream_shard,
        "upstream_component": upstream_component,
        "stage": "cpt_v5",
        "language": task.language,
        "domain": task.domain,
        "component_id": task.lane,
        "algorithm_hint": family,
    });
    let line_b = serde_json::to_vec(&rec)?;
    let bin: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
    w.raw.write_all(&bin)?;

    let ph = prompt_key(trimmed);
    let nh = norm_text(trimmed);
    writeln!(
        w.ix,
        "{}\t{}\t{:016x}\t{:032x}\t{:032x}\t{}\t{}\t{}\t{}\t{}",
        w.offset,
        line_b.len(),
        ph,
        code_h,
        nh,
        family,
        base_score,
        w.total_tokens,
        nt,
        uid_hex
    )?;
    w.pool.write_all(&line_b)?;
    w.pool.write_all(b"\n")?;
    w.offset += line_b.len() + 1;

    if task.is_python_ast {
        if let Some(code_str) = py_code_for_ast {
            writeln!(
                w.ast,
                "{}",
                json!({"idx": w.kept, "content": format!("```python\n{code_str}\n```")})
            )?;
        }
    }

    if nt > 4096 {
        w.long_tokens += nt;
    }
    w.total_tokens += nt;
    w.kept += 1;
    Ok(true)
}

fn run_one_task(
    task: &IngestTask,
    idx: usize,
    exact_prior: &prior::ExactPrior,
    ho: &V3DecontamIndex,
    id_filter: &IdentityFilter,
    teach_ac: &AhoCorasick,
    tests_ac: &AhoCorasick,
    algo_ac: &AhoCorasick,
    discrete_ac: &AhoCorasick,
    web_spam_ac: &AhoCorasick,
) -> Result<Value> {
    let dir = lane_dir(task.lane);
    let prefix = format!("{dir}/{idx:04}");
    let mut w = PartWriter::create(&prefix)?;
    let shard_name = task
        .path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    match task.kind {
        TaskKind::ParquetCodeL3
        | TaskKind::ParquetUltraFineWebL3Ms
        | TaskKind::ParquetUltraFineWebL3Qa
        | TaskKind::ParquetEnglishRaw => {
            let file = File::open(&task.path)
                .with_context(|| format!("open parquet {}", task.path.display()))?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)?
                .with_batch_size(4096);
            let schema = builder.schema().clone();
            let col_names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();

            let c_full = find_col_idx(&col_names, &["full_content", "rewritten_text", "text", "content"]);
            let c_content = find_col_idx(&col_names, &["content", "text"]);
            let c_sol = find_col_idx(&col_names, &["solution"]);
            let c_q = find_col_idx(&col_names, &["question", "prompt", "instruction", "query"]);
            let c_a = find_col_idx(&col_names, &["answer", "response", "output"]);
            let c_id = find_col_idx(&col_names, &["uuid", "uid", "id", "doc_id", "url"]);

            let reader = builder.build()?;
            'batches: for batch in reader {
                let batch = batch?;
                let n = batch.num_rows();
                for row in 0..n {
                    w.rows_in += 1;
                    let owned: String;
                    let text_opt: Option<&str> = match task.kind {
                        TaskKind::ParquetUltraFineWebL3Qa => {
                            if let (Some(qi), Some(ai)) = (c_q, c_a) {
                                match (col_str(batch.column(qi).as_ref(), row), col_str(batch.column(ai).as_ref(), row)) {
                                    (Some(q), Some(a)) if !q.trim().is_empty() && !a.trim().is_empty() => {
                                        owned = format!("Question: {}\n\nAnswer: {}", q.trim(), a.trim());
                                        Some(owned.as_str())
                                    }
                                    _ => None,
                                }
                            } else if let Some(ti) = c_full.or(c_content) {
                                col_str(batch.column(ti).as_ref(), row)
                            } else {
                                None
                            }
                        }
                        _ => {
                            let first = c_full.and_then(|ci| col_str(batch.column(ci).as_ref(), row)).filter(|s| !s.trim().is_empty());
                            first.or_else(|| c_content.and_then(|ci| col_str(batch.column(ci).as_ref(), row)))
                        }
                    };
                    let Some(text) = text_opt else {
                        w.reject("missing_text");
                        continue;
                    };
                    let sol_opt = c_sol.and_then(|ci| col_str(batch.column(ci).as_ref(), row));
                    let sid = c_id
                        .and_then(|ci| col_str(batch.column(ci).as_ref(), row))
                        .unwrap_or("");
                    process_candidate(
                        &mut w,
                        task,
                        text,
                        sol_opt,
                        &task.source,
                        &task.revision,
                        &task.license,
                        sid,
                        &shard_name,
                        task.lane,
                        exact_prior,
                        ho,
                        id_filter,
                        teach_ac,
                        tests_ac,
                        algo_ac,
                        discrete_ac,
                        web_spam_ac,
                    )?;
                    if let Some(cap) = task.soft_tok_cap {
                        if w.total_tokens >= cap {
                            break 'batches;
                        }
                    }
                }
            }
        }
        TaskKind::CleanZst => {
            let src = BufReader::with_capacity(
                1 << 20,
                zstd::Decoder::new(File::open(&task.path)?)?,
            );
            for line in src.lines() {
                let line = line?;
                w.rows_in += 1;
                let v: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => {
                        w.reject("bad_json");
                        continue;
                    }
                };
                let text = v["text"].as_str().unwrap_or("");
                let s_src = v["source"].as_str().unwrap_or(&task.source);
                let s_rev = v["source_revision"].as_str().unwrap_or(&task.revision);
                let s_lic = v["license"].as_str().unwrap_or(&task.license);
                let s_id = v["source_id"].as_str().unwrap_or("");
                let s_sh = v["upstream_shard"].as_str().unwrap_or(&shard_name);
                let s_comp = v["component_id"].as_str().unwrap_or(task.lane);
                process_candidate(
                    &mut w,
                    task,
                    text,
                    None,
                    s_src,
                    s_rev,
                    s_lic,
                    s_id,
                    s_sh,
                    s_comp,
                    exact_prior,
                    ho,
                    id_filter,
                    teach_ac,
                    tests_ac,
                    algo_ac,
                    discrete_ac,
                    web_spam_ac,
                )?;
            }
        }
        TaskKind::CptV4Pool => {
            let bad_path = task.path.with_extension("bad");
            let bad_set: HashSet<usize> = if bad_path.is_file() {
                fs::read_to_string(&bad_path)?
                    .split_whitespace()
                    .filter_map(|x| x.parse::<usize>().ok())
                    .collect()
            } else {
                HashSet::new()
            };
            let src = BufReader::with_capacity(1 << 20, File::open(&task.path)?);
            for (row_idx, line) in src.lines().enumerate() {
                let line = line?;
                w.rows_in += 1;
                if bad_set.contains(&row_idx) {
                    w.reject("prior_ast_bad");
                    continue;
                }
                let v: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => {
                        w.reject("bad_json");
                        continue;
                    }
                };
                let q = v["q"].as_str().unwrap_or("").trim();
                let a = v["a"].as_str().unwrap_or("").trim();
                if q.is_empty() || a.is_empty() {
                    w.reject("empty_qa");
                    continue;
                }
                // Deliberately omit `r` (Analysis/CoT traces) to keep 0 `### Analysis` / `<think>` markers
                let doc = format!("### Problem\n{q}\n\n### Solution\n{a}");
                let s_id = v["id"].as_str().unwrap_or("");
                let s_comp = v["src"].as_str().unwrap_or(task.lane);
                process_candidate(
                    &mut w,
                    task,
                    &doc,
                    None,
                    &task.source,
                    &task.revision,
                    &task.license,
                    s_id,
                    &shard_name,
                    s_comp,
                    exact_prior,
                    ho,
                    id_filter,
                    teach_ac,
                    tests_ac,
                    algo_ac,
                    discrete_ac,
                    web_spam_ac,
                )?;
            }
        }
    }

    let mut report = w.flush()?;
    report["path"] = json!(task.path.to_string_lossy());
    report["py"] = json!(task.is_python_ast);
    report["lane"] = json!(task.lane);
    Ok(report)
}

pub(crate) fn run(lanes: &[String]) -> Result<()> {
    let t_all = Instant::now();
    let exact_prior = prior::ExactPrior::load()?;
    let ho = load_holdouts()?;
    let id_filter = IdentityFilter::new();

    let teach_ac = ac_ci(&[
        "time complexity", "space complexity", "complexity is", "the algorithm",
        "o(n", "o(m", "o(v", "o(log", "o(k", "o(1)", "the approach", "we use a",
        "the key insight", "algorithm runs", "this solution", "the idea is",
        "the core idea", "proof of correctness", "edge case", "invariant",
    ]);
    let tests_ac = ac_ci(&[
        "assert", "test case", "test_", "example usage", "expected output", "boundary case",
    ]);
    let algo_ac = ac_ci(&[
        "sorted array", "increasing subsequence", "linked list", "binary tree", "binary search",
        "longest substring", "subarray", "subsequence", "permutation", "combinations", "knapsack",
        "combinatorial", "shortest path", "sliding window", "priority_queue", "heapq", "prefix sum",
        "subtree", "traversal", "breadth first", "depth first", "graph ", "vertices", "binary heap",
        "topological", "two pointers", "intervals", "longest common", "prime", "palindrome",
        "connected components", "hash table", "hash map", "bfs", "dfs", "dynamic programming",
        "backtracking", "recursion", "divide and conquer", "convex hull", "fibonacci",
        "euclidean algorithm", "gcd(", "bitwise", "bitmask", "adjacency", "matrix", "flood fill",
        "inversion count", "merge sort", "quicksort", "disjoint", "prefix tree", "trie",
        "greedy", "monotonic", "modulo", "complexity", "algorithm", "optimal", "recurrence",
    ]);
    let discrete_ac = ac_ci(&[
        "pigeonhole", "inclusion-exclusion", "modular arithmetic", "modular inverse",
        "chinese remainder", "euclidean algorithm", "prime factorization", "generating function",
        "binomial coefficient", "number of ways", "how many ways", "recurrence relation",
        "combinatorics", "combinatorial", "graph theory", "bipartite", "number theory",
        "divisibility", "mathematical induction", "greatest common divisor", "least common multiple",
        "catalan number", "diophantine", "euler's theorem", "derangement", "permutation",
        "probability", "expected value", "theorem", "lemma", "corollary", "proof", "inequality",
    ]);
    let web_spam_ac = ac_ci(&[
        "accept all cookies", "we use cookies to", "cookie policy", "privacy policy | terms",
        "subscribe to our newsletter", "sign up for our newsletter", "all rights reserved ©",
        "click here to buy", "add to cart", "free shipping on orders", "lorem ipsum",
        "javascript is disabled", "enable javascript to view",
    ]);

    for lane in lanes {
        let t = Instant::now();
        let tasks = build_tasks_for_lane(lane)?;
        if tasks.is_empty() {
            eprintln!("[ingest] WARN: lane {lane} has 0 input files; skipping");
            continue;
        }
        let dir = lane_dir(lane);
        fs::create_dir_all(&dir)?;
        let done_cnt = AtomicUsize::new(0);
        let tok_cnt = AtomicUsize::new(0);
        let n_tasks = tasks.len();
        eprintln!("[ingest] starting lane={lane} ({n_tasks} files)...");

        let reports = tasks
            .par_iter()
            .enumerate()
            .map(|(i, task)| -> Result<Value> {
                let rep = run_one_task(
                    task,
                    i,
                    &exact_prior,
                    &ho,
                    &id_filter,
                    &teach_ac,
                    &tests_ac,
                    &algo_ac,
                    &discrete_ac,
                    &web_spam_ac,
                )?;
                let nt = tok_cnt.fetch_add(rep["tokens"].as_u64().unwrap_or(0) as usize, Ordering::Relaxed)
                    + rep["tokens"].as_u64().unwrap_or(0) as usize;
                let c = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 8 == 0 || c == n_tasks {
                    eprintln!(
                        "  [ingest:{lane}] {c}/{n_tasks} {:.1}s {:.1}M tok",
                        t.elapsed().as_secs_f64(),
                        nt as f64 / 1e6
                    );
                }
                Ok(rep)
            })
            .collect::<Result<Vec<_>>>()?;

        let total_tok: u64 = reports.iter().map(|r| r["tokens"].as_u64().unwrap_or(0)).sum();
        let total_long: u64 = reports.iter().map(|r| r["long_tokens"].as_u64().unwrap_or(0)).sum();
        let total_kept: u64 = reports.iter().map(|r| r["kept"].as_u64().unwrap_or(0)).sum();
        fs::write(
            format!("{dir}/valid.json"),
            serde_json::to_vec_pretty(&json!({
                "lane": lane,
                "kept": total_kept,
                "total": total_tok,
                "long_tokens": total_long,
                "elapsed_s": t.elapsed().as_secs_f64(),
                "parts": reports,
            }))?,
        )?;
        eprintln!(
            "[ingest] lane={lane} DONE in {:.1}s: kept={total_kept} total={:.1}M tok (4K-16K={:.1}M, {:.1}%)",
            t.elapsed().as_secs_f64(),
            total_tok as f64 / 1e6,
            total_long as f64 / 1e6,
            100.0 * total_long as f64 / (total_tok.max(1) as f64),
        );
    }
    eprintln!("[ingest] ALL requested lanes finished in {:.1}s", t_all.elapsed().as_secs_f64());
    Ok(())
}

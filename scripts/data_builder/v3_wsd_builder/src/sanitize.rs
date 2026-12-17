use crate::quality::token_length_bucket;
use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;
use tokenizers::Tokenizer;

static SANITIZE_TOK_BYTES: OnceLock<Vec<u8>> = OnceLock::new();

pub fn init_tokenizer_path(path: PathBuf) {
    let bytes = fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read tokenizer.json {:?}: {e}", path));
    let _ = SANITIZE_TOK_BYTES.set(bytes);
}

fn encode_v3_token_count(text: &str) -> Option<usize> {
    use std::cell::OnceCell;
    thread_local! {
        static TOK: OnceCell<Tokenizer> = OnceCell::new();
    }
    TOK.with(|c| {
        let tok = c.get_or_init(|| {
            let bytes = SANITIZE_TOK_BYTES.get().expect("tokenizer not initialized");
            Tokenizer::from_bytes(bytes).expect("failed to parse tokenizer.json")
        });
        tok.encode(text, false).ok().map(|e| e.len() + 2)
    })
}

/// Find the byte offset of the first top-level `def `, `async def `, or `class `
/// outside triple-quoted string literals, backing up over immediately preceding
/// `@decorator` lines so decorators stay attached to their target.
fn find_first_top_level_def_byte(text: &str) -> Option<usize> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut offsets: Vec<usize> = Vec::with_capacity(lines.len());
    let mut pos = 0usize;
    for l in &lines {
        offsets.push(pos);
        pos += l.len() + 1;
    }

    let mut in_triple_dq = false;
    let mut in_triple_sq = false;
    let mut def_idx: Option<usize> = None;

    for (idx, raw_line) in lines.iter().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if !in_triple_dq && !in_triple_sq {
            if line.starts_with("def ")
                || line.starts_with("async def ")
                || line.starts_with("class ")
            {
                def_idx = Some(idx);
                break;
            }
        }
        // Track triple-quote toggles on non-comment lines (best-effort scanner).
        let trimmed = line.trim_start();
        if !in_triple_dq && !in_triple_sq && trimmed.starts_with('#') {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i + 2 < bytes.len() {
            if !in_triple_sq && bytes[i] == b'"' && bytes[i + 1] == b'"' && bytes[i + 2] == b'"' {
                in_triple_dq = !in_triple_dq;
                i += 3;
                continue;
            }
            if !in_triple_dq && bytes[i] == b'\'' && bytes[i + 1] == b'\'' && bytes[i + 2] == b'\''
            {
                in_triple_sq = !in_triple_sq;
                i += 3;
                continue;
            }
            // Stop at inline comment when outside triple quotes.
            if !in_triple_dq && !in_triple_sq && bytes[i] == b'#' {
                break;
            }
            i += 1;
        }
    }

    let mut target = def_idx?;
    while target > 0 {
        let prev = lines[target - 1].trim_end_matches('\r');
        if prev.starts_with('@') {
            target -= 1;
        } else {
            break;
        }
    }
    Some(offsets[target])
}

/// Returns true if the code injects an unsolicited `raise ValueError` or `raise TypeError`
/// that is neither requested by the problem statement nor checked by any unit test.
pub fn is_unsolicited_value_or_type_error(text: &str) -> bool {
    let Some(def_off) = find_first_top_level_def_byte(text) else {
        return false;
    };
    let pre = &text[..def_off];
    let body = &text[def_off..];
    if !body.contains("raise ValueError") && !body.contains("raise TypeError") {
        return false;
    }
    // Keep if unit tests explicitly check ValueError / TypeError.
    if body.contains("except ValueError")
        || body.contains("except TypeError")
        || body.contains("except (ValueError")
        || body.contains("except (TypeError")
        || body.contains("raises(ValueError")
        || body.contains("raises(TypeError")
        || pre.contains("except ValueError")
        || pre.contains("except TypeError")
        || pre.contains("raises(ValueError")
        || pre.contains("raises(TypeError")
    {
        return false;
    }
    // Keep if problem specification mentions errors / exceptions / raising.
    let pre_low = pre.to_ascii_lowercase();
    for kw in [
        "valueerror",
        "typeerror",
        "raise ",
        "raises ",
        "raising ",
        "exception",
        "error",
    ] {
        if pre_low.contains(kw) {
            return false;
        }
    }
    true
}

/// Move a trailing L3 post-hoc `# Analysis / Edge cases / Complexity` comment block
/// from EOF to immediately before the first top-level `def`/`class` (and its decorators).
/// Returns `(new_text, moved)`.
pub fn reorder_trailing_analysis(text: &str) -> (String, bool) {
    let trimmed = text.trim_end();
    let Some(def_off) = find_first_top_level_def_byte(trimmed) else {
        return (trimmed.to_string(), false);
    };

    let lines: Vec<&str> = trimmed.split('\n').collect();
    let mut offsets: Vec<usize> = Vec::with_capacity(lines.len());
    let mut pos = 0usize;
    for l in &lines {
        offsets.push(pos);
        pos += l.len() + 1;
    }

    // Walk backwards over contiguous unindented `#` comments and blank lines.
    let mut tail_start_idx = lines.len();
    let mut hash_count = 0usize;
    let mut i = lines.len();
    while i > 0 {
        let l = lines[i - 1].trim_end_matches('\r');
        if l.starts_with('#') {
            hash_count += 1;
            tail_start_idx = i - 1;
            i -= 1;
        } else if l.trim().is_empty() {
            i -= 1;
        } else {
            break;
        }
    }

    if hash_count == 0 || tail_start_idx >= lines.len() {
        return (trimmed.to_string(), false);
    }

    let tail_off = offsets[tail_start_idx];
    // The trailing comment must strictly come AFTER the first def/class.
    if tail_off <= def_off {
        return (trimmed.to_string(), false);
    }

    let tail_block = trimmed[tail_off..].trim();
    if tail_block.len() < 120 && hash_count < 3 {
        return (trimmed.to_string(), false);
    }

    let tail_low = tail_block.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "# the solution",
        "# the problem",
        "# the core idea",
        "# the main algorithm",
        "# the key",
        "# this solution",
        "# this function",
        "# algorithm:",
        "# edge cases",
        "# time complexity",
        "# space complexity",
        "# approach:",
        "# complexity:",
        "# explanation:",
        "# note:",
        "# to solve",
        "# we can",
        "# we use",
        "# we need",
        "# first,",
        "# intuition",
        "# step-by-step",
        "# key observation",
        "# analysis:",
    ];
    if !MARKERS.iter().any(|m| tail_low.contains(m)) {
        return (trimmed.to_string(), false);
    }

    let pre = trimmed[..def_off].trim_end();
    let code_mid = trimmed[def_off..tail_off].trim_end();
    if code_mid.is_empty() {
        return (trimmed.to_string(), false);
    }

    let mut out = String::with_capacity(trimmed.len() + 4);
    if !pre.is_empty() {
        out.push_str(pre);
        out.push_str("\n\n");
    }
    out.push_str(tail_block);
    out.push_str("\n\n");
    out.push_str(code_mid);
    (out, true)
}

/// Safely convert eligible indented function/class `"""..."""` docstrings into `'''...'''`.
/// Guarantees AST equivalence by requiring:
///   1. Immediately follows a non-blank line ending with `:` (def/class header).
///   2. Starts with plain `"""` (not `r"""`/`f"""`/`b"""`).
///   3. Interior contains no `'''`, does not start or end with `'`, and does not end with `\`.
/// Returns `(new_text, converted_count)`.
pub fn convert_docstrings_to_single_quotes(text: &str) -> (String, usize) {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut converted = 0usize;
    let mut prev_nonblank_ends_colon = false;
    let mut i = 0usize;

    while i < lines.len() {
        let raw = lines[i];
        let line = raw.trim_end_matches('\r');
        let trimmed_start = line.trim_start();
        let indent_len = line.len() - trimmed_start.len();

        if prev_nonblank_ends_colon
            && indent_len > 0
            && trimmed_start.starts_with("\"\"\"")
        {
            let after_open = &trimmed_start[3..];
            // Single-line docstring: `"""..."""`
            if let Some(close_rel) = after_open.find("\"\"\"") {
                let interior = &after_open[..close_rel];
                let trailing = &after_open[close_rel + 3..];
                if trailing.trim().is_empty()
                    && !interior.contains("'''")
                    && !interior.starts_with('\'')
                    && !interior.ends_with('\'')
                    && !interior.ends_with('\\')
                {
                    out.push(format!(
                        "{}'''{}'''{}",
                        &line[..indent_len],
                        interior,
                        trailing
                    ));
                    converted += 1;
                    prev_nonblank_ends_colon = false;
                    i += 1;
                    continue;
                }
            } else {
                // Multi-line docstring: find closing `"""` on a subsequent line.
                let mut end_idx: Option<usize> = None;
                let mut end_col: usize = 0;
                for j in (i + 1)..lines.len() {
                    let lj = lines[j].trim_end_matches('\r');
                    if let Some(c) = lj.find("\"\"\"") {
                        end_idx = Some(j);
                        end_col = c;
                        break;
                    }
                }
                if let Some(ej) = end_idx {
                    let end_line = lines[ej].trim_end_matches('\r');
                    let trailing = &end_line[end_col + 3..];
                    // Collect interior text to verify safety.
                    let mut interior = String::new();
                    interior.push_str(after_open);
                    for k in (i + 1)..ej {
                        interior.push('\n');
                        interior.push_str(lines[k].trim_end_matches('\r'));
                    }
                    interior.push('\n');
                    interior.push_str(&end_line[..end_col]);

                    if trailing.trim().is_empty()
                        && !interior.contains("'''")
                        && !interior.starts_with('\'')
                        && !interior.ends_with('\'')
                        && !interior.ends_with('\\')
                    {
                        out.push(format!("{}'''{}", &line[..indent_len], after_open));
                        for k in (i + 1)..ej {
                            out.push(lines[k].trim_end_matches('\r').to_string());
                        }
                        out.push(format!("{}'''{}", &end_line[..end_col], trailing));
                        converted += 1;
                        prev_nonblank_ends_colon = false;
                        i = ej + 1;
                        continue;
                    }
                }
            }
        }

        out.push(line.to_string());
        if !trimmed_start.is_empty() && !trimmed_start.starts_with('#') {
            // Strip trailing inline comment before checking `:`.
            let code_part = trimmed_start.split('#').next().unwrap_or("").trim_end();
            prev_nonblank_ends_colon = code_part.ends_with(':');
        } else if !trimmed_start.is_empty() {
            prev_nonblank_ends_colon = false;
        }
        i += 1;
    }

    (out.join("\n"), converted)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SanitizeSummary {
    pub input_dir: String,
    pub output_dir: String,
    pub shards_processed: usize,
    pub input_rows: u64,
    pub kept_rows: u64,
    pub kept_tokens: u64,
    pub reordered_analysis_rows: u64,
    pub single_quote_docstring_rows: u64,
    pub dropped_unsolicited_raise_rows: u64,
    pub dropped_token_bounds_rows: u64,
    pub elapsed_secs: f64,
}

struct RowOutcome {
    line_out: Option<String>,
    tokens: u64,
    reordered: bool,
    single_quoted: bool,
    dropped_raise: bool,
    dropped_bounds: bool,
}

fn process_line(
    raw_line: &str,
    min_tokens: usize,
    max_tokens: usize,
    drop_unsolicited_raise: bool,
    single_quote_mod: u64,
) -> Result<RowOutcome> {
    let mut rec: Value = serde_json::from_str(raw_line)?;
    let Some(text_orig) = rec.get("text").and_then(|v| v.as_str()) else {
        return Ok(RowOutcome {
            line_out: None,
            tokens: 0,
            reordered: false,
            single_quoted: false,
            dropped_raise: false,
            dropped_bounds: true,
        });
    };

    if drop_unsolicited_raise && is_unsolicited_value_or_type_error(text_orig) {
        return Ok(RowOutcome {
            line_out: None,
            tokens: 0,
            reordered: false,
            single_quoted: false,
            dropped_raise: true,
            dropped_bounds: false,
        });
    }

    let (mut text, reordered) = reorder_trailing_analysis(text_orig);

    // Deterministic 1-in-N selection using original text_id hex hash.
    let mut single_quoted = false;
    if single_quote_mod > 0 {
        let tid_hex = rec.get("text_id").and_then(|v| v.as_str()).unwrap_or("");
        let fp = u128::from_str_radix(tid_hex, 16).unwrap_or(0);
        if (fp as u64) % single_quote_mod == 0 {
            let (new_t, n_conv) = convert_docstrings_to_single_quotes(&text);
            if n_conv > 0 {
                text = new_t;
                single_quoted = true;
            }
        }
    }

    let trimmed = text.trim();
    let new_tok = if reordered || single_quoted {
        encode_v3_token_count(trimmed).unwrap_or(0)
    } else {
        rec.get("token_count")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| encode_v3_token_count(trimmed).unwrap_or(0))
    };

    if new_tok < min_tokens || new_tok > max_tokens {
        return Ok(RowOutcome {
            line_out: None,
            tokens: 0,
            reordered,
            single_quoted,
            dropped_raise: false,
            dropped_bounds: true,
        });
    }

    if let Some(obj) = rec.as_object_mut() {
        if reordered || single_quoted {
            obj.insert("text".to_string(), Value::String(trimmed.to_string()));
            obj.insert("token_count".to_string(), Value::from(new_tok as u64));
        }
    }

    // Keep original `text_id` unchanged so cross-stage `exclude_fp128` dedup stays 100% exact!
    let serialized = serde_json::to_string(&rec)?;
    Ok(RowOutcome {
        line_out: Some(serialized),
        tokens: new_tok as u64,
        reordered,
        single_quoted,
        dropped_raise: false,
        dropped_bounds: false,
    })
}

pub fn run_sanitize_l3_dir(
    input_dir: &Path,
    output_dir: &Path,
    min_tokens: usize,
    max_tokens: usize,
    drop_unsolicited_raise: bool,
    single_quote_mod: u64,
) -> Result<SanitizeSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(output_dir)?;

    let mut zsts: Vec<PathBuf> = fs::read_dir(input_dir)
        .with_context(|| format!("read_dir {:?}", input_dir))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.ends_with(".jsonl.zst"))
                .unwrap_or(false)
        })
        .collect();
    zsts.sort();

    let mut tot_in = 0u64;
    let mut tot_kept = 0u64;
    let mut tot_toks = 0u64;
    let mut tot_reord = 0u64;
    let mut tot_sq = 0u64;
    let mut tot_drop_rve = 0u64;
    let mut tot_drop_b = 0u64;

    const BATCH_SIZE: usize = 4096;

    for zp in &zsts {
        let st0 = Instant::now();
        let fname = zp.file_name().unwrap().to_string_lossy().to_string();
        let stem = fname.strip_suffix(".jsonl.zst").unwrap();
        let in_stats_path = input_dir.join(format!("{stem}.stats.json"));
        let out_zst = output_dir.join(&fname);
        let out_stats_path = output_dir.join(format!("{stem}.stats.json"));
        let tmp_zst = output_dir.join(format!("{fname}.tmp"));

        let in_file = File::open(zp).with_context(|| format!("open {:?}", zp))?;
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(4 * 1024 * 1024, in_file))?;
        let reader = BufReader::with_capacity(4 * 1024 * 1024, dec);

        let out_file = File::create(&tmp_zst).with_context(|| format!("create {:?}", tmp_zst))?;
        let bw = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
        let mut enc = zstd::stream::write::Encoder::new(bw, 3)?;

        let mut hasher = Sha256::new();
        let mut s_in = 0u64;
        let mut s_kept = 0u64;
        let mut s_toks = 0u64;
        let mut s_reord = 0u64;
        let mut s_sq = 0u64;
        let mut s_drop_rve = 0u64;
        let mut s_drop_b = 0u64;
        let mut lb_rows: BTreeMap<String, u64> = BTreeMap::new();
        let mut lb_toks: BTreeMap<String, u64> = BTreeMap::new();

        let mut batch: Vec<String> = Vec::with_capacity(BATCH_SIZE);
        let mut flush_batch = |buf: &mut Vec<String>| -> Result<()> {
            if buf.is_empty() {
                return Ok(());
            }
            let outcomes: Vec<Result<RowOutcome>> = buf
                .par_iter()
                .map(|ln| {
                    process_line(
                        ln,
                        min_tokens,
                        max_tokens,
                        drop_unsolicited_raise,
                        single_quote_mod,
                    )
                })
                .collect();
            for res in outcomes {
                let o = res?;
                s_in += 1;
                if o.dropped_raise {
                    s_drop_rve += 1;
                    continue;
                }
                if o.dropped_bounds {
                    s_drop_b += 1;
                    continue;
                }
                if let Some(line) = o.line_out {
                    s_kept += 1;
                    s_toks += o.tokens;
                    if o.reordered {
                        s_reord += 1;
                    }
                    if o.single_quoted {
                        s_sq += 1;
                    }
                    let lb = token_length_bucket(o.tokens);
                    *lb_rows.entry(lb.to_string()).or_insert(0) += 1;
                    *lb_toks.entry(lb.to_string()).or_insert(0) += o.tokens;
                    hasher.update(line.as_bytes());
                    hasher.update(b"\n");
                    enc.write_all(line.as_bytes())?;
                    enc.write_all(b"\n")?;
                }
            }
            buf.clear();
            Ok(())
        };

        for line_res in reader.lines() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            batch.push(line);
            if batch.len() >= BATCH_SIZE {
                flush_batch(&mut batch)?;
            }
        }
        flush_batch(&mut batch)?;

        let mut bw_fin = enc.finish()?;
        bw_fin.flush()?;
        drop(bw_fin);
        if out_zst.exists() {
            fs::remove_file(&out_zst)?;
        }
        fs::rename(&tmp_zst, &out_zst)?;

        let sha_hex = format!("{:x}", hasher.finalize());
        let mut st_json: Value = if in_stats_path.exists() {
            serde_json::from_slice(&fs::read(&in_stats_path)?)?
        } else {
            serde_json::json!({})
        };
        if let Some(obj) = st_json.as_object_mut() {
            obj.insert("output_zst".to_string(), Value::String(out_zst.display().to_string()));
            obj.insert("output_sha256".to_string(), Value::String(sha_hex));
            obj.insert("kept_rows".to_string(), Value::from(s_kept));
            obj.insert("kept_tokens".to_string(), Value::from(s_toks));
            obj.insert("length_buckets".to_string(), serde_json::to_value(&lb_rows)?);
            obj.insert("length_bucket_tokens".to_string(), serde_json::to_value(&lb_toks)?);
            obj.insert(
                "sanitized".to_string(),
                serde_json::json!({
                    "input_rows": s_in,
                    "reordered_analysis_rows": s_reord,
                    "single_quote_docstring_rows": s_sq,
                    "dropped_unsolicited_raise_rows": s_drop_rve,
                    "dropped_token_bounds_rows": s_drop_b,
                    "elapsed_secs": st0.elapsed().as_secs_f64(),
                }),
            );
        }
        fs::write(&out_stats_path, serde_json::to_string_pretty(&st_json)?)?;

        tot_in += s_in;
        tot_kept += s_kept;
        tot_toks += s_toks;
        tot_reord += s_reord;
        tot_sq += s_sq;
        tot_drop_rve += s_drop_rve;
        tot_drop_b += s_drop_b;
    }

    Ok(SanitizeSummary {
        input_dir: input_dir.display().to_string(),
        output_dir: output_dir.display().to_string(),
        shards_processed: zsts.len(),
        input_rows: tot_in,
        kept_rows: tot_kept,
        kept_tokens: tot_toks,
        reordered_analysis_rows: tot_reord,
        single_quote_docstring_rows: tot_sq,
        dropped_unsolicited_raise_rows: tot_drop_rve,
        dropped_token_bounds_rows: tot_drop_b,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reorder_trailing_analysis_moves_before_def_and_decorator() {
        let src = "# Write a function foo(x).\n\nfrom math import sqrt\n\n@lru_cache\ndef foo(x):\n    \"\"\"Return sqrt.\"\"\"\n    return sqrt(x)\n\n# The solution is straightforward: compute the square root directly.\n# Edge cases: x == 0 returns 0.0; negative inputs are handled cleanly.\n# Time complexity: O(1) and space complexity: O(1).";
        let (out, moved) = reorder_trailing_analysis(src);
        assert!(moved);
        let idx_analysis = out.find("# The solution is straightforward").unwrap();
        let idx_dec = out.find("@lru_cache").unwrap();
        let idx_def = out.find("def foo(x):").unwrap();
        let idx_imp = out.find("from math import sqrt").unwrap();
        assert!(idx_imp < idx_analysis);
        assert!(idx_analysis < idx_dec);
        assert!(idx_dec < idx_def);
    }

    #[test]
    fn test_unsolicited_raise_valueerror_detection() {
        let unsol = "# Write a function pascal_row(n) that returns the n-th row.\ndef pascal_row(n):\n    if n < 0:\n        raise ValueError(\"n must be non-negative\")\n    return [1]";
        assert!(is_unsolicited_value_or_type_error(unsol));

        let sol_spec = "# Write a function topo(edges). If a cycle exists, raise ValueError.\ndef topo(edges):\n    raise ValueError(\"cycle\")";
        assert!(!is_unsolicited_value_or_type_error(sol_spec));

        let sol_test = "# Write a class Tracker.\ndef add(x):\n    raise ValueError(\"empty\")\ntry:\n    add(1)\nexcept ValueError:\n    pass";
        assert!(!is_unsolicited_value_or_type_error(sol_test));
    }

    #[test]
    fn test_convert_docstrings_to_single_quotes() {
        let src = "def f(x):\n    \"\"\"Compute x + 1.\n\n    Args:\n        x: int\n    \"\"\"\n    return x + 1\n\ndef g(y):\n    \"\"\"Don't convert if ''' inside.\"\"\"\n    return y";
        let (out, n) = convert_docstrings_to_single_quotes(src);
        assert_eq!(n, 1);
        assert!(out.contains("    '''Compute x + 1."));
        assert!(out.contains("    '''\n    return x + 1"));
        assert!(out.contains("\"\"\"Don't convert if ''' inside.\"\"\""));
    }

    #[test]
    fn test_convert_docstrings_skips_trailing_single_quote() {
        let src = "def f():\n    \"\"\"Ends with quote'\"\"\"\n    return 1";
        let (out, n) = convert_docstrings_to_single_quotes(src);
        assert_eq!(n, 0);
        assert_eq!(out, src);
    }
}

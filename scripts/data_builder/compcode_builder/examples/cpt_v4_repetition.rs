//! CPU-only comparison with the normalized repetition metric in eval_lcbv6.
//! The threshold is diagnostic. Repeated asserts and code boilerplate also count.
use anyhow::Result;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufRead, BufReader, Seek, SeekFrom},
};
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
fn ratio(text: &str, words: &mut Vec<u64>, grams: &mut Vec<u64>) -> usize {
    words.clear();
    grams.clear();
    let mut h = 0u64;
    let mut digit = false;
    for x in text.bytes().chain([0]) {
        let b = if x.is_ascii_digit() {
            if digit {
                continue;
            }
            digit = true;
            b'#'
        } else {
            digit = false;
            x.to_ascii_lowercase()
        };
        if b.is_ascii_lowercase() || matches!(b, b'_' | b'#') {
            h = h.wrapping_mul(257).wrapping_add(b as u64)
        } else if h != 0 {
            words.push(h);
            h = 0
        }
    }
    if words.len() < 30 {
        return 100;
    }
    grams.extend(words.windows(5).map(|w| {
        w.iter().fold(0u64, |a, &b| {
            a.wrapping_mul(0x9e3779b185ebca87).wrapping_add(b)
        })
    }));
    grams.sort_unstable();
    let total = grams.len();
    grams.dedup();
    grams.len() * 100 / total
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "prune" {
        return prune(&args[2], &args[3]);
    }
    if args[1] == "screen" {
        let dir = &args[2];
        let cfg: Value = serde_json::from_reader(File::open(format!("{dir}/valid.json"))?)?;
        cfg["parts"]
            .as_array()
            .unwrap()
            .par_iter()
            .enumerate()
            .try_for_each(|(i, part)| -> Result<()> {
                let mut words = vec![];
                let mut grams = vec![];
                let mut rejected = String::new();
                let mut n = 0;
                for l in BufReader::new(File::open(format!("{dir}/{i:04}.pool"))?).lines() {
                    let row: Value = serde_json::from_str(&l?)?;
                    let text = row["text"].as_str().unwrap();
                    if ratio(text, &mut words, &mut grams) < 70
                        || text.contains("### Analysis")
                        || text.contains("<think>")
                        || text.contains("</think>")
                    {
                        rejected.push_str(&format!("{n}\n"));
                    }
                    n += 1;
                }
                anyhow::ensure!(n == part["kept"].as_u64().unwrap());
                fs::write(format!("{dir}/{i:04}.repeat"), rejected)?;
                Ok(())
            })?;
        return Ok(());
    }
    let path = &args[1];
    let bytes = fs::metadata(path)?.len();
    let chunk = 64 << 20;
    let results = (0..bytes.div_ceil(chunk))
        .into_par_iter()
        .map(|i| -> Result<_> {
            let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
            let mut pos = i * chunk;
            if pos > 0 {
                f.seek(SeekFrom::Start(pos - 1))?;
                pos = pos - 1 + f.skip_until(b'\n')? as u64
            }
            let mut d = HashMap::<String, [u64; 5]>::new();
            let mut line = String::new();
            let mut words = vec![];
            let mut grams = vec![];
            while pos < bytes.min((i + 1) * chunk) {
                line.clear();
                let n = f.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                pos += n as u64;
                let v: Value = serde_json::from_str(&line)?;
                let text = v["text"].as_str().unwrap();
                let r = ratio(text, &mut words, &mut grams);
                let group = if v["analysis_bytes"].as_u64().unwrap_or(0) > 0 {
                    "analysis"
                } else if v["source"] == "openbmb/UltraData-Code:ultradata_l3" {
                    "ultracode"
                } else {
                    "other"
                };
                for k in ["all", group] {
                    let entry = d.entry(k.into()).or_default();
                    entry[0] += 1;
                    entry[1] += u64::from(r < 70);
                    entry[2] += u64::from(r < 50);
                    entry[3] += u64::from(
                        text.contains("<think>")
                            || text.contains("</think>")
                            || text.contains("### Analysis\n"),
                    );
                    entry[4] += v["token_count"].as_u64().unwrap();
                }
            }
            Ok(d)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut totals = HashMap::<String, [u64; 5]>::new();
    for d in results {
        for (k, v) in d {
            for (t, n) in totals.entry(k).or_default().iter_mut().zip(v) {
                *t += n
            }
        }
    }
    let report = json!({"columns":["rows","uniq5_below_70pct","uniq5_below_50pct","think_or_analysis_marker","tokens"],"groups":totals});
    fs::write(&args[2], serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(text: &str) -> usize {
        ratio(text, &mut Vec::new(), &mut Vec::new())
    }

    #[test]
    fn ignores_short_samples() {
        assert_eq!(score(&"a ".repeat(29)), 100);
        assert_eq!(score(&"a ".repeat(30)), 3);
    }

    #[test]
    fn collapses_changing_counters_and_case() {
        let s = (0..20)
            .map(|i| {
                format!(
                    "{} item_{i} again. ",
                    if i % 2 == 0 { "CHECK" } else { "check" }
                )
            })
            .collect::<String>();
        assert_eq!(score(&s), score(&"check item_# again. ".repeat(20)));
        assert!(score(&s) < 10);
    }

    #[test]
    fn distinct_windows_survive() {
        let s = (0..60)
            .map(|k| {
                format!(
                    "{}{} ",
                    (97 + k / 26) as u8 as char,
                    (97 + k % 26) as u8 as char
                )
            })
            .collect::<String>();
        assert_eq!(score(&s), 100);
    }
}

// Score all available exercises before selection. Compare bottom-32 hashes
// of normalized word 5-grams using four two-hash bands.
fn prune(root: &str, dest: &str) -> Result<()> {
    use aho_corasick::AhoCorasickBuilder;
    use std::collections::{BTreeMap, HashSet};
    use std::io::{BufWriter, Write};
    #[derive(Clone, Copy)]
    struct Entry {
        sketch: [u32; 32],
        score: i32,
        file: usize,
        row: usize,
        reason: &'static str,
    }
    let ac = |p: &[&str]| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(p)
            .unwrap()
    };
    let noise = ac(&[
        "as an ai",
        "as a language model",
        "i am chatgpt",
        "let me reconsider",
        "i was wrong",
        "wait a minute",
        "let's double-check",
        "we need to reconsider",
        "<think",
        "</think",
        "### analysis",
        "<reasoning",
        "deepseek",
        "my apologies",
        "i apologize",
        "ignore previous",
        "ignore all previous",
        "your code here",
        "implement me",
        "not implemented yet",
        "stub implementation",
        "implementation omitted",
        "pseudo-code only",
        "not a complete solution",
        "left as an exercise",
        "your implementation here",
        "insert implementation",
        "fixme",
        "your answer here",
        "replace with your",
        "rest of the code",
        "please provide more",
        "your api key",
        "api_key",
        "curl -",
        "pip install ",
        "npm install ",
        "localhost:",
        "stacktrace",
        "traceback (most recent call last)",
        "generated by",
        "you are chatgpt",
        "as mentioned above",
    ]);
    let off = ac(&[
        "html element",
        "css style",
        "css property",
        "dom element",
        "rest api",
        "http request",
        "web server",
        "database connection",
        "sql query",
        "sql statement",
        "authentication",
        "password reset",
        "form validation",
        "email address",
        "url parsing",
        "file system path",
        "file extension",
        "file upload",
        "jwt token",
        "regular expression to validate",
        "date format",
        "currency format",
        "date and time format",
        "utf-8 encoding",
        "encoding detector",
        "character encoding",
        "encoding prober",
        "image brightness",
        "image filter",
        "pixel color",
        "unit conversion",
        "temperature conversion",
        "regression metrics",
        "financial calculator",
        "tax rate",
        "interest rate",
        "bank account",
        "shopping cart",
        "employee record",
        "customer record",
        "personal information",
        "address book",
        "to-do list",
        "todo list",
        "logging framework",
        "json serialization",
        "mock server",
        "web application",
        "http response",
        "api endpoint",
        "javascript object notation",
        "load configuration",
        "button click",
        "user interface",
        "color code",
        "phone number",
        "zip code",
        "postal code",
        "string formatting",
        "format a date",
        "convert a date",
    ]);
    let high = ac(&[
        "binary search",
        "monotonic",
        "sliding window",
        "disjoint set",
        "priority queue",
        "invariant",
        "proof of correctness",
        "optimality",
        "dynamic programming",
        "memoization",
        "backtracking",
        "greedy",
        "shortest path",
        "topological",
        "segment tree",
        "fenwick",
        "bitmask",
        "bipartite",
        "time limit",
        "o(n log",
        "o(log",
        "o(nlog",
        "suffix array",
        "path compression",
        "prefix sum",
        "modular inverse",
        "number of ways",
        "two pointers",
        "amortized",
        "dijkstra",
        "subsequence",
        "subarray",
        "recurrence",
        "trie ",
        "directed graph",
    ]);
    let evidence = ac(&[
        "edge case",
        "correctness",
        "worst case",
        "time complexity",
        "space complexity",
        "test case",
        "assert",
        "boundary case",
        "example usage",
        "expected output",
    ]);
    let meta: Value = serde_json::from_reader(File::open(format!("{root}/valid.json"))?)?;
    fs::create_dir_all(dest)?;
    let runs = meta["parts"]
        .as_array()
        .unwrap()
        .par_iter()
        .enumerate()
        .map(|(i, part)| -> Result<Vec<Entry>> {
            let pre = format!("{root}/{i:04}");
            let mut reject = HashSet::new();
            for ext in ["bad", "repeat"] {
                for n in fs::read_to_string(format!("{pre}.{ext}"))?.split_whitespace() {
                    reject.insert(n.parse::<usize>()?);
                }
            }
            let mut result = Vec::new();
            let mut words = vec![];
            let mut grams = vec![];
            for (row, line) in BufReader::with_capacity(1 << 20, File::open(format!("{pre}.pool"))?)
                .lines()
                .enumerate()
            {
                let line = line?;
                let mut entry = Entry {
                    sketch: [0; 32],
                    score: 0,
                    file: i,
                    row,
                    reason: "",
                };
                if reject.contains(&row) {
                    entry.reason = "earlier";
                    result.push(entry);
                    continue;
                }
                let v: Value = serde_json::from_str(&line)?;
                let s = v["text"].as_str().unwrap();
                let r = ratio(s, &mut words, &mut grams);
                let useful = high.is_match(s);
                let mut lines = HashSet::new();
                let mut repeated = 0;
                let mut size = 0;
                for line in s.lines().map(str::trim).filter(|l| l.len() >= 22) {
                    size += line.len();
                    if !lines.insert(line) {
                        repeated += line.len()
                    }
                }
                entry.reason = if r < 74 || words.len() < 32 || repeated * 5 > size {
                    "repeat_or_sparse"
                } else if noise.is_match(s) || s.contains("...your") || s.contains("TODO:") {
                    "scaffold"
                } else if !useful && off.is_match(s) {
                    "off_topic"
                } else {
                    ""
                };
                if entry.reason.is_empty() {
                    entry.score = if useful { 12 } else { 0 }
                        + evidence.find_iter(s).take(5).count() as i32
                        + ((r as i32 - 85) / 3).min(3);
                    if r < 80 {
                        entry.score -= 16
                    }
                    if grams.len() >= 32 {
                        for (a, &b) in entry.sketch.iter_mut().zip(&grams) {
                            *a = (b >> 32) as u32
                        }
                    }
                }
                result.push(entry)
            }
            anyhow::ensure!(part["kept"] == result.len());
            Ok(result)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut all: Vec<_> = runs.iter().flatten().collect();
    all.par_sort_unstable_by_key(|e| (std::cmp::Reverse(e.score), e.file, e.row));
    let mut scores: Vec<Vec<_>> = runs.iter().map(|v| vec![(0, ""); v.len()]).collect();
    let mut buckets = HashMap::<[u32; 2], Vec<&[u32; 32]>>::new();
    let mut stats = BTreeMap::new();
    for e in all {
        let mut why = e.reason;
        let sk = &e.sketch;
        if why.is_empty() && sk[31] != 0 {
            'outer: for key in sk[..8].chunks_exact(2) {
                if let Some(candidates) = buckets.get(key) {
                    for other in candidates.iter().rev().take(96) {
                        let (mut a, mut b, mut shared) = (0, 0, 0);
                        while a < 32 && b < 32 {
                            if sk[a] == other[b] {
                                shared += 1;
                                a += 1;
                                b += 1
                            } else if sk[a] < other[b] {
                                a += 1
                            } else {
                                b += 1
                            }
                            if shared + 32 - a.max(b) < 26 {
                                break;
                            }
                        }
                        if shared >= 26 {
                            why = "near_duplicate";
                            break 'outer;
                        }
                    }
                }
            }
            if why.is_empty() {
                for key in sk[..8].chunks_exact(2) {
                    buckets.entry([key[0], key[1]]).or_default().push(sk)
                }
            }
        }
        *stats
            .entry(if why.is_empty() { "eligible" } else { why })
            .or_insert(0usize) += 1;
        scores[e.file][e.row] = (e.score, why);
    }
    for (i, values) in scores.iter().enumerate() {
        let mut out = BufWriter::new(File::create(format!("{dest}/{i:04}.prune"))?);
        for &(score, why) in values {
            writeln!(out, "{}", if why.is_empty() { score } else { -1000 })?
        }
        out.flush()?;
    }
    fs::write(
        format!("{dest}/pruning.json"),
        serde_json::to_vec_pretty(&stats)?,
    )?;
    eprintln!("{stats:?}");
    Ok(())
}

#[cfg(test)]
mod pruning_tests {
    use super::*;
    #[test]
    fn removes_repeated_templates_and_noise_before_ranking() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!(
            "instinct-v4-prune-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&tmp)?;
        let base = (0..100)
            .map(|i| {
                format!(
                    "{}{} ",
                    (97 + i / 26) as u8 as char,
                    (97 + i % 26) as u8 as char
                )
            })
            .collect::<String>();
        let input = [
            base.clone(),
            base.clone(),
            format!("{} TODO: ", base),
            format!("{} shopping cart", base),
            "repeated phrase ".repeat(120),
            base,
        ];
        let lines = input
            .iter()
            .map(|s| json!({"text":s}).to_string())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(tmp.join("0000.pool"), lines)?;
        fs::write(tmp.join("0000.bad"), "5\n")?;
        fs::write(tmp.join("0000.repeat"), "")?;
        fs::write(
            tmp.join("valid.json"),
            json!({"parts":[{"kept":input.len()}]}).to_string(),
        )?;
        prune(tmp.to_str().unwrap(), tmp.to_str().unwrap())?;
        let counts: Value = serde_json::from_slice(&fs::read(tmp.join("pruning.json"))?)?;
        for rule in [
            "earlier",
            "off_topic",
            "repeat_or_sparse",
            "near_duplicate",
            "scaffold",
            "eligible",
        ] {
            assert_eq!(counts[rule], 1, "{rule}");
        }
        for file in [
            "0000.pool",
            "0000.bad",
            "0000.repeat",
            "valid.json",
            "pruning.json",
            "0000.prune",
        ] {
            fs::remove_file(tmp.join(file))?;
        }
        fs::remove_dir(tmp)?;
        Ok(())
    }
}

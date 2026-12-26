//! Multithreaded Rust corpus builder, 5-layer deduplicator, sanitizer, and auditor
//! for Instinct V3 CPT v5 (`pretrain_v3_cpt_v5_rebalance_clean`, 3.0B tokens, 60/20/20).
//!
//! Subcommands:
//!   cpt_v5_build prior                  Build S1+S2+v3+v4 fp128 + v3+v4 near-dedup index
//!   cpt_v5_build ingest [lane ...]      Ingest, sanitize, decontam & tokenize lanes
//!   cpt_v5_build denoise                Run 5-layer dedup, repetition/noise pruning & MinHash LSH
//!   cpt_v5_build select [target_tokens] Select exact 60/20/20 quotas + >=20% 4K-16K buckets
//!   cpt_v5_build assemble               96-bucket globally shuffled JSONL + exact .u16 stream
//!   cpt_v5_build audit                  Full row-by-row holdout, identity, token & hash audit

#[allow(dead_code)]
pub(crate) mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};
use tokenizers::{Model, NormalizedString, Normalizer, Tokenizer};
use v3::{
    decontam::{FlatWords, V3DecontamIndex},
    quality::*,
};

pub(crate) const WORK: &str = "dataset/v3_wsd_50b/cpt_v5";
pub(crate) const OUT_NAME: &str = "pretrain_v3_cpt_v5_rebalance_clean";
pub(crate) const SEED: u64 = 20261226;
pub(crate) const TOKENIZER_PATH: &str = "model_v3/tokenizer.json";
pub(crate) const TOKENIZER_SHA256: &str =
    "4774457d1de929f330bfad5d1ff5f05b66126f648cc70b2ef3e48dc3192f929b";

pub(crate) const ALL_LANES: &[&str] = &[
    "l3_py",
    "cp_py",
    "l2_py",
    "codeio",
    "l3_cpp",
    "ud_math_l3",
    "finemath4",
    "ufw_l3_ms",
    "ufw_l3_qa",
    "en_prose",
    "en_wiki_cosmo",
];

pub(crate) fn hash(b: &[u8]) -> u128 {
    u128::from_be_bytes(Sha256::digest(b)[..16].try_into().unwrap())
}

pub(crate) fn norm_text(s: &str) -> u128 {
    let mut buf = Vec::with_capacity(s.len().min(65536));
    for b in s.bytes() {
        if b.is_ascii_whitespace() || matches!(b, b'$' | b'`' | b'*' | b'#') {
            continue;
        }
        buf.push(b.to_ascii_lowercase());
    }
    hash(&buf)
}

pub(crate) fn norm_code(s: &str) -> u128 {
    let mut buf = Vec::with_capacity(s.len().min(65536));
    for line in s.lines() {
        let stripped = line.split('#').next().unwrap_or("");
        for b in stripped.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            buf.push(b.to_ascii_lowercase());
        }
    }
    hash(&buf)
}

pub(crate) fn prompt_body(s: &str) -> &str {
    let mut q = s.trim();
    for p in [
        "### Question:",
        "### Problem:",
        "### Problem\n",
        "Problem Description:",
        "Problem\n",
        "Problem:",
        "Question:",
        "Write a Python program to solve the following problem:",
        "Solve the following coding problem using the programming language python:",
    ] {
        if let Some(x) = q.strip_prefix(p) {
            q = x.trim();
        }
    }
    for p in [
        "\n### Format:",
        "\n### Answer",
        "\n### Solution",
        "\n### Analysis",
        "\n### Starter Code",
        "\nAnswer:",
        "\nWrite Python code to solve",
        "\nPlease place the solution code",
    ] {
        if let Some((x, _)) = q.split_once(p) {
            q = x.trim();
        }
    }
    q
}

pub(crate) fn prompt_key(s: &str) -> u64 {
    let w = FlatWords::from_text(prompt_body(s));
    w.hash_range(0, w.len().min(65))
}

/// Compute normalized word count, unique 5-gram percentage (0..=100), and bottom-32 MinHash sketch.
/// Digit runs are folded to `#` and ASCII case is lowered, matching `cpt_v4_repetition.rs`.
pub(crate) fn uniq5_and_sketch(
    text: &str,
    words: &mut Vec<u64>,
    grams: &mut Vec<u64>,
) -> (usize, usize, [u32; 32]) {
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
            h = h.wrapping_mul(257).wrapping_add(b as u64);
        } else if h != 0 {
            words.push(h);
            h = 0;
        }
    }
    let n_words = words.len();
    let mut sketch = [0u32; 32];
    if n_words < 30 {
        return (n_words, 100, sketch);
    }
    grams.extend(words.windows(5).map(|w| {
        w.iter().fold(0u64, |a, &b| {
            a.wrapping_mul(0x9e3779b185ebca87).wrapping_add(b)
        })
    }));
    grams.sort_unstable();
    let total = grams.len();
    grams.dedup();
    let pct = grams.len() * 100 / total.max(1);
    if grams.len() >= 32 {
        for (a, &b) in sketch.iter_mut().zip(grams.iter()) {
            *a = (b >> 32) as u32;
        }
    }
    (n_words, pct, sketch)
}

pub(crate) fn minhash_shared(a: &[u32; 32], b: &[u32; 32], threshold: usize) -> usize {
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < 32 && j < 32 {
        if a[i] == b[j] {
            shared += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
        if shared + 32 - i.max(j) < threshold {
            return shared;
        }
    }
    shared
}

pub(crate) fn repeated_line_share_exceeds(s: &str, max_num: usize, max_den: usize) -> bool {
    let mut lines = HashSet::new();
    let mut repeated = 0usize;
    let mut size = 0usize;
    for line in s.lines().map(str::trim).filter(|l| l.len() >= 22) {
        size += line.len();
        if !lines.insert(line) {
            repeated += line.len();
        }
    }
    size > 0 && repeated * max_den > size * max_num
}

pub(crate) fn ac_ci(patterns: &[&str]) -> AhoCorasick {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(patterns)
        .unwrap()
}

pub(crate) fn forbidden(t: &str) -> bool {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        ac_ci(&[
            "alibaba",
            "阿里巴巴",
            "通义实验室",
            "as an ai",
            "as an llm",
            "as a language model",
            "i am chatgpt",
            "you are chatgpt",
            "i am claude",
            "i'm claude",
            "deepseek-r1",
            "deepseek-coder",
            "my training data",
            "my knowledge cutoff",
            "<|",
            "<tts_",
            "<answer>",
            "</answer>",
            "<think>",
            "</think>",
            "<reasoning>",
            "</reasoning>",
            "### analysis\n",
            "### analysis\r\n",
            "livecodebench",
            "humaneval",
            "mbpp+",
            "from solution import",
            "### unit tests",
            "### unit test",
            "cannot solve this",
            "unable to solve",
            "incomplete solution",
            "this code is incorrect",
            "the problem is ambiguous",
            "incorrect problem statement",
            "the sample is wrong",
            "the samples are wrong",
        ])
    })
    .is_match(t)
}

pub(crate) fn has_chatter_or_scaffold(t: &str) -> bool {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        ac_ci(&[
            "let me think",
            "let me check",
            "let me try",
            "let me see",
            "let me reconsider",
            "let's rethink",
            "let's double-check",
            "we need to reconsider",
            "i was wrong",
            "i made a mistake",
            "wait a minute",
            "but wait,",
            "wait, let",
            "hmm,",
            "i need to figure",
            "i'm confused",
            "my apologies",
            "i apologize",
            "ignore previous",
            "ignore all previous",
            "your code here",
            "your solution here",
            "your implementation here",
            "your answer here",
            "insert implementation",
            "insert code",
            "implement me",
            "implement here",
            "implement this part",
            "not implemented yet",
            "notimplementederror",
            "stub implementation",
            "implementation omitted",
            "omitted for brevity",
            "pseudo-code only",
            "not a complete solution",
            "left as an exercise",
            "solution goes here",
            "add your code",
            "write your code",
            "placeholder",
            "todo:",
            "fixme",
            "...your",
        ])
    })
    .is_match(t)
}

pub(crate) fn extract_python_slice(s: &str) -> Option<String> {
    let (blocks, _) = extract_fenced_blocks_with_lang(s);
    if let Some((_, code)) = blocks
        .iter()
        .rev()
        .find(|(lang, c)| matches!(lang.as_str(), "python" | "py" | "python3" | "") && c.contains("def "))
    {
        return Some(code.clone());
    }
    let base = s.as_ptr() as usize;
    let pos = s
        .lines()
        .find(|l| {
            ["def ", "class ", "from ", "import ", "@dataclass", "@lru_cache"]
                .iter()
                .any(|p| l.starts_with(p))
        })
        .map(|l| (l.as_ptr() as usize) - base)?;
    Some(s[pos..].to_owned())
}

pub(crate) fn algo_family(s: &str) -> &'static str {
    static GROUPS: OnceLock<Vec<(&'static str, AhoCorasick)>> = OnceLock::new();
    let groups = GROUPS.get_or_init(|| {
        vec![
            ("range", ac_ci(&["segment tree", "fenwick", "sparse table", "binary indexed", "lazy propagation", "sqrt decomposition", "segtree"])),
            ("graph", ac_ci(&["dijkstra", "topological", "shortest path", "strongly connected", "bipartite", "minimum spanning", "floyd", "bellman", "max flow", "union find", "disjoint set"])),
            ("dp", ac_ci(&["dynamic programming", "knapsack", "memoization", "longest increasing subsequence", "longest common subsequence", "state transition", "bitmask dp"])),
            ("tree", ac_ci(&["binary tree", "lowest common ancestor", "centroid", "heavy-light", "trie ", "prefix tree", "subtree", "bst"])),
            ("strings", ac_ci(&["suffix array", "kmp", "z-algorithm", "aho-corasick", "rolling hash", "manacher", "palindrome", "rabin-karp"])),
            ("number", ac_ci(&["modular inverse", "chinese remainder", "euler's totient", "sieve of eratosthenes", "prime factorization", "gcd(", "diophantine", "fermat"])),
            ("search", ac_ci(&["binary search", "two pointers", "sliding window", "monotonic stack", "monotonic queue", "ternary search"])),
            ("greedy", ac_ci(&["greedy", "interval scheduling", "huffman", "priority queue", "heapq"])),
            ("bits", ac_ci(&["bitmask", "bitwise", "xor ", "popcount"])),
            ("geometry", ac_ci(&["convex hull", "cross product", "line sweep", "sweep line", "collinear"])),
            ("counting", ac_ci(&["combinatorics", "binomial", "inclusion-exclusion", "pigeonhole", "catalan", "number of ways", "generating function"])),
        ]
    });
    for (name, ac) in groups {
        if ac.is_match(s) {
            return name;
        }
    }
    "fundamentals"
}

pub(crate) fn is_mostly_english(s: &str) -> bool {
    let mut alpha = 0usize;
    let mut ascii_alpha = 0usize;
    let mut cjk = 0usize;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            alpha += 1;
            if ch.is_ascii_alphabetic() {
                ascii_alpha += 1;
            } else if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
                cjk += 1;
            }
        }
    }
    alpha >= 40 && ascii_alpha * 100 >= alpha * 88 && cjk * 50 <= alpha
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut b = vec![0u8; 4 << 20];
    let mut h = Sha256::new();
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

pub(crate) fn load_holdouts() -> Result<V3DecontamIndex> {
    let p = PathBuf::from("dataset/v3_wsd_50b/cpt_v4/holdouts.jsonl");
    ensure!(p.is_file(), "missing canonical holdouts file {}", p.display());
    let idx = V3DecontamIndex::from_file(&p)?;
    let (n, hits, by) = idx.self_test(&p)?;
    eprintln!("[holdouts] verified {hits}/{n} controls: {by:?}");
    ensure!(n == hits && by["lcb_v6"].0 >= 1055 && by.contains_key("rlvr_val"));
    Ok(idx)
}

// Fast V3 NFC + BPE encoder with exact oracle parity checking (matches cpt_v4_build.rs).
struct Encoder {
    tok: Tokenizer,
    cache: HashMap<String, Vec<u16>>,
    bytes: [char; 256],
    rx: regex::Regex,
}

impl Encoder {
    fn new() -> Self {
        let b = fs::read(TOKENIZER_PATH).expect("read model_v3/tokenizer.json");
        assert_eq!(format!("{:x}", Sha256::digest(&b)), TOKENIZER_SHA256);
        let tok = Tokenizer::from_bytes(&b).unwrap();
        let mut n = 256u32;
        let bytes = std::array::from_fn(|i| {
            if matches!(i, 33..=126 | 161..=172 | 174..=255) {
                i as u8 as char
            } else {
                n += 1;
                char::from_u32(n - 1).unwrap()
            }
        });
        let rx = regex::Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\\[A-Za-z]+|[ _]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\\]+[\r\n]*| ?\\+[\r\n]*|\s*[\r\n]+|\s+",
        )
        .unwrap();
        Self {
            tok,
            cache: HashMap::with_capacity(16384),
            bytes,
            rx,
        }
    }

    fn ids(&mut self, text: &str, check: bool) -> Vec<u16> {
        let mut ns;
        let s = if text.is_ascii() {
            text
        } else {
            ns = NormalizedString::from(text);
            self.tok
                .get_normalizer()
                .unwrap()
                .normalize(&mut ns)
                .unwrap();
            ns.get()
        };
        let mut ids = Vec::with_capacity(s.len() / 3 + 64);
        ids.push(1);
        let mut pos = 0;
        while pos < s.len() {
            let m = self.rx.find_at(s, pos).unwrap();
            assert_eq!(m.start(), pos);
            let mut end = m.end();
            if end - pos > 1 && end < s.len() {
                let last = m.as_str().chars().next_back().unwrap();
                if last.is_whitespace()
                    && last != '\n'
                    && last != '\r'
                    && end - pos > last.len_utf8()
                {
                    end -= last.len_utf8();
                }
            }
            let chunk = &s[pos..end];
            if let Some(v) = self.cache.get(chunk) {
                ids.extend_from_slice(v);
            } else {
                let mapped: String = chunk.bytes().map(|b| self.bytes[b as usize]).collect();
                let toks: Vec<u16> = self
                    .tok
                    .get_model()
                    .tokenize(&mapped)
                    .unwrap()
                    .into_iter()
                    .map(|t| u16::try_from(t.id).unwrap())
                    .collect();
                ids.extend_from_slice(&toks);
                if self.cache.len() < 90_000 && chunk.len() <= 64 {
                    self.cache.insert(chunk.to_string(), toks);
                }
            }
            pos = end;
        }
        if check {
            let oracle = self.tok.encode(text, false).unwrap();
            assert!(
                ids[1..]
                    .iter()
                    .map(|&x| x as u32)
                    .eq(oracle.get_ids().iter().copied()),
                "BPE mismatch: {} vs {}",
                ids.len() - 1,
                oracle.len()
            );
        }
        ids.push(2);
        ids
    }
}

thread_local! {
    static ENC: RefCell<Encoder> = RefCell::new(Encoder::new());
}

pub(crate) fn encode(s: &str, check: bool) -> Vec<u16> {
    ENC.with(|e| e.borrow_mut().ids(s, check))
}

#[path = "cpt_v5/prior.rs"]
mod prior;
#[path = "cpt_v5/ingest.rs"]
mod ingest;
#[path = "cpt_v5/denoise.rs"]
mod denoise;
#[path = "cpt_v5/select.rs"]
mod select;
#[path = "cpt_v5/assemble.rs"]
mod assemble;
#[path = "cpt_v5/cooldown.rs"]
mod cooldown;
#[path = "cpt_v5/cooldown_fixed.rs"]
mod cooldown_fixed;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 2,
        "Usage: cpt_v5_build <prior|ingest|denoise|select|assemble|audit|cooldown> [args...]"
    );
    fs::create_dir_all(WORK)?;
    match args[1].as_str() {
        "prior" => prior::build(),
        "ingest" => {
            let lanes: Vec<String> = if args.len() > 2 {
                args[2..].to_vec()
            } else {
                ALL_LANES.iter().map(|s| s.to_string()).collect()
            };
            ingest::run(&lanes)
        }
        "denoise" => denoise::run(),
        "select" => {
            let target: usize = args
                .get(2)
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(3_000_000_000);
            select::run(target)
        }
        "assemble" => assemble::assemble(),
        "audit" => assemble::audit(),
        "cooldown" => {
            let target: usize = args
                .get(2)
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(1_500_000_000);
            cooldown::run(target)
        }
        "cooldown_fixed" => {
            let target: usize = args
                .get(2)
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(1_500_000_000);
            cooldown_fixed::run(target)
        }
        other => anyhow::bail!("Unknown subcommand: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniq5_and_minhash_catch_repetition_and_near_dups() {
        let mut w = Vec::new();
        let mut g = Vec::new();
        let rep = "check item_1 again. ".repeat(30);
        let (nw, pct, _) = uniq5_and_sketch(&rep, &mut w, &mut g);
        assert!(nw >= 60 && pct < 15, "nw={nw} pct={pct}");

        let base: String = (0..120)
            .map(|k| format!("tok_{}_{} ", (b'a' + (k / 26) as u8) as char, (b'a' + (k % 26) as u8) as char))
            .collect();
        let (_, pct_a, sk_a) = uniq5_and_sketch(&base, &mut w, &mut g);
        let edited = format!("{base} extra_tail_word");
        let (_, pct_b, sk_b) = uniq5_and_sketch(&edited, &mut w, &mut g);
        assert_eq!(pct_a, 100);
        assert_eq!(pct_b, 100);
        let shared = minhash_shared(&sk_a, &sk_b, 26);
        assert!(shared >= 28, "expected high MinHash overlap, got {shared}");
    }

    #[test]
    fn normalized_hashes_ignore_whitespace_and_comments() {
        let a = "def solve(n):\n    # fast loop\n    return n * 2\n";
        let b = "def solve(n):\r\n  # different comment\r\n  return   n*2";
        assert_eq!(norm_code(a), norm_code(b));
        assert_eq!(norm_text("Hello   World\n$x$"), norm_text("hello world x"));
    }

    #[test]
    fn forbidden_and_chatter_block_leaks_and_scaffolds() {
        assert!(forbidden("Here is\n### Unit Tests\nfrom solution import f"));
        assert!(forbidden("Some text with <think>reasoning</think>"));
        assert!(forbidden("Mentioning LiveCodeBench here"));
        assert!(has_chatter_or_scaffold("def f(x):\n    # TODO: your code here\n    pass"));
        assert!(!forbidden("Given an array of N integers, find the minimum subarray sum."));
        assert!(!has_chatter_or_scaffold("Given an array of N integers, find the minimum subarray sum."));
    }

    #[test]
    fn extract_python_slice_handles_crlf_and_utf8() {
        let doc = "第一行\r\n第二行大数组\r\ndef solve(x):\r\n    return x + 1\r\n";
        let got = extract_python_slice(doc).unwrap();
        assert!(got.starts_with("def solve(x):"));
    }

    #[test]
    fn english_filter_accepts_english_rejects_cjk() {
        let en = "Dynamic programming decomposes an optimization problem into overlapping subproblems and caches their optimal substructures to avoid redundant exponential recomputation across state transitions.";
        let zh = "动态规划将复杂问题分解为重叠子问题，通过缓存状态转移结果来避免指数级重复计算，从而显著提升算法效率与时间复杂度表现。";
        assert!(is_mostly_english(en));
        assert!(!is_mostly_english(zh));
    }

    #[test]
    fn length_bucket_reservation_and_exact_target_conservation() {
        // Test select::pick_lane_with_long_reserve directly
        let mut items = Vec::new();
        for i in 0..10 {
            items.push(select::Candidate {
                file: 0,
                row: i,
                uid: i as u128 + 1,
                n: 5000, // 4K-16K long doc
                score: 10,
                key: i as u128 + 100,
                family: "fundamentals".into(),
                prompt: i as u64 + 1,
            });
        }
        for i in 10..40 {
            items.push(select::Candidate {
                file: 0,
                row: i,
                uid: i as u128 + 1,
                n: 1000, // 0-4K short doc
                score: 50, // higher score than long docs, to prove long reserve works!
                key: i as u128 + 100,
                family: "fundamentals".into(),
                prompt: i as u64 + 1,
            });
        }
        let (picked, _rest) = select::pick_lane_with_long_reserve(items, 40_000, 15_000);
        let long_tok: usize = picked.iter().filter(|x| x.n > 4096).map(|x| x.n).sum();
        let tot_tok: usize = picked.iter().map(|x| x.n).sum();
        assert!(long_tok >= 15_000, "long_tok={long_tok}");
        assert_eq!(tot_tok, 40_000);
    }
}

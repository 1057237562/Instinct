//! Multithreaded Rust corpus builder, 5-layer deduplicator, docstring de-bloater,
//! sanitizer, and auditor for Instinct V3 CPT v6 (8.0B) and CPT v7 (3.0B).
//!
//! Subcommands:
//!   cpt_v6_build prior                       Build S1+S2+v3+v4+v5_m12+v5b fp128 + near-dedup index
//!   cpt_v6_build ingest [lane ...]           Ingest, sanitize, compress docstrings, decontam & tokenize
//!   cpt_v6_build denoise                     5-layer global+historical dedup, repetition & AST rejection
//!   cpt_v6_build select <v6|v7> [tokens]     Select exact 68/16/16 (v6) or 72/14/14 (v7, excl v6) quotas
//!   cpt_v6_build assemble <v6|v7>            96-bucket globally shuffled JSONL + exact .u16 stream
//!   cpt_v6_build audit <v6|v7>               Full row-by-row holdout, identity, token, style & hash audit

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

pub(crate) const WORK: &str = "dataset/v3_wsd_50b/cpt_v6";
pub(crate) const SEED_V6: u64 = 20261227;
pub(crate) const SEED_V7: u64 = 20261228;
pub(crate) const SEED_V6_FAST: u64 = 20261229;
pub(crate) const TOKENIZER_PATH: &str = "model_v3/tokenizer.json";
pub(crate) const TOKENIZER_SHA256: &str =
    "4774457d1de929f330bfad5d1ff5f05b66126f648cc70b2ef3e48dc3192f929b";

pub(crate) const ALL_LANES: &[&str] = &[
    "l2_py",
    "opc_algo",
    "opc_snip",
    "opc_raw_py",
    "kodcode_v1",
    "l3_py_clean",
    "rstar_py",
    "cp_py",
    "codeio",
    "l3_cpp",
    "ud_math_l3",
    "finemath4",
    "ufw_l3_ms",
    "ufw_l3_qa",
    "en_prose",
    "en_wiki_cosmo",
];

pub(crate) fn is_py_ast_lane(lane: &str) -> bool {
    matches!(
        lane,
        "l2_py" | "opc_algo" | "opc_snip" | "opc_raw_py" | "kodcode_v1" | "l3_py_clean" | "rstar_py" | "cp_py"
    )
}

pub(crate) fn stage_out_name(stage: &str) -> Result<(&'static str, u64)> {
    match stage {
        "v6" => Ok(("pretrain_v3_cpt_v6_8b_clean", SEED_V6)),
        "v7" => Ok(("pretrain_v3_cpt_v7_3b_cooldown_clean", SEED_V7)),
        "v6fast" => Ok(("pretrain_v3_cpt_v6_fast_1500m_clean", SEED_V6_FAST)),
        other => anyhow::bail!("stage must be 'v6', 'v7', or 'v6fast', got {other}"),
    }
}

pub(crate) fn has_cjk(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3040}'..='\u{30FF}'
                | '\u{3400}'..='\u{4DBF}'
                | '\u{4E00}'..='\u{9FFF}'
                | '\u{AC00}'..='\u{D7AF}'
                | '\u{F900}'..='\u{FAFF}'
        )
    })
}

pub(crate) fn is_allowed_py_root_module(name: &str) -> bool {
    matches!(
        name,
        "__future__" | "abc" | "array" | "ast" | "asyncio" | "base64" | "binascii" | "bisect"
            | "builtins" | "calendar" | "cmath" | "collections" | "contextlib" | "copy" | "csv"
            | "dataclasses" | "datetime" | "decimal" | "difflib" | "doctest" | "enum" | "fnmatch"
            | "fractions" | "functools" | "gc" | "glob" | "graphlib" | "gzip" | "hashlib" | "heapq"
            | "hmac" | "html" | "inspect" | "io" | "ipaddress" | "itertools" | "json" | "keyword"
            | "linecache" | "locale" | "logging" | "lzma" | "math" | "multiprocessing" | "numbers"
            | "operator" | "os" | "pathlib" | "pickle" | "platform" | "pprint" | "pytest" | "queue"
            | "random" | "re" | "secrets" | "shutil" | "signal" | "socket" | "sqlite3" | "statistics"
            | "string" | "struct" | "subprocess" | "sys" | "tempfile" | "textwrap" | "threading"
            | "time" | "timeit" | "tokenize" | "traceback" | "types" | "typing" | "typing_extensions"
            | "unicodedata" | "unittest" | "urllib" | "uuid" | "warnings" | "weakref" | "xml"
            | "zipfile" | "zlib" | "numpy" | "np" | "scipy" | "sympy"
    )
}

pub(crate) fn has_third_party_py_import(s: &str) -> bool {
    for raw in s.lines() {
        let line = raw.trim_start();
        if let Some(rest) = line.strip_prefix("from ") {
            let trimmed = rest.trim_start();
            if trimmed.starts_with('.') {
                return true;
            }
            let root = trimmed
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            if !root.is_empty() && !is_allowed_py_root_module(root) {
                return true;
            }
        } else if let Some(rest) = line.strip_prefix("import ") {
            let before_comment = rest.split('#').next().unwrap_or(rest);
            for part in before_comment.split(',') {
                let item = part.trim();
                let root = item
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !root.is_empty() && !is_allowed_py_root_module(root) {
                    return true;
                }
            }
        }
    }
    false
}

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

pub(crate) fn is_assert_before_def(s: &str) -> bool {
    let first_code = [s.find("def "), s.find("class ")]
        .into_iter()
        .flatten()
        .min();
    if let Some(d) = first_code {
        if s.trim_start().starts_with("assert ") {
            return true;
        }
        if let Some(a) = s.find("\nassert ") {
            return a < d;
        }
    }
    false
}

pub(crate) fn has_google_docstring(s: &str) -> bool {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasick::new([
            "\n    Args:",
            "\n    Parameters:",
            "\n    Returns:",
            "\n    Raises:",
            "\n    Examples:",
            "\n        Args:",
            "\n        Returns:",
            "\n        Raises:",
        ])
        .unwrap()
    })
    .is_match(s)
}

pub(crate) fn has_defensive_raise(s: &str) -> bool {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasick::new([
            "raise ValueError(",
            "raise TypeError(",
            "raise ValueError (",
            "raise TypeError (",
        ])
        .unwrap()
    })
    .is_match(s)
}

/// Deterministic Google/NumPy-style docstring summary compressor for synthetic Python (`L3/py`).
/// When a triple-quoted docstring `"""..."""` is >160 bytes and contains multi-section
/// `Args:`/`Parameters:`/`Returns:`/`Raises:`/`Examples:` boilerplate, replaces the bloated body
/// with its concise first summary line (<= 120 chars), preserving exact leading indentation and
/// Python syntax validity.
pub(crate) fn compress_google_docstrings(code: &str) -> (String, usize) {
    if !has_google_docstring(code) {
        return (code.to_string(), 0);
    }
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0usize;
    let mut compressed = 0usize;
    while i < bytes.len() {
        // Only match `"""` at start-of-line indentation (after \n + spaces) so we never corrupt inline strings
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"\"\"\"" {
            let line_start = code[..i].rfind('\n').map(|p| p + 1).unwrap_or(0);
            let prefix_on_line = &code[line_start..i];
            let is_stmt_doc = prefix_on_line.bytes().all(|b| b == b' ' || b == b'\t');
            if is_stmt_doc {
                if let Some(rel_end) = code[i + 3..].find("\"\"\"") {
                    let doc_end = i + 3 + rel_end + 3;
                    let inner = &code[i + 3..i + 3 + rel_end];
                    let has_sections = inner.contains("Args:")
                        || inner.contains("Parameters:")
                        || inner.contains("Returns:")
                        || inner.contains("Raises:")
                        || inner.contains("Examples:");
                    if inner.len() > 160 && has_sections {
                        // Extract first non-empty summary line before any section header
                        let mut summary = String::new();
                        for ln in inner.lines() {
                            let t = ln.trim();
                            if t.is_empty() {
                                if !summary.is_empty() {
                                    break;
                                }
                                continue;
                            }
                            if t.starts_with("Args:")
                                || t.starts_with("Parameters:")
                                || t.starts_with("Returns:")
                                || t.starts_with("Raises:")
                                || t.starts_with("Examples:")
                            {
                                break;
                            }
                            if !summary.is_empty() {
                                summary.push(' ');
                            }
                            summary.push_str(t);
                            if summary.len() >= 110 || summary.ends_with('.') {
                                break;
                            }
                        }
                        let clean_sum = summary.replace("\"\"\"", "'").replace('\\', "");
                        let clean_sum = clean_sum.trim();
                        if !clean_sum.is_empty() && !clean_sum.ends_with('"') {
                            let trunc: String = clean_sum.chars().take(120).collect();
                            let trunc = trunc.trim_end_matches('"').trim();
                            if !trunc.is_empty() {
                                out.push_str("\"\"\"");
                                out.push_str(trunc);
                                out.push_str("\"\"\"");
                                i = doc_end;
                                compressed += 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        let ch = code[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, compressed)
}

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

pub(crate) fn load_holdouts() -> Result<V3DecontamIndex> {
    let p = PathBuf::from("dataset/v3_wsd_50b/cpt_v4/holdouts.jsonl");
    ensure!(p.is_file(), "missing canonical holdouts file {}", p.display());
    let idx = V3DecontamIndex::from_file(&p)?;
    let (n, hits, by) = idx.self_test(&p)?;
    eprintln!("[holdouts] verified {hits}/{n} controls: {by:?}");
    ensure!(n == hits && by["lcb_v6"].0 >= 1055 && by.contains_key("rlvr_val"));
    Ok(idx)
}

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

#[path = "cpt_v6/prior.rs"]
mod prior;
#[path = "cpt_v6/ingest.rs"]
mod ingest;
#[path = "cpt_v6/denoise.rs"]
mod denoise;
#[path = "cpt_v6/select.rs"]
mod select;
#[path = "cpt_v6/assemble.rs"]
mod assemble;
#[path = "cpt_v6/l3cot.rs"]
mod l3cot;
#[path = "cpt_v6/branch.rs"]
mod branch;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 2,
        "Usage: cpt_v6_build <prior|ingest|denoise|select|assemble|audit|l3cot|branch-source|branch> [args...]"
    );
    fs::create_dir_all(WORK)?;
    match args[1].as_str() {
        "branch-source" => branch::source(),
        "branch" => branch::build(),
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
            let stage = args.get(2).map(|s| s.as_str()).unwrap_or("v6");
            let default_tok = match stage {
                "v7" => 3_000_000_000,
                "v6fast" => 1_500_000_000,
                _ => 8_000_000_000,
            };
            let target: usize = args
                .get(3)
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(default_tok);
            select::run(stage, target)
        }
        "assemble" => {
            let stage = args.get(2).map(|s| s.as_str()).unwrap_or("v6");
            assemble::assemble(stage)
        }
        "audit" => {
            let stage = args.get(2).map(|s| s.as_str()).unwrap_or("v6");
            assemble::audit(stage)
        }
        "l3cot" => {
            let target: usize = args
                .get(2)
                .map(|s| s.parse())
                .transpose()?
                .unwrap_or(600_000_000);
            l3cot::build(target)
        }
        other => anyhow::bail!("Unknown subcommand: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn google_docstring_compression_preserves_syntax_and_summary() {
        let bloated = "def foo(x):\n    \"\"\"\n    Compute the square of x.\n\n    Args:\n        x (int): Input integer value to square carefully.\n\n    Returns:\n        int: The squared integer result.\n\n    Raises:\n        ValueError: If x is somehow invalid.\n    \"\"\"\n    return x * x\n";
        let (out, n) = compress_google_docstrings(bloated);
        assert_eq!(n, 1);
        assert!(out.contains("    \"\"\"Compute the square of x.\"\"\"\n"));
        assert!(!out.contains("Args:"));
        assert!(!out.contains("Raises:"));
        assert!(out.contains("return x * x"));
    }

    #[test]
    fn assert_before_def_caught_and_def_before_assert_allowed() {
        assert!(is_assert_before_def("assert f(1) == 2\ndef f(x):\n    return x + 1\n"));
        assert!(!is_assert_before_def("def f(x):\n    return x + 1\nassert f(1) == 2\n"));
    }

    #[test]
    fn cjk_and_third_party_import_filters_catch_framework_glue() {
        assert!(has_cjk("# 1. 获取两个interval的最小值"));
        assert!(!has_cjk("def f(x): return x + 1"));
        assert!(has_third_party_py_import("from fastapi import HTTPException\n"));
        assert!(has_third_party_py_import("from .utils import helper\n"));
        assert!(has_third_party_py_import("import os, django.conf\n"));
        assert!(!has_third_party_py_import("import math, collections\nfrom heapq import heappush\nfrom typing import List\n"));
    }
}

use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Deserialize)]
struct HoldoutRow {
    suite: String,
    #[allow(dead_code)]
    id: String,
    #[serde(default)]
    title: String,
    text: String,
}

pub struct DecontamIndex {
    exact_hashes: HashSet<u64>,
    titles: HashSet<String>,
    ngram13: HashSet<u64>,
    pub holdout_count: usize,
    pub total_13grams: usize,
    pub exempted_common_13grams: usize,
}

pub fn normalize_words(s: &str) -> Vec<String> {
    let mut words = Vec::with_capacity(s.len() / 6);
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn hash_words(words: &[String]) -> u64 {
    let mut h = Sha256::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            h.update(b"\x1f");
        }
        h.update(w.as_bytes());
    }
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

impl DecontamIndex {
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut exact_hashes = HashSet::new();
        let mut titles = HashSet::new();
        let mut gram_doc_counts: HashMap<u64, u32> = HashMap::new();
        let mut holdout_count = 0usize;

        let f = File::open(path).with_context(|| format!("open holdouts {:?}", path))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: HoldoutRow = serde_json::from_str(&line)?;
            holdout_count += 1;
            let words = normalize_words(&row.text);
            if words.len() >= 8 {
                exact_hashes.insert(hash_words(&words));
            }
            let tnorm = normalize_words(&row.title).join(" ");
            if tnorm.len() >= 14 {
                titles.insert(tnorm);
            }
            if words.len() >= 13 {
                let mut doc_grams = HashSet::new();
                for w in words.windows(13) {
                    doc_grams.insert(hash_words(w));
                }
                for g in doc_grams {
                    *gram_doc_counts.entry(g).or_insert(0) += 1;
                }
            }
        }

        let total_13grams = gram_doc_counts.len();
        // Exempt boilerplate 13-grams appearing in >= 3 distinct holdout problems
        // (e.g., generic stdin/stdout phrasing) while preserving all problem-specific 13-grams.
        let mut ngram13 = HashSet::with_capacity(total_13grams);
        let mut exempted_common_13grams = 0usize;
        for (g, cnt) in gram_doc_counts {
            if cnt >= 3 {
                exempted_common_13grams += 1;
            } else {
                ngram13.insert(g);
            }
        }

        Ok(Self {
            exact_hashes,
            titles,
            ngram13,
            holdout_count,
            total_13grams,
            exempted_common_13grams,
        })
    }

    pub fn is_contaminated(&self, text: &str, title: Option<&str>) -> bool {
        if let Some(t) = title {
            let tnorm = normalize_words(t).join(" ");
            if tnorm.len() >= 14 && self.titles.contains(&tnorm) {
                return true;
            }
        }
        let words = normalize_words(text);
        if words.len() >= 8 && self.exact_hashes.contains(&hash_words(&words)) {
            return true;
        }
        if words.len() >= 13 {
            for w in words.windows(13) {
                if self.ngram13.contains(&hash_words(w)) {
                    return true;
                }
            }
        }
        false
    }

    /// Control test: verify 100% recall on every holdout problem itself.
    pub fn self_test(&self, path: &Path) -> Result<(usize, usize, HashMap<String, (usize, usize)>)> {
        let mut by_suite: HashMap<String, (usize, usize)> = HashMap::new();
        let mut total = 0usize;
        let mut detected = 0usize;
        let f = File::open(path).with_context(|| format!("open holdouts {:?}", path))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: HoldoutRow = serde_json::from_str(&line)?;
            total += 1;
            let hit = self.is_contaminated(&row.text, Some(&row.title));
            if hit {
                detected += 1;
            }
            let entry = by_suite.entry(row.suite).or_insert((0, 0));
            entry.0 += 1;
            if hit {
                entry.1 += 1;
            }
        }
        Ok((total, detected, by_suite))
    }
}

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone)]
pub struct V3Item {
    pub lane: String,
    pub source: String,
    pub thinking: bool,
    pub is_fn: bool,
    pub is_authored_anchor: bool,
    pub tokens: usize,
    pub reasoning_tokens: usize,
    pub problem_hash: u64,
    pub payload_hash: u64,
    pub priority: u64,
    pub payload: String,
    /// Optional assistant answer content queued for Python 3 AST validation (cleared after check).
    pub ast_content: Option<String>,
    /// Optional CommitPackFT `old_contents` queued for Python 3 AST validation (cleared after check).
    pub ast_old_code: Option<String>,
    /// True for competitive coding lanes where the LAST fenced block must be valid Python.
    pub ast_strict_last: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaneRule {
    pub lane: String,
    pub target_tokens: usize,
    pub max_per_prob: usize,
    pub prefer_shortest: bool,
    pub target_fn_share: Option<f64>,
    pub target_think_share: Option<f64>,
    pub allow_repeat: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildStage {
    S1,
    S2,
}

pub fn default_rules(stage: BuildStage, budget_scale: f64) -> Vec<LaneRule> {
    let sc = |v: usize| -> usize { ((v as f64) * budget_scale).round() as usize };
    match stage {
        BuildStage::S1 => vec![
            LaneRule {
                lane: "compcode_think_easy_crisp".into(),
                target_tokens: sc(160_000_000),
                max_per_prob: 3,
                prefer_shortest: false,
                target_fn_share: Some(0.40),
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_think_medium_8k".into(),
                target_tokens: sc(330_000_000),
                max_per_prob: 4,
                prefer_shortest: false,
                target_fn_share: Some(0.35),
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_think_hard_16k".into(),
                target_tokens: sc(180_000_000),
                max_per_prob: 3,
                prefer_shortest: false,
                target_fn_share: Some(0.30),
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_debug_and_trace".into(),
                target_tokens: sc(25_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_nothink_fn".into(),
                target_tokens: sc(45_000_000),
                max_per_prob: 2,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_nothink_stdio".into(),
                target_tokens: sc(35_000_000),
                max_per_prob: 2,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "python_general_code".into(),
                target_tokens: sc(35_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "math_reasoning_combo".into(),
                target_tokens: sc(75_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.80),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "en_stem_and_if".into(),
                target_tokens: sc(55_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.40),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "zh_bilingual".into(),
                target_tokens: sc(35_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.40),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "tool_calling".into(),
                target_tokens: sc(24_300_000),
                max_per_prob: 2,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.50),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "identity_instinct".into(),
                target_tokens: sc(700_000),
                max_per_prob: 3,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 3,
            },
        ],
        BuildStage::S2 => vec![
            LaneRule {
                lane: "compcode_shortest_verified_easy_med".into(),
                target_tokens: sc(215_000_000),
                max_per_prob: 1,
                prefer_shortest: true,
                target_fn_share: Some(0.38),
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_think_hard_16k".into(),
                target_tokens: sc(140_000_000),
                max_per_prob: 2,
                prefer_shortest: false,
                target_fn_share: Some(0.30),
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_debug_and_trace".into(),
                target_tokens: sc(20_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_nothink_fn".into(),
                target_tokens: sc(20_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "compcode_nothink_stdio".into(),
                target_tokens: sc(15_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "python_general_code".into(),
                target_tokens: sc(15_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 1,
            },
            LaneRule {
                lane: "math_reasoning_combo".into(),
                target_tokens: sc(20_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.85),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "en_stem_and_if".into(),
                target_tokens: sc(25_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.40),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "zh_bilingual".into(),
                target_tokens: sc(15_000_000),
                max_per_prob: 1,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.40),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "tool_calling".into(),
                target_tokens: sc(14_550_000),
                max_per_prob: 2,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: Some(0.50),
                allow_repeat: 1,
            },
            LaneRule {
                lane: "identity_instinct".into(),
                target_tokens: sc(450_000),
                max_per_prob: 2,
                prefer_shortest: false,
                target_fn_share: None,
                target_think_share: None,
                allow_repeat: 2,
            },
        ],
    }
}

pub fn summarize_supply(items: &[V3Item]) -> Value {
    let mut by_lane: BTreeMap<String, Vec<&V3Item>> = BTreeMap::new();
    let mut by_source: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
    for it in items {
        by_lane.entry(it.lane.clone()).or_default().push(it);
        let e = by_source.entry(it.source.clone()).or_insert((0, 0, 0, 0));
        e.0 += 1;
        e.1 += it.tokens;
        if it.thinking {
            e.2 += 1;
        }
        if it.is_fn {
            e.3 += 1;
        }
    }

    let mut lane_report = serde_json::Map::new();
    for (lane, mut list) in by_lane {
        let rows = list.len();
        let total_toks: usize = list.iter().map(|x| x.tokens).sum();
        let think_rows = list.iter().filter(|x| x.thinking).count();
        let think_toks: usize = list.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let fn_rows = list.iter().filter(|x| x.is_fn).count();
        let fn_toks: usize = list.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let mut uniq_probs = std::collections::HashSet::with_capacity(rows);
        for x in &list {
            uniq_probs.insert(x.problem_hash);
        }
        list.sort_unstable_by_key(|x| x.reasoning_tokens);
        let pct = |p: f64| -> usize {
            if list.is_empty() {
                0
            } else {
                let idx = ((list.len() - 1) as f64 * p).round() as usize;
                list[idx].reasoning_tokens
            }
        };
        lane_report.insert(
            lane,
            json!({
                "rows": rows,
                "unique_problems": uniq_probs.len(),
                "total_tokens": total_toks,
                "total_tokens_m": (total_toks as f64) / 1e6,
                "think_rows": think_rows,
                "think_tokens": think_toks,
                "fn_rows": fn_rows,
                "fn_tokens": fn_toks,
                "fn_token_share": if total_toks > 0 { fn_toks as f64 / total_toks as f64 } else { 0.0 },
                "reasoning_tok_p50": pct(0.50),
                "reasoning_tok_p90": pct(0.90),
                "reasoning_tok_p99": pct(0.99),
            }),
        );
    }

    let mut src_report = serde_json::Map::new();
    for (src, (rows, toks, think_r, fn_r)) in by_source {
        src_report.insert(
            src,
            json!({
                "rows": rows,
                "tokens": toks,
                "tokens_m": (toks as f64) / 1e6,
                "think_rows": think_r,
                "fn_rows": fn_r,
            }),
        );
    }

    json!({
        "total_candidate_rows": items.len(),
        "total_candidate_tokens": items.iter().map(|x| x.tokens).sum::<usize>(),
        "by_lane": lane_report,
        "by_source": src_report,
    })
}

fn select_subset(
    candidates: &[&V3Item],
    token_budget: usize,
    max_per_prob: usize,
    global_max_per_prob: usize,
    lane_prob_counts: &mut HashMap<u64, usize>,
    global_prob_counts: &mut HashMap<u64, usize>,
    used_payloads: &mut HashSet<u64>,
    selected_out: &mut Vec<V3Item>,
    allow_repeat: usize,
) -> usize {
    let mut toks = 0usize;
    let repeats = allow_repeat.max(1);
    for _rep in 0..repeats {
        if toks >= token_budget {
            break;
        }
        for &it in candidates {
            if toks >= token_budget {
                break;
            }
            if !it.is_authored_anchor {
                // Hard exact-payload dedup across ALL non-anchor lanes and top-up passes!
                if used_payloads.contains(&it.payload_hash) {
                    continue;
                }
                let lc = lane_prob_counts.get(&it.problem_hash).copied().unwrap_or(0);
                let gc = global_prob_counts.get(&it.problem_hash).copied().unwrap_or(0);
                if lc >= max_per_prob || gc >= global_max_per_prob {
                    continue;
                }
                used_payloads.insert(it.payload_hash);
                *lane_prob_counts.entry(it.problem_hash).or_insert(0) += 1;
                *global_prob_counts.entry(it.problem_hash).or_insert(0) += 1;
            }
            selected_out.push(it.clone());
            toks += it.tokens;
        }
    }
    toks
}

/// Deterministically select items per stage rules, enforce global problem caps,
/// shuffle globally, and write 16 shards of `train_jsonl/` + `provenance/`.
pub fn select_and_write(
    all_items: &[V3Item],
    stage: BuildStage,
    rules: &[LaneRule],
    out_dir: &Path,
    seed: u64,
    num_shards: usize,
    global_max_per_prob: usize,
) -> Result<Value> {
    // Group candidate pointers by lane (for S2, merge easy+medium into shortest_verified_easy_med)
    let mut by_lane: HashMap<String, Vec<&V3Item>> = HashMap::new();
    for it in all_items {
        let mapped_lane = if stage == BuildStage::S2
            && (it.lane == "compcode_think_easy_crisp" || it.lane == "compcode_think_medium_8k")
        {
            "compcode_shortest_verified_easy_med".to_string()
        } else {
            it.lane.clone()
        };
        by_lane.entry(mapped_lane).or_default().push(it);
    }

    let mut global_prob_counts: HashMap<u64, usize> = HashMap::new();
    let mut used_payloads: HashSet<u64> = HashSet::new();
    let mut selected: Vec<V3Item> = Vec::new();
    let mut lane_stats = serde_json::Map::new();

    for rule in rules {
        let mut pool = by_lane.remove(&rule.lane).unwrap_or_default();
        if rule.prefer_shortest {
            // Sort by (reasoning_tokens, tokens, priority) so the crispest verified trace per problem wins
            pool.sort_unstable_by_key(|x| (x.reasoning_tokens, x.tokens, x.priority));
        } else {
            pool.sort_unstable_by_key(|x| x.priority);
        }

        let start_idx = selected.len();
        let mut lane_prob_counts: HashMap<u64, usize> = HashMap::new();
        let mut used_toks = 0usize;

        if let Some(think_share) = rule.target_think_share {
            let think_budget = ((rule.target_tokens as f64) * think_share).round() as usize;
            let nothink_budget = rule.target_tokens.saturating_sub(think_budget);
            let think_pool: Vec<&V3Item> = pool.iter().copied().filter(|x| x.thinking).collect();
            let nothink_pool: Vec<&V3Item> = pool.iter().copied().filter(|x| !x.thinking).collect();
            used_toks += select_subset(
                &think_pool,
                think_budget,
                rule.max_per_prob,
                global_max_per_prob,
                &mut lane_prob_counts,
                &mut global_prob_counts,
                &mut used_payloads,
                &mut selected,
                rule.allow_repeat,
            );
            used_toks += select_subset(
                &nothink_pool,
                nothink_budget,
                rule.max_per_prob,
                global_max_per_prob,
                &mut lane_prob_counts,
                &mut global_prob_counts,
                &mut used_payloads,
                &mut selected,
                rule.allow_repeat,
            );
            // If one half under-supplied, top up from remaining unseen items in the other half
            if used_toks < rule.target_tokens {
                let rem = rule.target_tokens - used_toks;
                used_toks += select_subset(
                    &pool,
                    rem,
                    rule.max_per_prob,
                    global_max_per_prob,
                    &mut lane_prob_counts,
                    &mut global_prob_counts,
                    &mut used_payloads,
                    &mut selected,
                    rule.allow_repeat,
                );
            }
        } else if let Some(fn_share) = rule.target_fn_share {
            let fn_budget = ((rule.target_tokens as f64) * fn_share).round() as usize;
            let fn_pool: Vec<&V3Item> = pool.iter().copied().filter(|x| x.is_fn).collect();
            let stdio_pool: Vec<&V3Item> = pool.iter().copied().filter(|x| !x.is_fn).collect();
            let fn_used = select_subset(
                &fn_pool,
                fn_budget,
                rule.max_per_prob,
                global_max_per_prob,
                &mut lane_prob_counts,
                &mut global_prob_counts,
                &mut used_payloads,
                &mut selected,
                rule.allow_repeat,
            );
            let rem = rule.target_tokens.saturating_sub(fn_used);
            let stdio_used = select_subset(
                &stdio_pool,
                rem,
                rule.max_per_prob,
                global_max_per_prob,
                &mut lane_prob_counts,
                &mut global_prob_counts,
                &mut used_payloads,
                &mut selected,
                rule.allow_repeat,
            );
            used_toks = fn_used + stdio_used;
            // If stdio was short, allow remaining unseen fn items to top up the remainder
            if used_toks < rule.target_tokens {
                let rem2 = rule.target_tokens - used_toks;
                used_toks += select_subset(
                    &fn_pool,
                    rem2,
                    rule.max_per_prob,
                    global_max_per_prob,
                    &mut lane_prob_counts,
                    &mut global_prob_counts,
                    &mut used_payloads,
                    &mut selected,
                    rule.allow_repeat,
                );
            }
        } else {
            used_toks = select_subset(
                &pool,
                rule.target_tokens,
                rule.max_per_prob,
                global_max_per_prob,
                &mut lane_prob_counts,
                &mut global_prob_counts,
                &mut used_payloads,
                &mut selected,
                rule.allow_repeat,
            );
        }

        // Normalize lane tag on selected items (e.g., S2 merged lane name)
        for it in &mut selected[start_idx..] {
            it.lane = rule.lane.clone();
        }
        let slice = &selected[start_idx..];
        let fn_toks: usize = slice.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let think_toks: usize = slice.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        lane_stats.insert(
            rule.lane.clone(),
            json!({
                "target_tokens": rule.target_tokens,
                "selected_tokens": used_toks,
                "fill_ratio": if rule.target_tokens > 0 { used_toks as f64 / rule.target_tokens as f64 } else { 1.0 },
                "selected_rows": slice.len(),
                "think_tokens": think_toks,
                "fn_tokens": fn_toks,
                "fn_token_share": if used_toks > 0 { fn_toks as f64 / used_toks as f64 } else { 0.0 },
            }),
        );
    }

    // Deterministic global shuffle using keyed SHA-256 over (seed, index, priority)
    let mut keyed: Vec<(u64, usize)> = selected
        .iter()
        .enumerate()
        .map(|(i, it)| {
            let mut h = Sha256::new();
            h.update(seed.to_le_bytes());
            h.update((i as u64).to_le_bytes());
            h.update(it.priority.to_le_bytes());
            let out = h.finalize();
            (u64::from_le_bytes(out[0..8].try_into().unwrap()), i)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(k, _)| k);

    let train_dir = out_dir.join("train_jsonl");
    let prov_dir = out_dir.join("provenance");
    fs::create_dir_all(&train_dir).with_context(|| format!("create {:?}", train_dir))?;
    fs::create_dir_all(&prov_dir).with_context(|| format!("create {:?}", prov_dir))?;

    let shards = num_shards.max(1);
    let mut train_writers: Vec<BufWriter<File>> = Vec::with_capacity(shards);
    let mut prov_writers: Vec<BufWriter<File>> = Vec::with_capacity(shards);
    let mut train_hashes: Vec<Sha256> = (0..shards).map(|_| Sha256::new()).collect();
    let mut shard_rows: Vec<usize> = vec![0; shards];
    let mut shard_tokens: Vec<usize> = vec![0; shards];

    for s in 0..shards {
        let tp = train_dir.join(format!("part-{:02}.jsonl", s));
        let pp = prov_dir.join(format!("part-{:02}.jsonl", s));
        train_writers.push(BufWriter::with_capacity(2 << 20, File::create(&tp)?));
        prov_writers.push(BufWriter::with_capacity(1 << 20, File::create(&pp)?));
    }

    let mut total_tokens = 0usize;
    let mut total_think_tokens = 0usize;
    let mut total_think_rows = 0usize;
    let mut by_source: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for (out_idx, (_, src_idx)) in keyed.into_iter().enumerate() {
        let it = &selected[src_idx];
        let s = out_idx % shards;
        let line = format!("{}\n", it.payload);
        train_writers[s].write_all(line.as_bytes())?;
        train_hashes[s].update(line.as_bytes());
        let prov_line = format!(
            "{}\n",
            serde_json::to_string(&json!({
                "lane": it.lane,
                "source": it.source,
                "thinking": it.thinking,
                "is_fn": it.is_fn,
                "tokens": it.tokens,
                "reasoning_tokens": it.reasoning_tokens,
                "problem_hash": format!("{:016x}", it.problem_hash),
            }))?
        );
        prov_writers[s].write_all(prov_line.as_bytes())?;
        shard_rows[s] += 1;
        shard_tokens[s] += it.tokens;
        total_tokens += it.tokens;
        if it.thinking {
            total_think_tokens += it.tokens;
            total_think_rows += 1;
        }
        let e = by_source.entry(it.source.clone()).or_insert((0, 0));
        e.0 += 1;
        e.1 += it.tokens;
    }

    let mut shard_meta = Vec::with_capacity(shards);
    for s in 0..shards {
        train_writers[s].flush()?;
        prov_writers[s].flush()?;
        let sha = format!("{:x}", train_hashes[s].clone().finalize());
        shard_meta.push(json!({
            "shard": format!("part-{:02}.jsonl", s),
            "rows": shard_rows[s],
            "tokens": shard_tokens[s],
            "sha256": sha,
        }));
    }

    let mut src_map = serde_json::Map::new();
    for (src, (rows, toks)) in by_source {
        src_map.insert(
            src,
            json!({
                "rows": rows,
                "tokens": toks,
                "token_share": if total_tokens > 0 { toks as f64 / total_tokens as f64 } else { 0.0 },
            }),
        );
    }

    Ok(json!({
        "stage": match stage { BuildStage::S1 => "s1", BuildStage::S2 => "s2" },
        "seed": seed,
        "global_max_per_prob": global_max_per_prob,
        "selected_rows": selected.len(),
        "selected_tokens": total_tokens,
        "selected_tokens_m": (total_tokens as f64) / 1e6,
        "think_rows": total_think_rows,
        "think_tokens": total_think_tokens,
        "think_token_share": if total_tokens > 0 { total_think_tokens as f64 / total_tokens as f64 } else { 0.0 },
        "by_lane": lane_stats,
        "by_source": src_map,
        "shards": shard_meta,
    }))
}

//! Global 5-layer deduplication, repetition pruning, per-domain noise/off-topic filtering,
//! and Python AST rejection across all 11 CPT v5 lanes.

use super::*;

#[derive(Clone)]
struct CandEntry {
    part_idx: usize,
    row: usize,
    uid: u128,
    norm_h: u128,
    code_h: u128,
    prompt_h: u64,
    score: i32,
    sketch: [u32; 32],
    reason: &'static str,
    use_prompt_cap: bool,
    use_code_dedup: bool,
}

fn load_sft_rlvr_history() -> Result<(HashSet<u64>, HashSet<u128>)> {
    let b = fs::read(prior::history_path())?;
    ensure!(b.len() % 24 == 0);
    let mut prompts = HashSet::with_capacity(b.len() / 24);
    let mut codes = HashSet::with_capacity(b.len() / 24);
    for w in b.chunks_exact(24) {
        let p = u64::from_le_bytes(w[..8].try_into().unwrap());
        let c = u128::from_le_bytes(w[8..].try_into().unwrap());
        if p != 0 {
            prompts.insert(p);
        }
        if c != 0 {
            codes.insert(c);
        }
    }
    Ok((prompts, codes))
}

pub(crate) fn run() -> Result<()> {
    let t = Instant::now();
    let near_prior = prior::NearPrior::load()?;
    let (sft_prompts, sft_codes) = load_sft_rlvr_history()?;
    eprintln!(
        "[denoise] loaded SFT/RLVR history: prompts={} codes={}",
        sft_prompts.len(),
        sft_codes.len()
    );

    let off_code_ac = ac_ci(&[
        "html element", "css style", "css property", "dom element", "rest api", "http request",
        "web server", "database connection", "sql query", "sql statement", "authentication",
        "password reset", "form validation", "email address", "url parsing", "file upload",
        "jwt token", "currency format", "image brightness", "pixel color", "financial calculator",
        "tax rate", "shopping cart", "employee record", "customer record", "address book",
        "to-do list", "todo list", "mock server", "web application", "api endpoint",
        "button click", "user interface", "phone number", "zip code", "postal code",
    ]);
    let high_code_ac = ac_ci(&[
        "binary search", "monotonic", "sliding window", "disjoint set", "priority queue",
        "invariant", "proof of correctness", "optimality", "dynamic programming", "memoization",
        "backtracking", "greedy", "shortest path", "topological", "segment tree", "fenwick",
        "bitmask", "bipartite", "time limit", "o(n log", "o(log", "o(nlog", "suffix array",
        "path compression", "prefix sum", "modular inverse", "number of ways", "two pointers",
        "amortized", "dijkstra", "subsequence", "subarray", "recurrence", "trie ", "directed graph",
    ]);
    let evidence_ac = ac_ci(&[
        "edge case", "correctness", "worst case", "time complexity", "space complexity",
        "test case", "assert", "boundary case", "example usage", "expected output",
    ]);

    // Collect all ingested parts across all 11 lanes
    let mut parts: Vec<(String, String, usize, bool)> = Vec::new();
    for &lane in ALL_LANES {
        let dir = format!("{WORK}/lanes/{lane}");
        let vj = PathBuf::from(format!("{dir}/valid.json"));
        if !vj.is_file() {
            eprintln!("[denoise] WARN: missing {}/valid.json; skipping lane {lane}", dir);
            continue;
        }
        let v: Value = serde_json::from_reader(File::open(&vj)?)?;
        let is_py_lane = matches!(lane, "l3_py" | "l2_py" | "cp_py");
        if is_py_lane {
            let ast_j = PathBuf::from(format!("{dir}/ast.json"));
            ensure!(
                ast_j.is_file(),
                "missing AST verification {} — run cpt_v4_compile_check.py first!",
                ast_j.display()
            );
        }
        for (i, p) in v["parts"].as_array().unwrap().iter().enumerate() {
            let kept = p["kept"].as_u64().unwrap_or(0) as usize;
            if kept == 0 {
                continue;
            }
            parts.push((lane.to_string(), format!("{dir}/{i:04}"), kept, is_py_lane));
        }
    }
    ensure!(!parts.is_empty(), "no ingested parts found under {WORK}/lanes");

    // Pass 1 (Parallel across all parts): per-doc repetition, noise, AST, and cross-stage D2/D3/D4 checks
    let per_part: Vec<Vec<CandEntry>> = parts
        .par_iter()
        .enumerate()
        .map(|(pidx, (lane, prefix, kept, is_py_lane))| -> Result<Vec<CandEntry>> {
            let bad_set: HashSet<usize> = if *is_py_lane {
                let bp = format!("{prefix}.bad");
                ensure!(Path::new(&bp).is_file(), "missing AST bad file {bp}");
                fs::read_to_string(&bp)?
                    .split_whitespace()
                    .filter_map(|x| x.parse::<usize>().ok())
                    .collect()
            } else {
                HashSet::new()
            };

            let is_strict_74 = matches!(
                lane.as_str(),
                "l3_py" | "l3_cpp" | "cp_py" | "codeio" | "ud_math_l3" | "ufw_l3_ms" | "ufw_l3_qa"
            );
            let min_uniq5 = if is_strict_74 { 74 } else { 72 };
            let use_prompt_cap = matches!(
                lane.as_str(),
                "l3_py" | "l3_cpp" | "cp_py" | "codeio" | "ud_math_l3" | "ufw_l3_qa"
            );
            let use_code_dedup = matches!(lane.as_str(), "l3_py" | "l3_cpp" | "l2_py" | "cp_py");
            let check_off_topic_code = matches!(lane.as_str(), "l3_py" | "l3_cpp");

            let mut out = Vec::with_capacity(*kept);
            let mut words = Vec::new();
            let mut grams = Vec::new();

            let valid_f = BufReader::with_capacity(1 << 20, File::open(format!("{prefix}.valid"))?);
            let pool_f = BufReader::with_capacity(1 << 20, File::open(format!("{prefix}.pool"))?);

            for (row, (vl, pl)) in valid_f.lines().zip(pool_f.lines()).enumerate() {
                let vl = vl?;
                let pl = pl?;
                let f: Vec<&str> = vl.split('\t').collect();
                ensure!(f.len() == 10, "bad valid line in {prefix}.valid row {row}");
                let prompt_h = u64::from_str_radix(f[2], 16)?;
                let code_h = u128::from_str_radix(f[3], 16)?;
                let norm_h = u128::from_str_radix(f[4], 16)?;
                let base_score: i32 = f[6].parse()?;
                let nt: usize = f[8].parse()?;
                let uid = u128::from_str_radix(f[9], 16)?;

                let mut entry = CandEntry {
                    part_idx: pidx,
                    row,
                    uid,
                    norm_h,
                    code_h,
                    prompt_h,
                    score: base_score,
                    sketch: [0u32; 32],
                    reason: "",
                    use_prompt_cap,
                    use_code_dedup,
                };

                if bad_set.contains(&row) {
                    entry.reason = "ast_compile_fail";
                    out.push(entry);
                    continue;
                }
                if use_code_dedup && code_h != 0 && sft_codes.contains(&code_h) {
                    entry.reason = "d3_sft_rlvr_code";
                    out.push(entry);
                    continue;
                }
                if use_prompt_cap && prompt_h != 0 && sft_prompts.contains(&prompt_h) {
                    entry.reason = "d3_sft_rlvr_prompt";
                    out.push(entry);
                    continue;
                }
                if near_prior.has_norm_text(norm_h) {
                    entry.reason = "d2_prior_norm_text";
                    out.push(entry);
                    continue;
                }
                if use_code_dedup && near_prior.has_code_hash(code_h) {
                    entry.reason = "d2_prior_code_hash";
                    out.push(entry);
                    continue;
                }
                if use_prompt_cap && near_prior.has_prompt_key(prompt_h) {
                    entry.reason = "d3_prior_prompt_key";
                    out.push(entry);
                    continue;
                }

                let v: Value = serde_json::from_str(&pl)?;
                let text = v["text"].as_str().unwrap_or("");
                let (n_words, uniq5, sketch) = uniq5_and_sketch(text, &mut words, &mut grams);
                entry.sketch = sketch;

                if n_words < 32 || uniq5 < min_uniq5 || repeated_line_share_exceeds(text, 1, 5) {
                    entry.reason = "repeat_or_sparse";
                } else if check_off_topic_code && !high_code_ac.is_match(text) && off_code_ac.is_match(text) {
                    entry.reason = "off_topic_code";
                } else if near_prior.is_near_dup(&sketch, 26) {
                    entry.reason = "d4_prior_v3_v4_minhash";
                } else {
                    // Quality score for ranking
                    let mut sc = base_score;
                    if check_off_topic_code {
                        if high_code_ac.is_match(text) {
                            sc += 12;
                        }
                        sc += evidence_ac.find_iter(text).take(5).count() as i32;
                    }
                    sc += ((uniq5 as i32 - 85) / 3).clamp(-10, 4);
                    if uniq5 < 80 {
                        sc -= 8;
                    }
                    if nt > 4096 {
                        sc += 4;
                    }
                    entry.score = sc;
                }
                out.push(entry);
            }
            ensure!(out.len() == *kept, "row mismatch in {prefix}");
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;

    eprintln!(
        "[denoise] Pass 1 (parallel per-doc + cross-stage D2/D3/D4) done in {:.1}s",
        t.elapsed().as_secs_f64()
    );

    // Pass 2 (Global in-corpus D1 + D2 + D3 + D4 across all 11 lanes, highest score first)
    let mut order: Vec<(i32, usize, usize)> = Vec::new();
    for (pidx, v) in per_part.iter().enumerate() {
        for e in v {
            order.push((e.score, pidx, e.row));
        }
    }
    order.par_sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut seen_uid: HashSet<u128> = HashSet::with_capacity(order.len());
    let mut seen_norm: HashSet<u128> = HashSet::with_capacity(order.len());
    let mut seen_code: HashSet<u128> = HashSet::with_capacity(order.len() / 2);
    let mut seen_prompt: HashSet<u64> = HashSet::with_capacity(order.len() / 2);
    let mut lsh_bands: [HashMap<[u32; 2], Vec<(u32, u32)>>; 4] = [
        HashMap::with_capacity(order.len() / 2),
        HashMap::with_capacity(order.len() / 2),
        HashMap::with_capacity(order.len() / 2),
        HashMap::with_capacity(order.len() / 2),
    ];

    let mut keep_scores: Vec<Vec<i32>> = per_part.iter().map(|v| vec![-1000; v.len()]).collect();
    let mut stats: BTreeMap<String, BTreeMap<&'static str, usize>> = BTreeMap::new();

    for (_, pidx, row) in order {
        let e = &per_part[pidx][row];
        let lane = &parts[pidx].0;
        let mut why = e.reason;

        if why.is_empty() {
            if !seen_uid.insert(e.uid) {
                why = "d1_in_corpus_fp128";
            } else if !seen_norm.insert(e.norm_h) {
                why = "d2_in_corpus_norm_text";
            } else if e.use_code_dedup && e.code_h != 0 && !seen_code.insert(e.code_h) {
                why = "d2_in_corpus_code_hash";
            } else if e.use_prompt_cap && e.prompt_h != 0 && !seen_prompt.insert(e.prompt_h) {
                why = "d3_in_corpus_prompt_cap";
            } else if e.sketch[31] != 0 {
                let sk = &e.sketch;
                'lsh: for band in 0..4 {
                    let key = [sk[band * 2], sk[band * 2 + 1]];
                    if let Some(cands) = lsh_bands[band].get(&key) {
                        for &(op, orow) in cands.iter().rev().take(96) {
                            let other = &per_part[op as usize][orow as usize].sketch;
                            if minhash_shared(sk, other, 26) >= 26 {
                                why = "d4_in_corpus_minhash";
                                break 'lsh;
                            }
                        }
                    }
                }
                if why.is_empty() {
                    for band in 0..4 {
                        let key = [sk[band * 2], sk[band * 2 + 1]];
                        lsh_bands[band]
                            .entry(key)
                            .or_default()
                            .push((pidx as u32, row as u32));
                    }
                }
            }
        }

        let label = if why.is_empty() { "eligible" } else { why };
        *stats.entry(lane.clone()).or_default().entry(label).or_insert(0) += 1;
        if why.is_empty() {
            keep_scores[pidx][row] = e.score;
        }
    }

    // Write per-part `.keep` files in parallel
    parts
        .par_iter()
        .enumerate()
        .try_for_each(|(pidx, (_, prefix, _, _))| -> Result<()> {
            let mut out = BufWriter::new(File::create(format!("{prefix}.keep"))?);
            for &sc in &keep_scores[pidx] {
                writeln!(out, "{sc}")?;
            }
            out.flush()?;
            Ok(())
        })?;

    let report = json!({
        "elapsed_s": t.elapsed().as_secs_f64(),
        "by_lane": stats,
    });
    fs::write(
        format!("{WORK}/denoise_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    eprintln!(
        "[denoise] COMPLETE in {:.1}s -> {WORK}/denoise_report.json",
        t.elapsed().as_secs_f64()
    );
    for (lane, m) in &stats {
        eprintln!("  {lane:14}: {m:?}");
    }
    Ok(())
}

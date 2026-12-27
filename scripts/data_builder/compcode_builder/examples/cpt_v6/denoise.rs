//! Global 5-layer deduplication, repetition pruning, per-domain noise/off-topic filtering,
//! and Python AST rejection across all 16 CPT v6/v7 lanes.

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

pub(super) fn load_sft_rlvr_history() -> Result<(HashSet<u64>, HashSet<u128>)> {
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

    let mut parts: Vec<(String, String, usize, bool)> = Vec::new();
    for &lane in ALL_LANES {
        let dir = format!("{WORK}/lanes/{lane}");
        let vj = PathBuf::from(format!("{dir}/valid.json"));
        if !vj.is_file() {
            eprintln!("[denoise] WARN: missing {}/valid.json; skipping lane {lane}", dir);
            continue;
        }
        let v: Value = serde_json::from_reader(File::open(&vj)?)?;
        let is_py_lane = is_py_ast_lane(lane);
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
                "l3_py_clean" | "l3_cpp" | "opc_algo" | "opc_snip" | "kodcode_v1" | "rstar_py" | "cp_py" | "codeio" | "ud_math_l3" | "ufw_l3_ms" | "ufw_l3_qa"
            );
            let min_uniq5 = if is_strict_74 { 74 } else { 72 };
            let use_prompt_cap = matches!(
                lane.as_str(),
                "l3_py_clean" | "l3_cpp" | "opc_algo" | "kodcode_v1" | "rstar_py" | "cp_py" | "codeio" | "ud_math_l3" | "ufw_l3_qa"
            );
            let use_code_dedup = is_py_ast_lane(lane) || lane == "l3_cpp";
            let check_off_topic = matches!(lane.as_str(), "l3_py_clean" | "l3_cpp" | "opc_algo" | "opc_snip");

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
                if has_cjk(text) {
                    entry.reason = "cjk_text";
                    out.push(entry);
                    continue;
                }
                if *is_py_lane && has_third_party_py_import(text) {
                    entry.reason = "third_party_import";
                    out.push(entry);
                    continue;
                }
                if *is_py_lane && has_defensive_raise(text) {
                    entry.reason = "py_defensive_raise";
                    out.push(entry);
                    continue;
                }
                let (n_words, uniq5, sketch) = uniq5_and_sketch(text, &mut words, &mut grams);
                entry.sketch = sketch;

                if n_words < 28 || uniq5 < min_uniq5 || repeated_line_share_exceeds(text, 1, 5) {
                    entry.reason = "repeat_or_sparse";
                } else if check_off_topic && !high_code_ac.is_match(text) && off_code_ac.is_match(text) {
                    entry.reason = "off_topic_code";
                } else if near_prior.is_near_dup(&sketch, 26) {
                    entry.reason = "d4_prior_minhash";
                } else {
                    if uniq5 >= 90 {
                        entry.score += 3;
                    }
                }
                out.push(entry);
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;

    // Pass 2 (Global deterministic dedup across all 16 lanes, best score wins!)
    let mut flat: Vec<CandEntry> = per_part.into_iter().flatten().collect();
    let total_rows = flat.len();
    let mut order: Vec<usize> = (0..total_rows).collect();
    order.par_sort_unstable_by(|&a, &b| {
        flat[b]
            .score
            .cmp(&flat[a].score)
            .then(flat[a].uid.cmp(&flat[b].uid))
    });

    let mut seen_uid: HashSet<u128> = HashSet::with_capacity(total_rows);
    let mut seen_norm: HashSet<u128> = HashSet::with_capacity(total_rows);
    let mut seen_code: HashSet<u128> = HashSet::with_capacity(total_rows / 2);
    let mut prompt_cnt: HashMap<u64, u8> = HashMap::with_capacity(total_rows / 2);
    let mut kept_sketches: Vec<[u32; 32]> = Vec::with_capacity(total_rows / 2);
    let mut bands: [HashMap<[u32; 2], Vec<u32>>; 4] = [
        HashMap::with_capacity(1 << 18),
        HashMap::with_capacity(1 << 18),
        HashMap::with_capacity(1 << 18),
        HashMap::with_capacity(1 << 18),
    ];

    let mut drop_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut lane_kept: BTreeMap<String, usize> = BTreeMap::new();
    let mut lane_dropped: BTreeMap<String, usize> = BTreeMap::new();

    for idx in order {
        let e = &mut flat[idx];
        let lane = &parts[e.part_idx].0;
        if !e.reason.is_empty() {
            *drop_counts.entry(e.reason).or_insert(0) += 1;
            *lane_dropped.entry(lane.clone()).or_insert(0) += 1;
            continue;
        }
        if !seen_uid.insert(e.uid) {
            e.reason = "d1_intra_exact_uid";
        } else if !seen_norm.insert(e.norm_h) {
            e.reason = "d2_intra_norm_text";
        } else if e.use_code_dedup && e.code_h != 0 && !seen_code.insert(e.code_h) {
            e.reason = "d2_intra_code_hash";
        } else if e.use_prompt_cap && e.prompt_h != 0 {
            let c = prompt_cnt.entry(e.prompt_h).or_insert(0);
            if *c >= 2 {
                e.reason = "d3_intra_prompt_cap";
            } else {
                *c += 1;
            }
        }
        if e.reason.is_empty() && e.sketch[31] != 0 {
            let mut dup = false;
            for band in 0..4 {
                let key = [e.sketch[band * 2], e.sketch[band * 2 + 1]];
                if let Some(cands) = bands[band].get(&key) {
                    for &kidx in cands.iter().rev().take(64) {
                        if minhash_shared(&e.sketch, &kept_sketches[kidx as usize], 26) >= 26 {
                            dup = true;
                            break;
                        }
                    }
                }
                if dup {
                    break;
                }
            }
            if dup {
                e.reason = "d4_intra_minhash";
            } else {
                let kidx = kept_sketches.len() as u32;
                kept_sketches.push(e.sketch);
                for band in 0..4 {
                    let key = [e.sketch[band * 2], e.sketch[band * 2 + 1]];
                    bands[band].entry(key).or_default().push(kidx);
                }
            }
        }
        if e.reason.is_empty() {
            *lane_kept.entry(lane.clone()).or_insert(0) += 1;
        } else {
            *drop_counts.entry(e.reason).or_insert(0) += 1;
            *lane_dropped.entry(lane.clone()).or_insert(0) += 1;
        }
    }

    // Write per-part `.keep` score files (-9999 for dropped, positive score for kept)
    let mut part_scores: Vec<Vec<i32>> = parts.iter().map(|(_, _, k, _)| vec![-9999; *k]).collect();
    for e in &flat {
        if e.reason.is_empty() {
            part_scores[e.part_idx][e.row] = e.score;
        }
    }
    parts
        .par_iter()
        .zip(part_scores.par_iter())
        .try_for_each(|((_, prefix, _, _), sc)| -> Result<()> {
            let mut w = BufWriter::new(File::create(format!("{prefix}.keep"))?);
            for s in sc {
                writeln!(w, "{s}")?;
            }
            w.flush()?;
            Ok(())
        })?;

    let kept_total: usize = lane_kept.values().sum();
    let summary = json!({
        "total_in": total_rows,
        "kept": kept_total,
        "dropped": total_rows - kept_total,
        "drop_reasons": drop_counts,
        "lane_kept": lane_kept,
        "lane_dropped": lane_dropped,
        "elapsed_s": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/denoise_summary.json"), serde_json::to_vec_pretty(&summary)?)?;
    eprintln!(
        "[denoise] COMPLETE in {:.1}s: kept={kept_total}/{total_rows} drops={drop_counts:?}",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

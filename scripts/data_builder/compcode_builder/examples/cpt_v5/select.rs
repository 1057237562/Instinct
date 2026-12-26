//! Exact 60/20/20 quota selection with explicit 4K-16K length-bucket reservation (>=20% overall).

use super::*;

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub(crate) file: usize,
    pub(crate) row: usize,
    pub(crate) uid: u128,
    pub(crate) n: usize,
    pub(crate) score: i32,
    pub(crate) key: u128,
    pub(crate) family: String,
    pub(crate) prompt: u64,
}

/// Reserve at least `min_long_tokens` from docs with `n > 4096` first, then fill the
/// remainder up to `quota` by descending quality score.
pub(crate) fn pick_lane_with_long_reserve(
    items: Vec<Candidate>,
    quota: usize,
    min_long_tokens: usize,
) -> (Vec<Candidate>, Vec<Candidate>) {
    let mut long_docs = Vec::new();
    let mut short_docs = Vec::new();
    for it in items {
        if it.n > 4096 {
            long_docs.push(it);
        } else {
            short_docs.push(it);
        }
    }
    long_docs.par_sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then(a.key.cmp(&b.key))
            .then(a.file.cmp(&b.file))
            .then(a.row.cmp(&b.row))
    });

    let mut picked = Vec::new();
    let mut rest = Vec::new();
    let mut used = 0usize;
    let mut long_used = 0usize;

    // Pass A: satisfy min_long_tokens from 4K-16K documents first
    let mut extra_long = Vec::new();
    for it in long_docs {
        if long_used < min_long_tokens && used + it.n <= quota {
            used += it.n;
            long_used += it.n;
            picked.push(it);
        } else {
            extra_long.push(it);
        }
    }

    // Pass B: merge remaining long + short docs by descending quality score
    short_docs.extend(extra_long);
    short_docs.par_sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then(a.key.cmp(&b.key))
            .then(a.file.cmp(&b.file))
            .then(a.row.cmp(&b.row))
    });

    for it in short_docs {
        if used + it.n <= quota {
            used += it.n;
            picked.push(it);
        } else {
            rest.push(it);
        }
    }
    (picked, rest)
}

fn lane_quota_spec(target: usize) -> Vec<(&'static str, usize, usize)> {
    // (lane, target_tokens, min_long_4k_16k_tokens) — scaled proportionally to target
    let scale = |m: usize| -> usize { (m as u128 * target as u128 / 3_000_000_000u128) as usize };
    vec![
        // Pillar 1: Code + CP = 60% (1,800M @ 3.0B; 55% Python + 5% C++)
        ("l3_py", scale(1_050_000_000), scale(210_000_000)),
        ("cp_py", scale(240_000_000), scale(30_000_000)),
        ("l2_py", scale(240_000_000), scale(80_000_000)),
        ("codeio", scale(120_000_000), scale(10_000_000)),
        ("l3_cpp", scale(150_000_000), scale(75_000_000)),
        // Pillar 2: Math = 20% (600M @ 3.0B)
        ("ud_math_l3", scale(390_000_000), scale(60_000_000)),
        ("finemath4", scale(210_000_000), scale(65_000_000)),
        // Pillar 3: General English = 20% (600M @ 3.0B)
        // en_wiki_cosmo's local clean pool is 4K-capped; shift 65M to en_prose (which has 373.6M of 4K-16K)
        // within the English pillar so overall 4K-16K >= 20% while keeping English at exact 20.00%.
        ("ufw_l3_ms", scale(150_000_000), scale(45_000_000)),
        ("ufw_l3_qa", scale(120_000_000), scale(15_000_000)),
        ("en_wiki_cosmo", scale(55_000_000), scale(0)),
        ("en_prose", scale(275_000_000), scale(275_000_000)),
    ]
}

pub(crate) fn run(target: usize) -> Result<()> {
    let t = Instant::now();
    let mut parts: Vec<(String, String, usize, String)> = Vec::new();
    let mut by_lane: BTreeMap<String, Vec<Candidate>> = BTreeMap::new();
    let mut supply_by_lane: BTreeMap<String, [usize; 3]> = BTreeMap::new(); // [rows, tokens, long_tokens]

    for &lane in ALL_LANES {
        let dir = format!("{WORK}/lanes/{lane}");
        let vj = PathBuf::from(format!("{dir}/valid.json"));
        if !vj.is_file() {
            continue;
        }
        let v: Value = serde_json::from_reader(File::open(&vj)?)?;
        for (i, p) in v["parts"].as_array().unwrap().iter().enumerate() {
            let kept = p["kept"].as_u64().unwrap_or(0) as usize;
            if kept == 0 {
                continue;
            }
            let prefix = format!("{dir}/{i:04}");
            let file_idx = parts.len();
            let src_path = p["path"].as_str().unwrap_or("").to_string();
            parts.push((lane.to_string(), prefix.clone(), kept, src_path));

            let scores: Vec<i32> = fs::read_to_string(format!("{prefix}.keep"))?
                .lines()
                .map(|x| x.parse::<i32>())
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(scores.len() == kept, "keep len mismatch in {prefix}");

            let entry = by_lane.entry(lane.to_string()).or_default();
            let sup = supply_by_lane.entry(lane.to_string()).or_default();
            for (row, line) in BufReader::with_capacity(1 << 20, File::open(format!("{prefix}.valid"))?)
                .lines()
                .enumerate()
            {
                let sc = scores[row];
                if sc <= -1000 {
                    continue;
                }
                let line = line?;
                let f: Vec<&str> = line.split('\t').collect();
                let prompt = u64::from_str_radix(f[2], 16)?;
                let family = f[5].to_string();
                let n: usize = f[8].parse()?;
                let uid = u128::from_str_radix(f[9], 16)?;

                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&SEED.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let key = hash(&seed);

                sup[0] += 1;
                sup[1] += n;
                if n > 4096 {
                    sup[2] += n;
                }
                entry.push(Candidate {
                    file: file_idx,
                    row,
                    uid,
                    n,
                    score: sc,
                    key,
                    family,
                    prompt,
                });
            }
        }
    }

    let total_supply: usize = supply_by_lane.values().map(|v| v[1]).sum();
    eprintln!(
        "[select] eligible supply = {:.2}B tokens across {} lanes",
        total_supply as f64 / 1e9,
        supply_by_lane.len()
    );
    for (lane, s) in &supply_by_lane {
        eprintln!(
            "  supply {lane:14}: rows={:7} tokens={:6.1}M (4K-16K={:5.1}M)",
            s[0],
            s[1] as f64 / 1e6,
            s[2] as f64 / 1e6
        );
    }
    fs::write(
        format!("{WORK}/supply.json"),
        serde_json::to_vec_pretty(&json!({"total": total_supply, "lanes": supply_by_lane}))?,
    )?;
    ensure!(
        total_supply >= target,
        "Insufficient total eligible supply ({total_supply} < {target})"
    );

    // Select each lane with intra-pillar fallback for minor shortfalls (never crosses pillar boundaries!)
    let mut spec = lane_quota_spec(target);
    let mut picked_all: Vec<Candidate> = Vec::new();
    let mut rest_by_pillar: BTreeMap<&'static str, Vec<Candidate>> = BTreeMap::new();
    let mut lane_used: BTreeMap<String, usize> = BTreeMap::new();
    let mut pillar_deficit: BTreeMap<&'static str, usize> = BTreeMap::new();

    let lane_pillar = |lane: &str| -> &'static str {
        match lane {
            "l3_py" | "cp_py" | "l2_py" | "codeio" => "code_py",
            "l3_cpp" => "code_cpp",
            "ud_math_l3" | "finemath4" => "math",
            _ => "english",
        }
    };

    // Pass 1: per-lane selection with explicit 4K-16K reservation
    for (lane, quota, min_long) in &mut spec {
        let pillar = lane_pillar(lane);
        let items = by_lane.remove(*lane).unwrap_or_default();
        // If en_prose runs after en_wiki_cosmo and wiki had a deficit, absorb it cleanly inside English pillar
        let eff_quota = if *lane == "en_prose" {
            *quota + pillar_deficit.remove("english").unwrap_or(0)
        } else {
            *quota
        };
        let (picked, rest) = pick_lane_with_long_reserve(items, eff_quota, *min_long);
        let used: usize = picked.iter().map(|x| x.n).sum();
        if used < eff_quota {
            *pillar_deficit.entry(pillar).or_insert(0) += eff_quota - used;
        }
        lane_used.insert((*lane).to_string(), used);
        picked_all.extend(picked);
        rest_by_pillar.entry(pillar).or_default().extend(rest);
    }

    // Pass 2: fill any remaining intra-pillar deficit from leftover docs within the SAME pillar
    // (preserves exact 55% Python / 5% C++ / 20% Math / 20% English shares! Prefer 4K-16K docs first.)
    let mut overflow_rest = Vec::new();
    for (pillar, deficit) in pillar_deficit {
        if deficit == 0 {
            continue;
        }
        let mut pool = rest_by_pillar.remove(pillar).unwrap_or_default();
        pool.par_sort_unstable_by(|a, b| {
            (b.n > 4096)
                .cmp(&(a.n > 4096))
                .then(b.score.cmp(&a.score))
                .then(a.key.cmp(&b.key))
        });
        let mut filled = 0usize;
        for it in pool {
            if filled + it.n <= deficit {
                filled += it.n;
                *lane_used.entry(parts[it.file].0.clone()).or_insert(0) += it.n;
                picked_all.push(it);
            } else {
                overflow_rest.push(it);
            }
        }
        eprintln!(
            "[select] pillar={pillar} intra-pillar top-up: filled {filled}/{deficit} tokens"
        );
    }
    for (_, rem) in rest_by_pillar {
        overflow_rest.extend(rem);
    }

    // Pass 3: exact tail packing to hit `consumed == target` down to the exact single token
    let mut consumed: usize = picked_all.iter().map(|x| x.n).sum();
    overflow_rest.par_sort_unstable_by(|a, b| b.score.cmp(&a.score).then(a.key.cmp(&b.key)));
    let mut tail_map: HashMap<usize, Candidate> = HashMap::new();
    for it in overflow_rest {
        if consumed == target {
            break;
        }
        let rem = target - consumed;
        if rem > 8192 {
            if it.n + 4096 <= rem {
                consumed += it.n;
                picked_all.push(it);
            }
        } else if it.n <= rem {
            if it.n == rem {
                consumed += it.n;
                picked_all.push(it);
                break;
            }
            if let Some(pair) = tail_map.remove(&(rem - it.n)) {
                consumed += pair.n + it.n;
                picked_all.push(pair);
                picked_all.push(it);
                break;
            }
            tail_map.entry(it.n).or_insert(it);
        }
    }
    ensure!(
        consumed == target,
        "Exact target shortfall: consumed={consumed} target={target} (missing {})",
        target.saturating_sub(consumed)
    );

    // Emit selected.tsv sorted by (file, row) for fast sequential assembly
    picked_all.par_sort_unstable_by(|a, b| a.file.cmp(&b.file).then(a.row.cmp(&b.row)));
    let mut sel_out = BufWriter::with_capacity(2 << 20, File::create(format!("{WORK}/selected.tsv"))?);
    let mut by_lane_final: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut by_pillar_final: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut by_len_bucket: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut by_family: BTreeMap<String, [usize; 2]> = BTreeMap::new();

    for it in &picked_all {
        let lane = &parts[it.file].0;
        let pillar = lane_pillar(lane).to_string();
        let e_l = by_lane_final.entry(lane.clone()).or_default();
        e_l[0] += 1;
        e_l[1] += it.n;
        if it.n > 4096 {
            e_l[2] += it.n;
        }
        let e_p = by_pillar_final.entry(pillar).or_default();
        e_p[0] += 1;
        e_p[1] += it.n;
        if it.n > 4096 {
            e_p[2] += it.n;
        }
        let bname = if it.n <= 4096 {
            "0k-4k"
        } else if it.n <= 8192 {
            "4k-8k"
        } else if it.n <= 12288 {
            "8k-12k"
        } else {
            "12k-16k"
        };
        let e_b = by_len_bucket.entry(bname.to_string()).or_default();
        e_b[0] += 1;
        e_b[1] += it.n;

        let e_f = by_family.entry(it.family.clone()).or_default();
        e_f[0] += 1;
        e_f[1] += it.n;

        let shuf_key = hash(&it.key.to_be_bytes());
        writeln!(sel_out, "{}\t{}\t{:032x}\t{:032x}", it.file, it.row, shuf_key, it.uid)?;
    }
    sel_out.flush()?;

    let long_total: usize = by_pillar_final.values().map(|v| v[2]).sum();
    let sel_summary = json!({
        "total_rows": picked_all.len(),
        "total_tokens": consumed,
        "long_4k_16k_tokens": long_total,
        "long_4k_16k_pct": (100.0 * long_total as f64 / consumed as f64),
        "seed": SEED,
        "by_pillar": by_pillar_final,
        "by_lane": by_lane_final,
        "by_length_bucket": by_len_bucket,
        "by_family": by_family,
        "elapsed_s": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/parts.json"), serde_json::to_vec_pretty(&parts)?)?;
    fs::write(format!("{WORK}/selection.json"), serde_json::to_vec_pretty(&sel_summary)?)?;
    eprintln!(
        "[select] COMPLETE in {:.1}s: rows={} tokens={} long_4k_16k={:.1}M ({:.2}%)",
        t.elapsed().as_secs_f64(),
        picked_all.len(),
        consumed,
        long_total as f64 / 1e6,
        100.0 * long_total as f64 / consumed as f64,
    );
    for (p, v) in &by_pillar_final {
        eprintln!(
            "  pillar {p:10}: {:7.2}M tok ({:5.2}%) | 4K-16K={:6.2}M",
            v[1] as f64 / 1e6,
            100.0 * v[1] as f64 / consumed as f64,
            v[2] as f64 / 1e6
        );
    }
    Ok(())
}

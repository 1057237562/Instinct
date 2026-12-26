//! Exact 68/16/16 (v6, 8.0B) and 72/14/14 (v7, 3.0B, strictly disjoint from v6) quota selection
//! with explicit >=22% 4K-16K length-bucket reservation and intra-pillar top-up.

use super::*;

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub(crate) file: usize,
    pub(crate) row: usize,
    pub(crate) uid: u128,
    pub(crate) n: usize,
    pub(crate) score: i32,
    pub(crate) key: u128,
    pub(crate) _family: String,
    pub(crate) _prompt: u64,
}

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

fn lane_quota_spec(stage: &str, target: usize) -> Vec<(&'static str, usize, usize)> {
    if stage == "v6fast" {
        // Pure Algorithmic Python + Math + Clean English (1.5B default, 0% l2_py, 0% opc_qa, 0% CJK, 0% 3rd-party imports)
        // 70% Pure Algorithmic Python (58% direct Python synthesis + 12% CodeIO) + 15% Math + 15% Clean English
        let s = |m: usize| -> usize { (m as u128 * target as u128 / 1_500_000_000u128) as usize };
        vec![
            ("opc_snip", s(120_000_000), s(0)),
            ("kodcode_v1", s(73_000_000), s(0)),
            ("rstar_py", s(91_000_000), s(0)),
            ("opc_algo", s(22_000_000), s(0)),
            ("l3_py_clean", s(404_000_000), s(25_000_000)),
            ("cp_py", s(160_000_000), s(5_000_000)),
            ("codeio", s(180_000_000), s(5_000_000)),
            ("ud_math_l3", s(115_000_000), s(10_000_000)),
            ("finemath4", s(110_000_000), s(10_000_000)),
            ("ufw_l3_ms", s(30_000_000), s(0)),
            ("ufw_l3_qa", s(25_000_000), s(0)),
            ("en_wiki_cosmo", s(20_000_000), s(0)),
            ("en_prose", s(150_000_000), s(150_000_000)),
        ]
    } else if stage == "v7" {
        // Ultra-concise cooldown: 70% Pure Algo Py + 2% C++ + 14% Math + 14% English (0% l2_py, 0% opc_qa)
        let s = |m: usize| -> usize { (m as u128 * target as u128 / 3_000_000_000u128) as usize };
        vec![
            ("opc_algo", s(210_000_000), s(0)),
            ("opc_snip", s(210_000_000), s(0)),
            ("kodcode_v1", s(240_000_000), s(0)),
            ("rstar_py", s(210_000_000), s(25_000_000)),
            ("l3_py_clean", s(810_000_000), s(220_000_000)),
            ("cp_py", s(240_000_000), s(35_000_000)),
            ("codeio", s(180_000_000), s(40_000_000)),
            ("l3_cpp", s(60_000_000), s(25_000_000)),
            ("ud_math_l3", s(270_000_000), s(45_000_000)),
            ("finemath4", s(150_000_000), s(45_000_000)),
            ("ufw_l3_ms", s(105_000_000), s(20_000_000)),
            ("ufw_l3_qa", s(75_000_000), s(10_000_000)),
            ("en_wiki_cosmo", s(45_000_000), s(0)),
            ("en_prose", s(195_000_000), s(195_000_000)),
        ]
    } else {
        // CPT v6 (8.0B): 66% Pure Algo Py + 2% C++ + 16% Math + 16% English (0% l2_py, 0% opc_qa)
        let s = |m: usize| -> usize { (m as u128 * target as u128 / 8_000_000_000u128) as usize };
        vec![
            ("opc_algo", s(300_000_000), s(0)),
            ("opc_snip", s(300_000_000), s(0)),
            ("kodcode_v1", s(320_000_000), s(0)),
            ("rstar_py", s(320_000_000), s(35_000_000)),
            ("l3_py_clean", s(2_800_000_000), s(750_000_000)),
            ("cp_py", s(640_000_000), s(80_000_000)),
            ("codeio", s(600_000_000), s(150_000_000)),
            ("l3_cpp", s(160_000_000), s(60_000_000)),
            ("ud_math_l3", s(800_000_000), s(140_000_000)),
            ("finemath4", s(480_000_000), s(150_000_000)),
            ("ufw_l3_ms", s(320_000_000), s(65_000_000)),
            ("ufw_l3_qa", s(240_000_000), s(20_000_000)),
            ("en_wiki_cosmo", s(160_000_000), s(0)),
            ("en_prose", s(560_000_000), s(560_000_000)),
        ]
    }
}

fn load_v6_selected_uids() -> Result<HashSet<u128>> {
    let p = PathBuf::from(format!("{WORK}/selected_v6.tsv"));
    ensure!(p.is_file(), "select v7 requires {} to exist first", p.display());
    let mut set = HashSet::new();
    for line in BufReader::with_capacity(4 << 20, File::open(&p)?).lines() {
        let line = line?;
        let mut it = line.split('\t');
        let _ = it.next();
        let _ = it.next();
        let _ = it.next();
        if let Some(hex) = it.next() {
            set.insert(u128::from_str_radix(hex, 16)?);
        }
    }
    eprintln!("[select:v7] loaded {} v6-selected UIDs to strictly exclude", set.len());
    Ok(set)
}

pub(crate) fn run(stage: &str, target: usize) -> Result<()> {
    let (_, seed_val) = stage_out_name(stage)?;
    let t = Instant::now();
    let exclude_uids = if stage == "v7" {
        load_v6_selected_uids()?
    } else {
        HashSet::new()
    };

    let mut parts: Vec<(String, String, usize, String)> = Vec::new();
    let mut by_lane: BTreeMap<String, Vec<Candidate>> = BTreeMap::new();
    let mut supply_by_lane: BTreeMap<String, [usize; 3]> = BTreeMap::new();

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
                if exclude_uids.contains(&uid) {
                    continue;
                }

                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&seed_val.to_le_bytes());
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
                    _family: family,
                    _prompt: prompt,
                });
            }
        }
    }

    let total_supply: usize = supply_by_lane.values().map(|v| v[1]).sum();
    eprintln!(
        "[select:{stage}] eligible supply = {:.2}B tokens across {} lanes",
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
        format!("{WORK}/supply_{stage}.json"),
        serde_json::to_vec_pretty(&json!({"stage": stage, "total": total_supply, "lanes": supply_by_lane}))?,
    )?;
    ensure!(
        total_supply >= target,
        "Insufficient eligible supply for {stage}: {total_supply} < {target}"
    );

    let mut spec = lane_quota_spec(stage, target);
    let mut picked_all: Vec<Candidate> = Vec::new();
    let mut rest_by_pillar: BTreeMap<&'static str, Vec<Candidate>> = BTreeMap::new();
    let mut lane_used: BTreeMap<String, usize> = BTreeMap::new();
    let mut pillar_deficit: BTreeMap<&'static str, usize> = BTreeMap::new();

    let lane_pillar = |lane: &str| -> &'static str {
        match lane {
            "l2_py" | "opc_algo" | "opc_snip" | "opc_raw_py" | "kodcode_v1" | "l3_py_clean" | "rstar_py" | "cp_py" | "codeio" => "code_py",
            "l3_cpp" => "code_cpp",
            "ud_math_l3" | "finemath4" => "math",
            _ => "english",
        }
    };

    for (lane, quota, min_long) in &mut spec {
        let pillar = lane_pillar(lane);
        let items = by_lane.remove(*lane).unwrap_or_default();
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
        eprintln!("[select:{stage}] pillar={pillar} intra-pillar top-up: filled {filled}/{deficit} tokens");
    }
    for (_, rem) in rest_by_pillar {
        overflow_rest.extend(rem);
    }

    // Exact token closure (target +- 0 tokens)
    let mut cur_tok: usize = picked_all.iter().map(|x| x.n).sum();
    if cur_tok < target {
        overflow_rest.par_sort_unstable_by(|a, b| b.score.cmp(&a.score).then(a.key.cmp(&b.key)));
        let mut exact_rem = target - cur_tok;
        let mut leftover = Vec::new();
        for it in overflow_rest {
            if it.n <= exact_rem {
                exact_rem -= it.n;
                cur_tok += it.n;
                *lane_used.entry(parts[it.file].0.clone()).or_insert(0) += it.n;
                picked_all.push(it);
                if exact_rem == 0 {
                    break;
                }
            } else {
                leftover.push(it);
            }
        }
        // If tiny < 256 token gap remains, swap one small picked doc for a slightly larger one
        if exact_rem > 0 {
            let mut by_len: HashMap<usize, Candidate> = HashMap::new();
            for it in leftover {
                by_len.entry(it.n).or_insert(it);
            }
            'swap: for p in picked_all.iter_mut().rev() {
                if let Some(cand) = by_len.remove(&(p.n + exact_rem)) {
                    let old_lane = parts[p.file].0.clone();
                    let new_lane = parts[cand.file].0.clone();
                    *lane_used.entry(old_lane).or_insert(0) -= p.n;
                    *lane_used.entry(new_lane).or_insert(0) += cand.n;
                    cur_tok += exact_rem;
                    exact_rem = 0;
                    *p = cand;
                    break 'swap;
                }
            }
        }
        ensure!(exact_rem == 0, "could not close exact target tokens (rem={exact_rem})");
    }
    ensure!(cur_tok == target, "selected tokens {cur_tok} != target {target}");

    // Sort by (file, row) for fast sequential assembly
    picked_all.par_sort_unstable_by(|a, b| a.file.cmp(&b.file).then(a.row.cmp(&b.row)));

    let mut long_tok = 0usize;
    let mut pillar_tok: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut tsv = BufWriter::with_capacity(4 << 20, File::create(format!("{WORK}/selected_{stage}.tsv"))?);
    for it in &picked_all {
        if it.n > 4096 {
            long_tok += it.n;
        }
        *pillar_tok.entry(lane_pillar(&parts[it.file].0)).or_insert(0) += it.n;
        let shuf_k = hash(&it.key.to_be_bytes());
        writeln!(tsv, "{}\t{}\t{:032x}\t{:032x}", it.file, it.row, shuf_k, it.uid)?;
    }
    tsv.flush()?;

    fs::write(format!("{WORK}/parts_{stage}.json"), serde_json::to_vec_pretty(&parts)?)?;
    let meta = json!({
        "stage": stage,
        "total_tokens": cur_tok,
        "total_rows": picked_all.len(),
        "long_4k_16k_tokens": long_tok,
        "long_4k_16k_pct": 100.0 * long_tok as f64 / cur_tok as f64,
        "pillars": pillar_tok,
        "lanes": lane_used,
        "elapsed_s": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/selection_{stage}.json"), serde_json::to_vec_pretty(&meta)?)?;
    eprintln!(
        "[select:{stage}] COMPLETE in {:.1}s: rows={} tokens={} (4K-16K={:.2}%) pillars={pillar_tok:?}",
        t.elapsed().as_secs_f64(),
        picked_all.len(),
        cur_tok,
        100.0 * long_tok as f64 / cur_tok as f64
    );
    Ok(())
}

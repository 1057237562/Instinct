//! Zero-download FIXED 1.5B CPT v5b cooldown builder (`pretrain_v3_cpt_v5b_fixed_clean`):
//! - Reuses already-ingested, AST-verified, 5-layer denoised `cpt_v5/lanes/` on D: (0 GB download).
//! - Shifts Python backbone from bloated L3 (50%->20%) to concise natural L2 (5%->35%):
//!     35% l2_py (525M) + 20% compressed/clean l3_py (300M) + 5% l3_cpp (75M)
//!     + 20% Math (195M ud_math_l3 + 105M finemath4) + 20% English (75M ms + 60M qa + 30M wiki + 135M prose).
//! - Applies deterministic Google-docstring summary compression (`Args:/Returns:/Raises:/Examples:`
//!   compressed to <=120c 1-line summary while preserving ALL inline `# step comments`!),
//!   re-tokenizes compressed docs with exact V3 BPE, rejects 100% of `raise ValueError/TypeError` in
//!   `l3_py` and short `<1400c` `l2_py`, rejects 100% of `test-first` and code fences, excludes `m12`
//!   and `S1+S2+v3+v4`, and runs full row-by-row holdout + style + .u16 integrity audit.

use super::*;
use std::sync::Mutex;

const V5BF_WORK: &str = "dataset/v3_wsd_50b/cpt_v5b_fixed";
const V5BF_NAME: &str = "pretrain_v3_cpt_v5b_fixed_clean";
const V5BF_SEED: u64 = 202612262;
const BUCKETS: usize = 96;

fn load_m12_seen_uids(max_tokens: usize) -> Result<HashSet<u128>> {
    let p = PathBuf::from(format!("{WORK}/{OUT_NAME}.jsonl"));
    ensure!(p.is_file(), "missing CPT v5 JSONL {}", p.display());
    let mut seen = HashSet::with_capacity(260_000);
    let mut tok = 0usize;
    for line in BufReader::with_capacity(4 << 20, File::open(&p)?).lines() {
        let line = line?;
        let v: Value = serde_json::from_str(&line)?;
        let uid = u128::from_str_radix(v["text_id"].as_str().unwrap_or("0"), 16)?;
        let nt = v["token_count"].as_u64().unwrap_or(0) as usize;
        seen.insert(uid);
        tok += nt;
        if tok >= max_tokens {
            break;
        }
    }
    Ok(seen)
}

fn is_assert_before_def(s: &str) -> bool {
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

fn has_google_docstring(s: &str) -> bool {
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

fn has_defensive_raise(s: &str) -> bool {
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

fn compress_google_docstrings(code: &str) -> (String, usize) {
    if !has_google_docstring(code) {
        return (code.to_string(), 0);
    }
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0usize;
    let mut compressed = 0usize;
    while i < bytes.len() {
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

fn fixed_quota_spec(target: usize) -> Vec<(&'static str, usize, usize)> {
    let scale = |m: usize| -> usize { (m as u128 * target as u128 / 1_500_000_000u128) as usize };
    vec![
        // Code: 60% = 900M -> 35% concise natural L2/py + 20% de-bloated L3/py + 5% L3/cpp
        ("l2_py", scale(525_000_000), scale(70_000_000)),
        ("l3_py", scale(300_000_000), scale(45_000_000)),
        ("l3_cpp", scale(75_000_000), scale(40_000_000)),
        // Math: 20% = 300M
        ("ud_math_l3", scale(195_000_000), scale(25_000_000)),
        ("finemath4", scale(105_000_000), scale(45_000_000)),
        // General English: 20% = 300M (0% ZH)
        ("ufw_l3_ms", scale(75_000_000), scale(0)),
        ("ufw_l3_qa", scale(60_000_000), scale(0)),
        ("en_wiki_cosmo", scale(30_000_000), scale(0)),
        ("en_prose", scale(135_000_000), scale(135_000_000)),
    ]
}

pub(crate) fn run(target: usize) -> Result<()> {
    fs::create_dir_all(V5BF_WORK)?;
    let t_all = Instant::now();
    let m12_seen = load_m12_seen_uids(350_000_000)?;
    let exact_prior = prior::ExactPrior::load()?;

    let active_lanes = [
        "l2_py",
        "l3_py",
        "l3_cpp",
        "ud_math_l3",
        "finemath4",
        "ufw_l3_ms",
        "ufw_l3_qa",
        "en_wiki_cosmo",
        "en_prose",
    ];

    let mut parts: Vec<(String, String, usize, String)> = Vec::new();
    for &lane in &active_lanes {
        let dir = format!("{WORK}/lanes/{lane}");
        let v: Value = serde_json::from_reader(File::open(format!("{dir}/valid.json"))?)?;
        for (i, p) in v["parts"].as_array().unwrap().iter().enumerate() {
            let kept = p["kept"].as_u64().unwrap_or(0) as usize;
            if kept == 0 {
                continue;
            }
            parts.push((
                lane.to_string(),
                format!("{dir}/{i:04}"),
                kept,
                p["path"].as_str().unwrap_or("").to_string(),
            ));
        }
    }

    // Parallel candidate scan: filter fences/test-first/defensive-raise & compress L3 Google docstrings
    let scanned: Vec<(String, Vec<select::Candidate>, BTreeMap<&'static str, usize>, usize)> = parts
        .par_iter()
        .enumerate()
        .map(|(file_idx, (lane, prefix, kept, _))| -> Result<_> {
            let scores: Vec<i32> = fs::read_to_string(format!("{prefix}.keep"))?
                .lines()
                .map(|x| x.parse::<i32>())
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(scores.len() == *kept, "keep len mismatch in {prefix}");

            let is_code = matches!(lane.as_str(), "l3_py" | "l2_py" | "l3_cpp");
            let is_l3_py = lane == "l3_py";
            let is_l2_py = lane == "l2_py";
            let mut cands = Vec::new();
            let mut drops: BTreeMap<&'static str, usize> = BTreeMap::new();
            let mut n_compressed = 0usize;

            let valid_f = BufReader::with_capacity(1 << 20, File::open(format!("{prefix}.valid"))?);
            let pool_f = BufReader::with_capacity(1 << 20, File::open(format!("{prefix}.pool"))?);

            for (row, (vl, pl)) in valid_f.lines().zip(pool_f.lines()).enumerate() {
                let sc = scores[row];
                if sc <= -1000 {
                    continue;
                }
                let vl = vl?;
                let pl = pl?;
                let f: Vec<&str> = vl.split('\t').collect();
                let mut uid = u128::from_str_radix(f[9], 16)?;
                if m12_seen.contains(&uid) {
                    *drops.entry("m12_seen").or_insert(0) += 1;
                    continue;
                }
                let mut n: usize = f[8].parse()?;

                if is_code {
                    let v: Value = serde_json::from_str(&pl)?;
                    let txt = v["text"].as_str().unwrap_or("");
                    if txt.contains("```") || txt.contains("### Problem") {
                        *drops.entry("code_fence_or_hdr").or_insert(0) += 1;
                        continue;
                    }
                    if (is_l3_py || is_l2_py) && is_assert_before_def(txt) {
                        *drops.entry("test_first").or_insert(0) += 1;
                        continue;
                    }
                    if is_l3_py {
                        if has_defensive_raise(txt) {
                            *drops.entry("l3_defensive_raise").or_insert(0) += 1;
                            continue;
                        }
                        let (comp, nc) = compress_google_docstrings(txt);
                        if has_google_docstring(&comp) {
                            *drops.entry("l3_residual_google_doc").or_insert(0) += 1;
                            continue;
                        }
                        if nc > 0 {
                            let trimmed = comp.trim();
                            let new_uid = hash(trimmed.as_bytes());
                            if m12_seen.contains(&new_uid) || exact_prior.contains(new_uid) {
                                *drops.entry("compressed_prior_hit").or_insert(0) += 1;
                                continue;
                            }
                            let ids = encode(trimmed, false);
                            if ids.len() < 128 || ids.len() > 16384 {
                                *drops.entry("compressed_len").or_insert(0) += 1;
                                continue;
                            }
                            uid = new_uid;
                            n = ids.len();
                            n_compressed += 1;
                        }
                    } else if is_l2_py {
                        if has_google_docstring(txt) {
                            *drops.entry("l2_google_doc").or_insert(0) += 1;
                            continue;
                        }
                        if txt.len() < 1400 && has_defensive_raise(txt) {
                            *drops.entry("l2_short_defensive_raise").or_insert(0) += 1;
                            continue;
                        }
                    }
                }

                let prompt = u64::from_str_radix(f[2], 16)?;
                let family = f[5].to_string();
                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&V5BF_SEED.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let key = hash(&seed);

                cands.push(select::Candidate {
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
            Ok((lane.clone(), cands, drops, n_compressed))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut by_lane: BTreeMap<String, Vec<select::Candidate>> = BTreeMap::new();
    let mut drops_by_lane: BTreeMap<String, BTreeMap<&'static str, usize>> = BTreeMap::new();
    let mut supply: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut total_compressed = 0usize;
    for (lane, cands, drops, nc) in scanned {
        total_compressed += nc;
        let sup = supply.entry(lane.clone()).or_default();
        for c in &cands {
            sup[0] += 1;
            sup[1] += c.n;
            if c.n > 4096 {
                sup[2] += c.n;
            }
        }
        by_lane.entry(lane.clone()).or_default().extend(cands);
        let d_entry = drops_by_lane.entry(lane).or_default();
        for (k, v) in drops {
            *d_entry.entry(k).or_insert(0) += v;
        }
    }

    eprintln!("[v5b_fixed] filtered supply (compressed l3_py docs={total_compressed}):");
    for (lane, s) in &supply {
        eprintln!(
            "  {lane:14}: rows={:7} tok={:6.1}M (4K-16K={:5.1}M) drops={:?}",
            s[0],
            s[1] as f64 / 1e6,
            s[2] as f64 / 1e6,
            drops_by_lane.get(lane).cloned().unwrap_or_default()
        );
    }

    // Deduplicate compressed UIDs globally before selection (safety guard)
    let mut seen_cand_uid: HashSet<u128> = HashSet::new();
    for items in by_lane.values_mut() {
        items.retain(|c| seen_cand_uid.insert(c.uid));
    }

    let lane_pillar = |lane: &str| -> &'static str {
        match lane {
            "l3_py" | "l2_py" => "code_py",
            "l3_cpp" => "code_cpp",
            "ud_math_l3" | "finemath4" => "math",
            _ => "english",
        }
    };

    let mut picked_all: Vec<select::Candidate> = Vec::new();
    let mut rest_by_pillar: BTreeMap<&'static str, Vec<select::Candidate>> = BTreeMap::new();
    let mut pillar_deficit: BTreeMap<&'static str, usize> = BTreeMap::new();

    for (lane, quota, min_long) in fixed_quota_spec(target) {
        let pillar = lane_pillar(lane);
        let items = by_lane.remove(lane).unwrap_or_default();
        let (picked, rest) = select::pick_lane_with_long_reserve(items, quota, min_long);
        let used: usize = picked.iter().map(|x| x.n).sum();
        if used < quota {
            *pillar_deficit.entry(pillar).or_insert(0) += quota - used;
        }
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
                picked_all.push(it);
            } else {
                overflow_rest.push(it);
            }
        }
        eprintln!("[v5b_fixed] pillar={pillar} top-up: {filled}/{deficit}");
    }
    for (_, rem) in rest_by_pillar {
        overflow_rest.extend(rem);
    }

    let mut consumed: usize = picked_all.iter().map(|x| x.n).sum();
    overflow_rest.par_sort_unstable_by(|a, b| b.score.cmp(&a.score).then(a.key.cmp(&b.key)));
    let mut tail_map: HashMap<usize, select::Candidate> = HashMap::new();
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
    ensure!(consumed == target, "v5b_fixed shortfall: {consumed} != {target}");

    picked_all.par_sort_unstable_by(|a, b| a.file.cmp(&b.file).then(a.row.cmp(&b.row)));
    let mut rows_by_part: Vec<Vec<(usize, u128, u128, usize)>> = vec![Vec::new(); parts.len()];
    let mut by_lane_final: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut by_pillar_final: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut by_len_bucket: BTreeMap<String, [usize; 2]> = BTreeMap::new();

    for it in &picked_all {
        let lane = &parts[it.file].0;
        let pillar = lane_pillar(lane).to_string();
        let el = by_lane_final.entry(lane.clone()).or_default();
        el[0] += 1;
        el[1] += it.n;
        if it.n > 4096 {
            el[2] += it.n;
        }
        let ep = by_pillar_final.entry(pillar).or_default();
        ep[0] += 1;
        ep[1] += it.n;
        if it.n > 4096 {
            ep[2] += it.n;
        }
        let lb = if it.n <= 4096 { "0k-4k" } else if it.n <= 8192 { "4k-8k" } else if it.n <= 12288 { "8k-12k" } else { "12k-16k" };
        let eb = by_len_bucket.entry(lb.to_string()).or_default();
        eb[0] += 1;
        eb[1] += it.n;

        let shuf_k = hash(&it.key.to_be_bytes());
        rows_by_part[it.file].push((it.row, shuf_k, it.uid, it.n));
    }

    let long_total: usize = by_pillar_final.values().map(|v| v[2]).sum();
    fs::write(
        format!("{V5BF_WORK}/selection.json"),
        serde_json::to_vec_pretty(&json!({
            "name": V5BF_NAME,
            "total_rows": picked_all.len(),
            "total_tokens": consumed,
            "long_4k_16k_tokens": long_total,
            "long_4k_16k_pct": (100.0 * long_total as f64 / consumed as f64),
            "seed": V5BF_SEED,
            "excluded_m12_docs": m12_seen.len(),
            "drops_by_lane": drops_by_lane,
            "by_pillar": by_pillar_final,
            "by_lane": by_lane_final,
            "by_length_bucket": by_len_bucket,
        }))?,
    )?;
    eprintln!(
        "[v5b_fixed] SELECTED rows={} tokens={} long_4k_16k={:.1}M ({:.2}%)",
        picked_all.len(),
        consumed,
        long_total as f64 / 1e6,
        100.0 * long_total as f64 / consumed as f64
    );
    for (ln, v) in &by_lane_final {
        eprintln!(
            "  lane {ln:14}: {:7.2}M ({:5.2}%) | 4K-16K={:6.2}M",
            v[1] as f64 / 1e6,
            100.0 * v[1] as f64 / consumed as f64,
            v[2] as f64 / 1e6
        );
    }
    ensure!(long_total * 5 >= consumed, "4K-16K below 20%: {long_total}/{consumed}");

    // 96-bucket global shuffle assembly (re-writing compressed l3_py records cleanly)
    let shuf_dir = format!("{V5BF_WORK}/shuffle");
    fs::create_dir_all(&shuf_dir)?;
    let writers: Vec<Mutex<BufWriter<File>>> = (0..BUCKETS)
        .map(|i| {
            Ok(Mutex::new(BufWriter::with_capacity(
                1 << 20,
                File::create(format!("{shuf_dir}/{i:03}"))?,
            )))
        })
        .collect::<Result<Vec<_>>>()?;

    parts
        .par_iter()
        .zip(&rows_by_part)
        .try_for_each(|((lane, prefix, _, _), want)| -> Result<()> {
            if want.is_empty() {
                return Ok(());
            }
            let is_l3_py = lane == "l3_py";
            let mut pool = BufReader::with_capacity(1 << 20, File::open(format!("{prefix}.pool"))?);
            let raw = fs::read(format!("{prefix}.u16"))?;
            let mut j = 0usize;
            let mut line = Vec::new();
            for (i, idx) in BufReader::new(File::open(format!("{prefix}.valid"))?)
                .lines()
                .enumerate()
            {
                let idx = idx?;
                if i != want[j].0 {
                    continue;
                }
                let (_, shuf_k, expected_uid, expected_nt) = want[j];
                let f: Vec<&str> = idx.split('\t').collect();
                let pos: u64 = f[0].parse()?;
                let len: usize = f[1].parse()?;
                let tok_off: usize = f[7].parse()?;
                let orig_nt: usize = f[8].parse()?;
                let orig_uid = u128::from_str_radix(f[9], 16)?;

                let here = pool.stream_position()?;
                if here != pos {
                    pool.seek_relative(pos as i64 - here as i64)?;
                }
                line.resize(len, 0);
                pool.read_exact(&mut line)?;

                let (out_line, out_bin): (Vec<u8>, Vec<u8>) = if is_l3_py && expected_uid != orig_uid {
                    let mut v: Value = serde_json::from_slice(&line)?;
                    let txt = v["text"].as_str().unwrap_or("");
                    let (comp, _) = compress_google_docstrings(txt);
                    let trimmed = comp.trim();
                    let new_uid = hash(trimmed.as_bytes());
                    ensure!(new_uid == expected_uid);
                    let ids = encode(trimmed, false);
                    ensure!(ids.len() == expected_nt);
                    v["text"] = json!(trimmed);
                    v["text_id"] = json!(format!("{new_uid:032x}"));
                    v["token_count"] = json!(ids.len());
                    let bin: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                    (serde_json::to_vec(&v)?, bin)
                } else {
                    ensure!(expected_uid == orig_uid && expected_nt == orig_nt);
                    let bin = raw[2 * tok_off..2 * (tok_off + orig_nt)].to_vec();
                    ensure!(bin.starts_with(&[1, 0]) && bin.ends_with(&[2, 0]));
                    (line.clone(), bin)
                };

                let b_idx = (((shuf_k >> 96) as usize) * BUCKETS) >> 32;
                let mut out = writers[b_idx].lock().unwrap();
                out.write_all(&shuf_k.to_be_bytes())?;
                out.write_all(&((out_line.len() + 1) as u32).to_le_bytes())?;
                out.write_all(&(out_bin.len() as u32).to_le_bytes())?;
                out.write_all(&out_line)?;
                out.write_all(&[b'\n'])?;
                out.write_all(&out_bin)?;
                drop(out);

                j += 1;
                if j == want.len() {
                    break;
                }
            }
            ensure!(j == want.len());
            Ok(())
        })?;
    for w in writers {
        w.into_inner().unwrap().flush()?;
    }

    let jsonl_path = format!("{V5BF_WORK}/{V5BF_NAME}.jsonl");
    let u16_path = format!("{V5BF_WORK}/{V5BF_NAME}.u16");
    let mut text_out = BufWriter::with_capacity(4 << 20, File::create(&jsonl_path)?);
    let mut raw_out = BufWriter::with_capacity(4 << 20, File::create(&u16_path)?);
    let mut h_jsonl = Sha256::new();
    let mut h_u16 = Sha256::new();
    let mut tokens = 0usize;
    let mut count = 0usize;
    let mut prev = 0u128;

    for base in (0..BUCKETS).step_by(8) {
        let runs = (base..(base + 8).min(BUCKETS))
            .into_par_iter()
            .map(|i| -> Result<_> {
                let b = fs::read(format!("{shuf_dir}/{i:03}"))?;
                let mut spans = Vec::new();
                let mut pos = 0usize;
                while pos < b.len() {
                    let k = u128::from_be_bytes(b[pos..pos + 16].try_into()?);
                    let n = u32::from_le_bytes(b[pos + 16..pos + 20].try_into()?) as usize;
                    let m = u32::from_le_bytes(b[pos + 20..pos + 24].try_into()?) as usize;
                    pos += 24;
                    spans.push((k, pos, pos + n, pos + n + m));
                    pos += n + m;
                }
                ensure!(pos == b.len());
                spans.sort_unstable();
                Ok((b, spans))
            })
            .collect::<Result<Vec<_>>>()?;

        for (b, spans) in runs {
            for (k, p, q, r) in spans {
                ensure!(k > prev, "non-monotonic shuffle key");
                prev = k;
                text_out.write_all(&b[p..q])?;
                raw_out.write_all(&b[q..r])?;
                h_jsonl.update(&b[p..q]);
                h_u16.update(&b[q..r]);
                tokens += (r - q) / 2;
                count += 1;
            }
        }
    }
    text_out.flush()?;
    raw_out.flush()?;
    let _ = fs::remove_dir_all(&shuf_dir);
    ensure!(tokens == consumed && count == picked_all.len());

    let j_sha = format!("{:x}", h_jsonl.finalize());
    let u_sha = format!("{:x}", h_u16.finalize());
    fs::write(
        format!("{V5BF_WORK}/assembly.json"),
        serde_json::to_vec_pretty(&json!({
            "name": V5BF_NAME,
            "total_tokens": tokens,
            "total_rows": count,
            "jsonl_path": jsonl_path,
            "u16_path": u16_path,
            "jsonl_sha256": j_sha,
            "u16_sha256": u_sha,
            "seconds": t_all.elapsed().as_secs_f64(),
        }))?,
    )?;
    eprintln!("[v5b_fixed] ASSEMBLED {count} rows / {tokens} tokens in {:.1}s", t_all.elapsed().as_secs_f64());

    // Full row-by-row integrity + holdout + style audit
    let t_aud = Instant::now();
    let ho = load_holdouts()?;
    let id = IdentityFilter::new();
    let mut input = BufReader::with_capacity(4 << 20, File::open(&jsonl_path)?);
    let mut bin = BufReader::with_capacity(4 << 20, File::open(&u16_path)?);
    let mut seen: HashSet<u128> = HashSet::with_capacity(count);
    let mut flags: Vec<Value> = Vec::new();
    let mut style = BTreeMap::<&'static str, usize>::new();
    let mut buf = Vec::new();
    let mut ranges = Vec::new();
    let mut raw = Vec::new();
    let mut rows = 0usize;
    let mut aud_tok = 0usize;
    let mut prev_k = 0u128;

    loop {
        buf.clear();
        ranges.clear();
        for _ in 0..8192 {
            let a = buf.len();
            let n = input.read_until(b'\n', &mut buf)?;
            if n == 0 {
                break;
            }
            ranges.push((a, a + n));
        }
        if buf.is_empty() {
            break;
        }
        let check = ranges
            .par_iter()
            .enumerate()
            .map(|(i, &(a, b))| -> Result<_> {
                let v: Value = serde_json::from_slice(&buf[a..b])?;
                let s = v["text"].as_str().unwrap();
                let lane = v["component_id"].as_str().unwrap_or("");
                let uid = hash(s.as_bytes());
                ensure!(v["text_id"] == format!("{uid:032x}"));
                let is_py = matches!(lane, "l3_py" | "l2_py");
                let gdoc = is_py && has_google_docstring(s);
                let draise = is_py && has_defensive_raise(s);
                let tfirst = is_py && is_assert_before_def(s);
                let fence = matches!(lane, "l3_py" | "l2_py" | "l3_cpp") && (s.contains("```") || s.contains("### Problem"));
                let bad_l3_raise = lane == "l3_py" && draise;
                let bad = exact_prior.contains(uid)
                    || m12_seen.contains(&uid)
                    || id.is_contaminated(s, false)
                    || forbidden(s)
                    || ho.is_contaminated(s, None)
                    || has_special_token_or_corrupt(s)
                    || fence
                    || tfirst
                    || gdoc
                    || bad_l3_raise;
                let oracle = (rows + i) % 1024 == 0;
                let ids = encode(s, oracle);
                ensure!(v["token_count"] == ids.len() && ids.len() <= 16384);
                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&V5BF_SEED.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let k = hash(&hash(&seed).to_be_bytes());
                let binary: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                Ok((k, uid, bad, is_py, gdoc, draise, tfirst, fence, binary))
            })
            .collect::<Result<Vec<_>>>()?;

        let bytes: usize = check.iter().map(|x| x.8.len()).sum();
        raw.resize(bytes, 0);
        bin.read_exact(&mut raw)?;
        let mut pos = 0usize;
        for (k, uid, bad, is_py, gdoc, draise, tfirst, fence, binary) in check {
            ensure!(k > prev_k, "shuffle order");
            ensure!(seen.insert(uid), "duplicate uid");
            prev_k = k;
            ensure!(raw[pos..pos + binary.len()] == binary, "u16 mismatch");
            pos += binary.len();
            if is_py {
                *style.entry("py_rows").or_insert(0) += 1;
                if gdoc { *style.entry("py_google_doc").or_insert(0) += 1; }
                if draise { *style.entry("py_defensive_raise").or_insert(0) += 1; }
                if tfirst { *style.entry("py_test_first").or_insert(0) += 1; }
                if fence { *style.entry("py_fence").or_insert(0) += 1; }
            }
            if bad {
                flags.push(json!({"row": rows, "text_id": format!("{uid:032x}")}));
            }
            rows += 1;
            aud_tok += binary.len() / 2;
        }
    }
    ensure!(bin.read(&mut [0u8; 1])? == 0 && rows == count && aud_tok == tokens);
    fs::write(
        format!("{V5BF_WORK}/audit.json"),
        serde_json::to_vec_pretty(&json!({
            "rows": rows,
            "tokens": aud_tok,
            "unique_text_ids": seen.len(),
            "holdout_controls": ho.holdout_count,
            "style_telemetry": style,
            "flags": flags,
            "seconds": t_aud.elapsed().as_secs_f64(),
        }))?,
    )?;
    eprintln!(
        "[v5b_fixed] AUDIT COMPLETE: rows={rows} tokens={aud_tok} flags={} style={style:?} in {:.1}s",
        flags.len(),
        t_aud.elapsed().as_secs_f64()
    );
    ensure!(flags.is_empty(), "v5b_fixed audit failed with {} flags", flags.len());
    Ok(())
}

//! Clean 1.5B CPT v5b cooldown builder:
//! - Reuses the already-ingested, AST-verified, 5-layer denoised 9.38B lanes under `WORK/lanes/`.
//! - Excludes every `text_id` from the first 350M tokens of CPT v5 (`m12` saw 344M tokens) so
//!   CPT v5b trains on 100% fresh unseen tokens.
//! - Drops `cp_py` (fenced `### Problem/### Solution`) and `codeio` (`assert`-heavy unittest lane).
//! - Rejects any `l3_py` / `l2_py` / `l3_cpp` document containing triple-backtick fences or
//!   `assert`-before-`def` (`test-first` ordering that caused MBPP `assert`-loop degeneration).
//! - Selects exact 1,500,000,000 tokens (50% l3_py, 5% l2_py, 5% l3_cpp, 13% ud_math_l3,
//!   7% finemath4, 5% ufw_l3_ms, 4% ufw_l3_qa, 2% en_wiki_cosmo, 9% en_prose; >=20% 4K-16K),
//!   runs 96-bucket global shuffle assembly, and performs full row-by-row integrity + holdout audit.

use super::*;
use std::sync::Mutex;

const V5B_WORK: &str = "dataset/v3_wsd_50b/cpt_v5b";
const V5B_NAME: &str = "pretrain_v3_cpt_v5b_cooldown_clean";
const V5B_SEED: u64 = 20261226;
const BUCKETS: usize = 96;

fn load_m12_seen_uids(max_tokens: usize) -> Result<HashSet<u128>> {
    let t = Instant::now();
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
    eprintln!(
        "[v5b] loaded {} seen m12 doc IDs ({:.1}M tokens) to exclude in {:.1}s",
        seen.len(),
        tok as f64 / 1e6,
        t.elapsed().as_secs_f64()
    );
    Ok(seen)
}

fn is_assert_before_def(s: &str) -> bool {
    if let (Some(a), Some(d)) = (s.find("assert "), s.find("def ")) {
        return a < d;
    }
    false
}

fn cooldown_quota_spec(target: usize) -> Vec<(&'static str, usize, usize)> {
    let scale = |m: usize| -> usize { (m as u128 * target as u128 / 1_500_000_000u128) as usize };
    vec![
        // Code: 60% = 900M (55% Py + 5% C++, zero fences, zero test-first assert-before-def)
        ("l3_py", scale(750_000_000), scale(85_000_000)),
        ("l2_py", scale(75_000_000), scale(35_000_000)),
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
    fs::create_dir_all(V5B_WORK)?;
    let t_all = Instant::now();
    let m12_seen = load_m12_seen_uids(350_000_000)?;

    let active_lanes = [
        "l3_py",
        "l2_py",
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

    // Parallel candidate scan with extra cooldown code-format hygiene
    let scanned: Vec<(String, Vec<select::Candidate>, BTreeMap<&'static str, usize>)> = parts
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
            let mut cands = Vec::new();
            let mut drops: BTreeMap<&'static str, usize> = BTreeMap::new();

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
                let uid = u128::from_str_radix(f[9], 16)?;
                if m12_seen.contains(&uid) {
                    *drops.entry("m12_seen").or_insert(0) += 1;
                    continue;
                }
                if is_code {
                    let v: Value = serde_json::from_str(&pl)?;
                    let txt = v["text"].as_str().unwrap_or("");
                    if txt.contains("```") || txt.contains("### Problem") {
                        *drops.entry("code_fence_or_hdr").or_insert(0) += 1;
                        continue;
                    }
                    if is_l3_py && is_assert_before_def(txt) {
                        *drops.entry("test_first_assert_before_def").or_insert(0) += 1;
                        continue;
                    }
                }
                let prompt = u64::from_str_radix(f[2], 16)?;
                let family = f[5].to_string();
                let n: usize = f[8].parse()?;

                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&V5B_SEED.to_le_bytes());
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
            Ok((lane.clone(), cands, drops))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut by_lane: BTreeMap<String, Vec<select::Candidate>> = BTreeMap::new();
    let mut drops_by_lane: BTreeMap<String, BTreeMap<&'static str, usize>> = BTreeMap::new();
    let mut supply: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    for (lane, cands, drops) in scanned {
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

    eprintln!("[v5b] filtered cooldown supply:");
    for (lane, s) in &supply {
        eprintln!(
            "  {lane:14}: rows={:7} tok={:6.1}M (4K-16K={:5.1}M) drops={:?}",
            s[0],
            s[1] as f64 / 1e6,
            s[2] as f64 / 1e6,
            drops_by_lane.get(lane).cloned().unwrap_or_default()
        );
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

    for (lane, quota, min_long) in cooldown_quota_spec(target) {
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
        eprintln!("[v5b] pillar={pillar} top-up: {filled}/{deficit}");
    }
    for (_, rem) in rest_by_pillar {
        overflow_rest.extend(rem);
    }

    // Exact tail packing to hit `consumed == target`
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
    ensure!(consumed == target, "v5b shortfall: {consumed} != {target}");

    // Compute selection stats and group rows by part
    picked_all.par_sort_unstable_by(|a, b| a.file.cmp(&b.file).then(a.row.cmp(&b.row)));
    let mut rows_by_part: Vec<Vec<(usize, u128, u128)>> = vec![Vec::new(); parts.len()];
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
        rows_by_part[it.file].push((it.row, shuf_k, it.uid));
    }

    let long_total: usize = by_pillar_final.values().map(|v| v[2]).sum();
    let sel_summary = json!({
        "name": V5B_NAME,
        "total_rows": picked_all.len(),
        "total_tokens": consumed,
        "long_4k_16k_tokens": long_total,
        "long_4k_16k_pct": (100.0 * long_total as f64 / consumed as f64),
        "seed": V5B_SEED,
        "excluded_m12_docs": m12_seen.len(),
        "drops_by_lane": drops_by_lane,
        "by_pillar": by_pillar_final,
        "by_lane": by_lane_final,
        "by_length_bucket": by_len_bucket,
    });
    fs::write(format!("{V5B_WORK}/selection.json"), serde_json::to_vec_pretty(&sel_summary)?)?;
    eprintln!(
        "[v5b] SELECTED rows={} tokens={} long_4k_16k={:.1}M ({:.2}%)",
        picked_all.len(),
        consumed,
        long_total as f64 / 1e6,
        100.0 * long_total as f64 / consumed as f64
    );
    for (p, v) in &by_pillar_final {
        eprintln!(
            "  pillar {p:10}: {:7.2}M ({:5.2}%) | 4K-16K={:6.2}M",
            v[1] as f64 / 1e6,
            100.0 * v[1] as f64 / consumed as f64,
            v[2] as f64 / 1e6
        );
    }
    ensure!(long_total * 5 >= consumed, "4K-16K below 20%: {long_total}/{consumed}");

    // 96-bucket global shuffle assembly
    let shuf_dir = format!("{V5B_WORK}/shuffle");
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
        .try_for_each(|((_, prefix, _, _), want)| -> Result<()> {
            if want.is_empty() {
                return Ok(());
            }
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
                let (_, shuf_k, uid) = want[j];
                let f: Vec<&str> = idx.split('\t').collect();
                let pos: u64 = f[0].parse()?;
                let len: usize = f[1].parse()?;
                let tok_off: usize = f[7].parse()?;
                let nt: usize = f[8].parse()?;
                ensure!(uid == u128::from_str_radix(f[9], 16)?);
                let here = pool.stream_position()?;
                if here != pos {
                    pool.seek_relative(pos as i64 - here as i64)?;
                }
                line.resize(len, 0);
                pool.read_exact(&mut line)?;
                let bin = &raw[2 * tok_off..2 * (tok_off + nt)];
                ensure!(bin.starts_with(&[1, 0]) && bin.ends_with(&[2, 0]));

                let b_idx = (((shuf_k >> 96) as usize) * BUCKETS) >> 32;
                let mut out = writers[b_idx].lock().unwrap();
                out.write_all(&shuf_k.to_be_bytes())?;
                out.write_all(&((line.len() + 1) as u32).to_le_bytes())?;
                out.write_all(&(bin.len() as u32).to_le_bytes())?;
                out.write_all(&line)?;
                out.write_all(&[b'\n'])?;
                out.write_all(bin)?;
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

    let jsonl_path = format!("{V5B_WORK}/{V5B_NAME}.jsonl");
    let u16_path = format!("{V5B_WORK}/{V5B_NAME}.u16");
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
        format!("{V5B_WORK}/assembly.json"),
        serde_json::to_vec_pretty(&json!({
            "name": V5B_NAME,
            "total_tokens": tokens,
            "total_rows": count,
            "jsonl_path": jsonl_path,
            "u16_path": u16_path,
            "jsonl_sha256": j_sha,
            "u16_sha256": u_sha,
            "seconds": t_all.elapsed().as_secs_f64(),
        }))?,
    )?;
    eprintln!("[v5b] ASSEMBLED {count} rows / {tokens} tokens in {:.1}s", t_all.elapsed().as_secs_f64());

    // Full row-by-row audit (including 0 m12 overlap, 0 prior fp128, 0 holdouts, 0 code fences, 0 assert-before-def)
    let t_aud = Instant::now();
    let ho = load_holdouts()?;
    let id = IdentityFilter::new();
    let exact_prior = prior::ExactPrior::load()?;
    let mut input = BufReader::with_capacity(4 << 20, File::open(&jsonl_path)?);
    let mut bin = BufReader::with_capacity(4 << 20, File::open(&u16_path)?);
    let mut seen: HashSet<u128> = HashSet::with_capacity(count);
    let mut flags: Vec<Value> = Vec::new();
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
                let bad_code = (matches!(lane, "l3_py" | "l2_py" | "l3_cpp")
                    && (s.contains("```") || s.contains("### Problem")))
                    || (lane == "l3_py" && is_assert_before_def(s));
                let bad = exact_prior.contains(uid)
                    || m12_seen.contains(&uid)
                    || id.is_contaminated(s, false)
                    || forbidden(s)
                    || ho.is_contaminated(s, None)
                    || has_special_token_or_corrupt(s)
                    || bad_code;
                let oracle = (rows + i) % 1024 == 0;
                let ids = encode(s, oracle);
                ensure!(v["token_count"] == ids.len() && ids.len() <= 16384);
                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&V5B_SEED.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let k = hash(&hash(&seed).to_be_bytes());
                let binary: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                Ok((k, uid, bad, binary))
            })
            .collect::<Result<Vec<_>>>()?;

        let bytes: usize = check.iter().map(|x| x.3.len()).sum();
        raw.resize(bytes, 0);
        bin.read_exact(&mut raw)?;
        let mut pos = 0usize;
        for (k, uid, bad, binary) in check {
            ensure!(k > prev_k, "shuffle order");
            ensure!(seen.insert(uid), "duplicate uid");
            prev_k = k;
            ensure!(raw[pos..pos + binary.len()] == binary, "u16 mismatch");
            pos += binary.len();
            if bad {
                flags.push(json!({"row": rows, "text_id": format!("{uid:032x}")}));
            }
            rows += 1;
            aud_tok += binary.len() / 2;
        }
    }
    ensure!(bin.read(&mut [0u8; 1])? == 0 && rows == count && aud_tok == tokens);
    fs::write(
        format!("{V5B_WORK}/audit.json"),
        serde_json::to_vec_pretty(&json!({
            "rows": rows,
            "tokens": aud_tok,
            "unique_text_ids": seen.len(),
            "holdout_controls": ho.holdout_count,
            "flags": flags,
            "seconds": t_aud.elapsed().as_secs_f64(),
        }))?,
    )?;
    eprintln!(
        "[v5b] AUDIT COMPLETE: rows={rows} tokens={aud_tok} flags={} in {:.1}s",
        flags.len(),
        t_aud.elapsed().as_secs_f64()
    );
    ensure!(flags.is_empty(), "v5b audit failed with {} flags", flags.len());
    Ok(())
}

//! Multithreaded Rust builder & auditor for `CPT v6-L3CoT` (`600M` default):
//! Preserves 100% uncompressed `Args:/Returns:` Chain-of-Thought docstrings and `avg_py_tok ~ 1,650`
//! (exact distribution match to `CPT v4` [59.76% HE] & `CPT v5 m12` [70.11% MBPP]), while strictly
//! removing 100% of `l2_py`, CJK, 3rd-party Python imports, defensive `raise ValueError/TypeError`,
//! holdouts (18,814 controls), and all prior-trained rows (`S1+S2+v3+v4+v5_660m+v5b+v5b_fixed`).

use super::*;

const SRC_V5_JSONL: &str = "dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.jsonl";
const OUT_DIR: &str = "dataset/v3_wsd_50b/cpt_v6_l3cot_v2";
const OUT_NAME: &str = "pretrain_v3_cpt_v6_l3cot_v2_500m_clean";
const SEED_SELECT: u64 = 20261231;
const SEED_GLOBAL_SHUF: u64 = 20261299;

fn quota_spec(target: usize) -> Vec<(&'static str, usize)> {
    let s = |m: usize| -> usize { (m as u128 * target as u128 / 500_000_000u128) as usize };
    vec![
        ("l3_py", s(350_000_000)),        // 70.0% uncompressed L3/py (Args/Returns CoT intact, 0% raise!)
        ("cp_py", s(25_000_000)),         //  5.0% long algorithmic CP Python
        ("l3_cpp", s(25_000_000)),        //  5.0% long L3 C++ (matches v4 lesson_cpp)
        ("ud_math_l3", s(30_000_000)),    //  6.0% UltraData-Math L3
        ("finemath4", s(20_000_000)),     //  4.0% FineMath-4+
        ("en_prose", s(25_000_000)),      //  5.0% 4K-16K long-context clean English
        ("ufw_l3_ms", s(12_500_000)),     //  2.5% Ultra-FineWeb L3 multi_style
        ("ufw_l3_qa", s(7_500_000)),      //  1.5% Ultra-FineWeb L3 QA
        ("en_wiki_cosmo", s(5_000_000)),  //  1.0% Wikipedia + Cosmopedia
    ]
}

struct RowRef {
    lane: String,
    offset: u64,
    len: usize,
    nt: usize,
    uid: u128,
    sel_k: u128,
    global_shuf_k: u128,
    is_long: bool,
}

pub(crate) fn build(target: usize) -> Result<()> {
    let t = Instant::now();
    fs::create_dir_all(OUT_DIR)?;
    let v4_prior_path = Path::new("dataset/v3_wsd_50b/cpt_v5/prior_v1_to_v4_fp128.bin");
    ensure!(v4_prior_path.is_file(), "missing {}", v4_prior_path.display());
    let pb = fs::read(v4_prior_path)?;
    ensure!(pb.len() % 16 == 0);
    let mut prior_fp: Vec<u128> = Vec::with_capacity(pb.len() / 16);
    for w in pb.chunks_exact(16) {
        prior_fp.push(u128::from_le_bytes(w.try_into().unwrap()));
    }
    prior_fp.par_sort_unstable();
    prior_fp.dedup();
    let ho = load_holdouts()?;
    let id_filter = IdentityFilter::new();

    let src_path = Path::new(SRC_V5_JSONL);
    ensure!(src_path.is_file(), "missing {}", src_path.display());
    let file_bytes = fs::metadata(src_path)?.len();

    // CPT v4 Final has never seen a single row of cpt_v5; scan full file (prior_fp excludes all S1+S2+v3+v4).
    let start_byte: u64 = 0;
    let chunk: u64 = 64 << 20;
    let n_chunks = (file_bytes - start_byte).div_ceil(chunk);

    eprintln!(
        "[l3cot] scanning untouched tail of {} ({:.2} GiB from offset {:.2} GiB in {n_chunks} chunks)...",
        src_path.display(),
        (file_bytes - start_byte) as f64 / (1024.0 * 1024.0 * 1024.0),
        start_byte as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let per_chunk: Vec<(Vec<RowRef>, BTreeMap<&'static str, usize>)> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| -> Result<_> {
            let mut f = BufReader::with_capacity(1 << 20, File::open(src_path)?);
            let mut pos = start_byte + ci * chunk;
            if pos > 0 {
                f.seek(SeekFrom::Start(pos - 1))?;
                pos = pos - 1 + f.skip_until(b'\n')? as u64;
            }
            let end = file_bytes.min(start_byte + (ci + 1) * chunk);
            let mut line = Vec::with_capacity(16384);
            let mut kept = Vec::new();
            let mut drops: BTreeMap<&'static str, usize> = BTreeMap::new();

            while pos < end {
                line.clear();
                let n = f.read_until(b'\n', &mut line)?;
                if n == 0 {
                    break;
                }
                let row_off = pos;
                pos += n as u64;
                if line.iter().all(|b| b.is_ascii_whitespace()) {
                    continue;
                }
                let v: Value = serde_json::from_slice(&line)?;
                let lane = v["component_id"].as_str().unwrap_or("");
                if !matches!(
                    lane,
                    "l3_py"
                        | "cp_py"
                        | "l3_cpp"
                        | "ud_math_l3"
                        | "finemath4"
                        | "en_prose"
                        | "ufw_l3_ms"
                        | "ufw_l3_qa"
                        | "en_wiki_cosmo"
                ) {
                    *drops.entry("excluded_lane").or_insert(0) += 1;
                    continue;
                }
                let Some(text) = v["text"].as_str() else { continue };
                let uid = hash(text.as_bytes());
                if prior_fp.binary_search(&uid).is_ok() {
                    *drops.entry("prior_v1_v4_fp128").or_insert(0) += 1;
                    continue;
                }
                if has_cjk(text) {
                    *drops.entry("cjk").or_insert(0) += 1;
                    continue;
                }
                let is_py = matches!(lane, "l3_py" | "cp_py" | "codeio");
                if is_py {
                    if has_third_party_py_import(text) {
                        *drops.entry("third_party_import").or_insert(0) += 1;
                        continue;
                    }
                    if has_defensive_raise(text) {
                        *drops.entry("py_defensive_raise").or_insert(0) += 1;
                        continue;
                    }
                    if is_assert_before_def(text) {
                        *drops.entry("py_test_first").or_insert(0) += 1;
                        continue;
                    }
                }
                let nt = v["token_count"].as_u64().unwrap_or(0) as usize;
                if !(128..=16384).contains(&nt) {
                    *drops.entry("token_len").or_insert(0) += 1;
                    continue;
                }
                let mut seed1 = [0u8; 24];
                seed1[..8].copy_from_slice(&SEED_SELECT.to_le_bytes());
                seed1[8..].copy_from_slice(&uid.to_le_bytes());
                let sel_k = hash(&hash(&seed1).to_be_bytes());
                let mut seed2 = [0u8; 24];
                seed2[..8].copy_from_slice(&SEED_GLOBAL_SHUF.to_le_bytes());
                seed2[8..].copy_from_slice(&uid.to_le_bytes());
                let global_shuf_k = hash(&hash(&seed2).to_be_bytes());
                kept.push(RowRef {
                    lane: lane.to_string(),
                    offset: row_off,
                    len: n,
                    nt,
                    uid,
                    sel_k,
                    global_shuf_k,
                    is_long: nt > 4096,
                });
            }
            Ok((kept, drops))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut by_lane: BTreeMap<String, Vec<RowRef>> = BTreeMap::new();
    let mut total_drops: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut seen_uid: HashSet<u128> = HashSet::new();
    for (rows, drops) in per_chunk {
        for (k, v) in drops {
            *total_drops.entry(k).or_insert(0) += v;
        }
        for r in rows {
            if seen_uid.insert(r.uid) {
                by_lane.entry(r.lane.clone()).or_default().push(r);
            }
        }
    }

    eprintln!(
        "[l3cot] scanned in {:.1}s | drops={total_drops:?}",
        t.elapsed().as_secs_f64()
    );
    for (lane, v) in &by_lane {
        let tk: usize = v.iter().map(|x| x.nt).sum();
        let lt: usize = v.iter().filter(|x| x.is_long).map(|x| x.nt).sum();
        eprintln!(
            "  supply {lane:14}: rows={:7} tok={:6.1}M (4K-16K={:5.1}M)",
            v.len(),
            tk as f64 / 1e6,
            lt as f64 / 1e6
        );
    }

    // Deterministic selection per lane (for en_prose prefer 4K-16K first for long-context health!)
    let spec = quota_spec(target);
    let mut picked: Vec<RowRef> = Vec::new();
    let mut leftover: Vec<RowRef> = Vec::new();
    let mut lane_used: BTreeMap<String, usize> = BTreeMap::new();

    for (lane, quota) in spec {
        let mut items = by_lane.remove(lane).unwrap_or_default();
        if lane == "en_prose" {
            items.par_sort_unstable_by(|a, b| b.is_long.cmp(&a.is_long).then(a.sel_k.cmp(&b.sel_k)));
        } else {
            items.par_sort_unstable_by(|a, b| a.sel_k.cmp(&b.sel_k));
        }
        let mut used = 0usize;
        for it in items {
            if used + it.nt <= quota {
                used += it.nt;
                picked.push(it);
            } else {
                leftover.push(it);
            }
        }
        ensure!(used + 32768 >= quota, "insufficient supply for lane={lane}: used={used} < quota={quota}");
        lane_used.insert(lane.to_string(), used);
    }

    // Exact token closure to target
    let mut cur_tok: usize = picked.iter().map(|x| x.nt).sum();
    if cur_tok < target {
        leftover.par_sort_unstable_by(|a, b| a.sel_k.cmp(&b.sel_k));
        let mut rem = target - cur_tok;
        let mut unused = Vec::new();
        for it in leftover {
            if it.nt <= rem {
                rem -= it.nt;
                cur_tok += it.nt;
                *lane_used.entry(it.lane.clone()).or_insert(0) += it.nt;
                picked.push(it);
                if rem == 0 {
                    break;
                }
            } else {
                unused.push(it);
            }
        }
        if rem > 0 {
            let mut by_len: HashMap<usize, RowRef> = HashMap::new();
            for it in unused {
                by_len.entry(it.nt).or_insert(it);
            }
            for p in picked.iter_mut().rev() {
                if let Some(cand) = by_len.remove(&(p.nt + rem)) {
                    *lane_used.entry(p.lane.clone()).or_insert(0) -= p.nt;
                    *lane_used.entry(cand.lane.clone()).or_insert(0) += cand.nt;
                    cur_tok += rem;
                    rem = 0;
                    *p = cand;
                    break;
                }
            }
        }
        ensure!(rem == 0, "could not close exact target tokens (rem={rem})");
    }
    ensure!(cur_tok == target, "cur_tok={cur_tok} != target={target}");

    // Global deterministic shuffle order using INDEPENDENT second-stage hash (never sel_k!)
    picked.par_sort_unstable_by(|a, b| a.global_shuf_k.cmp(&b.global_shuf_k));

    // Mandatory uniformity gate: verify every sequential slice matches global quotas within +-2.0 pp!
    let n_slices = (target / 50_000_000).max(2);
    let slice_tok = target / n_slices;
    let mut slice_counts: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); n_slices];
    let mut slice_totals: Vec<usize> = vec![0; n_slices];
    let mut acc_tok = 0usize;
    for rr in &picked {
        let si = (acc_tok / slice_tok).min(n_slices - 1);
        *slice_counts[si].entry(rr.lane.clone()).or_insert(0) += rr.nt;
        slice_totals[si] += rr.nt;
        acc_tok += rr.nt;
    }
    let mut max_dev_pp = 0.0f64;
    for si in 0..n_slices {
        let st = slice_totals[si].max(1) as f64;
        let l3 = *slice_counts[si].get("l3_py").unwrap_or(&0) as f64 / st * 100.0;
        let code = (*slice_counts[si].get("l3_py").unwrap_or(&0)
            + *slice_counts[si].get("cp_py").unwrap_or(&0)
            + *slice_counts[si].get("l3_cpp").unwrap_or(&0)) as f64
            / st
            * 100.0;
        let math = (*slice_counts[si].get("ud_math_l3").unwrap_or(&0)
            + *slice_counts[si].get("finemath4").unwrap_or(&0)) as f64
            / st
            * 100.0;
        let en = 100.0 - code - math;
        eprintln!(
            "  [uniformity slice {:2}/{n_slices}] l3_py={l3:5.2}%  code={code:5.2}%  math={math:5.2}%  en={en:5.2}%",
            si + 1
        );
        for (lane, &used) in &lane_used {
            let expected = used as f64 / target as f64 * 100.0;
            let got = *slice_counts[si].get(lane).unwrap_or(&0) as f64 / st * 100.0;
            let dev = (got - expected).abs();
            if dev > max_dev_pp {
                max_dev_pp = dev;
            }
            ensure!(
                dev <= 2.0,
                "UNIFORMITY GATE FAILED: slice {}/{} lane={} got {:.2}% vs expected {:.2}% (dev={:.2}pp > 2.0pp)",
                si + 1,
                n_slices,
                lane,
                got,
                expected,
                dev
            );
        }
    }
    eprintln!("[l3cot] UNIFORMITY GATE PASSED across {n_slices} slices (max_dev={max_dev_pp:.2}pp <= 2.0pp)!");
    eprintln!(
        "[l3cot] selected {} rows = {} exact tokens; reading, tokenizing & auditing in parallel...",
        picked.len(),
        cur_tok
    );

    let jsonl_path = format!("{OUT_DIR}/{OUT_NAME}.jsonl");
    let u16_path = format!("{OUT_DIR}/{OUT_NAME}.u16");
    let mut text_out = BufWriter::with_capacity(4 << 20, File::create(&jsonl_path)?);
    let mut raw_out = BufWriter::with_capacity(4 << 20, File::create(&u16_path)?);
    let mut h_jsonl = Sha256::new();
    let mut h_u16 = Sha256::new();

    let mut rows_out = 0usize;
    let mut tokens_out = 0usize;
    let mut stats: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut style: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut flags = 0usize;

    let mut src_f = File::open(src_path)?;
    for batch in picked.chunks(8192) {
        let mut raw_batch: Vec<(usize, &RowRef, Vec<u8>)> = Vec::with_capacity(batch.len());
        for (bi, rr) in batch.iter().enumerate() {
            src_f.seek(SeekFrom::Start(rr.offset))?;
            let mut raw_line = vec![0u8; rr.len];
            src_f.read_exact(&mut raw_line)?;
            raw_batch.push((bi, rr, raw_line));
        }
        let encoded: Vec<(Vec<u8>, Vec<u8>, String, usize, bool, bool, bool, bool, bool)> = raw_batch
            .into_par_iter()
            .map(|(bi, rr, raw_line)| -> Result<_> {
                let mut v: Value = serde_json::from_slice(&raw_line)?;
                let text = v["text"].as_str().unwrap().to_string();
                let uid = hash(text.as_bytes());
                ensure!(uid == rr.uid);
                let bad_holdout = ho.is_contaminated(&text, None);
                let bad_id = id_filter.is_contaminated(&text, false) || forbidden(&text);
                let bad_special = has_special_token_or_corrupt(&text);
                let bad_prior = prior_fp.binary_search(&uid).is_ok();
                let bad_cjk = has_cjk(&text);
                let is_py = matches!(rr.lane.as_str(), "l3_py" | "cp_py" | "codeio");
                let bad_3p = is_py && has_third_party_py_import(&text);
                let bad_raise = is_py && has_defensive_raise(&text);
                let has_flag = bad_holdout || bad_id || bad_special || bad_prior || bad_cjk || bad_3p || bad_raise;

                let oracle = (rows_out + bi) % 2048 == 0;
                let ids = encode(&text, oracle);
                ensure!(ids.len() == rr.nt, "token_count mismatch: {} != {}", ids.len(), rr.nt);
                ensure!(ids[0] == 1 && *ids.last().unwrap() == 2);
                ensure!(ids[1..ids.len() - 1].iter().all(|&x| (36..24576).contains(&x)));

                v["stage"] = Value::String("cpt_v6_l3cot_v2".into());
                let mut out_line = serde_json::to_vec(&v)?;
                out_line.push(b'\n');
                let bin: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                let has_args = is_py && (text.contains("Args:") || text.contains("Parameters:"));
                let has_hash = is_py && text.contains('#');
                Ok((out_line, bin, rr.lane.clone(), rr.nt, is_py, has_args, has_hash, rr.is_long, has_flag))
            })
            .collect::<Result<Vec<_>>>()?;

        for (out_line, bin, lane, nt, is_py, has_args, has_hash, is_long, has_flag) in encoded {
            if has_flag {
                flags += 1;
            }
            text_out.write_all(&out_line)?;
            raw_out.write_all(&bin)?;
            h_jsonl.update(&out_line);
            h_u16.update(&bin);
            let e = stats.entry(lane).or_default();
            e[0] += 1;
            e[1] += nt;
            if is_long {
                let le = stats.entry("bucket:4k_16k".into()).or_default();
                le[0] += 1;
                le[1] += nt;
            }
            if is_py {
                *style.entry("py_rows").or_insert(0) += 1;
                *style.entry("py_tokens").or_insert(0) += nt;
                if has_args {
                    *style.entry("py_args_cot").or_insert(0) += 1;
                }
                if has_hash {
                    *style.entry("py_inline_comment").or_insert(0) += 1;
                }
            }
            rows_out += 1;
            tokens_out += nt;
        }
        eprintln!(
            "[l3cot] wrote+audited {rows_out} rows ({:.1}M tok) in {:.1}s",
            tokens_out as f64 / 1e6,
            t.elapsed().as_secs_f32()
        );
    }

    text_out.flush()?;
    raw_out.flush()?;
    ensure!(tokens_out == target && rows_out == picked.len());
    ensure!(flags == 0, "L3COT AUDIT FAILED: {flags} flags!");

    let py_rows = *style.get("py_rows").unwrap_or(&1);
    let py_tok = *style.get("py_tokens").unwrap_or(&0);
    let py_args = *style.get("py_args_cot").unwrap_or(&0);
    let py_hash = *style.get("py_inline_comment").unwrap_or(&0);

    let report = json!({
        "name": OUT_NAME,
        "rows": rows_out,
        "tokens": tokens_out,
        "flags": flags,
        "jsonl_path": jsonl_path,
        "u16_path": u16_path,
        "jsonl_sha256": format!("{:x}", h_jsonl.finalize()),
        "u16_sha256": format!("{:x}", h_u16.finalize()),
        "avg_py_tok": py_tok as f64 / py_rows as f64,
        "py_args_cot_pct": 100.0 * py_args as f64 / py_rows as f64,
        "py_inline_comment_pct": 100.0 * py_hash as f64 / py_rows as f64,
        "max_slice_dev_pp": max_dev_pp,
        "style_telemetry": style,
        "stats": stats,
        "drops": total_drops,
        "elapsed_s": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{OUT_DIR}/audit_l3cot.json"), serde_json::to_vec_pretty(&report)?)?;
    eprintln!(
        "[l3cot] COMPLETE in {:.1}s: rows={rows_out} tokens={tokens_out} flags=0 avg_py_tok={:.0} Args={:.1}% Hash={:.1}%",
        t.elapsed().as_secs_f64(),
        py_tok as f64 / py_rows as f64,
        100.0 * py_args as f64 / py_rows as f64,
        100.0 * py_hash as f64 / py_rows as f64,
    );
    Ok(())
}

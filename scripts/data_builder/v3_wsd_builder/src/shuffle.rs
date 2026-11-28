use crate::quality::shuffle_key_128;
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const NUM_BUCKETS: usize = 64;

#[derive(Debug, Deserialize)]
pub struct AssembleComponent {
    pub component_id: String,
    pub domain: String,
    pub quota: u64,
    pub shard_zsts: Vec<PathBuf>,
}

#[derive(Debug, Deserialize)]
pub struct AssembleManifest {
    pub stage_name: String,
    pub seed: u64,
    pub output_jsonl: PathBuf,
    pub bucket_dir: PathBuf,
    pub report_json: PathBuf,
    pub export_fp128: Option<PathBuf>,
    pub exclude_fp128: Option<PathBuf>,
    pub sort_concurrency: usize,
    pub components: Vec<AssembleComponent>,
}

#[derive(Debug, Serialize)]
pub struct AssembleReport {
    pub stage_name: String,
    pub seed: u64,
    pub output_jsonl: String,
    pub output_sha256: String,
    pub total_rows: u64,
    pub total_tokens: u64,
    pub total_bytes: u64,
    pub duplicate_rows_skipped: u64,
    pub cross_stage_excluded_rows: u64,
    pub component_rows: BTreeMap<String, u64>,
    pub component_tokens: BTreeMap<String, u64>,
    pub domain_tokens: BTreeMap<String, u64>,
    pub quota_deficits: BTreeMap<String, u64>,
    pub mixing_audit_passed: bool,
    pub mixing_max_domain_error: f64,
    pub elapsed_secs: f64,
}

fn load_fp128_set(path: &Path) -> Result<HashSet<u128>> {
    let mut f = File::open(path).with_context(|| format!("open fp128 {:?}", path))?;
    let meta = f.metadata()?;
    let n = (meta.len() / 16) as usize;
    let mut set = HashSet::with_capacity(n);
    let mut buf = vec![0u8; 16 * 65536];
    loop {
        let got = f.read(&mut buf)?;
        if got == 0 {
            break;
        }
        let chunks = got / 16;
        for i in 0..chunks {
            let v = u128::from_le_bytes(buf[i * 16..(i + 1) * 16].try_into().unwrap());
            set.insert(v);
        }
    }
    Ok(set)
}

fn save_fp128_set(path: &Path, set: &HashSet<u128>) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&tmp)?);
    for &v in set {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    drop(w);
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn run_assemble(manifest_path: &Path) -> Result<AssembleReport> {
    let t0 = Instant::now();
    let m: AssembleManifest =
        serde_json::from_slice(&fs::read(manifest_path).context("read assemble manifest")?)?;

    if m.bucket_dir.exists() {
        fs::remove_dir_all(&m.bucket_dir)?;
    }
    fs::create_dir_all(&m.bucket_dir)?;

    let mut seen: HashSet<u128> = match &m.exclude_fp128 {
        Some(p) if p.exists() => {
            eprintln!("[assemble] Loading cross-stage exclusion index {:?}...", p);
            load_fp128_set(p)?
        }
        _ => HashSet::new(),
    };
    let excluded_initial = seen.len();
    let mut own_fps: HashSet<u128> = HashSet::new();

    // Phase 1: Stream clean .jsonl.zst shards, enforce global dedup + exact per-component V3 token quota,
    // and partition into 64 disjoint 128-bit random-key buckets.
    let mut bucket_writers: Vec<BufWriter<File>> = (0..NUM_BUCKETS)
        .map(|b| {
            let p = m.bucket_dir.join(format!("bucket_{b:02}.bin"));
            Ok(BufWriter::with_capacity(1024 * 1024, File::create(p)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut bucket_row_counts = vec![0u64; NUM_BUCKETS];

    let mut comp_rows: BTreeMap<String, u64> = BTreeMap::new();
    let mut comp_tokens: BTreeMap<String, u64> = BTreeMap::new();
    let mut domain_tokens: BTreeMap<String, u64> = BTreeMap::new();
    let mut quota_deficits: BTreeMap<String, u64> = BTreeMap::new();
    let mut dup_skipped = 0u64;
    let mut cross_excluded = 0u64;
    let mut total_rows = 0u64;
    let mut total_tokens = 0u64;
    let mut total_bytes_expected = 0u64;

    for comp in &m.components {
        let mut c_tok = 0u64;
        let mut c_row = 0u64;
        'shards: for shard_path in &comp.shard_zsts {
            if !shard_path.exists() {
                continue;
            }
            let f = File::open(shard_path)
                .with_context(|| format!("open clean shard {:?}", shard_path))?;
            let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(2 * 1024 * 1024, f))?;
            let mut reader = BufReader::with_capacity(2 * 1024 * 1024, dec);
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed)
                    .with_context(|| format!("parse clean jsonl {:?}", shard_path))?;
                let tok = val
                    .get("token_count")
                    .and_then(|v| v.as_u64())
                    .context("missing token_count")?;
                if c_tok + tok > comp.quota {
                    if comp.quota.saturating_sub(c_tok) < 64 {
                        break 'shards;
                    }
                    continue;
                }
                let text_id = val
                    .get("text_id")
                    .and_then(|v| v.as_str())
                    .context("missing text_id")?;
                let fp = u128::from_str_radix(text_id, 16)
                    .with_context(|| format!("invalid text_id hex: {text_id}"))?;
                if seen.contains(&fp) {
                    if excluded_initial > 0 && !own_fps.contains(&fp) {
                        cross_excluded += 1;
                    } else {
                        dup_skipped += 1;
                    }
                    continue;
                }
                seen.insert(fp);
                if m.export_fp128.is_some() {
                    own_fps.insert(fp);
                }
                let key = shuffle_key_128(m.seed, fp);
                let bucket_idx = ((key >> 122) as usize) & (NUM_BUCKETS - 1);
                let line_bytes = trimmed.as_bytes();
                let w = &mut bucket_writers[bucket_idx];
                // Binary bucket format: [u128 key BE (16B)][u32 len LE (4B)][line UTF-8 bytes]
                w.write_all(&key.to_be_bytes())?;
                w.write_all(&(line_bytes.len() as u32).to_le_bytes())?;
                w.write_all(line_bytes)?;
                bucket_row_counts[bucket_idx] += 1;

                c_tok += tok;
                c_row += 1;
                total_rows += 1;
                total_tokens += tok;
                total_bytes_expected += (line_bytes.len() + 1) as u64;
                if comp.quota.saturating_sub(c_tok) < 64 {
                    break 'shards;
                }
            }
        }
        comp_rows.insert(comp.component_id.clone(), c_row);
        comp_tokens.insert(comp.component_id.clone(), c_tok);
        *domain_tokens.entry(comp.domain.clone()).or_insert(0) += c_tok;
        let deficit = comp.quota.saturating_sub(c_tok);
        if deficit > 4096 {
            quota_deficits.insert(comp.component_id.clone(), deficit);
        }
        eprintln!(
            "[partition] {:22} | rows={:>9} | tokens={:.4}B / {:.4}B (deficit={})",
            comp.component_id,
            c_row,
            c_tok as f64 / 1e9,
            comp.quota as f64 / 1e9,
            deficit
        );
    }

    for mut w in bucket_writers {
        w.flush()?;
    }
    drop(seen);

    if let Some(export_p) = &m.export_fp128 {
        eprintln!("[assemble] Exporting {} stage fingerprints to {:?}...", own_fps.len(), export_p);
        save_fp128_set(export_p, &own_fps)?;
    }
    drop(own_fps);

    // Phase 2: Sort each of the 64 buckets in parallel with bounded concurrency (keeps RAM bounded)
    let conc = m.sort_concurrency.max(1).min(8);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(conc).build()?;
    let sorted_paths: Vec<PathBuf> = (0..NUM_BUCKETS)
        .map(|b| m.bucket_dir.join(format!("sorted_{b:02}.jsonl")))
        .collect();

    let bucket_stats: Result<Vec<(u64, u64)>> = pool.install(|| {
        (0..NUM_BUCKETS)
            .into_par_iter()
            .map(|b| -> Result<(u64, u64)> {
                let in_p = m.bucket_dir.join(format!("bucket_{b:02}.bin"));
                let out_p = &sorted_paths[b];
                let expected = bucket_row_counts[b] as usize;
                let mut reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(&in_p)?);
                let mut records: Vec<(u128, Vec<u8>)> = Vec::with_capacity(expected);
                let mut hdr = [0u8; 20];
                loop {
                    match reader.read_exact(&mut hdr) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                        Err(e) => return Err(e.into()),
                    }
                    let key = u128::from_be_bytes(hdr[0..16].try_into().unwrap());
                    let len = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
                    let mut payload = vec![0u8; len];
                    reader.read_exact(&mut payload)?;
                    records.push((key, payload));
                }
                if records.len() != expected {
                    bail!("Bucket {b:02} row mismatch: {} vs {expected}", records.len());
                }
                records.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_p)?);
                let mut bytes = 0u64;
                for (_, payload) in &records {
                    w.write_all(payload)?;
                    w.write_all(b"\n")?;
                    bytes += (payload.len() + 1) as u64;
                }
                w.flush()?;
                drop(w);
                fs::remove_file(&in_p)?;
                eprintln!("[sorted bucket {b:02}/{NUM_BUCKETS}] rows={} ({:.1} MB)", records.len(), bytes as f64 / 1e6);
                Ok((records.len() as u64, bytes))
            })
            .collect()
    });
    let bucket_stats = bucket_stats?;
    let sorted_rows: u64 = bucket_stats.iter().map(|x| x.0).sum();
    let sorted_bytes: u64 = bucket_stats.iter().map(|x| x.1).sum();
    if sorted_rows != total_rows || sorted_bytes != total_bytes_expected {
        bail!(
            "Conservation mismatch after bucket sort: rows {sorted_rows}/{total_rows}, bytes {sorted_bytes}/{total_bytes_expected}"
        );
    }

    // Phase 3: Concatenate sorted buckets into final globally shuffled JSONL while computing SHA-256
    // and auditing mixing uniformity across 32 evenly spaced windows.
    if let Some(p) = m.output_jsonl.parent() {
        fs::create_dir_all(p)?;
    }
    let tmp_out = PathBuf::from(format!("{}.tmp", m.output_jsonl.display()));
    let mut out_w = BufWriter::with_capacity(16 * 1024 * 1024, File::create(&tmp_out)?);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];

    // Quick mixing uniformity audit: inspect first 2048 rows of every 2nd bucket (32 windows)
    let mut domain_row_totals: BTreeMap<String, u64> = BTreeMap::new();
    let mut window_counts: Vec<BTreeMap<String, u64>> = Vec::with_capacity(32);

    for (b, sp) in sorted_paths.iter().enumerate() {
        if b % 2 == 0 {
            let mut wc: BTreeMap<String, u64> = BTreeMap::new();
            let r = BufReader::new(File::open(sp)?);
            for line in r.lines().take(2048) {
                let line = line?;
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if let Some(d) = v.get("domain").and_then(|x| x.as_str()) {
                        *wc.entry(d.to_string()).or_insert(0) += 1;
                        *domain_row_totals.entry(d.to_string()).or_insert(0) += 1;
                    }
                }
            }
            window_counts.push(wc);
        }
        let mut f = File::open(sp)?;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out_w.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
        }
        fs::remove_file(sp)?;
    }
    out_w.flush()?;
    out_w.get_ref().sync_all()?;
    drop(out_w);
    fs::rename(&tmp_out, &m.output_jsonl)?;
    let _ = fs::remove_dir_all(&m.bucket_dir);

    // Compute max domain fraction error across the 32 audit windows
    let grand_sampled: u64 = domain_row_totals.values().sum();
    let mut max_err = 0.0f64;
    if grand_sampled > 0 {
        for wc in &window_counts {
            let w_tot: u64 = wc.values().sum();
            if w_tot < 256 {
                continue;
            }
            for (d, &d_tot) in &domain_row_totals {
                let expected_f = d_tot as f64 / grand_sampled as f64;
                let actual_f = (*wc.get(d).unwrap_or(&0) as f64) / w_tot as f64;
                let err = (actual_f - expected_f).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
    }
    let mixing_passed = max_err < 0.06;

    let report = AssembleReport {
        stage_name: m.stage_name,
        seed: m.seed,
        output_jsonl: m.output_jsonl.display().to_string(),
        output_sha256: format!("{:x}", hasher.finalize()),
        total_rows,
        total_tokens,
        total_bytes: sorted_bytes,
        duplicate_rows_skipped: dup_skipped,
        cross_stage_excluded_rows: cross_excluded,
        component_rows: comp_rows,
        component_tokens: comp_tokens,
        domain_tokens,
        quota_deficits,
        mixing_audit_passed: mixing_passed,
        mixing_max_domain_error: max_err,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    if let Some(p) = m.report_json.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&m.report_json, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

use crate::quality::{shuffle_key_128, token_length_bucket};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const NUM_BUCKETS: usize = 64;
const STATE_FILE_NAME: &str = "assemble_state.json";

#[derive(Debug, Deserialize, Serialize)]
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

#[derive(Debug, Serialize, Deserialize)]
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
    #[serde(default)]
    pub domain_length_buckets: BTreeMap<String, BTreeMap<String, u64>>,
    #[serde(default)]
    pub domain_length_bucket_tokens: BTreeMap<String, BTreeMap<String, u64>>,
    #[serde(default)]
    pub component_length_buckets: BTreeMap<String, BTreeMap<String, u64>>,
    pub quota_deficits: BTreeMap<String, u64>,
    pub mixing_audit_passed: bool,
    pub mixing_max_domain_error: f64,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AssembleState {
    version: u32,
    manifest_hash: String,
    phase1_done: bool,
    bucket_row_counts: Vec<u64>,
    comp_rows: BTreeMap<String, u64>,
    comp_tokens: BTreeMap<String, u64>,
    domain_tokens: BTreeMap<String, u64>,
    #[serde(default)]
    domain_length_buckets: BTreeMap<String, BTreeMap<String, u64>>,
    #[serde(default)]
    domain_length_bucket_tokens: BTreeMap<String, BTreeMap<String, u64>>,
    #[serde(default)]
    component_length_buckets: BTreeMap<String, BTreeMap<String, u64>>,
    quota_deficits: BTreeMap<String, u64>,
    dup_skipped: u64,
    cross_excluded: u64,
    total_rows: u64,
    total_tokens: u64,
    total_bytes_expected: u64,
    /// Per-bucket (rows, bytes) once `sorted_{b:02}.jsonl` is atomically committed.
    sorted_bucket_stats: Vec<Option<(u64, u64)>>,
    /// Next bucket index (0..=NUM_BUCKETS) to concatenate into `tmp_out`.
    concat_next_bucket: usize,
    /// Exact committed byte length of `tmp_out` covering buckets `0..concat_next_bucket`.
    concat_written_bytes: u64,
    /// Full-stage domain row totals recorded during Phase 1 partition (used as mixing audit baseline).
    #[serde(default)]
    stage_domain_rows: BTreeMap<String, u64>,
    /// Persisted mixing audit accumulators covering buckets `0..concat_next_bucket`.
    domain_row_totals: BTreeMap<String, u64>,
    window_counts: Vec<BTreeMap<String, u64>>,
}

fn manifest_fingerprint(m: &AssembleManifest) -> Result<String> {
    #[derive(Serialize)]
    struct CanonicalManifest<'a> {
        stage_name: &'a str,
        seed: u64,
        output_jsonl: &'a Path,
        export_fp128: &'a Option<PathBuf>,
        exclude_fp128: &'a Option<PathBuf>,
        components: &'a [AssembleComponent],
    }
    let canon = CanonicalManifest {
        stage_name: &m.stage_name,
        seed: m.seed,
        output_jsonl: &m.output_jsonl,
        export_fp128: &m.export_fp128,
        exclude_fp128: &m.exclude_fp128,
        components: &m.components,
    };
    let bytes = serde_json::to_vec(&canon)?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

fn rename_with_retry(src: &Path, dst: &Path) -> Result<()> {
    let mut last_err = None;
    for attempt in 0..8 {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if attempt < 7 {
                    thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                }
            }
        }
    }
    Err(last_err.unwrap())
        .with_context(|| format!("rename {:?} -> {:?}", src, dst))
}

fn remove_file_with_retry(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut last_err = None;
    for attempt in 0..8 {
        match fs::remove_file(path) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if attempt < 7 {
                    thread::sleep(Duration::from_millis(50 * (attempt as u64 + 1)));
                }
            }
        }
    }
    Err(last_err.unwrap()).with_context(|| format!("remove {:?}", path))
}

fn save_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let bytes = serde_json::to_vec_pretty(val)?;
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    rename_with_retry(&tmp, path)
}

fn try_load_resumable_state(
    m: &AssembleManifest,
    mhash: &str,
    tmp_out: &Path,
) -> Option<AssembleState> {
    let state_path = m.bucket_dir.join(STATE_FILE_NAME);
    if !state_path.exists() {
        return None;
    }
    let raw = fs::read(&state_path).ok()?;
    let mut st: AssembleState = match serde_json::from_slice(&raw) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[assemble-resume] Ignoring corrupt state file {:?}: {e}", state_path);
            return None;
        }
    };
    if st.version != 1 || st.manifest_hash != mhash || !st.phase1_done {
        eprintln!("[assemble-resume] State manifest mismatch or Phase 1 incomplete; starting fresh.");
        return None;
    }
    if st.bucket_row_counts.len() != NUM_BUCKETS
        || st.sorted_bucket_stats.len() != NUM_BUCKETS
        || st.concat_next_bucket > NUM_BUCKETS
    {
        eprintln!("[assemble-resume] Invalid bucket counts in state; starting fresh.");
        return None;
    }
    if let Some(exp) = &m.export_fp128 {
        if !exp.exists() {
            eprintln!("[assemble-resume] Missing export_fp128 {:?}; starting fresh.", exp);
            return None;
        }
    }
    if st.concat_next_bucket > 0 {
        let meta = match fs::metadata(tmp_out) {
            Ok(meta) => meta,
            Err(_) => {
                eprintln!("[assemble-resume] Missing partial output {:?}; starting fresh.", tmp_out);
                return None;
            }
        };
        if meta.len() < st.concat_written_bytes {
            eprintln!(
                "[assemble-resume] Partial output {:?} shorter than checkpoint ({} < {}); starting fresh.",
                tmp_out,
                meta.len(),
                st.concat_written_bytes
            );
            return None;
        }
    }
    // Validate every remaining bucket [concat_next_bucket..NUM_BUCKETS]
    for b in st.concat_next_bucket..NUM_BUCKETS {
        let sorted_p = m.bucket_dir.join(format!("sorted_{b:02}.jsonl"));
        let raw_p = m.bucket_dir.join(format!("bucket_{b:02}.bin"));
        if let Some((_, expected_bytes)) = st.sorted_bucket_stats[b] {
            let ok = fs::metadata(&sorted_p)
                .map(|meta| meta.len() == expected_bytes)
                .unwrap_or(false);
            if !ok {
                if raw_p.exists() {
                    eprintln!(
                        "[assemble-resume] sorted_{b:02}.jsonl missing/size mismatch; will re-sort from bucket_{b:02}.bin"
                    );
                    st.sorted_bucket_stats[b] = None;
                } else {
                    eprintln!(
                        "[assemble-resume] Both sorted_{b:02}.jsonl and bucket_{b:02}.bin missing; starting fresh."
                    );
                    return None;
                }
            }
        } else if !raw_p.exists() {
            eprintln!("[assemble-resume] Missing bucket_{b:02}.bin; starting fresh.");
            return None;
        }
    }
    Some(st)
}

fn load_fp128_set(path: &Path) -> Result<HashSet<u128>> {
    let mut f = File::open(path).with_context(|| format!("open fp128 {:?}", path))?;
    let meta = f.metadata()?;
    if meta.len() % 16 != 0 {
        bail!(
            "corrupted fp128 file {:?}: byte length {} is not a multiple of 16",
            path,
            meta.len()
        );
    }
    let n = (meta.len() / 16) as usize;
    let mut set = HashSet::with_capacity(n);
    let mut buf = vec![0u8; 16 * 65536];
    let mut carry = 0usize;
    loop {
        let got = f.read(&mut buf[carry..])?;
        if got == 0 {
            if carry != 0 {
                bail!("unexpected EOF with {} trailing bytes in {:?}", carry, path);
            }
            break;
        }
        let avail = carry + got;
        let chunks = avail / 16;
        for i in 0..chunks {
            let v = u128::from_le_bytes(buf[i * 16..(i + 1) * 16].try_into().unwrap());
            set.insert(v);
        }
        let consumed = chunks * 16;
        carry = avail - consumed;
        if carry > 0 {
            buf.copy_within(consumed..avail, 0);
        }
    }
    Ok(set)
}

pub(crate) fn save_fp128_set(path: &Path, set: &HashSet<u128>) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    {
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&tmp)?);
        for &v in set {
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    rename_with_retry(&tmp, path)?;
    Ok(())
}

pub fn run_assemble(manifest_path: &Path) -> Result<AssembleReport> {
    let t0 = Instant::now();
    let m: AssembleManifest =
        serde_json::from_slice(&fs::read(manifest_path).context("read assemble manifest")?)?;
    let mhash = manifest_fingerprint(&m)?;
    let tmp_out = PathBuf::from(format!("{}.tmp", m.output_jsonl.display()));
    let state_path = m.bucket_dir.join(STATE_FILE_NAME);

    let mut state = if let Some(st) = try_load_resumable_state(&m, &mhash, &tmp_out) {
        let already_sorted = st.sorted_bucket_stats.iter().filter(|x| x.is_some()).count();
        eprintln!(
            "[assemble-resume] Resuming {} | phase1=done | sorted={}/{} | concat_next={}/{} ({:.2} GB committed)",
            m.stage_name,
            already_sorted,
            NUM_BUCKETS,
            st.concat_next_bucket,
            NUM_BUCKETS,
            st.concat_written_bytes as f64 / 1e9
        );
        st
    } else {
        if m.bucket_dir.exists() {
            fs::remove_dir_all(&m.bucket_dir)?;
        }
        fs::create_dir_all(&m.bucket_dir)?;
        let _ = remove_file_with_retry(&tmp_out);

        let excluded: HashSet<u128> = match &m.exclude_fp128 {
            Some(p) if p.exists() => {
                eprintln!("[assemble] Loading cross-stage exclusion index {:?}...", p);
                load_fp128_set(p)?
            }
            _ => HashSet::new(),
        };
        let mut seen: HashSet<u128> = HashSet::new();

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
        let mut domain_length_buckets: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        let mut domain_length_bucket_tokens: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        let mut component_length_buckets: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        let mut stage_domain_rows: BTreeMap<String, u64> = BTreeMap::new();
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
                    if excluded.contains(&fp) {
                        cross_excluded += 1;
                        continue;
                    }
                    if !seen.insert(fp) {
                        dup_skipped += 1;
                        continue;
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
                    let lb = token_length_bucket(tok);
                    *domain_length_buckets
                        .entry(comp.domain.clone())
                        .or_default()
                        .entry(lb.to_string())
                        .or_insert(0) += 1;
                    *domain_length_bucket_tokens
                        .entry(comp.domain.clone())
                        .or_default()
                        .entry(lb.to_string())
                        .or_insert(0) += tok;
                    *component_length_buckets
                        .entry(comp.component_id.clone())
                        .or_default()
                        .entry(lb.to_string())
                        .or_insert(0) += 1;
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
            *stage_domain_rows.entry(comp.domain.clone()).or_insert(0) += c_row;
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
            w.get_ref().sync_all()?;
        }
        drop(excluded);

        if let Some(export_p) = &m.export_fp128 {
            eprintln!("[assemble] Exporting {} stage fingerprints to {:?}...", seen.len(), export_p);
            save_fp128_set(export_p, &seen)?;
        }
        drop(seen);

        let st = AssembleState {
            version: 1,
            manifest_hash: mhash,
            phase1_done: true,
            bucket_row_counts,
            comp_rows,
            comp_tokens,
            domain_tokens,
            domain_length_buckets,
            domain_length_bucket_tokens,
            component_length_buckets,
            quota_deficits,
            dup_skipped,
            cross_excluded,
            total_rows,
            total_tokens,
            total_bytes_expected,
            sorted_bucket_stats: vec![None; NUM_BUCKETS],
            concat_next_bucket: 0,
            concat_written_bytes: 0,
            stage_domain_rows,
            domain_row_totals: BTreeMap::new(),
            window_counts: Vec::new(),
        };
        save_json_atomic(&state_path, &st)?;
        eprintln!("[assemble] Phase 1 checkpoint saved ({} rows, {:.2} GB).", st.total_rows, st.total_bytes_expected as f64 / 1e9);
        st
    };

    // Phase 2: Sort each remaining unsorted bucket in parallel with bounded concurrency (resumable per bucket).
    let sorted_paths: Vec<PathBuf> = (0..NUM_BUCKETS)
        .map(|b| m.bucket_dir.join(format!("sorted_{b:02}.jsonl")))
        .collect();

    let buckets_to_sort: Vec<usize> = (state.concat_next_bucket..NUM_BUCKETS)
        .filter(|&b| state.sorted_bucket_stats[b].is_none())
        .collect();

    if !buckets_to_sort.is_empty() {
        let conc = m.sort_concurrency.max(1).min(8);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(conc).build()?;
        let state_lock = Mutex::new(&mut state);

        let sort_res: Result<()> = pool.install(|| {
            buckets_to_sort
                .into_par_iter()
                .try_for_each(|b| -> Result<()> {
                    let in_p = m.bucket_dir.join(format!("bucket_{b:02}.bin"));
                    let out_p = &sorted_paths[b];
                    let out_tmp = m.bucket_dir.join(format!("sorted_{b:02}.jsonl.tmp"));
                    let expected = {
                        let guard = state_lock.lock().unwrap();
                        guard.bucket_row_counts[b] as usize
                    };
                    let mut records: Vec<(u128, Vec<u8>)> = Vec::with_capacity(expected);
                    {
                        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(&in_p)?);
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
                    }
                    if records.len() != expected {
                        bail!("Bucket {b:02} row mismatch: {} vs {expected}", records.len());
                    }
                    records.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                    let mut bytes = 0u64;
                    {
                        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&out_tmp)?);
                        for (_, payload) in &records {
                            w.write_all(payload)?;
                            w.write_all(b"\n")?;
                            bytes += (payload.len() + 1) as u64;
                        }
                        w.flush()?;
                        w.get_ref().sync_all()?;
                    }
                    rename_with_retry(&out_tmp, out_p)?;
                    let row_cnt = records.len() as u64;
                    {
                        let mut guard = state_lock.lock().unwrap();
                        guard.sorted_bucket_stats[b] = Some((row_cnt, bytes));
                        save_json_atomic(&state_path, &*guard)?;
                    }
                    remove_file_with_retry(&in_p)?;
                    eprintln!("[sorted bucket {b:02}/{NUM_BUCKETS}] rows={row_cnt} ({:.1} MB)", bytes as f64 / 1e6);
                    Ok(())
                })
        });
        sort_res?;
    } else {
        eprintln!("[assemble-resume] All {NUM_BUCKETS} buckets already sorted; skipping Phase 2.");
    }

    let sorted_rows: u64 = state
        .sorted_bucket_stats
        .iter()
        .map(|x| x.map(|v| v.0).unwrap_or(0))
        .sum();
    let sorted_bytes: u64 = state
        .sorted_bucket_stats
        .iter()
        .map(|x| x.map(|v| v.1).unwrap_or(0))
        .sum();
    if sorted_rows != state.total_rows || sorted_bytes != state.total_bytes_expected {
        bail!(
            "Conservation mismatch after bucket sort: rows {sorted_rows}/{}, bytes {sorted_bytes}/{}",
            state.total_rows,
            state.total_bytes_expected
        );
    }

    // Phase 3: Resumable bucket concatenation into final globally shuffled JSONL while computing SHA-256
    // and auditing mixing uniformity across 32 evenly spaced windows.
    if let Some(p) = m.output_jsonl.parent() {
        fs::create_dir_all(p)?;
    }
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];

    let out_file = if state.concat_next_bucket > 0 {
        eprintln!(
            "[assemble-resume] Truncating {:?} to committed offset {} bytes (bucket {}/{NUM_BUCKETS}) and re-hashing prefix...",
            tmp_out, state.concat_written_bytes, state.concat_next_bucket
        );
        let mut f = OpenOptions::new().read(true).write(true).open(&tmp_out)?;
        f.set_len(state.concat_written_bytes)?;
        f.seek(SeekFrom::Start(0))?;
        let mut remaining = state.concat_written_bytes;
        while remaining > 0 {
            let want = (remaining as usize).min(buf.len());
            let n = f.read(&mut buf[..want])?;
            if n == 0 {
                bail!("Unexpected EOF while re-hashing {:?} ({} bytes short)", tmp_out, remaining);
            }
            hasher.update(&buf[..n]);
            remaining -= n as u64;
        }
        f.seek(SeekFrom::Start(state.concat_written_bytes))?;
        f
    } else {
        File::create(&tmp_out)?
    };
    let mut out_w = BufWriter::with_capacity(16 * 1024 * 1024, out_file);

    for b in state.concat_next_bucket..NUM_BUCKETS {
        let sp = &sorted_paths[b];
        let mut bucket_window: Option<BTreeMap<String, u64>> = None;
        if b % 2 == 0 {
            let mut wc: BTreeMap<String, u64> = BTreeMap::new();
            let r = BufReader::new(File::open(sp)?);
            for line in r.lines().take(2048) {
                let line = line?;
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if let Some(d) = v.get("domain").and_then(|x| x.as_str()) {
                        *wc.entry(d.to_string()).or_insert(0) += 1;
                    }
                }
            }
            bucket_window = Some(wc);
        }

        let mut bucket_bytes = 0u64;
        {
            let mut f = File::open(sp)?;
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out_w.write_all(&buf[..n])?;
                hasher.update(&buf[..n]);
                bucket_bytes += n as u64;
            }
        }
        let expected_b_bytes = state.sorted_bucket_stats[b]
            .map(|x| x.1)
            .context("missing sorted bucket stat")?;
        if bucket_bytes != expected_b_bytes {
            bail!(
                "Bucket {b:02} byte mismatch during concat: read {bucket_bytes} vs expected {expected_b_bytes}"
            );
        }

        // Flush + sync + persist checkpoint BEFORE deleting sorted_{b:02}.jsonl so any crash is 100% resumable.
        out_w.flush()?;
        out_w.get_ref().sync_all()?;

        if let Some(wc) = bucket_window {
            for (d, cnt) in &wc {
                *state.domain_row_totals.entry(d.clone()).or_insert(0) += *cnt;
            }
            state.window_counts.push(wc);
        }
        state.concat_next_bucket = b + 1;
        state.concat_written_bytes += bucket_bytes;
        save_json_atomic(&state_path, &state)?;
        remove_file_with_retry(sp)?;
        eprintln!(
            "[concat bucket {:02}/{NUM_BUCKETS}] written={:.2} / {:.2} GB",
            b + 1,
            state.concat_written_bytes as f64 / 1e9,
            state.total_bytes_expected as f64 / 1e9
        );
    }

    out_w.flush()?;
    out_w.get_ref().sync_all()?;
    drop(out_w);
    if state.concat_written_bytes != state.total_bytes_expected {
        bail!(
            "Final byte conservation mismatch: written {} vs expected {}",
            state.concat_written_bytes,
            state.total_bytes_expected
        );
    }

    // Compute max domain fraction error across the 32 audit windows against full-stage domain row distribution
    let baseline_rows = if !state.stage_domain_rows.is_empty() {
        &state.stage_domain_rows
    } else {
        &state.domain_row_totals
    };
    let grand_baseline: u64 = baseline_rows.values().sum();
    let mut max_err = 0.0f64;
    if grand_baseline > 0 {
        for wc in &state.window_counts {
            let w_tot: u64 = wc.values().sum();
            if w_tot < 256 {
                continue;
            }
            for (d, &d_tot) in baseline_rows {
                let expected_f = d_tot as f64 / grand_baseline as f64;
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
        total_rows: state.total_rows,
        total_tokens: state.total_tokens,
        total_bytes: sorted_bytes,
        duplicate_rows_skipped: state.dup_skipped,
        cross_stage_excluded_rows: state.cross_excluded,
        component_rows: state.comp_rows,
        component_tokens: state.comp_tokens,
        domain_tokens: state.domain_tokens,
        domain_length_buckets: state.domain_length_buckets,
        domain_length_bucket_tokens: state.domain_length_bucket_tokens,
        component_length_buckets: state.component_length_buckets,
        quota_deficits: state.quota_deficits,
        mixing_audit_passed: mixing_passed,
        mixing_max_domain_error: max_err,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    rename_with_retry(&tmp_out, &m.output_jsonl)?;
    save_json_atomic(&m.report_json, &report)?;
    let _ = fs::remove_dir_all(&m.bucket_dir);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("v3_wsd_resume_{tag}_{nanos}"));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_test_shard(path: &Path, count: usize, domain: &str, prefix: &str) {
        let f = File::create(path).unwrap();
        let mut enc = zstd::stream::write::Encoder::new(f, 1).unwrap();
        for i in 0..count {
            let dig = Sha256::digest(format!("{prefix}:{i}").as_bytes());
            let id_u128 = u128::from_be_bytes(dig[0..16].try_into().unwrap());
            let text_id = format!("{id_u128:032x}");
            let row = serde_json::json!({
                "text": format!("{prefix} sample record {i} with enough tokens for shuffle test"),
                "token_count": 100u64,
                "domain": domain,
                "text_id": text_id,
            });
            writeln!(enc, "{}", row).unwrap();
        }
        enc.finish().unwrap();
    }

    fn write_manifest(dir: &Path, shard_a: &Path, shard_b: &Path, seed: u64) -> PathBuf {
        let mp = dir.join("manifest.json");
        let manifest = serde_json::json!({
            "stage_name": "test_stage",
            "seed": seed,
            "output_jsonl": dir.join("out.jsonl"),
            "bucket_dir": dir.join("buckets"),
            "report_json": dir.join("report.json"),
            "export_fp128": dir.join("fp128.bin"),
            "exclude_fp128": null,
            "sort_concurrency": 4,
            "components": [
                {
                    "component_id": "c_code",
                    "domain": "code",
                    "quota": 20000u64,
                    "shard_zsts": [shard_a]
                },
                {
                    "component_id": "c_math",
                    "domain": "math",
                    "quota": 20000u64,
                    "shard_zsts": [shard_b]
                }
            ]
        });
        fs::write(&mp, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
        mp
    }

    #[test]
    fn test_resumable_phase2_and_phase3_exact_parity() {
        let dir_ref = make_temp_dir("ref");
        let shard_a = dir_ref.join("a.jsonl.zst");
        let shard_b = dir_ref.join("b.jsonl.zst");
        write_test_shard(&shard_a, 250, "code", "code_payload");
        write_test_shard(&shard_b, 250, "math", "math_payload_extra");

        // 1. Reference fresh run
        let mp_ref = write_manifest(&dir_ref, &shard_a, &shard_b, 1234567);
        let rep_ref = run_assemble(&mp_ref).unwrap();
        let bytes_ref = fs::read(dir_ref.join("out.jsonl")).unwrap();
        assert_eq!(rep_ref.total_rows, 400);
        assert_eq!(rep_ref.total_tokens, 40000);

        // 2. Simulate crash mid-Phase-2: construct exact Phase 1 binary buckets + pre-sort buckets 0..20
        //    and verify resume skips Phase 1 & buckets 0..20, sorts 21..63, and matches bytes_ref/SHA-256!
        let dir_p2 = make_temp_dir("p2");
        let mp_p2 = write_manifest(&dir_p2, &shard_a, &shard_b, 1234567);
        let m_p2: AssembleManifest =
            serde_json::from_slice(&fs::read(&mp_p2).unwrap()).unwrap();
        let mhash_p2 = manifest_fingerprint(&m_p2).unwrap();
        fs::create_dir_all(&m_p2.bucket_dir).unwrap();
        fs::write(dir_p2.join("fp128.bin"), b"0123456789abcdef").unwrap();

        let ref_lines: Vec<&[u8]> = bytes_ref.split(|&c| c == b'\n').filter(|l| !l.is_empty()).collect();
        let mut p2_bucket_rows = vec![0u64; NUM_BUCKETS];
        let mut p2_sorted_stats: Vec<Option<(u64, u64)>> = vec![None; NUM_BUCKETS];
        let mut p2_raw_writers: Vec<Vec<u8>> = vec![Vec::new(); NUM_BUCKETS];
        let mut p2_sorted_bufs: Vec<Vec<u8>> = vec![Vec::new(); NUM_BUCKETS];

        for l in &ref_lines {
            let v: Value = serde_json::from_slice(l).unwrap();
            let fp = u128::from_str_radix(v.get("text_id").unwrap().as_str().unwrap(), 16).unwrap();
            let key = shuffle_key_128(1234567, fp);
            let b = ((key >> 122) as usize) & (NUM_BUCKETS - 1);
            p2_bucket_rows[b] += 1;
            p2_sorted_bufs[b].extend_from_slice(l);
            p2_sorted_bufs[b].push(b'\n');
            p2_raw_writers[b].extend_from_slice(&key.to_be_bytes());
            p2_raw_writers[b].extend_from_slice(&(l.len() as u32).to_le_bytes());
            p2_raw_writers[b].extend_from_slice(l);
        }
        for b in 0..NUM_BUCKETS {
            if b < 20 {
                fs::write(m_p2.bucket_dir.join(format!("sorted_{b:02}.jsonl")), &p2_sorted_bufs[b]).unwrap();
                p2_sorted_stats[b] = Some((p2_bucket_rows[b], p2_sorted_bufs[b].len() as u64));
            } else {
                fs::write(m_p2.bucket_dir.join(format!("bucket_{b:02}.bin")), &p2_raw_writers[b]).unwrap();
            }
        }
        // Also leave a stale sorted_20.jsonl.tmp to ensure it is cleanly overwritten
        fs::write(m_p2.bucket_dir.join("sorted_20.jsonl.tmp"), b"corrupt_tmp").unwrap();

        let st_p2 = AssembleState {
            version: 1,
            manifest_hash: mhash_p2,
            phase1_done: true,
            bucket_row_counts: p2_bucket_rows,
            comp_rows: rep_ref.component_rows.clone(),
            comp_tokens: rep_ref.component_tokens.clone(),
            domain_tokens: rep_ref.domain_tokens.clone(),
            domain_length_buckets: rep_ref.domain_length_buckets.clone(),
            domain_length_bucket_tokens: rep_ref.domain_length_bucket_tokens.clone(),
            component_length_buckets: rep_ref.component_length_buckets.clone(),
            quota_deficits: rep_ref.quota_deficits.clone(),
            dup_skipped: rep_ref.duplicate_rows_skipped,
            cross_excluded: rep_ref.cross_stage_excluded_rows,
            total_rows: rep_ref.total_rows,
            total_tokens: rep_ref.total_tokens,
            total_bytes_expected: rep_ref.total_bytes,
            sorted_bucket_stats: p2_sorted_stats,
            concat_next_bucket: 0,
            concat_written_bytes: 0,
            stage_domain_rows: BTreeMap::new(),
            domain_row_totals: BTreeMap::new(),
            window_counts: Vec::new(),
        };
        save_json_atomic(&m_p2.bucket_dir.join(STATE_FILE_NAME), &st_p2).unwrap();

        let rep_p2 = run_assemble(&mp_p2).unwrap();
        let bytes_p2 = fs::read(dir_p2.join("out.jsonl")).unwrap();
        assert_eq!(bytes_p2, bytes_ref);
        assert_eq!(rep_p2.output_sha256, rep_ref.output_sha256);
        assert!(!m_p2.bucket_dir.exists());
        let _ = fs::remove_dir_all(&dir_p2);

        // 3. Simulate crash mid-Phase-3 (buckets 0..29 committed + corrupted crash tail in out.jsonl.tmp;
        //    buckets 30..63 left as sorted_XX.jsonl on disk):
        let dir_p3 = make_temp_dir("p3");
        let mp_p3 = write_manifest(&dir_p3, &shard_a, &shard_b, 1234567);
        let m_p3: AssembleManifest =
            serde_json::from_slice(&fs::read(&mp_p3).unwrap()).unwrap();
        let mhash = manifest_fingerprint(&m_p3).unwrap();
        fs::create_dir_all(&m_p3.bucket_dir).unwrap();
        fs::write(dir_p3.join("fp128.bin"), b"0123456789abcdef").unwrap();

        // Split bytes_ref lines across 64 buckets (bucket 0..29 committed into out.jsonl.tmp + garbage tail;
        // buckets 30..63 left as sorted_XX.jsonl on disk).
        let lines: Vec<&[u8]> = bytes_ref.split(|&c| c == b'\n').filter(|l| !l.is_empty()).collect();
        let mut sorted_stats: Vec<Option<(u64, u64)>> = vec![None; NUM_BUCKETS];
        let mut bucket_rows = vec![0u64; NUM_BUCKETS];
        let mut tmp_buf: Vec<u8> = Vec::new();
        let mut committed_bytes = 0u64;
        let mut dom_totals: BTreeMap<String, u64> = BTreeMap::new();
        let mut win_counts: Vec<BTreeMap<String, u64>> = Vec::new();

        for b in 0..NUM_BUCKETS {
            let start = b * lines.len() / NUM_BUCKETS;
            let end = (b + 1) * lines.len() / NUM_BUCKETS;
            let mut b_bytes: Vec<u8> = Vec::new();
            let mut wc: BTreeMap<String, u64> = BTreeMap::new();
            for l in &lines[start..end] {
                b_bytes.extend_from_slice(l);
                b_bytes.push(b'\n');
                if b % 2 == 0 {
                    let v: Value = serde_json::from_slice(l).unwrap();
                    let d = v.get("domain").unwrap().as_str().unwrap().to_string();
                    *wc.entry(d).or_insert(0) += 1;
                }
            }
            let r_cnt = (end - start) as u64;
            bucket_rows[b] = r_cnt;
            sorted_stats[b] = Some((r_cnt, b_bytes.len() as u64));
            if b < 30 {
                tmp_buf.extend_from_slice(&b_bytes);
                committed_bytes += b_bytes.len() as u64;
                if b % 2 == 0 {
                    for (d, c) in &wc {
                        *dom_totals.entry(d.clone()).or_insert(0) += *c;
                    }
                    win_counts.push(wc);
                }
            } else {
                fs::write(m_p3.bucket_dir.join(format!("sorted_{b:02}.jsonl")), &b_bytes).unwrap();
            }
        }
        // Append simulated partial/corrupted trailing bytes from interrupted bucket 30!
        tmp_buf.extend_from_slice(b"{\"partial_corrupted_crash_tail\": ");
        fs::write(dir_p3.join("out.jsonl.tmp"), &tmp_buf).unwrap();

        let st = AssembleState {
            version: 1,
            manifest_hash: mhash,
            phase1_done: true,
            bucket_row_counts: bucket_rows,
            comp_rows: rep_ref.component_rows.clone(),
            comp_tokens: rep_ref.component_tokens.clone(),
            domain_tokens: rep_ref.domain_tokens.clone(),
            domain_length_buckets: rep_ref.domain_length_buckets.clone(),
            domain_length_bucket_tokens: rep_ref.domain_length_bucket_tokens.clone(),
            component_length_buckets: rep_ref.component_length_buckets.clone(),
            quota_deficits: rep_ref.quota_deficits.clone(),
            dup_skipped: rep_ref.duplicate_rows_skipped,
            cross_excluded: rep_ref.cross_stage_excluded_rows,
            total_rows: rep_ref.total_rows,
            total_tokens: rep_ref.total_tokens,
            total_bytes_expected: rep_ref.total_bytes,
            sorted_bucket_stats: sorted_stats,
            concat_next_bucket: 30,
            concat_written_bytes: committed_bytes,
            stage_domain_rows: BTreeMap::new(),
            domain_row_totals: dom_totals,
            window_counts: win_counts,
        };
        save_json_atomic(&m_p3.bucket_dir.join(STATE_FILE_NAME), &st).unwrap();

        // Resume! Must truncate away corrupted tail, re-hash prefix, concat buckets 30..63, and match SHA-256!
        let rep_resumed = run_assemble(&mp_p3).unwrap();
        let bytes_resumed = fs::read(dir_p3.join("out.jsonl")).unwrap();
        assert_eq!(bytes_resumed, bytes_ref);
        assert_eq!(rep_resumed.output_sha256, rep_ref.output_sha256);
        assert_eq!(rep_resumed.total_rows, rep_ref.total_rows);
        assert_eq!(rep_resumed.total_bytes, rep_ref.total_bytes);
        assert!(!m_p3.bucket_dir.exists());

        let _ = fs::remove_dir_all(&dir_ref);
        let _ = fs::remove_dir_all(&dir_p3);
    }

    #[test]
    fn test_manifest_mismatch_restarts_cleanly() {
        let dir = make_temp_dir("mismatch");
        let shard_a = dir.join("a.jsonl.zst");
        let shard_b = dir.join("b.jsonl.zst");
        write_test_shard(&shard_a, 150, "code", "mismatch_a");
        write_test_shard(&shard_b, 150, "math", "mismatch_b");

        let mp = write_manifest(&dir, &shard_a, &shard_b, 999);
        let bdir = dir.join("buckets");
        fs::create_dir_all(&bdir).unwrap();
        fs::write(bdir.join(STATE_FILE_NAME), b"{\"version\":1,\"manifest_hash\":\"wrong\"}").unwrap();
        fs::write(dir.join("out.jsonl.tmp"), b"stale_junk").unwrap();

        let rep = run_assemble(&mp).unwrap();
        assert_eq!(rep.total_rows, 300);
        assert_eq!(rep.total_tokens, 30000);
        assert!(dir.join("out.jsonl").exists());
        assert!(!dir.join("out.jsonl.tmp").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_fp128_set_roundtrip_and_truncation_error() {
        let dir = make_temp_dir("fp128");
        let fp_path = dir.join("fps.bin");
        let mut set = HashSet::new();
        for i in 0u128..1234 {
            set.insert(i.wrapping_mul(0x9e3779b97f4a7c15_123456789abcdef1));
        }
        save_fp128_set(&fp_path, &set).unwrap();
        let loaded = load_fp128_set(&fp_path).unwrap();
        assert_eq!(loaded, set);

        let bad_path = dir.join("truncated.bin");
        fs::write(&bad_path, vec![0u8; 23]).unwrap();
        assert!(load_fp128_set(&bad_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cross_stage_vs_within_stage_duplicate_counts() {
        let dir = make_temp_dir("cross_dup");
        let decay_shard = dir.join("decay.jsonl.zst");
        let stable_shard = dir.join("stable.jsonl.zst");
        write_test_shard(&decay_shard, 10, "code", "shared");

        // Stable shard contains: 3 rows overlapping decay (cross-stage),
        // 5 unique stable rows, and 2 within-stage duplicates of stable rows.
        {
            let f = File::create(&stable_shard).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 1).unwrap();
            let mk_id = |label: String| -> String {
                let dig = Sha256::digest(label.as_bytes());
                let id_u128 = u128::from_be_bytes(dig[0..16].try_into().unwrap());
                format!("{id_u128:032x}")
            };
            for i in 0u64..3 {
                let tid = mk_id(format!("shared:{i}"));
                writeln!(enc, "{{\"text\":\"cross {i}\",\"token_count\":100,\"domain\":\"code\",\"text_id\":\"{tid}\"}}").unwrap();
            }
            for i in 0u64..5 {
                let tid = mk_id(format!("only_stable:{i}"));
                writeln!(enc, "{{\"text\":\"stable {i}\",\"token_count\":100,\"domain\":\"code\",\"text_id\":\"{tid}\"}}").unwrap();
            }
            for i in 0u64..2 {
                let tid = mk_id(format!("only_stable:{i}"));
                writeln!(enc, "{{\"text\":\"dup stable {i}\",\"token_count\":100,\"domain\":\"code\",\"text_id\":\"{tid}\"}}").unwrap();
            }
            enc.finish().unwrap();
        }

        let fp_path = dir.join("decay_fp128.bin");
        let decay_manifest = dir.join("decay.manifest.json");
        fs::write(
            &decay_manifest,
            serde_json::to_vec_pretty(&serde_json::json!({
                "stage_name": "decay_test",
                "seed": 7u64,
                "output_jsonl": dir.join("decay.jsonl"),
                "bucket_dir": dir.join("b_decay"),
                "report_json": dir.join("decay.report.json"),
                "export_fp128": fp_path,
                "exclude_fp128": null,
                "sort_concurrency": 2usize,
                "components": [{
                    "component_id": "c_decay",
                    "domain": "code",
                    "quota": 10000u64,
                    "shard_zsts": [decay_shard],
                }],
            }))
            .unwrap(),
        )
        .unwrap();
        run_assemble(&decay_manifest).unwrap();

        let stable_manifest = dir.join("stable.manifest.json");
        fs::write(
            &stable_manifest,
            serde_json::to_vec_pretty(&serde_json::json!({
                "stage_name": "stable_test",
                "seed": 9u64,
                "output_jsonl": dir.join("stable.jsonl"),
                "bucket_dir": dir.join("b_stable"),
                "report_json": dir.join("stable.report.json"),
                "export_fp128": null,
                "exclude_fp128": fp_path,
                "sort_concurrency": 2usize,
                "components": [{
                    "component_id": "c_stable",
                    "domain": "code",
                    "quota": 10000u64,
                    "shard_zsts": [stable_shard],
                }],
            }))
            .unwrap(),
        )
        .unwrap();
        let rep = run_assemble(&stable_manifest).unwrap();
        assert_eq!(rep.total_rows, 5);
        assert_eq!(rep.cross_stage_excluded_rows, 3);
        assert_eq!(rep.duplicate_rows_skipped, 2);
        assert_eq!(
            rep.domain_length_buckets
                .get("code")
                .and_then(|m| m.get("0-4k"))
                .copied(),
            Some(5)
        );
        assert_eq!(
            rep.domain_length_bucket_tokens
                .get("code")
                .and_then(|m| m.get("0-4k"))
                .copied(),
            Some(500)
        );
        assert_eq!(
            rep.component_length_buckets
                .get("c_stable")
                .and_then(|m| m.get("0-4k"))
                .copied(),
            Some(5)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_assemble_tracks_16k_length_buckets() {
        let dir = make_temp_dir("len_buckets");
        let shard = dir.join("comp.jsonl.zst");
        {
            let f = File::create(&shard).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 1).unwrap();
            for (i, tok) in [2000u64, 4096, 6000, 12000, 16384, 18000].into_iter().enumerate() {
                let dig = Sha256::digest(format!("lb:{i}").as_bytes());
                let id_u128 = u128::from_be_bytes(dig[0..16].try_into().unwrap());
                writeln!(
                    enc,
                    "{{\"text\":\"row {i}\",\"token_count\":{tok},\"domain\":\"code_comp\",\"text_id\":\"{id_u128:032x}\"}}"
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }
        let mp = dir.join("manifest.json");
        fs::write(
            &mp,
            serde_json::to_vec_pretty(&serde_json::json!({
                "stage_name": "decay_lb",
                "seed": 42u64,
                "output_jsonl": dir.join("out.jsonl"),
                "bucket_dir": dir.join("b"),
                "report_json": dir.join("rep.json"),
                "export_fp128": null,
                "exclude_fp128": null,
                "sort_concurrency": 2usize,
                "components": [{
                    "component_id": "s2:comp:rstar",
                    "domain": "code_comp",
                    "quota": 100000u64,
                    "shard_zsts": [shard],
                }],
            }))
            .unwrap(),
        )
        .unwrap();
        let rep = run_assemble(&mp).unwrap();
        let rows = rep.domain_length_buckets.get("code_comp").unwrap();
        assert_eq!(rows.get("0-4k").copied(), Some(2));
        assert_eq!(rows.get("4k-8k").copied(), Some(1));
        assert_eq!(rows.get("8k-16k").copied(), Some(2));
        assert_eq!(rows.get(">16k").copied(), Some(1));
        let toks = rep.domain_length_bucket_tokens.get("code_comp").unwrap();
        assert_eq!(toks.get("0-4k").copied(), Some(6096));
        assert_eq!(toks.get("8k-16k").copied(), Some(28384));
        let _ = fs::remove_dir_all(&dir);
    }
}

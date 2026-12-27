//! Layer 1 (exact fp128 across S1+S2+v3+v4+v5_m12+v5b) and Layer 2/3/4 (normalized text,
//! code hash, prompt key, and bottom-32 MinHash sketches across CPT v3 + v4 + v5b).

use super::*;

const MAGIC: &[u8; 8] = b"CPTV6N01";

pub(crate) fn fp128_path() -> String {
    format!("{WORK}/prior_v1_to_v5b_fp128.bin")
}

pub(crate) fn near_path() -> String {
    format!("{WORK}/prior_near_index.bin")
}

pub(crate) fn history_path() -> String {
    format!("{WORK}/history.bin")
}

pub(crate) struct ExactPrior {
    sorted_fp128: Vec<u128>,
}

impl ExactPrior {
    pub(crate) fn load() -> Result<Self> {
        Self::from_path(&fp128_path())
    }

    pub(super) fn from_path(path: &str) -> Result<Self> {
        let b = fs::read(path).with_context(|| format!("missing prior index {path}"))?;
        ensure!(b.len() % 16 == 0);
        let mut v = Vec::with_capacity(b.len() / 16);
        for w in b.chunks_exact(16) {
            v.push(u128::from_le_bytes(w.try_into().unwrap()));
        }
        ensure!(v.is_sorted(), "unsorted prior index {path}");
        Ok(Self { sorted_fp128: v })
    }

    #[inline]
    pub(crate) fn contains(&self, uid: u128) -> bool {
        self.sorted_fp128.binary_search(&uid).is_ok()
    }
}

pub(crate) struct NearPrior {
    pub(crate) norm_texts: Vec<u128>,
    pub(crate) code_hashes: Vec<u128>,
    pub(crate) prompt_keys: Vec<u64>,
    pub(crate) sketches: Vec<[u32; 32]>,
    pub(crate) bands: [HashMap<[u32; 2], Vec<u32>>; 4],
}

impl NearPrior {
    pub(crate) fn load() -> Result<Self> {
        let t = Instant::now();
        let b = fs::read(near_path()).with_context(|| "run `cpt_v6_build prior` first")?;
        ensure!(b.len() >= 40 && &b[..8] == MAGIC, "invalid prior_near_index.bin");
        let n_norm = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let n_code = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
        let n_prompt = u64::from_le_bytes(b[24..32].try_into().unwrap()) as usize;
        let n_sketch = u64::from_le_bytes(b[32..40].try_into().unwrap()) as usize;
        let mut pos = 40usize;

        let mut norm_texts = Vec::with_capacity(n_norm);
        for _ in 0..n_norm {
            norm_texts.push(u128::from_le_bytes(b[pos..pos + 16].try_into().unwrap()));
            pos += 16;
        }
        let mut code_hashes = Vec::with_capacity(n_code);
        for _ in 0..n_code {
            code_hashes.push(u128::from_le_bytes(b[pos..pos + 16].try_into().unwrap()));
            pos += 16;
        }
        let mut prompt_keys = Vec::with_capacity(n_prompt);
        for _ in 0..n_prompt {
            prompt_keys.push(u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }
        let mut sketches = Vec::with_capacity(n_sketch);
        let mut bands: [HashMap<[u32; 2], Vec<u32>>; 4] = [
            HashMap::with_capacity(n_sketch / 2),
            HashMap::with_capacity(n_sketch / 2),
            HashMap::with_capacity(n_sketch / 2),
            HashMap::with_capacity(n_sketch / 2),
        ];
        for idx in 0..n_sketch {
            let mut sk = [0u32; 32];
            for slot in &mut sk {
                *slot = u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap());
                pos += 4;
            }
            if sk[31] != 0 {
                for band in 0..4 {
                    let key = [sk[band * 2], sk[band * 2 + 1]];
                    bands[band].entry(key).or_default().push(idx as u32);
                }
            }
            sketches.push(sk);
        }
        ensure!(pos == b.len());
        eprintln!(
            "[prior] loaded near index: norm={} code={} prompt={} sketches={} in {:.1}s",
            norm_texts.len(),
            code_hashes.len(),
            prompt_keys.len(),
            sketches.len(),
            t.elapsed().as_secs_f64()
        );
        Ok(Self {
            norm_texts,
            code_hashes,
            prompt_keys,
            sketches,
            bands,
        })
    }

    #[inline]
    pub(crate) fn has_norm_text(&self, h: u128) -> bool {
        self.norm_texts.binary_search(&h).is_ok()
    }

    #[inline]
    pub(crate) fn has_code_hash(&self, h: u128) -> bool {
        h != 0 && self.code_hashes.binary_search(&h).is_ok()
    }

    #[inline]
    pub(crate) fn has_prompt_key(&self, k: u64) -> bool {
        k != 0 && self.prompt_keys.binary_search(&k).is_ok()
    }

    pub(crate) fn is_near_dup(&self, sk: &[u32; 32], threshold: usize) -> bool {
        if sk[31] == 0 {
            return false;
        }
        for band in 0..4 {
            let key = [sk[band * 2], sk[band * 2 + 1]];
            if let Some(cands) = self.bands[band].get(&key) {
                for &idx in cands.iter().rev().take(96) {
                    if minhash_shared(sk, &self.sketches[idx as usize], threshold) >= threshold {
                        return true;
                    }
                }
            }
        }
        false
    }
}

fn scan_jsonl_for_near(
    path: &Path,
    max_tokens_prefix: Option<usize>,
) -> Result<(Vec<u128>, Vec<u128>, Vec<u128>, Vec<u64>, Vec<[u32; 32]>)> {
    if let Some(limit_tok) = max_tokens_prefix {
        // Sequential prefix scan (used for first 600M tokens of paused CPT v5)
        let mut fp = Vec::new();
        let mut nt = Vec::new();
        let mut ch = Vec::new();
        let mut pk = Vec::new();
        let mut sk = Vec::new();
        let mut words = Vec::new();
        let mut grams = Vec::new();
        let mut seen_tok = 0usize;
        for line in BufReader::with_capacity(4 << 20, File::open(path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)?;
            let Some(text) = v["text"].as_str() else { continue };
            let uid = match v["text_id"].as_str() {
                Some(hex) if hex.len() == 32 => {
                    u128::from_str_radix(hex, 16).unwrap_or_else(|_| hash(text.as_bytes()))
                }
                _ => hash(text.as_bytes()),
            };
            fp.push(uid);
            nt.push(norm_text(text));
            if let Some(code) = extract_python_slice(text) {
                ch.push(norm_code(&code));
            }
            let p = prompt_key(text);
            if p != 0 {
                pk.push(p);
            }
            let (_, _, sketch) = uniq5_and_sketch(text, &mut words, &mut grams);
            if sketch[31] != 0 {
                sk.push(sketch);
            }
            seen_tok += v["token_count"].as_u64().unwrap_or(0) as usize;
            if seen_tok >= limit_tok {
                break;
            }
        }
        return Ok((fp, nt, ch, pk, sk));
    }

    let bytes = fs::metadata(path)?.len();
    let chunk = 64u64 << 20;
    let n_chunks = bytes.div_ceil(chunk);
    let parts = (0..n_chunks)
        .into_par_iter()
        .map(|i| -> Result<_> {
            let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
            let mut pos = i * chunk;
            if pos > 0 {
                f.seek(SeekFrom::Start(pos - 1))?;
                pos = pos - 1 + f.skip_until(b'\n')? as u64;
            }
            let end = bytes.min((i + 1) * chunk);
            let mut fp = Vec::new();
            let mut nt = Vec::new();
            let mut ch = Vec::new();
            let mut pk = Vec::new();
            let mut sk = Vec::new();
            let mut line = String::new();
            let mut words = Vec::new();
            let mut grams = Vec::new();
            while pos < end {
                line.clear();
                let n = f.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                pos += n as u64;
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line)?;
                let Some(text) = v["text"].as_str() else { continue };
                let uid = match v["text_id"].as_str() {
                    Some(hex) if hex.len() == 32 => {
                        u128::from_str_radix(hex, 16).unwrap_or_else(|_| hash(text.as_bytes()))
                    }
                    _ => hash(text.as_bytes()),
                };
                fp.push(uid);
                nt.push(norm_text(text));
                if let Some(code) = extract_python_slice(text) {
                    ch.push(norm_code(&code));
                }
                let p = prompt_key(text);
                if p != 0 {
                    pk.push(p);
                }
                let (_, _, sketch) = uniq5_and_sketch(text, &mut words, &mut grams);
                if sketch[31] != 0 {
                    sk.push(sketch);
                }
            }
            Ok((fp, nt, ch, pk, sk))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut fp_all = Vec::new();
    let mut nt_all = Vec::new();
    let mut ch_all = Vec::new();
    let mut pk_all = Vec::new();
    let mut sk_all = Vec::new();
    for (fp, nt, ch, pk, sk) in parts {
        fp_all.extend(fp);
        nt_all.extend(nt);
        ch_all.extend(ch);
        pk_all.extend(pk);
        sk_all.extend(sk);
    }
    Ok((fp_all, nt_all, ch_all, pk_all, sk_all))
}

pub(crate) fn build() -> Result<()> {
    let t = Instant::now();
    fs::create_dir_all(WORK)?;

    // 1. Copy SFT + RLVR history.bin from cpt_v4
    let hist_dst = PathBuf::from(history_path());
    if !hist_dst.is_file() {
        let hist_src = PathBuf::from("dataset/v3_wsd_50b/cpt_v4/history.bin");
        ensure!(hist_src.is_file(), "missing {}", hist_src.display());
        fs::copy(&hist_src, &hist_dst)?;
    }

    // 2. Load S1 + S2 + CPT v3 + CPT v4 exact fp128 directly from cpt_v5's verified binary (saves time!)
    let mut all_fp = Vec::with_capacity(64_000_000);
    let mut counts = BTreeMap::new();
    let v5_fp = Path::new("dataset/v3_wsd_50b/cpt_v5/prior_v1_to_v4_fp128.bin");
    if v5_fp.is_file() {
        let b = fs::read(v5_fp)?;
        ensure!(b.len() % 16 == 0);
        counts.insert(v5_fp.to_string_lossy().to_string(), b.len() / 16);
        for w in b.chunks_exact(16) {
            all_fp.push(u128::from_le_bytes(w.try_into().unwrap()));
        }
    } else {
        for rel in [
            "dataset/v3_wsd_50b/decay_16k_v2/staging/stable_fp128.bin",
            "dataset/v3_wsd_50b/decay_16k_v2/staging/decay_fp128.bin",
            "dataset/v3_wsd_50b/cpt_v3_release/cpt_v3_verified_fp128.bin",
        ] {
            let b = fs::read(rel).with_context(|| format!("read {rel}"))?;
            ensure!(b.len() % 16 == 0);
            counts.insert(rel.to_string(), b.len() / 16);
            for w in b.chunks_exact(16) {
                all_fp.push(u128::from_le_bytes(w.try_into().unwrap()));
            }
        }
    }

    // 3. Load existing v3+v4 near-dedup index + extend with CPT v5 (first 660M tok seen before pause) + CPT v5b (full 1.5B)
    let mut all_nt = Vec::new();
    let mut all_ch = Vec::new();
    let mut all_pk = Vec::new();
    let mut all_sk = Vec::new();

    let prior_jsonls: &[(&str, Option<usize>)] = &[
        ("dataset/v3_wsd_50b/cpt_v4_ultracode_pruned/pretrain_v3_cpt_v4_ultracode_pruned_clean.jsonl", None),
        ("dataset/v3_wsd_50b/cpt_v3_release/pretrain_v3_cpt_v3_verified.jsonl", None),
        ("dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.jsonl", Some(660_000_000)),
        ("dataset/v3_wsd_50b/cpt_v5b/pretrain_v3_cpt_v5b_cooldown_clean.jsonl", None),
        ("dataset/v3_wsd_50b/cpt_v5b_fixed/pretrain_v3_cpt_v5b_fixed_clean.jsonl", None),
    ];

    for &(src, prefix_tok) in prior_jsonls {
        let p = Path::new(src);
        if !p.is_file() {
            eprintln!("[prior] WARN: optional prior missing: {}", p.display());
            continue;
        }
        let ts = Instant::now();
        let (fp, nt, ch, pk, sk) = scan_jsonl_for_near(p, prefix_tok)?;
        eprintln!(
            "[prior] scanned {}: rows={} code={} sketches={} in {:.1}s",
            p.file_name().unwrap().to_string_lossy(),
            fp.len(),
            ch.len(),
            sk.len(),
            ts.elapsed().as_secs_f64()
        );
        counts.insert(src.to_string(), fp.len());
        all_fp.extend(fp);
        all_nt.extend(nt);
        all_ch.extend(ch);
        all_pk.extend(pk);
        all_sk.extend(sk);
    }

    all_fp.par_sort_unstable();
    all_fp.dedup();
    all_nt.par_sort_unstable();
    all_nt.dedup();
    all_ch.par_sort_unstable();
    all_ch.dedup();
    all_pk.par_sort_unstable();
    all_pk.dedup();

    {
        let mut out = BufWriter::with_capacity(4 << 20, File::create(fp128_path())?);
        for u in &all_fp {
            out.write_all(&u.to_le_bytes())?;
        }
        out.flush()?;
    }
    {
        let mut out = BufWriter::with_capacity(4 << 20, File::create(near_path())?);
        out.write_all(MAGIC)?;
        out.write_all(&(all_nt.len() as u64).to_le_bytes())?;
        out.write_all(&(all_ch.len() as u64).to_le_bytes())?;
        out.write_all(&(all_pk.len() as u64).to_le_bytes())?;
        out.write_all(&(all_sk.len() as u64).to_le_bytes())?;
        for u in &all_nt {
            out.write_all(&u.to_le_bytes())?;
        }
        for u in &all_ch {
            out.write_all(&u.to_le_bytes())?;
        }
        for u in &all_pk {
            out.write_all(&u.to_le_bytes())?;
        }
        for sk in &all_sk {
            for w in sk {
                out.write_all(&w.to_le_bytes())?;
            }
        }
        out.flush()?;
    }

    let summary = json!({
        "unique_exact_fp128": all_fp.len(),
        "unique_norm_texts": all_nt.len(),
        "unique_code_hashes": all_ch.len(),
        "unique_prompt_keys": all_pk.len(),
        "minhash_sketches": all_sk.len(),
        "sources": counts,
        "elapsed_s": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/prior_summary.json"), serde_json::to_vec_pretty(&summary)?)?;
    eprintln!(
        "[prior] COMPLETE in {:.1}s: exact_fp128={} sketches={}",
        t.elapsed().as_secs_f64(),
        all_fp.len(),
        all_sk.len()
    );
    Ok(())
}

//! 96-bucket out-of-core global shuffle (`assemble`) and full row-by-row parallel `audit`.

use super::*;
use std::sync::Mutex;

const BUCKETS: usize = 96;

fn bucket_path(i: usize) -> String {
    format!("{WORK}/shuffle/{i:03}")
}

pub(crate) fn assemble() -> Result<()> {
    let t = Instant::now();
    let parts: Vec<(String, String, usize, String)> =
        serde_json::from_reader(File::open(format!("{WORK}/parts.json"))?)?;
    let selected: Value =
        serde_json::from_reader(File::open(format!("{WORK}/selection.json"))?)?;

    let mut rows: Vec<Vec<(usize, u128, u128)>> = vec![Vec::new(); parts.len()];
    for l in BufReader::with_capacity(2 << 20, File::open(format!("{WORK}/selected.tsv"))?).lines() {
        let l = l?;
        let v: Vec<&str> = l.split('\t').collect();
        rows[v[0].parse::<usize>()?].push((
            v[1].parse::<usize>()?,
            u128::from_str_radix(v[2], 16)?,
            u128::from_str_radix(v[3], 16)?,
        ));
    }

    fs::create_dir_all(format!("{WORK}/shuffle"))?;
    let writers: Vec<Mutex<BufWriter<File>>> = (0..BUCKETS)
        .map(|i| {
            Ok(Mutex::new(BufWriter::with_capacity(
                1 << 20,
                File::create(bucket_path(i))?,
            )))
        })
        .collect::<Result<Vec<_>>>()?;

    let done = AtomicUsize::new(0);
    parts
        .par_iter()
        .zip(&rows)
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
            ensure!(j == want.len(), "short read in {prefix}");
            let ct = done.fetch_add(j, Ordering::Relaxed) + j;
            if ct / 100_000 != (ct - j) / 100_000 {
                eprintln!("[assemble] partitioned {ct} rows in {:.1}s", t.elapsed().as_secs_f32());
            }
            Ok(())
        })?;

    for w in writers {
        w.into_inner().unwrap().flush()?;
    }
    ensure!(selected["total_rows"] == done.into_inner());

    let jsonl_path = format!("{WORK}/{OUT_NAME}.jsonl");
    let u16_path = format!("{WORK}/{OUT_NAME}.u16");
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
                let b = fs::read(bucket_path(i))?;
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
        eprintln!(
            "[assemble] merged {count} rows {tokens} tokens in {:.1}s",
            t.elapsed().as_secs_f32()
        );
    }
    text_out.flush()?;
    raw_out.flush()?;
    ensure!(selected["total_tokens"] == tokens && selected["total_rows"] == count);

    // Clean temporary shuffle buckets immediately to save disk space
    let _ = fs::remove_dir_all(format!("{WORK}/shuffle"));

    let meta = json!({
        "name": OUT_NAME,
        "total_tokens": tokens,
        "total_rows": count,
        "jsonl_path": jsonl_path,
        "u16_path": u16_path,
        "jsonl_sha256": format!("{:x}", h_jsonl.finalize()),
        "u16_sha256": format!("{:x}", h_u16.finalize()),
        "seconds": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/assembly.json"), serde_json::to_vec_pretty(&meta)?)?;
    eprintln!("[assemble] COMPLETE: {meta}");
    Ok(())
}

pub(crate) fn audit() -> Result<()> {
    let m: Value = serde_json::from_reader(File::open(format!("{WORK}/assembly.json"))?)?;
    let t = Instant::now();
    let ho = load_holdouts()?;
    let id = IdentityFilter::new();
    let exact_prior = prior::ExactPrior::load()?;

    let mut input = BufReader::with_capacity(4 << 20, File::open(format!("{WORK}/{OUT_NAME}.jsonl"))?);
    let mut bin = BufReader::with_capacity(4 << 20, File::open(format!("{WORK}/{OUT_NAME}.u16"))?);
    let mut text_sha = Sha256::new();
    let mut raw_sha = Sha256::new();
    let mut rows = 0usize;
    let mut tokens = 0usize;
    let mut seen: HashSet<u128> = HashSet::new();
    let mut stats: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut review = BufWriter::new(File::create(format!("{WORK}/review_input.jsonl"))?);
    let mut flags: Vec<Value> = Vec::new();
    let mut buf = Vec::new();
    let mut ranges = Vec::new();
    let mut raw = Vec::new();
    let mut prev_key = 0u128;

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
                let uid = hash(s.as_bytes());
                ensure!(v["text_id"] == format!("{uid:032x}"));
                let prior_hit = exact_prior.contains(uid);
                let external = id.is_contaminated(s, false) || forbidden(s);
                let overlap = ho.is_contaminated(s, None);
                let special = has_special_token_or_corrupt(s);
                let oracle = (rows + i) % 1024 == 0;
                let ids = encode(s, oracle);
                ensure!(
                    v["token_count"] == ids.len()
                        && ids.len() <= 16384
                        && ids[1..ids.len() - 1].iter().all(|&x| (36..24576).contains(&x))
                );
                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&SEED.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let k = hash(&hash(&seed).to_be_bytes());
                let lane = v["component_id"].as_str().unwrap_or("unknown").to_string();
                let source = v["source"].as_str().unwrap_or("unknown").to_string();
                let lang = v["language"].as_str().unwrap_or("unknown").to_string();
                let binary: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                Ok((k, uid, prior_hit, external, overlap, special, oracle, lane, source, lang, binary))
            })
            .collect::<Result<Vec<_>>>()?;

        let bytes: usize = check.iter().map(|x| x.10.len()).sum();
        raw.resize(bytes, 0);
        bin.read_exact(&mut raw)?;
        let mut pos = 0usize;
        for (i, (k, uid, prior_hit, external, overlap, special, oracle, lane, source, lang, binary)) in
            check.into_iter().enumerate()
        {
            ensure!(k > prev_key, "shuffle key out of order at row {rows}");
            ensure!(seen.insert(uid), "duplicate text_id at row {rows}");
            prev_key = k;
            let n = binary.len() / 2;
            ensure!(raw[pos..pos + binary.len()] == binary, "token mismatch at row {rows}");
            pos += binary.len();

            let mut bump = |name: String| {
                let entry = stats.entry(name).or_default();
                entry[0] += 1;
                entry[1] += n;
            };
            bump(format!("lane:{lane}"));
            bump(format!("source:{source}"));
            bump(format!("lang:{lang}"));
            let lb = if n <= 4096 { "0k-4k" } else if n <= 8192 { "4k-8k" } else if n <= 12288 { "8k-12k" } else { "12k-16k" };
            bump(format!("len:{lb}"));
            if oracle {
                bump("standard_tokenizer_parity".into());
            }
            if prior_hit || external || special || overlap {
                flags.push(json!({
                    "row": rows,
                    "text_id": format!("{uid:032x}"),
                    "prior_hit": prior_hit,
                    "external": external,
                    "special": special,
                    "holdout": overlap,
                }));
            }
            if oracle || prior_hit || external || overlap || special {
                let (a, b) = ranges[i];
                let v: Value = serde_json::from_slice(&buf[a..b])?;
                writeln!(review, "{}", json!({"text_id": v["text_id"], "response": v["text"]}))?;
            }
            rows += 1;
            tokens += n;
        }
        text_sha.update(&buf);
        raw_sha.update(&raw);
        if rows % 131_072 == 0 {
            eprintln!("[audit] {rows} rows {tokens} tokens {:.1}s", t.elapsed().as_secs_f32());
        }
    }
    review.flush()?;
    ensure!(
        bin.read(&mut [0u8; 1])? == 0
            && m["total_tokens"] == tokens
            && m["total_rows"] == rows
    );
    ensure!(
        m["u16_sha256"] == format!("{:x}", raw_sha.finalize())
            && m["jsonl_sha256"] == format!("{:x}", text_sha.finalize())
    );

    let report = json!({
        "rows": rows,
        "tokens": tokens,
        "unique_text_ids": seen.len(),
        "holdout_controls": ho.holdout_count,
        "flags": flags,
        "identity_hits": id.keyword_hit_report(),
        "stats": stats,
        "seconds": t.elapsed().as_secs_f64(),
        "tokenizer_sha256": sha256_file(Path::new(TOKENIZER_PATH))?,
    });
    fs::write(format!("{WORK}/audit.json"), serde_json::to_vec_pretty(&report)?)?;
    eprintln!(
        "[audit] COMPLETE: rows={rows} tokens={tokens} flags={} in {:.1}s",
        flags.len(),
        t.elapsed().as_secs_f64()
    );
    ensure!(flags.is_empty(), "Audit failed with {} flags", flags.len());
    Ok(())
}

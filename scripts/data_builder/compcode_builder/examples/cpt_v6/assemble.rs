//! 96-bucket out-of-core global shuffle (`assemble <v6|v7>`) and full row-by-row parallel
//! integrity + holdout + conciseness style audit (`audit <v6|v7>`).

use super::*;
use std::sync::Mutex;

const BUCKETS: usize = 96;

fn bucket_path(stage: &str, i: usize) -> String {
    format!("{WORK}/shuffle_{stage}/{i:03}")
}

pub(crate) fn assemble(stage: &str) -> Result<()> {
    let (out_name, _) = stage_out_name(stage)?;
    let t = Instant::now();
    let parts: Vec<(String, String, usize, String)> =
        serde_json::from_reader(File::open(format!("{WORK}/parts_{stage}.json"))?)?;
    let selected: Value =
        serde_json::from_reader(File::open(format!("{WORK}/selection_{stage}.json"))?)?;

    let mut rows: Vec<Vec<(usize, u128, u128)>> = vec![Vec::new(); parts.len()];
    for l in BufReader::with_capacity(2 << 20, File::open(format!("{WORK}/selected_{stage}.tsv"))?).lines() {
        let l = l?;
        let v: Vec<&str> = l.split('\t').collect();
        rows[v[0].parse::<usize>()?].push((
            v[1].parse::<usize>()?,
            u128::from_str_radix(v[2], 16)?,
            u128::from_str_radix(v[3], 16)?,
        ));
    }

    fs::create_dir_all(format!("{WORK}/shuffle_{stage}"))?;
    let writers: Vec<Mutex<BufWriter<File>>> = (0..BUCKETS)
        .map(|i| {
            Ok(Mutex::new(BufWriter::with_capacity(
                1 << 20,
                File::create(bucket_path(stage, i))?,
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
            if ct / 200_000 != (ct - j) / 200_000 {
                eprintln!("[assemble:{stage}] partitioned {ct} rows in {:.1}s", t.elapsed().as_secs_f32());
            }
            Ok(())
        })?;

    for w in writers {
        w.into_inner().unwrap().flush()?;
    }
    ensure!(selected["total_rows"] == done.into_inner());

    let jsonl_path = format!("{WORK}/{out_name}.jsonl");
    let u16_path = format!("{WORK}/{out_name}.u16");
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
                let b = fs::read(bucket_path(stage, i))?;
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
            "[assemble:{stage}] merged {count} rows {tokens} tokens in {:.1}s",
            t.elapsed().as_secs_f32()
        );
    }
    text_out.flush()?;
    raw_out.flush()?;
    ensure!(selected["total_tokens"] == tokens && selected["total_rows"] == count);

    let _ = fs::remove_dir_all(format!("{WORK}/shuffle_{stage}"));

    let meta = json!({
        "stage": stage,
        "name": out_name,
        "total_tokens": tokens,
        "total_rows": count,
        "jsonl_path": jsonl_path,
        "u16_path": u16_path,
        "jsonl_sha256": format!("{:x}", h_jsonl.finalize()),
        "u16_sha256": format!("{:x}", h_u16.finalize()),
        "seconds": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/assembly_{stage}.json"), serde_json::to_vec_pretty(&meta)?)?;
    eprintln!("[assemble:{stage}] COMPLETE: {meta}");
    Ok(())
}

pub(crate) fn audit(stage: &str) -> Result<()> {
    let (out_name, seed_val) = stage_out_name(stage)?;
    let m: Value = serde_json::from_reader(File::open(format!("{WORK}/assembly_{stage}.json"))?)?;
    let t = Instant::now();
    let ho = load_holdouts()?;
    let id = IdentityFilter::new();
    let exact_prior = prior::ExactPrior::load()?;

    let mut input = BufReader::with_capacity(4 << 20, File::open(format!("{WORK}/{out_name}.jsonl"))?);
    let mut bin = BufReader::with_capacity(4 << 20, File::open(format!("{WORK}/{out_name}.u16"))?);
    let mut text_sha = Sha256::new();
    let mut raw_sha = Sha256::new();
    let mut rows = 0usize;
    let mut tokens = 0usize;
    let mut seen: HashSet<u128> = HashSet::new();
    let mut stats: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut flags: Vec<Value> = Vec::new();
    let mut style = BTreeMap::<&'static str, usize>::new();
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
                let oracle = (rows + i) % 2048 == 0;
                let ids = encode(s, oracle);
                ensure!(
                    v["token_count"] == ids.len()
                        && ids.len() <= 16384
                        && ids[1..ids.len() - 1].iter().all(|&x| (36..24576).contains(&x))
                );
                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&seed_val.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let k = hash(&hash(&seed).to_be_bytes());
                let lane = v["component_id"].as_str().unwrap_or("unknown").to_string();
                let is_py = is_py_ast_lane(&lane);
                let gdoc = is_py && has_google_docstring(s);
                let draise = is_py && has_defensive_raise(s);
                let tfirst = is_py && is_assert_before_def(s);
                let fence = is_py && s.contains("```");
                let cjk = has_cjk(s);
                let imp3p = is_py && has_third_party_py_import(s);
                let has_comment = is_py && s.contains('#');
                let binary: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                Ok((k, uid, prior_hit, external, overlap, special, lane, is_py, gdoc, draise, tfirst, fence, cjk, imp3p, has_comment, binary))
            })
            .collect::<Result<Vec<_>>>()?;

        let bytes: usize = check.iter().map(|x| x.15.len()).sum();
        raw.resize(bytes, 0);
        bin.read_exact(&mut raw)?;
        let mut pos = 0usize;
        for (k, uid, prior_hit, external, overlap, special, lane, is_py, gdoc, draise, tfirst, fence, cjk, imp3p, has_comment, binary) in check {
            ensure!(k > prev_key, "shuffle key out of order at row {rows}");
            ensure!(seen.insert(uid), "duplicate text_id at row {rows}");
            prev_key = k;
            let n = binary.len() / 2;
            ensure!(raw[pos..pos + binary.len()] == binary, "token mismatch at row {rows}");
            pos += binary.len();

            let e = stats.entry(lane).or_default();
            e[0] += 1;
            e[1] += n;
            if n > 4096 {
                let le = stats.entry("bucket:4k_16k".into()).or_default();
                le[0] += 1;
                le[1] += n;
            }
            if is_py {
                *style.entry("py_rows").or_insert(0) += 1;
                if gdoc { *style.entry("py_google_doc").or_insert(0) += 1; }
                if draise { *style.entry("py_defensive_raise").or_insert(0) += 1; }
                if tfirst { *style.entry("py_test_first").or_insert(0) += 1; }
                if fence { *style.entry("py_fence").or_insert(0) += 1; }
                if cjk { *style.entry("py_cjk").or_insert(0) += 1; }
                if imp3p { *style.entry("py_third_party_import").or_insert(0) += 1; }
                if has_comment { *style.entry("py_inline_comment").or_insert(0) += 1; }
            }
            if prior_hit || external || overlap || special || tfirst || fence || cjk || imp3p || draise {
                flags.push(json!({
                    "row": rows,
                    "prior_hit": prior_hit,
                    "external": external,
                    "overlap": overlap,
                    "special": special,
                    "test_first": tfirst,
                    "fence": fence,
                    "cjk": cjk,
                    "third_party_import": imp3p,
                    "defensive_raise": draise,
                }));
            }
            rows += 1;
            tokens += n;
        }
        text_sha.update(&buf);
        raw_sha.update(&raw);
        if rows % 500_000 < 8192 {
            eprintln!("[audit:{stage}] checked {rows} rows ({:.2}B tok) in {:.1}s", tokens as f64 / 1e9, t.elapsed().as_secs_f32());
        }
    }

    ensure!(bin.read(&mut [0u8; 1])? == 0, "trailing bytes in .u16");
    let got_jsonl_sha = format!("{:x}", text_sha.finalize());
    let got_u16_sha = format!("{:x}", raw_sha.finalize());
    ensure!(got_jsonl_sha == m["jsonl_sha256"].as_str().unwrap());
    ensure!(got_u16_sha == m["u16_sha256"].as_str().unwrap());
    ensure!(rows == m["total_rows"].as_u64().unwrap() as usize);
    ensure!(tokens == m["total_tokens"].as_u64().unwrap() as usize);

    let report = json!({
        "stage": stage,
        "name": out_name,
        "rows": rows,
        "tokens": tokens,
        "flags": flags.len(),
        "flag_samples": flags.iter().take(20).collect::<Vec<_>>(),
        "style_telemetry": style,
        "stats": stats,
        "jsonl_sha256": got_jsonl_sha,
        "u16_sha256": got_u16_sha,
        "elapsed_s": t.elapsed().as_secs_f64(),
    });
    fs::write(format!("{WORK}/audit_{stage}.json"), serde_json::to_vec_pretty(&report)?)?;
    eprintln!("[audit:{stage}] COMPLETE in {:.1}s: rows={rows} tokens={tokens} flags={} style={style:?}", t.elapsed().as_secs_f64(), flags.len());
    ensure!(flags.is_empty(), "AUDIT FAILED: {} flags found!", flags.len());
    Ok(())
}

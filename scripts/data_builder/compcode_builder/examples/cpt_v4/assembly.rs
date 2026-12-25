use super::*;
use std::io::Read;
use std::sync::Mutex;
const BUCKETS: usize = 96;
fn out_name() -> String {
    std::env::var("CPT_V4_NAME").unwrap_or_else(|_| "pretrain_v3_cpt_v4_algo_clean".to_string())
}
type Part = (String, String, String, usize, String);
fn provenance(tag: &str) -> (&'static str, &'static str, &'static str) {
    match tag {
        "xcplus" => (
            "IIGroup/X-Coder-SFT-376k",
            "06a0ef70fd7ce864b28ca059a1d92246df26613c",
            "MIT",
        ),
        "ud" | "ud_cpp" | "ud_math" | "short" => (
            "openbmb/UltraData-SFT-2605",
            "affda6aca75e7cff78e73f93ad08d4c3b01f097c",
            "Apache-2.0",
        ),
        "am" => (
            "a-m-team/AM-Thinking-v1-Distilled",
            "186b575b5cc2113f8ba81d4f4ac9ae2494633829",
            "unspecified",
        ),
        "rstar" => (
            "microsoft/rStar-Coder",
            "3a7a0a0636ec96e3c1ec42ebe79ade467caa040d",
            "CC-BY-4.0",
        ),
        "inf" => (
            "nvidia/Nemotron-Competitive-Programming-v1",
            "d6e7c6b404ed5db6e1104b41d0f80a0c7dad7bf8",
            "CC-BY-4.0",
        ),
        "cascade" => (
            "nvidia/Nemotron-Cascade-SFT-Stage-2",
            "54cfa23ba28c9d94aeae15142e73bde6f8d14d8b",
            "CC-BY-4.0",
        ),
        "oci" => ("nvidia/OpenCodeInstruct", "main", "CC-BY-4.0"),
        "codeio" => ("hkust-nlp/CodeIO-PyEdu-Reasoning", "main", "Apache-2.0"),
        "synth2" => ("PrimeIntellect/SYNTHETIC-2-SFT-verified", "main", "Apache-2.0"),
        "cf_cots" => ("open-r1/codeforces-cots", "main", "CC-BY-4.0"),
        _ => panic!("unknown source {tag}"),
    }
}
fn path(i: usize) -> String {
    format!("{WORK}/shuffle/{i:03}")
}
fn sha(path: &str) -> Result<String> {
    let mut f = File::open(path)?;
    let mut b = vec![0; 2 << 20];
    let mut h = Sha256::new();
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
pub fn assemble() -> Result<()> {
    let t = Instant::now();
    let parts: Vec<Part> = serde_json::from_reader(File::open(format!("{WORK}/parts.json"))?)?;
    let selected: Value = serde_json::from_reader(File::open(format!("{WORK}/selection.json"))?)?;
    let mut rows = vec![vec![]; parts.len()];
    for l in BufReader::new(File::open(format!("{WORK}/selected.tsv"))?).lines() {
        let l = l?;
        let v: Vec<_> = l.split('\t').collect();
        rows[v[0].parse::<usize>()?].push((
            v[1].parse::<usize>()?,
            u128::from_str_radix(v[2], 16)?,
            u128::from_str_radix(v[3], 16)?,
        ));
    }
    fs::create_dir_all(format!("{WORK}/shuffle"))?;
    let writers = (0..BUCKETS)
        .map(|i| {
            Ok(Mutex::new(BufWriter::with_capacity(
                1 << 20,
                File::create(path(i))?,
            )))
        })
        .collect::<Result<Vec<_>>>()?;
    let done = AtomicUsize::new(0);
    parts.par_iter().zip(&rows).try_for_each(|((tag,lane,prefix,_,src),want)|->Result<()>{
        if want.is_empty(){return Ok(())}
        let mut pool=BufReader::with_capacity(1<<20,File::open(format!("{prefix}.pool"))?);
        let raw=fs::read(format!("{prefix}.u16"))?;
        let mut j=0;let mut line=vec![];
        for (i,idx) in BufReader::new(File::open(format!("{prefix}.valid"))?).lines().enumerate(){
            use std::io::Seek;
            let idx=idx?;
            if i!=want[j].0{continue}
            let (_,k,uid)=want[j];
            let f:Vec<_>=idx.split('\t').collect();
            let len:usize=f[1].parse()?;let pos:u64=f[0].parse()?;
            let nt:usize=f[11].parse()?;let tok:usize=f[10].parse()?;
            ensure!(uid==u128::from_str_radix(f[12],16)?);
            let here=pool.stream_position()?;
            if here!=pos{pool.seek_relative(pos as i64-here as i64)?;}
            line.resize(len,0);pool.read_exact(&mut line)?;
            let v:Value=serde_json::from_slice(&line)?;
            let st=|k:&str|v[k].as_str().unwrap_or("");
            let mut shard=src.replace('\\',"/");
            let (text,source,rev,lic,source_id,lang,origin)=if matches!(tag.as_str(), "lessons" | "lessons_extra"){
                shard=st("upstream_shard").to_string();
                (st("text").to_owned(),st("source"),st("source_revision"),st("license"),st("source_id").to_string(),st("language"),st("component_id"))
            }else{
                let (source,rev,lic)=provenance(tag);
                let analysis=if f[9]=="0"{""}else{st("r")};
                let sid=if !st("id").is_empty(){st("id").to_string()}else{format!("{}@{}",shard.rsplit('/').next().unwrap(),v["offset"])};
                if tag=="xcplus"{shard=format!("data/{}.parquet",sid.split('/').next().unwrap());}
                if tag=="inf"{shard=if shard.contains("part01_"){"data/infinibyte.part_01.jsonl"}else{"data/infinibyte.part_00.jsonl"}.to_owned();}
                let lang_tag = match tag.as_str() {
                    "ud_cpp" => "cpp",
                    "ud_math" => "en",
                    _ => "py",
                };
                (format_doc(st("q"),analysis,st("a")),source,rev,lic,sid,lang_tag,st("src"))
            };
            if cfg!(feature="ultracode"){ensure!(source=="openbmb/UltraData-Code:ultradata_l3" && f[9]=="0");}
            ensure!(hash(text.as_bytes())==uid && !source.is_empty());
            let bin=&raw[2*tok..2*(tok+nt)];
            ensure!(bin.starts_with(&[1,0])&&bin.ends_with(&[2,0]));
            let dom = match tag.as_str() {
                "lessons" => "algorithm_foundations",
                "lessons_extra" => if lane == "algo_comp" { "competitive_algo" } else if lane == "math_proof" { "math_proof" } else { "algorithm_foundations_l2" },
                "ud_cpp" => "worked_cpp",
                "codeio" => "execution_trace",
                "ud_math" => "math_reasoning",
                _ => "worked_python",
            };
            let record=json!({"text":text,"token_count":nt,"text_id":f[12],"source":source,"source_revision":rev,"license":lic,"source_id":source_id,"upstream_shard":shard,"upstream_component":origin,"stage":"cpt_v4","language":lang,"domain":dom,"component_id":lane,"algorithm_hint":f[5],"problem_group":f[2],"analysis_bytes":f[9].parse::<usize>()?});
            let mut bytes=serde_json::to_vec(&record)?;bytes.push(10);
            let mut out=writers[((k>>96) as usize*BUCKETS)>>32].lock().unwrap();
            out.write_all(&k.to_be_bytes())?;out.write_all(&(bytes.len() as u32).to_le_bytes())?;out.write_all(&(bin.len() as u32).to_le_bytes())?;
            out.write_all(&bytes)?;out.write_all(bin)?;
            drop(out);j+=1;if j==want.len(){break}
        }
        ensure!(j==want.len());
        let ct=done.fetch_add(j,Ordering::Relaxed)+j;
        if ct/100000!=(ct-j)/100000{eprintln!("partition {ct} {:.1}s",t.elapsed().as_secs_f32())}
        Ok(())
    })?;
    for w in writers {
        w.into_inner().unwrap().flush()?
    }
    ensure!(selected["total_rows"] == done.into_inner());
    let name = out_name();
    let mut text =
        BufWriter::with_capacity(4 << 20, File::create_new(format!("{WORK}/{name}.jsonl"))?);
    let mut raw =
        BufWriter::with_capacity(4 << 20, File::create_new(format!("{WORK}/{name}.u16"))?);
    let mut h1 = Sha256::new();
    let mut h2 = Sha256::new();
    let mut tokens = 0;
    let mut count = 0;
    let mut prev = 0;
    for base in (0..BUCKETS).step_by(8) {
        let runs = (base..base + 8)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let b = fs::read(path(i))?;
                let mut spans = vec![];
                let mut pos = 0;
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
                ensure!(k > prev);
                prev = k;
                text.write_all(&b[p..q])?;
                raw.write_all(&b[q..r])?;
                h1.update(&b[p..q]);
                h2.update(&b[q..r]);
                tokens += (r - q) / 2;
                count += 1;
            }
        }
        eprintln!(
            "ordered {count} rows {tokens} tokens {:.1}s",
            t.elapsed().as_secs_f32()
        );
    }
    text.flush()?;
    raw.flush()?;
    ensure!(selected["total_tokens"] == tokens && selected["total_rows"] == count);
    fs::write(
        format!("{WORK}/assembly.json"),
        serde_json::to_vec_pretty(
            &json!({"total_tokens":tokens,"total_rows":count,"jsonl_sha256":format!("{:x}",h1.finalize()),"u16_sha256":format!("{:x}",h2.finalize()),"seconds":t.elapsed().as_secs_f64()}),
        )?,
    )?;
    Ok(())
}

pub fn audit() -> Result<()> {
    let name = out_name();
    let m: Value = serde_json::from_reader(File::open(format!("{WORK}/assembly.json"))?)?;
    let t = Instant::now();
    let ho = load_holdouts()?;
    let id = v3::quality::IdentityFilter::new();
    let mut input = BufReader::with_capacity(4 << 20, File::open(format!("{WORK}/{name}.jsonl"))?);
    let mut bin = BufReader::with_capacity(4 << 20, File::open(format!("{WORK}/{name}.u16"))?);
    let mut text_sha = Sha256::new();
    let mut raw_sha = Sha256::new();
    let mut rows = 0usize;
    let mut tokens = 0usize;
    let mut seen = HashSet::new();
    let mut stats = BTreeMap::<String, [usize; 2]>::new();
    let mut review = BufWriter::new(File::create(format!("{WORK}/review_input.jsonl"))?);
    let mut flags = vec![];
    let mut buf = vec![];
    let mut ranges = Vec::new();
    let mut raw = vec![];
    let mut prev_key = 0;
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
                let external = id.is_contaminated(s, false) || forbidden(s);
                let overlap = ho.is_contaminated_assistant(s);
                let special = v3::quality::has_special_token_or_corrupt(s);
                let oracle = (rows + i) % 1024 == 0;
                let ids = encode(s, oracle);
                ensure!(
                    v["token_count"] == ids.len()
                        && ids.len() <= 16384
                        && ids[1..ids.len() - 1]
                            .iter()
                            .all(|&x| (36..24576).contains(&x))
                );
                let mut seed = [0u8; 24];
                seed[..8].copy_from_slice(&20261223u64.to_le_bytes());
                seed[8..].copy_from_slice(&uid.to_le_bytes());
                let k = hash(&hash(&seed).to_be_bytes());
                let source = v["source"].as_str().unwrap().to_string();
                let lang = v["language"].as_str().unwrap().to_string();
                let work = v["domain"] == "worked_python";
                let direct = work && v["analysis_bytes"] == 0;
                let verified = work
                    && v["component_id"] == "xcplus"
                    && v["source_id"].as_str().unwrap().starts_with("verified_90k");
                let binary: Vec<u8> = ids.into_iter().flat_map(u16::to_le_bytes).collect();
                Ok((
                    k, uid, external, overlap, special, oracle, source, lang, work, direct,
                    verified, binary,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = check.iter().map(|x| x.11.len()).sum();
        raw.resize(bytes, 0);
        bin.read_exact(&mut raw)?;
        let mut pos = 0;
        for (
            i,
            (
                k,
                uid,
                external,
                overlap,
                special,
                oracle,
                source,
                lang,
                work,
                direct,
                verified,
                binary,
            ),
        ) in check.into_iter().enumerate()
        {
            ensure!(k > prev_key && seen.insert(uid));
            prev_key = k;
            let n = binary.len() / 2;
            ensure!(
                raw[pos..pos + binary.len()] == binary,
                "token mismatch at {rows}"
            );
            pos += binary.len();
            let mut bump = |name: String| {
                let entry = stats.entry(name).or_default();
                entry[0] += 1;
                entry[1] += n;
            };
            bump(format!("source:{source}"));
            bump(format!("lang:{lang}"));
            if work {
                bump("worked_python".into())
            }
            if direct {
                bump("direct".into())
            }
            if verified {
                bump("xc_verified_split".into())
            }
            if oracle {
                bump("standard_tokenizer_parity".into())
            }
            if external || special || overlap {
                flags.push(json!({"row":rows,"text_id":format!("{uid:032x}"),"external":external,"special":special,"holdout":overlap}));
            }
            if oracle || external || overlap || special {
                let (a, b) = ranges[i];
                let v: Value = serde_json::from_slice(&buf[a..b])?;
                writeln!(
                    review,
                    "{}",
                    json!({"text_id":v["text_id"],"response":v["text"]})
                )?;
            }
            rows += 1;
            tokens += n;
        }
        text_sha.update(&buf);
        raw_sha.update(&raw);
        if rows % 131072 == 0 {
            eprintln!(
                "{rows} rows {tokens} tokens {:.1}s",
                t.elapsed().as_secs_f32()
            )
        }
    }
    review.flush()?;
    ensure!(
        bin.read(&mut [0u8; 1])? == 0 && m["total_tokens"] == tokens && m["total_rows"] == rows
    );
    ensure!(
        m["u16_sha256"] == format!("{:x}", raw_sha.finalize())
            && m["jsonl_sha256"] == format!("{:x}", text_sha.finalize())
    );
    fs::write(
        format!("{WORK}/audit.json"),
        serde_json::to_vec_pretty(
            &json!({"rows":rows,"tokens":tokens,"unique_text_ids":seen.len(),"holdout_controls":ho.holdout_count,"flags":flags,"identity_hits":id.keyword_hit_report(),"stats":stats,"seconds":t.elapsed().as_secs_f64(),"tokenizer_sha256":sha("model_v3/tokenizer.json")?}),
        )?,
    )?;
    eprintln!("audited {rows} rows {tokens} tokens {} flags", flags.len());
    ensure!(flags.is_empty());
    Ok(())
}

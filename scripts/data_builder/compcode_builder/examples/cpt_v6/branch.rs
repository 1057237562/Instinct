//! CPT v6 m10 branch. Keep source test metadata out of the trainer's text field.
use super::*;
use arrow_array::{Array, Float64Array, StringArray, StructArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
const TMP: &str = "tmp/cpt_m10";
const BASE: &str =
    "dataset/v3_wsd_50b/cpt_v6_l3cot_v2/pretrain_v3_cpt_v6_l3cot_v2_500m_clean.jsonl";
const V5: &str = "dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.jsonl";
const CK: &str = "out/cpt_v6_l3cot_v2_milestones/pretrain_v3_cpt_v6_l3cot_v2_m10_step3000_1536";
const HO: &str = "dataset/v3_wsd_50b/cpt_v4/holdouts.jsonl";

fn sha(p: &str) -> Result<String> {
    let mut h = Sha256::new();
    std::io::copy(
        &mut BufReader::with_capacity(1 << 20, File::open(p)?),
        &mut h,
    )?;
    Ok(format!("{:x}", h.finalize()))
}
fn get<'a>(array: &'a dyn Array, i: usize) -> &'a str {
    if array.is_null(i) {
        return "";
    }
    array
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .value(i)
}
fn extract_part(part: usize, start: Instant) -> Result<Value> {
    let path = format!("{WORK}/raw/kodcode_v1/train-{part:05}-of-00015.parquet");
    let mut out = BufWriter::new(File::create(format!("{TMP}/{part:02}.raw"))?);
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?.build()?;
    let mut rows = 0;
    for b in reader {
        let b = b?;
        let col = |key| b.column_by_name(key).unwrap().as_ref();
        let trials = col("trials")
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let sim = col("benchmark_similarity")
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for i in 0..b.num_rows() {
            let s = |key| get(col(key), i);
            let trial = s("chosen_trial");
            let tr = trials
                .column_by_name(trial)
                .and_then(|a| a.as_any().downcast_ref::<StructArray>());
            let field = |k| {
                tr.and_then(|a| a.column_by_name(k))
                    .map(|a| get(a.as_ref(), i))
                    .unwrap_or("")
            };
            let row = json!({
                "id":s("question_id"), "q":s("question"), "sol":s("solution"), "test":s("test"),
                "reason":s("filter_reason"), "style":s("style"), "subset":s("subset"),
                "trial":trial, "result":field("test_result"),
                "similarity": if sim.is_null(i){None}else{Some(sim.value(i))}
            });
            serde_json::to_writer(&mut out, &row)?;
            out.write_all(b"\n")?;
            rows += 1;
        }
    }
    out.flush()?;
    eprintln!("{part}: {rows} in {:.2}s", start.elapsed().as_secs_f32());
    Ok(json!({"path":path,"sha256":sha(&path)?,"rows":rows}))
}

pub(super) fn source() -> Result<()> {
    fs::create_dir_all(TMP)?;
    let start = Instant::now();
    let extra = vec![
        format!("{CK}.pth"),
        format!("{CK}.npz"),
        format!("{CK}.json"),
        BASE.into(),
        V5.into(),
        HO.into(),
        prior::near_path(),
        prior::history_path(),
        V4_INDEX.into(),
    ];
    let (files, shards) = rayon::join(
        || {
            extra
                .par_iter()
                .map(|p| Ok((p, sha(p)?)))
                .collect::<Result<BTreeMap<_, _>>>()
        },
        || {
            (0..15)
                .into_par_iter()
                .map(|part| -> Result<_> { extract_part(part, start) })
                .collect::<Result<Vec<_>>>()
        },
    );
    let data = json!({"inputs":files?,"shards":shards?});
    fs::write(
        format!("{TMP}/inputs.json"),
        serde_json::to_vec_pretty(&data)?,
    )?;
    Ok(())
}

const OUT: &str = "dataset/v3_wsd_50b/cpt_m10";
const V4_INDEX: &str = "dataset/v3_wsd_50b/cpt_v5/prior_v1_to_v4_fp128.bin";
const TARGET: usize = 3000 * 16383 + 1;
const SEED: u128 = 20261226;

fn key(id: u128, domain: u128) -> u128 {
    hash(&(id ^ (domain << 64) ^ SEED).to_le_bytes())
}

fn scan<T: Send>(path: &str, f: impl Fn(Value) -> Result<T> + Sync) -> Result<Vec<T>> {
    let size = fs::metadata(path)?.len();
    let chunk = 32 << 20;
    let parts = (0..size.div_ceil(chunk))
        .into_par_iter()
        .map(|i| -> Result<Vec<T>> {
            let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
            let mut pos = i * chunk;
            if pos > 0 {
                file.seek(SeekFrom::Start(pos - 1))?;
                pos = pos - 1 + file.skip_until(b'\n')? as u64;
            }
            let mut out = vec![];
            let mut buf = Vec::new();
            while pos < size.min((i + 1) * chunk) {
                buf.clear();
                let n = file.read_until(b'\n', &mut buf)?;
                ensure!(n > 0);
                pos += n as u64;
                out.push(f(serde_json::from_slice(&buf)?)?);
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(parts.into_iter().flatten().collect())
}
fn field<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str().with_context(|| format!("missing {k}"))
}
fn text_id(v: &Value) -> Result<u128> {
    let id = hash(field(v, "text")?.as_bytes());
    ensure!(id == u128::from_str_radix(field(v, "text_id")?, 16)?);
    Ok(id)
}
fn entry(t: &str) -> &str {
    t.lines()
        .find_map(|l| l.strip_prefix("def ")?.split_once('(').map(|x| x.0.trim()))
        .unwrap_or("")
}
fn prefix(t: &str) -> bool {
    t.starts_with("\"\"\"\n")
        && t.split("\"\"\"")
            .nth(1)
            .is_some_and(|s| s.contains("\nassert "))
}
#[derive(Default)]
struct History {
    ids: HashSet<u128>,
    prompts: HashSet<u64>,
    codes: HashSet<u128>,
    names: HashSet<String>,
    base_names: HashSet<String>,
    counts: BTreeMap<String, usize>,
}
fn baseline() -> Result<History> {
    let mut h = History::default();
    for line in BufReader::new(File::open(HO)?).lines() {
        let v: Value = serde_json::from_str(&line?)?;
        if matches!(field(&v, "suite")?, "mbpp_plus" | "humaneval_plus") {
            h.names.insert(field(&v, "title")?.to_ascii_lowercase());
        }
    }
    h.names.remove("");
    let rows = scan(BASE, |v| {
        let t = field(&v, "text")?;
        let py = matches!(field(&v, "component_id")?, "l3_py" | "cp_py");
        let code = py.then(|| extract_python_slice(t)).flatten();
        Ok((
            text_id(&v)?,
            prompt_key(t),
            code.as_deref().map(norm_code),
            v["token_count"].as_u64().unwrap() as usize,
            py,
            prefix(t),
            t.contains(">>> "),
            t.contains("..."),
            t.contains("raise "),
            t.contains("Args:"),
            t.contains("\nassert "),
            names(t),
        ))
    })?;
    let mut n = 0;
    for (id, p, c, nt, py, example, doc, dots, raise, args, asserts, defs) in rows {
        h.base_names.extend(defs);
        ensure!(h.ids.insert(id));
        h.prompts.insert(p);
        if let Some(k) = c {
            h.codes.insert(k);
        }
        if n < TARGET {
            for (label, x) in [
                ("rows", 1),
                ("python", py as usize),
                ("py_tokens", if py { nt } else { 0 }),
                ("example", (py && example) as usize),
                ("doctest_marker", (py && doc) as usize),
                ("ellipsis", (py && dots) as usize),
                ("raise_substring", (py && raise) as usize),
                ("args", (py && args) as usize),
                ("assert_line", (py && asserts) as usize),
            ] {
                *h.counts.entry(label.into()).or_default() += x;
            }
        }
        n += nt;
    }
    ensure!(n == 500_000_000 && h.ids.len() == 306538);
    eprintln!("m10 prefix {:?}", h.counts);
    Ok(h)
}

struct Row {
    id: u128,
    nt: usize,
    lane: String,
    v: Value,
    prompt: u64,
    code: u128,
}
type Candidate = std::result::Result<Row, &'static str>;

struct Gate {
    base: History,
    prior: prior::ExactPrior,
    near: prior::NearPrior,
    sft: (HashSet<u64>, HashSet<u128>),
    ho: V3DecontamIndex,
    identity: IdentityFilter,
}
impl Gate {
    fn candidate(&self, mut v: Value, part: Option<usize>) -> Result<Candidate> {
        let t = field(&v, "text")?;
        let lane = field(&v, "component_id")?.to_string();
        let fresh = part.is_some();
        let py = fresh || matches!(lane.as_str(), "cp_py" | "l3_py");
        let id = if fresh {
            hash(t.as_bytes())
        } else {
            text_id(&v)?
        };
        if self.base.ids.contains(&id) {
            return Ok(Err("v2_exact"));
        }
        if !fresh
            && !matches!(
                lane.as_str(),
                "l3_py"
                    | "cp_py"
                    | "ud_math_l3"
                    | "finemath4"
                    | "en_prose"
                    | "ufw_l3_qa"
                    | "ufw_l3_ms"
            )
        {
            return Ok(Err("excluded_lane"));
        }
        if self.prior.contains(id) {
            return Ok(Err("prior_exact"));
        }
        // Deterministic pre-sample to bound the size of the in-memory V5 pool.
        if !fresh && key(id, 1) % (if lane == "l3_py" { 2 } else { 4 }) != 0 {
            return Ok(Err("outside_presample"));
        }
        let nt = if fresh {
            encode(t, false).len()
        } else {
            v["token_count"].as_u64().context("bad nt")? as usize
        };
        if !(64..=16384).contains(&nt) || (fresh && nt > 640) || (lane == "l3_py" && nt > 2400) {
            return Ok(Err("length"));
        }
        if has_cjk(t) || has_special_token_or_corrupt(t) {
            return Ok(Err("script_or_special"));
        }
        if self.identity.is_contaminated(t, false) {
            return Ok(Err("identity"));
        }
        if forbidden(t) || has_chatter_or_scaffold(t) {
            return Ok(Err("scaffold"));
        }
        if py
            && (t.contains("...")
                || t.contains("raise ")
                || has_third_party_py_import(t)
                || (!fresh && is_assert_before_def(t))
                || (lane == "l3_py" && !(t.contains("Args:") && t.contains("Returns:"))))
        {
            return Ok(Err("py_style"));
        }
        let p = prompt_key(v["spec"].as_str().unwrap_or(t));
        let c = if fresh {
            norm_code(field(&v, "code")?)
        } else if py {
            extract_python_slice(t)
                .as_deref()
                .map(norm_code)
                .unwrap_or(0)
        } else {
            0
        };
        if self.base.prompts.contains(&p) || self.base.codes.contains(&c) {
            return Ok(Err("v2_prompt_code"));
        }
        if py {
            if self.sft.0.contains(&p) || self.sft.1.contains(&c) {
                return Ok(Err("sft_rlvr"));
            }
            if t.lines()
                .filter_map(|l| l.trim().strip_prefix("def "))
                .any(|l| {
                    self.base
                        .names
                        .contains(&l.split('(').next().unwrap().trim().to_ascii_lowercase())
                })
            {
                return Ok(Err("benchmark_name"));
            }
        }
        if fresh {
            ensure!(
                matches!(lane.as_str(), "example" | "doctest")
                    && v["checks"].as_u64().unwrap_or(0) >= 3
                    && v["assertions"].is_array()
            );
            if entry(t).is_empty() {
                return Ok(Err("missing_def"));
            }
            if self.near.has_code_hash(c)
                || self.near.has_prompt_key(p)
                || self.near.has_norm_text(norm_text(t))
            {
                return Ok(Err("historical_key"));
            }
            let (_, _, sk) = uniq5_and_sketch(t, &mut vec![], &mut vec![]);
            if self.near.is_near_dup(&sk, 26) {
                return Ok(Err("historical_near"));
            }
            if self.ho.is_contaminated(field(&v, "spec")?, None) {
                return Ok(Err("holdout_spec"));
            }
        }
        if self.ho.is_contaminated(t, None) {
            return Ok(Err("holdout"));
        }
        if let Some(i) = part {
            let m = v.as_object_mut().unwrap();
            m.remove("spec");
            m.remove("code");
            v["text_id"] = json!(format!("{id:032x}"));
            v["token_count"] = json!(nt);
            v["source"] = json!("KodCode/KodCode-V1");
            v["source_revision"] = json!("main");
            v["upstream_shard"] = json!(format!("train-{i:05}-of-00015.parquet"));
            v["license"] = json!("CC-BY-NC-4.0/Apache-2.0");
            v["language"] = json!("py");
            v["domain"] = json!("kodcode_verified_py");
        }
        Ok(Ok(Row {
            id,
            nt,
            lane,
            v,
            prompt: p,
            code: c,
        }))
    }
}

type Lanes = BTreeMap<String, Vec<Row>>;
fn pool(g: &Gate) -> Result<(Lanes, Value)> {
    let mut drops = BTreeMap::<String, usize>::new();
    let mut lanes = Lanes::new();
    let mut prompts = HashSet::new();
    let mut codes = HashSet::new();
    let mut sources = HashSet::new();
    let mut seen = HashSet::new();
    let mut inputs = BTreeMap::new();
    let cases: Vec<BTreeMap<String, usize>> =
        serde_json::from_reader(File::open(format!("{TMP}/cases.json"))?)?;
    let manifest: Value = serde_json::from_reader(File::open(format!("{TMP}/inputs.json"))?)?;
    ensure!(
        manifest["inputs"][V4_INDEX].is_string(),
        "run branch-source first"
    );
    ensure!(
        manifest["inputs"][format!("{CK}.pth")]
            == "7107fc9e43ba5c5d201cc4592c71964e3d193c25faefc21ac6808933cb0804fc",
        "m10 checkpoint mismatch"
    );
    ensure!(cases.len() == 15);
    let checked_sha = (0..15)
        .into_par_iter()
        .map(|i| sha(&format!("{TMP}/{i:02}.checked")))
        .collect::<Result<Vec<_>>>()?;
    let mut checked = vec![];
    for (i, counts) in cases.iter().enumerate() {
        let part = scan(&format!("{TMP}/{i:02}.checked"), |v| {
            g.candidate(v, Some(i))
        })?;
        ensure!(
            counts.values().sum::<usize>()
                == manifest["shards"][i]["rows"].as_u64().unwrap() as usize
        );
        ensure!(
            part.len() == counts.get("example").unwrap_or(&0) + counts.get("doctest").unwrap_or(&0)
        );
        checked.extend(part);
    }
    for (src, rows) in [
        ("checked", checked),
        ("v5", scan(V5, |v| g.candidate(v, None))?),
    ] {
        inputs.insert(src, rows.len());
        for item in rows {
            let reason = match item {
                Err(e) => e,
                Ok(r) => {
                    let family = field(&r.v, "source_id")?
                        .trim_end_matches("_I")
                        .trim_end_matches("_C")
                        .to_owned();
                    if seen.contains(&r.id)
                        || prompts.contains(&r.prompt)
                        || (r.code != 0 && codes.contains(&r.code))
                        || (src == "checked" && sources.contains(&family))
                    {
                        "duplicate"
                    } else {
                        seen.insert(r.id);
                        prompts.insert(r.prompt);
                        codes.insert(r.code);
                        if src == "checked" {
                            sources.insert(family);
                        }
                        lanes.entry(r.lane.clone()).or_default().push(r);
                        continue;
                    }
                }
            };
            *drops.entry(format!("{src}/{reason}")).or_default() += 1;
        }
    }
    let mut supply = BTreeMap::new();
    for (lane, rows) in &mut lanes {
        rows.par_sort_unstable_by_key(|r| key(r.id, 2));
        let nt = rows.iter().map(|r| r.nt).sum::<usize>();
        eprintln!("{lane} {} rows {nt} tokens", rows.len());
        supply.insert(lane, [rows.len(), nt]);
    }
    let audit = json!({"checked_sha256":checked_sha,"supply":supply,"inputs":inputs,"drops":drops,"source_filters":cases,"manifest":manifest,
        "identity_keyword_hits":g.identity.keyword_hit_report(),"prefix":g.base.counts,"tokenizer":TOKENIZER_SHA256,"seed":SEED});
    fs::write(
        format!("{TMP}/pool.json"),
        serde_json::to_vec_pretty(&audit)?,
    )?;
    Ok((lanes, audit))
}
pub(super) fn build() -> Result<()> {
    let g = Gate {
        base: baseline()?,
        prior: prior::ExactPrior::from_path(V4_INDEX)?,
        near: prior::NearPrior::load()?,
        sft: denoise::load_sft_rlvr_history()?,
        ho: load_holdouts()?,
        identity: IdentityFilter::new(),
    };
    let (lanes, audit) = pool(&g)?;
    publish(lanes, audit, &g)
}

fn names(t: &str) -> Vec<String> {
    t.lines()
        .filter_map(|l| {
            Some(
                l.trim()
                    .strip_prefix("def ")?
                    .split_once('(')?
                    .0
                    .trim()
                    .to_ascii_lowercase(),
            )
        })
        .collect()
}

fn reserve(out: &str, lanes: &mut Lanes, base: &History, audit: &mut Value) -> Result<()> {
    let mut held = HashSet::new();
    for split in ["dev", "test"] {
        let mut records = vec![];
        for lane in ["example", "doctest"] {
            let mut count = 0;
            for r in &lanes[lane] {
                let t = field(&r.v, "text")?;
                let name = entry(t);
                let k = name.to_ascii_lowercase();
                if names(t).len() != 1 || base.base_names.contains(&k) || !held.insert(k) {
                    continue;
                }
                let end = t
                    .match_indices("\"\"\"")
                    .nth(1)
                    .context("missing closing delimiter")?
                    .0
                    + 3;
                let shown = if lane == "example" { 1 } else { 2 };
                let tests = r.v["assertions"].as_array().unwrap();
                let mut v = r.v.clone();
                let obj = v.as_object_mut().unwrap();
                obj.remove("text");
                obj.remove("assertions");
                v["prompt"] = json!(format!("{}\n", &t[..end]));
                v["reference_completion"] =
                    json!(t[end..].strip_prefix('\n').context("bad prompt boundary")?);
                v["visible"] = json!(&tests[..shown]);
                v["hidden"] = json!(&tests[shown..]);
                v["entry_point"] = json!(name);
                records.push(v);
                count += 1;
                if count == 512 {
                    break;
                }
            }
            ensure!(count == 512);
        }
        let file = format!("{out}/{split}.jsonl");
        let mut w = BufWriter::new(File::create(&file)?);
        for v in &records {
            serde_json::to_writer(&mut w, v)?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
        audit[split] = json!({"rows":records.len(),"sha256":sha(&file)?});
    }
    for (lane, rows) in lanes {
        let before = rows.len();
        rows.retain(|r| {
            !names(r.v["text"].as_str().unwrap())
                .iter()
                .any(|n| held.contains(n))
        });
        audit["reserved_or_same_name"][lane.as_str()] = json!(before - rows.len());
        eprintln!(
            "after reservation {lane}: {} tokens",
            rows.iter().map(|r| r.nt).sum::<usize>()
        );
    }
    Ok(())
}

// Use only complete documents. Close an exact budget with a same-lane swap.
fn take(rows: &mut Vec<Row>, target: usize, exact: bool) -> Result<Vec<Row>> {
    let mut rest = target;
    let mut picked = vec![];
    while rest > 0 {
        let Some(r) = rows.last() else {
            anyhow::bail!("short by {rest} of {target} tokens")
        };
        if r.nt > rest {
            break;
        }
        rest -= r.nt;
        picked.push(rows.pop().unwrap());
    }
    if exact && rest > 0 {
        let mut sizes = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            sizes.insert(r.nt, i);
        }
        let r = picked
            .iter_mut()
            .rev()
            .find(|r| sizes.contains_key(&(r.nt + rest)))
            .context("no exact swap")?;
        std::mem::swap(&mut rows[sizes[&(r.nt + rest)]], r);
    }
    Ok(picked)
}

fn emit(out: &str, label: &str, rows: &[&Row], g: &Gate) -> Result<Value> {
    let base = format!("{out}/{label}_clean");
    let file = format!("{base}.jsonl");
    let stream = format!("{base}.u16");
    let mut w = BufWriter::new(File::create(&file)?);
    let mut raw = BufWriter::new(File::create(&stream)?);
    let mut sums = BTreeMap::<String, [usize; 2]>::new();
    let mut slices = [const { BTreeMap::<String, usize>::new() }; 5];
    let mut sources = BTreeMap::<String, usize>::new();
    let mut ids = HashSet::new();
    let mut total = 0;
    let mut checked = 0;
    let mut tests = 0;
    for batch in rows.chunks(2048) {
        let encoded = batch
            .par_iter()
            .enumerate()
            .map(|(i, r)| -> Result<_> {
                let mut v = r.v.clone();
                v.as_object_mut().unwrap().remove("assertions");
                v["stage"] = json!(format!("cpt_m10_{label}"));
                let t = field(&v, "text")?;
                ensure!(
                    text_id(&v)? == r.id && !g.prior.contains(r.id) && !g.base.ids.contains(&r.id)
                );
                ensure!(
                    !g.ho.is_contaminated(t, None)
                        && !g.identity.is_contaminated(t, false)
                        && !forbidden(t)
                );
                let tok = encode(t, i % 256 == 0);
                ensure!(
                    tok.len() == r.nt
                        && tok[0] == 1
                        && tok[r.nt - 1] == 2
                        && tok[1..r.nt - 1].iter().all(|x| (36..24576).contains(x))
                );
                let mut line = serde_json::to_vec(&v)?;
                line.push(b'\n');
                Ok((
                    line,
                    tok.into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect::<Vec<_>>(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for (r, (line, bin)) in batch.iter().zip(encoded) {
            ensure!(ids.insert(r.id));
            w.write_all(&line)?;
            raw.write_all(&bin)?;
            let x = sums.entry(r.lane.clone()).or_default();
            x[0] += 1;
            x[1] += r.nt;
            *sources
                .entry(format!(
                    "{}@{}",
                    field(&r.v, "source")?,
                    field(&r.v, "source_revision")?
                ))
                .or_default() += 1;
            if r.v["assertions"].is_array() {
                checked += 1;
                tests += r.v["checks"].as_u64().unwrap() as usize;
            }
            let end = total + r.nt;
            while total < end {
                let i = (total * 5 / TARGET).min(4);
                let next = end.min(((i + 1) * TARGET).div_ceil(5));
                *slices[i].entry(r.lane.clone()).or_default() += next - total;
                total = next;
            }
        }
    }
    w.flush()?;
    raw.flush()?;
    ensure!(total == TARGET && fs::metadata(&stream)?.len() == 2 * total as u64);
    let mut worst = 0f64;
    for slice in &slices {
        for (k, x) in &sums {
            let actual = *slice.get(k).unwrap_or(&0) as f64 / slice.values().sum::<usize>() as f64;
            worst = worst.max((actual - x[1] as f64 / TARGET as f64).abs() * 100.);
        }
    }
    ensure!(worst <= 2.0, "slice drift {worst}");
    let (json_sha, u16_sha) = rayon::join(|| sha(&file), || sha(&stream));
    Ok(
        json!({"rows":rows.len(),"tokens":total,"lanes":sums,"sources":sources,"identity_hits":0,
        "holdout_hits":0,"slices":slices,"max_dev_pp":worst,"rewritten":checked,"wasi_assertions":tests,
        "jsonl_sha256":json_sha?,"u16_sha256":u16_sha?}),
    )
}

fn publish(mut lanes: Lanes, mut audit: Value, g: &Gate) -> Result<()> {
    // Replay into scratch space so an existing training set remains immutable.
    let existing = Path::new(OUT).join("audit.json");
    let out = if existing.is_file() {
        "tmp/cpt_m10/replay"
    } else {
        OUT
    };
    fs::create_dir_all(out)?;
    reserve(out, &mut lanes, &g.base, &mut audit)?;
    let mut shared = vec![];
    for (lane, pct) in [
        ("l3_py", 45),
        ("cp_py", 5),
        ("ud_math_l3", 9),
        ("finemath4", 6),
        ("en_prose", 10),
        ("ufw_l3_qa", 5),
        ("ufw_l3_ms", 5),
    ] {
        shared.extend(take(
            lanes.get_mut(lane).context("missing background")?,
            TARGET * pct / 100,
            false,
        )?);
    }
    let common = shared.iter().map(|r| r.nt).sum::<usize>();
    let mut exercises = take(
        lanes.get_mut("example").context("example")?,
        TARGET * 9 / 100,
        false,
    )?;
    let need = TARGET - common - exercises.iter().map(|r| r.nt).sum::<usize>();
    exercises.extend(take(
        lanes.get_mut("doctest").context("doctest")?,
        need,
        true,
    )?);
    let control = take(lanes.get_mut("l3_py").unwrap(), TARGET - common, true)?;
    audit["common"] = json!({"rows":shared.len(),"tokens":common});
    for (label, extra) in [("pilot", exercises), ("control", control)] {
        let mut rows: Vec<_> = shared.iter().chain(extra.iter()).collect();
        rows.par_sort_unstable_by_key(|r| key(r.id, 3));
        audit[label] = emit(out, label, &rows, g)?;
        eprintln!("{label} {} rows, {} tokens", audit[label]["rows"], TARGET);
    }
    fs::write(
        format!("{out}/audit.json"),
        serde_json::to_vec_pretty(&audit)?,
    )?;
    if existing.is_file() && out != OUT {
        let original: Value = serde_json::from_reader(File::open(existing)?)?;
        for k in ["pilot", "control", "dev", "test", "common"] {
            ensure!(audit[k] == original[k], "replay differs for {k}");
        }
        eprintln!("Replay matches both arms and both held-out partitions");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_swap_whole_rows_and_leave_no_duplicate() {
        let mut pool: Vec<_> = [5, 7, 3, 4]
            .into_iter()
            .map(|nt| Row {
                id: nt as u128,
                nt,
                lane: "test".into(),
                v: Value::Null,
                prompt: 0,
                code: 0,
            })
            .collect();
        let selected = take(&mut pool, 9, true).unwrap();
        assert_eq!(selected.iter().map(|r| r.nt).sum::<usize>(), 9);
        let mut all: Vec<_> = pool.iter().chain(&selected).map(|r| r.nt).collect();
        all.sort();
        assert_eq!(all, [3, 4, 5, 7]);
        assert!(take(&mut pool, 100, true).is_err());
    }

    #[test]
    fn quoted_assertion_is_a_prompt_not_a_trailing_test() {
        assert!(prefix(
            "\"\"\"\nFind the total.\nassert f(1)==1\n\"\"\"\ndef f(x): return x"
        ));
        assert!(!prefix(
            "\"\"\"\nFind the total.\n\"\"\"\ndef f(x): return x\nassert f(1)==1"
        ));
        assert_eq!(names("def A(x):\n    def B(): pass"), ["a", "b"]);
    }
}

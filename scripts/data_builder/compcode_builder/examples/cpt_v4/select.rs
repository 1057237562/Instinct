use super::*;
use std::collections::HashSet;
use std::path::PathBuf;
#[cfg(feature = "ultracode")]
const TAGS: &[&str] = &["lessons"];
#[cfg(not(feature = "ultracode"))]
const TAGS: &[&str] = &[
    "xcplus",
    "ud",
    "ud_cpp",
    "am",
    "rstar",
    "cascade",
    "inf",
    "short",
    "synth2",
    "cf_cots",
    "oci",
    "codeio",
    "ud_math",
    "lessons",
    "lessons_extra",
];
const SEED: u64 = 20261223;
#[derive(Debug)]
struct Item {
    file: usize,
    row: usize,
    uid: u128,
    prompt: u64,
    code: u128,
    family: String,
    n: usize,
    deep: bool,
    score: i32,
    seen: bool,
    key: u128,
}
pub fn history() -> Result<()> {
    let mut paths = vec![];
    for tag in [
        "s1",
        "s2",
        "ud_s1",
        "ud_s2",
        "crisp_v1",
        "hard_v3",
        "best_medhard_32k",
    ] {
        paths.extend(files(&format!("dataset/instinctv3_sft_{tag}/train_jsonl"))?);
    }
    for i in 1..=3 {
        paths.push(PathBuf::from(format!(
            "dataset/instinctv3_rlvr_v{i}/code_train.jsonl"
        )))
    }
    let runs = paths
        .par_iter()
        .map(|p| -> Result<Vec<(u64, u128)>> {
            let mut rows = vec![];
            for l in BufReader::with_capacity(1 << 20, File::open(p)?).lines() {
                let v: Value = serde_json::from_str(&l?)?;
                if let Some(turns) = v["conversations"].as_array() {
                    let mut prompt = 0;
                    for m in turns {
                        let Some(s) = m["content"].as_str() else {
                            continue;
                        };
                        if m["role"] == "user" {
                            prompt = key(s)
                        }
                        if m["role"] == "assistant" && prompt != 0 {
                            let (b, _) = v3::quality::extract_fenced_blocks_with_lang(s);
                            let code = b.last().map_or(0, |(_, c)| {
                                norm(
                                    &c.trim()
                                        .lines()
                                        .map(|l| l.split('#').next().unwrap())
                                        .collect::<String>(),
                                )
                            });
                            rows.push((prompt, code));
                        }
                    }
                } else if let Some(s) = v["user_prompt"].as_str() {
                    rows.push((key(s), 0))
                }
            }
            Ok(rows)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut out = BufWriter::new(File::create(format!("{WORK}/history.bin"))?);
    let mut counts = BTreeMap::new();
    for (p, v) in paths.iter().zip(runs) {
        counts.insert(p, v.len());
        for (q, c) in v {
            out.write_all(&q.to_le_bytes())?;
            out.write_all(&c.to_le_bytes())?;
        }
    }
    out.flush()?;
    fs::write(
        format!("{WORK}/history.json"),
        serde_json::to_vec_pretty(&counts)?,
    )?;
    Ok(())
}
fn json_file(p: &str) -> Result<Value> {
    Ok(serde_json::from_reader(File::open(p)?)?)
}
pub fn run(limit: usize, target: usize) -> Result<()> {
    let t = Instant::now();
    if !PathBuf::from(format!("{WORK}/history.json")).exists() {
        history()?
    }
    let mut prompts = HashSet::new();
    let mut codes = HashSet::new();
    for w in fs::read(format!("{WORK}/history.bin"))?.chunks_exact(24) {
        prompts.insert(u64::from_le_bytes(w[..8].try_into().unwrap()));
        codes.insert(u128::from_le_bytes(w[8..].try_into().unwrap()));
    }
    eprintln!(
        "history prompts={} unique solution hashes={}",
        prompts.len(),
        codes.len()
    );
    let prior = lessons::prior()?;
    let mut parts = vec![];
    for &tag in TAGS {
        let dir = if cfg!(feature = "pruned") {
            format!("dataset/v3_wsd_50b/cpt_v4_ultracode/{tag}")
        } else {
            format!("{WORK}/{tag}")
        };
        if !PathBuf::from(format!("{dir}/valid.json")).exists() {
            continue;
        }
        let v = json_file(&format!("{dir}/valid.json"))?;
        let ast = json_file(&format!("{dir}/ast.json"))?;
        let meta = if matches!(tag, "lessons" | "lessons_extra") {
            Value::Null
        } else {
            json_file(&format!("{dir}/scan.json"))?
        };
        let mut checked = 0;
        for (i, p) in v["parts"].as_array().unwrap().iter().enumerate() {
            let prefix = format!("{dir}/{i:04}");
            let n = p["kept"].as_u64().unwrap() as usize;
            if n == 0 {
                continue;
            }
            if p["py"] != false {
                checked += n
            }
            let source = if matches!(tag, "lessons" | "lessons_extra") {
                p
            } else {
                &meta["parts"][i]
            };
            let lane = if tag == "lessons" {
                let ex: Value = serde_json::from_str(
                    &BufReader::new(File::open(format!("{prefix}.pool"))?)
                        .lines()
                        .next()
                        .unwrap()?,
                )?;
                if p["math"] == true {
                    "discrete".to_string()
                } else {
                    format!("lesson_{}", ex["language"].as_str().unwrap())
                }
            } else if tag == "lessons_extra" {
                let kind = p["kind"].as_str().unwrap_or("l2");
                if kind == "comp" {
                    "algo_comp".to_string()
                } else if kind == "math" {
                    "math_proof".to_string()
                } else {
                    let ex: Value = serde_json::from_str(
                        &BufReader::new(File::open(format!("{prefix}.pool"))?)
                            .lines()
                            .next()
                            .unwrap()?,
                    )?;
                    format!("l2_{}", ex["language"].as_str().unwrap_or("py"))
                }
            } else {
                tag.into()
            };
            parts.push((
                tag,
                lane,
                prefix,
                n,
                source["path"].as_str().unwrap().to_string(),
            ));
        }
        ensure!(ast["checked"] == checked, "incomplete checks {tag}");
    }
    let mut drops = BTreeMap::<String, usize>::new();
    let mut items = Vec::new();
    let mut totals = BTreeMap::<String, [usize; 2]>::new();
    for (file, (tag, lane, prefix, n, _)) in parts.iter().enumerate() {
        let bad: HashSet<usize> = fs::read_to_string(format!("{prefix}.bad"))?
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let repeats: HashSet<usize> = if cfg!(feature = "ultracode") {
            fs::read_to_string(format!("{prefix}.repeat"))?
                .split_whitespace()
                .map(|v| v.parse())
                .collect::<Result<_, _>>()?
        } else {
            HashSet::new()
        };
        let scores = if cfg!(feature = "pruned") {
            let part = prefix.rsplit('/').next().unwrap();
            let v = fs::read_to_string(format!("{WORK}/{part}.prune"))?
                .lines()
                .map(|x| x.parse::<i32>())
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(v.len() == *n);
            v
        } else {
            vec![]
        };
        let mut count = 0;
        for (row, line) in BufReader::new(File::open(format!("{prefix}.valid"))?)
            .lines()
            .enumerate()
        {
            count += 1;
            macro_rules! skip {
                ($reason:expr) => {{
                    *drops.entry(format!("{}:{}", lane, $reason)).or_default() += 1;
                    continue;
                }};
            }
            if bad.contains(&row) {
                skip!("compile")
            }
            if repeats.contains(&row) {
                skip!("low_uniq5_or_trace")
            }
            let line = line?;
            let f: Vec<_> = line.split('\t').collect();
            ensure!(f.len() == 13);
            let uid = u128::from_str_radix(f[12], 16)?;
            if prior.contains(&uid) {
                skip!("prior_doc")
            }
            let code = u128::from_str_radix(f[3], 16)?;
            if codes.contains(&code) {
                skip!("sft_code")
            }
            let prompt = u64::from_str_radix(f[2], 16)?;
            let seen = prompts.contains(&prompt);
            let n: usize = f[11].parse()?;
            let deep = f[9] != "0";
            let family = f[5].to_string();
            let info: i32 = f[6].parse()?;
            if family == "other" && matches!(*tag, "short" | "am") && !deep {
                skip!("weak_algorithm_signal")
            }
            if !cfg!(feature = "ultracode")
                && family == "fundamentals"
                && *tag == "lessons"
                && info == 1
                && lane != "lesson_py"
            {
                skip!("missing_explanation")
            }
            let mut score = match family.as_str() {
                "fundamentals" | "other" => 0,
                "counting" => 1,
                "range" | "tree" | "dp" | "graph" | "strings" => 5,
                _ => 3,
            };
            if matches!(*tag, "lessons" | "lessons_extra") {
                score = score * 3
                    + info
                    + if n >= 750 { 1 } else { 0 }
                    + if lane == "algo_comp" { 6 } else { 0 }
            } else {
                score = score * 3
                    + info.min(80) / 9
                    + if deep {
                        if n <= 12000 {
                            9
                        } else {
                            6
                        }
                    } else {
                        0
                    }
                    + match *tag {
                        "xcplus" | "cf_cots" | "synth2" => 8,
                        "ud_cpp" | "am" | "rstar" => 6,
                        "inf" | "ud_math" => 5,
                        "ud" => 4,
                        "codeio" => 3,
                        "oci" => 2,
                        _ => 0,
                    };
            }
            if cfg!(feature = "pruned") {
                if seen {
                    skip!("sft_rl_prefix")
                }
                if scores[row] == -1000 {
                    skip!("pruned")
                }
                score += scores[row];
            }
            let mut seed = [0u8; 24];
            seed[..8].copy_from_slice(&SEED.to_le_bytes());
            seed[8..].copy_from_slice(&uid.to_le_bytes());
            let key = hash(&seed);
            items.push(Item {
                file,
                row,
                uid,
                prompt,
                code,
                family,
                n,
                deep,
                score,
                seen,
                key,
            });
        }
        ensure!(count == *n);
    }
    drop(prior);
    eprintln!(
        "read {} rows in {:.1}s",
        items.len(),
        t.elapsed().as_secs_f64()
    );
    items.par_sort_unstable_by_key(|v| (std::cmp::Reverse(v.score), v.key, v.file, v.row));
    let mut uniq = HashSet::new();
    let mut docs = HashSet::new();
    let mut quota = HashMap::new();
    let mut by_lane = BTreeMap::<String, Vec<Item>>::new();
    let mut by_cap = BTreeMap::<usize, usize>::new();
    for it in items {
        let (tag, lane, _, _, _) = &parts[it.file];
        let ct = quota.entry(it.prompt).or_insert(0usize);
        let reason = if *ct
            >= if matches!(
                *tag,
                "lessons" | "lessons_extra" | "oci" | "codeio" | "ud_math"
            ) {
                1
            } else {
                limit
            } {
            "prompt_cap"
        } else if !uniq.insert(it.code) {
            "duplicate_solution"
        } else if !docs.insert(it.uid) {
            "duplicate_doc"
        } else {
            ""
        };
        if !reason.is_empty() {
            *drops.entry(format!("{lane}:{reason}")).or_default() += 1;
            continue;
        }
        *ct += 1;
        *by_cap.entry(*ct).or_default() += it.n;
        let e = totals.entry(lane.clone()).or_default();
        e[0] += 1;
        e[1] += it.n;
        by_lane.entry(lane.clone()).or_default().push(it);
    }
    let total: usize = totals.values().map(|v| v[1]).sum();
    eprintln!("available: {total} {totals:?} by rank {by_cap:?}");
    fs::write(
        format!("{WORK}/supply.json"),
        serde_json::to_vec_pretty(
            &json!({"lanes":totals,"by_rank":by_cap,"dropped":drops,"total":total}),
        )?,
    )?;
    if target == 0 {
        return Ok(());
    }
    ensure!(total >= target);
    let mut selected = vec![];
    let mut rest = vec![];
    let mut consumed = 0;
    for (lane, v) in by_lane {
        let expanded = target > 5_000_000_000;
        let cap = if cfg!(feature = "pruned") {
            if lane == "lesson_py" {
                target
            } else {
                0
            }
        } else if expanded {
            match lane.as_str() {
                "discrete" => 400_000_000,
                "math_proof" => 1_200_000_000,
                "ud_math" => 150_000_000,
                "ud_cpp" => 1_200_000_000,
                "oci" => 500_000_000,
                "codeio" => 250_000_000,
                "algo_comp" => 1_800_000_000,
                "l2_py" => 1_100_000_000,
                "l2_cpp" => 850_000_000,
                "l2_java" => 220_000_000,
                "l2_go" => 150_000_000,
                "l2_rs" => 150_000_000,
                "l2_js" => 150_000_000,
                "l2_cs" => 40_000_000,
                "lesson_cpp" => 700_000_000,
                "lesson_java" => 280_000_000,
                "lesson_rs" => 140_000_000,
                "lesson_go" => 250_000_000,
                "lesson_js" => 180_000_000,
                "lesson_cs" => 40_000_000,
                _ => target,
            }
        } else {
            match lane.as_str() {
                "discrete" => 345_000_000,
                "lesson_cpp" => 690_000_000,
                "lesson_java" => 190_000_000,
                "lesson_rs" => 92_000_000,
                "lesson_go" => 130_000_000,
                "lesson_js" => 76_000_000,
                "lesson_cs" => 18_000_000,
                _ => target,
            }
        };
        let mut used = 0;
        for it in v {
            if used + it.n <= cap && consumed + it.n <= target {
                used += it.n;
                consumed += it.n;
                selected.push(it)
            } else {
                rest.push(it)
            }
        }
    }
    eprintln!("before top-up {consumed}");
    rest.par_sort_unstable_by_key(|it| (std::cmp::Reverse(it.score), it.key));
    let mut tail = HashMap::new();
    for it in rest {
        if target - consumed > 8192 {
            if it.n + 4096 <= target - consumed {
                consumed += it.n;
                selected.push(it);
            }
        } else if it.n <= target - consumed {
            if it.n == target - consumed {
                consumed += it.n;
                selected.push(it);
                break;
            }
            if let Some(pair) = tail.remove(&(target - consumed - it.n)) {
                selected.push(pair);
                selected.push(it);
                consumed = target;
                break;
            }
            tail.entry(it.n).or_insert(it);
        }
    }
    ensure!(consumed == target, "missing {}", target - consumed);
    selected.par_sort_unstable_by_key(|it| (it.file, it.row));
    let mut selected_rows = BufWriter::new(File::create(format!("{WORK}/selected.tsv"))?);
    let mut families = BTreeMap::<String, [usize; 2]>::new();
    let mut groups = BTreeMap::<String, [usize; 2]>::new();
    let mut exposure = HashMap::new();
    for it in &selected {
        let mut bump = |k: String| {
            let x = groups.entry(k).or_default();
            x[0] += 1;
            x[1] += it.n;
        };
        bump(format!("lane:{}", parts[it.file].1));
        bump(format!("length:{}", it.n.div_ceil(4096) * 4096));
        if it.seen {
            bump("seen_sft_rl_prompt".into())
        }
        if it.deep {
            bump("analysis".into())
        }
        let x = families.entry(it.family.clone()).or_default();
        x[0] += 1;
        x[1] += it.n;
        *exposure.entry(it.prompt).or_insert(0usize) += 1;
        writeln!(
            selected_rows,
            "{}\t{}\t{:032x}\t{:032x}",
            it.file,
            it.row,
            hash(&it.key.to_be_bytes()),
            it.uid
        )?;
    }
    selected_rows.flush()?;
    fs::write(
        format!("{WORK}/parts.json"),
        serde_json::to_vec_pretty(&parts)?,
    )?;
    fs::write(
        format!("{WORK}/selection.json"),
        serde_json::to_vec_pretty(
            &json!({"total_rows":selected.len(),"total_tokens":target,"seed":SEED,"n_prompts":exposure.len(),"max_exposure":exposure.values().max(),"groups":groups,"family":families,"elapsed":t.elapsed().as_secs_f64()}),
        )?,
    )?;
    eprintln!("{} rows {target} tokens {groups:?}", selected.len());
    Ok(())
}

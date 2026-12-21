//! Prepare new CPT documents for a continuation, with the same keys and screens as cpt_pool.
//! Queue files are immutable JSONL, published by rename. A .done marker closes the queue.
//! No checkpoint access. Each accepted row has a byte-identical text record, u16 span and lineage.
//! Use review on candidate JSONL to screen both holdouts before selection. For gather,
//! sources.json maps names to {base, parts}, with offsets in tokens and ordered u16 paths.
//! The gather plan has three tab-separated columns: pool, offset, tokens. All source parts
//! are resident during assembly, so limit the source list to the required shards.
#[allow(dead_code)]
mod pool {
    include!("cpt_pool.rs");
    pub fn blocked(root: &Path) -> Result<Vec<HashSet<u128>>> {
        let p: Pool = serde_json::from_reader(File::open(root.join("pool.json"))?)?;
        let mut protected = p
            .protected
            .par_iter()
            .map(|f| prompts(f))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect::<HashSet<_>>();
        protected.extend(prompts(&p.question_bank)?);
        let mut sets = ["s1.idx", "decay.idx", "old.idx"]
            .into_par_iter()
            .map(|f| read_ids(&root.join(f)))
            .collect::<Result<Vec<_>>>()?;
        sets.push(protected);
        Ok(sets)
    }
    pub fn question_id(text: &str) -> u128 {
        norm(text)
    }
    pub fn prompt(text: &str, doc: u128) -> u128 {
        question(text).map(norm).unwrap_or(doc)
    }
    pub fn head(text: &str) -> u128 {
        key("s1:l3:py", text, 0)
    }
}
#[allow(dead_code)]
#[path = "../src/decontam.rs"]
mod decontam;
#[allow(dead_code)]
#[path = "../src/quality.rs"]
mod quality;
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;

struct Filter {
    exclude: Vec<HashSet<u128>>,
    hold: decontam::DecontamIndex,
    identity: Regex,
    tokenizer: PathBuf,
}
struct Row {
    line: String,
    tokens: Vec<u8>,
    id: u128,
    key: u128,
    lane: String,
}
impl Filter {
    fn process(&self, s: &str) -> Result<std::result::Result<Row, &'static str>> {
        let mut r: Value = serde_json::from_str(s)?;
        let text = r["text"].as_str().context("text")?.trim();
        let lane = r["lane"].as_str().context("lane")?.to_owned();
        ensure!(lane.bytes().all(|c| c.is_ascii_lowercase() || c == b'_'));
        for k in ["source", "source_revision", "source_id"] {
            ensure!(!r[k].as_str().unwrap_or_default().is_empty(), "missing {k}")
        }
        if let Some(reason) = quality::check_text_quality(text, true) {
            return Ok(Err(reason));
        }
        if self.identity.is_match(text) {
            return Ok(Err("identity_or_scaffold"));
        }
        let key = match r["question"].as_str() {
            Some(q) => {
                ensure!(q.len() >= 50);
                pool::question_id(q)
            }
            None => u128::from_str_radix(r["problem"].as_str().context("problem")?, 16)?,
        };
        let id = quality::text_fingerprint_128(text);
        let head = r["question"].as_str().map(pool::head).unwrap_or(0);
        ensure!(key != 0);
        for (i, ex) in self.exclude.iter().enumerate() {
            if ex.contains(&key) || ex.contains(&id) || (head != 0 && ex.contains(&head)) {
                return Ok(Err(["stage1", "stage2", "old_cpt", "reserved"][i]));
            }
        }
        if lane.starts_with("contest") && quality::check_cot_loop(text, None).is_some() {
            return Ok(Err("loop"));
        }
        if self.hold.is_contaminated(text, None) {
            return Ok(Err("holdout"));
        }
        thread_local! {static TOKEN:std::cell::OnceCell<Tokenizer>=const {std::cell::OnceCell::new()};}
        let enc = TOKEN
            .with(|c| {
                c.get_or_init(|| Tokenizer::from_file(&self.tokenizer).expect("model_v3 tokenizer"))
                    .encode(text, false)
            })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let n = enc.len() + 2;
        if !(64..=16384).contains(&n) {
            return Ok(Err("length"));
        }
        if enc.get_ids().iter().any(|&x| !(3..24576).contains(&x)) {
            return Ok(Err("special_id"));
        }
        let mut tokens = Vec::with_capacity(2 * n);
        tokens.extend_from_slice(&1u16.to_le_bytes());
        for &x in enc.get_ids() {
            tokens.extend_from_slice(&(x as u16).to_le_bytes());
        }
        tokens.extend_from_slice(&2u16.to_le_bytes());
        r["text"] = json!(text);
        r.as_object_mut().context("object")?.remove("question");
        r["text_id"] = json!(format!("{id:032x}"));
        r["problem"] = json!(format!("{key:032x}"));
        r["token_count"] = json!(n);
        r["component_id"] = json!(lane);
        Ok(Ok(Row {
            line: serde_json::to_string(&r)?,
            tokens,
            id,
            key,
            lane,
        }))
    }
    fn file(&self, src: &Path, dst: &Path) -> Result<()> {
        let now = Instant::now();
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let tmp = dst.join(format!("{stem}.partial"));
        fs::create_dir(&tmp)?;
        let mut data = BufWriter::new(File::create_new(tmp.join("clean.u16"))?);
        let mut rows = BufWriter::new(File::create_new(tmp.join("clean.jsonl"))?);
        let mut index = BufWriter::new(File::create_new(tmp.join("index.tsv"))?);
        let mut writer = Sha256::new();
        let mut stats = BTreeMap::new();
        let mut file = BufReader::new(File::open(src)?).lines();
        writeln!(index, "lane\ttext_id\tproblem\toffset\ttokens")?;
        let (mut total, mut kept, mut off) = (0usize, 0usize, 0usize);
        loop {
            let lines = file
                .by_ref()
                .take(512)
                .collect::<std::io::Result<Vec<_>>>()?;
            if lines.is_empty() {
                break;
            }
            total += lines.len();
            let results = lines
                .par_iter()
                .map(|s| self.process(s))
                .collect::<Result<Vec<_>>>()?;
            for item in results {
                match item {
                    Ok(r) => {
                        let n = r.tokens.len() / 2;
                        data.write_all(&r.tokens)?;
                        writeln!(rows, "{}", r.line)?;
                        writer.update(r.line.as_bytes());
                        writer.update(b"\n");
                        writeln!(
                            index,
                            "{}\t{:032x}\t{:032x}\t{}\t{}",
                            r.lane, r.id, r.key, off, n
                        )?;
                        kept += 1;
                        off += n;
                    }
                    Err(k) => *stats.entry(k).or_insert(0usize) += 1,
                }
            }
        }
        data.flush()?;
        rows.flush()?;
        index.flush()?;
        drop((data, rows, index));
        ensure!(total == kept + stats.values().sum::<usize>());
        let meta = json!({"source_file":src,"input_rows":total,"output_rows":kept,"output_tokens":off,"rejected":stats,
            "clean_jsonl_sha256":format!("{:x}",writer.finalize()),"seconds":now.elapsed().as_secs_f64()});
        serde_json::to_writer_pretty(File::create_new(tmp.join("report.json"))?, &meta)?;
        fs::rename(tmp, dst.join(stem))?;
        eprintln!("{meta}");
        Ok(())
    }
}
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if args.first().is_some_and(|p| p == Path::new("review")) {
        return review(&args[1..]);
    }
    if args.first().is_some_and(|p| p == Path::new("gather")) {
        return gather(&args[1..]);
    }
    ensure!(
        args.len() == 5,
        "inventory queue destination tokenizer.json holdouts.jsonl"
    );
    let (work, q, out) = (&args[0], &args[1], &args[2]);
    fs::create_dir_all(out)?;
    let now = Instant::now();
    let hold = decontam::DecontamIndex::from_file(&args[4])?;
    let (n, matched, suites) = hold.self_test(&args[4])?;
    ensure!(n == matched && n > 0);
    let exclude = pool::blocked(work)?;
    eprintln!(
        "Loaded keys {:?} in {:.1}s. Holdouts {suites:?}",
        exclude.iter().map(|s| s.len()).collect::<Vec<_>>(),
        now.elapsed().as_secs_f64()
    );
    let filter = Filter {
        exclude,
        hold,
        tokenizer: args[3].clone(),
        identity: Regex::new(
            r"(?i)qwen|通义|千问|阿里云|阿里巴巴|alibaba|chatgpt|deepseek|openai|claude|gemini|anthropic|智谱|豆包|chatglm|文心一言|as an? (?:ai|language model)|我是.{0,12}(?:人工智能|语言模型|智能助手)|from solution import|### Unit Test|<\|",
        )?,
    };
    loop {
        let done = q.join(".done").exists();
        let mut files = fs::read_dir(q)?
            .map(|e| e.map(|f| f.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        files.sort();
        for p in files {
            if p.extension().and_then(|s| s.to_str()) == Some("jsonl")
                && !out.join(p.file_stem().unwrap()).exists()
            {
                filter.file(&p, out)?;
            }
        }
        if done {
            break;
        }
        std::thread::sleep(Duration::from_secs(3));
    }
    Ok(())
}

// Review already tokenized inputs without modifying their text or offsets. One index row per
// input record, including refusals, so a subsequent selection can be joined by ordinal.
fn review(args: &[PathBuf]) -> Result<()> {
    ensure!(
        args.len() >= 4,
        "review OUT.tsv HOLDOUT.jsonl EXTRA.jsonl INPUT.jsonl ..."
    );
    let hold = decontam::DecontamIndex::from_file(&args[1])?;
    let more = decontam::DecontamIndex::from_file(&args[2])?;
    let (n, h, _) = hold.self_test(&args[1])?;
    ensure!(n > 0 && n == h);
    let bad = Regex::new(
        r"(?im)^[ \t]*#{4,6} |#\s*write your code|from solution import |</?think>|<image>|\[image\]|<\||(?:i am|i'm|my name is|you are|call me)\s+(?:a\s+|an\s+|your\s+)?(?:chatgpt|claude\b|deepseek|gemini|chatglm|llama|mistral|nemotron|minicpm|kimi\b|通义千问|文心一言|豆包)|as a large language model|i am an ai(?: language model| assistant)?",
    )?;
    let teacher = Regex::new(
        r"(?i)write the final (answer|response|solution)|produce the final answer|create an independent task|no main guard|let's write the (code|solution|final answer|final response)|let me double[ -]check|wait,\s+let's|okay,\s+let's|the user wants me to|without any extra explanation|here is the final (python )?(code|solution|script):",
    )?;
    let mut out = BufWriter::new(File::create_new(&args[0])?);
    writeln!(
        out,
        "pool\torigin_row\tlane\ttext_id\tproblem\toffset\ttokens\treason"
    )?;
    for path in &args[3..] {
        let now = Instant::now();
        let mut lines = BufReader::new(File::open(path)?).lines();
        let mut counts = BTreeMap::new();
        loop {
            let batch = lines
                .by_ref()
                .take(4096)
                .collect::<std::io::Result<Vec<_>>>()?;
            if batch.is_empty() {
                break;
            }
            let data = batch
                .par_iter()
                .map(|line| -> Result<_> {
                    let x: Value = serde_json::from_str(line)?;
                    let text = x["text"].as_str().context("text")?;
                    let lane = x["component_id"].as_str().context("component")?;
                    let pool = x["pool"].as_str().context("pool")?;
                    let id = quality::text_fingerprint_128(text);
                    ensure!(
                        format!("{id:032x}") == x["text_id"],
                        "text id mismatch {pool} {lane} {id:032x} {}",
                        x["text_id"]
                    );
                    let prob = if let Some(p) = x["problem"].as_str() {
                        u128::from_str_radix(p, 16)?
                    } else {
                        pool::prompt(text, id)
                    };
                    let n = x["token_count"].as_u64().context("tokens")?;
                    let start = x["offset"].as_u64().context("offset")?;
                    let row = x["origin_row"].as_u64().context("row")?;
                    ensure!(!pool.contains(['\t', '\n']) && !lane.contains(['\t', '\n']));
                    let status = if !(64..=16384).contains(&n) {
                        "length"
                    } else if bad.is_match(text) {
                        "scaffold"
                    } else if (lane.ends_with("_python") || lane == "math_long")
                        && teacher.is_match(text)
                    {
                        "teacher"
                    } else if hold.is_contaminated(text, None) || more.is_contaminated(text, None) {
                        "holdout"
                    } else {
                        "ok"
                    };
                    Ok((
                        format!(
                            "{pool}\t{row}\t{lane}\t{id:032x}\t{prob:032x}\t{start}\t{n}\t{status}"
                        ),
                        status,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            for (line, status) in data {
                *counts.entry(status).or_insert(0usize) += 1;
                writeln!(out, "{line}")?;
            }
        }
        out.flush()?;
        eprintln!("{path:?} {counts:?} {:.1}s", now.elapsed().as_secs_f64());
    }
    Ok(())
}

// Gather complete documents in plan order from unshuffled little-endian shard ranges.
// Parts can cut through documents. Each pool's first absolute token offset is explicit.
#[derive(serde::Deserialize)]
struct Source {
    base: usize,
    parts: Vec<PathBuf>,
}
fn gather(args: &[PathBuf]) -> Result<()> {
    ensure!(args.len() == 3, "gather SOURCES.json PLAN.tsv OUTPUT.u16");
    let specs: BTreeMap<String, Source> = serde_json::from_reader(File::open(&args[0])?)?;
    let pools = specs
        .par_iter()
        .map(|(name, s)| -> Result<_> {
            let mut buf = Vec::new();
            for path in &s.parts {
                std::io::Read::read_to_end(&mut File::open(path)?, &mut buf)?;
            }
            ensure!(buf.len() % 2 == 0);
            Ok((name.as_str(), (s.base, buf)))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut lines = BufReader::new(File::open(&args[1])?).lines();
    ensure!(lines.next().context("empty plan")?? == "pool\toffset\ttokens");
    let mut out = BufWriter::new(File::create_new(&args[2])?);
    let mut words = 0;
    loop {
        let batch = lines
            .by_ref()
            .take(16384)
            .collect::<std::io::Result<Vec<_>>>()?;
        if batch.is_empty() {
            break;
        }
        let chunks = batch
            .par_chunks(256)
            .map(|rows| -> Result<_> {
                let mut result = Vec::new();
                for line in rows {
                    let parts = line.split('\t').collect::<Vec<_>>();
                    ensure!(parts.len() == 3);
                    let (base, buf) = pools.get(parts[0]).context("missing pool")?;
                    let off = parts[1]
                        .parse::<usize>()?
                        .checked_sub(*base)
                        .context("before start")?;
                    let n = parts[2].parse::<usize>()?;
                    ensure!(
                        (64..=16384).contains(&n)
                            && off <= buf.len() / 2
                            && n <= buf.len() / 2 - off
                    );
                    let data = &buf[off * 2..(off + n) * 2];
                    ensure!(
                        data.starts_with(&[1, 0]) && data.ends_with(&[2, 0]),
                        "wrong boundary {line}"
                    );
                    ensure!(
                        data[2..data.len() - 2]
                            .chunks_exact(2)
                            .all(|x| (3..24576).contains(&u16::from_le_bytes([x[0], x[1]]))),
                        "invalid document {line}"
                    );
                    result.extend_from_slice(data);
                }
                Ok(result)
            })
            .collect::<Result<Vec<_>>>()?;
        for chunk in chunks {
            out.write_all(&chunk)?;
            words += chunk.len() / 2;
        }
    }
    out.flush()?;
    eprintln!("{words} gathered tokens");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gather_preserves_plan_order_across_split_files_and_rejects_split_records() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!(
            "cpt-tail-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&tmp)?;
        let doc = |token: u16| {
            let mut values = vec![token; 64];
            values[0] = 1;
            values[63] = 2;
            values
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let (a, b) = (doc(4), doc(5));
        let data = [a.as_slice(), b.as_slice()].concat();
        let (left, right) = (tmp.join("a"), tmp.join("b"));
        fs::write(&left, &data[..66])?;
        fs::write(&right, &data[66..])?;
        let cfg = tmp.join("source.json");
        fs::write(
            &cfg,
            json!({"v":{"base":19,"parts":[left,right]}}).to_string(),
        )?;
        let plan = tmp.join("select.tsv");
        let header = "pool\toffset\ttokens\n";
        fs::write(&plan, format!("{header}v\t83\t64\nv\t19\t64\n"))?;
        let out = tmp.join("out");
        gather(&[cfg.clone(), plan.clone(), out.clone()])?;
        assert_eq!(fs::read(&out)?, [b, a].concat());
        for (n, line) in [
            "v\t18\t64",
            "v\t20\t64",
            "v\t19\t128",
            "v\t83\t65",
            "other\t19\t64",
        ]
        .iter()
        .enumerate()
        {
            fs::write(&plan, format!("{header}{line}\n"))?;
            assert!(gather(&[cfg.clone(), plan.clone(), tmp.join(format!("bad-{n}"))]).is_err());
        }
        for p in fs::read_dir(&tmp)? {
            fs::remove_file(p?.path())?;
        }
        fs::remove_dir(tmp)?;
        Ok(())
    }
}

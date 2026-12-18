//! Audit selected references in-place. Never executes source code or emits text.
#[allow(dead_code)]
#[path = "../src/decontam.rs"]
mod decontam;
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
};
#[derive(Deserialize)]
struct Pool {
    paths: Vec<PathBuf>,
}
#[derive(Deserialize)]
struct Row {
    text: String,
    token_count: u64,
    text_id: String,
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(
        args.len() == 5,
        "pool.json selection.tsv holdouts.jsonl review.json"
    );
    let pool: Pool = serde_json::from_reader(File::open(&args[1])?)?;
    let mut selections: Vec<Vec<(usize, u64, String)>> = vec![Vec::new(); pool.paths.len()];
    let mut stream = BufReader::new(File::open(&args[2])?).lines();
    ensure!(
        stream.next().context("empty selection")??
            == "file\tline\ttokens\tlane\tproblem\ttext_id\tkeyed"
    );
    for line in stream {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        ensure!(fields.len() == 7);
        let file = fields[0].parse::<usize>()?;
        selections.get_mut(file).context("unknown file")?.push((
            fields[1].parse()?,
            fields[2].parse()?,
            fields[5].into(),
        ));
    }
    let index = decontam::DecontamIndex::from_file(args[3].as_ref())?;
    let (total, hits, suites) = index.self_test(args[3].as_ref())?;
    ensure!(total == hits, "holdout self-test failed");
    let counts: Result<Vec<_>> = selections
        .into_par_iter()
        .enumerate()
        .filter(|(_, s)| !s.is_empty())
        .map(|(file, selection)| -> Result<_> {
            // sanitize.rs retains source IDs after docstring and comment edits.
            // Check those IDs against the pre-sanitization text as well.
            let path = &pool.paths[file];
            let mut originals = HashSet::new();
            let dir = path.parent().context("missing source folder")?;
            if [
                "cpt__anchor__ultradata_l3_py",
                "cpt__exec__py_trace_and_unittest",
                "cpt__anchor__long_non_cot_16k",
            ]
            .contains(&dir.file_name().unwrap().to_str().unwrap())
            {
                let backup = dir
                    .parent()
                    .and_then(|p| p.parent())
                    .context("missing backup root")?
                    .join("clean_orig_backup")
                    .join(dir.file_name().unwrap())
                    .join(path.file_name().unwrap());
                for raw in
                    BufReader::new(zstd::stream::read::Decoder::new(File::open(backup)?)?).lines()
                {
                    let row: Row = serde_json::from_str(&raw?)?;
                    let sha = format!("{:x}", Sha256::digest(row.text.trim().as_bytes()));
                    ensure!(row.text_id == sha[..32], "invalid original ID");
                    originals.insert(row.text_id);
                }
            }
            let mut changed = 0;
            let mut actual = Vec::new();
            let f = File::open(path)?;
            let stream = BufReader::with_capacity(1 << 20, zstd::stream::read::Decoder::new(f)?);
            let mut it = selection.into_iter().peekable();
            let mut rows = 0u64;
            let mut tokens = 0u64;
            let mut overlaps = Vec::new();
            let mut markers = BTreeMap::<String, u64>::new();
            for (i, raw) in stream.lines().enumerate() {
                let raw = raw?;
                let Some((line, n, id)) = it.peek() else {
                    break;
                };
                if i != *line {
                    continue;
                }
                let row: Row = serde_json::from_str(&raw)?;
                let sha = format!("{:x}", Sha256::digest(row.text.trim().as_bytes()));
                ensure!(
                    &row.text_id == id
                        && row.token_count == *n
                        && (&sha[..32] == id || originals.contains(id)),
                    "source mismatch {file}:{line}"
                );
                changed += usize::from(&sha[..32] != id);
                actual.push(u128::from_str_radix(&sha[..32], 16)?);
                if index.is_contaminated(&row.text, None) {
                    overlaps.push(id.clone());
                }
                for m in [
                    "### Unit Tests",
                    "from solution import ",
                    "The core algorithm",
                    "<image>",
                ] {
                    if row.text.contains(m) {
                        *markers.entry(m.to_string()).or_default() += 1;
                    }
                }
                rows += 1;
                tokens += n;
                it.next();
            }
            ensure!(it.next().is_none(), "missing row in shard {file}");
            Ok((rows, tokens, overlaps, markers, changed, actual))
        })
        .collect();
    let mut rows = 0;
    let mut tokens = 0;
    let mut flagged = Vec::new();
    let mut markers = BTreeMap::<String, u64>::new();
    let mut seen = HashSet::new();
    let mut edited = 0;
    for (r, t, h, m, c, ids) in counts? {
        seen.extend(ids);
        edited += c;
        rows += r;
        tokens += t;
        flagged.extend(h);
        for (k, v) in m {
            *markers.entry(k).or_default() += v;
        }
    }
    let report = serde_json::json!({"rows":rows,"tokens":tokens,"holdout_self_test":suites,"matches":flagged,
        "markers":markers,"actual_unique_texts":seen.len(),"source_ids_verified_against_backup":edited,"exempt_common_grams":index.exempted_common_13grams});
    serde_json::to_writer_pretty(File::create_new(&args[4])?, &report)?;
    println!("rows={rows} tokens={tokens} overlaps={}", flagged.len());
    ensure!(
        tokens == 3_000_000_000 && flagged.is_empty() && rows as usize == seen.len(),
        "reservation check failed"
    );
    Ok(())
}

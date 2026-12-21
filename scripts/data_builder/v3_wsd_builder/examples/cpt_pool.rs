// V3 CPT capacity audit. Also included by cpt_tail for identical question keys.
use anyhow::{bail, ensure, Context, Result};
use arrow_array::{RecordBatch, StringArray};
use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ProjectionMask};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn fp(x: &[u8]) -> u128 {
    u128::from_be_bytes(Sha256::digest(x)[..16].try_into().unwrap())
}
fn norm(t: &str) -> u128 {
    let mut buf = Vec::with_capacity(t.len());
    // Preserve arithmetic, inequalities, punctuation and digits.
    for b in t.bytes() {
        if !b.is_ascii_whitespace() && b != 96 && b != b'$' {
            buf.push(b.to_ascii_lowercase());
        }
    }
    fp(&buf)
}
fn question(t: &str) -> Option<&str> {
    let t = t.trim();
    let body = if let Some(s) = t.strip_prefix("### Problem\n") {
        s
    } else if t.starts_with("### Problem:") {
        t.split_once('\n')?.1
    } else if let Some(s) = t.strip_prefix("### Question:\n") {
        s
    } else {
        return None;
    };
    let mut q = body;
    for mark in [
        "\n### Analysis",
        "\n### Starter Code",
        "\n### Solution",
        "\n### Editorial",
        "\n### Answer",
        "\n### Response",
        "\n### Format",
        "\n### Unit Tests",
    ] {
        if let Some((s, _)) = q.split_once(mark) {
            q = s;
        }
    }
    let q = q.trim();
    if matches!(q, "" | "-" | "..." | "None" | "N/A") {
        None
    } else {
        Some(q)
    }
}
fn alias(c: &str, id: &str) -> u128 {
    if id.is_empty() {
        return 0;
    }
    let family = if c.contains("cf_") {
        "cf"
    } else if c.contains("kodcode") {
        "kod"
    } else if c.contains("ocr2") {
        "ocr2"
    } else if c.contains("ocr1") {
        "ocr1"
    } else if c.contains("rstar") {
        "rstar"
    } else if c.contains(":l3:")
        || c.contains("ultradata_l3_py")
        || c.contains("trace_and")
        || c.contains("long_non")
    {
        "l3"
    } else {
        return 0;
    };
    fp(format!("{family}\0{id}").as_bytes())
}
// key 0 denotes an unresolvable structured problem. Non-task records are
// documents. For free-form L3 use a conservative first-line prompt proxy.
fn key(c: &str, t: &str, doc: u128) -> u128 {
    if t.starts_with("### Problem") || c.contains(":comp:") || c.contains(":algo:") {
        return question(t).map(norm).unwrap_or(0);
    }
    if c.contains(":l3:")
        || c.contains("ultradata_l3_py")
        || c.contains("trace_and")
        || c.contains("long_non")
    {
        let line = t
            .lines()
            .map(|s| s.trim_start_matches([' ', '#', '\t', '/', '"', '\'']))
            .find(|s| !s.is_empty())
            .unwrap_or("");
        if line.len() >= 48 && !line.starts_with("def ") && !line.starts_with("import ") {
            return norm(line);
        }
    }
    if c.contains(":math:") {
        if let Some((_, exercise)) = t.split_once("The exercise:") {
            if let Some((q, _)) = exercise.split_once("The solution:") {
                return norm(q);
            }
        }
        if let Some((q, _)) = t.split_once("\nAnswer:") {
            return norm(q.trim_start_matches("Question:"));
        }
    }
    doc
}
fn strings<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    b.column_by_name(name)
        .and_then(|x| x.as_any().downcast_ref::<StringArray>())
        .context("need utf8 column")
}
fn index(input: &Path, output: &Path) -> Result<()> {
    let now = Instant::now();
    let probe = ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?;
    let groups = probe.metadata().num_row_groups();
    let expected = probe.metadata().file_metadata().num_rows() as usize;
    ensure!(
        !output.exists() && !output.with_extension("json").exists(),
        "index already exists"
    );
    let temp = output.with_extension("idx.partial");
    let mut w = BufWriter::with_capacity(1 << 20, File::create_new(&temp)?);
    let mut counts: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut total = 0;
    let step = rayon::current_num_threads().min(16);
    for first in (0..groups).step_by(step) {
        let parts: Result<Vec<_>> = (first..groups.min(first + step))
            .into_par_iter()
            .map(|g| -> Result<_> {
                let b = ParquetRecordBatchReaderBuilder::try_new(File::open(input)?)?;
                let cols = ["text_id", "component_id", "source_id", "text"]
                    .iter()
                    .map(|s| b.schema().index_of(s))
                    .collect::<Result<Vec<_>, _>>()?;
                let mask = ProjectionMask::roots(b.parquet_schema(), cols);
                let batches = b
                    .with_projection(mask)
                    .with_batch_size(1024)
                    .with_row_groups(vec![g])
                    .build()?;
                let mut buf = Vec::new();
                let mut stats = BTreeMap::<String, [usize; 3]>::new();
                for b in batches {
                    let b = b?;
                    let (ids, cs, ss, ts) = (
                        strings(&b, "text_id")?,
                        strings(&b, "component_id")?,
                        strings(&b, "source_id")?,
                        strings(&b, "text")?,
                    );
                    for i in 0..b.num_rows() {
                        let c = cs.value(i);
                        let id = u128::from_str_radix(ids.value(i), 16)?;
                        let q = key(c, ts.value(i), id);
                        let a = alias(c, ss.value(i));
                        if !stats.contains_key(c) {
                            stats.insert(c.to_owned(), [0; 3]);
                        }
                        let n = stats.get_mut(c).unwrap();
                        n[0] += 1;
                        n[1] += (q == 0) as usize;
                        n[2] += (q == id) as usize;
                        for v in [id, if q != id { q } else { 0 }, a] {
                            buf.extend(v.to_le_bytes());
                        }
                    }
                }
                Ok((buf, stats))
            })
            .collect();
        for (buf, stats) in parts? {
            total += buf.len() / 48;
            w.write_all(&buf)?;
            for (c, values) in stats {
                for (i, v) in values.iter().enumerate() {
                    counts.entry(c.clone()).or_default()[i] += v;
                }
            }
        }
        eprintln!(
            "{} {total}/{expected} {:.1}s",
            input.display(),
            now.elapsed().as_secs_f32()
        );
    }
    w.flush()?;
    ensure!(total == expected);
    drop(w);
    fs::rename(temp, output)?;
    serde_json::to_writer_pretty(File::create_new(output.with_extension("json"))?, &counts)?;
    Ok(())
}

#[derive(Deserialize)]
struct Pool {
    // Parallelism is by shard. Ordering here also fixes cross-source priority.
    paths: Vec<PathBuf>,
    protected: Vec<PathBuf>,
    question_bank: PathBuf,
    synthetic: PathBuf,
}
#[derive(Deserialize)]
struct Row {
    text: String,
    text_id: String,
    component_id: String,
    language: String,
    source_id: String,
    token_count: u32,
    upstream_shard: String,
}
#[derive(Serialize, Default)]
struct Counts {
    rows: u64,
    tokens: u64,
}
impl Counts {
    fn add(&mut self, t: u32) {
        self.rows += 1;
        self.tokens += t as u64;
    }
}
#[derive(Serialize, Default)]
struct Report {
    by_source: BTreeMap<String, BTreeMap<String, Counts>>,
    lanes: BTreeMap<String, BTreeMap<String, Counts>>,
    reserved_prompts: usize,
    bank_prompts: usize,
    synthetic_rows: usize,
    trained_parent_keys: usize,
}
fn read_ids(path: &Path) -> Result<HashSet<u128>> {
    let n = fs::metadata(path)?.len() as usize;
    let expected: BTreeMap<String, [usize; 3]> =
        serde_json::from_reader(File::open(path.with_extension("json"))?)?;
    ensure!(
        n == expected.values().map(|v| v[0]).sum::<usize>() * 48,
        "incomplete index"
    );
    let mut set = HashSet::with_capacity(n / 48 + n / 192);
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut buf = [0; 48];
    for _ in 0..n / 48 {
        reader.read_exact(&mut buf)?;
        for b in buf.chunks_exact(16) {
            let k = u128::from_le_bytes(b.try_into().unwrap());
            if k != 0 {
                set.insert(k);
            }
        }
    }
    Ok(set)
}
fn prompts(path: &Path) -> Result<Vec<u128>> {
    let mut out = vec![];
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let v: serde_json::Value = serde_json::from_str(&line)?;
        let t = v["question"]
            .as_str()
            .or_else(|| v["user_prompt"].as_str())
            .or_else(|| {
                v["conversations"]
                    .as_array()?
                    .iter()
                    .find(|a| a["role"] == "user")?["content"]
                    .as_str()
            })
            .context("missing prompt")?;
        let q = question(t)
            .unwrap_or(t)
            .split("\n\nStarter code:")
            .next()
            .unwrap();
        if !q.trim().is_empty() {
            let head = key("s1:l3:py", q, 0);
            if head != 0 {
                out.push(head);
            }
            out.push(norm(q))
        }
    }
    Ok(out)
}
fn contains_any(t: &str, a: &[&str]) -> bool {
    a.iter().any(|s| t.contains(s))
}
fn algorithm_signal(t: &str) -> bool {
    contains_any(
        t,
        &[
            "heapq",
            "bisect_",
            "bisect.",
            "collections.deque",
            "deque(",
            "defaultdict(",
            "Counter(",
            "lru_cache",
            "@cache",
            "def dfs(",
            "def bfs(",
            "dp[",
            "graph[",
            "topological",
            "binary search",
            "two pointers",
            "sliding window",
            "union-find",
            "shortest path",
            "prefix sum",
            "dynamic programming",
            "disjoint set",
            "segment tree",
            "Dijkstra",
            "backtracking",
        ],
    )
}
fn lane(row: &Row) -> &'static str {
    let t = &row.text;
    let c = &row.component_id;
    if row.token_count > 16384 || row.token_count < 64 {
        return "out_of_length";
    }
    if contains_any(
        t,
        &[
            "<image>",
            "[image]",
            "from solution import ",
            "### Unit Tests",
            "### Unit tests",
            "### Unit Test\n",
        ],
    ) {
        return "scaffold_or_image";
    }
    if c.contains("ocr") {
        return "ocr_quarantine";
    }
    if c.contains("kodcode") {
        return "kodcode_quarantine";
    }
    if c.contains("cf_") {
        return "cf_review";
    }
    if c.contains("rstar") {
        if row.language != "py"
            || !t.contains("### Solution\n")
            || !t
                .split_once("### Solution\n")
                .is_some_and(|(_, answer)| answer.contains("```python"))
            || contains_any(t, &["#include <", "std::", "public static void main"])
        {
            return "contest_other";
        }
        if row.token_count > 8192 {
            return "contest_long";
        }
        if t.contains("### Analysis\n") {
            return "contest_reasoning";
        }
        return "contest_direct";
    }
    if c.contains("commitpack") {
        return "commit_pair";
    }
    if c.ends_with(":l2:py") {
        if !t.contains("def ")
            || contains_any(
                t,
                &[
                    "#include <",
                    "std::",
                    "\n    pass\n",
                    "\n    ...\n",
                    "\n        pass\n",
                    "\n        ...\n",
                    "NotImplementedError",
                    "The core algorithm",
                ],
            )
        {
            return "python_other";
        }
        if row.token_count > 4096 {
            return "source_long";
        }
        if contains_any(
            t,
            &[
                "def test_",
                "unittest.",
                "pytest.",
                "assertEqual(",
                "assertRaises(",
            ],
        ) {
            return "source_test";
        }
        if algorithm_signal(t) {
            return "source_algo";
        }
        return "python_source";
    }
    if c.ends_with(":l3:py")
        || c.contains("ultradata_l3_py")
        || c.contains("trace_and")
        || c.contains("long_non")
    {
        if !t.contains("def ")
            || contains_any(
                t,
                &[
                    "#include <",
                    "std::",
                    "The core algorithm",
                    "\n    pass\n",
                    "\n    ...\n",
                ],
            )
        {
            return "python_other";
        }
        if row.token_count > 4096 {
            return "python_long";
        }
        if contains_any(
            t,
            &[
                "def test_",
                "unittest.",
                "pytest.",
                ">>> ",
                "# Expected:",
                "# Output:",
            ],
        ) {
            return "python_test";
        }
        if algorithm_signal(t) {
            return "python_algo";
        }
        return "python_function";
    }
    if c.contains(":math:") {
        if row.token_count > 4096 {
            return "math_long";
        }
        if contains_any(
            &t.to_ascii_lowercase(),
            &[
                "combinator",
                "permutation",
                "probability",
                "number theory",
                "divisib",
                "modulo",
                "congruen",
                "recurrence",
                "induction",
                "pigeonhole",
                "bijection",
                "prime factor",
                "graph theory",
                "binomial",
                "integer solution",
                "invariant",
                "greatest common divisor",
                "least common multiple",
                "inclusion-exclusion",
                "parity",
                "bitwise",
                "subset",
                "boolean",
            ],
        ) {
            return "math_discrete";
        }
        if c.contains("numina") {
            return "math_numina";
        }
        if c.contains("ultradata") {
            return "math_exercise";
        }
        return "math_web";
    }
    if c.contains(":zh") {
        return "chinese";
    }
    if c.contains("wikipedia") {
        return "wikipedia";
    }
    if c.contains("cosmopedia") {
        return "cosmopedia";
    }
    if c.contains(":en") {
        return "english";
    }
    "other"
}
// The assembled rStar text omits the synthetic parent. Restore the parent
// from the frozen raw row and require that its normalized question matches.
#[derive(Default)]
struct Families {
    rows: HashMap<u128, (u128, u128)>,
    trained: HashSet<u128>,
    downstream: HashSet<u128>,
}
fn families(
    raw: &Path,
    s1: &HashSet<u128>,
    s2: &HashSet<u128>,
    reserved: &HashSet<u128>,
) -> Result<Families> {
    let mut paths = Vec::new();
    for p in fs::read_dir(raw)? {
        let p = p?.path();
        if p.extension().is_some_and(|e| e == "parquet") {
            paths.push(p);
        }
    }
    paths.sort();
    ensure!(!paths.is_empty(), "no synthetic rStar shards");
    let outputs: Result<Vec<_>> = paths
        .par_iter()
        .map(|p| -> Result<_> {
            let src = p.file_name().unwrap().to_str().context("expected UTF8")?;
            let b = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?;
            let cols = [
                b.schema().index_of("question")?,
                b.schema().index_of("seed_question")?,
            ];
            let mask = ProjectionMask::roots(b.parquet_schema(), cols);
            let batches = b.with_projection(mask).with_batch_size(1024).build()?;
            let mut out = vec![];
            for b in batches {
                let b = b?;
                let (qs, parents) = (strings(&b, "question")?, strings(&b, "seed_question")?);
                for i in 0..b.num_rows() {
                    let parent = parents.value(i);
                    ensure!(!parent.trim().is_empty(), "missing parent");
                    let a = alias("rstar", &format!("synthetic_sft/{src}:{}", out.len() + 1));
                    out.push((a, norm(qs.value(i)), norm(parent)));
                }
            }
            Ok(out)
        })
        .collect();
    let mut f = Families::default();
    for (a, q, parent) in outputs?.into_iter().flatten() {
        if matches(s1, parent, q, a) || matches(s2, parent, q, a) {
            f.trained.insert(parent);
        }
        if reserved.contains(&q) || reserved.contains(&parent) {
            f.downstream.insert(parent);
        }
        ensure!(f.rows.insert(a, (q, parent)).is_none());
    }
    Ok(f)
}

struct Item {
    doc: u128,
    q: u128,
    a: u128,
    tokens: u32,
    line: u32,
    lane: &'static str,
    old: bool,
    reserved: bool,
    bank: bool,
    proxy: bool,
    parent: u128,
}
struct Part {
    source: String,
    counts: BTreeMap<String, Counts>,
    candidates: Vec<Item>,
}
fn matches(set: &HashSet<u128>, d: u128, q: u128, a: u128) -> bool {
    set.contains(&d) || (q != d && q != 0 && set.contains(&q)) || (a != 0 && set.contains(&a))
}
fn add(counts: &mut BTreeMap<String, Counts>, name: &str, n: u32) {
    if let Some(c) = counts.get_mut(name) {
        c.add(n)
    } else {
        counts.insert(
            name.to_owned(),
            Counts {
                tokens: n as u64,
                rows: 1,
            },
        );
    }
}
fn extract(
    p: &Path,
    s1: &HashSet<u128>,
    s2: &HashSet<u128>,
    old: &HashSet<u128>,
    reserved: &HashSet<u128>,
    bank: &HashSet<u128>,
    families: &Families,
) -> Result<Part> {
    let rd = BufReader::with_capacity(1 << 20, zstd::stream::read::Decoder::new(File::open(p)?)?);
    let mut rows = vec![];
    let mut counts = BTreeMap::new();
    let mut src = String::new();
    for (i, line) in rd.lines().enumerate() {
        let r: Row = serde_json::from_str(&line?)?;
        let c = &r.component_id;
        if i == 0 {
            src = c.clone();
            if c.contains("rstar") {
                src.push(':');
                src.push_str(r.upstream_shard.split('/').next().unwrap());
            }
        }
        let n = r.token_count;
        add(&mut counts, "input", n);
        let d = u128::from_str_radix(&r.text_id, 16)?;
        if s1.contains(&d) {
            add(&mut counts, "s1_document", n);
            continue;
        }
        if s2.contains(&d) {
            add(&mut counts, "s2_document", n);
            continue;
        }
        let q = key(c, &r.text, d);
        if q == 0 {
            add(&mut counts, "unresolved", n);
            continue;
        }
        let a = alias(c, &r.source_id);
        if matches(s1, d, q, a) {
            add(&mut counts, "s1_problem_or_id", n);
            continue;
        }
        if matches(s2, d, q, a) {
            add(&mut counts, "s2_problem_or_id", n);
            continue;
        }
        let mut parent = 0;
        if c.contains("rstar") && r.upstream_shard.starts_with("synthetic_sft/") {
            let &(orig, seed) = families.rows.get(&a).context("unmapped synthetic row")?;
            if orig != q {
                add(&mut counts, "unresolved_parent", n);
                continue;
            }
            if families.trained.contains(&seed) {
                add(&mut counts, "trained_seed_family", n);
                continue;
            }
            parent = seed;
        }
        let old = matches(old, d, q, a) || old.contains(&parent);
        let protected = reserved.contains(&q) || families.downstream.contains(&parent);
        let bank = bank.contains(&q) || bank.contains(&parent);
        rows.push(Item {
            doc: d,
            q,
            a,
            tokens: n,
            line: i as u32,
            lane: lane(&r),
            old,
            reserved: protected,
            bank,
            proxy: q != d,
            parent,
        });
    }
    Ok(Part {
        source: src,
        counts,
        candidates: rows,
    })
}
fn audit(dir: &Path, run: &str) -> Result<()> {
    let start = Instant::now();
    let pool: Pool = serde_json::from_reader(File::open(dir.join("pool.json"))?)?;
    ensure!(
        pool.paths.iter().collect::<HashSet<_>>().len() == pool.paths.len(),
        "duplicate input path"
    );
    ensure!(!dir.join(format!("{run}.json")).exists(), "existing report");
    let bank: HashSet<_> = prompts(&pool.question_bank)?.into_iter().collect();
    let reserved: HashSet<_> = pool
        .protected
        .par_iter()
        .map(|p| prompts(p))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let s1 = read_ids(&dir.join("s1.idx"))?;
    let s2 = read_ids(&dir.join("decay.idx"))?;
    let old = read_ids(&dir.join("old.idx"))?;
    eprintln!(
        "loaded {} + {} stage keys and {} CPT keys, {} downstream, {} bank",
        s1.len(),
        s2.len(),
        old.len(),
        reserved.len(),
        bank.len()
    );
    let families = families(&pool.synthetic, &s1, &s2, &reserved)?;
    eprintln!(
        "{} synthetic rows, {} trained parent keys",
        families.rows.len(),
        families.trained.len()
    );
    let mut seen = HashSet::new();
    let mut report = Report {
        reserved_prompts: reserved.len(),
        bank_prompts: bank.len(),
        synthetic_rows: families.rows.len(),
        trained_parent_keys: families.trained.len(),
        ..Report::default()
    };
    let mut w =
        BufWriter::with_capacity(1 << 20, File::create_new(dir.join(format!("{run}.tsv")))?);
    writeln!(
        w,
        "file\tline\ttokens\tlane\told\treserved\tbank\tproblem\ttext_id\tkeyed\tparent"
    )?;
    let width = rayon::current_num_threads().min(16);
    for (chunk, paths) in pool.paths.chunks(width).enumerate() {
        let parts: Result<Vec<_>> = paths
            .par_iter()
            .map(|p| {
                extract(p, &s1, &s2, &old, &reserved, &bank, &families)
                    .with_context(|| p.display().to_string())
            })
            .collect();
        for (j, part) in parts?.into_iter().enumerate() {
            if part.source.is_empty() {
                continue;
            }
            let file = chunk * width + j;
            let src = report.by_source.entry(part.source).or_default();
            for (k, v) in part.counts {
                let c = src.entry(k).or_default();
                c.rows += v.rows;
                c.tokens += v.tokens;
            }
            for x in part.candidates {
                if matches(&seen, x.doc, x.q, x.a) || seen.contains(&x.parent) {
                    add(src, "duplicate_in_pool", x.tokens);
                    continue;
                }
                if x.parent != 0 {
                    seen.insert(x.parent);
                }
                seen.insert(x.doc);
                if x.q != x.doc {
                    seen.insert(x.q);
                }
                if x.a != 0 {
                    seen.insert(x.a);
                }
                let lane = report.lanes.entry(x.lane.into()).or_default();
                for counts in [src as &mut _, lane] {
                    add(counts, "unique", x.tokens);
                    if x.proxy {
                        add(counts, "keyed", x.tokens);
                    }
                    if !x.old {
                        add(counts, "without_cpt", x.tokens);
                    }
                    if !x.reserved && !x.bank {
                        add(counts, "unreserved", x.tokens);
                        if !x.old {
                            add(counts, "unused", x.tokens);
                        }
                    }
                }
                writeln!(
                    w,
                    "{file}\t{}\t{}\t{}\t{}\t{}\t{}\t{:032x}\t{:032x}\t{}\t{:032x}",
                    x.line,
                    x.tokens,
                    x.lane,
                    u8::from(x.old),
                    u8::from(x.reserved),
                    u8::from(x.bank),
                    x.q,
                    x.doc,
                    u8::from(x.proxy),
                    x.parent
                )?;
            }
        }
        eprintln!(
            "{} / {} files in {:.1}s",
            chunk * width + paths.len(),
            pool.paths.len(),
            start.elapsed().as_secs_f32()
        );
    }
    w.flush()?;
    serde_json::to_writer_pretty(File::create_new(dir.join(format!("{run}.json")))?, &report)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("index") if args.len() == 4 => index(Path::new(&args[2]), Path::new(&args[3])),
        Some("audit") if args.len() == 4 => audit(Path::new(&args[2]), &args[3]),
        _ => bail!("index input.parquet output.idx | audit directory run"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variations_keep_problem_identity() {
        let a = "### Problem\n What is A + B?\n\n### Starter Code\npass\n\n### Solution\n1";
        let b = "### Problem\nwhat is a+b?\n\n### Analysis\ntry\n\n### Solution\n2";
        let c = "### Question:\nWhat is a + b?\n\n### Format: python\n\n### Answer:\n";
        assert_eq!(key("s2:comp:rstar", a, 1), key("cpt:algo:ocr1", b, 2));
        assert_eq!(key("s2:comp:rstar", a, 1), norm(question(c).unwrap()));
        assert_ne!(norm("x<2"), norm("x>2"));
        assert_eq!(
            key("s1:comp:ocr2", "### Problem\n-\n\n### Analysis\nabc", 7),
            0
        );
    }
    #[test]
    fn family_aliases_and_documents() {
        assert_eq!(
            alias("s2:comp:cf_cots", "2/A"),
            alias("cpt:algo:cf_editorials_py", "2/A")
        );
        assert_ne!(
            alias("s2:comp:cf_cots", "2/A"),
            alias("s1:comp:kodcode", "2/A")
        );
        assert_eq!(key("s2:nat:en", "article", 27), 27);
        let q = "Implement a function to count the non-empty intervals in this given list.";
        assert_eq!(
            key("s2:l3:py", &format!("\"\"\"\n{q}\n\"\"\"\ndef f(): ..."), 3),
            norm(q)
        );
    }
    #[test]
    fn assertion_does_not_qualify_as_test() {
        let mut r = Row {
            text: "def f(n): return n\nassert f(2)==2".into(),
            text_id: "".into(),
            component_id: "cpt:exec:py_trace_and_unittest".into(),
            language: "py".into(),
            source_id: "x".into(),
            token_count: 200,
            upstream_shard: "x".into(),
        };
        assert_eq!(lane(&r), "python_function");
        r.text.push_str("\n### Unit Tests\n");
        assert_eq!(lane(&r), "scaffold_or_image");
    }
}

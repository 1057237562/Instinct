//! Validate complete documents, tokenize and cache independently of the final mix.
//! See cpt_v4_scan for the input contract.
#[allow(dead_code)]
mod scan {
    include!("cpt_v4_scan.rs");
}
use anyhow::{ensure, Result};
use rayon::prelude::*;
use scan::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tokenizers::{Model, NormalizedString, Normalizer, Tokenizer};
// Same V3 NFC and BPE model, caching byte-level pre-token pieces per worker. The
// only lookahead in the V3 split pattern leaves one whitespace before non-space.
struct Encoder {
    tok: Tokenizer,
    cache: HashMap<String, Vec<u16>>,
    bytes: [char; 256],
    rx: regex::Regex,
}
impl Encoder {
    fn new() -> Self {
        let b = fs::read("model_v3/tokenizer.json").unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            "4774457d1de929f330bfad5d1ff5f05b66126f648cc70b2ef3e48dc3192f929b"
        );
        let tok = Tokenizer::from_bytes(&b).unwrap();
        let mut n = 256;
        let bytes = std::array::from_fn(|i| {
            if matches!(i,33..=126|161..=172|174..=255) {
                i as u8 as char
            } else {
                n += 1;
                char::from_u32(n - 1).unwrap()
            }
        });
        let rx=regex::Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\\[A-Za-z]+|[ _]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\\]+[\r\n]*| ?\\+[\r\n]*|\s*[\r\n]+|\s+").unwrap();
        Self {
            tok,
            cache: HashMap::new(),
            bytes,
            rx,
        }
    }
    fn ids(&mut self, text: &str, check: bool) -> Vec<u16> {
        let mut ns;
        let s = if text.is_ascii() {
            text
        } else {
            ns = NormalizedString::from(text);
            self.tok
                .get_normalizer()
                .unwrap()
                .normalize(&mut ns)
                .unwrap();
            ns.get()
        };
        let mut ids = Vec::with_capacity(s.len() / 3 + 100);
        ids.push(1);
        let mut pos = 0;
        while pos < s.len() {
            let m = self.rx.find_at(s, pos).unwrap();
            assert_eq!(m.start(), pos);
            let mut end = m.end();
            if end - pos > 1 && end < s.len() {
                let last = m.as_str().chars().next_back().unwrap();
                if last.is_whitespace()
                    && last != '\n'
                    && last != '\r'
                    && end - pos > last.len_utf8()
                {
                    end -= last.len_utf8();
                }
            }
            let chunk = &s[pos..end];
            if let Some(v) = self.cache.get(chunk) {
                ids.extend_from_slice(v)
            } else {
                let mapped: String = chunk.bytes().map(|b| self.bytes[b as usize]).collect();
                let toks = self
                    .tok
                    .get_model()
                    .tokenize(&mapped)
                    .unwrap()
                    .into_iter()
                    .map(|t| u16::try_from(t.id).unwrap())
                    .collect::<Vec<_>>();
                ids.extend_from_slice(&toks);
                if self.cache.len() < 90000 && chunk.len() <= 64 {
                    self.cache.insert(chunk.to_string(), toks);
                }
            }
            pos = end;
        }
        if check {
            let oracle = self.tok.encode(text, false).unwrap();
            assert!(
                ids[1..]
                    .iter()
                    .map(|&x| x as u32)
                    .eq(oracle.get_ids().iter().copied()),
                "BPE mismatch: {} vs {}",
                ids.len() - 1,
                oracle.len()
            );
        }
        ids.push(2);
        ids
    }
}
thread_local! {static ENC: RefCell<Encoder>=RefCell::new(Encoder::new());}
fn encode(s: &str, check: bool) -> Vec<u16> {
    ENC.with(|e| e.borrow_mut().ids(s, check))
}
fn format_doc(q: &str, r: &str, a: &str) -> String {
    let mut s = format!("### Problem\n{q}\n\n");
    if !r.is_empty() {
        s.push_str("### Analysis\n");
        s.push_str(r);
        s.push_str("\n\n");
    }
    s.push_str("### Solution\n");
    s.push_str(a);
    s
}
#[path = "cpt_v4/assembly.rs"]
mod assembly;
#[path = "cpt_v4/lessons.rs"]
mod lessons;
#[path = "cpt_v4/select.rs"]
mod select;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "audit" {
        return assembly::audit();
    }
    if args[1] == "assemble" {
        return assembly::assemble();
    }
    if args[1] == "select" {
        return select::run(args[2].parse()?, args[3].parse()?);
    }
    let ho = load_holdouts()?;
    let id = v3::quality::IdentityFilter::new();
    let t = Instant::now();
    for tag in std::env::args().skip(1) {
        if tag == "lessons" {
            lessons::run(&ho, &id)?;
            continue;
        }
        if tag == "lessons_extra" {
            lessons::run_extra(&ho, &id)?;
            continue;
        }
        let dir = format!("{WORK}/{tag}");
        let cfg: Value = serde_json::from_reader(File::open(format!("{dir}/scan.json"))?)?;
        let parts = cfg["parts"].as_array().unwrap();
        let cnt = AtomicUsize::new(0);
        let tokens = AtomicUsize::new(0);
        let start = Instant::now();
        let is_py_tag = !matches!(tag.as_str(), "ud_cpp" | "codeio" | "ud_math");
        let reports=parts.par_iter().enumerate().map(|(i,part)|->Result<Value>{
            let prefix=format!("{dir}/{i:04}");
            let mut raw=BufWriter::with_capacity(1<<20,File::create(format!("{prefix}.u16"))?);
            let mut ix=BufWriter::new(File::create(format!("{prefix}.valid"))?);
            let mut ast=BufWriter::new(File::create(format!("{prefix}.ast"))?);
            let mut drops=BTreeMap::new();let mut rewrites=BTreeMap::new();
            let mut total=0;let mut deep=0;let mut n=0;let mut kept=0;let mut checks=0;
            let mut dedup=HashSet::new();let mut pos=0;
            for line in BufReader::with_capacity(1<<20,File::open(format!("{prefix}.pool"))?).lines(){
                let line=line?;let v:Value=serde_json::from_str(&line)?;
                let offset=pos;pos+=line.len()+1;n+=1;
                let st=|k:&str|v[k].as_str().unwrap();
                let (q,mut r,a)=(st("q"),st("r"),st("a"));
                let (prompt,code,fam)=(st("prompt"),st("code"),st("family"));
                let lines=v["lines"].as_u64().unwrap();
                if !dedup.insert(code.to_string()){*drops.entry("duplicate_code").or_insert(0usize)+=1;continue}
                if ho.is_contaminated_assistant(a){*drops.entry("holdout_solution").or_insert(0usize)+=1;continue;}
                let mut family=fam;
                if !r.is_empty(){
                    let reason=if let Err(why)=v3::quality::check_reasoning_quality(r,true){Some(why)}
                        else if ho.is_contaminated_assistant(r){Some("holdout_analysis")}
                        else if v3::quality::has_refusal_or_missing_ctx(r){Some("refusal")}
                        else{None};
                    if let Some(reason)=reason{*rewrites.entry(reason).or_insert(0usize)+=1;r="";}
                }
                let mut doc=format_doc(q,r,a);
                let check=kept==0||n%1024==0;
                let mut ids=encode(&doc,check);
                if ids.len()>16384 && !r.is_empty(){
                    *rewrites.entry("analysis_over_context").or_insert(0usize)+=1;
                    r="";doc=format_doc(q,r,a);ids=encode(&doc,check);
                }
                if !(192..=16384).contains(&ids.len()){*drops.entry("length").or_insert(0usize)+=1;continue;}
                if ids[1..ids.len()-1].iter().any(|&x|!(36..24576).contains(&x))||id.is_contaminated(&doc,false)||forbidden(&doc){*drops.entry("control_or_identity").or_insert(0usize)+=1;continue;}
                if !r.is_empty() && matches!(fam,"other"|"counting"){family=scan::family(r);}
                if !r.is_empty(){deep+=1}
                if check{checks+=1}
                let uid=format!("{:032x}",hash(doc.as_bytes()));
                let nb=ids.len();
                let bin=ids.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
                raw.write_all(&bin)?;
                writeln!(ix,"{offset}\t{}\t{prompt}\t{code}\t{}\t{family}\t{lines}\t{}\t{}\t{}\t{total}\t{nb}\t{uid}",line.len(),st("norm"),q.len(),a.len(),r.len())?;
                if is_py_tag {
                    writeln!(ast,"{}",json!({"idx":kept,"content":a}))?;
                }
                total+=nb;kept+=1;
            }
            ensure!(part["kept"].as_u64()==Some(n as u64));
            ix.flush()?;ast.flush()?;raw.flush()?;
            let nt=tokens.fetch_add(total,Ordering::Relaxed)+total;
            let c=cnt.fetch_add(1,Ordering::Relaxed)+1;
            if c%12==0||c==parts.len(){eprintln!("{tag} {c}/{} {:.1}s {} tokens {:.2}M/s",parts.len(),start.elapsed().as_secs_f64(),nt,nt as f64/1e6/start.elapsed().as_secs_f64());}
            Ok(json!({"kept":kept,"tokens":total,"deep":deep,"drops":drops,"rewrite":rewrites,"tokenizer_checks":checks,"py":is_py_tag}))
        }).collect::<Result<Vec<_>>>()?;
        fs::write(
            format!("{dir}/valid.json"),
            serde_json::to_vec_pretty(
                &json!({"parts":reports,"elapsed":start.elapsed().as_secs_f64(),"total":tokens.into_inner(),"identity":id.keyword_hit_report()}),
            )?,
        )?;
        eprintln!("completed {tag} {:.1}s", t.elapsed().as_secs_f64());
    }
    Ok(())
}

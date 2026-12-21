mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use anyhow::{Context, Result};
use clap::Parser;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use v3::decontam::{hash_words, is_cjk, normalize_words_v3, V3DecontamIndex};
use v3::quality::check_reasoning_quality;

#[derive(Parser, Debug)]
struct Args {
    /// Directory containing train_jsonl/ and provenance/
    #[arg(long)]
    sft_dir: PathBuf,
    /// Holdouts JSONL
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    /// Optional RLVR train/val JSONLs to check overlap
    #[arg(long)]
    rlvr_dir: Option<PathBuf>,
    /// Output JSON report path
    #[arg(long)]
    out_json: PathBuf,
    /// Rayon threads
    #[arg(long, default_value_t = 24)]
    threads: usize,
}

// Expanded identity / commercial / cutoff patterns (broader than v3/quality.rs)
const EXPANDED_IDENTITY_PATS: &[&str] = &[
    // Vendor & model self-ID
    "as an ai language model",
    "as a large language model",
    "as an artificial intelligence",
    "i am an ai assistant",
    "i am an ai language model",
    "i'm an ai language model",
    "i'm a large language model",
    "i am a large language model",
    "openai",
    "chatgpt",
    "gpt-3.5",
    "gpt-4",
    "gpt-4o",
    "anthropic",
    "i am claude",
    "i'm claude",
    "deepseek",
    "qwen",
    "qwq",
    "通义千问",
    "千问",
    "alibaba cloud",
    "阿里云",
    "minicpm",
    "openbmb",
    "modelbest",
    "面壁智能",
    "小钢炮",
    "liquid ai",
    "google ai",
    "google deepmind",
    "i am gemini",
    "i'm gemini",
    "bard",
    "meta ai",
    "llama 3",
    "llama-3",
    "mistral ai",
    "kimi",
    "moonshot ai",
    "智谱",
    "chatglm",
    "文心一言",
    "讯飞星火",
    "腾讯混元",
    "华为盘古",
    "豆包",
    "字节跳动",
    "百川智能",
    "书生浦语",
    "internlm",
    "零一万物",
    "created by google",
    "developed by google",
    "created by openai",
    "developed by openai",
    "created by meta",
    "developed by meta",
    "created by anthropic",
    "developed by anthropic",
    "created by alibaba",
    "developed by alibaba",
    "my knowledge cutoff",
    "knowledge cutoff",
    "cut-off date",
    "cutoff date",
    "last knowledge update",
    "instinctv1",
    "instinctv2",
    "instinct-v1",
    "instinct-v2",
];

// Refusal / missing-context / unable-to-browse boilerplate
const REFUSAL_MISSING_PATS: &[&str] = &[
    "please provide the text",
    "please provide the passage",
    "please provide the article",
    "please provide the code",
    "please share the text",
    "please paste the",
    "you didn't provide",
    "you haven't provided",
    "you did not provide",
    "no text was provided",
    "without the provided text",
    "i don't have access to the internet",
    "i do not have access to the internet",
    "i cannot browse the internet",
    "i can't browse the internet",
    "i don't have access to real-time",
    "i do not have access to real-time",
    "i cannot access external",
    "i cannot view images",
    "i cannot see the image",
    "i can't see the image",
    "i'm unable to view images",
    "sorry, i cannot assist",
    "i'm sorry, but i cannot",
    "i apologize, but i cannot",
    "cannot fulfill this request",
];

// Invisible editorial / hidden hint reference
const EDITORIAL_PATS: &[&str] = &[
    "the editorial",
    "editorial says",
    "editorial suggests",
    "editorial explains",
    "editorial gives",
    "editorial states",
    "editorial mentions",
    "editorial approach",
    "editorial solution",
    "editorial's",
    "according to the editorial",
    "from the editorial",
    "in the editorial",
    "given editorial",
    "provided editorial",
    "the tutorial says",
    "the hint says",
    "from the hint",
    "given hint",
];

// Image / figure / Asymptote dependency
const IMAGE_DEP_PATS: &[&str] = &[
    "![",
    "<img ",
    "[asy]",
    "\\includegraphics",
    "see the figure",
    "shown in the figure",
    "in the figure below",
    "in the diagram below",
    "shown in the diagram",
    "in the picture below",
    "shown in the picture",
    "as shown in figure",
    "attached image",
    "from the graph below",
];

// Special / raw control tokens
const SPECIAL_TOK_PATS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|assistant|>",
    "<|user|>",
    "<|system|>",
    "[inst]",
    "[/inst]",
    "<<sys>>",
    "<</sys>>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<tools>",
    "</tools>",
    "/no_think",
    "/think",
];

// Non-Python code fence headers
const NON_PY_FENCE_PATS: &[&str] = &[
    "```cpp",
    "```c++",
    "```java",
    "```javascript",
    "```typescript",
    "```js\n",
    "```ts\n",
    "```jsx",
    "```tsx",
    "```rust",
    "```go\n",
    "```golang",
    "```csharp",
    "```c#",
    "```cs\n",
    "```php",
    "```ruby",
    "```swift",
    "```kotlin",
    "```scala",
    "```perl",
    "```lua",
    "```dart",
    "```matlab",
    "```sql",
    "```html",
    "```css",
    "```bash",
    "```shell",
    "```sh\n",
    "```powershell",
    "```c\n",
    "```r\n",
];

// Placeholder / stub patterns inside assistant code
const STUB_PATS: &[&str] = &[
    "# your code here",
    "# write your code",
    "# todo:",
    "# todo ",
    "raise notimplementederror",
    "# implement here",
    "# add your code",
    "# fill in",
];

const GIVE_UP_PATS: &[&str] = &[
    "i give up",
    "i'm completely stuck",
    "i am completely stuck",
    "i cannot solve this",
    "i can't solve this",
    "this is impossible to solve",
];

fn def_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^\s*(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(").unwrap())
}

fn fenced_blocks_with_lang(s: &str) -> (Vec<(String, String)>, bool) {
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut lang = String::new();
    let mut cur = String::new();
    for line in s.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            if in_block {
                blocks.push((std::mem::take(&mut lang), std::mem::take(&mut cur)));
                in_block = false;
            } else {
                in_block = true;
                lang = t.trim_start_matches('`').trim().to_lowercase();
                cur.clear();
            }
        } else if in_block {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    (blocks, in_block) // in_block == true => unclosed fence!
}

fn cjk_stats(s: &str) -> (usize, usize) {
    let mut cjk = 0usize;
    let mut non_ws = 0usize;
    for ch in s.chars() {
        if !ch.is_whitespace() {
            non_ws += 1;
            if is_cjk(ch) {
                cjk += 1;
            }
        }
    }
    (cjk, non_ws)
}

fn has_content_repetition(s: &str) -> bool {
    if s.len() < 400 {
        return false;
    }
    // Consecutive identical non-empty lines (>= 16 chars, >= 4x)
    let mut prev = "";
    let mut run = 0usize;
    let mut line_cnt: HashMap<&str, usize> = HashMap::new();
    for line in s.lines() {
        let t = line.trim();
        if t.len() >= 16 {
            if t == prev {
                run += 1;
                if run >= 4 {
                    return true;
                }
            } else {
                prev = t;
                run = 1;
            }
        }
        if t.len() >= 40 {
            let c = line_cnt.entry(t).or_insert(0);
            *c += 1;
            if *c >= 6 {
                return true;
            }
        }
    }
    // Check 5-gram uniqueness on non-code-heavy long prose or tail 256 words
    let words = normalize_words_v3(s);
    if words.len() >= 300 {
        let tail = &words[words.len() - 256..];
        let tot = tail.len() - 4;
        let mut uniq = HashSet::with_capacity(tot);
        for w in tail.windows(5) {
            uniq.insert(hash_words(w));
        }
        if (uniq.len() as f64 / tot as f64) < 0.55 {
            return true;
        }
    }
    false
}

fn is_bad_commit_prompt(user: &str) -> bool {
    // Format from sources.rs:
    // Update `<fname>` to satisfy this change request / bug fix: <subj>\n\n```python
    let Some(first_line) = user.lines().next() else {
        return false;
    };
    let Some(pos) = first_line.find("bug fix: ") else {
        return false;
    };
    let subj = first_line[pos + "bug fix: ".len()..].trim();
    let subj_l = subj.to_lowercase();
    let words: Vec<&str> = subj.split_whitespace().collect();
    if words.len() <= 2 && subj.len() < 18 {
        return true;
    }
    const VAGUE_EXACT: &[&str] = &[
        "fix", "fixes", "fixed", "bugfix", "bug fix", "fix bug", "fix bugs",
        "update", "updates", "updated", "cleanup", "clean up", "refactor",
        "refactoring", "wip", "test", "tests", "testing", "minor", "minor fix",
        "minor fixes", "misc", "changes", "small fix", "quick fix", "hotfix",
        "fix tests", "fix test", "update code", "code cleanup", "lint",
        "linting", "formatting", "format", "style", "docs", "doc", "initial commit",
        "first commit", "remove unused", "add tests", "fix issue", "fix error",
    ];
    if VAGUE_EXACT.contains(&subj_l.as_str()) {
        return true;
    }
    if subj_l.starts_with("merge ")
        || subj_l.starts_with("revert ")
        || subj_l.starts_with("wip")
        || subj_l.starts_with("fix #")
        || subj_l.starts_with("fixes #")
        || subj_l.starts_with("close #")
        || subj_l.starts_with("closes #")
        || subj_l.starts_with("bump ")
        || subj_l.contains("migrations/")
        || first_line.contains("migrations/")
        || first_line.contains("_pb2.py")
        || first_line.contains("setup.py")
        || first_line.contains("__about__.py")
        || first_line.contains("_version.py")
    {
        return true;
    }
    false
}

fn load_rlvr_prompts(dir: &Path) -> HashSet<u64> {
    let mut set = HashSet::new();
    for fname in ["code_train.jsonl", "code_val_verified.jsonl"] {
        let p = dir.join(fname);
        let Ok(f) = File::open(&p) else { continue };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
            for key in ["question", "prompt", "problem", "user"] {
                if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                    let w = normalize_words_v3(s);
                    if w.len() >= 8 {
                        set.insert(hash_words(&w));
                    }
                }
            }
            if let Some(convs) = v.get("conversations").and_then(|x| x.as_array()) {
                for m in convs {
                    if m.get("role").and_then(|r| r.as_str()) == Some("user") {
                        if let Some(s) = m.get("content").and_then(|x| x.as_str()) {
                            let w = normalize_words_v3(s);
                            if w.len() >= 8 {
                                set.insert(hash_words(&w));
                            }
                        }
                    }
                }
            }
        }
    }
    set
}

#[derive(Default)]
struct Agg {
    rows: usize,
    tokens: usize,
    flag_counts: BTreeMap<String, usize>,
    flag_tokens: BTreeMap<String, usize>,
    by_source_rows: BTreeMap<String, usize>,
    by_source_tokens: BTreeMap<String, usize>,
    by_source_flags: BTreeMap<String, BTreeMap<String, usize>>,
    by_lane_rows: BTreeMap<String, usize>,
    by_lane_flags: BTreeMap<String, BTreeMap<String, usize>>,
    pat_hits: BTreeMap<String, usize>,
    examples: BTreeMap<String, Vec<Value>>,
    any_flagged_rows: usize,
    any_flagged_tokens: usize,
}

impl Agg {
    fn merge(&mut self, other: Agg) {
        self.rows += other.rows;
        self.tokens += other.tokens;
        self.any_flagged_rows += other.any_flagged_rows;
        self.any_flagged_tokens += other.any_flagged_tokens;
        for (k, v) in other.flag_counts {
            *self.flag_counts.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.flag_tokens {
            *self.flag_tokens.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.by_source_rows {
            *self.by_source_rows.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.by_source_tokens {
            *self.by_source_tokens.entry(k).or_insert(0) += v;
        }
        for (s, m) in other.by_source_flags {
            let e = self.by_source_flags.entry(s).or_default();
            for (k, v) in m {
                *e.entry(k).or_insert(0) += v;
            }
        }
        for (k, v) in other.by_lane_rows {
            *self.by_lane_rows.entry(k).or_insert(0) += v;
        }
        for (l, m) in other.by_lane_flags {
            let e = self.by_lane_flags.entry(l).or_default();
            for (k, v) in m {
                *e.entry(k).or_insert(0) += v;
            }
        }
        for (k, v) in other.pat_hits {
            *self.pat_hits.entry(k).or_insert(0) += v;
        }
        for (k, exs) in other.examples {
            let e = self.examples.entry(k).or_default();
            for ex in exs {
                if e.len() < 4 {
                    e.push(ex);
                }
            }
        }
    }
}

fn build_ac(pats: &[&str]) -> AhoCorasick {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(pats)
        .unwrap()
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()
        .ok();
    let t0 = Instant::now();

    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let rlvr_hashes = args
        .rlvr_dir
        .as_deref()
        .map(load_rlvr_prompts)
        .unwrap_or_default();

    let id_ac = build_ac(EXPANDED_IDENTITY_PATS);
    let ref_ac = build_ac(REFUSAL_MISSING_PATS);
    let ed_ac = build_ac(EDITORIAL_PATS);
    let img_ac = build_ac(IMAGE_DEP_PATS);
    let sp_ac = build_ac(SPECIAL_TOK_PATS);
    let nonpy_ac = build_ac(NON_PY_FENCE_PATS);
    let stub_ac = build_ac(STUB_PATS);
    let giveup_ac = build_ac(GIVE_UP_PATS);

    let train_dir = args.sft_dir.join("train_jsonl");
    let prov_dir = args.sft_dir.join("provenance");
    let mut shard_files: Vec<PathBuf> = fs::read_dir(&train_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jsonl"))
        .collect();
    shard_files.sort();

    // Also track global exact conversation hashes & problem_hashes
    let dup_conv: Mutex<HashSet<u64>> = Mutex::new(HashSet::new());
    let dup_conv_count: Mutex<usize> = Mutex::new(0);

    let partials: Vec<Agg> = shard_files
        .par_iter()
        .map(|tp| {
            let mut agg = Agg::default();
            let fname = tp.file_name().unwrap();
            let pp = prov_dir.join(fname);
            let tf = File::open(tp).expect("open train shard");
            let pf = File::open(&pp).expect("open prov shard");
            let mut local_hashes: Vec<u64> = Vec::new();

            for (row_i, (tl, pl)) in BufReader::with_capacity(2 << 20, tf)
                .lines()
                .zip(BufReader::with_capacity(1 << 20, pf).lines())
                .enumerate()
            {
                let (Ok(tl), Ok(pl)) = (tl, pl) else { continue };
                if tl.trim().is_empty() { continue; }
                let pv: Value = serde_json::from_str(&pl).unwrap_or(json!({}));
                let lane = pv.get("lane").and_then(|x| x.as_str()).unwrap_or("unknown").to_string();
                let source = pv.get("source").and_then(|x| x.as_str()).unwrap_or("unknown").to_string();
                let tokens = pv.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let is_anchor = source.starts_with("authored:identity");
                let is_code_lane = lane.starts_with("compcode_") || lane == "python_general_code";
                let is_math_lane = lane == "math_reasoning_combo";
                let is_tool_lane = lane == "tool_calling";
                let is_zh_lane = lane == "zh_bilingual";

                agg.rows += 1;
                agg.tokens += tokens;
                *agg.by_source_rows.entry(source.clone()).or_insert(0) += 1;
                *agg.by_source_tokens.entry(source.clone()).or_insert(0) += tokens;
                *agg.by_lane_rows.entry(lane.clone()).or_insert(0) += 1;

                // Exact conv hash
                let h = hash_words(&[tl.clone()]);
                local_hashes.push(h);

                let Ok(tv) = serde_json::from_str::<Value>(&tl) else {
                    *agg.flag_counts.entry("bad_json".into()).or_insert(0) += 1;
                    continue;
                };
                let Some(convs) = tv.get("conversations").and_then(|x| x.as_array()) else {
                    *agg.flag_counts.entry("missing_convs".into()).or_insert(0) += 1;
                    continue;
                };

                let mut flags: Vec<String> = Vec::new();
                let mut flag_detail: HashMap<String, String> = HashMap::new();
                let mut add_flag = |name: &str, detail: String| {
                    if !flags.iter().any(|f| f == name) {
                        flags.push(name.to_string());
                        flag_detail.insert(name.to_string(), detail);
                    }
                };

                // Extract declared tool names if system has tools
                let mut declared_tools: HashSet<String> = HashSet::new();
                let mut has_system_tools = false;
                let mut prev_role = String::new();
                let mut pending_tool_calls = 0usize;
                let mut first_user = String::new();
                let mut last_answer = String::new();
                let mut last_rc = String::new();
                let mut any_think = false;
                let mut asst_turns = 0usize;

                for (mi, m) in convs.iter().enumerate() {
                    let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
                    let content = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
                    let rc = m.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
                    let tools_s = m.get("tools").and_then(|x| x.as_str()).unwrap_or("");
                    let tc_s = m.get("tool_calls").and_then(|x| x.as_str()).unwrap_or("");

                    // Role checks
                    if mi > 0 && role == prev_role && role != "tool" {
                        add_flag("consec_same_role", format!("role={role} at turn {mi}"));
                    }
                    if role == "tool" && pending_tool_calls == 0 {
                        add_flag("orphan_tool_turn", format!("tool turn without pending tool_call at turn {mi}"));
                    }
                    if role == "tool" && pending_tool_calls > 0 {
                        pending_tool_calls = pending_tool_calls.saturating_sub(1);
                    }
                    if role == "user" && first_user.is_empty() {
                        first_user = content.to_string();
                    }
                    if !tools_s.is_empty() {
                        has_system_tools = true;
                        match serde_json::from_str::<Value>(tools_s) {
                            Ok(Value::Array(arr)) => {
                                for item in arr {
                                    if let Some(n) = item
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(|x| x.as_str())
                                    {
                                        declared_tools.insert(n.to_string());
                                    }
                                }
                            }
                            _ => add_flag("bad_tools_json", tools_s.chars().take(120).collect()),
                        }
                    }

                    // Special token & encoding checks across content + rc
                    for (field_name, txt) in [("content", content), ("rc", rc)] {
                        if txt.is_empty() {
                            continue;
                        }
                        if txt.contains('\u{FFFD}') || txt.contains('\0') {
                            add_flag("unicode_corrupt", format!("{field_name} has FFFD/NUL"));
                        }
                        if let Some(mat) = sp_ac.find(txt) {
                            let pat = SPECIAL_TOK_PATS[mat.pattern().as_usize()];
                            // Skip harmless `/think` inside URLs or file paths only? No, log exact pattern!
                            let is_url_slash = (pat == "/think" || pat == "/no_think")
                                && txt.as_bytes().get(mat.start().saturating_sub(1)).map(|&b| b.is_ascii_alphanumeric()).unwrap_or(false);
                            if !is_url_slash {
                                *agg.pat_hits.entry(format!("special:{pat}")).or_insert(0) += 1;
                                add_flag("special_token_leak", format!("{field_name} has `{pat}`"));
                            }
                        }
                    }

                    // Full-conversation decontamination (skip authored identity anchors)
                    if !is_anchor {
                        if role == "user" && mi > 0 && decontam.is_contaminated(content, None) {
                            add_flag("decontam_later_user", content.chars().take(120).collect());
                        }
                        if role == "user" && mi <= 1 && decontam.is_contaminated(content, None) {
                            add_flag("decontam_first_user", content.chars().take(120).collect());
                        }
                        if role == "assistant" {
                            if decontam.is_contaminated_assistant(content) {
                                add_flag("decontam_asst_content", content.chars().take(120).collect());
                            }
                            if !rc.is_empty() && decontam.is_contaminated_assistant(rc) {
                                add_flag("decontam_asst_rc", rc.chars().take(120).collect());
                            }
                        }
                    }

                    // Identity, refusal, editorial, image checks
                    if !is_anchor {
                        if role == "assistant" {
                            for (fnm, txt) in [("content", content), ("rc", rc)] {
                                if txt.is_empty() { continue; }
                                if let Some(mat) = id_ac.find(txt) {
                                    let pat = EXPANDED_IDENTITY_PATS[mat.pattern().as_usize()];
                                    *agg.pat_hits.entry(format!("id:{pat}")).or_insert(0) += 1;
                                    let s = txt.floor_char_boundary(mat.start().saturating_sub(40));
                                    let e = txt.ceil_char_boundary((mat.end() + 60).min(txt.len()));
                                    add_flag("identity_leak_expanded", format!("{fnm}[{pat}]: {}", &txt[s..e]));
                                }
                                if let Some(mat) = ref_ac.find(txt) {
                                    let pat = REFUSAL_MISSING_PATS[mat.pattern().as_usize()];
                                    *agg.pat_hits.entry(format!("refusal:{pat}")).or_insert(0) += 1;
                                    let s = txt.floor_char_boundary(mat.start().saturating_sub(40));
                                    let e = txt.ceil_char_boundary((mat.end() + 60).min(txt.len()));
                                    add_flag("refusal_or_missing_ctx", format!("{fnm}[{pat}]: {}", &txt[s..e]));
                                }
                                if let Some(mat) = ed_ac.find(txt) {
                                    let pat = EDITORIAL_PATS[mat.pattern().as_usize()];
                                    *agg.pat_hits.entry(format!("editorial:{pat}")).or_insert(0) += 1;
                                    let s = txt.floor_char_boundary(mat.start().saturating_sub(40));
                                    let e = txt.ceil_char_boundary((mat.end() + 60).min(txt.len()));
                                    add_flag("editorial_leak", format!("{fnm}[{pat}]: {}", &txt[s..e]));
                                }
                                if let Some(mat) = giveup_ac.find(txt) {
                                    let pat = GIVE_UP_PATS[mat.pattern().as_usize()];
                                    add_flag("give_up_trace", format!("{fnm}[{pat}]"));
                                }
                            }
                        } else if role == "user" {
                            if let Some(mat) = img_ac.find(content) {
                                let pat = IMAGE_DEP_PATS[mat.pattern().as_usize()];
                                *agg.pat_hits.entry(format!("img:{pat}")).or_insert(0) += 1;
                                let s = content.floor_char_boundary(mat.start().saturating_sub(30));
                                let e = content.ceil_char_boundary((mat.end() + 60).min(content.len()));
                                add_flag("image_or_diagram_dep", format!("user[{pat}]: {}", &content[s..e]));
                            }
                        }
                    }

                    if role == "assistant" {
                        asst_turns += 1;
                        last_answer = content.to_string();
                        if !rc.is_empty() {
                            any_think = true;
                            last_rc = rc.to_string();
                            // Check reasoning quality on EVERY assistant turn (catches multi-turn skips!)
                            if let Err(reason) = check_reasoning_quality(rc, false) {
                                add_flag("rc_quality_fail_any_turn", format!("turn={mi} err={reason}"));
                            }
                            if rc.len() < 40 && !is_anchor {
                                add_flag("rc_tiny", format!("len={}", rc.len()));
                            }
                        }
                        if content.trim().is_empty() && tc_s.is_empty() {
                            add_flag("empty_assistant", format!("turn={mi}"));
                        }
                        // Unclosed code fence in content
                        let (_, unclosed_c) = fenced_blocks_with_lang(content);
                        if unclosed_c {
                            add_flag("unclosed_fence_content", content.chars().rev().take(120).collect::<String>().chars().rev().collect());
                        }
                        if has_content_repetition(content) {
                            add_flag("content_repetition", content.chars().rev().take(140).collect::<String>().chars().rev().collect());
                        }
                        // Tool call validation
                        if !tc_s.is_empty() {
                            match serde_json::from_str::<Value>(tc_s) {
                                Ok(Value::Array(arr)) => {
                                    pending_tool_calls = arr.len();
                                    for call in arr {
                                        let fname_opt = call
                                            .get("function")
                                            .and_then(|f| f.get("name"))
                                            .and_then(|x| x.as_str());
                                        match fname_opt {
                                            Some(fnm) => {
                                                if has_system_tools && !declared_tools.contains(fnm) {
                                                    add_flag("undeclared_tool_call", format!("called `{fnm}` not in {:?}", declared_tools));
                                                }
                                            }
                                            None => add_flag("bad_tool_call_schema", tc_s.chars().take(120).collect()),
                                        }
                                    }
                                }
                                _ => add_flag("bad_tool_call_json", tc_s.chars().take(120).collect()),
                            }
                        }
                    }

                    prev_role = role.to_string();
                }

                if pending_tool_calls > 0 && is_tool_lane {
                    // Acceptable if final turn is a tool call awaiting execution
                }

                // RLVR overlap check
                if !rlvr_hashes.is_empty() && !first_user.is_empty() {
                    let w = normalize_words_v3(&first_user);
                    if w.len() >= 8 && rlvr_hashes.contains(&hash_words(&w)) {
                        add_flag("rlvr_overlap", first_user.chars().take(100).collect());
                    }
                }

                // Language mismatch check (skip authored anchors and zh_bilingual where bilingual is expected)
                if !is_anchor && !is_zh_lane && !first_user.is_empty() {
                    let (u_cjk, u_nws) = cjk_stats(&first_user);
                    let u_cjk_ratio = u_cjk as f64 / u_nws.max(1) as f64;
                    if u_cjk == 0 && u_nws >= 20 {
                        // Strictly non-CJK prompt -> check if rc or answer leaks CJK
                        let (rc_cjk, _) = cjk_stats(&last_rc);
                        let (ans_cjk, _) = cjk_stats(&last_answer);
                        if rc_cjk >= 8 {
                            add_flag("en_prompt_cjk_rc", format!("rc_cjk={rc_cjk} lane={lane}"));
                        }
                        if ans_cjk >= 8 {
                            add_flag("en_prompt_cjk_ans", format!("ans_cjk={ans_cjk} lane={lane}"));
                        }
                    } else if u_cjk_ratio > 0.30 && u_cjk >= 15 && any_think {
                        let (rc_cjk, rc_nws) = cjk_stats(&last_rc);
                        if rc_nws >= 100 && (rc_cjk as f64 / rc_nws as f64) < 0.05 {
                            add_flag("zh_prompt_en_rc", format!("rc_cjk={rc_cjk}/{rc_nws}"));
                        }
                    }
                }

                // Code-lane specific checks
                if is_code_lane {
                    let (blocks, _) = fenced_blocks_with_lang(&last_answer);
                    if let Some(mat) = nonpy_ac.find(&last_answer) {
                        let pat = NON_PY_FENCE_PATS[mat.pattern().as_usize()].trim();
                        *agg.pat_hits.entry(format!("nonpy:{pat}")).or_insert(0) += 1;
                        add_flag("non_python_fence_in_code", format!("pat={pat}"));
                    }
                    if let Some(mat) = stub_ac.find(&last_answer) {
                        let pat = STUB_PATS[mat.pattern().as_usize()];
                        *agg.pat_hits.entry(format!("stub:{pat}")).or_insert(0) += 1;
                        add_flag("code_stub_placeholder", format!("pat={pat}"));
                    }
                    if blocks.is_empty() {
                        add_flag("code_no_fenced_block", last_answer.chars().take(120).collect());
                    } else {
                        // LCB extraction trap: multiple fenced blocks in an LCB-wrapped answer where last block is NOT solution code!
                        if first_user.contains("### Question:") && blocks.len() >= 2 {
                            let (last_lang, last_code) = &blocks[blocks.len() - 1];
                            let is_test_or_io = last_lang.is_empty()
                                || last_lang == "text"
                                || last_lang == "plaintext"
                                || last_lang == "output"
                                || last_lang == "bash"
                                || last_lang == "shell"
                                || last_code.lines().count() <= 4
                                || (last_code.contains("assert ") && !last_code.contains("def "))
                                || (last_code.contains("print(") && !last_code.contains("input") && !last_code.contains("stdin") && !last_code.contains("def ") && blocks.iter().take(blocks.len()-1).any(|(_, c)| c.contains("def ")));
                            if is_test_or_io {
                                add_flag("lcb_trailing_non_solution_block", format!("n_blocks={} last_lang=`{last_lang}` last={}", blocks.len(), last_code.chars().take(80).collect::<String>()));
                            }
                        }
                        // Interface mismatch on LCB-wrapped prompt
                        if first_user.contains("reads the inputs, runs the algorithm and writes output to STDOUT") {
                            let last_code = &blocks[blocks.len() - 1].1;
                            let uses_io = last_code.contains("input") || last_code.contains("stdin") || last_code.contains("sys.") || last_code.contains("open(0");
                            if !uses_io {
                                add_flag("lcb_stdio_no_io", last_code.chars().take(100).collect());
                            }
                        } else if first_user.contains("You will use the following starter code") {
                            // Extract expected def/class name from prompt starter block
                            let (p_blocks, _) = fenced_blocks_with_lang(&first_user);
                            if let Some((_, sc)) = p_blocks.last() {
                                let last_code = &blocks[blocks.len() - 1].1;
                                if sc.contains("class Solution") && !last_code.contains("class Solution") {
                                    add_flag("lcb_starter_missing_class", "missing class Solution".into());
                                } else if let Some(cap) = def_name_re().captures(sc) {
                                    let fnm = &cap[1];
                                    if !last_code.contains(&format!("def {fnm}")) {
                                        add_flag("lcb_starter_missing_def", format!("expected `def {fnm}`"));
                                    }
                                }
                            }
                        }
                    }
                    // CommitPackFT vague commit message check
                    if source == "local:commitpackft_python" && is_bad_commit_prompt(&first_user) {
                        add_flag("vague_or_trivial_commit", first_user.lines().next().unwrap_or("").chars().take(120).collect());
                    }
                }

                // Math-lane specific checks
                if is_math_lane {
                    if last_answer.contains("\\boxed{}") {
                        add_flag("math_empty_boxed", last_answer.chars().rev().take(100).collect::<String>().chars().rev().collect());
                    }
                    if first_user.contains("as shown") || first_user.contains("diagram") || first_user.contains("figure") {
                        // already tracked under image_or_diagram_dep for exact phrases; also flag soft visual math refs
                        let fl = first_user.to_lowercase();
                        if fl.contains("the diagram") || fl.contains("the figure") || fl.contains("the picture") || fl.contains("shaded region") {
                            add_flag("math_visual_ref", first_user.chars().take(120).collect());
                        }
                    }
                }

                // Clean-nothink dangling thought reference
                if !any_think && source.ends_with(":clean_nothink") {
                    let head: String = last_answer.chars().take(80).collect::<String>().to_lowercase();
                    if head.starts_with("based on the above")
                        || head.starts_with("from the above")
                        || head.starts_with("as shown above")
                        || head.starts_with("as derived above")
                        || head.starts_with("therefore, the final")
                    {
                        add_flag("nothink_dangling_ref", head);
                    }
                }

                // Multi-turn count sanity
                let _ = asst_turns;

                if !flags.is_empty() {
                    agg.any_flagged_rows += 1;
                    agg.any_flagged_tokens += tokens;
                    for f in &flags {
                        *agg.flag_counts.entry(f.clone()).or_insert(0) += 1;
                        *agg.flag_tokens.entry(f.clone()).or_insert(0) += tokens;
                        *agg.by_source_flags
                            .entry(source.clone())
                            .or_default()
                            .entry(f.clone())
                            .or_insert(0) += 1;
                        *agg.by_lane_flags
                            .entry(lane.clone())
                            .or_default()
                            .entry(f.clone())
                            .or_insert(0) += 1;
                        let ex_vec = agg.examples.entry(f.clone()).or_default();
                        if ex_vec.len() < 4 {
                            ex_vec.push(json!({
                                "shard": fname.to_string_lossy(),
                                "row": row_i,
                                "lane": lane,
                                "source": source,
                                "tokens": tokens,
                                "detail": flag_detail.get(f).cloned().unwrap_or_default(),
                            }));
                        }
                    }
                }
            }

            // Merge exact conversation hashes
            {
                let mut g = dup_conv.lock().unwrap();
                let mut dc = dup_conv_count.lock().unwrap();
                for h in local_hashes {
                    if !g.insert(h) {
                        *dc += 1;
                    }
                }
            }

            agg
        })
        .collect();

    let mut total = Agg::default();
    for p in partials {
        total.merge(p);
    }

    let exact_dup_convs = *dup_conv_count.lock().unwrap();
    let report = json!({
        "sft_dir": args.sft_dir,
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "total_rows": total.rows,
        "total_tokens": total.tokens,
        "any_flagged_rows": total.any_flagged_rows,
        "any_flagged_pct": 100.0 * total.any_flagged_rows as f64 / total.rows.max(1) as f64,
        "any_flagged_tokens": total.any_flagged_tokens,
        "any_flagged_tok_pct": 100.0 * total.any_flagged_tokens as f64 / total.tokens.max(1) as f64,
        "exact_dup_convs": exact_dup_convs,
        "flag_counts": total.flag_counts,
        "flag_tokens": total.flag_tokens,
        "by_source_rows": total.by_source_rows,
        "by_source_tokens": total.by_source_tokens,
        "by_source_flags": total.by_source_flags,
        "by_lane_rows": total.by_lane_rows,
        "by_lane_flags": total.by_lane_flags,
        "pat_hits": total.pat_hits,
        "examples": total.examples,
    });

    if let Some(parent) = args.out_json.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.out_json, serde_json::to_string_pretty(&report)? + "\n")?;
    println!(
        "[sft_v3_audit] {:?}: rows={} tokens={:.2}M flagged={} ({:.2}%) exact_dup={} elapsed={:.1}s",
        args.sft_dir,
        total.rows,
        total.tokens as f64 / 1e6,
        total.any_flagged_rows,
        100.0 * total.any_flagged_rows as f64 / total.rows.max(1) as f64,
        exact_dup_convs,
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}

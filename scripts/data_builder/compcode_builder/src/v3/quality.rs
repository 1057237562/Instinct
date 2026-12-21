use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use super::decontam::{is_cjk, FlatWords};

pub const EXTERNAL_IDENTITY_PATTERNS: &[&str] = &[
    "qwen",
    "通义千问",
    "千问",
    "alibaba cloud",
    "阿里云",
    "通义万相",
    "通义听悟",
    "minicpm",
    "openbmb",
    "modelbest",
    "面壁智能",
    "小钢炮",
    "liquid ai",
    "i am deepseek",
    "i'm deepseek",
    "created by deepseek",
    "developed by deepseek",
    "deepseek-r1",
    "deepseek-v3",
    "deepseek-coder",
    "i am chatgpt",
    "i'm chatgpt",
    "as chatgpt",
    "you are chatgpt",
    "created by openai",
    "developed by openai",
    "as an ai developed by openai",
    "i am claude",
    "i'm claude",
    "created by anthropic",
    "developed by anthropic",
    "i am gemini",
    "i'm gemini",
    "created by google",
    "developed by google",
    "i am llama",
    "created by meta",
    "developed by meta",
    "i am kimi",
    "moonshot ai",
    "智谱清言",
    "文心一言",
    "讯飞星火",
    "腾讯混元",
    "华为盘古",
    "豆包",
    "字节跳动",
    "百川智能",
    "书生浦语",
    "零一万物",
    "as a large language model",
    "as an ai language model",
    "as an artificial intelligence",
    "i am a large language model",
    "i'm a large language model",
    "i am an ai language model",
    "i'm an ai language model",
    "i am an ai text model",
    "i am an ai assistant",
    "my knowledge cutoff",
    "as of my last knowledge",
    "last knowledge update",
    "my training data only goes up",
];

pub const LEGACY_INSTINCT_PATTERNS: &[&str] = &[
    "instinctv1",
    "instinctv2",
    "instinct-v1",
    "instinct-v2",
    "instinct v1",
    "instinct v2",
    "instinctv1moe",
];

pub struct IdentityFilter {
    ext_ac: AhoCorasick,
    legacy_ac: AhoCorasick,
    ext_hits: Vec<AtomicUsize>,
    legacy_hits: Vec<AtomicUsize>,
}

impl IdentityFilter {
    pub fn new() -> Self {
        let ext_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(EXTERNAL_IDENTITY_PATTERNS)
            .expect("build external identity AC");
        let legacy_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(LEGACY_INSTINCT_PATTERNS)
            .expect("build legacy instinct AC");
        Self {
            ext_ac,
            legacy_ac,
            ext_hits: (0..EXTERNAL_IDENTITY_PATTERNS.len())
                .map(|_| AtomicUsize::new(0))
                .collect(),
            legacy_hits: (0..LEGACY_INSTINCT_PATTERNS.len())
                .map(|_| AtomicUsize::new(0))
                .collect(),
        }
    }

    /// Check text for identity leakage.
    /// When `is_authored_anchor` is true, external vendor denial terms are allowed
    /// (so authored anchors can explicitly say "I am not Qwen / MiniCPM"), while
    /// legacy `InstinctV1`/`InstinctV2` strings are ALWAYS rejected.
    pub fn is_contaminated(&self, text: &str, is_authored_anchor: bool) -> bool {
        if let Some(m) = self.legacy_ac.find(text) {
            self.legacy_hits[m.pattern().as_usize()].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if !is_authored_anchor {
            if let Some(m) = self.ext_ac.find(text) {
                self.ext_hits[m.pattern().as_usize()].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    pub fn keyword_hit_report(&self) -> HashMap<String, usize> {
        let mut out = HashMap::new();
        for (i, pat) in EXTERNAL_IDENTITY_PATTERNS.iter().enumerate() {
            let c = self.ext_hits[i].load(Ordering::Relaxed);
            if c > 0 {
                out.insert((*pat).to_string(), c);
            }
        }
        for (i, pat) in LEGACY_INSTINCT_PATTERNS.iter().enumerate() {
            let c = self.legacy_hits[i].load(Ordering::Relaxed);
            if c > 0 {
                out.insert(format!("legacy:{pat}"), c);
            }
        }
        out
    }
}

/// Normalize CRLF/CR to LF and trim surrounding Unicode whitespace.
pub fn sanitize_crlf(s: &str) -> String {
    if s.contains('\r') {
        s.replace("\r\n", "\n").replace('\r', "\n").trim().to_string()
    } else {
        s.trim().to_string()
    }
}

/// Strip BOTH leading and trailing `/no_think` or `/think` control markers from UltraData-SFT-2605 turns.
pub fn sanitize_ultradata_turn(s: &str) -> String {
    let mut cur = sanitize_crlf(s);
    loop {
        let mut changed = false;
        let trimmed_end = cur.trim_end();
        if let Some(rest) = trimmed_end.strip_suffix("/no_think") {
            cur = rest.trim_end().to_string();
            changed = true;
        } else if let Some(rest) = trimmed_end.strip_suffix("/think") {
            cur = rest.trim_end().to_string();
            changed = true;
        }
        let trimmed_start = cur.trim_start();
        if let Some(rest) = trimmed_start.strip_prefix("/no_think") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                cur = rest.trim_start().to_string();
                changed = true;
            }
        } else if let Some(rest) = trimmed_start.strip_prefix("/think") {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                cur = rest.trim_start().to_string();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cur.trim().to_string()
}

const SPECIAL_TOK_PATTERNS: &[&str] = &[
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

fn special_tok_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(SPECIAL_TOK_PATTERNS)
            .unwrap()
    })
}

/// Reject corrupt Unicode (U+FFFD / NUL) or raw chat/control/tool XML tags leaking inside text.
pub fn has_special_token_or_corrupt(s: &str) -> bool {
    if s.contains('\u{FFFD}') || s.contains('\0') {
        return true;
    }
    for m in special_tok_ac().find_iter(s) {
        let pat = SPECIAL_TOK_PATTERNS[m.pattern().as_usize()];
        if pat == "/think" || pat == "/no_think" {
            let prev_alnum = m
                .start()
                .checked_sub(1)
                .and_then(|i| s.as_bytes().get(i))
                .map(|b| b.is_ascii_alphanumeric())
                .unwrap_or(false);
            if prev_alnum {
                continue;
            }
        }
        return true;
    }
    false
}

const EDITORIAL_LEAK_PATTERNS: &[&str] = &[
    "the editorial",
    "editorial says",
    "editorial suggests",
    "editorial mentions",
    "editorial explains",
    "editorial gives",
    "editorial states",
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
    "official solution says",
    "author's solution",
    "solution hint",
];

fn editorial_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(EDITORIAL_LEAK_PATTERNS)
            .unwrap()
    })
}

pub fn has_editorial_leak(s: &str) -> bool {
    editorial_ac().is_match(s)
}

const IMAGE_DEP_HARD_PATTERNS: &[&str] = &[
    "![",
    "<img ",
    "[asy]",
    "\\includegraphics",
    "as shown in figure",
    "as shown in the figure",
    "shown in the figure",
    "in the figure below",
    "see the figure",
    "in the diagram below",
    "shown in the diagram",
    "in the picture below",
    "shown in the picture",
    "attached image",
    "from the graph below",
];

const IMAGE_DEP_MATH_EXTRA: &[&str] = &[
    "the figure shown",
    "the figure shows",
    "the figure above",
    "of the figure,",
    "of the figure.",
    "of the figure ",
    "the diagram",
    "shaded region",
    "in the figure,",
    "in the figure ",
    "the picture below",
    "(fig.",
    "fig. ",
];

fn img_hard_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(IMAGE_DEP_HARD_PATTERNS)
            .unwrap()
    })
}

fn img_math_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(IMAGE_DEP_MATH_EXTRA)
            .unwrap()
    })
}

pub fn has_image_or_diagram_dep(user: &str, is_math: bool) -> bool {
    if img_hard_ac().is_match(user) {
        return true;
    }
    if is_math && img_math_ac().is_match(user) {
        return true;
    }
    false
}

const REFUSAL_MISSING_CTX_PATTERNS: &[&str] = &[
    "please provide the text",
    "please provide the passage",
    "please provide the article",
    "please provide the code",
    "please share the text",
    "please paste the",
    "no text was provided",
    "without the provided text",
    "you did not provide",
    "you didn't provide",
    "you haven't provided",
    "i do not have access to real-time",
    "i don't have access to real-time",
    "i do not have access to the internet",
    "i don't have access to the internet",
    "i cannot browse the internet",
    "i can't browse the internet",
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

fn refusal_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(REFUSAL_MISSING_CTX_PATTERNS)
            .unwrap()
    })
}

pub fn has_refusal_or_missing_ctx(s: &str) -> bool {
    refusal_ac().is_match(s)
}

const GIVE_UP_PATTERNS: &[&str] = &[
    "i give up",
    "i'm completely stuck",
    "i am completely stuck",
    "i cannot solve this",
    "i can't solve this",
    "this is impossible to solve",
];

fn give_up_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(GIVE_UP_PATTERNS)
            .unwrap()
    })
}

pub fn has_give_up_trace(rc: &str) -> bool {
    give_up_ac().is_match(rc)
}

const CJK_INTENT_PATTERNS: &[&str] = &[
    "chinese",
    "mandarin",
    "cantonese",
    "japanese",
    "korean",
    "kanji",
    "hanzi",
    "pinyin",
    "hiragana",
    "katakana",
    "hangul",
    "translate",
    "translation",
    "unicode",
    "utf-8",
    "utf8",
    "in zh",
    "zh language",
    "zh-cn",
    "cjk",
];

fn cjk_intent_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(CJK_INTENT_PATTERNS)
            .unwrap()
    })
}

/// Catch QwQ/R1 code-switching corruption: English prompt (0 CJK chars, not requesting
/// Chinese/Japanese/Korean/translation) whose reasoning or answer leaks >= 3 CJK chars.
pub fn has_unrequested_cjk_leak(user: &str, response_text: &str) -> bool {
    if response_text.is_empty() {
        return false;
    }
    let resp_cjk = response_text.chars().filter(|&c| is_cjk(c)).take(3).count();
    if resp_cjk < 3 {
        return false;
    }
    if user.chars().any(is_cjk) {
        return false;
    }
    if cjk_intent_ac().is_match(user) {
        return false;
    }
    true
}

/// Extract `(lang, body)` for every fenced block and return whether an unclosed fence remains.
pub fn extract_fenced_blocks_with_lang(s: &str) -> (Vec<(String, String)>, bool) {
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
    (blocks, in_block)
}

pub fn has_unclosed_code_fence(s: &str) -> bool {
    let mut open = false;
    for line in s.lines() {
        if line.trim().starts_with("```") {
            open = !open;
        }
    }
    open
}

/// Calibrated degenerate repetition detector for assistant `content` (avoids false positives on
/// normal Flask endpoints or unit-test boilerplate).
pub fn has_content_repetition(s: &str) -> bool {
    if s.len() < 400 {
        return false;
    }
    let mut prev = "";
    let mut run = 0usize;
    let mut line_cnt: HashMap<&str, usize> = HashMap::new();
    for line in s.lines() {
        let t = line.trim();
        if t.len() >= 20 {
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
        if t.len() >= 48 {
            let c = line_cnt.entry(t).or_insert(0);
            *c += 1;
            if *c >= 6 {
                return true;
            }
        }
    }
    let words = FlatWords::from_text(s);
    if words.len() >= 320 {
        let start = words.len() - 256;
        let tot = 256 - 4;
        let mut uniq = HashSet::with_capacity(tot);
        for i in start..words.len() - 4 {
            uniq.insert(words.hash_range(i, i + 5));
        }
        if (uniq.len() as f64 / tot as f64) < 0.50 {
            return true;
        }
    }
    false
}

const NON_PY_LANG_FENCES: &[&str] = &[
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
    "```c\n",
    "```r\n",
    "#include <iostream>",
    "#include <bits/stdc++.h>",
    "public static void main",
];

const SHELL_FENCES: &[&str] = &["```bash", "```shell", "```sh\n", "```powershell"];

fn non_py_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(NON_PY_LANG_FENCES)
            .unwrap()
    })
}

fn shell_fence_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(SHELL_FENCES)
            .unwrap()
    })
}

pub fn has_non_python_fence(answer: &str, reject_shell: bool) -> bool {
    if non_py_ac().is_match(answer) {
        return true;
    }
    if reject_shell && shell_fence_ac().is_match(answer) {
        return true;
    }
    false
}

const CODE_STUB_PATTERNS: &[&str] = &[
    "# your code here",
    "# write your code",
    "# implement here",
    "# add your code",
    "# fill in",
];

fn code_stub_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(CODE_STUB_PATTERNS)
            .unwrap()
    })
}

pub fn has_code_stub_placeholder(answer: &str) -> bool {
    code_stub_ac().is_match(answer)
}

pub fn has_nothink_dangling_ref(content: &str) -> bool {
    let head: String = content.trim_start().chars().take(64).collect::<String>().to_lowercase();
    head.starts_with("based on the above")
        || head.starts_with("from the above")
        || head.starts_with("as shown above")
        || head.starts_with("as derived above")
        || head.starts_with("therefore, the final")
}

fn starter_def_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^\s*(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(").unwrap())
}

/// Validate that a competitive-coding answer's LAST fenced block (which LCB extracts) is clean
/// Python matching the prompt's interface (stdin I/O vs starter class/def) and not a trailing
/// example/doctest/output snippet.
pub fn check_lcb_interface(
    answer: &str,
    starter_code: Option<&str>,
    require_stdio_io: bool,
) -> bool {
    let (blocks, unclosed) = extract_fenced_blocks_with_lang(answer);
    if unclosed || blocks.is_empty() {
        return false;
    }
    let (last_lang, last_code) = &blocks[blocks.len() - 1];
    if !matches!(last_lang.as_str(), "python" | "py" | "python3" | "") {
        return false;
    }
    let trimmed = last_code.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Reject trailing doctest/example/snippet blocks when multiple blocks exist
    if blocks.len() >= 2 {
        let non_empty_lines = trimmed.lines().filter(|l| !l.trim().is_empty()).count();
        if trimmed.starts_with(">>>") {
            return false;
        }
        if non_empty_lines <= 3 && !trimmed.contains("def ") && !trimmed.contains("input") && !trimmed.contains("stdin") {
            return false;
        }
        let has_earlier_def = blocks[..blocks.len() - 1].iter().any(|(_, c)| c.contains("def "));
        if has_earlier_def
            && !trimmed.contains("def ")
            && !trimmed.contains("input")
            && !trimmed.contains("stdin")
            && (trimmed.contains("assert ") || trimmed.contains("print("))
        {
            return false;
        }
    }
    if let Some(sc) = starter_code {
        let sc_t = sc.trim();
        if !sc_t.is_empty() {
            if sc_t.contains("class Solution") && !last_code.contains("class Solution") {
                return false;
            }
            if let Some(cap) = starter_def_re().captures(sc_t) {
                let fnm = &cap[1];
                if !last_code.contains(&format!("def {fnm}")) {
                    return false;
                }
            }
            return true;
        }
    }
    if require_stdio_io {
        let uses_io = last_code.contains("input")
            || last_code.contains("stdin")
            || last_code.contains("sys.")
            || last_code.contains("open(0");
        if !uses_io {
            return false;
        }
    }
    true
}

fn leading_empty_think_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*<think>\s*</think>\s*").unwrap())
}

/// Strip leading `<think>\n\n</think>\n` wrapper from UltraData `no_think` assistant content.
pub fn strip_leading_empty_think(s: &str) -> String {
    let norm = sanitize_crlf(s);
    let stripped = leading_empty_think_re().replace(&norm, "");
    stripped.trim().to_string()
}

/// Reject malformed empty/whitespace-only `<think>   </think>` inside assistant content.
pub fn has_malformed_think_tag(s: &str) -> bool {
    s.contains("<think>") || s.contains("</think>")
}

/// Extract non-overlapping fenced code blocks (length >= min_chars) for T6 dedup.
fn extract_fenced_blocks(s: &str, min_chars: usize) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut cur = String::new();
    for line in s.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            if in_block {
                let norm: String = cur
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if norm.len() >= min_chars {
                    blocks.push(norm);
                }
                cur.clear();
                in_block = false;
            } else {
                in_block = true;
                cur.clear();
            }
        } else if in_block {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    blocks
}

fn is_all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Calibrated bilingual anti-repetition gate for reasoning traces.
/// Returns `Ok(())` if clean, or `Err(reason)` with a short drop reason tag.
pub fn check_reasoning_quality(rc: &str, strict: bool) -> Result<(), &'static str> {
    let norm = sanitize_crlf(rc);
    if norm.len() < 32 {
        return Err("too_short");
    }

    let mut non_ws = 0usize;
    let mut cjk_chars: Vec<char> = Vec::new();
    for ch in norm.chars() {
        if !ch.is_whitespace() {
            non_ws += 1;
            if is_cjk(ch) {
                cjk_chars.push(ch);
            }
        }
    }
    let cjk_ratio = if non_ws > 0 {
        cjk_chars.len() as f64 / non_ws as f64
    } else {
        0.0
    };

    // Identical line repetition check (applies to both EN and ZH):
    // 1) Reject >= 3 consecutive identical non-empty lines (>= 12 chars).
    // 2) Reject long lines (>= 32 chars, avoiding short code like `for i in range(n):`)
    //    repeating >= 5 times (4 in strict mode).
    let max_same_line = if strict { 4 } else { 5 };
    let mut line_counts: HashMap<&str, usize> = HashMap::new();
    let mut prev_line: &str = "";
    let mut consec_count: usize = 0;
    for line in norm.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 12 {
            if trimmed == prev_line {
                consec_count += 1;
                if consec_count >= 3 {
                    return Err("consec_line_loop");
                }
            } else {
                prev_line = trimmed;
                consec_count = 1;
            }
        }
        if trimmed.len() >= 32 {
            let c = line_counts.entry(trimmed).or_insert(0);
            *c += 1;
            if *c >= max_same_line {
                return Err("same_line_loop");
            }
        }
    }

    // T6 check: duplicate fenced code blocks inside deep/strict reasoning traces
    if strict {
        let blocks = extract_fenced_blocks(&norm, 120);
        if blocks.len() >= 2 {
            let mut seen = HashSet::with_capacity(blocks.len());
            for b in blocks {
                if !seen.insert(b) {
                    return Err("t6_dup_code_block");
                }
            }
        }
    }

    if cjk_ratio >= 0.25 {
        // CJK reasoning branch: evaluate CJK-only character 6-grams
        if cjk_chars.len() < 24 {
            return Err("zh_too_short");
        }
        // Reject 5x identical consecutive CJK character runs
        for w in cjk_chars.windows(5) {
            if w[0] == w[1] && w[1] == w[2] && w[2] == w[3] && w[3] == w[4] {
                return Err("zh_char_run");
            }
        }
        let total = cjk_chars.len() - 5;
        let mut uniq: HashSet<[char; 6]> = HashSet::with_capacity(total);
        for w in cjk_chars.windows(6) {
            uniq.insert([w[0], w[1], w[2], w[3], w[4], w[5]]);
        }
        let min_zh_uniq = if strict { 0.86 } else { 0.82 };
        if (uniq.len() as f64 / total as f64) < min_zh_uniq {
            return Err("zh_6gram_loop");
        }
        return Ok(());
    }

    // English / Code reasoning branch (calibrated on real rStar-Coder + step-546k loops:
    // true greedy loops sit at uniq5 ~ 0.15-0.72, while healthy long R1/QwQ DP traces sit at 0.86-0.96).
    let words = FlatWords::from_text(&norm);
    let n_words = words.len();
    if n_words < 20 {
        return Err("en_too_short");
    }

    let min_global_uniq = if strict { 0.86 } else { 0.84 };
    let min_window_uniq = if strict { 0.80 } else { 0.78 };
    let max_pp_density = if strict { 2.0 } else { 2.6 };

    if n_words >= 30 {
        let total = n_words - 4;
        let mut uniq: HashSet<u64> = HashSet::with_capacity(total);
        for i in 0..=n_words - 5 {
            uniq.insert(words.hash_range(i, i + 5));
            // Numeric-exempt 5x contiguous repeat check (allows `0 0 0 0 0` sample grids)
            let w0 = words.word(i);
            if w0 == words.word(i + 1)
                && w0 == words.word(i + 2)
                && w0 == words.word(i + 3)
                && w0 == words.word(i + 4)
                && !is_all_digits(w0)
            {
                return Err("contiguous_word_loop");
            }
        }
        if (uniq.len() as f64 / total as f64) < min_global_uniq {
            return Err("global_5gram_loop");
        }

        // Sliding 512-word window check (step 256) to catch late-trace tail loops
        if n_words >= 512 {
            let mut start = 0usize;
            while start + 512 <= n_words {
                let w_tot = 512 - 4;
                let mut w_uniq: HashSet<u64> = HashSet::with_capacity(w_tot);
                for i in start..start + 512 - 4 {
                    w_uniq.insert(words.hash_range(i, i + 5));
                }
                if (w_uniq.len() as f64 / w_tot as f64) < min_window_uniq {
                    return Err("window_5gram_loop");
                }
                start += 256;
            }
            // Always check the tail window too
            let tail_start = n_words - 512;
            let w_tot = 512 - 4;
            let mut w_uniq: HashSet<u64> = HashSet::with_capacity(w_tot);
            for i in tail_start..n_words - 4 {
                w_uniq.insert(words.hash_range(i, i + 5));
            }
            if (w_uniq.len() as f64 / w_tot as f64) < min_window_uniq {
                return Err("tail_5gram_loop");
            }
        }
    }

    // Length-scaled self-doubt ping-pong density check (QwQ/R1 naturally uses ~0.5-1.4 pivots/100w;
    // true self-doubt spin loops exceed 2.0-2.6/100w or > 50 total pivots).
    let lower = norm.to_lowercase();
    let ping_pong: usize = [
        "but wait",
        "wait,",
        "wait a second",
        "let me check again",
        "let me double check",
        "actually, wait",
        "hold on,",
        "hmm,",
    ]
    .iter()
    .map(|pat| lower.matches(pat).count())
    .sum();
    let abs_cap = if strict { 45 } else { 55 };
    if ping_pong > abs_cap {
        return Err("ping_pong_cap");
    }
    if n_words >= 200 && (ping_pong as f64 / (n_words as f64 / 100.0)) > max_pp_density {
        return Err("ping_pong_density");
    }

    Ok(())
}

/// Check that an assistant answer contains a balanced fenced Python code block
/// and does not look like C++/Java/Rust/Ruby/JS/C#/etc.
pub fn is_valid_python_solution(answer: &str) -> bool {
    if has_non_python_fence(answer, false) || has_unclosed_code_fence(answer) {
        return false;
    }
    let lower = answer.to_lowercase();
    let fence_count = answer.lines().filter(|l| l.trim_start().starts_with("```")).count();
    if fence_count < 2 || fence_count % 2 != 0 {
        return false;
    }
    // Prefer explicit python fence or Python syntax keywords
    lower.contains("```python")
        || lower.contains("```py\n")
        || answer.contains("def ")
        || answer.contains("import sys")
        || answer.contains("input()")
        || answer.contains("print(")
}

/// Detect whether a competitive coding problem/solution uses a LeetCode/function starter signature.
pub fn detect_fn_starter(question: &str, starter_code: Option<&str>, answer: &str) -> bool {
    if let Some(sc) = starter_code {
        if !sc.trim().is_empty() {
            return true;
        }
    }
    if answer.contains("class Solution") || question.contains("class Solution") {
        return true;
    }
    // Check if answer has a top-level non-main `def ` and does NOT read stdin
    let uses_stdin = answer.contains("sys.stdin") || answer.contains("input(");
    if !uses_stdin {
        for line in answer.lines() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("def ") {
                if !rest.starts_with("main(") && !rest.starts_with("solve(") {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ultradata_sanitizers_strip_control_tags_and_empty_think() {
        assert_eq!(sanitize_ultradata_turn("D: infrared /no_think\r\n"), "D: infrared");
        assert_eq!(sanitize_ultradata_turn("/no_think Which process is primary?"), "Which process is primary?");
        assert_eq!(sanitize_ultradata_turn("/think\nSolve 2+2 /think  \n"), "Solve 2+2");
        assert_eq!(
            strip_leading_empty_think("<think>\n\n</think>\n\nThe answer is 42."),
            "The answer is 42."
        );
    }

    #[test]
    fn denoise_detectors_precision_and_recall() {
        // Editorial leak
        assert!(has_editorial_leak("Wait, the editorial mentions that n <= 10."));
        assert!(!has_editorial_leak("We use dynamic programming on the tree."));
        // Image dep
        assert!(has_image_or_diagram_dep("Find area ![](https://cdn.mathpix.com/x.png)", false));
        assert!(has_image_or_diagram_dep("In the diagram, EFGH is a square.", true));
        assert!(!has_image_or_diagram_dep("Each player picks one of the figures: rock, scissors.", true));
        // CJK in EN prompt
        assert!(has_unrequested_cjk_leak("Find minimum cost in array", "we should优先替换那些分数最低的grade"));
        assert!(!has_unrequested_cjk_leak("Your ENTIRE response should be in zh language.", "首先，用户要求中文。"));
        // Non-Python Ruby rejected
        assert!(!is_valid_python_solution("```ruby\ndef foo(x)\n  x + 1\nend\n```"));
        // LCB interface check rejects hardcoded print(12) for stdio and trailing example block
        assert!(!check_lcb_interface("```python\nprint(12)\n```", None, true));
        assert!(check_lcb_interface("```python\nn = int(input())\nprint(n * 2)\n```", None, true));
        assert!(!check_lcb_interface(
            "```python\ndef solve_x(n):\n    return n\n```\n```python\nprint(solve_x(5))\n```",
            Some("def solve_x(n):"),
            false
        ));
    }

    #[test]
    fn identity_filter_blocks_commercial_and_legacy_but_allows_authored_denials() {
        let f = IdentityFilter::new();
        assert!(f.is_contaminated("I am MiniCPM developed by OpenBMB.", false));
        assert!(f.is_contaminated("由面壁智能小钢炮训练", false));
        assert!(f.is_contaminated("I am InstinctV2 developed by L1bra.", false));
        assert!(f.is_contaminated("I am InstinctV2 developed by L1bra.", true));
        assert!(!f.is_contaminated("No, I am not Qwen or MiniCPM. I am Instinct.", true));
        assert!(!f.is_contaminated("Write a Python function to compute Fibonacci numbers.", false));
    }

    #[test]
    fn reasoning_quality_allows_numeric_grids_and_catches_zh_and_t6_loops() {
        // Numeric grid inside clean reasoning should pass
        let clean_en = "To solve this matrix path problem, we represent the grid using dynamic programming. \
            Consider the sample grid with zeros: 0 0 0 0 0 0 on the first row and 1 1 1 1 1 on the second row. \
            We iterate over every cell (r, c) from top-left to bottom-right and accumulate the minimum cost from \
            above or left. Time complexity is O(R * C) and space complexity can be reduced to O(C) using a rolling array.";
        assert_eq!(check_reasoning_quality(clean_en, false), Ok(()));

        // Chinese repetitive loop should be caught
        let bad_zh = "我们需要计算这个数组的最小值，然后更新答案。".repeat(12);
        assert!(check_reasoning_quality(&bad_zh, false).is_err());

        // T6 duplicate fenced code block inside strict deep trace should be caught
        let code_block = "```python\ndef solve_dp_subsequence(nums):\n    n = len(nums)\n    dp = [0] * (n + 1)\n    for i in range(n):\n        dp[i + 1] = max(dp[i], nums[i] + dp[max(0, i - 1)])\n    return dp[n]\n```";
        let dup_t6 = format!(
            "First let us write a clean dynamic programming formulation for the non-adjacent subsequence problem:\n{}\nNow let us verify edge cases when n equals one or all entries are negative, and rewrite the same helper:\n{}\nFinally return the answer.",
            code_block, code_block
        );
        assert_eq!(check_reasoning_quality(&dup_t6, true), Err("t6_dup_code_block"));
    }
}

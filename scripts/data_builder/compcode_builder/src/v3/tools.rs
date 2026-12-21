use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::OnceLock;

use super::quality::{
    check_reasoning_quality, has_content_repetition, has_editorial_leak, has_malformed_think_tag,
    has_special_token_or_corrupt, has_unclosed_code_fence, has_unrequested_cjk_leak, sanitize_crlf,
    strip_leading_empty_think, IdentityFilter,
};

fn tool_call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>").unwrap())
}

fn tool_resp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<tool_response>\s*(.*?)\s*</tool_response>").unwrap())
}

fn tools_xml_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<tools>\s*(.*?)\s*</tools>").unwrap())
}

/// Normalize a tools JSON value/string into a canonical compact JSON string array of
/// OpenAI function definitions: `[{"type":"function","function":{"name":...,"description":...,"parameters":...}}]`.
pub fn normalize_tools_json(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed: Value = serde_json::from_str(trimmed).ok()?;
    let arr = match parsed {
        Value::Array(a) => a,
        Value::Object(_) => vec![parsed],
        _ => return None,
    };
    if arr.is_empty() {
        return None;
    }
    let mut normalized = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.get("function").and_then(|v| v.as_object()).is_some()
        {
            normalized.push(item);
        } else if obj.get("name").and_then(|v| v.as_str()).is_some() {
            normalized.push(json!({
                "type": "function",
                "function": item,
            }));
        }
    }
    if normalized.is_empty() {
        return None;
    }
    serde_json::to_string(&normalized).ok()
}

/// Parse one Hermes-style conversation (ShareGPT `from`/`value` turns) + top-level/embedded
/// `tools` into Instinct's canonical `model_v3` / `SFTDataset` / `dataset_compiler` schema:
/// - `system` message carries `"tools": "<json array string>"` (without baked-in `<tools>` duplication)
/// - `assistant` messages carry optional `"reasoning_content"` and optional `"tool_calls": "<json array string>"`
/// - `tool` messages carry unwrapped inner JSON/text (one message per `<tool_response>`) so
///   `model_v3/tokenizer_config.json` never double-wraps `<tool_response>`.
///
/// Returns `(conversations_json, has_thinking, max_reasoning_chars, first_user_text)`.
pub fn convert_hermes_tool_conversation(
    turns: &[(String, String)],
    top_tools_raw: Option<&str>,
    expect_thinking: bool,
    identity: &IdentityFilter,
) -> Option<(Vec<Value>, bool, usize, String)> {
    // 1. Resolve tools JSON: prefer top-level `tools`, else extract `<tools>...</tools>` from system turn
    let mut tools_str = top_tools_raw.and_then(normalize_tools_json);
    if tools_str.is_none() {
        for (role, val) in turns {
            if role == "system" {
                if let Some(cap) = tools_xml_re().captures(val) {
                    tools_str = normalize_tools_json(&cap[1]);
                    if tools_str.is_some() {
                        break;
                    }
                }
            }
        }
    }
    let tools_json = tools_str?;
    if identity.is_contaminated(&tools_json, false) || has_special_token_or_corrupt(&tools_json) {
        return None;
    }

    // Collect declared function names so undeclared hallucinated tool_calls are rejected.
    let mut declared_tools: HashSet<String> = HashSet::new();
    if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&tools_json) {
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
    if declared_tools.is_empty() {
        return None;
    }

    let mut out_msgs: Vec<Value> = Vec::with_capacity(turns.len() + 2);
    out_msgs.push(json!({
        "role": "system",
        "content": "You are a helpful AI assistant.",
        "tools": tools_json,
    }));

    let mut has_any_thinking = false;
    let mut has_any_nothink_asst = false;
    let mut has_any_tool_call = false;
    let mut max_rc_chars = 0usize;
    let mut first_user = String::new();
    let mut prev_role: &'static str = "system";
    let mut pending_tool_calls: usize = 0;

    for (raw_role, raw_val) in turns {
        let role_l = raw_role.trim().to_lowercase();
        let val = sanitize_crlf(raw_val);
        if val.is_empty() {
            continue;
        }
        if role_l == "system" {
            // Already emitted clean system message carrying canonical `tools` JSON
            continue;
        }
        if identity.is_contaminated(&val, false) {
            return None;
        }

        match role_l.as_str() {
            "human" | "user" => {
                if prev_role == "user" {
                    return None;
                }
                if has_special_token_or_corrupt(&val) {
                    return None;
                }
                if first_user.is_empty() {
                    first_user = val.clone();
                }
                out_msgs.push(json!({
                    "role": "user",
                    "content": val,
                }));
                prev_role = "user";
                pending_tool_calls = 0;
            }
            "tool" | "observation" => {
                if pending_tool_calls == 0 {
                    // Reject orphan tool turn with no preceding assistant tool_call
                    return None;
                }
                // Split one or more `<tool_response>...</tool_response>` into individual `tool` messages
                let mut found = false;
                let mut emitted = 0usize;
                for cap in tool_resp_re().captures_iter(&val) {
                    let inner = cap[1].trim();
                    if !inner.is_empty() {
                        if has_special_token_or_corrupt(inner) {
                            return None;
                        }
                        found = true;
                        emitted += 1;
                        out_msgs.push(json!({
                            "role": "tool",
                            "content": inner,
                        }));
                    }
                }
                if !found {
                    if has_special_token_or_corrupt(&val) {
                        return None;
                    }
                    emitted = 1;
                    // Already unwrapped tool response payload
                    out_msgs.push(json!({
                        "role": "tool",
                        "content": val,
                    }));
                }
                pending_tool_calls = pending_tool_calls.saturating_sub(emitted);
                prev_role = "tool";
            }
            "gpt" | "assistant" => {
                // Reject consecutive assistant->assistant turns (corrupted multi-conversation merges)
                if prev_role == "assistant" {
                    return None;
                }
                let mut reasoning: Option<String> = None;
                let mut remainder = val.as_str();

                // Extract `<think>...</think>` if present
                if let Some(end_idx) = remainder.find("</think>") {
                    let before = &remainder[..end_idx];
                    let after = &remainder[end_idx + "</think>".len()..];
                    let rc_raw = before
                        .rfind("<think>")
                        .map(|s| &before[s + "<think>".len()..])
                        .unwrap_or(before)
                        .trim();
                    if !rc_raw.is_empty() {
                        if check_reasoning_quality(rc_raw, false).is_err()
                            || has_special_token_or_corrupt(rc_raw)
                            || has_editorial_leak(rc_raw)
                            || (!first_user.is_empty() && has_unrequested_cjk_leak(&first_user, rc_raw))
                        {
                            return None;
                        }
                        max_rc_chars = max_rc_chars.max(rc_raw.len());
                        reasoning = Some(rc_raw.to_string());
                        has_any_thinking = true;
                    }
                    remainder = after.trim();
                } else {
                    // Reject unclosed `<think>` tag
                    if remainder.contains("<think>") {
                        return None;
                    }
                }
                if reasoning.is_none() {
                    has_any_nothink_asst = true;
                }

                // Extract all `<tool_call>...</tool_call>` blocks
                let mut calls: Vec<Value> = Vec::new();
                for cap in tool_call_re().captures_iter(remainder) {
                    let inner = cap[1].trim();
                    let parsed: Value = serde_json::from_str(inner).ok()?;
                    let obj = parsed.as_object()?;
                    // Normalize to {"type":"function","function":{"name":...,"arguments":...}}
                    let fn_obj = if let Some(f) = obj.get("function").and_then(|v| v.as_object()) {
                        f
                    } else {
                        obj
                    };
                    let name = fn_obj.get("name")?.as_str()?.trim();
                    if name.is_empty() || !declared_tools.contains(name) {
                        return None;
                    }
                    let args = fn_obj
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    calls.push(json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args,
                        }
                    }));
                }

                let content_clean = strip_leading_empty_think(
                    &tool_call_re().replace_all(remainder, ""),
                );
                if has_malformed_think_tag(&content_clean)
                    || has_special_token_or_corrupt(&content_clean)
                    || has_unclosed_code_fence(&content_clean)
                    || has_editorial_leak(&content_clean)
                    || has_content_repetition(&content_clean)
                    || (!first_user.is_empty() && has_unrequested_cjk_leak(&first_user, &content_clean))
                {
                    return None;
                }
                if content_clean.is_empty() && calls.is_empty() {
                    return None;
                }
                // Reject <think>-vs-refusal contradiction: reasoning concludes it will call a tool
                // yet no tool_call is emitted and content apologizes/refuses!
                if calls.is_empty() {
                    if let Some(ref rc) = reasoning {
                        let cl = content_clean.to_lowercase();
                        let is_sorry = cl.contains("i'm sorry")
                            || cl.contains("i cannot")
                            || cl.contains("i can't")
                            || cl.contains("unable to");
                        if is_sorry {
                            let rcl = rc.to_lowercase();
                            let planned_call = rcl.contains("function call would be")
                                || rcl.contains("i will proceed with")
                                || rcl.contains("let me proceed with")
                                || rcl.contains("so i'll call")
                                || rcl.contains("let me call")
                                || rcl.contains("correct approach is to use")
                                || rcl.contains("assistant should retrieve");
                            if planned_call {
                                return None;
                            }
                        }
                    }
                }

                let mut msg = serde_json::Map::new();
                msg.insert("role".into(), json!("assistant"));
                msg.insert("content".into(), json!(content_clean));
                if let Some(rc) = reasoning {
                    msg.insert("reasoning_content".into(), json!(rc));
                }
                if !calls.is_empty() {
                    has_any_tool_call = true;
                    pending_tool_calls = calls.len();
                    let tc_str = serde_json::to_string(&calls).ok()?;
                    msg.insert("tool_calls".into(), json!(tc_str));
                } else {
                    pending_tool_calls = 0;
                }
                out_msgs.push(Value::Object(msg));
                prev_role = "assistant";
            }
            _ => return None,
        }
    }

    // Trim any trailing non-assistant turn (e.g. truncated `tool` response with no follow-up)
    while out_msgs
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        != Some("assistant")
    {
        if out_msgs.len() <= 2 {
            return None;
        }
        out_msgs.pop();
    }

    // Require at least system + user + assistant, valid first user prompt, and uniform thinking mode
    if out_msgs.len() < 3 || first_user.is_empty() {
        return None;
    }
    if expect_thinking && (!has_any_thinking || has_any_nothink_asst) {
        return None;
    }
    if !expect_thinking && has_any_thinking {
        return None;
    }
    let _ = has_any_tool_call;

    Some((out_msgs, has_any_thinking, max_rc_chars, first_user))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_parallel_nothink_tool_conversation_without_double_wrapping() {
        let id_filter = IdentityFilter::new();
        let tools_raw = r#"[{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]"#;
        let turns = vec![
            ("system".into(), "You are a function calling AI model.\n<tools>\n[]\n</tools>".into()),
            ("human".into(), "Check weather in Tokyo and Paris.".into()),
            (
                "gpt".into(),
                "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>".into(),
            ),
            (
                "tool".into(),
                "<tool_response>\n{\"city\":\"Tokyo\",\"temp\":18}\n</tool_response>\n<tool_response>\n{\"city\":\"Paris\",\"temp\":14}\n</tool_response>".into(),
            ),
            ("gpt".into(), "Tokyo is 18C and Paris is 14C.".into()),
        ];

        let (msgs, has_think, _, first_u) =
            convert_hermes_tool_conversation(&turns, Some(tools_raw), false, &id_filter)
                .expect("should parse valid parallel tool call");
        assert!(!has_think);
        assert_eq!(first_u, "Check weather in Tokyo and Paris.");
        // system + user + assistant(2 tool_calls) + tool + tool + assistant
        assert_eq!(msgs.len(), 6);
        assert_eq!(msgs[0]["role"], "system");
        assert!(msgs[0]["tools"].as_str().unwrap().contains("\"type\":\"function\""));
        assert!(!msgs[0]["content"].as_str().unwrap().contains("<tools>"));
        assert_eq!(msgs[2]["content"], "");
        let calls: Value = serde_json::from_str(msgs[2]["tool_calls"].as_str().unwrap()).unwrap();
        assert_eq!(calls.as_array().unwrap().len(), 2);
        assert_eq!(msgs[3]["role"], "tool");
        assert!(!msgs[3]["content"].as_str().unwrap().contains("<tool_response>"));
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[5]["role"], "assistant");
    }

    #[test]
    fn converts_thinking_tool_conversation_and_trims_trailing_tool_turn() {
        let id_filter = IdentityFilter::new();
        let tools_raw = r#"[{"type":"function","function":{"name":"search","description":"Search web","parameters":{"type":"object"}}}]"#;
        let rc = "The user wants to search for recent benchmarks on sorting algorithms in Python. \
                  We have a search tool available that accepts a query string. Let us formulate a \
                  clear query and invoke the search function with accurate parameters.";
        let turns = vec![
            ("system".into(), "Hermes system".into()),
            ("human".into(), "Search Python sorting benchmarks.".into()),
            (
                "gpt".into(),
                format!(
                    "<think>\n{}\n</think>\n<tool_call>\n{{\"name\":\"search\",\"arguments\":{{\"q\":\"python sorting benchmarks\"}}}}\n</tool_call>",
                    rc
                ),
            ),
            ("tool".into(), "<tool_response>\n{\"hits\":[]}\n</tool_response>".into()),
        ];

        let (msgs, has_think, _, _) =
            convert_hermes_tool_conversation(&turns, Some(tools_raw), true, &id_filter)
                .expect("should trim trailing tool turn and keep valid thinking tool call");
        assert!(has_think);
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[2]["role"], "assistant");
        assert!(msgs[2]["reasoning_content"].as_str().unwrap().contains("sorting algorithms"));
        assert!(msgs[2]["tool_calls"].as_str().unwrap().contains("\"name\":\"search\""));
    }
}

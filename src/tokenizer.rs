use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

/// Pure-Rust byte-level BPE tokenizer compatible with HuggingFace `tokenizer.json`
/// (SmolLM2, Llama-3, Qwen2.5/Qwen3, GPT-2 style).
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    added_tokens: HashMap<String, u32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfModelSection,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct HfModelSection {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1u32..=0xACu32 {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFFu32 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or('?');
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

impl BpeTokenizer {
    /// Loads a HuggingFace `tokenizer.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Gagal membaca tokenizer '{}': {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    /// Parses a HuggingFace `tokenizer.json` string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let parsed: HfTokenizerJson =
            serde_json::from_str(raw).map_err(|e| format!("Format tokenizer.json tidak valid: {e}"))?;

        let mut vocab = parsed.model.vocab;
        let mut added_tokens = HashMap::new();
        for tok in parsed.added_tokens {
            vocab.insert(tok.content.clone(), tok.id);
            added_tokens.insert(tok.content, tok.id);
        }

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
        }

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            match entry {
                serde_json::Value::String(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                serde_json::Value::Array(arr) if arr.len() == 2 => {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                _ => {}
            }
        }

        let (byte_encoder, byte_decoder) = build_byte_tables();
        Ok(Self {
            vocab,
            id_to_token,
            merges,
            added_tokens,
            byte_encoder,
            byte_decoder,
        })
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Returns common EOS / turn-end token IDs present in this tokenizer.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"] {
            if let Some(id) = self.token_id(tok) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Formats a single-turn user message using ChatML (`<|im_start|>...<|im_end|>`).
    pub fn format_chat_prompt(&self, user_message: &str) -> String {
        if self.added_tokens.contains_key("<|im_start|>") {
            format!(
                "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\n{user_message}<|im_end|>\n<|im_start|>assistant\n"
            )
        } else {
            format!("User: {user_message}\nAssistant:")
        }
    }

    fn bpe_piece(&self, piece: &str) -> Vec<u32> {
        let encoded: String = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize])
            .collect();
        let mut word: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        if word.is_empty() {
            return Vec::new();
        }

        loop {
            if word.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;

            for pair in word.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(key);
                    }
                }
            }

            let Some((first, second)) = best_pair else {
                break;
            };

            let mut next_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    next_word.push(merged);
                    i += 2;
                } else {
                    next_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = next_word;
        }

        let mut ids = Vec::with_capacity(word.len());
        for tok in word {
            if let Some(&id) = self.vocab.get(&tok) {
                ids.push(id);
            }
        }
        ids
    }

    /// Encodes `text` into token IDs, honoring special added tokens (e.g. `<|im_start|>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut special: Vec<&str> = self.added_tokens.keys().map(String::as_str).collect();
        special.sort_by(|a, b| b.len().cmp(&a.len()));

        let mut out = Vec::new();
        let mut rest = text;

        while !rest.is_empty() {
            // Find earliest special token match.
            let mut best_match: Option<(usize, &str)> = None;
            for &sp in &special {
                if sp.is_empty() {
                    continue;
                }
                if let Some(pos) = rest.find(sp) {
                    if best_match.is_none_or(|(bpos, _)| pos < bpos) {
                        best_match = Some((pos, sp));
                    }
                }
            }

            match best_match {
                Some((0, sp)) => {
                    if let Some(&id) = self.added_tokens.get(sp) {
                        out.push(id);
                    }
                    rest = &rest[sp.len()..];
                }
                Some((pos, _)) => {
                    let chunk = &rest[..pos];
                    self.encode_plain_chunk(chunk, &mut out);
                    rest = &rest[pos..];
                }
                None => {
                    self.encode_plain_chunk(rest, &mut out);
                    break;
                }
            }
        }

        out
    }

    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // Split on whitespace boundaries keeping leading space attached (GPT-2/SmolLM2 convention).
        let mut start = 0usize;
        let bytes = chunk.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'\n' {
                if i > start {
                    out.extend(self.bpe_piece(&chunk[start..i]));
                }
                out.extend(self.bpe_piece("\n"));
                i += 1;
                start = i;
            } else if bytes[i] == b' ' && i > start {
                out.extend(self.bpe_piece(&chunk[start..i]));
                start = i;
                i += 1;
            } else {
                i += 1;
            }
        }
        if start < bytes.len() {
            out.extend(self.bpe_piece(&chunk[start..]));
        }
    }

    /// Decodes token IDs back into a UTF-8 string, skipping special tokens.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.id_to_token.get(id as usize) else {
                continue;
            };
            if self.added_tokens.contains_key(tok) {
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// A single conversation turn for multi-turn ChatML formatting.
#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

/// A parsed `<tool_call>{"name": ..., "arguments": ...}</tool_call>` invocation from model output.
#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Extracts `<tool_call>...</tool_call>` blocks from model output and returns
/// `(remaining_text, tool_calls)`.
pub fn parse_tool_calls(raw: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = raw;
    let mut idx = 1usize;

    while let Some(start) = rest.find("<tool_call>") {
        cleaned.push_str(&rest[..start]);
        let after_start = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_start.find("</tool_call>") else {
            cleaned.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = after_start[..end].trim();
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(inner) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let args_val = v
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let args_str = if let Some(s) = args_val.as_str() {
                    s.to_string()
                } else {
                    args_val.to_string()
                };
                calls.push(ParsedToolCall {
                    id: format!("call_smartllm_{idx}"),
                    name: name.to_string(),
                    arguments: args_str,
                });
                idx += 1;
            }
        }
        rest = &after_start[end + "</tool_call>".len()..];
    }
    cleaned.push_str(rest);
    let cleaned_trimmed = cleaned.trim().to_string();

    // Fallback: if the model emitted a JSON tool call `{"name": "...", "arguments": {...}}`
    // (either standalone or preceded by text like `pong {"name": "shell", ...}`) without `<tool_call>` tags.
    if calls.is_empty() && !cleaned_trimmed.is_empty() {
        let stripped = cleaned_trimmed
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}')) {
            if end > start {
                let candidate = &stripped[start..=end];
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(candidate) {
                    if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                        let args_val = v
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({}));
                        let args_str = if let Some(s) = args_val.as_str() {
                            s.to_string()
                        } else {
                            args_val.to_string()
                        };
                        calls.push(ParsedToolCall {
                            id: "call_smartllm_1".to_string(),
                            name: name.to_string(),
                            arguments: args_str,
                        });
                        let before = stripped[..start].trim().to_string();
                        return (before, calls);
                    }
                }
            }
        }
    }

    (cleaned_trimmed, calls)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

/// Compacts verbose OpenAI `tools` JSON schemas (40-100 KB) into a concise signature list (~1-2 KB)
/// so local models can still call every tool accurately without 10,000+ token prefill overhead.
fn compact_tools_schema(raw_tools: &str) -> String {
    let Ok(serde_json::Value::Array(arr)) = serde_json::from_str::<serde_json::Value>(raw_tools)
    else {
        return truncate_chars(raw_tools, 1500);
    };
    let mut lines = Vec::new();
    for item in arr.iter().take(40) {
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let desc = func
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("");
        let params: Vec<&str> = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|props| props.as_object())
            .map(|obj| obj.keys().map(String::as_str).collect())
            .unwrap_or_default();
        lines.push(format!(
            "- {name}({}): {}",
            params.join(", "),
            truncate_chars(desc, 90)
        ));
    }
    if lines.is_empty() {
        truncate_chars(raw_tools, 1500)
    } else {
        lines.join("\n")
    }
}

impl BpeTokenizer {
    /// Formats a multi-turn OpenAI `messages` list (plus optional `tools` JSON) into ChatML
    /// using a smart sliding window & compact tool signatures to keep local prefill fast.
    pub fn format_chat_messages(&self, messages: &[ChatTurn], tools_json: Option<&str>) -> String {
        let uses_chatml = self.added_tokens.contains_key("<|im_start|>")
            && self.added_tokens.contains_key("<|im_end|>");

        let mut system_parts = Vec::new();
        for m in messages {
            if m.role == "system" && !m.content.trim().is_empty() {
                system_parts.push(truncate_chars(m.content.trim(), 1200));
            }
        }
        if system_parts.is_empty() {
            system_parts.push("You are a helpful AI assistant.".to_string());
        }
        if let Some(tools) = tools_json {
            if !tools.trim().is_empty() {
                let compact = compact_tools_schema(tools);
                system_parts.push(format!(
                    "# Tools\nAvailable functions:\n{compact}\n\
                     To call a tool, reply with:\n\
                     <tool_call>{{\"name\": \"<function-name>\", \"arguments\": {{...}}}}</tool_call>"
                ));
            }
        }
        let system_text = system_parts.join("\n\n");

        // Sliding window: keep the most recent 6 non-system turns to prevent 20k+ token prefill stalls.
        let non_system: Vec<&ChatTurn> = messages.iter().filter(|m| m.role != "system").collect();
        let keep_start = non_system.len().saturating_sub(6);
        let recent = &non_system[keep_start..];
        let last_idx = recent.len().saturating_sub(1);

        let mut out = String::new();
        if uses_chatml {
            out.push_str(&format!("<|im_start|>system\n{system_text}<|im_end|>\n"));
            for (i, m) in recent.iter().enumerate() {
                let max_len = if i == last_idx { 1600 } else { 700 };
                let body = truncate_chars(&m.content, max_len);
                if m.role == "tool" {
                    out.push_str(&format!(
                        "<|im_start|>user\n<tool_response>\n{body}\n</tool_response><|im_end|>\n"
                    ));
                } else {
                    out.push_str(&format!("<|im_start|>{}\n{body}<|im_end|>\n", m.role));
                }
            }
            out.push_str("<|im_start|>assistant\n");
        } else {
            out.push_str(&format!("System: {system_text}\n"));
            for (i, m) in recent.iter().enumerate() {
                let max_len = if i == last_idx { 1600 } else { 700 };
                let body = truncate_chars(&m.content, max_len);
                out.push_str(&format!("{}: {body}\n", m.role));
            }
            out.push_str("Assistant: ");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_encode_decode_roundtrip() {
        let json = r#"{
            "added_tokens": [{"id": 0, "content": "<|im_start|>"}, {"id": 1, "content": "<|im_end|>"}],
            "model": {
                "vocab": {"H": 2, "e": 3, "l": 4, "o": 5, "He": 6, "ll": 7, "Hello": 8},
                "merges": ["H e", "l l", "He ll", "Hell o"]
            }
        }"#;
        let tok = BpeTokenizer::from_json_str(json).expect("parse mini tokenizer");
        let ids = tok.encode("<|im_start|>Hello<|im_end|>");
        assert_eq!(ids[0], 0);
        assert_eq!(*ids.last().unwrap(), 1);
        assert_eq!(tok.decode(&ids), "Hello");
    }
}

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

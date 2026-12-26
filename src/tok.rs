//! "gpt2" BPE with the o200k pre-tokenizer, from GGUF metadata.
use crate::gguf::Gguf;
use anyhow::Result;
use fancy_regex::Regex;
use std::collections::HashMap;

pub struct Tokenizer {
    tokens: Vec<String>,
    is_special: Vec<bool>,
    map: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    re: Regex,
    enc: [char; 256],
    dec: HashMap<char, u8>,
    pub bos: u32,
    pub eos: u32,
}

/// The o200k splitter (llama.cpp's GPT4O pre-tokenizer type, used for the "inkling2" pre name).
const O200K: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
);

fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut enc = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        enc[b as usize] = if direct {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(256 + n - 1).unwrap()
        };
    }
    let dec = enc.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
    (enc, dec)
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Tokenizer> {
        let pre = g.s("tokenizer.ggml.pre").unwrap_or_default();
        if pre != "inkling2" && pre != "gpt-4o" {
            eprintln!("warning: tokenizer pre-type '{pre}' is not inkling2; using the o200k splitter anyway");
        }
        let toks = g.strs("tokenizer.ggml.tokens")?;
        let types = g.arr("tokenizer.ggml.token_type")?;
        let tokens: Vec<String> = toks.iter().map(|t| String::from_utf8_lossy(t).to_string()).collect();
        let is_special: Vec<bool> = types.iter().map(|t| *t as i64 != 1).collect();
        let mut map = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            map.entry(t.clone()).or_insert(i as u32);
        }
        let mut merges = HashMap::new();
        for (rank, m) in g.strs("tokenizer.ggml.merges")?.iter().enumerate() {
            let s = String::from_utf8_lossy(m);
            // the separator is the first space after the first character
            let mut it = s.char_indices();
            it.next();
            if let Some((i, _)) = it.find(|(_, c)| *c == ' ') {
                merges.entry((s[..i].to_string(), s[i + 1..].to_string())).or_insert(rank as u32);
            }
        }
        let (enc, dec) = byte_tables();
        Ok(Tokenizer {
            tokens,
            is_special,
            map,
            merges,
            re: Regex::new(O200K)?,
            enc,
            dec,
            bos: g.u("tokenizer.ggml.bos_token_id").unwrap_or(1) as u32,
            eos: g.u("tokenizer.ggml.eos_token_id").unwrap_or(2) as u32,
        })
    }

    pub fn id(&self, tok: &str) -> Option<u32> {
        self.map.get(tok).copied()
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(id) = self.map.get(word) {
            out.push(*id); // ignore_merges: whole-word tokens win
            return;
        }
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(r) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| *r < br) {
                        best = Some((*r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let (l, r) = (syms[i].clone(), syms[i + 1].clone());
            // merge every occurrence of this pair
            let mut merged = Vec::with_capacity(syms.len());
            let mut j = 0;
            while j < syms.len() {
                if j + 1 < syms.len() && syms[j] == l && syms[j + 1] == r {
                    merged.push(format!("{l}{r}"));
                    j += 2;
                } else {
                    merged.push(std::mem::take(&mut syms[j]));
                    j += 1;
                }
            }
            syms = merged;
        }
        for s in syms {
            match self.map.get(&s) {
                Some(id) => out.push(*id),
                None => {
                    for c in s.chars() {
                        if let Some(id) = self.map.get(&c.to_string()) {
                            out.push(*id);
                        }
                    }
                }
            }
        }
    }

    /// Encode plain text (no special-token parsing).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let (s, e) = match self.re.find_from_pos(text, pos) {
                Ok(Some(m)) if m.start() == pos && m.end() > pos => (m.start(), m.end()),
                Ok(Some(m)) if m.start() > pos => (pos, m.start()),
                _ => (pos, pos + text[pos..].chars().next().map_or(1, |c| c.len_utf8())),
            };
            let word: String = text[s..e].bytes().map(|b| self.enc[b as usize]).collect();
            self.bpe(&word, &mut out);
            pos = e;
        }
        out
    }

    /// Encode text in which `<|name|>` sequences that are special tokens map to their ids.
    pub fn encode_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(a) = rest.find("<|") {
            let hit = rest[a..].find("|>").and_then(|e| self.map.get(&rest[a..a + e + 2]).filter(|id| self.is_special(**id)).map(|id| (a + e + 2, *id)));
            match hit {
                Some((end, id)) => {
                    out.extend(self.encode(&rest[..a]));
                    out.push(id);
                    rest = &rest[end..];
                }
                None => {
                    out.extend(self.encode(&rest[..a + 2]));
                    rest = &rest[a + 2..];
                }
            }
        }
        out.extend(self.encode(rest));
        out
    }

    /// Raw bytes of a token (special tokens render as their literal name).
    pub fn bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.is_special[id as usize] {
            return t.as_bytes().to_vec();
        }
        t.chars().filter_map(|c| self.dec.get(&c).copied()).collect()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }
}

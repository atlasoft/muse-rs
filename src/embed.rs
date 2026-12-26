//! Chunk retrieval: a BERT text embedder (bge-small-en-v1.5 from its safetensors file) on the GPU, and
//! the choice of the chunks of a long prefix that are worth reading for a question.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;

extern "C" {
    fn me_open(weights: *const f32, nfloats: usize, d: i32, heads: i32, nff: i32, max_n: usize, max_s: usize, max_b: i32) -> i32;
    fn me_close();
    fn me_run(offs: *const usize, nl: i32, x: *const f32, lens: *const i32, b: i32, t: i32, out: *mut f32) -> i32;
}

pub const D: usize = 384;
const HEADS: usize = 12;
const NFF: usize = 1536;
/// Tokens per window, [CLS] and [SEP] included. Short windows keep one relevant line from drowning.
const WIN: usize = 128;
/// Windows per batch.
const BATCH: usize = 256;
const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";
const EMB_MAGIC: &[u8; 8] = b"MUSEEM01";

pub struct Embedder {
    vocab: HashMap<String, u32>,
    /// every tensor of the file as f32
    w: Vec<f32>,
    tensors: HashMap<String, usize>,
    offs: Vec<usize>,
    layers: usize,
    open: bool,
    /// windows per pass (sets the working memory on the GPU; fixed at the first use)
    pub batch: usize,
}

impl Drop for Embedder {
    fn drop(&mut self) {
        if self.open {
            unsafe { me_close() }
        }
    }
}

impl Embedder {
    /// `dir`: a directory with `model.safetensors` and `vocab.txt`.
    pub fn load(dir: &str) -> Result<Embedder> {
        let vocab: HashMap<String, u32> = std::fs::read_to_string(format!("{dir}/vocab.txt")).with_context(|| format!("{dir}/vocab.txt"))?.lines().enumerate().map(|(i, l)| (l.to_string(), i as u32)).collect();
        let raw = std::fs::read(format!("{dir}/model.safetensors")).with_context(|| format!("{dir}/model.safetensors"))?;
        let hl = u64::from_le_bytes(raw[..8].try_into()?) as usize;
        let head = std::str::from_utf8(&raw[8..8 + hl])?;
        let re = fancy_regex::Regex::new(r#""([^"]+)":\{"dtype":"F32","shape":\[[\d,]*\],"data_offsets":\[(\d+),(\d+)\]\}"#)?;
        let mut w = Vec::new();
        let mut tensors = HashMap::new();
        for c in re.captures_iter(head) {
            let c = c?;
            let (a, b): (usize, usize) = (c[2].parse()?, c[3].parse()?);
            tensors.insert(c[1].to_string(), w.len());
            w.extend(raw[8 + hl + a..8 + hl + b].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())));
        }
        let t = |n: &str| tensors.get(n).copied().with_context(|| format!("tensor {n} missing in {dir}/model.safetensors"));
        if w[t("embeddings.LayerNorm.weight")?..].len() < D || t("embeddings.position_embeddings.weight")? - t("embeddings.LayerNorm.weight")? != D {
            bail!("{dir}: not a BERT of width {D}");
        }
        let mut offs = vec![t("embeddings.LayerNorm.weight")?, t("embeddings.LayerNorm.bias")?];
        let mut layers = 0;
        while tensors.contains_key(&format!("encoder.layer.{layers}.output.dense.weight")) {
            let p = format!("encoder.layer.{layers}");
            for n in ["attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "attention.output.LayerNorm", "intermediate.dense", "output.dense", "output.LayerNorm"] {
                offs.push(t(&format!("{p}.{n}.weight"))?);
                offs.push(t(&format!("{p}.{n}.bias"))?);
            }
            layers += 1;
        }
        if layers == 0 {
            bail!("{dir}: no encoder layers found");
        }
        Ok(Embedder { vocab, w, tensors, offs, layers, open: false, batch: BATCH })
    }

    /// BERT's uncased tokenizer: lower case, punctuation split off, longest-match word pieces.
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let unk = self.vocab["[UNK]"];
        let mut out = Vec::new();
        let mut word = String::new();
        let flush = |word: &mut String, out: &mut Vec<u32>| {
            if word.is_empty() {
                return;
            }
            let cs: Vec<char> = word.chars().collect();
            word.clear();
            if cs.len() > 100 {
                out.push(unk);
                return;
            }
            let (mut i, n0) = (0, out.len());
            while i < cs.len() {
                let mut j = cs.len();
                let hit = loop {
                    let mut s: String = if i > 0 { "##".into() } else { String::new() };
                    s.extend(&cs[i..j]);
                    if let Some(&id) = self.vocab.get(&s) {
                        break Some(id);
                    }
                    j -= 1;
                    if j == i {
                        break None;
                    }
                };
                match hit {
                    Some(id) => out.push(id),
                    None => {
                        out.truncate(n0);
                        out.push(unk);
                        return;
                    }
                }
                i = j;
            }
        };
        for c in text.chars().flat_map(|c| c.to_lowercase()) {
            if c.is_whitespace() || c.is_control() {
                flush(&mut word, &mut out);
            } else if !c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(&c) {
                flush(&mut word, &mut out);
                word.push(c);
                flush(&mut word, &mut out);
            } else {
                word.push(c);
            }
        }
        flush(&mut word, &mut out);
        out
    }

    /// The windows a passage is embedded as.
    pub fn windows(&self, text: &str) -> Vec<Vec<u32>> {
        self.tokenize(text).chunks(WIN - 2).map(|w| w.to_vec()).collect()
    }
    /// The window a question is embedded as (its start, if it is long).
    pub fn query(&self, text: &str) -> Vec<u32> {
        let mut q = self.tokenize(&format!("{QUERY_PREFIX}{}", text.trim()));
        q.truncate(WIN - 2);
        q
    }
    /// Unit-length embeddings of token windows (each at most WIN - 2 tokens, [CLS] / [SEP] added here).
    pub fn embed(&mut self, wins: &[&[u32]]) -> Result<Vec<[f32; D]>> {
        if !self.open {
            let e = unsafe { me_open(self.w.as_ptr(), self.w.len(), D as i32, HEADS as i32, NFF as i32, self.batch * WIN, self.batch * WIN * WIN, self.batch as i32) };
            self.open = true;
            if e != 0 {
                bail!("embedder: CUDA error {e}");
            }
        }
        let (cls, sep) = (self.vocab["[CLS]"] as usize, self.vocab["[SEP]"] as usize);
        let (we, pe, te) = (self.tensors["embeddings.word_embeddings.weight"], self.tensors["embeddings.position_embeddings.weight"], self.tensors["embeddings.token_type_embeddings.weight"]);
        // long windows together, so short ones (queries, chunk ends) are not padded to the full length
        let mut order: Vec<usize> = (0..wins.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(wins[i].len()));
        let mut out = vec![[0f32; D]; wins.len()];
        for batch in order.chunks(self.batch) {
            let t = wins[batch[0]].len() + 2;
            if t > WIN {
                bail!("embedder window of {t} tokens");
            }
            let mut x = vec![0f32; batch.len() * t * D];
            let mut lens = Vec::new();
            for (b, &i) in batch.iter().enumerate() {
                let toks = std::iter::once(cls).chain(wins[i].iter().map(|&v| v as usize)).chain(std::iter::once(sep));
                for (p, tok) in toks.enumerate() {
                    let dst = &mut x[(b * t + p) * D..][..D];
                    for k in 0..D {
                        dst[k] = self.w[we + tok * D + k] + self.w[pe + p * D + k] + self.w[te + k];
                    }
                }
                lens.push(wins[i].len() as i32 + 2);
            }
            let mut y = vec![0f32; batch.len() * D];
            let e = unsafe { me_run(self.offs.as_ptr(), self.layers as i32, x.as_ptr(), lens.as_ptr(), batch.len() as i32, t as i32, y.as_mut_ptr()) };
            if e != 0 {
                bail!("embedder: CUDA error {e}");
            }
            for (b, &i) in batch.iter().enumerate() {
                let v = &y[b * D..][..D];
                let n = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
                for k in 0..D {
                    out[i][k] = v[k] / n;
                }
            }
        }
        Ok(out)
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

fn load_emb(path: &str) -> Option<Vec<[f32; D]>> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 8 || &raw[..8] != EMB_MAGIC || (raw.len() - 8) % (D * 4) != 0 {
        return None;
    }
    Some(raw[8..].chunks_exact(D * 4).map(|r| std::array::from_fn(|k| f32::from_le_bytes(r[k * 4..k * 4 + 4].try_into().unwrap()))).collect())
}

pub struct Picked {
    /// indexes of the chunks to read, in document order
    pub keep: Vec<usize>,
    /// best window similarity per chunk
    pub score: Vec<f32>,
    pub embedded: usize,
    pub windows: usize,
}

/// The `k` chunks most similar to the question, plus the first one (it carries the start of the prompt).
/// A chunk's score is the best cosine similarity of its windows. Window embeddings are kept in
/// `dir/<hash of the chunk text>.emb`.
pub fn pick(model_dir: &str, dir: &str, chunks: &[&str], question: &str, k: usize) -> Result<Picked> {
    let mut em = Embedder::load(model_dir)?;
    let paths: Vec<String> = chunks.iter().map(|c| format!("{dir}/{:016x}.emb", fnv(c.as_bytes()))).collect();
    let mut embs: Vec<Option<Vec<[f32; D]>>> = paths.iter().map(|p| load_emb(p)).collect();
    let miss: Vec<usize> = (0..chunks.len()).filter(|&i| embs[i].is_none()).collect();
    let toks: Vec<Vec<u32>> = {
        use rayon::prelude::*;
        miss.par_iter().map(|&i| em.tokenize(chunks[i])).collect()
    };
    let mut q = em.tokenize(&format!("{QUERY_PREFIX}{}", question.trim()));
    q.truncate(WIN - 2);
    let mut wins: Vec<&[u32]> = vec![&q];
    let mut owner = Vec::new();
    for (m, t) in toks.iter().enumerate() {
        for w in t.chunks(WIN - 2) {
            wins.push(w);
            owner.push(m);
        }
    }
    let windows = wins.len() - 1;
    let all = em.embed(&wins)?;
    for (m, &i) in miss.iter().enumerate() {
        let v: Vec<[f32; D]> = owner.iter().zip(&all[1..]).filter(|(o, _)| **o == m).map(|(_, e)| *e).collect();
        let mut raw = EMB_MAGIC.to_vec();
        raw.extend(v.iter().flatten().flat_map(|f| f.to_le_bytes()));
        let tmp = format!("{}.tmp", paths[i]);
        std::fs::write(&tmp, raw)?;
        std::fs::rename(&tmp, &paths[i])?;
        embs[i] = Some(v);
    }
    let qe = &all[0];
    let score: Vec<f32> = embs.iter().map(|e| e.as_ref().unwrap().iter().map(|w| w.iter().zip(qe).map(|(a, b)| a * b).sum::<f32>()).fold(-1.0, f32::max)).collect();
    let mut rank: Vec<usize> = (1..chunks.len()).collect();
    rank.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    let mut keep: Vec<usize> = rank.into_iter().take(k).collect();
    if !chunks.is_empty() {
        keep.push(0);
    }
    keep.sort();
    Ok(Picked { keep, score, embedded: miss.len(), windows })
}

/// Test hook: token ids and the embedding of one text (first window), for comparison with a reference.
pub fn dump(model_dir: &str, text: &str) -> Result<()> {
    let mut em = Embedder::load(model_dir)?;
    let mut t = em.tokenize(text);
    t.truncate(WIN - 2);
    let e = em.embed(&[&t])?;
    println!("{t:?}");
    println!("{:?}", &e[0][..]);
    Ok(())
}

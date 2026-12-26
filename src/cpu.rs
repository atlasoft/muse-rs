//! Slow CPU reference path (f32 activations, f32 caches); the CUDA engine is checked against it.
use crate::gguf::Gguf;
use crate::model::*;
use anyhow::Result;

pub struct CpuEngine<'a> {
    g: &'a Gguf,
    pub cfg: Cfg,
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    pub n_past: usize,
    /// residual norm after every layer of the last step (for locating a first bad layer)
    pub trace: Vec<f32>,
}

impl<'a> CpuEngine<'a> {
    pub fn new(g: &'a Gguf) -> Result<CpuEngine<'a>> {
        let cfg = Cfg::load(g)?;
        Ok(CpuEngine { g, kc: vec![Vec::new(); cfg.n_layer], vc: vec![Vec::new(); cfg.n_layer], cfg, n_past: 0, trace: Vec::new() })
    }
    fn mm(&self, il: usize, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        Ok(raw_q4k(self.g, &format!("blk.{il}.{name}.weight"))?.gemv(x))
    }
    fn fv(&self, il: usize, name: &str) -> Result<Vec<f32>> {
        self.g.f32s(&format!("blk.{il}.{name}.weight"))
    }

    fn attn(&mut self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = self.cfg.clone();
        let (hd, nh, nkv) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv);
        let mut q = self.mm(il, "attn_q", x)?;
        let mut k = self.mm(il, "attn_k", x)?;
        let v = self.mm(il, "attn_v", x)?;
        let (qw, kw) = (self.fv(il, "attn_q_norm")?, self.fv(il, "attn_k_norm")?);
        let rope = if cfg.local[il] { Some(rope_table(self.n_past, hd, cfg.rope_base)) } else { None };
        let prep = |h: &mut [f32], w: &[f32]| {
            let n = rms_norm(h, Some(w), cfg.rms_eps);
            h.copy_from_slice(&n);
            if let Some(t) = &rope {
                for i in 0..hd / 2 {
                    let (x0, x1, c, s) = (h[2 * i], h[2 * i + 1], t[2 * i], t[2 * i + 1]);
                    h[2 * i] = x0 * c - x1 * s;
                    h[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        };
        q.chunks_exact_mut(hd).for_each(|h| prep(h, &qw));
        k.chunks_exact_mut(hd).for_each(|h| prep(h, &kw));
        self.kc[il].extend(k);
        self.vc[il].extend(v);
        let kd = nkv * hd;
        let n = self.kc[il].len() / kd;
        let first = if cfg.local[il] { n.saturating_sub(cfg.n_swa) } else { 0 };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let gk = h / (nh / nkv);
            let qh = &q[h * hd..(h + 1) * hd];
            let mut sc: Vec<f32> = (first..n)
                .map(|p| self.kc[il][p * kd + gk * hd..p * kd + (gk + 1) * hd].iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for (i, p) in (first..n).enumerate() {
                let w = sc[i] / sum;
                let vr = &self.vc[il][p * kd + gk * hd..p * kd + (gk + 1) * hd];
                for t in 0..hd {
                    o[h * hd + t] += w * vr[t];
                }
            }
        }
        let gate = self.mm(il, "attn_gate", x)?;
        for (a, g) in o.iter_mut().zip(&gate) {
            *a *= sigmoid(*g);
        }
        self.mm(il, "attn_output", &o)
    }

    /// Feed one token, return the logits for the next one.
    pub fn step(&mut self, tok: u32) -> Result<Vec<f32>> {
        let cfg = self.cfg.clone();
        let emb = raw_q4k(self.g, "token_embd.weight")?;
        let mut x = vec![0.0f32; cfg.n_embd];
        emb.row(tok as usize, &mut x);
        let mut x = rms_norm(&x, None, cfg.rms_eps);
        self.trace.clear();
        for il in 0..cfg.n_layer {
            let cur = rms_norm(&x, Some(&self.fv(il, "attn_norm")?), cfg.rms_eps);
            let a = self.attn(il, &cur)?;
            let a = rms_norm(&a, Some(&self.fv(il, "post_attention_norm")?), POST_EPS);
            for (v, d) in x.iter_mut().zip(&a) {
                *v += d;
            }
            let cur = rms_norm(&x, Some(&self.fv(il, "ffn_norm")?), cfg.rms_eps);
            let up = self.mm(il, "ffn_up", &cur)?;
            let gate = self.mm(il, "ffn_gate", &cur)?;
            let h: Vec<f32> = up.iter().zip(&gate).map(|(u, g)| silu(*g) * u).collect();
            let f = self.mm(il, "ffn_down", &h)?;
            let f = rms_norm(&f, Some(&self.fv(il, "post_ffw_norm")?), POST_EPS);
            for (v, d) in x.iter_mut().zip(&f) {
                *v += d;
            }
            self.trace.push(x.iter().map(|v| v * v).sum::<f32>().sqrt());
        }
        let out = rms_norm(&x, Some(&self.g.f32s("output_norm.weight")?), cfg.rms_eps);
        let mut l = raw_q4k(self.g, "output.weight")?.gemv(&out);
        finish_logits(&mut l, &cfg);
        self.n_past += 1;
        Ok(l)
    }
}

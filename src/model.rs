//! Model configuration and Q4_K weight access (CPU side).
use crate::gguf::{f16_to_f32, Gguf, T_Q4_K};
use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct Cfg {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_swa: usize,
    /// true = local layer (sliding window + RoPE), false = global layer
    pub local: Vec<bool>,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub logit_scale: f32,
    pub softcap: f32,
}

/// eps of the norms applied after attention and after the FFN
pub const POST_EPS: f32 = 1e-8;

impl Cfg {
    pub fn load(g: &Gguf) -> Result<Cfg> {
        let arch = g.s("general.architecture")?;
        if arch != "muse-glimmer" {
            bail!("unsupported architecture '{arch}' (expected muse-glimmer)");
        }
        let p = |k: &str| format!("muse-glimmer.{k}");
        let n_layer = g.u(&p("block_count"))? as usize;
        let local: Vec<bool> = match g.arr(&p("attention.sliding_window_pattern")) {
            Ok(a) => a.iter().map(|v| *v != 0.0).collect(),
            Err(_) => (0..n_layer).map(|i| i % 4 != 3).collect(),
        };
        let cfg = Cfg {
            n_layer,
            n_embd: g.u(&p("embedding_length"))? as usize,
            n_vocab: g.u(&p("vocab_size"))? as usize,
            n_head: g.u(&p("attention.head_count"))? as usize,
            n_head_kv: g.u(&p("attention.head_count_kv"))? as usize,
            head_dim: g.u(&p("attention.key_length"))? as usize,
            n_ff: g.u(&p("feed_forward_length"))? as usize,
            // MUSE_SWA shrinks the window of the local layers (testing only)
            n_swa: match std::env::var("MUSE_SWA").ok().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => g.u(&p("attention.sliding_window"))? as usize,
            },
            local,
            rms_eps: g.f(&p("attention.layer_norm_rms_epsilon"))? as f32,
            rope_base: g.f(&p("rope.freq_base_swa")).or_else(|_| g.f(&p("rope.freq_base")))? as f32,
            logit_scale: g.f(&p("logit_scale"))? as f32,
            softcap: g.f(&p("final_logit_softcapping")).unwrap_or(0.0) as f32,
        };
        if cfg.local.len() != n_layer
            || cfg.head_dim != 128
            || cfg.n_head != 32
            || cfg.n_head_kv != 2
            || g.u(&p("attention.value_length"))? as usize != cfg.head_dim
            || g.u(&p("rope.dimension_count"))? as usize != cfg.head_dim
            || cfg.n_embd % 256 != 0
            || cfg.n_ff % 256 != 0
        {
            bail!("unsupported Muse Glimmer configuration");
        }
        Ok(cfg)
    }
    pub fn qd(&self) -> usize {
        self.n_head * self.head_dim
    }
    pub fn kd(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

/// cos/sin table of one position for RoPE over consecutive pairs, computed the way ggml does
/// (theta multiplied up step by step in f32): [cos0, sin0, cos1, sin1, ...], head_dim floats.
pub fn rope_table(pos: usize, head_dim: usize, base: f32) -> Vec<f32> {
    let scale = base.powf(-2.0 / head_dim as f32);
    let mut theta = pos as f32;
    let mut t = Vec::with_capacity(head_dim);
    for _ in 0..head_dim / 2 {
        t.push(theta.cos());
        t.push(theta.sin());
        theta *= scale;
    }
    t
}

/// A Q4_K matrix in its GGUF layout: rows of cols/256 blocks of 144 bytes
/// {f16 d; f16 dmin; u8 scales[12]; u8 qs[128]}.
#[derive(Clone, Copy)]
pub struct RawQ4K<'a> {
    pub b: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

pub fn raw_q4k<'a>(g: &'a Gguf, name: &str) -> Result<RawQ4K<'a>> {
    let t = g.t(name)?;
    if t.ty != T_Q4_K {
        bail!("{name}: expected Q4_K, got type {}", t.ty);
    }
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    if cols % 256 != 0 {
        bail!("{name}: {cols} columns is not a multiple of 256");
    }
    Ok(RawQ4K { b: g.bytes(name)?, rows, cols })
}

/// A Q2_K matrix as stored in the file: 84-byte blocks {u8 scale_min[16]; u8 q[64]; f16 d; f16 dmin}.
pub struct RawQ2K<'a> {
    pub b: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}
pub fn raw_q2k<'a>(g: &'a Gguf, name: &str) -> Result<RawQ2K<'a>> {
    let t = g.t(name)?;
    if t.ty != crate::gguf::T_Q2_K {
        bail!("{name}: expected Q2_K, got type {}", t.ty);
    }
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    if cols % 256 != 0 {
        bail!("{name}: {cols} columns is not a multiple of 256");
    }
    Ok(RawQ2K { b: g.bytes(name)?, rows, cols })
}
impl<'a> RawQ2K<'a> {
    /// Repack for k_q2k_imma (see cuda/kernels.cu): nib [rows/16][cols/256][32 lanes][32], meta as Q4_K's
    /// with the two groups of a sub-block in the nibbles of its scale / min byte.
    pub fn repack(&self, nib: &mut [u8], meta: &mut [u8]) {
        use rayon::prelude::*;
        let nsb = self.cols / 256;
        assert!(self.rows % 16 == 0 && self.cols % 256 == 0, "matrix shape {}x{} does not tile", self.rows, self.cols);
        assert_eq!(nib.len(), self.rows * nsb * 64);
        nib.par_chunks_exact_mut(16 * nsb * 64).zip(meta.par_chunks_exact_mut(16 * nsb * 20)).enumerate().for_each(|(g, (n, m))| {
            for sb in 0..nsb {
                for gid in 0..8 {
                    for hi in 0..2 {
                        let blk = &self.b[((g * 16 + gid + 8 * hi) * nsb + sb) * 84..][..84];
                        let (sc, qs) = (&blk[..16], &blk[16..80]);
                        // weight `col` of the block: group col / 16 = half * 8 + j * 2 + p
                        let q = |col: usize| {
                            let (gq, l) = (col / 16, col % 16);
                            (qs[(gq / 8) * 32 + (gq % 2) * 16 + l] >> (2 * ((gq % 8) / 2))) & 3
                        };
                        for tig in 0..4 {
                            let rec = &mut n[(sb * 32 + gid * 4 + tig) * 32..][..32];
                            for jj in 0..2 {
                                for h in 0..2 {
                                    for b in 0..4 {
                                        let mut v = 0u8;
                                        for f in 0..4 {
                                            v |= q(32 * (4 * jj + f) + 16 * h + 4 * tig + b) << (2 * f);
                                        }
                                        rec[jj * 16 + (hi * 2 + h) * 4 + b] = v;
                                    }
                                }
                            }
                        }
                        let e = &mut m[((sb * 8 + gid) * 2 + hi) * 20..][..20];
                        e[..4].copy_from_slice(&blk[80..84]);
                        for t in 0..8 {
                            e[4 + t] = (sc[2 * t] & 15) | ((sc[2 * t + 1] & 15) << 4);
                            e[12 + t] = (sc[2 * t] >> 4) | ((sc[2 * t + 1] >> 4) << 4);
                        }
                    }
                }
            }
        });
    }
}

/// 6-bit scale and min of sub-block j (0..8) from the 12 packed bytes.
#[inline]
pub fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

impl<'a> RawQ4K<'a> {
    pub fn row_bytes(&self) -> usize {
        self.cols / 256 * 144
    }
    /// Dequantise row r.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        for (bi, blk) in self.b[r * rb..(r + 1) * rb].chunks_exact(144).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let (sc, qs) = (&blk[4..16], &blk[16..144]);
            let o = &mut out[bi * 256..(bi + 1) * 256];
            for c in 0..4 {
                let (s1, m1) = scale_min(2 * c, sc);
                let (s2, m2) = scale_min(2 * c + 1, sc);
                let (d1, n1, d2, n2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                for l in 0..32 {
                    let q = qs[c * 32 + l];
                    o[c * 64 + l] = d1 * (q & 0xF) as f32 - n1;
                    o[c * 64 + 32 + l] = d2 * (q >> 4) as f32 - n2;
                }
            }
        }
    }
    /// y = W x on the CPU (reference path; rows in parallel).
    pub fn gemv(&self, x: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        assert_eq!(x.len(), self.cols);
        (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0.0f32; self.cols],
                |w, r| {
                    self.row(r, w);
                    w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
                },
            )
            .collect()
    }
    /// Repack for the GPU kernels into the tile layout (see cuda/kernels.cu). Rows must be a multiple of
    /// 16. nib [rows/16][cols/256][32 lanes][64]; meta [rows/16][cols/256][8][2][20] with
    /// entry {f16 d; f16 dmin; u8 scale[8]; u8 min[8]}.
    pub fn repack(&self, nib: &mut [u8], meta: &mut [u8]) {
        use rayon::prelude::*;
        let nsb = self.cols / 256;
        assert!(self.rows % 16 == 0 && self.cols % 256 == 0, "matrix shape {}x{} does not tile", self.rows, self.cols);
        assert_eq!(nib.len(), self.rows * nsb * 128);
        nib.par_chunks_exact_mut(16 * nsb * 128).zip(meta.par_chunks_exact_mut(16 * nsb * 20)).enumerate().for_each(|(g, (n, m))| {
            for sb in 0..nsb {
                for gid in 0..8 {
                    for hi in 0..2 {
                        let blk = &self.b[((g * 16 + gid + 8 * hi) * nsb + sb) * 144..][..144];
                        let qs = &blk[16..144];
                        for tig in 0..4 {
                            let rec = &mut n[(sb * 32 + gid * 4 + tig) * 64..][..64];
                            for j in 0..4 {
                                for h in 0..2 {
                                    let src = j * 32 + h * 16 + tig * 4;
                                    rec[j * 16 + (hi * 2 + h) * 4..][..4].copy_from_slice(&qs[src..src + 4]);
                                }
                            }
                        }
                        let e = &mut m[((sb * 8 + gid) * 2 + hi) * 20..][..20];
                        e[..4].copy_from_slice(&blk[..4]);
                        for j in 0..8 {
                            let (sc, mn) = scale_min(j, &blk[4..16]);
                            e[4 + j] = sc;
                            e[12 + j] = mn;
                        }
                    }
                }
            }
        });
    }
}

#[inline]
pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}
#[inline]
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
/// y = x / sqrt(mean(x^2) + eps) * w
pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => x.iter().zip(w).map(|(v, w)| v * inv * w).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}
/// Final logit transform: scale, then tanh soft-cap.
pub fn finish_logits(l: &mut [f32], cfg: &Cfg) {
    for v in l.iter_mut() {
        *v *= cfg.logit_scale;
        if cfg.softcap > 0.0 {
            *v = (*v / cfg.softcap).tanh() * cfg.softcap;
        }
    }
}

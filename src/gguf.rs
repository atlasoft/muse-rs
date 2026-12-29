//! Minimal mmap-backed GGUF reader (v3, little endian).
use anyhow::{anyhow, bail, Result};
use memmap2::Mmap;
use std::collections::HashMap;

pub const T_F32: u32 = 0;
pub const T_F16: u32 = 1;
pub const T_Q8_0: u32 = 8;
pub const T_BF16: u32 = 30;
pub const T_MXFP4: u32 = 39;
pub const T_Q4_K: u32 = 12;
pub const T_Q2_K: u32 = 10;
pub const T_Q6_K: u32 = 14;

#[derive(Debug, Clone)]
pub enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(Vec<u8>),
    ArrNum(Vec<f64>),
    ArrStr(Vec<Vec<u8>>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<u64>,
    pub ty: u32,
    pub off: usize,
    pub nbytes: usize,
}

impl Tensor {
    pub fn n_elem(&self) -> usize {
        self.dims.iter().product::<u64>() as usize
    }
}

pub struct Gguf {
    pub file: std::fs::File,
    pub map: Mmap,
    pub kv: HashMap<String, Val>,
    pub tensors: HashMap<String, Tensor>,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("gguf: truncated header");
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<Vec<u8>> {
        let n = self.u64()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn num(&mut self, t: u32) -> Result<f64> {
        Ok(match t {
            0 => self.take(1)?[0] as f64,
            1 => self.take(1)?[0] as i8 as f64,
            2 => u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as f64,
            3 => i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as f64,
            4 => self.u32()? as f64,
            5 => self.u32()? as i32 as f64,
            6 => f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64,
            7 => (self.take(1)?[0] != 0) as u8 as f64,
            10 => self.u64()? as f64,
            11 => self.u64()? as i64 as f64,
            12 => f64::from_le_bytes(self.take(8)?.try_into().unwrap()),
            _ => bail!("gguf: bad scalar type {t}"),
        })
    }
    fn val(&mut self, t: u32) -> Result<Val> {
        Ok(match t {
            0 | 2 | 4 | 10 => Val::U(self.num(t)? as u64),
            1 | 3 | 5 | 11 => Val::I(self.num(t)? as i64),
            6 | 12 => Val::F(self.num(t)?),
            7 => Val::B(self.num(t)? != 0.0),
            8 => Val::S(self.str()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if et == 8 {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(self.str()?);
                    }
                    Val::ArrStr(v)
                } else {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(self.num(et)?);
                    }
                    Val::ArrNum(v)
                }
            }
            _ => bail!("gguf: bad value type {t}"),
        })
    }
}

pub fn type_nbytes(ty: u32, n: usize) -> Result<usize> {
    Ok(match ty {
        T_F32 => n * 4,
        T_F16 | T_BF16 => n * 2,
        T_Q8_0 => n / 32 * 34,
        T_MXFP4 => n / 32 * 17,
        2 => n / 32 * 18,
        3 => n / 32 * 20,
        6 => n / 32 * 22,
        7 => n / 32 * 24,
        10 => n / 256 * 84,
        11 => n / 256 * 110,
        T_Q4_K => n / 256 * 144,
        13 => n / 256 * 176,
        T_Q6_K => n / 256 * 210,
        15 => n / 256 * 292,
        // read by nothing here (a drafter's own trimmed head and its token table)
        23 => n / 256 * 136,
        24 => n,
        25 => n * 2,
        26 => n * 4,
        27 => n * 8,
        _ => bail!("gguf: unsupported tensor type id {ty}"),
    })
}

impl Gguf {
    pub fn open(path: &str) -> Result<Gguf> {
        let f = std::fs::File::open(path).map_err(|e| anyhow!("open {path}: {e}"))?;
        let map = unsafe { Mmap::map(&f)? };
        let mut r = Rd { b: &map[..], p: 0 };
        if r.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let ver = r.u32()?;
        if ver != 3 {
            bail!("unsupported GGUF version {ver}");
        }
        let nt = r.u64()? as usize;
        let nkv = r.u64()? as usize;
        let mut kv = HashMap::new();
        for _ in 0..nkv {
            let k = String::from_utf8_lossy(&r.str()?).to_string();
            let t = r.u32()?;
            let v = r.val(t)?;
            kv.insert(k, v);
        }
        let mut infos = Vec::with_capacity(nt);
        for _ in 0..nt {
            let name = String::from_utf8_lossy(&r.str()?).to_string();
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let ty = r.u32()?;
            let off = r.u64()? as usize;
            infos.push((name, dims, ty, off));
        }
        let align = match kv.get("general.alignment") {
            Some(Val::U(a)) => *a as usize,
            _ => 32,
        };
        let data_start = r.p.div_ceil(align) * align;
        let mut tensors = HashMap::new();
        for (name, dims, ty, off) in infos {
            let n: usize = dims.iter().product::<u64>() as usize;
            let nbytes = type_nbytes(ty, n).map_err(|e| anyhow!("{name}: {e}"))?;
            tensors.insert(name, Tensor { dims, ty, off: data_start + off, nbytes });
        }
        Ok(Gguf { file: f, map, kv, tensors })
    }

    /// True when every tensor's bytes are inside the mapped file (false for a partial download).
    pub fn complete(&self) -> bool {
        self.tensors.values().all(|t| t.off + t.nbytes <= self.map.len())
    }

    /// File offset of a slice that points into the mapping.
    pub fn file_off(&self, s: &[u8]) -> u64 {
        (s.as_ptr() as usize - self.map.as_ptr() as usize) as u64
    }

    pub fn t(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    /// Keep a tensor's pages in RAM (mlock on its part of the mapping). For tables that are looked up by
    /// row while decoding: a row whose page the kernel dropped costs a disk read in the middle of a pass.
    pub fn pin(&self, name: &str) -> Result<bool> {
        let b = self.bytes(name)?;
        let a0 = b.as_ptr() as usize & !4095;
        let len = (b.as_ptr() as usize + b.len() - a0 + 4095) & !4095;
        Ok(unsafe { libc::mlock(a0 as *const libc::c_void, len.min(self.map.as_ptr() as usize + self.map.len() - a0)) } == 0)
    }
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.t(name)?;
        if t.off + t.nbytes > self.map.len() {
            bail!("tensor {name} lies beyond end of file (incomplete download?)");
        }
        Ok(&self.map[t.off..t.off + t.nbytes])
    }
    pub fn u(&self, key: &str) -> Result<u64> {
        match self.kv.get(key) {
            Some(Val::U(v)) => Ok(*v),
            Some(Val::I(v)) => Ok(*v as u64),
            _ => bail!("missing/invalid metadata {key}"),
        }
    }
    pub fn f(&self, key: &str) -> Result<f64> {
        match self.kv.get(key) {
            Some(Val::F(v)) => Ok(*v),
            _ => bail!("missing/invalid metadata {key}"),
        }
    }
    pub fn s(&self, key: &str) -> Result<String> {
        match self.kv.get(key) {
            Some(Val::S(v)) => Ok(String::from_utf8_lossy(v).to_string()),
            _ => bail!("missing/invalid metadata {key}"),
        }
    }
    pub fn arr(&self, key: &str) -> Result<&Vec<f64>> {
        match self.kv.get(key) {
            Some(Val::ArrNum(v)) => Ok(v),
            _ => bail!("missing/invalid metadata {key}"),
        }
    }
    pub fn strs(&self, key: &str) -> Result<&Vec<Vec<u8>>> {
        match self.kv.get(key) {
            Some(Val::ArrStr(v)) => Ok(v),
            _ => bail!("missing/invalid metadata {key}"),
        }
    }

    /// Small float tensor (F32 / F16 / BF16) as f32.
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        let b = self.bytes(name)?;
        Ok(match t.ty {
            T_F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            T_BF16 => b
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
                .collect(),
            T_F16 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            T_Q8_0 => b.chunks_exact(34).flat_map(|c| {
                let d = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                c[2..].iter().map(move |q| d * (*q as i8) as f32)
            }).collect(),
            _ => bail!("{name}: expected a float tensor, got type {}", t.ty),
        })
    }
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e2 = 113u32; // 127 - 15 + 1
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Round-to-nearest-even f32 -> IEEE half (overflow saturates to infinity).
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        return sign | (half + ((rem > mid || (rem == mid && half & 1 == 1)) as u32)) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    sign | (half + ((rem > 0x1000 || (rem == 0x1000 && half & 1 == 1)) as u32)) as u16
}

//! CUDA engine: the whole model lives in VRAM (Q4_K weights repacked for the kernels).
use crate::gguf::Gguf;
use crate::model::*;
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::time::Instant;

type P = *mut c_void;

extern "C" {
    fn ms_err() -> i32;
    fn ms_init(free: *mut usize, total: *mut usize) -> i32;
    fn ms_mem(free: *mut usize, total: *mut usize);
    fn ms_alloc(bytes: usize) -> P;
    fn ms_alloc_host(bytes: usize) -> P;
    fn ms_zero(p: P, bytes: usize);
    fn ms_copy(dst: P, src: P, bytes: usize);
    fn ms_upload(dst: P, src: *const c_void, bytes: usize);
    fn ms_upload_async(dst: P, src_pinned: *const c_void, bytes: usize);
    fn ms_download(dst: *mut c_void, src: P, bytes: usize);
    fn ms_sync();
    fn ms_set_qmode(m: i32);
    fn ms_prep(x: P, g: P, w: P, norm: i32, eps: f32, xf: P, xi: P, sxf: P, sxi: P, xs: P, gmax: P, n: i32, nb: i32);
    fn ms_imma_setup(min_nb: i32) -> i32;
    fn ms_set_imma_seg(n: i32);
    fn ms_igemm(nib: P, meta: P, xi: P, xs: P, y: P, rows: i32, cols: i32, act: i32, nb: i32, bits: i32) -> i32;
    fn ms_set_q2_nt(n: i32);
    fn ms_gemv(nib: P, meta: P, nib2: P, meta2: P, xf: P, xi: P, sxf: P, sxi: P, scale: P, y: P, rows: i32, cols: i32, act: i32, nb: i32);
    fn ms_postnorm_add(upd: P, w: P, res: P, n: i32, eps: f32, nb: i32);
    #[allow(clippy::too_many_arguments)]
    fn ms_qkv(y: P, ysz: i32, nq: i32, nk: i32, hpg: i32, koff: i32, voff: i32, qw: P, kw: P, rope: P, rope_mode: i32, kc: P, vc: P, qt: P, row0: i32, ring: i32, eps: f32, nb: i32, q8: i32);
    #[allow(clippy::too_many_arguments)]
    fn ms_att_ref(sc: P, vc: P, y: P, r: P, i: i32, nk: i32, hpg: i32, rows: i32, ysz: i32, gate: i32, q8: i32);
    fn ms_att_dump(kc: P, qt: P, out: P, i: i32, nk: i32, hpg: i32, rows: i32, scale: f32, q8: i32);
    fn ms_attn(qt: P, kc: P, vc: P, r: P, rcap: usize, y: P, out: P, pos0: i32, nb: i32, swa: i32, end: i32, ring: i32, nk: i32, hpg: i32, ysz: i32, gate: i32, scale: f32, atp: i32, floor: i32, q8: i32);
    fn ms_frag_probe() -> i32;
    fn ms_kv_rows(cache: P, buf: P, which: i32, to_rows: i32, nk: i32, row0: i32, n: i32, q8: i32);
    fn ms_set_att(ig: i32, step: i32);
    fn ms_set_hole(h0: i32, h1: i32);
    fn ms_att_bench(rows: i32, nb: i32, atp: i32, var: i32, reps: i32);
    fn ms_gemm_bench(rows: i32, cols: i32, nb: i32, reps: i32);
    
    fn ms_h_gemm(w: P, x: P, xt: P, y: P, rows: i32, cols: i32, nb: i32);
    fn ms_dconv(inp: P, dyn_: P, base: P, out: P, side: i32, add: i32, n: i32, gs: i32, nb: i32);
    fn ms_topk(l: P, ids: P, vals: P, nv: i32, k: i32, nb: i32);
    fn ms_feat(x: P, feat: P, k: i32, nk: i32, n: i32, nb: i32);
    fn ms_pair(pred: P, succ: P, gate: P, ids: P, last: i32, out: P, k: i32, rank: i32, nb: i32);
}

const ACT_NONE: i32 = 0;
const ACT_QGKV: i32 = 3;
const NULL: P = std::ptr::null_mut();
/// most tokens in one pass over the weights
pub const MAXB: usize = 64;
/// most tokens in one pass without the tensor-core kernel (f32 / q8 activations)
const MAXB_DP: usize = 16;
const STATE_MAGIC: &[u8; 8] = b"MUSEKV02";
const CHUNK_MAGIC: &[u8; 8] = b"MUSECH01";
const TAIL_MAGIC: &[u8; 8] = b"MUSETL01";
const PERSIST_FORMAT: &str = "muse-state-dir-1";
/// Cache rows moved per step when saving or restoring (through `rowbuf`).
const SLAB_ROWS: usize = 8192;
/// See `GpuEngine::snapshot`.
#[derive(Default)]
pub struct Snapshot {
    pub pos: usize,
    bufs: Vec<P>,
    // paging state there: see `Paging`
    goff: usize,
    evicted: usize,
    epoch: usize,
    segs: Vec<Seg>,
}
fn chunk_uid() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let _ = NEXT.compare_exchange(0, t | 1, Ordering::Relaxed, Ordering::Relaxed);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
/// Rows of the global caches that leave the GPU at a time.
pub const PAGE_ROWS: usize = 2048;
const NO_CHUNK: usize = usize::MAX;
/// A stretch of rows of the global caches after the pinned ones: positions pos0.. as they were fed
/// (`chunk` = NO_CHUNK), or a chunk that was brought back.
#[derive(Clone, Copy)]
struct Seg {
    rows: usize,
    pos0: usize,
    chunk: usize,
}
/// Global-cache rows of `n` positions from `pos0` that were moved to host memory.
pub struct PageChunk {
    pub id: usize,
    /// names its file in a state directory (unique across runs)
    uid: u64,
    pub pos0: usize,
    pub n: usize,
    kv: Vec<u8>,
}
/// Paging of the global blocks' caches (`budget` > 0). They carry no position, so their rows need not
/// stay in order or stay at all: the first `pin` rows (the system message) are kept, of the rest at most
/// `budget`; the oldest go to host memory in chunks and can be appended again later. A position's row is
/// then somewhere else than at its number: the next token goes to row n_past - goff.
#[derive(Default)]
pub struct Paging {
    pub budget: usize,
    pub pin: usize,
    goff: usize,
    segs: std::collections::VecDeque<Seg>,
    pub chunks: Vec<PageChunk>,
    /// rows taken from the front so far; never goes back
    evicted: usize,
    /// counts the resets: a snapshot of an earlier one is void
    epoch: usize,
    next_id: usize,
    /// position ranges whose rows stay on the GPU (the user's messages): when they come up for paging
    /// they are appended again instead
    pub keep: Vec<(usize, usize)>,
    /// position ranges that leave first when room is needed, with a class (lower goes first): what the
    /// session can do without, such as the output of old tool calls. Sorted, apart from each other and
    /// from `keep`.
    pub cold: Vec<(usize, usize, u8)>,
    /// rows paged out per class of `cold`, and from the front
    pub stats: [usize; 4],
}
impl Paging {
    /// The class of `p` if it is in a cold range, and the positions from `p` to where that changes.
    fn cold_span(&self, p: usize) -> (Option<u8>, usize) {
        let k = self.cold.partition_point(|x| x.1 <= p);
        match self.cold.get(k) {
            Some(&(a, b, c)) if p >= a => (Some(c), b - p),
            Some(&(a, ..)) => (None, a - p),
            None => (None, usize::MAX / 2),
        }
    }
    /// Whether `p` is in a kept range, and the positions from `p` to where that changes.
    fn keep_span(&self, p: usize) -> (bool, usize) {
        for &(a, b) in &self.keep {
            if p < a {
                return (false, a - p);
            }
            if p < b {
                return (true, b - p);
            }
        }
        (false, usize::MAX)
    }
}
/// A range of rows of one key or value cache.
struct CacheRows {
    /// > 0: an 8-bit cache of that many rows (see cuda/kernels.cu)
    q8: usize,
    cache: P,
    values: bool,
    nk: usize,
    row0: usize,
    rows: usize,
}

/// Attention splits a cache into parts of `att_atp` row tiles (16 rows each) so that a cache of `ring` rows
/// with `nk` key/value heads has about `att_target()` (part, head) pairs at most. The split depends only
/// on the cache, never on the pass, so results do not depend on the pass size.
fn att_target() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("MUSE_ATT_PARTS").ok().and_then(|v| v.parse().ok()).unwrap_or(128usize).clamp(8, 8192))
}
fn att_atp(ring: usize, nk: usize) -> i32 {
    (ring.div_ceil(16) * nk).div_ceil(att_target()).max(1) as i32
}
/// extra rows in the ring of a local layer, so a pass (and a rolled-back draft) never overwrites a row still in a window
const RING_PAD: usize = 64;
/// largest top-k selected on the GPU
pub const TOPK_MAX: usize = 64;

/// MUSE_FEAT_DUMP=DIR (training data for the drafter): every generation writes DIR/NNNNN.fc, records
/// {u32 pos0, u32 count, count x n_embd f16}: the drafter's context vectors (fc output, before its norm)
/// of the positions given to it, and DIR/NNNNN.ids {u32 prompt tokens, then all token ids as u32}.
/// With MUSE_FEAT_DUMP_DRAFTS=1 also DIR/NNNNN.dr, a record per draft: {u32 pos, u32 last, u32 nb,
/// nb x 16 i32 candidate ids, nb x 16 f32 logits, nb x n_embd f16 final states}.
static FDUMP: std::sync::Mutex<Option<(std::path::PathBuf, std::fs::File, Option<std::fs::File>)>> = std::sync::Mutex::new(None);
static FDUMP_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The server dumps only the requests that ask for it ("muse_dump": true); the command line always does.
static FDUMP_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn feat_dump_enable(on: bool) {
    FDUMP_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn feat_dump_start() -> Result<()> {
    let Ok(dir) = std::env::var("MUSE_FEAT_DUMP") else { return Ok(()) };
    if !FDUMP_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(());
    }
    std::fs::create_dir_all(&dir)?;
    let mut k = FDUMP_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut base = std::path::Path::new(&dir).join(format!("{k:05}"));
    while base.with_extension("ids").exists() || base.with_extension("fc").exists() {
        k = FDUMP_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        base = std::path::Path::new(&dir).join(format!("{k:05}"));
    }
    let fc = std::fs::File::create(base.with_extension("fc"))?;
    let dr = if std::env::var("MUSE_FEAT_DUMP_DRAFTS").is_ok() { Some(std::fs::File::create(base.with_extension("dr"))?) } else { None };
    *FDUMP.lock().unwrap() = Some((base, fc, dr));
    Ok(())
}
pub fn feat_dump_end(n_prompt: usize, toks: &[u32]) -> Result<()> {
    let Some((base, _, _)) = FDUMP.lock().unwrap().take() else { return Ok(()) };
    let mut b = Vec::with_capacity(4 + toks.len() * 4);
    b.extend_from_slice(&(n_prompt as u32).to_le_bytes());
    toks.iter().for_each(|t| b.extend_from_slice(&t.to_le_bytes()));
    std::fs::write(base.with_extension("ids"), b)?;
    Ok(())
}
fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| crate::gguf::f32_to_f16(*x).to_le_bytes()).collect()
}
fn check() -> Result<()> {
    let e = unsafe { ms_err() };
    if e != 0 {
        bail!("CUDA error {e}");
    }
    Ok(())
}
fn dev_alloc(bytes: usize) -> Result<P> {
    let p = unsafe { ms_alloc(bytes.max(16)) };
    check()?;
    unsafe { ms_zero(p, bytes.max(16)) };
    Ok(p)
}
fn dev_f32(v: &[f32]) -> Result<P> {
    let p = dev_alloc(v.len() * 4)?;
    unsafe { ms_upload(p, v.as_ptr() as *const c_void, v.len() * 4) };
    check()?;
    Ok(p)
}
/// Upload a small float tensor as half precision.
fn dev_bytes(v: &[u8]) -> Result<P> {
    let p = dev_alloc(v.len())?;
    unsafe { ms_upload(p, v.as_ptr() as *const c_void, v.len()) };
    check()?;
    Ok(p)
}
const _: () = assert!(RING_PAD % 16 == 0);

fn off(p: P, floats: usize) -> P {
    unsafe { (p as *mut f32).add(floats) as P }
}

/// A [rows][cols] matrix as halves in the order k_h_gemm reads it: [rows / 16][cols / 16][16][16].
fn dev_f16_tiled(v: &[f32], cols: usize) -> Result<P> {
    let rows = v.len() / cols;
    if v.len() != rows * cols || rows % 16 != 0 || cols % 16 != 0 {
        bail!("projection of {} values and {cols} columns cannot be tiled", v.len());
    }
    let mut h = vec![0u16; v.len()];
    let mut o = 0;
    for rb in 0..rows / 16 {
        for k in 0..cols / 16 {
            for r in 0..16 {
                for c in 0..16 {
                    h[o] = crate::gguf::f32_to_f16(v[(rb * 16 + r) * cols + k * 16 + c]);
                    o += 1;
                }
            }
        }
    }
    let p = dev_alloc(h.len() * 2)?;
    unsafe { ms_upload(p, h.as_ptr() as *const c_void, h.len() * 2) };
    check()?;
    Ok(p)
}

/// A Q4_K matrix (or several stacked row-wise) in VRAM.
#[derive(Clone, Copy)]
struct Mat {
    nib: P,
    meta: P,
    rows: i32,
    cols: i32,
    /// 4: Q4_K, 2: Q2_K
    bits: i32,
}

fn upload_mat(g: &Gguf, names: &[String], bytes: &mut usize) -> Result<Mat> {
    if g.t(&names[0])?.ty == crate::gguf::T_Q2_K {
        let raws: Vec<crate::model::RawQ2K> = names.iter().map(|n| crate::model::raw_q2k(g, n)).collect::<Result<_>>()?;
        let cols = raws[0].cols;
        if raws.iter().any(|r| r.cols != cols) {
            bail!("stacked matrices with different widths");
        }
        let rows: usize = raws.iter().map(|r| r.rows).sum();
        let (nb, mb) = (rows * cols / 4, rows * cols / 256 * 20);
        let (mut nib, mut meta) = (vec![0u8; nb], vec![0u8; mb]);
        let mut r0 = 0;
        for r in &raws {
            r.repack(&mut nib[r0 * cols / 4..(r0 + r.rows) * cols / 4], &mut meta[r0 * cols / 256 * 20..(r0 + r.rows) * cols / 256 * 20]);
            r0 += r.rows;
        }
        let (dn, dm) = (dev_alloc(nb)?, dev_alloc(mb)?);
        unsafe {
            ms_upload(dn, nib.as_ptr() as *const c_void, nb);
            ms_upload(dm, meta.as_ptr() as *const c_void, mb);
        }
        check()?;
        *bytes += nb + mb;
        return Ok(Mat { nib: dn, meta: dm, rows: rows as i32, cols: cols as i32, bits: 2 });
    }
    let raws: Vec<RawQ4K> = names.iter().map(|n| raw_q4k(g, n)).collect::<Result<_>>()?;
    let cols = raws[0].cols;
    if raws.iter().any(|r| r.cols != cols) {
        bail!("stacked matrices with different widths");
    }
    let rows: usize = raws.iter().map(|r| r.rows).sum();
    let (nb, mb) = (rows * cols / 2, rows * cols / 256 * 20);
    let mut nib = vec![0u8; nb];
    let mut meta = vec![0u8; mb];
    let mut r0 = 0;
    for r in &raws {
        r.repack(&mut nib[r0 * cols / 2..(r0 + r.rows) * cols / 2], &mut meta[r0 * cols / 256 * 20..(r0 + r.rows) * cols / 256 * 20]);
        r0 += r.rows;
    }
    let (dn, dm) = (dev_alloc(nb)?, dev_alloc(mb)?);
    unsafe {
        ms_upload(dn, nib.as_ptr() as *const c_void, nb);
        ms_upload(dm, meta.as_ptr() as *const c_void, mb);
    }
    check()?;
    *bytes += nb + mb;
    Ok(Mat { nib: dn, meta: dm, rows: rows as i32, cols: cols as i32, bits: 4 })
}

struct Layer {
    local: bool,
    attn_norm: P,
    /// q | gate | k | v stacked: one pass over the pre-attention input
    qgkv: Mat,
    qn: P,
    kn: P,
    wo: Mat,
    post_attn: P,
    ffn_norm: P,
    up: Mat,
    gate: Mat,
    down: Mat,
    post_ffn: P,
    /// key / value cache: [ring][2][128] f32; position p lives in row p mod ring.
    /// ring = n_swa + RING_PAD on local layers, n_ctx on global ones
    ring: usize,
    kc: P,
    vc: P,
    /// > 0: the caches hold bytes with a scale per row (global blocks with MUSE_KV=int8); their rows
    q8: usize,
}

#[derive(Default, Clone, Copy)]
pub struct Prof {
    pub attn: f64,
    pub ffn: f64,
    pub head: f64,
    pub tokens: u64,
}

/// One block of the DFlash-2 drafter.
struct DLayer {
    attn_norm: P,
    attn_base: P,
    attn_proj: P,
    /// q | k | v stacked; `kv` is a view of its last rows
    qkv: Mat,
    kv: Mat,
    qn: P,
    kn: P,
    wo: Mat,
    ffn_norm: P,
    ffn_base: P,
    ffn_proj: P,
    up: Mat,
    gate: Mat,
    down: Mat,
    kc: P,
    vc: P,
}

/// DFlash-2 drafter: a non-causal block model over [last token, mask x (block - 1)] that attends keys and
/// values built from the target's hidden states, plus a pairwise selector over the top-k candidates.
struct Drafter {
    layers: Vec<DLayer>,
    fc: Mat,
    enc_norm: P,
    out_norm: P,
    sel_hidden: P,
    /// selector_predecessor / selector_successor: [vocabulary][rank] bf16, and the pair scores of a block
    sel_pred: P,
    sel_succ: P,
    pair: P,
    xt: P,
    top_id: P,
    top_val: P,
    gate: P,
    target_layers: Vec<usize>,
    block: usize,
    top_k: usize,
    rank: usize,
    mask: u32,
    swa: usize,
    ring: usize,
    nk: usize,
    gs: usize,
    rope_base: f32,
    eps: f32,
    /// positions 0..n_inj have keys/values in the drafter cache
    n_inj: usize,
    dx: P,
    ca: P,
    cb: P,
    dyn_: P,
    /// target features of the last pass: [token][target layer][n_embd]
    feat: P,
}

#[derive(Default, Clone, Copy)]
pub struct DraftProf {
    pub inject: f64,
    pub draft: f64,
    pub walk: f64,
    /// with --profile: [embed + upload, attention halves, ffn halves, head, top-k + gate + download] seconds
    pub sect: [f64; 5],
    pub n: u64,
    /// seconds spent reading embedding rows from the model file: in drafts, in target passes
    pub emb: [f64; 2],
}

pub struct GpuEngine<'a> {
    g: &'a Gguf,
    pub cfg: Cfg,
    layers: Vec<Layer>,
    out_norm: P,
    output: Mat,
    // work buffers
    xin: P,
    x: P,
    cur_f: P,
    cur_i: P,
    sxf: P,
    sxq: P,
    hid2: P,
    gmax: P,
    scale: P,
    yq: P,
    ao: P,
    upd: P,
    hid: P,
    /// attention scratch: part records, `att_cap` floats
    att: P,
    /// plain cache rows on their way to or from a file
    rowbuf: P,
    /// diagnostics: seconds until a pass's launches were all issued, seconds until it was done, passes
    /// lowest row of the global caches written since the state directory was last saved, and the rows
    /// that are right on disk (see `persist_save`)
    dirty: std::cell::Cell<usize>,
    persist_rows: usize,
    pub enq: (f64, f64, u64),
    pub fine: [f64; 13],
    pub fine_on: bool,
    qt: P,
    att_cap: usize,
    rope: P,
    logits: P,
    // pinned host I/O
    io_emb: *mut f32,
    io_rope: *mut f32,
    io_logits: *mut f32,
    out: Vec<f32>,
    n_out: usize,
    qmode: i32,
    mma_min: usize,
    kcheck: bool,
    pub n_ctx: usize,
    pub n_past: usize,
    pub page: Paging,
    /// Positions below these are invisible to the local blocks, the global blocks and the drafter
    /// (chunked ingestion: caches that were restored or never filled there).
    pub floor_local: usize,
    pub floor_global: usize,
    pub floor_draft: usize,
    pub trace_on: bool,
    pub trace: Vec<f32>,
    pub profile: bool,
    pub prof: Prof,
    pub weight_bytes: usize,
    drafter: Option<Drafter>,
    pub dprof: DraftProf,
    /// > 0: passes return only the top-k logits of each position (`cands_at`), selected on the GPU
    pub topk: usize,
    cands: Vec<Vec<(u32, f32)>>,
    tk_id: P,
    tk_val: P,
}

impl<'a> GpuEngine<'a> {
    pub fn new(g: &'a Gguf, n_ctx: usize, qmode: i32) -> Result<GpuEngine<'a>> {
        let cfg = Cfg::load(g)?;
        let (mut free, mut total) = (0usize, 0usize);
        if unsafe { ms_init(&mut free, &mut total) } != 0 {
            bail!("CUDA init failed");
        }
        eprintln!("[gpu] VRAM free {:.1} / {:.1} GiB", free as f64 / 1073741824.0, total as f64 / 1073741824.0);
        // The integer tensor-core kernel handles every pass size in the default activation mode.
        // MUSE_IMMA_MIN=N keeps passes below N inputs on the plain kernel; 0 turns it off.
        let mut mma_min = usize::MAX;
        unsafe {
            ms_set_qmode(qmode);
            let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
            ms_set_att(env("MUSE_ATT_IG"), env("MUSE_ATT_STEP").min(64));
            if ms_frag_probe() == 0 {
                bail!("this GPU orders tensor-core registers differently from what the attention kernel expects");
            }
            let imma_min: usize = std::env::var("MUSE_IMMA_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            ms_set_imma_seg(std::env::var("MUSE_IMMA_SEG").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
            if qmode == 1 && imma_min > 0 {
                if ms_imma_setup(imma_min as i32) != 0 {
                    mma_min = imma_min;
                } else {
                    eprintln!("[gpu] integer tensor-core kernel not usable on this device, using the plain one");
                }
            }
        }
        let t0 = Instant::now();
        let mut bytes = 0usize;
        let (n, nff, kd) = (cfg.n_embd, cfg.n_ff, cfg.kd());
        let mut layers = Vec::new();
        for il in 0..cfg.n_layer {
            let nm = |s: &str| format!("blk.{il}.{s}.weight");
            let fv = |s: &str| -> Result<P> { dev_f32(&g.f32s(&nm(s))?) };
            // rows are addressed in tiles of 16
            let rows = (if cfg.local[il] { (cfg.n_swa + RING_PAD).min(n_ctx) } else { n_ctx }).next_multiple_of(16);
            // MUSE_KV=int8: the global blocks' caches hold bytes (half the memory, see cuda/kernels.cu)
            let q8 = if !cfg.local[il] && std::env::var("MUSE_KV").map_or(false, |v| v == "int8") { rows } else { 0 };
            let l = Layer {
                local: cfg.local[il],
                attn_norm: fv("attn_norm")?,
                qgkv: upload_mat(g, &[nm("attn_q"), nm("attn_gate"), nm("attn_k"), nm("attn_v")], &mut bytes)?,
                qn: fv("attn_q_norm")?,
                kn: fv("attn_k_norm")?,
                wo: upload_mat(g, &[nm("attn_output")], &mut bytes)?,
                post_attn: fv("post_attention_norm")?,
                ffn_norm: fv("ffn_norm")?,
                up: upload_mat(g, &[nm("ffn_up")], &mut bytes)?,
                gate: upload_mat(g, &[nm("ffn_gate")], &mut bytes)?,
                down: upload_mat(g, &[nm("ffn_down")], &mut bytes)?,
                post_ffn: fv("post_ffw_norm")?,
                ring: rows,
                kc: dev_alloc(if q8 > 0 { q8 * (kd + 8) } else { rows * kd * 2 })?,
                vc: dev_alloc(if q8 > 0 { q8 * (kd + 8) } else { rows * kd * 2 })?,
                q8,
            };
            if l.qgkv.rows as usize != 2 * cfg.qd() + 2 * kd || l.qgkv.cols as usize != n || l.up.rows as usize != nff {
                bail!("unexpected tensor shapes in block {il}");
            }
            layers.push(l);
            if il % 13 == 12 {
                eprintln!("[gpu] {} / {} blocks in VRAM ({:.1} GiB, {:.0}s)", il + 1, cfg.n_layer, bytes as f64 / 1073741824.0, t0.elapsed().as_secs_f64());
            }
        }
        let output = upload_mat(g, &["output.weight".to_string()], &mut bytes)?;
        // token embeddings are read by row from the mapped file on every pass
        if !g.pin("token_embd.weight")? {
            eprintln!("[gpu] token embeddings could not be locked in RAM (ulimit -l); cold rows will be read from disk");
        }
        let nv = cfg.n_vocab;
        let f = |nf: usize| dev_alloc(nf * 4 * MAXB);
        // attention scratch: records of 2080 floats per (input, key/value head, part), at most
        // att_parts() of them per input, 16 inputs at a time
        let att_cap = 64 * 2080 * (att_target() + 8);
        let io = unsafe { ms_alloc_host((n + cfg.head_dim + nv) * 4 * MAXB) } as *mut f32;
        check()?;
        let e = GpuEngine {
            g,
            layers,
            out_norm: dev_f32(&g.f32s("output_norm.weight")?)?,
            output,
            xin: f(n)?,
            x: f(n)?,
            cur_f: f(nff)?,
            cur_i: dev_alloc(nff * MAXB)?,
            sxf: f(nff / 32)?,
            sxq: f(nff / 32)?,
            hid2: f(nff)?,
            gmax: f(1)?,
            scale: f(nff / 32)?,
            yq: f(2 * cfg.qd() + 2 * kd)?,
            ao: f(cfg.qd())?,
            upd: f(n)?,
            hid: f(nff)?,
            att: dev_alloc(att_cap * 4)?,
            rowbuf: dev_alloc(SLAB_ROWS * 8 * 128 * 2)?,
            dirty: std::cell::Cell::new(0),
            persist_rows: 0,
            enq: (0.0, 0.0, 0),
            fine: [0.0; 13],
            fine_on: std::env::var("MUSE_FINE").is_ok(),
            qt: dev_alloc(MAXB * 8 * 128 * 16 * 2)?,
            att_cap,
            rope: f(cfg.head_dim)?,
            logits: f(nv)?,
            io_emb: io,
            io_rope: unsafe { io.add(n * MAXB) },
            io_logits: unsafe { io.add((n + cfg.head_dim) * MAXB) },
            out: vec![0.0; nv * MAXB],
            n_out: 1,
            qmode,
            mma_min,
            kcheck: std::env::var("MUSE_KCHECK").is_ok(),
            n_ctx,
            n_past: 0,
            page: Paging::default(),
            floor_local: 0,
            floor_global: 0,
            floor_draft: 0,
            trace_on: false,
            trace: Vec::new(),
            profile: false,
            prof: Prof::default(),
            weight_bytes: bytes,
            drafter: None,
            dprof: DraftProf::default(),
            topk: 0,
            cands: Vec::new(),
            tk_id: dev_alloc(MAXB * TOPK_MAX * 4)?,
            tk_val: dev_alloc(MAXB * TOPK_MAX * 4)?,
            cfg,
        };
        unsafe { ms_mem(&mut free, &mut total) };
        eprintln!(
            "[gpu] weights {:.2} GiB in VRAM, loaded in {:.1}s; context {} tokens; VRAM free {:.1} GiB; activations {}",
            bytes as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64(),
            n_ctx,
            free as f64 / 1073741824.0,
            ["f32", "int8 (one scale per vector)", "int8 (scale per 32)"][qmode as usize]
        );
        Ok(e)
    }

    /// Most tokens `step_batch` takes in one pass.
    pub fn max_pass(&self) -> usize {
        if self.mma_min <= 2 { MAXB } else { MAXB_DP }
    }
    /// Drop everything after the first `n` tokens (cache rows are simply overwritten later).
    pub fn truncate(&mut self, n: usize) {
        let mut d = self.n_past.saturating_sub(n);
        self.n_past -= d;
        if n == 0 {
            let pg = &mut self.page;
            (pg.goff, pg.epoch) = (0, pg.epoch + 1);
            pg.segs.clear();
            pg.chunks.clear();
        }
        // the rows dropped are the newest ones
        while d > 0 {
            let Some(s) = self.page.segs.back_mut() else { break };
            let k = d.min(s.rows);
            s.rows -= k;
            d -= k;
            if s.rows == 0 {
                self.page.segs.pop_back();
            }
        }
    }
    /// Rows in use in the global caches.
    pub fn rows(&self) -> usize {
        self.n_past - self.page.goff
    }
    /// Tokens that still fit. With paging the oldest rows make room, so only a pass has to fit.
    pub fn room(&self) -> usize {
        if self.page.budget > 0 { usize::MAX / 2 } else { self.n_ctx - self.rows() }
    }
    /// Turn paging on: at most `budget` rows after the pinned ones stay in the global caches.
    pub fn page_setup(&mut self, budget: usize) -> Result<()> {
        if budget < 4 * PAGE_ROWS {
            bail!("--page needs at least {} rows", 4 * PAGE_ROWS);
        }
        self.page.budget = budget;
        Ok(())
    }
    /// The first `pin` rows are never paged out (set before anything after them is fed).
    pub fn page_pin(&mut self, pin: usize) -> Result<()> {
        if self.page.budget == 0 {
            return Ok(());
        }
        if !self.page.segs.is_empty() && pin != self.page.pin {
            bail!("the pinned rows cannot change in the middle of a context");
        }
        if pin + self.page.budget + MAXB > self.n_ctx {
            bail!("{pin} pinned rows and {} paged ones do not fit in a context of {} (raise --ctx or lower --page)", self.page.budget, self.n_ctx);
        }
        self.page.pin = pin;
        Ok(())
    }
    pub fn page_live(&self, id: usize) -> bool {
        self.page.segs.iter().any(|s| s.chunk == id)
    }
    /// Host memory held by the chunks.
    pub fn page_bytes(&self) -> usize {
        self.page.chunks.iter().map(|c| c.kv.len()).sum()
    }
    fn touch(&self, row: usize) {
        self.dirty.set(self.dirty.get().min(row));
    }
    fn move_rows(&self, src: usize, dst: usize, n: usize) {
        self.touch(dst);
        for c in self.global_rows(0, 0) {
            // slab by slab through a buffer; from the far end when moving up, so nothing is overwritten
            // before it was read
            let slabs = n.div_ceil(SLAB_ROWS);
            for k in 0..slabs {
                let k = if dst > src { slabs - 1 - k } else { k };
                let (done, m) = (k * SLAB_ROWS, (n - k * SLAB_ROWS).min(SLAB_ROWS));
                unsafe {
                    ms_kv_rows(c.cache, self.rowbuf, c.values as i32, 1, c.nk as i32, (src + done) as i32, m as i32, c.q8 as i32);
                    ms_kv_rows(c.cache, self.rowbuf, c.values as i32, 0, c.nk as i32, (dst + done) as i32, m as i32, c.q8 as i32);
                }
            }
        }
    }
    /// Put plain rows (see `rows_dump`) at rows row0.. of the global caches.
    pub fn rows_load(&self, row0: usize, data: &[u8]) -> Result<()> {
        self.touch(row0);
        self.restore_rows(&mut &data[..], &self.global_rows(row0, data.len() / (26 * 512)))
    }
    fn restore_windows(&mut self, s: &Snapshot) {
        for (src, (dst, n)) in s.bufs.iter().zip(&self.window_bufs()) {
            unsafe { ms_copy(*dst, *src, *n) };
        }
        self.n_past = s.pos;
        (self.floor_local, self.floor_global, self.floor_draft) = (0, 0, 0);
        if let Some(d) = self.drafter.as_mut() {
            d.n_inj = s.pos;
        }
    }
    /// Start a context from a system message that was read before: `rows` are its global rows, `s` the
    /// snapshot taken right after it.
    pub fn restore_fresh(&mut self, s: &Snapshot, rows: &[u8]) -> Result<()> {
        self.truncate(0);
        self.rows_load(0, rows)?;
        self.restore_windows(s);
        check()
    }
    /// Swap the system message under a conversation. `s`: a snapshot of the conversation, whose first
    /// `old` rows are the old system message; `put` writes the `new` rows of the other one at rows 0..
    /// (it is called on an empty context at position 0 and may read tokens or load rows). The
    /// conversation's rows stay as they were computed, under the old system message: an approximation,
    /// like a restored chunk. Its positions keep their numbers; only relative positions matter to the
    /// local blocks. false: not possible here, nothing was changed beyond going back to `s`.
    pub fn swap_system(&mut self, s: &Snapshot, old: usize, new: usize, put: &mut dyn FnMut(&mut GpuEngine) -> Result<()>) -> Result<bool> {
        self.restore(s)?;
        let (conv, goff, pos) = (self.rows() - old, self.page.goff, self.n_past);
        if goff + old < new || new + conv + MAXB > self.n_ctx || (self.page.budget > 0 && new + self.page.budget + MAXB > self.n_ctx) {
            return Ok(false);
        }
        if new > old {
            self.move_rows(old, new, conv);
        }
        // the other system message is read with nothing else in sight and without paging
        let segs = std::mem::take(&mut self.page.segs);
        let budget = std::mem::replace(&mut self.page.budget, 0);
        (self.n_past, self.page.goff) = (0, 0);
        self.draft_restart(0);
        let r = put(self);
        self.page.budget = budget;
        r?;
        if self.n_past != new {
            bail!("system message of {new} tokens expected, {} were put", self.n_past);
        }
        if new < old {
            self.move_rows(old, new, conv);
        }
        self.restore_windows(s);
        self.n_past = pos;
        self.page.segs = segs;
        self.page.goff = goff + old - new;
        self.page.pin = if budget > 0 { new } else { 0 };
        check()?;
        Ok(true)
    }
    /// For `put` of `swap_system` when the rows are loaded instead of read.
    pub fn set_pos(&mut self, n: usize) {
        self.n_past = n;
    }
    /// Take at least `want` of the oldest rows after the pinned ones out of the global caches: fed
    /// positions become chunks in host memory, chunks that had been brought back are just dropped.
    fn page_out(&mut self, want: usize) -> Result<()> {
        let t0 = Instant::now();
        let cold = self.page_out_cold(want)?;
        let (pin, mut freed, mut made) = (self.page.pin, 0, 0);
        let mut again = Vec::new();
        while cold + freed < want {
            let Some(s) = self.page.segs.front().copied() else { break };
            if s.chunk != NO_CHUNK {
                freed += s.rows;
                self.page.segs.pop_front();
                if self.page.keep_span(s.pos0).0 {
                    again.push(s.chunk);
                }
                continue;
            }
            let (kept, span) = self.page.keep_span(s.pos0);
            let take = s.rows.min(PAGE_ROWS).min(span);
            if kept {
                again.push(self.page.next_id);
            }
            let mut kv = Vec::with_capacity(take * 26 * 512);
            self.dump_rows(&mut kv, &self.global_rows(pin + freed, take))?;
            let pg = &mut self.page;
            pg.chunks.push(PageChunk { id: pg.next_id, uid: chunk_uid(), pos0: s.pos0, n: take, kv });
            pg.next_id += 1;
            made += 1;
            let f = pg.segs.front_mut().unwrap();
            (f.pos0, f.rows) = (f.pos0 + take, f.rows - take);
            if f.rows == 0 {
                pg.segs.pop_front();
            }
            freed += take;
        }
        if cold + freed == 0 {
            bail!("nothing left to page out");
        }
        if freed > 0 {
            let rows = self.rows();
            self.move_rows(pin + freed, pin, rows - pin - freed);
            self.page.goff += freed;
            self.page.evicted += freed;
            self.page.stats[3] += freed;
        }
        check()?;
        let kept = again.len();
        for id in again {
            self.page_in(id)?;
        }
        crate::otel::span("page_out", t0, serde_json::json!({"rows": cold + freed, "cold_rows": cold, "front_rows": freed}));
        crate::otel::add("muse_paged_out_rows_total", (cold + freed) as f64);
        crate::otel::add("muse_paged_out_cold_rows_total", cold as f64);
        eprintln!(
            "[page] {} rows out of the GPU ({cold} of them marked cold; {made} new chunks from the front, {kept} kept ones appended again) in {:.0} ms; {} rows live, {} chunks in memory ({:.2} GiB)",
            cold + freed,
            t0.elapsed().as_secs_f64() * 1e3,
            self.rows(),
            self.page.chunks.len(),
            self.page_bytes() as f64 / 1073741824.0
        );
        Ok(())
    }
    /// The first part of `page_out`: rows of the `cold` ranges, lowest class first and oldest first
    /// within a class, wherever they are except among the newest quarter of the budget (what was just
    /// read is what the next step works from). They become chunks like any other and the rows after
    /// them move down. Returns the rows taken.
    fn page_out_cold(&mut self, want: usize) -> Result<usize> {
        if self.page.cold.is_empty() {
            return Ok(0);
        }
        let (pin, guard) = (self.page.pin, self.rows().saturating_sub(self.page.budget / 4));
        // candidates: (class, row, position, rows)
        let mut cand: Vec<(u8, usize, usize, usize)> = Vec::new();
        let mut r = pin;
        for s in &self.page.segs {
            if s.chunk == NO_CHUNK {
                let mut off = 0;
                while off < s.rows {
                    let (class, span) = self.page.cold_span(s.pos0 + off);
                    let len = span.min(s.rows - off).min(guard.saturating_sub(r + off));
                    if len == 0 {
                        break;
                    }
                    if let Some(c) = class {
                        cand.push((c, r + off, s.pos0 + off, len));
                    }
                    off += len;
                }
            }
            r += s.rows;
        }
        cand.sort();
        let mut take: Vec<(usize, usize, usize, u8)> = Vec::new();
        let mut freed = 0;
        for (c, row, pos, len) in cand {
            if freed >= want {
                break;
            }
            take.push((row, pos, len, c));
            freed += len;
        }
        if freed == 0 {
            return Ok(0);
        }
        take.sort();
        // to host memory, in pieces of at most PAGE_ROWS
        for &(row, pos, len, c) in &take {
            let mut off = 0;
            while off < len {
                let n = (len - off).min(PAGE_ROWS);
                let mut kv = Vec::with_capacity(n * 26 * 512);
                self.dump_rows(&mut kv, &self.global_rows(row + off, n))?;
                let pg = &mut self.page;
                pg.chunks.push(PageChunk { id: pg.next_id, uid: chunk_uid(), pos0: pos + off, n, kv });
                pg.next_id += 1;
                off += n;
            }
            self.page.stats[(c as usize).min(2)] += len;
        }
        // close the holes: every stretch between two of them moves down by what was taken before it
        let rows = self.rows();
        let mut shift = 0;
        for (k, &(row, _, len, _)) in take.iter().enumerate() {
            shift += len;
            let (from, to) = (row + len, take.get(k + 1).map_or(rows, |x| x.0));
            self.move_rows(from, from - shift, to - from);
        }
        // and the list of what is where follows
        let old: Vec<Seg> = self.page.segs.drain(..).collect();
        let (mut r, mut k) = (pin, 0);
        for s in old {
            if s.chunk != NO_CHUNK {
                self.page.segs.push_back(s);
                r += s.rows;
                continue;
            }
            let mut off = 0;
            while off < s.rows {
                while k < take.len() && take[k].0 + take[k].2 <= r + off {
                    k += 1;
                }
                let (hole, len) = match take.get(k) {
                    Some(&(row, _, len, _)) if row <= r + off => (true, (row + len - (r + off)).min(s.rows - off)),
                    Some(&(row, ..)) => (false, (row - (r + off)).min(s.rows - off)),
                    None => (false, s.rows - off),
                };
                if !hole {
                    self.page.segs.push_back(Seg { rows: len, pos0: s.pos0 + off, chunk: NO_CHUNK });
                }
                off += len;
            }
            r += s.rows;
        }
        self.page.goff += freed;
        check()?;
        Ok(freed)
    }
    /// Test hook: rows [row0, row0 + n) of every global cache, cache after cache, as plain rows.
    pub fn rows_dump(&self, row0: usize, n: usize) -> Result<Vec<u8>> {
        let mut v = Vec::new();
        self.dump_rows(&mut v, &self.global_rows(row0, n))?;
        Ok(v)
    }
    /// Test hook: page out now.
    pub fn page_out_now(&mut self, want: usize) -> Result<()> {
        self.page_out(want)
    }
    /// Make room for `need` more rows.
    fn page_room(&mut self, need: usize) -> Result<()> {
        let mut rounds = 0;
        while self.rows() + need > self.page.pin + self.page.budget {
            rounds += 1;
            if rounds > 64 {
                bail!("paging cannot make room for {need} rows (too much is kept)");
            }
            self.page_out((self.page.budget / 8).max(PAGE_ROWS))?;
        }
        Ok(())
    }
    /// Append a chunk's rows again: every later token sees them. false: it is there already.
    pub fn page_in(&mut self, id: usize) -> Result<bool> {
        let Some(k) = self.page.chunks.iter().position(|c| c.id == id) else { bail!("no chunk {id}") };
        if self.page_live(id) {
            return Ok(false);
        }
        let (n, pos0) = (self.page.chunks[k].n, self.page.chunks[k].pos0);
        self.page_room(n)?;
        // page_room may have made new chunks but removes none
        let k = self.page.chunks.iter().position(|c| c.id == id).unwrap();
        self.touch(self.rows());
        self.restore_rows(&mut &self.page.chunks[k].kv[..], &self.global_rows(self.rows(), n))?;
        self.page.segs.push_back(Seg { rows: n, pos0, chunk: id });
        self.page.goff -= n;
        Ok(true)
    }
    /// Append the kept chunks that are not on the GPU (after going back to a snapshot that did not have
    /// them appended yet).
    pub fn page_keep_in(&mut self) -> Result<()> {
        let ids: Vec<usize> = self.page.chunks.iter().filter(|c| self.page.keep_span(c.pos0).0 && !self.page_live(c.id)).map(|c| c.id).collect();
        for id in ids {
            self.page_in(id)?;
        }
        Ok(())
    }
    /// Whether `restore` can go back to this snapshot: none of its rows after the pinned ones may be
    /// gone beyond what it had.
    pub fn snapshot_ok(&self, s: &Snapshot) -> bool {
        let rows = s.pos - s.goff;
        if self.page.budget == 0 || rows <= self.page.pin {
            return s.epoch == self.page.epoch || rows <= self.page.pin;
        }
        // its tokens are a prefix of what is held; rows that left since then are missing from it as
        // they are missing now
        s.epoch == self.page.epoch && s.pos <= self.n_past
    }
    /// Top-k (token, logit) of the i-th position with logits of the last pass, best first (`topk` > 0).
    pub fn cands_at(&self, i: usize) -> &[(u32, f32)] {
        &self.cands[i]
    }
    pub fn n_logits(&self) -> usize {
        self.n_out
    }
    /// Logits of the last token of the last pass.
    pub fn logits(&self) -> &[f32] {
        self.logits_at(self.n_out - 1)
    }
    /// Logits of the i-th of the tokens for which the last pass computed logits.
    pub fn logits_at(&self, i: usize) -> &[f32] {
        let nv = self.cfg.n_vocab;
        &self.out[i * nv..(i + 1) * nv]
    }
    fn lap(&self, t: &mut Instant, acc: &mut f64) {
        if self.profile {
            unsafe { ms_sync() };
            let now = Instant::now();
            *acc += (now - *t).as_secs_f64();
            *t = now;
        }
    }
    unsafe fn gemv(&self, m: &Mat, pair: Option<&Mat>, y: P, act: i32, nb: usize) {
        if pair.is_none() && ms_igemm(m.nib, m.meta, self.cur_i, self.scale, y, m.rows, m.cols, act, nb as i32, m.bits) != 0 {
            return;
        }
        assert!(m.bits == 4 && pair.map_or(true, |p| p.bits == 4), "2-bit matrices need the integer tensor-core kernel");
        let (n2, m2) = pair.map_or((NULL, NULL), |p| (p.nib, p.meta));
        ms_gemv(m.nib, m.meta, n2, m2, self.cur_f, self.cur_i, self.sxf, self.sxq, self.scale, y, m.rows, m.cols, act, nb as i32);
    }
    /// Prepare `x` (optionally normalised with weight `w`) as the input of the next matrix.
    unsafe fn prep(&self, x: P, g: P, w: P, norm: bool, n: usize, nb: usize) {
        ms_prep(x, g, w, norm as i32, self.cfg.rms_eps, self.cur_f, self.cur_i, self.sxf, self.sxq, self.scale, self.gmax, n as i32, nb as i32);
    }

    /// Feed one token; with `want_logits` the next-token logits are left in `logits()`.
    pub fn step(&mut self, tok: u32, want_logits: bool) -> Result<()> {
        self.step_batch(&[tok], want_logits as usize)
    }

    /// Feed up to MAXB tokens in one pass over the weights. Logits are computed for the last
    /// `n_logits` of them (`logits_at(0..n_logits)`).
    pub fn step_batch(&mut self, toks: &[u32], n_logits: usize) -> Result<()> {
        let nb = toks.len();
        if nb == 0 || nb > self.max_pass() || n_logits > nb {
            bail!("bad pass size {nb}");
        }
        if self.page.budget > 0 {
            self.page_room(nb)?;
        }
        if self.rows() + nb > self.n_ctx {
            bail!("context full ({} tokens)", self.n_ctx);
        }
        // global blocks: the row of a position (see `Paging`)
        let gpos = self.rows();
        self.touch(gpos);
        let cfg = &self.cfg;
        let (n, nff, qd, kd, hd, eps) = (cfg.n_embd, cfg.n_ff, cfg.qd(), cfg.kd(), cfg.head_dim, cfg.rms_eps);
        let pos = self.n_past;
        let mut prof = self.prof;
        let mut fine = [0f64; 13];
        let fon = self.fine_on;
        #[allow(unused_assignments)]
        let mut tfine = Instant::now();
        macro_rules! lf { ($i:expr) => { if fon { #[allow(unused_unsafe)] unsafe { ms_sync() }; let now = Instant::now(); fine[$i] += (now - tfine).as_secs_f64(); #[allow(unused_assignments)] { tfine = now; } } } }
        let t_pass = Instant::now();
        let mut t = Instant::now();
        self.trace.clear();
        unsafe {
            let emb = raw_q4k(self.g, "token_embd.weight")?;
            for (i, tok) in toks.iter().enumerate() {
                emb.row(*tok as usize, std::slice::from_raw_parts_mut(self.io_emb.add(i * n), n));
                std::slice::from_raw_parts_mut(self.io_rope.add(i * hd), hd).copy_from_slice(&rope_table(pos + i, hd, cfg.rope_base));
            }
            self.dprof.emb[1] += t.elapsed().as_secs_f64();
            ms_upload_async(self.xin, self.io_emb as *const c_void, nb * n * 4);
            ms_upload_async(self.rope, self.io_rope as *const c_void, nb * hd * 4);
            // residual = rms_norm(embedding), no weight
            ms_prep(self.xin, NULL, NULL, 1, eps, self.x, NULL, NULL, NULL, NULL, NULL, n as i32, nb as i32);
            let ysz = 2 * qd + 2 * kd;
            for il in 0..self.layers.len() {
                let l = &self.layers[il];
                if let Some(d) = &self.drafter {
                    if let Some(k) = d.target_layers.iter().position(|t| *t == il) {
                        ms_feat(self.x, d.feat, k as i32, d.target_layers.len() as i32, n as i32, nb as i32);
                    }
                }
                lf!(12);
                self.prep(self.x, NULL, l.attn_norm, true, n, nb);
                lf!(0);
                if self.kcheck && nb >= self.mma_min {
                    // same prepared input through both kernels
                    for (name, m) in [("qgkv", &l.qgkv), ("up", &l.up)] {
                        let len = m.rows as usize * nb;
                        let (mut a, mut b) = (vec![0.0f32; len], vec![0.0f32; len]);
                        ms_gemv(m.nib, m.meta, NULL, NULL, self.cur_f, self.cur_i, self.sxf, self.sxq, self.scale, self.hid, m.rows, m.cols, ACT_NONE, nb as i32);
                        ms_download(a.as_mut_ptr() as *mut c_void, self.hid, len * 4);
                        self.gemv(m, None, self.hid, ACT_NONE, nb);
                        ms_download(b.as_mut_ptr() as *mut c_void, self.hid, len * 4);
                        let sc = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let rms = (a.iter().map(|v| (v * v) as f64).sum::<f64>() / len as f64).sqrt();
                        let d = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                        eprintln!("[kcheck] {name}: max|y| {sc:.3e} rms {rms:.3e} max diff plain vs tensor-core kernel {d:.3e}");
                    }
                    self.kcheck = false;
                }
                self.gemv(&l.qgkv, None, self.yq, ACT_QGKV, nb);
                lf!(1);
                ms_qkv(self.yq, ysz as i32, 32, 2, 16, 8192, 8448, l.qn, l.kn, self.rope, l.local as i32, l.kc, l.vc, self.qt, (if l.local { pos % l.ring } else { gpos }) as i32, l.ring as i32, eps, nb as i32, l.q8 as i32);
                lf!(2);
                ms_attn(self.qt, l.kc, l.vc, self.att, self.att_cap, self.yq, self.ao, if l.local { pos } else { gpos } as i32, nb as i32, if l.local { cfg.n_swa as i32 } else { 0 }, 0, l.ring as i32, 2, 16, ysz as i32, 1, 1.0 / (hd as f32).sqrt(), att_atp(l.ring, 2), if l.local { self.floor_local } else { self.floor_global } as i32, l.q8 as i32);
                lf!(if l.local { 3 } else { 4 });
                if !l.local && n_logits > 0 && self.page.goff == 0 {
                    // MUSE_ATT_DUMP=DIR: the scores of a few inputs of this pass against the whole history
                    if let Ok(dir) = std::env::var("MUSE_ATT_DUMP") {
                        let rows = pos + nb;
                        let buf = dev_alloc(32 * rows * 4)?;
                        let mut host = vec![0.0f32; 32 * rows];
                        for i in [0, nb / 2, nb - 1] {
                            ms_att_dump(l.kc, self.qt, buf, i as i32, 2, 16, (pos + i + 1) as i32, 1.0 / (hd as f32).sqrt(), l.q8 as i32);
                            ms_download(host.as_mut_ptr() as *mut c_void, buf, 32 * (pos + i + 1) * 4);
                            if dir == "check" {
                                // compare the kernel's output for this input with a plain double-precision sum
                                let rf = dev_alloc(4096 * 4)?;
                                ms_att_ref(buf, l.vc, self.yq, rf, i as i32, 2, 16, (pos + i + 1) as i32, ysz as i32, 1, l.q8 as i32);
                                let (mut a, mut b) = (vec![0.0f32; 4096], vec![0.0f32; 4096]);
                                ms_download(a.as_mut_ptr() as *mut c_void, rf, 4096 * 4);
                                ms_download(b.as_mut_ptr() as *mut c_void, off(self.ao, i * 4096), 4096 * 4);
                                let sc = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                                let d = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                                let rms = (a.iter().zip(&b).map(|(x, y)| ((x - y) * (x - y)) as f64).sum::<f64>() / a.iter().map(|x| (x * x) as f64).sum::<f64>()).sqrt();
                                eprintln!("[attcheck] block {il} position {}: max|out| {sc:.3e} max diff {d:.3e} relative rms {rms:.3e}", pos + i);
                                continue;
                            }
                            std::fs::write(format!("{dir}/L{il:02}-p{}.f32", pos + i), std::slice::from_raw_parts(host.as_ptr() as *const u8, 32 * (pos + i + 1) * 4))?;
                        }
                    }
                }
                self.prep(self.ao, NULL, NULL, false, qd, nb);
                self.gemv(&l.wo, None, self.upd, ACT_NONE, nb);
                lf!(5);
                ms_postnorm_add(self.upd, l.post_attn, self.x, n as i32, POST_EPS, nb as i32);
                lf!(6);
                self.lap(&mut t, &mut prof.attn);
                self.prep(self.x, NULL, l.ffn_norm, true, n, nb);
                lf!(7);
                if nb >= self.mma_min && self.qmode == 1 {
                    // two tensor-core products, SwiGLU applied while preparing the next input
                    self.gemv(&l.up, None, self.hid, ACT_NONE, nb);
                    self.gemv(&l.gate, None, self.hid2, ACT_NONE, nb);
                    lf!(8);
                    self.prep(self.hid, self.hid2, NULL, false, nff, nb);
                    lf!(9);
                } else {
                    self.gemv(&l.up, Some(&l.gate), self.hid, ACT_NONE, nb);
                    self.prep(self.hid, NULL, NULL, false, nff, nb);
                }
                self.gemv(&l.down, None, self.upd, ACT_NONE, nb);
                lf!(10);
                ms_postnorm_add(self.upd, l.post_ffn, self.x, n as i32, POST_EPS, nb as i32);
                lf!(11);
                self.lap(&mut t, &mut prof.ffn);
                if self.trace_on {
                    let mut s = vec![0.0f32; n];
                    ms_download(s.as_mut_ptr() as *mut c_void, off(self.x, (nb - 1) * n), n * 4);
                    self.trace.push(s.iter().map(|v| v * v).sum::<f32>().sqrt());
                }
            }
            if n_logits > 0 {
                let nv = cfg.n_vocab;
                self.prep(off(self.x, (nb - n_logits) * n), NULL, self.out_norm, true, n, n_logits);
                self.gemv(&self.output, None, self.logits, ACT_NONE, n_logits);
                if self.fine_on && nb <= 16 && !self.profile {
                    // every launch of the pass has been issued; what follows waits for the GPU
                    self.enq.0 += t_pass.elapsed().as_secs_f64();
                    ms_sync();
                    self.enq.1 += t_pass.elapsed().as_secs_f64();
                    self.enq.2 += 1;
                }
                if self.topk > 0 {
                    let k = self.topk.min(TOPK_MAX);
                    let (mut ids, mut vals) = (vec![0i32; n_logits * k], vec![0.0f32; n_logits * k]);
                    ms_topk(self.logits, self.tk_id, self.tk_val, nv as i32, k as i32, n_logits as i32);
                    ms_download(ids.as_mut_ptr() as *mut c_void, self.tk_id, n_logits * k * 4);
                    ms_download(vals.as_mut_ptr() as *mut c_void, self.tk_val, n_logits * k * 4);
                    finish_logits(&mut vals, cfg);
                    self.cands = (0..n_logits).map(|i| (0..k).map(|j| (ids[i * k + j] as u32, vals[i * k + j])).collect()).collect();
                } else {
                    ms_download(self.io_logits as *mut c_void, self.logits, n_logits * nv * 4);
                    self.out[..n_logits * nv].copy_from_slice(std::slice::from_raw_parts(self.io_logits, n_logits * nv));
                    finish_logits(&mut self.out[..n_logits * nv], cfg);
                }
                self.n_out = n_logits;
            } else {
                ms_sync(); // the pinned input block is reused by the next pass
            }
        }
        self.lap(&mut t, &mut prof.head);
        lf!(12);
        if fon {
            self.fine = fine;
        }
        prof.tokens += nb as u64;
        self.prof = prof;
        self.n_past += nb;
        if self.page.budget > 0 && gpos + nb > self.page.pin {
            // remember which positions the new rows after the pinned ones hold
            let lo = gpos.max(self.page.pin);
            let (p0, r) = (pos + (lo - gpos), gpos + nb - lo);
            match self.page.segs.back_mut() {
                Some(s) if s.chunk == NO_CHUNK && s.pos0 + s.rows == p0 => s.rows += r,
                _ => self.page.segs.push_back(Seg { rows: r, pos0: p0, chunk: NO_CHUNK }),
            }
        }
        check()
    }

    /// Load the DFlash-2 drafter; from now on every pass records the target features it needs.
    pub fn load_drafter(&mut self, dg: &'a Gguf) -> Result<()> {
        let cfg = &self.cfg;
        if dg.s("general.architecture")? != "dflash" || !dg.has("selector_hidden.weight") || !dg.has("fc.weight") {
            bail!("not a DFlash-2 drafter");
        }
        let u = |k: &str| -> Result<usize> { Ok(dg.u(&format!("dflash.{k}"))? as usize) };
        let (n, nff) = (cfg.n_embd, cfg.n_ff);
        let nk = u("attention.head_count_kv")?;
        if u("embedding_length")? != n
            || u("feed_forward_length")? != nff
            || u("attention.head_count")? != 32
            || u("attention.key_length")? != 128
            || u("conv_kernel_size")? != 2
            || !(nk == 8 || nk == 2)
            || u("block_size")? > 16
            || u("selector_top_k")? != 16
        {
            bail!("unsupported drafter configuration");
        }
        let target_layers: Vec<usize> = dg.arr("dflash.target_layers")?.iter().map(|v| *v as usize).collect();
        let (swa, gs) = (u("attention.sliding_window")?, u("conv_group_size")?);
        let ring = swa + RING_PAD;
        let t0 = Instant::now();
        if let Some(v) = std::env::var("MUSE_Q2_NT").ok().and_then(|v| v.parse().ok()) {
            unsafe { ms_set_q2_nt(v) };
        }
        let mut bytes = 0usize;
        let mut layers = Vec::new();
        for il in 0..u("block_count")? {
            let nm = |s: &str| format!("blk.{il}.{s}.weight");
            let fv = |s: &str| -> Result<P> { dev_f32(&dg.f32s(s)?) };
            let qkv = upload_mat(dg, &[nm("attn_q"), nm("attn_k"), nm("attn_v")], &mut bytes)?;
            let kv = Mat {
                nib: unsafe { (qkv.nib as *mut u8).add(4096 * n / 2) as P },
                meta: unsafe { (qkv.meta as *mut u8).add(4096 * n / 256 * 20) as P },
                rows: (2 * nk * 128) as i32,
                cols: qkv.cols,
                bits: 4,
            };
            layers.push(DLayer {
                attn_norm: fv(&nm("attn_norm"))?,
                attn_base: fv(&format!("blk.{il}.attn_conv_base"))?,
                attn_proj: dev_f16_tiled(&dg.f32s(&nm("attn_conv_proj"))?, n)?,
                qkv,
                kv,
                qn: fv(&nm("attn_q_norm"))?,
                kn: fv(&nm("attn_k_norm"))?,
                wo: upload_mat(dg, &[nm("attn_output")], &mut bytes)?,
                ffn_norm: fv(&nm("ffn_norm"))?,
                ffn_base: fv(&format!("blk.{il}.ffn_conv_base"))?,
                ffn_proj: dev_f16_tiled(&dg.f32s(&nm("ffn_conv_proj"))?, n)?,
                up: upload_mat(dg, &[nm("ffn_up")], &mut bytes)?,
                gate: upload_mat(dg, &[nm("ffn_gate")], &mut bytes)?,
                down: upload_mat(dg, &[nm("ffn_down")], &mut bytes)?,
                kc: dev_alloc(ring * nk * 128 * 2)?,
                vc: dev_alloc(ring * nk * 128 * 2)?,
            });
        }
        let nt = target_layers.len();
        let d = Drafter {
            layers,
            fc: upload_mat(dg, &["fc.weight".to_string()], &mut bytes)?,
            enc_norm: dev_f32(&dg.f32s("enc.output_norm.weight")?)?,
            out_norm: dev_f32(&dg.f32s("output_norm.weight")?)?,
            sel_hidden: dev_f16_tiled(&dg.f32s("selector_hidden.weight")?, n)?,
            sel_pred: dev_bytes(dg.bytes("selector_predecessor.weight")?)?,
            sel_succ: dev_bytes(dg.bytes("selector_successor.weight")?)?,
            pair: dev_alloc(16 * 16 * 16 * 4)?,
            xt: dev_alloc(n * 16 * 2)?,
            top_id: dev_alloc(16 * 16 * 4)?,
            top_val: dev_alloc(16 * 16 * 4)?,
            gate: dev_alloc(16 * u("selector_rank")? * 4)?,
            block: u("block_size")?,
            top_k: u("selector_top_k")?,
            rank: u("selector_rank")?,
            mask: dg.u("tokenizer.ggml.mask_token_id")? as u32,
            swa,
            ring,
            nk,
            gs,
            rope_base: dg.f("dflash.rope.freq_base")? as f32,
            eps: dg.f("dflash.attention.layer_norm_rms_epsilon")? as f32,
            n_inj: 0,
            dx: dev_alloc(16 * n * 4)?,
            ca: dev_alloc(16 * n * 4)?,
            cb: dev_alloc(16 * n * 4)?,
            dyn_: dev_alloc(16 * 4 * (n / gs) * 4)?,
            feat: dev_alloc(MAXB * nt * n * 4)?,
            target_layers,
        };
        if d.fc.cols as usize != nt * n || d.fc.rows as usize != n || nt * n * 16 > nff * MAXB {
            bail!("unexpected drafter fc shape");
        }
        eprintln!(
            "[draft] DFlash-2: {} blocks, block size {}, target layers {:?}, {:.2} GiB, loaded in {:.1}s",
            d.layers.len(),
            d.block,
            d.target_layers,
            bytes as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64()
        );
        self.drafter = Some(d);
        check()
    }

    pub fn mma_min(&self) -> usize {
        if self.qmode == 1 { self.mma_min } else { usize::MAX }
    }
    /// Trained block size of the drafter (anchor + drafts).
    pub fn draft_block(&self) -> usize {
        self.drafter.as_ref().map_or(0, |d| d.block)
    }
    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// Rows [pos0, pos0 + n) of every global block's caches.
    fn global_rows(&self, pos0: usize, n: usize) -> Vec<CacheRows> {
        self.layers.iter().filter(|l| !l.local).flat_map(|l| [CacheRows { q8: l.q8, cache: l.kc, values: false, nk: 2, row0: pos0, rows: n }, CacheRows { q8: l.q8, cache: l.vc, values: true, nk: 2, row0: pos0, rows: n }]).collect()
    }
    /// Every cache row that holds data after `n` positions, in a fixed order: the target's blocks (keys,
    /// values), then the drafter's.
    fn state_rows(&self, n: usize) -> Vec<CacheRows> {
        let mut v = Vec::new();
        for l in &self.layers {
            v.push(CacheRows { q8: l.q8, cache: l.kc, values: false, nk: 2, row0: 0, rows: n.min(l.ring) });
            v.push(CacheRows { q8: l.q8, cache: l.vc, values: true, nk: 2, row0: 0, rows: n.min(l.ring) });
        }
        if let Some(d) = &self.drafter {
            for l in &d.layers {
                v.push(CacheRows { q8: 0, cache: l.kc, values: false, nk: d.nk, row0: 0, rows: n.min(d.ring) });
                v.push(CacheRows { q8: 0, cache: l.vc, values: true, nk: d.nk, row0: 0, rows: n.min(d.ring) });
            }
        }
        v
    }
    /// Write cache rows as plain rows [rows][nk * 128] of halves (the caches themselves are in tile layout).
    fn dump_rows(&self, f: &mut impl std::io::Write, list: &[CacheRows]) -> Result<u64> {
        let mut buf = vec![0u8; SLAB_ROWS * 8 * 128 * 2];
        let mut total = 0u64;
        for c in list {
            let rb = c.nk * 128 * 2;
            let mut done = 0;
            while done < c.rows {
                let n = (c.rows - done).min(SLAB_ROWS);
                unsafe {
                    ms_kv_rows(c.cache, self.rowbuf, c.values as i32, 1, c.nk as i32, (c.row0 + done) as i32, n as i32, c.q8 as i32);
                    ms_download(buf.as_mut_ptr() as *mut c_void, self.rowbuf, n * rb);
                }
                f.write_all(&buf[..n * rb])?;
                done += n;
                total += (n * rb) as u64;
            }
        }
        check()?;
        Ok(total)
    }
    fn restore_rows(&self, f: &mut impl std::io::Read, list: &[CacheRows]) -> Result<()> {
        let mut buf = vec![0u8; SLAB_ROWS * 8 * 128 * 2];
        for c in list {
            let rb = c.nk * 128 * 2;
            let mut done = 0;
            while done < c.rows {
                let n = (c.rows - done).min(SLAB_ROWS);
                f.read_exact(&mut buf[..n * rb])?;
                unsafe {
                    ms_upload(self.rowbuf, buf.as_ptr() as *const c_void, n * rb);
                    ms_kv_rows(c.cache, self.rowbuf, c.values as i32, 0, c.nk as i32, (c.row0 + done) as i32, n as i32, c.q8 as i32);
                }
                done += n;
            }
        }
        check()
    }

    /// Chunk cache: the global blocks' keys and values of the last `toks.len()` positions. They carry no
    /// position, so they can be put back at any offset of a later context.
    pub fn save_rows(&self, path: &str, toks: &[u32]) -> Result<()> {
        use std::io::Write;
        let n = toks.len();
        if n > self.n_past {
            bail!("chunk longer than the context");
        }
        let tmp = format!("{path}.tmp");
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        f.write_all(CHUNK_MAGIC)?;
        f.write_all(&(n as u64).to_le_bytes())?;
        for t in toks {
            f.write_all(&t.to_le_bytes())?;
        }
        self.dump_rows(&mut f, &self.global_rows(self.n_past - n, n))?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Put a cached chunk at the current position if the file holds exactly `toks`; the engine then
    /// stands after it. The local blocks and the drafter have nothing for these positions.
    pub fn load_rows(&mut self, path: &str, toks: &[u32]) -> Result<bool> {
        use std::io::Read;
        let Ok(f) = std::fs::File::open(path) else { return Ok(false) };
        let mut f = std::io::BufReader::with_capacity(1 << 20, f);
        let n = toks.len();
        let mut head = [0u8; 16];
        let mut tb = vec![0u8; n * 4];
        if f.read_exact(&mut head).is_err() || &head[..8] != CHUNK_MAGIC || u64::from_le_bytes(head[8..].try_into().unwrap()) != n as u64 {
            return Ok(false);
        }
        if f.read_exact(&mut tb).is_err() || !tb.chunks_exact(4).zip(toks).all(|(c, t)| u32::from_le_bytes(c.try_into().unwrap()) == *t) {
            return Ok(false);
        }
        if self.n_past + n > self.n_ctx {
            bail!("context of {} tokens exceeded", self.n_ctx);
        }
        self.touch(self.rows());
        self.restore_rows(&mut f, &self.global_rows(self.n_past, n))?;
        self.n_past += n;
        Ok(true)
    }

    /// What the last window of a context needs besides the global rows before it: the local blocks' and
    /// the drafter's caches, and the global rows of [s0, n).
    fn tail_rows(&self, s0: usize, n: usize) -> Vec<CacheRows> {
        let mut v: Vec<CacheRows> = self.state_rows(n).into_iter().zip(self.layers.iter().flat_map(|l| [l.local, l.local]).chain(std::iter::repeat(true))).filter(|(_, keep)| *keep).map(|(c, _)| c).collect();
        v.extend(self.global_rows(s0, n - s0));
        v
    }
    /// Save / restore the caches of the window [s0, n) after it was read (the engine stands at n).
    pub fn save_tail(&self, path: &str, s0: usize) -> Result<()> {
        use std::io::Write;
        let n = self.n_past;
        let tmp = format!("{path}.tmp");
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        f.write_all(TAIL_MAGIC)?;
        for v in [s0 as u64, n as u64, self.has_drafter() as u64] {
            f.write_all(&v.to_le_bytes())?;
        }
        self.dump_rows(&mut f, &self.tail_rows(s0, n))?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
    pub fn load_tail(&mut self, path: &str, s0: usize, n: usize) -> Result<bool> {
        use std::io::Read;
        let Ok(f) = std::fs::File::open(path) else { return Ok(false) };
        let mut f = std::io::BufReader::with_capacity(1 << 20, f);
        let mut head = [0u8; 32];
        if f.read_exact(&mut head).is_err() || &head[..8] != TAIL_MAGIC {
            return Ok(false);
        }
        let h: Vec<u64> = head[8..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        if h != [s0 as u64, n as u64, self.has_drafter() as u64] {
            return Ok(false);
        }
        self.touch(0);
        self.restore_rows(&mut f, &self.tail_rows(s0, n))?;
        self.n_past = n;
        if let Some(d) = self.drafter.as_mut() {
            d.n_inj = n;
        }
        Ok(true)
    }

    fn state_header(&self, n: usize) -> [u64; 4] {
        let local_ring = self.layers.iter().find(|l| l.local).map_or(0, |l| l.ring);
        [n as u64, local_ring as u64, self.drafter.as_ref().map_or(0, |d| d.ring) as u64, self.layers.len() as u64]
    }

    /// Write the caches after the tokens `toks` (everything fed so far) to `path`. Returns the bytes of cache.
    pub fn save_state(&self, path: &str, toks: &[u32]) -> Result<u64> {
        use std::io::Write;
        if toks.len() != self.n_past || self.drafter.as_ref().is_some_and(|d| d.n_inj != self.n_past) {
            bail!("state can only be saved right after a pass ({} tokens given, {} in the cache)", toks.len(), self.n_past);
        }
        let tmp = format!("{path}.tmp");
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        f.write_all(STATE_MAGIC)?;
        for v in self.state_header(toks.len()) {
            f.write_all(&v.to_le_bytes())?;
        }
        for t in toks {
            f.write_all(&t.to_le_bytes())?;
        }
        let total = self.dump_rows(&mut f, &self.state_rows(toks.len()))?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(total)
    }

    /// The tokens a state file was saved after, if the file fits this engine.
    pub fn state_tokens(&self, path: &str) -> Result<Vec<u32>> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut head = [0u8; 40];
        f.read_exact(&mut head)?;
        if &head[..8] != STATE_MAGIC {
            bail!("{path} is not a muse state file");
        }
        let h: Vec<u64> = head[8..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let n = h[0] as usize;
        let want = self.state_header(n);
        if n > self.n_ctx {
            bail!("state holds {n} tokens, the context is {}", self.n_ctx);
        }
        if h[1] != want[1] || h[2] != want[2] || h[3] != want[3] {
            bail!("state was saved with a different model, window or drafter setting (--draft / --no-draft must match)");
        }
        let mut tb = vec![0u8; n * 4];
        f.read_exact(&mut tb)?;
        Ok(tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Load the caches of a state file (`n` tokens, as `state_tokens` returned); the engine continues at n.
    pub fn load_state(&mut self, path: &str, n: usize) -> Result<()> {
        use std::io::{Seek, SeekFrom};
        let mut f = std::fs::File::open(path)?;
        f.seek(SeekFrom::Start(40 + 4 * n as u64))?;
        let mut f = std::io::BufReader::with_capacity(1 << 20, f);
        self.touch(0);
        self.restore_rows(&mut f, &self.state_rows(n))?;
        self.n_past = n;
        if let Some(d) = self.drafter.as_mut() {
            d.n_inj = n;
        }
        Ok(())
    }

    /// Keep the context as it stands in `dir`, so that another run can go on from it (`persist_load`):
    /// the global rows (only those written since the last save), the window caches, the paged-out chunks
    /// and the tokens `toks` it stands after. `ident` names the model and settings; a directory with
    /// another one is not loaded. While this writes, the directory holds no valid state.
    /// `extra`: earlier snapshots of the same context (tokens they stand after) to keep as well.
    pub fn persist_save(&mut self, dir: &str, toks: &[u32], ident: &str, extra: &[(usize, &Snapshot)]) -> Result<u64> {
        use std::io::{Seek, SeekFrom, Write};
        if self.drafter.as_ref().is_some_and(|d| d.n_inj != self.n_past) {
            bail!("state can only be saved right after a pass");
        }
        std::fs::create_dir_all(dir)?;
        let meta = format!("{dir}/meta.json");
        let _ = std::fs::remove_file(&meta);
        let (rows, ring) = (self.rows(), self.n_ctx);
        let from = self.dirty.get().min(self.persist_rows).min(rows);
        let mut written = 0u64;
        {
            let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(format!("{dir}/rows.bin"))?;
            let mut f = std::io::BufWriter::with_capacity(1 << 22, f);
            for (ci, c) in self.global_rows(from, rows - from).into_iter().enumerate() {
                f.seek(SeekFrom::Start(((ci * ring + from) * 512) as u64))?;
                written += self.dump_rows(&mut f, &[c])?;
            }
            f.flush()?;
        }
        let bufs = self.window_bufs();
        {
            let tmp = format!("{dir}/windows.bin.tmp");
            let mut f = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(&tmp)?);
            let mut host = Vec::new();
            for (b, n) in &bufs {
                host.resize(*n, 0u8);
                unsafe { ms_download(host.as_mut_ptr() as *mut c_void, *b, *n) };
                f.write_all(&host)?;
                written += *n as u64;
            }
            f.flush()?;
            drop(f);
            std::fs::rename(&tmp, format!("{dir}/windows.bin"))?;
        }
        check()?;
        let mut names = std::collections::HashSet::new();
        let mut snaps = Vec::new();
        for (len, sn) in extra {
            if *len > toks.len() || sn.bufs.len() != bufs.len() {
                continue;
            }
            // named after the tokens it stands after: the one after the system message is written once
            let h = toks[..*len].iter().fold(0xcbf29ce484222325u64, |h, t| (h ^ *t as u64).wrapping_mul(0x100000001b3));
            let name = format!("snap-{len}-{h:016x}.bin");
            let path = format!("{dir}/{name}");
            if !std::path::Path::new(&path).exists() {
                let mut f = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(format!("{path}.tmp"))?);
                let mut host = Vec::new();
                for (b, (_, n)) in sn.bufs.iter().zip(&bufs) {
                    host.resize(*n, 0u8);
                    unsafe { ms_download(host.as_mut_ptr() as *mut c_void, *b, *n) };
                    f.write_all(&host)?;
                    written += *n as u64;
                }
                f.flush()?;
                drop(f);
                std::fs::rename(format!("{path}.tmp"), &path)?;
            }
            snaps.push(serde_json::json!({"file": name, "tokens": len, "pos": sn.pos, "goff": sn.goff, "evicted": sn.evicted}));
            names.insert(name);
        }
        check()?;
        for c in &self.page.chunks {
            let name = format!("chunk-{:016x}.bin", c.uid);
            let path = format!("{dir}/{name}");
            if std::fs::metadata(&path).map_or(true, |m| m.len() != c.kv.len() as u64) {
                std::fs::write(format!("{path}.tmp"), &c.kv)?;
                std::fs::rename(format!("{path}.tmp"), &path)?;
                written += c.kv.len() as u64;
            }
            names.insert(name);
        }
        for e in std::fs::read_dir(dir)?.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if (n.starts_with("chunk-") || n.starts_with("snap-")) && !names.contains(&n) {
                let _ = std::fs::remove_file(e.path());
            }
        }
        std::fs::write(format!("{dir}/tokens.bin"), toks.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
        let pg = &self.page;
        let j = serde_json::json!({
            "format": PERSIST_FORMAT, "ident": ident, "header": self.state_header(self.n_past).to_vec(), "n_ctx": self.n_ctx,
            "q8": self.layers.iter().any(|l| l.q8 > 0), "rows": rows, "tokens": toks.len(), "windows": bufs.iter().map(|b| b.1).collect::<Vec<_>>(),
            "paging": pg.budget > 0, "snaps": snaps, "pin": pg.pin, "goff": pg.goff, "evicted": pg.evicted, "next_id": pg.next_id,
            "segs": pg.segs.iter().map(|x| (x.rows, x.pos0, if x.chunk == NO_CHUNK { -1 } else { x.chunk as i64 })).collect::<Vec<_>>(),
            "chunks": pg.chunks.iter().map(|c| (format!("{:016x}", c.uid), c.id, c.pos0, c.n)).collect::<Vec<_>>(),
        });
        std::fs::write(format!("{meta}.tmp"), serde_json::to_vec_pretty(&j)?)?;
        std::fs::rename(format!("{meta}.tmp"), &meta)?;
        self.persist_rows = rows;
        self.dirty.set(usize::MAX);
        Ok(written)
    }

    /// The next `persist_save` goes to a directory that holds something else: every row is written.
    pub fn persist_reset(&mut self) {
        self.persist_rows = 0;
        self.dirty.set(0);
    }
    /// Take up the context a state directory holds: the tokens it stands after and a snapshot there.
    /// None (with the reason on stderr unless there is simply nothing): the engine is untouched.
    /// `spare`: snapshots no longer in use, whose device buffers are taken before new ones are made.
    pub fn persist_load(&mut self, dir: &str, ident: &str, spare: &mut Vec<Snapshot>) -> Result<Option<Vec<(Vec<u32>, Snapshot)>>> {
        use std::io::{Read, Seek, SeekFrom};
        let Ok(text) = std::fs::read(format!("{dir}/meta.json")) else { return Ok(None) };
        let j: serde_json::Value = serde_json::from_slice(&text)?;
        let u = |k: &str| j[k].as_u64().unwrap_or(0) as usize;
        let n_past = j["header"][0].as_u64().unwrap_or(0) as usize;
        let bufs = self.window_bufs();
        let why = if j["format"] != PERSIST_FORMAT {
            "another format"
        } else if j["ident"] != ident {
            "another model or drafter"
        } else if j["header"] != serde_json::json!(self.state_header(n_past).to_vec()) || u("n_ctx") != self.n_ctx || j["windows"] != serde_json::json!(bufs.iter().map(|b| b.1).collect::<Vec<_>>()) {
            "another --ctx or window setting"
        } else if j["q8"] != self.layers.iter().any(|l| l.q8 > 0) {
            "another MUSE_KV setting"
        } else if j["paging"] != (self.page.budget > 0) {
            "saved with --page on and started without, or the other way round"
        } else if u("rows") + MAXB > self.n_ctx {
            "more rows than fit"
        } else {
            ""
        };
        if !why.is_empty() {
            eprintln!("[state] {dir} is not used: {why}");
            return Ok(None);
        }
        let tb = std::fs::read(format!("{dir}/tokens.bin"))?;
        let toks: Vec<u32> = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        if toks.len() != u("tokens") {
            bail!("{dir}/tokens.bin does not match meta.json");
        }
        let mut chunks = Vec::new();
        for c in j["chunks"].as_array().map_or(&[][..], |v| &v[..]) {
            let (uid, n) = (u64::from_str_radix(c[0].as_str().unwrap_or(""), 16)?, c[3].as_u64().unwrap_or(0) as usize);
            let kv = std::fs::read(format!("{dir}/chunk-{uid:016x}.bin"))?;
            if kv.len() != n * 26 * 512 {
                bail!("{dir}/chunk-{uid:016x}.bin has the wrong size");
            }
            chunks.push(PageChunk { id: c[1].as_u64().unwrap_or(0) as usize, uid, pos0: c[2].as_u64().unwrap_or(0) as usize, n, kv });
        }
        let (rows, ring) = (u("rows"), self.n_ctx);
        {
            let mut f = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(format!("{dir}/rows.bin"))?);
            for (ci, c) in self.global_rows(0, rows).into_iter().enumerate() {
                f.seek(SeekFrom::Start((ci * ring * 512) as u64))?;
                self.restore_rows(&mut f, &[c])?;
            }
            let mut f = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(format!("{dir}/windows.bin"))?);
            let mut host = Vec::new();
            for (b, n) in &bufs {
                host.resize(*n, 0u8);
                f.read_exact(&mut host)?;
                unsafe { ms_upload(*b, host.as_ptr() as *const c_void, *n) };
            }
        }
        check()?;
        let pg = &mut self.page;
        (pg.pin, pg.goff, pg.evicted, pg.next_id) = (u("pin"), u("goff"), u("evicted"), u("next_id"));
        pg.segs = j["segs"].as_array().map_or(&[][..], |v| &v[..]).iter().map(|x| Seg { rows: x[0].as_u64().unwrap_or(0) as usize, pos0: x[1].as_u64().unwrap_or(0) as usize, chunk: x[2].as_i64().map_or(NO_CHUNK, |c| if c < 0 { NO_CHUNK } else { c as usize }) }).collect();
        pg.chunks = chunks;
        self.n_past = n_past;
        (self.floor_local, self.floor_global, self.floor_draft) = (0, 0, 0);
        if let Some(d) = self.drafter.as_mut() {
            d.n_inj = n_past;
        }
        if self.rows() != rows {
            bail!("{dir}/meta.json is inconsistent ({} rows expected, {rows} saved)", self.rows());
        }
        self.persist_rows = rows;
        self.dirty.set(usize::MAX);
        let mut out = Vec::new();
        for x in j["snaps"].as_array().map_or(&[][..], |v| &v[..]) {
            let g = |k: &str| x[k].as_u64().unwrap_or(0) as usize;
            let Ok(f) = std::fs::File::open(format!("{dir}/{}", x["file"].as_str().unwrap_or(""))) else { continue };
            let mut f = std::io::BufReader::with_capacity(1 << 22, f);
            if g("tokens") > toks.len() {
                continue;
            }
            let mut sn = spare.pop().unwrap_or_default();
            (sn.pos, sn.goff, sn.evicted, sn.epoch) = (g("pos"), g("goff"), g("evicted"), self.page.epoch);
            sn.segs.clear();
            if sn.bufs.len() != bufs.len() {
                sn.bufs = bufs.iter().map(|b| dev_alloc(b.1)).collect::<Result<_>>()?;
            }
            let mut host = Vec::new();
            for (b, (_, n)) in sn.bufs.iter().zip(&bufs) {
                host.resize(*n, 0u8);
                f.read_exact(&mut host)?;
                unsafe { ms_upload(*b, host.as_ptr() as *const c_void, *n) };
            }
            out.push((toks[..g("tokens")].to_vec(), sn));
        }
        check()?;
        let mut s = spare.pop().unwrap_or_default();
        self.snapshot(&mut s)?;
        out.push((toks, s));
        Ok(Some(out))
    }

    /// The caches that only hold a window (local blocks, drafter) with their sizes in bytes.
    fn window_bufs(&self) -> Vec<(P, usize)> {
        let mut v = Vec::new();
        for l in self.layers.iter().filter(|l| l.local) {
            v.push((l.kc, l.ring * 2 * 128 * 2));
            v.push((l.vc, l.ring * 2 * 128 * 2));
        }
        if let Some(d) = &self.drafter {
            for l in &d.layers {
                v.push((l.kc, d.ring * d.nk * 128 * 2));
                v.push((l.vc, d.ring * d.nk * 128 * 2));
            }
        }
        v
    }
    /// Copy the window caches at the current position into `s` (its buffers are reused when it has any).
    /// Together with the global blocks' rows below that position, which stay where they are as long as
    /// nothing below it is fed again, this is the whole state of the context there.
    pub fn snapshot(&self, s: &mut Snapshot) -> Result<()> {
        if self.drafter.as_ref().is_some_and(|d| d.n_inj != self.n_past) {
            bail!("snapshot needs the drafter at the same position");
        }
        let bufs = self.window_bufs();
        if s.bufs.len() != bufs.len() {
            s.bufs = bufs.iter().map(|b| dev_alloc(b.1)).collect::<Result<_>>()?;
        }
        for (dst, (src, n)) in s.bufs.iter().zip(&bufs) {
            unsafe { ms_copy(*dst, *src, *n) };
        }
        s.pos = self.n_past;
        (s.goff, s.evicted, s.epoch) = (self.page.goff, self.page.evicted, self.page.epoch);
        s.segs = self.page.segs.iter().copied().collect();
        check()
    }
    /// Positions h0 .. h1 - 1 become invisible to the global blocks (0, 0: none).
    pub fn set_hole(&mut self, h0: usize, h1: usize) {
        unsafe { ms_set_hole(h0 as i32, h1 as i32) };
    }
    /// Go back to the position of a snapshot.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if !self.snapshot_ok(s) {
            bail!("the rows of this snapshot were paged out");
        }
        let pg = &mut self.page;
        if pg.budget == 0 || s.pos - s.goff <= pg.pin {
            // before anything that can be paged: a context starts over from here
            pg.goff = s.goff;
            pg.segs.clear();
            pg.chunks.clear();
        } else {
            // Rows are in the order they were written, so what came after the snapshot is the tail of
            // the list from the first fed position that is not before it. Chunks brought back right
            // before that go too (they came after the snapshot was taken; the next request brings back
            // what it needs).
            let cut = pg.segs.iter().position(|x| x.chunk == NO_CHUNK && x.pos0 + x.rows > s.pos).unwrap_or(pg.segs.len());
            let head = pg.segs.get(cut).copied().filter(|x| x.pos0 < s.pos);
            pg.segs.truncate(cut);
            match head {
                Some(x) => pg.segs.push_back(Seg { rows: s.pos - x.pos0, ..x }),
                None => {
                    while pg.segs.back().is_some_and(|x| x.chunk != NO_CHUNK) {
                        pg.segs.pop_back();
                    }
                }
            }
            pg.goff = s.pos - pg.pin - pg.segs.iter().map(|x| x.rows).sum::<usize>();
            // chunks of positions that are no longer part of the context
            pg.chunks.retain(|c| c.pos0 + c.n <= s.pos);
        }
        self.restore_windows(s);
        check()
    }

    /// Start the drafter's context at `pos` (nothing before it is visible to it: see `floor_draft`).
    pub fn draft_restart(&mut self, pos: usize) {
        self.floor_draft = pos;
        if let Some(d) = self.drafter.as_mut() {
            d.n_inj = pos;
        }
    }

    /// Give the drafter the first `count` tokens of the last pass (their positions start at `pos0`).
    pub fn draft_inject(&mut self, pos0: usize, count: usize) -> Result<()> {
        let Some(d) = &self.drafter else { return Ok(()) };
        if pos0 > d.n_inj {
            bail!("drafter context has a gap ({} < {pos0})", d.n_inj);
        }
        let t0 = Instant::now();
        let (n, hd) = (self.cfg.n_embd, self.cfg.head_dim);
        let nt = d.target_layers.len();
        let mut done = 0;
        while done < count {
            let c = (count - done).min(16);
            unsafe {
                for i in 0..c {
                    std::slice::from_raw_parts_mut(self.io_rope.add(i * hd), hd).copy_from_slice(&rope_table(pos0 + done + i, hd, d.rope_base));
                }
                ms_upload(self.rope, self.io_rope as *const c_void, c * hd * 4);
                self.prep(off(d.feat, done * nt * n), NULL, NULL, false, nt * n, c);
                self.gemv(&d.fc, None, self.upd, ACT_NONE, c);
                if let Some((_, f, _)) = FDUMP.lock().unwrap().as_mut() {
                    use std::io::Write;
                    let mut h = vec![0.0f32; c * n];
                    ms_download(h.as_mut_ptr() as *mut c_void, self.upd, c * n * 4);
                    f.write_all(&((pos0 + done) as u32).to_le_bytes())?;
                    f.write_all(&(c as u32).to_le_bytes())?;
                    f.write_all(&f16_bytes(&h))?;
                }
                ms_prep(self.upd, NULL, d.enc_norm, 1, d.eps, self.cur_f, self.cur_i, self.sxf, self.sxq, self.scale, self.gmax, n as i32, c as i32);
                let ysz = 2 * d.nk * hd;
                for l in &d.layers {
                    self.gemv(&l.kv, None, self.yq, ACT_NONE, c);
                    ms_qkv(self.yq, ysz as i32, 0, d.nk as i32, 32 / d.nk as i32, 0, (d.nk * hd) as i32, NULL, l.kn, self.rope, 2, l.kc, l.vc, self.qt, ((pos0 + done) % d.ring) as i32, d.ring as i32, d.eps, c as i32, 0);
                }
            }
            done += c;
        }
        if self.profile {
            unsafe { ms_sync() };
        }
        self.dprof.inject += t0.elapsed().as_secs_f64();
        self.drafter.as_mut().unwrap().n_inj = pos0 + count;
        check()
    }

    /// After `draft`: the normalised final states of the block's first `rows` positions and their top-k
    /// candidates (ids, logits), as the selector saw them. For `--dumpdraft`.
    pub fn draft_feats(&self, rows: usize) -> Result<(Vec<f32>, Vec<i32>, Vec<f32>)> {
        let Some(d) = &self.drafter else { bail!("no drafter") };
        let (n, k) = (self.cfg.n_embd, d.top_k);
        let (mut h, mut ids, mut vals) = (vec![0.0f32; rows * n], vec![0i32; rows * k], vec![0.0f32; rows * k]);
        unsafe {
            ms_download(h.as_mut_ptr() as *mut c_void, self.cur_f, rows * n * 4);
            ms_download(ids.as_mut_ptr() as *mut c_void, d.top_id, rows * k * 4);
            ms_download(vals.as_mut_ptr() as *mut c_void, d.top_val, rows * k * 4);
        }
        check()?;
        Ok((h, ids, vals))
    }

    /// Draft the tokens that follow `last` (the token at position n_past, not yet seen by the target).
    /// For up to block - 1 positions returns the chosen token and the selector distribution it was drawn
    /// from (`temp` <= 0: greedy, the distribution is still the temperature-1 softmax over the candidates).
    pub fn draft(&mut self, last: u32, temp: f32, block: usize, rng: &mut dyn FnMut() -> f32) -> Result<Vec<(u32, Vec<(u32, f32)>)>> {
        let Some(d) = &self.drafter else { return Ok(Vec::new()) };
        let pos = self.n_past;
        if d.n_inj != pos {
            bail!("drafter context is at {} but the target is at {pos}", d.n_inj);
        }
        let t0 = Instant::now();
        let cfg = &self.cfg;
        let (n, nff, qd, hd, nv) = (cfg.n_embd, cfg.n_ff, cfg.qd(), cfg.head_dim, cfg.n_vocab);
        let nb = d.block.min(block).min(self.room());
        if nb < 2 {
            return Ok(Vec::new());
        }
        let (ni, nbi) = (n as i32, nb as i32);
        let nproj = (4 * n / d.gs) as i32;
        let ysz = (32 + 2 * d.nk) * hd;
        let hpg = (32 / d.nk) as i32;
        unsafe {
            let emb = raw_q4k(self.g, "token_embd.weight")?;
            for i in 0..nb {
                let tok = if i == 0 { last } else { d.mask };
                if i < 2 {
                    emb.row(tok as usize, std::slice::from_raw_parts_mut(self.io_emb.add(i * n), n));
                } else {
                    std::ptr::copy_nonoverlapping(self.io_emb.add(n), self.io_emb.add(i * n), n);
                }
                std::slice::from_raw_parts_mut(self.io_rope.add(i * hd), hd).copy_from_slice(&rope_table(pos + i, hd, d.rope_base));
            }
            self.dprof.emb[0] += t0.elapsed().as_secs_f64();
            ms_upload(d.dx, self.io_emb as *const c_void, nb * n * 4);
            ms_upload(self.rope, self.io_rope as *const c_void, nb * hd * 4);
            let prof = self.profile;
            let mut sect = [0.0f64; 5];
            let mut tl = t0;
            let mut lap = |i: usize| {
                if prof {
                    ms_sync();
                    sect[i] += tl.elapsed().as_secs_f64();
                    tl = Instant::now();
                }
            };
            lap(0);
            let f32_norm = |x: P, w: P, out: P| ms_prep(x, NULL, w, 1, d.eps, out, NULL, NULL, NULL, NULL, NULL, ni, nbi);
            for l in &d.layers {
                f32_norm(d.dx, l.attn_norm, d.ca);
                ms_h_gemm(l.attn_proj, d.ca, d.xt, d.dyn_, nproj, ni, nbi);
                ms_dconv(d.ca, d.dyn_, l.attn_base, d.cb, 0, 0, ni, d.gs as i32, nbi);
                self.prep(d.cb, NULL, NULL, false, n, nb);
                self.gemv(&l.qkv, None, self.yq, ACT_NONE, nb);
                ms_qkv(self.yq, ysz as i32, 32, d.nk as i32, hpg, 4096, (4096 + d.nk * hd) as i32, l.qn, l.kn, self.rope, 2, l.kc, l.vc, self.qt, (pos % d.ring) as i32, d.ring as i32, d.eps, nbi, 0);
                ms_attn(self.qt, l.kc, l.vc, self.att, self.att_cap, self.yq, self.ao, pos as i32, nbi, d.swa as i32, (pos + nb) as i32, d.ring as i32, d.nk as i32, hpg, ysz as i32, 0, 1.0 / (hd as f32).sqrt(), att_atp(d.ring, d.nk), self.floor_draft as i32, 0);
                self.prep(self.ao, NULL, NULL, false, qd, nb);
                self.gemv(&l.wo, None, self.upd, ACT_NONE, nb);
                ms_dconv(self.upd, d.dyn_, l.attn_base, d.dx, 1, 1, ni, d.gs as i32, nbi);
                lap(1);
                f32_norm(d.dx, l.ffn_norm, d.ca);
                ms_h_gemm(l.ffn_proj, d.ca, d.xt, d.dyn_, nproj, ni, nbi);
                ms_dconv(d.ca, d.dyn_, l.ffn_base, d.cb, 0, 0, ni, d.gs as i32, nbi);
                self.prep(d.cb, NULL, NULL, false, n, nb);
                if nb >= self.mma_min && self.qmode == 1 {
                    self.gemv(&l.up, None, self.hid, ACT_NONE, nb);
                    self.gemv(&l.gate, None, self.hid2, ACT_NONE, nb);
                    self.prep(self.hid, self.hid2, NULL, false, nff, nb);
                } else {
                    self.gemv(&l.up, Some(&l.gate), self.hid, ACT_NONE, nb);
                    self.prep(self.hid, NULL, NULL, false, nff, nb);
                }
                self.gemv(&l.down, None, self.upd, ACT_NONE, nb);
                ms_dconv(self.upd, d.dyn_, l.ffn_base, d.dx, 1, 1, ni, d.gs as i32, nbi);
                lap(2);
            }
            ms_prep(d.dx, NULL, d.out_norm, 1, d.eps, self.cur_f, self.cur_i, self.sxf, self.sxq, self.scale, self.gmax, ni, nbi);
            self.gemv(&self.output, None, self.logits, ACT_NONE, nb);
            lap(3);
            for (a, b) in self.dprof.sect.iter_mut().zip(sect) {
                *a += b;
            }
        }
        // selector inputs: top-k candidates and the gate of every position
        let (k, rank) = (d.top_k, d.rank);
        // the pair scores of neighbouring candidates are computed on the GPU, where the selector tables
        // live: looked up from the model file they cost up to 10 ms a block whenever its pages were cold
        let (mut ids, mut vals, mut pair) = (vec![0i32; nb * k], vec![0.0f32; nb * k], vec![0.0f32; (nb - 1) * k * k]);
        unsafe {
            ms_topk(self.logits, d.top_id, d.top_val, nv as i32, k as i32, nbi);
            ms_h_gemm(d.sel_hidden, self.cur_f, d.xt, d.gate, rank as i32, ni, nbi);
            ms_pair(d.sel_pred, d.sel_succ, d.gate, d.top_id, last as i32, d.pair, k as i32, rank as i32, nbi);
            ms_download(ids.as_mut_ptr() as *mut c_void, d.top_id, nb * k * 4);
            ms_download(vals.as_mut_ptr() as *mut c_void, d.top_val, nb * k * 4);
            ms_download(pair.as_mut_ptr() as *mut c_void, d.pair, (nb - 1) * k * k * 4);
        }
        check()?;
        if let Some((_, _, Some(f))) = FDUMP.lock().unwrap().as_mut() {
            use std::io::Write;
            let mut h = vec![0.0f32; nb * n];
            unsafe { ms_download(h.as_mut_ptr() as *mut c_void, self.cur_f, nb * n * 4) };
            for v in [pos as u32, last, nb as u32] {
                f.write_all(&v.to_le_bytes())?;
            }
            f.write_all(&ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            f.write_all(&vals.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            f.write_all(&f16_bytes(&h))?;
        }
        let t1 = Instant::now();
        // index of the token chosen at the previous position among that position's candidates
        let mut prev = 0;
        let mut out = Vec::with_capacity(nb - 1);
        for i in 1..nb {
            let row = &pair[((i - 1) * k + prev) * k..][..k];
            let scores: Vec<f32> = (0..k).map(|j| vals[i * k + j] + row[j]).collect();
            let best = scores.iter().enumerate().fold(0, |b, (i, v)| if *v > scores[b] { i } else { b });
            let tq = if temp > 0.0 { temp } else { 1.0 };
            let mut q: Vec<(u32, f32)> = (0..k).map(|j| (ids[i * k + j] as u32, ((scores[j] - scores[best]) / tq).exp())).collect();
            let z: f32 = q.iter().map(|c| c.1).sum();
            q.iter_mut().for_each(|c| c.1 /= z);
            let mut pick = best;
            if temp > 0.0 {
                let mut u = rng();
                for (i, c) in q.iter().enumerate() {
                    u -= c.1;
                    if u < 0.0 {
                        pick = i;
                        break;
                    }
                }
            }
            prev = pick;
            out.push((q[pick].0, q));
        }
        self.dprof.draft += (t1 - t0).as_secs_f64();
        self.dprof.walk += t1.elapsed().as_secs_f64();
        self.dprof.n += 1;
        Ok(out)
    }
}

/// `--attbench ROWS`: time the global attention alone over random caches (MUSE_ATT_VAR: ablation bits).
pub fn att_bench(rows: usize) -> Result<()> {
    let (mut free, mut total) = (0usize, 0usize);
    if unsafe { ms_init(&mut free, &mut total) } != 0 {
        bail!("no CUDA device");
    }
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
    unsafe { ms_set_att(env("MUSE_ATT_IG"), env("MUSE_ATT_STEP").min(64)) };
    let ctx = rows.next_power_of_two().max(65536);
    for nb in [64, 16, 8, 1] {
        unsafe { ms_att_bench(rows as i32, nb, att_atp(ctx, 2), env("MUSE_ATT_VAR"), 5) };
    }
    check()
}

/// `--gemmbench ROWS COLS`: time the integer weight kernel alone, with ablations (what the loads cost).
pub fn gemm_bench(rows: usize, cols: usize) -> Result<()> {
    let (mut f, mut t) = (0usize, 0usize);
    if unsafe { ms_init(&mut f, &mut t) } != 0 {
        bail!("CUDA init failed");
    }
    for nb in [1, 8, 16, 32, 64] {
        unsafe { ms_gemm_bench(rows as i32, cols as i32, nb, 5) };
    }
    Ok(())
}

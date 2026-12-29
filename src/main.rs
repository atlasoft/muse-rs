//! muse: Rust + CUDA inference engine for Muse Glimmer 1.5 (INT4 / Q4_K GGUF).
mod cpu;
mod embed;
mod gguf;
mod gpu;
mod model;
mod otel;
mod serve;
mod tok;

use anyhow::{bail, Result};
use std::io::Write;
use std::time::Instant;

const DEFAULT_DRAFT: &str = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
const DEFAULT_MODEL: &str = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
/// A default file: in the directory $MUSE_MODELS, or `models` in the working directory.
fn default_path(file: &str) -> String {
    format!("{}/{file}", std::env::var("MUSE_MODELS").unwrap_or_else(|_| "models".to_string()))
}

#[derive(Clone)]
struct Args {
    /// --serve PORT: keep the model loaded and answer chat requests over HTTP
    serve: Option<u16>,
    /// more addresses the server listens on besides 127.0.0.1 (there is no authentication)
    bind: Vec<String>,
    /// the server's requests: tool definitions for the system message, the name of the first tool, and the
    /// rendered messages that replace the single user turn
    tool_defs: Option<String>,
    first_tool: Option<String>,
    turns: Option<String>,
    model: String,
    prompt: String,
    system: Option<String>,
    effort: String,
    raw: bool,
    n: usize,
    ctx: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    verify: usize,
    act: i32,
    nll: bool,
    /// write drafter training records of the prompt (a logged session) to this file
    dumpdraft: Option<String>,
    dump_step: usize,
    selfcheck: usize,
    draft: Option<String>,
    draft_len: usize,
    bench: bool,
    profile: bool,
    /// cache file for the part of the prompt before the `<|cache|>` marker
    state: Option<String>,
    /// directory of per-chunk caches for the part of the prompt before `<|cache|>`
    chunks: Option<String>,
    /// with --chunks: read only the first chunk and the N chunks most similar to the question (0: all)
    retrieve: usize,
    /// directory of the embedding model (model.safetensors, vocab.txt) for --retrieve
    embedder: Option<String>,
    /// print the embedder's tokens and embedding of the prompt and exit
    embed_dump: bool,
    /// rows of the global caches kept on the GPU after the system message (0: all of them)
    page: usize,
    /// with --serve: directory the conversation is kept in between runs
    persist: Option<String>,
    ids: bool,
    show_think: bool,
}

fn parse() -> Result<Args> {
    let mut a = Args {
        model: default_path(DEFAULT_MODEL),
        prompt: "Hello! Who are you?".into(),
        system: None,
        effort: "low".into(),
        raw: false,
        n: 512,
        ctx: 8192,
        temp: 1.0,
        top_k: 64,
        top_p: 0.95,
        seed: 0,
        verify: 0,
        act: 1,
        nll: false,
        dumpdraft: None,
        dump_step: 4,
        selfcheck: 0,
        draft: Some(default_path(DEFAULT_DRAFT)).filter(|p| std::path::Path::new(p).exists()),
        draft_len: 0,
        bench: false,
        profile: false,
        state: None,
        chunks: None,
        serve: None,
        bind: Vec::new(),
        tool_defs: None,
        first_tool: None,
        turns: None,
        retrieve: 0,
        embedder: None,
        embed_dump: false,
        page: 0,
        persist: None,
        ids: false,
        show_think: true,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or_else(|| anyhow::anyhow!("missing value for {k}"));
        match k.as_str() {
            "-m" | "--model" => a.model = v()?,
            "-p" | "--prompt" => a.prompt = v()?,
            "-f" | "--file" => a.prompt = std::fs::read_to_string(v()?)?,
            "--system" => a.system = Some(v()?),
            "--effort" => a.effort = v()?,
            "-n" => a.n = v()?.parse()?,
            "--ctx" => a.ctx = v()?.parse()?,
            "--temp" => a.temp = v()?.parse()?,
            "--top-k" => a.top_k = v()?.parse()?,
            "--top-p" => a.top_p = v()?.parse()?,
            "--seed" => a.seed = v()?.parse()?,
            "--verify" => a.verify = v()?.parse()?,
            "--act" => {
                a.act = match v()?.as_str() {
                    "f32" => 0,
                    "int8" => 1,
                    "q8" => 2,
                    o => bail!("unknown --act {o} (f32, int8, q8)"),
                }
            }
            "--nll" => a.nll = true,
            "--dumpdraft" => a.dumpdraft = Some(v()?),
            "--dump-step" => a.dump_step = v()?.parse()?,
            "--bench" => a.bench = true,
            "--draft" => a.draft = Some(v()?),
            "--no-draft" => a.draft = None,
            "--draft-len" => a.draft_len = v()?.parse()?,
            "--selfcheck" => a.selfcheck = v()?.parse()?,
            "--raw" => a.raw = true,
            "--profile" => a.profile = true,
            "--state" => a.state = Some(v()?),
            "--chunks" => a.chunks = Some(v()?),
            "--serve" => a.serve = Some(v()?.parse()?),
            "--bind" => a.bind.push(v()?),
            "--retrieve" => a.retrieve = v()?.parse()?,
            "--embedder" => a.embedder = Some(v()?),
            "--embed-dump" => a.embed_dump = true,
            "--page" => a.page = v()?.parse()?,
            "--persist" => a.persist = Some(v()?),
            "--gemmbench" => {
                let r: usize = v()?.parse()?;
                gpu::gemm_bench(r, v()?.parse()?)?;
                std::process::exit(0);
            }
            "--attbench" => {
                gpu::att_bench(v()?.parse()?)?;
                std::process::exit(0);
            }
            "--ids" => a.ids = true,
            "--hide-think" => a.show_think = false,
            "-h" | "--help" => {
                println!(
                    "muse [-m model.gguf] [-p prompt | -f file] [--system text] [--effort low|medium|high|xhigh] [--raw]\n     [-n tokens] [--ctx tokens] [--temp t] [--top-k k] [--top-p p] [--seed s] [--act int8|q8|f32]\n     [--draft dflash.gguf | --no-draft] [--draft-len n] [--verify n] [--profile] [--ids] [--hide-think]"
                );
                std::process::exit(0);
            }
            _ => bail!("unknown argument {k}"),
        }
    }
    Ok(a)
}

fn today() -> String {
    // civil date from the UNIX time (UTC)
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86400) as i64;
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

pub(crate) fn esc(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

/// The model's chat template for one optional system message and one user message, no tools.
fn chat_prompt(a: &Args) -> Result<String> {
    let strength = match a.effort.as_str() {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        e => bail!("unsupported effort '{e}' (low, medium, high, xhigh)"),
    };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {}.", today()),
    ];
    let mut has_strength = false;
    if let Some(s) = &a.system {
        let s = esc(s).replace("Reasoning effort", "Reasoning strength").replace("reasoning effort", "reasoning strength");
        has_strength = s.to_lowercase().contains("reasoning strength:");
        parts.push(s);
    }
    if let Some(t) = &a.tool_defs {
        parts.push(t.clone());
    }
    if !has_strength {
        parts.push(format!("Reasoning strength: {strength}."));
    }
    let mut rec = String::from("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut names = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if let Some(f) = &a.first_tool {
        names.push(format!("\"[func_name] (e.g., {})\"", esc(f).replace(['\r', '\n'], " ")));
        rec.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    names.push("\"user\"".to_string());
    rec.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    rec.push_str(&format!("\n# Valid recipients: {}.", names.join(", ")));
    parts.push(rec);
    let turns = match &a.turns {
        Some(t) => t.clone(),
        None => format!("<|start|>user<|message|>{}<|eot|>", esc(&a.prompt)),
    };
    Ok(format!("<|start|>system<|message|>{}<|eot|>{turns}<|start|>assistant", parts.join("\n\n")))
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The sampling distribution over the candidates `c` (best first): temperature, top-k, top-p.
fn dist(c: &[(u32, f32)], a: &Args) -> Vec<(u32, f32)> {
    if a.temp <= 0.0 {
        return vec![(c[0].0, 1.0)];
    }
    let k = if a.top_k == 0 { c.len() } else { a.top_k.min(c.len()) };
    let mut p: Vec<(u32, f32)> = c[..k].iter().map(|x| (x.0, ((x.1 - c[0].1) / a.temp).exp())).collect();
    let s: f32 = p.iter().map(|x| x.1).sum();
    let (mut cum, mut keep) = (0.0, p.len());
    for (i, v) in p.iter_mut().enumerate() {
        v.1 /= s;
        cum += v.1;
        if cum >= a.top_p {
            keep = i + 1;
            break;
        }
    }
    p.truncate(keep);
    let tot: f32 = p.iter().map(|x| x.1).sum();
    p.iter_mut().for_each(|x| x.1 /= tot);
    p
}

fn draw(d: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let mut r = rng.f();
    for x in d {
        r -= x.1;
        if r <= 0.0 {
            return x.0;
        }
    }
    d[d.len() - 1].0
}

fn prob(d: &[(u32, f32)], t: u32) -> f32 {
    d.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1)
}

/// Where the embedding model for --retrieve is: --embedder, or bge-small-en-v1.5 in the Hugging Face cache.
fn embedder_dir(a: &Args) -> Result<String> {
    if let Some(d) = &a.embedder {
        return Ok(d.clone());
    }
    let base = format!("{}/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots", std::env::var("HOME").unwrap_or_default());
    let snap = std::fs::read_dir(&base).ok().and_then(|mut d| d.next()).and_then(|e| e.ok());
    match snap {
        Some(e) => Ok(e.path().to_string_lossy().into_owned()),
        None => bail!("--retrieve needs an embedding model: pass --embedder DIR (model.safetensors and vocab.txt of bge-small-en-v1.5)"),
    }
}

/// Tokens re-read with the whole context visible after chunked ingestion: the local blocks' window.
const SEAM: usize = 2048;

fn fnv64(toks: &[u32]) -> u64 {
    toks.iter().flat_map(|t| t.to_le_bytes()).fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Cut a text into chunks at line ends. Where to cut depends on the line itself (a hash), not on how
/// much came before, so after an edit the cuts fall back into the same places and only the chunks that
/// changed miss the cache. For that the candidate lines have to be rare compared with the minimum size
/// (one line in 128, minimum 1.5k characters): two cuts that started apart then pick the same next line.
/// Chunks average about 7k characters, 24k at most.
fn chunk_text(text: &str) -> Vec<&str> {
    const MIN: usize = 1_500;
    const MAX: usize = 24_000;
    let mut out = Vec::new();
    let (mut start, mut pos) = (0, 0);
    for line in text.split_inclusive('\n') {
        pos += line.len();
        let len = pos - start;
        let h = line.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        if len >= MAX || (len >= MIN && (h >> 20) % 128 == 0) {
            out.push(&text[start..pos]);
            start = pos;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Milliseconds of a target pass of `nb` tokens (measured on the A5000; only the shape matters).
/// The integer tensor-core kernel handles 8 inputs per product, so the cost moves in steps.
fn pass_cost(nb: usize, mma_min: usize) -> f32 {
    let n = nb as f32;
    if mma_min > nb {
        // plain kernel: every input is a separate dot product
        if nb == 1 { 29.0 } else { 22.0 + 6.7 * n }
    } else if nb == 1 {
        27.7
    } else if nb <= 8 {
        30.2 + 0.17 * n
    } else if nb <= 16 {
        31.6 + 0.47 * n
    } else {
        19.0 + 1.26 * n
    }
}

/// Streams decoded tokens to `out`; with --hide-think only the body of messages addressed to the user.
struct Printer<'a> {
    tk: &'a tok::Tokenizer,
    out: &'a mut dyn Write,
    show_think: bool,
    in_header: bool,
    header: String,
    visible: bool,
    pending: Vec<u8>,
    eot: u32,
}
impl Printer<'_> {
    /// false: the token ends the turn
    fn emit(&mut self, t: u32) -> Result<bool> {
        if t == self.eot || t == self.tk.eos {
            return Ok(false);
        }
        let b = self.tk.bytes(t);
        let mut show = self.show_think;
        if !self.show_think {
            if self.tk.is_special(t) {
                match String::from_utf8_lossy(&b).as_ref() {
                    "<|message|>" => {
                        self.in_header = false;
                        self.visible = self.header.contains("to=user");
                    }
                    "<|start|>" => {
                        self.in_header = true;
                        self.visible = false;
                        self.header.clear();
                    }
                    _ => self.visible = false,
                }
            } else if self.in_header {
                self.header.push_str(&String::from_utf8_lossy(&b));
            } else {
                show = self.visible;
            }
        }
        self.pending.extend_from_slice(&b);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(er) => er.valid_up_to(),
        };
        if valid > 0 {
            if show {
                self.out.write_all(&self.pending[..valid])?;
                self.out.flush()?;
            }
            self.pending.drain(..valid);
        }
        Ok(true)
    }
}

/// `<|cache|>` splits a prompt: what is before it can be kept between runs (--state, --chunks). It travels
/// through the chat template as a private-use character.
const MARK: &str = "\u{E000}";

/// What a run reports besides the text.
#[derive(Default)]
struct Stats {
    prompt_tokens: usize,
    out_tokens: usize,
    /// the turn ended by itself (not by the token limit)
    finished: bool,
    /// the tokens written after the prompt that the caches hold now (the engine stands after them)
    held: Vec<u32>,
}

/// The prompt as tokens, the length of its cacheable part, and with --chunks the chunks (start, length)
/// of that part. `a.prompt` and `a.history` carry MARK instead of the marker.
fn build_prompt(a: &Args, tk: &tok::Tokenizer) -> Result<(Vec<u32>, usize, Vec<(usize, usize)>)> {
    let text = if a.raw { a.prompt.clone() } else { chat_prompt(a)? };
    // with --chunks the cacheable part is cut into chunks (token ranges) that are read independently
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let (ids, n_keep) = match text.find(MARK) {
        Some(i) => {
            let mut ids = Vec::new();
            if let Some(dir) = a.chunks.as_deref() {
                let mut parts = chunk_text(&text[..i]);
                if a.retrieve > 0 && parts.len() > a.retrieve + 1 {
                    // the question: what follows the marker, without the template's closing tokens
                    let rest = &text[i + MARK.len()..];
                    let question = &rest[..rest.find("<|").unwrap_or(rest.len())];
                    let t0 = Instant::now();
                    std::fs::create_dir_all(dir)?;
                    let p = embed::pick(&embedder_dir(a)?, dir, &parts, question, a.retrieve)?;
                    let mut best: Vec<(usize, f32)> = p.keep.iter().map(|&c| (c, p.score[c])).collect();
                    best.sort_by(|x, y| y.1.total_cmp(&x.1));
                    eprintln!(
                        "[retrieve] {} of {} chunks kept in {:.2}s ({} chunks, {} windows embedded); chunk:similarity {}",
                        p.keep.len(),
                        parts.len(),
                        t0.elapsed().as_secs_f64(),
                        p.embedded,
                        p.windows,
                        best.iter().map(|(c, s)| format!("{c}:{s:.3}")).collect::<Vec<_>>().join(" ")
                    );
                    parts = p.keep.iter().map(|&c| parts[c]).collect();
                }
                for c in parts {
                    let t = tk.encode_special(c);
                    chunks.push((ids.len(), t.len()));
                    ids.extend(t);
                }
            } else {
                ids = tk.encode_special(&text[..i]);
            }
            let n = ids.len();
            ids.extend(tk.encode_special(&text[i + MARK.len()..]));
            (ids, n)
        }
        None => (tk.encode_special(&text), 0),
    };
    Ok((ids, n_keep, chunks))
}

/// Read the prompt `ids` from an empty context and write the model's turn to `out`.
fn generate(e: &mut gpu::GpuEngine, tk: &tok::Tokenizer, a: &Args, ids: &[u32], n_keep: usize, chunks: &[(usize, usize)], out: &mut dyn Write, start: usize, stops: &[usize], at_stop: &mut dyn FnMut(&mut gpu::GpuEngine, usize) -> Result<()>) -> Result<Stats> {
    if ids.len() + 1 >= a.ctx && a.page == 0 {
        bail!("prompt is {} tokens, context is {}", ids.len(), a.ctx);
    }
    gpu::feat_dump_start()?;
    // start > 0: the caller put the engine at that position of this prompt (a snapshot)
    if start == 0 {
        e.truncate(0);
        e.floor_local = 0;
        e.floor_global = 0;
        e.draft_restart(0);
    }
    e.topk = if a.temp <= 0.0 { 1 } else if a.top_k == 0 || a.top_k > gpu::TOPK_MAX { gpu::TOPK_MAX } else { a.top_k };
    let eot = tk.id("<|eot|>").unwrap_or(tk.eos);
    let t0 = Instant::now();
    let pb = std::env::var("MUSE_PREFILL_B").ok().and_then(|v| v.parse().ok()).unwrap_or(gpu::MAXB).clamp(1, e.max_pass());
    let mut i = start;
    // a state file that holds exactly the cacheable part of this prompt replaces its prefill
    let mut save_at = 0;
    if let Some(path) = a.state.as_deref() {
        if n_keep == 0 || n_keep >= ids.len() {
            bail!("--state needs a <|cache|> marker inside the prompt (the text before it is what gets cached)");
        }
        match e.state_tokens(path) {
            Ok(t) if t[..] == ids[..n_keep] => {
                e.load_state(path, n_keep)?;
                i = n_keep;
                eprintln!("[state] {n_keep} tokens restored from {path} in {:.2}s", t0.elapsed().as_secs_f64());
            }
            Ok(t) => {
                eprintln!("[state] {path} holds a different prefix ({} tokens); it will be replaced", t.len());
                save_at = n_keep;
            }
            Err(err) if std::path::Path::new(path).exists() => return Err(err),
            Err(_) => save_at = n_keep,
        }
    }
    // a server started with --chunks uses them for the requests that carry the marker
    if let Some(dir) = a.chunks.as_deref().filter(|_| n_keep > 0 || a.serve.is_none()) {
        if n_keep == 0 || n_keep >= ids.len() || a.state.is_some() {
            bail!("--chunks needs a <|cache|> marker inside the prompt and cannot be combined with --state");
        }
        std::fs::create_dir_all(dir)?;
        let (mut hit, mut hit_tok, mut miss_tok) = (0, 0, 0);
        let (mut t_hit, mut t_miss) = (0.0, 0.0);
        for &(p0, n) in chunks {
            let toks = &ids[p0..p0 + n];
            let path = format!("{dir}/{:016x}.kv", fnv64(toks));
            let tc = Instant::now();
            if e.load_rows(&path, toks)? {
                hit += 1;
                hit_tok += n;
                t_hit += tc.elapsed().as_secs_f64();
                continue;
            }
            // read the chunk on its own: nothing before it is visible
            e.floor_local = p0;
            e.floor_global = p0;
            let mut j = 0;
            while j < n {
                let nb = pb.min(n - j);
                e.step_batch(&toks[j..j + nb], 0)?;
                j += nb;
            }
            e.save_rows(&path, toks)?;
            miss_tok += n;
            t_miss += tc.elapsed().as_secs_f64();
        }
        // The local blocks and the drafter need the last window for real. It is re-read with the whole
        // context visible (MUSE_SEAM_FULL=0: only itself, like a chunk; faster with long histories, but
        // answers drifted in testing) and kept per prefix, so an unchanged prefix restores it too.
        let s0 = n_keep.saturating_sub(std::env::var("MUSE_SEAM").ok().and_then(|v| v.parse().ok()).unwrap_or(SEAM));
        let full = std::env::var("MUSE_SEAM_FULL").map_or(true, |v| v != "0");
        let tail = format!("{dir}/tail-{:016x}-{}.st", fnv64(&ids[..n_keep]), full as u8);
        let ts = Instant::now();
        e.floor_local = s0;
        e.draft_restart(s0);
        let tail_hit = e.load_tail(&tail, s0, n_keep)?;
        if !tail_hit {
            e.truncate(s0);
            e.floor_global = if full { 0 } else { s0 };
            i = s0;
            while i < n_keep {
                let nb = pb.min(n_keep - i);
                e.step_batch(&ids[i..i + nb], 0)?;
                e.draft_inject(i, nb)?;
                i += nb;
            }
            e.save_tail(&tail, s0)?;
        }
        e.floor_global = 0;
        i = n_keep;
        eprintln!(
            "[chunks] {} chunks, {n_keep} tokens: {hit} restored ({hit_tok} tokens, {t_hit:.2}s), {} read ({miss_tok} tokens, {t_miss:.2}s); last {} tokens {} in {:.2}s",
            chunks.len(),
            chunks.len() - hit,
            n_keep - s0,
            if tail_hit { "restored" } else { "re-read" },
            ts.elapsed().as_secs_f64()
        );
    }
    let n_fed = ids.len() - i;
    while i < ids.len() {
        // a pass ends at the save point, so the caches there are exactly those of the prefix
        let end = stops.iter().copied().chain([save_at, ids.len()]).filter(|&s| s > i).min().unwrap();
        let nb = pb.min(end - i);
        e.step_batch(&ids[i..i + nb], (i + nb == ids.len()) as usize)?;
        // by the engine's position: after a system message swap it is not the index into the prompt
        e.draft_inject(e.n_past - nb, nb)?;
        i += nb;
        if i == save_at {
            let ts = Instant::now();
            let path = a.state.as_deref().unwrap();
            let bytes = e.save_state(path, &ids[..i])?;
            eprintln!("[state] {i} tokens saved to {path} ({:.2} GiB, {:.1}s)", bytes as f64 / 1073741824.0, ts.elapsed().as_secs_f64());
        }
        if stops.contains(&i) {
            at_stop(e, i)?;
        }
    }
    let tp = t0.elapsed().as_secs_f64();
    eprintln!("[prefill] {} tokens in {:.2}s ({:.1} tok/s)", n_fed, tp, n_fed as f64 / tp);
    if n_fed > 0 {
        otel::span("prefill", t0, serde_json::json!({"tokens": n_fed, "tok_per_s": n_fed as f64 / tp, "from": start, "rows_live": e.rows()}));
        otel::add("muse_prefill_tokens_total", n_fed as f64);
        otel::add("muse_prefill_seconds_total", tp);
    }
    e.prof = gpu::Prof::default();
    e.dprof = gpu::DraftProf::default();
    let mut rng = Rng(a.seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    for _ in 0..8 {
        rng.f();
    }
    let mut pr = Printer { tk, out, show_think: a.show_think, in_header: !a.raw, header: String::new(), visible: a.raw, pending: Vec::new(), eot };
    let mut n_out = 0usize;
    let mut finished = false;
    let mut held: Vec<u32> = Vec::new();
    let t1 = Instant::now();
    let mut lat = Vec::new();
    let (mut cycles, mut drafted, mut accepted, mut reused) = (0usize, 0usize, 0usize, 0usize);
    // seconds in verification passes, in whole cycles
    let mut cyc = (0.0f64, 0.0f64);
    let tail_on = std::env::var("MUSE_TAIL_STAT").is_ok();
    let mut tail_pending: Option<(Vec<u32>, bool)> = None;
    // rejections whose tail could be compared, tail tokens right in a row, tails right to the end of
    // what could be compared, tails whose first token was right, rejections where the target took
    // the drafter's second choice, tokens compared, rejections
    let mut tail_stat = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    if e.has_drafter() {
        // speculative decoding: draft a block, verify it in one pass, keep the prefix the target agrees with
        let mut last = draw(&dist(e.cands_at(e.n_logits() - 1), &a), &mut rng);
        // draft confidence (largest selector probability) -> acceptance probability, calibrated online
        let mut calib = 1.0f32;
        // running draft time (ms) and number of drafts worth verifying, which sets the next block size
        let (mut dcost, mut ema_k) = (15.0f32, 8.0f32);
        // what a verified token costs on top of `pass_cost` (ms): the history every token of a pass
        // attends to, which grows with the context; measured as it goes
        let mut hist = 0.0f32;
        // drafts of the last block that were not verified yet and still continue the accepted text
        let mut carry: Vec<(u32, Vec<(u32, f32)>)> = Vec::new();
        let carry_on = std::env::var("MUSE_CARRY").map_or(false, |v| v == "1");
        let (mut pos_n, mut pos_ok) = ([0usize; 32], [0usize; 32]);
        // MUSE_CYC: cycles by drafted block size and by drafts verified
        let (mut blk_h, mut k_h) = ([0usize; 17], [0usize; 17]);

        'gen: loop {
            n_out += 1;
            if !pr.emit(last)? {
                finished = true;
                break;
            }
            if n_out >= a.n || e.room() < 2 {
                break;
            }
            let ts = Instant::now();
            let n = e.n_past;
            let block = if a.draft_len > 0 { a.draft_len + 1 } else { ((2.0 * ema_k).ceil() as usize + 3).clamp(4, e.draft_block()) };
            blk_h[block.min(16)] += 1;
            let drafts = if carry.is_empty() {
                let d = e.draft(last, a.temp, block, &mut || rng.f())?;
                dcost += 0.1 * (ts.elapsed().as_secs_f32() * 1e3 - dcost);
                d
            } else {
                reused += 1;
                std::mem::take(&mut carry)
            };
            let conf: Vec<f32> = drafts.iter().map(|d| d.1.iter().fold(0.0f32, |m, x| m.max(x.1))).collect();
            // number of drafts to verify: the best expected tokens per millisecond
            let kmax = drafts.len().min(e.max_pass().min(e.room()) - 1);
            let (mut best_k, mut best_rate, mut surv, mut exp) = (0, 1.0 / (dcost + pass_cost(1, e.mma_min()) + hist), 1.0f32, 1.0f32);
            for k in 1..=kmax {
                surv *= conf[k - 1].max(1e-3).powf(calib).clamp(0.02, 0.995);
                exp += surv;
                let rate = exp / (dcost + pass_cost(k + 1, e.mma_min()) + hist * (k + 1) as f32);
                if rate > best_rate {
                    (best_k, best_rate) = (k, rate);
                }
            }
            if a.draft_len > 0 {
                best_k = a.draft_len.min(kmax);
            }
            ema_k += 0.2 * (if best_k == kmax { 1.5 * best_k as f32 + 1.0 } else { best_k as f32 } - ema_k);
            k_h[best_k.min(16)] += 1;
            let mut toks = vec![last];
            toks.extend(drafts[..best_k].iter().map(|d| d.0));
            let tv = Instant::now();
            e.step_batch(&toks, toks.len())?;
            cyc.0 += tv.elapsed().as_secs_f64();
            let over = (tv.elapsed().as_secs_f32() * 1e3 - pass_cost(toks.len(), e.mma_min())) / toks.len() as f32;
            hist += 0.1 * (over.clamp(0.0, 10.0) - hist);
            let mut acc = 0;
            let next = loop {
                let p = dist(e.cands_at(acc), &a);
                if acc + 1 == toks.len() {
                    break Some(draw(&p, &mut rng));
                }
                // speculative sampling: keep the draft with probability min(1, p/q), else draw from (p - q)+
                let (x, q) = (toks[acc + 1], &drafts[acc].1);
                let (px, qx) = (prob(&p, x), if a.temp > 0.0 { prob(q, x) } else { 1.0 });
                let ok = px >= qx || rng.f() * qx < px;
                pos_ok[acc.min(31)] += ok as usize;
                pos_n[acc.min(31)] += 1;
                // acceptance model conf^calib, one likelihood-gradient step per verified draft
                let lc = conf[acc].clamp(1e-3, 0.999).ln();
                let pa = (calib * lc).exp();
                calib = (calib + 0.05 * if ok { lc } else { -pa * lc / (1.0 - pa) }).clamp(0.05, 6.0);
                if ok {
                    acc += 1;
                    n_out += 1;
                    if !pr.emit(x)? {
                        finished = true;
                        break None;
                    }
                    if n_out >= a.n {
                        break None;
                    }
                } else {
                    let mut r: Vec<(u32, f32)> = p.iter().map(|y| (y.0, (y.1 - if a.temp > 0.0 { prob(q, y.0) } else { 0.0 }).max(0.0))).filter(|y| y.0 != x || a.temp > 0.0).collect();
                    let z: f32 = r.iter().map(|y| y.1).sum();
                    if z <= 0.0 {
                        break Some(draw(&p, &mut rng));
                    }
                    r.iter_mut().for_each(|y| y.1 /= z);
                    break Some(draw(&r, &mut rng));
                }
            };
            // MUSE_TAIL_STAT: after a rejection, would the rest of the block have been right anyway?
            if tail_on {
                if let Some((tail, second)) = tail_pending.take() {
                    // the tokens that followed the corrected one: this pass's accepted drafts, then `next`
                    let mut real: Vec<u32> = toks[1..=acc].to_vec();
                    real.extend(next);
                    let run = tail.iter().zip(&real).take_while(|(a, b)| a == b).count();
                    let cmp = tail.len().min(real.len());
                    if cmp > 0 {
                        tail_stat.0 += 1;
                        tail_stat.1 += run;
                        tail_stat.2 += (run == cmp) as usize;
                        tail_stat.3 += (run > 0) as usize;
                        tail_stat.4 += second as usize;
                        tail_stat.5 += cmp;
                    }
                }
                if acc < best_k {
                    if let Some(nx) = next {
                        let second = drafts[acc].1.iter().filter(|c| c.0 != drafts[acc].0).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(false, |c| c.0 == nx);
                        tail_pending = Some((drafts[acc + 1..].iter().map(|d| d.0).collect::<Vec<u32>>(), second));
                        tail_stat.6 += 1;
                    }
                }
            }
            // the caches keep the verified tokens, also when the turn ends here
            e.truncate(n + 1 + acc);
            e.draft_inject(n, acc + 1)?;
            held.extend_from_slice(&toks[..=acc]);
            let Some(next) = next else { break 'gen };
            if carry_on && acc == best_k && drafts.len() > best_k + 1 && next == drafts[best_k].0 {
                carry = drafts[best_k + 1..].to_vec();
            }
            cycles += 1;
            drafted += toks.len() - 1;
            accepted += acc;
            last = next;
            cyc.1 += ts.elapsed().as_secs_f64();
            lat.push(ts.elapsed().as_secs_f64() / (acc + 1) as f64);
        }
        if std::env::var("MUSE_CYC").is_ok() {
            let l: Vec<String> = (0..32).filter(|i| pos_n[*i] > 0).map(|i| format!("{}:{}/{}", i + 1, pos_ok[i], pos_n[i])).collect();
            eprintln!("[positions] accepted/verified by draft position: {}", l.join(" "));
            let h = |v: &[usize]| (0..17).filter(|i| v[*i] > 0).map(|i| format!("{i}:{}", v[i])).collect::<Vec<_>>().join(" ");
            eprintln!("[blocks] cycles by block size: {}; by drafts verified: {}", h(&blk_h), h(&k_h));
        }
    } else {
        while n_out < a.n && e.room() > 0 {
            let ts = Instant::now();
            let t = draw(&dist(e.cands_at(0), &a), &mut rng);
            n_out += 1;
            if !pr.emit(t)? {
                finished = true;
                break;
            }
            e.step(t, true)?;
            held.push(t);
            lat.push(ts.elapsed().as_secs_f64());
        }
    }
    let td = t1.elapsed().as_secs_f64();
    drop(pr);
    if a.serve.is_none() {
        writeln!(out)?;
    }
    lat.sort_by(|x, y| x.total_cmp(y));
    let fast = if lat.is_empty() { 0.0 } else { lat[lat.len() / 10] * 1e3 };
    eprintln!("[decode] {} tokens in {:.2}s ({:.1} tok/s; fastest-tenth step {:.2} ms); context used {}", n_out, td, n_out as f64 / td, fast, e.n_past);
    otel::span("decode", t1, serde_json::json!({"tokens": n_out, "tok_per_s": n_out as f64 / td, "draft_cycles": cycles, "drafted": drafted, "accepted": accepted,
        "accept_share": accepted as f64 / drafted.max(1) as f64, "rows_live": e.rows(), "finished": finished}));
    otel::add("muse_decode_tokens_total", n_out as f64);
    otel::add("muse_decode_seconds_total", td);
    otel::add("muse_drafted_total", drafted as f64);
    otel::add("muse_draft_accepted_total", accepted as f64);
    if tail_on && tail_stat.0 > 0 {
        let t = tail_stat;
        eprintln!("[tail] {} rejections, {} compared: target took the drafter's 2nd choice in {:.0}%; old tail right at its 1st token {:.0}%, right in a row {:.2} tokens on average (of {:.2} comparable), right throughout {:.0}%",
            t.6, t.0, 100.0 * t.4 as f64 / t.0 as f64, 100.0 * t.3 as f64 / t.0 as f64, t.1 as f64 / t.0 as f64, t.5 as f64 / t.0 as f64, 100.0 * t.2 as f64 / t.0 as f64);
    }
    if e.enq.2 > 0 && std::env::var("MUSE_TAIL_STAT").is_ok() {
        eprintln!("[launch] {} passes: launches issued after {:.2} ms, pass done after {:.2} ms on average", e.enq.2, 1e3 * e.enq.0 / e.enq.2 as f64, 1e3 * e.enq.1 / e.enq.2 as f64);
    }
    if cycles > 0 {
        let p = e.dprof;
        if std::env::var("MUSE_CYC").is_ok() {
            let c = 1e3 / cycles as f64;
            eprintln!("[cycle] {:.2} ms: draft {:.2} (embedding rows {:.2}), select {:.2}, verify {:.2} (embedding rows {:.2}), rest {:.2}",
                cyc.1 * c, p.draft * c, p.emb[0] * c, p.walk * c, cyc.0 * c, p.emb[1] * c, (cyc.1 - cyc.0 - p.draft - p.walk) * c);
        }
        if a.profile {
            let m = 1e3 / p.n.max(1) as f64;
            eprintln!(
                "[draft profile] per block: embed {:.2} ms, attention {:.2}, ffn {:.2}, head {:.2}, top-k/gate/download {:.2}",
                p.sect[0] * m,
                p.sect[1] * m,
                p.sect[2] * m,
                p.sect[3] * m,
                (p.draft - p.sect[..4].iter().sum::<f64>()) * m
            );
        }
        eprintln!(
            "[draft] {cycles} cycles ({reused} on leftover drafts): {:.2} drafted, {:.2} accepted per cycle ({:.0}% of drafts); inject {:.1} ms per cycle, draft {:.1} ms + select {:.1} ms per block",
            drafted as f64 / cycles as f64,
            accepted as f64 / cycles as f64,
            100.0 * accepted as f64 / drafted.max(1) as f64,
            p.inject / cycles as f64 * 1e3,
            p.draft / p.n.max(1) as f64 * 1e3,
            p.walk / p.n.max(1) as f64 * 1e3
        );
    }
    if a.profile && e.prof.tokens > 0 {
        let n = e.prof.tokens as f64;
        eprintln!("[profile] per token: attention {:.2} ms, ffn {:.2} ms, head+io {:.2} ms", e.prof.attn / n * 1e3, e.prof.ffn / n * 1e3, e.prof.head / n * 1e3);
    }
    gpu::feat_dump_end(ids.len(), &[ids, &held[..]].concat())?;
    Ok(Stats { prompt_tokens: ids.len(), out_tokens: n_out, finished, held })
}

fn verify(g: &gguf::Gguf, a: &Args, ids: &[u32]) -> Result<()> {
    let n = a.verify.min(ids.len());
    let mut c = cpu::CpuEngine::new(g)?;
    let mut e = gpu::GpuEngine::new(g, a.ctx.max(n), a.act)?;
    e.trace_on = true;
    let mut worst = 0.0f32;
    for (i, &t) in ids[..n].iter().enumerate() {
        let t0 = Instant::now();
        let lc = c.step(t)?;
        let tc = t0.elapsed().as_secs_f64();
        e.step(t, true)?;
        let lg = e.logits();
        let scale = lc.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = lc.iter().zip(lg).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        let am = |l: &[f32]| l.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
        let tr = c.trace.iter().zip(&e.trace).enumerate().fold((0usize, 0.0f32), |b, (il, (x, y))| {
            let r = (x - y).abs() / x.abs().max(1e-9);
            if r > b.1 { (il, r) } else { b }
        });
        let rel = diff / scale;
        worst = worst.max(rel);
        println!(
            "tok {i:3} id {t:6}  max|dlogit| {diff:.3e}  rel {rel:.3e}  argmax cpu {} gpu {}  worst layer-norm dev {:.2e} @blk {}  (cpu {tc:.1}s)",
            am(&lc),
            am(lg),
            tr.1,
            tr.0
        );
    }
    println!("verify: worst relative logit error {worst:.3e} over {n} tokens ({} activations)", ["f32", "int8", "q8"][a.act as usize]);
    Ok(())
}

fn main() -> Result<()> {
    let mut a = parse()?;
    if a.embed_dump {
        return embed::dump(&embedder_dir(&a)?, &a.prompt);
    }
    let g = gguf::Gguf::open(&a.model)?;
    let tk = tok::Tokenizer::load(&g)?;
    // `<|cache|>` splits the prompt: what is before it can be kept in a --state file between runs.
    // It travels through the chat template as a private-use character.
    a.prompt = a.prompt.replace("<|cache|>", MARK);
    if a.serve.is_some() {
        let mut e = gpu::GpuEngine::new(&g, a.ctx, a.act)?;
        if a.page > 0 {
            e.page_setup(a.page)?;
        }
        let dg = match &a.draft {
            Some(p) => Some(gguf::Gguf::open(p)?),
            None => None,
        };
        if let Some(dg) = &dg {
            e.load_drafter(dg)?;
        }
        return serve::run(&mut e, &tk, &a);
    }
    let (ids, n_keep, chunks) = build_prompt(&a, &tk)?;
    if a.ids {
        println!("{ids:?}");
        for t in &ids {
            print!("[{}]", String::from_utf8_lossy(&tk.bytes(*t)));
        }
        println!();
        return Ok(());
    }
    if a.verify > 0 {
        return verify(&g, &a, &ids);
    }
    let mut e = gpu::GpuEngine::new(&g, a.ctx, a.act)?;
    if a.page > 0 {
        e.page_setup(a.page)?;
    }
    e.profile = a.profile;
    let dg = match &a.draft {
        Some(p) if !a.nll && a.selfcheck == 0 => Some(gguf::Gguf::open(p)?),
        _ => None,
    };
    if let Some(dg) = &dg {
        e.load_drafter(dg)?;
    }
    if a.selfcheck > 0 {
        // logits of single-token passes against passes of `selfcheck` tokens
        let n = ids.len().min(200);
        let mut refl = Vec::new();
        for t in &ids[..n] {
            e.step(*t, true)?;
            refl.push(e.logits().to_vec());
        }
        e.truncate(0);
        let (mut worst, mut flips, mut i) = (0.0f32, 0, 0);
        let am = |l: &[f32]| l.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
        while i < n {
            let nb = a.selfcheck.min(n - i).min(e.max_pass());
            e.step_batch(&ids[i..i + nb], nb)?;
            for k in 0..nb {
                let (x, y) = (&refl[i + k], e.logits_at(k));
                let scale = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                worst = worst.max(x.iter().zip(y).fold(0.0f32, |m, (p, q)| m.max((p - q).abs())) / scale);
                flips += (am(x) != am(y)) as usize;
            }
            i += nb;
        }
        println!("selfcheck: passes of {} vs single tokens over {n} tokens: worst relative logit error {worst:.3e}, argmax flips {flips}", a.selfcheck);
        return Ok(());
    }
    if a.nll {
        // mean negative log-likelihood of each next token of the prompt
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        let t0 = Instant::now();
        let pb = std::env::var("MUSE_NLL_B").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, e.max_pass());
        // MUSE_NLL_FROM=P: only the tokens from position P on are scored. MUSE_NLL_KEEP=W1,W2,..: each
        // run hides the history between the system message and the last W tokens before P from the
        // global blocks (0: nothing hidden)
        let from = std::env::var("MUSE_NLL_FROM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).min(ids.len() - 1);
        let paged = std::env::var("MUSE_NLL_PAGE").is_ok();
        if paged {
            let eot = tk.id("<|eot|>");
            let pin = ids.iter().position(|t| Some(*t) == eot).map_or(0, |p| p + 1);
            e.page_setup(a.ctx - pin - gpu::MAXB)?;
            e.page_pin(pin)?;
        }
        let mut i = 0;
        while i < from {
            let nb = gpu::MAXB.min(e.max_pass()).min(from - i);
            e.step_batch(&ids[i..i + nb], 0)?;
            e.draft_inject(i, nb)?;
            i += nb;
        }
        if let Ok(keeps) = std::env::var("MUSE_NLL_KEEP") {
            let eot = tk.id("<|eot|>");
            let sys_end = ids.iter().position(|t| Some(*t) == eot).map_or(0, |p| p + 1);
            let mut snap = gpu::Snapshot::default();
            e.snapshot(&mut snap)?;
            let mut before: Vec<u8> = Vec::new();
            for w in keeps.split(',').filter_map(|w| w.parse::<usize>().ok()) {
                e.restore(&snap)?;
                let h1 = if w == 0 { sys_end } else { from.saturating_sub(w).max(sys_end) };
                match paged {
                    // MUSE_NLL_PAGE=1: the hidden rows leave the GPU instead of being masked; a value
                    // of w that is given twice brings them back the second time
                    true if h1 > sys_end && e.page.chunks.is_empty() => {
                        let (n0, out) = (from - sys_end, h1 - sys_end);
                        before = e.rows_dump(sys_end, n0)?;
                        e.page_out_now(out)?;
                        let after = e.rows_dump(sys_end, n0 - out)?;
                        let (cb, ca) = (before.len() / 26, after.len() / 26);
                        let same = (0..26).all(|c| before[c * cb + out * 512..(c + 1) * cb] == after[c * ca..(c + 1) * ca]);
                        println!("rows left after paging out are the ones that were there: {same}");
                    }
                    true => {
                        for id in e.page.chunks.iter().map(|c| c.id).collect::<Vec<_>>() {
                            e.page_in(id)?;
                        }
                        let (n0, out) = (from - sys_end, h1 - sys_end);
                        let after = e.rows_dump(sys_end, n0)?;
                        let cb = before.len() / 26;
                        let same = (0..26).all(|c| before[c * cb + out * 512..(c + 1) * cb] == after[c * cb..(c + 1) * cb - out * 512] && before[c * cb..c * cb + out * 512] == after[(c + 1) * cb - out * 512..(c + 1) * cb]);
                        println!("rows after bringing everything back are the original ones, rotated: {same}");
                    }
                    false => e.set_hole(sys_end, h1),
                }
                let (mut sum, mut cnt, mut top) = (0.0f64, 0usize, 0usize);
                let mut i = from;
                while i + 1 < ids.len() {
                    let nb = pb.min(ids.len() - 1 - i);
                    e.step_batch(&ids[i..i + nb], nb)?;
                    for k in 0..nb {
                        let l = e.logits_at(k);
                        let (mut mx, mut am) = (f32::NEG_INFINITY, 0);
                        for (j, v) in l.iter().enumerate() {
                            if *v > mx {
                                (mx, am) = (*v, j);
                            }
                        }
                        let lse = mx as f64 + l.iter().map(|v| ((*v - mx) as f64).exp()).sum::<f64>().ln();
                        sum += lse - l[ids[i + k + 1] as usize] as f64;
                        top += (am as u32 == ids[i + k + 1]) as usize;
                        cnt += 1;
                    }
                    i += nb;
                }
                println!("keep {w}: hidden {sys_end}..{h1} ({} rows visible) nll {:.5} top-1 {:.2}% over {cnt} tokens", from - (h1 - sys_end), sum / cnt as f64, 100.0 * top as f64 / cnt as f64);
            }
            return Ok(());
        }
        while i + 1 < ids.len() {
            let nb = pb.min(ids.len() - 1 - i);
            e.step_batch(&ids[i..i + nb], nb)?;
            for k in 0..nb {
                let l = e.logits_at(k);
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx as f64 + l.iter().map(|v| ((*v - mx) as f64).exp()).sum::<f64>().ln();
                if i + k >= 8 {
                    sum += lse - l[ids[i + k + 1] as usize] as f64;
                    cnt += 1;
                }
            }
            i += nb;
        }
        println!("nll {:.5} over {} tokens ({:.1} tok/s)", sum / cnt as f64, cnt, ids.len() as f64 / t0.elapsed().as_secs_f64());
        return Ok(());
    }
    e.topk = if a.temp <= 0.0 { 1 } else if a.top_k == 0 || a.top_k > gpu::TOPK_MAX { gpu::TOPK_MAX } else { a.top_k };
    if let Some(path) = &a.dumpdraft {
        // Replay a logged session and, every `dump_step` tokens inside the model's own messages, record
        // what the drafter produced there and what the model really wrote next. Record: position, last
        // token, P labels, P x 16 candidate ids, P x 16 logits, P free-running picks, P x n_embd f16 states.
        const P: usize = 8;
        let dg = dg.as_ref().ok_or_else(|| anyhow::anyhow!("--dumpdraft needs the drafter"))?;
        let dir = std::path::Path::new(path).parent().unwrap();
        if !dir.join("sel_pred.bf16").exists() {
            std::fs::write(dir.join("sel_pred.bf16"), dg.bytes("selector_predecessor.weight")?)?;
            std::fs::write(dir.join("sel_succ.bf16"), dg.bytes("selector_successor.weight")?)?;
            let h = dg.f32s("selector_hidden.weight")?;
            std::fs::write(dir.join("sel_hidden.f32"), unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, h.len() * 4) })?;
        }
        let (st, msg, eot, eom) = (tk.id("<|start|>").unwrap(), tk.id("<|message|>").unwrap(), tk.id("<|eot|>").unwrap(), tk.id("<|eom|>").unwrap());
        // gen[i]: token i was written by the model (body of an assistant message and the token that ends it)
        let mut gen = vec![false; ids.len()];
        let (mut i, mut on) = (0, false);
        while i < ids.len() {
            if ids[i] == st {
                let j = (i + 1..ids.len()).find(|j| ids[*j] == msg).unwrap_or(ids.len());
                let head: Vec<u8> = ids[i + 1..j].iter().flat_map(|t| tk.bytes(*t)).collect();
                on = head.starts_with(b"assistant");
                i = j + 1;
                continue;
            }
            gen[i] = on;
            if ids[i] == eot || ids[i] == eom {
                on = false;
            }
            i += 1;
        }
        let anchor = |n: usize| n >= 64 && n % a.dump_step == 0 && n + P < ids.len() && gen[n + 1..=n + P].iter().all(|g| *g);
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let (t0, mut i, mut recs) = (Instant::now(), 0usize, 0usize);
        e.draft_restart(0);
        while i + P < ids.len() {
            let stop = (i + 1..=i + e.max_pass().min(64)).find(|n| anchor(*n)).unwrap_or(i + e.max_pass().min(64)).min(ids.len());
            e.step_batch(&ids[i..stop], 0)?;
            e.draft_inject(i, stop - i)?;
            i = stop;
            if anchor(i) {
                let picks = e.draft(ids[i], 0.0, 16, &mut || 0.0)?;
                let (h, ci, cv) = e.draft_feats(P + 1)?;
                let n = h.len() / (P + 1);
                let mut rec: Vec<u8> = Vec::with_capacity(P * n * 2 + 1024);
                rec.extend((i as u32).to_le_bytes());
                rec.extend(ids[i].to_le_bytes());
                ids[i + 1..=i + P].iter().for_each(|t| rec.extend(t.to_le_bytes()));
                ci[16..].iter().for_each(|t| rec.extend(t.to_le_bytes()));
                cv[16..].iter().for_each(|t| rec.extend(t.to_le_bytes()));
                (0..P).for_each(|k| rec.extend(picks.get(k).map_or(u32::MAX, |x| x.0).to_le_bytes()));
                h[n..].iter().for_each(|x| rec.extend(gguf::f32_to_f16(*x).to_le_bytes()));
                f.write_all(&rec)?;
                recs += 1;
                if recs % 1000 == 0 {
                    eprintln!("[dump] {recs} records, token {i} of {} ({:.0}s)", ids.len(), t0.elapsed().as_secs_f64());
                }
            }
        }
        eprintln!("[dump] {recs} records of {} bytes in {path} ({:.0}s)", 16 + P * 4 * (2 + 32) + P * e.cfg.n_embd * 2 - 8, t0.elapsed().as_secs_f64());
        return Ok(());
    }
    if a.bench {
        // milliseconds of a pass of nb tokens with logits for every position, after the prompt
        for (i, t) in ids.iter().enumerate().take(64) {
            e.step(*t, i == 0)?;
        }
        let base = e.n_past;
        for nb in [1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64] {
            if nb > e.max_pass() {
                break;
            }
            let toks: Vec<u32> = (0..nb).map(|i| ids[i % ids.len()]).collect();
            let mut best = f64::MAX;
            for _ in 0..4 {
                let t = Instant::now();
                e.step_batch(&toks, nb)?;
                best = best.min(t.elapsed().as_secs_f64());
                e.truncate(base);
            }
            println!("pass of {nb:2} tokens: {:.1} ms ({:.2} ms/token)", best * 1e3, best * 1e3 / nb as f64);
            if e.fine_on {
                let names = ["prep attn", "gemm qgkv", "qkv", "attn local", "attn global", "prep+gemm out", "postnorm", "prep ffn", "gemm up+gate", "swiglu prep", "gemm down", "postnorm ffn", "embed/head/other"];
                let line: Vec<String> = names.iter().zip(e.fine.iter()).map(|(n, v)| format!("{n} {:.1}", v * 1e3)).collect();
                println!("   ms: {}", line.join(", "));
            }
        }
        return Ok(());
    }
    let st = generate(&mut e, &tk, &a, &ids, n_keep, &chunks, &mut std::io::stdout(), 0, &[], &mut |_, _| Ok(()))?;
    let _ = (st.prompt_tokens, st.finished);
    Ok(())
}

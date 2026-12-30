//! `--serve PORT`: the model stays loaded and answers OpenAI-style chat requests on 127.0.0.1, one at a
//! time. Messages and tools are rendered as the model's chat template does; the model's messages come
//! back as content (to user / commentary), reasoning (to self) and tool calls (any other recipient).
//! A request that starts with the same tokens as an earlier one continues from a snapshot instead of
//! reading them again.

use crate::{build_prompt, embed, embedder_dir, esc, generate, gpu, tok, Args, MARK};
use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

const MODEL_NAME: &str = "muse-glimmer-1.5";

/// JSON as Python's `json.dumps` writes it (", " and ": "), which is what the template's `tojson` gives.
fn pyjson(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(pyjson).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), pyjson(v))).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}
fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}
fn esc_attr(s: &str) -> String {
    esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}
fn unesc_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}
fn func(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// The tool section of the system message and the name of the first tool.
fn render_tools(tools: &[Value]) -> (String, Option<String>) {
    let mut fns = String::new();
    for t in tools {
        let f = func(t);
        let name = Value::String(f.get("name").and_then(Value::as_str).unwrap_or("").to_string());
        let desc = f.get("description").and_then(Value::as_str).unwrap_or("");
        if f.get("defer_loading").and_then(Value::as_bool).unwrap_or(false) {
            let d = Value::String(format!("{desc} [deferred: use tool_search to load full schema]"));
            fns.push_str(&format!("\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}", esc(&name.to_string()), esc(&d.to_string())));
            continue;
        }
        let p = match f.get("parameters") {
            Some(Value::Object(o)) if !o.is_empty() => {
                let j = pyjson(&Value::Object(o.clone()));
                if o.contains_key("additionalProperties") { j } else { format!("{}, \"additionalProperties\": false}}", &j[..j.len() - 1]) }
            }
            _ => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        };
        fns.push_str(&format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", esc(&name.to_string()), esc(&Value::String(desc.to_string()).to_string()), esc(&p)));
    }
    let text = format!(
        concat!(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
            "Here are the functions available in JSONSchema format:\n",
            "// Tool metadata\n{{\"name\": \"\", \"description\": \"\"}}\n// Function schemas{}\n\n",
            "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
            "to=example_tool_name_1.example_function_name_1\n\n",
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>\n\n",
            "to=example_tool_name_2.example_function_name_2\n\n",
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
            "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n",
            "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>\n\n",
            "Tool Use Constraints:\n",
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
        ),
        fns
    );
    (text, tools.first().and_then(|t| func(t).get("name")).and_then(Value::as_str).map(str::to_string))
}

/// One tool call as the model writes it.
fn render_call(name: &str, args: &Value) -> Result<String> {
    let args: Value = match args {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str(s).with_context(|| format!("arguments of the call to {name} are not JSON"))?,
        v => v.clone(),
    };
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (k, v) in args.as_object().context("tool call arguments must be an object")? {
        let val = match v {
            Value::String(s) => esc(s),
            Value::Array(_) | Value::Object(_) => esc(&pyjson(v)),
            _ => v.to_string(),
        };
        out.push_str(&format!("<atem:parameter name=\"{}\">{val}</atem:parameter>\n", esc_attr(k)));
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

/// The messages after the system one, as the template renders them.
fn render_turns(msgs: &[&Value]) -> Result<String> {
    let role_of = |m: &Value| m.get("role").and_then(Value::as_str).unwrap_or("user").to_string();
    let mut out = String::new();
    for (i, m) in msgs.iter().enumerate() {
        let role = role_of(m);
        let end = if msgs.get(i + 1).is_some_and(|n| role_of(n) == role) { "<|eom|>" } else { "<|eot|>" };
        let body = esc(&text_of(m.get("content").unwrap_or(&Value::Null)));
        match role.as_str() {
            "system" | "developer" => out.push_str(&format!("<|start|>{role}<|message|>{body}<|eot|>")),
            "user" => out.push_str(&format!("<|start|>user<|message|>{}<|eot|>", body.replace("< |cache|>", MARK))),
            "tool" => {
                let id = m.get("tool_call_id").and_then(Value::as_str);
                let by_id = || msgs.iter().filter_map(|x| x.get("tool_calls").and_then(Value::as_array)).flatten().find(|tc| id.is_some() && tc.get("id").and_then(Value::as_str) == id).and_then(|tc| tc["function"]["name"].as_str());
                let name = m.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).or_else(by_id).or(id).context("tool message has no name and no matching tool_call_id")?;
                out.push_str(&format!("<|start|>tool {}<|message|><tool_output name=\"{}\">\n{body}\n</tool_output><|eot|>", esc_header(name), esc_attr(name)));
            }
            "assistant" => {
                let reasoning = m.get("reasoning_content").or(m.get("reasoning")).and_then(Value::as_str).unwrap_or("");
                if !reasoning.is_empty() {
                    out.push_str(&format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(reasoning)));
                }
                let calls = m.get("tool_calls").and_then(Value::as_array).filter(|c| !c.is_empty());
                if let Some(calls) = calls {
                    if !body.is_empty() {
                        out.push_str(&format!("<|start|>assistant to=commentary<|message|>{body}<|eom|>"));
                    }
                    for (k, tc) in calls.iter().enumerate() {
                        let name = tc["function"]["name"].as_str().unwrap_or("");
                        out.push_str(&format!("<|start|>assistant to={}<|message|>{}{}", esc_header(name), render_call(name, &tc["function"]["arguments"])?, if k + 1 == calls.len() { end } else { "<|eom|>" }));
                    }
                } else if !body.is_empty() || reasoning.is_empty() {
                    out.push_str(&format!("<|start|>assistant to=user<|message|>{body}<|eot|>"));
                }
            }
            r => bail!("role '{r}' is not supported"),
        }
    }
    Ok(out)
}

/// What the model wrote, by recipient.
#[derive(Default)]
struct Parsed {
    reasoning: String,
    content: String,
    /// (name, arguments)
    calls: Vec<(String, Value)>,
}

/// `raw`: the text after `<|start|>assistant`, special tokens included; may be unfinished.
fn parse(raw: &str, tools: &[Value]) -> Parsed {
    let mut p = Parsed::default();
    for seg in raw.split("<|start|>") {
        let Some((header, body)) = seg.split_once("<|message|>") else { continue };
        let done = body.contains("<|eom|>") || body.contains("<|eot|>");
        let body = body.split("<|eom|>").next().unwrap().split("<|eot|>").next().unwrap();
        let to = header.split_once("to=").map_or("user", |x| x.1.split_whitespace().next().unwrap_or("user"));
        let add = |dst: &mut String| {
            if !dst.is_empty() && !body.is_empty() {
                dst.push_str("\n\n");
            }
            dst.push_str(body);
        };
        match to {
            "self" => add(&mut p.reasoning),
            "user" | "commentary" => add(&mut p.content),
            _ if !done => {}
            _ => {
                let name = body.split_once("<atem:invoke name=\"").and_then(|x| x.1.split_once('"')).map_or(to.to_string(), |x| unesc_attr(x.0));
                let props = tools.iter().map(func).find(|f| f.get("name").and_then(Value::as_str) == Some(&name)).map(|f| &f["parameters"]["properties"]);
                let mut args = Map::new();
                for part in body.split("<atem:parameter name=\"").skip(1) {
                    let Some((k, rest)) = part.split_once("\">") else { continue };
                    let v = rest.rsplit_once("</atem:parameter>").map_or(rest, |x| x.0);
                    let k = unesc_attr(k);
                    // strings stay as written; everything else is JSON when it parses
                    let is_string = props.is_some_and(|pr| pr[&k]["type"] == "string");
                    let val = if is_string { None } else { serde_json::from_str::<Value>(v.trim()).ok() };
                    args.insert(k, val.unwrap_or_else(|| Value::String(v.to_string())));
                }
                p.calls.push((name, Value::Object(args)));
            }
        }
    }
    p
}

/// Collects what the model writes; with a stream, sends the user-visible text and the reasoning as they grow.
struct Sink<'a> {
    raw: Vec<u8>,
    stream: Option<&'a mut TcpStream>,
    id: &'a str,
    tools: &'a [Value],
    sent: (usize, usize),
}
fn chunk(id: &str, delta: Value, finish: Value) -> Value {
    json!({"id": id, "object": "chat.completion.chunk", "model": MODEL_NAME, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}
impl Write for Sink<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.raw.extend_from_slice(buf);
        if let Some(s) = self.stream.as_mut() {
            let p = parse(&String::from_utf8_lossy(&self.raw), self.tools);
            if p.reasoning.len() > self.sent.0 && p.reasoning.is_char_boundary(self.sent.0) {
                write!(s, "data: {}\n\n", chunk(self.id, json!({"reasoning_content": &p.reasoning[self.sent.0..]}), Value::Null))?;
                self.sent.0 = p.reasoning.len();
            }
            if p.content.len() > self.sent.1 && p.content.is_char_boundary(self.sent.1) {
                write!(s, "data: {}\n\n", chunk(self.id, json!({"content": &p.content[self.sent.1..]}), Value::Null))?;
                self.sent.1 = p.content.len();
            }
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self.stream.as_mut() {
            Some(s) => s.flush(),
            None => Ok(()),
        }
    }
}

fn respond(s: &mut TcpStream, status: &str, body: &Value) -> Result<()> {
    let b = body.to_string();
    write!(s, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{b}", b.len())?;
    Ok(())
}

/// The request's settings on top of the server's.
fn request_args(base: &Args, req: &Value, tools: &[Value]) -> Result<Args> {
    let mut a = base.clone();
    let msgs: Vec<&Value> = req.get("messages").and_then(Value::as_array).context("no messages")?.iter().collect();
    let rest = match msgs.first().filter(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer"))) {
        Some(m) => {
            a.system = Some(text_of(m.get("content").unwrap_or(&Value::Null)));
            &msgs[1..]
        }
        None => &msgs[..],
    };
    if rest.is_empty() {
        bail!("no messages after the system message");
    }
    a.turns = Some(render_turns(rest)?);
    a.prompt = String::new();
    if !tools.is_empty() {
        let (defs, first) = render_tools(tools);
        (a.tool_defs, a.first_tool) = (Some(defs), first);
    }
    let num = |k: &str| req.get(k).and_then(Value::as_f64);
    if let Some(v) = num("max_completion_tokens").or(num("max_tokens")) {
        a.n = (v as usize).max(1);
    }
    if let Some(v) = num("temperature") {
        a.temp = v as f32;
    }
    if let Some(v) = num("top_p") {
        a.top_p = v as f32;
    }
    if let Some(v) = num("top_k") {
        a.top_k = v as usize;
    }
    if let Some(v) = num("seed") {
        a.seed = v as u64;
    }
    if let Some(v) = num("retrieve") {
        a.retrieve = v as usize;
    }
    if let Some(v) = req.get("reasoning_effort").and_then(Value::as_str) {
        // clients send levels this model's template has no word for: the nearest one is used
        a.effort = match v {
            "none" | "minimal" | "low" => "low",
            "high" => "high",
            "xhigh" | "max" => "xhigh",
            _ => "medium",
        }
        .to_string();
    }
    a.raw = false;
    // everything the model writes is needed here; this side sorts it by recipient
    a.show_think = true;
    Ok(a)
}

/// Snapshots of earlier requests, each with the tokens it stands after.
#[derive(Default)]
struct Cache {
    snaps: Vec<(Vec<u32>, gpu::Snapshot)>,
    spare: Vec<gpu::Snapshot>,
    /// the last system messages read: tokens, global rows (host memory), snapshot right after
    sys: Vec<(Vec<u32>, Vec<u8>, gpu::Snapshot)>,
}
/// System messages kept ready (13 kB of host memory per token and 130 MB of VRAM each).
const SYS_KEPT: usize = 2;

/// With `--page`: what tells which paged-out chunks of the conversation are worth bringing back. Each
/// chunk is embedded as windows of its text; a new user message is compared with them.
#[derive(Default)]
struct PageIndex {
    emb: Option<embed::Embedder>,
    /// the embedder could not be loaded: paging goes on by age alone
    off: bool,
    /// chunk id -> window embeddings
    vecs: std::collections::HashMap<usize, Vec<[f32; embed::D]>>,
}
impl PageIndex {
    fn embedder(&mut self, a: &Args) -> Option<&mut embed::Embedder> {
        if self.emb.is_none() && !self.off {
            match embedder_dir(a).and_then(|d| embed::Embedder::load(&d)) {
                Ok(mut em) => {
                    em.batch = 32;
                    self.emb = Some(em);
                }
                Err(err) => {
                    eprintln!("[page] no embedder, so paged-out chunks are not brought back: {err:#}");
                    self.off = true;
                }
            }
        }
        self.emb.as_mut()
    }
    /// Embed the chunks that are new. `toks`: the conversation so far.
    fn index(&mut self, e: &gpu::GpuEngine, tk: &tok::Tokenizer, a: &Args, toks: &[u32], delta: usize) -> Result<()> {
        self.vecs.retain(|id, _| e.page.chunks.iter().any(|c| c.id == *id));
        let new: Vec<(usize, usize, usize)> = e.page.chunks.iter().filter(|c| !self.vecs.contains_key(&c.id) && c.pos0 >= delta && c.pos0 - delta + c.n <= toks.len()).map(|c| (c.id, c.pos0 - delta, c.n)).collect();
        if new.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        self.embedder(a);
        let Some(em) = self.emb.as_mut() else { return Ok(()) };
        let mut n_win = 0;
        for (id, pos0, n) in &new {
            let text = String::from_utf8_lossy(&toks[*pos0..pos0 + n].iter().flat_map(|t| tk.bytes(*t)).collect::<Vec<u8>>()).into_owned();
            let wins = em.windows(&text);
            let v = em.embed(&wins.iter().map(|w| &w[..]).collect::<Vec<_>>())?;
            n_win += v.len();
            self.vecs.insert(*id, v);
        }
        eprintln!("[page] {} chunks indexed ({n_win} windows) in {:.2}s", new.len(), t0.elapsed().as_secs_f64());
        crate::otel::span("page_index", t0, json!({"chunks": new.len(), "windows": n_win}));
        Ok(())
    }
    /// Bring back the chunks closest to the user messages among `new` (the part of the prompt that was
    /// not read yet).
    fn recall(&mut self, e: &mut gpu::GpuEngine, tk: &tok::Tokenizer, a: &Args, new: &[u32]) -> Result<()> {
        if self.vecs.is_empty() {
            return Ok(());
        }
        let text = String::from_utf8_lossy(&new.iter().flat_map(|t| tk.bytes(*t)).collect::<Vec<u8>>()).into_owned();
        let asks: Vec<&str> = text.split("<|start|>user<|message|>").skip(1).map(|m| m.split("<|eot|>").next().unwrap_or(m)).filter(|m| !m.trim().is_empty()).collect();
        if asks.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let env = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
        let (most, least) = (env("MUSE_PAGE_RECALL", 4.0) as usize, env("MUSE_PAGE_MIN", 0.55));
        self.embedder(a);
        let Some(em) = self.emb.as_mut() else { return Ok(()) };
        // a question as a whole (its start), and its text as passages
        let mut wins: Vec<Vec<u32>> = Vec::new();
        for m in &asks {
            wins.push(em.query(m));
            wins.extend(em.windows(m));
        }
        let q = em.embed(&wins.iter().map(|w| &w[..]).collect::<Vec<_>>())?;
        let dot = |x: &[f32; embed::D], y: &[f32; embed::D]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
        let mut score: Vec<(usize, f32)> = self.vecs.iter().filter(|(id, _)| !e.page_live(**id)).map(|(id, v)| (*id, v.iter().flat_map(|w| q.iter().map(move |x| dot(w, x))).fold(-1.0, f32::max))).collect();
        score.sort_by(|x, y| y.1.total_cmp(&x.1));
        let mut back = Vec::new();
        for (id, sc) in score.iter().take(most).filter(|x| x.1 >= least) {
            if e.page_in(*id)? {
                back.push(format!("{id}:{sc:.3}"));
            }
        }
        crate::otel::span("page_recall", t0, json!({"brought_back": back.len(), "candidates": score.len(), "best": score.first().map_or(0.0, |x| x.1 as f64)}));
        crate::otel::add("muse_recalled_chunks_total", back.len() as f64);
        eprintln!(
            "[page] {} of {} chunks brought back in {:.2}s (chunk:similarity {}; best of the rest {})",
            back.len(),
            score.len(),
            t0.elapsed().as_secs_f64(),
            back.join(" "),
            score.get(back.len()).map_or("-".to_string(), |x| format!("{:.3}", x.1))
        );
        Ok(())
    }
}

/// Tokens a conversation may have with `--page` (its paged-out rows take 13 kB of host memory each).
fn page_max() -> usize {
    std::env::var("MUSE_PAGE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20)
}

struct Server<'e, 'g> {
    e: &'e mut gpu::GpuEngine<'g>,
    tk: &'e tok::Tokenizer,
    base: &'e Args,
    cache: Cache,
    pages: PageIndex,
    log_dir: Option<String>,
    /// what the last request was like, for its trace
    last: Value,
    /// --persist: the directory and what names model and settings in it
    persist: Option<(String, String)>,
    /// --persist: the conversations kept on disk; `cur` is the one the engine holds
    slots: Vec<Slot>,
    cur: usize,
    tick: u64,
}

/// A conversation in a state directory: its tokens and the lengths its snapshots stand after.
#[derive(Default)]
struct Slot {
    dir: String,
    toks: Vec<u32>,
    lens: Vec<usize>,
    used: u64,
}
impl Slot {
    /// The longest saved position this prompt continues from.
    fn fit(&self, ids: &[u32]) -> usize {
        self.lens.iter().copied().filter(|&l| l < ids.len() && l <= self.toks.len() && self.toks[..l] == ids[..l]).max().unwrap_or(0)
    }
    /// What a state directory holds, read without loading it.
    fn peek(dir: String) -> Slot {
        let mut s = Slot { dir, ..Default::default() };
        let (Ok(meta), Ok(tb)) = (std::fs::read(format!("{}/meta.json", s.dir)), std::fs::read(format!("{}/tokens.bin", s.dir))) else { return s };
        let Ok(j) = serde_json::from_slice::<Value>(&meta) else { return s };
        s.toks = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        s.lens = j["snaps"].as_array().map_or(&[][..], |v| &v[..]).iter().filter_map(|x| x["tokens"].as_u64()).map(|x| x as usize).chain([s.toks.len()]).collect();
        s
    }
}
/// Conversations kept under --persist (MUSE_PERSIST_SLOTS): the first in the directory itself, the
/// others in `slot-N` below it. Two clients that take turns each find their own again.
fn persist_slots() -> usize {
    std::env::var("MUSE_PERSIST_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(2usize).clamp(1, 8)
}

impl Server<'_, '_> {
    fn chat(&mut self, s: &mut TcpStream, body: &[u8], n: usize) -> Result<()> {
        let req: Value = serde_json::from_slice(body).context("request body is not JSON")?;
        let tools: Vec<Value> = req.get("tools").and_then(Value::as_array).cloned().unwrap_or_default().into_iter().filter(|t| func(t).get("name").is_some()).collect();
        let a = request_args(self.base, &req, &tools)?;
        let (ids, n_keep, chunks) = build_prompt(&a, self.tk)?;
        let limit = if a.page > 0 && n_keep == 0 { page_max() } else { a.ctx };
        if ids.len() + 1 >= limit {
            // said before anything is sent, in the words clients look for to shorten the conversation
            respond(s, "400 Bad Request", &json!({"error": {"message": format!("This model's maximum context length is {limit} tokens. However, your messages resulted in {} tokens. Please reduce the length of the messages.", ids.len()),
                "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}))?;
            bail!("prompt is {} tokens, context is {limit}", ids.len());
        }
        if let Some(d) = &self.log_dir {
            std::fs::write(format!("{d}/{n:04}-request.json"), body)?;
            std::fs::write(format!("{d}/{n:04}-prompt.txt"), ids.iter().flat_map(|t| self.tk.bytes(*t)).collect::<Vec<u8>>())?;
        }
        // Continue from the longest snapshot whose tokens this prompt starts with. A request only writes
        // at and after the position it starts from, so the snapshots at or below it stay valid and the
        // others are gone the moment it begins.
        let usable = |t: &Vec<u32>| n_keep == 0 && t.len() < ids.len() && ids[..t.len()] == t[..];
        let live = |c: &Cache, e: &gpu::GpuEngine| c.snaps.iter().filter(|(t, s)| usable(t) && e.snapshot_ok(s)).map(|(t, _)| t.len()).max().unwrap_or(0);
        let mut start = live(&self.cache, self.e);
        let eot = self.tk.id("<|eot|>");
        let sys_end = ids.iter().position(|t| Some(*t) == eot).map_or(0, |p| p + 1);
        if let (Some((_, ident)), true) = (&self.persist, n_keep == 0 && start <= sys_end && self.slots.len() > 1) {
            // Not the conversation the engine holds. One that was saved is taken up from its directory;
            // else this is a new one, written where the least recently used one is, so that the
            // conversation left here can be found again.
            let cur = self.cur;
            let best = (0..self.slots.len()).filter(|&k| k != cur).map(|k| (self.slots[k].fit(&ids), k)).max().filter(|x| x.0 > start.max(sys_end));
            if let Some((len, k)) = best {
                let t0 = Instant::now();
                self.cache.spare.extend(std::mem::take(&mut self.cache.snaps).into_iter().map(|x| x.1));
                self.e.truncate(0);
                self.pages.vecs.clear();
                self.cur = k;
                match self.e.persist_load(&self.slots[k].dir, ident, &mut self.cache.spare) {
                    Ok(Some(snaps)) => {
                        eprintln!("[state] request {n}: conversation of {} tokens taken up from {} in {:.2}s ({len} of its tokens start this prompt)", self.slots[k].toks.len(), self.slots[k].dir, t0.elapsed().as_secs_f64());
                        crate::otel::span("persist_switch", t0, json!({"tokens": self.slots[k].toks.len(), "matched": len}));
                        self.cache.snaps.extend(snaps);
                    }
                    r => {
                        if let Err(err) = r {
                            eprintln!("[state] {} could not be loaded ({err:#})", self.slots[k].dir);
                        }
                        self.e.truncate(0);
                        self.e.persist_reset();
                        (self.slots[k].toks, self.slots[k].lens) = (Vec::new(), Vec::new());
                    }
                }
                start = live(&self.cache, self.e);
            } else if self.slots[cur].toks.len() > sys_end && self.slots[cur].fit(&ids) <= sys_end {
                self.cur = (0..self.slots.len()).filter(|&k| k != cur).min_by_key(|&k| self.slots[k].used).unwrap();
                (self.slots[self.cur].toks, self.slots[self.cur].lens) = (Vec::new(), Vec::new());
                self.e.persist_reset();
            }
        }
        if let Some((_, snap)) = self.cache.snaps.iter().find(|(t, _)| t.len() == start && start > 0) {
            self.e.restore(snap)?;
        }
        // Nothing to continue from, but the conversation may be one that is held under another system
        // message (a client that asks for a summary of it, with other instructions and no tools): then
        // only the system message is swapped. Else a system message that was read before is put back.
        let mut fresh = false;
        let ready = self.cache.sys.iter().position(|x| x.0[..] == ids[..sys_end]);
        if start == 0 && n_keep == 0 && sys_end > 0 && sys_end < ids.len() {
            let least = std::env::var("MUSE_SWAP_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4096usize);
            let mut order: Vec<usize> = (0..self.cache.snaps.len()).filter(|&k| self.e.snapshot_ok(&self.cache.snaps[k].1)).collect();
            order.sort_by_key(|&k| std::cmp::Reverse(self.cache.snaps[k].0.len()));
            for k in order {
                let (t, snap) = &self.cache.snaps[k];
                let old = t.iter().position(|x| Some(*x) == eot).map_or(0, |p| p + 1);
                let conv = &t[old..];
                if conv.len() < least || ids.len() <= sys_end + conv.len() || ids[sys_end..sys_end + conv.len()] != conv[..] {
                    continue;
                }
                let t0 = Instant::now();
                let mut made = None;
                let sys = &self.cache.sys;
                let swapped = self.e.swap_system(snap, old, sys_end, &mut |e| {
                    if let Some(r) = ready {
                        e.rows_load(0, &sys[r].1)?;
                        e.set_pos(sys_end);
                        return Ok(());
                    }
                    for part in ids[..sys_end].chunks(e.max_pass()) {
                        e.step_batch(part, 0)?;
                        e.draft_inject(e.n_past - part.len(), part.len())?;
                    }
                    let mut sn = gpu::Snapshot::default();
                    e.snapshot(&mut sn)?;
                    made = Some((ids[..sys_end].to_vec(), e.rows_dump(0, sys_end)?, sn));
                    Ok(())
                })?;
                if swapped {
                    crate::otel::span("system_swap", t0, json!({"old_tokens": old, "new_tokens": sys_end, "kept_tokens": conv.len(), "from_memory": ready.is_some()}));
                    crate::otel::add("muse_system_swaps_total", 1.0);
                    start = sys_end + conv.len();
                    fresh = true;
                    eprintln!("[serve] request {n}: system message swapped ({old} -> {sys_end} tokens, {}) in {:.2}s; {} tokens of the conversation kept", if ready.is_some() { "from memory" } else { "read" }, t0.elapsed().as_secs_f64(), conv.len());
                    self.cache.sys.extend(made);
                }
                break;
            }
            if start == 0 {
                if let Some(r) = ready {
                    self.e.restore_fresh(&self.cache.sys[r].2, &self.cache.sys[r].1)?;
                    start = sys_end;
                    fresh = true;
                }
            }
        }
        if self.cache.sys.len() > SYS_KEPT {
            // its device buffers go back to the pool: dropped, they would stay allocated
            let old = self.cache.sys.remove(0);
            self.cache.spare.push(old.2);
        }
        // the engine's position of prompt token 0 (not 0 after a swap: positions keep their numbers)
        let delta = if start > 0 { self.e.n_past - start } else { 0 };
        // of the snapshots, only the shortest (the system message) and the one continued from are kept:
        // every snapshot holds 130 MB of VRAM
        let first = self.cache.snaps.iter().map(|(t, _)| t.len()).min().unwrap_or(0);
        let (keep, gone): (Vec<_>, Vec<_>) = std::mem::take(&mut self.cache.snaps).into_iter().partition(|(t, _)| !fresh && t.len() <= start && (t.len() == start || t.len() == first));
        self.cache.snaps = keep;
        self.cache.spare.extend(gone.into_iter().map(|x| x.1));
        // new snapshots: after the system message (shared by every conversation with the same tools),
        // after the whole prompt, and after the reply (the next request of this conversation starts with
        // prompt and reply when the client sends the reply back as it was written; else with the prompt)
        if a.page > 0 && n_keep == 0 {
            // The user's messages (their first 512 tokens) stay on the GPU: they say what the work is.
            // Newest first up to a quarter of the budget, and the first one in any case.
            let (st, msg) = (self.tk.id("<|start|>"), self.tk.id("<|message|>"));
            let mut spans: Vec<(usize, usize)> = Vec::new();
            // What leaves first: the output of tool calls (class 0) after a stub of 48 tokens that
            // tells there was one, then the reasoning of earlier turns (class 1). What the model
            // wrote for others to see (text, tool calls with the code in them) stays as long as it can.
            let mut cold: Vec<(usize, usize, u8)> = Vec::new();
            let cold_on = std::env::var("MUSE_PAGE_COLD").map_or(true, |v| v != "0");
            let eom = self.tk.id("<|eom|>");
            for i in (sys_end..ids.len()).filter(|&i| Some(ids[i]) == st) {
                let Some(j) = (i + 1..ids.len().min(i + 32)).find(|&j| Some(ids[j]) == msg) else { continue };
                let head = ids[i + 1..j].iter().flat_map(|t| self.tk.bytes(*t)).collect::<Vec<u8>>();
                let class = if head.starts_with(b"tool ") { Some((0u8, 48)) } else if head == b"assistant to=self" { Some((1u8, 0)) } else { None };
                if let (Some((class, stub)), true) = (class, cold_on) {
                    let end = (j..ids.len()).find(|&k| Some(ids[k]) == eot || Some(ids[k]) == eom).unwrap_or(ids.len());
                    if end > j + 1 + stub + 128 {
                        cold.push((j + 1 + stub + delta, end + delta, class));
                    }
                }
                if head == b"user" {
                    let end = (j..ids.len()).find(|&k| Some(ids[k]) == eot).map_or(ids.len(), |k| k + 1);
                    spans.push((i + delta, end.min(i + 512) + delta));
                }
            }
            let mut keep: Vec<(usize, usize)> = spans.first().copied().into_iter().collect();
            let mut total = keep.iter().map(|x| x.1 - x.0).sum::<usize>();
            for sp in spans.iter().skip(1).rev() {
                if total + sp.1 - sp.0 > a.page / 4 {
                    break;
                }
                total += sp.1 - sp.0;
                keep.push(*sp);
            }
            keep.sort();
            self.e.page.keep = keep;
            self.e.page.cold = cold;
            if start <= sys_end {
                if start == 0 {
                    self.e.truncate(0);
                }
                // a conversation starts: the system message stays on the GPU whatever comes
                self.e.page_pin(sys_end)?;
                self.pages.vecs.clear();
            } else {
                self.e.page_keep_in()?;
                if self.pages.vecs.len() < self.e.page.chunks.len() {
                    // chunks that came with a state directory have no embeddings yet
                    self.pages.index(self.e, self.tk, &a, &ids, delta)?;
                }
                self.pages.recall(self.e, self.tk, &a, &ids[start..])?;
            }
        }
        let stops: Vec<usize> = [sys_end, ids.len()].into_iter().filter(|&p| p > start && n_keep == 0).collect();
        let id = format!("chatcmpl-{n}");
        let streaming = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if streaming {
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
            write!(s, "data: {}\n\n", chunk(&id, json!({"role": "assistant", "content": ""}), Value::Null))?;
        }
        let mut sink = Sink { raw: Vec::new(), stream: if streaming { Some(&mut *s) } else { None }, id: &id, tools: &tools, sent: (0, 0) };
        let cache = &mut self.cache;
        let mut at_stop = |e: &mut gpu::GpuEngine, pos: usize| -> Result<()> {
            let mut snap = cache.spare.pop().unwrap_or_default();
            e.snapshot(&mut snap)?;
            cache.snaps.push((ids[..pos].to_vec(), snap));
            if pos == sys_end && e.rows() == pos && !cache.sys.iter().any(|x| x.0[..] == ids[..pos]) {
                // kept apart from the snapshots above: with its rows in host memory this system message
                // can be put back whatever was read in between
                let mut sn = cache.spare.pop().unwrap_or_default();
                e.snapshot(&mut sn)?;
                cache.sys.push((ids[..pos].to_vec(), e.rows_dump(0, pos)?, sn));
            }
            Ok(())
        };
        if start > 0 {
            eprintln!("[serve] request {n}: {start} of {} prompt tokens continued from a snapshot", ids.len());
        }
        crate::gpu::feat_dump_enable(req.get("muse_dump").and_then(Value::as_bool).unwrap_or(false));
        let st = generate(self.e, self.tk, &a, &ids, n_keep, &chunks, &mut sink, start, &stops, &mut at_stop)?;
        if n_keep == 0 && !st.held.is_empty() {
            let mut snap = self.cache.spare.pop().unwrap_or_default();
            self.e.snapshot(&mut snap)?;
            self.cache.snaps.push(([&ids[..], &st.held[..]].concat(), snap));
        }
        if a.page > 0 && n_keep == 0 {
            self.pages.index(self.e, self.tk, &a, &[&ids[..], &st.held[..]].concat(), delta)?;
        }
        if let (Some((_, ident)), true) = (&self.persist, n_keep == 0 && !st.held.is_empty()) {
            let dir = &self.slots[self.cur].dir.clone();
            // what the next request of this conversation continues from, kept for the next run too; with
            // the snapshots after the system message and after the prompt (a client that sends the reply
            // back changed continues from there)
            let t0 = Instant::now();
            let toks = [&ids[..], &st.held[..]].concat();
            let extra: Vec<(usize, &gpu::Snapshot)> = self.cache.snaps.iter().filter(|(t, sn)| (t.len() == ids.len() || t.len() == sys_end) && toks[..t.len()] == t[..] && self.e.snapshot_ok(sn)).map(|(t, sn)| (t.len(), sn)).collect();
            match self.e.persist_save(dir, &toks, ident, &extra) {
                Ok(bytes) => {
                    self.tick += 1;
                    let lens: Vec<usize> = extra.iter().map(|x| x.0).chain([toks.len()]).collect();
                    drop(extra);
                    let sl = &mut self.slots[self.cur];
                    (sl.lens, sl.used) = (lens, self.tick);
                    sl.toks.clone_from(&toks);
                    eprintln!("[state] {} tokens kept in {dir} ({:.0} MB written in {:.2}s)", toks.len(), bytes as f64 / 1e6, t0.elapsed().as_secs_f64());
                    crate::otel::span("persist_save", t0, json!({"tokens": toks.len(), "bytes": bytes}));
                }
                Err(err) => eprintln!("[state] not saved: {err:#}"),
            }
        }
        // the token that ends the turn is not written out; put it back so the last message counts as whole
        let raw = String::from_utf8_lossy(&sink.raw).into_owned() + if st.finished { "<|eot|>" } else { "" };
        drop(sink);
        if let Some(d) = &self.log_dir {
            std::fs::write(format!("{d}/{n:04}-output.txt"), &raw)?;
        }
        let p = parse(&raw, &tools);
        let calls: Vec<Value> = p.calls.iter().enumerate().map(|(i, (name, args))| json!({"index": i, "id": format!("call_{n}_{i}"), "type": "function", "function": {"name": name, "arguments": args.to_string()}})).collect();
        let finish = if !calls.is_empty() { "tool_calls" } else if st.finished { "stop" } else { "length" };
        self.last = json!({"prompt_tokens": st.prompt_tokens, "cached_tokens": start, "completion_tokens": st.out_tokens, "finish": finish, "tool_calls": calls.len(),
            "tools": tools.len(), "messages": req.get("messages").and_then(Value::as_array).map_or(0, Vec::len), "stream": streaming, "effort": req.get("reasoning_effort").and_then(Value::as_str).unwrap_or("")});
        crate::otel::add("muse_prompt_tokens_total", st.prompt_tokens as f64);
        crate::otel::add("muse_cached_tokens_total", start as f64);
        let usage = json!({"prompt_tokens": st.prompt_tokens, "completion_tokens": st.out_tokens, "total_tokens": st.prompt_tokens + st.out_tokens,
            "prompt_tokens_details": {"cached_tokens": start}});
        if streaming {
            if !calls.is_empty() {
                write!(s, "data: {}\n\n", chunk(&id, json!({"tool_calls": calls}), Value::Null))?;
            }
            let mut last = chunk(&id, json!({}), json!(finish));
            last["usage"] = usage;
            write!(s, "data: {last}\n\ndata: [DONE]\n\n")?;
        } else {
            let mut msg = json!({"role": "assistant", "content": p.content});
            if !p.reasoning.is_empty() {
                msg["reasoning_content"] = json!(p.reasoning);
            }
            if !calls.is_empty() {
                msg["tool_calls"] = json!(calls);
            }
            respond(s, "200 OK", &json!({"id": id, "object": "chat.completion", "model": MODEL_NAME, "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage}))?;
        }
        Ok(())
    }

    fn handle(&mut self, s: &mut TcpStream, n: usize) -> Result<()> {
        let mut r = BufReader::new(s.try_clone()?);
        let mut line = String::new();
        r.read_line(&mut line)?;
        let mut it = line.split_whitespace();
        let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
        let mut len = 0usize;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    len = v.trim().parse()?;
                }
            }
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body)?;
        match (method.as_str(), path.split('?').next().unwrap_or("")) {
            ("GET", "/health") => respond(s, "200 OK", &json!({"status": "ok"})),
            ("GET", "/v1/models") => {
                let ctx = if self.base.page > 0 { page_max() } else { self.base.ctx };
                respond(s, "200 OK", &json!({"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local",
                "context_length": ctx, "context_window": ctx, "max_context_length": ctx}]}))
            }
            ("OPTIONS", _) => {
                write!(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
                Ok(())
            }
            ("POST", "/v1/chat/completions") => {
                let t0 = Instant::now();
                crate::otel::begin();
                self.last = json!({});
                let res = self.chat(s, &body, n);
                eprintln!("[serve] request {n}: {:.2}s{}", t0.elapsed().as_secs_f64(), if res.is_ok() { "" } else { " (failed)" });
                let mut at = std::mem::take(&mut self.last);
                at["request"] = json!(n);
                if let Err(err) = &res {
                    at["error"] = json!(format!("{err:#}"));
                }
                crate::otel::add("muse_requests_total", 1.0);
                crate::otel::add("muse_failed_requests_total", if res.is_ok() { 0.0 } else { 1.0 });
                crate::otel::end("chat", res.is_ok(), at, &[
                    ("muse_context_tokens", self.e.n_past as f64),
                    ("muse_rows_live", self.e.rows() as f64),
                    ("muse_paged_chunks", self.e.page.chunks.len() as f64),
                    ("muse_paged_bytes", self.e.page_bytes() as f64),
                    ("muse_snapshots", self.cache.snaps.len() as f64),
                    ("muse_request_seconds", t0.elapsed().as_secs_f64()),
                ]);
                if let Err(err) = &res {
                    // nothing was sent yet unless the stream had started or the answer was already an
                    // error; then this lands as trailing text
                    let _ = respond(s, "400 Bad Request", &json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                }
                res
            }
            _ => respond(s, "404 Not Found", &json!({"error": {"message": format!("no route {method} {path}")}})),
        }
    }
}

pub fn run(e: &mut gpu::GpuEngine, tk: &tok::Tokenizer, a: &Args) -> Result<()> {
    let port = a.serve.unwrap();
    let l = TcpListener::bind(("127.0.0.1", port)).with_context(|| format!("cannot listen on 127.0.0.1:{port}"))?;
    // MUSE_SERVE_LOG=DIR keeps every request body and the model's raw output there
    let log_dir = std::env::var("MUSE_SERVE_LOG").ok().filter(|d| !d.is_empty());
    if let Some(d) = &log_dir {
        std::fs::create_dir_all(d)?;
    }
    eprintln!("[serve] http://127.0.0.1:{port}/v1/chat/completions (model \"{MODEL_NAME}\", context {} tokens)", a.ctx);
    let persist = a.persist.clone().map(|d| (d, format!("{} ({} bytes), drafter {}", a.model, std::fs::metadata(&a.model).map_or(0, |m| m.len()), e.has_drafter())));
    let slots: Vec<Slot> = persist.iter().flat_map(|(d, _)| (0..persist_slots()).map(move |k| Slot::peek(if k == 0 { d.clone() } else { format!("{d}/slot-{k}") }))).collect();
    let mut srv = Server { e, tk, base: a, cache: Cache::default(), pages: PageIndex::default(), log_dir, last: Value::Null, persist, slots, cur: 0, tick: 0 };
    if let Some((dir, ident)) = &srv.persist {
        let t0 = Instant::now();
        match srv.e.persist_load(dir, ident, &mut srv.cache.spare) {
            Ok(Some(snaps)) => {
                eprintln!("[state] conversation of {} tokens taken up from {dir} in {:.2}s ({} snapshots)", snaps.last().map_or(0, |x| x.0.len()), t0.elapsed().as_secs_f64(), snaps.len());
                srv.cache.snaps.extend(snaps);
            }
            Ok(None) => eprintln!("[state] the conversation will be kept in {dir}"),
            Err(err) => {
                eprintln!("[state] {dir} could not be loaded ({err:#}); starting empty");
                srv.e.truncate(0);
            }
        }
    }
    if crate::otel::init() {
        eprintln!("[otel] traces and metrics go to {}", std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT").unwrap_or_default());
    }
    // every address has its own accepting thread; the requests are still served one at a time
    let (tx, rx) = std::sync::mpsc::channel();
    let mut ls = vec![l];
    for addr in &a.bind {
        ls.push(TcpListener::bind((addr.as_str(), port)).with_context(|| format!("cannot listen on {addr}:{port}"))?);
        eprintln!("[serve] also listening on {addr}:{port}");
    }
    for l in ls {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                if tx.send(s).is_err() {
                    break;
                }
            }
        });
    }
    for (n, mut s) in rx.into_iter().enumerate() {
        if let Err(err) = srv.handle(&mut s, n) {
            eprintln!("[serve] {err:#}");
        }
    }
    Ok(())
}

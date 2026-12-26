//! Traces and metrics over OTLP/HTTP as JSON, without a dependency: one trace per request (spans for
//! reading, writing, paging, system message swap) and a few gauges and sums. On when
//! `OTEL_EXPORTER_OTLP_ENDPOINT` is set (plain http only, e.g. http://127.0.0.1:5080/api/default for
//! OpenObserve); `OTEL_EXPORTER_OTLP_HEADERS` (k=v,k=v with %20 for spaces) carries the authorization.
//! Everything is sent from its own thread: a collector that is slow or gone never holds a request up.
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct Span {
    name: &'static str,
    id: u64,
    start: u128,
    end: u128,
    attrs: Value,
}
#[derive(Default)]
struct State {
    tx: Option<mpsc::Sender<(&'static str, String)>>,
    trace: u128,
    root: u64,
    t0: u128,
    spans: Vec<Span>,
    seed: u64,
    sums: Vec<(&'static str, f64)>,
    up: u128,
}
fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State::default()))
}
fn now() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos())
}
fn rnd(s: &mut State) -> u64 {
    // xorshift, seeded by the clock: ids only have to differ
    s.seed ^= s.seed << 13;
    s.seed ^= s.seed >> 7;
    s.seed ^= s.seed << 17;
    s.seed
}
fn attrs(v: &Value) -> Value {
    let one = |x: &Value| match x {
        Value::Bool(b) => json!({"boolValue": b}),
        Value::Number(n) if n.is_i64() || n.is_u64() => json!({"intValue": n.to_string()}),
        Value::Number(n) => json!({"doubleValue": n.as_f64()}),
        Value::String(s) => json!({"stringValue": s}),
        other => json!({"stringValue": other.to_string()}),
    };
    Value::Array(v.as_object().map(|o| o.iter().map(|(k, x)| json!({"key": k, "value": one(x)})).collect()).unwrap_or_default())
}
fn resource() -> Value {
    json!({"attributes": [{"key": "service.name", "value": {"stringValue": "muse-rs"}}]})
}

fn post(base: &str, headers: &[(String, String)], path: &str, body: &str) -> Result<(), String> {
    let rest = base.strip_prefix("http://").ok_or("only http:// endpoints are supported")?;
    let (host, prefix) = rest.split_once('/').map_or((rest, String::new()), |(h, p)| (h, format!("/{}", p.trim_end_matches('/'))));
    let addr = std::net::ToSocketAddrs::to_socket_addrs(&if host.contains(':') { host.to_string() } else { format!("{host}:80") }).map_err(|e| e.to_string())?.next().ok_or("no address")?;
    let mut s = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(2)).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok();
    s.set_write_timeout(Some(Duration::from_secs(5))).ok();
    let mut req = format!("POST {prefix}{path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n", body.len());
    for (k, v) in headers {
        req += &format!("{k}: {v}\r\n");
    }
    s.write_all((req + "\r\n").as_bytes()).and_then(|_| s.write_all(body.as_bytes())).map_err(|e| e.to_string())?;
    let mut answer = [0u8; 64];
    let n = s.read(&mut answer).map_err(|e| e.to_string())?;
    let line = String::from_utf8_lossy(&answer[..n]);
    match line.split(' ').nth(1) {
        Some(code) if code.starts_with('2') => Ok(()),
        _ => Err(format!("answer {:?}", line.lines().next().unwrap_or(""))),
    }
}

/// Start the sender when an endpoint is configured. true: on.
pub fn init() -> bool {
    let Ok(base) = std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT") else { return false };
    let headers: Vec<(String, String)> = std::env::var("OTEL_EXPORTER_OTLP_HEADERS").unwrap_or_default().split(',').filter_map(|h| h.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().replace("%20", " "))).collect();
    let (tx, rx) = mpsc::channel::<(&'static str, String)>();
    std::thread::spawn(move || {
        let mut told = false;
        for (path, body) in rx {
            match post(&base, &headers, path, &body) {
                Ok(()) => told = false,
                // once per outage, not once per request
                Err(e) if !told => {
                    eprintln!("[otel] {path} not delivered to {base}: {e}");
                    told = true;
                }
                Err(_) => {}
            }
        }
    });
    let mut s = state().lock().unwrap();
    (s.tx, s.seed, s.up) = (Some(tx), now() as u64 | 1, now());
    true
}

/// A request starts: what follows until `end` is its trace.
pub fn begin() {
    let mut s = state().lock().unwrap();
    if s.tx.is_none() {
        return;
    }
    s.trace = ((rnd(&mut s) as u128) << 64) | rnd(&mut s) as u128;
    s.root = rnd(&mut s);
    s.t0 = now();
    s.spans.clear();
}

/// A step of the current request that began at `t` and ends now.
pub fn span(name: &'static str, t: Instant, a: Value) {
    let mut s = state().lock().unwrap();
    if s.tx.is_none() || s.trace == 0 {
        return;
    }
    let (end, id) = (now(), rnd(&mut s));
    s.spans.push(Span { name, id, start: end.saturating_sub(t.elapsed().as_nanos()), end, attrs: a });
}

/// Add to a sum that lives as long as the server (reported with the next `end`).
pub fn add(name: &'static str, x: f64) {
    let mut s = state().lock().unwrap();
    if s.tx.is_none() {
        return;
    }
    match s.sums.iter_mut().find(|y| y.0 == name) {
        Some(y) => y.1 += x,
        None => s.sums.push((name, x)),
    }
}

/// The request is over: send its trace, the sums, and `gauges` (values as they are now).
pub fn end(name: &str, ok: bool, a: Value, gauges: &[(&str, f64)]) {
    let mut s = state().lock().unwrap();
    let Some(tx) = s.tx.clone() else { return };
    if s.trace == 0 {
        return;
    }
    let (trace, root, t1) = (format!("{:032x}", s.trace), format!("{:016x}", s.root), now());
    let mut spans = vec![json!({"traceId": trace, "spanId": root, "name": name, "kind": 2, "startTimeUnixNano": s.t0.to_string(), "endTimeUnixNano": t1.to_string(),
        "attributes": attrs(&a), "status": {"code": if ok { 1 } else { 2 }}})];
    for x in s.spans.drain(..) {
        spans.push(json!({"traceId": trace, "spanId": format!("{:016x}", x.id), "parentSpanId": root, "name": x.name, "kind": 1,
            "startTimeUnixNano": x.start.to_string(), "endTimeUnixNano": x.end.to_string(), "attributes": attrs(&x.attrs)}));
    }
    s.trace = 0;
    let _ = tx.send(("/v1/traces", json!({"resourceSpans": [{"resource": resource(), "scopeSpans": [{"scope": {"name": "muse"}, "spans": spans}]}]}).to_string()));
    let mut metrics: Vec<Value> = gauges.iter().filter(|g| g.1.is_finite()).map(|(k, v)| json!({"name": k, "gauge": {"dataPoints": [{"timeUnixNano": t1.to_string(), "asDouble": v}]}})).collect();
    for (k, v) in &s.sums {
        metrics.push(json!({"name": k, "sum": {"aggregationTemporality": 2, "isMonotonic": true,
            "dataPoints": [{"startTimeUnixNano": s.up.to_string(), "timeUnixNano": t1.to_string(), "asDouble": v}]}}));
    }
    let _ = tx.send(("/v1/metrics", json!({"resourceMetrics": [{"resource": resource(), "scopeMetrics": [{"scope": {"name": "muse"}, "metrics": metrics}]}]}).to_string()));
}

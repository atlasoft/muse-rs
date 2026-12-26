#[path = "../src/gguf.rs"]
mod gguf;
fn main() {
    let g = gguf::Gguf::open(&std::env::args().nth(1).unwrap()).unwrap();
    let mut ks: Vec<_> = g.kv.iter().collect();
    ks.sort_by(|a, b| a.0.cmp(b.0));
    for (k, v) in ks {
        let s = format!("{:?}", v);
        println!("KV {k} = {}", &s[..s.len().min(200)]);
    }
    let mut ts: Vec<_> = g.tensors.iter().collect();
    ts.sort_by(|a, b| a.0.cmp(b.0));
    for (n, t) in ts {
        if !n.starts_with("blk.") || n.starts_with("blk.0.") || n.starts_with("blk.3.") {
            println!("T {n} {:?} ty {}", t.dims, t.ty);
        }
    }
}

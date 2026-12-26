#[path = "../src/gguf.rs"]
mod gguf;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = gguf::Gguf::open(&a[1]).unwrap();
    println!("{}", g.s(&a[2]).unwrap());
}

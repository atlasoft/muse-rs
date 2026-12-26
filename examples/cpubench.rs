//! How fast could the drafter's matrix work run on this CPU? A lower bound: one FFN-sized Q4_K matrix
//! (19968 x 6656) applied to 16 int8 inputs, per-row nibble unpack + integer dot products, all cores.
//! Scales and mins are left out, so the real thing would be somewhat slower.
#[path = "../src/gguf.rs"]
#[allow(dead_code)]
mod gguf;
use rayon::prelude::*;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("drafter gguf");
    let g = gguf::Gguf::open(&path)?;
    let b = g.bytes("blk.0.ffn_up.weight")?;
    let (rows, cols, nb) = (19968usize, 6656usize, 16usize);
    let rb = cols / 256 * 144;
    let x: Vec<i8> = (0..nb * cols).map(|i| ((i * 2654435761usize) >> 7) as i8).collect();
    let mut best = f64::MAX;
    let mut sink = 0i64;
    for _ in 0..5 {
        let t = Instant::now();
        let y: Vec<[i32; 16]> = (0..rows)
            .into_par_iter()
            .map_init(
                || vec![0i8; cols],
                |w, r| {
                    for (bi, blk) in b[r * rb..(r + 1) * rb].chunks_exact(144).enumerate() {
                        let qs = &blk[16..144];
                        let o = &mut w[bi * 256..(bi + 1) * 256];
                        for c in 0..4 {
                            for l in 0..32 {
                                let q = qs[c * 32 + l];
                                o[c * 64 + l] = (q & 15) as i8;
                                o[c * 64 + 32 + l] = (q >> 4) as i8;
                            }
                        }
                    }
                    let mut out = [0i32; 16];
                    for (k, o) in out.iter_mut().enumerate() {
                        let xr = &x[k * cols..(k + 1) * cols];
                        *o = w.iter().zip(xr).map(|(a, b)| *a as i32 * *b as i32).sum();
                    }
                    out
                },
            )
            .collect();
        best = best.min(t.elapsed().as_secs_f64());
        sink += y[17][3] as i64;
    }
    let weights = (rows * cols) as f64;
    // drafter block pass: 5 x (q|k|v 6144 + out 6656 rows x 6656, up/gate/down 3 x 19968 x 6656) + the output head
    let layer = (6144.0 + 6656.0) * 6656.0 + 3.0 * weights;
    let head = 202048.0 * 6656.0;
    println!("{} threads; one 19968x6656 matrix x 16 inputs: {:.1} ms ({:.1} G weight-input products/s) [{sink}]", rayon::current_num_threads(), best * 1e3, weights * 16.0 / best / 1e9);
    println!("drafter block (5 layers): {:.0} ms; output head for 16 positions: {:.0} ms", 5.0 * layer / weights * best * 1e3, head / weights * best * 1e3);
    Ok(())
}

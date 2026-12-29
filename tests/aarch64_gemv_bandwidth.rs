//! Apple M5 / `aarch64` GEMV memory-bandwidth microbenchmark (`#258`).
//!
//! Run with:
//! `cargo test --release -p jero-kernels-rvv --test aarch64_gemv_bandwidth -- --ignored --nocapture`

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::missing_panics_doc,
    clippy::similar_names
)]
mod bench {
    use std::hint::black_box;
    use std::time::Instant;

    use jero_core::{QuantType, TensorView};
    use jero_kernels_rvv::quant::{vec_dot_bf16, vec_dot_f16};
    use jero_kernels_rvv::quant_q8::{
        BlockQ8_0, BlockQ8K, gemv_prequant_group_q8_0, gemv_prequant_group_q8k, quantize_row_q8_0,
        quantize_row_q8_k,
    };

    const STREAM_BYTES: usize = 64 * 1024 * 1024;
    const ITERS: usize = 20;

    fn make_raw_bytes(len: usize, quant: QuantType) -> Vec<u8> {
        let mut out = vec![0_u8; len];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for b in &mut out {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = (state & 0xFF) as u8;
        }
        // Keep FP16/BF16 scale fields finite and non-zero so fast-skip branches never fire.
        let one_f16 = 0x3800_u16.to_le_bytes(); // 0.5
        let tiny_f16 = 0x2400_u16.to_le_bytes(); // 0.015625
        let blk_bytes = quant.block_bytes();
        match quant {
            QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q5_0 => {
                for blk in out.chunks_exact_mut(blk_bytes) {
                    blk[0..2].copy_from_slice(&one_f16);
                }
            }
            QuantType::Q4_K_M | QuantType::Q5_K => {
                for blk in out.chunks_exact_mut(blk_bytes) {
                    blk[0..2].copy_from_slice(&one_f16);
                    blk[2..4].copy_from_slice(&tiny_f16);
                }
            }
            QuantType::Q6_K => {
                for blk in out.chunks_exact_mut(blk_bytes) {
                    blk[blk_bytes - 2..blk_bytes].copy_from_slice(&one_f16);
                }
            }
            QuantType::TQ2_0 => {
                for blk in out.chunks_exact_mut(blk_bytes) {
                    blk[blk_bytes - 2..blk_bytes].copy_from_slice(&one_f16);
                    for q in &mut blk[..blk_bytes - 2] {
                        // Valid ternary packed digits in {0,1,2}.
                        *q &= 0xAA;
                    }
                }
            }
            QuantType::F16 => {
                for elem in out.chunks_exact_mut(2) {
                    elem.copy_from_slice(&tiny_f16);
                }
            }
            QuantType::BF16 => {
                let bf = 0x3C00_u16.to_le_bytes(); // 1.0 in bf16
                for elem in out.chunks_exact_mut(2) {
                    elem.copy_from_slice(&bf);
                }
            }
            _ => {}
        }
        out
    }

    fn measure_stream_read_gbps() -> f64 {
        use rayon::prelude::*;
        let n_u64 = STREAM_BYTES / 8;
        let buf = vec![0x0102_0304_0506_0708_u64; n_u64];
        let threads = rayon::current_num_threads().max(1);
        let chunk = (n_u64 / (threads * 4)).max(4096);
        // Warmup
        let _: u64 = buf
            .par_chunks(chunk)
            .map(|c| {
                let mut a0 = 0_u64;
                let mut a1 = 0_u64;
                let mut a2 = 0_u64;
                let mut a3 = 0_u64;
                for ch in c.chunks_exact(4) {
                    a0 = a0.wrapping_add(ch[0]);
                    a1 = a1.wrapping_add(ch[1]);
                    a2 = a2.wrapping_add(ch[2]);
                    a3 = a3.wrapping_add(ch[3]);
                }
                black_box(a0 ^ a1 ^ a2 ^ a3)
            })
            .sum();

        let mut samples = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            let s: u64 = buf
                .par_chunks(chunk)
                .map(|c| {
                    let mut a0 = 0_u64;
                    let mut a1 = 0_u64;
                    let mut a2 = 0_u64;
                    let mut a3 = 0_u64;
                    for ch in c.chunks_exact(4) {
                        a0 = a0.wrapping_add(ch[0]);
                        a1 = a1.wrapping_add(ch[1]);
                        a2 = a2.wrapping_add(ch[2]);
                        a3 = a3.wrapping_add(ch[3]);
                    }
                    a0 ^ a1 ^ a2 ^ a3
                })
                .sum();
            let dt = t0.elapsed().as_secs_f64();
            black_box(s);
            samples.push((STREAM_BYTES as f64 / 1e9) / dt);
        }
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }

    fn bench_quant(quant: QuantType, rows: usize, cols: usize, roofline_gbps: f64) {
        let blk_elems = quant.block_elements();
        let blk_bytes = quant.block_bytes();
        let stride_bytes = (cols / blk_elems) * blk_bytes;
        let total_bytes = rows * stride_bytes;
        let raw = make_raw_bytes(total_bytes, quant);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let mut out = vec![0.0_f32; rows];
        let mut samples = Vec::with_capacity(ITERS);

        match quant {
            QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q5_0 => {
                let mut xq = vec![BlockQ8_0::ZERO; cols / 32];
                quantize_row_q8_0(&x, &mut xq).expect("quantize q8_0");
                for _ in 0..3 {
                    let mut specs = [(&mut out[..], &raw[..], rows)];
                    gemv_prequant_group_q8_0(&mut specs, quant, &xq).expect("gemv q8_0");
                }
                for _ in 0..ITERS {
                    let t0 = Instant::now();
                    let mut specs = [(&mut out[..], &raw[..], rows)];
                    gemv_prequant_group_q8_0(&mut specs, quant, &xq).expect("gemv q8_0");
                    let dt = t0.elapsed().as_secs_f64();
                    black_box(&out);
                    samples.push((total_bytes as f64 / 1e9) / dt);
                }
            }
            QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K | QuantType::TQ2_0 => {
                let mut xq = vec![BlockQ8K::ZERO; cols / 256];
                quantize_row_q8_k(&x, &mut xq).expect("quantize q8k");
                for _ in 0..3 {
                    let mut specs = [(&mut out[..], &raw[..], rows, quant)];
                    gemv_prequant_group_q8k(&mut specs, &xq).expect("gemv q8k");
                }
                for _ in 0..ITERS {
                    let t0 = Instant::now();
                    let mut specs = [(&mut out[..], &raw[..], rows, quant)];
                    gemv_prequant_group_q8k(&mut specs, &xq).expect("gemv q8k");
                    let dt = t0.elapsed().as_secs_f64();
                    black_box(&out);
                    samples.push((total_bytes as f64 / 1e9) / dt);
                }
            }
            QuantType::F16 => {
                let shape = [rows, cols];
                let view =
                    TensorView::from_bytes("w_f16", quant, &shape, 0, &raw).expect("f16 view");
                for _ in 0..3 {
                    vec_dot_f16(&mut out, &view, &x).expect("vec_dot_f16");
                }
                for _ in 0..ITERS {
                    let t0 = Instant::now();
                    vec_dot_f16(&mut out, &view, &x).expect("vec_dot_f16");
                    let dt = t0.elapsed().as_secs_f64();
                    black_box(&out);
                    samples.push((total_bytes as f64 / 1e9) / dt);
                }
            }
            QuantType::BF16 => {
                let shape = [rows, cols];
                let view =
                    TensorView::from_bytes("w_bf16", quant, &shape, 0, &raw).expect("bf16 view");
                for _ in 0..3 {
                    vec_dot_bf16(&mut out, &view, &x).expect("vec_dot_bf16");
                }
                for _ in 0..ITERS {
                    let t0 = Instant::now();
                    vec_dot_bf16(&mut out, &view, &x).expect("vec_dot_bf16");
                    let dt = t0.elapsed().as_secs_f64();
                    black_box(&out);
                    samples.push((total_bytes as f64 / 1e9) / dt);
                }
            }
            _ => return,
        }
        samples.sort_by(f64::total_cmp);
        let p50 = samples[samples.len() / 2];
        let pct = (p50 / roofline_gbps) * 100.0;
        let mb = total_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "{quant:?}  {rows:>6}x{cols:<5}  {mb:6.1} MiB  {p50:7.1} GB/s  ({pct:5.1}% of roofline)"
        );
    }

    #[test]
    #[ignore = "bandwidth microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_aarch64_gemv_bandwidth() {
        let caps = jero_kernels_rvv::aarch64_m5::probe_aarch64_capabilities();
        let threads = rayon::current_num_threads();
        println!("caps: {caps:?} | rayon_threads={threads}");
        let roofline = measure_stream_read_gbps();
        println!("stream_read_64MiB_p50: {roofline:.1} GB/s");
        // Sweep across realistic LLM projection shapes (including L2-exceeding sizes).
        let shapes = [(4096, 2560), (7168, 2560), (14336, 4096), (131_072, 2560)];
        for (rows, cols) in shapes {
            for quant in [
                QuantType::Q4_0,
                QuantType::Q4_K_M,
                QuantType::Q5_K,
                QuantType::Q6_K,
                QuantType::Q8_0,
                QuantType::TQ2_0,
                QuantType::F16,
                QuantType::BF16,
            ] {
                if quant == QuantType::F16 && rows == 131_072 {
                    continue;
                }
                if quant == QuantType::BF16 && rows == 4096 {
                    continue;
                }
                // Run via Rayon pool context so macos_spin_team activates identically to engine decode.
                rayon::join(|| bench_quant(quant, rows, cols, roofline), || {});
            }
        }
    }
}

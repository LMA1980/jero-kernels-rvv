#![allow(
    missing_docs,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names
)]

use jero_core::{QuantType, TensorView};
use jero_kernels_rvv::{
    BlockQ8_0, BlockQ8K, Q4_K_M_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
    QuantizedInputQ8_0, QuantizedInputQ8K, RepackedWeight, RopeType, TQ1_0_BLOCK_BYTES, TQ1_LUT,
    TQ2_0_BLOCK_BYTES, apply_rope_with_cos_sin, compute_rope_cos_sin, dequantize_tensor_row,
    dot_product_f32_scalar, dot_product_f32_vla_stripmined, f16_to_f32_finite,
    f16_to_f32_finite_fast, gemm_repacked_f32, gemm_repacked_vla_sim, matmul_f32_rows_parallel,
    matmul_quant_parallel, matvec_prequant_i2_s, matvec_prequant_q4_0, matvec_prequant_q4_k,
    matvec_prequant_q5_0, matvec_prequant_q5_k, matvec_prequant_q6_k, matvec_prequant_q8_0,
    matvec_prequant_tq1_0, matvec_prequant_tq2_0, quantize_row_f32_to_q8_32,
    quantize_row_f32_to_q8_32_scalar, quantize_row_q8_0_f32, quantize_row_q8_k,
    rmsnorm_unit_offset, rmsnorm_unit_offset_scalar, should_use_ime_for_batch,
    unpack_tq1_0_block_i8, vec_dot_bf16, vec_dot_bf16_scalar, vec_dot_f16, vec_dot_f16_scalar,
    vec_dot_i2_s,
};

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn assert_tight_parity(got: &[f32], expected: &[f32], max_abs_tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let max_diff = got
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let sim = cosine_similarity(got, expected);
    assert!(
        sim >= 0.99999,
        "{label}: cosine {sim:.8} < 0.99999 (max_abs_diff={max_diff})"
    );
    for (idx, (&a, &b)) in got.iter().zip(expected).enumerate() {
        let diff = (a - b).abs();
        let tol = max_abs_tol.max(5e-6_f32 * b.abs());
        assert!(
            diff <= tol,
            "{label}: diff {diff} > {tol} at [{idx}] (got={a}, expected={b}, max_abs_diff={max_diff}, cos={sim:.8})"
        );
    }
}

fn build_synthetic_quant_tensor(quant: QuantType, rows: usize, cols: usize) -> Vec<u8> {
    let block_elems = quant.block_elements();
    assert_eq!(cols % block_elems, 0);
    let blocks_per_row = cols / block_elems;
    let payload_bytes = rows * blocks_per_row * quant.block_bytes();
    let mut raw = vec![0_u8; payload_bytes + quant.scale_trailer_bytes()];

    match quant {
        QuantType::F32 => {
            for r in 0..rows {
                for c in 0..cols {
                    let v = (((r * 31 + c * 17) % 53) as f32 - 26.0) * 0.03125;
                    let off = (r * cols + c) * 4;
                    raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        QuantType::F16 | QuantType::BF16 => {
            for r in 0..rows {
                for c in 0..cols {
                    let sign = if (r + c) % 3 == 0 { 0x8000_u16 } else { 0 };
                    let bits = if quant == QuantType::F16 {
                        sign | (0x3400_u16 + (((r * 13 + c * 7) % 128) as u16) * 4)
                    } else {
                        sign | (0x3E40_u16 + ((r * 11 + c * 5) % 96) as u16)
                    };
                    let off = (r * cols + c) * 2;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        QuantType::Q4_0 | QuantType::Q4_1 | QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0 => {
            let bbytes = quant.block_bytes();
            for b_idx in 0..(rows * blocks_per_row) {
                let off = b_idx * bbytes;
                let d16 = 0x3000_u16 + ((b_idx * 17) % 128) as u16 * 8;
                raw[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                for (k, slot) in raw[off + 2..off + bbytes].iter_mut().enumerate() {
                    *slot = ((b_idx * 29 + k * 13 + 7) % 241) as u8;
                }
            }
        }
        QuantType::Q4_K_M => {
            for b_idx in 0..(rows * blocks_per_row) {
                let off = b_idx * Q4_K_M_BLOCK_BYTES;
                raw[off..off + 2]
                    .copy_from_slice(&(0x3000_u16 + (b_idx % 64) as u16 * 8).to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&0x2C00_u16.to_le_bytes());
                raw[off + 4..off + 16].fill(((b_idx % 5) + 1) as u8 * 0x11);
                for (k, slot) in raw[off + 16..off + Q4_K_M_BLOCK_BYTES]
                    .iter_mut()
                    .enumerate()
                {
                    *slot = ((b_idx * 19 + k * 7) % 251) as u8;
                }
            }
        }
        QuantType::Q5_K => {
            for b_idx in 0..(rows * blocks_per_row) {
                let off = b_idx * Q5_K_BLOCK_BYTES;
                raw[off..off + 2]
                    .copy_from_slice(&(0x3000_u16 + (b_idx % 64) as u16 * 8).to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&0x2C00_u16.to_le_bytes());
                raw[off + 4..off + 16].fill(((b_idx % 4) + 1) as u8 * 0x11);
                for (k, slot) in raw[off + 16..off + Q5_K_BLOCK_BYTES].iter_mut().enumerate() {
                    *slot = ((b_idx * 23 + k * 11) % 251) as u8;
                }
            }
        }
        QuantType::Q6_K => {
            for b_idx in 0..(rows * blocks_per_row) {
                let off = b_idx * Q6_K_BLOCK_BYTES;
                raw[off + 208..off + 210]
                    .copy_from_slice(&(0x3000_u16 + (b_idx % 64) as u16 * 8).to_le_bytes());
                raw[off + 192..off + 208].fill(((b_idx % 7) + 1) as u8);
                for (k, slot) in raw[off..off + 192].iter_mut().enumerate() {
                    *slot = ((b_idx * 17 + k * 5) % 251) as u8;
                }
            }
        }
        QuantType::TQ1_0 => {
            for b_idx in 0..(rows * blocks_per_row) {
                let off = b_idx * TQ1_0_BLOCK_BYTES;
                for (k, slot) in raw[off..off + 52].iter_mut().enumerate() {
                    *slot = ((b_idx * 37 + k * 19) % 256) as u8;
                }
                raw[off + 52..off + 54]
                    .copy_from_slice(&(0x3400_u16 + (b_idx % 32) as u16 * 8).to_le_bytes());
            }
        }
        QuantType::TQ2_0 => {
            for b_idx in 0..(rows * blocks_per_row) {
                let off = b_idx * TQ2_0_BLOCK_BYTES;
                for (k, slot) in raw[off..off + 64].iter_mut().enumerate() {
                    *slot = ((b_idx * 41 + k * 13) % 255) as u8;
                }
                raw[off + 64..off + 66]
                    .copy_from_slice(&(0x3400_u16 + (b_idx % 32) as u16 * 8).to_le_bytes());
            }
        }
        QuantType::I2_S => {
            for (k, slot) in raw[..payload_bytes].iter_mut().enumerate() {
                *slot = ((k * 37 + 11) % 255) as u8;
            }
            raw[payload_bytes..payload_bytes + 4].copy_from_slice(&0.25_f32.to_le_bytes());
        }
        _ => panic!("unsupported quant in helper: {quant:?}"),
    }

    raw
}

#[test]
fn test_stage1_vla_stripmined_multiblock_alignment_and_rmsnorm_rope() {
    let lengths = [
        1_usize, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
    ];
    for len in lengths {
        let a: Vec<f32> = (0..len)
            .map(|i| (((i * 29 + 5) % 43) as f32 - 21.0) * 0.0625)
            .collect();
        let b: Vec<f32> = (0..len)
            .map(|i| (((i * 17 + 11) % 37) as f32 - 18.0) * 0.03125)
            .collect();
        let scalar = dot_product_f32_scalar(&a, &b);
        let sim_256 = dot_product_f32_vla_stripmined(&a, &b, 256);
        let sim_1024 = dot_product_f32_vla_stripmined(&a, &b, 1024);
        assert!(
            (scalar - sim_256).abs() <= 1e-6 && (scalar - sim_1024).abs() <= 1e-6,
            "len={len}: scalar={scalar}, sim_256={sim_256}, sim_1024={sim_1024}"
        );
    }

    // RMSNorm unit-offset numerical stability on unaligned length 129
    let x: Vec<f32> = (0..129)
        .map(|i| (((i * 13 + 1) % 29) as f32 - 14.0) * 0.0625)
        .collect();
    let w: Vec<f32> = (0..129).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let mut out_scalar = vec![0.0_f32; 129];
    let mut out_dispatch = vec![0.0_f32; 129];
    rmsnorm_unit_offset_scalar(&mut out_scalar, &x, &w, 1e-6).unwrap();
    rmsnorm_unit_offset(&mut out_dispatch, &x, &w, 1e-6).unwrap();
    assert_tight_parity(&out_dispatch, &out_scalar, 1e-6, "rmsnorm_unit_offset");

    // RoPE cos/sin + application stability
    let mut cos = [0.0_f32; 32];
    let mut sin = [0.0_f32; 32];
    compute_rope_cos_sin(17, 10_000.0, 1.0, None, &mut cos, &mut sin).unwrap();
    let mut rope_x: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.03125).collect();
    let orig_norm: f32 = rope_x.iter().map(|&v| v * v).sum();
    apply_rope_with_cos_sin(&mut rope_x, 2, 64, 64, RopeType::NeoX, &cos, &sin).unwrap();
    let rot_norm: f32 = rope_x.iter().map(|&v| v * v).sum();
    assert!((orig_norm - rot_norm).abs() <= 1e-4, "RoPE norm drift");
}

#[test]
fn test_stage1_repacked_vla_sim_256_vs_1024_and_m1_off_ime() {
    let rows = 11_usize;
    let cols = 256_usize;
    let shape = [rows, cols];
    let raw_q4k = build_synthetic_quant_tensor(QuantType::Q4_K_M, rows, cols);
    let tv_q4k = TensorView::from_bytes("q4k", QuantType::Q4_K_M, &shape, 0, &raw_q4k).unwrap();
    let repacked = RepackedWeight::repack(&tv_q4k).unwrap();

    for m in [1_usize, 3, 4, 9] {
        let inputs: Vec<f32> = (0..m * cols)
            .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.0625)
            .collect();
        let mut out_256 = vec![0.0_f32; m * rows];
        let mut out_1024 = vec![0.0_f32; m * rows];
        let mut out_live = vec![0.0_f32; m * rows];
        let act = jero_kernels_rvv::QuantizedActQ8::quantize(&inputs, m, cols).unwrap();
        gemm_repacked_vla_sim(&mut out_256, &repacked, &act, 256).unwrap();
        gemm_repacked_vla_sim(&mut out_1024, &repacked, &act, 1024).unwrap();
        gemm_repacked_f32(&mut out_live, &repacked, &inputs, m).unwrap();
        assert_tight_parity(&out_256, &out_1024, 1e-6, "repacked vla_sim 256 vs 1024");
        assert_tight_parity(&out_live, &out_256, 1e-4, "repacked live vs vla_sim");
    }

    assert!(!should_use_ime_for_batch(1));
    assert!(!should_use_ime_for_batch(2));
    assert!(!should_use_ime_for_batch(3));

    // Verify q8_32 tie-rounding parity between dispatch and scalar.
    let mut blk_in = [0.0_f32; 32];
    for (i, slot) in blk_in.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        *slot = sign * (0.5_f32 + (i % 9) as f32);
    }
    let mut d_a = [0.0_f32; 1];
    let mut q_a = [0_i8; 32];
    let mut s_a = [0.0_f32; 1];
    let mut d_b = [0.0_f32; 1];
    let mut q_b = [0_i8; 32];
    let mut s_b = [0.0_f32; 1];
    quantize_row_f32_to_q8_32(&blk_in, &mut q_a, &mut d_a, &mut s_a).unwrap();
    quantize_row_f32_to_q8_32_scalar(&blk_in, &mut q_b, &mut d_b, &mut s_b).unwrap();
    assert_eq!(q_a, q_b);
    assert_eq!(d_a, d_b);
}

#[test]
fn test_stage2_large_parallel_prequant_gemv_and_half_i2s() {
    let rows = 131_usize; // Exceeds PARALLEL_MIN_ROWS=64 and exercises 4-row & tail chunks
    let cols = 256_usize;
    let shape = [rows, cols];
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 23 + 7) % 41) as f32 - 20.0) * 0.05)
        .collect();

    let q8k = QuantizedInputQ8K::from_f32(&x).unwrap();
    let q8_0 = QuantizedInputQ8_0::from_f32(&x).unwrap();
    let mut q8k_ref = vec![BlockQ8K::ZERO; 1];
    quantize_row_q8_k(&x, &mut q8k_ref).unwrap();
    assert_eq!(q8k.blocks(), &q8k_ref);
    let mut q8_0_ref = vec![BlockQ8_0::ZERO; cols / 32];
    quantize_row_q8_0_f32(&x, &mut q8_0_ref).unwrap();
    assert_eq!(q8_0.blocks(), &q8_0_ref);

    // Pre-quantized Q8K formats
    for (quant, call) in [
        (
            QuantType::Q4_K_M,
            matvec_prequant_q4_k as fn(&mut [f32], &TensorView<'_>, &QuantizedInputQ8K) -> _,
        ),
        (QuantType::Q5_K, matvec_prequant_q5_k),
        (QuantType::Q6_K, matvec_prequant_q6_k),
        (QuantType::TQ1_0, matvec_prequant_tq1_0),
        (QuantType::TQ2_0, matvec_prequant_tq2_0),
    ] {
        let raw = build_synthetic_quant_tensor(quant, rows, cols);
        let tv = TensorView::from_bytes("w", quant, &shape, 0, &raw).unwrap();
        let mut out = vec![0.0_f32; rows];
        call(&mut out, &tv, &q8k).unwrap();
        let mut row_buf = vec![0.0_f32; cols];
        let mut expected = vec![0.0_f32; rows];
        for (r, slot) in expected.iter_mut().enumerate() {
            dequantize_tensor_row(&tv, r, &mut row_buf).unwrap();
            *slot = dot_product_f32_scalar(&row_buf, &x);
        }
        let sim = cosine_similarity(&out, &expected);
        assert!(sim >= 0.999, "{quant:?} prequant cos={sim:.6} < 0.999");
    }

    // Pre-quantized Q8_0 formats
    for (quant, call) in [
        (
            QuantType::Q4_0,
            matvec_prequant_q4_0 as fn(&mut [f32], &TensorView<'_>, &QuantizedInputQ8_0) -> _,
        ),
        (QuantType::Q5_0, matvec_prequant_q5_0),
        (QuantType::Q8_0, matvec_prequant_q8_0),
        (QuantType::I2_S, matvec_prequant_i2_s),
    ] {
        let raw = build_synthetic_quant_tensor(quant, rows, cols);
        let tv = TensorView::from_bytes("w", quant, &shape, 0, &raw).unwrap();
        let mut out = vec![0.0_f32; rows];
        call(&mut out, &tv, &q8_0).unwrap();
        let mut row_buf = vec![0.0_f32; cols];
        let mut expected = vec![0.0_f32; rows];
        for (r, slot) in expected.iter_mut().enumerate() {
            dequantize_tensor_row(&tv, r, &mut row_buf).unwrap();
            *slot = dot_product_f32_scalar(&row_buf, &x);
        }
        let sim = cosine_similarity(&out, &expected);
        assert!(sim >= 0.999, "{quant:?} prequant cos={sim:.6} < 0.999");
    }

    // Fast F16 / BF16 / I2_S vector dots across rows >= 64
    let raw_f16 = build_synthetic_quant_tensor(QuantType::F16, rows, cols);
    let tv_f16 = TensorView::from_bytes("f16", QuantType::F16, &shape, 0, &raw_f16).unwrap();
    let mut out_f16 = vec![0.0_f32; rows];
    let mut ref_f16 = vec![0.0_f32; rows];
    vec_dot_f16(&mut out_f16, &tv_f16, &x).unwrap();
    vec_dot_f16_scalar(&mut ref_f16, &tv_f16, &x).unwrap();
    assert_tight_parity(&out_f16, &ref_f16, 1e-5, "vec_dot_f16 131x256");

    let raw_bf16 = build_synthetic_quant_tensor(QuantType::BF16, rows, cols);
    let tv_bf16 = TensorView::from_bytes("bf16", QuantType::BF16, &shape, 0, &raw_bf16).unwrap();
    let mut out_bf16 = vec![0.0_f32; rows];
    let mut ref_bf16 = vec![0.0_f32; rows];
    vec_dot_bf16(&mut out_bf16, &tv_bf16, &x).unwrap();
    vec_dot_bf16_scalar(&mut ref_bf16, &tv_bf16, &x).unwrap();
    assert_tight_parity(&out_bf16, &ref_bf16, 1e-5, "vec_dot_bf16 131x256");

    let raw_i2s = build_synthetic_quant_tensor(QuantType::I2_S, rows, cols);
    let tv_i2s = TensorView::from_bytes("i2s", QuantType::I2_S, &shape, 0, &raw_i2s).unwrap();
    let mut out_i2s = vec![0.0_f32; rows];
    vec_dot_i2_s(&mut out_i2s, &tv_i2s, &x).unwrap();
    let mut ref_i2s = vec![0.0_f32; rows];
    let mut row_buf = vec![0.0_f32; cols];
    for (r, slot) in ref_i2s.iter_mut().enumerate() {
        dequantize_tensor_row(&tv_i2s, r, &mut row_buf).unwrap();
        *slot = dot_product_f32_scalar(&row_buf, &x);
    }
    assert_tight_parity(&out_i2s, &ref_i2s, 1e-5, "vec_dot_i2_s 131x256");

    // Exhaustive F16 LUT + TQ1_0 LUT verification
    for bits in 0..=u16::MAX {
        assert_eq!(
            f16_to_f32_finite_fast(bits).to_bits(),
            f16_to_f32_finite(bits).to_bits()
        );
    }
    let mut blk_tq1 = [0_u8; TQ1_0_BLOCK_BYTES];
    for (i, slot) in blk_tq1[..52].iter_mut().enumerate() {
        *slot = (i * 11) as u8;
    }
    blk_tq1[52..54].copy_from_slice(&0x3C00_u16.to_le_bytes());
    let mut trits = [0_i8; 256];
    let d_tq1 = unpack_tq1_0_block_i8(&blk_tq1, &mut trits);
    assert!((d_tq1 - 1.0).abs() < 1e-6);
    for m in 0..32 {
        for n in 0..5 {
            assert_eq!(trits[n * 32 + m], TQ1_LUT[usize::from(blk_tq1[m])][n]);
        }
    }
    for m in 0..16 {
        for n in 0..5 {
            assert_eq!(
                trits[160 + n * 16 + m],
                TQ1_LUT[usize::from(blk_tq1[32 + m])][n]
            );
        }
    }
    for j in 0..4 {
        for n in 0..4 {
            assert_eq!(
                trits[240 + n * 4 + j],
                TQ1_LUT[usize::from(blk_tq1[48 + j])][n]
            );
        }
    }
}

#[test]
fn test_stage2_batched_prefill_matmul_f32_and_all_12_quant_formats() {
    // 1. matmul_f32_rows_parallel across M = 1, 3, 8, 11 with N = 69 (parallel + non-4 tail) and K = 300
    let n_f32 = 69_usize;
    let k_f32 = 300_usize;
    let weights_f32: Vec<f32> = (0..n_f32 * k_f32)
        .map(|i| (((i * 29 + 3) % 53) as f32 - 26.0) * 0.03125)
        .collect();
    for m in [1_usize, 3, 8, 11] {
        let inputs: Vec<f32> = (0..m * k_f32)
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.0625)
            .collect();
        let mut out = vec![0.0_f32; m * n_f32];
        matmul_f32_rows_parallel(&mut out, &weights_f32, &inputs, m, n_f32, k_f32).unwrap();
        let mut expected = vec![0.0_f32; m * n_f32];
        for tok in 0..m {
            for r in 0..n_f32 {
                expected[tok * n_f32 + r] = dot_product_f32_scalar(
                    &weights_f32[r * k_f32..(r + 1) * k_f32],
                    &inputs[tok * k_f32..(tok + 1) * k_f32],
                );
            }
        }
        assert_tight_parity(&out, &expected, 1e-6, &format!("matmul_f32 m={m}"));
    }

    // 2. matmul_quant_parallel across all 12 required formats, M = 1, 4, 9, N = 67
    let formats = [
        QuantType::F32,
        QuantType::F16,
        QuantType::BF16,
        QuantType::Q8_0,
        QuantType::Q4_0,
        QuantType::Q5_0,
        QuantType::Q4_K_M,
        QuantType::Q5_K,
        QuantType::Q6_K,
        QuantType::TQ1_0,
        QuantType::TQ2_0,
        QuantType::I2_S,
    ];
    let n = 67_usize;
    let k = 256_usize;
    let mat_shape = [n, k];
    for quant in formats {
        let raw = build_synthetic_quant_tensor(quant, n, k);
        let tv = TensorView::from_bytes("w_gemm", quant, &mat_shape, 0, &raw).unwrap();
        let mut decoded_rows = vec![0.0_f32; n * k];
        for r in 0..n {
            dequantize_tensor_row(&tv, r, &mut decoded_rows[r * k..(r + 1) * k]).unwrap();
        }
        for m in [1_usize, 4, 9] {
            let inputs: Vec<f32> = (0..m * k)
                .map(|i| (((i * 31 + 5) % 47) as f32 - 23.0) * 0.05)
                .collect();
            let mut out = vec![0.0_f32; m * n];
            matmul_quant_parallel(&mut out, &tv, &inputs, m).unwrap();
            let mut expected = vec![0.0_f32; m * n];
            for tok in 0..m {
                for r in 0..n {
                    expected[tok * n + r] = dot_product_f32_scalar(
                        &decoded_rows[r * k..(r + 1) * k],
                        &inputs[tok * k..(tok + 1) * k],
                    );
                }
            }
            if matches!(quant, QuantType::F32 | QuantType::F16 | QuantType::BF16) {
                assert_tight_parity(
                    &out,
                    &expected,
                    5e-4,
                    &format!("matmul_quant {quant:?} m={m}"),
                );
            } else {
                let sim = cosine_similarity(&out, &expected);
                assert!(
                    sim >= 0.999,
                    "matmul_quant {quant:?} m={m}: cosine {sim:.6} < 0.999"
                );
            }
        }
    }
}

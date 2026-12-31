//! Integration test enforcing zero heap allocations in Wave 4 GEMV, `argmax_f32`,
//! `M <= 2` repacked `1x8` GEMV, and `Mamba-2`/`RWKV-7` chunked sequence scan kernels.

#![expect(
    clippy::cast_precision_loss,
    reason = "deterministic test buffer setup outside allocation measurement windows"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use jero_core::{QuantType, ScratchWorkspace, TensorView};
use jero_kernels_rvv::{
    BaselineKernel, BlockQ8_0, BlockQ8K, Q4_0_BLOCK_BYTES, Q4_K_M_BLOCK_BYTES, Q5_0_BLOCK_BYTES,
    Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QuantizedActQ8, QuantizedActQ8View,
    RepackedWeight, TQ1_0_BLOCK_BYTES, TQ2_0_BLOCK_BYTES, VectorKernel, argmax_f32, gemm_repacked,
    gemv_multi_input_q8_0_group, gemv_prequant_group_q8_0, gemv_prequant_group_q8k, gemv_q4_0_q8_0,
    gemv_q4_0_q8_0_4x, gemv_q4_k_q8_k, gemv_q5_0_q8_0, gemv_q5_0_q8_0_4x, gemv_q5_k_q8_k,
    gemv_q6_k_q8_k, gemv_q8_0_q8_0, gemv_q8_0_q8_0_4x, gemv_repacked, gemv_repacked_rows,
    gemv_repacked_view, gemv_repacked_view_rows, gemv_swiglu_pair_q8_0, gemv_swiglu_pair_q8k,
    gemv_tq1_0_q8_k, gemv_tq2_0_q8_k, mamba2_conv1d_silu_chunk_f32, mamba2_ssd_chunk_scan_f32,
    mamba2_ssd_intra_chunk_ime_i8, quantize_row_q8_0, quantize_row_q8_0_f32,
    quantize_row_q8_0_in_scope, quantize_row_q8_0_in_scratch, quantize_row_q8_k,
    quantize_row_q8_k_in_scope, quantize_row_q8_k_in_scratch, rwkv_token_shift_lerp_sequence_f32,
    rwkv7_wkv_delta_rule_sequence_f32, vec_dot_bf16, vec_dot_f16, vec_dot_q4_0, vec_dot_q4_0_q8_0,
    vec_dot_q4_k_q8_k, vec_dot_q5_0, vec_dot_q5_0_q8_0_blocks, vec_dot_q5_k, vec_dot_q5_k_q8_k,
    vec_dot_q6_k, vec_dot_q6_k_q8_k, vec_dot_q8_0, vec_dot_q8_0_q8_0, vec_dot_tq1_0_q8_k,
    vec_dot_tq2_0_q8_k,
};

struct CountingAllocator;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOCATED_BYTES: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to `std::alloc::System` while accounting allocations on opt-in threads.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ENABLED.with(|enabled| {
            if enabled.get() {
                ALLOCATED_BYTES.with(|bytes| bytes.set(bytes.get().saturating_add(layout.size())));
            }
        });
        // SAFETY: Caller satisfies `GlobalAlloc::alloc` layout invariants; delegated to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNTING_ENABLED.with(|enabled| {
            if enabled.get() {
                ALLOCATED_BYTES.with(|bytes| bytes.set(bytes.get().saturating_add(layout.size())));
            }
        });
        // SAFETY: Caller satisfies `GlobalAlloc::alloc_zeroed` layout invariants; delegated to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller guarantees `ptr` was allocated by this allocator with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ENABLED.with(|enabled| {
            if enabled.get() && new_size > layout.size() {
                ALLOCATED_BYTES
                    .with(|bytes| bytes.set(bytes.get().saturating_add(new_size - layout.size())));
            }
        });
        // SAFETY: Caller satisfies `GlobalAlloc::realloc` invariants; delegated to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_alloc_bytes<T>(f: impl FnOnce() -> T) -> (T, usize) {
    COUNTING_ENABLED.with(|flag| flag.set(false));
    ALLOCATED_BYTES.with(|bytes| bytes.set(0));
    COUNTING_ENABLED.with(|flag| flag.set(true));
    let result = f();
    COUNTING_ENABLED.with(|flag| flag.set(false));
    (result, ALLOCATED_BYTES.with(Cell::get))
}

#[test]
fn wave4_quant_q8_gemv_argmax_and_repack_m1_perform_zero_heap_allocations() {
    let rows = 13_usize;
    let cols = 512_usize;
    let blocks_32 = cols / 32;
    let blocks_256 = cols / 256;

    let input: Vec<f32> = (0..cols)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.125)
        .collect();
    let mut q8_0 = vec![BlockQ8_0::ZERO; blocks_32];
    let mut q8_k = vec![BlockQ8K::ZERO; blocks_256];
    let mut out = vec![0.0_f32; rows];
    let mut out2 = vec![0.0_f32; 2 * rows];

    let w_q4_0 = vec![0x3C_u8; rows * blocks_32 * Q4_0_BLOCK_BYTES];
    let w_q5_0 = vec![0x3C_u8; rows * blocks_32 * Q5_0_BLOCK_BYTES];
    let w_q8_0 = vec![0x3C_u8; rows * blocks_32 * Q8_0_BLOCK_BYTES];
    let w_q4_k = vec![0x3C_u8; rows * blocks_256 * Q4_K_M_BLOCK_BYTES];
    let w_q5_k = vec![0x3C_u8; rows * blocks_256 * Q5_K_BLOCK_BYTES];
    let w_q6_k = vec![0x3C_u8; rows * blocks_256 * Q6_K_BLOCK_BYTES];
    let w_tq1 = vec![0x3C_u8; rows * blocks_256 * TQ1_0_BLOCK_BYTES];
    let w_tq2 = vec![0x3C_u8; rows * blocks_256 * TQ2_0_BLOCK_BYTES];

    let shape = [cols, rows];
    let v_q4_0 = TensorView::from_bytes("q4_0", QuantType::Q4_0, &shape, 0, &w_q4_0).unwrap();
    let v_q5_0 = TensorView::from_bytes("q5_0", QuantType::Q5_0, &shape, 0, &w_q5_0).unwrap();
    let v_q8_0 = TensorView::from_bytes("q8_0", QuantType::Q8_0, &shape, 0, &w_q8_0).unwrap();
    let v_q4_k = TensorView::from_bytes("q4_k", QuantType::Q4_K_M, &shape, 0, &w_q4_k).unwrap();
    let v_q5_k = TensorView::from_bytes("q5_k", QuantType::Q5_K, &shape, 0, &w_q5_k).unwrap();
    let v_q6_k = TensorView::from_bytes("q6_k", QuantType::Q6_K, &shape, 0, &w_q6_k).unwrap();
    let v_tq1 = TensorView::from_bytes("tq1", QuantType::TQ1_0, &shape, 0, &w_tq1).unwrap();
    let v_tq2 = TensorView::from_bytes("tq2", QuantType::TQ2_0, &shape, 0, &w_tq2).unwrap();

    let repacked = RepackedWeight::repack(&v_q4_0).expect("repack");
    let act1 = QuantizedActQ8::quantize_row(&input).expect("act1");
    let input2: Vec<f32> = input.iter().chain(input.iter()).copied().collect();
    let act2 = QuantizedActQ8::quantize(&input2, 2, cols).expect("act2");
    let logits = vec![0.5_f32; 32_000];
    let kernel = BaselineKernel::new();

    let ((), bytes) = measure_alloc_bytes(|| {
        quantize_row_q8_0(&input, &mut q8_0).expect("quantize q8_0");
        quantize_row_q8_0_f32(&input, &mut q8_0).expect("quantize q8_0_f32");
        quantize_row_q8_k(&input, &mut q8_k).expect("quantize q8_k");

        let _ = vec_dot_q4_0_q8_0(&w_q4_0[..blocks_32 * Q4_0_BLOCK_BYTES], &q8_0).unwrap();
        let _ = vec_dot_q5_0_q8_0_blocks(&w_q5_0[..blocks_32 * Q5_0_BLOCK_BYTES], &q8_0).unwrap();
        let _ = vec_dot_q8_0_q8_0(&w_q8_0[..blocks_32 * Q8_0_BLOCK_BYTES], &q8_0).unwrap();
        let _ = vec_dot_q4_k_q8_k(&w_q4_k[..blocks_256 * Q4_K_M_BLOCK_BYTES], &q8_k).unwrap();
        let _ = vec_dot_q5_k_q8_k(&w_q5_k[..blocks_256 * Q5_K_BLOCK_BYTES], &q8_k).unwrap();
        let _ = vec_dot_q6_k_q8_k(&w_q6_k[..blocks_256 * Q6_K_BLOCK_BYTES], &q8_k).unwrap();
        let _ = vec_dot_tq1_0_q8_k(&w_tq1[..blocks_256 * TQ1_0_BLOCK_BYTES], &q8_k).unwrap();
        let _ = vec_dot_tq2_0_q8_k(&w_tq2[..blocks_256 * TQ2_0_BLOCK_BYTES], &q8_k).unwrap();

        gemv_q4_0_q8_0(&mut out, &v_q4_0, &q8_0).unwrap();
        gemv_q4_0_q8_0_4x(&mut out, &v_q4_0, &q8_0).unwrap();
        gemv_q5_0_q8_0(&mut out, &v_q5_0, &q8_0).unwrap();
        gemv_q5_0_q8_0_4x(&mut out, &v_q5_0, &q8_0).unwrap();
        gemv_q8_0_q8_0(&mut out, &v_q8_0, &q8_0).unwrap();
        gemv_q8_0_q8_0_4x(&mut out, &v_q8_0, &q8_0).unwrap();
        gemv_q4_k_q8_k(&mut out, &v_q4_k, &q8_k).unwrap();
        gemv_q5_k_q8_k(&mut out, &v_q5_k, &q8_k).unwrap();
        gemv_q6_k_q8_k(&mut out, &v_q6_k, &q8_k).unwrap();
        gemv_tq1_0_q8_k(&mut out, &v_tq1, &q8_k).unwrap();
        gemv_tq2_0_q8_k(&mut out, &v_tq2, &q8_k).unwrap();

        vec_dot_q4_0(&mut out, &v_q4_0, &input).unwrap();
        vec_dot_q5_0(&mut out, &v_q5_0, &input).unwrap();
        vec_dot_q8_0(&mut out, &v_q8_0, &input).unwrap();
        kernel.vec_dot_q4_k_m(&mut out, &v_q4_k, &input).unwrap();
        vec_dot_q5_k(&mut out, &v_q5_k, &input).unwrap();
        vec_dot_q6_k(&mut out, &v_q6_k, &input).unwrap();

        gemv_repacked(&mut out, &repacked, &act1).unwrap();
        gemm_repacked(&mut out2, &repacked, &act2).unwrap();
        let _ = argmax_f32(&logits);
    });
    assert_eq!(
        bytes, 0,
        "expected 0 heap allocations in GEMV/argmax hot paths"
    );
}

#[test]
fn wave4_ssm_and_rwkv7_chunk_scans_perform_zero_heap_allocations() {
    let seq_len = 8_usize;
    let n_heads = 4_usize;
    let head_dim = 16_usize;
    let state_size = 16_usize;
    let n_groups = 2_usize;
    let d_inner = n_heads * head_dim;

    let mut conv_state = vec![0.0_f32; d_inner * 3];
    let x_seq = vec![0.25_f32; seq_len * d_inner];
    let conv_w = vec![0.5_f32; d_inner * 4];
    let mut conv_out = vec![0.0_f32; seq_len * d_inner];

    let mut ssd_state = vec![0.0_f32; n_heads * head_dim * state_size];
    let mut ssd_out = vec![0.0_f32; seq_len * d_inner];
    let dt_seq = vec![0.1_f32; seq_len * n_heads];
    let a_neg = vec![0.2_f32; n_heads];
    let b_seq = vec![0.3_f32; seq_len * n_groups * state_size];
    let c_seq = vec![0.4_f32; seq_len * n_groups * state_size];
    let mut intra_scores = vec![0.0_f32; n_groups * seq_len * seq_len];

    let mut prev_x = vec![0.1_f32; d_inner];
    let mu = vec![0.5_f32; d_inner];
    let mut lerp_out = vec![0.0_f32; seq_len * d_inner];
    let mut rwkv_state = vec![0.0_f32; n_heads * head_dim * head_dim];
    let mut rwkv_out = vec![0.0_f32; seq_len * d_inner];
    let w_dec = vec![0.9_f32; seq_len * d_inner];

    let ((), bytes) = measure_alloc_bytes(|| {
        mamba2_conv1d_silu_chunk_f32(
            &mut conv_state,
            &x_seq,
            &conv_w,
            None,
            &mut conv_out,
            seq_len,
            d_inner,
            4,
        )
        .unwrap();
        mamba2_ssd_chunk_scan_f32(
            &mut ssd_state,
            &mut ssd_out,
            &conv_out,
            &dt_seq,
            None,
            &a_neg,
            &b_seq,
            &c_seq,
            None,
            None,
            seq_len,
            n_heads,
            head_dim,
            state_size,
            n_groups,
        )
        .unwrap();
        mamba2_ssd_intra_chunk_ime_i8(
            &c_seq,
            &b_seq,
            &mut intra_scores,
            seq_len,
            n_groups,
            state_size,
        )
        .unwrap();
        rwkv_token_shift_lerp_sequence_f32(
            &mut prev_x,
            &x_seq,
            &mu,
            &mut lerp_out,
            seq_len,
            d_inner,
        )
        .unwrap();
        rwkv7_wkv_delta_rule_sequence_f32(
            &mut rwkv_state,
            &mut rwkv_out,
            &lerp_out,
            &w_dec,
            &x_seq,
            &lerp_out,
            &x_seq,
            &x_seq,
            seq_len,
            n_heads,
            head_dim,
        )
        .unwrap();
    });
    assert_eq!(
        bytes, 0,
        "expected 0 heap allocations in SSM/RWKV7 chunk kernels"
    );
}

fn build_wave4_q4_weights(rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let blocks_32 = cols / 32;
    let blocks_256 = cols / 256;

    let mut w_q4_0 = vec![0_u8; rows * blocks_32 * Q4_0_BLOCK_BYTES];
    for r in 0..rows {
        for b in 0..blocks_32 {
            let off = (r * blocks_32 + b) * Q4_0_BLOCK_BYTES;
            w_q4_0[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
            for (j, byte) in w_q4_0[off + 2..off + Q4_0_BLOCK_BYTES]
                .iter_mut()
                .enumerate()
            {
                *byte = u8::try_from(((r * 13 + b * 7 + j * 5) & 0xFF) ^ 0x5A).unwrap_or(0);
            }
        }
    }
    let mut w_q4_k = vec![0_u8; rows * blocks_256 * Q4_K_M_BLOCK_BYTES];
    for r in 0..rows {
        for sb in 0..blocks_256 {
            let off = (r * blocks_256 + sb) * Q4_K_M_BLOCK_BYTES;
            w_q4_k[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
            w_q4_k[off + 2..off + 4].copy_from_slice(&0x3400_u16.to_le_bytes());
            for (j, byte) in w_q4_k[off + 4..off + Q4_K_M_BLOCK_BYTES]
                .iter_mut()
                .enumerate()
            {
                *byte = u8::try_from((r * 11 + sb * 3 + j * 7 + 1) & 0xFF).unwrap_or(0);
            }
        }
    }
    (w_q4_0, w_q4_k)
}

#[test]
fn wave4_scratch_views_and_reusable_quantize_into_perform_zero_heap_allocations() {
    let rows = 19_usize;
    let cols = 512_usize;
    let blocks_32 = cols / 32;
    let blocks_256 = cols / 256;
    let (w_q4_0, w_q4_k) = build_wave4_q4_weights(rows, cols);

    let shape = [cols, rows];
    let v_q4_0 = TensorView::from_bytes("q4_0", QuantType::Q4_0, &shape, 0, &w_q4_0).unwrap();
    let v_q4_k = TensorView::from_bytes("q4_k", QuantType::Q4_K_M, &shape, 0, &w_q4_k).unwrap();
    let repacked_q4_0 = RepackedWeight::repack(&v_q4_0).expect("repack q4_0");
    let repacked_q4_k = RepackedWeight::repack(&v_q4_k).expect("repack q4_k");

    let input_a: Vec<f32> = (0..cols)
        .map(|i| (f32::from(u8::try_from(i % 29).unwrap_or(0)) - 14.0) * 0.125)
        .collect();
    let input_b: Vec<f32> = (0..cols)
        .map(|i| (f32::from(u8::try_from(i % 23).unwrap_or(0)) - 11.0) * 0.0625)
        .collect();

    // Warm up QuantizedActQ8 reusable container outside measurement window.
    let mut act_reusable = QuantizedActQ8::new();
    act_reusable
        .quantize_into(&input_a, 1, cols)
        .expect("warmup quantize_into");

    // Pre-allocate scratch arena with conservative budget covering view + Q8_0 + Q8_K.
    let q8_0_budget = blocks_32 * size_of::<BlockQ8_0>() + 256;
    let q8_k_budget = blocks_256 * size_of::<BlockQ8K>() + 256;
    let view_budget = QuantizedActQ8View::scratch_bytes_for_row(cols);
    let mut scratch =
        ScratchWorkspace::new(view_budget + q8_0_budget + q8_k_budget).expect("arena");

    // Compute owned reference outputs outside measurement window.
    let act_b_owned = QuantizedActQ8::quantize_row(&input_b).expect("act_b_owned");
    let mut ref_q4_0 = vec![0.0_f32; rows];
    let mut ref_q4_k = vec![0.0_f32; rows];
    let mut ref_slice = vec![0.0_f32; 7];
    gemv_repacked(&mut ref_q4_0, &repacked_q4_0, &act_b_owned).unwrap();
    gemv_repacked(&mut ref_q4_k, &repacked_q4_k, &act_b_owned).unwrap();
    gemv_repacked_rows(&mut ref_slice, &repacked_q4_k, &act_b_owned, 5..12).unwrap();

    let mut ref_q8_0 = vec![BlockQ8_0::ZERO; blocks_32];
    let mut ref_q8_k = vec![BlockQ8K::ZERO; blocks_256];
    quantize_row_q8_0(&input_b, &mut ref_q8_0).unwrap();
    quantize_row_q8_k(&input_b, &mut ref_q8_k).unwrap();

    let mut out_q4_0 = vec![0.0_f32; rows];
    let mut out_q4_k = vec![0.0_f32; rows];
    let mut out_q8_0 = vec![0.0_f32; rows];
    let mut out_q8_k = vec![0.0_f32; rows];
    let mut out_slice = vec![0.0_f32; 7];

    // Phase 1: Scoped zero-alloc decode step (`QuantizedActQ8View::quantize_row_in_scope`,
    // `quantize_row_q8_{0,k}_in_scope`, `gemv_repacked_view_rows`, `RepackedWeight::gemv_view*`,
    // and repeated `QuantizedActQ8::quantize_into` reuse).
    let ((), scope_bytes) = measure_alloc_bytes(|| {
        for iter in 0..4 {
            let x = if iter % 2 == 0 { &input_a } else { &input_b };
            act_reusable
                .quantize_into(x, 1, cols)
                .expect("reused quantize_into");
            repacked_q4_0
                .gemv_view(&mut out_q4_0, &act_reusable.as_view())
                .unwrap();

            let scope = scratch.scope();
            let view = QuantizedActQ8View::quantize_row_in_scope(x, &scope).expect("view in scope");
            gemv_repacked_view(&mut out_q4_0, &repacked_q4_0, &view).unwrap();
            repacked_q4_k.gemv_view(&mut out_q4_k, &view).unwrap();
            repacked_q4_k
                .gemv_view_rows(&mut out_slice, &view, 5..12)
                .unwrap();
            gemv_repacked_view_rows(&mut out_slice, &repacked_q4_k, &view, 5..12).unwrap();

            let q8_0 = quantize_row_q8_0_in_scope(x, &scope).expect("q8_0 in scope");
            let q8_k = quantize_row_q8_k_in_scope(x, &scope).expect("q8_k in scope");
            gemv_q4_0_q8_0_4x(&mut out_q8_0, &v_q4_0, q8_0).unwrap();
            gemv_q4_k_q8_k(&mut out_q8_k, &v_q4_k, q8_k).unwrap();
        }
    });
    assert_eq!(
        scope_bytes, 0,
        "expected 0 heap allocations across QuantizedActQ8::quantize_into and ScratchScope decode"
    );
    assert_eq!(out_q4_0, ref_q4_0);
    assert_eq!(out_q4_k, ref_q4_k);
    assert_eq!(out_slice, ref_slice);

    // Phase 2: Sequential ScratchWorkspace `in_scratch` helpers + `reset()` loop (`input_b` last).
    let ((), scratch_bytes) = measure_alloc_bytes(|| {
        for x in [&input_a, &input_b] {
            scratch.reset();
            let view = QuantizedActQ8View::quantize_row_in_scratch(x, &mut scratch)
                .expect("view in scratch");
            repacked_q4_0.gemv_view(&mut out_q4_0, &view).unwrap();
            repacked_q4_k.gemv_view(&mut out_q4_k, &view).unwrap();
            gemv_repacked_view_rows(&mut out_slice, &repacked_q4_k, &view, 5..12).unwrap();

            let q8_0 = quantize_row_q8_0_in_scratch(x, &mut scratch).expect("q8_0 in scratch");
            assert_eq!(q8_0.len(), blocks_32);
            let q8_k = quantize_row_q8_k_in_scratch(x, &mut scratch).expect("q8_k in scratch");
            assert_eq!(q8_k.len(), blocks_256);
        }
    });
    assert_eq!(
        scratch_bytes, 0,
        "expected 0 heap allocations across ScratchWorkspace::reset() decode iterations"
    );

    assert_eq!(out_q4_0, ref_q4_0);
    assert_eq!(out_q4_k, ref_q4_k);
    assert_eq!(out_slice, ref_slice);

    scratch.reset();
    let final_q8_0 = quantize_row_q8_0_in_scratch(&input_b, &mut scratch).unwrap();
    assert_eq!(final_q8_0, &ref_q8_0);
    let final_q8_k = quantize_row_q8_k_in_scratch(&input_b, &mut scratch).unwrap();
    assert_eq!(final_q8_k, &ref_q8_k);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies zero-alloc parity across all 7 grouped/half GEMV entrypoints outside and inside a Rayon pool"
)]
fn wave4_grouped_gemv_and_half_gemv_perform_zero_heap_allocations_outside_and_inside_pool() {
    use rayon::prelude::*;
    use std::sync::Barrier;

    // 64 rows x 256 cols exceeds the 64-row parallel threshold and 80 calls exceed the 63-slot
    // global `crossbeam_deque::Injector` block boundary when invoked outside a Rayon pool.
    let rows = 64_usize;
    let cols = 256_usize;
    let blocks_32 = cols / 32;
    let blocks_256 = cols / 256;
    let iters = 80_usize;

    let input: Vec<f32> = (0..cols)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.0625)
        .collect();
    let input_b: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let mut q8_0 = vec![BlockQ8_0::ZERO; blocks_32];
    let mut q8_0_b = vec![BlockQ8_0::ZERO; blocks_32];
    let mut q8_k = vec![BlockQ8K::ZERO; blocks_256];
    quantize_row_q8_0(&input, &mut q8_0).unwrap();
    quantize_row_q8_0(&input_b, &mut q8_0_b).unwrap();
    quantize_row_q8_k(&input, &mut q8_k).unwrap();

    let (w_q4_0, w_q4_k) = build_wave4_q4_weights(rows, cols);
    let w_q5_k = vec![0x24_u8; rows * blocks_256 * Q5_K_BLOCK_BYTES];
    let w_q6_k = vec![0x18_u8; rows * blocks_256 * Q6_K_BLOCK_BYTES];
    let mut w_half = vec![0_u8; rows * cols * 2];
    for i in 0..(rows * cols) {
        w_half[i * 2..i * 2 + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
    }
    let shape = [cols, rows];
    let v_fp16 = TensorView::from_bytes("w_f16", QuantType::F16, &shape, 0, &w_half).unwrap();
    let v_bfloat16 = TensorView::from_bytes("w_bf16", QuantType::BF16, &shape, 0, &w_half).unwrap();

    let run_suite = |o_q8_a: &mut [f32],
                     o_q8_b: &mut [f32],
                     o_q4k: &mut [f32],
                     o_q5k: &mut [f32],
                     o_q6k: &mut [f32],
                     o_sw_0: &mut [f32],
                     o_sw_k: &mut [f32],
                     o_mi_a: &mut [f32],
                     o_mi_b: &mut [f32],
                     o_f16: &mut [f32],
                     o_bf16: &mut [f32]| {
        for _ in 0..iters {
            {
                let mut specs = [
                    (&mut *o_q8_a, &w_q4_0[..], rows),
                    (&mut *o_q8_b, &w_q4_0[..], rows),
                ];
                gemv_prequant_group_q8_0(&mut specs, QuantType::Q4_0, &q8_0).unwrap();
            }
            {
                let mut specs = [
                    (&mut *o_q4k, &w_q4_k[..], rows, QuantType::Q4_K_M),
                    (&mut *o_q5k, &w_q5_k[..], rows, QuantType::Q5_K),
                    (&mut *o_q6k, &w_q6_k[..], rows, QuantType::Q6_K),
                ];
                gemv_prequant_group_q8k(&mut specs, &q8_k).unwrap();
            }
            gemv_swiglu_pair_q8_0(o_sw_0, &w_q4_0, &w_q4_0, rows, QuantType::Q4_0, &q8_0).unwrap();
            gemv_swiglu_pair_q8k(o_sw_k, &w_q4_k, &w_q4_k, rows, QuantType::Q4_K_M, &q8_k).unwrap();
            {
                let mut specs = [
                    (&mut *o_mi_a, &w_q4_0[..], rows, &q8_0[..]),
                    (&mut *o_mi_b, &w_q4_0[..], rows, &q8_0_b[..]),
                ];
                gemv_multi_input_q8_0_group(&mut specs, QuantType::Q4_0).unwrap();
            }
            vec_dot_f16(o_f16, &v_fp16, &input).unwrap();
            vec_dot_bf16(o_bf16, &v_bfloat16, &input).unwrap();
        }
    };

    // Materialize the one-time non-aarch64 256 KiB F16->F32 OnceLock LUT before measuring
    // per-call GEMV allocations while keeping `rayon::current_thread_index()` unset.
    std::hint::black_box(jero_kernels_rvv::f16_to_f32_finite_fast(0x3800));

    assert!(
        rayon::current_thread_index().is_none(),
        "outer phase must run outside any installed Rayon thread pool"
    );
    let mut ref_q8_a = vec![0.0_f32; rows];
    let mut ref_q8_b = vec![0.0_f32; rows];
    let mut ref_q4k = vec![0.0_f32; rows];
    let mut ref_q5k = vec![0.0_f32; rows];
    let mut ref_q6k = vec![0.0_f32; rows];
    let mut ref_sw_0 = vec![0.0_f32; rows];
    let mut ref_sw_k = vec![0.0_f32; rows];
    let mut ref_mi_a = vec![0.0_f32; rows];
    let mut ref_mi_b = vec![0.0_f32; rows];
    let mut ref_fp16 = vec![0.0_f32; rows];
    let mut ref_bfloat16 = vec![0.0_f32; rows];

    let ((), outside_bytes) = measure_alloc_bytes(|| {
        run_suite(
            &mut ref_q8_a,
            &mut ref_q8_b,
            &mut ref_q4k,
            &mut ref_q5k,
            &mut ref_q6k,
            &mut ref_sw_0,
            &mut ref_sw_k,
            &mut ref_mi_a,
            &mut ref_mi_b,
            &mut ref_fp16,
            &mut ref_bfloat16,
        );
    });
    assert_eq!(
        outside_bytes, 0,
        "expected 0 heap allocations outside Rayon pool across {iters} iterations"
    );

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("build 4-thread rayon pool");
    let barrier = Barrier::new(4);
    pool.broadcast(|_| {
        std::thread::park_timeout(std::time::Duration::ZERO);
        barrier.wait();
    });
    let warm: usize = pool.install(|| (0..256_usize).into_par_iter().map(|i| i + 1).sum());
    assert_eq!(warm, 256 * 257 / 2);

    let mut par_q8_a = vec![0.0_f32; rows];
    let mut par_q8_b = vec![0.0_f32; rows];
    let mut par_q4k = vec![0.0_f32; rows];
    let mut par_q5k = vec![0.0_f32; rows];
    let mut par_q6k = vec![0.0_f32; rows];
    let mut par_sw_0 = vec![0.0_f32; rows];
    let mut par_sw_k = vec![0.0_f32; rows];
    let mut par_mi_a = vec![0.0_f32; rows];
    let mut par_mi_b = vec![0.0_f32; rows];
    let mut par_fp16 = vec![0.0_f32; rows];
    let mut par_bfloat16 = vec![0.0_f32; rows];

    let ((), inside_bytes) = pool.install(|| {
        measure_alloc_bytes(|| {
            run_suite(
                &mut par_q8_a,
                &mut par_q8_b,
                &mut par_q4k,
                &mut par_q5k,
                &mut par_q6k,
                &mut par_sw_0,
                &mut par_sw_k,
                &mut par_mi_a,
                &mut par_mi_b,
                &mut par_fp16,
                &mut par_bfloat16,
            );
        })
    });
    assert_eq!(
        inside_bytes, 0,
        "expected 0 heap allocations inside warmed 4-thread Rayon pool"
    );
    assert_eq!(par_q8_a, ref_q8_a);
    assert_eq!(par_q8_b, ref_q8_b);
    assert_eq!(par_q4k, ref_q4k);
    assert_eq!(par_q5k, ref_q5k);
    assert_eq!(par_q6k, ref_q6k);
    assert_eq!(par_sw_0, ref_sw_0);
    assert_eq!(par_sw_k, ref_sw_k);
    assert_eq!(par_mi_a, ref_mi_a);
    assert_eq!(par_mi_b, ref_mi_b);
    assert_eq!(par_fp16, ref_fp16);
    assert_eq!(par_bfloat16, ref_bfloat16);
}

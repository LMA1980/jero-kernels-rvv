//! `SpacemiT` IME (`XSMTVDot`, `smt.vmadot`) int8 matrix kernel plus the baseline RVV 1.0 and scalar
//! int8 references it is compared against (US-03 Scenario 2, ADR-034).
//!
//! All three paths accumulate `i8 x i8` products into exact `i32` sums, so they are numerically
//! bit-identical; only their throughput differs. That makes the IME on/off delta attributable to
//! the instruction path alone.
//!
//! # `vmadot` semantics (measured on the K3 `A100` cluster, `VLEN = 1024`, `XSMTVDotII`)
//!
//! On the `A100` cluster (`VLEN = 1024`, `vlenb = 128`, `+xsmtvdotii`), `smt.vmadot v0, v8, v16`
//! treats `v8` as a row-major `8 x 16` `i8` tile `A` (128 bytes), `v16` as a row-major `8 x 16`
//! `i8` tile `B` (128 bytes, each row is one output column, `k`-contiguous) and accumulates the
//! `8 x 8` `i32` product `C[i][j] += sum_k A[i][k] * B[j][k]` into `v0:v1` (64 `i32` elements,
//! row-major).

use jero_core::{K3Error, QuantType, TensorView};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::quant::{
    I2_S_BLOCK_BYTES, I2_S_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS,
    read_i2_s_trailer_scale, unpack_i2_s_block_i8,
};
use crate::repack::Aligned128;
pub use crate::repack::{PackedNibbleMatrix, gemm_q4_0_ime, gemm_q4_k_ime};

/// Storage size in bytes of a single `TQ1_0` block (52B packed base-3 quants + 2B FP16 scale).
pub const TQ1_0_BLOCK_BYTES: usize = 54;

/// Number of scalar elements in a single `TQ1_0` block.
pub const TQ1_0_BLOCK_ELEMENTS: usize = 256;

/// Storage size in bytes of a single `TQ2_0` block (64B packed 2-bit quants + 2B FP16 scale).
pub const TQ2_0_BLOCK_BYTES: usize = 66;

/// Number of scalar elements in a single `TQ2_0` block.
pub const TQ2_0_BLOCK_ELEMENTS: usize = 256;

/// Rows of the `A` tile (and rows of the `C` tile) on `A100` (`VLEN = 1024`).
pub const TILE_M: usize = 8;
/// Rows of the `B` tile (columns of the `C` tile) on `A100` (`VLEN = 1024`).
pub const TILE_N: usize = 8;
/// Reduction depth consumed by one `smt.vmadot` on `A100` (`VLEN = 1024`).
pub const TILE_K: usize = 16;
/// Bytes in one packed `A` or `B` tile (`8 x 16` `i8` = 128 bytes = `vlenb`).
pub const TILE_BYTES: usize = TILE_M * TILE_K;
/// Number of `i32` values in one `C` tile (`8 x 8` = 64 `i32`).
pub const TILE_C: usize = TILE_M * TILE_N;

/// Whether this build contains the real `smt.vmadot` instruction path (`riscv64` only, not miri).
pub const IME_HARDWARE_PATH: bool = cfg!(all(target_arch = "riscv64", not(miri)));

static IME_TILE_CALLS: AtomicU64 = AtomicU64::new(0);
static VECTOR_DOT_CALLS: AtomicU64 = AtomicU64::new(0);
static IME_DISABLED: AtomicBool = AtomicBool::new(false);

/// Monotonic count of `smt.vmadot` instructions issued by [`gemm_i8_ime`] and streaming IME GEMM
/// kernels in this process.
#[must_use]
pub fn ime_vmadot_count() -> u64 {
    IME_TILE_CALLS.load(Ordering::Relaxed)
}

/// Records `issued` hardware `smt.vmadot` instructions executed by streaming IME GEMM kernels.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
pub(crate) fn record_ime_vmadot(issued: u64) {
    IME_TILE_CALLS.fetch_add(issued, Ordering::Relaxed);
}

/// Monotonic count of baseline RVV int8 dot-product kernel invocations in this process.
#[must_use]
pub fn vector_dot_count() -> u64 {
    VECTOR_DOT_CALLS.load(Ordering::Relaxed)
}

/// Number of `TILE_M`/`TILE_N` tiles needed to cover `rows` rows.
#[must_use]
pub const fn tile_count(rows: usize) -> usize {
    rows.div_ceil(TILE_M)
}

/// Packs a row-major `rows x k` `i8` matrix into `[row_tile][k_chunk][8][16]` tiles, zero-padding
/// missing rows. `k` must be a multiple of [`TILE_K`].
///
/// # Panics
///
/// Panics if `k` is not a multiple of [`TILE_K`] or `src.len() != rows * k`.
#[must_use]
pub fn pack_tiles(src: &[i8], rows: usize, k: usize) -> Vec<i8> {
    assert!(k % TILE_K == 0, "k must be a multiple of {TILE_K}");
    assert_eq!(src.len(), rows * k, "source length must equal rows * k");
    let k_chunks = k / TILE_K;
    let mut out = vec![0_i8; tile_count(rows) * k_chunks * TILE_BYTES];
    for row in 0..rows {
        let (tile, r) = (row / TILE_M, row % TILE_M);
        for chunk in 0..k_chunks {
            let dst = (tile * k_chunks + chunk) * TILE_BYTES + r * TILE_K;
            let s = row * k + chunk * TILE_K;
            out[dst..dst + TILE_K].copy_from_slice(&src[s..s + TILE_K]);
        }
    }
    out
}

/// Packs a row-major `rows x k` `i8` matrix directly into `128-byte`-aligned [`Aligned128`] tiles
/// (`[row_tile][k_chunk][8][16]`), zero-padding missing rows.
///
/// Each [`Aligned128`] element holds exactly one `8 x 16` `i8` tile (`128` bytes), simultaneously
/// satisfying unit-stride vector load alignment on `X100` (`zvl256b`, `32B`) and `A100`
/// (`zvl1024b`, `128B`) as well as `XSMTVDotII` (`smt.vmadot`) tile alignment.
///
/// # Panics
///
/// Panics if `k` is not a multiple of [`TILE_K`] or `src.len() != rows * k`.
#[must_use]
pub fn pack_tiles_aligned128(src: &[i8], rows: usize, k: usize) -> Vec<Aligned128> {
    assert!(k % TILE_K == 0, "k must be a multiple of {TILE_K}");
    assert_eq!(src.len(), rows * k, "source length must equal rows * k");
    let k_chunks = k / TILE_K;
    let mut out = vec![Aligned128::zeroed(); tile_count(rows) * k_chunks];
    let out_i8 = Aligned128::slice_as_i8_mut(&mut out);
    for row in 0..rows {
        let (tile, r) = (row / TILE_M, row % TILE_M);
        for chunk in 0..k_chunks {
            let dst = (tile * k_chunks + chunk) * TILE_BYTES + r * TILE_K;
            let s = row * k + chunk * TILE_K;
            out_i8[dst..dst + TILE_K].copy_from_slice(&src[s..s + TILE_K]);
        }
    }
    out
}

/// Portable scalar `8 x 8` tile product over `k_chunks` packed chunks for the first `active_m`
/// rows of `a` (`0..=TILE_M`). Inactive rows `active_m..TILE_M` remain `0`.
pub fn tile_dot_scalar_rows(
    a: &[i8],
    b: &[i8],
    k_chunks: usize,
    active_m: usize,
    c: &mut [i32; TILE_C],
) {
    c.fill(0);
    let m_bound = active_m.min(TILE_M);
    for chunk in 0..k_chunks {
        let at = &a[chunk * TILE_BYTES..(chunk + 1) * TILE_BYTES];
        let bt = &b[chunk * TILE_BYTES..(chunk + 1) * TILE_BYTES];
        for i in 0..m_bound {
            for j in 0..TILE_N {
                for k in 0..TILE_K {
                    c[i * TILE_N + j] +=
                        i32::from(at[i * TILE_K + k]) * i32::from(bt[j * TILE_K + k]);
                }
            }
        }
    }
}

/// Portable scalar `8 x 8` tile product over `k_chunks` packed chunks.
#[must_use]
pub fn tile_dot_scalar(a: &[i8], b: &[i8], k_chunks: usize) -> [i32; TILE_C] {
    let mut c = [0_i32; TILE_C];
    tile_dot_scalar_rows(a, b, k_chunks, TILE_M, &mut c);
    c
}

/// RVV 1.0 `8 x 8` tile product over `k_chunks` packed chunks for the first `active_m` rows of `a`,
/// compatible with both `X100` (`zvl256b`, `VLEN = 256`) and `A100` (`zvl1024b`, `VLEN = 1024`).
///
/// Uses standard RVV 1.0 widening `vwmul.vv` (`e8, m1 -> e16, m2`) and `vwredsum.vs` (`-> e32, m1`)
/// without issuing any `XSMTVDotII` matrix instructions, producing exact `i32` sums bit-identical
/// to [`tile_dot_ime`] and [`tile_dot_scalar`].
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
#[expect(
    clippy::too_many_lines,
    reason = "2x8-row unrolled RVV 1.0 widening tile inner loop reusing B loads across paired A rows"
)]
pub(crate) fn tile_dot_rvv_rows(
    a: &[i8],
    b: &[i8],
    k_chunks: usize,
    active_m: usize,
    c: &mut [i32; TILE_C],
) {
    c.fill(0);
    let m_bound = active_m.min(TILE_M);
    if k_chunks == 0 || m_bound == 0 {
        return;
    }
    let req_bytes = k_chunks * TILE_BYTES;
    assert!(
        a.len() >= req_bytes && b.len() >= req_bytes,
        "tile slices shorter than k_chunks * TILE_BYTES"
    );

    let mut row_idx = 0_usize;
    while row_idx + 1 < m_bound {
        // SAFETY: `a` and `b` hold at least `k_chunks * 128` bytes (`row_idx + 1 < 8`), and `c` holds 64 `i32`s.
        // Paired `A` rows (`row_idx`, `row_idx + 1`) share loaded `B` column vectors (`v9..v12`), halving L1 B loads.
        unsafe {
            let mut pa = a.as_ptr().add(row_idx * TILE_K);
            let mut pb = b.as_ptr();
            let mut chunks_rem = k_chunks;
            let pc0 = c.as_mut_ptr().add(row_idx * TILE_N);
            let pc1 = c.as_mut_ptr().add((row_idx + 1) * TILE_N);
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v0, 0",
                "vmv.v.i v1, 0",
                "vmv.v.i v2, 0",
                "vmv.v.i v3, 0",
                "vmv.v.i v4, 0",
                "vmv.v.i v5, 0",
                "vmv.v.i v6, 0",
                "vmv.v.i v7, 0",
                "vmv.v.i v24, 0",
                "vmv.v.i v25, 0",
                "vmv.v.i v26, 0",
                "vmv.v.i v27, 0",
                "vmv.v.i v28, 0",
                "vmv.v.i v29, 0",
                "vmv.v.i v30, 0",
                "vmv.v.i v31, 0",
                "2:",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "addi t3, {pa}, 16",
                "vle8.v v8, ({pa})",
                "vle8.v v13, (t3)",
                "addi t0, {pb}, 16",
                "addi t1, {pb}, 32",
                "addi t2, {pb}, 48",
                "vle8.v v9, ({pb})",
                "vle8.v v10, (t0)",
                "vle8.v v11, (t1)",
                "vle8.v v12, (t2)",
                "vwmul.vv v16, v8, v9",
                "vwmul.vv v18, v8, v10",
                "vwmul.vv v20, v8, v11",
                "vwmul.vv v22, v8, v12",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v0, v16, v0",
                "vwredsum.vs v1, v18, v1",
                "vwredsum.vs v2, v20, v2",
                "vwredsum.vs v3, v22, v3",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "vwmul.vv v16, v13, v9",
                "vwmul.vv v18, v13, v10",
                "vwmul.vv v20, v13, v11",
                "vwmul.vv v22, v13, v12",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v24, v16, v24",
                "vwredsum.vs v25, v18, v25",
                "vwredsum.vs v26, v20, v26",
                "vwredsum.vs v27, v22, v27",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "addi t0, {pb}, 64",
                "addi t1, {pb}, 80",
                "addi t2, {pb}, 96",
                "addi t3, {pb}, 112",
                "vle8.v v9, (t0)",
                "vle8.v v10, (t1)",
                "vle8.v v11, (t2)",
                "vle8.v v12, (t3)",
                "vwmul.vv v16, v8, v9",
                "vwmul.vv v18, v8, v10",
                "vwmul.vv v20, v8, v11",
                "vwmul.vv v22, v8, v12",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v4, v16, v4",
                "vwredsum.vs v5, v18, v5",
                "vwredsum.vs v6, v20, v6",
                "vwredsum.vs v7, v22, v7",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "vwmul.vv v16, v13, v9",
                "vwmul.vv v18, v13, v10",
                "vwmul.vv v20, v13, v11",
                "vwmul.vv v22, v13, v12",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v28, v16, v28",
                "vwredsum.vs v29, v18, v29",
                "vwredsum.vs v30, v20, v30",
                "vwredsum.vs v31, v22, v31",
                "addi {pa}, {pa}, 128",
                "addi {pb}, {pb}, 128",
                "addi {chunks_rem}, {chunks_rem}, -1",
                "bnez {chunks_rem}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v0",
                "sw t0, 0({pc0})",
                "vmv.x.s t1, v1",
                "sw t1, 4({pc0})",
                "vmv.x.s t2, v2",
                "sw t2, 8({pc0})",
                "vmv.x.s t3, v3",
                "sw t3, 12({pc0})",
                "vmv.x.s t0, v4",
                "sw t0, 16({pc0})",
                "vmv.x.s t1, v5",
                "sw t1, 20({pc0})",
                "vmv.x.s t2, v6",
                "sw t2, 24({pc0})",
                "vmv.x.s t3, v7",
                "sw t3, 28({pc0})",
                "vmv.x.s t0, v24",
                "sw t0, 0({pc1})",
                "vmv.x.s t1, v25",
                "sw t1, 4({pc1})",
                "vmv.x.s t2, v26",
                "sw t2, 8({pc1})",
                "vmv.x.s t3, v27",
                "sw t3, 12({pc1})",
                "vmv.x.s t0, v28",
                "sw t0, 16({pc1})",
                "vmv.x.s t1, v29",
                "sw t1, 20({pc1})",
                "vmv.x.s t2, v30",
                "sw t2, 24({pc1})",
                "vmv.x.s t3, v31",
                "sw t3, 28({pc1})",
                pa = inout(reg) pa,
                pb = inout(reg) pb,
                chunks_rem = inout(reg) chunks_rem,
                pc0 = in(reg) pc0,
                pc1 = in(reg) pc1,
                out("t0") _,
                out("t1") _,
                out("t2") _,
                out("t3") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v7") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v25") _,
                out("v26") _,
                out("v27") _,
                out("v28") _,
                out("v29") _,
                out("v30") _,
                out("v31") _,
                options(nostack),
            );
        }
        row_idx += 2;
    }

    if row_idx < m_bound {
        // SAFETY: `a` and `b` hold at least `k_chunks * 128` bytes (`row_idx < 8`), and `c` holds 64 `i32`s
        // (`row_idx * 8 + 8 <= 64`). `vsetivli zero, 16, e8, m1` sets `vl = 16` on all RVV 1.0 CPUs
        // (`VLEN >= 128`), so both `X100` (`zvl256b`) and `A100` (`zvl1024b`) execute safely.
        unsafe {
            let mut pa = a.as_ptr().add(row_idx * TILE_K);
            let mut pb = b.as_ptr();
            let mut chunks_rem = k_chunks;
            let pc = c.as_mut_ptr().add(row_idx * TILE_N);
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v0, 0",
                "vmv.v.i v1, 0",
                "vmv.v.i v2, 0",
                "vmv.v.i v3, 0",
                "vmv.v.i v4, 0",
                "vmv.v.i v5, 0",
                "vmv.v.i v6, 0",
                "vmv.v.i v7, 0",
                "2:",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "vle8.v v8, ({pa})",
                "addi t0, {pb}, 16",
                "addi t1, {pb}, 32",
                "addi t2, {pb}, 48",
                "vle8.v v9, ({pb})",
                "vle8.v v10, (t0)",
                "vle8.v v11, (t1)",
                "vle8.v v12, (t2)",
                "vwmul.vv v16, v8, v9",
                "vwmul.vv v18, v8, v10",
                "vwmul.vv v20, v8, v11",
                "vwmul.vv v22, v8, v12",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v0, v16, v0",
                "vwredsum.vs v1, v18, v1",
                "vwredsum.vs v2, v20, v2",
                "vwredsum.vs v3, v22, v3",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "addi t0, {pb}, 64",
                "addi t1, {pb}, 80",
                "addi t2, {pb}, 96",
                "addi t3, {pb}, 112",
                "vle8.v v9, (t0)",
                "vle8.v v10, (t1)",
                "vle8.v v11, (t2)",
                "vle8.v v12, (t3)",
                "vwmul.vv v16, v8, v9",
                "vwmul.vv v18, v8, v10",
                "vwmul.vv v20, v8, v11",
                "vwmul.vv v22, v8, v12",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v4, v16, v4",
                "vwredsum.vs v5, v18, v5",
                "vwredsum.vs v6, v20, v6",
                "vwredsum.vs v7, v22, v7",
                "addi {pa}, {pa}, 128",
                "addi {pb}, {pb}, 128",
                "addi {chunks_rem}, {chunks_rem}, -1",
                "bnez {chunks_rem}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v0",
                "sw t0, 0({pc})",
                "vmv.x.s t1, v1",
                "sw t1, 4({pc})",
                "vmv.x.s t2, v2",
                "sw t2, 8({pc})",
                "vmv.x.s t3, v3",
                "sw t3, 12({pc})",
                "vmv.x.s t0, v4",
                "sw t0, 16({pc})",
                "vmv.x.s t1, v5",
                "sw t1, 20({pc})",
                "vmv.x.s t2, v6",
                "sw t2, 24({pc})",
                "vmv.x.s t3, v7",
                "sw t3, 28({pc})",
                pa = inout(reg) pa,
                pb = inout(reg) pb,
                chunks_rem = inout(reg) chunks_rem,
                pc = in(reg) pc,
                out("t0") _,
                out("t1") _,
                out("t2") _,
                out("t3") _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v7") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                options(nostack),
            );
        }
    }
}

/// Full `8 x 8` tile product over `k_chunks` packed `8 x 16` chunks using standard RVV 1.0
/// instructions (`X100` `zvl256b` and `A100` `zvl1024b` safe).
///
/// # Panics
///
/// Panics if `a.len() < k_chunks * TILE_BYTES` or `b.len() < k_chunks * TILE_BYTES`.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[must_use]
pub fn tile_dot_rvv(a: &[i8], b: &[i8], k_chunks: usize) -> [i32; TILE_C] {
    let mut c = [0_i32; TILE_C];
    tile_dot_rvv_rows(a, b, k_chunks, TILE_M, &mut c);
    c
}

/// `8 x 8` tile product via the `smt.vmadot` IME instruction over `k_chunks` packed chunks.
///
/// # Safety
///
/// The CPU executing this must implement the `SpacemiT` `XSMTVDotII` extension with `VLEN = 1024`
/// (`vlenb = 128`, `A100` cluster; see [`ime_probe_exec`]); otherwise it raises `SIGILL` or
/// computes a narrow tile. `a` and `b` must each hold at least `k_chunks * TILE_BYTES` bytes.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub(crate) unsafe fn tile_dot_ime(a: *const i8, b: *const i8, k_chunks: usize, c: *mut i32) {
    if k_chunks == 0 {
        // SAFETY: `c` points to 64 valid `i32` slots per caller contract.
        unsafe {
            core::ptr::write_bytes(c, 0, TILE_C);
        }
        return;
    }
    let (mut pa, mut pb, mut n) = (a, b, k_chunks);
    // SAFETY: `pa`/`pb` read `k_chunks * 128` bytes (caller contract) and `c` receives 64 `i32`.
    // The raw `.word 0xe304302b` is `smt.vmadot v0, v8, v16, i8` (verified with llvm-mc `+xsmtvdotii`).
    unsafe {
        core::arch::asm!(
            "li t0, 64",
            "vsetvli zero, t0, e32, m2, ta, ma",
            "vmv.v.i v0, 0",
            "li t0, 128",
            "vsetvli zero, t0, e8, m1, ta, ma",
            "2:",
            "vle8.v v8, ({pa})",
            "vle8.v v16, ({pb})",
            ".word 0xe304302b",
            "addi {pa}, {pa}, 128",
            "addi {pb}, {pb}, 128",
            "addi {n}, {n}, -1",
            "bnez {n}, 2b",
            "li t0, 64",
            "vsetvli zero, t0, e32, m2, ta, ma",
            "vse32.v v0, ({pc})",
            pa = inout(reg) pa,
            pb = inout(reg) pb,
            n = inout(reg) n,
            pc = in(reg) c,
            out("t0") _,
            out("v0") _,
            out("v1") _,
            out("v8") _,
            out("v16") _,
            options(nostack),
        );
    }
}

/// Returns the active vector register width in bytes (`vlenb` CSR) on `riscv64`, or `0` elsewhere.
#[must_use]
#[inline]
pub fn vlen_bytes() -> usize {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        let vlenb: usize;
        // SAFETY: reads the read-only `vlenb` CSR without touching memory or vector state.
        unsafe {
            core::arch::asm!("csrr {0}, vlenb", out(reg) vlenb, options(nomem, nostack));
        }
        vlenb
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        0
    }
}

/// Enables or disables runtime dispatch to `A100` `XSMTVDotII` (`smt.vmadot`) kernels.
///
/// Passing `false` forces [`has_ime`], [`should_use_ime_for_batch`], and repacked GEMM kernels to
/// route through the baseline RVV 1.0 fallback even when executing on an `A100` (`vlenb = 128`)
/// core. Enabling (`true`) permits `XSMTVDotII` dispatch only when hardware `vlenb == 128` is
/// actually present (`SIGILL`-safe).
#[inline]
pub fn set_ime_enabled(enabled: bool) {
    IME_DISABLED.store(!enabled, Ordering::Relaxed);
}

/// Returns `true` when runtime `XSMTVDotII` (`IME`) dispatch is enabled (default `true`).
#[must_use]
#[inline]
pub fn is_ime_enabled() -> bool {
    !IME_DISABLED.load(Ordering::Relaxed)
}

/// Returns `true` when runtime IME dispatch is enabled and the calling thread executes on an
/// `A100` (`VLEN = 1024`, `vlenb = 128`) core supporting `XSMTVDotII` (`smt.vpack.vv`, `smt.vmadot`).
///
/// Queries the `vlenb` CSR on the calling core so threads migrating across heterogeneous `X100`
/// (`vlenb = 32`) and `A100` (`vlenb = 128`) clusters never issue `0x6704102b` or `0xe304302b`
/// on `X100` cores (`SIGILL`-safe).
#[must_use]
#[inline]
pub fn has_ime() -> bool {
    is_ime_enabled() && vlen_bytes() == 128
}

/// Returns `true` when batch size `m` (`M >= 4`) justifies `8x16` `XSMTVDotII` (`smt.vmadot`)
/// tile packing on an `A100` core, keeping `M = 1` (`m < 4`) decode directly on RVV GEMV.
#[must_use]
#[inline]
pub fn should_use_ime_for_batch(m: usize) -> bool {
    m >= 4 && has_ime()
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
pub(crate) fn is_vlen_1024() -> bool {
    has_ime()
}

/// Executes an `XSMTVDotII` probe (`smt.vpack.vv` + `smt.vmadot`) on the calling CPU and reports
/// whether it ran with `VLEN = 1024` (`vlenb = 128`, `A100` cluster).
///
/// Only async-signal-safe operations are used so a forked, core-pinned child can call it; a CPU
/// without the extension (`X100`) traps with `SIGILL` or fails the `vlenb == 128` check. On
/// non-`riscv64` builds this returns `false`.
#[must_use]
pub fn ime_probe_exec() -> bool {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if vlen_bytes() != 128 {
            return false;
        }
        let a = [1_i8; TILE_BYTES];
        let b = [1_i8; TILE_BYTES];
        let mut c = [0_i32; TILE_C];
        // SAFETY: `.word 0x6704102b` is `smt.vpack.vv v0, v8, v16, 1` (`XSMTVDotII`), which traps
        // with SIGILL on cores without Matrix 2.0 (`X100`), followed by one `8 x 8` `smt.vmadot`.
        unsafe {
            core::arch::asm!(
                "li t0, 128",
                "vsetvli zero, t0, e8, m1, ta, ma",
                ".word 0x6704102b",
                out("t0") _,
                out("v0") _,
                out("v8") _,
                out("v16") _,
                options(nomem, nostack),
            );
            tile_dot_ime(a.as_ptr(), b.as_ptr(), 1, c.as_mut_ptr());
        }
        c.iter().all(|&v| v == 16)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        false
    }
}

/// Computes `C = A * B^T` tiles with the IME path for the `B` tile rows in `n_tiles`.
///
/// `a_packed` holds `m_tiles` packed `A` tile rows and `b_packed` the packed weight tiles (both
/// from [`pack_tiles`] with `k = k_chunks * TILE_K`). `sink(m_tile, n_tile, tile)` receives every
/// finished `8 x 8` tile. When executed on `A100` (`VLEN = 1024`), this issues hardware
/// `smt.vmadot` instructions; off `A100` or off `riscv64`, the bit-identical scalar tile product
/// stands in for the instruction.
pub fn gemm_i8_ime<F>(
    a_packed: &[i8],
    m_tiles: usize,
    b_packed: &[i8],
    n_tiles: Range<usize>,
    k_chunks: usize,
    mut sink: F,
) where
    F: FnMut(usize, usize, &[i32; TILE_C]),
{
    let stride = k_chunks * TILE_BYTES;
    let mut issued = 0_u64;
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    let hw_ime = is_vlen_1024();
    for nt in n_tiles {
        let b = &b_packed[nt * stride..(nt + 1) * stride];
        for mt in 0..m_tiles {
            let a = &a_packed[mt * stride..(mt + 1) * stride];
            #[cfg(all(target_arch = "riscv64", not(miri)))]
            let mut c = [0_i32; TILE_C];
            #[cfg(all(target_arch = "riscv64", not(miri)))]
            if hw_ime {
                // SAFETY: slices hold `k_chunks` 128-byte tiles and `is_vlen_1024()` confirmed we
                // are running on an A100 core (`vlenb = 128`).
                unsafe {
                    tile_dot_ime(a.as_ptr(), b.as_ptr(), k_chunks, c.as_mut_ptr());
                }
            } else {
                c = tile_dot_rvv(a, b, k_chunks);
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            let c = {
                let mut tile = [0_i32; TILE_C];
                crate::aarch64_m5::tile_dot_i8mm_8x8x16(a, b, k_chunks, TILE_M, &mut tile);
                tile
            };
            #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
            let c = tile_dot_scalar(a, b, k_chunks);
            issued += k_chunks as u64;
            sink(mt, nt, &c);
        }
    }
    if issued > 0 {
        IME_TILE_CALLS.fetch_add(issued, Ordering::Relaxed);
    }
}

/// Portable scalar int8 dot product with exact `i32` accumulation.
#[must_use]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

/// Baseline RVV 1.0 int8 dot product (`vle8`, `vwmul.vv`, `vwredsum.vs`) with exact `i32` sums.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[must_use]
#[allow(unused_assignments)]
pub fn dot_i8_rvv(a: &[i8], b: &[i8]) -> i32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0;
    }
    let (mut pa, mut pb, mut rem) = (a.as_ptr(), b.as_ptr(), len);
    let out: i64;
    // SAFETY: `pa`/`pb` are valid for `len` bytes; strip-mined by `vsetvli`, accumulated into
    // `v0[0]` with a widening reduction (exact, order independent for integers).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "2:",
            "vsetvli t0, {rem}, e8, m1, ta, ma",
            "vle8.v v1, ({pa})",
            "vle8.v v2, ({pb})",
            "vwmul.vv v4, v1, v2",
            "vsetvli zero, t0, e16, m2, ta, ma",
            "vwredsum.vs v0, v4, v0",
            "add {pa}, {pa}, t0",
            "add {pb}, {pb}, t0",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v0",
            pa = inout(reg) pa,
            pb = inout(reg) pb,
            rem = inout(reg) rem,
            out = out(reg) out,
            out("t0") _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v4") _,
            out("v5") _,
            options(nostack, readonly),
        );
    }
    #[expect(clippy::cast_possible_truncation, reason = "vmv.x.s of an e32 element")]
    {
        out as i32
    }
}

/// Baseline int8 dot product: RVV on `riscv64`, scalar elsewhere.
#[must_use]
pub fn dot_i8_vector(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_i8_rvv(a, b)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_i8_vector_aarch64(a, b)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        dot_i8_scalar(a, b)
    }
}

/// Computes `C = A * B^T` with the baseline (non-IME) vector path for output columns `n_range`.
///
/// `a_rows` is the row-major `m x k` activation matrix and `b_rows` the row-major `n x k` weight
/// matrix. `sink(m, n, value)` receives every output element.
pub fn gemm_i8_vector<F>(
    a_rows: &[i8],
    m: usize,
    b_rows: &[i8],
    n_range: Range<usize>,
    k: usize,
    mut sink: F,
) where
    F: FnMut(usize, usize, i32),
{
    let mut calls = 0_u64;
    for n in n_range {
        let b = &b_rows[n * k..(n + 1) * k];
        for row in 0..m {
            sink(row, n, dot_i8_vector(&a_rows[row * k..(row + 1) * k], b));
            calls += 1;
        }
    }
    VECTOR_DOT_CALLS.fetch_add(calls, Ordering::Relaxed);
}

/// Compile-time lookup table mapping a packed `TQ1_0` byte to 5 signed trits in `{-1, 0, +1}`
/// using upstream `ggml-quants.c` base-3 fixed-point `pow3 = [1, 3, 9, 27, 81]` decoding.
pub static TQ1_LUT: [[i8; 5]; 256] = {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let mut table = [[0_i8; 5]; 256];
    let mut b = 0_usize;
    while b < 256 {
        let byte = b.to_le_bytes()[0];
        let mut n = 0_usize;
        while n < 5 {
            let q = byte.wrapping_mul(POW3[n]);
            let xi = ((q as u16) * 3) >> 8;
            table[b][n] = match xi {
                0 => -1_i8,
                1 => 0_i8,
                _ => 1_i8,
            };
            n += 1;
        }
        b += 1;
    }
    table
};

/// Unpacks a 54-byte `TQ1_0` block (`ggml` `block_tq1_0`) into 256 `i8` values in `{-1, 0, +1}`.
///
/// # Block Layout
/// - `block[0..48]` (`qs`): 48 bytes encoding 240 base-3 values (`qs[0..32]` -> `0..160` in
///   32-element planes `n * 32 + m`, `qs[32..48]` -> `160..240` in 16-element planes `160 + n * 16 + m`).
/// - `block[48..52]` (`qh`): 4 bytes encoding the final 16 base-3 values (`240 + n * 4 + j`).
/// - `block[52..54]` (`d`): IEEE 754 half-precision (`f16`) little-endian block scale factor.
///
/// Each byte decodes via [`TQ1_LUT`] matching `ggml-quants.c` `dequantize_row_tq1_0`.
///
/// Returns the finite dequantization scale factor `f32`.
#[must_use]
pub fn unpack_tq1_0_block_i8(
    block: &[u8; TQ1_0_BLOCK_BYTES],
    out: &mut [i8; TQ1_0_BLOCK_ELEMENTS],
) -> f32 {
    let d_bits = u16::from_le_bytes([block[52], block[53]]);
    let scale = crate::f16_to_f32_finite(d_bits);

    for (m, &byte) in block[..32].iter().enumerate() {
        let trits = &TQ1_LUT[usize::from(byte)];
        for (n, &t) in trits.iter().enumerate() {
            out[n * 32 + m] = t;
        }
    }
    for (m, &byte) in block[32..48].iter().enumerate() {
        let trits = &TQ1_LUT[usize::from(byte)];
        for (n, &t) in trits.iter().enumerate() {
            out[160 + n * 16 + m] = t;
        }
    }
    for (j, &byte) in block[48..52].iter().enumerate() {
        let trits = &TQ1_LUT[usize::from(byte)];
        for (n, &t) in trits.iter().take(4).enumerate() {
            out[240 + n * 4 + j] = t;
        }
    }

    scale
}

/// Unpacks a 66-byte `TQ2_0` block (`ggml` `block_tq2_0`) into 256 `i8` values in `{-1, 0, +1}`.
///
/// # Block Layout
/// - `block[0..64]` (`qs`): 64 bytes arranged as two 32-byte halves (`j in [0, 32]`), each holding
///   four 32-element bit planes (`l in 0..4`): element `j * 4 + l * 32 + m` is stored in bits
///   `(l * 2)..(l * 2 + 2)` of `block[j + m]`.
/// - `block[64..66]` (`d`): IEEE 754 half-precision (`f16`) little-endian block scale factor.
///
/// Each 2-bit value $q \in \{0, 1, 2\}$ is mapped to $q - 1 \in \{-1, 0, +1\}$ matching
/// `ggml-quants.c` `dequantize_row_tq2_0`.
///
/// Returns the finite dequantization scale factor `f32`.
#[must_use]
pub fn unpack_tq2_0_block_i8(
    block: &[u8; TQ2_0_BLOCK_BYTES],
    out: &mut [i8; TQ2_0_BLOCK_ELEMENTS],
) -> f32 {
    let d_bits = u16::from_le_bytes([block[64], block[65]]);
    let scale = crate::f16_to_f32_finite(d_bits);

    for j in [0_usize, 32] {
        let base = j * 4;
        for (m, &byte) in block[j..j + 32].iter().enumerate() {
            #[expect(
                clippy::cast_possible_wrap,
                reason = "quant shift-mask 0..=3 minus 1 fits in i8"
            )]
            for l in 0..4 {
                out[base + l * 32 + m] = (((byte >> (l * 2)) & 0x03) as i8) - 1;
            }
        }
    }

    scale
}

fn validate_bitlinear_dimensions(
    output_len: usize,
    weights: &TensorView<'_>,
    input_len: usize,
) -> Result<(usize, usize, usize, usize), K3Error> {
    let quant = weights.quant();
    let (block_elems, block_bytes) = match quant {
        QuantType::TQ1_0 => (TQ1_0_BLOCK_ELEMENTS, TQ1_0_BLOCK_BYTES),
        QuantType::TQ2_0 => (TQ2_0_BLOCK_ELEMENTS, TQ2_0_BLOCK_BYTES),
        QuantType::Q8_0 => (Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES),
        QuantType::I2_S => (I2_S_BLOCK_ELEMENTS, I2_S_BLOCK_BYTES),
        _ => {
            return Err(K3Error::TensorBoundsError {
                tensor_name: weights.name().to_owned(),
                offset: weights.offset(),
                byte_len: weights.byte_len(),
                buffer_len: weights.as_bytes().len(),
                reason: format!(
                    "unsupported quantization format for BitLinear: {quant:?}; expected TQ1_0, TQ2_0, Q8_0, or I2_S"
                ),
            });
        }
    };

    let shape = weights.shape();
    if shape.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: "empty tensor shape".to_owned(),
        });
    }

    if shape.len() == 2 {
        let dim0 = shape[0];
        let dim1 = shape[1];
        if (output_len == dim0 && input_len == dim1 && dim1 % block_elems == 0)
            || (output_len == dim1 && input_len == dim0 && dim0 % block_elems == 0)
        {
            let required_blocks = (output_len * input_len) / block_elems;
            let required_bytes = required_blocks * block_bytes + quant.scale_trailer_bytes();
            if weights.as_bytes().len() < required_bytes {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: weights.name().to_owned(),
                    offset: weights.offset(),
                    byte_len: weights.byte_len(),
                    buffer_len: weights.as_bytes().len(),
                    reason: format!(
                        "backing buffer length {} is smaller than required {} bytes",
                        weights.as_bytes().len(),
                        required_bytes
                    ),
                });
            }
            return Ok((output_len, input_len, block_elems, block_bytes));
        }
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "matrix shape [{dim0}, {dim1}] does not match output len {output_len} and block-aligned input len {input_len}"
            ),
        });
    }

    let total_elems = weights.num_elements();
    if input_len == 0
        || output_len == 0
        || input_len % block_elems != 0
        || output_len * input_len != total_elems
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "tensor elements {total_elems} do not match output len {output_len} * input len {input_len}"
            ),
        });
    }

    let required_blocks = (output_len * input_len) / block_elems;
    let required_bytes = required_blocks * block_bytes + quant.scale_trailer_bytes();
    if weights.as_bytes().len() < required_bytes {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "backing buffer length {} is smaller than required {} bytes",
                weights.as_bytes().len(),
                required_bytes
            ),
        });
    }

    Ok((output_len, input_len, block_elems, block_bytes))
}

/// Converts two consecutive 32-byte `BitNet.cpp` `I2_S` blocks (`128` elements each) and a
/// half-precision scale into a 66-byte `TQ2_0` block (`256` elements) for packed ternary paths.
pub fn convert_i2_s_blocks_to_tq2_0(
    blk0: &[u8; I2_S_BLOCK_BYTES],
    blk1: &[u8; I2_S_BLOCK_BYTES],
    scale_f16_bits: u16,
    out: &mut [u8; TQ2_0_BLOCK_BYTES],
) {
    let mut left = [0_i8; I2_S_BLOCK_ELEMENTS];
    let mut right = [0_i8; I2_S_BLOCK_ELEMENTS];
    unpack_i2_s_block_i8(blk0, &mut left);
    unpack_i2_s_block_i8(blk1, &mut right);

    out[64..66].copy_from_slice(&scale_f16_bits.to_le_bytes());
    for (half, src) in [&left, &right].into_iter().enumerate() {
        let dst_off = half * 32;
        for m in 0..32 {
            let q0 = (src[m] + 1).to_ne_bytes()[0] & 0x03;
            let q1 = (src[32 + m] + 1).to_ne_bytes()[0] & 0x03;
            let q2 = (src[64 + m] + 1).to_ne_bytes()[0] & 0x03;
            let q3 = (src[96 + m] + 1).to_ne_bytes()[0] & 0x03;
            out[dst_off + m] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        }
    }
}

fn unpack_bitlinear_block_i8<'a>(
    quant: QuantType,
    block_raw: &[u8],
    weights: &TensorView<'_>,
    byte_start: usize,
    raw_len: usize,
    i2_s_scale: f32,
    w_buf: &'a mut [i8; 256],
) -> Result<(&'a [i8], f32), K3Error> {
    match quant {
        QuantType::TQ1_0 => {
            let block: &[u8; 54] =
                block_raw
                    .try_into()
                    .map_err(|_| K3Error::TensorBoundsError {
                        tensor_name: weights.name().to_owned(),
                        offset: weights.offset() + byte_start,
                        byte_len: TQ1_0_BLOCK_BYTES,
                        buffer_len: raw_len,
                        reason: "invalid TQ1_0 block slice".to_owned(),
                    })?;
            let scale = unpack_tq1_0_block_i8(block, w_buf);
            Ok((&w_buf[..256], scale))
        }
        QuantType::TQ2_0 => {
            let block: &[u8; 66] =
                block_raw
                    .try_into()
                    .map_err(|_| K3Error::TensorBoundsError {
                        tensor_name: weights.name().to_owned(),
                        offset: weights.offset() + byte_start,
                        byte_len: TQ2_0_BLOCK_BYTES,
                        buffer_len: raw_len,
                        reason: "invalid TQ2_0 block slice".to_owned(),
                    })?;
            let scale = unpack_tq2_0_block_i8(block, w_buf);
            Ok((&w_buf[..256], scale))
        }
        QuantType::Q8_0 => {
            let block: &[u8; 34] =
                block_raw
                    .try_into()
                    .map_err(|_| K3Error::TensorBoundsError {
                        tensor_name: weights.name().to_owned(),
                        offset: weights.offset() + byte_start,
                        byte_len: Q8_0_BLOCK_BYTES,
                        buffer_len: raw_len,
                        reason: "invalid Q8_0 block slice".to_owned(),
                    })?;
            let d_bits = u16::from_le_bytes([block[0], block[1]]);
            let scale = crate::f16_to_f32_finite(d_bits);
            #[expect(
                clippy::cast_possible_wrap,
                reason = "reinterpreting u8 quant as signed i8"
            )]
            for i in 0..32 {
                w_buf[i] = block[2 + i] as i8;
            }
            Ok((&w_buf[..32], scale))
        }
        QuantType::I2_S => {
            let block: &[u8; I2_S_BLOCK_BYTES] =
                block_raw
                    .try_into()
                    .map_err(|_| K3Error::TensorBoundsError {
                        tensor_name: weights.name().to_owned(),
                        offset: weights.offset() + byte_start,
                        byte_len: I2_S_BLOCK_BYTES,
                        buffer_len: raw_len,
                        reason: "invalid I2_S block slice".to_owned(),
                    })?;
            let dst: &mut [i8; I2_S_BLOCK_ELEMENTS] = (&mut w_buf[..I2_S_BLOCK_ELEMENTS])
                .try_into()
                .expect("128-element I2_S slice");
            unpack_i2_s_block_i8(block, dst);
            Ok((&w_buf[..I2_S_BLOCK_ELEMENTS], i2_s_scale))
        }
        _ => unreachable!(),
    }
}

/// Computes matrix-vector multiplication for `BitLinear` layers using standard RVV integer vector instructions.
///
/// Supports `QuantType::TQ1_0`, `QuantType::TQ2_0`, `QuantType::Q8_0`, and `QuantType::I2_S` weights
/// with on-the-fly unpacking.
/// Intermediate dot-product accumulation in `i32` is bit-identical to [`bitlinear_i8_ime`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if quantization is unsupported or dimensions mismatch.
pub fn bitlinear_i8_rvv(
    out: &mut [f32],
    weights: &TensorView<'_>,
    act_i8: &[i8],
    act_scale: f32,
) -> Result<(), K3Error> {
    let (rows, cols, block_elems, block_bytes) =
        validate_bitlinear_dimensions(out.len(), weights, act_i8.len())?;
    let blocks_per_row = cols / block_elems;
    let raw_bytes = weights.as_bytes();
    let quant = weights.quant();
    let i2_s_scale = if quant == QuantType::I2_S {
        read_i2_s_trailer_scale(&raw_bytes[rows * blocks_per_row * block_bytes..])
    } else {
        0.0_f32
    };

    let mut w_buf = [0_i8; 256];
    let mut dot_calls = 0_u64;

    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let mut row_sum = 0.0_f32;
        for blk in 0..blocks_per_row {
            let blk_idx = r * blocks_per_row + blk;
            let byte_start = blk_idx * block_bytes;
            let byte_end = byte_start + block_bytes;
            let block_raw = &raw_bytes[byte_start..byte_end];

            let (w_slice, block_scale) = unpack_bitlinear_block_i8(
                quant,
                block_raw,
                weights,
                byte_start,
                raw_bytes.len(),
                i2_s_scale,
                &mut w_buf,
            )?;

            let act_sub = &act_i8[blk * block_elems..(blk + 1) * block_elems];
            let dot_i32 = dot_i8_vector(w_slice, act_sub);
            dot_calls += 1;

            let effective_scale = block_scale * act_scale;
            #[expect(
                clippy::cast_precision_loss,
                reason = "intermediate dot_i32 fits within 24-bit mantissa precision"
            )]
            {
                row_sum += (dot_i32 as f32) * effective_scale;
            }
        }
        *out_val = row_sum;
    }

    VECTOR_DOT_CALLS.fetch_add(dot_calls, Ordering::Relaxed);
    Ok(())
}

struct BitLinearPackCtx<'a> {
    weights: &'a TensorView<'a>,
    raw_bytes: &'a [u8],
    blocks_per_row: usize,
    block_bytes: usize,
    k_chunks: usize,
    i2_s_scale: f32,
}

fn pack_bitlinear_a_tile(act_sub: &[i8], k_chunks: usize, a_tile: &mut [i8; 16 * TILE_BYTES]) {
    for ch in 0..k_chunks {
        let act_chunk = &act_sub[ch * TILE_K..(ch + 1) * TILE_K];
        let ch_base = ch * TILE_BYTES;
        for i in 0..TILE_M {
            a_tile[ch_base + i * TILE_K..ch_base + (i + 1) * TILE_K].copy_from_slice(act_chunk);
        }
    }
}

fn pack_bitlinear_b_tile(
    ctx: &BitLinearPackCtx<'_>,
    r_base: usize,
    blk: usize,
    tile_rows: usize,
    b_tile: &mut [i8; 16 * TILE_BYTES],
    scales: &mut [f32; TILE_N],
    w_buf: &mut [i8; 256],
) -> Result<(), K3Error> {
    let quant = ctx.weights.quant();
    b_tile[..ctx.k_chunks * TILE_BYTES].fill(0);
    for (j, scale_slot) in scales.iter_mut().enumerate().take(tile_rows) {
        let r = r_base + j;
        let blk_idx = r * ctx.blocks_per_row + blk;
        let byte_start = blk_idx * ctx.block_bytes;
        let block_raw = &ctx.raw_bytes[byte_start..byte_start + ctx.block_bytes];

        let (w_slice, scale) = unpack_bitlinear_block_i8(
            quant,
            block_raw,
            ctx.weights,
            byte_start,
            ctx.raw_bytes.len(),
            ctx.i2_s_scale,
            w_buf,
        )?;

        *scale_slot = scale;
        for ch in 0..ctx.k_chunks {
            let w_chunk = &w_slice[ch * TILE_K..(ch + 1) * TILE_K];
            let ch_base = ch * TILE_BYTES;
            b_tile[ch_base + j * TILE_K..ch_base + (j + 1) * TILE_K].copy_from_slice(w_chunk);
        }
    }
    Ok(())
}

/// Computes matrix-vector multiplication for `BitLinear` layers using A100 IME (`smt.vmadot`) acceleration.
///
/// Supports `QuantType::TQ1_0`, `QuantType::TQ2_0`, `QuantType::Q8_0`, and `QuantType::I2_S` weights
/// with on-the-fly unpacking.
/// Intermediate dot-product accumulation in `i32` is bit-identical to [`bitlinear_i8_rvv`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if quantization is unsupported or dimensions mismatch.
pub fn bitlinear_i8_ime(
    out: &mut [f32],
    weights: &TensorView<'_>,
    act_i8: &[i8],
    act_scale: f32,
) -> Result<(), K3Error> {
    let (rows, cols, block_elems, block_bytes) =
        validate_bitlinear_dimensions(out.len(), weights, act_i8.len())?;
    let blocks_per_row = cols / block_elems;
    let raw_bytes = weights.as_bytes();
    let quant = weights.quant();
    let i2_s_scale = if quant == QuantType::I2_S {
        read_i2_s_trailer_scale(&raw_bytes[rows * blocks_per_row * block_bytes..])
    } else {
        0.0_f32
    };
    let k_chunks = block_elems / TILE_K; // 16 for TQ1/TQ2, 8 for I2_S, 2 for Q8_0
    let pack_ctx = BitLinearPackCtx {
        weights,
        raw_bytes,
        blocks_per_row,
        block_bytes,
        k_chunks,
        i2_s_scale,
    };

    out.fill(0.0);

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    let hw_ime = is_vlen_1024();

    let mut a_tile = [0_i8; 16 * TILE_BYTES];
    let mut b_tile = [0_i8; 16 * TILE_BYTES];
    let mut w_buf = [0_i8; 256];
    let mut scales = [0.0_f32; TILE_N];
    let mut ime_calls = 0_u64;

    for r_base in (0..rows).step_by(TILE_N) {
        let tile_rows = (rows - r_base).min(TILE_N);

        for blk in 0..blocks_per_row {
            let act_sub = &act_i8[blk * block_elems..(blk + 1) * block_elems];
            pack_bitlinear_a_tile(act_sub, k_chunks, &mut a_tile);
            pack_bitlinear_b_tile(
                &pack_ctx,
                r_base,
                blk,
                tile_rows,
                &mut b_tile,
                &mut scales,
                &mut w_buf,
            )?;

            // 3. Compute 8x8 Tile Dot Product
            let c = {
                #[cfg(all(target_arch = "riscv64", not(miri)))]
                if hw_ime {
                    let mut c_hw = [0_i32; TILE_C];
                    // SAFETY: `a_tile` and `b_tile` have at least `k_chunks * TILE_BYTES` initialized bytes,
                    // `c` has space for 64 i32 values, and `is_vlen_1024()` confirmed A100 execution.
                    unsafe {
                        tile_dot_ime(
                            a_tile.as_ptr(),
                            b_tile.as_ptr(),
                            k_chunks,
                            c_hw.as_mut_ptr(),
                        );
                    }
                    c_hw
                } else {
                    let mut c_rvv = [0_i32; TILE_C];
                    tile_dot_rvv_rows(
                        &a_tile[..k_chunks * TILE_BYTES],
                        &b_tile[..k_chunks * TILE_BYTES],
                        k_chunks,
                        1,
                        &mut c_rvv,
                    );
                    c_rvv
                }
                #[cfg(any(not(target_arch = "riscv64"), miri))]
                {
                    tile_dot_scalar(
                        &a_tile[..k_chunks * TILE_BYTES],
                        &b_tile[..k_chunks * TILE_BYTES],
                        k_chunks,
                    )
                }
            };

            ime_calls += u64::try_from(k_chunks).unwrap_or(0);

            // 4. Accumulate scaled contribution for each row
            for j in 0..tile_rows {
                let dot_i32 = c[j]; // Row 0 of A against Row j of B
                let effective_scale = scales[j] * act_scale;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "intermediate dot_i32 fits within 24-bit mantissa precision"
                )]
                {
                    out[r_base + j] += (dot_i32 as f32) * effective_scale;
                }
            }
        }
    }

    IME_TILE_CALLS.fetch_add(ime_calls, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    #[inline(never)]
    fn pin_to_a100_for_test() -> bool {
        const SYS_OPENAT: isize = 56;
        const SYS_CLOSE: isize = 57;
        const SYS_WRITE: isize = 64;
        const SYS_SCHED_SETAFFINITY: isize = 122;
        const SYS_SCHED_GETAFFINITY: isize = 123;
        const SYS_GETTID: isize = 178;
        const AT_FDCWD: isize = -100;
        const O_WRONLY: isize = 1;

        // SAFETY: Scalar-only, heap-free Linux `riscv64` syscalls so the stack frame size does not
        // depend on `vlenb` across the `X100` (`vlenb = 32`) -> `A100` (`vlenb = 128`) boundary.
        unsafe {
            let tid: isize;
            core::arch::asm!(
                "ecall",
                in("a7") SYS_GETTID,
                lateout("a0") tid,
                options(nostack),
            );
            if tid <= 0 {
                return false;
            }

            // Conditional `/proc/set_ai_thread` registration for vendor HMP kernels (ignored if absent).
            let path = b"/proc/set_ai_thread\0";
            let fd: isize;
            core::arch::asm!(
                "ecall",
                in("a7") SYS_OPENAT,
                in("a0") AT_FDCWD,
                in("a1") path.as_ptr(),
                in("a2") O_WRONLY,
                in("a3") 0_isize,
                lateout("a0") fd,
                options(nostack),
            );
            if fd >= 0 {
                let mut buf = [0_u8; 32];
                let mut tmp = [0_u8; 32];
                let mut val = tid;
                let mut i = 0_usize;
                while val > 0 {
                    tmp[i] = b'0' + u8::try_from(val % 10).unwrap_or(0);
                    val /= 10;
                    i += 1;
                }
                for j in 0..i {
                    buf[j] = tmp[i - 1 - j];
                }
                buf[i] = b'\n';
                core::arch::asm!(
                    "ecall",
                    in("a7") SYS_WRITE,
                    in("a0") fd,
                    in("a1") buf.as_ptr(),
                    in("a2") i + 1,
                    lateout("a0") _,
                    options(nostack),
                );
                core::arch::asm!(
                    "ecall",
                    in("a7") SYS_CLOSE,
                    in("a0") fd,
                    lateout("a0") _,
                    options(nostack),
                );
            }

            let expected_mask: u64 = 1_u64 << 8;
            let set_rc: isize;
            core::arch::asm!(
                "ecall",
                in("a7") SYS_SCHED_SETAFFINITY,
                in("a0") 0_isize,
                in("a1") size_of::<u64>(),
                in("a2") core::ptr::addr_of!(expected_mask),
                lateout("a0") set_rc,
                options(nostack),
            );
            if set_rc < 0 {
                return false;
            }

            let mut observed_mask: u64 = 0;
            let get_rc: isize;
            core::arch::asm!(
                "ecall",
                in("a7") SYS_SCHED_GETAFFINITY,
                in("a0") 0_isize,
                in("a1") size_of::<u64>(),
                in("a2") core::ptr::addr_of_mut!(observed_mask),
                lateout("a0") get_rc,
                options(nostack),
            );
            if get_rc < 0 || observed_mask != expected_mask {
                return false;
            }
        }

        vlen_bytes() == 128
    }

    #[expect(clippy::cast_possible_truncation, reason = "bounded modulo 17")]
    fn fill(len: usize, seed: usize) -> Vec<i8> {
        (0..len)
            .map(|i| (((i * 7 + seed * 13) % 17) as i8) - 8)
            .collect()
    }

    #[inline(never)]
    fn ime_vector_and_scalar_paths_body() {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        assert!(ime_probe_exec());
        let (rows_m, cols_n, depth_k) = (6, 12, 64);
        let lhs = fill(rows_m * depth_k, 1);
        let rhs = fill(cols_n * depth_k, 2);
        let (ap, bp) = (
            pack_tiles(&lhs, rows_m, depth_k),
            pack_tiles(&rhs, cols_n, depth_k),
        );
        let mut ime = vec![0_i32; tile_count(rows_m) * TILE_M * tile_count(cols_n) * TILE_N];
        let stride = tile_count(cols_n) * TILE_N;
        gemm_i8_ime(
            &ap,
            tile_count(rows_m),
            &bp,
            0..tile_count(cols_n),
            depth_k / TILE_K,
            |mt, nt, tile| {
                for i in 0..TILE_M {
                    for j in 0..TILE_N {
                        ime[(mt * TILE_M + i) * stride + nt * TILE_N + j] = tile[i * TILE_N + j];
                    }
                }
            },
        );
        let mut vec_out = vec![0_i32; rows_m * cols_n];
        gemm_i8_vector(&lhs, rows_m, &rhs, 0..cols_n, depth_k, |r, col, val| {
            vec_out[r * cols_n + col] = val;
        });
        for r in 0..rows_m {
            for col in 0..cols_n {
                let exact = dot_i8_scalar(
                    &lhs[r * depth_k..(r + 1) * depth_k],
                    &rhs[col * depth_k..(col + 1) * depth_k],
                );
                assert_eq!(vec_out[r * cols_n + col], exact);
                assert_eq!(ime[r * stride + col], exact);
            }
        }
        assert!(ime_vmadot_count() > 0);
        assert!(vector_dot_count() > 0);
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    #[inline(never)]
    fn a100_ime_worker_entry() -> Result<(), &'static str> {
        if !pin_to_a100_for_test() {
            return Err("failed to pin thread to A100 core 8 with vlenb = 128");
        }
        ime_vector_and_scalar_paths_body();
        Ok(())
    }

    #[test]
    fn ime_vector_and_scalar_paths_are_bit_identical() {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            // Execute on a fresh thread pinned before entering the vector/IME body so prologue and
            // epilogue run in the same `vlenb = 128` domain without pinning the test runner thread.
            let handle = std::thread::Builder::new()
                .name("a100-ime-test".to_owned())
                .spawn(a100_ime_worker_entry)
                .expect("spawn A100 IME test thread");
            handle
                .join()
                .expect("A100 IME test thread panicked")
                .expect("A100 affinity/IME verification failed");
        }
        #[cfg(any(not(target_arch = "riscv64"), miri))]
        {
            ime_vector_and_scalar_paths_body();
        }
    }

    #[test]
    fn pack_tiles_pads_and_orders_rows() {
        let src: Vec<i8> = (0..32).collect();
        let packed = pack_tiles(&src, 2, 16);
        assert_eq!(packed.len(), TILE_BYTES);
        assert_eq!(&packed[..32], &src[..]);
        assert!(packed[32..].iter().all(|&v| v == 0));

        let aligned = pack_tiles_aligned128(&src, 2, 16);
        assert_eq!(aligned.len(), 1);
        assert_eq!(aligned.as_ptr() as usize % 128, 0);
        assert_eq!(Aligned128::slice_as_i8(&aligned), packed.as_slice());
    }

    #[test]
    fn tile_dot_rows_and_rvv_fallback_match_scalar() {
        let lhs = fill(5 * 32, 3);
        let rhs = fill(8 * 32, 7);
        let ap = pack_tiles_aligned128(&lhs, 5, 32);
        let bp = pack_tiles_aligned128(&rhs, 8, 32);
        let a_i8 = Aligned128::slice_as_i8(&ap);
        let b_i8 = Aligned128::slice_as_i8(&bp);

        let full = tile_dot_scalar(a_i8, b_i8, 2);
        let mut partial = [0_i32; TILE_C];
        tile_dot_scalar_rows(a_i8, b_i8, 2, 5, &mut partial);
        assert_eq!(&partial[..5 * TILE_N], &full[..5 * TILE_N]);
        assert!(partial[5 * TILE_N..].iter().all(|&v| v == 0));

        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            let rvv_full = tile_dot_rvv(a_i8, b_i8, 2);
            assert_eq!(rvv_full, full);
            let mut rvv_partial = [0_i32; TILE_C];
            tile_dot_rvv_rows(a_i8, b_i8, 2, 5, &mut rvv_partial);
            assert_eq!(rvv_partial, partial);
        }
    }

    #[test]
    fn bitlinear_i8_i2_s_and_convert_to_tq2_0() {
        let rows = 3_usize;
        let cols = I2_S_BLOCK_ELEMENTS * 2;
        let blocks_per_row = 2_usize;
        let payload_len = rows * blocks_per_row * I2_S_BLOCK_BYTES;
        let mut raw = vec![0_u8; payload_len + crate::quant::I2_S_SCALE_TRAILER_BYTES];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * I2_S_BLOCK_BYTES;
                for gp in 0..I2_S_BLOCK_BYTES {
                    let t0 = u8::try_from((r + gp) % 3).unwrap();
                    let t1 = u8::try_from((b + gp + 1) % 3).unwrap();
                    let t2 = u8::try_from((r + b + gp) % 3).unwrap();
                    let t3 = u8::try_from((gp + 2) % 3).unwrap();
                    raw[off + gp] = (t0 << 6) | (t1 << 4) | (t2 << 2) | t3;
                }
            }
        }
        raw[payload_len..payload_len + 4].copy_from_slice(&0.25_f32.to_le_bytes());

        let dims = [cols, rows];
        let view = TensorView::from_bytes("i2s_w", QuantType::I2_S, &dims, 0, &raw)
            .expect("valid I2_S view");
        let act_i8: Vec<i8> = (0..cols)
            .map(|i| i8::try_from(i % 15).unwrap() - 7)
            .collect();
        let act_scale = 0.5_f32;

        let mut out_rvv = vec![0.0_f32; rows];
        let mut out_ime = vec![0.0_f32; rows];
        bitlinear_i8_rvv(&mut out_rvv, &view, &act_i8, act_scale).unwrap();
        bitlinear_i8_ime(&mut out_ime, &view, &act_i8, act_scale).unwrap();
        assert_eq!(out_rvv, out_ime);

        // Verify against dequantized oracle
        let mut w_f32 = vec![0.0_f32; cols];
        for (r, &got) in out_rvv.iter().enumerate() {
            crate::quant::dequantize_tensor_row(&view, r, &mut w_f32).unwrap();
            let expected: f32 = w_f32
                .iter()
                .zip(&act_i8)
                .map(|(&wf, &ai)| wf * (f32::from(ai) * act_scale))
                .sum();
            assert!((got - expected).abs() < 1e-4);
        }

        // Convert two I2_S blocks to TQ2_0 and verify identical unpacked trits
        let blk0: &[u8; I2_S_BLOCK_BYTES] = raw[0..32].try_into().unwrap();
        let blk1: &[u8; I2_S_BLOCK_BYTES] = raw[32..64].try_into().unwrap();
        let mut tq2 = [0_u8; TQ2_0_BLOCK_BYTES];
        convert_i2_s_blocks_to_tq2_0(blk0, blk1, 0x3800, &mut tq2); // 0.5_f16
        let mut unpacked_tq2 = [0_i8; TQ2_0_BLOCK_ELEMENTS];
        let scale = unpack_tq2_0_block_i8(&tq2, &mut unpacked_tq2);
        assert!((scale - 0.5).abs() < 1e-6);

        let mut expected0 = [0_i8; I2_S_BLOCK_ELEMENTS];
        let mut expected1 = [0_i8; I2_S_BLOCK_ELEMENTS];
        unpack_i2_s_block_i8(blk0, &mut expected0);
        unpack_i2_s_block_i8(blk1, &mut expected1);
        assert_eq!(&unpacked_tq2[..128], &expected0[..]);
        assert_eq!(&unpacked_tq2[128..], &expected1[..]);
    }

    #[test]
    fn ggml_tq1_0_and_tq2_0_exact_byte_layout_and_ime_override() {
        // Independent ggml-quants.c scalar oracle for TQ1_0 (qs[0..48], qh[48..52], d[52..54])
        const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
        let mut blk_tq1 = [0_u8; TQ1_0_BLOCK_BYTES];
        for (i, slot) in blk_tq1[..52].iter_mut().enumerate() {
            *slot = u8::try_from((i * 41 + 17) % 256).unwrap();
        }
        blk_tq1[52..54].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5_f16

        let mut expected_tq1 = [0_i8; TQ1_0_BLOCK_ELEMENTS];
        let mut idx = 0_usize;
        // qs[0..32]
        for &pow in POW3.iter().take(5) {
            for &b in blk_tq1.iter().take(32) {
                let q = b.wrapping_mul(pow);
                let xi = i8::try_from((u16::from(q) * 3) >> 8).unwrap();
                expected_tq1[idx] = xi - 1;
                idx += 1;
            }
        }
        // qs[32..48]
        for &pow in POW3.iter().take(5) {
            for &b in &blk_tq1[32..48] {
                let q = b.wrapping_mul(pow);
                let xi = i8::try_from((u16::from(q) * 3) >> 8).unwrap();
                expected_tq1[idx] = xi - 1;
                idx += 1;
            }
        }
        // qh[0..4] = blk_tq1[48..52]
        for &pow in POW3.iter().take(4) {
            for &b in &blk_tq1[48..52] {
                let q = b.wrapping_mul(pow);
                let xi = i8::try_from((u16::from(q) * 3) >> 8).unwrap();
                expected_tq1[idx] = xi - 1;
                idx += 1;
            }
        }
        assert_eq!(idx, 256);

        let mut got_tq1 = [0_i8; TQ1_0_BLOCK_ELEMENTS];
        let scale_tq1 = unpack_tq1_0_block_i8(&blk_tq1, &mut got_tq1);
        assert!((scale_tq1 - 0.5).abs() < 1e-6);
        assert_eq!(got_tq1, expected_tq1);

        // Independent ggml-quants.c scalar oracle for TQ2_0 (qs[0..64], d[64..66])
        let mut blk_tq2 = [0_u8; TQ2_0_BLOCK_BYTES];
        for (i, slot) in blk_tq2[..64].iter_mut().enumerate() {
            *slot = u8::try_from((i * 29 + 5) % 256).unwrap();
        }
        blk_tq2[64..66].copy_from_slice(&0x3C00_u16.to_le_bytes()); // 1.0_f16

        let mut expected_tq2 = [0_i8; TQ2_0_BLOCK_ELEMENTS];
        for j in [0_usize, 32] {
            for l in 0..4 {
                for m in 0..32 {
                    let q = i8::try_from((blk_tq2[j + m] >> (l * 2)) & 0x03).unwrap();
                    expected_tq2[j * 4 + l * 32 + m] = q - 1;
                }
            }
        }
        let mut got_tq2 = [0_i8; TQ2_0_BLOCK_ELEMENTS];
        let scale_tq2 = unpack_tq2_0_block_i8(&blk_tq2, &mut got_tq2);
        assert!((scale_tq2 - 1.0).abs() < 1e-6);
        assert_eq!(got_tq2, expected_tq2);

        // Runtime IME override contract (`set_ime_enabled(false)` disables `has_ime` & `should_use_ime_for_batch`)
        let prev = is_ime_enabled();
        set_ime_enabled(false);
        assert!(!is_ime_enabled());
        assert!(!has_ime());
        assert!(!should_use_ime_for_batch(16));
        set_ime_enabled(prev);
        assert_eq!(is_ime_enabled(), prev);
    }
}

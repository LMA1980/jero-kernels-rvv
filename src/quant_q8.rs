//! Activation quantization (`BlockQ8_0`, `BlockQ8K`) and direct integer `Q*_x_Q8` multi-row
//! `M = 1` GEMV kernels for VLA RVV 1.0 (`VLEN=128/256/1024`) and portable scalar fallback.

use jero_core::{
    K3Error, QuantType, SCRATCH_ALIGNMENT, ScratchScope, ScratchWorkspace, TensorView,
};

#[cfg(not(miri))]
use rayon::prelude::*;

#[cfg(any(not(target_arch = "aarch64"), miri))]
use crate::f16_to_f32_finite;
#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
use crate::ime::unpack_tq2_0_block_i8;
use crate::ime::{
    TQ1_0_BLOCK_BYTES, TQ1_0_BLOCK_ELEMENTS, TQ2_0_BLOCK_BYTES, TQ2_0_BLOCK_ELEMENTS, dot_i8_vector,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
use crate::quant::KVALUES_IQ4NL;
use crate::quant::{
    I2_S_BLOCK_BYTES, I2_S_BLOCK_ELEMENTS, IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMENTS,
    Q2_K_BLOCK_BYTES, Q2_K_BLOCK_ELEMENTS, Q3_K_BLOCK_BYTES, Q3_K_BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_ELEMENTS, Q4_1_BLOCK_BYTES, Q4_1_BLOCK_ELEMENTS, Q5_0_BLOCK_BYTES,
    Q5_0_BLOCK_ELEMENTS, Q5_1_BLOCK_BYTES, Q5_1_BLOCK_ELEMENTS, Q5_K_BLOCK_BYTES,
    Q5_K_BLOCK_ELEMENTS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMENTS, read_i2_s_trailer_scale, unpack_i2_s_block_i8, unpack_iq4_nl_block_i8,
    unpack_q2_k_block_i8, unpack_q3_k_block_i8, unpack_q4_1_block_i8, unpack_q5_1_block_i8,
    validate_q5_k_dimensions, validate_q6_k_dimensions, validate_q8_0_dimensions,
    validate_quant_matvec_dimensions,
};
use crate::{Q4_K_M_BLOCK_BYTES, Q4_K_M_BLOCK_ELEMENTS, validate_q4_k_m_dimensions};

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn f16_to_f32_fast(bits: u16) -> f32 {
    let b = u32::from(bits);
    let exp = (b >> 10) & 0x1f;
    if exp.wrapping_sub(1) < 30 {
        let sign = (b & 0x8000) << 16;
        let mant = b & 0x03ff;
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    } else {
        f16_to_f32_finite(bits)
    }
}

/// Number of scalar elements in a single `BlockQ8K` activation super-block.
pub const Q8_K_BLOCK_ELEMENTS: usize = 256;

/// Stack scratch capacity in `BlockQ8_0` blocks (`128 * 32 = 4096` elements, ~4.6 KiB) for
/// zero-allocation `M = 1` `vec_dot` calls.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) const Q8_0_STACK_BLOCKS: usize = 128;

/// Stack scratch capacity in `BlockQ8K` super-blocks (`32 * 256 = 8192` elements, ~9.3 KiB) for
/// zero-allocation `M = 1` K-quant `vec_dot` calls.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) const Q8_K_STACK_BLOCKS: usize = 32;

/// Symmetrically quantized 32-element activation block (`f32` scale + `32 x i8`) used by
/// direct integer `Q4_0`/`Q5_0`/`Q8_0` x `Q8_0` `M = 1` GEMV kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_0 {
    /// Positive block scale (`absmax / 127.0`), or `0.0` for all-zero / non-finite blocks.
    pub d: f32,
    /// Symmetrically quantized signed 8-bit activation values in `[-127, 127]`.
    pub qs: [i8; Q8_0_BLOCK_ELEMENTS],
}

impl BlockQ8_0 {
    /// Zero-initialized `BlockQ8_0` constant for stack scratch buffers.
    pub const ZERO: Self = Self {
        d: 0.0,
        qs: [0; Q8_0_BLOCK_ELEMENTS],
    };
}

impl Default for BlockQ8_0 {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Symmetrically quantized 256-element activation super-block (`f32` scale + `256 x i8` +
/// `[i16; 16]` sub-block sums) used by direct integer `Q*_K` and ternary `M = 1` GEMV kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8K {
    /// Positive super-block scale (`absmax / 127.0`), or `0.0` for all-zero blocks.
    pub d: f32,
    /// Symmetrically quantized signed 8-bit activations across 256 elements in `[-127, 127]`.
    pub qs: [i8; Q8_K_BLOCK_ELEMENTS],
    /// Precomputed 16-element sub-block integer sums (`bsums[j] = sum(qs[16*j..16*(j+1)])`).
    pub bsums: [i16; 16],
}

impl BlockQ8K {
    /// Zero-initialized `BlockQ8K` constant for stack scratch buffers.
    pub const ZERO: Self = Self {
        d: 0.0,
        qs: [0; Q8_K_BLOCK_ELEMENTS],
        bsums: [0; 16],
    };
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self::ZERO
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "24-bit significand matches GGML integer-to-f32 block accumulation semantics"
)]
const fn i32_to_f32(val: i32) -> f32 {
    val as f32
}

#[cfg(any(test, not(target_arch = "aarch64"), miri))]
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped strictly to [-127.0, 127.0] before i8 conversion"
)]
fn round_scaled_to_i8(val: f32, inv_scale: f32) -> i8 {
    if val.is_finite() {
        (val * inv_scale).round().clamp(-127.0, 127.0) as i8
    } else {
        0
    }
}

#[inline]
fn validate_activation_input(
    name: &str,
    x_len: usize,
    out_len_hint: usize,
    block_elems: usize,
) -> Result<usize, K3Error> {
    if x_len == 0 || x_len % block_elems != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: x_len * size_of::<f32>(),
            buffer_len: out_len_hint,
            reason: format!(
                "{name}: input length {x_len} must be a positive multiple of {block_elems}"
            ),
        });
    }
    Ok(x_len / block_elems)
}

#[inline]
fn validate_activation_quant_slice(
    name: &str,
    x_len: usize,
    out_len: usize,
    block_elems: usize,
) -> Result<usize, K3Error> {
    let n_blocks = validate_activation_input(name, x_len, out_len, block_elems)?;
    if out_len != n_blocks {
        return Err(K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: x_len * size_of::<f32>(),
            buffer_len: out_len,
            reason: format!("{name}: output block count {out_len} != expected {n_blocks}"),
        });
    }
    Ok(n_blocks)
}

const Q8_0_BLOCK_F32S: usize = size_of::<BlockQ8_0>() / size_of::<f32>();
const Q8_K_BLOCK_F32S: usize = size_of::<BlockQ8K>() / size_of::<f32>();

const _: () = {
    assert!(size_of::<BlockQ8_0>() == size_of::<f32>() + Q8_0_BLOCK_ELEMENTS);
    assert!(size_of::<BlockQ8_0>() % size_of::<f32>() == 0);
    assert!(align_of::<BlockQ8_0>() == align_of::<f32>());
    assert!(align_of::<BlockQ8_0>() <= SCRATCH_ALIGNMENT);
    assert!(
        size_of::<BlockQ8K>() == size_of::<f32>() + Q8_K_BLOCK_ELEMENTS + 16 * size_of::<i16>()
    );
    assert!(size_of::<BlockQ8K>() % size_of::<f32>() == 0);
    assert!(align_of::<BlockQ8K>() == align_of::<f32>());
    assert!(align_of::<BlockQ8K>() <= SCRATCH_ALIGNMENT);
};

#[inline]
fn f32_scratch_as_blocks_mut<B>(raw: &mut [f32], n_blocks: usize) -> &mut [B] {
    assert_eq!(
        size_of_val(raw),
        n_blocks * size_of::<B>(),
        "scratch slice byte length mismatch for quantized block buffer"
    );
    assert_eq!(
        raw.as_ptr() as usize % align_of::<B>(),
        0,
        "scratch slice alignment mismatch for quantized block buffer"
    );
    // SAFETY: `raw` originates from `ScratchWorkspace`/`ScratchScope::alloc_f32` (`128B`
    // aligned >= `align_of::<B>()`), holds `n_blocks * size_of::<B>()` exclusively borrowed bytes,
    // and both `BlockQ8_0` and `BlockQ8K` are `#[repr(C)]` zero-padding scalar-field structs.
    unsafe { core::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<B>(), n_blocks) }
}

#[inline]
fn scratch_f32_elem_count(
    name: &str,
    n_blocks: usize,
    f32s_per_block: usize,
) -> Result<usize, K3Error> {
    n_blocks
        .checked_mul(f32s_per_block)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: usize::MAX,
            buffer_len: 0,
            reason: format!("{name}: scratch block buffer element count overflow"),
        })
}

#[cfg(any(test, not(target_arch = "aarch64"), miri))]
#[inline]
fn quantize_block_q8_0_scalar(x: &[f32], blk: &mut BlockQ8_0) {
    let amax = x
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f32, |acc, v| acc.max(v.abs()));
    if amax == 0.0 || !amax.is_finite() {
        *blk = BlockQ8_0::ZERO;
        return;
    }
    let d = amax / 127.0_f32;
    let inv_scale = 127.0_f32 / amax;
    blk.d = d;
    for (dst, &src) in blk.qs.iter_mut().zip(x.iter()) {
        *dst = round_scaled_to_i8(src, inv_scale);
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn finite_absmax_rvv(x: &[f32]) -> f32 {
    let ptr_x = x.as_ptr();
    let rem = x.len();
    if rem == 0 {
        return 0.0;
    }
    let zero_f = 0.0_f32;
    let fmax = f32::MAX;
    let amax: f32;
    // SAFETY: `x` holds `rem` readable `f32` elements; `vmfle.vf v0, |x|, f32::MAX` yields `1`
    // strictly for finite lanes and replaces non-finite lanes (`NaN`, `+-Inf`) with `0.0` prior to
    // `vfredmax.vs` across strip-mined `e32, m4` (`VLEN >= 128` safe).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.s.f v2, {z}",
            "2:",
            "vsetvli {vl}, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({px})",
            "vfabs.v v12, v8",
            "vmfle.vf v0, v12, {fmax}",
            "vfmv.v.f v16, {z}",
            "vmerge.vvm v12, v16, v12, v0",
            "vfredmax.vs v2, v12, v2",
            "slli t0, {vl}, 2",
            "add {px}, {px}, t0",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {amax}, v2",
            px = inout(reg) ptr_x => _,
            rem = inout(reg) rem => _,
            z = in(freg) zero_f,
            fmax = in(freg) fmax,
            amax = out(freg) amax,
            vl = out(reg) _,
            out("t0") _,
            out("v0") _,
            out("v2") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack, readonly),
        );
    }
    amax
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn quantize_block_q8_0_rvv(x: &[f32], blk: &mut BlockQ8_0) {
    let amax = finite_absmax_rvv(x);
    if !amax.is_finite() || amax == 0.0 {
        *blk = BlockQ8_0::ZERO;
        return;
    }

    let inv_scale = 127.0_f32 / amax;
    if !inv_scale.is_finite() {
        quantize_block_q8_0_scalar(x, blk);
        return;
    }
    blk.d = amax / 127.0_f32;
    let ptr_x2 = x.as_ptr();
    let ptr_q = blk.qs.as_mut_ptr();
    let rem2 = Q8_0_BLOCK_ELEMENTS;
    let zero_f = 0.0_f32;
    let fmax = f32::MAX;
    let min_q = -127.0_f32;
    let max_q = 127.0_f32;
    // SAFETY: `x` has 32 readable `f32`s and `blk.qs` has 32 writable `i8`s; `vmfle.vf` +
    // `vmerge.vvm` zeroes non-finite lanes (`NaN`, `+-Inf`) prior to scaling and clamping to
    // `[-127.0, 127.0]`. `csrrwi {saved_frm}, frm, 4` selects `RMM` (ties-away-from-zero matching
    // `f32::round`) and restores the caller's `frm`. `e32,m4` -> `e16,m2` -> `e8,m1` groups are
    // strictly disjoint and `VLEN >= 128` safe.
    unsafe {
        core::arch::asm!(
            "csrr {saved_frm}, frm",
            "2:",
            "vsetvli {vl}, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({px})",
            "vfabs.v v12, v8",
            "vmfle.vf v0, v12, {fmax}",
            "vfmv.v.f v16, {z}",
            "vmerge.vvm v8, v16, v8, v0",
            "vfmul.vf v8, v8, {inv_s}",
            "vfmax.vf v8, v8, {min_q}",
            "vfmin.vf v8, v8, {max_q}",
            "csrrwi zero, frm, 4",
            "vfcvt.x.f.v v8, v8",
            "csrw frm, {saved_frm}",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vnsra.wi v4, v8, 0",
            "vsetvli zero, {vl}, e8, m1, ta, ma",
            "vnsra.wi v2, v4, 0",
            "vse8.v v2, ({pq})",
            "slli t0, {vl}, 2",
            "add {px}, {px}, t0",
            "add {pq}, {pq}, {vl}",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            px = inout(reg) ptr_x2 => _,
            pq = inout(reg) ptr_q => _,
            rem = inout(reg) rem2 => _,
            z = in(freg) zero_f,
            fmax = in(freg) fmax,
            inv_s = in(freg) inv_scale,
            min_q = in(freg) min_q,
            max_q = in(freg) max_q,
            saved_frm = out(reg) _,
            vl = out(reg) _,
            out("t0") _,
            out("v0") _,
            out("v2") _,
            out("v4") _,
            out("v5") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack),
        );
    }
}

/// Quantizes `x` into `Q8_0` activation blocks (`32` elements/block) in caller-provided scratch.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty, not a multiple of `32`, or
/// `out.len() != x.len() / 32`.
pub fn quantize_row_q8_0_f32(x: &[f32], out: &mut [BlockQ8_0]) -> Result<(), K3Error> {
    let _n_blocks = validate_activation_quant_slice(
        "quantize_row_q8_0_f32",
        x.len(),
        out.len(),
        Q8_0_BLOCK_ELEMENTS,
    )?;
    for (chunk, blk) in x.chunks_exact(Q8_0_BLOCK_ELEMENTS).zip(out.iter_mut()) {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            quantize_block_q8_0_rvv(chunk, blk);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            crate::aarch64_m5::quantize_block_q8_0_neon(chunk, blk);
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            quantize_block_q8_0_scalar(chunk, blk);
        }
    }
    Ok(())
}

/// Alias for [`quantize_row_q8_0_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid or mismatched slice lengths.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) -> Result<(), K3Error> {
    quantize_row_q8_0_f32(x, out)
}

/// Quantizes `x` into `BlockQ8_0` blocks carved from `scratch` with zero heap allocations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty, not a multiple of `32`, or exceeds
/// `scratch` remaining capacity.
pub fn quantize_row_q8_0_in_scratch<'a>(
    x: &[f32],
    scratch: &'a mut ScratchWorkspace,
) -> Result<&'a [BlockQ8_0], K3Error> {
    let n_blocks = validate_activation_input(
        "quantize_row_q8_0_in_scratch",
        x.len(),
        0,
        Q8_0_BLOCK_ELEMENTS,
    )?;
    let f32_len =
        scratch_f32_elem_count("quantize_row_q8_0_in_scratch", n_blocks, Q8_0_BLOCK_F32S)?;
    let raw = scratch.alloc_f32(f32_len)?;
    let blocks = f32_scratch_as_blocks_mut::<BlockQ8_0>(raw, n_blocks);
    quantize_row_q8_0_f32(x, blocks)?;
    Ok(blocks)
}

/// Quantizes `x` into `BlockQ8_0` blocks carved from `scope` with zero heap allocations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty, not a multiple of `32`, or exceeds
/// `scope` remaining capacity.
pub fn quantize_row_q8_0_in_scope<'a>(
    x: &[f32],
    scope: &'a ScratchScope<'_>,
) -> Result<&'a [BlockQ8_0], K3Error> {
    let n_blocks = validate_activation_input(
        "quantize_row_q8_0_in_scope",
        x.len(),
        0,
        Q8_0_BLOCK_ELEMENTS,
    )?;
    let f32_len = scratch_f32_elem_count("quantize_row_q8_0_in_scope", n_blocks, Q8_0_BLOCK_F32S)?;
    let raw = scope.alloc_f32(f32_len)?;
    let blocks = f32_scratch_as_blocks_mut::<BlockQ8_0>(raw, n_blocks);
    quantize_row_q8_0_f32(x, blocks)?;
    Ok(blocks)
}

#[cfg(any(test, not(target_arch = "aarch64"), miri))]
#[inline]
fn quantize_block_q8_k_scalar(x: &[f32], blk: &mut BlockQ8K) {
    let amax = x
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f32, |acc, v| acc.max(v.abs()));
    if amax == 0.0 || !amax.is_finite() {
        *blk = BlockQ8K::ZERO;
        return;
    }
    let d = amax / 127.0_f32;
    let inv_scale = 127.0_f32 / amax;
    blk.d = d;
    for (sb, ((x_sub, q_sub), bsum_slot)) in x
        .chunks_exact(16)
        .zip(blk.qs.chunks_exact_mut(16))
        .zip(blk.bsums.iter_mut())
        .enumerate()
    {
        let _ = sb;
        let mut sub_sum = 0_i16;
        for (dst, &src) in q_sub.iter_mut().zip(x_sub.iter()) {
            let q = round_scaled_to_i8(src, inv_scale);
            *dst = q;
            sub_sum += i16::from(q);
        }
        *bsum_slot = sub_sum;
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn quantize_block_q8_k_rvv(x: &[f32], blk: &mut BlockQ8K) {
    let amax = finite_absmax_rvv(x);
    if !amax.is_finite() || amax == 0.0 {
        *blk = BlockQ8K::ZERO;
        return;
    }

    let inv_scale = 127.0_f32 / amax;
    if !inv_scale.is_finite() {
        quantize_block_q8_k_scalar(x, blk);
        return;
    }
    blk.d = amax / 127.0_f32;
    let ptr_x2 = x.as_ptr();
    let ptr_q = blk.qs.as_mut_ptr();
    let ptr_bs = blk.bsums.as_mut_ptr();
    let sb_rem = 16_usize;
    let zero_f = 0.0_f32;
    let fmax = f32::MAX;
    let min_q = -127.0_f32;
    let max_q = 127.0_f32;
    // SAFETY: `x` holds 256 readable `f32`s (`16 x 16`), `blk.qs` has 256 writable `i8`s, and
    // `blk.bsums` has 16 2-byte-aligned `i16`s. `vmfle.vf` + `vmerge.vvm` zeroes non-finite lanes
    // (`NaN`, `+-Inf`) prior to scaling, clamping to `[-127.0, 127.0]`, and rounding with `frm = RMM`
    // (`4`), guaranteeing `v4` (`i16`) equals `v2` (`i8`) and `sum(v4)` fits cleanly in `i16`
    // (`<= 2032`). All vector lengths are `16` at `e32,m4`/`e16,m2`/`e8,m1` (`<= VLMAX` on
    // `VLEN >= 128`).
    unsafe {
        core::arch::asm!(
            "csrr {saved_frm}, frm",
            "2:",
            "vsetivli zero, 16, e32, m4, ta, ma",
            "vle32.v v8, ({px})",
            "vfabs.v v12, v8",
            "vmfle.vf v0, v12, {fmax}",
            "vfmv.v.f v16, {z}",
            "vmerge.vvm v8, v16, v8, v0",
            "vfmul.vf v8, v8, {inv_s}",
            "vfmax.vf v8, v8, {min_q}",
            "vfmin.vf v8, v8, {max_q}",
            "csrrwi zero, frm, 4",
            "vfcvt.x.f.v v8, v8",
            "csrw frm, {saved_frm}",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vnsra.wi v4, v8, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vnsra.wi v2, v4, 0",
            "vse8.v v2, ({pq})",
            "vsetivli zero, 1, e16, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vredsum.vs v0, v4, v0",
            "vmv.x.s t0, v0",
            "sh t0, 0({pbs})",
            "addi {px}, {px}, 64",
            "addi {pq}, {pq}, 16",
            "addi {pbs}, {pbs}, 2",
            "addi {sb}, {sb}, -1",
            "bnez {sb}, 2b",
            px = inout(reg) ptr_x2 => _,
            pq = inout(reg) ptr_q => _,
            pbs = inout(reg) ptr_bs => _,
            sb = inout(reg) sb_rem => _,
            z = in(freg) zero_f,
            fmax = in(freg) fmax,
            inv_s = in(freg) inv_scale,
            min_q = in(freg) min_q,
            max_q = in(freg) max_q,
            saved_frm = out(reg) _,
            out("t0") _,
            out("v0") _,
            out("v2") _,
            out("v4") _,
            out("v5") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack),
        );
    }
}

/// Quantizes `x` into `BlockQ8K` activation super-blocks (`256` elements/block + 16-element
/// `bsums: [i16; 16]`) once per projection in caller-provided scratch.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty, not a multiple of `256`, or
/// `out.len() != x.len() / 256`.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) -> Result<(), K3Error> {
    let _n_blocks = validate_activation_quant_slice(
        "quantize_row_q8_k",
        x.len(),
        out.len(),
        Q8_K_BLOCK_ELEMENTS,
    )?;
    for (chunk, blk) in x.chunks_exact(Q8_K_BLOCK_ELEMENTS).zip(out.iter_mut()) {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            quantize_block_q8_k_rvv(chunk, blk);
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            crate::aarch64_m5::quantize_block_q8_k_neon(chunk, blk);
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            quantize_block_q8_k_scalar(chunk, blk);
        }
    }
    Ok(())
}

/// Quantizes `x` into `BlockQ8K` super-blocks carved from `scratch` with zero heap allocations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty, not a multiple of `256`, or exceeds
/// `scratch` remaining capacity.
pub fn quantize_row_q8_k_in_scratch<'a>(
    x: &[f32],
    scratch: &'a mut ScratchWorkspace,
) -> Result<&'a [BlockQ8K], K3Error> {
    let n_blocks = validate_activation_input(
        "quantize_row_q8_k_in_scratch",
        x.len(),
        0,
        Q8_K_BLOCK_ELEMENTS,
    )?;
    let f32_len =
        scratch_f32_elem_count("quantize_row_q8_k_in_scratch", n_blocks, Q8_K_BLOCK_F32S)?;
    let raw = scratch.alloc_f32(f32_len)?;
    let blocks = f32_scratch_as_blocks_mut::<BlockQ8K>(raw, n_blocks);
    quantize_row_q8_k(x, blocks)?;
    Ok(blocks)
}

/// Quantizes `x` into `BlockQ8K` super-blocks carved from `scope` with zero heap allocations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty, not a multiple of `256`, or exceeds
/// `scope` remaining capacity.
pub fn quantize_row_q8_k_in_scope<'a>(
    x: &[f32],
    scope: &'a ScratchScope<'_>,
) -> Result<&'a [BlockQ8K], K3Error> {
    let n_blocks = validate_activation_input(
        "quantize_row_q8_k_in_scope",
        x.len(),
        0,
        Q8_K_BLOCK_ELEMENTS,
    )?;
    let f32_len = scratch_f32_elem_count("quantize_row_q8_k_in_scope", n_blocks, Q8_K_BLOCK_F32S)?;
    let raw = scope.alloc_f32(f32_len)?;
    let blocks = f32_scratch_as_blocks_mut::<BlockQ8K>(raw, n_blocks);
    quantize_row_q8_k(x, blocks)?;
    Ok(blocks)
}

/// Reusable pre-quantized [`BlockQ8K`] activation buffer shared across multiple projections (`Q`/`K`/`V`,
/// `gate`/`up`) for zero-steady-state-allocation `M = 1` GEMV (`Q4_K`, `Q5_K`, `Q6_K`, `TQ1_0`,
/// `TQ2_0`).
#[derive(Clone, Debug, Default)]
pub struct QuantizedInputQ8K {
    blocks: Vec<BlockQ8K>,
    active_blocks: usize,
}

impl QuantizedInputQ8K {
    /// Creates an empty reusable `BlockQ8K` input buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates capacity for at least `cols` scalar `f32` elements (rounded up to `256`-element
    /// `Q8_K` blocks) so subsequent [`Self::quantize`] calls perform zero allocations.
    #[must_use]
    pub fn with_capacity_elements(cols: usize) -> Self {
        let cap = cols.div_ceil(Q8_K_BLOCK_ELEMENTS);
        Self {
            blocks: Vec::with_capacity(cap),
            active_blocks: 0,
        }
    }

    /// Allocates a new buffer and immediately quantizes `input` into `BlockQ8K` blocks.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `input` is empty or not a multiple of `256`.
    pub fn from_f32(input: &[f32]) -> Result<Self, K3Error> {
        let mut buf = Self::with_capacity_elements(input.len());
        buf.quantize_into(input)?;
        Ok(buf)
    }

    /// Quantizes `input` into internal reusable storage and returns `&[BlockQ8K]`.
    ///
    /// Steady-state calls with `input.len() / 256 <= capacity` reuse the existing buffer with
    /// zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `input` is empty or not a multiple of `256`.
    pub fn quantize(&mut self, input: &[f32]) -> Result<&[BlockQ8K], K3Error> {
        self.quantize_into(input)?;
        Ok(self.blocks())
    }

    /// Quantizes `input` into internal reusable storage with zero steady-state allocations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `input` is empty or not a multiple of `256`.
    pub fn quantize_into(&mut self, input: &[f32]) -> Result<(), K3Error> {
        let n_blocks = validate_activation_input(
            "QuantizedInputQ8K::quantize_into",
            input.len(),
            self.blocks.len(),
            Q8_K_BLOCK_ELEMENTS,
        )?;
        if self.blocks.len() < n_blocks {
            self.blocks.resize(n_blocks, BlockQ8K::ZERO);
        }
        quantize_row_q8_k(input, &mut self.blocks[..n_blocks])?;
        self.active_blocks = n_blocks;
        Ok(())
    }

    /// Returns the currently quantized `BlockQ8K` slice.
    #[must_use]
    pub fn blocks(&self) -> &[BlockQ8K] {
        &self.blocks[..self.active_blocks]
    }

    /// Alias for [`Self::blocks`].
    #[must_use]
    pub fn as_blocks(&self) -> &[BlockQ8K] {
        self.blocks()
    }

    /// Number of quantized `f32` elements currently held.
    #[must_use]
    pub const fn len_elements(&self) -> usize {
        self.active_blocks * Q8_K_BLOCK_ELEMENTS
    }

    /// Number of active `BlockQ8K` blocks currently held.
    #[must_use]
    pub const fn num_blocks(&self) -> usize {
        self.active_blocks
    }

    /// Returns `true` when no quantized blocks are currently active.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_blocks == 0
    }
}

/// Reusable pre-quantized [`BlockQ8_0`] activation buffer shared across multiple projections (`Q`/`K`/`V`,
/// `gate`/`up`) for zero-steady-state-allocation `M = 1` GEMV (`Q4_0`, `Q5_0`, `Q8_0`, `I2_S`).
#[derive(Clone, Debug, Default)]
pub struct QuantizedInputQ8_0 {
    blocks: Vec<BlockQ8_0>,
    active_blocks: usize,
}

impl QuantizedInputQ8_0 {
    /// Creates an empty reusable `BlockQ8_0` input buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates capacity for at least `cols` scalar `f32` elements (rounded up to `32`-element
    /// `Q8_0` blocks) so subsequent [`Self::quantize`] calls perform zero allocations.
    #[must_use]
    pub fn with_capacity_elements(cols: usize) -> Self {
        let cap = cols.div_ceil(Q8_0_BLOCK_ELEMENTS);
        Self {
            blocks: Vec::with_capacity(cap),
            active_blocks: 0,
        }
    }

    /// Allocates a new buffer and immediately quantizes `input` into `BlockQ8_0` blocks.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `input` is empty or not a multiple of `32`.
    pub fn from_f32(input: &[f32]) -> Result<Self, K3Error> {
        let mut buf = Self::with_capacity_elements(input.len());
        buf.quantize_into(input)?;
        Ok(buf)
    }

    /// Quantizes `input` into internal reusable storage and returns `&[BlockQ8_0]`.
    ///
    /// Steady-state calls with `input.len() / 32 <= capacity` reuse the existing buffer with
    /// zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `input` is empty or not a multiple of `32`.
    pub fn quantize(&mut self, input: &[f32]) -> Result<&[BlockQ8_0], K3Error> {
        self.quantize_into(input)?;
        Ok(self.blocks())
    }

    /// Quantizes `input` into internal reusable storage with zero steady-state allocations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `input` is empty or not a multiple of `32`.
    pub fn quantize_into(&mut self, input: &[f32]) -> Result<(), K3Error> {
        let n_blocks = validate_activation_input(
            "QuantizedInputQ8_0::quantize_into",
            input.len(),
            self.blocks.len(),
            Q8_0_BLOCK_ELEMENTS,
        )?;
        if self.blocks.len() < n_blocks {
            self.blocks.resize(n_blocks, BlockQ8_0::ZERO);
        }
        quantize_row_q8_0_f32(input, &mut self.blocks[..n_blocks])?;
        self.active_blocks = n_blocks;
        Ok(())
    }

    /// Returns the currently quantized `BlockQ8_0` slice.
    #[must_use]
    pub fn blocks(&self) -> &[BlockQ8_0] {
        &self.blocks[..self.active_blocks]
    }

    /// Alias for [`Self::blocks`].
    #[must_use]
    pub fn as_blocks(&self) -> &[BlockQ8_0] {
        self.blocks()
    }

    /// Number of quantized `f32` elements currently held.
    #[must_use]
    pub const fn len_elements(&self) -> usize {
        self.active_blocks * Q8_0_BLOCK_ELEMENTS
    }

    /// Number of active `BlockQ8_0` blocks currently held.
    #[must_use]
    pub const fn num_blocks(&self) -> usize {
        self.active_blocks
    }

    /// Returns `true` when no quantized blocks are currently active.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.active_blocks == 0
    }
}

#[inline]
fn validate_q8_block_row_bytes(
    name: &str,
    w_blocks: &[u8],
    x_len: usize,
    w_blk_bytes: usize,
) -> Result<(), K3Error> {
    if x_len == 0 || w_blocks.len() != x_len * w_blk_bytes {
        return Err(K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: w_blocks.len(),
            buffer_len: x_len * w_blk_bytes,
            reason: format!(
                "{name}: expected {} weight bytes for {x_len} blocks, got {}",
                x_len * w_blk_bytes,
                w_blocks.len()
            ),
        });
    }
    Ok(())
}

// ================================================================================================
// Direct Q4_0 / Q5_0 / Q8_0 x Q8_0 block & 4-row M=1 GEMV kernels
// ================================================================================================

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q4_0_q8_0_block_scalar(w_blk: &[u8], x_blk: &BlockQ8_0) -> f32 {
    let dw = f16_to_f32_finite(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    if dw == 0.0 || x_blk.d == 0.0 {
        return 0.0;
    }
    let mut sumi = 0_i32;
    for (i, &byte) in w_blk[2..18].iter().enumerate() {
        let q0 = i32::from(byte & 0x0F) - 8;
        let q1 = i32::from((byte >> 4) & 0x0F) - 8;
        sumi += q0 * i32::from(x_blk.qs[i]) + q1 * i32::from(x_blk.qs[i + 16]);
    }
    i32_to_f32(sumi) * (dw * x_blk.d)
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q5_0_q8_0_block_scalar(w_blk: &[u8], x_blk: &BlockQ8_0) -> f32 {
    let dw = f16_to_f32_finite(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    if dw == 0.0 || x_blk.d == 0.0 {
        return 0.0;
    }
    let qh = u32::from_le_bytes([w_blk[2], w_blk[3], w_blk[4], w_blk[5]]);
    let mut sumi = 0_i32;
    for (j, &byte) in w_blk[6..22].iter().enumerate() {
        let xh0 = i32::from(((qh >> j) & 1) as u8) << 4;
        let xh1 = i32::from(((qh >> (j + 16)) & 1) as u8) << 4;
        let q0 = (i32::from(byte & 0x0F) | xh0) - 16;
        let q1 = (i32::from((byte >> 4) & 0x0F) | xh1) - 16;
        sumi += q0 * i32::from(x_blk.qs[j]) + q1 * i32::from(x_blk.qs[j + 16]);
    }
    i32_to_f32(sumi) * (dw * x_blk.d)
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q8_0_q8_0_block_scalar(w_blk: &[u8], x_blk: &BlockQ8_0) -> f32 {
    let dw = f16_to_f32_finite(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    if dw == 0.0 || x_blk.d == 0.0 {
        return 0.0;
    }
    let mut sumi = 0_i32;
    for (&wb, &xq) in w_blk[2..34].iter().zip(x_blk.qs.iter()) {
        sumi += i32::from(i8::from_ne_bytes([wb])) * i32::from(xq);
    }
    i32_to_f32(sumi) * (dw * x_blk.d)
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_0_q8_0_block_i32_rvv(weight_qs: *const u8, act_qs: *const i8) -> i32 {
    let out: i32;
    // SAFETY: `weight_qs` holds 16 readable bytes and `act_qs` holds 32 readable `i8` bytes;
    // `vl = 16` at `e8,m1` -> `e16,m2` -> `e32,m1` fits all `VLEN >= 128`; `2048 << i16::MAX`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v1, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 16",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            "vle8.v v5, ({pw})",
            "vand.vi v6, v5, 15",
            "vadd.vi v6, v6, -8",
            "vsrl.vi v7, v5, 4",
            "vadd.vi v7, v7, -8",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v18, v1",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v1",
            pw = in(reg) weight_qs,
            px = in(reg) act_qs,
            out = out(reg) out,
            out("t0") _,
            out("v1") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack, readonly),
        );
    }
    out
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_0_q8_0_block_4x_rvv(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
) -> [i32; 4] {
    let (o0, o1, o2, o3): (i32, i32, i32, i32);
    // SAFETY: Each `pw*` holds 16 readable bytes and `px_qs` holds 32 readable `i8` bytes.
    // Activation halves stay loaded in `v16`/`v17` across all 4 weight rows (`v1..v4` accumulators).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v1, 0",
            "vmv.v.i v2, 0",
            "vmv.v.i v3, 0",
            "vmv.v.i v4, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 16",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            // Row 0
            "vle8.v v5, ({pw0})",
            "vand.vi v6, v5, 15",
            "vadd.vi v6, v6, -8",
            "vsrl.vi v7, v5, 4",
            "vadd.vi v7, v7, -8",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v18, v1",
            // Row 1
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v5, ({pw1})",
            "vand.vi v6, v5, 15",
            "vadd.vi v6, v6, -8",
            "vsrl.vi v7, v5, 4",
            "vadd.vi v7, v7, -8",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v2, v18, v2",
            // Row 2
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v5, ({pw2})",
            "vand.vi v6, v5, 15",
            "vadd.vi v6, v6, -8",
            "vsrl.vi v7, v5, 4",
            "vadd.vi v7, v7, -8",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v3, v18, v3",
            // Row 3
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v5, ({pw3})",
            "vand.vi v6, v5, 15",
            "vadd.vi v6, v6, -8",
            "vsrl.vi v7, v5, 4",
            "vadd.vi v7, v7, -8",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v4, v18, v4",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {o0}, v1",
            "vmv.x.s {o1}, v2",
            "vmv.x.s {o2}, v3",
            "vmv.x.s {o3}, v4",
            pw0 = in(reg) pw0,
            pw1 = in(reg) pw1,
            pw2 = in(reg) pw2,
            pw3 = in(reg) pw3,
            px = in(reg) px_qs,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("t0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack, readonly),
        );
    }
    [o0, o1, o2, o3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_0_q8_0_block_i32_rvv(pw_blk: *const u8, px_qs: *const i8) -> i32 {
    let out: i32;
    let c16 = 16_usize;
    // SAFETY: `pw_blk` holds 22 readable bytes (`qh` at `+2..+6`, `qs` at `+6..+22`) and
    // `px_qs` holds 32 readable `i8`s; `v0` holds mask bits (`vle8.v` `vl=2`), `vadd.vi` `-16`
    // is in signed imm5 range, and max `|w*x|*2 <= 4096 << i16::MAX`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v1, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 16",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            "addi t0, {pw}, 6",
            "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15",
            "vsrl.vi v7, v5, 4",
            "addi t0, {pw}, 2",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw}, 4",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16",
            "vadd.vi v7, v7, -16",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v18, v1",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v1",
            pw = in(reg) pw_blk,
            px = in(reg) px_qs,
            c16 = in(reg) c16,
            out = lateout(reg) out,
            out("t0") _,
            out("v0") _,
            out("v1") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack, readonly),
        );
    }
    out
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[allow(
    clippy::too_many_lines,
    reason = "4-row Q5_0 x Q8_0 RVV kernel keeps activation halves resident in v16..v17"
)]
fn dot_q5_0_q8_0_block_4x_rvv(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
) -> [i32; 4] {
    let (o0, o1, o2, o3): (i32, i32, i32, i32);
    let c16 = 16_usize;
    // SAFETY: Each `pw*` holds 22 readable bytes and `px_qs` holds 32 readable `i8` bytes;
    // `v16`/`v17` activation halves stay resident across all 4 rows.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v1, 0",
            "vmv.v.i v2, 0",
            "vmv.v.i v3, 0",
            "vmv.v.i v4, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 16",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            // Row 0
            "addi t0, {pw0}, 6",
            "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15",
            "vsrl.vi v7, v5, 4",
            "addi t0, {pw0}, 2",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw0}, 4",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16",
            "vadd.vi v7, v7, -16",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v18, v1",
            // Row 1
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {pw1}, 6",
            "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15",
            "vsrl.vi v7, v5, 4",
            "addi t0, {pw1}, 2",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw1}, 4",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16",
            "vadd.vi v7, v7, -16",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v2, v18, v2",
            // Row 2
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {pw2}, 6",
            "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15",
            "vsrl.vi v7, v5, 4",
            "addi t0, {pw2}, 2",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw2}, 4",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16",
            "vadd.vi v7, v7, -16",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v3, v18, v3",
            // Row 3
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {pw3}, 6",
            "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15",
            "vsrl.vi v7, v5, 4",
            "addi t0, {pw3}, 2",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw3}, 4",
            "vsetivli zero, 2, e8, m1, ta, ma",
            "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu",
            "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16",
            "vadd.vi v7, v7, -16",
            "vwmul.vv v18, v6, v16",
            "vwmacc.vv v18, v7, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v4, v18, v4",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {o0}, v1",
            "vmv.x.s {o1}, v2",
            "vmv.x.s {o2}, v3",
            "vmv.x.s {o3}, v4",
            pw0 = in(reg) pw0,
            pw1 = in(reg) pw1,
            pw2 = in(reg) pw2,
            pw3 = in(reg) pw3,
            px = in(reg) px_qs,
            c16 = in(reg) c16,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("t0") _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            options(nostack, readonly),
        );
    }
    [o0, o1, o2, o3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q8_0_q8_0_block_i32_rvv(weight_qs: *const u8, act_qs: *const i8) -> i32 {
    let out: i32;
    // SAFETY: `weight_qs` and `act_qs` hold 32 readable `i8` bytes; `vl = 32` at `e8,m2` ->
    // `e16,m4` fits all `VLEN >= 128` CPUs and multiplies all 32 elements in one `vwmul.vv`
    // (`max |w*x| = 128*127 = 16256 <= i16::MAX`) before widening `vwredsum.vs` to `i32`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v1, 0",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v16, ({px})",
            "vle8.v v4, ({pw})",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v1, v20, v1",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v1",
            pw = in(reg) weight_qs,
            px = in(reg) act_qs,
            vl32 = in(reg) 32_usize,
            out = out(reg) out,
            out("v1") _,
            out("v4") _,
            out("v5") _,
            out("v16") _,
            out("v17") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            options(nostack, readonly),
        );
    }
    out
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q8_0_q8_0_block_4x_rvv(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
) -> [i32; 4] {
    let (o0, o1, o2, o3): (i32, i32, i32, i32);
    // SAFETY: Each `pw*` and `px_qs` hold 32 readable `i8` bytes; `vl = 32` at `e8,m2` keeps all
    // 32 activation `i8`s in `v16..v17` while accumulating all 4 weight rows in `v0..v3`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vmv.v.i v1, 0",
            "vmv.v.i v2, 0",
            "vmv.v.i v3, 0",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v16, ({px})",
            // Row 0
            "vle8.v v4, ({pw0})",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v0, v20, v0",
            // Row 1
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v4, ({pw1})",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v1, v20, v1",
            // Row 2
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v4, ({pw2})",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v2, v20, v2",
            // Row 3
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v4, ({pw3})",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v3, v20, v3",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {o0}, v0",
            "vmv.x.s {o1}, v1",
            "vmv.x.s {o2}, v2",
            "vmv.x.s {o3}, v3",
            pw0 = in(reg) pw0,
            pw1 = in(reg) pw1,
            pw2 = in(reg) pw2,
            pw3 = in(reg) pw3,
            px = in(reg) px_qs,
            vl32 = in(reg) 32_usize,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v16") _,
            out("v17") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            options(nostack, readonly),
        );
    }
    [o0, o1, o2, o3]
}

#[inline]
pub(crate) fn dot_q4_0_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q4_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
            if dw != 0.0 && xb.d != 0.0 {
                let d_i32 = dot_q4_0_q8_0_block_i32_rvv(wb[2..18].as_ptr(), xb.qs.as_ptr());
                acc += i32_to_f32(d_i32) * (dw * xb.d);
            }
        }
        acc
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q4_0_q8_0_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        w_blocks
            .chunks_exact(Q4_0_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q4_0_q8_0_block_scalar(wb, xb))
            .sum()
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
const _: () = {
    assert!(size_of::<BlockQ8_0>() == 36);
    assert!(core::mem::offset_of!(BlockQ8_0, qs) == 4);
    assert!(size_of::<BlockQ8K>() == 292);
    assert!(core::mem::offset_of!(BlockQ8K, qs) == 4);
};

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_0_q8_0_batch_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_blk: *const u8,
    cnt: usize,
    out_i32: &mut [[i32; 4]],
) {
    // SAFETY: Caller guarantees `vlenb >= 32`, `cnt <= out_i32.len()`, each `pw*` holds `cnt`
    // consecutive `Q4_0` blocks (`18` bytes stride, `qs` at `+2`), and `px_blk` holds `cnt`
    // consecutive `BlockQ8_0` structs (`36` bytes stride, `qs` at `+4`).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "2:",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 4",
            "addi t1, {px}, 20",
            "vle8.v v16, (t0)",
            "vle8.v v17, (t1)",
            "vle8.v v4, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v6, ({pw2})",
            "vle8.v v7, ({pw3})",
            "vand.vi v8, v4, 15",  "vadd.vi v8, v8, -8",  "vwmul.vv v20, v8, v16",
            "vsrl.vi v8, v4, 4",   "vadd.vi v8, v8, -8",  "vwmacc.vv v20, v8, v17",
            "vand.vi v9, v5, 15",  "vadd.vi v9, v9, -8",  "vwmul.vv v22, v9, v16",
            "vsrl.vi v9, v5, 4",   "vadd.vi v9, v9, -8",  "vwmacc.vv v22, v9, v17",
            "vand.vi v10, v6, 15", "vadd.vi v10, v10, -8", "vwmul.vv v24, v10, v16",
            "vsrl.vi v10, v6, 4",  "vadd.vi v10, v10, -8", "vwmacc.vv v24, v10, v17",
            "vand.vi v11, v7, 15", "vadd.vi v11, v11, -8", "vwmul.vv v26, v11, v16",
            "vsrl.vi v11, v7, 4",  "vadd.vi v11, v11, -8", "vwmacc.vv v26, v11, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v22, v0",
            "vwredsum.vs v3, v24, v0",
            "vwredsum.vs v8, v26, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1", "sw t0, 0({po})",
            "vmv.x.s t0, v2", "sw t0, 4({po})",
            "vmv.x.s t0, v3", "sw t0, 8({po})",
            "vmv.x.s t0, v8", "sw t0, 12({po})",
            "addi {pw0}, {pw0}, 18",
            "addi {pw1}, {pw1}, 18",
            "addi {pw2}, {pw2}, 18",
            "addi {pw3}, {pw3}, 18",
            "addi {px}, {px}, 36",
            "addi {po}, {po}, 16",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px_blk => _,
            po = inout(reg) out_i32.as_mut_ptr() => _,
            rem = inout(reg) cnt => _,
            out("t0") _, out("t1") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v16") _, out("v17") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_0_q8_0_4row_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    const K_BATCH: usize = 8;
    let mut acc = [0.0_f32; 4];
    let mut dots = [[0_i32; 4]; K_BATCH];
    let n_blks = x_blocks.len();
    let mut base = 0_usize;
    while base < n_blks {
        let len = (n_blks - base).min(K_BATCH);
        let w_off = base * Q4_0_BLOCK_BYTES;
        dot_q4_0_q8_0_batch_4x_v256(
            r0[w_off + 2..].as_ptr(),
            r1[w_off + 2..].as_ptr(),
            r2[w_off + 2..].as_ptr(),
            r3[w_off + 2..].as_ptr(),
            x_blocks[base..].as_ptr().cast::<u8>(),
            len,
            &mut dots[..len],
        );
        for (i, d_row) in dots[..len].iter().enumerate() {
            let xb = &x_blocks[base + i];
            if xb.d == 0.0 {
                continue;
            }
            let off = (base + i) * Q4_0_BLOCK_BYTES;
            acc[0] += i32_to_f32(d_row[0])
                * (f16_to_f32_fast(u16::from_le_bytes([r0[off], r0[off + 1]])) * xb.d);
            acc[1] += i32_to_f32(d_row[1])
                * (f16_to_f32_fast(u16::from_le_bytes([r1[off], r1[off + 1]])) * xb.d);
            acc[2] += i32_to_f32(d_row[2])
                * (f16_to_f32_fast(u16::from_le_bytes([r2[off], r2[off + 1]])) * xb.d);
            acc[3] += i32_to_f32(d_row[3])
                * (f16_to_f32_fast(u16::from_le_bytes([r3[off], r3[off + 1]])) * xb.d);
        }
        base += len;
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
pub(crate) fn dot_q4_0_q8_0_1row_8tok(
    w_row: &[u8],
    x_all: &[BlockQ8_0],
    m_start: usize,
    b_per_row: usize,
) -> [f32; 8] {
    if crate::ime::vlen_bytes() < 32 {
        let mut out = [0.0_f32; 8];
        for (t, slot) in out.iter_mut().enumerate() {
            let x_tok = &x_all[(m_start + t) * b_per_row..(m_start + t + 1) * b_per_row];
            *slot = dot_q4_0_q8_0_row(w_row, x_tok);
        }
        return out;
    }
    let mut acc = [0.0_f32; 8];
    let mut px_ptrs = [core::ptr::null::<i8>(); 8];
    let mut dots = [0_i32; 8];
    for b_idx in 0..b_per_row {
        let off = b_idx * Q4_0_BLOCK_BYTES;
        let dw = f16_to_f32_fast(u16::from_le_bytes([w_row[off], w_row[off + 1]]));
        if dw == 0.0 {
            continue;
        }
        for (t, slot) in px_ptrs.iter_mut().enumerate() {
            *slot = x_all[(m_start + t) * b_per_row + b_idx].qs.as_ptr();
        }
        // SAFETY: `vlenb >= 32`, `w_row[off + 2..off + 18]` holds 16 readable bytes, and each
        // `px_ptrs[t]` carries full provenance for its 32-byte `BlockQ8_0::qs` slice.
        // Grouped `e8,m1 -> e16,m2 -> e32,m1` eliminates all `e32,m4` ops and stack accumulators.
        unsafe {
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v0, 0",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "vle8.v v5, ({pw})",
                "vand.vi v18, v5, 15", "vadd.vi v18, v18, -8",
                "vsrl.vi v19, v5, 4",  "vadd.vi v19, v19, -8",
                // Tokens 0..4
                "ld t0, 0({ppx})",  "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v20, v18, v4", "vwmacc.vv v20, v19, v5",
                "ld t0, 8({ppx})",  "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v22, v18, v4", "vwmacc.vv v22, v19, v5",
                "ld t0, 16({ppx})", "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v24, v18, v4", "vwmacc.vv v24, v19, v5",
                "ld t0, 24({ppx})", "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v26, v18, v4", "vwmacc.vv v26, v19, v5",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v1, v20, v0",
                "vwredsum.vs v2, v22, v0",
                "vwredsum.vs v3, v24, v0",
                "vwredsum.vs v8, v26, v0",
                // Tokens 4..8
                "vsetivli zero, 16, e8, m1, ta, ma",
                "ld t0, 32({ppx})", "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v20, v18, v4", "vwmacc.vv v20, v19, v5",
                "ld t0, 40({ppx})", "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v22, v18, v4", "vwmacc.vv v22, v19, v5",
                "ld t0, 48({ppx})", "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v24, v18, v4", "vwmacc.vv v24, v19, v5",
                "ld t0, 56({ppx})", "addi t1, t0, 16", "vle8.v v4, (t0)", "vle8.v v5, (t1)",
                "vwmul.vv v26, v18, v4", "vwmacc.vv v26, v19, v5",
                "vsetivli zero, 16, e16, m2, ta, ma",
                "vwredsum.vs v9,  v20, v0",
                "vwredsum.vs v10, v22, v0",
                "vwredsum.vs v11, v24, v0",
                "vwredsum.vs v12, v26, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1",  "sw t0, 0({po})",
                "vmv.x.s t0, v2",  "sw t0, 4({po})",
                "vmv.x.s t0, v3",  "sw t0, 8({po})",
                "vmv.x.s t0, v8",  "sw t0, 12({po})",
                "vmv.x.s t0, v9",  "sw t0, 16({po})",
                "vmv.x.s t0, v10", "sw t0, 20({po})",
                "vmv.x.s t0, v11", "sw t0, 24({po})",
                "vmv.x.s t0, v12", "sw t0, 28({po})",
                pw = in(reg) w_row[off + 2..].as_ptr(),
                ppx = in(reg) px_ptrs.as_ptr(),
                po = in(reg) dots.as_mut_ptr(),
                out("t0") _, out("t1") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _,
                out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                options(nostack),
            );
        }
        for (t, &d_i32) in dots.iter().enumerate() {
            let xd = x_all[(m_start + t) * b_per_row + b_idx].d;
            acc[t] += i32_to_f32(d_i32) * (dw * xd);
        }
    }
    acc
}

#[inline]
pub(crate) fn dot_q4_0_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q4_0_q8_0_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if crate::ime::vlen_bytes() >= 32 {
            return dot_q4_0_q8_0_4row_v256(r0, r1, r2, r3, x_blocks);
        }
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q4_0_BLOCK_BYTES;
            let b0 = &r0[off..off + Q4_0_BLOCK_BYTES];
            let b1 = &r1[off..off + Q4_0_BLOCK_BYTES];
            let b2 = &r2[off..off + Q4_0_BLOCK_BYTES];
            let b3 = &r3[off..off + Q4_0_BLOCK_BYTES];
            let dots = dot_q4_0_q8_0_block_4x_rvv(
                b0[2..].as_ptr(),
                b1[2..].as_ptr(),
                b2[2..].as_ptr(),
                b3[2..].as_ptr(),
                xb.qs.as_ptr(),
            );
            let ds = [b0, b1, b2, b3];
            for k in 0..4 {
                let dw = f16_to_f32_finite(u16::from_le_bytes([ds[k][0], ds[k][1]]));
                acc[k] += i32_to_f32(dots[k]) * (dw * xb.d);
            }
        }
        acc
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            let off = idx * Q4_0_BLOCK_BYTES;
            acc[0] += dot_q4_0_q8_0_block_scalar(&r0[off..off + Q4_0_BLOCK_BYTES], xb);
            acc[1] += dot_q4_0_q8_0_block_scalar(&r1[off..off + Q4_0_BLOCK_BYTES], xb);
            acc[2] += dot_q4_0_q8_0_block_scalar(&r2[off..off + Q4_0_BLOCK_BYTES], xb);
            acc[3] += dot_q4_0_q8_0_block_scalar(&r3[off..off + Q4_0_BLOCK_BYTES], xb);
        }
        acc
    }
}

#[inline]
pub(crate) fn dot_q5_0_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q5_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
            if dw != 0.0 && xb.d != 0.0 {
                let d_i32 = dot_q5_0_q8_0_block_i32_rvv(wb.as_ptr(), xb.qs.as_ptr());
                acc += i32_to_f32(d_i32) * (dw * xb.d);
            }
        }
        acc
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q5_0_q8_0_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        w_blocks
            .chunks_exact(Q5_0_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q5_0_q8_0_block_scalar(wb, xb))
            .sum()
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_0_q8_0_block_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
) -> [i32; 4] {
    let (o0, o1, o2, o3): (i32, i32, i32, i32);
    let c16 = 16_usize;
    // SAFETY: Caller guarantees `vlenb >= 32`, each `pw*` holds 22 readable `Q5_0` bytes, and
    // `px_qs` holds 32 readable `i8` bytes.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 16",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            // Row 0 -> v20:v21
            "addi t0, {pw0}, 6", "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15", "vsrl.vi v7, v5, 4",
            "addi t0, {pw0}, 2", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw0}, 4", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16", "vadd.vi v7, v7, -16",
            "vwmul.vv v20, v6, v16", "vwmacc.vv v20, v7, v17",
            // Row 1 -> v22:v23
            "addi t0, {pw1}, 6", "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15", "vsrl.vi v7, v5, 4",
            "addi t0, {pw1}, 2", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw1}, 4", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16", "vadd.vi v7, v7, -16",
            "vwmul.vv v22, v6, v16", "vwmacc.vv v22, v7, v17",
            // Row 2 -> v24:v25
            "addi t0, {pw2}, 6", "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15", "vsrl.vi v7, v5, 4",
            "addi t0, {pw2}, 2", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw2}, 4", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16", "vadd.vi v7, v7, -16",
            "vwmul.vv v24, v6, v16", "vwmacc.vv v24, v7, v17",
            // Row 3 -> v26:v27
            "addi t0, {pw3}, 6", "vle8.v v5, (t0)",
            "vand.vi v6, v5, 15", "vsrl.vi v7, v5, 4",
            "addi t0, {pw3}, 2", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v6, v6, {c16}, v0.t",
            "addi t0, {pw3}, 4", "vsetivli zero, 2, e8, m1, ta, ma", "vle8.v v0, (t0)",
            "vsetivli zero, 16, e8, m1, tu, mu", "vor.vx v7, v7, {c16}, v0.t",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vadd.vi v6, v6, -16", "vadd.vi v7, v7, -16",
            "vwmul.vv v26, v6, v16", "vwmacc.vv v26, v7, v17",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v22, v0",
            "vwredsum.vs v3, v24, v0",
            "vwredsum.vs v8, v26, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {o0}, v1",
            "vmv.x.s {o1}, v2",
            "vmv.x.s {o2}, v3",
            "vmv.x.s {o3}, v8",
            pw0 = in(reg) pw0,
            pw1 = in(reg) pw1,
            pw2 = in(reg) pw2,
            pw3 = in(reg) pw3,
            px = in(reg) px_qs,
            c16 = in(reg) c16,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("t0") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v5") _, out("v6") _, out("v7") _, out("v8") _,
            out("v16") _, out("v17") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack, readonly),
        );
    }
    [o0, o1, o2, o3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_0_q8_0_4row_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * Q5_0_BLOCK_BYTES;
        let dots = dot_q5_0_q8_0_block_4x_v256(
            r0[off..].as_ptr(),
            r1[off..].as_ptr(),
            r2[off..].as_ptr(),
            r3[off..].as_ptr(),
            xb.qs.as_ptr(),
        );
        acc[0] += i32_to_f32(dots[0])
            * (f16_to_f32_fast(u16::from_le_bytes([r0[off], r0[off + 1]])) * xb.d);
        acc[1] += i32_to_f32(dots[1])
            * (f16_to_f32_fast(u16::from_le_bytes([r1[off], r1[off + 1]])) * xb.d);
        acc[2] += i32_to_f32(dots[2])
            * (f16_to_f32_fast(u16::from_le_bytes([r2[off], r2[off + 1]])) * xb.d);
        acc[3] += i32_to_f32(dots[3])
            * (f16_to_f32_fast(u16::from_le_bytes([r3[off], r3[off + 1]])) * xb.d);
    }
    acc
}

#[inline]
pub(crate) fn dot_q5_0_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if crate::ime::vlen_bytes() >= 32 {
            return dot_q5_0_q8_0_4row_v256(r0, r1, r2, r3, x_blocks);
        }
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q5_0_BLOCK_BYTES;
            let b0 = &r0[off..off + Q5_0_BLOCK_BYTES];
            let b1 = &r1[off..off + Q5_0_BLOCK_BYTES];
            let b2 = &r2[off..off + Q5_0_BLOCK_BYTES];
            let b3 = &r3[off..off + Q5_0_BLOCK_BYTES];
            let dots = dot_q5_0_q8_0_block_4x_rvv(
                b0.as_ptr(),
                b1.as_ptr(),
                b2.as_ptr(),
                b3.as_ptr(),
                xb.qs.as_ptr(),
            );
            let ds = [b0, b1, b2, b3];
            for k in 0..4 {
                let dw = f16_to_f32_finite(u16::from_le_bytes([ds[k][0], ds[k][1]]));
                acc[k] += i32_to_f32(dots[k]) * (dw * xb.d);
            }
        }
        acc
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q5_0_q8_0_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            let off = idx * Q5_0_BLOCK_BYTES;
            acc[0] += dot_q5_0_q8_0_block_scalar(&r0[off..off + Q5_0_BLOCK_BYTES], xb);
            acc[1] += dot_q5_0_q8_0_block_scalar(&r1[off..off + Q5_0_BLOCK_BYTES], xb);
            acc[2] += dot_q5_0_q8_0_block_scalar(&r2[off..off + Q5_0_BLOCK_BYTES], xb);
            acc[3] += dot_q5_0_q8_0_block_scalar(&r3[off..off + Q5_0_BLOCK_BYTES], xb);
        }
        acc
    }
}

#[inline]
pub(crate) fn dot_q8_0_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q8_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
            if dw != 0.0 && xb.d != 0.0 {
                let d_i32 = dot_q8_0_q8_0_block_i32_rvv(wb[2..].as_ptr(), xb.qs.as_ptr());
                acc += i32_to_f32(d_i32) * (dw * xb.d);
            }
        }
        acc
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q8_0_q8_0_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        w_blocks
            .chunks_exact(Q8_0_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q8_0_q8_0_block_scalar(wb, xb))
            .sum()
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q8_0_q8_0_batch_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_blk: *const u8,
    cnt: usize,
    out_i32: &mut [[i32; 4]],
) {
    // SAFETY: Caller guarantees `vlenb >= 32`, `cnt <= out_i32.len()`, each `pw*` holds `cnt`
    // consecutive `Q8_0` blocks (`34` bytes stride, `qs` at `+2`), and `px_blk` holds `cnt`
    // consecutive `BlockQ8_0` structs (`36` bytes stride, `qs` at `+4`). Unrolls 2 blocks per
    // `e32` extract (`1.5` `vsetvli`/block) with `v0=0` initialized once per batch.
    unsafe {
        let pairs = cnt / 2;
        let tail = cnt & 1;
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "beqz {pairs}, 3f",
            "2:",
            // Block 0
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "addi t0, {px}, 4",
            "vle8.v v16, (t0)",
            "vle8.v v4, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v6, ({pw2})",
            "vle8.v v7, ({pw3})",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v22, v5, v16",
            "vwmul.vv v24, v6, v16",
            "vwmul.vv v26, v7, v16",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v22, v0",
            "vwredsum.vs v3, v24, v0",
            "vwredsum.vs v8, v26, v0",
            // Block 1
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "addi t0, {px}, 40",
            "vle8.v v16, (t0)",
            "addi t0, {pw0}, 34", "vle8.v v4, (t0)",
            "addi t1, {pw1}, 34", "vle8.v v5, (t1)",
            "addi t2, {pw2}, 34", "vle8.v v6, (t2)",
            "addi t3, {pw3}, 34", "vle8.v v7, (t3)",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v22, v5, v16",
            "vwmul.vv v24, v6, v16",
            "vwmul.vv v26, v7, v16",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwredsum.vs v9,  v20, v0",
            "vwredsum.vs v10, v22, v0",
            "vwredsum.vs v11, v24, v0",
            "vwredsum.vs v12, v26, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1",  "sw t0, 0({po})",
            "vmv.x.s t0, v2",  "sw t0, 4({po})",
            "vmv.x.s t0, v3",  "sw t0, 8({po})",
            "vmv.x.s t0, v8",  "sw t0, 12({po})",
            "vmv.x.s t0, v9",  "sw t0, 16({po})",
            "vmv.x.s t0, v10", "sw t0, 20({po})",
            "vmv.x.s t0, v11", "sw t0, 24({po})",
            "vmv.x.s t0, v12", "sw t0, 28({po})",
            "addi {pw0}, {pw0}, 68",
            "addi {pw1}, {pw1}, 68",
            "addi {pw2}, {pw2}, 68",
            "addi {pw3}, {pw3}, 68",
            "addi {px}, {px}, 72",
            "addi {po}, {po}, 32",
            "addi {pairs}, {pairs}, -1",
            "bnez {pairs}, 2b",
            "3:",
            "beqz {tail}, 4f",
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "addi t0, {px}, 4",
            "vle8.v v16, (t0)",
            "vle8.v v4, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v6, ({pw2})",
            "vle8.v v7, ({pw3})",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v22, v5, v16",
            "vwmul.vv v24, v6, v16",
            "vwmul.vv v26, v7, v16",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v22, v0",
            "vwredsum.vs v3, v24, v0",
            "vwredsum.vs v8, v26, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1", "sw t0, 0({po})",
            "vmv.x.s t0, v2", "sw t0, 4({po})",
            "vmv.x.s t0, v3", "sw t0, 8({po})",
            "vmv.x.s t0, v8", "sw t0, 12({po})",
            "4:",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px_blk => _,
            po = inout(reg) out_i32.as_mut_ptr() => _,
            pairs = inout(reg) pairs => _,
            tail = in(reg) tail,
            vl32 = in(reg) 32_usize,
            out("t0") _, out("t1") _, out("t2") _, out("t3") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _,
            out("v16") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q8_0_q8_0_block_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px: *const i8,
) -> [i32; 4] {
    let (o0, o1, o2, o3): (i32, i32, i32, i32);
    // SAFETY: Caller guarantees `vlenb >= 32`, each `pw*` and `px` hold 32 readable `i8` bytes.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "vle8.v v16, ({px})",
            "vle8.v v4,  ({pw0})",
            "vle8.v v5,  ({pw1})",
            "vle8.v v6,  ({pw2})",
            "vle8.v v7,  ({pw3})",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v22, v5, v16",
            "vwmul.vv v24, v6, v16",
            "vwmul.vv v26, v7, v16",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v22, v0",
            "vwredsum.vs v3, v24, v0",
            "vwredsum.vs v8, v26, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {o0}, v1",
            "vmv.x.s {o1}, v2",
            "vmv.x.s {o2}, v3",
            "vmv.x.s {o3}, v8",
            pw0 = in(reg) pw0,
            pw1 = in(reg) pw1,
            pw2 = in(reg) pw2,
            pw3 = in(reg) pw3,
            px = in(reg) px,
            vl32 = in(reg) 32_usize,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _,
            out("v16") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack, readonly),
        );
    }
    [o0, o1, o2, o3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q8_0_q8_0_batch_4x_v1024(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_blk: *const u8,
    cnt: usize,
    out_i32: &mut [[i32; 4]],
) {
    // SAFETY: Caller guarantees `vlenb >= 128` (`VLEN >= 1024`), `cnt <= out_i32.len()`, each
    // `pw*` holds `cnt` consecutive `Q8_0` blocks (`34` bytes stride, `qs` at `+2`), and `px_blk`
    // holds `cnt` consecutive `BlockQ8_0` structs (`36` bytes stride, `qs` at `+4`).
    // Uses `e8,mf2` -> `e16,mf2` -> `e32,m1` (`LMUL <= 1`) to avoid multi-register expansion on
    // wide in-order cores while preserving bit-identical `i32` dot products.
    unsafe {
        let pairs = cnt / 2;
        let tail = cnt & 1;
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "beqz {pairs}, 3f",
            "2:",
            // Block 0
            "vsetvli zero, {vl32}, e8, mf2, ta, ma",
            "addi t0, {px}, 4",
            "vle8.v v16, (t0)",
            "vle8.v v4, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v6, ({pw2})",
            "vle8.v v7, ({pw3})",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v21, v5, v16",
            "vwmul.vv v22, v6, v16",
            "vwmul.vv v23, v7, v16",
            "vsetvli zero, {vl32}, e16, mf2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v21, v0",
            "vwredsum.vs v3, v22, v0",
            "vwredsum.vs v8, v23, v0",
            // Block 1
            "vsetvli zero, {vl32}, e8, mf2, ta, ma",
            "addi t0, {px}, 40",
            "vle8.v v16, (t0)",
            "addi t0, {pw0}, 34", "vle8.v v4, (t0)",
            "addi t1, {pw1}, 34", "vle8.v v5, (t1)",
            "addi t2, {pw2}, 34", "vle8.v v6, (t2)",
            "addi t3, {pw3}, 34", "vle8.v v7, (t3)",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v21, v5, v16",
            "vwmul.vv v22, v6, v16",
            "vwmul.vv v23, v7, v16",
            "vsetvli zero, {vl32}, e16, mf2, ta, ma",
            "vwredsum.vs v9,  v20, v0",
            "vwredsum.vs v10, v21, v0",
            "vwredsum.vs v11, v22, v0",
            "vwredsum.vs v12, v23, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1",  "sw t0, 0({po})",
            "vmv.x.s t0, v2",  "sw t0, 4({po})",
            "vmv.x.s t0, v3",  "sw t0, 8({po})",
            "vmv.x.s t0, v8",  "sw t0, 12({po})",
            "vmv.x.s t0, v9",  "sw t0, 16({po})",
            "vmv.x.s t0, v10", "sw t0, 20({po})",
            "vmv.x.s t0, v11", "sw t0, 24({po})",
            "vmv.x.s t0, v12", "sw t0, 28({po})",
            "addi {pw0}, {pw0}, 68",
            "addi {pw1}, {pw1}, 68",
            "addi {pw2}, {pw2}, 68",
            "addi {pw3}, {pw3}, 68",
            "addi {px}, {px}, 72",
            "addi {po}, {po}, 32",
            "addi {pairs}, {pairs}, -1",
            "bnez {pairs}, 2b",
            "3:",
            "beqz {tail}, 4f",
            "vsetvli zero, {vl32}, e8, mf2, ta, ma",
            "addi t0, {px}, 4",
            "vle8.v v16, (t0)",
            "vle8.v v4, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v6, ({pw2})",
            "vle8.v v7, ({pw3})",
            "vwmul.vv v20, v4, v16",
            "vwmul.vv v21, v5, v16",
            "vwmul.vv v22, v6, v16",
            "vwmul.vv v23, v7, v16",
            "vsetvli zero, {vl32}, e16, mf2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v21, v0",
            "vwredsum.vs v3, v22, v0",
            "vwredsum.vs v8, v23, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1", "sw t0, 0({po})",
            "vmv.x.s t0, v2", "sw t0, 4({po})",
            "vmv.x.s t0, v3", "sw t0, 8({po})",
            "vmv.x.s t0, v8", "sw t0, 12({po})",
            "4:",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px_blk => _,
            po = inout(reg) out_i32.as_mut_ptr() => _,
            pairs = inout(reg) pairs => _,
            tail = in(reg) tail,
            vl32 = in(reg) 32_usize,
            out("t0") _, out("t1") _, out("t2") _, out("t3") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _,
            out("v16") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q8_0_q8_0_4row_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    const K_BATCH: usize = 8;
    let use_v1024 = crate::ime::vlen_bytes() >= 128;
    let mut acc = [0.0_f32; 4];
    let mut dots = [[0_i32; 4]; K_BATCH];
    let n_blks = x_blocks.len();
    let mut base = 0_usize;
    while base < n_blks {
        let len = (n_blks - base).min(K_BATCH);
        let w_off = base * Q8_0_BLOCK_BYTES;
        if use_v1024 {
            dot_q8_0_q8_0_batch_4x_v1024(
                r0[w_off + 2..].as_ptr(),
                r1[w_off + 2..].as_ptr(),
                r2[w_off + 2..].as_ptr(),
                r3[w_off + 2..].as_ptr(),
                x_blocks[base..].as_ptr().cast::<u8>(),
                len,
                &mut dots[..len],
            );
        } else {
            dot_q8_0_q8_0_batch_4x_v256(
                r0[w_off + 2..].as_ptr(),
                r1[w_off + 2..].as_ptr(),
                r2[w_off + 2..].as_ptr(),
                r3[w_off + 2..].as_ptr(),
                x_blocks[base..].as_ptr().cast::<u8>(),
                len,
                &mut dots[..len],
            );
        }
        for (i, d_row) in dots[..len].iter().enumerate() {
            let xb = &x_blocks[base + i];
            if xb.d == 0.0 {
                continue;
            }
            let off = (base + i) * Q8_0_BLOCK_BYTES;
            acc[0] += i32_to_f32(d_row[0])
                * (f16_to_f32_fast(u16::from_le_bytes([r0[off], r0[off + 1]])) * xb.d);
            acc[1] += i32_to_f32(d_row[1])
                * (f16_to_f32_fast(u16::from_le_bytes([r1[off], r1[off + 1]])) * xb.d);
            acc[2] += i32_to_f32(d_row[2])
                * (f16_to_f32_fast(u16::from_le_bytes([r2[off], r2[off + 1]])) * xb.d);
            acc[3] += i32_to_f32(d_row[3])
                * (f16_to_f32_fast(u16::from_le_bytes([r3[off], r3[off + 1]])) * xb.d);
        }
        base += len;
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "4-row x 4-token Q8_0 RVV kernel loads each weight and activation block once"
)]
pub(crate) fn dot_q8_0_q8_0_4row_4tok_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_all: &[BlockQ8_0],
    m_start: usize,
    b_per_row: usize,
) -> [[f32; 4]; 4] {
    if crate::ime::vlen_bytes() < 32 {
        let mut out = [[0.0_f32; 4]; 4];
        let rows = [r0, r1, r2, r3];
        for (c, &w_row) in rows.iter().enumerate() {
            let dots = dot_q8_0_q8_0_1row_4tok(w_row, x_all, m_start, b_per_row);
            for (t, &d) in dots.iter().enumerate() {
                out[t][c] = d;
            }
        }
        return out;
    }
    let mut acc = [[0.0_f32; 4]; 4];
    let mut dots = [0_i32; 16];
    for b_idx in 0..b_per_row {
        let off = b_idx * Q8_0_BLOCK_BYTES;
        let dw = [
            f16_to_f32_fast(u16::from_le_bytes([r0[off], r0[off + 1]])),
            f16_to_f32_fast(u16::from_le_bytes([r1[off], r1[off + 1]])),
            f16_to_f32_fast(u16::from_le_bytes([r2[off], r2[off + 1]])),
            f16_to_f32_fast(u16::from_le_bytes([r3[off], r3[off + 1]])),
        ];
        if dw[0] == 0.0 && dw[1] == 0.0 && dw[2] == 0.0 && dw[3] == 0.0 {
            continue;
        }
        let x0 = &x_all[m_start * b_per_row + b_idx];
        let x1 = &x_all[(m_start + 1) * b_per_row + b_idx];
        let x2 = &x_all[(m_start + 2) * b_per_row + b_idx];
        let x3 = &x_all[(m_start + 3) * b_per_row + b_idx];
        // SAFETY: `vlenb >= 32`, each `r*[off+2..]` and `x*.qs` holds 32 readable `i8` bytes,
        // and `dots` holds 16 writable `i32` entries (`[tok][row]`).
        unsafe {
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v0, 0",
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "vle8.v v12, ({pw0})",
                "vle8.v v13, ({pw1})",
                "vle8.v v14, ({pw2})",
                "vle8.v v15, ({pw3})",
                "vle8.v v4,  ({px0})",
                "vle8.v v5,  ({px1})",
                "vle8.v v6,  ({px2})",
                "vle8.v v7,  ({px3})",
                // Token 0
                "vwmul.vv v20, v12, v4", "vwmul.vv v22, v13, v4",
                "vwmul.vv v24, v14, v4", "vwmul.vv v26, v15, v4",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwredsum.vs v1, v20, v0", "vwredsum.vs v2, v22, v0",
                "vwredsum.vs v3, v24, v0", "vwredsum.vs v8, v26, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 0({po})",
                "vmv.x.s t0, v2", "sw t0, 4({po})",
                "vmv.x.s t0, v3", "sw t0, 8({po})",
                "vmv.x.s t0, v8", "sw t0, 12({po})",
                // Token 1
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "vwmul.vv v20, v12, v5", "vwmul.vv v22, v13, v5",
                "vwmul.vv v24, v14, v5", "vwmul.vv v26, v15, v5",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwredsum.vs v1, v20, v0", "vwredsum.vs v2, v22, v0",
                "vwredsum.vs v3, v24, v0", "vwredsum.vs v8, v26, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 16({po})",
                "vmv.x.s t0, v2", "sw t0, 20({po})",
                "vmv.x.s t0, v3", "sw t0, 24({po})",
                "vmv.x.s t0, v8", "sw t0, 28({po})",
                // Token 2
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "vwmul.vv v20, v12, v6", "vwmul.vv v22, v13, v6",
                "vwmul.vv v24, v14, v6", "vwmul.vv v26, v15, v6",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwredsum.vs v1, v20, v0", "vwredsum.vs v2, v22, v0",
                "vwredsum.vs v3, v24, v0", "vwredsum.vs v8, v26, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 32({po})",
                "vmv.x.s t0, v2", "sw t0, 36({po})",
                "vmv.x.s t0, v3", "sw t0, 40({po})",
                "vmv.x.s t0, v8", "sw t0, 44({po})",
                // Token 3
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "vwmul.vv v20, v12, v7", "vwmul.vv v22, v13, v7",
                "vwmul.vv v24, v14, v7", "vwmul.vv v26, v15, v7",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwredsum.vs v1, v20, v0", "vwredsum.vs v2, v22, v0",
                "vwredsum.vs v3, v24, v0", "vwredsum.vs v8, v26, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 48({po})",
                "vmv.x.s t0, v2", "sw t0, 52({po})",
                "vmv.x.s t0, v3", "sw t0, 56({po})",
                "vmv.x.s t0, v8", "sw t0, 60({po})",
                pw0 = in(reg) r0[off + 2..].as_ptr(),
                pw1 = in(reg) r1[off + 2..].as_ptr(),
                pw2 = in(reg) r2[off + 2..].as_ptr(),
                pw3 = in(reg) r3[off + 2..].as_ptr(),
                px0 = in(reg) x0.qs.as_ptr(),
                px1 = in(reg) x1.qs.as_ptr(),
                px2 = in(reg) x2.qs.as_ptr(),
                px3 = in(reg) x3.qs.as_ptr(),
                po = in(reg) dots.as_mut_ptr(),
                vl32 = in(reg) 32_usize,
                out("t0") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                options(nostack),
            );
        }
        let xd = [x0.d, x1.d, x2.d, x3.d];
        for (t, &xd_t) in xd.iter().enumerate() {
            if xd_t == 0.0 {
                continue;
            }
            for r in 0..4 {
                acc[t][r] += i32_to_f32(dots[t * 4 + r]) * (dw[r] * xd_t);
            }
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
pub(crate) fn dot_q8_0_q8_0_1row_4tok(
    w_row: &[u8],
    x_all: &[BlockQ8_0],
    m_start: usize,
    b_per_row: usize,
) -> [f32; 4] {
    if crate::ime::vlen_bytes() < 32 {
        return [
            dot_q8_0_q8_0_row(
                w_row,
                &x_all[m_start * b_per_row..(m_start + 1) * b_per_row],
            ),
            dot_q8_0_q8_0_row(
                w_row,
                &x_all[(m_start + 1) * b_per_row..(m_start + 2) * b_per_row],
            ),
            dot_q8_0_q8_0_row(
                w_row,
                &x_all[(m_start + 2) * b_per_row..(m_start + 3) * b_per_row],
            ),
            dot_q8_0_q8_0_row(
                w_row,
                &x_all[(m_start + 3) * b_per_row..(m_start + 4) * b_per_row],
            ),
        ];
    }
    let mut acc = [0.0_f32; 4];
    for b_idx in 0..b_per_row {
        let off = b_idx * Q8_0_BLOCK_BYTES;
        let dw = f16_to_f32_fast(u16::from_le_bytes([w_row[off], w_row[off + 1]]));
        if dw == 0.0 {
            continue;
        }
        let x0 = &x_all[m_start * b_per_row + b_idx];
        let x1 = &x_all[(m_start + 1) * b_per_row + b_idx];
        let x2 = &x_all[(m_start + 2) * b_per_row + b_idx];
        let x3 = &x_all[(m_start + 3) * b_per_row + b_idx];
        let dots = dot_q8_0_q8_0_block_4x_v256(
            x0.qs.as_ptr().cast::<u8>(),
            x1.qs.as_ptr().cast::<u8>(),
            x2.qs.as_ptr().cast::<u8>(),
            x3.qs.as_ptr().cast::<u8>(),
            w_row[off + 2..].as_ptr().cast::<i8>(),
        );
        acc[0] += i32_to_f32(dots[0]) * (dw * x0.d);
        acc[1] += i32_to_f32(dots[1]) * (dw * x1.d);
        acc[2] += i32_to_f32(dots[2]) * (dw * x2.d);
        acc[3] += i32_to_f32(dots[3]) * (dw * x3.d);
    }
    acc
}

#[inline]
pub(crate) fn dot_q8_0_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q8_0_q8_0_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if crate::ime::vlen_bytes() >= 32 {
            return dot_q8_0_q8_0_4row_v256(r0, r1, r2, r3, x_blocks);
        }
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q8_0_BLOCK_BYTES;
            let b0 = &r0[off..off + Q8_0_BLOCK_BYTES];
            let b1 = &r1[off..off + Q8_0_BLOCK_BYTES];
            let b2 = &r2[off..off + Q8_0_BLOCK_BYTES];
            let b3 = &r3[off..off + Q8_0_BLOCK_BYTES];
            let dots = dot_q8_0_q8_0_block_4x_rvv(
                b0[2..].as_ptr(),
                b1[2..].as_ptr(),
                b2[2..].as_ptr(),
                b3[2..].as_ptr(),
                xb.qs.as_ptr(),
            );
            let ds = [b0, b1, b2, b3];
            for k in 0..4 {
                let dw = f16_to_f32_finite(u16::from_le_bytes([ds[k][0], ds[k][1]]));
                acc[k] += i32_to_f32(dots[k]) * (dw * xb.d);
            }
        }
        acc
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            let off = idx * Q8_0_BLOCK_BYTES;
            acc[0] += dot_q8_0_q8_0_block_scalar(&r0[off..off + Q8_0_BLOCK_BYTES], xb);
            acc[1] += dot_q8_0_q8_0_block_scalar(&r1[off..off + Q8_0_BLOCK_BYTES], xb);
            acc[2] += dot_q8_0_q8_0_block_scalar(&r2[off..off + Q8_0_BLOCK_BYTES], xb);
            acc[3] += dot_q8_0_q8_0_block_scalar(&r3[off..off + Q8_0_BLOCK_BYTES], xb);
        }
        acc
    }
}

/// Fast RVV/scalar single-row `Q5_0 x Q8_0` (raw GGUF byte blocks) dot product helper.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q5_0_q8_0_raw_rvv(w_q5_0: &[u8], x_q8_0: &[u8]) -> f32 {
    let mut acc = 0.0_f32;
    let mut x_qs = [0_i8; Q8_0_BLOCK_ELEMENTS];
    for (w_blk, x_blk) in w_q5_0
        .chunks_exact(Q5_0_BLOCK_BYTES)
        .zip(x_q8_0.chunks_exact(Q8_0_BLOCK_BYTES))
    {
        let dw = f16_to_f32_finite(u16::from_le_bytes([w_blk[0], w_blk[1]]));
        let dx = f16_to_f32_finite(u16::from_le_bytes([x_blk[0], x_blk[1]]));
        if dw == 0.0 || dx == 0.0 {
            continue;
        }
        for (dst, &byte) in x_qs.iter_mut().zip(&x_blk[2..34]) {
            *dst = i8::from_ne_bytes([byte]);
        }
        let d_i32 = dot_q5_0_q8_0_block_i32_rvv(w_blk.as_ptr(), x_qs.as_ptr());
        acc += i32_to_f32(d_i32) * (dw * dx);
    }
    acc
}

/// Computes single-row `Q4_0 x BlockQ8_0` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 18`.
pub fn vec_dot_q4_0_q8_0(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_q4_0_q8_0",
        w_blocks,
        x_blocks.len(),
        Q4_0_BLOCK_BYTES,
    )?;
    Ok(dot_q4_0_q8_0_row(w_blocks, x_blocks))
}

/// Computes single-row `Q5_0 x BlockQ8_0` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 22`.
pub fn vec_dot_q5_0_q8_0_blocks(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_q5_0_q8_0_blocks",
        w_blocks,
        x_blocks.len(),
        Q5_0_BLOCK_BYTES,
    )?;
    Ok(dot_q5_0_q8_0_row(w_blocks, x_blocks))
}

/// Computes single-row `Q8_0 x BlockQ8_0` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 34`.
pub fn vec_dot_q8_0_q8_0(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_q8_0_q8_0",
        w_blocks,
        x_blocks.len(),
        Q8_0_BLOCK_BYTES,
    )?;
    Ok(dot_q8_0_q8_0_row(w_blocks, x_blocks))
}

/// Shared 4-row unrolled GEMV row-group driver supporting arbitrary chunked activation slices
/// without heap allocation.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "shared 4-row/1-row strip driver over contiguous row slices"
)]
fn run_4row_rows_impl<X, F4, F1>(
    output: &mut [f32],
    raw_bytes: &[u8],
    rows: usize,
    row_stride_bytes: usize,
    byte_off: usize,
    chunk_bytes: usize,
    x_chunk: &[X],
    accumulate: bool,
    mut kernel_4x: F4,
    mut kernel_1x: F1,
) where
    F4: FnMut(&[u8], &[u8], &[u8], &[u8], &[X]) -> [f32; 4],
    F1: FnMut(&[u8], &[X]) -> f32,
{
    let rows4 = (rows / 4) * 4;
    let mut row = 0_usize;
    while row < rows4 {
        let b0 = row * row_stride_bytes + byte_off;
        let b1 = (row + 1) * row_stride_bytes + byte_off;
        let b2 = (row + 2) * row_stride_bytes + byte_off;
        let b3 = (row + 3) * row_stride_bytes + byte_off;
        let vals = kernel_4x(
            &raw_bytes[b0..b0 + chunk_bytes],
            &raw_bytes[b1..b1 + chunk_bytes],
            &raw_bytes[b2..b2 + chunk_bytes],
            &raw_bytes[b3..b3 + chunk_bytes],
            x_chunk,
        );
        for (dst, &val) in output[row..row + 4].iter_mut().zip(&vals) {
            if accumulate {
                *dst += val;
            } else {
                *dst = val;
            }
        }
        row += 4;
    }
    while row < rows {
        let b = row * row_stride_bytes + byte_off;
        let val = kernel_1x(&raw_bytes[b..b + chunk_bytes], x_chunk);
        if accumulate {
            output[row] += val;
        } else {
            output[row] = val;
        }
        row += 1;
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(
    clippy::too_many_arguments,
    reason = "generic row driver parameterizes 4-row and 1-row kernels over chunk offsets"
)]
fn run_4row_chunked_gemv<X, F4, F1>(
    output: &mut [f32],
    raw_bytes: &[u8],
    rows: usize,
    row_stride_bytes: usize,
    blk_offset: usize,
    blk_bytes: usize,
    x_chunk: &[X],
    accumulate: bool,
    kernel_4x: F4,
    kernel_1x: F1,
) where
    F4: FnMut(&[u8], &[u8], &[u8], &[u8], &[X]) -> [f32; 4],
    F1: FnMut(&[u8], &[X]) -> f32,
{
    run_4row_rows_impl(
        output,
        raw_bytes,
        rows,
        row_stride_bytes,
        blk_offset * blk_bytes,
        x_chunk.len() * blk_bytes,
        x_chunk,
        accumulate,
        kernel_4x,
        kernel_1x,
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[inline]
pub(crate) fn macos_gemv_workers_and_chunk(
    rows: usize,
    stride_bytes: usize,
    row_align: usize,
) -> Option<(usize, usize)> {
    let total_bytes = rows.saturating_mul(stride_bytes);
    if rows < 64 || total_bytes < 65_536 || rayon::current_thread_index().is_none() {
        return None;
    }
    let threads = rayon::current_num_threads();
    if threads <= 1 {
        return None;
    }
    let eff_align = if rows >= 128 {
        row_align.max(32)
    } else {
        row_align.max(16)
    };
    let max_useful = rows.div_ceil(eff_align);
    if max_useful <= 1 {
        return None;
    }
    let workers = if total_bytes < 524_288 {
        threads.min(5).min(max_useful)
    } else if total_bytes < 1_048_576 {
        threads.min(8).min(max_useful)
    } else {
        threads.min(max_useful)
    };
    if workers <= 1 {
        return None;
    }
    let target_rows_by_bytes = (98_304 / stride_bytes.max(1)).clamp(eff_align, 128);
    let max_tile = target_rows_by_bytes
        .max(rows.div_ceil(workers * 8))
        .min(192)
        .max(eff_align);
    let chunk_rows = rows
        .div_ceil(workers * 6)
        .clamp(eff_align, max_tile)
        .next_multiple_of(eff_align);
    Some((workers, chunk_rows))
}

/// Evaluates up to multiple `Q4_0`/`Q8_0`/`Q5_0` GEMV projections sharing one pre-quantized
/// [`BlockQ8_0`] activation vector across a single macOS spin-team barrier with zero weight copy.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported `quant` or [`K3Error::TensorBoundsError`]
/// on slice length mismatches.
#[allow(clippy::too_many_lines)]
pub fn gemv_prequant_group_q8_0(
    specs: &mut [(&mut [f32], &[u8], usize)],
    quant: QuantType,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let blk_bytes = match quant {
        QuantType::Q4_0 => Q4_0_BLOCK_BYTES,
        QuantType::Q8_0 => Q8_0_BLOCK_BYTES,
        QuantType::Q5_0 => Q5_0_BLOCK_BYTES,
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "gemv_group".to_owned(),
                reason: format!("unsupported quant {other:?} for gemv_prequant_group_q8_0"),
            });
        }
    };
    let stride_bytes = x_blocks.len().saturating_mul(blk_bytes);
    let mut total_rows = 0_usize;
    for (out, raw, rows) in specs.iter() {
        let need = rows.saturating_mul(stride_bytes);
        if out.len() != *rows || raw.len() < need {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "gemv_prequant_group_q8_0".to_owned(),
                offset: 0,
                byte_len: raw.len(),
                buffer_len: need,
                reason: format!(
                    "group spec mismatch: out={}, rows={rows}, raw_len={}, need={need}",
                    out.len(),
                    raw.len()
                ),
            });
        }
        total_rows = total_rows.saturating_add(*rows);
    }
    if total_rows == 0 {
        return Ok(());
    }
    let eval_slice = |out: &mut [f32], raw: &[u8], rows: usize| match quant {
        QuantType::Q4_0 => run_4row_rows_impl(
            out,
            raw,
            rows,
            stride_bytes,
            0,
            stride_bytes,
            x_blocks,
            false,
            dot_q4_0_q8_0_4row,
            dot_q4_0_q8_0_row,
        ),
        QuantType::Q8_0 => run_4row_rows_impl(
            out,
            raw,
            rows,
            stride_bytes,
            0,
            stride_bytes,
            x_blocks,
            false,
            dot_q8_0_q8_0_4row,
            dot_q8_0_q8_0_row,
        ),
        QuantType::Q5_0 => run_4row_rows_impl(
            out,
            raw,
            rows,
            stride_bytes,
            0,
            stride_bytes,
            x_blocks,
            false,
            dot_q5_0_q8_0_4row,
            dot_q5_0_q8_0_row,
        ),
        _ => {}
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if specs.len() <= 4
        && let Some((workers, chunk_rows)) =
            macos_gemv_workers_and_chunk(total_rows, stride_bytes, 4)
    {
        let mut table = [(0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize); 4];
        let mut tile_cursor = 0_usize;
        for (i, (out, raw, rows)) in specs.iter_mut().enumerate() {
            let n_tiles = (*rows).div_ceil(chunk_rows);
            table[i] = (
                out.as_mut_ptr() as usize,
                raw.as_ptr() as usize,
                *rows,
                tile_cursor,
                n_tiles,
                raw.len(),
            );
            tile_cursor += n_tiles;
        }
        let n_specs = specs.len();
        let dispatched =
            crate::aarch64_m5::try_spin_parallel_tiles(workers, tile_cursor, &|global_tile| {
                for &(out_addr, raw_addr, rows, t_start, t_count, raw_len) in &table[..n_specs] {
                    if global_tile >= t_start && global_tile < t_start + t_count {
                        let local_tile = global_tile - t_start;
                        let row_start = local_tile * chunk_rows;
                        let chunk_len = (rows - row_start).min(chunk_rows);
                        let byte_start = row_start * stride_bytes;
                        let byte_end = (row_start + chunk_len) * stride_bytes;
                        debug_assert!(byte_end <= raw_len);
                        // SAFETY: Validated non-overlapping output and readable raw slices per spec/tile.
                        let (out_chunk, raw_chunk) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(row_start),
                                    chunk_len,
                                ),
                                core::slice::from_raw_parts(
                                    (raw_addr as *const u8).add(byte_start),
                                    byte_end - byte_start,
                                ),
                            )
                        };
                        eval_slice(out_chunk, raw_chunk, chunk_len);
                        break;
                    }
                }
            });
        if dispatched {
            return Ok(());
        }
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if specs.len() <= 4
        && total_rows >= 64
        && rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
    {
        let threads = rayon::current_num_threads().max(1);
        let chunk_rows = ((total_rows.div_ceil(threads * 2)).max(16) + 3) & !3;
        let mut table = [(0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize); 4];
        let mut tile_cursor = 0_usize;
        for (i, (out, raw, rows)) in specs.iter_mut().enumerate() {
            let n_tiles = (*rows).div_ceil(chunk_rows);
            table[i] = (
                out.as_mut_ptr() as usize,
                raw.as_ptr() as usize,
                *rows,
                tile_cursor,
                n_tiles,
                raw.len(),
            );
            tile_cursor += n_tiles;
        }
        let n_specs = specs.len();
        (0..tile_cursor).into_par_iter().for_each(|global_tile| {
            for &(out_addr, raw_addr, rows, t_start, t_count, raw_len) in &table[..n_specs] {
                if global_tile >= t_start && global_tile < t_start + t_count {
                    let local_tile = global_tile - t_start;
                    let row_start = local_tile * chunk_rows;
                    let chunk_len = (rows - row_start).min(chunk_rows);
                    let byte_start = row_start * stride_bytes;
                    let byte_end = (row_start + chunk_len) * stride_bytes;
                    debug_assert!(byte_end <= raw_len);
                    // SAFETY: Disjoint output ranges and live read-only weight slices per tile.
                    let (out_chunk, raw_chunk) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(row_start),
                                chunk_len,
                            ),
                            core::slice::from_raw_parts(
                                (raw_addr as *const u8).add(byte_start),
                                byte_end - byte_start,
                            ),
                        )
                    };
                    eval_slice(out_chunk, raw_chunk, chunk_len);
                    break;
                }
            }
        });
        return Ok(());
    }
    for (out, raw, rows) in specs.iter_mut() {
        if *rows > 0 {
            eval_slice(out, raw, *rows);
        }
    }
    Ok(())
}

/// Evaluates up to 4 mixed `Q4_K_M`/`Q5_K`/`Q6_K`/`TQ2_0` GEMV projections sharing one
/// pre-quantized [`BlockQ8K`] activation vector across a single macOS spin-team barrier.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported quant formats or
/// [`K3Error::TensorBoundsError`] on slice length mismatches.
#[allow(clippy::too_many_lines)]
pub fn gemv_prequant_group_q8k(
    specs: &mut [(&mut [f32], &[u8], usize, QuantType)],
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let mut total_rows = 0_usize;
    let mut max_stride = 0_usize;
    let mut strides = [0_usize; 4];
    for (i, (out, raw, rows, quant)) in specs.iter().enumerate() {
        let blk_bytes = match *quant {
            QuantType::Q4_K_M => Q4_K_M_BLOCK_BYTES,
            QuantType::Q5_K => Q5_K_BLOCK_BYTES,
            QuantType::Q6_K => Q6_K_BLOCK_BYTES,
            QuantType::TQ2_0 => TQ2_0_BLOCK_BYTES,
            other => {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "gemv_group_q8k".to_owned(),
                    reason: format!("unsupported quant {other:?} for gemv_prequant_group_q8k"),
                });
            }
        };
        let stride_bytes = x_blocks.len().saturating_mul(blk_bytes);
        let need = rows.saturating_mul(stride_bytes);
        if out.len() != *rows || raw.len() < need {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "gemv_prequant_group_q8k".to_owned(),
                offset: 0,
                byte_len: raw.len(),
                buffer_len: need,
                reason: format!(
                    "group q8k spec mismatch: out={}, rows={rows}, raw_len={}, need={need}",
                    out.len(),
                    raw.len()
                ),
            });
        }
        if i < 4 {
            strides[i] = stride_bytes;
        }
        max_stride = max_stride.max(stride_bytes);
        total_rows = total_rows.saturating_add(*rows);
    }
    if total_rows == 0 {
        return Ok(());
    }
    let eval_slice =
        |out: &mut [f32], raw: &[u8], rows: usize, quant: QuantType, stride_bytes: usize| {
            match quant {
                QuantType::Q4_K_M => run_4row_rows_impl(
                    out,
                    raw,
                    rows,
                    stride_bytes,
                    0,
                    stride_bytes,
                    x_blocks,
                    false,
                    dot_q4_k_q8_k_4row_dispatch,
                    dot_q4_k_q8_k_row_dispatch,
                ),
                QuantType::Q5_K => run_4row_rows_impl(
                    out,
                    raw,
                    rows,
                    stride_bytes,
                    0,
                    stride_bytes,
                    x_blocks,
                    false,
                    dot_q5_k_q8_k_4row_dispatch,
                    dot_q5_k_q8_k_row_dispatch,
                ),
                QuantType::Q6_K => run_4row_rows_impl(
                    out,
                    raw,
                    rows,
                    stride_bytes,
                    0,
                    stride_bytes,
                    x_blocks,
                    false,
                    dot_q6_k_q8_k_4row_dispatch,
                    dot_q6_k_q8_k_row_dispatch,
                ),
                QuantType::TQ2_0 => run_4row_rows_impl(
                    out,
                    raw,
                    rows,
                    stride_bytes,
                    0,
                    stride_bytes,
                    x_blocks,
                    false,
                    dot_tq2_0_q8_k_4row,
                    dot_tq2_0_q8_k_row,
                ),
                _ => {}
            }
        };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if specs.len() <= 4
        && let Some((workers, chunk_rows)) = macos_gemv_workers_and_chunk(total_rows, max_stride, 4)
    {
        let mut table = [(
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            QuantType::Q4_K_M,
        ); 4];
        let mut tile_cursor = 0_usize;
        for (i, (out, raw, rows, quant)) in specs.iter_mut().enumerate() {
            let n_tiles = (*rows).div_ceil(chunk_rows);
            table[i] = (
                out.as_mut_ptr() as usize,
                raw.as_ptr() as usize,
                *rows,
                tile_cursor,
                n_tiles,
                raw.len(),
                strides[i],
                *quant,
            );
            tile_cursor += n_tiles;
        }
        let n_specs = specs.len();
        let dispatched =
            crate::aarch64_m5::try_spin_parallel_tiles(workers, tile_cursor, &|global_tile| {
                for &(out_addr, raw_addr, rows, t_start, t_count, raw_len, stride_bytes, quant) in
                    &table[..n_specs]
                {
                    if global_tile >= t_start && global_tile < t_start + t_count {
                        let local_tile = global_tile - t_start;
                        let row_start = local_tile * chunk_rows;
                        let chunk_len = (rows - row_start).min(chunk_rows);
                        let byte_start = row_start * stride_bytes;
                        let byte_end = (row_start + chunk_len) * stride_bytes;
                        debug_assert!(byte_end <= raw_len);
                        // SAFETY: Disjoint output and readable raw slices per spec/tile.
                        let (out_chunk, raw_chunk) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(row_start),
                                    chunk_len,
                                ),
                                core::slice::from_raw_parts(
                                    (raw_addr as *const u8).add(byte_start),
                                    byte_end - byte_start,
                                ),
                            )
                        };
                        eval_slice(out_chunk, raw_chunk, chunk_len, quant, stride_bytes);
                        break;
                    }
                }
            });
        if dispatched {
            return Ok(());
        }
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if specs.len() <= 4
        && total_rows >= 64
        && rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
    {
        let threads = rayon::current_num_threads().max(1);
        let chunk_rows = ((total_rows.div_ceil(threads * 2)).max(16) + 3) & !3;
        let mut table = [(
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            0_usize,
            QuantType::Q4_K_M,
        ); 4];
        let mut tile_cursor = 0_usize;
        for (i, (out, raw, rows, quant)) in specs.iter_mut().enumerate() {
            let n_tiles = (*rows).div_ceil(chunk_rows);
            table[i] = (
                out.as_mut_ptr() as usize,
                raw.as_ptr() as usize,
                *rows,
                tile_cursor,
                n_tiles,
                raw.len(),
                strides[i],
                *quant,
            );
            tile_cursor += n_tiles;
        }
        let n_specs = specs.len();
        (0..tile_cursor).into_par_iter().for_each(|global_tile| {
            for &(out_addr, raw_addr, rows, t_start, t_count, raw_len, stride_bytes, quant) in
                &table[..n_specs]
            {
                if global_tile >= t_start && global_tile < t_start + t_count {
                    let local_tile = global_tile - t_start;
                    let row_start = local_tile * chunk_rows;
                    let chunk_len = (rows - row_start).min(chunk_rows);
                    let byte_start = row_start * stride_bytes;
                    let byte_end = (row_start + chunk_len) * stride_bytes;
                    debug_assert!(byte_end <= raw_len);
                    // SAFETY: Disjoint output ranges and live read-only weight slices per tile.
                    let (out_chunk, raw_chunk) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(row_start),
                                chunk_len,
                            ),
                            core::slice::from_raw_parts(
                                (raw_addr as *const u8).add(byte_start),
                                byte_end - byte_start,
                            ),
                        )
                    };
                    eval_slice(out_chunk, raw_chunk, chunk_len, quant, stride_bytes);
                    break;
                }
            }
        });
        return Ok(());
    }
    for (i, (out, raw, rows, quant)) in specs.iter_mut().enumerate() {
        if *rows > 0 {
            let stride = if i < 4 {
                strides[i]
            } else {
                let blk_bytes = match *quant {
                    QuantType::Q4_K_M => Q4_K_M_BLOCK_BYTES,
                    QuantType::Q5_K => Q5_K_BLOCK_BYTES,
                    QuantType::Q6_K => Q6_K_BLOCK_BYTES,
                    QuantType::TQ2_0 => TQ2_0_BLOCK_BYTES,
                    _ => unreachable!(),
                };
                x_blocks.len().saturating_mul(blk_bytes)
            };
            eval_slice(out, raw, *rows, *quant, stride);
        }
    }
    Ok(())
}

/// Fuses `gate` and `up` `Q4_0`/`Q8_0`/`Q5_0` GEMV projections with `SwiGLU` per L1-resident row
/// tile, writing `silu(gate) * up` directly into `ffn_act` in a single spin-team barrier.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported `quant` or [`K3Error::TensorBoundsError`]
/// on slice length mismatches.
#[allow(clippy::too_many_lines)]
pub fn gemv_swiglu_pair_q8_0(
    ffn_act: &mut [f32],
    gate_raw: &[u8],
    up_raw: &[u8],
    rows: usize,
    quant: QuantType,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let blk_bytes = match quant {
        QuantType::Q4_0 => Q4_0_BLOCK_BYTES,
        QuantType::Q8_0 => Q8_0_BLOCK_BYTES,
        QuantType::Q5_0 => Q5_0_BLOCK_BYTES,
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "gemv_swiglu_pair_q8_0".to_owned(),
                reason: format!("unsupported quant {other:?} for gemv_swiglu_pair_q8_0"),
            });
        }
    };
    let stride_bytes = x_blocks.len().saturating_mul(blk_bytes);
    let need = rows.saturating_mul(stride_bytes);
    if ffn_act.len() != rows || gate_raw.len() < need || up_raw.len() < need {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "gemv_swiglu_pair_q8_0".to_owned(),
            offset: 0,
            byte_len: gate_raw.len().min(up_raw.len()),
            buffer_len: need,
            reason: format!(
                "swiglu pair mismatch: out={}, rows={rows}, gate_len={}, up_len={}, need={need}",
                ffn_act.len(),
                gate_raw.len(),
                up_raw.len()
            ),
        });
    }
    if rows == 0 {
        return Ok(());
    }
    let eval_chunk = |out_chunk: &mut [f32], g_chunk: &[u8], u_chunk: &[u8]| {
        const SUB: usize = 256;
        let mut g_tmp = [0.0_f32; SUB];
        let mut u_tmp = [0.0_f32; SUB];
        let mut off = 0_usize;
        while off < out_chunk.len() {
            let len = (out_chunk.len() - off).min(SUB);
            let b0 = off * stride_bytes;
            let b1 = (off + len) * stride_bytes;
            match quant {
                QuantType::Q4_0 => {
                    run_4row_rows_impl(
                        &mut g_tmp[..len],
                        &g_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q4_0_q8_0_4row,
                        dot_q4_0_q8_0_row,
                    );
                    run_4row_rows_impl(
                        &mut u_tmp[..len],
                        &u_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q4_0_q8_0_4row,
                        dot_q4_0_q8_0_row,
                    );
                }
                QuantType::Q8_0 => {
                    run_4row_rows_impl(
                        &mut g_tmp[..len],
                        &g_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q8_0_q8_0_4row,
                        dot_q8_0_q8_0_row,
                    );
                    run_4row_rows_impl(
                        &mut u_tmp[..len],
                        &u_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q8_0_q8_0_4row,
                        dot_q8_0_q8_0_row,
                    );
                }
                QuantType::Q5_0 => {
                    run_4row_rows_impl(
                        &mut g_tmp[..len],
                        &g_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q5_0_q8_0_4row,
                        dot_q5_0_q8_0_row,
                    );
                    run_4row_rows_impl(
                        &mut u_tmp[..len],
                        &u_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q5_0_q8_0_4row,
                        dot_q5_0_q8_0_row,
                    );
                }
                _ => {}
            }
            let _ = crate::swiglu::swiglu_f32(
                &mut out_chunk[off..off + len],
                &g_tmp[..len],
                &u_tmp[..len],
            );
            off += len;
        }
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if let Some((workers, chunk_rows)) =
        macos_gemv_workers_and_chunk(rows, stride_bytes.saturating_mul(2), 4)
    {
        let num_tiles = rows.div_ceil(chunk_rows);
        let out_addr = ffn_act.as_mut_ptr() as usize;
        let g_addr = gate_raw.as_ptr() as usize;
        let u_addr = up_raw.as_ptr() as usize;
        let dispatched = crate::aarch64_m5::try_spin_parallel_tiles(workers, num_tiles, &|tile| {
            let row_start = tile * chunk_rows;
            let chunk_len = (rows - row_start).min(chunk_rows);
            let b0 = row_start * stride_bytes;
            let b_len = chunk_len * stride_bytes;
            // SAFETY: Dynamic tiles cover strictly disjoint output ranges and valid read slices.
            let (out_chunk, g_chunk, u_chunk) = unsafe {
                (
                    core::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(row_start),
                        chunk_len,
                    ),
                    core::slice::from_raw_parts((g_addr as *const u8).add(b0), b_len),
                    core::slice::from_raw_parts((u_addr as *const u8).add(b0), b_len),
                )
            };
            eval_chunk(out_chunk, g_chunk, u_chunk);
        });
        if dispatched {
            return Ok(());
        }
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if rows >= 64 && rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 {
        let threads = rayon::current_num_threads().max(1);
        let chunk_rows = ((rows.div_ceil(threads * 2)).max(16) + 3) & !3;
        ffn_act
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(tile, out_chunk)| {
                let row_start = tile * chunk_rows;
                let b0 = row_start * stride_bytes;
                let b_len = out_chunk.len() * stride_bytes;
                eval_chunk(
                    out_chunk,
                    &gate_raw[b0..b0 + b_len],
                    &up_raw[b0..b0 + b_len],
                );
            });
        return Ok(());
    }
    eval_chunk(ffn_act, &gate_raw[..need], &up_raw[..need]);
    Ok(())
}

/// Fuses `gate` and `up` `Q4_K_M`/`Q5_K`/`Q6_K` GEMV projections with `SwiGLU` per L1-resident
/// row tile, writing `silu(gate) * up` directly into `ffn_act` in a single spin-team barrier.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported `quant` or [`K3Error::TensorBoundsError`]
/// on slice length mismatches.
#[allow(clippy::too_many_lines)]
pub fn gemv_swiglu_pair_q8k(
    ffn_act: &mut [f32],
    gate_raw: &[u8],
    up_raw: &[u8],
    rows: usize,
    quant: QuantType,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let blk_bytes = match quant {
        QuantType::Q4_K_M => Q4_K_M_BLOCK_BYTES,
        QuantType::Q5_K => Q5_K_BLOCK_BYTES,
        QuantType::Q6_K => Q6_K_BLOCK_BYTES,
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "gemv_swiglu_pair_q8k".to_owned(),
                reason: format!("unsupported quant {other:?} for gemv_swiglu_pair_q8k"),
            });
        }
    };
    let stride_bytes = x_blocks.len().saturating_mul(blk_bytes);
    let need = rows.saturating_mul(stride_bytes);
    if ffn_act.len() != rows || gate_raw.len() < need || up_raw.len() < need {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "gemv_swiglu_pair_q8k".to_owned(),
            offset: 0,
            byte_len: gate_raw.len().min(up_raw.len()),
            buffer_len: need,
            reason: format!(
                "swiglu q8k pair mismatch: out={}, rows={rows}, gate_len={}, up_len={}, need={need}",
                ffn_act.len(),
                gate_raw.len(),
                up_raw.len()
            ),
        });
    }
    if rows == 0 {
        return Ok(());
    }
    let eval_chunk = |out_chunk: &mut [f32], g_chunk: &[u8], u_chunk: &[u8]| {
        const SUB: usize = 192;
        let mut g_tmp = [0.0_f32; SUB];
        let mut u_tmp = [0.0_f32; SUB];
        let mut off = 0_usize;
        while off < out_chunk.len() {
            let len = (out_chunk.len() - off).min(SUB);
            let b0 = off * stride_bytes;
            let b1 = (off + len) * stride_bytes;
            match quant {
                QuantType::Q4_K_M => {
                    run_4row_rows_impl(
                        &mut g_tmp[..len],
                        &g_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q4_k_q8_k_4row_dispatch,
                        dot_q4_k_q8_k_row_dispatch,
                    );
                    run_4row_rows_impl(
                        &mut u_tmp[..len],
                        &u_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q4_k_q8_k_4row_dispatch,
                        dot_q4_k_q8_k_row_dispatch,
                    );
                }
                QuantType::Q5_K => {
                    run_4row_rows_impl(
                        &mut g_tmp[..len],
                        &g_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q5_k_q8_k_4row_dispatch,
                        dot_q5_k_q8_k_row_dispatch,
                    );
                    run_4row_rows_impl(
                        &mut u_tmp[..len],
                        &u_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q5_k_q8_k_4row_dispatch,
                        dot_q5_k_q8_k_row_dispatch,
                    );
                }
                QuantType::Q6_K => {
                    run_4row_rows_impl(
                        &mut g_tmp[..len],
                        &g_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q6_k_q8_k_4row_dispatch,
                        dot_q6_k_q8_k_row_dispatch,
                    );
                    run_4row_rows_impl(
                        &mut u_tmp[..len],
                        &u_chunk[b0..b1],
                        len,
                        stride_bytes,
                        0,
                        stride_bytes,
                        x_blocks,
                        false,
                        dot_q6_k_q8_k_4row_dispatch,
                        dot_q6_k_q8_k_row_dispatch,
                    );
                }
                _ => {}
            }
            let _ = crate::swiglu::swiglu_f32(
                &mut out_chunk[off..off + len],
                &g_tmp[..len],
                &u_tmp[..len],
            );
            off += len;
        }
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if let Some((workers, chunk_rows)) =
        macos_gemv_workers_and_chunk(rows, stride_bytes.saturating_mul(2), 4)
    {
        let num_tiles = rows.div_ceil(chunk_rows);
        let out_addr = ffn_act.as_mut_ptr() as usize;
        let g_addr = gate_raw.as_ptr() as usize;
        let u_addr = up_raw.as_ptr() as usize;
        let dispatched = crate::aarch64_m5::try_spin_parallel_tiles(workers, num_tiles, &|tile| {
            let row_start = tile * chunk_rows;
            let chunk_len = (rows - row_start).min(chunk_rows);
            let b0 = row_start * stride_bytes;
            let b_len = chunk_len * stride_bytes;
            // SAFETY: Dynamic tiles cover strictly disjoint output ranges and valid read slices.
            let (out_chunk, g_chunk, u_chunk) = unsafe {
                (
                    core::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(row_start),
                        chunk_len,
                    ),
                    core::slice::from_raw_parts((g_addr as *const u8).add(b0), b_len),
                    core::slice::from_raw_parts((u_addr as *const u8).add(b0), b_len),
                )
            };
            eval_chunk(out_chunk, g_chunk, u_chunk);
        });
        if dispatched {
            return Ok(());
        }
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if rows >= 64 && rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 {
        let threads = rayon::current_num_threads().max(1);
        let chunk_rows = ((rows.div_ceil(threads * 2)).max(16) + 3) & !3;
        ffn_act
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(tile, out_chunk)| {
                let row_start = tile * chunk_rows;
                let b0 = row_start * stride_bytes;
                let b_len = out_chunk.len() * stride_bytes;
                eval_chunk(
                    out_chunk,
                    &gate_raw[b0..b0 + b_len],
                    &up_raw[b0..b0 + b_len],
                );
            });
        return Ok(());
    }
    eval_chunk(ffn_act, &gate_raw[..need], &up_raw[..need]);
    Ok(())
}

/// Evaluates up to 4 `Q4_0`/`Q8_0`/`Q5_0` GEMV projections with distinct [`BlockQ8_0`] input
/// vectors across a single macOS spin-team barrier (e.g. RWKV-7 shifted `r`, `k`, `v`).
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported `quant` or [`K3Error::TensorBoundsError`]
/// on slice length mismatches.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub fn gemv_multi_input_q8_0_group(
    specs: &mut [(&mut [f32], &[u8], usize, &[BlockQ8_0])],
    quant: QuantType,
) -> Result<(), K3Error> {
    let blk_bytes = match quant {
        QuantType::Q4_0 => Q4_0_BLOCK_BYTES,
        QuantType::Q8_0 => Q8_0_BLOCK_BYTES,
        QuantType::Q5_0 => Q5_0_BLOCK_BYTES,
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "gemv_multi_input_q8_0_group".to_owned(),
                reason: format!("unsupported quant {other:?} for gemv_multi_input_q8_0_group"),
            });
        }
    };
    let mut total_rows = 0_usize;
    let mut max_stride = 0_usize;
    for (out, raw, rows, x_blocks) in specs.iter() {
        let stride_bytes = x_blocks.len().saturating_mul(blk_bytes);
        let need = rows.saturating_mul(stride_bytes);
        if out.len() != *rows || raw.len() < need {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "gemv_multi_input_q8_0_group".to_owned(),
                offset: 0,
                byte_len: raw.len(),
                buffer_len: need,
                reason: format!(
                    "multi-input spec mismatch: out={}, rows={rows}, raw_len={}, need={need}",
                    out.len(),
                    raw.len()
                ),
            });
        }
        max_stride = max_stride.max(stride_bytes);
        total_rows = total_rows.saturating_add(*rows);
    }
    if total_rows == 0 {
        return Ok(());
    }
    let eval_slice = |out: &mut [f32], raw: &[u8], rows: usize, x_blocks: &[BlockQ8_0]| {
        let stride_bytes = x_blocks.len().saturating_mul(blk_bytes);
        match quant {
            QuantType::Q4_0 => run_4row_rows_impl(
                out,
                raw,
                rows,
                stride_bytes,
                0,
                stride_bytes,
                x_blocks,
                false,
                dot_q4_0_q8_0_4row,
                dot_q4_0_q8_0_row,
            ),
            QuantType::Q8_0 => run_4row_rows_impl(
                out,
                raw,
                rows,
                stride_bytes,
                0,
                stride_bytes,
                x_blocks,
                false,
                dot_q8_0_q8_0_4row,
                dot_q8_0_q8_0_row,
            ),
            QuantType::Q5_0 => run_4row_rows_impl(
                out,
                raw,
                rows,
                stride_bytes,
                0,
                stride_bytes,
                x_blocks,
                false,
                dot_q5_0_q8_0_4row,
                dot_q5_0_q8_0_row,
            ),
            _ => {}
        }
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if specs.len() <= 4
        && let Some((workers, chunk_rows)) = macos_gemv_workers_and_chunk(total_rows, max_stride, 4)
    {
        let mut table = [(
            0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize,
        ); 4];
        let mut tile_cursor = 0_usize;
        for (i, (out, raw, rows, x_blocks)) in specs.iter_mut().enumerate() {
            let n_tiles = (*rows).div_ceil(chunk_rows);
            let stride = x_blocks.len().saturating_mul(blk_bytes);
            table[i] = (
                out.as_mut_ptr() as usize,
                raw.as_ptr() as usize,
                *rows,
                tile_cursor,
                n_tiles,
                stride,
                x_blocks.as_ptr() as usize,
                x_blocks.len(),
            );
            tile_cursor += n_tiles;
        }
        let n_specs = specs.len();
        let dispatched =
            crate::aarch64_m5::try_spin_parallel_tiles(workers, tile_cursor, &|global_tile| {
                for &(out_addr, raw_addr, rows, t_start, t_count, stride_bytes, x_addr, x_len) in
                    &table[..n_specs]
                {
                    if global_tile >= t_start && global_tile < t_start + t_count {
                        let local_tile = global_tile - t_start;
                        let row_start = local_tile * chunk_rows;
                        let chunk_len = (rows - row_start).min(chunk_rows);
                        let byte_start = row_start * stride_bytes;
                        let byte_len = chunk_len * stride_bytes;
                        // SAFETY: Disjoint output ranges and live read-only weight and Q8_0 slices.
                        let (out_chunk, raw_chunk, x_slice) = unsafe {
                            (
                                core::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(row_start),
                                    chunk_len,
                                ),
                                core::slice::from_raw_parts(
                                    (raw_addr as *const u8).add(byte_start),
                                    byte_len,
                                ),
                                core::slice::from_raw_parts(x_addr as *const BlockQ8_0, x_len),
                            )
                        };
                        eval_slice(out_chunk, raw_chunk, chunk_len, x_slice);
                        break;
                    }
                }
            });
        if dispatched {
            return Ok(());
        }
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if specs.len() <= 4
        && total_rows >= 64
        && rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1
    {
        let threads = rayon::current_num_threads().max(1);
        let chunk_rows = ((total_rows.div_ceil(threads * 2)).max(16) + 3) & !3;
        let mut table = [(
            0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize, 0_usize,
        ); 4];
        let mut tile_cursor = 0_usize;
        for (i, (out, raw, rows, x_blocks)) in specs.iter_mut().enumerate() {
            let n_tiles = (*rows).div_ceil(chunk_rows);
            let stride = x_blocks.len().saturating_mul(blk_bytes);
            table[i] = (
                out.as_mut_ptr() as usize,
                raw.as_ptr() as usize,
                *rows,
                tile_cursor,
                n_tiles,
                stride,
                x_blocks.as_ptr() as usize,
                x_blocks.len(),
            );
            tile_cursor += n_tiles;
        }
        let n_specs = specs.len();
        (0..tile_cursor).into_par_iter().for_each(|global_tile| {
            for &(out_addr, raw_addr, rows, t_start, t_count, stride_bytes, x_addr, x_len) in
                &table[..n_specs]
            {
                if global_tile >= t_start && global_tile < t_start + t_count {
                    let local_tile = global_tile - t_start;
                    let row_start = local_tile * chunk_rows;
                    let chunk_len = (rows - row_start).min(chunk_rows);
                    let byte_start = row_start * stride_bytes;
                    let byte_len = chunk_len * stride_bytes;
                    // SAFETY: Disjoint output ranges and live read-only weight and Q8_0 slices.
                    let (out_chunk, raw_chunk, x_slice) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(row_start),
                                chunk_len,
                            ),
                            core::slice::from_raw_parts(
                                (raw_addr as *const u8).add(byte_start),
                                byte_len,
                            ),
                            core::slice::from_raw_parts(x_addr as *const BlockQ8_0, x_len),
                        )
                    };
                    eval_slice(out_chunk, raw_chunk, chunk_len, x_slice);
                    break;
                }
            }
        });
        return Ok(());
    }
    for (out, raw, rows, x_blocks) in specs.iter_mut() {
        if *rows > 0 {
            eval_slice(out, raw, *rows, x_blocks);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
pub(crate) fn run_4row_parallel_gemv<X, F4, F1>(
    output: &mut [f32],
    raw_bytes: &[u8],
    rows: usize,
    row_stride_bytes: usize,
    x_blocks: &[X],
    kernel_4x: F4,
    kernel_1x: F1,
) where
    X: Sync,
    F4: Fn(&[u8], &[u8], &[u8], &[u8], &[X]) -> [f32; 4] + Sync,
    F1: Fn(&[u8], &[X]) -> f32 + Sync,
{
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if let Some((workers, chunk_rows)) = macos_gemv_workers_and_chunk(rows, row_stride_bytes, 4) {
        let num_tiles = rows.div_ceil(chunk_rows);
        let out_addr = output.as_mut_ptr() as usize;
        let dispatched = crate::aarch64_m5::try_spin_parallel_tiles(workers, num_tiles, &|tile| {
            let row_start = tile * chunk_rows;
            let chunk_len = (rows - row_start).min(chunk_rows);
            let byte_start = row_start * row_stride_bytes;
            let byte_end = (row_start + chunk_len) * row_stride_bytes;
            // SAFETY: Dynamic tile indices `[row_start..row_start + chunk_len]` are strictly
            // disjoint within `output[..rows]`, and caller blocks until all workers finish.
            let out_chunk = unsafe {
                core::slice::from_raw_parts_mut((out_addr as *mut f32).add(row_start), chunk_len)
            };
            run_4row_rows_impl(
                out_chunk,
                &raw_bytes[byte_start..byte_end],
                chunk_len,
                row_stride_bytes,
                0,
                row_stride_bytes,
                x_blocks,
                false,
                &kernel_4x,
                &kernel_1x,
            );
        });
        if dispatched {
            return;
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if rows.saturating_mul(row_stride_bytes) < 131_072 {
        run_4row_rows_impl(
            output,
            raw_bytes,
            rows,
            row_stride_bytes,
            0,
            row_stride_bytes,
            x_blocks,
            false,
            kernel_4x,
            kernel_1x,
        );
        return;
    }

    #[cfg(not(miri))]
    if rows >= 128
        && rows.saturating_mul(x_blocks.len()) >= 512
        && rayon::current_thread_index().is_some()
    {
        let threads = rayon::current_num_threads().max(1);
        if threads > 1 {
            #[cfg(target_arch = "aarch64")]
            let chunk_rows = {
                const AARCH64_MIN_PAR_BYTES: usize = 16_384;
                let total_bytes = rows.saturating_mul(row_stride_bytes);
                if total_bytes < AARCH64_MIN_PAR_BYTES {
                    return run_4row_rows_impl(
                        output,
                        raw_bytes,
                        rows,
                        row_stride_bytes,
                        0,
                        row_stride_bytes,
                        x_blocks,
                        false,
                        kernel_4x,
                        kernel_1x,
                    );
                }
                rows.div_ceil(threads * 6)
                    .clamp(16, 128)
                    .next_multiple_of(4)
            };
            #[cfg(not(target_arch = "aarch64"))]
            let chunk_rows = rows.div_ceil(threads * 6).max(32).next_multiple_of(4);
            output[..rows]
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let row_start = chunk_idx * chunk_rows;
                    let byte_start = row_start * row_stride_bytes;
                    let byte_end = (row_start + out_chunk.len()) * row_stride_bytes;
                    run_4row_rows_impl(
                        out_chunk,
                        &raw_bytes[byte_start..byte_end],
                        out_chunk.len(),
                        row_stride_bytes,
                        0,
                        row_stride_bytes,
                        x_blocks,
                        false,
                        &kernel_4x,
                        &kernel_1x,
                    );
                });
            return;
        }
    }

    run_4row_rows_impl(
        output,
        raw_bytes,
        rows,
        row_stride_bytes,
        0,
        row_stride_bytes,
        x_blocks,
        false,
        kernel_4x,
        kernel_1x,
    );
}

#[inline]
fn dot_i2_s_q8_0_block(w_blk: &[u8], x_blks: &[BlockQ8_0]) -> f32 {
    let Ok(w_arr) = <&[u8; I2_S_BLOCK_BYTES]>::try_from(w_blk) else {
        return 0.0;
    };
    let mut w_i8 = [0_i8; I2_S_BLOCK_ELEMENTS];
    unpack_i2_s_block_i8(w_arr, &mut w_i8);
    let mut sum = 0.0_f32;
    for (sb, x_blk) in x_blks.iter().take(4).enumerate() {
        if x_blk.d != 0.0 {
            let dot_sb = dot_i8_vector(
                &w_i8[sb * Q8_0_BLOCK_ELEMENTS..(sb + 1) * Q8_0_BLOCK_ELEMENTS],
                &x_blk.qs,
            );
            sum += x_blk.d * i32_to_f32(dot_sb);
        }
    }
    sum
}

#[inline]
pub(crate) fn dot_i2_s_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    w_blocks
        .chunks_exact(I2_S_BLOCK_BYTES)
        .zip(x_blocks.chunks_exact(4))
        .map(|(wb, xb)| dot_i2_s_q8_0_block(wb, xb))
        .sum()
}

#[inline]
pub(crate) fn dot_i2_s_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_i2_s_q8_0_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(any(not(target_arch = "aarch64"), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.chunks_exact(4).enumerate() {
            let off = idx * I2_S_BLOCK_BYTES;
            acc[0] += dot_i2_s_q8_0_block(&r0[off..off + I2_S_BLOCK_BYTES], xb);
            acc[1] += dot_i2_s_q8_0_block(&r1[off..off + I2_S_BLOCK_BYTES], xb);
            acc[2] += dot_i2_s_q8_0_block(&r2[off..off + I2_S_BLOCK_BYTES], xb);
            acc[3] += dot_i2_s_q8_0_block(&r3[off..off + I2_S_BLOCK_BYTES], xb);
        }
        acc
    }
}

fn check_q8_block_len(
    name: &str,
    weights: &TensorView<'_>,
    blocks_per_row: usize,
    x_len: usize,
) -> Result<(), K3Error> {
    if x_len != blocks_per_row {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: x_len,
            buffer_len: blocks_per_row,
            reason: format!("{name}: x_blocks len {x_len} != expected {blocks_per_row}"),
        });
    }
    Ok(())
}

/// Computes 4-row `M = 1` GEMV over `Q4_0` weights and pre-quantized [`BlockQ8_0`] activations
/// (`N % 4` tail handled cleanly, zero heap allocations).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q4_0_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q4_0_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::Q4_0, output.len(), weights, cols)?;
    let blocks_per_row = cols / Q4_0_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q4_0_q8_0", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q4_0_BLOCK_BYTES,
        x_blocks,
        dot_q4_0_q8_0_4row,
        dot_q4_0_q8_0_row,
    );
    Ok(())
}

/// Alias for [`gemv_q4_0_q8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid weights or activation block lengths.
pub fn gemv_q4_0_q8_0_4x(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    gemv_q4_0_q8_0(output, weights, x_blocks)
}

/// Computes 4-row `M = 1` GEMV over `Q5_0` weights and pre-quantized [`BlockQ8_0`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q5_0_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q5_0_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::Q5_0, output.len(), weights, cols)?;
    let blocks_per_row = cols / Q5_0_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q5_0_q8_0", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q5_0_BLOCK_BYTES,
        x_blocks,
        dot_q5_0_q8_0_4row,
        dot_q5_0_q8_0_row,
    );
    Ok(())
}

/// Alias for [`gemv_q5_0_q8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid weights or activation block lengths.
pub fn gemv_q5_0_q8_0_4x(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    gemv_q5_0_q8_0(output, weights, x_blocks)
}

/// Computes 4-row `M = 1` GEMV over `Q8_0` weights and pre-quantized [`BlockQ8_0`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q8_0_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q8_0_BLOCK_ELEMENTS;
    let (rows, _) = validate_q8_0_dimensions(output.len(), weights, cols)?;
    let blocks_per_row = cols / Q8_0_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q8_0_q8_0", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q8_0_BLOCK_BYTES,
        x_blocks,
        dot_q8_0_q8_0_4row,
        dot_q8_0_q8_0_row,
    );
    Ok(())
}

/// Alias for [`gemv_q8_0_q8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid weights or activation block lengths.
pub fn gemv_q8_0_q8_0_4x(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    gemv_q8_0_q8_0(output, weights, x_blocks)
}

/// Computes 4-row `M = 1` GEMV over `BitNet.cpp` `I2_S` weights and pre-quantized [`BlockQ8_0`]
/// activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_i2_s_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q8_0_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::I2_S, output.len(), weights, cols)?;
    let blocks_per_row = cols / I2_S_BLOCK_ELEMENTS;
    check_q8_block_len(
        "gemv_i2_s_q8_0",
        weights,
        blocks_per_row * 4,
        x_blocks.len(),
    )?;
    let raw_bytes = weights.as_bytes();
    let payload_bytes = rows * blocks_per_row * I2_S_BLOCK_BYTES;
    let scale = read_i2_s_trailer_scale(&raw_bytes[payload_bytes..]);
    if scale == 0.0 {
        output[..rows].fill(0.0);
        return Ok(());
    }
    run_4row_parallel_gemv(
        output,
        &raw_bytes[..payload_bytes],
        rows,
        blocks_per_row * I2_S_BLOCK_BYTES,
        x_blocks,
        dot_i2_s_q8_0_4row,
        dot_i2_s_q8_0_row,
    );
    for slot in &mut output[..rows] {
        *slot *= scale;
    }
    Ok(())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(
    clippy::too_many_arguments,
    reason = "internal stack-chunked RVV dispatch helper parameterized over 4x and 1x block kernels"
)]
pub(crate) fn vec_dot_q8_0_chunked_rvv<F4, F1>(
    output: &mut [f32],
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
    blk_bytes: usize,
    mut kernel_4x: F4,
    mut kernel_1x: F1,
) where
    F4: FnMut(&[u8], &[u8], &[u8], &[u8], &[BlockQ8_0]) -> [f32; 4],
    F1: FnMut(&[u8], &[BlockQ8_0]) -> f32,
{
    let blocks_per_row = cols / Q8_0_BLOCK_ELEMENTS;
    let row_stride_bytes = blocks_per_row * blk_bytes;
    let mut x_scratch = [BlockQ8_0::ZERO; Q8_0_STACK_BLOCKS];
    let mut blk_start = 0_usize;
    while blk_start < blocks_per_row {
        let count = (blocks_per_row - blk_start).min(Q8_0_STACK_BLOCKS);
        let elem_start = blk_start * Q8_0_BLOCK_ELEMENTS;
        let elem_end = elem_start + count * Q8_0_BLOCK_ELEMENTS;
        let _ = quantize_row_q8_0_f32(&input[elem_start..elem_end], &mut x_scratch[..count]);
        let accumulate = blk_start > 0;
        run_4row_chunked_gemv(
            output,
            raw_bytes,
            rows,
            row_stride_bytes,
            blk_start,
            blk_bytes,
            &x_scratch[..count],
            accumulate,
            &mut kernel_4x,
            &mut kernel_1x,
        );
        blk_start += count;
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q4_0_4row_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) =
        validate_quant_matvec_dimensions(QuantType::Q4_0, output.len(), weights, input.len())?;
    vec_dot_q8_0_chunked_rvv(
        output,
        weights.as_bytes(),
        rows,
        cols,
        input,
        Q4_0_BLOCK_BYTES,
        dot_q4_0_q8_0_4row,
        dot_q4_0_q8_0_row,
    );
    Ok(())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q5_0_4row_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) =
        validate_quant_matvec_dimensions(QuantType::Q5_0, output.len(), weights, input.len())?;
    vec_dot_q8_0_chunked_rvv(
        output,
        weights.as_bytes(),
        rows,
        cols,
        input,
        Q5_0_BLOCK_BYTES,
        dot_q5_0_q8_0_4row,
        dot_q5_0_q8_0_row,
    );
    Ok(())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q8_0_4row_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) = validate_q8_0_dimensions(output.len(), weights, input.len())?;
    vec_dot_q8_0_chunked_rvv(
        output,
        weights.as_bytes(),
        rows,
        cols,
        input,
        Q8_0_BLOCK_BYTES,
        dot_q8_0_q8_0_4row,
        dot_q8_0_q8_0_row,
    );
    Ok(())
}

// ================================================================================================
// Direct Q4_K / Q5_K / Q6_K / TQ1_0 / TQ2_0 x BlockQ8K block & 4-row M=1 GEMV kernels
// ================================================================================================

#[inline]
pub(crate) fn unpack_q4_q5_k_scales_mins(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0_u8; 8];
    let mut m = [0_u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 0x3F;
        m[j] = scales[j + 4] & 0x3F;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, m)
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q4_k_q8_k_block_scalar(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let dmin = f16_to_f32_finite(u16::from_le_bytes([w_blk[2], w_blk[3]]));
    if (d == 0.0 && dmin == 0.0) || x_blk.d == 0.0 {
        return 0.0;
    }
    let (sc, mins) = unpack_q4_q5_k_scales_mins(&w_blk[4..16]);
    let qs = &w_blk[16..144];
    let mut sumi = 0_i32;
    let mut sum_mins = 0_i32;
    for chunk in 0..4 {
        let is = chunk * 2;
        let q_sub = &qs[chunk * 32..(chunk + 1) * 32];
        let x_lo = &x_blk.qs[chunk * 64..chunk * 64 + 32];
        let x_hi = &x_blk.qs[chunk * 64 + 32..chunk * 64 + 64];
        let mut s_lo = 0_i32;
        let mut s_hi = 0_i32;
        for l in 0..32 {
            let b = q_sub[l];
            s_lo += i32::from(b & 0x0F) * i32::from(x_lo[l]);
            s_hi += i32::from(b >> 4) * i32::from(x_hi[l]);
        }
        sumi += i32::from(sc[is]) * s_lo + i32::from(sc[is + 1]) * s_hi;
        let bsum_lo = i32::from(x_blk.bsums[chunk * 4]) + i32::from(x_blk.bsums[chunk * 4 + 1]);
        let bsum_hi = i32::from(x_blk.bsums[chunk * 4 + 2]) + i32::from(x_blk.bsums[chunk * 4 + 3]);
        sum_mins += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
    }
    (d * x_blk.d) * i32_to_f32(sumi) - (dmin * x_blk.d) * i32_to_f32(sum_mins)
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q5_k_q8_k_block_scalar(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([w_blk[0], w_blk[1]]));
    let dmin = f16_to_f32_finite(u16::from_le_bytes([w_blk[2], w_blk[3]]));
    if (d == 0.0 && dmin == 0.0) || x_blk.d == 0.0 {
        return 0.0;
    }
    let (sc, mins) = unpack_q4_q5_k_scales_mins(&w_blk[4..16]);
    let qh = &w_blk[16..48];
    let qs = &w_blk[48..176];
    let mut sumi = 0_i32;
    let mut sum_mins = 0_i32;
    for chunk in 0..4 {
        let is = chunk * 2;
        let u1 = 1_u8 << (chunk * 2);
        let u2 = 2_u8 << (chunk * 2);
        let q_sub = &qs[chunk * 32..(chunk + 1) * 32];
        let x_lo = &x_blk.qs[chunk * 64..chunk * 64 + 32];
        let x_hi = &x_blk.qs[chunk * 64 + 32..chunk * 64 + 64];
        let mut s_lo = 0_i32;
        let mut s_hi = 0_i32;
        for l in 0..32 {
            let b = q_sub[l];
            let hb1 = if (qh[l] & u1) != 0 { 16_i32 } else { 0_i32 };
            let hb2 = if (qh[l] & u2) != 0 { 16_i32 } else { 0_i32 };
            s_lo += (i32::from(b & 0x0F) | hb1) * i32::from(x_lo[l]);
            s_hi += (i32::from(b >> 4) | hb2) * i32::from(x_hi[l]);
        }
        sumi += i32::from(sc[is]) * s_lo + i32::from(sc[is + 1]) * s_hi;
        let bsum_lo = i32::from(x_blk.bsums[chunk * 4]) + i32::from(x_blk.bsums[chunk * 4 + 1]);
        let bsum_hi = i32::from(x_blk.bsums[chunk * 4 + 2]) + i32::from(x_blk.bsums[chunk * 4 + 3]);
        sum_mins += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
    }
    (d * x_blk.d) * i32_to_f32(sumi) - (dmin * x_blk.d) * i32_to_f32(sum_mins)
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q6_k_q8_k_block_scalar(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([w_blk[208], w_blk[209]]));
    if d == 0.0 || x_blk.d == 0.0 {
        return 0.0;
    }
    let ql = &w_blk[0..128];
    let qh = &w_blk[128..192];
    let scales = &w_blk[192..208];
    let mut sumi = 0_i32;

    for half_idx in 0..2 {
        let n = half_idx * 128;
        let q_lo_off = half_idx * 64;
        let q_hi_off = half_idx * 32;
        let sc_base = half_idx * 8;
        for is in 0..2 {
            let l_base = is * 16;
            let sc1 = i32::from(i8::from_ne_bytes([scales[sc_base + is]]));
            let sc2 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 2]]));
            let sc3 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 4]]));
            let sc4 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 6]]));
            let (mut s1, mut s2, mut s3, mut s4) = (0_i32, 0_i32, 0_i32, 0_i32);
            for l in l_base..l_base + 16 {
                let b_lo = ql[q_lo_off + l];
                let b_hi = ql[q_lo_off + l + 32];
                let hb = qh[q_hi_off + l];
                let q1 = (i32::from(b_lo & 0x0F) | (i32::from(hb & 0x03) << 4)) - 32;
                let q2 = (i32::from(b_hi & 0x0F) | (i32::from((hb >> 2) & 0x03) << 4)) - 32;
                let q3 = (i32::from(b_lo >> 4) | (i32::from((hb >> 4) & 0x03) << 4)) - 32;
                let q4 = (i32::from(b_hi >> 4) | (i32::from((hb >> 6) & 0x03) << 4)) - 32;
                s1 += q1 * i32::from(x_blk.qs[n + l]);
                s2 += q2 * i32::from(x_blk.qs[n + l + 32]);
                s3 += q3 * i32::from(x_blk.qs[n + l + 64]);
                s4 += q4 * i32::from(x_blk.qs[n + l + 96]);
            }
            sumi += sc1 * s1 + sc2 * s2 + sc3 * s3 + sc4 * s4;
        }
    }
    (d * x_blk.d) * i32_to_f32(sumi)
}

#[inline]
fn unpack_tq1_0_lut(blk: &[u8], out: &mut [i8; TQ1_0_BLOCK_ELEMENTS]) -> f32 {
    let blk_arr: &[u8; TQ1_0_BLOCK_BYTES] = blk.try_into().expect("54-byte TQ1_0 block");
    crate::ime::unpack_tq1_0_block_i8(blk_arr, out)
}

#[inline]
fn dot_tq1_0_q8_k_block(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
    if x_blk.d == 0.0 {
        return 0.0;
    }
    let mut w_i8 = [0_i8; TQ1_0_BLOCK_ELEMENTS];
    let dw = unpack_tq1_0_lut(w_blk, &mut w_i8);
    if dw == 0.0 {
        return 0.0;
    }
    let d_i32 = dot_i8_vector(&w_i8, &x_blk.qs);
    i32_to_f32(d_i32) * (dw * x_blk.d)
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_tq2_0_q8_k_block_scalar(w_blk: &[u8; TQ2_0_BLOCK_BYTES], x_blk: &BlockQ8K) -> f32 {
    if x_blk.d == 0.0 {
        return 0.0;
    }
    let mut w_i8 = [0_i8; TQ2_0_BLOCK_ELEMENTS];
    let dw = unpack_tq2_0_block_i8(w_blk, &mut w_i8);
    if dw == 0.0 {
        return 0.0;
    }
    let d_i32 = dot_i8_vector(&w_i8, &x_blk.qs);
    i32_to_f32(d_i32) * (dw * x_blk.d)
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_k_chunk64_1x_rvv(pqs: *const u8, px: *const i8) -> (i32, i32) {
    let (s_lo, s_hi): (i32, i32);
    // SAFETY: `pqs` holds 32 packed nibble bytes and `px` holds 64 `i8` bytes; `vl = 32` at
    // `e8,m2` -> `e16,m4` -> `e32,m1` fits all `VLEN >= 128` CPUs and processes 32 elements per
    // `vwmul.vv` (`max |15*127| = 1905 << i16::MAX`).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v8, 0",
            "vmv.v.i v9, 0",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "addi t0, {px}, 32",
            "vle8.v v16, ({px})",
            "vle8.v v18, (t0)",
            "vle8.v v2, ({pqs})",
            "vand.vi v4, v2, 15",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v8, v20, v8",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vsrl.vi v4, v2, 4",
            "vwmul.vv v20, v4, v18",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v9, v20, v9",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {slo}, v8",
            "vmv.x.s {shi}, v9",
            pqs = in(reg) pqs,
            px = in(reg) px,
            vl32 = in(reg) 32_usize,
            slo = lateout(reg) s_lo,
            shi = lateout(reg) s_hi,
            out("t0") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v8") _,
            out("v9") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            options(nostack, readonly),
        );
    }
    (s_lo, s_hi)
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[allow(
    clippy::too_many_lines,
    reason = "4-row Q4_K vl=32 RVV assembly keeps 64B activations pinned in v16..v19"
)]
fn dot_q4_k_chunk64_4x_rvv(
    pqs0: *const u8,
    pqs1: *const u8,
    pqs2: *const u8,
    pqs3: *const u8,
    px: *const i8,
    out_sums: &mut [i32; 8],
) {
    // SAFETY: `pqs0..3` hold 32 bytes each, `px` holds 64 `i8` bytes, and `out_sums` holds
    // 8 writable `i32` slots (`lo0..3`, `hi0..3`). `v16..v19` remain resident across all 4 rows
    // at `vl = 32` (`e8, m2` -> `e16, m4` legal on all `VLEN >= 128`).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v8, 0",
            "vmv.v.i v9, 0",
            "vmv.v.i v10, 0",
            "vmv.v.i v11, 0",
            "vmv.v.i v12, 0",
            "vmv.v.i v13, 0",
            "vmv.v.i v14, 0",
            "vmv.v.i v15, 0",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "addi t0, {px}, 32",
            "vle8.v v16, ({px})",
            "vle8.v v18, (t0)",
            // Row 0 -> v8 (lo), v12 (hi)
            "vle8.v v2, ({q0})",
            "vand.vi v4, v2, 15",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v8, v20, v8",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vsrl.vi v4, v2, 4",
            "vwmul.vv v20, v4, v18",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v12, v20, v12",
            // Row 1 -> v9 (lo), v13 (hi)
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v2, ({q1})",
            "vand.vi v4, v2, 15",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v9, v20, v9",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vsrl.vi v4, v2, 4",
            "vwmul.vv v20, v4, v18",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v13, v20, v13",
            // Row 2 -> v10 (lo), v14 (hi)
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v2, ({q2})",
            "vand.vi v4, v2, 15",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v10, v20, v10",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vsrl.vi v4, v2, 4",
            "vwmul.vv v20, v4, v18",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v14, v20, v14",
            // Row 3 -> v11 (lo), v15 (hi)
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vle8.v v2, ({q3})",
            "vand.vi v4, v2, 15",
            "vwmul.vv v20, v4, v16",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v11, v20, v11",
            "vsetvli zero, {vl32}, e8, m2, ta, ma",
            "vsrl.vi v4, v2, 4",
            "vwmul.vv v20, v4, v18",
            "vsetvli zero, {vl32}, e16, m4, ta, ma",
            "vwredsum.vs v15, v20, v15",
            // Store 8 scalar sums cleanly
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v8",  "sw t0, 0({po})",
            "vmv.x.s t0, v9",  "sw t0, 4({po})",
            "vmv.x.s t0, v10", "sw t0, 8({po})",
            "vmv.x.s t0, v11", "sw t0, 12({po})",
            "vmv.x.s t0, v12", "sw t0, 16({po})",
            "vmv.x.s t0, v13", "sw t0, 20({po})",
            "vmv.x.s t0, v14", "sw t0, 24({po})",
            "vmv.x.s t0, v15", "sw t0, 28({po})",
            q0 = in(reg) pqs0,
            q1 = in(reg) pqs1,
            q2 = in(reg) pqs2,
            q3 = in(reg) pqs3,
            px = in(reg) px,
            po = in(reg) out_sums.as_mut_ptr(),
            vl32 = in(reg) 32_usize,
            out("t0") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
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

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_k_chunk64_1x_rvv(
    pqs: *const u8,
    pqh: *const u8,
    px: *const i8,
    sh1: usize,
) -> (i32, i32) {
    let (s_lo, s_hi): (i32, i32);
    let sh2 = sh1 + 1;
    // SAFETY: `pqs` and `pqh` hold 32 readable bytes, `px` holds 64 `i8` bytes; `vsetivli 16` at
    // `e8,m1` -> `e16,m2` -> `e32,m1`; max `|w*x|*2 = 7874 << i16::MAX`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v8, 0",
            "vmv.v.i v9, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 16",
            "addi t1, {px}, 32",
            "addi t2, {px}, 48",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            "vle8.v v18, (t1)",
            "vle8.v v19, (t2)",
            // Half 0 (elems 0..16 & 32..48)
            "vle8.v v1, ({pqs})",
            "vle8.v v5, ({pqh})",
            "vand.vi v3, v1, 15",
            "vsrl.vx v6, v5, {sh1}",
            "vand.vi v6, v6, 1",
            "vsll.vi v6, v6, 4",
            "vor.vv v3, v3, v6",
            "vsrl.vi v4, v1, 4",
            "vsrl.vx v6, v5, {sh2}",
            "vand.vi v6, v6, 1",
            "vsll.vi v6, v6, 4",
            "vor.vv v4, v4, v6",
            "vwmul.vv v20, v3, v16",
            "vwmul.vv v22, v4, v18",
            // Half 1 (elems 16..32 & 48..64)
            "addi t0, {pqs}, 16",
            "addi t1, {pqh}, 16",
            "vle8.v v1, (t0)",
            "vle8.v v5, (t1)",
            "vand.vi v3, v1, 15",
            "vsrl.vx v6, v5, {sh1}",
            "vand.vi v6, v6, 1",
            "vsll.vi v6, v6, 4",
            "vor.vv v3, v3, v6",
            "vsrl.vi v4, v1, 4",
            "vsrl.vx v6, v5, {sh2}",
            "vand.vi v6, v6, 1",
            "vsll.vi v6, v6, 4",
            "vor.vv v4, v4, v6",
            "vwmacc.vv v20, v3, v17",
            "vwmacc.vv v22, v4, v19",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v8, v20, v8",
            "vwredsum.vs v9, v22, v9",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {slo}, v8",
            "vmv.x.s {shi}, v9",
            pqs = in(reg) pqs,
            pqh = in(reg) pqh,
            px = in(reg) px,
            sh1 = in(reg) sh1,
            sh2 = in(reg) sh2,
            slo = lateout(reg) s_lo,
            shi = lateout(reg) s_hi,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("v1") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v8") _,
            out("v9") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            options(nostack, readonly),
        );
    }
    (s_lo, s_hi)
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_k_chunk64_4x_rvv(
    pb0: *const u8,
    pb1: *const u8,
    pb2: *const u8,
    pb3: *const u8,
    chunk: usize,
    px: *const i8,
    out_sums: &mut [i32; 8],
) {
    let sh1 = chunk * 2;
    let q_off = chunk * 32;
    let r0 = dot_q5_k_chunk64_1x_rvv(
        // SAFETY: `chunk < 4`, `48 + chunk * 32 + 32 <= 176` within valid `Q5_K` block.
        unsafe { pb0.add(48 + q_off) },
        // SAFETY: `16 + 32 <= 176`.
        unsafe { pb0.add(16) },
        px,
        sh1,
    );
    let r1 = dot_q5_k_chunk64_1x_rvv(
        // SAFETY: `chunk < 4`, `48 + chunk * 32 + 32 <= 176` within valid `Q5_K` block.
        unsafe { pb1.add(48 + q_off) },
        // SAFETY: `16 + 32 <= 176`.
        unsafe { pb1.add(16) },
        px,
        sh1,
    );
    let r2 = dot_q5_k_chunk64_1x_rvv(
        // SAFETY: `chunk < 4`, `48 + chunk * 32 + 32 <= 176` within valid `Q5_K` block.
        unsafe { pb2.add(48 + q_off) },
        // SAFETY: `16 + 32 <= 176`.
        unsafe { pb2.add(16) },
        px,
        sh1,
    );
    let r3 = dot_q5_k_chunk64_1x_rvv(
        // SAFETY: `chunk < 4`, `48 + chunk * 32 + 32 <= 176` within valid `Q5_K` block.
        unsafe { pb3.add(48 + q_off) },
        // SAFETY: `16 + 32 <= 176`.
        unsafe { pb3.add(16) },
        px,
        sh1,
    );
    out_sums[0] = r0.0;
    out_sums[1] = r1.0;
    out_sums[2] = r2.0;
    out_sums[3] = r3.0;
    out_sums[4] = r0.1;
    out_sums[5] = r1.1;
    out_sums[6] = r2.1;
    out_sums[7] = r3.1;
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q6_k_quad16_1x_rvv(pql_lo: *const u8, pqh: *const u8, px: *const i8) -> [i32; 4] {
    let (s0, s1, s2, s3): (i32, i32, i32, i32);
    let c32 = 32_usize;
    // SAFETY: `pql_lo` holds 48 bytes (`ql[0..16]` and `ql[32..48]`), `pqh` holds 16 bytes,
    // `px` holds `4` 16-byte slices spaced by 32 bytes; `q - 32` uses `vsub.vx` (`32` exceeds
    // signed 5-bit `vadd.vi` range); `e8,m1` -> `e16,m2` -> `e32,m1`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v8, 0",
            "vmv.v.i v9, 0",
            "vmv.v.i v10, 0",
            "vmv.v.i v11, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {px}, 32",
            "addi t1, {px}, 64",
            "addi t2, {px}, 96",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            "vle8.v v18, (t1)",
            "vle8.v v19, (t2)",
            "vle8.v v1, ({pql})",
            "addi t0, {pql}, 32",
            "vle8.v v2, (t0)",
            "vle8.v v3, ({pqh})",
            // q1: (ql[0] & 0xF) | ((qh & 3) << 4) - 32
            "vand.vi v4, v1, 15",
            "vand.vi v5, v3, 3",
            "vsll.vi v5, v5, 4",
            "vor.vv v4, v4, v5",
            "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v16",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v8, v20, v8",
            // q2: (ql[32] & 0xF) | (((qh >> 2) & 3) << 4) - 32
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vand.vi v4, v2, 15",
            "vsrl.vi v5, v3, 2",
            "vand.vi v5, v5, 3",
            "vsll.vi v5, v5, 4",
            "vor.vv v4, v4, v5",
            "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v9, v20, v9",
            // q3: (ql[0] >> 4) | (((qh >> 4) & 3) << 4) - 32
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v1, 4",
            "vsrl.vi v5, v3, 4",
            "vand.vi v5, v5, 3",
            "vsll.vi v5, v5, 4",
            "vor.vv v4, v4, v5",
            "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v18",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v10, v20, v10",
            // q4: (ql[32] >> 4) | (((qh >> 6) & 3) << 4) - 32
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v2, 4",
            "vsrl.vi v5, v3, 6",
            "vand.vi v5, v5, 3",
            "vsll.vi v5, v5, 4",
            "vor.vv v4, v4, v5",
            "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v19",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v11, v20, v11",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {s0}, v8",
            "vmv.x.s {s1}, v9",
            "vmv.x.s {s2}, v10",
            "vmv.x.s {s3}, v11",
            pql = in(reg) pql_lo,
            pqh = in(reg) pqh,
            px = in(reg) px,
            c32 = in(reg) c32,
            s0 = lateout(reg) s0,
            s1 = lateout(reg) s1,
            s2 = lateout(reg) s2,
            s3 = lateout(reg) s3,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            options(nostack, readonly),
        );
    }
    [s0, s1, s2, s3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_k_block_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
    scs: &[[u8; 8]; 4],
    out_sumi: &mut [i32; 4],
) {
    // SAFETY: Caller guarantees `vlenb >= 32`, each `pw*` holds 128 readable `Q4_K` nibble bytes,
    // `px_qs` holds 256 readable `i8` bytes, and `scs` holds `4 x 8` scales in `0..63`.
    // Accumulates exact `i32` in `v16..v31` (`e32,m4`) across all 4 chunks using 4 disjoint `e16,m2`
    // product groups (`v4, v10, v12, v14`), issuing exactly 4 `vredsum.vs` per 256-elem block
    // (max `256 * 63 * 15 * 128 = 30,965,760 << i32::MAX`).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli zero, {vl32}, e32, m4, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v24, 0",
            "vmv.v.i v28, 0",
            "2:",
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "addi t0, {px}, 32",
            "vle8.v v6, ({px})",
            "vle8.v v7, (t0)",
            // Low nibbles x 4 rows -> v4, v10, v12, v14
            "vle8.v v2, ({pw0})", "vand.vi v3, v2, 15", "vwmul.vv v4,  v3, v6",
            "vle8.v v2, ({pw1})", "vand.vi v3, v2, 15", "vwmul.vv v10, v3, v6",
            "vle8.v v2, ({pw2})", "vand.vi v3, v2, 15", "vwmul.vv v12, v3, v6",
            "vle8.v v2, ({pw3})", "vand.vi v3, v2, 15", "vwmul.vv v14, v3, v6",
            "lbu t0, 0({pscs})",
            "lbu t1, 8({pscs})",
            "lbu t2, 16({pscs})",
            "lbu t3, 24({pscs})",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "vwmacc.vx v20, t1, v10",
            "vwmacc.vx v24, t2, v12",
            "vwmacc.vx v28, t3, v14",
            // High nibbles x 4 rows -> v4, v10, v12, v14
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "vle8.v v2, ({pw0})", "vsrl.vi v3, v2, 4", "vwmul.vv v4,  v3, v7",
            "vle8.v v2, ({pw1})", "vsrl.vi v3, v2, 4", "vwmul.vv v10, v3, v7",
            "vle8.v v2, ({pw2})", "vsrl.vi v3, v2, 4", "vwmul.vv v12, v3, v7",
            "vle8.v v2, ({pw3})", "vsrl.vi v3, v2, 4", "vwmul.vv v14, v3, v7",
            "lbu t0, 1({pscs})",
            "lbu t1, 9({pscs})",
            "lbu t2, 17({pscs})",
            "lbu t3, 25({pscs})",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "vwmacc.vx v20, t1, v10",
            "vwmacc.vx v24, t2, v12",
            "vwmacc.vx v28, t3, v14",
            "addi {pw0}, {pw0}, 32",
            "addi {pw1}, {pw1}, 32",
            "addi {pw2}, {pw2}, 32",
            "addi {pw3}, {pw3}, 32",
            "addi {px}, {px}, 64",
            "addi {pscs}, {pscs}, 2",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            // Exactly 4 vredsum.vs per 256-element super-block
            "vsetvli zero, {vl32}, e32, m4, ta, ma",
            "vredsum.vs v1, v16, v0",
            "vredsum.vs v2, v20, v0",
            "vredsum.vs v3, v24, v0",
            "vredsum.vs v8, v28, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1", "sw t0, 0({po})",
            "vmv.x.s t0, v2", "sw t0, 4({po})",
            "vmv.x.s t0, v3", "sw t0, 8({po})",
            "vmv.x.s t0, v8", "sw t0, 12({po})",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px_qs => _,
            pscs = inout(reg) scs.as_ptr() => _,
            po = in(reg) out_sumi.as_mut_ptr(),
            vl32 = in(reg) 32_usize,
            rem = inout(reg) 4_usize => _,
            out("t0") _, out("t1") _, out("t2") _, out("t3") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _,
            out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_k_block_4x_v1024(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
    scs: &[[u8; 8]; 4],
    out_sumi: &mut [i32; 4],
) {
    // SAFETY: Caller guarantees `vlenb >= 128` (`VLEN >= 1024`), each `pw*` holds 128 readable
    // `Q4_K` nibble bytes, `px_qs` holds 256 readable `i8` bytes, and `scs` holds `4 x 8` scales
    // in `0..63`. Uses `e8,mf2` -> `e16,mf2` -> `e32,m1` (`LMUL <= 1`) so all 4 accumulators fit
    // in single registers `v16..v19`, issuing 4 `vredsum.vs` per 256-elem super-block with zero
    // multi-register expansion and bit-identical `i32` sums.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli zero, {vl32}, e32, m1, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v17, 0",
            "vmv.v.i v18, 0",
            "vmv.v.i v19, 0",
            "2:",
            "vsetvli zero, {vl32}, e8, mf2, ta, ma",
            "addi t0, {px}, 32",
            "vle8.v v6, ({px})",
            "vle8.v v7, (t0)",
            // Load 4 weight rows once per 64-element chunk
            "vle8.v v2, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v8, ({pw2})",
            "vle8.v v9, ({pw3})",
            // Low nibbles x 4 rows -> v4, v10, v12, v14 (EEW=16, EMUL=m1)
            "vand.vi v3, v2, 15", "vwmul.vv v4,  v3, v6",
            "vand.vi v3, v5, 15", "vwmul.vv v10, v3, v6",
            "vand.vi v3, v8, 15", "vwmul.vv v12, v3, v6",
            "vand.vi v3, v9, 15", "vwmul.vv v14, v3, v6",
            "lbu t0, 0({pscs})",
            "lbu t1, 8({pscs})",
            "lbu t2, 16({pscs})",
            "lbu t3, 24({pscs})",
            "vsetvli zero, {vl32}, e16, mf2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "vwmacc.vx v17, t1, v10",
            "vwmacc.vx v18, t2, v12",
            "vwmacc.vx v19, t3, v14",
            // High nibbles x 4 rows (reuse already-loaded v2, v5, v8, v9)
            "vsetvli zero, {vl32}, e8, mf2, ta, ma",
            "vsrl.vi v3, v2, 4", "vwmul.vv v4,  v3, v7",
            "vsrl.vi v3, v5, 4", "vwmul.vv v10, v3, v7",
            "vsrl.vi v3, v8, 4", "vwmul.vv v12, v3, v7",
            "vsrl.vi v3, v9, 4", "vwmul.vv v14, v3, v7",
            "lbu t0, 1({pscs})",
            "lbu t1, 9({pscs})",
            "lbu t2, 17({pscs})",
            "lbu t3, 25({pscs})",
            "vsetvli zero, {vl32}, e16, mf2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "vwmacc.vx v17, t1, v10",
            "vwmacc.vx v18, t2, v12",
            "vwmacc.vx v19, t3, v14",
            "addi {pw0}, {pw0}, 32",
            "addi {pw1}, {pw1}, 32",
            "addi {pw2}, {pw2}, 32",
            "addi {pw3}, {pw3}, 32",
            "addi {px}, {px}, 64",
            "addi {pscs}, {pscs}, 2",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetvli zero, {vl32}, e32, m1, ta, ma",
            "vredsum.vs v1, v16, v0",
            "vredsum.vs v2, v17, v0",
            "vredsum.vs v3, v18, v0",
            "vredsum.vs v4, v19, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1", "sw t0, 0({po})",
            "vmv.x.s t0, v2", "sw t0, 4({po})",
            "vmv.x.s t0, v3", "sw t0, 8({po})",
            "vmv.x.s t0, v4", "sw t0, 12({po})",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px_qs => _,
            pscs = inout(reg) scs.as_ptr() => _,
            po = in(reg) out_sumi.as_mut_ptr(),
            vl32 = in(reg) 32_usize,
            rem = inout(reg) 4_usize => _,
            out("t0") _, out("t1") _, out("t2") _, out("t3") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v12") _, out("v14") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "2-row x 2-token Q4_K deferred-vredsum RVV kernel cuts reductions 8x"
)]
fn dot_q4_k_q8_k_2row_2tok_v256(
    r0: &[u8],
    r1: &[u8],
    x_all: &[BlockQ8K],
    m_start: usize,
    b_per_row: usize,
) -> [[f32; 2]; 2] {
    let mut acc = [[0.0_f32; 2]; 2];
    let mut sumi = [0_i32; 4]; // [r0t0, r0t1, r1t0, r1t1]
    for b_idx in 0..b_per_row {
        let off = b_idx * Q4_K_M_BLOCK_BYTES;
        let wb0 = &r0[off..off + Q4_K_M_BLOCK_BYTES];
        let wb1 = &r1[off..off + Q4_K_M_BLOCK_BYTES];
        let d0 = f16_to_f32_fast(u16::from_le_bytes([wb0[0], wb0[1]]));
        let dm0 = f16_to_f32_fast(u16::from_le_bytes([wb0[2], wb0[3]]));
        let d1 = f16_to_f32_fast(u16::from_le_bytes([wb1[0], wb1[1]]));
        let dm1 = f16_to_f32_fast(u16::from_le_bytes([wb1[2], wb1[3]]));
        if d0 == 0.0 && dm0 == 0.0 && d1 == 0.0 && dm1 == 0.0 {
            continue;
        }
        let (sc0, min0) = unpack_q4_q5_k_scales_mins(&wb0[4..16]);
        let (sc1, min1) = unpack_q4_q5_k_scales_mins(&wb1[4..16]);
        let x0 = &x_all[m_start * b_per_row + b_idx];
        let x1 = &x_all[(m_start + 1) * b_per_row + b_idx];
        // SAFETY: Caller guarantees `vlenb >= 32`, `wb0[16..144]` and `wb1[16..144]` hold 128
        // readable bytes, and `x0.qs`/`x1.qs` hold 256 readable `i8` bytes. Keeps 4 `e32,m4`
        // accumulators (`v16, v20, v24, v28`) live across all 4 chunks, issuing only 4 `vredsum.vs`
        // per 256-element super-block with zero stack arrays (`max = 30,965,760 << i32::MAX`).
        unsafe {
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v0, 0",
                "vsetvli zero, {vl32}, e32, m4, ta, ma",
                "vmv.v.i v16, 0",
                "vmv.v.i v20, 0",
                "vmv.v.i v24, 0",
                "vmv.v.i v28, 0",
                "2:",
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "vle8.v v1, ({px0})",
                "vle8.v v2, ({px1})",
                "vle8.v v5, ({pw0})",
                "vle8.v v6, ({pw1})",
                // Low nibbles x 2 rows x 2 tokens -> v8, v10, v12, v14
                "vand.vi v3, v5, 15",
                "vwmul.vv v8,  v3, v1",
                "vwmul.vv v10, v3, v2",
                "vand.vi v3, v6, 15",
                "vwmul.vv v12, v3, v1",
                "vwmul.vv v14, v3, v2",
                "lbu t0, 0({ps0})",
                "lbu t1, 0({ps1})",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwmacc.vx v16, t0, v8",
                "vwmacc.vx v20, t0, v10",
                "vwmacc.vx v24, t1, v12",
                "vwmacc.vx v28, t1, v14",
                // High nibbles x 2 rows x 2 tokens (reuse v5, v6)
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "addi t0, {px0}, 32", "vle8.v v1, (t0)",
                "addi t1, {px1}, 32", "vle8.v v2, (t1)",
                "vsrl.vi v3, v5, 4",
                "vwmul.vv v8,  v3, v1",
                "vwmul.vv v10, v3, v2",
                "vsrl.vi v3, v6, 4",
                "vwmul.vv v12, v3, v1",
                "vwmul.vv v14, v3, v2",
                "lbu t0, 1({ps0})",
                "lbu t1, 1({ps1})",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwmacc.vx v16, t0, v8",
                "vwmacc.vx v20, t0, v10",
                "vwmacc.vx v24, t1, v12",
                "vwmacc.vx v28, t1, v14",
                "addi {pw0}, {pw0}, 32",
                "addi {pw1}, {pw1}, 32",
                "addi {px0}, {px0}, 64",
                "addi {px1}, {px1}, 64",
                "addi {ps0}, {ps0}, 2",
                "addi {ps1}, {ps1}, 2",
                "addi {rem}, {rem}, -1",
                "bnez {rem}, 2b",
                "vsetvli zero, {vl32}, e32, m4, ta, ma",
                "vredsum.vs v1, v16, v0",
                "vredsum.vs v2, v20, v0",
                "vredsum.vs v3, v24, v0",
                "vredsum.vs v4, v28, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 0({po})",
                "vmv.x.s t0, v2", "sw t0, 4({po})",
                "vmv.x.s t0, v3", "sw t0, 8({po})",
                "vmv.x.s t0, v4", "sw t0, 12({po})",
                pw0 = inout(reg) wb0[16..].as_ptr() => _,
                pw1 = inout(reg) wb1[16..].as_ptr() => _,
                px0 = inout(reg) x0.qs.as_ptr() => _,
                px1 = inout(reg) x1.qs.as_ptr() => _,
                ps0 = inout(reg) sc0.as_ptr() => _,
                ps1 = inout(reg) sc1.as_ptr() => _,
                po = in(reg) sumi.as_mut_ptr(),
                vl32 = in(reg) 32_usize,
                rem = inout(reg) 4_usize => _,
                out("t0") _, out("t1") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }
        let ds = [d0, d1];
        let dms = [dm0, dm1];
        let min_tbl = [min0, min1];
        let xs = [x0, x1];
        for (t, xb) in xs.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            for r in 0..2 {
                let mut sum_m = 0_i32;
                if dms[r] != 0.0 {
                    for chunk in 0..4 {
                        let is = chunk * 2;
                        let bsum_lo =
                            i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
                        let bsum_hi =
                            i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
                        sum_m += i32::from(min_tbl[r][is]) * bsum_lo
                            + i32::from(min_tbl[r][is + 1]) * bsum_hi;
                    }
                }
                acc[t][r] += (ds[r] * xb.d) * i32_to_f32(sumi[r * 2 + t])
                    - (dms[r] * xb.d) * i32_to_f32(sum_m);
            }
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
pub(crate) fn dot_q4_k_q8_k_4row_4tok_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_all: &[BlockQ8K],
    m_start: usize,
    b_per_row: usize,
) -> [[f32; 4]; 4] {
    if crate::ime::vlen_bytes() < 32 {
        let mut out = [[0.0_f32; 4]; 4];
        let rows = [r0, r1, r2, r3];
        for (c, &w_row) in rows.iter().enumerate() {
            let dots = dot_q4_k_q8_k_1row_4tok(w_row, x_all, m_start, b_per_row);
            for (t, &d) in dots.iter().enumerate() {
                out[t][c] = d;
            }
        }
        return out;
    }
    let tl = dot_q4_k_q8_k_2row_2tok_v256(r0, r1, x_all, m_start, b_per_row);
    let tr = dot_q4_k_q8_k_2row_2tok_v256(r2, r3, x_all, m_start, b_per_row);
    let bl = dot_q4_k_q8_k_2row_2tok_v256(r0, r1, x_all, m_start + 2, b_per_row);
    let br = dot_q4_k_q8_k_2row_2tok_v256(r2, r3, x_all, m_start + 2, b_per_row);
    [
        [tl[0][0], tl[0][1], tr[0][0], tr[0][1]],
        [tl[1][0], tl[1][1], tr[1][0], tr[1][1]],
        [bl[0][0], bl[0][1], br[0][0], br[0][1]],
        [bl[1][0], bl[1][1], br[1][0], br[1][1]],
    ]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "1-row x 4-token Q4_K deferred-vredsum RVV kernel cuts reductions 32 -> 4/superblock"
)]
pub(crate) fn dot_q4_k_q8_k_1row_4tok(
    w_row: &[u8],
    x_all: &[BlockQ8K],
    m_start: usize,
    b_per_row: usize,
) -> [f32; 4] {
    if crate::ime::vlen_bytes() < 32 {
        return [
            dot_q4_k_q8_k_row_rvv(
                w_row,
                &x_all[m_start * b_per_row..(m_start + 1) * b_per_row],
            ),
            dot_q4_k_q8_k_row_rvv(
                w_row,
                &x_all[(m_start + 1) * b_per_row..(m_start + 2) * b_per_row],
            ),
            dot_q4_k_q8_k_row_rvv(
                w_row,
                &x_all[(m_start + 2) * b_per_row..(m_start + 3) * b_per_row],
            ),
            dot_q4_k_q8_k_row_rvv(
                w_row,
                &x_all[(m_start + 3) * b_per_row..(m_start + 4) * b_per_row],
            ),
        ];
    }
    let mut acc = [0.0_f32; 4];
    let mut sumi = [0_i32; 4];
    let mut px_ptrs = [core::ptr::null::<i8>(); 4];
    for b_idx in 0..b_per_row {
        let off = b_idx * Q4_K_M_BLOCK_BYTES;
        let wb = &w_row[off..off + Q4_K_M_BLOCK_BYTES];
        let d = f16_to_f32_fast(u16::from_le_bytes([wb[0], wb[1]]));
        let dmin = f16_to_f32_fast(u16::from_le_bytes([wb[2], wb[3]]));
        if d == 0.0 && dmin == 0.0 {
            continue;
        }
        let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
        for (t, slot) in px_ptrs.iter_mut().enumerate() {
            *slot = x_all[(m_start + t) * b_per_row + b_idx].qs.as_ptr();
        }
        // SAFETY: `vlenb >= 32`, `wb[16..144]` holds 128 readable bytes, and each `px_ptrs[t]`
        // carries full provenance for its 256-byte `BlockQ8K::qs` slice.
        // Issues 4 `vredsum.vs` per 256-elem block with zero `vslidedown.vi` or stack accumulators.
        unsafe {
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v0, 0",
                "vsetvli zero, {vl32}, e32, m4, ta, ma",
                "vmv.v.i v16, 0",
                "vmv.v.i v20, 0",
                "vmv.v.i v24, 0",
                "vmv.v.i v28, 0",
                "2:",
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "vle8.v v2, ({pq})",
                "vand.vi v6, v2, 15",
                "vsrl.vi v7, v2, 4",
                // Low half x 4 tokens -> v4, v10, v12, v14
                "ld t0, 0({ppx})",  "add t0, t0, {xoff}", "vle8.v v2, (t0)", "vwmul.vv v4,  v6, v2",
                "ld t0, 8({ppx})",  "add t0, t0, {xoff}", "vle8.v v2, (t0)", "vwmul.vv v10, v6, v2",
                "ld t0, 16({ppx})", "add t0, t0, {xoff}", "vle8.v v2, (t0)", "vwmul.vv v12, v6, v2",
                "ld t0, 24({ppx})", "add t0, t0, {xoff}", "vle8.v v2, (t0)", "vwmul.vv v14, v6, v2",
                "lbu t1, 0({psc})",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwmacc.vx v16, t1, v4",
                "vwmacc.vx v20, t1, v10",
                "vwmacc.vx v24, t1, v12",
                "vwmacc.vx v28, t1, v14",
                // High half x 4 tokens -> v4, v10, v12, v14
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "addi t2, {xoff}, 32",
                "ld t0, 0({ppx})",  "add t0, t0, t2", "vle8.v v2, (t0)", "vwmul.vv v4,  v7, v2",
                "ld t0, 8({ppx})",  "add t0, t0, t2", "vle8.v v2, (t0)", "vwmul.vv v10, v7, v2",
                "ld t0, 16({ppx})", "add t0, t0, t2", "vle8.v v2, (t0)", "vwmul.vv v12, v7, v2",
                "ld t0, 24({ppx})", "add t0, t0, t2", "vle8.v v2, (t0)", "vwmul.vv v14, v7, v2",
                "lbu t1, 1({psc})",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwmacc.vx v16, t1, v4",
                "vwmacc.vx v20, t1, v10",
                "vwmacc.vx v24, t1, v12",
                "vwmacc.vx v28, t1, v14",
                "addi {pq}, {pq}, 32",
                "addi {psc}, {psc}, 2",
                "addi {xoff}, {xoff}, 64",
                "addi {rem}, {rem}, -1",
                "bnez {rem}, 2b",
                "vsetvli zero, {vl32}, e32, m4, ta, ma",
                "vredsum.vs v1, v16, v0",
                "vredsum.vs v2, v20, v0",
                "vredsum.vs v3, v24, v0",
                "vredsum.vs v8, v28, v0",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 0({po})",
                "vmv.x.s t0, v2", "sw t0, 4({po})",
                "vmv.x.s t0, v3", "sw t0, 8({po})",
                "vmv.x.s t0, v8", "sw t0, 12({po})",
                pq = inout(reg) wb[16..].as_ptr() => _,
                psc = inout(reg) sc.as_ptr() => _,
                ppx = in(reg) px_ptrs.as_ptr(),
                po = in(reg) sumi.as_mut_ptr(),
                vl32 = in(reg) 32_usize,
                xoff = inout(reg) 0_usize => _,
                rem = inout(reg) 4_usize => _,
                out("t0") _, out("t1") _, out("t2") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _,
                out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }
        for (t, &s_val) in sumi.iter().enumerate() {
            let xb = &x_all[(m_start + t) * b_per_row + b_idx];
            if xb.d == 0.0 {
                continue;
            }
            let mut sum_m = 0_i32;
            if dmin != 0.0 {
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let bsum_lo =
                        i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
                    let bsum_hi =
                        i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
                    sum_m += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
                }
            }
            acc[t] += (d * xb.d) * i32_to_f32(s_val) - (dmin * xb.d) * i32_to_f32(sum_m);
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q4_k_q8_k_row_rvv(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks
            .chunks_exact(Q4_K_M_BLOCK_BYTES)
            .zip(x_blocks.iter())
        {
            let d = f16_to_f32_fast(u16::from_le_bytes([wb[0], wb[1]]));
            let dmin = f16_to_f32_fast(u16::from_le_bytes([wb[2], wb[3]]));
            if (d == 0.0 && dmin == 0.0) || xb.d == 0.0 {
                continue;
            }
            let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
            let mut sum_m = 0_i32;
            if dmin != 0.0 {
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let bsum_lo =
                        i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
                    let bsum_hi =
                        i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
                    sum_m += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
                }
            }
            let sumi: i32;
            // SAFETY: `vlenb >= 32`, `wb[16..144]` holds 128 readable bytes, and `xb.qs` holds 256.
            // Issues 1 `vredsum.vs` per 256-element block (down from 8).
            unsafe {
                core::arch::asm!(
                    "vsetivli zero, 1, e32, m1, ta, ma",
                    "vmv.v.i v0, 0",
                    "vsetvli zero, {vl32}, e32, m4, ta, ma",
                    "vmv.v.i v16, 0",
                    "2:",
                    "vsetvli zero, {vl32}, e8, m1, ta, ma",
                    "addi t0, {px}, 32",
                    "vle8.v v6, ({px})",
                    "vle8.v v7, (t0)",
                    "vle8.v v2, ({pq})",
                    "vand.vi v3, v2, 15", "vwmul.vv v4,  v3, v6",
                    "vsrl.vi v3, v2, 4",  "vwmul.vv v10, v3, v7",
                    "lbu t1, 0({psc})", "lbu t2, 1({psc})",
                    "vsetvli zero, {vl32}, e16, m2, ta, ma",
                    "vwmacc.vx v16, t1, v4",
                    "vwmacc.vx v16, t2, v10",
                    "addi {px}, {px}, 64",
                    "addi {pq}, {pq}, 32",
                    "addi {psc}, {psc}, 2",
                    "addi {rem}, {rem}, -1",
                    "bnez {rem}, 2b",
                    "vsetvli zero, {vl32}, e32, m4, ta, ma",
                    "vredsum.vs v1, v16, v0",
                    "vsetivli zero, 1, e32, m1, ta, ma",
                    "vmv.x.s {sumi}, v1",
                    pq = inout(reg) wb[16..].as_ptr() => _,
                    px = inout(reg) xb.qs.as_ptr() => _,
                    psc = inout(reg) sc.as_ptr() => _,
                    vl32 = in(reg) 32_usize,
                    rem = inout(reg) 4_usize => _,
                    sumi = lateout(reg) sumi,
                    out("t0") _, out("t1") _, out("t2") _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v10") _, out("v11") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack, readonly),
                );
            }
            acc += (d * xb.d) * i32_to_f32(sumi) - (dmin * xb.d) * i32_to_f32(sum_m);
        }
        return acc;
    }
    let mut acc = 0.0_f32;
    for (wb, xb) in w_blocks
        .chunks_exact(Q4_K_M_BLOCK_BYTES)
        .zip(x_blocks.iter())
    {
        let d = f16_to_f32_fast(u16::from_le_bytes([wb[0], wb[1]]));
        let dmin = f16_to_f32_fast(u16::from_le_bytes([wb[2], wb[3]]));
        if (d == 0.0 && dmin == 0.0) || xb.d == 0.0 {
            continue;
        }
        let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
        let mut sumi = 0_i32;
        let mut sum_mins = 0_i32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (s_lo, s_hi) = dot_q4_k_chunk64_1x_rvv(
                wb[16 + chunk * 32..].as_ptr(),
                xb.qs[chunk * 64..].as_ptr(),
            );
            sumi += i32::from(sc[is]) * s_lo + i32::from(sc[is + 1]) * s_hi;
            let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
            let bsum_hi = i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
            sum_mins += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
        }
        acc += (d * xb.d) * i32_to_f32(sumi) - (dmin * xb.d) * i32_to_f32(sum_mins);
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "dispatches VLEN=1024 and VLEN=256 4-row Q4_K RVV kernels with scalar fallback"
)]
fn dot_q4_k_q8_k_4row_rvv(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if crate::ime::vlen_bytes() >= 32 {
        let use_v1024 = crate::ime::vlen_bytes() >= 128;
        let mut acc = [0.0_f32; 4];
        let mut sumi = [0_i32; 4];
        let mut scs = [[0_u8; 8]; 4];
        let mut mins = [[0_u8; 8]; 4];
        let mut bsum32 = [0_i32; 8];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q4_K_M_BLOCK_BYTES;
            let rows = [
                &r0[off..off + Q4_K_M_BLOCK_BYTES],
                &r1[off..off + Q4_K_M_BLOCK_BYTES],
                &r2[off..off + Q4_K_M_BLOCK_BYTES],
                &r3[off..off + Q4_K_M_BLOCK_BYTES],
            ];
            for (s, bs) in bsum32.iter_mut().zip(xb.bsums.chunks_exact(2)) {
                *s = i32::from(bs[0]) + i32::from(bs[1]);
            }
            for r in 0..4 {
                let (s, m) = unpack_q4_q5_k_scales_mins(&rows[r][4..16]);
                scs[r] = s;
                mins[r] = m;
            }
            if use_v1024 {
                dot_q4_k_block_4x_v1024(
                    rows[0][16..].as_ptr(),
                    rows[1][16..].as_ptr(),
                    rows[2][16..].as_ptr(),
                    rows[3][16..].as_ptr(),
                    xb.qs.as_ptr(),
                    &scs,
                    &mut sumi,
                );
            } else {
                dot_q4_k_block_4x_v256(
                    rows[0][16..].as_ptr(),
                    rows[1][16..].as_ptr(),
                    rows[2][16..].as_ptr(),
                    rows[3][16..].as_ptr(),
                    xb.qs.as_ptr(),
                    &scs,
                    &mut sumi,
                );
            }
            for r in 0..4 {
                let d = f16_to_f32_fast(u16::from_le_bytes([rows[r][0], rows[r][1]]));
                let dmin = f16_to_f32_fast(u16::from_le_bytes([rows[r][2], rows[r][3]]));
                let mut sum_m = 0_i32;
                if dmin != 0.0 {
                    for (&mn, &bs) in mins[r].iter().zip(bsum32.iter()) {
                        sum_m += i32::from(mn) * bs;
                    }
                }
                acc[r] += (d * xb.d) * i32_to_f32(sumi[r]) - (dmin * xb.d) * i32_to_f32(sum_m);
            }
        }
        return acc;
    }
    let mut acc = [0.0_f32; 4];
    let mut chunk_sums = [0_i32; 8];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * Q4_K_M_BLOCK_BYTES;
        let rows = [
            &r0[off..off + Q4_K_M_BLOCK_BYTES],
            &r1[off..off + Q4_K_M_BLOCK_BYTES],
            &r2[off..off + Q4_K_M_BLOCK_BYTES],
            &r3[off..off + Q4_K_M_BLOCK_BYTES],
        ];
        let mut scs = [[0_u8; 8]; 4];
        let mut mins = [[0_u8; 8]; 4];
        for r in 0..4 {
            let (s, m) = unpack_q4_q5_k_scales_mins(&rows[r][4..16]);
            scs[r] = s;
            mins[r] = m;
        }
        let mut sumi = [0_i32; 4];
        let mut sum_m = [0_i32; 4];
        for chunk in 0..4 {
            let is = chunk * 2;
            let q_off = 16 + chunk * 32;
            dot_q4_k_chunk64_4x_rvv(
                rows[0][q_off..].as_ptr(),
                rows[1][q_off..].as_ptr(),
                rows[2][q_off..].as_ptr(),
                rows[3][q_off..].as_ptr(),
                xb.qs[chunk * 64..].as_ptr(),
                &mut chunk_sums,
            );
            let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
            let bsum_hi = i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
            for r in 0..4 {
                sumi[r] += i32::from(scs[r][is]) * chunk_sums[r]
                    + i32::from(scs[r][is + 1]) * chunk_sums[r + 4];
                sum_m[r] += i32::from(mins[r][is]) * bsum_lo + i32::from(mins[r][is + 1]) * bsum_hi;
            }
        }
        for r in 0..4 {
            let d = f16_to_f32_fast(u16::from_le_bytes([rows[r][0], rows[r][1]]));
            let dmin = f16_to_f32_fast(u16::from_le_bytes([rows[r][2], rows[r][3]]));
            acc[r] += (d * xb.d) * i32_to_f32(sumi[r]) - (dmin * xb.d) * i32_to_f32(sum_m[r]);
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_k_block_4x_v256(
    pw_rows: &[*const u8; 4],
    px_qs: *const i8,
    scs: &[[u8; 8]; 4],
    out_sumi: &mut [i32; 4],
) {
    // SAFETY: Caller guarantees `vlenb >= 32`, each `pw_rows[r]` holds a 176-byte `Q5_K` block
    // (`qh` at `+16`, `qs` at `+48`), and `px_qs` holds 256 `i8` bytes.
    // Max total sum across 256 elements is `256 * 63 * 31 * 128 = 63,995,904 << i32::MAX`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli zero, {vl32}, e32, m4, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v24, 0",
            "vmv.v.i v28, 0",
            "2:",
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "addi t0, {px}, 32",
            "vle8.v v6, ({px})",
            "vle8.v v7, (t0)",
            // Low half x 4 rows -> v4, v10, v12, v14
            "ld t0, 0({pr})",  "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vand.vi v3, v2, 15", "vsrl.vx v9, v8, {sh1}", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v4, v3, v6",
            "ld t0, 8({pr})",  "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vand.vi v3, v2, 15", "vsrl.vx v9, v8, {sh1}", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v10, v3, v6",
            "ld t0, 16({pr})", "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vand.vi v3, v2, 15", "vsrl.vx v9, v8, {sh1}", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v12, v3, v6",
            "ld t0, 24({pr})", "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vand.vi v3, v2, 15", "vsrl.vx v9, v8, {sh1}", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v14, v3, v6",
            "lbu t0, 0({pscs})", "lbu t1, 8({pscs})", "lbu t2, 16({pscs})", "lbu t3, 24({pscs})",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "vwmacc.vx v20, t1, v10",
            "vwmacc.vx v24, t2, v12",
            "vwmacc.vx v28, t3, v14",
            // High half x 4 rows -> v4, v10, v12, v14
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "addi t3, {sh1}, 1",
            "ld t0, 0({pr})",  "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vsrl.vi v3, v2, 4", "vsrl.vx v9, v8, t3", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v4, v3, v7",
            "ld t0, 8({pr})",  "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vsrl.vi v3, v2, 4", "vsrl.vx v9, v8, t3", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v10, v3, v7",
            "ld t0, 16({pr})", "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vsrl.vi v3, v2, 4", "vsrl.vx v9, v8, t3", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v12, v3, v7",
            "ld t0, 24({pr})", "addi t1, t0, 16", "vle8.v v8, (t1)", "add t0, t0, {qoff}", "vle8.v v2, (t0)",
            "vsrl.vi v3, v2, 4", "vsrl.vx v9, v8, t3", "vand.vi v9, v9, 1", "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v14, v3, v7",
            "lbu t0, 1({pscs})", "lbu t1, 9({pscs})", "lbu t2, 17({pscs})", "lbu t3, 25({pscs})",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "vwmacc.vx v20, t1, v10",
            "vwmacc.vx v24, t2, v12",
            "vwmacc.vx v28, t3, v14",
            "addi {px}, {px}, 64",
            "addi {qoff}, {qoff}, 32",
            "addi {pscs}, {pscs}, 2",
            "addi {sh1}, {sh1}, 2",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetvli zero, {vl32}, e32, m4, ta, ma",
            "vredsum.vs v1, v16, v0",
            "vredsum.vs v2, v20, v0",
            "vredsum.vs v3, v24, v0",
            "vredsum.vs v8, v28, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v1", "sw t0, 0({po})",
            "vmv.x.s t0, v2", "sw t0, 4({po})",
            "vmv.x.s t0, v3", "sw t0, 8({po})",
            "vmv.x.s t0, v8", "sw t0, 12({po})",
            pr = in(reg) pw_rows.as_ptr(),
            px = inout(reg) px_qs => _,
            pscs = inout(reg) scs.as_ptr() => _,
            po = in(reg) out_sumi.as_mut_ptr(),
            vl32 = in(reg) 32_usize,
            qoff = inout(reg) 48_usize => _,
            sh1 = inout(reg) 0_usize => _,
            rem = inout(reg) 4_usize => _,
            out("t0") _, out("t1") _, out("t2") _, out("t3") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _,
            out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_k_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q5_K_BLOCK_BYTES).zip(x_blocks.iter()) {
            let d = f16_to_f32_fast(u16::from_le_bytes([wb[0], wb[1]]));
            let dmin = f16_to_f32_fast(u16::from_le_bytes([wb[2], wb[3]]));
            if (d == 0.0 && dmin == 0.0) || xb.d == 0.0 {
                continue;
            }
            let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
            let mut sum_m = 0_i32;
            if dmin != 0.0 {
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let bsum_lo =
                        i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
                    let bsum_hi =
                        i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
                    sum_m += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
                }
            }
            let sumi: i32;
            // SAFETY: `vlenb >= 32`, `wb` holds 176 bytes (`qh` at `+16`, `qs` at `+48`), `xb.qs` holds 256.
            unsafe {
                core::arch::asm!(
                    "vsetivli zero, 1, e32, m1, ta, ma",
                    "vmv.v.i v0, 0",
                    "vsetvli zero, {vl32}, e32, m4, ta, ma",
                    "vmv.v.i v16, 0",
                    "vsetvli zero, {vl32}, e8, m1, ta, ma",
                    "vle8.v v8, ({pqh})",
                    "2:",
                    "vsetvli zero, {vl32}, e8, m1, ta, ma",
                    "addi t0, {px}, 32",
                    "vle8.v v6, ({px})", "vle8.v v7, (t0)",
                    "vle8.v v2, ({pq})",
                    "addi t3, {sh1}, 1",
                    "vand.vi v3, v2, 15", "vsrl.vx v9, v8, {sh1}", "vand.vi v9, v9, 1",
                    "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v4, v3, v6",
                    "vsrl.vi v3, v2, 4", "vsrl.vx v9, v8, t3", "vand.vi v9, v9, 1",
                    "vsll.vi v9, v9, 4", "vor.vv v3, v3, v9", "vwmul.vv v10, v3, v7",
                    "lbu t1, 0({psc})", "lbu t2, 1({psc})",
                    "vsetvli zero, {vl32}, e16, m2, ta, ma",
                    "vwmacc.vx v16, t1, v4",
                    "vwmacc.vx v16, t2, v10",
                    "addi {px}, {px}, 64", "addi {pq}, {pq}, 32",
                    "addi {psc}, {psc}, 2", "addi {sh1}, {sh1}, 2",
                    "addi {rem}, {rem}, -1", "bnez {rem}, 2b",
                    "vsetvli zero, {vl32}, e32, m4, ta, ma",
                    "vredsum.vs v1, v16, v0",
                    "vsetivli zero, 1, e32, m1, ta, ma",
                    "vmv.x.s {sumi}, v1",
                    pqh = in(reg) wb[16..].as_ptr(),
                    pq = inout(reg) wb[48..].as_ptr() => _,
                    px = inout(reg) xb.qs.as_ptr() => _,
                    psc = inout(reg) sc.as_ptr() => _,
                    vl32 = in(reg) 32_usize,
                    sh1 = inout(reg) 0_usize => _,
                    rem = inout(reg) 4_usize => _,
                    sumi = lateout(reg) sumi,
                    out("t0") _, out("t1") _, out("t2") _, out("t3") _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _,
                    out("v10") _, out("v11") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack, readonly),
                );
            }
            acc += (d * xb.d) * i32_to_f32(sumi) - (dmin * xb.d) * i32_to_f32(sum_m);
        }
        return acc;
    }
    let mut acc = 0.0_f32;
    for (wb, xb) in w_blocks.chunks_exact(Q5_K_BLOCK_BYTES).zip(x_blocks.iter()) {
        let d = f16_to_f32_fast(u16::from_le_bytes([wb[0], wb[1]]));
        let dmin = f16_to_f32_fast(u16::from_le_bytes([wb[2], wb[3]]));
        if (d == 0.0 && dmin == 0.0) || xb.d == 0.0 {
            continue;
        }
        let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
        let mut sumi = 0_i32;
        let mut sum_mins = 0_i32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (s_lo, s_hi) = dot_q5_k_chunk64_1x_rvv(
                wb[48 + chunk * 32..].as_ptr(),
                wb[16..48].as_ptr(),
                xb.qs[chunk * 64..].as_ptr(),
                chunk * 2,
            );
            sumi += i32::from(sc[is]) * s_lo + i32::from(sc[is + 1]) * s_hi;
            let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
            let bsum_hi = i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
            sum_mins += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
        }
        acc += (d * xb.d) * i32_to_f32(sumi) - (dmin * xb.d) * i32_to_f32(sum_mins);
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q5_k_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc = [0.0_f32; 4];
        let mut sumi = [0_i32; 4];
        let mut scs = [[0_u8; 8]; 4];
        let mut mins = [[0_u8; 8]; 4];
        let mut bsum32 = [0_i32; 8];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q5_K_BLOCK_BYTES;
            let rows = [
                &r0[off..off + Q5_K_BLOCK_BYTES],
                &r1[off..off + Q5_K_BLOCK_BYTES],
                &r2[off..off + Q5_K_BLOCK_BYTES],
                &r3[off..off + Q5_K_BLOCK_BYTES],
            ];
            for (s, bs) in bsum32.iter_mut().zip(xb.bsums.chunks_exact(2)) {
                *s = i32::from(bs[0]) + i32::from(bs[1]);
            }
            for r in 0..4 {
                let (s, m) = unpack_q4_q5_k_scales_mins(&rows[r][4..16]);
                scs[r] = s;
                mins[r] = m;
            }
            let pw_rows = [
                rows[0].as_ptr(),
                rows[1].as_ptr(),
                rows[2].as_ptr(),
                rows[3].as_ptr(),
            ];
            dot_q5_k_block_4x_v256(&pw_rows, xb.qs.as_ptr(), &scs, &mut sumi);
            for r in 0..4 {
                let d = f16_to_f32_fast(u16::from_le_bytes([rows[r][0], rows[r][1]]));
                let dmin = f16_to_f32_fast(u16::from_le_bytes([rows[r][2], rows[r][3]]));
                let mut sum_m = 0_i32;
                if dmin != 0.0 {
                    for (&mn, &bs) in mins[r].iter().zip(bsum32.iter()) {
                        sum_m += i32::from(mn) * bs;
                    }
                }
                acc[r] += (d * xb.d) * i32_to_f32(sumi[r]) - (dmin * xb.d) * i32_to_f32(sum_m);
            }
        }
        return acc;
    }
    let mut acc = [0.0_f32; 4];
    let mut chunk_sums = [0_i32; 8];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * Q5_K_BLOCK_BYTES;
        let rows = [
            &r0[off..off + Q5_K_BLOCK_BYTES],
            &r1[off..off + Q5_K_BLOCK_BYTES],
            &r2[off..off + Q5_K_BLOCK_BYTES],
            &r3[off..off + Q5_K_BLOCK_BYTES],
        ];
        let mut scs = [[0_u8; 8]; 4];
        let mut mins = [[0_u8; 8]; 4];
        for r in 0..4 {
            let (s, m) = unpack_q4_q5_k_scales_mins(&rows[r][4..16]);
            scs[r] = s;
            mins[r] = m;
        }
        let mut sumi = [0_i32; 4];
        let mut sum_m = [0_i32; 4];
        for chunk in 0..4 {
            let is = chunk * 2;
            dot_q5_k_chunk64_4x_rvv(
                rows[0].as_ptr(),
                rows[1].as_ptr(),
                rows[2].as_ptr(),
                rows[3].as_ptr(),
                chunk,
                xb.qs[chunk * 64..].as_ptr(),
                &mut chunk_sums,
            );
            let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
            let bsum_hi = i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
            for r in 0..4 {
                sumi[r] += i32::from(scs[r][is]) * chunk_sums[r]
                    + i32::from(scs[r][is + 1]) * chunk_sums[r + 4];
                sum_m[r] += i32::from(mins[r][is]) * bsum_lo + i32::from(mins[r][is + 1]) * bsum_hi;
            }
        }
        for r in 0..4 {
            let d = f16_to_f32_fast(u16::from_le_bytes([rows[r][0], rows[r][1]]));
            let dmin = f16_to_f32_fast(u16::from_le_bytes([rows[r][2], rows[r][3]]));
            acc[r] += (d * xb.d) * i32_to_f32(sumi[r]) - (dmin * xb.d) * i32_to_f32(sum_m[r]);
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "batched Q6_K 4-row RVV kernel keeps f32 accumulators live across 8 super-blocks with zero per-block stack round-trip"
)]
fn dot_q6_k_batch_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_blk: *const u8,
    d_eff: &[[f32; 4]],
) -> [f32; 4] {
    let c32 = 32_usize;
    let cnt = d_eff.len();
    let (s0, s1, s2, s3): (f32, f32, f32, f32);
    // SAFETY: Caller guarantees `vlenb >= 32`, `cnt >= 1`, each `pw*` points to `cnt * 210`
    // readable bytes (`Q6_K`: `ql` at `+0`, `qh` at `+128`, signed `scales` at `+192`),
    // `px_blk` points to `cnt * size_of::<BlockQ8K>()` readable bytes (`qs` at `+4`), and
    // `d_eff` holds `cnt` finite `[f32; 4]` scale quads.
    // `vl = 16` at `e8,m1 -> e16,m1 -> e32,m2`; max per-lane `i32` sum is `8,323,072 < 2^24`.
    unsafe {
        let px = px_blk.add(4);
        let pd = d_eff.as_ptr();
        core::arch::asm!(
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vmv.v.i v8, 0",
            "vmv.v.i v10, 0",
            "vmv.v.i v12, 0",
            "vmv.v.i v14, 0",
            "1:",
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vmv.v.i v24, 0",
            "vmv.v.i v26, 0",
            "vmv.v.i v28, 0",
            "vmv.v.i v30, 0",
            "li {half}, 0",
            "2:",
            "li {is}, 0",
            "3:",
            "slli t0, {half}, 7", "slli t1, {is}, 4", "add t0, t0, t1", "add t0, {px}, t0",
            "addi t1, t0, 32", "addi t2, t0, 64", "addi t3, t0, 96",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v16, (t0)", "vle8.v v17, (t1)", "vle8.v v18, (t2)", "vle8.v v19, (t3)",
            // Row 0 -> v24
            "slli t1, {half}, 6", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw0}, t1",
            "vle8.v v1, (t1)", "addi t2, t1, 32", "vle8.v v2, (t2)",
            "slli t1, {half}, 5", "addi t1, t1, 128", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw0}, t1", "vle8.v v3, (t1)",
            "slli t1, {half}, 3", "add t1, t1, {is}", "addi t1, t1, 192", "add t0, {pw0}, t1",
            "vand.vi v4, v1, 15", "vand.vi v5, v3, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v16", "lb t1, 0(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vand.vi v4, v2, 15", "vsrl.vi v5, v3, 2", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v17", "lb t1, 2(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v1, 4", "vsrl.vi v5, v3, 4", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v18", "lb t1, 4(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v2, 4", "vsrl.vi v5, v3, 6", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v19", "lb t1, 6(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
            // Row 1 -> v26
            "vsetivli zero, 16, e8, m1, ta, ma",
            "slli t1, {half}, 6", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw1}, t1",
            "vle8.v v1, (t1)", "addi t2, t1, 32", "vle8.v v2, (t2)",
            "slli t1, {half}, 5", "addi t1, t1, 128", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw1}, t1", "vle8.v v3, (t1)",
            "slli t1, {half}, 3", "add t1, t1, {is}", "addi t1, t1, 192", "add t0, {pw1}, t1",
            "vand.vi v4, v1, 15", "vand.vi v5, v3, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v16", "lb t1, 0(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v26, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vand.vi v4, v2, 15", "vsrl.vi v5, v3, 2", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v17", "lb t1, 2(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v26, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v1, 4", "vsrl.vi v5, v3, 4", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v18", "lb t1, 4(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v26, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v2, 4", "vsrl.vi v5, v3, 6", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v19", "lb t1, 6(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v26, t1, v20",
            // Row 2 -> v28
            "vsetivli zero, 16, e8, m1, ta, ma",
            "slli t1, {half}, 6", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw2}, t1",
            "vle8.v v1, (t1)", "addi t2, t1, 32", "vle8.v v2, (t2)",
            "slli t1, {half}, 5", "addi t1, t1, 128", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw2}, t1", "vle8.v v3, (t1)",
            "slli t1, {half}, 3", "add t1, t1, {is}", "addi t1, t1, 192", "add t0, {pw2}, t1",
            "vand.vi v4, v1, 15", "vand.vi v5, v3, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v16", "lb t1, 0(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v28, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vand.vi v4, v2, 15", "vsrl.vi v5, v3, 2", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v17", "lb t1, 2(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v28, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v1, 4", "vsrl.vi v5, v3, 4", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v18", "lb t1, 4(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v28, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v2, 4", "vsrl.vi v5, v3, 6", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v19", "lb t1, 6(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v28, t1, v20",
            // Row 3 -> v30
            "vsetivli zero, 16, e8, m1, ta, ma",
            "slli t1, {half}, 6", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw3}, t1",
            "vle8.v v1, (t1)", "addi t2, t1, 32", "vle8.v v2, (t2)",
            "slli t1, {half}, 5", "addi t1, t1, 128", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw3}, t1", "vle8.v v3, (t1)",
            "slli t1, {half}, 3", "add t1, t1, {is}", "addi t1, t1, 192", "add t0, {pw3}, t1",
            "vand.vi v4, v1, 15", "vand.vi v5, v3, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v16", "lb t1, 0(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v30, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vand.vi v4, v2, 15", "vsrl.vi v5, v3, 2", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v17", "lb t1, 2(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v30, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v1, 4", "vsrl.vi v5, v3, 4", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v18", "lb t1, 4(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v30, t1, v20",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vsrl.vi v4, v2, 4", "vsrl.vi v5, v3, 6", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
            "vwmul.vv v20, v4, v19", "lb t1, 6(t0)",
            "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v30, t1, v20",
            "addi {is}, {is}, 1", "li t0, 2", "blt {is}, t0, 3b",
            "addi {half}, {half}, 1", "blt {half}, t0, 2b",
            // Accumulate directly into live f32 vector accumulators v8..v15 (zero stack round-trip)
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vfcvt.f.x.v v24, v24", "flw ft0, 0({pd})", "vfmacc.vf v8, ft0, v24",
            "vfcvt.f.x.v v26, v26", "flw ft0, 4({pd})", "vfmacc.vf v10, ft0, v26",
            "vfcvt.f.x.v v28, v28", "flw ft0, 8({pd})", "vfmacc.vf v12, ft0, v28",
            "vfcvt.f.x.v v30, v30", "flw ft0, 12({pd})", "vfmacc.vf v14, ft0, v30",
            "addi {pw0}, {pw0}, 210",
            "addi {pw1}, {pw1}, 210",
            "addi {pw2}, {pw2}, 210",
            "addi {pw3}, {pw3}, 210",
            "addi {px}, {px}, 292",
            "addi {pd}, {pd}, 16",
            "addi {cnt}, {cnt}, -1",
            "bnez {cnt}, 1b",
            // Reduce once per batch (4 vfredusum.vs total)
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vfredusum.vs v20, v8, v0",
            "vfredusum.vs v21, v10, v0",
            "vfredusum.vs v22, v12, v0",
            "vfredusum.vs v23, v14, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {s0}, v20",
            "vfmv.f.s {s1}, v21",
            "vfmv.f.s {s2}, v22",
            "vfmv.f.s {s3}, v23",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px => _,
            pd = inout(reg) pd => _,
            cnt = inout(reg) cnt => _,
            c32 = in(reg) c32,
            half = out(reg) _,
            is = out(reg) _,
            s0 = lateout(freg) s0,
            s1 = lateout(freg) s1,
            s2 = lateout(freg) s2,
            s3 = lateout(freg) s3,
            out("t0") _, out("t1") _, out("t2") _, out("t3") _,
            out("ft0") _,
            out("v0") _,
            out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack, readonly),
        );
    }
    [s0, s1, s2, s3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "batched Q6_K 1-row RVV kernel keeps f32 accumulator live across 8 super-blocks"
)]
fn dot_q6_k_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if crate::ime::vlen_bytes() >= 32 {
        const BATCH: usize = 8;
        let n_blocks = x_blocks.len();
        let c32 = 32_usize;
        let mut acc = 0.0_f32;
        let mut base = 0_usize;
        while base < n_blocks {
            let cnt = (n_blocks - base).min(BATCH);
            let mut d_eff = [0.0_f32; BATCH];
            let mut any_nz = false;
            for (b, slot) in d_eff.iter_mut().enumerate().take(cnt) {
                let idx = base + b;
                let xb = &x_blocks[idx];
                if xb.d == 0.0 {
                    continue;
                }
                let wb_off = idx * Q6_K_BLOCK_BYTES;
                let d = f16_to_f32_fast(u16::from_le_bytes([
                    w_blocks[wb_off + 208],
                    w_blocks[wb_off + 209],
                ]));
                let de = d * xb.d;
                *slot = de;
                any_nz |= de != 0.0;
            }
            if any_nz {
                let sum: f32;
                // SAFETY: `vlenb >= 32`, `cnt >= 1`, `w_blocks[base * 210..]` holds `cnt` `Q6_K`
                // blocks, `x_blocks[base..]` holds `cnt` `BlockQ8K` blocks (`qs` at `+4`).
                unsafe {
                    let pw = w_blocks[base * Q6_K_BLOCK_BYTES..].as_ptr();
                    let px = x_blocks[base..].as_ptr().cast::<u8>().add(4);
                    let pd = d_eff.as_ptr();
                    let rem = cnt;
                    core::arch::asm!(
                        "vsetivli zero, 16, e32, m2, ta, ma",
                        "vmv.v.i v8, 0",
                        "1:",
                        "vsetivli zero, 16, e32, m2, ta, ma",
                        "vmv.v.i v24, 0",
                        "li {half}, 0",
                        "2:",
                        "li {is}, 0",
                        "3:",
                        "slli t0, {half}, 7", "slli t1, {is}, 4", "add t0, t0, t1", "add t0, {px}, t0",
                        "addi t1, t0, 32", "addi t2, t0, 64", "addi t3, t0, 96",
                        "vsetivli zero, 16, e8, m1, ta, ma",
                        "vle8.v v16, (t0)", "vle8.v v17, (t1)", "vle8.v v18, (t2)", "vle8.v v19, (t3)",
                        "slli t1, {half}, 6", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw}, t1",
                        "vle8.v v1, (t1)", "addi t2, t1, 32", "vle8.v v2, (t2)",
                        "slli t1, {half}, 5", "addi t1, t1, 128", "slli t2, {is}, 4", "add t1, t1, t2", "add t1, {pw}, t1", "vle8.v v3, (t1)",
                        "slli t1, {half}, 3", "add t1, t1, {is}", "addi t1, t1, 192", "add t0, {pw}, t1",
                        "vand.vi v4, v1, 15", "vand.vi v5, v3, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
                        "vwmul.vv v20, v4, v16", "lb t1, 0(t0)",
                        "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
                        "vsetivli zero, 16, e8, m1, ta, ma",
                        "vand.vi v4, v2, 15", "vsrl.vi v5, v3, 2", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
                        "vwmul.vv v20, v4, v17", "lb t1, 2(t0)",
                        "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
                        "vsetivli zero, 16, e8, m1, ta, ma",
                        "vsrl.vi v4, v1, 4", "vsrl.vi v5, v3, 4", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
                        "vwmul.vv v20, v4, v18", "lb t1, 4(t0)",
                        "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
                        "vsetivli zero, 16, e8, m1, ta, ma",
                        "vsrl.vi v4, v2, 4", "vsrl.vi v5, v3, 6", "vand.vi v5, v5, 3", "vsll.vi v5, v5, 4", "vor.vv v4, v4, v5", "vsub.vx v4, v4, {c32}",
                        "vwmul.vv v20, v4, v19", "lb t1, 6(t0)",
                        "vsetivli zero, 16, e16, m1, ta, ma", "vwmacc.vx v24, t1, v20",
                        "addi {is}, {is}, 1", "li t0, 2", "blt {is}, t0, 3b",
                        "addi {half}, {half}, 1", "blt {half}, t0, 2b",
                        "vsetivli zero, 16, e32, m2, ta, ma",
                        "vfcvt.f.x.v v24, v24", "flw ft0, 0({pd})", "vfmacc.vf v8, ft0, v24",
                        "addi {pw}, {pw}, 210",
                        "addi {px}, {px}, 292",
                        "addi {pd}, {pd}, 4",
                        "addi {rem}, {rem}, -1",
                        "bnez {rem}, 1b",
                        "vsetivli zero, 1, e32, m1, ta, ma",
                        "vmv.v.i v0, 0",
                        "vsetivli zero, 16, e32, m2, ta, ma",
                        "vfredusum.vs v20, v8, v0",
                        "vsetivli zero, 1, e32, m1, ta, ma",
                        "vfmv.f.s {sum}, v20",
                        pw = inout(reg) pw => _,
                        px = inout(reg) px => _,
                        pd = inout(reg) pd => _,
                        rem = inout(reg) rem => _,
                        c32 = in(reg) c32,
                        half = out(reg) _,
                        is = out(reg) _,
                        sum = lateout(freg) sum,
                        out("t0") _, out("t1") _, out("t2") _, out("t3") _,
                        out("ft0") _,
                        out("v0") _,
                        out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
                        out("v8") _, out("v9") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _,
                        out("v24") _, out("v25") _,
                        options(nostack, readonly),
                    );
                }
                acc += sum;
            }
            base += cnt;
        }
        return acc;
    }
    let mut acc = 0.0_f32;
    for (wb, xb) in w_blocks.chunks_exact(Q6_K_BLOCK_BYTES).zip(x_blocks.iter()) {
        let d = f16_to_f32_finite(u16::from_le_bytes([wb[208], wb[209]]));
        if d == 0.0 || xb.d == 0.0 {
            continue;
        }
        let scales = &wb[192..208];
        let mut sumi = 0_i32;
        for half_idx in 0..2 {
            let n = half_idx * 128;
            let q_lo_off = half_idx * 64;
            let q_hi_off = 128 + half_idx * 32;
            let sc_base = half_idx * 8;
            for is in 0..2 {
                let l_base = is * 16;
                let [s1, s2, s3, s4] = dot_q6_k_quad16_1x_rvv(
                    wb[q_lo_off + l_base..].as_ptr(),
                    wb[q_hi_off + l_base..].as_ptr(),
                    xb.qs[n + l_base..].as_ptr(),
                );
                let sc1 = i32::from(i8::from_ne_bytes([scales[sc_base + is]]));
                let sc2 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 2]]));
                let sc3 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 4]]));
                let sc4 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 6]]));
                sumi += sc1 * s1 + sc2 * s2 + sc3 * s3 + sc4 * s4;
            }
        }
        acc += (d * xb.d) * i32_to_f32(sumi);
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_q6_k_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if crate::ime::vlen_bytes() >= 32 {
        const BATCH: usize = 8;
        let n_blocks = x_blocks.len();
        let mut acc = [0.0_f32; 4];
        let mut base = 0_usize;
        while base < n_blocks {
            let cnt = (n_blocks - base).min(BATCH);
            let mut d_eff = [[0.0_f32; 4]; BATCH];
            let mut any_nz = false;
            for (b, slot) in d_eff.iter_mut().enumerate().take(cnt) {
                let idx = base + b;
                let xb = &x_blocks[idx];
                if xb.d == 0.0 {
                    continue;
                }
                let off = idx * Q6_K_BLOCK_BYTES;
                let d0 = f16_to_f32_fast(u16::from_le_bytes([r0[off + 208], r0[off + 209]])) * xb.d;
                let d1 = f16_to_f32_fast(u16::from_le_bytes([r1[off + 208], r1[off + 209]])) * xb.d;
                let d2 = f16_to_f32_fast(u16::from_le_bytes([r2[off + 208], r2[off + 209]])) * xb.d;
                let d3 = f16_to_f32_fast(u16::from_le_bytes([r3[off + 208], r3[off + 209]])) * xb.d;
                *slot = [d0, d1, d2, d3];
                any_nz |= (d0 != 0.0) || (d1 != 0.0) || (d2 != 0.0) || (d3 != 0.0);
            }
            if any_nz {
                let w_off = base * Q6_K_BLOCK_BYTES;
                let vals = dot_q6_k_batch_4x_v256(
                    r0[w_off..].as_ptr(),
                    r1[w_off..].as_ptr(),
                    r2[w_off..].as_ptr(),
                    r3[w_off..].as_ptr(),
                    x_blocks[base..].as_ptr().cast::<u8>(),
                    &d_eff[..cnt],
                );
                acc[0] += vals[0];
                acc[1] += vals[1];
                acc[2] += vals[2];
                acc[3] += vals[3];
            }
            base += cnt;
        }
        return acc;
    }
    let mut acc = [0.0_f32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * Q6_K_BLOCK_BYTES;
        let rows = [
            &r0[off..off + Q6_K_BLOCK_BYTES],
            &r1[off..off + Q6_K_BLOCK_BYTES],
            &r2[off..off + Q6_K_BLOCK_BYTES],
            &r3[off..off + Q6_K_BLOCK_BYTES],
        ];
        let mut sumi = [0_i32; 4];
        for half_idx in 0..2 {
            let n = half_idx * 128;
            let q_lo_off = half_idx * 64;
            let q_hi_off = 128 + half_idx * 32;
            let sc_base = half_idx * 8;
            for is in 0..2 {
                let l_base = is * 16;
                let px = xb.qs[n + l_base..].as_ptr();
                for r in 0..4 {
                    let [s1, s2, s3, s4] = dot_q6_k_quad16_1x_rvv(
                        rows[r][q_lo_off + l_base..].as_ptr(),
                        rows[r][q_hi_off + l_base..].as_ptr(),
                        px,
                    );
                    let scales = &rows[r][192..208];
                    let sc1 = i32::from(i8::from_ne_bytes([scales[sc_base + is]]));
                    let sc2 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 2]]));
                    let sc3 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 4]]));
                    let sc4 = i32::from(i8::from_ne_bytes([scales[sc_base + is + 6]]));
                    sumi[r] += sc1 * s1 + sc2 * s2 + sc3 * s3 + sc4 * s4;
                }
            }
        }
        for r in 0..4 {
            let d = f16_to_f32_finite(u16::from_le_bytes([rows[r][208], rows[r][209]]));
            acc[r] += (d * xb.d) * i32_to_f32(sumi[r]);
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_tq2_0_q8_k_block_rvv(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
    let dw = f16_to_f32_finite(u16::from_le_bytes([w_blk[64], w_blk[65]]));
    if dw == 0.0 || x_blk.d == 0.0 {
        return 0.0;
    }
    let out_i32: i32;
    let pw = w_blk[0..64].as_ptr();
    let px = x_blk.qs.as_ptr();
    let grp = 2_usize;
    // SAFETY: `w_blk[0..64]` holds 64 packed 2-bit-trit bytes (`2 x 32B` halves, four 32-element
    // bit-planes per half) and `x_blk.qs` holds 256 `i8`s (`2 x 128B`); `vl = 16` at `e8,m1` ->
    // `e16,m2` -> `e32,m1` uses contiguous `vle8.v` loads matching `ggml-quants.c` `TQ2_0` layout.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v1, 0",
            "2:",
            // Half A: m = 0..16
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v5, ({pw})",
            "addi t0, {px}, 32",
            "addi t1, {px}, 64",
            "addi t2, {px}, 96",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            "vle8.v v18, (t1)",
            "vle8.v v19, (t2)",
            "vand.vi v6, v5, 3",
            "vadd.vi v6, v6, -1",
            "vwmul.vv v20, v6, v16",
            "vsrl.vi v6, v5, 2",
            "vand.vi v6, v6, 3",
            "vadd.vi v6, v6, -1",
            "vwmacc.vv v20, v6, v17",
            "vsrl.vi v6, v5, 4",
            "vand.vi v6, v6, 3",
            "vadd.vi v6, v6, -1",
            "vwmacc.vv v20, v6, v18",
            "vsrl.vi v6, v5, 6",
            "vand.vi v6, v6, 3",
            "vadd.vi v6, v6, -1",
            "vwmacc.vv v20, v6, v19",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v1",
            // Half B: m = 16..32
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t3, {pw}, 16",
            "vle8.v v5, (t3)",
            "addi t3, {px}, 16",
            "addi t0, {px}, 48",
            "addi t1, {px}, 80",
            "addi t2, {px}, 112",
            "vle8.v v16, (t3)",
            "vle8.v v17, (t0)",
            "vle8.v v18, (t1)",
            "vle8.v v19, (t2)",
            "vand.vi v6, v5, 3",
            "vadd.vi v6, v6, -1",
            "vwmul.vv v20, v6, v16",
            "vsrl.vi v6, v5, 2",
            "vand.vi v6, v6, 3",
            "vadd.vi v6, v6, -1",
            "vwmacc.vv v20, v6, v17",
            "vsrl.vi v6, v5, 4",
            "vand.vi v6, v6, 3",
            "vadd.vi v6, v6, -1",
            "vwmacc.vv v20, v6, v18",
            "vsrl.vi v6, v5, 6",
            "vand.vi v6, v6, 3",
            "vadd.vi v6, v6, -1",
            "vwmacc.vv v20, v6, v19",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v1",
            "addi {pw}, {pw}, 32",
            "addi {px}, {px}, 128",
            "addi {grp}, {grp}, -1",
            "bnez {grp}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v1",
            pw = inout(reg) pw => _,
            px = inout(reg) px => _,
            grp = inout(reg) grp => _,
            out = lateout(reg) out_i32,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("t3") _,
            out("v1") _,
            out("v5") _,
            out("v6") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            options(nostack, readonly),
        );
    }
    i32_to_f32(out_i32) * (dw * x_blk.d)
}

#[cfg(any(not(target_arch = "riscv64"), miri))]
#[inline]
fn dot_q4_k_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q4_k_q8_k_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(target_arch = "aarch64"), miri))]
    {
        w_blocks
            .chunks_exact(Q4_K_M_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q4_k_q8_k_block_scalar(wb, xb))
            .sum()
    }
}

#[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
#[inline]
fn dot_q4_k_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        let off = idx * Q4_K_M_BLOCK_BYTES;
        acc[0] += dot_q4_k_q8_k_block_scalar(&r0[off..off + Q4_K_M_BLOCK_BYTES], xb);
        acc[1] += dot_q4_k_q8_k_block_scalar(&r1[off..off + Q4_K_M_BLOCK_BYTES], xb);
        acc[2] += dot_q4_k_q8_k_block_scalar(&r2[off..off + Q4_K_M_BLOCK_BYTES], xb);
        acc[3] += dot_q4_k_q8_k_block_scalar(&r3[off..off + Q4_K_M_BLOCK_BYTES], xb);
    }
    acc
}

#[inline]
pub(crate) fn dot_q5_k_q8_k_row_dispatch(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_q5_k_q8_k_row(w_blocks, x_blocks)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q5_k_q8_k_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        w_blocks
            .chunks_exact(Q5_K_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q5_k_q8_k_block_scalar(wb, xb))
            .sum()
    }
}

#[inline]
pub(crate) fn dot_q5_k_q8_k_4row_dispatch(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_q5_k_q8_k_4row(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q5_k_q8_k_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            let off = idx * Q5_K_BLOCK_BYTES;
            acc[0] += dot_q5_k_q8_k_block_scalar(&r0[off..off + Q5_K_BLOCK_BYTES], xb);
            acc[1] += dot_q5_k_q8_k_block_scalar(&r1[off..off + Q5_K_BLOCK_BYTES], xb);
            acc[2] += dot_q5_k_q8_k_block_scalar(&r2[off..off + Q5_K_BLOCK_BYTES], xb);
            acc[3] += dot_q5_k_q8_k_block_scalar(&r3[off..off + Q5_K_BLOCK_BYTES], xb);
        }
        acc
    }
}

#[inline]
pub(crate) fn dot_q6_k_q8_k_row_dispatch(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_q6_k_q8_k_row(w_blocks, x_blocks)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q6_k_q8_k_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        w_blocks
            .chunks_exact(Q6_K_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q6_k_q8_k_block_scalar(wb, xb))
            .sum()
    }
}

#[inline]
pub(crate) fn dot_q6_k_q8_k_4row_dispatch(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_q6_k_q8_k_4row(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q6_k_q8_k_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            let off = idx * Q6_K_BLOCK_BYTES;
            acc[0] += dot_q6_k_q8_k_block_scalar(&r0[off..off + Q6_K_BLOCK_BYTES], xb);
            acc[1] += dot_q6_k_q8_k_block_scalar(&r1[off..off + Q6_K_BLOCK_BYTES], xb);
            acc[2] += dot_q6_k_q8_k_block_scalar(&r2[off..off + Q6_K_BLOCK_BYTES], xb);
            acc[3] += dot_q6_k_q8_k_block_scalar(&r3[off..off + Q6_K_BLOCK_BYTES], xb);
        }
        acc
    }
}

#[inline]
pub(crate) fn dot_tq1_0_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    w_blocks
        .chunks_exact(TQ1_0_BLOCK_BYTES)
        .zip(x_blocks.iter())
        .map(|(wb, xb)| dot_tq1_0_q8_k_block(wb, xb))
        .sum()
}

#[inline]
pub(crate) fn dot_tq1_0_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        let off = idx * TQ1_0_BLOCK_BYTES;
        acc[0] += dot_tq1_0_q8_k_block(&r0[off..off + TQ1_0_BLOCK_BYTES], xb);
        acc[1] += dot_tq1_0_q8_k_block(&r1[off..off + TQ1_0_BLOCK_BYTES], xb);
        acc[2] += dot_tq1_0_q8_k_block(&r2[off..off + TQ1_0_BLOCK_BYTES], xb);
        acc[3] += dot_tq1_0_q8_k_block(&r3[off..off + TQ1_0_BLOCK_BYTES], xb);
    }
    acc
}

#[cfg(any(not(target_arch = "aarch64"), miri))]
#[inline]
fn dot_tq2_0_q8_k_block(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_tq2_0_q8_k_block_rvv(w_blk, x_blk)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        let Ok(arr) = w_blk.try_into() else {
            return 0.0;
        };
        dot_tq2_0_q8_k_block_scalar(arr, x_blk)
    }
}

#[inline]
pub(crate) fn dot_tq2_0_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_tq2_0_q8_k_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(target_arch = "aarch64"), miri))]
    {
        w_blocks
            .chunks_exact(TQ2_0_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_tq2_0_q8_k_block(wb, xb))
            .sum()
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_tq2_0_q8_k_4row_v1024(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let mut sumi = [0_i32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * TQ2_0_BLOCK_BYTES;
        let rows = [
            &r0[off..off + TQ2_0_BLOCK_BYTES],
            &r1[off..off + TQ2_0_BLOCK_BYTES],
            &r2[off..off + TQ2_0_BLOCK_BYTES],
            &r3[off..off + TQ2_0_BLOCK_BYTES],
        ];
        let pw_rows = [
            rows[0].as_ptr(),
            rows[1].as_ptr(),
            rows[2].as_ptr(),
            rows[3].as_ptr(),
        ];
        // SAFETY: Caller guarantees `vlenb >= 128` (`VLEN >= 1024`), each `pw_rows[r]` holds 64
        // packed 2-bit trit bytes (`2 x 32B`), and `xb.qs` holds 256 `i8` bytes (`2 x 128B`).
        // Unsigned `0..=3` products avoid `vadd.vi -1` (bias hoisted via `xb.bsums`), and
        // `e8,mf2` -> `e16,mf2` -> `e32,m1` avoids multi-register expansion on in-order cores.
        unsafe {
            let px = xb.qs.as_ptr();
            let hoff = 0_usize;
            let rem = 2_usize;
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v1, 0", "vmv.v.i v2, 0", "vmv.v.i v3, 0", "vmv.v.i v8, 0",
                "2:",
                "vsetvli zero, {vl32}, e8, mf2, ta, ma",
                "addi t0, {px}, 32", "addi t1, {px}, 64", "addi t2, {px}, 96",
                "vle8.v v16, ({px})", "vle8.v v17, (t0)", "vle8.v v18, (t1)", "vle8.v v19, (t2)",
                // Row 0 -> v20
                "ld t0, 0({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3",  "vwmul.vv v20, v5, v16",
                "vsrl.vi v5, v4, 2",  "vand.vi v5, v5, 3", "vwmacc.vv v20, v5, v17",
                "vsrl.vi v5, v4, 4",  "vand.vi v5, v5, 3", "vwmacc.vv v20, v5, v18",
                "vsrl.vi v5, v4, 6",  "vwmacc.vv v20, v5, v19",
                // Row 1 -> v21
                "ld t0, 8({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3",  "vwmul.vv v21, v5, v16",
                "vsrl.vi v5, v4, 2",  "vand.vi v5, v5, 3", "vwmacc.vv v21, v5, v17",
                "vsrl.vi v5, v4, 4",  "vand.vi v5, v5, 3", "vwmacc.vv v21, v5, v18",
                "vsrl.vi v5, v4, 6",  "vwmacc.vv v21, v5, v19",
                // Row 2 -> v22
                "ld t0, 16({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3",  "vwmul.vv v22, v5, v16",
                "vsrl.vi v5, v4, 2",  "vand.vi v5, v5, 3", "vwmacc.vv v22, v5, v17",
                "vsrl.vi v5, v4, 4",  "vand.vi v5, v5, 3", "vwmacc.vv v22, v5, v18",
                "vsrl.vi v5, v4, 6",  "vwmacc.vv v22, v5, v19",
                // Row 3 -> v23
                "ld t0, 24({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3",  "vwmul.vv v23, v5, v16",
                "vsrl.vi v5, v4, 2",  "vand.vi v5, v5, 3", "vwmacc.vv v23, v5, v17",
                "vsrl.vi v5, v4, 4",  "vand.vi v5, v5, 3", "vwmacc.vv v23, v5, v18",
                "vsrl.vi v5, v4, 6",  "vwmacc.vv v23, v5, v19",
                "vsetvli zero, {vl32}, e16, mf2, ta, ma",
                "vwredsum.vs v1, v20, v1",
                "vwredsum.vs v2, v21, v2",
                "vwredsum.vs v3, v22, v3",
                "vwredsum.vs v8, v23, v8",
                "addi {px}, {px}, 128",
                "addi {hoff}, {hoff}, 32",
                "addi {rem}, {rem}, -1",
                "bnez {rem}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 0({po})",
                "vmv.x.s t0, v2", "sw t0, 4({po})",
                "vmv.x.s t0, v3", "sw t0, 8({po})",
                "vmv.x.s t0, v8", "sw t0, 12({po})",
                pr = in(reg) pw_rows.as_ptr(),
                px = inout(reg) px => _,
                po = in(reg) sumi.as_mut_ptr(),
                vl32 = in(reg) 32_usize,
                hoff = inout(reg) hoff => _,
                rem = inout(reg) rem => _,
                out("t0") _, out("t1") _, out("t2") _,
                out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v8") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                options(nostack),
            );
        }
        let x_sum: i32 = xb.bsums.iter().map(|&b| i32::from(b)).sum();
        acc[0] += i32_to_f32(sumi[0] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[0][64], rows[0][65]])) * xb.d);
        acc[1] += i32_to_f32(sumi[1] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[1][64], rows[1][65]])) * xb.d);
        acc[2] += i32_to_f32(sumi[2] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[2][64], rows[2][65]])) * xb.d);
        acc[3] += i32_to_f32(sumi[3] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[3][64], rows[3][65]])) * xb.d);
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_tq2_0_q8_k_4row_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let mut sumi = [0_i32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * TQ2_0_BLOCK_BYTES;
        let rows = [
            &r0[off..off + TQ2_0_BLOCK_BYTES],
            &r1[off..off + TQ2_0_BLOCK_BYTES],
            &r2[off..off + TQ2_0_BLOCK_BYTES],
            &r3[off..off + TQ2_0_BLOCK_BYTES],
        ];
        let pw_rows = [
            rows[0].as_ptr(),
            rows[1].as_ptr(),
            rows[2].as_ptr(),
            rows[3].as_ptr(),
        ];
        // SAFETY: `vlenb >= 32`, each `pw_rows[r]` holds 64 packed trit bytes (`2 x 32B`), and
        // `xb.qs` holds 256 `i8` bytes (`2 x 128B`). Unsigned `0..=3` products avoid all 32
        // `vadd.vi -1` vector instructions per super-block; the `-1` trit bias is subtracted once
        // per row via `BlockQ8K::bsums`.
        unsafe {
            let px = xb.qs.as_ptr();
            let hoff = 0_usize;
            let rem = 2_usize;
            core::arch::asm!(
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v1, 0", "vmv.v.i v2, 0", "vmv.v.i v3, 0", "vmv.v.i v8, 0",
                "2:",
                "vsetvli zero, {vl32}, e8, m1, ta, ma",
                "addi t0, {px}, 32", "addi t1, {px}, 64", "addi t2, {px}, 96",
                "vle8.v v16, ({px})", "vle8.v v17, (t0)", "vle8.v v18, (t1)", "vle8.v v19, (t2)",
                // Row 0 -> v20:v21
                "ld t0, 0({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3", "vwmul.vv v20, v5, v16",
                "vsrl.vi v5, v4, 2", "vand.vi v5, v5, 3", "vwmacc.vv v20, v5, v17",
                "vsrl.vi v5, v4, 4", "vand.vi v5, v5, 3", "vwmacc.vv v20, v5, v18",
                "vsrl.vi v5, v4, 6", "vwmacc.vv v20, v5, v19",
                // Row 1 -> v22:v23
                "ld t0, 8({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3", "vwmul.vv v22, v5, v16",
                "vsrl.vi v5, v4, 2", "vand.vi v5, v5, 3", "vwmacc.vv v22, v5, v17",
                "vsrl.vi v5, v4, 4", "vand.vi v5, v5, 3", "vwmacc.vv v22, v5, v18",
                "vsrl.vi v5, v4, 6", "vwmacc.vv v22, v5, v19",
                // Row 2 -> v24:v25
                "ld t0, 16({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3", "vwmul.vv v24, v5, v16",
                "vsrl.vi v5, v4, 2", "vand.vi v5, v5, 3", "vwmacc.vv v24, v5, v17",
                "vsrl.vi v5, v4, 4", "vand.vi v5, v5, 3", "vwmacc.vv v24, v5, v18",
                "vsrl.vi v5, v4, 6", "vwmacc.vv v24, v5, v19",
                // Row 3 -> v26:v27
                "ld t0, 24({pr})", "add t0, t0, {hoff}", "vle8.v v4, (t0)",
                "vand.vi v5, v4, 3", "vwmul.vv v26, v5, v16",
                "vsrl.vi v5, v4, 2", "vand.vi v5, v5, 3", "vwmacc.vv v26, v5, v17",
                "vsrl.vi v5, v4, 4", "vand.vi v5, v5, 3", "vwmacc.vv v26, v5, v18",
                "vsrl.vi v5, v4, 6", "vwmacc.vv v26, v5, v19",
                "vsetvli zero, {vl32}, e16, m2, ta, ma",
                "vwredsum.vs v1, v20, v1",
                "vwredsum.vs v2, v22, v2",
                "vwredsum.vs v3, v24, v3",
                "vwredsum.vs v8, v26, v8",
                "addi {px}, {px}, 128",
                "addi {hoff}, {hoff}, 32",
                "addi {rem}, {rem}, -1",
                "bnez {rem}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t0, v1", "sw t0, 0({po})",
                "vmv.x.s t0, v2", "sw t0, 4({po})",
                "vmv.x.s t0, v3", "sw t0, 8({po})",
                "vmv.x.s t0, v8", "sw t0, 12({po})",
                pr = in(reg) pw_rows.as_ptr(),
                px = inout(reg) px => _,
                po = in(reg) sumi.as_mut_ptr(),
                vl32 = in(reg) 32_usize,
                hoff = inout(reg) hoff => _,
                rem = inout(reg) rem => _,
                out("t0") _, out("t1") _, out("t2") _,
                out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v8") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                options(nostack),
            );
        }
        let x_sum: i32 = xb.bsums.iter().map(|&b| i32::from(b)).sum();
        acc[0] += i32_to_f32(sumi[0] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[0][64], rows[0][65]])) * xb.d);
        acc[1] += i32_to_f32(sumi[1] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[1][64], rows[1][65]])) * xb.d);
        acc[2] += i32_to_f32(sumi[2] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[2][64], rows[2][65]])) * xb.d);
        acc[3] += i32_to_f32(sumi[3] - x_sum)
            * (f16_to_f32_fast(u16::from_le_bytes([rows[3][64], rows[3][65]])) * xb.d);
    }
    acc
}

#[inline]
pub(crate) fn dot_tq2_0_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_tq2_0_q8_k_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if crate::ime::vlen_bytes() >= 128 {
            return dot_tq2_0_q8_k_4row_v1024(r0, r1, r2, r3, x_blocks);
        }
        if crate::ime::vlen_bytes() >= 32 {
            return dot_tq2_0_q8_k_4row_v256(r0, r1, r2, r3, x_blocks);
        }
    }
    #[cfg(any(not(target_arch = "aarch64"), miri))]
    {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.iter().enumerate() {
            let off = idx * TQ2_0_BLOCK_BYTES;
            acc[0] += dot_tq2_0_q8_k_block(&r0[off..off + TQ2_0_BLOCK_BYTES], xb);
            acc[1] += dot_tq2_0_q8_k_block(&r1[off..off + TQ2_0_BLOCK_BYTES], xb);
            acc[2] += dot_tq2_0_q8_k_block(&r2[off..off + TQ2_0_BLOCK_BYTES], xb);
            acc[3] += dot_tq2_0_q8_k_block(&r3[off..off + TQ2_0_BLOCK_BYTES], xb);
        }
        acc
    }
}

/// Computes single-row `Q4_K_M x BlockQ8K` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 144`.
pub fn vec_dot_q4_k_q8_k(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_q4_k_q8_k",
        w_blocks,
        x_blocks.len(),
        Q4_K_M_BLOCK_BYTES,
    )?;
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        Ok(dot_q4_k_q8_k_row_rvv(w_blocks, x_blocks))
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        Ok(dot_q4_k_q8_k_row(w_blocks, x_blocks))
    }
}

/// Computes single-row `Q5_K x BlockQ8K` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 176`.
pub fn vec_dot_q5_k_q8_k(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_q5_k_q8_k",
        w_blocks,
        x_blocks.len(),
        Q5_K_BLOCK_BYTES,
    )?;
    Ok(dot_q5_k_q8_k_row_dispatch(w_blocks, x_blocks))
}

/// Computes single-row `Q6_K x BlockQ8K` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 210`.
pub fn vec_dot_q6_k_q8_k(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_q6_k_q8_k",
        w_blocks,
        x_blocks.len(),
        Q6_K_BLOCK_BYTES,
    )?;
    Ok(dot_q6_k_q8_k_row_dispatch(w_blocks, x_blocks))
}

/// Computes single-row `TQ1_0 x BlockQ8K` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 54`.
pub fn vec_dot_tq1_0_q8_k(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_tq1_0_q8_k",
        w_blocks,
        x_blocks.len(),
        TQ1_0_BLOCK_BYTES,
    )?;
    Ok(dot_tq1_0_q8_k_row(w_blocks, x_blocks))
}

/// Computes single-row `TQ2_0 x BlockQ8K` dot product.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x_blocks` is empty or `w_blocks.len() != x_blocks.len() * 66`.
pub fn vec_dot_tq2_0_q8_k(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> Result<f32, K3Error> {
    validate_q8_block_row_bytes(
        "vec_dot_tq2_0_q8_k",
        w_blocks,
        x_blocks.len(),
        TQ2_0_BLOCK_BYTES,
    )?;
    Ok(dot_tq2_0_q8_k_row(w_blocks, x_blocks))
}

/// Computes 4-row `M = 1` GEMV over `Q4_K_M` weights and pre-quantized [`BlockQ8K`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q4_k_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q4_K_M_BLOCK_ELEMENTS;
    let (rows, _) = validate_q4_k_m_dimensions(output.len(), weights, cols)?;
    let blocks_per_row = cols / Q4_K_M_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q4_k_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q4_K_M_BLOCK_BYTES,
        x_blocks,
        dot_q4_k_q8_k_4row_dispatch,
        dot_q4_k_q8_k_row_dispatch,
    );
    Ok(())
}

#[inline]
pub(crate) fn dot_q4_k_q8_k_row_dispatch(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_q4_k_q8_k_row_rvv(w_blocks, x_blocks)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q4_k_q8_k_row_aarch64(w_blocks, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        dot_q4_k_q8_k_row(w_blocks, x_blocks)
    }
}

#[inline]
pub(crate) fn dot_q4_k_q8_k_4row_dispatch(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_q4_k_q8_k_4row_rvv(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::dot_q4_k_q8_k_4row_aarch64(r0, r1, r2, r3, x_blocks)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        dot_q4_k_q8_k_4row(r0, r1, r2, r3, x_blocks)
    }
}

/// Computes 4-row `M = 1` GEMV over `Q5_K` weights and pre-quantized [`BlockQ8K`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q5_k_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q5_K_BLOCK_ELEMENTS;
    let (rows, _) = validate_q5_k_dimensions(output.len(), weights, cols)?;
    let blocks_per_row = cols / Q5_K_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q5_k_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q5_K_BLOCK_BYTES,
        x_blocks,
        dot_q5_k_q8_k_4row_dispatch,
        dot_q5_k_q8_k_row_dispatch,
    );
    Ok(())
}

/// Computes 4-row `M = 1` GEMV over `Q6_K` weights and pre-quantized [`BlockQ8K`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q6_k_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q6_K_BLOCK_ELEMENTS;
    let (rows, _) = validate_q6_k_dimensions(output.len(), weights, cols)?;
    let blocks_per_row = cols / Q6_K_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q6_k_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q6_K_BLOCK_BYTES,
        x_blocks,
        dot_q6_k_q8_k_4row_dispatch,
        dot_q6_k_q8_k_row_dispatch,
    );
    Ok(())
}

/// Computes 4-row `M = 1` GEMV over `TQ1_0` ternary weights and pre-quantized [`BlockQ8K`]
/// activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_tq1_0_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * TQ1_0_BLOCK_ELEMENTS;
    let (rows, _) =
        validate_quant_matvec_dimensions(QuantType::TQ1_0, output.len(), weights, cols)?;
    let blocks_per_row = cols / TQ1_0_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_tq1_0_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * TQ1_0_BLOCK_BYTES,
        x_blocks,
        dot_tq1_0_q8_k_4row,
        dot_tq1_0_q8_k_row,
    );
    Ok(())
}

/// Computes 4-row `M = 1` GEMV over `TQ2_0` ternary weights and pre-quantized [`BlockQ8K`]
/// activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_tq2_0_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * TQ2_0_BLOCK_ELEMENTS;
    let (rows, _) =
        validate_quant_matvec_dimensions(QuantType::TQ2_0, output.len(), weights, cols)?;
    let blocks_per_row = cols / TQ2_0_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_tq2_0_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * TQ2_0_BLOCK_BYTES,
        x_blocks,
        dot_tq2_0_q8_k_4row,
        dot_tq2_0_q8_k_row,
    );
    Ok(())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q4_K_M` weights using a shared [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q4_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_q4_k_q8_k(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q6_K` weights using a shared [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q6_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_q6_k_q8_k(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q5_K` weights using a shared [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q5_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_q5_k_q8_k(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q8_0` weights using a shared [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_q8_0_q8_0(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q4_0` weights using a shared [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q4_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_q4_0_q8_0(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q5_0` weights using a shared [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q5_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_q5_0_q8_0(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `BitNet.cpp` `I2_S` weights using a shared
/// [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_i2_s(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_i2_s_q8_0(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `TQ1_0` ternary weights using a shared
/// [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_tq1_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_tq1_0_q8_k(output, weights, input.blocks())
}

/// Computes parallel 4-row `M = 1` GEMV over `TQ2_0` ternary weights using a shared
/// [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_tq2_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_tq2_0_q8_k(output, weights, input.blocks())
}

#[inline]
fn dot16_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0_i32;
    for j in 0..16 {
        s += i32::from(a[j]) * i32::from(b[j]);
    }
    s
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn accum_q_scaled16_f32_v256(
    q: &[i8; 256],
    x: &[i8; 256],
    scales: &[f32; 16],
    x_d: f32,
    acc_v: &mut [f32; 16],
) {
    // SAFETY: `vlenb >= 32`, `q` and `x` hold 256 `i8` bytes (`16 x 16`), `scales` holds 16 `f32`s.
    // Zero horizontal reductions inside the 16 sub-blocks; accumulates into `v24:v25` (`e32,m2`).
    unsafe {
        let pq = q.as_ptr();
        let px = x.as_ptr();
        let ps = scales.as_ptr();
        let rem = 16_usize;
        core::arch::asm!(
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vle32.v v24, ({pa})",
            "2:",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v2, ({pq})",
            "vle8.v v3, ({px})",
            "vwmul.vv v4, v2, v3",
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vsext.vf2 v6, v4",
            "vfcvt.f.x.v v6, v6",
            "flw ft0, 0({ps})",
            "fmul.s ft0, ft0, {xd}",
            "vfmacc.vf v24, ft0, v6",
            "addi {pq}, {pq}, 16",
            "addi {px}, {px}, 16",
            "addi {ps}, {ps}, 4",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vse32.v v24, ({pa})",
            pq = inout(reg) pq => _,
            px = inout(reg) px => _,
            ps = inout(reg) ps => _,
            pa = in(reg) acc_v.as_mut_ptr(),
            xd = in(freg) x_d,
            rem = inout(reg) rem => _,
            out("ft0") _,
            out("v2") _, out("v3") _, out("v4") _,
            out("v6") _, out("v7") _,
            out("v24") _, out("v25") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot32_i8_rvv(a: &[i8], b: &[i8]) -> i32 {
    let out: i32;
    // SAFETY: `a` and `b` hold 32 readable `i8` bytes; `vlenb >= 32`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "vle8.v v2, ({pa})",
            "vle8.v v3, ({pb})",
            "vwmul.vv v4, v2, v3",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwredsum.vs v0, v4, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v0",
            pa = in(reg) a.as_ptr(),
            pb = in(reg) b.as_ptr(),
            vl32 = in(reg) 32_usize,
            out = lateout(reg) out,
            out("v0") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            options(nostack, readonly),
        );
    }
    out
}

#[inline]
fn dot32_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        return dot32_i8_rvv(a, b);
    }
    let mut s = 0_i32;
    for j in 0..32 {
        s += i32::from(a[j]) * i32::from(b[j]);
    }
    s
}

#[inline]
fn sum32_i8(a: &[i8]) -> i32 {
    let mut s = 0_i32;
    for &v in a.iter().take(32) {
        s += i32::from(v);
    }
    s
}

#[inline]
pub(crate) fn dot_q2_k_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; Q2_K_BLOCK_ELEMENTS];
    let mut scales = [0.0_f32; 16];
    let mut mins = [0.0_f32; 16];
    for (wb, xb) in w_blocks.chunks_exact(Q2_K_BLOCK_BYTES).zip(x_blocks.iter()) {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; Q2_K_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        unpack_q2_k_block_i8(blk, &mut q, &mut scales, &mut mins);
        let mut block_sum = 0.0_f32;
        for sb in 0..16 {
            let dot_sb = dot16_i8(&q[sb * 16..], &xb.qs[sb * 16..]);
            let x_sum = i32::from(xb.bsums[sb]);
            block_sum += scales[sb] * i32_to_f32(dot_sb) - mins[sb] * i32_to_f32(x_sum);
        }
        acc += xb.d * block_sum;
    }
    acc
}

#[inline]
pub(crate) fn dot_q2_k_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc_v = [[0.0_f32; 16]; 4];
        let mut min_acc = [0.0_f32; 4];
        let mut q = [0_i8; Q2_K_BLOCK_ELEMENTS];
        let mut scales = [0.0_f32; 16];
        let mut mins = [0.0_f32; 16];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q2_K_BLOCK_BYTES;
            let rows = [
                &r0[off..off + Q2_K_BLOCK_BYTES],
                &r1[off..off + Q2_K_BLOCK_BYTES],
                &r2[off..off + Q2_K_BLOCK_BYTES],
                &r3[off..off + Q2_K_BLOCK_BYTES],
            ];
            for r in 0..4 {
                let Ok(blk) = <&[u8; Q2_K_BLOCK_BYTES]>::try_from(rows[r]) else {
                    continue;
                };
                unpack_q2_k_block_i8(blk, &mut q, &mut scales, &mut mins);
                accum_q_scaled16_f32_v256(&q, &xb.qs, &scales, xb.d, &mut acc_v[r]);
                let mut m_sum = 0.0_f32;
                for (&mn, &bs) in mins.iter().zip(xb.bsums.iter()) {
                    m_sum += mn * i32_to_f32(i32::from(bs));
                }
                min_acc[r] += xb.d * m_sum;
            }
        }
        return [
            acc_v[0].iter().sum::<f32>() - min_acc[0],
            acc_v[1].iter().sum::<f32>() - min_acc[1],
            acc_v[2].iter().sum::<f32>() - min_acc[2],
            acc_v[3].iter().sum::<f32>() - min_acc[3],
        ];
    }
    [
        dot_q2_k_q8_k_row(r0, x_blocks),
        dot_q2_k_q8_k_row(r1, x_blocks),
        dot_q2_k_q8_k_row(r2, x_blocks),
        dot_q2_k_q8_k_row(r3, x_blocks),
    ]
}

/// Computes 4-row `M = 1` GEMV over `Q2_K` weights and pre-quantized [`BlockQ8K`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q2_k_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q2_K_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::Q2_K, output.len(), weights, cols)?;
    let blocks_per_row = cols / Q2_K_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q2_k_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q2_K_BLOCK_BYTES,
        x_blocks,
        dot_q2_k_q8_k_4row,
        dot_q2_k_q8_k_row,
    );
    Ok(())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q2_K` weights using a shared [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q2_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_q2_k_q8_k(output, weights, input.blocks())
}

#[inline]
pub(crate) fn dot_q3_k_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; Q3_K_BLOCK_ELEMENTS];
    let mut scales = [0.0_f32; 16];
    for (wb, xb) in w_blocks.chunks_exact(Q3_K_BLOCK_BYTES).zip(x_blocks.iter()) {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; Q3_K_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        unpack_q3_k_block_i8(blk, &mut q, &mut scales);
        let mut block_sum = 0.0_f32;
        for (sb, &dl) in scales.iter().enumerate() {
            let dot_sb = dot16_i8(&q[sb * 16..], &xb.qs[sb * 16..]);
            block_sum += dl * i32_to_f32(dot_sb);
        }
        acc += xb.d * block_sum;
    }
    acc
}

#[inline]
pub(crate) fn dot_q3_k_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc_v = [[0.0_f32; 16]; 4];
        let mut q = [0_i8; Q3_K_BLOCK_ELEMENTS];
        let mut scales = [0.0_f32; 16];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q3_K_BLOCK_BYTES;
            let rows = [
                &r0[off..off + Q3_K_BLOCK_BYTES],
                &r1[off..off + Q3_K_BLOCK_BYTES],
                &r2[off..off + Q3_K_BLOCK_BYTES],
                &r3[off..off + Q3_K_BLOCK_BYTES],
            ];
            for r in 0..4 {
                let Ok(blk) = <&[u8; Q3_K_BLOCK_BYTES]>::try_from(rows[r]) else {
                    continue;
                };
                unpack_q3_k_block_i8(blk, &mut q, &mut scales);
                accum_q_scaled16_f32_v256(&q, &xb.qs, &scales, xb.d, &mut acc_v[r]);
            }
        }
        return [
            acc_v[0].iter().sum(),
            acc_v[1].iter().sum(),
            acc_v[2].iter().sum(),
            acc_v[3].iter().sum(),
        ];
    }
    [
        dot_q3_k_q8_k_row(r0, x_blocks),
        dot_q3_k_q8_k_row(r1, x_blocks),
        dot_q3_k_q8_k_row(r2, x_blocks),
        dot_q3_k_q8_k_row(r3, x_blocks),
    ]
}

/// Computes 4-row `M = 1` GEMV over `Q3_K` weights and pre-quantized [`BlockQ8K`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q3_k_q8_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8K],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q3_K_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::Q3_K, output.len(), weights, cols)?;
    let blocks_per_row = cols / Q3_K_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q3_k_q8_k", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q3_K_BLOCK_BYTES,
        x_blocks,
        dot_q3_k_q8_k_4row,
        dot_q3_k_q8_k_row,
    );
    Ok(())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q3_K` weights using a shared [`QuantizedInputQ8K`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q3_k(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8K,
) -> Result<(), K3Error> {
    gemv_q3_k_q8_k(output, weights, input.blocks())
}

#[inline]
pub(crate) fn dot_q4_1_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; Q4_1_BLOCK_ELEMENTS];
    for (wb, xb) in w_blocks.chunks_exact(Q4_1_BLOCK_BYTES).zip(x_blocks.iter()) {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; Q4_1_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        let (d, m) = unpack_q4_1_block_i8(blk, &mut q);
        let dot_b = dot32_i8(&q, &xb.qs);
        let sum_x = sum32_i8(&xb.qs);
        acc += xb.d * (d * i32_to_f32(dot_b) + m * i32_to_f32(sum_x));
    }
    acc
}

#[inline]
pub(crate) fn dot_q4_1_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc = [0.0_f32; 4];
        let mut q = [0_i8; Q4_1_BLOCK_ELEMENTS];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q4_1_BLOCK_BYTES;
            let sum_x_f = xb.d * i32_to_f32(sum32_i8(&xb.qs));
            let rows = [
                &r0[off..off + Q4_1_BLOCK_BYTES],
                &r1[off..off + Q4_1_BLOCK_BYTES],
                &r2[off..off + Q4_1_BLOCK_BYTES],
                &r3[off..off + Q4_1_BLOCK_BYTES],
            ];
            for r in 0..4 {
                let Ok(blk) = <&[u8; Q4_1_BLOCK_BYTES]>::try_from(rows[r]) else {
                    continue;
                };
                let (d, m) = unpack_q4_1_block_i8(blk, &mut q);
                let dot_b = dot32_i8_rvv(&q, &xb.qs);
                acc[r] += (xb.d * d) * i32_to_f32(dot_b) + m * sum_x_f;
            }
        }
        return acc;
    }
    [
        dot_q4_1_q8_0_row(r0, x_blocks),
        dot_q4_1_q8_0_row(r1, x_blocks),
        dot_q4_1_q8_0_row(r2, x_blocks),
        dot_q4_1_q8_0_row(r3, x_blocks),
    ]
}

/// Computes 4-row `M = 1` GEMV over `Q4_1` weights and pre-quantized [`BlockQ8_0`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q4_1_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q4_1_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::Q4_1, output.len(), weights, cols)?;
    let blocks_per_row = cols / Q4_1_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q4_1_q8_0", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q4_1_BLOCK_BYTES,
        x_blocks,
        dot_q4_1_q8_0_4row,
        dot_q4_1_q8_0_row,
    );
    Ok(())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q4_1` weights using a shared [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q4_1(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_q4_1_q8_0(output, weights, input.blocks())
}

#[inline]
pub(crate) fn dot_q5_1_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; Q5_1_BLOCK_ELEMENTS];
    for (wb, xb) in w_blocks.chunks_exact(Q5_1_BLOCK_BYTES).zip(x_blocks.iter()) {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; Q5_1_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        let (d, m) = unpack_q5_1_block_i8(blk, &mut q);
        let dot_b = dot32_i8(&q, &xb.qs);
        let sum_x = sum32_i8(&xb.qs);
        acc += xb.d * (d * i32_to_f32(dot_b) + m * i32_to_f32(sum_x));
    }
    acc
}

#[inline]
pub(crate) fn dot_q5_1_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        let mut acc = [0.0_f32; 4];
        let mut q = [0_i8; Q5_1_BLOCK_ELEMENTS];
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let off = idx * Q5_1_BLOCK_BYTES;
            let sum_x_f = xb.d * i32_to_f32(sum32_i8(&xb.qs));
            let rows = [
                &r0[off..off + Q5_1_BLOCK_BYTES],
                &r1[off..off + Q5_1_BLOCK_BYTES],
                &r2[off..off + Q5_1_BLOCK_BYTES],
                &r3[off..off + Q5_1_BLOCK_BYTES],
            ];
            for r in 0..4 {
                let Ok(blk) = <&[u8; Q5_1_BLOCK_BYTES]>::try_from(rows[r]) else {
                    continue;
                };
                let (d, m) = unpack_q5_1_block_i8(blk, &mut q);
                let dot_b = dot32_i8_rvv(&q, &xb.qs);
                acc[r] += (xb.d * d) * i32_to_f32(dot_b) + m * sum_x_f;
            }
        }
        return acc;
    }
    [
        dot_q5_1_q8_0_row(r0, x_blocks),
        dot_q5_1_q8_0_row(r1, x_blocks),
        dot_q5_1_q8_0_row(r2, x_blocks),
        dot_q5_1_q8_0_row(r3, x_blocks),
    ]
}

/// Computes 4-row `M = 1` GEMV over `Q5_1` weights and pre-quantized [`BlockQ8_0`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_q5_1_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * Q5_1_BLOCK_ELEMENTS;
    let (rows, _) = validate_quant_matvec_dimensions(QuantType::Q5_1, output.len(), weights, cols)?;
    let blocks_per_row = cols / Q5_1_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_q5_1_q8_0", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * Q5_1_BLOCK_BYTES,
        x_blocks,
        dot_q5_1_q8_0_4row,
        dot_q5_1_q8_0_row,
    );
    Ok(())
}

/// Computes parallel 4-row `M = 1` GEMV over `Q5_1` weights using a shared [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_q5_1(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_q5_1_q8_0(output, weights, input.blocks())
}

#[inline]
pub(crate) fn dot_iq4_nl_q8_0_row(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; IQ4_NL_BLOCK_ELEMENTS];
    for (wb, xb) in w_blocks
        .chunks_exact(IQ4_NL_BLOCK_BYTES)
        .zip(x_blocks.iter())
    {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; IQ4_NL_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        let d = unpack_iq4_nl_block_i8(blk, &mut q);
        if d != 0.0 {
            let dot_b = dot_i8_vector(&q, &xb.qs);
            acc += (d * xb.d) * i32_to_f32(dot_b);
        }
    }
    acc
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_iq4_nl_q8_0_block_4x_v256(
    pw0: *const u8,
    pw1: *const u8,
    pw2: *const u8,
    pw3: *const u8,
    px_qs: *const i8,
) -> [i32; 4] {
    let (o0, o1, o2, o3): (i32, i32, i32, i32);
    // SAFETY: Caller guarantees `vlenb >= 32`, `KVALUES_IQ4NL` holds 16 valid `i8` bytes,
    // each `pw*` holds 16 packed `IQ4_NL` nibble bytes, and `px_qs` holds 32 `i8` bytes.
    // `max |w*x|*2 = 127*128*2 = 32512 <= i16::MAX`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v15, ({lut})",
            "addi t0, {px}, 16",
            "vle8.v v16, ({px})",
            "vle8.v v17, (t0)",
            "vle8.v v4, ({pw0})",
            "vle8.v v5, ({pw1})",
            "vle8.v v6, ({pw2})",
            "vle8.v v7, ({pw3})",
            "vand.vi v8, v4, 15", "vsrl.vi v9, v4, 4", "vrgather.vv v10, v15, v8", "vrgather.vv v11, v15, v9",
            "vwmul.vv v20, v10, v16", "vwmacc.vv v20, v11, v17",
            "vand.vi v8, v5, 15", "vsrl.vi v9, v5, 4", "vrgather.vv v10, v15, v8", "vrgather.vv v11, v15, v9",
            "vwmul.vv v22, v10, v16", "vwmacc.vv v22, v11, v17",
            "vand.vi v8, v6, 15", "vsrl.vi v9, v6, 4", "vrgather.vv v10, v15, v8", "vrgather.vv v11, v15, v9",
            "vwmul.vv v24, v10, v16", "vwmacc.vv v24, v11, v17",
            "vand.vi v8, v7, 15", "vsrl.vi v9, v7, 4", "vrgather.vv v10, v15, v8", "vrgather.vv v11, v15, v9",
            "vwmul.vv v26, v10, v16", "vwmacc.vv v26, v11, v17",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v1, v20, v0",
            "vwredsum.vs v2, v22, v0",
            "vwredsum.vs v3, v24, v0",
            "vwredsum.vs v8, v26, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {o0}, v1",
            "vmv.x.s {o1}, v2",
            "vmv.x.s {o2}, v3",
            "vmv.x.s {o3}, v8",
            lut = in(reg) KVALUES_IQ4NL.as_ptr(),
            pw0 = in(reg) pw0,
            pw1 = in(reg) pw1,
            pw2 = in(reg) pw2,
            pw3 = in(reg) pw3,
            px = in(reg) px_qs,
            o0 = lateout(reg) o0,
            o1 = lateout(reg) o1,
            o2 = lateout(reg) o2,
            o3 = lateout(reg) o3,
            out("t0") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v15") _, out("v16") _, out("v17") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack, readonly),
        );
    }
    [o0, o1, o2, o3]
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_iq4_nl_q8_0_4row_v256(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    for (idx, xb) in x_blocks.iter().enumerate() {
        if xb.d == 0.0 {
            continue;
        }
        let off = idx * IQ4_NL_BLOCK_BYTES;
        let dots = dot_iq4_nl_q8_0_block_4x_v256(
            r0[off + 2..].as_ptr(),
            r1[off + 2..].as_ptr(),
            r2[off + 2..].as_ptr(),
            r3[off + 2..].as_ptr(),
            xb.qs.as_ptr(),
        );
        acc[0] += i32_to_f32(dots[0])
            * (f16_to_f32_fast(u16::from_le_bytes([r0[off], r0[off + 1]])) * xb.d);
        acc[1] += i32_to_f32(dots[1])
            * (f16_to_f32_fast(u16::from_le_bytes([r1[off], r1[off + 1]])) * xb.d);
        acc[2] += i32_to_f32(dots[2])
            * (f16_to_f32_fast(u16::from_le_bytes([r2[off], r2[off + 1]])) * xb.d);
        acc[3] += i32_to_f32(dots[3])
            * (f16_to_f32_fast(u16::from_le_bytes([r3[off], r3[off + 1]])) * xb.d);
    }
    acc
}

#[inline]
pub(crate) fn dot_iq4_nl_q8_0_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if crate::ime::vlen_bytes() >= 32 {
            return dot_iq4_nl_q8_0_4row_v256(r0, r1, r2, r3, x_blocks);
        }
    }
    [
        dot_iq4_nl_q8_0_row(r0, x_blocks),
        dot_iq4_nl_q8_0_row(r1, x_blocks),
        dot_iq4_nl_q8_0_row(r2, x_blocks),
        dot_iq4_nl_q8_0_row(r3, x_blocks),
    ]
}

/// Computes 4-row `M = 1` GEMV over `IQ4_NL` weights and pre-quantized [`BlockQ8_0`] activations.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn gemv_iq4_nl_q8_0(
    output: &mut [f32],
    weights: &TensorView<'_>,
    x_blocks: &[BlockQ8_0],
) -> Result<(), K3Error> {
    let cols = x_blocks.len() * IQ4_NL_BLOCK_ELEMENTS;
    let (rows, _) =
        validate_quant_matvec_dimensions(QuantType::IQ4_NL, output.len(), weights, cols)?;
    let blocks_per_row = cols / IQ4_NL_BLOCK_ELEMENTS;
    check_q8_block_len("gemv_iq4_nl_q8_0", weights, blocks_per_row, x_blocks.len())?;
    run_4row_parallel_gemv(
        output,
        weights.as_bytes(),
        rows,
        blocks_per_row * IQ4_NL_BLOCK_BYTES,
        x_blocks,
        dot_iq4_nl_q8_0_4row,
        dot_iq4_nl_q8_0_row,
    );
    Ok(())
}

/// Computes parallel 4-row `M = 1` GEMV over `IQ4_NL` weights using a shared [`QuantizedInputQ8_0`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
pub fn matvec_prequant_iq4_nl(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &QuantizedInputQ8_0,
) -> Result<(), K3Error> {
    gemv_iq4_nl_q8_0(output, weights, input.blocks())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(
    clippy::too_many_arguments,
    reason = "internal stack-chunked RVV dispatch helper parameterized over 4x and 1x block kernels"
)]
pub(crate) fn vec_dot_q8_k_chunked_rvv<F4, F1>(
    output: &mut [f32],
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
    blk_bytes: usize,
    mut kernel_4x: F4,
    mut kernel_1x: F1,
) where
    F4: FnMut(&[u8], &[u8], &[u8], &[u8], &[BlockQ8K]) -> [f32; 4],
    F1: FnMut(&[u8], &[BlockQ8K]) -> f32,
{
    let blocks_per_row = cols / Q8_K_BLOCK_ELEMENTS;
    let row_stride_bytes = blocks_per_row * blk_bytes;
    let mut x_scratch = [BlockQ8K::ZERO; Q8_K_STACK_BLOCKS];
    let mut blk_start = 0_usize;
    while blk_start < blocks_per_row {
        let count = (blocks_per_row - blk_start).min(Q8_K_STACK_BLOCKS);
        let elem_start = blk_start * Q8_K_BLOCK_ELEMENTS;
        let elem_end = elem_start + count * Q8_K_BLOCK_ELEMENTS;
        let _ = quantize_row_q8_k(&input[elem_start..elem_end], &mut x_scratch[..count]);
        let accumulate = blk_start > 0;
        run_4row_chunked_gemv(
            output,
            raw_bytes,
            rows,
            row_stride_bytes,
            blk_start,
            blk_bytes,
            &x_scratch[..count],
            accumulate,
            &mut kernel_4x,
            &mut kernel_1x,
        );
        blk_start += count;
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q4_k_m_4row_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) = validate_q4_k_m_dimensions(output.len(), weights, input.len())?;
    vec_dot_q8_k_chunked_rvv(
        output,
        weights.as_bytes(),
        rows,
        cols,
        input,
        Q4_K_M_BLOCK_BYTES,
        dot_q4_k_q8_k_4row_rvv,
        dot_q4_k_q8_k_row_rvv,
    );
    Ok(())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q5_k_4row_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) = validate_q5_k_dimensions(output.len(), weights, input.len())?;
    vec_dot_q8_k_chunked_rvv(
        output,
        weights.as_bytes(),
        rows,
        cols,
        input,
        Q5_K_BLOCK_BYTES,
        dot_q5_k_q8_k_4row,
        dot_q5_k_q8_k_row,
    );
    Ok(())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
pub(crate) fn vec_dot_q6_k_4row_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) = validate_q6_k_dimensions(output.len(), weights, input.len())?;
    vec_dot_q8_k_chunked_rvv(
        output,
        weights.as_bytes(),
        rows,
        cols,
        input,
        Q6_K_BLOCK_BYTES,
        dot_q6_k_q8_k_4row,
        dot_q6_k_q8_k_row,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequantize_q4_k_m_block;
    use crate::quant::{
        dequantize_q4_0_block, dequantize_q5_0_block, dequantize_q5_k_block, dequantize_q6_k_block,
        dequantize_q8_0_block,
    };

    fn test_f32_row(len: usize, seed: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let v = u8::try_from((i.wrapping_mul(37).wrapping_add(seed * 13)) % 29).unwrap_or(0);
            out.push((f32::from(v) - 14.0) * 0.125);
        }
        out
    }

    fn make_q8_0_input_f32(blk: &BlockQ8_0) -> [f32; 32] {
        let mut out = [0.0_f32; 32];
        for (dst, &q) in out.iter_mut().zip(blk.qs.iter()) {
            *dst = f32::from(q) * blk.d;
        }
        out
    }

    fn make_q8_k_input_f32(blk: &BlockQ8K) -> [f32; 256] {
        let mut out = [0.0_f32; 256];
        for (dst, &q) in out.iter_mut().zip(blk.qs.iter()) {
            *dst = f32::from(q) * blk.d;
        }
        out
    }

    #[test]
    fn test_quantize_row_q8_0_and_q8_k_sanitization_and_bounds() {
        assert!(matches!(
            quantize_row_q8_0(&[], &mut []),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            quantize_row_q8_0(&[1.0; 31], &mut [BlockQ8_0::ZERO; 1]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            quantize_row_q8_k(&[1.0; 256], &mut []),
            Err(K3Error::TensorBoundsError { .. })
        ));

        // Block 0: mixed finite + NaN (no Inf); Block 1: mixed finite + Inf/-Inf; Block 2: all non-finite.
        let mut x96 = test_f32_row(96, 1);
        x96[3] = f32::NAN;
        x96[11] = -f32::NAN;
        x96[32 + 7] = f32::INFINITY;
        x96[32 + 19] = f32::NEG_INFINITY;
        x96[64..96].fill(f32::NAN);
        x96[64] = f32::INFINITY;
        x96[95] = 0.0;
        let mut q8_0 = [BlockQ8_0::ZERO; 3];
        quantize_row_q8_0_f32(&x96, &mut q8_0).expect("quantize q8_0");
        assert!(q8_0[0].d > 0.0);
        assert_eq!(q8_0[0].qs[3], 0);
        assert_eq!(q8_0[0].qs[11], 0);
        assert!(q8_0[0].qs.iter().any(|&q| q != 0));
        let mut scalar_block_0 = BlockQ8_0::ZERO;
        quantize_block_q8_0_scalar(&x96[0..32], &mut scalar_block_0);
        assert_eq!(q8_0[0], scalar_block_0);
        assert!(q8_0[1].d > 0.0);
        assert_eq!(q8_0[1].qs[7], 0);
        assert_eq!(q8_0[1].qs[19], 0);
        assert!(q8_0[1].qs.iter().any(|&q| q != 0));
        assert_eq!(q8_0[2], BlockQ8_0::ZERO);

        // Block 0: mixed finite + NaN (no Inf); Block 1: mixed finite + +/-Inf; Block 2: all non-finite.
        let mut x768 = test_f32_row(768, 2);
        x768[3] = f32::NAN;
        x768[16 + 9] = -f32::NAN;
        x768[256 + 5] = f32::NEG_INFINITY;
        x768[256 + 37] = f32::INFINITY;
        x768[512..768].fill(f32::NAN);
        x768[512] = f32::NEG_INFINITY;
        let mut q8_k = [BlockQ8K::ZERO; 3];
        quantize_row_q8_k(&x768, &mut q8_k).expect("quantize q8_k");
        assert!(q8_k[0].d > 0.0);
        assert_eq!(q8_k[0].qs[3], 0);
        assert_eq!(q8_k[0].qs[16 + 9], 0);
        assert!(q8_k[0].qs.iter().any(|&q| q != 0));
        let mut scalar_block_k = BlockQ8K::ZERO;
        quantize_block_q8_k_scalar(&x768[0..256], &mut scalar_block_k);
        assert_eq!(q8_k[0], scalar_block_k);
        assert!(q8_k[1].d > 0.0);
        assert_eq!(q8_k[1].qs[5], 0);
        assert_eq!(q8_k[1].qs[37], 0);
        assert_eq!(q8_k[2], BlockQ8K::ZERO);
        for blk in &q8_k {
            for sb in 0..16 {
                let expected_bsum: i16 = blk.qs[sb * 16..(sb + 1) * 16]
                    .iter()
                    .map(|&q| i16::from(q))
                    .sum();
                assert_eq!(blk.bsums[sb], expected_bsum);
            }
        }
    }

    #[cfg(test)]
    fn test_q8_0_quantized_input(cols: usize, seed: usize) -> (Vec<BlockQ8_0>, Vec<f32>) {
        let blocks_per_row = cols / Q8_0_BLOCK_ELEMENTS;
        let x = test_f32_row(cols, seed);
        let mut x_blocks = vec![BlockQ8_0::ZERO; blocks_per_row];
        quantize_row_q8_0(&x, &mut x_blocks).expect("quantize input");
        let mut x_q8_dequant = Vec::with_capacity(cols);
        for xb in &x_blocks {
            x_q8_dequant.extend_from_slice(&make_q8_0_input_f32(xb));
        }
        (x_blocks, x_q8_dequant)
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "bounded modular test values fit in u8/u32"
    )]
    fn test_q4_0_q5_0_x_q8_0_block_and_4row_gemv_tails() {
        let (rows, blocks_per_row) = (5_usize, 2_usize);
        let cols = blocks_per_row * Q8_0_BLOCK_ELEMENTS;
        let shape = [cols, rows];
        let (x_blocks, x_q8_dequant) = test_q8_0_quantized_input(cols, 3);

        // Q4_0
        let mut w4 = vec![0_u8; rows * blocks_per_row * Q4_0_BLOCK_BYTES];
        let mut ref4 = vec![0.0_f32; rows];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * Q4_0_BLOCK_BYTES;
                w4[off..off + 2].copy_from_slice(&0x3400_u16.to_le_bytes()); // 0.25
                for j in 0..16 {
                    let lo = ((r * 3 + b * 5 + j) % 16) as u8;
                    let hi = ((r * 7 + b * 2 + j + 1) % 16) as u8;
                    w4[off + 2 + j] = (hi << 4) | lo;
                }
                let blk: &[u8; Q4_0_BLOCK_BYTES] = w4[off..off + Q4_0_BLOCK_BYTES]
                    .try_into()
                    .expect("q4_0 blk");
                let mut dq = [0.0_f32; 32];
                dequantize_q4_0_block(blk, &mut dq);
                ref4[r] += dq
                    .iter()
                    .zip(&x_q8_dequant[b * 32..(b + 1) * 32])
                    .map(|(&a, &c)| a * c)
                    .sum::<f32>();
            }
            let row_slice = &w4[r * blocks_per_row * Q4_0_BLOCK_BYTES
                ..(r + 1) * blocks_per_row * Q4_0_BLOCK_BYTES];
            let d1 = vec_dot_q4_0_q8_0(row_slice, &x_blocks).expect("vec_dot_q4_0_q8_0");
            assert!((d1 - ref4[r]).abs() < 1e-3);
        }
        let view4 =
            TensorView::from_bytes("w4", QuantType::Q4_0, &shape, 0, &w4).expect("q4_0 view");
        let mut out4 = vec![0.0_f32; rows];
        let mut out4_4x = vec![0.0_f32; rows];
        gemv_q4_0_q8_0(&mut out4, &view4, &x_blocks).expect("gemv_q4_0_q8_0");
        gemv_q4_0_q8_0_4x(&mut out4_4x, &view4, &x_blocks).expect("gemv_q4_0_q8_0_4x");
        assert_eq!(out4, out4_4x);
        for r in 0..rows {
            assert!((out4[r] - ref4[r]).abs() < 1e-3);
        }

        // Q5_0
        let mut w5 = vec![0_u8; rows * blocks_per_row * Q5_0_BLOCK_BYTES];
        let mut ref5 = vec![0.0_f32; rows];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * Q5_0_BLOCK_BYTES;
                w5[off..off + 2].copy_from_slice(&0x3400_u16.to_le_bytes());
                w5[off + 2..off + 6]
                    .copy_from_slice(&(0xA55A_0F01_u32.wrapping_add((r + b) as u32)).to_le_bytes());
                for j in 0..16 {
                    let lo = ((r * 5 + j) % 16) as u8;
                    let hi = ((b * 3 + j + 2) % 16) as u8;
                    w5[off + 6 + j] = (hi << 4) | lo;
                }
                let blk: &[u8; Q5_0_BLOCK_BYTES] = w5[off..off + Q5_0_BLOCK_BYTES]
                    .try_into()
                    .expect("q5_0 blk");
                let mut dq = [0.0_f32; 32];
                dequantize_q5_0_block(blk, &mut dq);
                ref5[r] += dq
                    .iter()
                    .zip(&x_q8_dequant[b * 32..(b + 1) * 32])
                    .map(|(&a, &c)| a * c)
                    .sum::<f32>();
            }
            let row_slice = &w5[r * blocks_per_row * Q5_0_BLOCK_BYTES
                ..(r + 1) * blocks_per_row * Q5_0_BLOCK_BYTES];
            let d1 = vec_dot_q5_0_q8_0_blocks(row_slice, &x_blocks).expect("q5_0_q8_0_blocks");
            assert!((d1 - ref5[r]).abs() < 1e-3);
        }
        let view5 =
            TensorView::from_bytes("w5", QuantType::Q5_0, &shape, 0, &w5).expect("q5_0 view");
        let mut out5 = vec![0.0_f32; rows];
        gemv_q5_0_q8_0(&mut out5, &view5, &x_blocks).expect("gemv_q5_0_q8_0");
        for r in 0..rows {
            assert!((out5[r] - ref5[r]).abs() < 1e-3);
        }
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "bounded modular test values fit in i32"
    )]
    fn test_q8_0_x_q8_0_block_and_gemv_tails() {
        let (rows, blocks_per_row) = (5_usize, 2_usize);
        let cols = blocks_per_row * Q8_0_BLOCK_ELEMENTS;
        let shape = [cols, rows];
        let (x_blocks, x_q8_dequant) = test_q8_0_quantized_input(cols, 3);

        let mut w8 = vec![0_u8; rows * blocks_per_row * Q8_0_BLOCK_BYTES];
        let mut ref8 = vec![0.0_f32; rows];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let off = (r * blocks_per_row + b) * Q8_0_BLOCK_BYTES;
                w8[off..off + 2].copy_from_slice(&0x3000_u16.to_le_bytes()); // 0.125
                for j in 0..32 {
                    let q = i8::try_from((j as i32 * 3 + r as i32 * 7 + b as i32) % 31 - 15)
                        .unwrap_or(0);
                    w8[off + 2 + j] = q.to_ne_bytes()[0];
                }
                let blk: &[u8; Q8_0_BLOCK_BYTES] = w8[off..off + Q8_0_BLOCK_BYTES]
                    .try_into()
                    .expect("q8_0 blk");
                let mut dq = [0.0_f32; 32];
                dequantize_q8_0_block(blk, &mut dq);
                ref8[r] += dq
                    .iter()
                    .zip(&x_q8_dequant[b * 32..(b + 1) * 32])
                    .map(|(&a, &c)| a * c)
                    .sum::<f32>();
            }
            let row_slice = &w8[r * blocks_per_row * Q8_0_BLOCK_BYTES
                ..(r + 1) * blocks_per_row * Q8_0_BLOCK_BYTES];
            let d1 = vec_dot_q8_0_q8_0(row_slice, &x_blocks).expect("vec_dot_q8_0_q8_0");
            assert!((d1 - ref8[r]).abs() < 1e-3);
        }
        let view8 =
            TensorView::from_bytes("w8", QuantType::Q8_0, &shape, 0, &w8).expect("q8_0 view");
        let mut out8 = vec![0.0_f32; rows];
        gemv_q8_0_q8_0(&mut out8, &view8, &x_blocks).expect("gemv_q8_0_q8_0");
        for r in 0..rows {
            assert!((out8[r] - ref8[r]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_q4_k_q5_k_x_q8_k_gemv_tails() {
        let (rows, cols) = (5_usize, 256_usize);
        let shape = [cols, rows];
        let x = test_f32_row(cols, 7);
        let mut x_blocks = [BlockQ8K::ZERO; 1];
        quantize_row_q8_k(&x, &mut x_blocks).expect("quantize q8_k");
        let x_deq = make_q8_k_input_f32(&x_blocks[0]);

        // Q4_K_M
        let mut w4k = vec![0_u8; rows * Q4_K_M_BLOCK_BYTES];
        let mut r4k = vec![0.0_f32; rows];
        for r in 0..rows {
            let blk = &mut w4k[r * Q4_K_M_BLOCK_BYTES..(r + 1) * Q4_K_M_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&0x3000_u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x2C00_u16.to_le_bytes());
            for (idx, s) in blk[4..16].iter_mut().enumerate() {
                *s = u8::try_from((idx + r * 3 + 1) % 31 + 1).unwrap_or(1);
            }
            for (idx, q) in blk[16..144].iter_mut().enumerate() {
                let lo = u8::try_from((idx + r) % 16).unwrap_or(0);
                let hi = u8::try_from((idx * 3 + r + 2) % 16).unwrap_or(0);
                *q = (hi << 4) | lo;
            }
            let arr: &[u8; Q4_K_M_BLOCK_BYTES] = (&*blk).try_into().expect("q4_k");
            let mut dq = [0.0_f32; 256];
            dequantize_q4_k_m_block(arr, &mut dq);
            r4k[r] = dq.iter().zip(x_deq.iter()).map(|(&a, &b)| a * b).sum();
            let d1 = vec_dot_q4_k_q8_k(blk, &x_blocks).expect("vec_dot_q4_k_q8_k");
            assert!((d1 - r4k[r]).abs() < 1e-2);
        }
        let v4k = TensorView::from_bytes("q4k", QuantType::Q4_K_M, &shape, 0, &w4k).expect("v4k");
        let mut o4k = vec![0.0_f32; rows];
        gemv_q4_k_q8_k(&mut o4k, &v4k, &x_blocks).expect("gemv_q4_k_q8_k");
        for r in 0..rows {
            assert!((o4k[r] - r4k[r]).abs() < 1e-2);
        }

        // Q5_K
        let mut w5k = vec![0_u8; rows * Q5_K_BLOCK_BYTES];
        let mut r5k = vec![0.0_f32; rows];
        for r in 0..rows {
            let blk = &mut w5k[r * Q5_K_BLOCK_BYTES..(r + 1) * Q5_K_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&0x3000_u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x2C00_u16.to_le_bytes());
            for (idx, s) in blk[4..16].iter_mut().enumerate() {
                *s = u8::try_from((idx * 2 + r + 1) % 31 + 1).unwrap_or(1);
            }
            for (idx, h) in blk[16..48].iter_mut().enumerate() {
                *h = u8::try_from((idx * 17 + r * 11) % 256).unwrap_or(0);
            }
            for (idx, q) in blk[48..176].iter_mut().enumerate() {
                let lo = u8::try_from((idx + r * 3) % 16).unwrap_or(0);
                let hi = u8::try_from((idx * 5 + r) % 16).unwrap_or(0);
                *q = (hi << 4) | lo;
            }
            let arr: &[u8; Q5_K_BLOCK_BYTES] = (&*blk).try_into().expect("q5_k");
            let mut dq = [0.0_f32; 256];
            dequantize_q5_k_block(arr, &mut dq);
            r5k[r] = dq.iter().zip(x_deq.iter()).map(|(&a, &b)| a * b).sum();
        }
        let v5k = TensorView::from_bytes("q5k", QuantType::Q5_K, &shape, 0, &w5k).expect("v5k");
        let mut o5k = vec![0.0_f32; rows];
        gemv_q5_k_q8_k(&mut o5k, &v5k, &x_blocks).expect("gemv_q5_k_q8_k");
        for r in 0..rows {
            assert!((o5k[r] - r5k[r]).abs() < 1e-2);
        }
    }

    #[test]
    fn test_q6_k_tq1_tq2_x_q8_k_gemv_tails() {
        let (rows, cols) = (5_usize, 256_usize);
        let shape = [cols, rows];
        let x = test_f32_row(cols, 7);
        let mut x_blocks = [BlockQ8K::ZERO; 1];
        quantize_row_q8_k(&x, &mut x_blocks).expect("quantize q8_k");
        let x_deq = make_q8_k_input_f32(&x_blocks[0]);

        // Q6_K
        let mut w6k = vec![0_u8; rows * Q6_K_BLOCK_BYTES];
        let mut r6k = vec![0.0_f32; rows];
        for r in 0..rows {
            let blk = &mut w6k[r * Q6_K_BLOCK_BYTES..(r + 1) * Q6_K_BLOCK_BYTES];
            blk[208..210].copy_from_slice(&0x3000_u16.to_le_bytes());
            for (idx, q) in blk[0..192].iter_mut().enumerate() {
                *q = u8::try_from((idx * 29 + r * 7) % 256).unwrap_or(0);
            }
            for (idx, sc) in blk[192..208].iter_mut().enumerate() {
                let s =
                    i8::try_from(i32::try_from((idx + r * 3) % 15).unwrap_or(0) - 7).unwrap_or(1);
                *sc = s.to_ne_bytes()[0];
            }
            let arr: &[u8; Q6_K_BLOCK_BYTES] = (&*blk).try_into().expect("q6_k");
            let mut dq = [0.0_f32; 256];
            dequantize_q6_k_block(arr, &mut dq);
            r6k[r] = dq.iter().zip(x_deq.iter()).map(|(&a, &b)| a * b).sum();
        }
        let v6k = TensorView::from_bytes("q6k", QuantType::Q6_K, &shape, 0, &w6k).expect("v6k");
        let mut o6k = vec![0.0_f32; rows];
        gemv_q6_k_q8_k(&mut o6k, &v6k, &x_blocks).expect("gemv_q6_k_q8_k");
        for r in 0..rows {
            assert!((o6k[r] - r6k[r]).abs() < 1e-2);
        }

        // TQ1_0 & TQ2_0
        let mut wt1 = vec![0_u8; rows * TQ1_0_BLOCK_BYTES];
        let mut wt2 = vec![0_u8; rows * TQ2_0_BLOCK_BYTES];
        for r in 0..rows {
            let b1 = &mut wt1[r * TQ1_0_BLOCK_BYTES..(r + 1) * TQ1_0_BLOCK_BYTES];
            for (idx, q) in b1[..52].iter_mut().enumerate() {
                *q = u8::try_from((idx * 19 + r * 23) % 256).unwrap_or(0);
            }
            b1[52..54].copy_from_slice(&0x3400_u16.to_le_bytes());
            let b2 = &mut wt2[r * TQ2_0_BLOCK_BYTES..(r + 1) * TQ2_0_BLOCK_BYTES];
            for (idx, q) in b2[..64].iter_mut().enumerate() {
                *q = u8::try_from((idx * 13 + r * 31) % 256).unwrap_or(0);
            }
            b2[64..66].copy_from_slice(&0x3400_u16.to_le_bytes());
        }
        let vt1 = TensorView::from_bytes("tq1", QuantType::TQ1_0, &shape, 0, &wt1).expect("vt1");
        let vt2 = TensorView::from_bytes("tq2", QuantType::TQ2_0, &shape, 0, &wt2).expect("vt2");
        let mut ot1 = vec![0.0_f32; rows];
        let mut ot2 = vec![0.0_f32; rows];
        gemv_tq1_0_q8_k(&mut ot1, &vt1, &x_blocks).expect("gemv_tq1_0_q8_k");
        gemv_tq2_0_q8_k(&mut ot2, &vt2, &x_blocks).expect("gemv_tq2_0_q8_k");
        for r in 0..rows {
            let s1 = vec_dot_tq1_0_q8_k(
                &wt1[r * TQ1_0_BLOCK_BYTES..(r + 1) * TQ1_0_BLOCK_BYTES],
                &x_blocks,
            )
            .expect("s1");
            let s2 = vec_dot_tq2_0_q8_k(
                &wt2[r * TQ2_0_BLOCK_BYTES..(r + 1) * TQ2_0_BLOCK_BYTES],
                &x_blocks,
            )
            .expect("s2");
            assert!((ot1[r] - s1).abs() < 1e-4);
            assert!((ot2[r] - s2).abs() < 1e-4);
        }
    }

    #[test]
    fn test_quantize_row_q8_scratch_and_scope_parity_and_errors() {
        let mut x0 = test_f32_row(64, 5);
        x0[5] = f32::NAN;
        x0[33] = f32::INFINITY;
        let mut expected_0 = [BlockQ8_0::ZERO; 2];
        quantize_row_q8_0(&x0, &mut expected_0).expect("ref q8_0");

        let mut xk = test_f32_row(256, 3);
        xk[7] = f32::NEG_INFINITY;
        let mut expected_k = [BlockQ8K::ZERO; 1];
        quantize_row_q8_k(&xk, &mut expected_k).expect("ref q8_k");

        let mut ws = ScratchWorkspace::new(2048).expect("workspace");
        {
            let scope = ws.scope();
            let scoped_0 = quantize_row_q8_0_in_scope(&x0, &scope).expect("q8_0 in scope");
            let scoped_k = quantize_row_q8_k_in_scope(&xk, &scope).expect("q8_k in scope");
            assert_eq!(scoped_0, &expected_0);
            assert_eq!(scoped_k, &expected_k);
        }

        // Reuse workspace after scope drop & reset via in_scratch helpers.
        ws.reset();
        let scratch_0 = quantize_row_q8_0_in_scratch(&x0, &mut ws).expect("q8_0 in scratch");
        assert_eq!(scratch_0, &expected_0);
        ws.reset();
        let scratch_k = quantize_row_q8_k_in_scratch(&xk, &mut ws).expect("q8_k in scratch");
        assert_eq!(scratch_k, &expected_k);

        // Validation failures leave cursor intact and fail closed.
        ws.reset();
        assert!(matches!(
            quantize_row_q8_0_in_scratch(&[], &mut ws),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            quantize_row_q8_0_in_scratch(&[1.0; 31], &mut ws),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            quantize_row_q8_k_in_scratch(&[1.0; 128], &mut ws),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert_eq!(ws.used_bytes(), 0);

        let mut tiny = ScratchWorkspace::new(16).expect("tiny workspace");
        assert!(matches!(
            quantize_row_q8_0_in_scratch(&x0, &mut tiny),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn test_wave1_quantized_input_reuse() {
        let cols = 256_usize;
        let mut x = vec![0.0_f32; cols];
        let mut blk32 = [0.0_f32; 32];
        for (i, slot) in blk32.iter_mut().enumerate() {
            let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            *slot = sign * (0.5_f32 + f32::from(u8::try_from(i % 17).unwrap_or(0)));
        }
        for chunk in x.chunks_exact_mut(32) {
            chunk.copy_from_slice(&blk32);
        }

        let mut q8k_buf = QuantizedInputQ8K::with_capacity_elements(cols);
        assert!(q8k_buf.is_empty());
        let ptr_before = q8k_buf.quantize(&x).expect("q8k quantize").as_ptr();
        assert_eq!(q8k_buf.len_elements(), cols);
        assert_eq!(q8k_buf.num_blocks(), 1);
        let ptr_after = q8k_buf.quantize(&x).expect("q8k reuse").as_ptr();
        assert_eq!(
            ptr_before, ptr_after,
            "QuantizedInputQ8K reallocated in steady state"
        );

        let mut q8_0_buf = QuantizedInputQ8_0::with_capacity_elements(cols);
        let q8_0_ptr_first = q8_0_buf.quantize(&x).expect("q8_0 quantize").as_ptr();
        assert_eq!(q8_0_buf.len_elements(), cols);
        assert_eq!(q8_0_buf.num_blocks(), 8);
        let q8_0_ptr_second = q8_0_buf.quantize(&x).expect("q8_0 reuse").as_ptr();
        assert_eq!(
            q8_0_ptr_first, q8_0_ptr_second,
            "QuantizedInputQ8_0 reallocated in steady state"
        );

        let mut ref_q8k = vec![BlockQ8K::ZERO; 1];
        quantize_row_q8_k(&x, &mut ref_q8k).expect("ref q8k");
        assert_eq!(q8k_buf.as_blocks(), &ref_q8k);
        let mut ref_q8_0 = vec![BlockQ8_0::ZERO; 8];
        quantize_row_q8_0_f32(&x, &mut ref_q8_0).expect("ref q8_0");
        assert_eq!(q8_0_buf.as_blocks(), &ref_q8_0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "validates all 9 matvec_prequant_* entrypoints together"
    )]
    fn test_wave1_matvec_prequant_all() {
        let cols = 256_usize;
        let rows = 5_usize;
        let mut x = vec![0.0_f32; cols];
        for (i, slot) in x.iter_mut().enumerate() {
            let sign = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            *slot = sign * (0.5_f32 + f32::from(u8::try_from(i % 17).unwrap_or(0)));
        }
        let q8k_buf = QuantizedInputQ8K::from_f32(&x).expect("q8k");
        let q8_0_buf = QuantizedInputQ8_0::from_f32(&x).expect("q8_0");

        // Build small deterministic weight tensors across all 9 prequant formats and verify parity.
        let mut raw_q4k = vec![0_u8; rows * Q4_K_M_BLOCK_BYTES];
        let mut raw_q5k = vec![0_u8; rows * Q5_K_BLOCK_BYTES];
        let mut raw_q6k = vec![0_u8; rows * Q6_K_BLOCK_BYTES];
        let mut raw_tq1 = vec![0_u8; rows * TQ1_0_BLOCK_BYTES];
        let mut raw_tq2 = vec![0_u8; rows * TQ2_0_BLOCK_BYTES];
        let mut raw_q4_0 = vec![0_u8; rows * 8 * Q4_0_BLOCK_BYTES];
        let mut raw_q5_0 = vec![0_u8; rows * 8 * Q5_0_BLOCK_BYTES];
        let mut raw_q8_0 = vec![0_u8; rows * 8 * Q8_0_BLOCK_BYTES];
        let mut raw_i2s = vec![0_u8; rows * 2 * I2_S_BLOCK_BYTES + 32];

        for row in 0..rows {
            let d16 = (0x3400_u16 + u16::try_from(row * 16).unwrap_or(0)).to_le_bytes();
            let q4k_b = &mut raw_q4k[row * Q4_K_M_BLOCK_BYTES..(row + 1) * Q4_K_M_BLOCK_BYTES];
            q4k_b[0..2].copy_from_slice(&d16);
            q4k_b[4..16].fill(0x11);
            q4k_b[16..144].fill(u8::try_from((row * 29 + 3) % 251).unwrap_or(0));

            let q5k_b = &mut raw_q5k[row * Q5_K_BLOCK_BYTES..(row + 1) * Q5_K_BLOCK_BYTES];
            q5k_b[0..2].copy_from_slice(&d16);
            q5k_b[4..16].fill(0x12);
            q5k_b[48..176].fill(u8::try_from((row * 19 + 5) % 251).unwrap_or(0));

            let q6k_b = &mut raw_q6k[row * Q6_K_BLOCK_BYTES..(row + 1) * Q6_K_BLOCK_BYTES];
            q6k_b[208..210].copy_from_slice(&d16);
            q6k_b[192..208].fill(3);
            q6k_b[0..128].fill(u8::try_from((row * 13 + 7) % 251).unwrap_or(0));

            let tq1_b = &mut raw_tq1[row * TQ1_0_BLOCK_BYTES..(row + 1) * TQ1_0_BLOCK_BYTES];
            tq1_b[..52].fill(u8::try_from((row * 37 + 11) % 256).unwrap_or(0));
            tq1_b[52..54].copy_from_slice(&d16);

            let tq2_b = &mut raw_tq2[row * TQ2_0_BLOCK_BYTES..(row + 1) * TQ2_0_BLOCK_BYTES];
            tq2_b[..64].fill(u8::try_from((row * 41 + 9) % 255).unwrap_or(0));
            tq2_b[64..66].copy_from_slice(&d16);

            for b in 0..8 {
                let idx = row * 8 + b;
                let off4 = idx * Q4_0_BLOCK_BYTES;
                raw_q4_0[off4..off4 + 2].copy_from_slice(&d16);
                raw_q4_0[off4 + 2..off4 + 18].fill(u8::try_from((idx * 17 + 1) % 255).unwrap_or(0));

                let off5 = idx * Q5_0_BLOCK_BYTES;
                raw_q5_0[off5..off5 + 2].copy_from_slice(&d16);
                raw_q5_0[off5 + 6..off5 + 22].fill(u8::try_from((idx * 23 + 3) % 255).unwrap_or(0));

                let off8 = idx * Q8_0_BLOCK_BYTES;
                raw_q8_0[off8..off8 + 2].copy_from_slice(&d16);
                raw_q8_0[off8 + 2..off8 + 34].fill(u8::try_from((idx * 7 + 2) % 120).unwrap_or(1));
            }
            for b in 0..2 {
                let off_i2 = (row * 2 + b) * I2_S_BLOCK_BYTES;
                raw_i2s[off_i2..off_i2 + I2_S_BLOCK_BYTES]
                    .fill(u8::try_from((row * 31 + b * 17) % 255).unwrap_or(0));
            }
        }
        let trailer_start = rows * 2 * I2_S_BLOCK_BYTES;
        raw_i2s[trailer_start..trailer_start + 4].copy_from_slice(&0.5_f32.to_le_bytes());

        let mut out_a = vec![0.0_f32; rows];
        let mut out_b = vec![0.0_f32; rows];
        let shape = [rows, cols];

        let tv_q4k = TensorView::from_bytes("q4k", QuantType::Q4_K_M, &shape, 0, &raw_q4k).unwrap();
        matvec_prequant_q4_k(&mut out_a, &tv_q4k, &q8k_buf).unwrap();
        gemv_q4_k_q8_k(&mut out_b, &tv_q4k, q8k_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_q5k = TensorView::from_bytes("q5k", QuantType::Q5_K, &shape, 0, &raw_q5k).unwrap();
        matvec_prequant_q5_k(&mut out_a, &tv_q5k, &q8k_buf).unwrap();
        gemv_q5_k_q8_k(&mut out_b, &tv_q5k, q8k_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_q6k = TensorView::from_bytes("q6k", QuantType::Q6_K, &shape, 0, &raw_q6k).unwrap();
        matvec_prequant_q6_k(&mut out_a, &tv_q6k, &q8k_buf).unwrap();
        gemv_q6_k_q8_k(&mut out_b, &tv_q6k, q8k_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_tq1 = TensorView::from_bytes("tq1", QuantType::TQ1_0, &shape, 0, &raw_tq1).unwrap();
        matvec_prequant_tq1_0(&mut out_a, &tv_tq1, &q8k_buf).unwrap();
        gemv_tq1_0_q8_k(&mut out_b, &tv_tq1, q8k_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_tq2 = TensorView::from_bytes("tq2", QuantType::TQ2_0, &shape, 0, &raw_tq2).unwrap();
        matvec_prequant_tq2_0(&mut out_a, &tv_tq2, &q8k_buf).unwrap();
        gemv_tq2_0_q8_k(&mut out_b, &tv_tq2, q8k_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_q4_0 =
            TensorView::from_bytes("q4_0", QuantType::Q4_0, &shape, 0, &raw_q4_0).unwrap();
        matvec_prequant_q4_0(&mut out_a, &tv_q4_0, &q8_0_buf).unwrap();
        gemv_q4_0_q8_0(&mut out_b, &tv_q4_0, q8_0_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_q5_0 =
            TensorView::from_bytes("q5_0", QuantType::Q5_0, &shape, 0, &raw_q5_0).unwrap();
        matvec_prequant_q5_0(&mut out_a, &tv_q5_0, &q8_0_buf).unwrap();
        gemv_q5_0_q8_0(&mut out_b, &tv_q5_0, q8_0_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_q8_0 =
            TensorView::from_bytes("q8_0", QuantType::Q8_0, &shape, 0, &raw_q8_0).unwrap();
        matvec_prequant_q8_0(&mut out_a, &tv_q8_0, &q8_0_buf).unwrap();
        gemv_q8_0_q8_0(&mut out_b, &tv_q8_0, q8_0_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let tv_i2s = TensorView::from_bytes("i2s", QuantType::I2_S, &shape, 0, &raw_i2s).unwrap();
        matvec_prequant_i2_s(&mut out_a, &tv_i2s, &q8_0_buf).unwrap();
        gemv_i2_s_q8_0(&mut out_b, &tv_i2s, q8_0_buf.blocks()).unwrap();
        assert_eq!(out_a, out_b);

        let mut x_q8_f32 = Vec::with_capacity(cols);
        for blk in q8_0_buf.blocks() {
            for &q in &blk.qs {
                x_q8_f32.push(f32::from(q) * blk.d);
            }
        }
        crate::quant::vec_dot_i2_s(&mut out_b, &tv_i2s, &x_q8_f32).unwrap();
        for (&got, &fp_ref) in out_a.iter().zip(&out_b) {
            assert!(
                (got - fp_ref).abs() <= 1e-4,
                "matvec_prequant_i2_s got={got} vs exact q8 grid vec_dot_i2_s={fp_ref}"
            );
        }
    }

    #[test]
    fn test_gemv_q2k_q3k_q4_1_q5_1_iq4_nl_parity() {
        let rows = 5_usize;
        let cols = 512_usize;
        let x = test_f32_row(cols, 11);
        let q8k_buf = QuantizedInputQ8K::from_f32(&x).unwrap();
        let q8_0_buf = QuantizedInputQ8_0::from_f32(&x).unwrap();
        let d16 = 0x3C00_u16.to_le_bytes();

        let make_blocks = |blk_bytes: usize, has_min: bool| -> Vec<u8> {
            let nb = rows * (cols / if blk_bytes >= 84 { 256 } else { 32 });
            let mut raw = vec![0x2A_u8; nb * blk_bytes];
            for b in 0..nb {
                let off = b * blk_bytes;
                if blk_bytes == Q2_K_BLOCK_BYTES {
                    raw[off + 80..off + 82].copy_from_slice(&d16);
                    raw[off + 82..off + 84].copy_from_slice(&0x3400_u16.to_le_bytes());
                } else if blk_bytes == Q3_K_BLOCK_BYTES {
                    raw[off + 108..off + 110].copy_from_slice(&d16);
                } else {
                    raw[off..off + 2].copy_from_slice(&d16);
                    if has_min {
                        raw[off + 2..off + 4].copy_from_slice(&0xB400_u16.to_le_bytes());
                    }
                }
            }
            raw
        };

        let mut x_q8k_f32 = Vec::with_capacity(cols);
        for blk in q8k_buf.blocks() {
            for &q in &blk.qs {
                x_q8k_f32.push(blk.d * f32::from(q));
            }
        }
        let mut x_q8_0_f32 = Vec::with_capacity(cols);
        for blk in q8_0_buf.blocks() {
            for &q in &blk.qs {
                x_q8_0_f32.push(blk.d * f32::from(q));
            }
        }
        let check_parity = |name: &str, got: &[f32], ref_grid: &[f32], ref_v: &[f32]| {
            for (a, b) in got.iter().zip(ref_grid) {
                assert!(
                    (a - b).abs() <= b.abs().max(1.0) * 1e-4,
                    "{name} grid {a} vs {b}"
                );
            }
            let (mut d, mut na, mut nb) = (0.0_f32, 0.0_f32, 0.0_f32);
            for (&a, &b) in got.iter().zip(ref_v) {
                d += a * b;
                na += a * a;
                nb += b * b;
            }
            let similarity = d / (na.sqrt() * nb.sqrt()).max(1e-12);
            assert!(
                similarity > 0.999,
                "{name} cosine similarity {similarity} <= 0.999"
            );
        };

        let shape = [cols, rows];
        let mut out_q8 = vec![0.0_f32; rows];
        let mut out_ref_grid = vec![0.0_f32; rows];
        let mut out_ref = vec![0.0_f32; rows];

        let r_q2 = make_blocks(Q2_K_BLOCK_BYTES, false);
        let v_q2 = TensorView::from_bytes("q2", QuantType::Q2_K, &shape, 0, &r_q2).unwrap();
        matvec_prequant_q2_k(&mut out_q8, &v_q2, &q8k_buf).unwrap();
        crate::quant::vec_dot_q2_k(&mut out_ref_grid, &v_q2, &x_q8k_f32).unwrap();
        crate::quant::vec_dot_q2_k(&mut out_ref, &v_q2, &x).unwrap();
        check_parity("Q2_K", &out_q8, &out_ref_grid, &out_ref);

        let r_q3 = make_blocks(Q3_K_BLOCK_BYTES, false);
        let v_q3 = TensorView::from_bytes("q3", QuantType::Q3_K, &shape, 0, &r_q3).unwrap();
        matvec_prequant_q3_k(&mut out_q8, &v_q3, &q8k_buf).unwrap();
        crate::quant::vec_dot_q3_k(&mut out_ref_grid, &v_q3, &x_q8k_f32).unwrap();
        crate::quant::vec_dot_q3_k(&mut out_ref, &v_q3, &x).unwrap();
        check_parity("Q3_K", &out_q8, &out_ref_grid, &out_ref);

        let r_q41 = make_blocks(Q4_1_BLOCK_BYTES, true);
        let v_q41 = TensorView::from_bytes("q4_1", QuantType::Q4_1, &shape, 0, &r_q41).unwrap();
        matvec_prequant_q4_1(&mut out_q8, &v_q41, &q8_0_buf).unwrap();
        crate::quant::vec_dot_q4_1(&mut out_ref_grid, &v_q41, &x_q8_0_f32).unwrap();
        crate::quant::vec_dot_q4_1(&mut out_ref, &v_q41, &x).unwrap();
        check_parity("Q4_1", &out_q8, &out_ref_grid, &out_ref);

        let r_q51 = make_blocks(Q5_1_BLOCK_BYTES, true);
        let v_q51 = TensorView::from_bytes("q5_1", QuantType::Q5_1, &shape, 0, &r_q51).unwrap();
        matvec_prequant_q5_1(&mut out_q8, &v_q51, &q8_0_buf).unwrap();
        crate::quant::vec_dot_q5_1(&mut out_ref_grid, &v_q51, &x_q8_0_f32).unwrap();
        crate::quant::vec_dot_q5_1(&mut out_ref, &v_q51, &x).unwrap();
        check_parity("Q5_1", &out_q8, &out_ref_grid, &out_ref);

        let r_iq4nl = make_blocks(IQ4_NL_BLOCK_BYTES, false);
        let v_iq4nl =
            TensorView::from_bytes("iq4nl", QuantType::IQ4_NL, &shape, 0, &r_iq4nl).unwrap();
        matvec_prequant_iq4_nl(&mut out_q8, &v_iq4nl, &q8_0_buf).unwrap();
        crate::quant::vec_dot_iq4_nl(&mut out_ref_grid, &v_iq4nl, &x_q8_0_f32).unwrap();
        crate::quant::vec_dot_iq4_nl(&mut out_ref, &v_iq4nl, &x).unwrap();
        check_parity("IQ4_NL", &out_q8, &out_ref_grid, &out_ref);
    }
}

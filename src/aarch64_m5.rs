//! Native `ARMv9.2-A` and Apple M5 / M5 Pro / M5 Max / M5 Ultra compute kernels (`aarch64`).
//!
//! Provides zero-external-dependency SIMD and matrix acceleration behind existing
//! `jero-kernels-rvv` dispatch points:
//! - Runtime capability discovery (`NEON`, `FEAT_DotProd`, `FEAT_I8MM`, `FEAT_FP16`, `FEAT_BF16`,
//!   `FEAT_SME`, `FEAT_SME2`, `FEAT_SME2p1`, `SVL` via `rdsvl`, and macOS `Accelerate.framework`).
//! - Vectorized `NEON` `f32`/`f16`/`bf16` dot products, `RMSNorm`, unit-offset `RMSNorm`,
//!   `argmax`, `SwiGLU`, `ReLU^2`, and round-half-away-from-zero (`FCVTAS`) `Q8` quantizers.
//! - `FEAT_DotProd` (`SDOT` / `vdotq_s32`) 1-row and 4-row GEMV kernels for `Q8_0`, `Q4_0`,
//!   `Q4_K_M`, `Q5_K`, and `Q6_K`.
//! - `FEAT_I8MM` (`SMMLA`) `8x8x16` integer tile kernel matching [`crate::ime::tile_dot_scalar_rows`]
//!   bit-for-bit across repacked `8x16` weight tiles.
//! - macOS `Accelerate.framework` `cblas_sgemm` dispatch targeting Apple M5 512-bit `SME2`
//!   outer-product matrix units for batched dense prefill (`m >= 2`).

#[cfg(all(target_arch = "aarch64", not(miri)))]
use core::arch::aarch64::{
    float32x4_t, int8x16_t, int32x4_t, uint16x4_t, uint16x8_t, uint32x4_t, vabsq_f32, vaddq_f32,
    vaddq_s32, vaddvq_f32, vaddvq_s32, vandq_u8, vandq_u32, vbslq_f32, vcgeq_f32, vcleq_f32,
    vcltq_f32, vcombine_s8, vcvtaq_s32_f32, vdupq_n_f32, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8,
    vdupq_n_u32, vfmaq_f32, vget_high_u16, vget_low_u16, vld1_u8, vld1q_f32, vld1q_s8, vld1q_u8,
    vmaxq_f32, vmaxvq_f32, vminq_f32, vmlal_s8, vmovn_s16, vmovn_s32, vmulq_f32, vmulq_n_f32,
    vnegq_f32, vorrq_u8, vpaddlq_s16, vreinterpret_u16_u8, vreinterpretq_f32_u32,
    vreinterpretq_s8_s64, vreinterpretq_s64_s8, vreinterpretq_u16_u8, vshll_n_u16, vshlq_n_u8,
    vshrq_n_u8, vshrq_n_u32, vst1q_f32, vst1q_s8, vst1q_s32, vsubq_s8, vzip1q_s64, vzip2q_s64,
};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use std::sync::OnceLock;

#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::ime::{TILE_BYTES, TILE_C, TILE_K, TILE_M, TILE_N};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::quant::{
    Q4_0_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, f16_to_f32_finite_fast,
};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::quant_q8::{BlockQ8_0, BlockQ8K, unpack_q4_q5_k_scales_mins};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::{Q4_K_M_BLOCK_BYTES, bf16_to_f32_finite, f16_to_f32_finite};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use jero_core::K3Error;

/// Discovered `ARMv9.2-A` and Apple M5 matrix ISA capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct Aarch64IsaCapabilities {
    /// ARM `AdvSIMD` / `NEON` 128-bit vector extension.
    pub neon: bool,
    /// `FEAT_DotProd` (`SDOT` / `vdotq_s32`).
    pub dotprod: bool,
    /// `FEAT_I8MM` (`SMMLA` `2x8 x 8x2 -> 2x2` `i32` matrix multiply).
    pub i8mm: bool,
    /// `FEAT_FP16` native IEEE half-precision arithmetic/conversion.
    pub fp16: bool,
    /// `FEAT_BF16` brain floating-point extension.
    pub bf16: bool,
    /// `FEAT_SME` Scalable Matrix Extension.
    pub sme: bool,
    /// `FEAT_SME2` Scalable Matrix Extension 2.
    pub sme2: bool,
    /// `FEAT_SME2p1` Scalable Matrix Extension 2.1.
    pub sme2p1: bool,
    /// `SME_F32F32` FP32 outer-product tile capability.
    pub sme_f32f32: bool,
    /// `SME_I8I32` INT8-to-INT32 outer-product tile capability.
    pub sme_i8i32: bool,
    /// macOS `Accelerate.framework` `cblas_sgemm` availability (dispatches onto SME2 hardware).
    pub accelerate_blas: bool,
    /// Runtime streaming vector length (`SVL`) in bytes (`64` on Apple M5/Pro/Max/Ultra), or `0` if absent.
    pub sme_svl_bytes: usize,
}

impl Aarch64IsaCapabilities {
    /// Baseline empty capability set for non-`aarch64` or Miri builds.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            neon: false,
            dotprod: false,
            i8mm: false,
            fp16: false,
            bf16: false,
            sme: false,
            sme2: false,
            sme2p1: false,
            sme_f32f32: false,
            sme_i8i32: false,
            accelerate_blas: false,
            sme_svl_bytes: 0,
        }
    }
}

/// Parses a simulated capability profile string (`"m5"`, `"neon-only"`, `"dotprod"`, `"i8mm"`).
///
/// Used for cross-platform unit testing of ISA fallback selection without Apple M5 hardware.
#[must_use]
pub fn parse_simulated_m5_caps(spec: &str) -> Option<Aarch64IsaCapabilities> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "m5" | "m5-pro" | "m5pro" | "m5_pro" | "m5-max" | "m5max" | "m5_max" | "m5-ultra"
        | "m5ultra" | "m5_ultra" => Some(Aarch64IsaCapabilities {
            neon: true,
            dotprod: true,
            i8mm: true,
            fp16: true,
            bf16: true,
            sme: true,
            sme2: true,
            sme2p1: true,
            sme_f32f32: true,
            sme_i8i32: true,
            accelerate_blas: cfg!(target_os = "macos"),
            sme_svl_bytes: 64,
        }),
        "i8mm" => Some(Aarch64IsaCapabilities {
            neon: true,
            dotprod: true,
            i8mm: true,
            fp16: true,
            bf16: true,
            sme: false,
            sme2: false,
            sme2p1: false,
            sme_f32f32: false,
            sme_i8i32: false,
            accelerate_blas: cfg!(target_os = "macos"),
            sme_svl_bytes: 0,
        }),
        "dotprod" => Some(Aarch64IsaCapabilities {
            neon: true,
            dotprod: true,
            i8mm: false,
            fp16: true,
            bf16: false,
            sme: false,
            sme2: false,
            sme2p1: false,
            sme_f32f32: false,
            sme_i8i32: false,
            accelerate_blas: false,
            sme_svl_bytes: 0,
        }),
        "neon-only" | "neon" => Some(Aarch64IsaCapabilities {
            neon: true,
            dotprod: false,
            i8mm: false,
            fp16: false,
            bf16: false,
            sme: false,
            sme2: false,
            sme2p1: false,
            sme_f32f32: false,
            sme_i8i32: false,
            accelerate_blas: false,
            sme_svl_bytes: 0,
        }),
        _ => None,
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *const core::ffi::c_void,
        newlen: usize,
    ) -> core::ffi::c_int;
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn sysctl_i32(name: &core::ffi::CStr) -> Option<i32> {
    let mut val = 0_i32;
    let mut len = size_of::<i32>();
    // SAFETY: `name` is a valid NUL-terminated C string; `val` and `len` point to writable stack storage.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast::<core::ffi::c_void>(),
            &raw mut len,
            core::ptr::null(),
            0,
        )
    };
    (rc == 0 && len == size_of::<i32>()).then_some(val)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn sysctl_bool(name: &core::ffi::CStr) -> bool {
    sysctl_i32(name).is_some_and(|v| v != 0)
}

/// Executes `rdsvl` to read the hardware streaming vector length (`SVL`) in bytes on SME2 CPUs.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn read_sme2_svl_bytes() -> usize {
    let svl: usize;
    // SAFETY: Caller only invokes this after `hw.optional.arm.FEAT_SME2` reports `1`.
    unsafe {
        core::arch::asm!(
            ".arch armv9.2-a+sme2",
            "rdsvl {svl}, #1",
            svl = out(reg) svl,
            options(nomem, nostack, preserves_flags),
        );
    }
    svl
}

/// Returns the cached runtime [`Aarch64IsaCapabilities`] discovered on the executing host.
#[must_use]
pub fn probe_aarch64_capabilities() -> &'static Aarch64IsaCapabilities {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        static CAPS: OnceLock<Aarch64IsaCapabilities> = OnceLock::new();
        CAPS.get_or_init(|| {
            if let Ok(sim) = std::env::var("JERO_SIMULATE_M5_CAPS")
                && let Some(parsed) = parse_simulated_m5_caps(&sim)
            {
                return parsed;
            }
            detect_host_capabilities()
        })
    }
    #[cfg(any(not(target_arch = "aarch64"), miri))]
    {
        static EMPTY: Aarch64IsaCapabilities = Aarch64IsaCapabilities::empty();
        &EMPTY
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn detect_host_capabilities() -> Aarch64IsaCapabilities {
    #[cfg(target_os = "macos")]
    {
        let sme = sysctl_bool(c"hw.optional.arm.FEAT_SME");
        let sme2 = sysctl_bool(c"hw.optional.arm.FEAT_SME2");
        let sme2p1 = sysctl_bool(c"hw.optional.arm.FEAT_SME2p1");
        let sme_f32f32 = sysctl_bool(c"hw.optional.arm.SME_F32F32");
        let sme_i8i32 = sysctl_bool(c"hw.optional.arm.SME_I8I32");
        let sysctl_svl = sysctl_i32(c"hw.optional.arm.sme_max_svl_b")
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let sme_svl_bytes = if sme2 {
            let live = read_sme2_svl_bytes();
            if live > 0 { live } else { sysctl_svl }
        } else {
            sysctl_svl
        };
        Aarch64IsaCapabilities {
            neon: sysctl_bool(c"hw.optional.arm.AdvSIMD")
                || std::arch::is_aarch64_feature_detected!("neon"),
            dotprod: sysctl_bool(c"hw.optional.arm.FEAT_DotProd")
                || std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: sysctl_bool(c"hw.optional.arm.FEAT_I8MM")
                || std::arch::is_aarch64_feature_detected!("i8mm"),
            fp16: sysctl_bool(c"hw.optional.arm.FEAT_FP16")
                || std::arch::is_aarch64_feature_detected!("fp16"),
            bf16: sysctl_bool(c"hw.optional.arm.FEAT_BF16")
                || std::arch::is_aarch64_feature_detected!("bf16"),
            sme,
            sme2,
            sme2p1,
            sme_f32f32,
            sme_i8i32,
            accelerate_blas: true,
            sme_svl_bytes,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        Aarch64IsaCapabilities {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            fp16: std::arch::is_aarch64_feature_detected!("fp16"),
            bf16: std::arch::is_aarch64_feature_detected!("bf16"),
            sme: false,
            sme2: false,
            sme2p1: false,
            sme_f32f32: false,
            sme_i8i32: false,
            accelerate_blas: false,
            sme_svl_bytes: 0,
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: core::ffi::c_int,
        trans_a: core::ffi::c_int,
        trans_b: core::ffi::c_int,
        m: core::ffi::c_int,
        n: core::ffi::c_int,
        k: core::ffi::c_int,
        alpha: f32,
        a: *const f32,
        lda: core::ffi::c_int,
        b: *const f32,
        ldb: core::ffi::c_int,
        beta: f32,
        c: *mut f32,
        ldc: core::ffi::c_int,
    );
}

/// Executes batched row-major `C[m, n] = A[m, k] * B[n, k]^T` via macOS `Accelerate.framework`
/// `cblas_sgemm` (dispatched onto Apple M5 512-bit `SME2` hardware matrix units).
///
/// Returns `false` (leaving `c` untouched) when dimensions are below the BLAS profitability
/// threshold (`m < 2 || n < 8 || k < 16`), overflow `c_int`, or when any input contains `NaN`/`Inf`
/// so callers preserve exact finite-clamping invariants.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sgemm_nt_accelerate(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_nk: &[f32],
    c: &mut [f32],
) -> bool {
    const CBLAS_ROW_MAJOR: core::ffi::c_int = 101;
    const CBLAS_NO_TRANS: core::ffi::c_int = 111;
    const CBLAS_TRANS: core::ffi::c_int = 112;

    if m < 2 || n < 8 || k < 16 {
        return false;
    }
    if a.len() < m.saturating_mul(k)
        || b_nk.len() < n.saturating_mul(k)
        || c.len() < m.saturating_mul(n)
    {
        return false;
    }
    let (Ok(mi), Ok(ni), Ok(ki)) = (i32::try_from(m), i32::try_from(n), i32::try_from(k)) else {
        return false;
    };
    if !a[..m * k].iter().all(|v| v.is_finite()) || !b_nk[..n * k].iter().all(|v| v.is_finite()) {
        return false;
    }

    // SAFETY: Buffer lengths and `c_int` bounds were verified immediately above; `a`, `b_nk`, and `c`
    // are disjoint contiguous `f32` slices conforming to row-major `CblasNoTrans x CblasTrans`.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            mi,
            ni,
            ki,
            1.0_f32,
            a.as_ptr(),
            ki,
            b_nk.as_ptr(),
            ki,
            0.0_f32,
            c.as_mut_ptr(),
            ni,
        );
    }
    true
}

// ============================================================================
// NEON Dense FP32 / FP16 / BF16 / Activation / Argmax Kernels
// ============================================================================

/// 4x-unrolled `NEON` `f32` dot product (`vfmaq_f32`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_product_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    // SAFETY: `a` and `b` have at least `len` readable `f32` elements; NEON is mandatory on aarch64.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut i = 0_usize;
        while i + 16 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        while i + 4 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        while i < len {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

/// 4-row `NEON` `f32` dot product sharing `x` loads across four weight rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_f32_4row_neon(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], x: &[f32]) -> [f32; 4] {
    let len = x
        .len()
        .min(r0.len())
        .min(r1.len())
        .min(r2.len())
        .min(r3.len());
    if len == 0 {
        return [0.0; 4];
    }
    // SAFETY: All 5 slices have at least `len` readable `f32` elements.
    unsafe {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let px = x.as_ptr();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut i = 0_usize;
        while i + 4 <= len {
            let xv = vld1q_f32(px.add(i));
            a0 = vfmaq_f32(a0, vld1q_f32(p0.add(i)), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(p1.add(i)), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(p2.add(i)), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(p3.add(i)), xv);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < len {
            let xv = *px.add(i);
            out[0] += *p0.add(i) * xv;
            out[1] += *p1.add(i) * xv;
            out[2] += *p2.add(i) * xv;
            out[3] += *p3.add(i) * xv;
            i += 1;
        }
        out
    }
}

/// `NEON`-accelerated `RMSNorm`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if slice lengths mismatch or are empty.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn rmsnorm_neon(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let len = input.len();
    if len == 0 || output.len() != len || weight.len() != len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "rmsnorm".to_owned(),
            offset: 0,
            byte_len: size_of_val(output),
            buffer_len: size_of_val(input),
            reason: format!(
                "dimension mismatch: input={len}, output={}, weight={}",
                output.len(),
                weight.len()
            ),
        });
    }
    let sum_sq = dot_product_f32_neon(input, input);
    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let scale = 1.0_f32 / (mean_sq + eps).sqrt();
    // SAFETY: Equal length `len` verified above for `input`, `weight`, and `output`.
    unsafe {
        let mut i = 0_usize;
        let sv = vdupq_n_f32(scale);
        while i + 4 <= len {
            let xi = vld1q_f32(input.as_ptr().add(i));
            let wi = vld1q_f32(weight.as_ptr().add(i));
            let yi = vmulq_f32(vmulq_f32(xi, sv), wi);
            vst1q_f32(output.as_mut_ptr().add(i), yi);
            i += 4;
        }
        while i < len {
            output[i] = input[i] * scale * weight[i];
            i += 1;
        }
    }
    Ok(())
}

/// `NEON`-accelerated Gemma unit-offset `RMSNorm` (`input[i] * inv_rms * (1.0 + weight[i])`).
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if slice lengths mismatch or are empty.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn rmsnorm_unit_offset_neon(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let len = input.len();
    if len == 0 || output.len() != len || weight.len() != len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "rmsnorm_unit_offset".to_owned(),
            offset: 0,
            byte_len: size_of_val(output),
            buffer_len: size_of_val(input),
            reason: format!(
                "dimension mismatch: input={len}, output={}, weight={}",
                output.len(),
                weight.len()
            ),
        });
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "rmsnorm_unit_offset".to_owned(),
            offset: 0,
            byte_len: size_of_val(output),
            buffer_len: size_of_val(input),
            reason: format!("invalid RMSNorm epsilon: {eps}"),
        });
    }
    let sum_sq = dot_product_f32_neon(input, input);
    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let denom = (mean_sq + eps).sqrt();
    let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };
    // SAFETY: Equal length `len` verified above for `input`, `weight`, and `output`.
    unsafe {
        let mut i = 0_usize;
        let sv = vdupq_n_f32(inv_rms);
        let one = vdupq_n_f32(1.0_f32);
        while i + 4 <= len {
            let xi = vld1q_f32(input.as_ptr().add(i));
            let wi = vaddq_f32(one, vld1q_f32(weight.as_ptr().add(i)));
            vst1q_f32(output.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(xi, sv), wi));
            i += 4;
        }
        while i < len {
            output[i] = input[i] * inv_rms * (1.0_f32 + weight[i]);
            i += 1;
        }
    }
    Ok(())
}

/// `NEON`-accelerated `l2_norm_f32`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty or `x.len() != out.len()`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn l2_norm_f32_neon(x: &[f32], out: &mut [f32], eps: f32) -> Result<(), K3Error> {
    let len = x.len();
    if len == 0 || out.len() != len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "l2_norm".to_owned(),
            offset: 0,
            byte_len: size_of_val(out),
            buffer_len: size_of_val(x),
            reason: format!("dimension mismatch: input={len}, output={}", out.len()),
        });
    }
    let eps = eps.max(1e-6);
    let sum_sq = dot_product_f32_neon(x, x);
    let denom = (sum_sq + eps).sqrt();
    let scale = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };
    // SAFETY: Equal length `len` verified above for `x` and `out`.
    unsafe {
        let mut i = 0_usize;
        while i + 4 <= len {
            let xi = vld1q_f32(x.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), vmulq_n_f32(xi, scale));
            i += 4;
        }
        while i < len {
            out[i] = x[i] * scale;
            i += 1;
        }
    }
    Ok(())
}

/// `NEON`-accelerated `NaN`-skipping, lowest-index tie-breaking `argmax`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn argmax_f32_neon(logits: &[f32]) -> Option<usize> {
    if logits.is_empty() {
        return None;
    }
    // Pass 1: find maximum finite/infinite non-NaN value via NEON lane max (vmaxq ignores NaN when
    // compared against finite; handle NaN explicitly via `vcleq_f32(abs, f32::MAX)` / `v == v`).
    let mut best_val = f32::NEG_INFINITY;
    let mut has_non_nan = false;
    let len = logits.len();
    // SAFETY: `logits` has `len` readable `f32` elements.
    unsafe {
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut any_valid = vdupq_n_u32(0);
        let mut i = 0_usize;
        while i + 4 <= len {
            let v = vld1q_f32(logits.as_ptr().add(i));
            // `v == v` is all-ones strictly for non-NaN lanes.
            let non_nan = vcleq_f32(v, v);
            any_valid = vorrq_u32_compat(any_valid, non_nan);
            let masked = vbslq_f32(non_nan, v, vdupq_n_f32(f32::NEG_INFINITY));
            vmax = vmaxq_f32(vmax, masked);
            i += 4;
        }
        let mut vals = [0.0_f32; 4];
        vst1q_f32(vals.as_mut_ptr(), vmax);
        let mut mask_bits = [0_u32; 4];
        core::arch::aarch64::vst1q_u32(mask_bits.as_mut_ptr(), any_valid);
        if mask_bits.iter().any(|&m| m != 0) {
            has_non_nan = true;
            for &v in &vals {
                if v > best_val {
                    best_val = v;
                }
            }
        }
        while i < len {
            let v = logits[i];
            if !v.is_nan() && (!has_non_nan || v > best_val) {
                best_val = v;
                has_non_nan = true;
            }
            i += 1;
        }
    }
    if !has_non_nan {
        return None;
    }
    logits
        .iter()
        .position(|&v| !v.is_nan() && v.to_bits() == best_val.to_bits())
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn vorrq_u32_compat(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    // SAFETY: Pure bitwise OR on 128-bit NEON vector registers.
    unsafe { core::arch::aarch64::vorrq_u32(a, b) }
}

/// `NEON`-accelerated gated `SwiGLU` activation (`silu(gate) * up`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn swiglu_f32_neon(out: &mut [f32], gate: &[f32], up: &[f32]) {
    let len = gate.len().min(up.len()).min(out.len());
    // Note: Keep fast vectorized polynomial `exp(-g)` inside `[-20, 20]` matching scalar cutoffs.
    let neg20 = -20.0_f32;
    let pos20 = 20.0_f32;
    let log2e = std::f32::consts::LOG2_E;
    let ln2_hi = 0.693_145_75_f32;
    let ln2_lo = 1.428_606_8e-6_f32;
    let c6 = 1.0_f32 / 720.0_f32;
    let c5 = 1.0_f32 / 120.0_f32;
    let c4 = 1.0_f32 / 24.0_f32;
    let c3 = 1.0_f32 / 6.0_f32;
    let c2 = 0.5_f32;

    // SAFETY: Loop processes strictly `< len` elements in all three equal-length slices.
    unsafe {
        let mut idx = 0_usize;
        let v_one = vdupq_n_f32(1.0);
        let v_zero = vdupq_n_f32(0.0);
        let v_neg20 = vdupq_n_f32(neg20);
        let v_pos20 = vdupq_n_f32(pos20);
        while idx + 4 <= len {
            let vg = vld1q_f32(gate.as_ptr().add(idx));
            let vu = vld1q_f32(up.as_ptr().add(idx));
            let vx = vminq_f32(vmaxq_f32(vnegq_f32(vg), v_neg20), v_pos20);
            let k_i = vcvtaq_s32_f32(vmulq_n_f32(vx, log2e));
            let k_f = core::arch::aarch64::vcvtq_f32_s32(k_i);
            let rem = core::arch::aarch64::vfmsq_f32(
                core::arch::aarch64::vfmsq_f32(vx, k_f, vdupq_n_f32(ln2_hi)),
                k_f,
                vdupq_n_f32(ln2_lo),
            );
            let mut poly = vdupq_n_f32(c6);
            poly = vfmaq_f32(vdupq_n_f32(c5), poly, rem);
            poly = vfmaq_f32(vdupq_n_f32(c4), poly, rem);
            poly = vfmaq_f32(vdupq_n_f32(c3), poly, rem);
            poly = vfmaq_f32(vdupq_n_f32(c2), poly, rem);
            poly = vfmaq_f32(v_one, poly, rem);
            poly = vfmaq_f32(v_one, poly, rem);
            let exp_bits = core::arch::aarch64::vreinterpretq_f32_s32(
                core::arch::aarch64::vshlq_n_s32::<23>(vaddq_s32(k_i, vdupq_n_s32(127))),
            );
            let exp_x = vmulq_f32(poly, exp_bits);
            let silu = core::arch::aarch64::vdivq_f32(vg, vaddq_f32(v_one, exp_x));
            let silu = vbslq_f32(vcltq_f32(vg, v_neg20), v_zero, silu);
            let silu = vbslq_f32(vcgeq_f32(vg, v_pos20), vg, silu);
            vst1q_f32(out.as_mut_ptr().add(idx), vmulq_f32(silu, vu));
            idx += 4;
        }
        while idx < len {
            let g = gate[idx];
            let silu = if g < neg20 {
                0.0_f32
            } else if g > pos20 {
                g
            } else {
                g / (1.0_f32 + (-g).exp())
            };
            out[idx] = silu * up[idx];
            idx += 1;
        }
    }
}

/// `NEON`-accelerated gated $\text{ReLU}^2$ activation (`max(0, gate)^2 * up`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn relu_squared_gate_neon(out: &mut [f32], gate: &[f32], up: &[f32]) {
    let len = gate.len().min(up.len()).min(out.len());
    // SAFETY: Loop processes strictly `< len` elements across all three slices.
    unsafe {
        let v_zero = vdupq_n_f32(0.0);
        let mut i = 0_usize;
        while i + 4 <= len {
            let g = vmaxq_f32(vld1q_f32(gate.as_ptr().add(i)), v_zero);
            let u = vld1q_f32(up.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(g, g), u));
            i += 4;
        }
        while i < len {
            let r = gate[i].max(0.0);
            out[i] = r * r * up[i];
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn bf16_to_f32_finite_neon(bits: uint16x4_t) -> float32x4_t {
    // SAFETY: Shifts BF16 bits to IEEE-754 upper 16 bits and clamps `exp == 0xFF` (`NaN`/`+-Inf`) to `0.0`.
    unsafe {
        let raw_u32 = vshll_n_u16::<16>(bits);
        let is_non_finite = core::arch::aarch64::vceqq_u32(
            vandq_u32(vshrq_n_u32::<23>(raw_u32), vdupq_n_u32(0xFF)),
            vdupq_n_u32(0xFF),
        );
        vbslq_f32(
            is_non_finite,
            vdupq_n_f32(0.0),
            vreinterpretq_f32_u32(raw_u32),
        )
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,fp16")]
unsafe fn f16_to_f32_finite_neon(bits: uint16x4_t) -> float32x4_t {
    let val: float32x4_t;
    // SAFETY: `fp16` is verified by caller; `fcvtl` widens 4x IEEE `f16` lanes to `f32`
    // using inline assembly compatible with Rust 1.85+ (avoids `vcvt_f32_f16` MSRV 1.94).
    unsafe {
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            out = out(vreg) val,
            inp = in(vreg) bits,
            options(nomem, nostack, pure),
        );
    }
    let finite = vcleq_f32(vabsq_f32(val), vdupq_n_f32(f32::MAX));
    vbslq_f32(finite, val, vdupq_n_f32(0.0))
}

/// `NEON` `F16` row dot product with non-finite clamping matching [`f16_to_f32_finite`].
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_f16_row_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = x.len().min(row_bytes.len() / 2);
    if cols == 0 {
        return 0.0;
    }
    if probe_aarch64_capabilities().fp16 {
        // SAFETY: `fp16` capability confirmed above.
        unsafe { dot_f16_row_fp16(row_bytes, x, cols) }
    } else {
        let mut sum = 0.0_f32;
        for (i, &xv) in x.iter().enumerate().take(cols) {
            let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
            sum += f16_to_f32_finite_fast(bits) * xv;
        }
        sum
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_f16_row_fp16(row_bytes: &[u8], x: &[f32], cols: usize) -> f32 {
    // SAFETY: `row_bytes` holds `cols * 2` bytes and `x` holds `cols` floats.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let pr = row_bytes.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let h8: uint16x8_t = vreinterpretq_u16_u8(vld1q_u8(pr.add(i * 2)));
            let w0 = f16_to_f32_finite_neon(vget_low_u16(h8));
            let w1 = f16_to_f32_finite_neon(vget_high_u16(h8));
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(px.add(i)));
            acc1 = vfmaq_f32(acc1, w1, vld1q_f32(px.add(i + 4)));
            i += 8;
        }
        while i + 4 <= cols {
            let h4 = vreinterpret_u16_u8(vld1_u8(pr.add(i * 2)));
            let w0 = f16_to_f32_finite_neon(h4);
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(px.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < cols {
            let bits = u16::from_le_bytes([*pr.add(i * 2), *pr.add(i * 2 + 1)]);
            sum += f16_to_f32_finite(bits) * *px.add(i);
            i += 1;
        }
        sum
    }
}

/// `NEON` `BF16` row dot product with non-finite clamping matching [`bf16_to_f32_finite`].
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_bf16_row_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = x.len().min(row_bytes.len() / 2);
    if cols == 0 {
        return 0.0;
    }
    // SAFETY: `row_bytes` holds `cols * 2` bytes and `x` holds `cols` floats.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let pr = row_bytes.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let h8: uint16x8_t = vreinterpretq_u16_u8(vld1q_u8(pr.add(i * 2)));
            let w0 = bf16_to_f32_finite_neon(vget_low_u16(h8));
            let w1 = bf16_to_f32_finite_neon(vget_high_u16(h8));
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(px.add(i)));
            acc1 = vfmaq_f32(acc1, w1, vld1q_f32(px.add(i + 4)));
            i += 8;
        }
        while i + 4 <= cols {
            let h4 = vreinterpret_u16_u8(vld1_u8(pr.add(i * 2)));
            let w0 = bf16_to_f32_finite_neon(h4);
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(px.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < cols {
            let bits = u16::from_le_bytes([*pr.add(i * 2), *pr.add(i * 2 + 1)]);
            sum += bf16_to_f32_finite(bits) * *px.add(i);
            i += 1;
        }
        sum
    }
}

// ============================================================================
// NEON FCVTAS (vcvtaq_s32_f32) Activation Quantizers (Bit-Identical to f32::round)
// ============================================================================

/// Quantizes a 32-element `f32` block into `i8` using `NEON` `vcvtaq_s32_f32` (`FCVTAS`,
/// round-half-away-from-zero matching `f32::round()` bit-for-bit) with non-finite sanitization.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn quantize_block32_neon(src: &[f32; 32], dst_q8: &mut [i8; 32]) -> (f32, f32) {
    // SAFETY: Fixed 32-element arrays guarantee bounds and NEON is mandatory on aarch64.
    unsafe {
        let mut clean = [0.0_f32; 32];
        let v_fmax = vdupq_n_f32(f32::MAX);
        let v_zero = vdupq_n_f32(0.0);
        let mut v_absmax = vdupq_n_f32(0.0);
        let mut v_sum = vdupq_n_f32(0.0);
        for chunk in 0..8 {
            let raw = vld1q_f32(src.as_ptr().add(chunk * 4));
            let abs = vabsq_f32(raw);
            let finite = vcleq_f32(abs, v_fmax);
            let val = vbslq_f32(finite, raw, v_zero);
            vst1q_f32(clean.as_mut_ptr().add(chunk * 4), val);
            v_absmax = vmaxq_f32(v_absmax, vabsq_f32(val));
            v_sum = vaddq_f32(v_sum, val);
        }
        let absmax = vmaxvq_f32(v_absmax);
        let sum = vaddvq_f32(v_sum);
        if absmax < 1e-30_f32 || !absmax.is_finite() {
            dst_q8.fill(0);
            return (0.0_f32, sum);
        }
        let d_x = absmax / 127.0_f32;
        let inv_d = 127.0_f32 / absmax;
        let v_min = vdupq_n_f32(-127.0);
        let v_hi_bound = vdupq_n_f32(127.0);
        for pair in 0..2 {
            let base = pair * 16;
            let q0 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q1 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 4)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q2 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 8)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q3 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 12)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let lo16 = core::arch::aarch64::vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let hi16 = core::arch::aarch64::vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            vst1q_s8(
                dst_q8.as_mut_ptr().add(base),
                vcombine_s8(vmovn_s16(lo16), vmovn_s16(hi16)),
            );
        }
        (d_x, sum)
    }
}

/// Quantizes a 32-element slice into a [`BlockQ8_0`] using `NEON` `vcvtaq_s32_f32` (`FCVTAS`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn quantize_block_q8_0_neon(x: &[f32], blk: &mut BlockQ8_0) {
    debug_assert_eq!(x.len(), 32);
    // SAFETY: Caller passes a 32-element `f32` slice.
    unsafe {
        let mut clean = [0.0_f32; 32];
        let v_fmax = vdupq_n_f32(f32::MAX);
        let v_zero = vdupq_n_f32(0.0);
        let mut v_absmax = vdupq_n_f32(0.0);
        for chunk in 0..8 {
            let raw = vld1q_f32(x.as_ptr().add(chunk * 4));
            let finite = vcleq_f32(vabsq_f32(raw), v_fmax);
            let val = vbslq_f32(finite, raw, v_zero);
            vst1q_f32(clean.as_mut_ptr().add(chunk * 4), val);
            v_absmax = vmaxq_f32(v_absmax, vabsq_f32(val));
        }
        let absmax = vmaxvq_f32(v_absmax);
        if absmax == 0.0 || !absmax.is_finite() {
            *blk = BlockQ8_0::ZERO;
            return;
        }
        blk.d = absmax / 127.0_f32;
        let inv_d = 127.0_f32 / absmax;
        let v_min = vdupq_n_f32(-127.0);
        let v_hi_bound = vdupq_n_f32(127.0);
        for pair in 0..2 {
            let base = pair * 16;
            let q0 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q1 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 4)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q2 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 8)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q3 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 12)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let lo16 = core::arch::aarch64::vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let hi16 = core::arch::aarch64::vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            vst1q_s8(
                blk.qs.as_mut_ptr().add(base),
                vcombine_s8(vmovn_s16(lo16), vmovn_s16(hi16)),
            );
        }
    }
}

/// Quantizes a 256-element slice into a [`BlockQ8K`] using `NEON` `vcvtaq_s32_f32` (`FCVTAS`)
/// and exact 16-element `bsums`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn quantize_block_q8_k_neon(x: &[f32], blk: &mut BlockQ8K) {
    debug_assert_eq!(x.len(), 256);
    // SAFETY: Caller passes a 256-element `f32` slice.
    unsafe {
        let mut clean = [0.0_f32; 256];
        let v_fmax = vdupq_n_f32(f32::MAX);
        let v_zero = vdupq_n_f32(0.0);
        let mut v_absmax = vdupq_n_f32(0.0);
        for chunk in 0..64 {
            let raw = vld1q_f32(x.as_ptr().add(chunk * 4));
            let finite = vcleq_f32(vabsq_f32(raw), v_fmax);
            let val = vbslq_f32(finite, raw, v_zero);
            vst1q_f32(clean.as_mut_ptr().add(chunk * 4), val);
            v_absmax = vmaxq_f32(v_absmax, vabsq_f32(val));
        }
        let absmax = vmaxvq_f32(v_absmax);
        if absmax == 0.0 || !absmax.is_finite() {
            *blk = BlockQ8K::ZERO;
            return;
        }
        let inv_d = 127.0_f32 / absmax;
        if !inv_d.is_finite() {
            *blk = BlockQ8K::ZERO;
            return;
        }
        blk.d = absmax / 127.0_f32;
        let v_min = vdupq_n_f32(-127.0);
        let v_hi_bound = vdupq_n_f32(127.0);
        for sb in 0..16 {
            let base = sb * 16;
            let q0 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q1 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 4)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q2 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 8)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let q3 = vcvtaq_s32_f32(vminq_f32(
                vmaxq_f32(
                    vmulq_n_f32(vld1q_f32(clean.as_ptr().add(base + 12)), inv_d),
                    v_min,
                ),
                v_hi_bound,
            ));
            let sum_v = vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "sum of 16 values in [-127, 127] fits i16"
            )]
            {
                blk.bsums[sb] = vaddvq_s32(sum_v) as i16;
            }
            let lo16 = core::arch::aarch64::vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let hi16 = core::arch::aarch64::vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            vst1q_s8(
                blk.qs.as_mut_ptr().add(base),
                vcombine_s8(vmovn_s16(lo16), vmovn_s16(hi16)),
            );
        }
    }
}

// ============================================================================
// DotProd (SDOT) & I8MM (SMMLA) Integer Kernels
// ============================================================================

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_i8x16(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let out: int32x4_t;
    // SAFETY: `dotprod` verified by caller; `sdot` accumulates 4x4 signed int8 dot products into `i32x4`.
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc => out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nomem, nostack, pure),
        );
    }
    out
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn widening_dot_i8x16_neon(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: Standard NEON widening multiply + pairwise add fallback when `dotprod` is absent.
    unsafe {
        let lo = vmlal_s8(
            vdupq_n_s32(0).let_ignore_i16(),
            core::arch::aarch64::vget_low_s8(a),
            core::arch::aarch64::vget_low_s8(b),
        );
        let hi = vmlal_s8(
            vdupq_n_s32(0).let_ignore_i16(),
            core::arch::aarch64::vget_high_s8(a),
            core::arch::aarch64::vget_high_s8(b),
        );
        vaddq_s32(acc, vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)))
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
trait ZeroI16 {
    fn let_ignore_i16(self) -> core::arch::aarch64::int16x8_t;
}
#[cfg(all(target_arch = "aarch64", not(miri)))]
impl ZeroI16 for int32x4_t {
    #[inline]
    fn let_ignore_i16(self) -> core::arch::aarch64::int16x8_t {
        // SAFETY: Zero vector bit pattern is valid across `int16x8_t`.
        unsafe { core::arch::aarch64::vdupq_n_s16(0) }
    }
}

/// Exact `i32` dot product of two signed `i8` slices using `SDOT` (`FEAT_DotProd`) or `NEON`
/// widening fallback.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_i8_vector_aarch64(a: &[i8], b: &[i8]) -> i32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0;
    }
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_i8_sdot(a, b, len) }
    } else {
        // SAFETY: NEON baseline available on all `aarch64` targets.
        unsafe { dot_i8_neon_fallback(a, b, len) }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i8_sdot(a: &[i8], b: &[i8], len: usize) -> i32 {
    // SAFETY: `a` and `b` hold at least `len` bytes.
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0_usize;
        while i + 32 <= len {
            acc0 = sdot_i8x16(
                acc0,
                vld1q_s8(a.as_ptr().add(i)),
                vld1q_s8(b.as_ptr().add(i)),
            );
            acc1 = sdot_i8x16(
                acc1,
                vld1q_s8(a.as_ptr().add(i + 16)),
                vld1q_s8(b.as_ptr().add(i + 16)),
            );
            i += 32;
        }
        while i + 16 <= len {
            acc0 = sdot_i8x16(
                acc0,
                vld1q_s8(a.as_ptr().add(i)),
                vld1q_s8(b.as_ptr().add(i)),
            );
            i += 16;
        }
        let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
        while i < len {
            sum += i32::from(a[i]) * i32::from(b[i]);
            i += 1;
        }
        sum
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn dot_i8_neon_fallback(a: &[i8], b: &[i8], len: usize) -> i32 {
    // SAFETY: `a` and `b` hold at least `len` bytes.
    unsafe {
        let mut acc = vdupq_n_s32(0);
        let mut i = 0_usize;
        while i + 16 <= len {
            acc = widening_dot_i8x16_neon(
                acc,
                vld1q_s8(a.as_ptr().add(i)),
                vld1q_s8(b.as_ptr().add(i)),
            );
            i += 16;
        }
        let mut sum = vaddvq_s32(acc);
        while i < len {
            sum += i32::from(a[i]) * i32::from(b[i]);
            i += 1;
        }
        sum
    }
}

/// Bit-exact `8x8` integer tile product over `k_chunks` packed `8x16` `i8` tiles using
/// `FEAT_I8MM` (`SMMLA`) inline assembly when available, falling back to `SDOT` / scalar.
///
/// # Panics
///
/// Panics if `a.len() < k_chunks * TILE_BYTES` or `b.len() < k_chunks * TILE_BYTES`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn tile_dot_i8mm_8x8x16(
    a: &[i8],
    b: &[i8],
    k_chunks: usize,
    active_m: usize,
    c: &mut [i32; TILE_C],
) {
    let m_bound = active_m.min(TILE_M);
    if k_chunks == 0 || m_bound == 0 {
        c.fill(0);
        return;
    }
    let req_bytes = k_chunks * TILE_BYTES;
    assert!(
        a.len() >= req_bytes && b.len() >= req_bytes,
        "tile slices shorter than k_chunks * TILE_BYTES"
    );
    if probe_aarch64_capabilities().i8mm {
        // SAFETY: `i8mm` capability confirmed above; slice lengths asserted.
        unsafe { tile_dot_i8mm_impl(a, b, k_chunks, m_bound, c) };
    } else {
        c.fill(0);
        for ch in 0..k_chunks {
            let at = &a[ch * TILE_BYTES..(ch + 1) * TILE_BYTES];
            let bt = &b[ch * TILE_BYTES..(ch + 1) * TILE_BYTES];
            for i in 0..m_bound {
                let a_row = &at[i * TILE_K..(i + 1) * TILE_K];
                for j in 0..TILE_N {
                    let b_row = &bt[j * TILE_K..(j + 1) * TILE_K];
                    c[i * TILE_N + j] += dot_i8_vector_aarch64(a_row, b_row);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
unsafe fn tile_dot_i8mm_impl(
    a: &[i8],
    b: &[i8],
    k_chunks: usize,
    m_bound: usize,
    c: &mut [i32; TILE_C],
) {
    // SAFETY: Caller asserted `a.len() >= k_chunks * 128`, `b.len() >= k_chunks * 128`, and `i8mm`.
    unsafe {
        let mut accs = [[vdupq_n_s32(0); 4]; 4];
        for ch in 0..k_chunks {
            let at = a.as_ptr().add(ch * TILE_BYTES);
            let bt = b.as_ptr().add(ch * TILE_BYTES);
            let mut b_lo = [vdupq_n_s8(0); 4];
            let mut b_hi = [vdupq_n_s8(0); 4];
            for jb in 0..4 {
                let b0 = vreinterpretq_s64_s8(vld1q_s8(bt.add((2 * jb) * 16)));
                let b1 = vreinterpretq_s64_s8(vld1q_s8(bt.add((2 * jb + 1) * 16)));
                b_lo[jb] = vreinterpretq_s8_s64(vzip1q_s64(b0, b1));
                b_hi[jb] = vreinterpretq_s8_s64(vzip2q_s64(b0, b1));
            }
            let active_ib = m_bound.div_ceil(2);
            for (ib, acc_row) in accs.iter_mut().enumerate().take(active_ib) {
                let a0 = vreinterpretq_s64_s8(vld1q_s8(at.add((2 * ib) * 16)));
                let a1 = vreinterpretq_s64_s8(vld1q_s8(at.add((2 * ib + 1) * 16)));
                let alo = vreinterpretq_s8_s64(vzip1q_s64(a0, a1));
                let ahi = vreinterpretq_s8_s64(vzip2q_s64(a0, a1));
                for (jb, acc_slot) in acc_row.iter_mut().enumerate() {
                    let mut acc = *acc_slot;
                    core::arch::asm!(
                        "smmla {acc:v}.4s, {alo:v}.16b, {blo:v}.16b",
                        "smmla {acc:v}.4s, {ahi:v}.16b, {bhi:v}.16b",
                        acc = inout(vreg) acc,
                        alo = in(vreg) alo,
                        blo = in(vreg) b_lo[jb],
                        ahi = in(vreg) ahi,
                        bhi = in(vreg) b_hi[jb],
                        options(nomem, nostack, pure),
                    );
                    *acc_slot = acc;
                }
            }
        }
        c.fill(0);
        let active_ib = m_bound.div_ceil(2);
        for ib in 0..active_ib {
            for jb in 0..4 {
                let mut sub = [0_i32; 4];
                vst1q_s32(sub.as_mut_ptr(), accs[ib][jb]);
                c[(2 * ib) * TILE_N + (2 * jb)] = sub[0];
                c[(2 * ib) * TILE_N + (2 * jb + 1)] = sub[1];
                if 2 * ib + 1 < m_bound {
                    c[(2 * ib + 1) * TILE_N + (2 * jb)] = sub[2];
                    c[(2 * ib + 1) * TILE_N + (2 * jb + 1)] = sub[3];
                }
            }
        }
    }
}

// ============================================================================
// SDOT Quantized 1-Row & 4-Row GEMV Kernels (Q8_0, Q4_0, Q4_K_M, Q5_K, Q6_K)
// ============================================================================

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "matches GGML integer-to-f32 block accumulation"
)]
const fn i32_to_f32(val: i32) -> f32 {
    val as f32
}

/// `Q8_0 x Q8_0` 1-row dot using `SDOT` (with `NEON` fallback).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q8_0_q8_0_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0_f32;
    for (wb, xb) in w_blocks.chunks_exact(Q8_0_BLOCK_BYTES).zip(x_blocks.iter()) {
        if xb.d == 0.0 {
            continue;
        }
        let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
        if dw == 0.0 {
            continue;
        }
        // SAFETY: `wb[2..34]` holds 32 signed bytes reinterpret-equivalent to `i8`.
        let w_i8 = unsafe { core::slice::from_raw_parts(wb[2..].as_ptr().cast::<i8>(), 32) };
        acc += i32_to_f32(dot_i8_vector_aarch64(w_i8, &xb.qs)) * (dw * xb.d);
    }
    acc
}

/// `Q8_0 x Q8_0` 4-row dot sharing `x_blocks` loads across 4 weight rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q8_0_q8_0_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q8_0_q8_0_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_q8_0_q8_0_row_aarch64(r0, x_blocks),
            dot_q8_0_q8_0_row_aarch64(r1, x_blocks),
            dot_q8_0_q8_0_row_aarch64(r2, x_blocks),
            dot_q8_0_q8_0_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_q8_0_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let rows = [r0, r1, r2, r3];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q8_0_BLOCK_BYTES`.
    unsafe {
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let off = idx * Q8_0_BLOCK_BYTES;
            for (k, r) in rows.iter().enumerate() {
                let wb = &r[off..off + Q8_0_BLOCK_BYTES];
                let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
                if dw == 0.0 {
                    continue;
                }
                let p = wb.as_ptr().add(2).cast::<i8>();
                let a = sdot_i8x16(vdupq_n_s32(0), vld1q_s8(p), x0);
                let a = sdot_i8x16(a, vld1q_s8(p.add(16)), x1);
                acc[k] += i32_to_f32(vaddvq_s32(a)) * (dw * xb.d);
            }
        }
    }
    acc
}

/// `Q4_0 x Q8_0` 1-row dot using `SDOT` (with `NEON` fallback).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_0_q8_0_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q4_0_q8_0_row_sdot(w_blocks, x_blocks) }
    } else {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q4_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            if xb.d == 0.0 {
                continue;
            }
            let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
            if dw == 0.0 {
                continue;
            }
            let mut w_i8 = [0_i8; 32];
            for l in 0..16 {
                let b = wb[2 + l];
                w_i8[l] = i8::from_ne_bytes([b & 0x0F]) - 8;
                w_i8[16 + l] = i8::from_ne_bytes([b >> 4]) - 8;
            }
            acc += i32_to_f32(dot_i8_vector_aarch64(&w_i8, &xb.qs)) * (dw * xb.d);
        }
        acc
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_0_q8_0_row_sdot(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0_f32;
    // SAFETY: Each `wb` holds 18 bytes and `xb.qs` holds 32 bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        for (wb, xb) in w_blocks.chunks_exact(Q4_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            if xb.d == 0.0 {
                continue;
            }
            let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
            if dw == 0.0 {
                continue;
            }
            let q = vld1q_u8(wb.as_ptr().add(2));
            let w0 = vsubq_s8(
                core::arch::aarch64::vreinterpretq_s8_u8(vandq_u8(q, mask_lo)),
                bias,
            );
            let w1 = vsubq_s8(
                core::arch::aarch64::vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)),
                bias,
            );
            let a = sdot_i8x16(vdupq_n_s32(0), w0, vld1q_s8(xb.qs.as_ptr()));
            let a = sdot_i8x16(a, w1, vld1q_s8(xb.qs.as_ptr().add(16)));
            acc += i32_to_f32(vaddvq_s32(a)) * (dw * xb.d);
        }
    }
    acc
}

/// `Q4_0 x Q8_0` 4-row dot sharing `x_blocks` loads across 4 weight rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_0_q8_0_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q4_0_q8_0_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_q4_0_q8_0_row_aarch64(r0, x_blocks),
            dot_q4_0_q8_0_row_aarch64(r1, x_blocks),
            dot_q4_0_q8_0_row_aarch64(r2, x_blocks),
            dot_q4_0_q8_0_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_0_q8_0_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let rows = [r0, r1, r2, r3];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q4_0_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        for (idx, xb) in x_blocks.iter().enumerate() {
            if xb.d == 0.0 {
                continue;
            }
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let off = idx * Q4_0_BLOCK_BYTES;
            for (k, r) in rows.iter().enumerate() {
                let wb = &r[off..off + Q4_0_BLOCK_BYTES];
                let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
                if dw == 0.0 {
                    continue;
                }
                let q = vld1q_u8(wb.as_ptr().add(2));
                let w0 = vsubq_s8(
                    core::arch::aarch64::vreinterpretq_s8_u8(vandq_u8(q, mask_lo)),
                    bias,
                );
                let w1 = vsubq_s8(
                    core::arch::aarch64::vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)),
                    bias,
                );
                let a = sdot_i8x16(vdupq_n_s32(0), w0, x0);
                let a = sdot_i8x16(a, w1, x1);
                acc[k] += i32_to_f32(vaddvq_s32(a)) * (dw * xb.d);
            }
        }
    }
    acc
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_k_q8_k_block_sdot(wb: &[u8], xb: &BlockQ8K) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
    let dmin = f16_to_f32_finite(u16::from_le_bytes([wb[2], wb[3]]));
    if (d == 0.0 && dmin == 0.0) || xb.d == 0.0 {
        return 0.0;
    }
    let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
    let qs = &wb[16..144];
    let mut sumi = 0_i32;
    let mut sum_mins = 0_i32;
    // SAFETY: `qs` holds 128 bytes and `xb.qs` holds 256 signed bytes. Every unsigned nibble fits
    // in signed `i8` (`0..=15 <= 127`).
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        for chunk in 0..4 {
            let is = chunk * 2;
            let qp = qs.as_ptr().add(chunk * 32);
            let xp = xb.qs.as_ptr().add(chunk * 64);
            let ql0 = vld1q_u8(qp);
            let ql1 = vld1q_u8(qp.add(16));
            let s_lo_v = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    core::arch::aarch64::vreinterpretq_s8_u8(vandq_u8(ql0, mask_lo)),
                    vld1q_s8(xp),
                ),
                core::arch::aarch64::vreinterpretq_s8_u8(vandq_u8(ql1, mask_lo)),
                vld1q_s8(xp.add(16)),
            );
            let s_hi_v = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    core::arch::aarch64::vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql0)),
                    vld1q_s8(xp.add(32)),
                ),
                core::arch::aarch64::vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql1)),
                vld1q_s8(xp.add(48)),
            );
            sumi +=
                i32::from(sc[is]) * vaddvq_s32(s_lo_v) + i32::from(sc[is + 1]) * vaddvq_s32(s_hi_v);
            let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
            let bsum_hi = i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
            sum_mins += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
        }
    }
    (d * xb.d) * i32_to_f32(sumi) - (dmin * xb.d) * i32_to_f32(sum_mins)
}

/// `Q4_K_M x Q8_K` 1-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_k_q8_k_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if probe_aarch64_capabilities().dotprod {
        let mut sum = 0.0_f32;
        for (wb, xb) in w_blocks
            .chunks_exact(Q4_K_M_BLOCK_BYTES)
            .zip(x_blocks.iter())
        {
            // SAFETY: `dotprod` confirmed above.
            sum += unsafe { dot_q4_k_q8_k_block_sdot(wb, xb) };
        }
        sum
    } else {
        w_blocks
            .chunks_exact(Q4_K_M_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q4_k_q8_k_block_fallback(wb, xb))
            .sum()
    }
}

/// `Q4_K_M x Q8_K` 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_k_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    [
        dot_q4_k_q8_k_row_aarch64(r0, x_blocks),
        dot_q4_k_q8_k_row_aarch64(r1, x_blocks),
        dot_q4_k_q8_k_row_aarch64(r2, x_blocks),
        dot_q4_k_q8_k_row_aarch64(r3, x_blocks),
    ]
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn dot_q4_k_q8_k_block_fallback(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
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
        let (mut s_lo, mut s_hi) = (0_i32, 0_i32);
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

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q5_k_q8_k_block_sdot(wb: &[u8], xb: &BlockQ8K) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
    let dmin = f16_to_f32_finite(u16::from_le_bytes([wb[2], wb[3]]));
    if (d == 0.0 && dmin == 0.0) || xb.d == 0.0 {
        return 0.0;
    }
    let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
    let qh = &wb[16..48];
    let qs = &wb[48..176];
    let mut sumi = 0_i32;
    let mut sum_mins = 0_i32;
    // SAFETY: `qh` holds 32 bytes, `qs` holds 128 bytes, `xb.qs` holds 256 bytes; 5-bit quants
    // `0..=31` fit cleanly in signed `i8`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        let qh0 = vld1q_u8(qh.as_ptr());
        let qh1 = vld1q_u8(qh.as_ptr().add(16));
        for chunk in 0..4 {
            let is = chunk * 2;
            let u1 = vdupq_n_u8(1_u8 << (chunk * 2));
            let u2 = vdupq_n_u8(2_u8 << (chunk * 2));
            let qp = qs.as_ptr().add(chunk * 32);
            let xp = xb.qs.as_ptr().add(chunk * 64);
            let ql0 = vld1q_u8(qp);
            let ql1 = vld1q_u8(qp.add(16));
            let hb0_lo = vandq_u8(core::arch::aarch64::vtstq_u8(qh0, u1), bit16);
            let hb1_lo = vandq_u8(core::arch::aarch64::vtstq_u8(qh1, u1), bit16);
            let hb0_hi = vandq_u8(core::arch::aarch64::vtstq_u8(qh0, u2), bit16);
            let hb1_hi = vandq_u8(core::arch::aarch64::vtstq_u8(qh1, u2), bit16);
            let w0_lo =
                core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), hb0_lo));
            let w1_lo =
                core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), hb1_lo));
            let w0_hi =
                core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), hb0_hi));
            let w1_hi =
                core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), hb1_hi));
            let s_lo_v = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), w0_lo, vld1q_s8(xp)),
                w1_lo,
                vld1q_s8(xp.add(16)),
            );
            let s_hi_v = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), w0_hi, vld1q_s8(xp.add(32))),
                w1_hi,
                vld1q_s8(xp.add(48)),
            );
            sumi +=
                i32::from(sc[is]) * vaddvq_s32(s_lo_v) + i32::from(sc[is + 1]) * vaddvq_s32(s_hi_v);
            let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
            let bsum_hi = i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
            sum_mins += i32::from(mins[is]) * bsum_lo + i32::from(mins[is + 1]) * bsum_hi;
        }
    }
    (d * xb.d) * i32_to_f32(sumi) - (dmin * xb.d) * i32_to_f32(sum_mins)
}

/// `Q5_K x Q8_K` 1-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q5_k_q8_k_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if probe_aarch64_capabilities().dotprod {
        let mut sum = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q5_K_BLOCK_BYTES).zip(x_blocks.iter()) {
            // SAFETY: `dotprod` confirmed above.
            sum += unsafe { dot_q5_k_q8_k_block_sdot(wb, xb) };
        }
        sum
    } else {
        w_blocks
            .chunks_exact(Q5_K_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q5_k_q8_k_block_fallback(wb, xb))
            .sum()
    }
}

/// `Q5_K x Q8_K` 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q5_k_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    [
        dot_q5_k_q8_k_row_aarch64(r0, x_blocks),
        dot_q5_k_q8_k_row_aarch64(r1, x_blocks),
        dot_q5_k_q8_k_row_aarch64(r2, x_blocks),
        dot_q5_k_q8_k_row_aarch64(r3, x_blocks),
    ]
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn dot_q5_k_q8_k_block_fallback(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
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
        let (mut s_lo, mut s_hi) = (0_i32, 0_i32);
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

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q6_k_q8_k_block_sdot(wb: &[u8], xb: &BlockQ8K) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([wb[208], wb[209]]));
    if d == 0.0 || xb.d == 0.0 {
        return 0.0;
    }
    let ql = &wb[0..128];
    let qh = &wb[128..192];
    let scales = &wb[192..208];
    let mut sumi = 0_i32;
    // SAFETY: `ql` = 128B, `qh` = 64B, `scales` = 16B, `xb.qs` = 256B.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_2 = vdupq_n_u8(0x03);
        let bias32 = vdupq_n_s8(32);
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
                let b_lo = vld1q_u8(ql.as_ptr().add(q_lo_off + l_base));
                let b_hi = vld1q_u8(ql.as_ptr().add(q_lo_off + l_base + 32));
                let hb = vld1q_u8(qh.as_ptr().add(q_hi_off + l_base));
                let q1 = vsubq_s8(
                    core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(b_lo, mask_lo),
                        vshlq_n_u8::<4>(vandq_u8(hb, mask_2)),
                    )),
                    bias32,
                );
                let q2 = vsubq_s8(
                    core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(b_hi, mask_lo),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb), mask_2)),
                    )),
                    bias32,
                );
                let q3 = vsubq_s8(
                    core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(b_lo),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb), mask_2)),
                    )),
                    bias32,
                );
                let q4 = vsubq_s8(
                    core::arch::aarch64::vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(b_hi),
                        vshlq_n_u8::<4>(vshrq_n_u8::<6>(hb)),
                    )),
                    bias32,
                );
                let xp = xb.qs.as_ptr().add(n + l_base);
                let s1 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q1, vld1q_s8(xp)));
                let s2 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q2, vld1q_s8(xp.add(32))));
                let s3 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q3, vld1q_s8(xp.add(64))));
                let s4 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q4, vld1q_s8(xp.add(96))));
                sumi += sc1 * s1 + sc2 * s2 + sc3 * s3 + sc4 * s4;
            }
        }
    }
    (d * xb.d) * i32_to_f32(sumi)
}

/// `Q6_K x Q8_K` 1-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q6_k_q8_k_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if probe_aarch64_capabilities().dotprod {
        let mut sum = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q6_K_BLOCK_BYTES).zip(x_blocks.iter()) {
            // SAFETY: `dotprod` confirmed above.
            sum += unsafe { dot_q6_k_q8_k_block_sdot(wb, xb) };
        }
        sum
    } else {
        w_blocks
            .chunks_exact(Q6_K_BLOCK_BYTES)
            .zip(x_blocks.iter())
            .map(|(wb, xb)| dot_q6_k_q8_k_block_fallback(wb, xb))
            .sum()
    }
}

/// `Q6_K x Q8_K` 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q6_k_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    [
        dot_q6_k_q8_k_row_aarch64(r0, x_blocks),
        dot_q6_k_q8_k_row_aarch64(r1, x_blocks),
        dot_q6_k_q8_k_row_aarch64(r2, x_blocks),
        dot_q6_k_q8_k_row_aarch64(r3, x_blocks),
    ]
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn dot_q6_k_q8_k_block_fallback(w_blk: &[u8], x_blk: &BlockQ8K) -> f32 {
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

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::float_cmp
)]
mod tests {
    use super::*;

    #[test]
    fn test_simulated_m5_capability_profiles() {
        let m5 = parse_simulated_m5_caps("m5").expect("m5 profile");
        assert!(m5.neon && m5.dotprod && m5.i8mm && m5.fp16 && m5.bf16 && m5.sme2);
        assert_eq!(m5.sme_svl_bytes, 64);

        for alias in [
            "m5-pro", "m5pro", "m5_pro", "m5-max", "m5max", "m5_max", "m5-ultra", "m5ultra",
            "m5_ultra",
        ] {
            let caps = parse_simulated_m5_caps(alias).expect(alias);
            assert!(
                caps.sme2 && caps.sme_svl_bytes == 64,
                "alias '{alias}' must enable SME2 with 64B SVL"
            );
        }

        let neon_only = parse_simulated_m5_caps("neon-only").expect("neon-only profile");
        assert!(neon_only.neon && !neon_only.dotprod && !neon_only.i8mm && !neon_only.sme2);
        assert_eq!(neon_only.sme_svl_bytes, 0);

        let dotprod = parse_simulated_m5_caps("dotprod").expect("dotprod profile");
        assert!(dotprod.dotprod && !dotprod.i8mm);

        let i8mm = parse_simulated_m5_caps("i8mm").expect("i8mm profile");
        assert!(i8mm.i8mm && !i8mm.sme2);

        assert!(parse_simulated_m5_caps("unknown").is_none());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_live_apple_m5_capabilities_and_accelerate_sgemm() {
        let caps = probe_aarch64_capabilities();
        assert!(caps.neon);
        assert!(caps.dotprod);
        assert!(caps.i8mm);
        assert!(caps.fp16);
        assert!(caps.bf16);
        assert!(caps.accelerate_blas);
        if caps.sme2 {
            assert_eq!(caps.sme_svl_bytes, 64);
        }

        let (rows_m, cols_n, dim_k) = (8_usize, 16_usize, 32_usize);
        let lhs: Vec<f32> = (0..rows_m * dim_k)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let rhs: Vec<f32> = (0..cols_n * dim_k)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
            .collect();
        let mut c_blas = vec![0.0_f32; rows_m * cols_n];
        assert!(sgemm_nt_accelerate(
            rows_m,
            cols_n,
            dim_k,
            &lhs,
            &rhs,
            &mut c_blas
        ));
        for row in 0..rows_m {
            for col in 0..cols_n {
                let mut ref_val = 0.0_f32;
                for kk in 0..dim_k {
                    ref_val += lhs[row * dim_k + kk] * rhs[col * dim_k + kk];
                }
                assert!(
                    (c_blas[row * cols_n + col] - ref_val).abs() < 1e-4,
                    "mismatch at ({row}, {col}): {} vs {ref_val}",
                    c_blas[row * cols_n + col]
                );
            }
        }

        // Non-finite sentinel input must fall back cleanly (`false`) without poisoning `c`.
        let mut lhs_nan = lhs.clone();
        lhs_nan[3] = f32::NAN;
        let mut c_untouched = vec![-99.0_f32; rows_m * cols_n];
        assert!(!sgemm_nt_accelerate(
            rows_m,
            cols_n,
            dim_k,
            &lhs_nan,
            &rhs,
            &mut c_untouched
        ));
        assert!(c_untouched.iter().all(|&v| v == -99.0));
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_aarch64_neon_sdot_i8mm_differential_parity() {
        // 1. f32 dot, 4-row dot, RMSNorm, unit-offset RMSNorm, argmax, SwiGLU, ReLU^2
        let a: Vec<f32> = (0..67).map(|i| (i as f32) * 0.13 - 4.2).collect();
        let b: Vec<f32> = (0..67)
            .map(|i| ((i * 3) % 19) as f32 * 0.17 - 1.5)
            .collect();
        let dot_ref = crate::dot_product_f32_scalar(&a, &b);
        let dot_got = dot_product_f32_neon(&a, &b);
        assert!((dot_ref - dot_got).abs() < 1e-4, "{dot_ref} vs {dot_got}");

        let w_ones = vec![0.5_f32; 67];
        let mut out_ref = vec![0.0_f32; 67];
        let mut out_got = vec![0.0_f32; 67];
        crate::rmsnorm_scalar(&mut out_ref, &a, &w_ones, 1e-5).expect("scalar rmsnorm");
        rmsnorm_neon(&mut out_got, &a, &w_ones, 1e-5).expect("neon rmsnorm");
        for (r, g) in out_ref.iter().zip(&out_got) {
            assert!((r - g).abs() < 1e-4, "{r} vs {g}");
        }

        crate::rmsnorm_unit_offset_scalar(&mut out_ref, &a, &w_ones, 1e-5).expect("scalar unit");
        rmsnorm_unit_offset_neon(&mut out_got, &a, &w_ones, 1e-5).expect("neon unit");
        for (r, g) in out_ref.iter().zip(&out_got) {
            assert!((r - g).abs() < 1e-4, "{r} vs {g}");
        }

        let mut logits = vec![1.0_f32; 37];
        logits[0] = f32::NAN;
        logits[7] = 15.5;
        logits[19] = f32::NAN;
        logits[22] = 15.5;
        assert_eq!(argmax_f32_neon(&logits), crate::argmax_f32_scalar(&logits));
        assert_eq!(argmax_f32_neon(&[f32::NAN; 8]), None);
        assert_eq!(argmax_f32_neon(&[]), None);

        let mut sw_ref = vec![0.0_f32; 67];
        let mut sw_got = vec![0.0_f32; 67];
        crate::swiglu_f32_scalar(&mut sw_ref, &a, &b).expect("scalar swiglu");
        swiglu_f32_neon(&mut sw_got, &a, &b);
        for (r, g) in sw_ref.iter().zip(&sw_got) {
            assert!((r - g).abs() < 1e-3, "swiglu {r} vs {g}");
        }

        // 2. Bit-exact FCVTAS quantizers
        let blk_in: [f32; 32] = core::array::from_fn(|i| {
            if i == 5 {
                f32::NAN
            } else if i == 11 {
                f32::INFINITY
            } else {
                (i as f32 - 15.5) * 0.37
            }
        });
        let mut q_ref = [0_i8; 32];
        let mut q_got = [0_i8; 32];
        let (scale_ref, sum_ref) = crate::repack::quantize_block32_scalar(&blk_in, &mut q_ref);
        let (scale_got, sum_got) = quantize_block32_neon(&blk_in, &mut q_got);
        assert_eq!(
            q_ref, q_got,
            "FCVTAS block32 must match f32::round bit-for-bit"
        );
        assert!((scale_ref - scale_got).abs() < 1e-6);
        assert!((sum_ref - sum_got).abs() < 1e-4);

        let mut q8k_got = BlockQ8K::ZERO;
        let q8k_in: Vec<f32> = (0..256).map(|i| (i as f32 - 127.5) * 0.05).collect();
        quantize_block_q8_k_neon(&q8k_in, &mut q8k_got);
        assert!(q8k_got.d > 0.0);
        for sb in 0..16 {
            let expected: i16 = q8k_got.qs[sb * 16..(sb + 1) * 16]
                .iter()
                .map(|&v| i16::from(v))
                .sum();
            assert_eq!(q8k_got.bsums[sb], expected);
        }

        // 3. Bit-exact I8MM SMMLA 8x8x16 tile dot vs scalar oracle across active_m = 1..=8
        let mut at = [0_i8; TILE_BYTES * 2];
        let mut bt = [0_i8; TILE_BYTES * 2];
        for (i, slot) in at.iter_mut().enumerate() {
            *slot = ((i as i32 * 17 + 3) % 251 - 125) as i8;
        }
        for (i, slot) in bt.iter_mut().enumerate() {
            *slot = ((i as i32 * 31 + 7) % 241 - 120) as i8;
        }
        for active_m in 1..=TILE_M {
            let mut c_ref = [0_i32; TILE_C];
            let mut c_got = [0_i32; TILE_C];
            crate::ime::tile_dot_scalar_rows(&at, &bt, 2, active_m, &mut c_ref);
            tile_dot_i8mm_8x8x16(&at, &bt, 2, active_m, &mut c_got);
            assert_eq!(c_ref, c_got, "I8MM SMMLA mismatch for active_m={active_m}");
        }

        // 4. Q8_0 / Q4_0 / Q4_K_M / Q5_K / Q6_K SDOT dot parity
        let x8: Vec<BlockQ8_0> = (0..2)
            .map(|bi| {
                let mut blk = BlockQ8_0::ZERO;
                let vals: Vec<f32> = (0..32)
                    .map(|i| ((bi * 32 + i) as f32 - 31.0) * 0.1)
                    .collect();
                quantize_block_q8_0_neon(&vals, &mut blk);
                blk
            })
            .collect();
        let mut w_q8 = vec![0_u8; 2 * Q8_0_BLOCK_BYTES];
        let mut w_q4 = vec![0_u8; 2 * Q4_0_BLOCK_BYTES];
        for bi in 0..2 {
            let b8 = &mut w_q8[bi * Q8_0_BLOCK_BYTES..(bi + 1) * Q8_0_BLOCK_BYTES];
            b8[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
            for l in 0..32 {
                b8[2 + l] = ((bi * 7 + l) as i8 % 15 - 7).to_ne_bytes()[0];
            }
            let b4 = &mut w_q4[bi * Q4_0_BLOCK_BYTES..(bi + 1) * Q4_0_BLOCK_BYTES];
            b4[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
            for l in 0..16 {
                b4[2 + l] = (((l * 3 + bi) % 16) as u8) | ((((l * 5 + bi) % 16) as u8) << 4);
            }
        }
        let s_q8 = dot_q8_0_q8_0_row_aarch64(&w_q8, &x8);
        let r_q8: f32 = w_q8
            .chunks_exact(Q8_0_BLOCK_BYTES)
            .zip(&x8)
            .map(|(wb, xb)| {
                let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
                let dot: i32 = (0..32)
                    .map(|l| i32::from(i8::from_ne_bytes([wb[2 + l]])) * i32::from(xb.qs[l]))
                    .sum();
                i32_to_f32(dot) * (dw * xb.d)
            })
            .sum();
        assert!((s_q8 - r_q8).abs() < 1e-4, "q8_0 {s_q8} vs {r_q8}");

        let s_q4 = dot_q4_0_q8_0_row_aarch64(&w_q4, &x8);
        let r_q4: f32 = w_q4
            .chunks_exact(Q4_0_BLOCK_BYTES)
            .zip(&x8)
            .map(|(wb, xb)| {
                let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
                let dot: i32 = (0..16)
                    .map(|l| {
                        let b = wb[2 + l];
                        (i32::from(b & 0x0F) - 8) * i32::from(xb.qs[l])
                            + (i32::from(b >> 4) - 8) * i32::from(xb.qs[16 + l])
                    })
                    .sum();
                i32_to_f32(dot) * (dw * xb.d)
            })
            .sum();
        assert!((s_q4 - r_q4).abs() < 1e-4, "q4_0 {s_q4} vs {r_q4}");

        let x8k = [q8k_got];
        let mut w_q4k = [0_u8; Q4_K_M_BLOCK_BYTES];
        w_q4k[0..2].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
        w_q4k[2..4].copy_from_slice(&0x3400_u16.to_le_bytes()); // 0.25
        for (i, s) in w_q4k[4..16].iter_mut().enumerate() {
            *s = ((i * 5 + 3) % 63) as u8;
        }
        for (i, q) in w_q4k[16..144].iter_mut().enumerate() {
            *q = ((i * 29 + 11) % 256) as u8;
        }
        let g4k = dot_q4_k_q8_k_row_aarch64(&w_q4k, &x8k);
        let r4k = dot_q4_k_q8_k_block_fallback(&w_q4k, &x8k[0]);
        assert!((g4k - r4k).abs() < 1e-3, "q4_k {g4k} vs {r4k}");

        let mut w_q5k = [0_u8; Q5_K_BLOCK_BYTES];
        w_q5k[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        w_q5k[2..4].copy_from_slice(&0x3400_u16.to_le_bytes());
        for (i, s) in w_q5k[4..16].iter_mut().enumerate() {
            *s = ((i * 7 + 1) % 63) as u8;
        }
        for (i, b) in w_q5k[16..176].iter_mut().enumerate() {
            *b = ((i * 37 + 9) % 256) as u8;
        }
        let g5k = dot_q5_k_q8_k_row_aarch64(&w_q5k, &x8k);
        let r5k = dot_q5_k_q8_k_block_fallback(&w_q5k, &x8k[0]);
        assert!((g5k - r5k).abs() < 1e-3, "q5_k {g5k} vs {r5k}");

        let mut w_q6k = [0_u8; Q6_K_BLOCK_BYTES];
        w_q6k[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
        for (i, b) in w_q6k[0..208].iter_mut().enumerate() {
            *b = ((i * 41 + 13) % 256) as u8;
        }
        let g6k = dot_q6_k_q8_k_row_aarch64(&w_q6k, &x8k);
        let r6k = dot_q6_k_q8_k_block_fallback(&w_q6k, &x8k[0]);
        assert!((g6k - r6k).abs() < 1e-3, "q6_k {g6k} vs {r6k}");
    }
}

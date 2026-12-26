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
    float32x4_t, int8x16_t, int16x8_t, int32x4_t, uint16x4_t, uint16x8_t, uint32x4_t, vabsq_f32,
    vaddq_f32, vaddq_s32, vaddvq_f32, vaddvq_s32, vandq_u8, vandq_u32, vbslq_f32, vcgeq_f32,
    vcleq_f32, vcltq_f32, vcombine_s8, vcvtaq_s32_f32, vcvtq_f32_s32, vcvtq_f32_u32, vdivq_f32,
    vdupq_n_f32, vdupq_n_s8, vdupq_n_s16, vdupq_n_s32, vdupq_n_u8, vdupq_n_u32, vfmaq_f32,
    vfmaq_n_f32, vfmsq_f32, vget_high_s8, vget_high_s16, vget_high_u8, vget_high_u16, vget_low_s8,
    vget_low_s16, vget_low_u8, vget_low_u16, vld1_u8, vld1q_f32, vld1q_s8, vld1q_s32, vld1q_u8,
    vmaxq_f32, vmaxq_u32, vmaxvq_f32, vmaxvq_u32, vminq_f32, vmlal_s8, vmovl_s8, vmovl_s16,
    vmovl_u8, vmovl_u16, vmovn_s16, vmovn_s32, vmulq_f32, vmulq_n_f32, vnegq_f32, vorrq_u8,
    vpaddlq_s16, vpaddq_s32, vreinterpret_u16_u8, vreinterpretq_f32_s32, vreinterpretq_f32_u8,
    vreinterpretq_f32_u32, vreinterpretq_s8_s64, vreinterpretq_s8_u8, vreinterpretq_s64_s8,
    vreinterpretq_u16_u8, vreinterpretq_u32_f32, vshll_n_u16, vshlq_n_s32, vshlq_n_u8, vshrq_n_u8,
    vshrq_n_u32, vst1q_f32, vst1q_s8, vst1q_s32, vsubq_s8, vtstq_u8, vzip1q_s64, vzip2q_s64,
};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use std::sync::OnceLock;

#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::ime::{TILE_BYTES, TILE_C, TILE_K, TILE_M, TILE_N, TQ2_0_BLOCK_BYTES};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::quant::{
    I2_S_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
    f16_to_f32_finite_fast,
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

/// Checks whether every `f32` element in `slice` is finite (`!NaN && !±Inf`) using 4x-unrolled
/// `NEON` bitwise IEEE-754 exponent masking.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn is_slice_finite_neon(slice: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7F80_0000;
    let len = slice.len();
    if len == 0 {
        return true;
    }
    // SAFETY: Loop reads strictly `< len` elements via valid `vld1q_f32`; NEON is mandatory on aarch64.
    unsafe {
        let mask = vdupq_n_u32(EXP_MASK);
        let mut max0 = vdupq_n_u32(0);
        let mut max1 = vdupq_n_u32(0);
        let mut max2 = vdupq_n_u32(0);
        let mut max3 = vdupq_n_u32(0);
        let ptr = slice.as_ptr();
        let mut i = 0_usize;
        while i + 16 <= len {
            let e0 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i))), mask);
            let e1 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 4))), mask);
            let e2 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 8))), mask);
            let e3 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 12))), mask);
            max0 = vmaxq_u32(max0, e0);
            max1 = vmaxq_u32(max1, e1);
            max2 = vmaxq_u32(max2, e2);
            max3 = vmaxq_u32(max3, e3);
            i += 16;
        }
        while i + 4 <= len {
            let e0 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i))), mask);
            max0 = vmaxq_u32(max0, e0);
            i += 4;
        }
        let combined = vmaxq_u32(vmaxq_u32(max0, max1), vmaxq_u32(max2, max3));
        if vmaxvq_u32(combined) >= EXP_MASK {
            return false;
        }
        while i < len {
            if (*ptr.add(i)).to_bits() & EXP_MASK == EXP_MASK {
                return false;
            }
            i += 1;
        }
        true
    }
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
    if m < 2 || n < 8 || k < 16 {
        return false;
    }
    if a.len() < m.saturating_mul(k)
        || b_nk.len() < n.saturating_mul(k)
        || c.len() < m.saturating_mul(n)
    {
        return false;
    }
    if !is_slice_finite_neon(&a[..m * k]) || !is_slice_finite_neon(&b_nk[..n * k]) {
        return false;
    }
    sgemm_nt_accelerate_prevalidated_b(m, n, k, a, b_nk, c)
}

/// Variant of [`sgemm_nt_accelerate`] for callers whose `a` and `b_nk` buffers are already
/// verified or guaranteed finite (e.g., immediately produced by finite-clamping dequantizers).
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::many_single_char_names)]
pub(crate) fn sgemm_nt_accelerate_prevalidated_b(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_nk: &[f32],
    c: &mut [f32],
) -> bool {
    if m < 2 || n < 8 || k < 16 {
        return false;
    }
    if a.len() < m.saturating_mul(k)
        || b_nk.len() < n.saturating_mul(k)
        || c.len() < m.saturating_mul(n)
    {
        return false;
    }
    // SAFETY: Slice lengths and minimum dimensions verified immediately above; `a`, `b_nk`, and `c`
    // are disjoint contiguous `f32` slices conforming to row-major `CblasNoTrans x CblasTrans`.
    unsafe {
        sgemm_nt_accelerate_prevalidated_ldc(
            m,
            n,
            k,
            a.as_ptr(),
            k,
            b_nk.as_ptr(),
            k,
            c.as_mut_ptr(),
            n,
        )
    }
}

/// Executes `C[m, n] = alpha * A[m, k] * B[k, n]` (row-major `NoTrans x NoTrans`) via macOS
/// `Accelerate.framework` `cblas_sgemm` (`SME2`).
///
/// # Safety
/// Caller must guarantee `a_ptr`, `b_ptr`, and `c_ptr` are valid, disjoint (`c_ptr` writable),
/// contain only finite `f32` values, and cover `[m, lda]`, `[k, ldb]`, `[m, ldc]`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::similar_names
)]
pub(crate) unsafe fn sgemm_nn_accelerate_prevalidated(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) -> bool {
    const CBLAS_ROW_MAJOR: core::ffi::c_int = 101;
    const CBLAS_NO_TRANS: core::ffi::c_int = 111;
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let (Ok(mi), Ok(ni), Ok(ki), Ok(ldai), Ok(ldbi), Ok(ldci)) = (
        i32::try_from(m),
        i32::try_from(n),
        i32::try_from(k),
        i32::try_from(lda),
        i32::try_from(ldb),
        i32::try_from(ldc),
    ) else {
        return false;
    };
    // SAFETY: Caller upholds pointer validity/disjointness/finiteness; `c_int` bounds verified.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            mi,
            ni,
            ki,
            alpha,
            a_ptr,
            ldai,
            b_ptr,
            ldbi,
            0.0_f32,
            c_ptr,
            ldci,
        );
    }
    true
}

/// Executes `C[m, n] = alpha * A[m, k] * B[n, k]^T` (row-major `NoTrans x Trans`) via macOS
/// `Accelerate.framework` `cblas_sgemm` (`SME2`).
///
/// # Safety
/// Caller must guarantee `a_ptr`, `b_ptr`, and `c_ptr` are valid, disjoint (`c_ptr` writable),
/// contain only finite `f32` values, and cover `[m, lda]`, `[n, ldb]`, `[m, ldc]`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::similar_names
)]
pub(crate) unsafe fn sgemm_nt_accelerate_alpha_prevalidated(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) -> bool {
    const CBLAS_ROW_MAJOR: core::ffi::c_int = 101;
    const CBLAS_NO_TRANS: core::ffi::c_int = 111;
    const CBLAS_TRANS: core::ffi::c_int = 112;
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let (Ok(mi), Ok(ni), Ok(ki), Ok(ldai), Ok(ldbi), Ok(ldci)) = (
        i32::try_from(m),
        i32::try_from(n),
        i32::try_from(k),
        i32::try_from(lda),
        i32::try_from(ldb),
        i32::try_from(ldc),
    ) else {
        return false;
    };
    // SAFETY: Caller upholds pointer validity/disjointness/finiteness; `c_int` bounds verified.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            mi,
            ni,
            ki,
            alpha,
            a_ptr,
            ldai,
            b_ptr,
            ldbi,
            0.0_f32,
            c_ptr,
            ldci,
        );
    }
    true
}

/// `NEON`-accelerated `RWKV-7` state matrix row update:
/// `s[j] = s[j] * clamp(w[j], 0, 1) + sa_i * b[j] + v_i * k[j]`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::many_single_char_names, clippy::similar_names)]
pub(crate) fn rwkv7_state_row_update_neon(
    s_row: &mut [f32],
    w_h: &[f32],
    b_h: &[f32],
    k_h: &[f32],
    sa_i: f32,
    v_i: f32,
) {
    let len = s_row.len().min(w_h.len()).min(b_h.len()).min(k_h.len());
    // SAFETY: Loop processes strictly `< len` elements across all four slices.
    unsafe {
        let v_zero = vdupq_n_f32(0.0);
        let v_one = vdupq_n_f32(1.0);
        let v_sa = vdupq_n_f32(sa_i);
        let v_vi = vdupq_n_f32(v_i);
        let ps = s_row.as_mut_ptr();
        let pw = w_h.as_ptr();
        let pb = b_h.as_ptr();
        let pk = k_h.as_ptr();
        let mut i = 0_usize;
        while i + 4 <= len {
            let s = vld1q_f32(ps.add(i));
            let w = vminq_f32(vmaxq_f32(vld1q_f32(pw.add(i)), v_zero), v_one);
            let b = vld1q_f32(pb.add(i));
            let k = vld1q_f32(pk.add(i));
            let res = vfmaq_f32(vfmaq_f32(vmulq_f32(s, w), v_sa, b), v_vi, k);
            vst1q_f32(ps.add(i), res);
            i += 4;
        }
        while i < len {
            let wc = w_h[i].clamp(0.0_f32, 1.0_f32);
            s_row[i] = (s_row[i] * wc) + (sa_i * b_h[i]) + (v_i * k_h[i]);
            i += 1;
        }
    }
}

/// Executes `Conv1D(k=3, pad=1, stride=stride) + bias + GELU_tanh` via `im2col` + macOS
/// `Accelerate` `cblas_sgemm` (`SME2`) + `NEON` `GELU`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_k3_gelu_accelerate(
    out: &mut [f32],
    input: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    stride: usize,
    out_len: usize,
) -> bool {
    let k_dim = in_channels.saturating_mul(3);
    if out_channels < 8 || k_dim < 16 || out_len < 8 {
        return false;
    }
    let Some(col_len) = k_dim.checked_mul(out_len) else {
        return false;
    };
    // Keep tiny test/control convolutions strictly zero-allocation via direct loops.
    if col_len < 4096 {
        return false;
    }
    thread_local! {
        static TLS_IM2COL: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
    }
    let ok = TLS_IM2COL.with(|cell| {
        let Ok(mut col) = cell.try_borrow_mut() else {
            return false;
        };
        if col.len() < col_len {
            col.resize(col_len, 0.0_f32);
        }
        let col_slice = &mut col[..col_len];
        for ic in 0..in_channels {
            let in_row = &input[ic * in_len..(ic + 1) * in_len];
            let r0_off = (ic * 3) * out_len;
            let r1_off = (ic * 3 + 1) * out_len;
            let r2_off = (ic * 3 + 2) * out_len;
            for t_out in 0..out_len {
                let center = t_out * stride;
                col_slice[r0_off + t_out] = if center > 0 { in_row[center - 1] } else { 0.0 };
                col_slice[r1_off + t_out] = in_row[center];
                col_slice[r2_off + t_out] = if center + 1 < in_len {
                    in_row[center + 1]
                } else {
                    0.0
                };
            }
        }
        // `weight` is [out_channels, in_channels * 3], `col` is [in_channels * 3, out_len] -> `out` is [out_channels, out_len].
        // SAFETY: Caller (`validate_conv1d_k3_args`) validated exact bounds and finiteness of all inputs.
        unsafe {
            sgemm_nn_accelerate_prevalidated(
                out_channels,
                out_len,
                k_dim,
                1.0,
                weight.as_ptr(),
                k_dim,
                col_slice.as_ptr(),
                out_len,
                out.as_mut_ptr(),
                out_len,
            )
        }
    });
    if !ok {
        return false;
    }
    // Add bias and run vectorized NEON GELU in-place per output channel row.
    for (oc, out_row) in out.chunks_exact_mut(out_len).enumerate() {
        let b = bias[oc];
        if b != 0.0 {
            // SAFETY: `out_row.len() == out_len` and loop bounds stay strictly `< out_len`.
            unsafe {
                let vb = vdupq_n_f32(b);
                let po = out_row.as_mut_ptr();
                let mut i = 0_usize;
                while i + 4 <= out_len {
                    vst1q_f32(po.add(i), vaddq_f32(vld1q_f32(po.add(i)), vb));
                    i += 4;
                }
                while i < out_len {
                    *po.add(i) += b;
                    i += 1;
                }
            }
        }
        gelu_inplace_f32_neon(out_row);
    }
    true
}

/// Evaluates unmasked bidirectional multi-head scaled dot-product attention via Rayon per-head
/// parallelism and macOS `Accelerate` `cblas_sgemm` (`SME2`).
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bidirectional_attention_accelerate(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
) -> bool {
    use rayon::prelude::*;
    #[derive(Clone, Copy)]
    struct SendPtr(*mut f32);
    // SAFETY: Each Rayon task writes strictly disjoint head slice columns `[h * head_dim..(h+1) * head_dim]`.
    unsafe impl Send for SendPtr {}
    // SAFETY: Same disjoint-head-column invariant.
    unsafe impl Sync for SendPtr {}

    if seq_len < 16 || head_dim < 16 || !scale.is_finite() {
        return false;
    }
    if !is_slice_finite_neon(q) || !is_slice_finite_neon(k) || !is_slice_finite_neon(v) {
        return false;
    }
    let hidden = n_heads * head_dim;
    let out_ptr = SendPtr(out.as_mut_ptr());

    let run_head = |h: usize| -> bool {
        let mut q_h = vec![0.0_f32; seq_len * head_dim];
        let mut k_h = vec![0.0_f32; seq_len * head_dim];
        let mut v_h = vec![0.0_f32; seq_len * head_dim];
        let mut scores = vec![0.0_f32; seq_len * seq_len];
        let mut o_h = vec![0.0_f32; seq_len * head_dim];
        for t in 0..seq_len {
            let src_off = t * hidden + h * head_dim;
            let dst_off = t * head_dim;
            q_h[dst_off..dst_off + head_dim].copy_from_slice(&q[src_off..src_off + head_dim]);
            k_h[dst_off..dst_off + head_dim].copy_from_slice(&k[src_off..src_off + head_dim]);
            v_h[dst_off..dst_off + head_dim].copy_from_slice(&v[src_off..src_off + head_dim]);
        }
        // SAFETY: `q_h`, `k_h`, `scores` are contiguous finite buffers of matching sizes.
        if !unsafe {
            sgemm_nt_accelerate_alpha_prevalidated(
                seq_len,
                seq_len,
                head_dim,
                scale,
                q_h.as_ptr(),
                head_dim,
                k_h.as_ptr(),
                head_dim,
                scores.as_mut_ptr(),
                seq_len,
            )
        } {
            return false;
        }
        for row in scores.chunks_exact_mut(seq_len) {
            let mut max_s = f32::NEG_INFINITY;
            for &s in row.iter() {
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0_f32;
            for s in row.iter_mut() {
                let w = (*s - max_s).exp();
                *s = w;
                sum += w;
            }
            #[allow(clippy::cast_precision_loss)]
            let inv = if sum > 0.0 && sum.is_finite() {
                1.0 / sum
            } else {
                1.0 / (seq_len as f32)
            };
            for s in row.iter_mut() {
                *s *= inv;
            }
        }
        // SAFETY: `scores`, `v_h`, `o_h` are contiguous finite buffers of matching sizes.
        if !unsafe {
            sgemm_nn_accelerate_prevalidated(
                seq_len,
                head_dim,
                seq_len,
                1.0,
                scores.as_ptr(),
                seq_len,
                v_h.as_ptr(),
                head_dim,
                o_h.as_mut_ptr(),
                head_dim,
            )
        } {
            return false;
        }
        let op = out_ptr;
        for t in 0..seq_len {
            let dst_off = t * hidden + h * head_dim;
            let src_off = t * head_dim;
            // SAFETY: Column slice `[h * head_dim .. (h + 1) * head_dim]` is disjoint per head `h`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    o_h.as_ptr().add(src_off),
                    op.0.add(dst_off),
                    head_dim,
                );
            }
        }
        true
    };

    if n_heads > 1 && rayon::current_num_threads() > 1 {
        (0..n_heads).into_par_iter().all(run_head)
    } else {
        (0..n_heads).all(run_head)
    }
}

/// Evaluates `DeBERTa-v3` disentangled multi-head attention (`c2c + c2p + p2c`) via Rayon per-head
/// parallelism and macOS `Accelerate` `cblas_sgemm` (`SME2`).
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub(crate) fn deberta_disentangled_attention_accelerate(
    out: &mut [f32],
    q_content: &[f32],
    k_content: &[f32],
    v_content: &[f32],
    q_pos: &[f32],
    k_pos: &[f32],
    rel_pos_buckets: &[usize],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
) -> bool {
    use rayon::prelude::*;
    #[derive(Clone, Copy)]
    struct SendPtr(*mut f32);
    // SAFETY: Each Rayon task writes strictly disjoint head columns `[h * head_dim..(h + 1) * head_dim]`.
    unsafe impl Send for SendPtr {}
    // SAFETY: Same disjoint-head-column invariant.
    unsafe impl Sync for SendPtr {}

    let hidden = n_heads * head_dim;
    let num_buckets = k_pos.len() / hidden;
    if seq_len < 8 || head_dim < 16 || num_buckets < 8 || !scale.is_finite() {
        return false;
    }
    if q_pos.len() != k_pos.len()
        || !is_slice_finite_neon(q_content)
        || !is_slice_finite_neon(k_content)
        || !is_slice_finite_neon(v_content)
        || !is_slice_finite_neon(q_pos)
        || !is_slice_finite_neon(k_pos)
    {
        return false;
    }
    let out_ptr = SendPtr(out.as_mut_ptr());

    let run_head = |h: usize| -> bool {
        let mut q_h = vec![0.0_f32; seq_len * head_dim];
        let mut k_h = vec![0.0_f32; seq_len * head_dim];
        let mut v_h = vec![0.0_f32; seq_len * head_dim];
        let mut qp_h = vec![0.0_f32; num_buckets * head_dim];
        let mut kp_h = vec![0.0_f32; num_buckets * head_dim];
        for t in 0..seq_len {
            let src_off = t * hidden + h * head_dim;
            let dst_off = t * head_dim;
            q_h[dst_off..dst_off + head_dim]
                .copy_from_slice(&q_content[src_off..src_off + head_dim]);
            k_h[dst_off..dst_off + head_dim]
                .copy_from_slice(&k_content[src_off..src_off + head_dim]);
            v_h[dst_off..dst_off + head_dim]
                .copy_from_slice(&v_content[src_off..src_off + head_dim]);
        }
        for b in 0..num_buckets {
            let src_off = b * hidden + h * head_dim;
            let dst_off = b * head_dim;
            qp_h[dst_off..dst_off + head_dim].copy_from_slice(&q_pos[src_off..src_off + head_dim]);
            kp_h[dst_off..dst_off + head_dim].copy_from_slice(&k_pos[src_off..src_off + head_dim]);
        }
        let mut scores = vec![0.0_f32; seq_len * seq_len];
        let mut c2p = vec![0.0_f32; seq_len * num_buckets];
        let mut p2c = vec![0.0_f32; seq_len * num_buckets];
        let mut o_h = vec![0.0_f32; seq_len * head_dim];
        // SAFETY: All matrices are contiguous, finite, and sized per `seq_len`, `num_buckets`, `head_dim`.
        unsafe {
            if !sgemm_nt_accelerate_alpha_prevalidated(
                seq_len,
                seq_len,
                head_dim,
                1.0,
                q_h.as_ptr(),
                head_dim,
                k_h.as_ptr(),
                head_dim,
                scores.as_mut_ptr(),
                seq_len,
            ) || !sgemm_nt_accelerate_alpha_prevalidated(
                seq_len,
                num_buckets,
                head_dim,
                1.0,
                q_h.as_ptr(),
                head_dim,
                kp_h.as_ptr(),
                head_dim,
                c2p.as_mut_ptr(),
                num_buckets,
            ) || !sgemm_nt_accelerate_alpha_prevalidated(
                seq_len,
                num_buckets,
                head_dim,
                1.0,
                k_h.as_ptr(),
                head_dim,
                qp_h.as_ptr(),
                head_dim,
                p2c.as_mut_ptr(),
                num_buckets,
            ) {
                return false;
            }
        }
        for i in 0..seq_len {
            let row = &mut scores[i * seq_len..(i + 1) * seq_len];
            let c2p_row = &c2p[i * num_buckets..(i + 1) * num_buckets];
            let mut max_s = f32::NEG_INFINITY;
            for (j, slot) in row.iter_mut().enumerate() {
                let bij = rel_pos_buckets[i * seq_len + j];
                let bji = rel_pos_buckets[j * seq_len + i];
                let val = (*slot + c2p_row[bij] + p2c[j * num_buckets + bji]) * scale;
                *slot = val;
                if val > max_s {
                    max_s = val;
                }
            }
            let mut sum = 0.0_f32;
            for s in row.iter_mut() {
                let w = (*s - max_s).exp();
                *s = w;
                sum += w;
            }
            #[allow(clippy::cast_precision_loss)]
            let inv = if sum > 0.0 && sum.is_finite() {
                1.0 / sum
            } else {
                1.0 / (seq_len as f32)
            };
            for s in row.iter_mut() {
                *s *= inv;
            }
        }
        // SAFETY: `scores`, `v_h`, and `o_h` are contiguous finite buffers.
        if !unsafe {
            sgemm_nn_accelerate_prevalidated(
                seq_len,
                head_dim,
                seq_len,
                1.0,
                scores.as_ptr(),
                seq_len,
                v_h.as_ptr(),
                head_dim,
                o_h.as_mut_ptr(),
                head_dim,
            )
        } {
            return false;
        }
        let op = out_ptr;
        for t in 0..seq_len {
            let dst_off = t * hidden + h * head_dim;
            let src_off = t * head_dim;
            // SAFETY: Disjoint column slice per head `h`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    o_h.as_ptr().add(src_off),
                    op.0.add(dst_off),
                    head_dim,
                );
            }
        }
        true
    };

    if n_heads > 1 && rayon::current_num_threads() > 1 {
        (0..n_heads).into_par_iter().all(run_head)
    } else {
        (0..n_heads).all(run_head)
    }
}

/// Executes `C[m, n] = A[m, k] * B[n, k]^T` with caller-supplied row strides `lda`, `ldb`, `ldc`
/// so panel-tiled callers write directly into disjoint output columns with zero copy.
///
/// # Safety
/// Caller must ensure `a_ptr`, `b_ptr`, and `c_ptr` are valid, disjoint (`c_ptr` writable),
/// contain only finite `f32` values in the read regions, and satisfy `lda >= k`, `ldb >= k`,
/// `ldc >= n`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::similar_names
)]
pub(crate) unsafe fn sgemm_nt_accelerate_prevalidated_ldc(
    m: usize,
    n: usize,
    k: usize,
    a_ptr: *const f32,
    lda: usize,
    b_ptr: *const f32,
    ldb: usize,
    c_ptr: *mut f32,
    ldc: usize,
) -> bool {
    const CBLAS_ROW_MAJOR: core::ffi::c_int = 101;
    const CBLAS_NO_TRANS: core::ffi::c_int = 111;
    const CBLAS_TRANS: core::ffi::c_int = 112;

    if m < 2 || n < 8 || k < 16 {
        return false;
    }
    let (Ok(mi), Ok(ni), Ok(ki), Ok(ldai), Ok(ldbi), Ok(ldci)) = (
        i32::try_from(m),
        i32::try_from(n),
        i32::try_from(k),
        i32::try_from(lda),
        i32::try_from(ldb),
        i32::try_from(ldc),
    ) else {
        return false;
    };
    // SAFETY: Preconditions upheld by caller and `c_int` bounds verified above.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            mi,
            ni,
            ki,
            1.0_f32,
            a_ptr,
            ldai,
            b_ptr,
            ldbi,
            0.0_f32,
            c_ptr,
            ldci,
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
            let k_f = vcvtq_f32_s32(k_i);
            let rem = vfmsq_f32(
                vfmsq_f32(vx, k_f, vdupq_n_f32(ln2_hi)),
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
            let exp_bits =
                vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_i, vdupq_n_s32(127))));
            let exp_x = vmulq_f32(poly, exp_bits);
            let silu = vdivq_f32(vg, vaddq_f32(v_one, exp_x));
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
            vget_low_s8(a),
            vget_low_s8(b),
        );
        let hi = vmlal_s8(
            vdupq_n_s32(0).let_ignore_i16(),
            vget_high_s8(a),
            vget_high_s8(b),
        );
        vaddq_s32(acc, vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)))
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
trait ZeroI16 {
    fn let_ignore_i16(self) -> int16x8_t;
}
#[cfg(all(target_arch = "aarch64", not(miri)))]
impl ZeroI16 for int32x4_t {
    #[inline]
    fn let_ignore_i16(self) -> int16x8_t {
        // SAFETY: Zero vector bit pattern is valid across `int16x8_t`.
        unsafe { vdupq_n_s16(0) }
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

/// `Q8_0 x Q8_0` 4-row dot sharing `x_blocks` loads across 4 weight rows with row-end reduction.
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
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q8_0_BLOCK_BYTES`.
    unsafe {
        let mut vacc0 = vdupq_n_f32(0.0);
        let mut vacc1 = vdupq_n_f32(0.0);
        let mut vacc2 = vdupq_n_f32(0.0);
        let mut vacc3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut off = 0_usize;
        for xb in x_blocks {
            if xb.d == 0.0 {
                off += Q8_0_BLOCK_BYTES;
                continue;
            }
            let xd = xb.d;
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);

            let d0 = f16_to_f32_finite_fast(u16::from_le_bytes([*w0, *w0.add(1)])) * xd;
            let d1 = f16_to_f32_finite_fast(u16::from_le_bytes([*w1, *w1.add(1)])) * xd;
            let d2 = f16_to_f32_finite_fast(u16::from_le_bytes([*w2, *w2.add(1)])) * xd;
            let d3 = f16_to_f32_finite_fast(u16::from_le_bytes([*w3, *w3.add(1)])) * xd;

            let a0 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w0.add(2).cast::<i8>()), x0),
                vld1q_s8(w0.add(18).cast::<i8>()),
                x1,
            );
            let a1 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w1.add(2).cast::<i8>()), x0),
                vld1q_s8(w1.add(18).cast::<i8>()),
                x1,
            );
            let a2 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w2.add(2).cast::<i8>()), x0),
                vld1q_s8(w2.add(18).cast::<i8>()),
                x1,
            );
            let a3 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w3.add(2).cast::<i8>()), x0),
                vld1q_s8(w3.add(18).cast::<i8>()),
                x1,
            );
            vacc0 = vfmaq_n_f32(vacc0, vcvtq_f32_s32(a0), d0);
            vacc1 = vfmaq_n_f32(vacc1, vcvtq_f32_s32(a1), d1);
            vacc2 = vfmaq_n_f32(vacc2, vcvtq_f32_s32(a2), d2);
            vacc3 = vfmaq_n_f32(vacc3, vcvtq_f32_s32(a3), d3);
            off += Q8_0_BLOCK_BYTES;
        }
        [
            vaddvq_f32(vacc0),
            vaddvq_f32(vacc1),
            vaddvq_f32(vacc2),
            vaddvq_f32(vacc3),
        ]
    }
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
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask_lo)), bias);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), bias);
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
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q4_0_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut vacc0 = vdupq_n_f32(0.0);
        let mut vacc1 = vdupq_n_f32(0.0);
        let mut vacc2 = vdupq_n_f32(0.0);
        let mut vacc3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut off = 0_usize;
        for xb in x_blocks {
            if xb.d == 0.0 {
                off += Q4_0_BLOCK_BYTES;
                continue;
            }
            let xd = xb.d;
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);

            let d0 = f16_to_f32_finite_fast(u16::from_le_bytes([*w0, *w0.add(1)])) * xd;
            let d1 = f16_to_f32_finite_fast(u16::from_le_bytes([*w1, *w1.add(1)])) * xd;
            let d2 = f16_to_f32_finite_fast(u16::from_le_bytes([*w2, *w2.add(1)])) * xd;
            let d3 = f16_to_f32_finite_fast(u16::from_le_bytes([*w3, *w3.add(1)])) * xd;

            let q0 = vld1q_u8(w0.add(2));
            let a0 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), bias),
                    x0,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)), bias),
                x1,
            );
            let q1 = vld1q_u8(w1.add(2));
            let a1 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)), bias),
                    x0,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)), bias),
                x1,
            );
            let q2 = vld1q_u8(w2.add(2));
            let a2 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, mask_lo)), bias),
                    x0,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q2)), bias),
                x1,
            );
            let q3 = vld1q_u8(w3.add(2));
            let a3 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, mask_lo)), bias),
                    x0,
                ),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q3)), bias),
                x1,
            );
            vacc0 = vfmaq_n_f32(vacc0, vcvtq_f32_s32(a0), d0);
            vacc1 = vfmaq_n_f32(vacc1, vcvtq_f32_s32(a1), d1);
            vacc2 = vfmaq_n_f32(vacc2, vcvtq_f32_s32(a2), d2);
            vacc3 = vfmaq_n_f32(vacc3, vcvtq_f32_s32(a3), d3);
            off += Q4_0_BLOCK_BYTES;
        }
        [
            vaddvq_f32(vacc0),
            vaddvq_f32(vacc1),
            vaddvq_f32(vacc2),
            vaddvq_f32(vacc3),
        ]
    }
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
                    vreinterpretq_s8_u8(vandq_u8(ql0, mask_lo)),
                    vld1q_s8(xp),
                ),
                vreinterpretq_s8_u8(vandq_u8(ql1, mask_lo)),
                vld1q_s8(xp.add(16)),
            );
            let s_hi_v = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql0)),
                    vld1q_s8(xp.add(32)),
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql1)),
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

/// `Q4_K_M x Q8_K` true shared-activation 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_k_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q4_k_q8_k_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_q4_k_q8_k_row_aarch64(r0, x_blocks),
            dot_q4_k_q8_k_row_aarch64(r1, x_blocks),
            dot_q4_k_q8_k_row_aarch64(r2, x_blocks),
            dot_q4_k_q8_k_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::similar_names)]
unsafe fn dot_q4_k_q8_k_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let rows = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q4_K_M_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q4_K_M_BLOCK_BYTES;
                continue;
            }
            let mut d_r = [0.0_f32; 4];
            let mut dm_r = [0.0_f32; 4];
            let mut sc_r = [[0_u8; 8]; 4];
            let mut mn_r = [[0_u8; 8]; 4];
            let mut sumi = [0_i32; 4];
            let mut summ = [0_i32; 4];
            for k in 0..4 {
                let wb = core::slice::from_raw_parts(rows[k].add(off), Q4_K_M_BLOCK_BYTES);
                let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
                let dm = f16_to_f32_finite_fast(u16::from_le_bytes([wb[2], wb[3]]));
                d_r[k] = d * xd;
                dm_r[k] = dm * xd;
                let (sc, mn) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
                sc_r[k] = sc;
                mn_r[k] = mn;
            }
            for chunk in 0..4 {
                let is = chunk * 2;
                let xp = xb.qs.as_ptr().add(chunk * 64);
                let x0 = vld1q_s8(xp);
                let x1 = vld1q_s8(xp.add(16));
                let x2 = vld1q_s8(xp.add(32));
                let x3 = vld1q_s8(xp.add(48));
                let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
                let bsum_hi =
                    i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
                for k in 0..4 {
                    let qp = rows[k].add(off + 16 + chunk * 32);
                    let ql0 = vld1q_u8(qp);
                    let ql1 = vld1q_u8(qp.add(16));
                    let slo = sdot_i8x16(
                        sdot_i8x16(
                            vdupq_n_s32(0),
                            vreinterpretq_s8_u8(vandq_u8(ql0, mask_lo)),
                            x0,
                        ),
                        vreinterpretq_s8_u8(vandq_u8(ql1, mask_lo)),
                        x1,
                    );
                    let shi = sdot_i8x16(
                        sdot_i8x16(
                            vdupq_n_s32(0),
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql0)),
                            x2,
                        ),
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql1)),
                        x3,
                    );
                    sumi[k] += i32::from(sc_r[k][is]) * vaddvq_s32(slo)
                        + i32::from(sc_r[k][is + 1]) * vaddvq_s32(shi);
                    summ[k] +=
                        i32::from(mn_r[k][is]) * bsum_lo + i32::from(mn_r[k][is + 1]) * bsum_hi;
                }
            }
            for k in 0..4 {
                acc[k] += d_r[k] * i32_to_f32(sumi[k]) - dm_r[k] * i32_to_f32(summ[k]);
            }
            off += Q4_K_M_BLOCK_BYTES;
        }
    }
    acc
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
            let hb0_lo = vandq_u8(vtstq_u8(qh0, u1), bit16);
            let hb1_lo = vandq_u8(vtstq_u8(qh1, u1), bit16);
            let hb0_hi = vandq_u8(vtstq_u8(qh0, u2), bit16);
            let hb1_hi = vandq_u8(vtstq_u8(qh1, u2), bit16);
            let w0_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), hb0_lo));
            let w1_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), hb1_lo));
            let w0_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), hb0_hi));
            let w1_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), hb1_hi));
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

/// `Q5_K x Q8_K` true shared-activation 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q5_k_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q5_k_q8_k_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_q5_k_q8_k_row_aarch64(r0, x_blocks),
            dot_q5_k_q8_k_row_aarch64(r1, x_blocks),
            dot_q5_k_q8_k_row_aarch64(r2, x_blocks),
            dot_q5_k_q8_k_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::similar_names)]
unsafe fn dot_q5_k_q8_k_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let rows = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q5_K_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q5_K_BLOCK_BYTES;
                continue;
            }
            let mut d_r = [0.0_f32; 4];
            let mut dm_r = [0.0_f32; 4];
            let mut sc_r = [[0_u8; 8]; 4];
            let mut mn_r = [[0_u8; 8]; 4];
            let mut qh0_r = [vdupq_n_u8(0); 4];
            let mut qh1_r = [vdupq_n_u8(0); 4];
            let mut sumi = [0_i32; 4];
            let mut summ = [0_i32; 4];
            for k in 0..4 {
                let wb = core::slice::from_raw_parts(rows[k].add(off), Q5_K_BLOCK_BYTES);
                d_r[k] = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]])) * xd;
                dm_r[k] = f16_to_f32_finite_fast(u16::from_le_bytes([wb[2], wb[3]])) * xd;
                let (sc, mn) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
                sc_r[k] = sc;
                mn_r[k] = mn;
                qh0_r[k] = vld1q_u8(rows[k].add(off + 16));
                qh1_r[k] = vld1q_u8(rows[k].add(off + 32));
            }
            for chunk in 0..4 {
                let is = chunk * 2;
                let u1 = vdupq_n_u8(1_u8 << (chunk * 2));
                let u2 = vdupq_n_u8(2_u8 << (chunk * 2));
                let xp = xb.qs.as_ptr().add(chunk * 64);
                let x0 = vld1q_s8(xp);
                let x1 = vld1q_s8(xp.add(16));
                let x2 = vld1q_s8(xp.add(32));
                let x3 = vld1q_s8(xp.add(48));
                let bsum_lo = i32::from(xb.bsums[chunk * 4]) + i32::from(xb.bsums[chunk * 4 + 1]);
                let bsum_hi =
                    i32::from(xb.bsums[chunk * 4 + 2]) + i32::from(xb.bsums[chunk * 4 + 3]);
                for k in 0..4 {
                    let qp = rows[k].add(off + 48 + chunk * 32);
                    let ql0 = vld1q_u8(qp);
                    let ql1 = vld1q_u8(qp.add(16));
                    let hb0_lo = vandq_u8(vtstq_u8(qh0_r[k], u1), bit16);
                    let hb1_lo = vandq_u8(vtstq_u8(qh1_r[k], u1), bit16);
                    let hb0_hi = vandq_u8(vtstq_u8(qh0_r[k], u2), bit16);
                    let hb1_hi = vandq_u8(vtstq_u8(qh1_r[k], u2), bit16);
                    let w0_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), hb0_lo));
                    let w1_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), hb1_lo));
                    let w0_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), hb0_hi));
                    let w1_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), hb1_hi));
                    let slo = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w0_lo, x0), w1_lo, x1);
                    let shi = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w0_hi, x2), w1_hi, x3);
                    sumi[k] += i32::from(sc_r[k][is]) * vaddvq_s32(slo)
                        + i32::from(sc_r[k][is + 1]) * vaddvq_s32(shi);
                    summ[k] +=
                        i32::from(mn_r[k][is]) * bsum_lo + i32::from(mn_r[k][is + 1]) * bsum_hi;
                }
            }
            for k in 0..4 {
                acc[k] += d_r[k] * i32_to_f32(sumi[k]) - dm_r[k] * i32_to_f32(summ[k]);
            }
            off += Q5_K_BLOCK_BYTES;
        }
    }
    acc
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
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(b_lo, mask_lo),
                        vshlq_n_u8::<4>(vandq_u8(hb, mask_2)),
                    )),
                    bias32,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(b_hi, mask_lo),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb), mask_2)),
                    )),
                    bias32,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(b_lo),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb), mask_2)),
                    )),
                    bias32,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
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

/// `Q6_K x Q8_K` true shared-activation 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q6_k_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q6_k_q8_k_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_q6_k_q8_k_row_aarch64(r0, x_blocks),
            dot_q6_k_q8_k_row_aarch64(r1, x_blocks),
            dot_q6_k_q8_k_row_aarch64(r2, x_blocks),
            dot_q6_k_q8_k_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q6_k_q8_k_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let mut acc = [0.0_f32; 4];
    let rows = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q6_K_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_2 = vdupq_n_u8(0x03);
        let bias32 = vdupq_n_s8(32);
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q6_K_BLOCK_BYTES;
                continue;
            }
            let mut d_r = [0.0_f32; 4];
            let mut sumi = [0_i32; 4];
            for k in 0..4 {
                let p = rows[k].add(off);
                d_r[k] =
                    f16_to_f32_finite_fast(u16::from_le_bytes([*p.add(208), *p.add(209)])) * xd;
            }
            for half_idx in 0..2 {
                let n = half_idx * 128;
                let q_lo_off = half_idx * 64;
                let q_hi_off = half_idx * 32;
                let sc_base = half_idx * 8;
                for is in 0..2 {
                    let l_base = is * 16;
                    let xp = xb.qs.as_ptr().add(n + l_base);
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(32));
                    let x2 = vld1q_s8(xp.add(64));
                    let x3 = vld1q_s8(xp.add(96));
                    for k in 0..4 {
                        if d_r[k] == 0.0 {
                            continue;
                        }
                        let p = rows[k].add(off);
                        let sc = p.add(192 + sc_base + is);
                        let sc1 = i32::from(i8::from_ne_bytes([*sc]));
                        let sc2 = i32::from(i8::from_ne_bytes([*sc.add(2)]));
                        let sc3 = i32::from(i8::from_ne_bytes([*sc.add(4)]));
                        let sc4 = i32::from(i8::from_ne_bytes([*sc.add(6)]));
                        let b_lo = vld1q_u8(p.add(q_lo_off + l_base));
                        let b_hi = vld1q_u8(p.add(q_lo_off + l_base + 32));
                        let hb = vld1q_u8(p.add(128 + q_hi_off + l_base));
                        let q1 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(b_lo, mask_lo),
                                vshlq_n_u8::<4>(vandq_u8(hb, mask_2)),
                            )),
                            bias32,
                        );
                        let q2 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(b_hi, mask_lo),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb), mask_2)),
                            )),
                            bias32,
                        );
                        let q3 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(b_lo),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb), mask_2)),
                            )),
                            bias32,
                        );
                        let q4 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(b_hi),
                                vshlq_n_u8::<4>(vshrq_n_u8::<6>(hb)),
                            )),
                            bias32,
                        );
                        let s1 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q1, x0));
                        let s2 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q2, x1));
                        let s3 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q3, x2));
                        let s4 = vaddvq_s32(sdot_i8x16(vdupq_n_s32(0), q4, x3));
                        sumi[k] += sc1 * s1 + sc2 * s2 + sc3 * s3 + sc4 * s4;
                    }
                }
            }
            for k in 0..4 {
                acc[k] += d_r[k] * i32_to_f32(sumi[k]);
            }
            off += Q6_K_BLOCK_BYTES;
        }
    }
    acc
}

// ============================================================================
// TQ2_0 & I2_S Ternary SDOT Kernels
// ============================================================================

/// `TQ2_0 x Q8_K` 1-row dot using `SDOT` matching [`crate::ime::unpack_tq2_0_block_i8`].
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_tq2_0_q8_k_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_tq2_0_q8_k_row_sdot(w_blocks, x_blocks) }
    } else {
        let mut sum = 0.0_f32;
        for (wb, xb) in w_blocks
            .chunks_exact(TQ2_0_BLOCK_BYTES)
            .zip(x_blocks.iter())
        {
            if xb.d == 0.0 {
                continue;
            }
            let Ok(arr) = <&[u8; TQ2_0_BLOCK_BYTES]>::try_from(wb) else {
                continue;
            };
            let mut trits = [0_i8; 256];
            let dw = crate::ime::unpack_tq2_0_block_i8(arr, &mut trits);
            if dw != 0.0 {
                sum += i32_to_f32(dot_i8_vector_aarch64(&trits, &xb.qs)) * (dw * xb.d);
            }
        }
        sum
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_tq2_0_q8_k_row_sdot(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    // SAFETY: Caller passes rows sized to `x_blocks.len() * TQ2_0_BLOCK_BYTES`.
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut vacc = vdupq_n_f32(0.0);
        let mut off = 0_usize;
        let pw = w_blocks.as_ptr();
        for xb in x_blocks {
            if xb.d == 0.0 {
                off += TQ2_0_BLOCK_BYTES;
                continue;
            }
            let wb = pw.add(off);
            let dw = f16_to_f32_finite_fast(u16::from_le_bytes([*wb.add(64), *wb.add(65)])) * xb.d;
            if dw == 0.0 {
                off += TQ2_0_BLOCK_BYTES;
                continue;
            }
            let mut acc = vdupq_n_s32(0);
            for j in [0_usize, 32] {
                let base = j * 4;
                for half in [0_usize, 16] {
                    let q = vld1q_u8(wb.add(j + half));
                    let xp = xb.qs.as_ptr().add(base + half);
                    let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask2)), one);
                    let w1 = vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q), mask2)),
                        one,
                    );
                    let w2 = vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q), mask2)),
                        one,
                    );
                    let w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q)), one);
                    acc = sdot_i8x16(acc, w0, vld1q_s8(xp));
                    acc = sdot_i8x16(acc, w1, vld1q_s8(xp.add(32)));
                    acc = sdot_i8x16(acc, w2, vld1q_s8(xp.add(64)));
                    acc = sdot_i8x16(acc, w3, vld1q_s8(xp.add(96)));
                }
            }
            vacc = vfmaq_n_f32(vacc, vcvtq_f32_s32(acc), dw);
            off += TQ2_0_BLOCK_BYTES;
        }
        vaddvq_f32(vacc)
    }
}

/// `TQ2_0 x Q8_K` true shared-activation 4-row dot using `SDOT`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_tq2_0_q8_k_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_tq2_0_q8_k_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_tq2_0_q8_k_row_aarch64(r0, x_blocks),
            dot_tq2_0_q8_k_row_aarch64(r1, x_blocks),
            dot_tq2_0_q8_k_row_aarch64(r2, x_blocks),
            dot_tq2_0_q8_k_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_lines)]
unsafe fn dot_tq2_0_q8_k_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    // SAFETY: Caller passes rows sized to `x_blocks.len() * TQ2_0_BLOCK_BYTES`.
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut vacc0 = vdupq_n_f32(0.0);
        let mut vacc1 = vdupq_n_f32(0.0);
        let mut vacc2 = vdupq_n_f32(0.0);
        let mut vacc3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += TQ2_0_BLOCK_BYTES;
                continue;
            }
            let w0p = p0.add(off);
            let w1p = p1.add(off);
            let w2p = p2.add(off);
            let w3p = p3.add(off);
            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            for j in [0_usize, 32] {
                let base = j * 4;
                for half in [0_usize, 16] {
                    let xp = xb.qs.as_ptr().add(base + half);
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(32));
                    let x2 = vld1q_s8(xp.add(64));
                    let x3 = vld1q_s8(xp.add(96));
                    let jh = j + half;
                    let q0 = vld1q_u8(w0p.add(jh));
                    a0 = sdot_i8x16(
                        a0,
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask2)), one),
                        x0,
                    );
                    a0 = sdot_i8x16(
                        a0,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q0), mask2)),
                            one,
                        ),
                        x1,
                    );
                    a0 = sdot_i8x16(
                        a0,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q0), mask2)),
                            one,
                        ),
                        x2,
                    );
                    a0 = sdot_i8x16(
                        a0,
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q0)), one),
                        x3,
                    );
                    let q1 = vld1q_u8(w1p.add(jh));
                    a1 = sdot_i8x16(
                        a1,
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask2)), one),
                        x0,
                    );
                    a1 = sdot_i8x16(
                        a1,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q1), mask2)),
                            one,
                        ),
                        x1,
                    );
                    a1 = sdot_i8x16(
                        a1,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q1), mask2)),
                            one,
                        ),
                        x2,
                    );
                    a1 = sdot_i8x16(
                        a1,
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q1)), one),
                        x3,
                    );
                    let q2 = vld1q_u8(w2p.add(jh));
                    a2 = sdot_i8x16(
                        a2,
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, mask2)), one),
                        x0,
                    );
                    a2 = sdot_i8x16(
                        a2,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q2), mask2)),
                            one,
                        ),
                        x1,
                    );
                    a2 = sdot_i8x16(
                        a2,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q2), mask2)),
                            one,
                        ),
                        x2,
                    );
                    a2 = sdot_i8x16(
                        a2,
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q2)), one),
                        x3,
                    );
                    let q3 = vld1q_u8(w3p.add(jh));
                    a3 = sdot_i8x16(
                        a3,
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, mask2)), one),
                        x0,
                    );
                    a3 = sdot_i8x16(
                        a3,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q3), mask2)),
                            one,
                        ),
                        x1,
                    );
                    a3 = sdot_i8x16(
                        a3,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q3), mask2)),
                            one,
                        ),
                        x2,
                    );
                    a3 = sdot_i8x16(
                        a3,
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q3)), one),
                        x3,
                    );
                }
            }
            let d0 = f16_to_f32_finite_fast(u16::from_le_bytes([*w0p.add(64), *w0p.add(65)])) * xd;
            let d1 = f16_to_f32_finite_fast(u16::from_le_bytes([*w1p.add(64), *w1p.add(65)])) * xd;
            let d2 = f16_to_f32_finite_fast(u16::from_le_bytes([*w2p.add(64), *w2p.add(65)])) * xd;
            let d3 = f16_to_f32_finite_fast(u16::from_le_bytes([*w3p.add(64), *w3p.add(65)])) * xd;
            vacc0 = vfmaq_n_f32(vacc0, vcvtq_f32_s32(a0), d0);
            vacc1 = vfmaq_n_f32(vacc1, vcvtq_f32_s32(a1), d1);
            vacc2 = vfmaq_n_f32(vacc2, vcvtq_f32_s32(a2), d2);
            vacc3 = vfmaq_n_f32(vacc3, vcvtq_f32_s32(a3), d3);
            off += TQ2_0_BLOCK_BYTES;
        }
        [
            vaddvq_f32(vacc0),
            vaddvq_f32(vacc1),
            vaddvq_f32(vacc2),
            vaddvq_f32(vacc3),
        ]
    }
}

/// `I2_S x Q8_0` 4-row dot using `SDOT` matching [`crate::quant::unpack_i2_s_block_i8`].
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_i2_s_q8_0_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_i2_s_q8_0_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        let mut acc = [0.0_f32; 4];
        for (idx, xb) in x_blocks.chunks_exact(4).enumerate() {
            let off = idx * I2_S_BLOCK_BYTES;
            let rows = [r0, r1, r2, r3];
            for (k, r) in rows.iter().enumerate() {
                if let Ok(arr) =
                    <&[u8; I2_S_BLOCK_BYTES]>::try_from(&r[off..off + I2_S_BLOCK_BYTES])
                {
                    let mut trits = [0_i8; 128];
                    crate::quant::unpack_i2_s_block_i8(arr, &mut trits);
                    for (sb, xblk) in xb.iter().enumerate() {
                        if xblk.d != 0.0 {
                            acc[k] += i32_to_f32(dot_i8_vector_aarch64(
                                &trits[sb * 32..(sb + 1) * 32],
                                &xblk.qs,
                            )) * xblk.d;
                        }
                    }
                }
            }
        }
        acc
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i2_s_q8_0_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    // SAFETY: Caller passes rows sized to `(x_blocks.len() / 4) * I2_S_BLOCK_BYTES`.
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut vacc0 = vdupq_n_f32(0.0);
        let mut vacc1 = vdupq_n_f32(0.0);
        let mut vacc2 = vdupq_n_f32(0.0);
        let mut vacc3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        for (idx, xb) in x_blocks.chunks_exact(4).enumerate() {
            let off = idx * I2_S_BLOCK_BYTES;
            let q0a = vld1q_u8(p0.add(off));
            let q0b = vld1q_u8(p0.add(off + 16));
            let q1a = vld1q_u8(p1.add(off));
            let q1b = vld1q_u8(p1.add(off + 16));
            let q2a = vld1q_u8(p2.add(off));
            let q2b = vld1q_u8(p2.add(off + 16));
            let q3a = vld1q_u8(p3.add(off));
            let q3b = vld1q_u8(p3.add(off + 16));
            let shifts = [6_i32, 4, 2, 0];
            for (sb, xblk) in xb.iter().enumerate() {
                let xd = xblk.d;
                if xd == 0.0 {
                    continue;
                }
                let x0 = vld1q_s8(xblk.qs.as_ptr());
                let x1 = vld1q_s8(xblk.qs.as_ptr().add(16));
                let extract = |qa, qb, sh| {
                    let (a, b) = match sh {
                        6 => (vshrq_n_u8::<6>(qa), vshrq_n_u8::<6>(qb)),
                        4 => (
                            vandq_u8(vshrq_n_u8::<4>(qa), mask2),
                            vandq_u8(vshrq_n_u8::<4>(qb), mask2),
                        ),
                        2 => (
                            vandq_u8(vshrq_n_u8::<2>(qa), mask2),
                            vandq_u8(vshrq_n_u8::<2>(qb), mask2),
                        ),
                        _ => (vandq_u8(qa, mask2), vandq_u8(qb, mask2)),
                    };
                    (
                        vsubq_s8(vreinterpretq_s8_u8(a), one),
                        vsubq_s8(vreinterpretq_s8_u8(b), one),
                    )
                };
                let sh = shifts[sb];
                let (w0a, w0b) = extract(q0a, q0b, sh);
                let (w1a, w1b) = extract(q1a, q1b, sh);
                let (w2a, w2b) = extract(q2a, q2b, sh);
                let (w3a, w3b) = extract(q3a, q3b, sh);
                vacc0 = vfmaq_n_f32(
                    vacc0,
                    vcvtq_f32_s32(sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w0a, x0), w0b, x1)),
                    xd,
                );
                vacc1 = vfmaq_n_f32(
                    vacc1,
                    vcvtq_f32_s32(sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w1a, x0), w1b, x1)),
                    xd,
                );
                vacc2 = vfmaq_n_f32(
                    vacc2,
                    vcvtq_f32_s32(sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w2a, x0), w2b, x1)),
                    xd,
                );
                vacc3 = vfmaq_n_f32(
                    vacc3,
                    vcvtq_f32_s32(sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w3a, x0), w3b, x1)),
                    xd,
                );
            }
        }
        [
            vaddvq_f32(vacc0),
            vaddvq_f32(vacc1),
            vaddvq_f32(vacc2),
            vaddvq_f32(vacc3),
        ]
    }
}

// ============================================================================
// 4-Row NEON FP16 / BF16 / Raw-Bytes FP32 Dots
// ============================================================================

/// 4-row `NEON` `F16` dot product sharing `x` vector loads across four rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_f16_4row_neon(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    if cols == 0 {
        return [0.0; 4];
    }
    if probe_aarch64_capabilities().fp16 {
        // SAFETY: `fp16` confirmed above.
        unsafe { dot_f16_4row_fp16(r0, r1, r2, r3, x, cols) }
    } else {
        [
            dot_f16_row_neon(r0, x),
            dot_f16_row_neon(r1, x),
            dot_f16_row_neon(r2, x),
            dot_f16_row_neon(r3, x),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_f16_4row_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x: &[f32],
    cols: usize,
) -> [f32; 4] {
    // SAFETY: Caller passes rows sized to `cols * 2` bytes and `x` with `cols` floats.
    unsafe {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let h0 = vreinterpretq_u16_u8(vld1q_u8(p0.add(i * 2)));
            a0 = vfmaq_f32(a0, f16_to_f32_finite_neon(vget_low_u16(h0)), xlo);
            a0 = vfmaq_f32(a0, f16_to_f32_finite_neon(vget_high_u16(h0)), xhi);
            let h1 = vreinterpretq_u16_u8(vld1q_u8(p1.add(i * 2)));
            a1 = vfmaq_f32(a1, f16_to_f32_finite_neon(vget_low_u16(h1)), xlo);
            a1 = vfmaq_f32(a1, f16_to_f32_finite_neon(vget_high_u16(h1)), xhi);
            let h2 = vreinterpretq_u16_u8(vld1q_u8(p2.add(i * 2)));
            a2 = vfmaq_f32(a2, f16_to_f32_finite_neon(vget_low_u16(h2)), xlo);
            a2 = vfmaq_f32(a2, f16_to_f32_finite_neon(vget_high_u16(h2)), xhi);
            let h3 = vreinterpretq_u16_u8(vld1q_u8(p3.add(i * 2)));
            a3 = vfmaq_f32(a3, f16_to_f32_finite_neon(vget_low_u16(h3)), xlo);
            a3 = vfmaq_f32(a3, f16_to_f32_finite_neon(vget_high_u16(h3)), xhi);
            i += 8;
        }
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            a0 = vfmaq_f32(
                a0,
                f16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p0.add(i * 2)))),
                xv,
            );
            a1 = vfmaq_f32(
                a1,
                f16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p1.add(i * 2)))),
                xv,
            );
            a2 = vfmaq_f32(
                a2,
                f16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p2.add(i * 2)))),
                xv,
            );
            a3 = vfmaq_f32(
                a3,
                f16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p3.add(i * 2)))),
                xv,
            );
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < cols {
            let xv = *px.add(i);
            let o = i * 2;
            out[0] += f16_to_f32_finite_fast(u16::from_le_bytes([*p0.add(o), *p0.add(o + 1)])) * xv;
            out[1] += f16_to_f32_finite_fast(u16::from_le_bytes([*p1.add(o), *p1.add(o + 1)])) * xv;
            out[2] += f16_to_f32_finite_fast(u16::from_le_bytes([*p2.add(o), *p2.add(o + 1)])) * xv;
            out[3] += f16_to_f32_finite_fast(u16::from_le_bytes([*p3.add(o), *p3.add(o + 1)])) * xv;
            i += 1;
        }
        out
    }
}

/// 4-row `NEON` `BF16` dot product sharing `x` vector loads across four rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_bf16_4row_neon(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    if cols == 0 {
        return [0.0; 4];
    }
    // SAFETY: Caller passes rows sized to `cols * 2` bytes and `x` with `cols` floats.
    unsafe {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let h0 = vreinterpretq_u16_u8(vld1q_u8(p0.add(i * 2)));
            a0 = vfmaq_f32(a0, bf16_to_f32_finite_neon(vget_low_u16(h0)), xlo);
            a0 = vfmaq_f32(a0, bf16_to_f32_finite_neon(vget_high_u16(h0)), xhi);
            let h1 = vreinterpretq_u16_u8(vld1q_u8(p1.add(i * 2)));
            a1 = vfmaq_f32(a1, bf16_to_f32_finite_neon(vget_low_u16(h1)), xlo);
            a1 = vfmaq_f32(a1, bf16_to_f32_finite_neon(vget_high_u16(h1)), xhi);
            let h2 = vreinterpretq_u16_u8(vld1q_u8(p2.add(i * 2)));
            a2 = vfmaq_f32(a2, bf16_to_f32_finite_neon(vget_low_u16(h2)), xlo);
            a2 = vfmaq_f32(a2, bf16_to_f32_finite_neon(vget_high_u16(h2)), xhi);
            let h3 = vreinterpretq_u16_u8(vld1q_u8(p3.add(i * 2)));
            a3 = vfmaq_f32(a3, bf16_to_f32_finite_neon(vget_low_u16(h3)), xlo);
            a3 = vfmaq_f32(a3, bf16_to_f32_finite_neon(vget_high_u16(h3)), xhi);
            i += 8;
        }
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            a0 = vfmaq_f32(
                a0,
                bf16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p0.add(i * 2)))),
                xv,
            );
            a1 = vfmaq_f32(
                a1,
                bf16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p1.add(i * 2)))),
                xv,
            );
            a2 = vfmaq_f32(
                a2,
                bf16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p2.add(i * 2)))),
                xv,
            );
            a3 = vfmaq_f32(
                a3,
                bf16_to_f32_finite_neon(vreinterpret_u16_u8(vld1_u8(p3.add(i * 2)))),
                xv,
            );
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < cols {
            let xv = *px.add(i);
            let o = i * 2;
            out[0] += bf16_to_f32_finite(u16::from_le_bytes([*p0.add(o), *p0.add(o + 1)])) * xv;
            out[1] += bf16_to_f32_finite(u16::from_le_bytes([*p1.add(o), *p1.add(o + 1)])) * xv;
            out[2] += bf16_to_f32_finite(u16::from_le_bytes([*p2.add(o), *p2.add(o + 1)])) * xv;
            out[3] += bf16_to_f32_finite(u16::from_le_bytes([*p3.add(o), *p3.add(o + 1)])) * xv;
            i += 1;
        }
        out
    }
}

/// Direct unaligned raw-byte 4-row `NEON` `F32` dot product with inline non-finite clamping.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_f32_bytes_4row_neon(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    if cols == 0 {
        return [0.0; 4];
    }
    // SAFETY: `vld1q_u8` supports arbitrary byte alignment on aarch64; rows hold `cols * 4` bytes.
    unsafe {
        let fmax = vdupq_n_f32(f32::MAX);
        let zero = vdupq_n_f32(0.0);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            let w0 = vreinterpretq_f32_u8(vld1q_u8(p0.add(i * 4)));
            let w0 = vbslq_f32(vcleq_f32(vabsq_f32(w0), fmax), w0, zero);
            let w1 = vreinterpretq_f32_u8(vld1q_u8(p1.add(i * 4)));
            let w1 = vbslq_f32(vcleq_f32(vabsq_f32(w1), fmax), w1, zero);
            let w2 = vreinterpretq_f32_u8(vld1q_u8(p2.add(i * 4)));
            let w2 = vbslq_f32(vcleq_f32(vabsq_f32(w2), fmax), w2, zero);
            let w3 = vreinterpretq_f32_u8(vld1q_u8(p3.add(i * 4)));
            let w3 = vbslq_f32(vcleq_f32(vabsq_f32(w3), fmax), w3, zero);
            a0 = vfmaq_f32(a0, w0, xv);
            a1 = vfmaq_f32(a1, w1, xv);
            a2 = vfmaq_f32(a2, w2, xv);
            a3 = vfmaq_f32(a3, w3, xv);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < cols {
            let xv = *px.add(i);
            let o = i * 4;
            let ld = |p: *const u8| {
                let v =
                    f32::from_le_bytes([*p.add(o), *p.add(o + 1), *p.add(o + 2), *p.add(o + 3)]);
                if v.is_finite() { v } else { 0.0 }
            };
            out[0] += ld(p0) * xv;
            out[1] += ld(p1) * xv;
            out[2] += ld(p2) * xv;
            out[3] += ld(p3) * xv;
            i += 1;
        }
        out
    }
}

/// Direct unaligned raw-byte 1-row `NEON` `F32` dot product with inline non-finite clamping.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_f32_bytes_row_neon(row: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    if cols == 0 {
        return 0.0;
    }
    // SAFETY: `vld1q_u8` supports arbitrary byte alignment on aarch64; `row` holds `cols * 4` bytes.
    unsafe {
        let fmax = vdupq_n_f32(f32::MAX);
        let zero = vdupq_n_f32(0.0);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let pr = row.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let w0 = vreinterpretq_f32_u8(vld1q_u8(pr.add(i * 4)));
            let w1 = vreinterpretq_f32_u8(vld1q_u8(pr.add(i * 4 + 16)));
            a0 = vfmaq_f32(
                a0,
                vbslq_f32(vcleq_f32(vabsq_f32(w0), fmax), w0, zero),
                vld1q_f32(px.add(i)),
            );
            a1 = vfmaq_f32(
                a1,
                vbslq_f32(vcleq_f32(vabsq_f32(w1), fmax), w1, zero),
                vld1q_f32(px.add(i + 4)),
            );
            i += 8;
        }
        while i + 4 <= cols {
            let w0 = vreinterpretq_f32_u8(vld1q_u8(pr.add(i * 4)));
            a0 = vfmaq_f32(
                a0,
                vbslq_f32(vcleq_f32(vabsq_f32(w0), fmax), w0, zero),
                vld1q_f32(px.add(i)),
            );
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(a0, a1));
        while i < cols {
            let o = i * 4;
            let v =
                f32::from_le_bytes([*pr.add(o), *pr.add(o + 1), *pr.add(o + 2), *pr.add(o + 3)]);
            if v.is_finite() {
                sum += v * *px.add(i);
            }
            i += 1;
        }
        sum
    }
}

// ============================================================================
// NEON Vectorized Row Dequantizers (Guaranteed Finite Outputs for SME2 GEMM)
// ============================================================================

/// Dequantizes raw little-endian `F32` bytes into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_f32_row_neon(raw: &[u8], out: &mut [f32]) {
    let cols = out.len();
    // SAFETY: `vld1q_u8` accepts arbitrary byte alignment; `raw.len() >= cols * 4`.
    unsafe {
        let fmax = vdupq_n_f32(f32::MAX);
        let zero = vdupq_n_f32(0.0);
        let pr = raw.as_ptr();
        let po = out.as_mut_ptr();
        let mut i = 0_usize;
        while i + 4 <= cols {
            let v = vreinterpretq_f32_u8(vld1q_u8(pr.add(i * 4)));
            vst1q_f32(po.add(i), vbslq_f32(vcleq_f32(vabsq_f32(v), fmax), v, zero));
            i += 4;
        }
        while i < cols {
            let o = i * 4;
            let v =
                f32::from_le_bytes([*pr.add(o), *pr.add(o + 1), *pr.add(o + 2), *pr.add(o + 3)]);
            *po.add(i) = if v.is_finite() { v } else { 0.0 };
            i += 1;
        }
    }
}

/// Dequantizes raw `F16` bytes into finite-clamped `out` using hardware `fcvtl` when available.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_f16_row_neon(raw: &[u8], out: &mut [f32]) {
    if probe_aarch64_capabilities().fp16 {
        // SAFETY: `fp16` confirmed above.
        unsafe { dequantize_f16_row_fp16(raw, out) };
    } else {
        for (dst, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
            *dst = f16_to_f32_finite_fast(u16::from_le_bytes([ch[0], ch[1]]));
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
unsafe fn dequantize_f16_row_fp16(raw: &[u8], out: &mut [f32]) {
    let cols = out.len();
    // SAFETY: `raw.len() >= cols * 2`, `fp16` confirmed by caller.
    unsafe {
        let pr = raw.as_ptr();
        let po = out.as_mut_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let h8 = vreinterpretq_u16_u8(vld1q_u8(pr.add(i * 2)));
            vst1q_f32(po.add(i), f16_to_f32_finite_neon(vget_low_u16(h8)));
            vst1q_f32(po.add(i + 4), f16_to_f32_finite_neon(vget_high_u16(h8)));
            i += 8;
        }
        while i + 4 <= cols {
            let h4 = vreinterpret_u16_u8(vld1_u8(pr.add(i * 2)));
            vst1q_f32(po.add(i), f16_to_f32_finite_neon(h4));
            i += 4;
        }
        while i < cols {
            let o = i * 2;
            *po.add(i) = f16_to_f32_finite_fast(u16::from_le_bytes([*pr.add(o), *pr.add(o + 1)]));
            i += 1;
        }
    }
}

/// Dequantizes raw `BF16` bytes into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_bf16_row_neon(raw: &[u8], out: &mut [f32]) {
    let cols = out.len();
    // SAFETY: `raw.len() >= cols * 2`.
    unsafe {
        let pr = raw.as_ptr();
        let po = out.as_mut_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let h8 = vreinterpretq_u16_u8(vld1q_u8(pr.add(i * 2)));
            vst1q_f32(po.add(i), bf16_to_f32_finite_neon(vget_low_u16(h8)));
            vst1q_f32(po.add(i + 4), bf16_to_f32_finite_neon(vget_high_u16(h8)));
            i += 8;
        }
        while i + 4 <= cols {
            let h4 = vreinterpret_u16_u8(vld1_u8(pr.add(i * 2)));
            vst1q_f32(po.add(i), bf16_to_f32_finite_neon(h4));
            i += 4;
        }
        while i < cols {
            let o = i * 2;
            *po.add(i) = bf16_to_f32_finite(u16::from_le_bytes([*pr.add(o), *pr.add(o + 1)]));
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn store_i8x16_scaled(dst: *mut f32, v: int8x16_t, scale: float32x4_t) {
    // SAFETY: `dst` points to 16 writable `f32` elements.
    unsafe {
        let lo16 = vmovl_s8(vget_low_s8(v));
        let hi16 = vmovl_s8(vget_high_s8(v));
        vst1q_f32(
            dst,
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), scale),
        );
        vst1q_f32(
            dst.add(4),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), scale),
        );
        vst1q_f32(
            dst.add(8),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), scale),
        );
        vst1q_f32(
            dst.add(12),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), scale),
        );
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn store_u8x16_affine(
    dst: *mut f32,
    v: core::arch::aarch64::uint8x16_t,
    scale: float32x4_t,
    neg_min: float32x4_t,
) {
    // SAFETY: `dst` points to 16 writable `f32` elements.
    unsafe {
        let lo16 = vmovl_u8(vget_low_u8(v));
        let hi16 = vmovl_u8(vget_high_u8(v));
        vst1q_f32(
            dst,
            vfmaq_f32(neg_min, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), scale),
        );
        vst1q_f32(
            dst.add(4),
            vfmaq_f32(
                neg_min,
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))),
                scale,
            ),
        );
        vst1q_f32(
            dst.add(8),
            vfmaq_f32(neg_min, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), scale),
        );
        vst1q_f32(
            dst.add(12),
            vfmaq_f32(
                neg_min,
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))),
                scale,
            ),
        );
    }
}

/// Dequantizes a `Q8_0` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_q8_0_row_neon(raw: &[u8], out: &mut [f32]) {
    // SAFETY: `raw` has `(out.len() / 32) * 34` bytes.
    unsafe {
        for (wb, dst) in raw
            .chunks_exact(Q8_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(32))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
            if d == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let sv = vdupq_n_f32(d);
            let pq = wb.as_ptr().add(2).cast::<i8>();
            let po = dst.as_mut_ptr();
            store_i8x16_scaled(po, vld1q_s8(pq), sv);
            store_i8x16_scaled(po.add(16), vld1q_s8(pq.add(16)), sv);
        }
    }
}

/// Dequantizes a `Q4_0` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_q4_0_row_neon(raw: &[u8], out: &mut [f32]) {
    // SAFETY: `raw` has `(out.len() / 32) * 18` bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        for (wb, dst) in raw
            .chunks_exact(Q4_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(32))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
            if d == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let sv = vdupq_n_f32(d);
            let q = vld1q_u8(wb.as_ptr().add(2));
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask_lo)), bias);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), bias);
            let po = dst.as_mut_ptr();
            store_i8x16_scaled(po, w0, sv);
            store_i8x16_scaled(po.add(16), w1, sv);
        }
    }
}

/// Dequantizes a `Q4_K_M` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_q4_k_row_neon(raw: &[u8], out: &mut [f32]) {
    // SAFETY: `raw` has `(out.len() / 256) * 144` bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        for (wb, dst) in raw
            .chunks_exact(Q4_K_M_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(256))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
            let dmin = f16_to_f32_finite_fast(u16::from_le_bytes([wb[2], wb[3]]));
            if d == 0.0 && dmin == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
            let po = dst.as_mut_ptr();
            for chunk in 0..4 {
                let is = chunk * 2;
                let s_lo = vdupq_n_f32(d * f32::from(sc[is]));
                let m_lo = vdupq_n_f32(-(dmin * f32::from(mins[is])));
                let s_hi = vdupq_n_f32(d * f32::from(sc[is + 1]));
                let m_hi = vdupq_n_f32(-(dmin * f32::from(mins[is + 1])));
                let qp = wb.as_ptr().add(16 + chunk * 32);
                let ql0 = vld1q_u8(qp);
                let ql1 = vld1q_u8(qp.add(16));
                let dp = po.add(chunk * 64);
                store_u8x16_affine(dp, vandq_u8(ql0, mask_lo), s_lo, m_lo);
                store_u8x16_affine(dp.add(16), vandq_u8(ql1, mask_lo), s_lo, m_lo);
                store_u8x16_affine(dp.add(32), vshrq_n_u8::<4>(ql0), s_hi, m_hi);
                store_u8x16_affine(dp.add(48), vshrq_n_u8::<4>(ql1), s_hi, m_hi);
            }
        }
    }
}

/// Dequantizes a `Q5_K` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_q5_k_row_neon(raw: &[u8], out: &mut [f32]) {
    // SAFETY: `raw` has `(out.len() / 256) * 176` bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        for (wb, dst) in raw
            .chunks_exact(Q5_K_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(256))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
            let dmin = f16_to_f32_finite_fast(u16::from_le_bytes([wb[2], wb[3]]));
            if d == 0.0 && dmin == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let (sc, mins) = unpack_q4_q5_k_scales_mins(&wb[4..16]);
            let qh0 = vld1q_u8(wb.as_ptr().add(16));
            let qh1 = vld1q_u8(wb.as_ptr().add(32));
            let po = dst.as_mut_ptr();
            for chunk in 0..4 {
                let is = chunk * 2;
                let u1 = vdupq_n_u8(1_u8 << (chunk * 2));
                let u2 = vdupq_n_u8(2_u8 << (chunk * 2));
                let s_lo = vdupq_n_f32(d * f32::from(sc[is]));
                let m_lo = vdupq_n_f32(-(dmin * f32::from(mins[is])));
                let s_hi = vdupq_n_f32(d * f32::from(sc[is + 1]));
                let m_hi = vdupq_n_f32(-(dmin * f32::from(mins[is + 1])));
                let qp = wb.as_ptr().add(48 + chunk * 32);
                let ql0 = vld1q_u8(qp);
                let ql1 = vld1q_u8(qp.add(16));
                let dp = po.add(chunk * 64);
                store_u8x16_affine(
                    dp,
                    vorrq_u8(vandq_u8(ql0, mask_lo), vandq_u8(vtstq_u8(qh0, u1), bit16)),
                    s_lo,
                    m_lo,
                );
                store_u8x16_affine(
                    dp.add(16),
                    vorrq_u8(vandq_u8(ql1, mask_lo), vandq_u8(vtstq_u8(qh1, u1), bit16)),
                    s_lo,
                    m_lo,
                );
                store_u8x16_affine(
                    dp.add(32),
                    vorrq_u8(vshrq_n_u8::<4>(ql0), vandq_u8(vtstq_u8(qh0, u2), bit16)),
                    s_hi,
                    m_hi,
                );
                store_u8x16_affine(
                    dp.add(48),
                    vorrq_u8(vshrq_n_u8::<4>(ql1), vandq_u8(vtstq_u8(qh1, u2), bit16)),
                    s_hi,
                    m_hi,
                );
            }
        }
    }
}

/// Dequantizes a `Q6_K` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_q6_k_row_neon(raw: &[u8], out: &mut [f32]) {
    // SAFETY: `raw` has `(out.len() / 256) * 210` bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_2 = vdupq_n_u8(0x03);
        let bias32 = vdupq_n_s8(32);
        for (wb, dst) in raw
            .chunks_exact(Q6_K_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(256))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[208], wb[209]]));
            if d == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let po = dst.as_mut_ptr();
            for half_idx in 0..2 {
                let n = half_idx * 128;
                let q_lo_off = half_idx * 64;
                let q_hi_off = 128 + half_idx * 32;
                let sc_base = 192 + half_idx * 8;
                for is in 0..2 {
                    let l_base = is * 16;
                    let s1 = vdupq_n_f32(d * f32::from(i8::from_ne_bytes([wb[sc_base + is]])));
                    let s2 = vdupq_n_f32(d * f32::from(i8::from_ne_bytes([wb[sc_base + is + 2]])));
                    let s3 = vdupq_n_f32(d * f32::from(i8::from_ne_bytes([wb[sc_base + is + 4]])));
                    let s4 = vdupq_n_f32(d * f32::from(i8::from_ne_bytes([wb[sc_base + is + 6]])));
                    let b_lo = vld1q_u8(wb.as_ptr().add(q_lo_off + l_base));
                    let b_hi = vld1q_u8(wb.as_ptr().add(q_lo_off + l_base + 32));
                    let hb = vld1q_u8(wb.as_ptr().add(q_hi_off + l_base));
                    let q1 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(b_lo, mask_lo),
                            vshlq_n_u8::<4>(vandq_u8(hb, mask_2)),
                        )),
                        bias32,
                    );
                    let q2 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(b_hi, mask_lo),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb), mask_2)),
                        )),
                        bias32,
                    );
                    let q3 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(b_lo),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb), mask_2)),
                        )),
                        bias32,
                    );
                    let q4 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(b_hi),
                            vshlq_n_u8::<4>(vshrq_n_u8::<6>(hb)),
                        )),
                        bias32,
                    );
                    let dp = po.add(n + l_base);
                    store_i8x16_scaled(dp, q1, s1);
                    store_i8x16_scaled(dp.add(32), q2, s2);
                    store_i8x16_scaled(dp.add(64), q3, s3);
                    store_i8x16_scaled(dp.add(96), q4, s4);
                }
            }
        }
    }
}

/// Dequantizes a `TQ2_0` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_tq2_0_row_neon(raw: &[u8], out: &mut [f32]) {
    // SAFETY: `raw` has `(out.len() / 256) * 66` bytes.
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        for (wb, dst) in raw
            .chunks_exact(TQ2_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(256))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[64], wb[65]]));
            if d == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let sv = vdupq_n_f32(d);
            let po = dst.as_mut_ptr();
            for j in [0_usize, 32] {
                let base = j * 4;
                for half in [0_usize, 16] {
                    let q = vld1q_u8(wb.as_ptr().add(j + half));
                    let dp = po.add(base + half);
                    store_i8x16_scaled(
                        dp,
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask2)), one),
                        sv,
                    );
                    store_i8x16_scaled(
                        dp.add(32),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q), mask2)),
                            one,
                        ),
                        sv,
                    );
                    store_i8x16_scaled(
                        dp.add(64),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q), mask2)),
                            one,
                        ),
                        sv,
                    );
                    store_i8x16_scaled(
                        dp.add(96),
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q)), one),
                        sv,
                    );
                }
            }
        }
    }
}

/// Dequantizes an `I2_S` row (with pre-read tensor scale) into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_i2_s_row_neon(raw: &[u8], scale: f32, out: &mut [f32]) {
    if scale == 0.0 {
        out.fill(0.0);
        return;
    }
    // SAFETY: `raw` has `(out.len() / 128) * 32` bytes.
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let sv = vdupq_n_f32(scale);
        for (wb, dst) in raw
            .chunks_exact(I2_S_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(128))
        {
            let qa = vld1q_u8(wb.as_ptr());
            let qb = vld1q_u8(wb.as_ptr().add(16));
            let po = dst.as_mut_ptr();
            store_i8x16_scaled(
                po,
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(qa)), one),
                sv,
            );
            store_i8x16_scaled(
                po.add(16),
                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(qb)), one),
                sv,
            );
            store_i8x16_scaled(
                po.add(32),
                vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(qa), mask2)),
                    one,
                ),
                sv,
            );
            store_i8x16_scaled(
                po.add(48),
                vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(qb), mask2)),
                    one,
                ),
                sv,
            );
            store_i8x16_scaled(
                po.add(64),
                vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(qa), mask2)),
                    one,
                ),
                sv,
            );
            store_i8x16_scaled(
                po.add(80),
                vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(qb), mask2)),
                    one,
                ),
                sv,
            );
            store_i8x16_scaled(
                po.add(96),
                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qa, mask2)), one),
                sv,
            );
            store_i8x16_scaled(
                po.add(112),
                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, mask2)), one),
                sv,
            );
        }
    }
}

// ============================================================================
// NEON Vectorized GELU_tanh & GeGLU Activations
// ============================================================================

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn gelu_vec_neon(vx: float32x4_t) -> float32x4_t {
    // `gelu(x) = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))`
    // Clamped outside `[-15.0, 15.0]` matching `gelu_scalar_f32`.
    // SAFETY: Pure NEON register intrinsics with no memory accesses.
    unsafe {
        let v_one = vdupq_n_f32(1.0);
        let v_zero = vdupq_n_f32(0.0);
        let v_neg15 = vdupq_n_f32(-15.0);
        let v_pos15 = vdupq_n_f32(15.0);
        let x2 = vmulq_f32(vx, vx);
        let inner = vmulq_f32(vx, vfmaq_f32(vdupq_n_f32(1.0), vdupq_n_f32(0.044_715), x2));
        let z = vmulq_n_f32(inner, -1.595_769_2_f32);
        let z = vminq_f32(vmaxq_f32(z, vdupq_n_f32(-88.0)), vdupq_n_f32(88.0));
        let k_i = vcvtaq_s32_f32(vmulq_n_f32(z, core::f32::consts::LOG2_E));
        let k_f = vcvtq_f32_s32(k_i);
        let rem = vfmsq_f32(
            vfmsq_f32(z, k_f, vdupq_n_f32(0.693_145_75_f32)),
            k_f,
            vdupq_n_f32(1.428_606_8e-6_f32),
        );
        let mut poly = vdupq_n_f32(1.0 / 720.0);
        poly = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(0.5), poly, rem);
        poly = vfmaq_f32(v_one, poly, rem);
        poly = vfmaq_f32(v_one, poly, rem);
        let exp_pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_i, vdupq_n_s32(127))));
        let exp_z = vmulq_f32(poly, exp_pow2);
        let gelu = vdivq_f32(vx, vaddq_f32(v_one, exp_z));
        let gelu = vbslq_f32(vcltq_f32(vx, v_neg15), v_zero, gelu);
        let gelu = vbslq_f32(vcgeq_f32(vx, v_pos15), vx, gelu);
        vbslq_f32(
            vcleq_f32(vabsq_f32(vx), vdupq_n_f32(f32::MAX)),
            gelu,
            v_zero,
        )
    }
}

/// `NEON`-accelerated `GELU_tanh` (`out[i] = gelu(input[i])`, supports `out == input`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn gelu_f32_neon(out: &mut [f32], input: &[f32]) {
    let len = out.len().min(input.len());
    // SAFETY: Caller provides equal-length slices of at least `len` elements.
    unsafe {
        let mut i = 0_usize;
        while i + 4 <= len {
            let vx = vld1q_f32(input.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), gelu_vec_neon(vx));
            i += 4;
        }
        while i < len {
            out[i] = crate::swiglu::gelu_scalar_f32(input[i]);
            i += 1;
        }
    }
}

/// `NEON`-accelerated in-place `GELU_tanh`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn gelu_inplace_f32_neon(values: &mut [f32]) {
    let len = values.len();
    // SAFETY: Loads complete before storing back to the exact same lane.
    unsafe {
        let ptr = values.as_mut_ptr();
        let mut i = 0_usize;
        while i + 4 <= len {
            let vx = vld1q_f32(ptr.add(i));
            vst1q_f32(ptr.add(i), gelu_vec_neon(vx));
            i += 4;
        }
        while i < len {
            *ptr.add(i) = crate::swiglu::gelu_scalar_f32(*ptr.add(i));
            i += 1;
        }
    }
}

/// `NEON`-accelerated gated `GeGLU` (`GELU_tanh(gate) * up`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn geglu_f32_neon(out: &mut [f32], gate: &[f32], up: &[f32]) {
    let len = out.len().min(gate.len()).min(up.len());
    // SAFETY: All three slices hold at least `len` elements.
    unsafe {
        let mut i = 0_usize;
        while i + 4 <= len {
            let vg = vld1q_f32(gate.as_ptr().add(i));
            let vu = vld1q_f32(up.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(gelu_vec_neon(vg), vu));
            i += 4;
        }
        while i < len {
            out[i] = crate::swiglu::gelu_scalar_f32(gate[i]) * up[i];
            i += 1;
        }
    }
}

// ============================================================================
// Fused RepackedWeight Kernels (1x8 SDOT GEMV & 8x8 I8MM GEMM)
// ============================================================================

/// Fused `1 x 8` `SDOT` GEMV over `BlockScaledI8` repacked tiles across all `scale_groups`.
///
/// # Safety
/// Caller must ensure `a_i8` holds `scale_groups * cps * 128` bytes (only row 0 read per tile),
/// `b_i8` holds `scale_groups * cps * 128` bytes, `w_scales` holds `scale_groups * 8` floats,
/// `x_scales` holds at least `scale_groups * 8` (stride 8) floats, optional `x_sums`/`w_mins`
/// cover all `scale_groups`, and `out` holds 8 writable `f32` elements.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fused_tile_gemv_aarch64_1x8(
    a_i8: *const i8,
    b_i8: *const i8,
    x_scales: *const f32,
    w_scales: *const f32,
    x_sums: *const f32,
    w_mins: *const f32,
    scale_groups: usize,
    cps: usize,
    out: *mut f32,
) {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above; pointer contracts upheld by caller.
        unsafe {
            fused_tile_gemv_sdot_1x8_impl(
                a_i8,
                b_i8,
                x_scales,
                w_scales,
                x_sums,
                w_mins,
                scale_groups,
                cps,
                out,
            );
        }
    } else {
        // SAFETY: Pointer contracts upheld by caller.
        unsafe {
            fused_tile_gemv_neon_1x8_fallback(
                a_i8,
                b_i8,
                x_scales,
                w_scales,
                x_sums,
                w_mins,
                scale_groups,
                cps,
                out,
            );
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
unsafe fn fused_tile_gemv_sdot_1x8_impl(
    a_i8: *const i8,
    b_i8: *const i8,
    x_scales: *const f32,
    w_scales: *const f32,
    x_sums: *const f32,
    w_mins: *const f32,
    scale_groups: usize,
    cps: usize,
    out: *mut f32,
) {
    // SAFETY: Caller guarantees buffer bounds and `dotprod`.
    unsafe {
        let mut acc_lo = vdupq_n_f32(0.0);
        let mut acc_hi = vdupq_n_f32(0.0);
        let has_mins = !w_mins.is_null() && !x_sums.is_null();
        for sg in 0..scale_groups {
            let b32 = if cps == 2 { sg } else { sg / 2 };
            let x_sc = *x_scales.add(b32 * TILE_M);
            let mut d0 = vdupq_n_s32(0);
            let mut d1 = vdupq_n_s32(0);
            let mut d2 = vdupq_n_s32(0);
            let mut d3 = vdupq_n_s32(0);
            let mut d4 = vdupq_n_s32(0);
            let mut d5 = vdupq_n_s32(0);
            let mut d6 = vdupq_n_s32(0);
            let mut d7 = vdupq_n_s32(0);
            let ch_base = sg * cps;
            for c in 0..cps {
                let ch = ch_base + c;
                let av = vld1q_s8(a_i8.add(ch * TILE_BYTES));
                let bp = b_i8.add(ch * TILE_BYTES);
                d0 = sdot_i8x16(d0, av, vld1q_s8(bp));
                d1 = sdot_i8x16(d1, av, vld1q_s8(bp.add(16)));
                d2 = sdot_i8x16(d2, av, vld1q_s8(bp.add(32)));
                d3 = sdot_i8x16(d3, av, vld1q_s8(bp.add(48)));
                d4 = sdot_i8x16(d4, av, vld1q_s8(bp.add(64)));
                d5 = sdot_i8x16(d5, av, vld1q_s8(bp.add(80)));
                d6 = sdot_i8x16(d6, av, vld1q_s8(bp.add(96)));
                d7 = sdot_i8x16(d7, av, vld1q_s8(bp.add(112)));
            }
            let s_lo = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            let s_hi = vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7));
            let ws_p = w_scales.add(sg * TILE_N);
            acc_lo = vfmaq_f32(
                acc_lo,
                vmulq_n_f32(vcvtq_f32_s32(s_lo), x_sc),
                vld1q_f32(ws_p),
            );
            acc_hi = vfmaq_f32(
                acc_hi,
                vmulq_n_f32(vcvtq_f32_s32(s_hi), x_sc),
                vld1q_f32(ws_p.add(4)),
            );
            if has_mins {
                let x_sm = *x_sums.add(if cps == 2 { b32 * TILE_M } else { sg * TILE_M });
                let wm_p = w_mins.add(sg * TILE_N);
                acc_lo = vfmsq_f32(acc_lo, vdupq_n_f32(x_sm), vld1q_f32(wm_p));
                acc_hi = vfmsq_f32(acc_hi, vdupq_n_f32(x_sm), vld1q_f32(wm_p.add(4)));
            }
        }
        vst1q_f32(out, acc_lo);
        vst1q_f32(out.add(4), acc_hi);
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
unsafe fn fused_tile_gemv_neon_1x8_fallback(
    a_i8: *const i8,
    b_i8: *const i8,
    x_scales: *const f32,
    w_scales: *const f32,
    x_sums: *const f32,
    w_mins: *const f32,
    scale_groups: usize,
    cps: usize,
    out: *mut f32,
) {
    let mut acc = [0.0_f32; TILE_N];
    let has_mins = !w_mins.is_null() && !x_sums.is_null();
    // SAFETY: Caller guarantees buffer bounds.
    unsafe {
        for sg in 0..scale_groups {
            let b32 = if cps == 2 { sg } else { sg / 2 };
            let x_sc = *x_scales.add(b32 * TILE_M);
            let x_sm = if has_mins {
                *x_sums.add(if cps == 2 { b32 * TILE_M } else { sg * TILE_M })
            } else {
                0.0
            };
            let mut sums = [0_i32; TILE_N];
            let ch_base = sg * cps;
            for c in 0..cps {
                let av = core::slice::from_raw_parts(a_i8.add((ch_base + c) * TILE_BYTES), TILE_K);
                let bp = b_i8.add((ch_base + c) * TILE_BYTES);
                for (j, slot) in sums.iter_mut().enumerate() {
                    let bv = core::slice::from_raw_parts(bp.add(j * TILE_K), TILE_K);
                    *slot += dot_i8_vector_aarch64(av, bv);
                }
            }
            for (j, slot) in acc.iter_mut().enumerate() {
                let ws = *w_scales.add(sg * TILE_N + j);
                *slot += i32_to_f32(sums[j]) * (x_sc * ws);
                if has_mins {
                    *slot -= x_sm * *w_mins.add(sg * TILE_N + j);
                }
            }
        }
        core::ptr::copy_nonoverlapping(acc.as_ptr(), out, TILE_N);
    }
}

/// Fused `active_m x 8` `I8MM` (`SMMLA`) GEMM over `BlockScaledI8` repacked tiles across all
/// `scale_groups`, hoisting capability probing and accumulating `f32` in registers.
///
/// # Safety
/// Caller must uphold the exact same pointer/length contracts as [`fused_tile_gemv_aarch64_1x8`]
/// for all `active_m <= 8` rows and `out` holding `64` writable `f32` elements.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fused_tile_gemm_aarch64_8x8(
    a_i8: *const i8,
    b_i8: *const i8,
    x_scales: *const f32,
    w_scales: *const f32,
    x_sums: *const f32,
    w_mins: *const f32,
    scale_groups: usize,
    cps: usize,
    active_m: usize,
    out: *mut f32,
) {
    if probe_aarch64_capabilities().i8mm {
        // SAFETY: `i8mm` confirmed above; pointer contracts upheld by caller.
        unsafe {
            fused_tile_gemm_i8mm_8x8_impl(
                a_i8,
                b_i8,
                x_scales,
                w_scales,
                x_sums,
                w_mins,
                scale_groups,
                cps,
                active_m.min(TILE_M),
                out,
            );
        }
    } else {
        #[allow(clippy::similar_names)]
        {
            let mut acc = [0.0_f32; TILE_C];
            let m_bound = active_m.min(TILE_M);
            let has_mins = !w_mins.is_null() && !x_sums.is_null();
            // SAFETY: Caller guarantees bounds for `m_bound` rows across `scale_groups * cps` chunks.
            unsafe {
                for sg in 0..scale_groups {
                    let b32 = if cps == 2 { sg } else { sg / 2 };
                    let ch_base = sg * cps;
                    for i in 0..m_bound {
                        let x_sc = *x_scales.add(b32 * TILE_M + i);
                        let x_sum = if has_mins {
                            *x_sums.add((if cps == 2 { b32 } else { sg }) * TILE_M + i)
                        } else {
                            0.0
                        };
                        for j in 0..TILE_N {
                            let mut dot = 0_i32;
                            for c in 0..cps {
                                let ch = (ch_base + c) * TILE_BYTES;
                                let av =
                                    core::slice::from_raw_parts(a_i8.add(ch + i * TILE_K), TILE_K);
                                let bv =
                                    core::slice::from_raw_parts(b_i8.add(ch + j * TILE_K), TILE_K);
                                dot += dot_i8_vector_aarch64(av, bv);
                            }
                            let ws = *w_scales.add(sg * TILE_N + j);
                            let slot = &mut acc[i * TILE_N + j];
                            *slot += i32_to_f32(dot) * (x_sc * ws);
                            if has_mins {
                                *slot -= x_sum * *w_mins.add(sg * TILE_N + j);
                            }
                        }
                    }
                }
                core::ptr::copy_nonoverlapping(acc.as_ptr(), out, TILE_C);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
unsafe fn fused_tile_gemm_i8mm_8x8_impl(
    a_i8: *const i8,
    b_i8: *const i8,
    x_scales: *const f32,
    w_scales: *const f32,
    x_sums: *const f32,
    w_mins: *const f32,
    scale_groups: usize,
    cps: usize,
    m_bound: usize,
    out: *mut f32,
) {
    // SAFETY: Caller guarantees bounds and `i8mm`.
    unsafe {
        let mut f_lo = [vdupq_n_f32(0.0); TILE_M];
        let mut f_hi = [vdupq_n_f32(0.0); TILE_M];
        let active_ib = m_bound.div_ceil(2);
        let has_mins = !w_mins.is_null() && !x_sums.is_null();
        for sg in 0..scale_groups {
            let mut accs = [[vdupq_n_s32(0); 4]; 4];
            let ch_base = sg * cps;
            for c in 0..cps {
                let ch_off = (ch_base + c) * TILE_BYTES;
                let at = a_i8.add(ch_off);
                let bt = b_i8.add(ch_off);
                let mut b_lo = [vdupq_n_s8(0); 4];
                let mut b_hi = [vdupq_n_s8(0); 4];
                for jb in 0..4 {
                    let b0 = vreinterpretq_s64_s8(vld1q_s8(bt.add((2 * jb) * 16)));
                    let b1 = vreinterpretq_s64_s8(vld1q_s8(bt.add((2 * jb + 1) * 16)));
                    b_lo[jb] = vreinterpretq_s8_s64(vzip1q_s64(b0, b1));
                    b_hi[jb] = vreinterpretq_s8_s64(vzip2q_s64(b0, b1));
                }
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
            let b32 = if cps == 2 { sg } else { sg / 2 };
            let ws_lo = vld1q_f32(w_scales.add(sg * TILE_N));
            let ws_hi = vld1q_f32(w_scales.add(sg * TILE_N + 4));
            let (wm_lo, wm_hi) = if has_mins {
                (
                    vld1q_f32(w_mins.add(sg * TILE_N)),
                    vld1q_f32(w_mins.add(sg * TILE_N + 4)),
                )
            } else {
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
            };
            for (ib, acc_row) in accs.iter().enumerate().take(active_ib) {
                let mut rows_i = [[0_i32; TILE_N]; 2];
                for (jb, &acc_vec) in acc_row.iter().enumerate() {
                    let mut sub = [0_i32; 4];
                    vst1q_s32(sub.as_mut_ptr(), acc_vec);
                    rows_i[0][2 * jb] = sub[0];
                    rows_i[0][2 * jb + 1] = sub[1];
                    rows_i[1][2 * jb] = sub[2];
                    rows_i[1][2 * jb + 1] = sub[3];
                }
                for (sub_r, vals) in rows_i.iter().enumerate() {
                    let i = 2 * ib + sub_r;
                    if i >= m_bound {
                        break;
                    }
                    let x_sc = *x_scales.add(b32 * TILE_M + i);
                    let dlo = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(vals.as_ptr())), x_sc);
                    let dhi = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(vals.as_ptr().add(4))), x_sc);
                    f_lo[i] = vfmaq_f32(f_lo[i], dlo, ws_lo);
                    f_hi[i] = vfmaq_f32(f_hi[i], dhi, ws_hi);
                    if has_mins {
                        let x_sm = *x_sums.add((if cps == 2 { b32 } else { sg }) * TILE_M + i);
                        let vsm = vdupq_n_f32(x_sm);
                        f_lo[i] = vfmsq_f32(f_lo[i], vsm, wm_lo);
                        f_hi[i] = vfmsq_f32(f_hi[i], vsm, wm_hi);
                    }
                }
            }
        }
        for i in 0..TILE_M {
            vst1q_f32(out.add(i * TILE_N), f_lo[i]);
            vst1q_f32(out.add(i * TILE_N + 4), f_hi[i]);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::similar_names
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

        // 5. True 4-row SDOT parity (Q8_0, Q4_0, Q4_K_M, Q5_K, Q6_K, TQ2_0, I2_S)
        let q8_4 = dot_q8_0_q8_0_4row_aarch64(&w_q8, &w_q8, &w_q8, &w_q8, &x8);
        for &v in &q8_4 {
            assert!((v - r_q8).abs() < 1e-4, "q8_0 4row {v} vs {r_q8}");
        }
        let q4_4 = dot_q4_0_q8_0_4row_aarch64(&w_q4, &w_q4, &w_q4, &w_q4, &x8);
        for &v in &q4_4 {
            assert!((v - r_q4).abs() < 1e-4, "q4_0 4row {v} vs {r_q4}");
        }
        let q4k_4 = dot_q4_k_q8_k_4row_aarch64(&w_q4k, &w_q4k, &w_q4k, &w_q4k, &x8k);
        for &v in &q4k_4 {
            assert!((v - r4k).abs() < 1e-3, "q4_k 4row {v} vs {r4k}");
        }
        let q5k_4 = dot_q5_k_q8_k_4row_aarch64(&w_q5k, &w_q5k, &w_q5k, &w_q5k, &x8k);
        for &v in &q5k_4 {
            assert!((v - r5k).abs() < 1e-3, "q5_k 4row {v} vs {r5k}");
        }
        let q6k_4 = dot_q6_k_q8_k_4row_aarch64(&w_q6k, &w_q6k, &w_q6k, &w_q6k, &x8k);
        for &v in &q6k_4 {
            assert!((v - r6k).abs() < 1e-3, "q6_k 4row {v} vs {r6k}");
        }

        let mut w_tq2 = [0_u8; TQ2_0_BLOCK_BYTES];
        w_tq2[64..66].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
        for (i, b) in w_tq2[0..64].iter_mut().enumerate() {
            *b = ((i * 23 + 5) % 256) as u8;
        }
        let mut tq2_trits = [0_i8; 256];
        let tq2_d = crate::ime::unpack_tq2_0_block_i8(&w_tq2, &mut tq2_trits);
        let r_tq2 = i32_to_f32(
            tq2_trits
                .iter()
                .zip(&x8k[0].qs)
                .map(|(&w, &x)| i32::from(w) * i32::from(x))
                .sum(),
        ) * (tq2_d * x8k[0].d);
        let g_tq2 = dot_tq2_0_q8_k_row_aarch64(&w_tq2, &x8k);
        assert!((g_tq2 - r_tq2).abs() < 1e-3, "tq2_0 {g_tq2} vs {r_tq2}");
        for &v in &dot_tq2_0_q8_k_4row_aarch64(&w_tq2, &w_tq2, &w_tq2, &w_tq2, &x8k) {
            assert!((v - r_tq2).abs() < 1e-3, "tq2_0 4row {v} vs {r_tq2}");
        }

        // 6. is_slice_finite_neon, NEON dequantizers, GELU/GeGLU, and rwkv7_state_row_update_neon
        assert!(is_slice_finite_neon(&a));
        assert!(is_slice_finite_neon(&[]));
        let mut bad = a.clone();
        let last = bad.len() - 1;
        bad[last] = f32::NAN;
        assert!(!is_slice_finite_neon(&bad));
        bad[last] = f32::INFINITY;
        assert!(!is_slice_finite_neon(&bad));
        bad[0] = f32::NEG_INFINITY;
        assert!(!is_slice_finite_neon(&bad));

        let mut dq_q8 = vec![0.0_f32; 64];
        dequantize_q8_0_row_neon(&w_q8, &mut dq_q8);
        let mut dq_q8_ref = [0.0_f32; 32];
        crate::quant::dequantize_q8_0_block(
            w_q8[0..Q8_0_BLOCK_BYTES].try_into().unwrap(),
            &mut dq_q8_ref,
        );
        for (g, r) in dq_q8[..32].iter().zip(&dq_q8_ref) {
            assert!((g - r).abs() < 1e-5, "dequant q8_0 {g} vs {r}");
        }

        let mut dq_q4k = vec![0.0_f32; 256];
        dequantize_q4_k_row_neon(&w_q4k, &mut dq_q4k);
        let mut dq_q4k_ref = [0.0_f32; 256];
        crate::dequantize_q4_k_m_block(&w_q4k, &mut dq_q4k_ref);
        for (g, r) in dq_q4k.iter().zip(&dq_q4k_ref) {
            assert!((g - r).abs() < 1e-4, "dequant q4_k {g} vs {r}");
        }

        let mut dq_q5k = vec![0.0_f32; 256];
        dequantize_q5_k_row_neon(&w_q5k, &mut dq_q5k);
        let mut dq_q5k_ref = [0.0_f32; 256];
        crate::quant::dequantize_q5_k_block(&w_q5k, &mut dq_q5k_ref);
        for (g, r) in dq_q5k.iter().zip(&dq_q5k_ref) {
            assert!((g - r).abs() < 1e-4, "dequant q5_k {g} vs {r}");
        }

        let mut dq_q6k = vec![0.0_f32; 256];
        dequantize_q6_k_row_neon(&w_q6k, &mut dq_q6k);
        let mut dq_q6k_ref = [0.0_f32; 256];
        crate::quant::dequantize_q6_k_block(&w_q6k, &mut dq_q6k_ref);
        for (g, r) in dq_q6k.iter().zip(&dq_q6k_ref) {
            assert!((g - r).abs() < 1e-4, "dequant q6_k {g} vs {r}");
        }

        let mut dq_tq2 = vec![0.0_f32; 256];
        dequantize_tq2_0_row_neon(&w_tq2, &mut dq_tq2);
        for (g, &t) in dq_tq2.iter().zip(&tq2_trits) {
            assert!((*g - tq2_d * f32::from(t)).abs() < 1e-5, "dequant tq2");
        }

        let mut gelu_got = vec![0.0_f32; a.len()];
        gelu_f32_neon(&mut gelu_got, &a);
        for (&x, &g) in a.iter().zip(&gelu_got) {
            let r = crate::swiglu::gelu_scalar_f32(x);
            assert!((g - r).abs() < 1e-3, "gelu({x}): {g} vs {r}");
        }
        let mut geglu_got = vec![0.0_f32; a.len()];
        geglu_f32_neon(&mut geglu_got, &a, &b);
        for ((&gx, &ux), &g) in a.iter().zip(&b).zip(&geglu_got) {
            let r = crate::swiglu::gelu_scalar_f32(gx) * ux;
            assert!((g - r).abs() < 1e-3, "geglu: {g} vs {r}");
        }

        // 7. RepackedWeight fused 1x8 SDOT GEMV & 8x8 I8MM GEMM parity + batched matmul_prequant_q8_parallel
        let q4k_16 = w_q4k.repeat(16);
        let view_q4k = jero_core::TensorView::from_bytes(
            "test.q4k",
            jero_core::QuantType::Q4_K_M,
            &[256, 16],
            0,
            &q4k_16,
        )
        .expect("q4k view");
        let repacked_q4k =
            crate::repack::RepackedWeight::from_tensor(&view_q4k, 16, 256).expect("repack");
        let mut w_q4k_f32 = vec![0.0_f32; 256];
        dequantize_q4_k_row_neon(&w_q4k, &mut w_q4k_f32);
        for m in [1_usize, 5, 9] {
            let inp: Vec<f32> = (0..m * 256)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect();
            let act = crate::repack::QuantizedActQ8::quantize(&inp, m, 256).expect("act");
            let mut out_rep = vec![0.0_f32; m * 16];
            repacked_q4k.gemm(&mut out_rep, &act).expect("gemm");
            let mut out_pq = vec![0.0_f32; m * 16];
            let mut pq = crate::quant_gemm::PreQuantizedInput::new();
            crate::quant_gemm::matmul_prequant_q8_parallel(
                &mut out_pq,
                &view_q4k,
                &inp,
                &mut pq,
                m,
            )
            .expect("pq");
            assert!(out_rep.iter().all(|v| v.is_finite()));
            assert!(out_pq.iter().all(|v| v.is_finite()));
            // Verify `m=1` SDOT/Repacked matches Q8_K closely, and batched `m >= 4` `cblas_sgemm`
            // matches exact f32 dot product while `I8MM` repacked matches `m=1` Q8 per-row.
            if m == 1 {
                for (a_v, b_v) in out_rep.iter().zip(&out_pq) {
                    let tol = b_v.abs().max(1.0) * 0.02;
                    assert!(
                        (a_v - b_v).abs() <= tol,
                        "m=1 repacked {a_v} vs pq {b_v} (tol={tol})"
                    );
                }
            } else {
                for tok in 0..m {
                    let x_tok = &inp[tok * 256..(tok + 1) * 256];
                    let ref_f32: f32 = w_q4k_f32.iter().zip(x_tok).map(|(&wv, &xv)| wv * xv).sum();
                    for col in 0..16 {
                        let pq_v = out_pq[tok * 16 + col];
                        let f_tol = ref_f32.abs().max(1.0) * 1e-3;
                        assert!(
                            (pq_v - ref_f32).abs() <= f_tol,
                            "m={m} tok={tok} col={col} pq {pq_v} vs exact {ref_f32}"
                        );
                    }
                    let act1 =
                        crate::repack::QuantizedActQ8::quantize(x_tok, 1, 256).expect("act1");
                    let mut rep1 = vec![0.0_f32; 16];
                    repacked_q4k.gemm(&mut rep1, &act1).expect("gemm1");
                    for col in 0..16 {
                        let rep_m = out_rep[tok * 16 + col];
                        let tol = rep1[col].abs().max(1.0) * 1e-3;
                        assert!(
                            (rep_m - rep1[col]).abs() <= tol,
                            "m={m} tok={tok} col={col} i8mm {rep_m} vs sdot1 {}",
                            rep1[col]
                        );
                    }
                }
            }
        }
    }
}

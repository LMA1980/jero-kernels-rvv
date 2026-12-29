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
    vaddlvq_s8, vaddq_f32, vaddq_s32, vaddvq_f32, vaddvq_s32, vandq_u8, vandq_u16, vandq_u32,
    vbicq_u16, vbslq_f32, vceqq_u16, vcgeq_f32, vcleq_f32, vcltq_f32, vcombine_f32, vcombine_s8,
    vcombine_s32, vcombine_u8, vcombine_u16, vcreate_u16, vcvtaq_s32_f32, vcvtq_f32_s32,
    vcvtq_f32_u32, vdivq_f32, vdup_n_f32, vdup_n_s32, vdup_n_u8, vdupq_n_f32, vdupq_n_s8,
    vdupq_n_s16, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vfmaq_f32, vfmaq_laneq_f32,
    vfmaq_n_f32, vfmsq_f32, vget_high_f32, vget_high_s8, vget_high_s16, vget_high_u8,
    vget_high_u16, vget_low_f32, vget_low_s8, vget_low_s16, vget_low_u8, vget_low_u16, vld1_u8,
    vld1q_f32, vld1q_s8, vld1q_s32, vld1q_u8, vmaxq_f32, vmaxq_u32, vmaxvq_f32, vmaxvq_u32,
    vminq_f32, vmlal_s8, vmlaq_s32, vmovl_s8, vmovl_s16, vmovl_u8, vmovl_u16, vmovn_s16, vmovn_s32,
    vmulq_f32, vmulq_n_f32, vnegq_f32, vorrq_u8, vpaddlq_s16, vpaddq_s32, vreinterpret_u16_u8,
    vreinterpretq_f32_s32, vreinterpretq_f32_u8, vreinterpretq_f32_u32, vreinterpretq_s8_s64,
    vreinterpretq_s8_u8, vreinterpretq_s32_s64, vreinterpretq_s64_s8, vreinterpretq_s64_s32,
    vreinterpretq_u16_u8, vreinterpretq_u32_f32, vshll_n_u16, vshlq_n_s32, vshlq_n_u8, vshrq_n_u8,
    vshrq_n_u32, vst1_u16, vst1q_f32, vst1q_s8, vst1q_s32, vsubq_f32, vsubq_s8, vsubq_s32,
    vtstq_u8, vzip1q_s64, vzip2q_s64,
};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use std::sync::OnceLock;

#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::ime::{TILE_BYTES, TILE_C, TILE_K, TILE_M, TILE_N, TQ2_0_BLOCK_BYTES};
#[cfg(all(target_arch = "aarch64", not(miri)))]
use crate::quant::{
    I2_S_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, f16_to_f32_finite_fast,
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
    fn BLASSetThreading(threading: core::ffi::c_int) -> core::ffi::c_int;
    fn BLASGetThreading() -> core::ffi::c_int;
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

/// RAII guard pinning macOS `Accelerate` BLAS calls to single-threaded mode while executing
/// inside a parallel region, using atomic reference counting so concurrent drops never
/// re-enable multi-threaded GCD dispatch mid-flight.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[derive(Debug)]
pub(crate) struct SingleThreadedBlasGuard;

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
impl SingleThreadedBlasGuard {
    const BLAS_THREADING_SINGLE_THREADED: core::ffi::c_int = 1;

    fn state() -> (
        &'static core::sync::atomic::AtomicUsize,
        &'static std::sync::Mutex<Option<core::ffi::c_int>>,
    ) {
        use core::sync::atomic::AtomicUsize;
        static DEPTH: AtomicUsize = AtomicUsize::new(0);
        static SAVED: std::sync::Mutex<Option<core::ffi::c_int>> = std::sync::Mutex::new(None);
        (&DEPTH, &SAVED)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_active() -> bool {
        Self::state().0.load(core::sync::atomic::Ordering::Acquire) > 0
    }

    #[inline]
    pub(crate) fn enter() -> Self {
        use core::sync::atomic::Ordering;
        let (depth, saved_mu) = Self::state();
        loop {
            let cur = depth.load(Ordering::Acquire);
            if cur > 0 {
                if depth
                    .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Self;
                }
                continue;
            }
            let mut saved = saved_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if depth.load(Ordering::Acquire) > 0 {
                depth.fetch_add(1, Ordering::AcqRel);
                return Self;
            }
            // SAFETY: Mutex serializes `0 -> 1` transition across threads.
            let prev = unsafe { BLASGetThreading() };
            *saved = Some(prev);
            if prev != Self::BLAS_THREADING_SINGLE_THREADED {
                // SAFETY: Constant `1` selects single-threaded BLAS execution.
                unsafe {
                    let _ = BLASSetThreading(Self::BLAS_THREADING_SINGLE_THREADED);
                }
            }
            depth.store(1, Ordering::Release);
            return Self;
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
impl Drop for SingleThreadedBlasGuard {
    fn drop(&mut self) {
        use core::sync::atomic::Ordering;
        let (depth, saved_mu) = Self::state();
        loop {
            let cur = depth.load(Ordering::Acquire);
            if cur > 1 {
                if depth
                    .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return;
                }
                continue;
            }
            let mut saved = saved_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if depth.load(Ordering::Acquire) > 1 {
                depth.fetch_sub(1, Ordering::AcqRel);
                return;
            }
            depth.store(0, Ordering::Release);
            if let Some(prev) = saved.take()
                && prev != Self::BLAS_THREADING_SINGLE_THREADED
            {
                // SAFETY: Mutex serializes `1 -> 0` restore of mode previously returned by `BLASGetThreading`.
                unsafe {
                    let _ = BLASSetThreading(prev);
                }
            }
            return;
        }
    }
}

/// Public RAII scope pinning macOS `Accelerate` BLAS calls to single-threaded mode while
/// executing multi-layer sequences across `macos_spin_team` workers (zero-sized no-op off macOS
/// `aarch64` or under Miri).
#[derive(Debug)]
pub struct SingleThreadedBlasScope {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    _inner: SingleThreadedBlasGuard,
}

/// Enters a [`SingleThreadedBlasScope`], preventing nested GCD thread oversubscription across
/// consecutive `Accelerate` `cblas_sgemm` and spin-team calls.
#[must_use]
pub fn enter_single_threaded_blas_scope() -> SingleThreadedBlasScope {
    SingleThreadedBlasScope {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
        _inner: SingleThreadedBlasGuard::enter(),
    }
}

// ============================================================================
// macOS User-Space Spin-Then-Park Dynamic Work-Stealing Team
// ============================================================================

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
mod macos_spin_team {
    use core::cell::Cell;
    use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const MAX_WORKERS: usize = 16;
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    const QOS_CLASS_USER_INITIATED: u32 = 0x19;
    const MACH_THREAD_AFFINITY_POLICY: u32 = 4;
    const SPIN_IDLE_DURATION: Duration = Duration::from_micros(250);

    #[repr(C)]
    struct ThreadAffinityPolicyData {
        affinity_tag: core::ffi::c_int,
    }

    unsafe extern "C" {
        fn pthread_self() -> *mut core::ffi::c_void;
        fn pthread_get_qos_class_np(
            thread: *mut core::ffi::c_void,
            qos_class: *mut u32,
            relative_priority: *mut i32,
        ) -> i32;
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        fn mach_thread_self() -> u32;
        fn mach_task_self() -> u32;
        fn mach_port_deallocate(task: u32, name: u32) -> core::ffi::c_int;
        fn thread_policy_set(
            thread: u32,
            flavor: u32,
            policy_info: *const ThreadAffinityPolicyData,
            count: u32,
        ) -> core::ffi::c_int;
    }

    fn host_topology() -> (usize, usize) {
        static TOPO: OnceLock<(usize, usize)> = OnceLock::new();
        *TOPO.get_or_init(|| {
            let total = super::sysctl_i32(c"hw.logicalcpu")
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .unwrap_or(15);
            let super_cpus = super::sysctl_i32(c"hw.perflevel0.physicalcpu")
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0 && v <= total)
                .unwrap_or(5);
            (total, super_cpus)
        })
    }

    thread_local! {
        static IS_SPIN_WORKER: Cell<bool> = const { Cell::new(false) };
    }

    #[repr(align(128))]
    struct AlignedBroadcast(AtomicU64);

    struct SpinTeamShared {
        dispatch_word: AlignedBroadcast,
        desired_qos: [AtomicU32; MAX_WORKERS],
        desired_tag: [core::sync::atomic::AtomicI32; MAX_WORKERS],
        remaining_workers: AtomicUsize,
        next_tile: AtomicUsize,
        num_tiles: AtomicUsize,
        work_fn: AtomicUsize,
        work_ctx: AtomicPtr<()>,
        in_use: AtomicBool,
        panicked: AtomicBool,
        parked_mask: AtomicU32,
        wake_mu: Mutex<()>,
        wake_cv: Condvar,
    }

    impl SpinTeamShared {
        fn new() -> Self {
            Self {
                dispatch_word: AlignedBroadcast(AtomicU64::new(0)),
                desired_qos: core::array::from_fn(|_| AtomicU32::new(QOS_CLASS_USER_INTERACTIVE)),
                desired_tag: core::array::from_fn(|_| core::sync::atomic::AtomicI32::new(0)),
                remaining_workers: AtomicUsize::new(0),
                next_tile: AtomicUsize::new(0),
                num_tiles: AtomicUsize::new(0),
                work_fn: AtomicUsize::new(0),
                work_ctx: AtomicPtr::new(core::ptr::null_mut()),
                in_use: AtomicBool::new(false),
                panicked: AtomicBool::new(false),
                parked_mask: AtomicU32::new(0),
                wake_mu: Mutex::new(()),
                wake_cv: Condvar::new(),
            }
        }

        #[inline]
        fn run_tiles_from_shared(&self) {
            let fn_addr = self.work_fn.load(Ordering::Acquire);
            let ctx = self.work_ctx.load(Ordering::Acquire);
            let total = self.num_tiles.load(Ordering::Acquire);
            if fn_addr == 0 || ctx.is_null() {
                return;
            }
            // SAFETY: Caller keeps `work_fn` and `work_ctx` alive until `remaining_workers == 0`.
            let trampoline: unsafe fn(usize, *const ()) = unsafe { core::mem::transmute(fn_addr) };
            let res = catch_unwind(AssertUnwindSafe(|| {
                loop {
                    let tile = self.next_tile.fetch_add(1, Ordering::Relaxed);
                    if tile >= total {
                        break;
                    }
                    // SAFETY: Trampoline upholds caller closure safety for `tile < total`.
                    unsafe { trampoline(tile, ctx.cast_const()) };
                }
            }));
            if res.is_err() {
                self.panicked.store(true, Ordering::Release);
            }
        }
    }

    struct InUseGuard<'a>(&'a AtomicBool);
    impl Drop for InUseGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    fn spin_worker_loop(worker_id: usize, shared: &Arc<SpinTeamShared>) {
        IS_SPIN_WORKER.set(true);
        let mut local_qos = QOS_CLASS_USER_INTERACTIVE;
        let mut local_tag = 0_i32;
        // SAFETY: Valid Darwin QoS constant and relative priority `0`.
        unsafe {
            let _ = pthread_set_qos_class_self_np(local_qos, 0);
        }
        let bit = 1_u32 << worker_id;
        let mut seen_gen = 0_u64;
        loop {
            let mut spins = 0_u32;
            let mut idle_start: Option<Instant> = None;
            loop {
                let word = shared.dispatch_word.0.load(Ordering::Acquire);
                let g = word >> 8;
                if g != seen_gen {
                    seen_gen = g;
                    if ((word & 0xFF) as usize) > worker_id {
                        break;
                    }
                }
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins.trailing_zeros() >= 8 {
                    let start = *idle_start.get_or_insert_with(Instant::now);
                    if start.elapsed() >= SPIN_IDLE_DURATION {
                        let guard = shared
                            .wake_mu
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        shared.parked_mask.fetch_or(bit, Ordering::SeqCst);
                        let word2 = shared.dispatch_word.0.load(Ordering::SeqCst);
                        let g2 = word2 >> 8;
                        if g2 != seen_gen {
                            seen_gen = g2;
                            if ((word2 & 0xFF) as usize) > worker_id {
                                shared.parked_mask.fetch_and(!bit, Ordering::Release);
                                break;
                            }
                        }
                        drop(shared.wake_cv.wait(guard));
                        shared.parked_mask.fetch_and(!bit, Ordering::Release);
                        let word3 = shared.dispatch_word.0.load(Ordering::Acquire);
                        let g3 = word3 >> 8;
                        if g3 != seen_gen {
                            seen_gen = g3;
                            if ((word3 & 0xFF) as usize) > worker_id {
                                break;
                            }
                        }
                        idle_start = None;
                        spins = 0;
                    }
                }
            }
            let target_qos = shared.desired_qos[worker_id].load(Ordering::Acquire);
            if target_qos != 0 && target_qos != local_qos {
                // SAFETY: `target_qos` is a valid Darwin QoS enum constant.
                unsafe {
                    let _ = pthread_set_qos_class_self_np(target_qos, 0);
                }
                local_qos = target_qos;
            }
            let target_tag = shared.desired_tag[worker_id].load(Ordering::Acquire);
            if target_tag != local_tag {
                let policy = ThreadAffinityPolicyData {
                    affinity_tag: target_tag,
                };
                // SAFETY: Stack-valid affinity policy targeting calling thread port, then deallocated.
                unsafe {
                    let port = mach_thread_self();
                    let _ =
                        thread_policy_set(port, MACH_THREAD_AFFINITY_POLICY, &raw const policy, 1);
                    let _ = mach_port_deallocate(mach_task_self(), port);
                }
                local_tag = target_tag;
            }
            shared.run_tiles_from_shared();
            shared.remaining_workers.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn team() -> &'static Arc<SpinTeamShared> {
        static TEAM: OnceLock<Arc<SpinTeamShared>> = OnceLock::new();
        TEAM.get_or_init(|| {
            let shared = Arc::new(SpinTeamShared::new());
            for worker_id in 1..MAX_WORKERS {
                let s = Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name(format!("jero-m5-spin-{worker_id}"))
                    .spawn(move || spin_worker_loop(worker_id, &s));
            }
            shared
        })
    }

    /// Dispatches `num_tiles` independent tasks dynamically across `active_threads` using
    /// user-space spin-then-park workers. Returns `false` when caller should fall back to Rayon.
    #[allow(clippy::too_many_lines, clippy::items_after_statements)]
    pub(crate) fn try_dispatch_tiles<F>(active_threads: usize, num_tiles: usize, f: &F) -> bool
    where
        F: Fn(usize) + Sync,
    {
        if IS_SPIN_WORKER.get() {
            for tile in 0..num_tiles {
                f(tile);
            }
            return true;
        }
        let (total_cpus, super_cpus) = host_topology();
        let effective_threads = if total_cpus > 4 && active_threads >= total_cpus {
            total_cpus - 1
        } else {
            active_threads
        };
        let workers = effective_threads.min(MAX_WORKERS).min(num_tiles);
        if workers <= 1 || rayon::current_thread_index().is_none() {
            return false;
        }
        let shared = team();
        if shared
            .in_use
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        let _in_use_guard = InUseGuard(&shared.in_use);

        unsafe fn invoke<F: Fn(usize) + Sync>(tile: usize, ctx: *const ()) {
            // SAFETY: Caller keeps `&F` live until all background workers exit `run_tiles_from_shared`.
            let func = unsafe { &*ctx.cast::<F>() };
            func(tile);
        }

        thread_local! {
            static TLS_CALLER_QOS: Cell<(u32, u32)> = const { Cell::new((0, 0)) };
        }
        let (mut caller_qos, mut rem) = TLS_CALLER_QOS.get();
        if rem == 0 || caller_qos == 0 {
            let mut q: u32 = QOS_CLASS_USER_INTERACTIVE;
            let mut rel_prio: i32 = 0;
            // SAFETY: `pthread_self()` and stack pointers are valid for the calling thread.
            unsafe {
                let _ = pthread_get_qos_class_np(pthread_self(), &raw mut q, &raw mut rel_prio);
            }
            caller_qos = if q == 0 {
                QOS_CLASS_USER_INTERACTIVE
            } else {
                q
            };
            rem = 256;
        }
        TLS_CALLER_QOS.set((caller_qos, rem - 1));
        let dual_cluster = caller_qos == QOS_CLASS_USER_INTERACTIVE && workers > super_cpus;
        for id in 1..workers {
            let (qos, tag) = if dual_cluster {
                if id < super_cpus {
                    (QOS_CLASS_USER_INTERACTIVE, 1_i32)
                } else {
                    let group = i32::try_from((id - super_cpus) / 5).unwrap_or(0);
                    (QOS_CLASS_USER_INITIATED, 2 + group)
                }
            } else {
                (caller_qos, 0_i32)
            };
            if shared.desired_qos[id].load(Ordering::Relaxed) != qos {
                shared.desired_qos[id].store(qos, Ordering::Release);
            }
            if shared.desired_tag[id].load(Ordering::Relaxed) != tag {
                shared.desired_tag[id].store(tag, Ordering::Release);
            }
        }
        shared
            .remaining_workers
            .store(workers - 1, Ordering::Release);
        shared.next_tile.store(0, Ordering::Release);
        shared.num_tiles.store(num_tiles, Ordering::Release);
        shared.panicked.store(false, Ordering::Release);
        shared
            .work_fn
            .store(invoke::<F> as *const () as usize, Ordering::Release);
        shared.work_ctx.store(
            core::ptr::from_ref::<F>(f).cast_mut().cast::<()>(),
            Ordering::Release,
        );

        // Single cache-line broadcast paired with each worker's `parked_mask` check.
        let next_gen = (shared.dispatch_word.0.load(Ordering::Relaxed) >> 8)
            .wrapping_add(1)
            .max(1);
        let word = (next_gen << 8) | (workers as u64);
        shared.dispatch_word.0.store(word, Ordering::SeqCst);
        let active_mask: u32 = ((1_u32 << workers) - 1) & !1_u32;
        if (shared.parked_mask.load(Ordering::SeqCst) & active_mask) != 0 {
            let _g = shared
                .wake_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            shared.wake_cv.notify_all();
        }

        // Caller acts as worker 0 and helps drain dynamic tiles.
        shared.run_tiles_from_shared();

        // Wait for all dispatched background workers to finish before returning and releasing `f`.
        let mut wait_spins = 0_u32;
        while shared.remaining_workers.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
            wait_spins = wait_spins.wrapping_add(1);
            if wait_spins >= 262_144 && wait_spins.trailing_zeros() >= 14 {
                std::thread::yield_now();
            }
        }
        shared.work_fn.store(0, Ordering::Release);
        shared
            .work_ctx
            .store(core::ptr::null_mut(), Ordering::Release);

        assert!(
            !shared.panicked.load(Ordering::Acquire),
            "MacosSpinTeam worker panicked during tile dispatch"
        );
        true
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
pub(crate) fn try_spin_parallel_tiles<F>(active_threads: usize, num_tiles: usize, f: &F) -> bool
where
    F: Fn(usize) + Sync,
{
    macos_spin_team::try_dispatch_tiles(active_threads, num_tiles, f)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
pub(crate) fn try_spin_parallel_tiles_try<F>(
    active_threads: usize,
    num_tiles: usize,
    f: F,
) -> Option<Result<(), K3Error>>
where
    F: Fn(usize) -> Result<(), K3Error> + Sync,
{
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    let has_err = AtomicBool::new(false);
    let first_err: Mutex<Option<K3Error>> = Mutex::new(None);
    let dispatched = macos_spin_team::try_dispatch_tiles(active_threads, num_tiles, &|tile| {
        if has_err.load(Ordering::Relaxed) {
            return;
        }
        if let Err(err) = f(tile) {
            has_err.store(true, Ordering::Release);
            let mut slot = first_err
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(err);
            }
        }
    });
    if !dispatched {
        return None;
    }
    if has_err.load(Ordering::Acquire) {
        if let Some(err) = first_err
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Some(Err(err));
        }
    }
    Some(Ok(()))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn validated_f32_cache()
-> &'static std::sync::RwLock<std::collections::HashSet<(usize, usize, u64)>> {
    use std::collections::HashSet;
    use std::sync::RwLock;
    static VALIDATED_F32: OnceLock<RwLock<HashSet<(usize, usize, u64)>>> = OnceLock::new();
    VALIDATED_F32.get_or_init(|| RwLock::new(HashSet::new()))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn f32_slice_cache_key(slice: &[f32]) -> (usize, usize, u64) {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ (slice.len() as u64);
    let step = (slice.len() / 256).max(1);
    for idx in (0..slice.len()).step_by(step) {
        hash ^= u64::from(slice[idx].to_bits());
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let tail_start = slice.len().saturating_sub(16);
    for &v in &slice[tail_start..] {
        hash ^= u64::from(v.to_bits());
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (slice.as_ptr() as usize, slice.len(), hash)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
fn is_f32_weights_finite_cached(slice: &[f32]) -> bool {
    if slice.len() < 16_384 {
        return is_slice_finite_neon(slice);
    }
    let key = f32_slice_cache_key(slice);
    if validated_f32_cache().read().is_ok_and(|g| g.contains(&key)) {
        return true;
    }
    if !is_slice_finite_neon(slice) {
        return false;
    }
    if let Ok(mut g) = validated_f32_cache().write() {
        if g.len() >= 2048 {
            g.clear();
        }
        g.insert(key);
    }
    true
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
/// threshold (`m < 2 || n < 8 || k < 4`), overflow `c_int`, or when any input contains `NaN`/`Inf`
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
    if m < 2 || n < 8 || k < 4 {
        return false;
    }
    if a.len() < m.saturating_mul(k)
        || b_nk.len() < n.saturating_mul(k)
        || c.len() < m.saturating_mul(n)
    {
        return false;
    }
    if !is_slice_finite_neon(&a[..m * k]) || !is_f32_weights_finite_cached(&b_nk[..n * k]) {
        return false;
    }
    sgemm_nt_accelerate_prevalidated_b(m, n, k, a, b_nk, c)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
mod macos_mps_gemm {
    use core::ffi::{CStr, c_char, c_void};
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use super::{
        f32_to_f16_slice_checked_fp16, probe_aarch64_capabilities, try_spin_parallel_tiles,
    };
    use jero_core::QuantType;

    #[allow(clippy::duplicated_attributes)]
    #[link(name = "objc", kind = "dylib")]
    #[link(name = "Foundation", kind = "framework")]
    #[link(name = "Metal", kind = "framework")]
    #[link(name = "MetalPerformanceShaders", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const MPS_DATA_TYPE_FLOAT16: u32 = 0x1000_0010;
    const MPS_DATA_TYPE_FLOAT32: u32 = 0x1000_0020;
    const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
    const MAX_SINGLE_CACHED_WEIGHT_BYTES: usize = 768 * 1024 * 1024;
    const DEFAULT_MAX_WEIGHT_CACHE_BYTES: usize = 6 * 1024 * 1024 * 1024;
    const METAL_GEMM_MSL_SOURCE: &CStr = c"#include <metal_stdlib>
using namespace metal;

struct Q4DequantParams { uint n; uint k; uint k_stride; uint nb; };
struct DebertaGeluParams { uint m; uint n; uint n_stride; uint k_stride; uint has_bias; };
struct DebertaLnParams {
    uint m;
    uint dim;
    uint n_stride;
    uint dim_stride;
    uint has_delta_bias;
    uint has_norm_b;
    float eps;
};

kernel void jero_dequant_q4_0_to_f16(
    device const uchar* raw [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant Q4DequantParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint blk = gid.x;
    uint row = gid.y;
    if (blk >= p.nb || row >= p.n) return;
    device const uchar* wb = raw + ((ulong)row * (ulong)p.nb + (ulong)blk) * 18ul;
    half d = as_type<half>(ushort(((ushort)wb[0]) | (((ushort)wb[1]) << 8)));
    device half* out = dst + (ulong)row * (ulong)p.k_stride + (ulong)(blk * 32u);
    for (uint j = 0u; j < 16u; ++j) {
        uchar byte = wb[2u + j];
        out[j] = half(int(byte & 0xFu) - 8) * d;
        out[j + 16u] = half(int(byte >> 4) - 8) * d;
    }
    if (blk + 1u == p.nb && p.k_stride > p.k) {
        device half* pad = dst + (ulong)row * (ulong)p.k_stride;
        for (uint c = p.k; c < p.k_stride; ++c) {
            pad[c] = half(0.0h);
        }
    }
}

kernel void jero_bias_gelu_f32_to_f16(
    device const float* inp [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    device atomic_uint* overflow_flag [[buffer(3)]],
    constant DebertaGeluParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.k_stride) return;
    if (col >= p.n) {
        out_f16[(ulong)row * (ulong)p.k_stride + (ulong)col] = half(0.0h);
        return;
    }
    float x = inp[(ulong)row * (ulong)p.n_stride + (ulong)col];
    if (p.has_bias != 0u) {
        x += bias[col];
    }
    float g;
    if (!isfinite(x)) {
        g = 0.0f;
    } else if (x < -15.0f) {
        g = 0.0f;
    } else if (x >= 15.0f) {
        g = x;
    } else {
        float inner = x * (1.0f + 0.044715f * x * x);
        float z = clamp(-1.5957692f * inner, -88.0f, 88.0f);
        g = x / (1.0f + exp(z));
    }
    if (!isfinite(g) || fabs(g) > 65500.0f) {
        atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
        g = 0.0f;
    }
    out_f16[(ulong)row * (ulong)p.k_stride + (ulong)col] = half(g);
}

kernel void jero_residual_bias_layernorm_f32(
    device float* residual [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* delta_bias [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device const float* norm_b [[buffer(4)]],
    device half* normed_f16 [[buffer(5)]],
    device atomic_uint* overflow_flag [[buffer(6)]],
    constant DebertaLnParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.m) return;
    threadgroup float smem[256];
    ulong r_off = (ulong)row * (ulong)p.dim;
    ulong d_off = (ulong)row * (ulong)p.n_stride;
    ulong f_off = (ulong)row * (ulong)p.dim_stride;

    float sum = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        float v = residual[r_off + (ulong)c] + delta[d_off + (ulong)c];
        if (p.has_delta_bias != 0u) {
            v += delta_bias[c];
        }
        residual[r_off + (ulong)c] = v;
        sum += v;
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / (float)p.dim;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var_sum = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        float diff = residual[r_off + (ulong)c] - mean;
        var_sum += diff * diff;
    }
    smem[tid] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(smem[0] / (float)p.dim + p.eps);

    for (uint c = tid; c < p.dim; c += 256u) {
        float val = (residual[r_off + (ulong)c] - mean) * inv_std * norm_w[c];
        if (p.has_norm_b != 0u) {
            val += norm_b[c];
        }
        residual[r_off + (ulong)c] = val;
        if (!isfinite(val) || fabs(val) > 65500.0f) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            normed_f16[f_off + (ulong)c] = half(0.0h);
        } else {
            normed_f16[f_off + (ulong)c] = half(val);
        }
    }
    for (uint c = p.dim + tid; c < p.dim_stride; c += 256u) {
        normed_f16[f_off + (ulong)c] = half(0.0h);
    }
}
struct DebertaAttnParams {
    uint m;
    uint dim;
    uint n_heads;
    uint head_dim;
    uint qkv_n_stride;
    uint dim_stride;
    uint has_qkv_b;
    float scale;
};

kernel void jero_deberta_disentangled_attn_f32(
    device const float* qkv [[buffer(0)]],
    device const float* qkv_b [[buffer(1)]],
    device const float* q_pos [[buffer(2)]],
    device const float* k_pos [[buffer(3)]],
    device const uint* rel_buckets [[buffer(4)]],
    device half* attn_f16 [[buffer(5)]],
    device atomic_uint* overflow_flag [[buffer(6)]],
    constant DebertaAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint i = tgid.x;
    uint h = tgid.y;
    if (i >= p.m || h >= p.n_heads) return;

    threadgroup float q_sh[128];
    threadgroup float scores_sh[512];
    threadgroup float red_sh[64];

    uint h_off = h * p.head_dim;
    ulong qi_base = (ulong)i * (ulong)p.qkv_n_stride + (ulong)h_off;
    for (uint d = tid; d < p.head_dim; d += 64u) {
        float qv = qkv[qi_base + (ulong)d];
        if (p.has_qkv_b != 0u) {
            qv += qkv_b[h_off + d];
        }
        q_sh[d] = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < p.m; j += 64u) {
        uint bij = rel_buckets[(ulong)i * (ulong)p.m + (ulong)j];
        uint bji = rel_buckets[(ulong)j * (ulong)p.m + (ulong)i];
        ulong kj_base = (ulong)j * (ulong)p.qkv_n_stride + (ulong)p.dim + (ulong)h_off;
        ulong kp_base = (ulong)bij * (ulong)p.dim + (ulong)h_off;
        ulong qp_base = (ulong)bji * (ulong)p.dim + (ulong)h_off;
        float acc = 0.0f;
        for (uint d = 0u; d < p.head_dim; ++d) {
            float kd = qkv[kj_base + (ulong)d];
            if (p.has_qkv_b != 0u) {
                kd += qkv_b[p.dim + h_off + d];
            }
            acc += q_sh[d] * (kd + k_pos[kp_base + (ulong)d]) + kd * q_pos[qp_base + (ulong)d];
        }
        scores_sh[j] = acc * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint j = tid; j < p.m; j += 64u) {
        local_max = fmax(local_max, scores_sh[j]);
    }
    red_sh[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (tid < s) {
            red_sh[tid] = fmax(red_sh[tid], red_sh[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_s = red_sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint j = tid; j < p.m; j += 64u) {
        float e = exp(clamp(scores_sh[j] - max_s, -88.0f, 0.0f));
        scores_sh[j] = e;
        local_sum += e;
    }
    red_sh[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (tid < s) {
            red_sh[tid] += red_sh[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (red_sh[0] > 0.0f && isfinite(red_sh[0])) ? (1.0f / red_sh[0]) : (1.0f / (float)p.m);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong v_bias_off = (ulong)(2u * p.dim + h_off);
    ulong out_base = (ulong)i * (ulong)p.dim_stride + (ulong)h_off;
    for (uint d = tid; d < p.head_dim; d += 64u) {
        float out_acc = 0.0f;
        float vb = (p.has_qkv_b != 0u) ? qkv_b[v_bias_off + (ulong)d] : 0.0f;
        for (uint j = 0u; j < p.m; ++j) {
            ulong vj_idx = (ulong)j * (ulong)p.qkv_n_stride + (ulong)(2u * p.dim + h_off + d);
            out_acc += (scores_sh[j] * inv_sum) * (qkv[vj_idx] + vb);
        }
        if (!isfinite(out_acc) || fabs(out_acc) > 65500.0f) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            out_acc = 0.0f;
        }
        attn_f16[out_base + (ulong)d] = half(out_acc);
    }
}

struct DorySwigluNormParams {
    uint m;
    uint ffn_dim;
    uint gu_n_stride;
    uint ffn_k_stride;
    float sqrt_embd;
    float eps;
};

kernel void jero_dory_swiglu_l2norm_f16(
    device const float* gu_c [[buffer(0)]],
    device const float* gate_scale [[buffer(1)]],
    device const float* up_scale [[buffer(2)]],
    device half* a2_f16 [[buffer(3)]],
    device atomic_uint* overflow_flag [[buffer(4)]],
    constant DorySwigluNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    threadgroup float sh_sum[8];
    ulong gu_base = (ulong)row * (ulong)p.gu_n_stride;
    ulong dst_base = (ulong)row * (ulong)p.ffn_k_stride;
    float local_sq = 0.0f;
    for (uint j = tid; j < p.ffn_dim; j += 256u) {
        float g = gu_c[gu_base + (ulong)j] * (gate_scale[j] * p.sqrt_embd);
        float u = gu_c[gu_base + (ulong)(p.ffn_dim + j)] * (up_scale[j] * p.sqrt_embd);
        float eg = exp(clamp(-g, -88.0f, 88.0f));
        float val = (g / (1.0f + eg)) * u;
        if (!isfinite(val)) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            val = 0.0f;
        }
        local_sq += val * val;
    }
    float sg_sq = simd_sum(local_sq);
    if (simd_lane == 0u) {
        sh_sum[simd_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sh_sum[i];
        sh_sum[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_sq = sh_sum[0];
    if (!isfinite(sum_sq)) {
        if (tid == 0u) atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
        sum_sq = 0.0f;
    }
    float eps = max(p.eps, 1e-6f);
    float denom = sqrt(sum_sq + eps);
    float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
    for (uint j = tid; j < p.ffn_dim; j += 256u) {
        float g = gu_c[gu_base + (ulong)j] * (gate_scale[j] * p.sqrt_embd);
        float u = gu_c[gu_base + (ulong)(p.ffn_dim + j)] * (up_scale[j] * p.sqrt_embd);
        float eg = exp(clamp(-g, -88.0f, 88.0f));
        float out_v = ((g / (1.0f + eg)) * u) * inv;
        if (!isfinite(out_v) || fabs(out_v) > 65500.0f) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            out_v = 0.0f;
        }
        a2_f16[dst_base + (ulong)j] = half(out_v);
    }
    for (uint j = p.ffn_dim + tid; j < p.ffn_k_stride; j += 256u) {
        a2_f16[dst_base + (ulong)j] = half(0.0f);
    }
}

struct DoryL2NormParams {
    uint m;
    uint dim;
    uint n_stride;
    float eps;
};

kernel void jero_dory_l2norm_rows_f32(
    device float* x [[buffer(0)]],
    device atomic_uint* overflow_flag [[buffer(1)]],
    constant DoryL2NormParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    threadgroup float sh_sum[8];
    ulong base = (ulong)row * (ulong)p.n_stride;
    float local_sq = 0.0f;
    for (uint j = tid; j < p.dim; j += 256u) {
        float v = x[base + (ulong)j];
        if (!isfinite(v)) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            v = 0.0f;
        }
        local_sq += v * v;
    }
    float sg_sq = simd_sum(local_sq);
    if (simd_lane == 0u) sh_sum[simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sh_sum[i];
        sh_sum[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_sq = sh_sum[0];
    if (!isfinite(sum_sq)) {
        if (tid == 0u) atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
        sum_sq = 0.0f;
    }
    float eps = max(p.eps, 1e-6f);
    float denom = sqrt(sum_sq + eps);
    float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
    for (uint j = tid; j < p.dim; j += 256u) {
        x[base + (ulong)j] *= inv;
    }
}

struct BitNetActSubLnParams {
    uint m;
    uint ffn_dim;
    uint n_stride;
    uint c_up_f32_off;
    uint ffn_k_stride;
    uint use_relu2;
    float eps;
};

kernel void jero_bitnet_act_subln_f16(
    device const float* gu_c [[buffer(0)]],
    device const float* sub_norm_w [[buffer(1)]],
    device half* a2_f16 [[buffer(2)]],
    device atomic_uint* overflow_flag [[buffer(3)]],
    constant BitNetActSubLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    threadgroup float sh_red[8];
    ulong g_base = (ulong)row * (ulong)p.n_stride;
    ulong u_base = (ulong)p.c_up_f32_off + g_base;
    ulong dst_base = (ulong)row * (ulong)p.ffn_k_stride;

    float local_sq = 0.0f;
    for (uint j = tid; j < p.ffn_dim; j += 256u) {
        float g = gu_c[g_base + (ulong)j];
        float u = gu_c[u_base + (ulong)j];
        float v;
        if (p.use_relu2 != 0u) {
            float r = max(g, 0.0f);
            v = (r * r) * u;
        } else {
            float eg = exp(clamp(-g, -88.0f, 88.0f));
            v = (g / (1.0f + eg)) * u;
        }
        if (!isfinite(v)) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            v = 0.0f;
        }
        local_sq += v * v;
    }
    float sg_sq = simd_sum(local_sq);
    if (simd_lane == 0u) sh_red[simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) total += sh_red[i];
        sh_red[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_sq = sh_red[0];
    if (!isfinite(sum_sq)) {
        if (tid == 0u) atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
        sum_sq = 0.0f;
    }
    float eps = max(p.eps, 1e-6f);
    float inv_rms = rsqrt(sum_sq / (float)p.ffn_dim + eps);

    float local_max = 0.0f;
    for (uint j = tid; j < p.ffn_dim; j += 256u) {
        float g = gu_c[g_base + (ulong)j];
        float u = gu_c[u_base + (ulong)j];
        float v;
        if (p.use_relu2 != 0u) {
            float r = max(g, 0.0f);
            v = (r * r) * u;
        } else {
            float eg = exp(clamp(-g, -88.0f, 88.0f));
            v = (g / (1.0f + eg)) * u;
        }
        float yn = v * inv_rms * sub_norm_w[j];
        if (!isfinite(yn)) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            yn = 0.0f;
        }
        local_max = max(local_max, fabs(yn));
    }
    float sg_max = simd_max(local_max);
    if (simd_lane == 0u) sh_red[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = 0.0f;
        for (uint i = 0u; i < 8u; ++i) mx = max(mx, sh_red[i]);
        sh_red[0] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_absmax = sh_red[0];
    if (!isfinite(row_absmax)) {
        if (tid == 0u) atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
        row_absmax = 0.0f;
    }
    float q_scale = (row_absmax > 0.0f) ? (127.0f / row_absmax) : 0.0f;
    float deq_scale = row_absmax / 127.0f;
    for (uint j = tid; j < p.ffn_dim; j += 256u) {
        float g = gu_c[g_base + (ulong)j];
        float u = gu_c[u_base + (ulong)j];
        float v;
        if (p.use_relu2 != 0u) {
            float r = max(g, 0.0f);
            v = (r * r) * u;
        } else {
            float eg = exp(clamp(-g, -88.0f, 88.0f));
            v = (g / (1.0f + eg)) * u;
        }
        float yn = v * inv_rms * sub_norm_w[j];
        float q = clamp(rint(yn * q_scale), -127.0f, 127.0f);
        float out_v = q * deq_scale;
        if (!isfinite(out_v) || fabs(out_v) > 65500.0f) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            out_v = 0.0f;
        }
        a2_f16[dst_base + (ulong)j] = half(out_v);
    }
    for (uint j = p.ffn_dim + tid; j < p.ffn_k_stride; j += 256u) {
        a2_f16[dst_base + (ulong)j] = half(0.0f);
    }
}

struct FfnActF16Params {
    uint m;
    uint ffn_dim;
    uint n_stride;
    uint c_up_f32_off;
    uint ffn_k_stride;
    uint mode; // 0 = split gate+up SwiGLU, 1 = interleaved [gate|up] SwiGLU, 2 = unary ReLU^2
};

kernel void jero_ffn_act_f32_to_f16(
    device const float* c_buf [[buffer(0)]],
    device half* mid_a_f16 [[buffer(1)]],
    device atomic_uint* overflow_flag [[buffer(2)]],
    constant FfnActF16Params& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.m) return;
    ulong g_base = (ulong)row * (ulong)p.n_stride;
    ulong u_base = (p.mode == 1u)
        ? (g_base + (ulong)p.ffn_dim)
        : ((ulong)p.c_up_f32_off + g_base);
    ulong dst_base = (ulong)row * (ulong)p.ffn_k_stride;
    for (uint j = tid; j < p.ffn_dim; j += 256u) {
        float g = c_buf[g_base + (ulong)j];
        float out_v;
        if (p.mode == 2u) {
            if (!isfinite(g)) {
                atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
                out_v = 0.0f;
            } else {
                float r = max(g, 0.0f);
                out_v = r * r;
            }
        } else {
            float u = c_buf[u_base + (ulong)j];
            if (!isfinite(g) || !isfinite(u)) {
                atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
                out_v = 0.0f;
            } else {
                float eg = exp(clamp(-g, -88.0f, 88.0f));
                out_v = (g / (1.0f + eg)) * u;
            }
        }
        if (!isfinite(out_v) || fabs(out_v) > 65500.0f) {
            atomic_store_explicit(overflow_flag, 1u, memory_order_relaxed);
            out_v = 0.0f;
        }
        mid_a_f16[dst_base + (ulong)j] = half(out_v);
    }
    for (uint j = p.ffn_dim + tid; j < p.ffn_k_stride; j += 256u) {
        mid_a_f16[dst_base + (ulong)j] = half(0.0f);
    }
}
";

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtlSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4DequantParams {
        n: u32,
        k: u32,
        k_stride: u32,
        nb: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FfnActF16Params {
        m: u32,
        ffn_dim: u32,
        n_stride: u32,
        c_up_f32_off: u32,
        ffn_k_stride: u32,
        mode: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DebertaGeluParams {
        m: u32,
        n: u32,
        n_stride: u32,
        k_stride: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DebertaLnParams {
        m: u32,
        dim: u32,
        n_stride: u32,
        dim_stride: u32,
        has_delta_bias: u32,
        has_norm_b: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DebertaAttnParams {
        m: u32,
        dim: u32,
        n_heads: u32,
        head_dim: u32,
        qkv_n_stride: u32,
        dim_stride: u32,
        has_qkv_b: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DorySwigluNormParams {
        m: u32,
        ffn_dim: u32,
        gu_n_stride: u32,
        ffn_k_stride: u32,
        sqrt_embd: f32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DoryL2NormParams {
        m: u32,
        dim: u32,
        n_stride: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BitNetActSubLnParams {
        m: u32,
        ffn_dim: u32,
        n_stride: u32,
        c_up_f32_off: u32,
        ffn_k_stride: u32,
        use_relu2: u32,
        eps: f32,
    }

    fn max_weight_cache_bytes() -> usize {
        static LIMIT: OnceLock<usize> = OnceLock::new();
        *LIMIT.get_or_init(|| {
            if let Some(mib) = std::env::var("JERO_MPS_WEIGHT_CACHE_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
            {
                return mib.saturating_mul(1024 * 1024);
            }
            let mut mem: u64 = 0;
            let mut len = size_of::<u64>();
            #[allow(clippy::items_after_statements)]
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const c_char,
                    oldp: *mut c_void,
                    oldlenp: *mut usize,
                    newp: *const c_void,
                    newlen: usize,
                ) -> core::ffi::c_int;
            }
            // SAFETY: Valid static C string and stack-allocated `u64` output buffer.
            let rc = unsafe {
                sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    (&raw mut mem).cast::<c_void>(),
                    &raw mut len,
                    core::ptr::null(),
                    0,
                )
            };
            if rc == 0 && len == size_of::<u64>() && mem > 0 {
                usize::try_from(mem / 3)
                    .unwrap_or(DEFAULT_MAX_WEIGHT_CACHE_BYTES)
                    .clamp(4 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024)
            } else {
                DEFAULT_MAX_WEIGHT_CACHE_BYTES
            }
        })
    }

    #[derive(Clone, Copy)]
    struct ObjPtr(*mut c_void);
    // SAFETY: Metal devices, command queues, and shared buffers are thread-safe under our Mutex serialization.
    unsafe impl Send for ObjPtr {}
    // SAFETY: Same synchronization guarantee.
    unsafe impl Sync for ObjPtr {}

    #[derive(Clone, Copy, Hash, PartialEq, Eq)]
    struct WeightCacheKey {
        hash_lo: u64,
        hash_hi: u64,
        len: usize,
        quant_tag: u8,
        n: usize,
        k: usize,
    }

    impl WeightCacheKey {
        fn from_bytes(bytes: &[u8], quant_tag: u8, n: usize, k: usize, salt: u64) -> Self {
            let (hash_lo, hash_hi) = fnv128_weight_bytes(bytes);
            Self {
                hash_lo,
                hash_hi: hash_hi ^ salt,
                len: bytes.len(),
                quant_tag,
                n,
                k,
            }
        }
    }

    fn clear_weight_cache(eng: &MpsEngine, sc: &mut MpsScratch) {
        for (_, entry) in sc.cache.drain() {
            // SAFETY: Every cached entry holds a retained shared MTLBuffer owned by `sc.cache`.
            unsafe {
                release_obj(eng.sel_release.0, entry.buf.0);
            }
        }
        sc.cache_bytes = 0;
    }

    struct CachedWeightBuf {
        buf: ObjPtr,
    }

    struct MpsScratch {
        a_buf: ObjPtr,
        a_cap: usize,
        b_buf: ObjPtr,
        b_cap: usize,
        c_buf: ObjPtr,
        c_cap: usize,
        d_res_buf: ObjPtr,
        d_res_cap: usize,
        d_ffn_f32_buf: ObjPtr,
        d_ffn_f32_cap: usize,
        d_ffn_f16_buf: ObjPtr,
        d_ffn_f16_cap: usize,
        d_flag_buf: ObjPtr,
        d_flag_cap: usize,
        d_rel_buf: ObjPtr,
        d_rel_cap: usize,
        mid_a_buf: ObjPtr,
        mid_a_cap: usize,
        d_c2_buf: ObjPtr,
        d_c2_cap: usize,
        cache: HashMap<WeightCacheKey, CachedWeightBuf>,
        cache_bytes: usize,
        mm_cache: HashMap<(usize, usize, usize), ObjPtr>,
        tmp_f32: Vec<f32>,
        sel_release: ObjPtr,
    }

    impl Drop for MpsScratch {
        fn drop(&mut self) {
            if self.sel_release.0.is_null() {
                return;
            }
            // SAFETY: Mutex owner has exclusive ownership on drop; no command buffer is in flight.
            unsafe {
                release_obj(self.sel_release.0, self.a_buf.0);
                release_obj(self.sel_release.0, self.b_buf.0);
                release_obj(self.sel_release.0, self.c_buf.0);
                release_obj(self.sel_release.0, self.d_res_buf.0);
                release_obj(self.sel_release.0, self.d_ffn_f32_buf.0);
                release_obj(self.sel_release.0, self.d_ffn_f16_buf.0);
                release_obj(self.sel_release.0, self.d_flag_buf.0);
                release_obj(self.sel_release.0, self.d_rel_buf.0);
                release_obj(self.sel_release.0, self.mid_a_buf.0);
                release_obj(self.sel_release.0, self.d_c2_buf.0);
                for (_, entry) in self.cache.drain() {
                    release_obj(self.sel_release.0, entry.buf.0);
                }
                for (_, mm) in self.mm_cache.drain() {
                    release_obj(self.sel_release.0, mm.0);
                }
            }
        }
    }

    struct MpsEngine {
        device: ObjPtr,
        queue: ObjPtr,
        cls_desc: ObjPtr,
        cls_mat: ObjPtr,
        cls_mm: ObjPtr,
        sel_new_buffer: ObjPtr,
        sel_contents: ObjPtr,
        sel_desc: ObjPtr,
        sel_alloc: ObjPtr,
        sel_init_mat: ObjPtr,
        sel_init_mat_off: ObjPtr,
        sel_init_mm: ObjPtr,
        sel_cmd_buf: ObjPtr,
        sel_encode: ObjPtr,
        sel_commit: ObjPtr,
        sel_wait: ObjPtr,
        sel_status: ObjPtr,
        sel_release: ObjPtr,
        q4_dequant_pso: ObjPtr,
        gelu_f16_pso: ObjPtr,
        res_ln_pso: ObjPtr,
        disentangled_attn_pso: ObjPtr,
        dory_swiglu_pso: ObjPtr,
        dory_l2norm_pso: ObjPtr,
        bitnet_act_subln_pso: ObjPtr,
        ffn_act_f16_pso: ObjPtr,
        #[allow(dead_code)]
        metal_compile_err: Option<String>,
        sel_compute_enc: ObjPtr,
        sel_set_pso: ObjPtr,
        sel_set_buf: ObjPtr,
        sel_set_bytes: ObjPtr,
        sel_dispatch: ObjPtr,
        sel_end_enc: ObjPtr,
        scratch: Mutex<MpsScratch>,
    }

    #[inline]
    unsafe fn msg_send_fn<F: Copy>() -> F {
        let p = objc_msgSend as *const ();
        // SAFETY: Caller supplies the exact non-variadic `unsafe extern "C" fn` ABI signature.
        unsafe { core::mem::transmute_copy(&p) }
    }

    #[inline]
    unsafe fn release_obj(sel_release: *mut c_void, obj: *mut c_void) {
        if !obj.is_null() {
            // SAFETY: Caller guarantees `obj` and `sel_release` are valid Objective-C pointers.
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) = unsafe { msg_send_fn() };
            // SAFETY: `release` matches `(*mut c_void, *mut c_void) -> ()`.
            unsafe { f(obj, sel_release) };
        }
    }

    #[inline]
    unsafe fn alloc_shared_buffer(
        device: *mut c_void,
        sel_new_buffer: *mut c_void,
        len: usize,
    ) -> *mut c_void {
        // SAFETY: Caller guarantees valid Metal device and `newBufferWithLength:options:` selector.
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize) -> *mut c_void =
            unsafe { msg_send_fn() };
        // SAFETY: Signature matches `newBufferWithLength:options:`.
        unsafe {
            f(
                device,
                sel_new_buffer,
                len.max(256),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        }
    }

    #[inline]
    unsafe fn buffer_contents(sel_contents: *mut c_void, buf: *mut c_void) -> *mut c_void {
        // SAFETY: Caller guarantees valid Metal buffer and `contents` selector.
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            unsafe { msg_send_fn() };
        // SAFETY: Signature matches `-[MTLBuffer contents]`.
        unsafe { f(buf, sel_contents) }
    }

    fn sel(name: &CStr) -> *mut c_void {
        // SAFETY: `name` is a static NUL-terminated C string.
        unsafe { sel_registerName(name.as_ptr()) }
    }

    fn cls(name: &CStr) -> *mut c_void {
        // SAFETY: `name` is a static NUL-terminated C string.
        unsafe { objc_getClass(name.as_ptr()) }
    }

    fn engine() -> Option<&'static MpsEngine> {
        static ENGINE: OnceLock<Option<MpsEngine>> = OnceLock::new();
        ENGINE
            .get_or_init(|| {
                if !probe_aarch64_capabilities().fp16 {
                    return None;
                }
                // SAFETY: Initializes the default Metal device, queue, and immutable ObjC class/selector refs.
                unsafe {
                    let pool = objc_autoreleasePoolPush();
                    let device = MTLCreateSystemDefaultDevice();
                    if device.is_null() {
                        objc_autoreleasePoolPop(pool);
                        return None;
                    }
                    let sel_new_queue = sel(c"newCommandQueue");
                    let f_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                        msg_send_fn();
                    let queue = f_queue(device, sel_new_queue);
                    let cls_desc = cls(c"MPSMatrixDescriptor");
                    let cls_mat = cls(c"MPSMatrix");
                    let cls_mm = cls(c"MPSMatrixMultiplication");
                    let sel_release = sel(c"release");
                    let (
                        q4_dequant_pso,
                        gelu_f16_pso,
                        res_ln_pso,
                        disentangled_attn_pso,
                        dory_swiglu_pso,
                        dory_l2norm_pso,
                        bitnet_act_subln_pso,
                        ffn_act_f16_pso,
                        metal_compile_err,
                    ) = {
                        let cls_nsstring = cls(c"NSString");
                        let sel_str_utf8 = sel(c"stringWithUTF8String:");
                        let sel_new_lib = sel(c"newLibraryWithSource:options:error:");
                        let sel_new_fn = sel(c"newFunctionWithName:");
                        let sel_new_pso = sel(c"newComputePipelineStateWithFunction:error:");
                        let sel_desc_err = sel(c"localizedDescription");
                        let sel_utf8 = sel(c"UTF8String");
                        let read_ns_err = |err: *mut c_void| -> Option<String> {
                            if err.is_null() {
                                return None;
                            }
                            let f_obj: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                                msg_send_fn();
                            let f_cstr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char =
                                msg_send_fn();
                            let desc = f_obj(err, sel_desc_err);
                            if desc.is_null() {
                                return None;
                            }
                            let cstr = f_cstr(desc, sel_utf8);
                            (!cstr.is_null())
                                .then(|| CStr::from_ptr(cstr).to_string_lossy().into_owned())
                        };
                        if cls_nsstring.is_null() {
                            (
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                core::ptr::null_mut(),
                                Some("NSString class missing".to_owned()),
                            )
                        } else {
                            let f_str: unsafe extern "C" fn(
                                *mut c_void,
                                *mut c_void,
                                *const c_char,
                            ) -> *mut c_void = msg_send_fn();
                            let f_lib: unsafe extern "C" fn(
                                *mut c_void,
                                *mut c_void,
                                *mut c_void,
                                *mut c_void,
                                *mut *mut c_void,
                            ) -> *mut c_void = msg_send_fn();
                            let f_fn: unsafe extern "C" fn(
                                *mut c_void,
                                *mut c_void,
                                *mut c_void,
                            ) -> *mut c_void = msg_send_fn();
                            let f_pso: unsafe extern "C" fn(
                                *mut c_void,
                                *mut c_void,
                                *mut c_void,
                                *mut *mut c_void,
                            ) -> *mut c_void = msg_send_fn();
                            let src =
                                f_str(cls_nsstring, sel_str_utf8, METAL_GEMM_MSL_SOURCE.as_ptr());
                            let mut err_ptr: *mut c_void = core::ptr::null_mut();
                            let lib = if src.is_null() {
                                core::ptr::null_mut()
                            } else {
                                f_lib(
                                    device,
                                    sel_new_lib,
                                    src,
                                    core::ptr::null_mut(),
                                    &raw mut err_ptr,
                                )
                            };
                            let mut compile_err = read_ns_err(err_ptr);
                            let compile_fn = |name: &CStr, err_out: &mut Option<String>| {
                                if lib.is_null() {
                                    return core::ptr::null_mut();
                                }
                                let fn_name = f_str(cls_nsstring, sel_str_utf8, name.as_ptr());
                                let func = if fn_name.is_null() {
                                    core::ptr::null_mut()
                                } else {
                                    f_fn(lib, sel_new_fn, fn_name)
                                };
                                let mut pso_err: *mut c_void = core::ptr::null_mut();
                                let pso = if func.is_null() {
                                    core::ptr::null_mut()
                                } else {
                                    f_pso(device, sel_new_pso, func, &raw mut pso_err)
                                };
                                if pso.is_null() && err_out.is_none() {
                                    *err_out = read_ns_err(pso_err);
                                }
                                release_obj(sel_release, func);
                                pso
                            };
                            let q4_pso =
                                compile_fn(c"jero_dequant_q4_0_to_f16", &mut compile_err);
                            let gelu_pso =
                                compile_fn(c"jero_bias_gelu_f32_to_f16", &mut compile_err);
                            let ln_pso =
                                compile_fn(c"jero_residual_bias_layernorm_f32", &mut compile_err);
                            let attn_pso =
                                compile_fn(c"jero_deberta_disentangled_attn_f32", &mut compile_err);
                            let dory_swiglu_pso =
                                compile_fn(c"jero_dory_swiglu_l2norm_f16", &mut compile_err);
                            let dory_l2norm_pso =
                                compile_fn(c"jero_dory_l2norm_rows_f32", &mut compile_err);
                            let bitnet_act_pso =
                                compile_fn(c"jero_bitnet_act_subln_f16", &mut compile_err);
                            let ffn_act_pso =
                                compile_fn(c"jero_ffn_act_f32_to_f16", &mut compile_err);
                            release_obj(sel_release, lib);
                            (
                                q4_pso,
                                gelu_pso,
                                ln_pso,
                                attn_pso,
                                dory_swiglu_pso,
                                dory_l2norm_pso,
                                bitnet_act_pso,
                                ffn_act_pso,
                                compile_err,
                            )
                        }
                    };
                    let eng = (!queue.is_null()
                        && !cls_desc.is_null()
                        && !cls_mat.is_null()
                        && !cls_mm.is_null())
                    .then(|| MpsEngine {
                        device: ObjPtr(device),
                        queue: ObjPtr(queue),
                        cls_desc: ObjPtr(cls_desc),
                        cls_mat: ObjPtr(cls_mat),
                        cls_mm: ObjPtr(cls_mm),
                        sel_new_buffer: ObjPtr(sel(c"newBufferWithLength:options:")),
                        sel_contents: ObjPtr(sel(c"contents")),
                        sel_desc: ObjPtr(sel(c"matrixDescriptorWithRows:columns:rowBytes:dataType:")),
                        sel_alloc: ObjPtr(sel(c"alloc")),
                        sel_init_mat: ObjPtr(sel(c"initWithBuffer:descriptor:")),
                        sel_init_mat_off: ObjPtr(sel(c"initWithBuffer:offset:descriptor:")),
                        sel_init_mm: ObjPtr(sel(c"initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:")),
                        sel_cmd_buf: ObjPtr(sel(c"commandBuffer")),
                        sel_encode: ObjPtr(sel(c"encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:")),
                        sel_commit: ObjPtr(sel(c"commit")),
                        sel_wait: ObjPtr(sel(c"waitUntilCompleted")),
                        sel_status: ObjPtr(sel(c"status")),
                        sel_release: ObjPtr(sel_release),
                        q4_dequant_pso: ObjPtr(q4_dequant_pso),
                        gelu_f16_pso: ObjPtr(gelu_f16_pso),
                        res_ln_pso: ObjPtr(res_ln_pso),
                        disentangled_attn_pso: ObjPtr(disentangled_attn_pso),
                        dory_swiglu_pso: ObjPtr(dory_swiglu_pso),
                        dory_l2norm_pso: ObjPtr(dory_l2norm_pso),
                        bitnet_act_subln_pso: ObjPtr(bitnet_act_subln_pso),
                        ffn_act_f16_pso: ObjPtr(ffn_act_f16_pso),
                        metal_compile_err,
                        sel_compute_enc: ObjPtr(sel(c"computeCommandEncoder")),
                        sel_set_pso: ObjPtr(sel(c"setComputePipelineState:")),
                        sel_set_buf: ObjPtr(sel(c"setBuffer:offset:atIndex:")),
                        sel_set_bytes: ObjPtr(sel(c"setBytes:length:atIndex:")),
                        sel_dispatch: ObjPtr(sel(c"dispatchThreadgroups:threadsPerThreadgroup:")),
                        sel_end_enc: ObjPtr(sel(c"endEncoding")),
                        scratch: Mutex::new(MpsScratch {
                            a_buf: ObjPtr(core::ptr::null_mut()),
                            a_cap: 0,
                            b_buf: ObjPtr(core::ptr::null_mut()),
                            b_cap: 0,
                            c_buf: ObjPtr(core::ptr::null_mut()),
                            c_cap: 0,
                            d_res_buf: ObjPtr(core::ptr::null_mut()),
                            d_res_cap: 0,
                            d_ffn_f32_buf: ObjPtr(core::ptr::null_mut()),
                            d_ffn_f32_cap: 0,
                            d_ffn_f16_buf: ObjPtr(core::ptr::null_mut()),
                            d_ffn_f16_cap: 0,
                            d_flag_buf: ObjPtr(core::ptr::null_mut()),
                            d_flag_cap: 0,
                            d_rel_buf: ObjPtr(core::ptr::null_mut()),
                            d_rel_cap: 0,
                            mid_a_buf: ObjPtr(core::ptr::null_mut()),
                            mid_a_cap: 0,
                            d_c2_buf: ObjPtr(core::ptr::null_mut()),
                            d_c2_cap: 0,
                            cache: HashMap::new(),
                            cache_bytes: 0,
                            mm_cache: HashMap::new(),
                            tmp_f32: Vec::new(),
                            sel_release: ObjPtr(sel_release),
                        }),
                    });
                    objc_autoreleasePoolPop(pool);
                    eng
                }
            })
            .as_ref()
    }

    fn fnv128_weight_bytes(bytes: &[u8]) -> (u64, u64) {
        const P0: u64 = 0x0100_0000_01b3;
        const P1: u64 = 0x9e37_79b9_7f4a_7c15;
        let len = bytes.len();
        let mut h0 = 0xcbf2_9ce4_8422_2325_u64 ^ (len as u64);
        let mut h1 = 0x8422_2325_cbf2_9ce4_u64 ^ ((len as u64).rotate_left(17));
        if len <= 256 {
            for &b in bytes {
                h0 = (h0 ^ u64::from(b)).wrapping_mul(P0);
                h1 = (h1 ^ u64::from(b)).rotate_left(7).wrapping_mul(P1);
            }
            return (h0, h1);
        }
        let mix_slice = |sl: &[u8], a: &mut u64, b: &mut u64| {
            for ch in sl.chunks_exact(8) {
                let w =
                    u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
                *a = (*a ^ w).wrapping_mul(P0);
                *b = (*b ^ w.rotate_left(23)).wrapping_mul(P1);
            }
        };
        mix_slice(&bytes[..128], &mut h0, &mut h1);
        mix_slice(&bytes[len - 128..], &mut h0, &mut h1);
        let max_off = len - 8;
        for idx in 0..64_usize {
            let off = (max_off * idx) / 63;
            let w = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            h0 = (h0 ^ w).wrapping_mul(P0);
            h1 = (h1 ^ w.rotate_left(13)).wrapping_mul(P1);
        }
        (h0, h1)
    }

    fn ensure_buf(
        eng: &MpsEngine,
        slot: &mut ObjPtr,
        cap: &mut usize,
        needed: usize,
    ) -> Option<*mut c_void> {
        if !slot.0.is_null() && *cap >= needed {
            return Some(slot.0);
        }
        let new_cap = needed.max((*cap).saturating_mul(2)).next_multiple_of(4096);
        // SAFETY: `eng.device` and `eng.sel_new_buffer` are valid; old buffer released after replacement.
        unsafe {
            let new_buf = alloc_shared_buffer(eng.device.0, eng.sel_new_buffer.0, new_cap);
            if new_buf.is_null() {
                return None;
            }
            if !slot.0.is_null() {
                release_obj(eng.sel_release.0, slot.0);
            }
            *slot = ObjPtr(new_buf);
            *cap = new_cap;
            Some(new_buf)
        }
    }

    unsafe fn commit_and_wait_fast(eng: &MpsEngine, cmd: *mut c_void) -> bool {
        // SAFETY: Caller passes a valid encoded `MTLCommandBuffer` owned by the current pool.
        unsafe {
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();
            let f_status: unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize = msg_send_fn();
            f_void(cmd, eng.sel_commit.0);
            let start = std::time::Instant::now();
            let max_spin = std::time::Duration::from_micros(25);
            loop {
                if f_status(cmd, eng.sel_status.0) >= MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                    break;
                }
                for _ in 0..32 {
                    core::hint::spin_loop();
                }
                if start.elapsed() >= max_spin {
                    if f_status(cmd, eng.sel_status.0) < MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                        f_void(cmd, eng.sel_wait.0);
                    }
                    break;
                }
            }
            f_status(cmd, eng.sel_status.0) == MTL_COMMAND_BUFFER_STATUS_COMPLETED
        }
    }

    unsafe fn encode_mps_gemm_on_cmd(
        eng: &MpsEngine,
        mm_cache: &mut HashMap<(usize, usize, usize), ObjPtr>,
        cmd: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        k_stride: usize,
        n_stride: usize,
        a_buf: *mut c_void,
        b_buf: *mut c_void,
        c_buf: *mut c_void,
        c_offset: usize,
    ) -> bool {
        // SAFETY: Caller holds `eng.scratch` mutex and valid `cmd` within an autorelease pool.
        unsafe {
            let f_desc: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                usize,
                usize,
                usize,
                u32,
            ) -> *mut c_void = msg_send_fn();
            let f_alloc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_init_mat: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
            ) -> *mut c_void = msg_send_fn();
            let f_init_mat_off: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                *mut c_void,
            ) -> *mut c_void = msg_send_fn();
            let f_init_mm: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                bool,
                bool,
                usize,
                usize,
                usize,
                f64,
                f64,
            ) -> *mut c_void = msg_send_fn();
            let f_encode: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
            ) = msg_send_fn();

            let desc_a = f_desc(
                eng.cls_desc.0,
                eng.sel_desc.0,
                m,
                k,
                k_stride * 2,
                MPS_DATA_TYPE_FLOAT16,
            );
            let desc_b = f_desc(
                eng.cls_desc.0,
                eng.sel_desc.0,
                n,
                k,
                k_stride * 2,
                MPS_DATA_TYPE_FLOAT16,
            );
            let desc_c = f_desc(
                eng.cls_desc.0,
                eng.sel_desc.0,
                m,
                n,
                n_stride * 4,
                MPS_DATA_TYPE_FLOAT32,
            );
            let mat_a = f_init_mat(
                f_alloc(eng.cls_mat.0, eng.sel_alloc.0),
                eng.sel_init_mat.0,
                a_buf,
                desc_a,
            );
            let mat_b = f_init_mat(
                f_alloc(eng.cls_mat.0, eng.sel_alloc.0),
                eng.sel_init_mat.0,
                b_buf,
                desc_b,
            );
            let mat_c = if c_offset == 0 {
                f_init_mat(
                    f_alloc(eng.cls_mat.0, eng.sel_alloc.0),
                    eng.sel_init_mat.0,
                    c_buf,
                    desc_c,
                )
            } else {
                f_init_mat_off(
                    f_alloc(eng.cls_mat.0, eng.sel_alloc.0),
                    eng.sel_init_mat_off.0,
                    c_buf,
                    c_offset,
                    desc_c,
                )
            };
            let mm = if let Some(cached) = mm_cache.get(&(m, n, k)) {
                cached.0
            } else {
                let created = f_init_mm(
                    f_alloc(eng.cls_mm.0, eng.sel_alloc.0),
                    eng.sel_init_mm.0,
                    eng.device.0,
                    false,
                    true,
                    m,
                    n,
                    k,
                    1.0_f64,
                    0.0_f64,
                );
                if created.is_null() {
                    release_obj(eng.sel_release.0, mat_c);
                    release_obj(eng.sel_release.0, mat_b);
                    release_obj(eng.sel_release.0, mat_a);
                    return false;
                }
                mm_cache.insert((m, n, k), ObjPtr(created));
                created
            };
            let ok = !mat_a.is_null() && !mat_b.is_null() && !mat_c.is_null() && !mm.is_null();
            if ok {
                f_encode(cmd_mm(mm), eng.sel_encode.0, cmd, mat_a, mat_b, mat_c);
            }
            release_obj(eng.sel_release.0, mat_c);
            release_obj(eng.sel_release.0, mat_b);
            release_obj(eng.sel_release.0, mat_a);
            ok
        }
    }

    unsafe fn run_mps_gemm_buffers(
        eng: &MpsEngine,
        mm_cache: &mut HashMap<(usize, usize, usize), ObjPtr>,
        m: usize,
        n: usize,
        k: usize,
        k_stride: usize,
        n_stride: usize,
        a_buf: *mut c_void,
        b_buf: *mut c_void,
        c_buf: *mut c_void,
        c_out: &mut [f32],
    ) -> bool {
        // SAFETY: Caller holds `eng.scratch` mutex across synchronous `commit_and_wait_fast`,
        // keeping all three buffers valid and unaliased.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let ok = !cmd.is_null()
                && encode_mps_gemm_on_cmd(
                    eng, mm_cache, cmd, m, n, k, k_stride, n_stride, a_buf, b_buf, c_buf, 0,
                )
                && commit_and_wait_fast(eng, cmd);
            objc_autoreleasePoolPop(pool);

            if !ok {
                return false;
            }
            let c_ptr = buffer_contents(eng.sel_contents.0, c_buf).cast::<f32>();
            if c_ptr.is_null() {
                return false;
            }
            if n_stride == n {
                core::ptr::copy_nonoverlapping(c_ptr, c_out.as_mut_ptr(), m * n);
            } else {
                for row in 0..m {
                    core::ptr::copy_nonoverlapping(
                        c_ptr.add(row * n_stride),
                        c_out.as_mut_ptr().add(row * n),
                        n,
                    );
                }
            }
            true
        }
    }

    #[inline]
    fn cmd_mm(mm: *mut c_void) -> *mut c_void {
        mm
    }

    fn fill_a_f16(a_ptr: *mut u16, a: &[f32], m: usize, k: usize, k_stride: usize) -> bool {
        for row in 0..m {
            // SAFETY: `a_ptr` holds `m * k_stride` writable `u16` elements.
            let dst =
                unsafe { core::slice::from_raw_parts_mut(a_ptr.add(row * k_stride), k_stride) };
            let src = &a[row * k..(row + 1) * k];
            // SAFETY: `fp16` confirmed in `engine()`.
            if !unsafe { f32_to_f16_slice_checked_fp16(src, &mut dst[..k]) } {
                return false;
            }
            if k_stride > k {
                dst[k..k_stride].fill(0);
            }
        }
        true
    }

    fn fill_b_f32_to_f16(
        b_ptr: *mut u16,
        b_nk: &[f32],
        n: usize,
        k: usize,
        k_stride: usize,
    ) -> bool {
        let abort = AtomicBool::new(false);
        let b_addr = b_ptr as usize;
        let eval_rows = |tile: usize, rows_per_tile: usize| {
            let r_start = tile * rows_per_tile;
            let r_end = (r_start + rows_per_tile).min(n);
            for row in r_start..r_end {
                if abort.load(Ordering::Relaxed) {
                    return;
                }
                // SAFETY: Row slices `[row * k_stride .. (row + 1) * k_stride]` are disjoint.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (b_addr as *mut u16).add(row * k_stride),
                        k_stride,
                    )
                };
                let src = &b_nk[row * k..(row + 1) * k];
                // SAFETY: `fp16` confirmed in `engine()`.
                if !unsafe { f32_to_f16_slice_checked_fp16(src, &mut dst[..k]) } {
                    abort.store(true, Ordering::Release);
                    return;
                }
                if k_stride > k {
                    dst[k..k_stride].fill(0);
                }
            }
        };
        let threads = rayon::current_num_threads().clamp(1, 6);
        let rows_per_tile = n.div_ceil(threads * 4).clamp(32, 256);
        let num_tiles = n.div_ceil(rows_per_tile);
        if threads <= 1
            || num_tiles <= 1
            || !try_spin_parallel_tiles(threads, num_tiles, &|t| eval_rows(t, rows_per_tile))
        {
            for t in 0..num_tiles {
                eval_rows(t, rows_per_tile);
            }
        }
        !abort.load(Ordering::Acquire)
    }

    fn fill_b_quant_to_f16(
        b_ptr: *mut u16,
        quant: QuantType,
        raw_bytes: &[u8],
        row_stride_bytes: usize,
        i2_s_scale: f32,
        weight_name: &str,
        n: usize,
        k: usize,
        k_stride: usize,
    ) -> bool {
        let abort = AtomicBool::new(false);
        let b_addr = b_ptr as usize;
        let eval_rows = |tile: usize, rows_per_tile: usize| {
            thread_local! {
                static TLS_ROW_F32: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
            }
            let r_start = tile * rows_per_tile;
            let r_end = (r_start + rows_per_tile).min(n);
            let run_with = |row_f32: &mut Vec<f32>| {
                if row_f32.len() < k {
                    row_f32.resize(k, 0.0_f32);
                }
                for row in r_start..r_end {
                    if abort.load(Ordering::Relaxed) {
                        return;
                    }
                    let rb = &raw_bytes[row * row_stride_bytes..(row + 1) * row_stride_bytes];
                    if crate::quant_gemm::dequant_row_aarch64_fast(
                        weight_name,
                        quant,
                        rb,
                        k,
                        i2_s_scale,
                        &mut row_f32[..k],
                    )
                    .is_err()
                    {
                        abort.store(true, Ordering::Release);
                        return;
                    }
                    // SAFETY: Row slices `[row * k_stride .. (row + 1) * k_stride]` are disjoint.
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            (b_addr as *mut u16).add(row * k_stride),
                            k_stride,
                        )
                    };
                    // SAFETY: `fp16` confirmed in `engine()`.
                    if !unsafe { f32_to_f16_slice_checked_fp16(&row_f32[..k], &mut dst[..k]) } {
                        abort.store(true, Ordering::Release);
                        return;
                    }
                    if k_stride > k {
                        dst[k..k_stride].fill(0);
                    }
                }
            };
            if TLS_ROW_F32
                .try_with(|cell| {
                    if let Ok(mut g) = cell.try_borrow_mut() {
                        run_with(&mut g);
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false)
            {
                return;
            }
            let mut local = Vec::new();
            run_with(&mut local);
        };
        let threads = rayon::current_num_threads().clamp(1, 6);
        let rows_per_tile = n.div_ceil(threads * 4).clamp(32, 256);
        let num_tiles = n.div_ceil(rows_per_tile);
        if threads <= 1
            || num_tiles <= 1
            || !try_spin_parallel_tiles(threads, num_tiles, &|t| eval_rows(t, rows_per_tile))
        {
            for t in 0..num_tiles {
                eval_rows(t, rows_per_tile);
            }
        }
        !abort.load(Ordering::Acquire)
    }

    fn get_or_fill_b_buf<F>(
        eng: &MpsEngine,
        sc: &mut MpsScratch,
        key: WeightCacheKey,
        b_bytes: usize,
        fill: F,
    ) -> Option<*mut c_void>
    where
        F: FnOnce(*mut u16) -> bool,
    {
        if b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES {
            if let Some(entry) = sc.cache.get(&key) {
                return Some(entry.buf.0);
            }
            if sc.cache_bytes.saturating_add(b_bytes) <= max_weight_cache_bytes() {
                // SAFETY: Allocates shared MTLBuffer and fills via caller closure.
                unsafe {
                    let buf = alloc_shared_buffer(eng.device.0, eng.sel_new_buffer.0, b_bytes);
                    if buf.is_null() {
                        return None;
                    }
                    let ptr = buffer_contents(eng.sel_contents.0, buf).cast::<u16>();
                    if ptr.is_null() || !fill(ptr) {
                        release_obj(eng.sel_release.0, buf);
                        return None;
                    }
                    sc.cache.insert(key, CachedWeightBuf { buf: ObjPtr(buf) });
                    sc.cache_bytes = sc.cache_bytes.saturating_add(b_bytes);
                    return Some(buf);
                }
            }
        }
        let b_buf = ensure_buf(eng, &mut sc.b_buf, &mut sc.b_cap, b_bytes)?;
        // SAFETY: `b_buf` is valid for `b_bytes` writable bytes.
        let b_ptr = unsafe { buffer_contents(eng.sel_contents.0, b_buf).cast::<u16>() };
        if b_ptr.is_null() || !fill(b_ptr) {
            return None;
        }
        Some(b_buf)
    }

    pub(super) fn try_mps_gemm_f32_nt(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_nk: &[f32],
        c: &mut [f32],
    ) -> bool {
        let Some(eng) = engine() else {
            return false;
        };
        let k_stride = k.next_multiple_of(16);
        let n_stride = n.next_multiple_of(8);
        let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) = (
            m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            n.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(n_stride).and_then(|v| v.checked_mul(4)),
        ) else {
            return false;
        };
        // SAFETY: `b_nk` has length `n * k` initialized `f32` values readable as bytes.
        let b_raw_bytes = unsafe {
            core::slice::from_raw_parts(b_nk.as_ptr().cast::<u8>(), n * k * size_of::<f32>())
        };
        let key = WeightCacheKey::from_bytes(b_raw_bytes, 0xF0, n, k, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        // SAFETY: `a_buf` covers `a_bytes` writable bytes.
        let a_ptr = unsafe { buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>() };
        if a_ptr.is_null() || !fill_a_f16(a_ptr, a, m, k, k_stride) {
            return false;
        }
        let Some(b_buf) = get_or_fill_b_buf(eng, sc, key, b_bytes, |ptr| {
            fill_b_f32_to_f16(ptr, b_nk, n, k, k_stride)
        }) else {
            return false;
        };
        // SAFETY: All three shared buffers satisfy MPS descriptors and `sc` serializes access.
        unsafe {
            run_mps_gemm_buffers(
                eng,
                &mut sc.mm_cache,
                m,
                n,
                k,
                k_stride,
                n_stride,
                a_buf,
                b_buf,
                c_buf,
                c,
            )
        }
    }

    pub(super) fn try_mps_gemm_cached_with_id<F>(
        cache_ptr: usize,
        cache_sig: u64,
        quant_tag: u8,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        c: &mut [f32],
        fill_f32_row_major_nk: F,
    ) -> bool
    where
        F: FnOnce(&mut [f32]) -> bool,
    {
        if m < 16
            || n < 512
            || k < 512
            || m.saturating_mul(n).saturating_mul(k) < 60_000_000
            || a.len() < m.saturating_mul(k)
            || c.len() < m.saturating_mul(n)
        {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        let k_stride = k.next_multiple_of(16);
        let n_stride = n.next_multiple_of(8);
        let (Some(a_bytes), Some(b_bytes), Some(c_bytes), Some(nk_elems)) = (
            m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            n.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(n_stride).and_then(|v| v.checked_mul(4)),
            n.checked_mul(k),
        ) else {
            return false;
        };
        let key = WeightCacheKey {
            hash_lo: cache_ptr as u64,
            hash_hi: cache_sig,
            len: nk_elems.saturating_mul(2),
            quant_tag,
            n,
            k,
        };
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        // SAFETY: `a_buf` covers `a_bytes` writable bytes.
        let a_ptr = unsafe { buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>() };
        if a_ptr.is_null() || !fill_a_f16(a_ptr, a, m, k, k_stride) {
            return false;
        }
        let b_buf = if let Some(entry) = sc.cache.get(&key) {
            entry.buf.0
        } else {
            sc.tmp_f32.resize(nk_elems, 0.0_f32);
            if !fill_f32_row_major_nk(&mut sc.tmp_f32[..nk_elems]) {
                return false;
            }
            let tmp_ptr = sc.tmp_f32.as_ptr();
            let tmp_len = nk_elems;
            let Some(buf) = get_or_fill_b_buf(eng, sc, key, b_bytes, |ptr| {
                // SAFETY: `sc.tmp_f32` is not mutated while `get_or_fill_b_buf` executes `fill`.
                let b_nk = unsafe { core::slice::from_raw_parts(tmp_ptr, tmp_len) };
                fill_b_f32_to_f16(ptr, b_nk, n, k, k_stride)
            }) else {
                return false;
            };
            buf
        };
        // SAFETY: All three shared buffers satisfy MPS descriptors and `sc` serializes access.
        unsafe {
            run_mps_gemm_buffers(
                eng,
                &mut sc.mm_cache,
                m,
                n,
                k,
                k_stride,
                n_stride,
                a_buf,
                b_buf,
                c_buf,
                c,
            )
        }
    }

    pub(super) fn try_mps_gemm_quant_nt(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        quant: QuantType,
        raw_bytes: &[u8],
        row_stride_bytes: usize,
        i2_s_scale: f32,
        weight_name: &str,
        allow_uncached: bool,
        c: &mut [f32],
    ) -> bool {
        let Some(eng) = engine() else {
            return false;
        };
        let k_stride = k.next_multiple_of(16);
        let n_stride = n.next_multiple_of(8);
        let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) = (
            m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            n.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(n_stride).and_then(|v| v.checked_mul(4)),
        ) else {
            return false;
        };
        let key = WeightCacheKey::from_bytes(
            raw_bytes,
            quant as u8,
            n,
            k,
            u64::from(i2_s_scale.to_bits()),
        );
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let cached_hit = b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES && sc.cache.contains_key(&key);
        let can_insert = b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES
            && sc.cache_bytes.saturating_add(b_bytes) <= max_weight_cache_bytes();
        if !cached_hit && !can_insert {
            if b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES && b_bytes <= max_weight_cache_bytes() {
                clear_weight_cache(eng, sc);
            } else if !allow_uncached {
                return false;
            }
        }
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        // SAFETY: `a_buf` covers `a_bytes` writable bytes.
        let a_ptr = unsafe { buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>() };
        if a_ptr.is_null() || !fill_a_f16(a_ptr, a, m, k, k_stride) {
            return false;
        }
        let Some(b_buf) = get_or_fill_b_buf(eng, sc, key, b_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                quant,
                raw_bytes,
                row_stride_bytes,
                i2_s_scale,
                weight_name,
                n,
                k,
                k_stride,
            )
        }) else {
            return false;
        };
        // SAFETY: All three shared buffers satisfy MPS descriptors and `sc` serializes access.
        unsafe {
            run_mps_gemm_buffers(
                eng,
                &mut sc.mm_cache,
                m,
                n,
                k,
                k_stride,
                n_stride,
                a_buf,
                b_buf,
                c_buf,
                c,
            )
        }
    }

    fn q4_0_scales_all_finite(
        raw_bytes: &[u8],
        n: usize,
        nb: usize,
        row_stride_bytes: usize,
    ) -> bool {
        for r in 0..n {
            let row_off = r * row_stride_bytes;
            for blk in 0..nb {
                let off = row_off + blk * 18;
                let bits = u16::from_le_bytes([raw_bytes[off], raw_bytes[off + 1]]);
                // Reject non-finite values and |d| >= 8192.0 (0x7000) so `q * d` never overflows FP16.
                if (bits & 0x7FFF) >= 0x7000 {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn try_metal_q4_0_gemm_nt(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        raw_bytes: &[u8],
        row_stride_bytes: usize,
        c: &mut [f32],
    ) -> bool {
        let Some(eng) = engine() else {
            return false;
        };
        if eng.q4_dequant_pso.0.is_null() || m == 0 || n == 0 || k == 0 || k % 32 != 0 {
            return false;
        }
        let nb = k / 32;
        if row_stride_bytes != nb * 18 || raw_bytes.len() < n.saturating_mul(row_stride_bytes) {
            return false;
        }
        let (Ok(ni), Ok(ki), Ok(ksi), Ok(nbi)) = (
            u32::try_from(n),
            u32::try_from(k),
            u32::try_from(k.next_multiple_of(16)),
            u32::try_from(nb),
        ) else {
            return false;
        };
        let k_stride = k.next_multiple_of(16);
        let n_stride = n.next_multiple_of(8);
        let (Some(a_bytes), Some(raw_b_bytes), Some(b_f16_bytes), Some(c_bytes)) = (
            m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            n.checked_mul(row_stride_bytes),
            n.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(n_stride).and_then(|v| v.checked_mul(4)),
        ) else {
            return false;
        };
        let key = WeightCacheKey::from_bytes(&raw_bytes[..raw_b_bytes], 0xE4, n, k, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let cached_hit =
            raw_b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES && sc.cache.contains_key(&key);
        let can_insert = raw_b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES
            && sc.cache_bytes.saturating_add(raw_b_bytes) <= max_weight_cache_bytes();
        if !cached_hit && !can_insert {
            if raw_b_bytes <= MAX_SINGLE_CACHED_WEIGHT_BYTES
                && raw_b_bytes <= max_weight_cache_bytes()
            {
                clear_weight_cache(eng, sc);
            } else {
                return false;
            }
        }
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(b_f16_buf) = ensure_buf(eng, &mut sc.b_buf, &mut sc.b_cap, b_f16_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        // SAFETY: `a_buf` covers `a_bytes` writable `FP16` bytes; `fill_a_f16` rejects non-finite / >65500.
        let a_ptr = unsafe { buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>() };
        if a_ptr.is_null() || !fill_a_f16(a_ptr, a, m, k, k_stride) {
            return false;
        }
        let raw_buf = if let Some(entry) = sc.cache.get(&key) {
            entry.buf.0
        } else {
            if !q4_0_scales_all_finite(&raw_bytes[..raw_b_bytes], n, nb, row_stride_bytes) {
                return false;
            }
            // SAFETY: Allocates shared `MTLBuffer` and copies exact raw `Q4_0` bytes once.
            unsafe {
                let buf = alloc_shared_buffer(eng.device.0, eng.sel_new_buffer.0, raw_b_bytes);
                if buf.is_null() {
                    return false;
                }
                let b_ptr = buffer_contents(eng.sel_contents.0, buf).cast::<u8>();
                if b_ptr.is_null() {
                    release_obj(eng.sel_release.0, buf);
                    return false;
                }
                core::ptr::copy_nonoverlapping(raw_bytes.as_ptr(), b_ptr, raw_b_bytes);
                sc.cache.insert(key, CachedWeightBuf { buf: ObjPtr(buf) });
                sc.cache_bytes = sc.cache_bytes.saturating_add(raw_b_bytes);
                buf
            }
        };
        let params = Q4DequantParams {
            n: ni,
            k: ki,
            k_stride: ksi,
            nb: nbi,
        };
        // SAFETY: `sc` mutex serializes access; dequant + MPSMatrixMultiplication run sequentially
        // in one `MTLCommandBuffer` so Metal tracks the `b_f16_buf` hazard automatically.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();
            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let enc = if cmd.is_null() {
                core::ptr::null_mut()
            } else {
                f_enc(cmd, eng.sel_compute_enc.0)
            };
            let ok = if enc.is_null() {
                false
            } else {
                f_set_pso(enc, eng.sel_set_pso.0, eng.q4_dequant_pso.0);
                f_set_buf(enc, eng.sel_set_buf.0, raw_buf, 0, 0);
                f_set_buf(enc, eng.sel_set_buf.0, b_f16_buf, 0, 1);
                f_set_bytes(
                    enc,
                    eng.sel_set_bytes.0,
                    (&raw const params).cast::<c_void>(),
                    size_of::<Q4DequantParams>(),
                    2,
                );
                f_dispatch(
                    enc,
                    eng.sel_dispatch.0,
                    MtlSize {
                        width: nb.div_ceil(32),
                        height: n,
                        depth: 1,
                    },
                    MtlSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                f_void(enc, eng.sel_end_enc.0);
                encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    n,
                    k,
                    k_stride,
                    n_stride,
                    a_buf,
                    b_f16_buf,
                    c_buf,
                    0,
                ) && commit_and_wait_fast(eng, cmd)
            };
            objc_autoreleasePoolPop(pool);
            if !ok {
                return false;
            }
            let c_ptr = buffer_contents(eng.sel_contents.0, c_buf).cast::<f32>();
            if c_ptr.is_null() {
                return false;
            }
            if n_stride == n {
                core::ptr::copy_nonoverlapping(c_ptr, c.as_mut_ptr(), m * n);
            } else {
                for row in 0..m {
                    core::ptr::copy_nonoverlapping(
                        c_ptr.add(row * n_stride),
                        c.as_mut_ptr().add(row * n),
                        n,
                    );
                }
            }
            true
        }
    }

    pub(super) fn try_mps_gemm_quant_group_nt(
        m: usize,
        k: usize,
        a: &[f32],
        specs: &mut [(&jero_core::TensorView<'_>, &mut [f32])],
    ) -> bool {
        if m < 16 || k < 256 || specs.is_empty() || specs.len() > 4 || a.len() < m.saturating_mul(k)
        {
            return false;
        }
        let mut total_n = 0_usize;
        let mut meta = [(0_usize, 0_usize, 0_usize, 0_usize, 0_usize); 4];
        for (i, (view, out)) in specs.iter().enumerate() {
            let quant = view.quant();
            if !matches!(
                quant,
                QuantType::F16
                    | QuantType::BF16
                    | QuantType::Q4_0
                    | QuantType::Q4_1
                    | QuantType::Q5_0
                    | QuantType::Q5_1
                    | QuantType::Q8_0
                    | QuantType::Q2_K
                    | QuantType::Q3_K
                    | QuantType::Q4_K_M
                    | QuantType::Q5_K
                    | QuantType::Q6_K
                    | QuantType::TQ1_0
                    | QuantType::TQ2_0
                    | QuantType::IQ4_NL
                    | QuantType::IQ2_XXS
                    | QuantType::IQ2_XS
                    | QuantType::IQ2_S
                    | QuantType::IQ3_XXS
                    | QuantType::IQ3_S
                    | QuantType::IQ1_S
                    | QuantType::IQ1_M
                    | QuantType::IQ4_XS
            ) {
                return false;
            }
            let blk_elems = quant.block_elements();
            let blk_bytes = quant.block_bytes();
            if blk_elems == 0 || k % blk_elems != 0 || out.is_empty() || out.len() % m != 0 {
                return false;
            }
            let n = out.len() / m;
            if n < 32 {
                return false;
            }
            let row_stride = (k / blk_elems) * blk_bytes;
            if view.as_bytes().len() < n.saturating_mul(row_stride) {
                return false;
            }
            let n_stride = n.next_multiple_of(8);
            let Some(c_bytes) = m
                .checked_mul(n_stride)
                .and_then(|v| v.checked_mul(4))
                .map(|v| v.next_multiple_of(256))
            else {
                return false;
            };
            meta[i] = (n, n_stride, row_stride, c_bytes, 0);
            total_n = total_n.saturating_add(n);
        }
        if m.saturating_mul(total_n).saturating_mul(k) < 180_000_000 {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        let k_stride = k.next_multiple_of(16);
        let Some(a_bytes) = m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)) else {
            return false;
        };
        let mut total_c_bytes = 0_usize;
        for slot in &mut meta[..specs.len()] {
            slot.4 = total_c_bytes;
            total_c_bytes = match total_c_bytes.checked_add(slot.3) {
                Some(v) => v,
                None => return false,
            };
        }
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        // Require every weight matrix in the group to fit in `sc.cache` so all `b_buf`s stay live.
        let mut b_bufs = [core::ptr::null_mut::<c_void>(); 4];
        let mut needed_extra = 0_usize;
        let mut all_group_bytes = 0_usize;
        let mut keys = [WeightCacheKey {
            hash_lo: 0,
            hash_hi: 0,
            len: 0,
            quant_tag: 0,
            n: 0,
            k: 0,
        }; 4];
        for (i, (view, _)) in specs.iter().enumerate() {
            let n = meta[i].0;
            let raw = view.as_bytes();
            let Some(b_bytes) = n.checked_mul(k_stride).and_then(|v| v.checked_mul(2)) else {
                return false;
            };
            if b_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES {
                return false;
            }
            all_group_bytes = all_group_bytes.saturating_add(b_bytes);
            let key = WeightCacheKey::from_bytes(raw, view.quant() as u8, n, k, 0);
            keys[i] = key;
            if !sc.cache.contains_key(&key) {
                needed_extra = needed_extra.saturating_add(b_bytes);
            }
        }
        if sc.cache_bytes.saturating_add(needed_extra) > max_weight_cache_bytes() {
            if all_group_bytes <= max_weight_cache_bytes() {
                clear_weight_cache(eng, sc);
            } else {
                return false;
            }
        }
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, total_c_bytes) else {
            return false;
        };
        // SAFETY: `a_buf` holds `a_bytes` writable `FP16` bytes.
        let a_ptr = unsafe { buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>() };
        if a_ptr.is_null() || !fill_a_f16(a_ptr, a, m, k, k_stride) {
            return false;
        }
        for (i, (view, _)) in specs.iter().enumerate() {
            let (n, _, row_stride, _, _) = meta[i];
            let b_bytes = n * k_stride * 2;
            let raw = view.as_bytes();
            let Some(buf) = get_or_fill_b_buf(eng, sc, keys[i], b_bytes, |ptr| {
                fill_b_quant_to_f16(
                    ptr,
                    view.quant(),
                    raw,
                    row_stride,
                    1.0,
                    view.name(),
                    n,
                    k,
                    k_stride,
                )
            }) else {
                return false;
            };
            b_bufs[i] = buf;
        }
        // SAFETY: `sc` mutex serializes access; all `b_bufs` remain cached and `c_buf` offsets are disjoint.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null();
            if ok {
                for i in 0..specs.len() {
                    let (n, n_stride, _, _, c_off) = meta[i];
                    if !encode_mps_gemm_on_cmd(
                        eng,
                        &mut sc.mm_cache,
                        cmd,
                        m,
                        n,
                        k,
                        k_stride,
                        n_stride,
                        a_buf,
                        b_bufs[i],
                        c_buf,
                        c_off,
                    ) {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok {
                return false;
            }
            let c_base = buffer_contents(eng.sel_contents.0, c_buf).cast::<u8>();
            if c_base.is_null() {
                return false;
            }
            for (i, (_, out)) in specs.iter_mut().enumerate() {
                let (n, n_stride, _, _, c_off) = meta[i];
                #[allow(clippy::cast_ptr_alignment)]
                let c_ptr = c_base.add(c_off).cast::<f32>();
                if n_stride == n {
                    core::ptr::copy_nonoverlapping(c_ptr, out.as_mut_ptr(), m * n);
                } else {
                    for row in 0..m {
                        core::ptr::copy_nonoverlapping(
                            c_ptr.add(row * n_stride),
                            out.as_mut_ptr().add(row * n),
                            n,
                        );
                    }
                }
            }
            true
        }
    }

    fn get_or_fill_f32_buf(
        eng: &MpsEngine,
        sc: &mut MpsScratch,
        src: &[f32],
        tag: u8,
    ) -> Option<*mut c_void> {
        let len_bytes = src.len().checked_mul(4)?;
        if len_bytes == 0 || len_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES {
            return None;
        }
        // SAFETY: `&[f32]` is readable as raw bytes for fingerprinting and copy.
        let raw_bytes =
            unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), len_bytes) };
        let key = WeightCacheKey::from_bytes(raw_bytes, tag, src.len(), 1, 0);
        if let Some(entry) = sc.cache.get(&key) {
            return Some(entry.buf.0);
        }
        if sc.cache_bytes.saturating_add(len_bytes) > max_weight_cache_bytes() {
            return None;
        }
        // SAFETY: Allocates shared `MTLBuffer` and copies exact `f32` bytes once.
        unsafe {
            let buf = alloc_shared_buffer(eng.device.0, eng.sel_new_buffer.0, len_bytes);
            if buf.is_null() {
                return None;
            }
            let ptr = buffer_contents(eng.sel_contents.0, buf).cast::<u8>();
            if ptr.is_null() {
                release_obj(eng.sel_release.0, buf);
                return None;
            }
            core::ptr::copy_nonoverlapping(raw_bytes.as_ptr(), ptr, len_bytes);
            sc.cache.insert(key, CachedWeightBuf { buf: ObjPtr(buf) });
            sc.cache_bytes = sc.cache_bytes.saturating_add(len_bytes);
            Some(buf)
        }
    }

    fn get_or_fill_f16_mat_buf(
        eng: &MpsEngine,
        sc: &mut MpsScratch,
        b_nk: &[f32],
        n: usize,
        k: usize,
        k_stride: usize,
    ) -> Option<*mut c_void> {
        let len_bytes = n.checked_mul(k)?.checked_mul(4)?;
        let b_f16_bytes = n.checked_mul(k_stride)?.checked_mul(2)?;
        if b_f16_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES {
            return None;
        }
        // SAFETY: `&[f32]` covers `len_bytes` readable bytes.
        let b_raw = unsafe { core::slice::from_raw_parts(b_nk.as_ptr().cast::<u8>(), len_bytes) };
        let key = WeightCacheKey::from_bytes(b_raw, 0xF0, n, k, 0);
        if let Some(entry) = sc.cache.get(&key) {
            return Some(entry.buf.0);
        }
        if sc.cache_bytes.saturating_add(b_f16_bytes) > max_weight_cache_bytes() {
            return None;
        }
        // SAFETY: Allocates shared `MTLBuffer` and fills finite `FP16` rows.
        unsafe {
            let buf = alloc_shared_buffer(eng.device.0, eng.sel_new_buffer.0, b_f16_bytes);
            if buf.is_null() {
                return None;
            }
            let ptr = buffer_contents(eng.sel_contents.0, buf).cast::<u16>();
            if ptr.is_null() || !fill_b_f32_to_f16(ptr, b_nk, n, k, k_stride) {
                release_obj(eng.sel_release.0, buf);
                return None;
            }
            sc.cache.insert(key, CachedWeightBuf { buf: ObjPtr(buf) });
            sc.cache_bytes = sc.cache_bytes.saturating_add(b_f16_bytes);
            Some(buf)
        }
    }

    pub(super) fn try_mps_deberta_qkv(
        m: usize,
        dim: usize,
        seq_hidden: &[f32],
        qkv_w: &[f32],
        qkv_out: &mut [f32],
    ) -> bool {
        let Some(eng) = engine() else {
            return false;
        };
        let qkv_n = dim.saturating_mul(3);
        if m == 0
            || dim == 0
            || seq_hidden.len() < m * dim
            || qkv_w.len() < qkv_n * dim
            || qkv_out.len() < m * qkv_n
        {
            return false;
        }
        let k_stride = dim.next_multiple_of(16);
        let n_stride = qkv_n.next_multiple_of(8);
        let (Some(a_bytes), Some(res_bytes), Some(c_bytes)) = (
            m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(dim).and_then(|v| v.checked_mul(4)),
            m.checked_mul(n_stride).and_then(|v| v.checked_mul(4)),
        ) else {
            return false;
        };
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(res_buf) = ensure_buf(eng, &mut sc.d_res_buf, &mut sc.d_res_cap, res_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        // SAFETY: Buffers sized above; `fill_a_f16` rejects non-finite / >65500 activations.
        unsafe {
            let a_ptr = buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>();
            let r_ptr = buffer_contents(eng.sel_contents.0, res_buf).cast::<f32>();
            if a_ptr.is_null()
                || r_ptr.is_null()
                || !fill_a_f16(a_ptr, seq_hidden, m, dim, k_stride)
            {
                return false;
            }
            core::ptr::copy_nonoverlapping(seq_hidden.as_ptr(), r_ptr, m * dim);
        }
        let Some(w_buf) = get_or_fill_f16_mat_buf(eng, sc, qkv_w, qkv_n, dim, k_stride) else {
            return false;
        };
        // SAFETY: Valid buffers serialized by `sc` mutex.
        unsafe {
            run_mps_gemm_buffers(
                eng,
                &mut sc.mm_cache,
                m,
                qkv_n,
                dim,
                k_stride,
                n_stride,
                a_buf,
                w_buf,
                c_buf,
                &mut qkv_out[..m * qkv_n],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mps_deberta_post_attn_and_next_qkv(
        m: usize,
        dim: usize,
        ffn_dim: usize,
        eps: f32,
        attn_out: &[f32],
        attn_out_w: &[f32],
        attn_out_b: Option<&[f32]>,
        attn_norm_w: &[f32],
        attn_norm_b: Option<&[f32]>,
        ffn_up_w: &[f32],
        ffn_up_b: Option<&[f32]>,
        ffn_down_w: &[f32],
        ffn_down_b: Option<&[f32]>,
        ffn_norm_w: &[f32],
        ffn_norm_b: Option<&[f32]>,
        next_qkv_w: Option<&[f32]>,
        next_qkv_or_hidden_out: &mut [f32],
    ) -> bool {
        let Some(eng) = engine() else {
            return false;
        };
        if eng.gelu_f16_pso.0.is_null()
            || eng.res_ln_pso.0.is_null()
            || m == 0
            || dim == 0
            || ffn_dim == 0
        {
            return false;
        }
        let qkv_n = dim.saturating_mul(3);
        let d_stride = dim.next_multiple_of(16);
        let f_k_stride = ffn_dim.next_multiple_of(16);
        let f_n_stride = ffn_dim.next_multiple_of(8);
        let qkv_n_stride = qkv_n.next_multiple_of(8);
        let (Ok(mi), Ok(di), Ok(fi), Ok(dsi), Ok(fksi), Ok(fnsi)) = (
            u32::try_from(m),
            u32::try_from(dim),
            u32::try_from(ffn_dim),
            u32::try_from(d_stride),
            u32::try_from(f_k_stride),
            u32::try_from(f_n_stride),
        ) else {
            return false;
        };
        let (Some(a_bytes), Some(res_bytes), Some(c_bytes), Some(ffn32_bytes), Some(ffn16_bytes)) = (
            m.checked_mul(d_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(dim).and_then(|v| v.checked_mul(4)),
            m.checked_mul(qkv_n_stride.max(d_stride))
                .and_then(|v| v.checked_mul(4)),
            m.checked_mul(f_n_stride).and_then(|v| v.checked_mul(4)),
            m.checked_mul(f_k_stride).and_then(|v| v.checked_mul(2)),
        ) else {
            return false;
        };
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        if sc.d_res_buf.0.is_null() || sc.d_res_cap < res_bytes {
            return false;
        }
        let res_buf = sc.d_res_buf.0;
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        let Some(ffn32_buf) = ensure_buf(
            eng,
            &mut sc.d_ffn_f32_buf,
            &mut sc.d_ffn_f32_cap,
            ffn32_bytes,
        ) else {
            return false;
        };
        let Some(ffn16_buf) = ensure_buf(
            eng,
            &mut sc.d_ffn_f16_buf,
            &mut sc.d_ffn_f16_cap,
            ffn16_bytes,
        ) else {
            return false;
        };
        let Some(flag_buf) = ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 256) else {
            return false;
        };
        // SAFETY: Buffers sized above; `fill_a_f16` validates finite FP16 bounds.
        unsafe {
            let a_ptr = buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>();
            let fl_ptr = buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>();
            if a_ptr.is_null() || fl_ptr.is_null() || !fill_a_f16(a_ptr, attn_out, m, dim, d_stride)
            {
                return false;
            }
            *fl_ptr = 0;
        }
        let Some(wo_buf) = get_or_fill_f16_mat_buf(eng, sc, attn_out_w, dim, dim, d_stride) else {
            return false;
        };
        let Some(wup_buf) = get_or_fill_f16_mat_buf(eng, sc, ffn_up_w, ffn_dim, dim, d_stride)
        else {
            return false;
        };
        let Some(wdn_buf) = get_or_fill_f16_mat_buf(eng, sc, ffn_down_w, dim, ffn_dim, f_k_stride)
        else {
            return false;
        };
        let nqkv_buf = if let Some(nq) = next_qkv_w {
            let Some(b) = get_or_fill_f16_mat_buf(eng, sc, nq, qkv_n, dim, d_stride) else {
                return false;
            };
            Some(b)
        } else {
            None
        };
        let Some(an_w_buf) = get_or_fill_f32_buf(eng, sc, attn_norm_w, 0xF5) else {
            return false;
        };
        let Some(fn_w_buf) = get_or_fill_f32_buf(eng, sc, ffn_norm_w, 0xF5) else {
            return false;
        };
        let ao_b_buf = match attn_out_b {
            Some(b) => match get_or_fill_f32_buf(eng, sc, b, 0xF5) {
                Some(p) => p,
                None => return false,
            },
            None => an_w_buf,
        };
        let an_b_buf = match attn_norm_b {
            Some(b) => match get_or_fill_f32_buf(eng, sc, b, 0xF5) {
                Some(p) => p,
                None => return false,
            },
            None => an_w_buf,
        };
        let up_b_buf = match ffn_up_b {
            Some(b) => match get_or_fill_f32_buf(eng, sc, b, 0xF5) {
                Some(p) => p,
                None => return false,
            },
            None => fn_w_buf,
        };
        let dn_b_buf = match ffn_down_b {
            Some(b) => match get_or_fill_f32_buf(eng, sc, b, 0xF5) {
                Some(p) => p,
                None => return false,
            },
            None => fn_w_buf,
        };
        let fn_b_buf = match ffn_norm_b {
            Some(b) => match get_or_fill_f32_buf(eng, sc, b, 0xF5) {
                Some(p) => p,
                None => return false,
            },
            None => fn_w_buf,
        };
        let Ok(dnsi) = u32::try_from(dim.next_multiple_of(8)) else {
            return false;
        };
        let ln_p1 = DebertaLnParams {
            m: mi,
            dim: di,
            n_stride: dnsi,
            dim_stride: dsi,
            has_delta_bias: u32::from(attn_out_b.is_some()),
            has_norm_b: u32::from(attn_norm_b.is_some()),
            eps,
        };
        let gelu_p = DebertaGeluParams {
            m: mi,
            n: fi,
            n_stride: fnsi,
            k_stride: fksi,
            has_bias: u32::from(ffn_up_b.is_some()),
        };
        let ln_p2 = DebertaLnParams {
            m: mi,
            dim: di,
            n_stride: dnsi,
            dim_stride: dsi,
            has_delta_bias: u32::from(ffn_down_b.is_some()),
            has_norm_b: u32::from(ffn_norm_b.is_some()),
            eps,
        };
        let d_n_stride = dim.next_multiple_of(8);
        // SAFETY: All buffers live and unaliased across the single serialized command buffer.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null()
                && encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    dim,
                    dim,
                    d_stride,
                    d_n_stride,
                    a_buf,
                    wo_buf,
                    c_buf,
                    0,
                );
            if ok {
                let enc = f_enc(cmd, eng.sel_compute_enc.0);
                if enc.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc, eng.sel_set_pso.0, eng.res_ln_pso.0);
                    f_set_buf(enc, eng.sel_set_buf.0, res_buf, 0, 0);
                    f_set_buf(enc, eng.sel_set_buf.0, c_buf, 0, 1);
                    f_set_buf(enc, eng.sel_set_buf.0, ao_b_buf, 0, 2);
                    f_set_buf(enc, eng.sel_set_buf.0, an_w_buf, 0, 3);
                    f_set_buf(enc, eng.sel_set_buf.0, an_b_buf, 0, 4);
                    f_set_buf(enc, eng.sel_set_buf.0, a_buf, 0, 5);
                    f_set_buf(enc, eng.sel_set_buf.0, flag_buf, 0, 6);
                    f_set_bytes(
                        enc,
                        eng.sel_set_bytes.0,
                        (&raw const ln_p1).cast::<c_void>(),
                        size_of::<DebertaLnParams>(),
                        7,
                    );
                    f_dispatch(
                        enc,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    ffn_dim,
                    dim,
                    d_stride,
                    f_n_stride,
                    a_buf,
                    wup_buf,
                    ffn32_buf,
                    0,
                );
            }
            if ok {
                let enc = f_enc(cmd, eng.sel_compute_enc.0);
                if enc.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc, eng.sel_set_pso.0, eng.gelu_f16_pso.0);
                    f_set_buf(enc, eng.sel_set_buf.0, ffn32_buf, 0, 0);
                    f_set_buf(enc, eng.sel_set_buf.0, up_b_buf, 0, 1);
                    f_set_buf(enc, eng.sel_set_buf.0, ffn16_buf, 0, 2);
                    f_set_buf(enc, eng.sel_set_buf.0, flag_buf, 0, 3);
                    f_set_bytes(
                        enc,
                        eng.sel_set_bytes.0,
                        (&raw const gelu_p).cast::<c_void>(),
                        size_of::<DebertaGeluParams>(),
                        4,
                    );
                    f_dispatch(
                        enc,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: f_k_stride.div_ceil(256),
                            height: m,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    dim,
                    ffn_dim,
                    f_k_stride,
                    d_n_stride,
                    ffn16_buf,
                    wdn_buf,
                    c_buf,
                    0,
                );
            }
            if ok {
                let enc = f_enc(cmd, eng.sel_compute_enc.0);
                if enc.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc, eng.sel_set_pso.0, eng.res_ln_pso.0);
                    f_set_buf(enc, eng.sel_set_buf.0, res_buf, 0, 0);
                    f_set_buf(enc, eng.sel_set_buf.0, c_buf, 0, 1);
                    f_set_buf(enc, eng.sel_set_buf.0, dn_b_buf, 0, 2);
                    f_set_buf(enc, eng.sel_set_buf.0, fn_w_buf, 0, 3);
                    f_set_buf(enc, eng.sel_set_buf.0, fn_b_buf, 0, 4);
                    f_set_buf(enc, eng.sel_set_buf.0, a_buf, 0, 5);
                    f_set_buf(enc, eng.sel_set_buf.0, flag_buf, 0, 6);
                    f_set_bytes(
                        enc,
                        eng.sel_set_bytes.0,
                        (&raw const ln_p2).cast::<c_void>(),
                        size_of::<DebertaLnParams>(),
                        7,
                    );
                    f_dispatch(
                        enc,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc, eng.sel_end_enc.0);
                }
            }
            if ok && let Some(next_b) = nqkv_buf {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    qkv_n,
                    dim,
                    d_stride,
                    qkv_n_stride,
                    a_buf,
                    next_b,
                    c_buf,
                    0,
                );
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok {
                return false;
            }
            let fl_ptr = buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>();
            if fl_ptr.is_null() || *fl_ptr != 0 {
                return false;
            }
            if nqkv_buf.is_some() {
                let c_ptr = buffer_contents(eng.sel_contents.0, c_buf).cast::<f32>();
                if c_ptr.is_null() || next_qkv_or_hidden_out.len() < m * qkv_n {
                    return false;
                }
                if qkv_n_stride == qkv_n {
                    core::ptr::copy_nonoverlapping(
                        c_ptr,
                        next_qkv_or_hidden_out.as_mut_ptr(),
                        m * qkv_n,
                    );
                } else {
                    for row in 0..m {
                        core::ptr::copy_nonoverlapping(
                            c_ptr.add(row * qkv_n_stride),
                            next_qkv_or_hidden_out.as_mut_ptr().add(row * qkv_n),
                            qkv_n,
                        );
                    }
                }
            } else {
                let r_ptr = buffer_contents(eng.sel_contents.0, res_buf).cast::<f32>();
                if r_ptr.is_null() || next_qkv_or_hidden_out.len() < m * dim {
                    return false;
                }
                core::ptr::copy_nonoverlapping(r_ptr, next_qkv_or_hidden_out.as_mut_ptr(), m * dim);
            }
            true
        }
    }

    pub(super) fn try_mps_deberta_all_layers(
        m: usize,
        dim: usize,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
        attn_scale: f32,
        q_pos: &[f32],
        k_pos: &[f32],
        rel_buckets: &[u32],
        layers: &[super::DebertaMpsLayerRef<'_>],
        seq_hidden: &mut [f32],
    ) -> bool {
        let Some(eng) = engine() else {
            return false;
        };
        if eng.disentangled_attn_pso.0.is_null()
            || eng.gelu_f16_pso.0.is_null()
            || eng.res_ln_pso.0.is_null()
            || !(16..=512).contains(&m)
            || !(16..=128).contains(&head_dim)
            || dim == 0
            || n_heads == 0
            || n_heads.saturating_mul(head_dim) != dim
            || layers.is_empty()
            || rel_buckets.len() < m.saturating_mul(m)
            || seq_hidden.len() < m.saturating_mul(dim)
            || q_pos.len() != k_pos.len()
            || q_pos.len() < dim
            || q_pos.len() % dim != 0
            || !super::is_slice_finite_neon(q_pos)
            || !super::is_slice_finite_neon(k_pos)
        {
            return false;
        }
        let num_buckets = q_pos.len() / dim;
        if rel_buckets[..m * m].iter().any(|&b| {
            usize::try_from(b).is_ok_and(|idx| idx >= num_buckets) || usize::try_from(b).is_err()
        }) {
            return false;
        }
        let qkv_n = dim.saturating_mul(3);
        let d_stride = dim.next_multiple_of(16);
        let d_n_stride = dim.next_multiple_of(8);
        let qkv_n_stride = qkv_n.next_multiple_of(8);
        let mut max_f_k_stride = 0_usize;
        let mut max_f_n_stride = 0_usize;
        for l in layers {
            if l.ffn_dim == 0
                || l.qkv_w.len() < qkv_n.saturating_mul(dim)
                || l.attn_out_w.len() < dim.saturating_mul(dim)
                || l.ffn_up_w.len() < l.ffn_dim.saturating_mul(dim)
                || l.ffn_down_w.len() < dim.saturating_mul(l.ffn_dim)
            {
                return false;
            }
            max_f_k_stride = max_f_k_stride.max(l.ffn_dim.next_multiple_of(16));
            max_f_n_stride = max_f_n_stride.max(l.ffn_dim.next_multiple_of(8));
        }
        let (Ok(mi), Ok(di), Ok(nhi), Ok(hdi), Ok(dsi), Ok(dnsi), Ok(qnsi)) = (
            u32::try_from(m),
            u32::try_from(dim),
            u32::try_from(n_heads),
            u32::try_from(head_dim),
            u32::try_from(d_stride),
            u32::try_from(d_n_stride),
            u32::try_from(qkv_n_stride),
        ) else {
            return false;
        };
        let (
            Some(a_bytes),
            Some(res_bytes),
            Some(c_bytes),
            Some(ffn32_bytes),
            Some(ffn16_bytes),
            Some(rel_bytes),
        ) = (
            m.checked_mul(d_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(dim).and_then(|v| v.checked_mul(4)),
            m.checked_mul(qkv_n_stride.max(d_n_stride))
                .and_then(|v| v.checked_mul(4)),
            m.checked_mul(max_f_n_stride).and_then(|v| v.checked_mul(4)),
            m.checked_mul(max_f_k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(m).and_then(|v| v.checked_mul(4)),
        )
        else {
            return false;
        };

        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let Some(a_buf) = ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes) else {
            return false;
        };
        let Some(res_buf) = ensure_buf(eng, &mut sc.d_res_buf, &mut sc.d_res_cap, res_bytes) else {
            return false;
        };
        let Some(c_buf) = ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes) else {
            return false;
        };
        let Some(ffn32_buf) = ensure_buf(
            eng,
            &mut sc.d_ffn_f32_buf,
            &mut sc.d_ffn_f32_cap,
            ffn32_bytes,
        ) else {
            return false;
        };
        let Some(ffn16_buf) = ensure_buf(
            eng,
            &mut sc.d_ffn_f16_buf,
            &mut sc.d_ffn_f16_cap,
            ffn16_bytes,
        ) else {
            return false;
        };
        let Some(flag_buf) = ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 256) else {
            return false;
        };
        let Some(rel_buf) = ensure_buf(eng, &mut sc.d_rel_buf, &mut sc.d_rel_cap, rel_bytes) else {
            return false;
        };
        let Some(qp_buf) = get_or_fill_f32_buf(eng, sc, q_pos, 0xF6) else {
            return false;
        };
        let Some(kp_buf) = get_or_fill_f32_buf(eng, sc, k_pos, 0xF7) else {
            return false;
        };

        let mut layer_bufs = Vec::with_capacity(layers.len());
        for l in layers {
            let Some(qkv_w_buf) = get_or_fill_f16_mat_buf(eng, sc, l.qkv_w, qkv_n, dim, d_stride)
            else {
                return false;
            };
            let Some(wo_buf) = get_or_fill_f16_mat_buf(eng, sc, l.attn_out_w, dim, dim, d_stride)
            else {
                return false;
            };
            let f_k_stride = l.ffn_dim.next_multiple_of(16);
            let f_n_stride = l.ffn_dim.next_multiple_of(8);
            let (Ok(fi), Ok(fksi), Ok(fnsi)) = (
                u32::try_from(l.ffn_dim),
                u32::try_from(f_k_stride),
                u32::try_from(f_n_stride),
            ) else {
                return false;
            };
            let Some(wup_buf) =
                get_or_fill_f16_mat_buf(eng, sc, l.ffn_up_w, l.ffn_dim, dim, d_stride)
            else {
                return false;
            };
            let Some(wdn_buf) =
                get_or_fill_f16_mat_buf(eng, sc, l.ffn_down_w, dim, l.ffn_dim, f_k_stride)
            else {
                return false;
            };
            let Some(an_w_buf) = get_or_fill_f32_buf(eng, sc, l.attn_norm_w, 0xF5) else {
                return false;
            };
            let Some(fn_w_buf) = get_or_fill_f32_buf(eng, sc, l.ffn_norm_w, 0xF5) else {
                return false;
            };
            let mut opt_buf = |opt: Option<&[f32]>, fallback: *mut c_void| -> Option<*mut c_void> {
                match opt {
                    Some(b) => get_or_fill_f32_buf(eng, sc, b, 0xF5),
                    None => Some(fallback),
                }
            };
            let (
                Some(qkv_b_buf),
                Some(ao_b_buf),
                Some(an_b_buf),
                Some(up_b_buf),
                Some(dn_b_buf),
                Some(fn_b_buf),
            ) = (
                opt_buf(l.qkv_b, an_w_buf),
                opt_buf(l.attn_out_b, an_w_buf),
                opt_buf(l.attn_norm_b, an_w_buf),
                opt_buf(l.ffn_up_b, fn_w_buf),
                opt_buf(l.ffn_down_b, fn_w_buf),
                opt_buf(l.ffn_norm_b, fn_w_buf),
            )
            else {
                return false;
            };
            layer_bufs.push((
                l.ffn_dim,
                fi,
                f_k_stride,
                f_n_stride,
                fksi,
                fnsi,
                l.qkv_b.is_some(),
                l.attn_out_b.is_some(),
                l.attn_norm_b.is_some(),
                l.ffn_up_b.is_some(),
                l.ffn_down_b.is_some(),
                l.ffn_norm_b.is_some(),
                qkv_w_buf,
                qkv_b_buf,
                wo_buf,
                ao_b_buf,
                an_w_buf,
                an_b_buf,
                wup_buf,
                up_b_buf,
                wdn_buf,
                dn_b_buf,
                fn_w_buf,
                fn_b_buf,
            ));
        }

        // SAFETY: All staging and cached buffers are sized above and serialized under `sc`.
        unsafe {
            let a_ptr = buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>();
            let r_ptr = buffer_contents(eng.sel_contents.0, res_buf).cast::<f32>();
            let fl_ptr = buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>();
            let rel_ptr = buffer_contents(eng.sel_contents.0, rel_buf).cast::<u32>();
            if a_ptr.is_null()
                || r_ptr.is_null()
                || fl_ptr.is_null()
                || rel_ptr.is_null()
                || !fill_a_f16(a_ptr, seq_hidden, m, dim, d_stride)
            {
                return false;
            }
            core::ptr::copy_nonoverlapping(seq_hidden.as_ptr(), r_ptr, m * dim);
            core::ptr::copy_nonoverlapping(rel_buckets.as_ptr(), rel_ptr, m * m);
            *fl_ptr = 0;

            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null()
                && encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    qkv_n,
                    dim,
                    d_stride,
                    qkv_n_stride,
                    a_buf,
                    layer_bufs[0].12,
                    c_buf,
                    0,
                );
            let last_idx = layer_bufs.len() - 1;
            for (idx, lb) in layer_bufs.iter().enumerate() {
                if !ok {
                    break;
                }
                let attn_p = DebertaAttnParams {
                    m: mi,
                    dim: di,
                    n_heads: nhi,
                    head_dim: hdi,
                    qkv_n_stride: qnsi,
                    dim_stride: dsi,
                    has_qkv_b: u32::from(lb.6),
                    scale: attn_scale,
                };
                let ln_p1 = DebertaLnParams {
                    m: mi,
                    dim: di,
                    n_stride: dnsi,
                    dim_stride: dsi,
                    has_delta_bias: u32::from(lb.7),
                    has_norm_b: u32::from(lb.8),
                    eps,
                };
                let gelu_p = DebertaGeluParams {
                    m: mi,
                    n: lb.1,
                    n_stride: lb.5,
                    k_stride: lb.4,
                    has_bias: u32::from(lb.9),
                };
                let ln_p2 = DebertaLnParams {
                    m: mi,
                    dim: di,
                    n_stride: dnsi,
                    dim_stride: dsi,
                    has_delta_bias: u32::from(lb.10),
                    has_norm_b: u32::from(lb.11),
                    eps,
                };

                let enc = f_enc(cmd, eng.sel_compute_enc.0);
                if enc.is_null() {
                    ok = false;
                    break;
                }
                f_set_pso(enc, eng.sel_set_pso.0, eng.disentangled_attn_pso.0);
                f_set_buf(enc, eng.sel_set_buf.0, c_buf, 0, 0);
                f_set_buf(enc, eng.sel_set_buf.0, lb.13, 0, 1);
                f_set_buf(enc, eng.sel_set_buf.0, qp_buf, 0, 2);
                f_set_buf(enc, eng.sel_set_buf.0, kp_buf, 0, 3);
                f_set_buf(enc, eng.sel_set_buf.0, rel_buf, 0, 4);
                f_set_buf(enc, eng.sel_set_buf.0, a_buf, 0, 5);
                f_set_buf(enc, eng.sel_set_buf.0, flag_buf, 0, 6);
                f_set_bytes(
                    enc,
                    eng.sel_set_bytes.0,
                    (&raw const attn_p).cast::<c_void>(),
                    size_of::<DebertaAttnParams>(),
                    7,
                );
                f_dispatch(
                    enc,
                    eng.sel_dispatch.0,
                    MtlSize {
                        width: m,
                        height: n_heads,
                        depth: 1,
                    },
                    MtlSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                );
                f_void(enc, eng.sel_end_enc.0);

                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    dim,
                    dim,
                    d_stride,
                    d_n_stride,
                    a_buf,
                    lb.14,
                    c_buf,
                    0,
                );
                if !ok {
                    break;
                }
                let enc1 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc1.is_null() {
                    ok = false;
                    break;
                }
                f_set_pso(enc1, eng.sel_set_pso.0, eng.res_ln_pso.0);
                f_set_buf(enc1, eng.sel_set_buf.0, res_buf, 0, 0);
                f_set_buf(enc1, eng.sel_set_buf.0, c_buf, 0, 1);
                f_set_buf(enc1, eng.sel_set_buf.0, lb.15, 0, 2);
                f_set_buf(enc1, eng.sel_set_buf.0, lb.16, 0, 3);
                f_set_buf(enc1, eng.sel_set_buf.0, lb.17, 0, 4);
                f_set_buf(enc1, eng.sel_set_buf.0, a_buf, 0, 5);
                f_set_buf(enc1, eng.sel_set_buf.0, flag_buf, 0, 6);
                f_set_bytes(
                    enc1,
                    eng.sel_set_bytes.0,
                    (&raw const ln_p1).cast::<c_void>(),
                    size_of::<DebertaLnParams>(),
                    7,
                );
                f_dispatch(
                    enc1,
                    eng.sel_dispatch.0,
                    MtlSize {
                        width: m,
                        height: 1,
                        depth: 1,
                    },
                    MtlSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                f_void(enc1, eng.sel_end_enc.0);

                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    lb.0,
                    dim,
                    d_stride,
                    lb.3,
                    a_buf,
                    lb.18,
                    ffn32_buf,
                    0,
                );
                if !ok {
                    break;
                }
                let enc2 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc2.is_null() {
                    ok = false;
                    break;
                }
                f_set_pso(enc2, eng.sel_set_pso.0, eng.gelu_f16_pso.0);
                f_set_buf(enc2, eng.sel_set_buf.0, ffn32_buf, 0, 0);
                f_set_buf(enc2, eng.sel_set_buf.0, lb.19, 0, 1);
                f_set_buf(enc2, eng.sel_set_buf.0, ffn16_buf, 0, 2);
                f_set_buf(enc2, eng.sel_set_buf.0, flag_buf, 0, 3);
                f_set_bytes(
                    enc2,
                    eng.sel_set_bytes.0,
                    (&raw const gelu_p).cast::<c_void>(),
                    size_of::<DebertaGeluParams>(),
                    4,
                );
                f_dispatch(
                    enc2,
                    eng.sel_dispatch.0,
                    MtlSize {
                        width: lb.2.div_ceil(256),
                        height: m,
                        depth: 1,
                    },
                    MtlSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                f_void(enc2, eng.sel_end_enc.0);

                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    dim,
                    lb.0,
                    lb.2,
                    d_n_stride,
                    ffn16_buf,
                    lb.20,
                    c_buf,
                    0,
                );
                if !ok {
                    break;
                }
                let enc3 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc3.is_null() {
                    ok = false;
                    break;
                }
                f_set_pso(enc3, eng.sel_set_pso.0, eng.res_ln_pso.0);
                f_set_buf(enc3, eng.sel_set_buf.0, res_buf, 0, 0);
                f_set_buf(enc3, eng.sel_set_buf.0, c_buf, 0, 1);
                f_set_buf(enc3, eng.sel_set_buf.0, lb.21, 0, 2);
                f_set_buf(enc3, eng.sel_set_buf.0, lb.22, 0, 3);
                f_set_buf(enc3, eng.sel_set_buf.0, lb.23, 0, 4);
                f_set_buf(enc3, eng.sel_set_buf.0, a_buf, 0, 5);
                f_set_buf(enc3, eng.sel_set_buf.0, flag_buf, 0, 6);
                f_set_bytes(
                    enc3,
                    eng.sel_set_bytes.0,
                    (&raw const ln_p2).cast::<c_void>(),
                    size_of::<DebertaLnParams>(),
                    7,
                );
                f_dispatch(
                    enc3,
                    eng.sel_dispatch.0,
                    MtlSize {
                        width: m,
                        height: 1,
                        depth: 1,
                    },
                    MtlSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                f_void(enc3, eng.sel_end_enc.0);

                if idx < last_idx {
                    ok = encode_mps_gemm_on_cmd(
                        eng,
                        &mut sc.mm_cache,
                        cmd,
                        m,
                        qkv_n,
                        dim,
                        d_stride,
                        qkv_n_stride,
                        a_buf,
                        layer_bufs[idx + 1].12,
                        c_buf,
                        0,
                    );
                }
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok || *fl_ptr != 0 {
                return false;
            }
            core::ptr::copy_nonoverlapping(r_ptr, seq_hidden.as_mut_ptr(), m * dim);
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mps_dory_mlp_sublayer_nt(
        m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        cur: &[f32],
        fused_gu_quant: QuantType,
        fused_gu_raw: &[u8],
        fused_gu_name: &str,
        gate_scale: &[f32],
        up_scale: &[f32],
        wdown_quant: QuantType,
        wdown_raw: &[u8],
        wdown_name: &str,
        l2_eps: f32,
        sub_out: &mut [f32],
    ) -> bool {
        let gu_n = ffn_dim.saturating_mul(2);
        if m < 16
            || hidden_dim < 256
            || ffn_dim < 256
            || cur.len() < m.saturating_mul(hidden_dim)
            || sub_out.len() < m.saturating_mul(hidden_dim)
            || gate_scale.len() != ffn_dim
            || up_scale.len() != ffn_dim
        {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        if eng.dory_swiglu_pso.0.is_null() || eng.dory_l2norm_pso.0.is_null() {
            return false;
        }
        let gu_be = fused_gu_quant.block_elements();
        let gu_bb = fused_gu_quant.block_bytes();
        let wd_be = wdown_quant.block_elements();
        let wd_bb = wdown_quant.block_bytes();
        if gu_be == 0 || wd_be == 0 || hidden_dim % gu_be != 0 || ffn_dim % wd_be != 0 {
            return false;
        }
        let gu_stride = (hidden_dim / gu_be) * gu_bb;
        let wd_stride = (ffn_dim / wd_be) * wd_bb;
        if fused_gu_raw.len() < gu_n.saturating_mul(gu_stride)
            || wdown_raw.len() < hidden_dim.saturating_mul(wd_stride)
        {
            return false;
        }
        let h_k_stride = hidden_dim.next_multiple_of(16);
        let gu_n_stride = gu_n.next_multiple_of(8);
        let f_k_stride = ffn_dim.next_multiple_of(16);
        let out_n_stride = hidden_dim.next_multiple_of(8);
        let (
            Some(a_bytes),
            Some(b_gu_bytes),
            Some(c_bytes),
            Some(mid_a_bytes),
            Some(b_wd_bytes),
            Some(c2_bytes),
        ) = (
            m.checked_mul(h_k_stride).and_then(|v| v.checked_mul(2)),
            gu_n.checked_mul(h_k_stride).and_then(|v| v.checked_mul(2)),
            m.checked_mul(gu_n_stride).and_then(|v| v.checked_mul(4)),
            m.checked_mul(f_k_stride).and_then(|v| v.checked_mul(2)),
            hidden_dim
                .checked_mul(f_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(out_n_stride).and_then(|v| v.checked_mul(4)),
        )
        else {
            return false;
        };
        if b_gu_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES
            || b_wd_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES
        {
            return false;
        }
        let (Ok(mu), Ok(fu), Ok(gnsu), Ok(fksu), Ok(hu), Ok(onsu)) = (
            u32::try_from(m),
            u32::try_from(ffn_dim),
            u32::try_from(gu_n_stride),
            u32::try_from(f_k_stride),
            u32::try_from(hidden_dim),
            u32::try_from(out_n_stride),
        ) else {
            return false;
        };
        let key_gu =
            WeightCacheKey::from_bytes(fused_gu_raw, fused_gu_quant as u8, gu_n, hidden_dim, 0);
        let key_wd =
            WeightCacheKey::from_bytes(wdown_raw, wdown_quant as u8, hidden_dim, ffn_dim, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let needed = (if sc.cache.contains_key(&key_gu) {
            0
        } else {
            b_gu_bytes
        }) + (if sc.cache.contains_key(&key_wd) {
            0
        } else {
            b_wd_bytes
        }) + ffn_dim.saturating_mul(8);
        if sc.cache_bytes.saturating_add(needed) > max_weight_cache_bytes() {
            return false;
        }
        let (Some(a_buf), Some(c_buf), Some(mid_a_buf), Some(c2_buf), Some(flag_buf)) = (
            ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes),
            ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes),
            ensure_buf(eng, &mut sc.mid_a_buf, &mut sc.mid_a_cap, mid_a_bytes),
            ensure_buf(eng, &mut sc.d_c2_buf, &mut sc.d_c2_cap, c2_bytes),
            ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 16),
        ) else {
            return false;
        };
        // SAFETY: Buffers sized above; mutex guarantees exclusive scratch ownership.
        let (a_ptr, fl_ptr, c2_ptr) = unsafe {
            (
                buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>(),
                buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>(),
                buffer_contents(eng.sel_contents.0, c2_buf).cast::<f32>(),
            )
        };
        if a_ptr.is_null()
            || fl_ptr.is_null()
            || c2_ptr.is_null()
            || !fill_a_f16(a_ptr, cur, m, hidden_dim, h_k_stride)
        {
            return false;
        }
        let Some(b_gu_buf) = get_or_fill_b_buf(eng, sc, key_gu, b_gu_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                fused_gu_quant,
                fused_gu_raw,
                gu_stride,
                1.0,
                fused_gu_name,
                gu_n,
                hidden_dim,
                h_k_stride,
            )
        }) else {
            return false;
        };
        let Some(b_wd_buf) = get_or_fill_b_buf(eng, sc, key_wd, b_wd_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                wdown_quant,
                wdown_raw,
                wd_stride,
                1.0,
                wdown_name,
                hidden_dim,
                ffn_dim,
                f_k_stride,
            )
        }) else {
            return false;
        };
        let Some(gs_buf) = get_or_fill_f32_buf(eng, sc, gate_scale, 0xD1) else {
            return false;
        };
        let Some(us_buf) = get_or_fill_f32_buf(eng, sc, up_scale, 0xD2) else {
            return false;
        };
        #[expect(clippy::cast_precision_loss, reason = "hidden_dim fits cleanly in f32")]
        let swiglu_p = DorySwigluNormParams {
            m: mu,
            ffn_dim: fu,
            gu_n_stride: gnsu,
            ffn_k_stride: fksu,
            sqrt_embd: (hidden_dim as f32).sqrt(),
            eps: l2_eps,
        };
        let l2_p = DoryL2NormParams {
            m: mu,
            dim: hu,
            n_stride: onsu,
            eps: l2_eps,
        };
        // SAFETY: All buffers live for the duration of the command buffer; wait completes before readback.
        unsafe {
            *fl_ptr = 0;
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null();
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    gu_n,
                    hidden_dim,
                    h_k_stride,
                    gu_n_stride,
                    a_buf,
                    b_gu_buf,
                    c_buf,
                    0,
                );
            }
            if ok {
                let enc1 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc1.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc1, eng.sel_set_pso.0, eng.dory_swiglu_pso.0);
                    f_set_buf(enc1, eng.sel_set_buf.0, c_buf, 0, 0);
                    f_set_buf(enc1, eng.sel_set_buf.0, gs_buf, 0, 1);
                    f_set_buf(enc1, eng.sel_set_buf.0, us_buf, 0, 2);
                    f_set_buf(enc1, eng.sel_set_buf.0, mid_a_buf, 0, 3);
                    f_set_buf(enc1, eng.sel_set_buf.0, flag_buf, 0, 4);
                    f_set_bytes(
                        enc1,
                        eng.sel_set_bytes.0,
                        (&raw const swiglu_p).cast::<c_void>(),
                        size_of::<DorySwigluNormParams>(),
                        5,
                    );
                    f_dispatch(
                        enc1,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc1, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    hidden_dim,
                    ffn_dim,
                    f_k_stride,
                    out_n_stride,
                    mid_a_buf,
                    b_wd_buf,
                    c2_buf,
                    0,
                );
            }
            if ok {
                let enc2 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc2.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc2, eng.sel_set_pso.0, eng.dory_l2norm_pso.0);
                    f_set_buf(enc2, eng.sel_set_buf.0, c2_buf, 0, 0);
                    f_set_buf(enc2, eng.sel_set_buf.0, flag_buf, 0, 1);
                    f_set_bytes(
                        enc2,
                        eng.sel_set_bytes.0,
                        (&raw const l2_p).cast::<c_void>(),
                        size_of::<DoryL2NormParams>(),
                        2,
                    );
                    f_dispatch(
                        enc2,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc2, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok || *fl_ptr != 0 {
                return false;
            }
            for row in 0..m {
                core::ptr::copy_nonoverlapping(
                    c2_ptr.add(row * out_n_stride),
                    sub_out.as_mut_ptr().add(row * hidden_dim),
                    hidden_dim,
                );
            }
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mps_bitnet_mlp_sublayer_nt(
        m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        act_f32: &[f32],
        gate_view: &jero_core::TensorView<'_>,
        up_view: &jero_core::TensorView<'_>,
        use_relu2: bool,
        sub_norm_w: &[f32],
        eps: f32,
        down_view: &jero_core::TensorView<'_>,
        d_proj_out: &mut [f32],
    ) -> bool {
        if m < 16
            || hidden_dim < 256
            || ffn_dim < 256
            || act_f32.len() < m.saturating_mul(hidden_dim)
            || d_proj_out.len() < m.saturating_mul(hidden_dim)
            || sub_norm_w.len() != ffn_dim
        {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        if eng.bitnet_act_subln_pso.0.is_null() {
            return false;
        }
        let (gq, uq, dq) = (gate_view.quant(), up_view.quant(), down_view.quant());
        let (g_be, g_bb) = (gq.block_elements(), gq.block_bytes());
        let (u_be, u_bb) = (uq.block_elements(), uq.block_bytes());
        let (d_be, d_bb) = (dq.block_elements(), dq.block_bytes());
        if g_be == 0
            || u_be == 0
            || d_be == 0
            || hidden_dim % g_be != 0
            || hidden_dim % u_be != 0
            || ffn_dim % d_be != 0
        {
            return false;
        }
        let (g_stride, u_stride, d_stride) = (
            (hidden_dim / g_be) * g_bb,
            (hidden_dim / u_be) * u_bb,
            (ffn_dim / d_be) * d_bb,
        );
        let (g_raw, u_raw, d_raw) = (
            gate_view.as_bytes(),
            up_view.as_bytes(),
            down_view.as_bytes(),
        );
        if g_raw.len() < ffn_dim.saturating_mul(g_stride)
            || u_raw.len() < ffn_dim.saturating_mul(u_stride)
            || d_raw.len() < hidden_dim.saturating_mul(d_stride)
        {
            return false;
        }
        let h_k_stride = hidden_dim.next_multiple_of(16);
        let f_n_stride = ffn_dim.next_multiple_of(8);
        let f_k_stride = ffn_dim.next_multiple_of(16);
        let out_n_stride = hidden_dim.next_multiple_of(8);
        let (
            Some(a_bytes),
            Some(b_g_bytes),
            Some(c_one_bytes),
            Some(mid_a_bytes),
            Some(b_d_bytes),
            Some(c2_bytes),
        ) = (
            m.checked_mul(h_k_stride).and_then(|v| v.checked_mul(2)),
            ffn_dim
                .checked_mul(h_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(f_n_stride)
                .and_then(|v| v.checked_mul(4))
                .map(|v| v.next_multiple_of(256)),
            m.checked_mul(f_k_stride).and_then(|v| v.checked_mul(2)),
            hidden_dim
                .checked_mul(f_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(out_n_stride).and_then(|v| v.checked_mul(4)),
        )
        else {
            return false;
        };
        let Some(c_bytes) = c_one_bytes.checked_mul(2) else {
            return false;
        };
        if b_g_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES || b_d_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES
        {
            return false;
        }
        let (Ok(mu), Ok(fu), Ok(fnsu), Ok(c_up_f32_off), Ok(fksu)) = (
            u32::try_from(m),
            u32::try_from(ffn_dim),
            u32::try_from(f_n_stride),
            u32::try_from(c_one_bytes / 4),
            u32::try_from(f_k_stride),
        ) else {
            return false;
        };
        let key_g = WeightCacheKey::from_bytes(g_raw, gq as u8, ffn_dim, hidden_dim, 0);
        let key_u = WeightCacheKey::from_bytes(u_raw, uq as u8, ffn_dim, hidden_dim, 0);
        let key_d = WeightCacheKey::from_bytes(d_raw, dq as u8, hidden_dim, ffn_dim, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let needed = (if sc.cache.contains_key(&key_g) {
            0
        } else {
            b_g_bytes
        }) + (if sc.cache.contains_key(&key_u) {
            0
        } else {
            b_g_bytes
        }) + (if sc.cache.contains_key(&key_d) {
            0
        } else {
            b_d_bytes
        }) + ffn_dim.saturating_mul(4);
        if sc.cache_bytes.saturating_add(needed) > max_weight_cache_bytes() {
            return false;
        }
        let (Some(a_buf), Some(c_buf), Some(mid_a_buf), Some(c2_buf), Some(flag_buf)) = (
            ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes),
            ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes),
            ensure_buf(eng, &mut sc.mid_a_buf, &mut sc.mid_a_cap, mid_a_bytes),
            ensure_buf(eng, &mut sc.d_c2_buf, &mut sc.d_c2_cap, c2_bytes),
            ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 16),
        ) else {
            return false;
        };
        // SAFETY: Buffers sized above; mutex guarantees exclusive scratch ownership.
        let (a_ptr, fl_ptr, c2_ptr) = unsafe {
            (
                buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>(),
                buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>(),
                buffer_contents(eng.sel_contents.0, c2_buf).cast::<f32>(),
            )
        };
        if a_ptr.is_null()
            || fl_ptr.is_null()
            || c2_ptr.is_null()
            || !fill_a_f16(a_ptr, act_f32, m, hidden_dim, h_k_stride)
        {
            return false;
        }
        let Some(b_g_buf) = get_or_fill_b_buf(eng, sc, key_g, b_g_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                gq,
                g_raw,
                g_stride,
                1.0,
                gate_view.name(),
                ffn_dim,
                hidden_dim,
                h_k_stride,
            )
        }) else {
            return false;
        };
        let Some(b_u_buf) = get_or_fill_b_buf(eng, sc, key_u, b_g_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                uq,
                u_raw,
                u_stride,
                1.0,
                up_view.name(),
                ffn_dim,
                hidden_dim,
                h_k_stride,
            )
        }) else {
            return false;
        };
        let Some(b_d_buf) = get_or_fill_b_buf(eng, sc, key_d, b_d_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                dq,
                d_raw,
                d_stride,
                1.0,
                down_view.name(),
                hidden_dim,
                ffn_dim,
                f_k_stride,
            )
        }) else {
            return false;
        };
        let Some(sn_buf) = get_or_fill_f32_buf(eng, sc, sub_norm_w, 0xB1) else {
            return false;
        };
        let params = BitNetActSubLnParams {
            m: mu,
            ffn_dim: fu,
            n_stride: fnsu,
            c_up_f32_off,
            ffn_k_stride: fksu,
            use_relu2: u32::from(use_relu2),
            eps,
        };
        // SAFETY: All buffers live for the command buffer; `commit_and_wait_fast` completes before readback.
        unsafe {
            *fl_ptr = 0;
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null();
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    ffn_dim,
                    hidden_dim,
                    h_k_stride,
                    f_n_stride,
                    a_buf,
                    b_g_buf,
                    c_buf,
                    0,
                );
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    ffn_dim,
                    hidden_dim,
                    h_k_stride,
                    f_n_stride,
                    a_buf,
                    b_u_buf,
                    c_buf,
                    c_one_bytes,
                );
            }
            if ok {
                let enc1 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc1.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc1, eng.sel_set_pso.0, eng.bitnet_act_subln_pso.0);
                    f_set_buf(enc1, eng.sel_set_buf.0, c_buf, 0, 0);
                    f_set_buf(enc1, eng.sel_set_buf.0, sn_buf, 0, 1);
                    f_set_buf(enc1, eng.sel_set_buf.0, mid_a_buf, 0, 2);
                    f_set_buf(enc1, eng.sel_set_buf.0, flag_buf, 0, 3);
                    f_set_bytes(
                        enc1,
                        eng.sel_set_bytes.0,
                        (&raw const params).cast::<c_void>(),
                        size_of::<BitNetActSubLnParams>(),
                        4,
                    );
                    f_dispatch(
                        enc1,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc1, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    hidden_dim,
                    ffn_dim,
                    f_k_stride,
                    out_n_stride,
                    mid_a_buf,
                    b_d_buf,
                    c2_buf,
                    0,
                );
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok || *fl_ptr != 0 {
                return false;
            }
            for row in 0..m {
                core::ptr::copy_nonoverlapping(
                    c2_ptr.add(row * out_n_stride),
                    d_proj_out.as_mut_ptr().add(row * hidden_dim),
                    hidden_dim,
                );
            }
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mps_swiglu_ffn_nt(
        m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        a_f32: &[f32],
        gate_view: &jero_core::TensorView<'_>,
        up_view: &jero_core::TensorView<'_>,
        down_view: &jero_core::TensorView<'_>,
        out_f32: &mut [f32],
    ) -> bool {
        if m < 16
            || hidden_dim < 256
            || ffn_dim < 256
            || m.saturating_mul(ffn_dim).saturating_mul(hidden_dim) < 80_000_000
            || a_f32.len() < m.saturating_mul(hidden_dim)
            || out_f32.len() < m.saturating_mul(hidden_dim)
        {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        if eng.ffn_act_f16_pso.0.is_null() {
            return false;
        }
        let (gq, uq, dq) = (gate_view.quant(), up_view.quant(), down_view.quant());
        if matches!(gq, QuantType::I2_S)
            || matches!(uq, QuantType::I2_S)
            || matches!(dq, QuantType::I2_S)
        {
            return false;
        }
        let (g_be, g_bb) = (gq.block_elements(), gq.block_bytes());
        let (u_be, u_bb) = (uq.block_elements(), uq.block_bytes());
        let (d_be, d_bb) = (dq.block_elements(), dq.block_bytes());
        if g_be == 0
            || u_be == 0
            || d_be == 0
            || hidden_dim % g_be != 0
            || hidden_dim % u_be != 0
            || ffn_dim % d_be != 0
        {
            return false;
        }
        let (g_stride, u_stride, d_stride) = (
            (hidden_dim / g_be) * g_bb,
            (hidden_dim / u_be) * u_bb,
            (ffn_dim / d_be) * d_bb,
        );
        let (g_raw, u_raw, d_raw) = (
            gate_view.as_bytes(),
            up_view.as_bytes(),
            down_view.as_bytes(),
        );
        if g_raw.len() < ffn_dim.saturating_mul(g_stride)
            || u_raw.len() < ffn_dim.saturating_mul(u_stride)
            || d_raw.len() < hidden_dim.saturating_mul(d_stride)
        {
            return false;
        }
        let h_k_stride = hidden_dim.next_multiple_of(16);
        let f_n_stride = ffn_dim.next_multiple_of(8);
        let f_k_stride = ffn_dim.next_multiple_of(16);
        let out_n_stride = hidden_dim.next_multiple_of(8);
        let (
            Some(a_bytes),
            Some(b_g_bytes),
            Some(c_one_bytes),
            Some(mid_a_bytes),
            Some(b_d_bytes),
            Some(c2_bytes),
        ) = (
            m.checked_mul(h_k_stride).and_then(|v| v.checked_mul(2)),
            ffn_dim
                .checked_mul(h_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(f_n_stride)
                .and_then(|v| v.checked_mul(4))
                .map(|v| v.next_multiple_of(256)),
            m.checked_mul(f_k_stride).and_then(|v| v.checked_mul(2)),
            hidden_dim
                .checked_mul(f_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(out_n_stride).and_then(|v| v.checked_mul(4)),
        )
        else {
            return false;
        };
        let Some(c_bytes) = c_one_bytes.checked_mul(2) else {
            return false;
        };
        if b_g_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES || b_d_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES
        {
            return false;
        }
        let (Ok(mu), Ok(fu), Ok(fnsu), Ok(c_up_f32_off), Ok(fksu)) = (
            u32::try_from(m),
            u32::try_from(ffn_dim),
            u32::try_from(f_n_stride),
            u32::try_from(c_one_bytes / 4),
            u32::try_from(f_k_stride),
        ) else {
            return false;
        };
        let key_g = WeightCacheKey::from_bytes(g_raw, gq as u8, ffn_dim, hidden_dim, 0);
        let key_u = WeightCacheKey::from_bytes(u_raw, uq as u8, ffn_dim, hidden_dim, 0);
        let key_d = WeightCacheKey::from_bytes(d_raw, dq as u8, hidden_dim, ffn_dim, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let needed = (if sc.cache.contains_key(&key_g) {
            0
        } else {
            b_g_bytes
        }) + (if sc.cache.contains_key(&key_u) {
            0
        } else {
            b_g_bytes
        }) + (if sc.cache.contains_key(&key_d) {
            0
        } else {
            b_d_bytes
        });
        if sc.cache_bytes.saturating_add(needed) > max_weight_cache_bytes() {
            return false;
        }
        let (Some(a_buf), Some(c_buf), Some(mid_a_buf), Some(c2_buf), Some(flag_buf)) = (
            ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes),
            ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes),
            ensure_buf(eng, &mut sc.mid_a_buf, &mut sc.mid_a_cap, mid_a_bytes),
            ensure_buf(eng, &mut sc.d_c2_buf, &mut sc.d_c2_cap, c2_bytes),
            ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 16),
        ) else {
            return false;
        };
        // SAFETY: Buffers sized above; mutex guarantees exclusive scratch ownership.
        let (a_ptr, fl_ptr, c2_ptr) = unsafe {
            (
                buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>(),
                buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>(),
                buffer_contents(eng.sel_contents.0, c2_buf).cast::<f32>(),
            )
        };
        if a_ptr.is_null()
            || fl_ptr.is_null()
            || c2_ptr.is_null()
            || !fill_a_f16(a_ptr, a_f32, m, hidden_dim, h_k_stride)
        {
            return false;
        }
        let Some(b_g_buf) = get_or_fill_b_buf(eng, sc, key_g, b_g_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                gq,
                g_raw,
                g_stride,
                1.0,
                gate_view.name(),
                ffn_dim,
                hidden_dim,
                h_k_stride,
            )
        }) else {
            return false;
        };
        let Some(b_u_buf) = get_or_fill_b_buf(eng, sc, key_u, b_g_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                uq,
                u_raw,
                u_stride,
                1.0,
                up_view.name(),
                ffn_dim,
                hidden_dim,
                h_k_stride,
            )
        }) else {
            return false;
        };
        let Some(b_d_buf) = get_or_fill_b_buf(eng, sc, key_d, b_d_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                dq,
                d_raw,
                d_stride,
                1.0,
                down_view.name(),
                hidden_dim,
                ffn_dim,
                f_k_stride,
            )
        }) else {
            return false;
        };
        let params = FfnActF16Params {
            m: mu,
            ffn_dim: fu,
            n_stride: fnsu,
            c_up_f32_off,
            ffn_k_stride: fksu,
            mode: 0,
        };
        // SAFETY: All buffers live for the command buffer; `commit_and_wait_fast` completes before readback.
        unsafe {
            *fl_ptr = 0;
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null();
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    ffn_dim,
                    hidden_dim,
                    h_k_stride,
                    f_n_stride,
                    a_buf,
                    b_g_buf,
                    c_buf,
                    0,
                );
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    ffn_dim,
                    hidden_dim,
                    h_k_stride,
                    f_n_stride,
                    a_buf,
                    b_u_buf,
                    c_buf,
                    c_one_bytes,
                );
            }
            if ok {
                let enc1 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc1.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc1, eng.sel_set_pso.0, eng.ffn_act_f16_pso.0);
                    f_set_buf(enc1, eng.sel_set_buf.0, c_buf, 0, 0);
                    f_set_buf(enc1, eng.sel_set_buf.0, mid_a_buf, 0, 1);
                    f_set_buf(enc1, eng.sel_set_buf.0, flag_buf, 0, 2);
                    f_set_bytes(
                        enc1,
                        eng.sel_set_bytes.0,
                        (&raw const params).cast::<c_void>(),
                        size_of::<FfnActF16Params>(),
                        3,
                    );
                    f_dispatch(
                        enc1,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc1, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    hidden_dim,
                    ffn_dim,
                    f_k_stride,
                    out_n_stride,
                    mid_a_buf,
                    b_d_buf,
                    c2_buf,
                    0,
                );
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok || *fl_ptr != 0 {
                return false;
            }
            for row in 0..m {
                core::ptr::copy_nonoverlapping(
                    c2_ptr.add(row * out_n_stride),
                    out_f32.as_mut_ptr().add(row * hidden_dim),
                    hidden_dim,
                );
            }
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mps_relu2_ffn_nt(
        m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        a_f32: &[f32],
        key_view: &jero_core::TensorView<'_>,
        val_view: &jero_core::TensorView<'_>,
        out_f32: &mut [f32],
    ) -> bool {
        if m < 16
            || hidden_dim < 256
            || ffn_dim < 256
            || m.saturating_mul(ffn_dim).saturating_mul(hidden_dim) < 80_000_000
            || a_f32.len() < m.saturating_mul(hidden_dim)
            || out_f32.len() < m.saturating_mul(hidden_dim)
        {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        if eng.ffn_act_f16_pso.0.is_null() {
            return false;
        }
        let (kq, vq) = (key_view.quant(), val_view.quant());
        if matches!(kq, QuantType::I2_S) || matches!(vq, QuantType::I2_S) {
            return false;
        }
        let (k_be, k_bb) = (kq.block_elements(), kq.block_bytes());
        let (v_be, v_bb) = (vq.block_elements(), vq.block_bytes());
        if k_be == 0 || v_be == 0 || hidden_dim % k_be != 0 || ffn_dim % v_be != 0 {
            return false;
        }
        let (k_stride, v_stride) = ((hidden_dim / k_be) * k_bb, (ffn_dim / v_be) * v_bb);
        let (k_raw, v_raw) = (key_view.as_bytes(), val_view.as_bytes());
        if k_raw.len() < ffn_dim.saturating_mul(k_stride)
            || v_raw.len() < hidden_dim.saturating_mul(v_stride)
        {
            return false;
        }
        let h_k_stride = hidden_dim.next_multiple_of(16);
        let f_n_stride = ffn_dim.next_multiple_of(8);
        let f_k_stride = ffn_dim.next_multiple_of(16);
        let out_n_stride = hidden_dim.next_multiple_of(8);
        let (
            Some(a_bytes),
            Some(b_k_bytes),
            Some(c_bytes),
            Some(mid_a_bytes),
            Some(b_v_bytes),
            Some(c2_bytes),
        ) = (
            m.checked_mul(h_k_stride).and_then(|v| v.checked_mul(2)),
            ffn_dim
                .checked_mul(h_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(f_n_stride).and_then(|v| v.checked_mul(4)),
            m.checked_mul(f_k_stride).and_then(|v| v.checked_mul(2)),
            hidden_dim
                .checked_mul(f_k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(out_n_stride).and_then(|v| v.checked_mul(4)),
        )
        else {
            return false;
        };
        if b_k_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES || b_v_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES
        {
            return false;
        }
        let (Ok(mu), Ok(fu), Ok(fnsu), Ok(fksu)) = (
            u32::try_from(m),
            u32::try_from(ffn_dim),
            u32::try_from(f_n_stride),
            u32::try_from(f_k_stride),
        ) else {
            return false;
        };
        let key_k = WeightCacheKey::from_bytes(k_raw, kq as u8, ffn_dim, hidden_dim, 0);
        let key_v = WeightCacheKey::from_bytes(v_raw, vq as u8, hidden_dim, ffn_dim, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let needed = (if sc.cache.contains_key(&key_k) {
            0
        } else {
            b_k_bytes
        }) + (if sc.cache.contains_key(&key_v) {
            0
        } else {
            b_v_bytes
        });
        if sc.cache_bytes.saturating_add(needed) > max_weight_cache_bytes() {
            return false;
        }
        let (Some(a_buf), Some(c_buf), Some(mid_a_buf), Some(c2_buf), Some(flag_buf)) = (
            ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes),
            ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes),
            ensure_buf(eng, &mut sc.mid_a_buf, &mut sc.mid_a_cap, mid_a_bytes),
            ensure_buf(eng, &mut sc.d_c2_buf, &mut sc.d_c2_cap, c2_bytes),
            ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 16),
        ) else {
            return false;
        };
        // SAFETY: Buffers sized above; mutex guarantees exclusive scratch ownership.
        let (a_ptr, fl_ptr, c2_ptr) = unsafe {
            (
                buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>(),
                buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>(),
                buffer_contents(eng.sel_contents.0, c2_buf).cast::<f32>(),
            )
        };
        if a_ptr.is_null()
            || fl_ptr.is_null()
            || c2_ptr.is_null()
            || !fill_a_f16(a_ptr, a_f32, m, hidden_dim, h_k_stride)
        {
            return false;
        }
        let Some(b_k_buf) = get_or_fill_b_buf(eng, sc, key_k, b_k_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                kq,
                k_raw,
                k_stride,
                1.0,
                key_view.name(),
                ffn_dim,
                hidden_dim,
                h_k_stride,
            )
        }) else {
            return false;
        };
        let Some(b_v_buf) = get_or_fill_b_buf(eng, sc, key_v, b_v_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr,
                vq,
                v_raw,
                v_stride,
                1.0,
                val_view.name(),
                hidden_dim,
                ffn_dim,
                f_k_stride,
            )
        }) else {
            return false;
        };
        let params = FfnActF16Params {
            m: mu,
            ffn_dim: fu,
            n_stride: fnsu,
            c_up_f32_off: 0,
            ffn_k_stride: fksu,
            mode: 2,
        };
        // SAFETY: All buffers live for the command buffer; `commit_and_wait_fast` completes before readback.
        unsafe {
            *fl_ptr = 0;
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null();
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    ffn_dim,
                    hidden_dim,
                    h_k_stride,
                    f_n_stride,
                    a_buf,
                    b_k_buf,
                    c_buf,
                    0,
                );
            }
            if ok {
                let enc1 = f_enc(cmd, eng.sel_compute_enc.0);
                if enc1.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc1, eng.sel_set_pso.0, eng.ffn_act_f16_pso.0);
                    f_set_buf(enc1, eng.sel_set_buf.0, c_buf, 0, 0);
                    f_set_buf(enc1, eng.sel_set_buf.0, mid_a_buf, 0, 1);
                    f_set_buf(enc1, eng.sel_set_buf.0, flag_buf, 0, 2);
                    f_set_bytes(
                        enc1,
                        eng.sel_set_bytes.0,
                        (&raw const params).cast::<c_void>(),
                        size_of::<FfnActF16Params>(),
                        3,
                    );
                    f_dispatch(
                        enc1,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc1, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    hidden_dim,
                    ffn_dim,
                    f_k_stride,
                    out_n_stride,
                    mid_a_buf,
                    b_v_buf,
                    c2_buf,
                    0,
                );
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok || *fl_ptr != 0 {
                return false;
            }
            for row in 0..m {
                core::ptr::copy_nonoverlapping(
                    c2_ptr.add(row * out_n_stride),
                    out_f32.as_mut_ptr().add(row * hidden_dim),
                    hidden_dim,
                );
            }
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mps_dory_wo_l2norm_nt(
        m: usize,
        hidden_dim: usize,
        q_dim: usize,
        x_f32: &[f32],
        wo_quant: QuantType,
        wo_raw: &[u8],
        wo_name: &str,
        l2_eps: f32,
        sub_out: &mut [f32],
    ) -> bool {
        if m < 16
            || q_dim < 256
            || hidden_dim < 256
            || m.saturating_mul(q_dim).saturating_mul(hidden_dim) < 80_000_000
            || matches!(wo_quant, QuantType::I2_S)
            || x_f32.len() < m.saturating_mul(q_dim)
            || sub_out.len() < m.saturating_mul(hidden_dim)
        {
            return false;
        }
        let Some(eng) = engine() else {
            return false;
        };
        if eng.dory_l2norm_pso.0.is_null() {
            return false;
        }
        let (be, bb) = (wo_quant.block_elements(), wo_quant.block_bytes());
        if be == 0 || q_dim % be != 0 {
            return false;
        }
        let stride = (q_dim / be) * bb;
        if wo_raw.len() < hidden_dim.saturating_mul(stride) {
            return false;
        }
        let k_stride = q_dim.next_multiple_of(16);
        let n_stride = hidden_dim.next_multiple_of(8);
        let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) = (
            m.checked_mul(k_stride).and_then(|v| v.checked_mul(2)),
            hidden_dim
                .checked_mul(k_stride)
                .and_then(|v| v.checked_mul(2)),
            m.checked_mul(n_stride).and_then(|v| v.checked_mul(4)),
        ) else {
            return false;
        };
        if b_bytes > MAX_SINGLE_CACHED_WEIGHT_BYTES {
            return false;
        }
        let (Ok(mu), Ok(hu), Ok(nsu)) = (
            u32::try_from(m),
            u32::try_from(hidden_dim),
            u32::try_from(n_stride),
        ) else {
            return false;
        };
        let key_w = WeightCacheKey::from_bytes(wo_raw, wo_quant as u8, hidden_dim, q_dim, 0);
        let mut sc_guard = eng
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sc = &mut *sc_guard;
        let needed = if sc.cache.contains_key(&key_w) {
            0
        } else {
            b_bytes
        };
        if sc.cache_bytes.saturating_add(needed) > max_weight_cache_bytes() {
            return false;
        }
        let (Some(a_buf), Some(c_buf), Some(flag_buf)) = (
            ensure_buf(eng, &mut sc.a_buf, &mut sc.a_cap, a_bytes),
            ensure_buf(eng, &mut sc.c_buf, &mut sc.c_cap, c_bytes),
            ensure_buf(eng, &mut sc.d_flag_buf, &mut sc.d_flag_cap, 16),
        ) else {
            return false;
        };
        // SAFETY: Buffers sized above; mutex guarantees exclusive scratch ownership.
        let (a_ptr, fl_ptr, c_ptr) = unsafe {
            (
                buffer_contents(eng.sel_contents.0, a_buf).cast::<u16>(),
                buffer_contents(eng.sel_contents.0, flag_buf).cast::<u32>(),
                buffer_contents(eng.sel_contents.0, c_buf).cast::<f32>(),
            )
        };
        if a_ptr.is_null()
            || fl_ptr.is_null()
            || c_ptr.is_null()
            || !fill_a_f16(a_ptr, x_f32, m, q_dim, k_stride)
        {
            return false;
        }
        let Some(b_buf) = get_or_fill_b_buf(eng, sc, key_w, b_bytes, |ptr| {
            fill_b_quant_to_f16(
                ptr, wo_quant, wo_raw, stride, 1.0, wo_name, hidden_dim, q_dim, k_stride,
            )
        }) else {
            return false;
        };
        let l2_p = DoryL2NormParams {
            m: mu,
            dim: hu,
            n_stride: nsu,
            eps: l2_eps,
        };
        // SAFETY: All buffers live for the command buffer; `commit_and_wait_fast` completes before readback.
        unsafe {
            *fl_ptr = 0;
            let pool = objc_autoreleasePoolPush();
            let f_cmd: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_enc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                msg_send_fn();
            let f_set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                msg_send_fn();
            let f_set_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_set_bytes: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) = msg_send_fn();
            let f_dispatch: unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) =
                msg_send_fn();
            let f_void: unsafe extern "C" fn(*mut c_void, *mut c_void) = msg_send_fn();

            let cmd = f_cmd(eng.queue.0, eng.sel_cmd_buf.0);
            let mut ok = !cmd.is_null();
            if ok {
                ok = encode_mps_gemm_on_cmd(
                    eng,
                    &mut sc.mm_cache,
                    cmd,
                    m,
                    hidden_dim,
                    q_dim,
                    k_stride,
                    n_stride,
                    a_buf,
                    b_buf,
                    c_buf,
                    0,
                );
            }
            if ok {
                let enc = f_enc(cmd, eng.sel_compute_enc.0);
                if enc.is_null() {
                    ok = false;
                } else {
                    f_set_pso(enc, eng.sel_set_pso.0, eng.dory_l2norm_pso.0);
                    f_set_buf(enc, eng.sel_set_buf.0, c_buf, 0, 0);
                    f_set_buf(enc, eng.sel_set_buf.0, flag_buf, 0, 1);
                    f_set_bytes(
                        enc,
                        eng.sel_set_bytes.0,
                        (&raw const l2_p).cast::<c_void>(),
                        size_of::<DoryL2NormParams>(),
                        2,
                    );
                    f_dispatch(
                        enc,
                        eng.sel_dispatch.0,
                        MtlSize {
                            width: m,
                            height: 1,
                            depth: 1,
                        },
                        MtlSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                    f_void(enc, eng.sel_end_enc.0);
                }
            }
            if ok {
                ok = commit_and_wait_fast(eng, cmd);
            }
            objc_autoreleasePoolPop(pool);
            if !ok || *fl_ptr != 0 {
                return false;
            }
            for row in 0..m {
                core::ptr::copy_nonoverlapping(
                    c_ptr.add(row * n_stride),
                    sub_out.as_mut_ptr().add(row * hidden_dim),
                    hidden_dim,
                );
            }
            true
        }
    }

    #[cfg(test)]
    pub(super) fn metal_shader_status() -> (bool, bool, Option<String>) {
        match engine() {
            Some(eng) => (
                !eng.q4_dequant_pso.0.is_null()
                    && !eng.gelu_f16_pso.0.is_null()
                    && !eng.res_ln_pso.0.is_null()
                    && !eng.disentangled_attn_pso.0.is_null()
                    && !eng.dory_swiglu_pso.0.is_null()
                    && !eng.dory_l2norm_pso.0.is_null()
                    && !eng.bitnet_act_subln_pso.0.is_null()
                    && !eng.ffn_act_f16_pso.0.is_null(),
                !eng.q4_dequant_pso.0.is_null(),
                eng.metal_compile_err.clone(),
            ),
            None => (false, false, Some("Metal engine unavailable".to_owned())),
        }
    }
}

/// Dispatches up to 4 quantized projections sharing one activation matrix `A[m, k]` inside a
/// single `MTLCommandBuffer` via Apple `MetalPerformanceShaders` (`FP16 -> FP32`).
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn try_mps_gemm_quant_group_nt(
    m: usize,
    k: usize,
    a: &[f32],
    specs: &mut [(&jero_core::TensorView<'_>, &mut [f32])],
) -> bool {
    macos_mps_gemm::try_mps_gemm_quant_group_nt(m, k, a, specs)
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
pub fn try_mps_gemm_quant_group_nt(
    _m: usize,
    _k: usize,
    _a: &[f32],
    _specs: &mut [(&jero_core::TensorView<'_>, &mut [f32])],
) -> bool {
    false
}

/// Borrowed per-layer weight and normalization slices for single-command-buffer `DeBERTa-v3`
/// execution on Apple `Metal` / `MPS`.
#[derive(Debug)]
pub struct DebertaMpsLayerRef<'a> {
    /// Concatenated `[3 * dim, dim]` `QKV` projection weights.
    pub qkv_w: &'a [f32],
    /// Optional concatenated `[3 * dim]` `QKV` bias.
    pub qkv_b: Option<&'a [f32]>,
    /// Attention output projection weights `[dim, dim]`.
    pub attn_out_w: &'a [f32],
    /// Optional attention output bias `[dim]`.
    pub attn_out_b: Option<&'a [f32]>,
    /// Post-attention `LayerNorm` weight `[dim]`.
    pub attn_norm_w: &'a [f32],
    /// Optional post-attention `LayerNorm` bias `[dim]`.
    pub attn_norm_b: Option<&'a [f32]>,
    /// Feed-forward intermediate width.
    pub ffn_dim: usize,
    /// Feed-forward up projection weights `[ffn_dim, dim]`.
    pub ffn_up_w: &'a [f32],
    /// Optional feed-forward up bias `[ffn_dim]`.
    pub ffn_up_b: Option<&'a [f32]>,
    /// Feed-forward down projection weights `[dim, ffn_dim]`.
    pub ffn_down_w: &'a [f32],
    /// Optional feed-forward down bias `[dim]`.
    pub ffn_down_b: Option<&'a [f32]>,
    /// Post-FFN `LayerNorm` weight `[dim]`.
    pub ffn_norm_w: &'a [f32],
    /// Optional post-FFN `LayerNorm` bias `[dim]`.
    pub ffn_norm_b: Option<&'a [f32]>,
}

/// Executes an entire `DeBERTa-v3` encoder stack (`QKV`, disentangled attention, `O`,
/// residual+bias+LN, `FFN_UP`, bias+GELU, `FFN_DOWN`, residual+bias+LN) inside a single
/// `MTLCommandBuffer` on Apple `Metal` / `MPS`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_deberta_all_layers(
    m: usize,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    eps: f32,
    attn_scale: f32,
    q_pos: &[f32],
    k_pos: &[f32],
    rel_buckets: &[u32],
    layers: &[DebertaMpsLayerRef<'_>],
    seq_hidden: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_deberta_all_layers(
        m,
        dim,
        n_heads,
        head_dim,
        eps,
        attn_scale,
        q_pos,
        k_pos,
        rel_buckets,
        layers,
        seq_hidden,
    )
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_deberta_all_layers(
    _m: usize,
    _dim: usize,
    _n_heads: usize,
    _head_dim: usize,
    _eps: f32,
    _attn_scale: f32,
    _q_pos: &[f32],
    _k_pos: &[f32],
    _rel_buckets: &[u32],
    _layers: &[DebertaMpsLayerRef<'_>],
    _seq_hidden: &mut [f32],
) -> bool {
    false
}

/// Executes a full Dory nGPT MLP sub-layer (`fused_gate_up`, scaled `SwiGLU` + L2 norm, `wdown`,
/// output L2 norm) in one `MTLCommandBuffer` on Apple `Metal` / `MPS`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_dory_mlp_sublayer_nt(
    m: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    cur: &[f32],
    fused_gu_quant: jero_core::QuantType,
    fused_gu_raw: &[u8],
    fused_gu_name: &str,
    gate_scale: &[f32],
    up_scale: &[f32],
    wdown_quant: jero_core::QuantType,
    wdown_raw: &[u8],
    wdown_name: &str,
    l2_eps: f32,
    sub_out: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_dory_mlp_sublayer_nt(
        m,
        hidden_dim,
        ffn_dim,
        cur,
        fused_gu_quant,
        fused_gu_raw,
        fused_gu_name,
        gate_scale,
        up_scale,
        wdown_quant,
        wdown_raw,
        wdown_name,
        l2_eps,
        sub_out,
    )
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_dory_mlp_sublayer_nt(
    _m: usize,
    _hidden_dim: usize,
    _ffn_dim: usize,
    _cur: &[f32],
    _fused_gu_quant: jero_core::QuantType,
    _fused_gu_raw: &[u8],
    _fused_gu_name: &str,
    _gate_scale: &[f32],
    _up_scale: &[f32],
    _wdown_quant: jero_core::QuantType,
    _wdown_raw: &[u8],
    _wdown_name: &str,
    _l2_eps: f32,
    _sub_out: &mut [f32],
) -> bool {
    false
}

/// Executes a full `BitNet` FFN sub-layer (`gate`, `up`, `ReLU^2`/`SwiGLU` + `SubLN` + `i8`
/// quantization scale, `down`) in one `MTLCommandBuffer` on Apple `Metal` / `MPS`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_bitnet_mlp_sublayer_nt(
    m: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    act_f32: &[f32],
    gate_view: &jero_core::TensorView<'_>,
    up_view: &jero_core::TensorView<'_>,
    use_relu2: bool,
    sub_norm_w: &[f32],
    eps: f32,
    down_view: &jero_core::TensorView<'_>,
    d_proj_out: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_bitnet_mlp_sublayer_nt(
        m, hidden_dim, ffn_dim, act_f32, gate_view, up_view, use_relu2, sub_norm_w, eps, down_view,
        d_proj_out,
    )
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_bitnet_mlp_sublayer_nt(
    _m: usize,
    _hidden_dim: usize,
    _ffn_dim: usize,
    _act_f32: &[f32],
    _gate_view: &jero_core::TensorView<'_>,
    _up_view: &jero_core::TensorView<'_>,
    _use_relu2: bool,
    _sub_norm_w: &[f32],
    _eps: f32,
    _down_view: &jero_core::TensorView<'_>,
    _d_proj_out: &mut [f32],
) -> bool {
    false
}

/// Executes a full `SwiGLU` FFN sub-layer (`gate`, `up`, `SiLU(gate) * up`, `down`) in one
/// `MTLCommandBuffer` on Apple `Metal` / `MPS`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_swiglu_ffn_nt(
    m: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    a_f32: &[f32],
    gate_view: &jero_core::TensorView<'_>,
    up_view: &jero_core::TensorView<'_>,
    down_view: &jero_core::TensorView<'_>,
    out_f32: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_swiglu_ffn_nt(
        m, hidden_dim, ffn_dim, a_f32, gate_view, up_view, down_view, out_f32,
    )
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_swiglu_ffn_nt(
    _m: usize,
    _hidden_dim: usize,
    _ffn_dim: usize,
    _a_f32: &[f32],
    _gate_view: &jero_core::TensorView<'_>,
    _up_view: &jero_core::TensorView<'_>,
    _down_view: &jero_core::TensorView<'_>,
    _out_f32: &mut [f32],
) -> bool {
    false
}

/// Executes a full `ReLU^2` FFN sub-layer (`key`, `max(key, 0)^2`, `value`) in one
/// `MTLCommandBuffer` on Apple `Metal` / `MPS`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_relu2_ffn_nt(
    m: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    a_f32: &[f32],
    key_view: &jero_core::TensorView<'_>,
    val_view: &jero_core::TensorView<'_>,
    out_f32: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_relu2_ffn_nt(m, hidden_dim, ffn_dim, a_f32, key_view, val_view, out_f32)
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_relu2_ffn_nt(
    _m: usize,
    _hidden_dim: usize,
    _ffn_dim: usize,
    _a_f32: &[f32],
    _key_view: &jero_core::TensorView<'_>,
    _val_view: &jero_core::TensorView<'_>,
    _out_f32: &mut [f32],
) -> bool {
    false
}

/// Executes a Dory attention output projection followed by per-row `L2` normalization in one
/// `MTLCommandBuffer` on Apple `Metal` / `MPS`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_dory_wo_l2norm_nt(
    m: usize,
    hidden_dim: usize,
    q_dim: usize,
    x_f32: &[f32],
    wo_quant: jero_core::QuantType,
    wo_raw: &[u8],
    wo_name: &str,
    l2_eps: f32,
    sub_out: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_dory_wo_l2norm_nt(
        m, hidden_dim, q_dim, x_f32, wo_quant, wo_raw, wo_name, l2_eps, sub_out,
    )
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_dory_wo_l2norm_nt(
    _m: usize,
    _hidden_dim: usize,
    _q_dim: usize,
    _x_f32: &[f32],
    _wo_quant: jero_core::QuantType,
    _wo_raw: &[u8],
    _wo_name: &str,
    _l2_eps: f32,
    _sub_out: &mut [f32],
) -> bool {
    false
}

/// Runs layer 0's `DeBERTa-v3` `QKV` projection on `MPS` while staging `seq_hidden` into the
/// persistent GPU residual buffer for chained post-attention execution.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn try_mps_deberta_qkv(
    m: usize,
    dim: usize,
    seq_hidden: &[f32],
    qkv_w: &[f32],
    qkv_out: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_deberta_qkv(m, dim, seq_hidden, qkv_w, qkv_out)
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
pub fn try_mps_deberta_qkv(
    _m: usize,
    _dim: usize,
    _seq_hidden: &[f32],
    _qkv_w: &[f32],
    _qkv_out: &mut [f32],
) -> bool {
    false
}

/// Executes a fused `DeBERTa-v3` post-attention chain (`O` -> residual+bias+LN -> `FFN_UP` ->
/// bias+GELU -> `FFN_DOWN` -> residual+bias+LN -> optional next layer `QKV`) inside one
/// `MTLCommandBuffer`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_deberta_post_attn_and_next_qkv(
    m: usize,
    dim: usize,
    ffn_dim: usize,
    eps: f32,
    attn_out: &[f32],
    attn_out_w: &[f32],
    attn_out_b: Option<&[f32]>,
    attn_norm_w: &[f32],
    attn_norm_b: Option<&[f32]>,
    ffn_up_w: &[f32],
    ffn_up_b: Option<&[f32]>,
    ffn_down_w: &[f32],
    ffn_down_b: Option<&[f32]>,
    ffn_norm_w: &[f32],
    ffn_norm_b: Option<&[f32]>,
    next_qkv_w: Option<&[f32]>,
    next_qkv_or_hidden_out: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_deberta_post_attn_and_next_qkv(
        m,
        dim,
        ffn_dim,
        eps,
        attn_out,
        attn_out_w,
        attn_out_b,
        attn_norm_w,
        attn_norm_b,
        ffn_up_w,
        ffn_up_b,
        ffn_down_w,
        ffn_down_b,
        ffn_norm_w,
        ffn_norm_b,
        next_qkv_w,
        next_qkv_or_hidden_out,
    )
}

/// Portable stub returning `false` outside macOS `aarch64`.
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn try_mps_deberta_post_attn_and_next_qkv(
    _m: usize,
    _dim: usize,
    _ffn_dim: usize,
    _eps: f32,
    _attn_out: &[f32],
    _attn_out_w: &[f32],
    _attn_out_b: Option<&[f32]>,
    _attn_norm_w: &[f32],
    _attn_norm_b: Option<&[f32]>,
    _ffn_up_w: &[f32],
    _ffn_up_b: Option<&[f32]>,
    _ffn_down_w: &[f32],
    _ffn_down_b: Option<&[f32]>,
    _ffn_norm_w: &[f32],
    _ffn_norm_b: Option<&[f32]>,
    _next_qkv_w: Option<&[f32]>,
    _next_qkv_or_hidden_out: &mut [f32],
) -> bool {
    false
}

/// Dispatches `C[m, n] = A[m, k] * B[n, k]^T` onto Apple `MetalPerformanceShaders` (`FP16 -> FP32`)
/// using a caller-supplied weight cache key so `fill_f32_row_major_nk` runs only on cache miss.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
pub fn try_mps_gemm_cached_with_id<F>(
    cache_ptr: usize,
    cache_sig: u64,
    quant_tag: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    c: &mut [f32],
    fill_f32_row_major_nk: F,
) -> bool
where
    F: FnOnce(&mut [f32]) -> bool,
{
    macos_mps_gemm::try_mps_gemm_cached_with_id(
        cache_ptr,
        cache_sig,
        quant_tag,
        m,
        n,
        k,
        a,
        c,
        fill_f32_row_major_nk,
    )
}

/// Portable stub returning `false` outside macOS `aarch64` (`MetalPerformanceShaders`).
#[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
#[must_use]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
pub fn try_mps_gemm_cached_with_id<F>(
    _cache_ptr: usize,
    _cache_sig: u64,
    _quant_tag: u8,
    _m: usize,
    _n: usize,
    _k: usize,
    _a: &[f32],
    _c: &mut [f32],
    _fill_f32_row_major_nk: F,
) -> bool
where
    F: FnOnce(&mut [f32]) -> bool,
{
    false
}

/// Dispatches `C[m, n] = A[m, k] * B[n, k]^T` onto Apple `MetalPerformanceShaders` (`FP16 -> FP32`)
/// when profitable and strictly within `FP16` finite range (`|x| <= 65_500`).
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::many_single_char_names)]
pub(crate) fn try_mps_gemm_f32_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_nk: &[f32],
    c: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_gemm_f32_nt(m, n, k, a, b_nk, c)
}

/// Dispatches quantized `C[m, n] = A[m, k] * dequant(B[n, k])^T` onto Apple
/// `MetalPerformanceShaders` (`FP16 -> FP32`) when profitable and within `FP16` finite range.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
pub(crate) fn try_mps_gemm_quant_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    quant: jero_core::QuantType,
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    i2_s_scale: f32,
    weight_name: &str,
    allow_uncached: bool,
    c: &mut [f32],
) -> bool {
    macos_mps_gemm::try_mps_gemm_quant_nt(
        m,
        n,
        k,
        a,
        quant,
        raw_bytes,
        row_stride_bytes,
        i2_s_scale,
        weight_name,
        allow_uncached,
        c,
    )
}

/// Dispatches raw `Q4_0` `C[m, n] = A[m, k] * dequant(B[n, k])^T` directly onto a Metal compute
/// kernel without expanding weights to `FP16`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::many_single_char_names)]
pub(crate) fn try_metal_q4_0_gemm_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    c: &mut [f32],
) -> bool {
    macos_mps_gemm::try_metal_q4_0_gemm_nt(m, n, k, a, raw_bytes, row_stride_bytes, c)
}

/// Converts finite `f32` values in `src` to IEEE-754 `f16` bits in `dst`, returning `false`
/// immediately if any element is non-finite or exceeds `65_500.0` (avoiding `FP16` overflow).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
unsafe fn f32_to_f16_slice_checked_fp16(src: &[f32], dst: &mut [u16]) -> bool {
    const LIMIT_BITS: u32 = 0x477F_E000; // 65_500.0_f32; rejects NaN (0x7FC..), Inf (0x7F8..), and |x| > 65_500
    let len = src.len().min(dst.len());
    // SAFETY: Caller guarantees `fp16` and equal lengths `>= len`.
    unsafe {
        let abs_mask = vdupq_n_u32(0x7FFF_FFFF);
        let mut max0 = vdupq_n_u32(0);
        let mut max1 = vdupq_n_u32(0);
        let ps = src.as_ptr();
        let pd = dst.as_mut_ptr();
        let mut i = 0_usize;
        while i + 8 <= len {
            let v0 = vld1q_f32(ps.add(i));
            let v1 = vld1q_f32(ps.add(i + 4));
            max0 = vmaxq_u32(max0, vandq_u32(vreinterpretq_u32_f32(v0), abs_mask));
            max1 = vmaxq_u32(max1, vandq_u32(vreinterpretq_u32_f32(v1), abs_mask));
            let h8: uint16x8_t;
            core::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                out = out(vreg) h8,
                lo = in(vreg) v0,
                hi = in(vreg) v1,
                options(nomem, nostack, pure),
            );
            core::arch::aarch64::vst1q_u16(pd.add(i), h8);
            i += 8;
        }
        while i + 4 <= len {
            let v = vld1q_f32(ps.add(i));
            max0 = vmaxq_u32(max0, vandq_u32(vreinterpretq_u32_f32(v), abs_mask));
            let h4: uint16x4_t;
            core::arch::asm!(
                "fcvtn {out:v}.4h, {inp:v}.4s",
                out = out(vreg) h4,
                inp = in(vreg) v,
                options(nomem, nostack, pure),
            );
            vst1_u16(pd.add(i), h4);
            i += 4;
        }
        if vmaxvq_u32(vmaxq_u32(max0, max1)) > LIMIT_BITS {
            return false;
        }
        while i < len {
            let v = *ps.add(i);
            if (v.to_bits() & 0x7FFF_FFFF) > LIMIT_BITS {
                return false;
            }
            let vec = vdupq_n_f32(v);
            let h4: uint16x4_t;
            core::arch::asm!(
                "fcvtn {out:v}.4h, {inp:v}.4s",
                out = out(vreg) h4,
                inp = in(vreg) vec,
                options(nomem, nostack, pure),
            );
            let mut lanes = [0_u16; 4];
            vst1_u16(lanes.as_mut_ptr(), h4);
            *pd.add(i) = lanes[0];
            i += 1;
        }
        true
    }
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
    if m < 2 || n < 8 || k < 4 {
        return false;
    }
    if a.len() < m.saturating_mul(k)
        || b_nk.len() < n.saturating_mul(k)
        || c.len() < m.saturating_mul(n)
    {
        return false;
    }
    if m >= 64
        && n >= 1024
        && k >= 1024
        && m.saturating_mul(n).saturating_mul(k) >= 1_000_000_000
        && try_mps_gemm_f32_nt(m, n, k, a, b_nk, c)
    {
        return true;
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

/// Cross-platform public wrapper for [`sgemm_nt_accelerate_prevalidated_b`] (`false` off macOS `aarch64` or Miri).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sgemm_nt_accelerate_prevalidated(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_nk: &[f32],
    c: &mut [f32],
) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        sgemm_nt_accelerate_prevalidated_b(m, n, k, a, b_nk, c)
    }
    #[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
    {
        let _ = (m, n, k, a, b_nk, c);
        false
    }
}

/// Cross-platform low-latency dynamic parallel tile dispatcher backed by `macos_spin_team` on
/// Apple Silicon (`false` elsewhere or when caller should fall back to Rayon).
#[must_use]
pub fn try_parallel_for_m5<F: Fn(usize) + Sync>(num_tiles: usize, f: F) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        try_spin_parallel_tiles(rayon::current_num_threads(), num_tiles, &f)
    }
    #[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
    {
        let _ = (num_tiles, f);
        false
    }
}

/// Fast `NEON` IEEE-754 exponent finiteness check on `aarch64`, falling back to scalar elsewhere.
#[must_use]
pub fn is_f32_slice_finite_fast(slice: &[f32]) -> bool {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        is_slice_finite_neon(slice)
    }
    #[cfg(any(not(target_arch = "aarch64"), miri))]
    {
        slice.iter().all(|v| v.is_finite())
    }
}

/// `NEON`-accelerated 3-pass `LayerNorm` over validated finite slices.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_lines)]
pub fn layernorm_f32_neon(
    out: &mut [f32],
    input: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    let len = input.len();
    // SAFETY: Caller verified `out.len() == len`, optional `weight`/`bias` lengths == `len`.
    unsafe {
        let px = input.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0_usize;
        while i + 8 <= len {
            s0 = vaddq_f32(s0, vld1q_f32(px.add(i)));
            s1 = vaddq_f32(s1, vld1q_f32(px.add(i + 4)));
            i += 8;
        }
        while i + 4 <= len {
            s0 = vaddq_f32(s0, vld1q_f32(px.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
        while i < len {
            sum += *px.add(i);
            i += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0_f32 / (len as f32);
        let mean = sum * inv_n;
        let v_mean = vdupq_n_f32(mean);

        let mut v0 = vdupq_n_f32(0.0);
        let mut v1 = vdupq_n_f32(0.0);
        i = 0;
        while i + 8 <= len {
            let d0 = vfmsq_f32(vld1q_f32(px.add(i)), v_mean, vdupq_n_f32(1.0));
            let d1 = vfmsq_f32(vld1q_f32(px.add(i + 4)), v_mean, vdupq_n_f32(1.0));
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
            i += 8;
        }
        while i + 4 <= len {
            let d0 = vfmsq_f32(vld1q_f32(px.add(i)), v_mean, vdupq_n_f32(1.0));
            v0 = vfmaq_f32(v0, d0, d0);
            i += 4;
        }
        let mut var_sum = vaddvq_f32(vaddq_f32(v0, v1));
        while i < len {
            let diff = *px.add(i) - mean;
            var_sum = diff.mul_add(diff, var_sum);
            i += 1;
        }
        let inv_std = 1.0_f32 / (var_sum * inv_n + eps).sqrt();
        let v_inv_std = vdupq_n_f32(inv_std);
        let po = out.as_mut_ptr();
        match (weight, bias) {
            (Some(w), Some(b)) => {
                let pw = w.as_ptr();
                let pb = b.as_ptr();
                i = 0;
                while i + 4 <= len {
                    let norm = vmulq_f32(
                        vfmsq_f32(vld1q_f32(px.add(i)), v_mean, vdupq_n_f32(1.0)),
                        v_inv_std,
                    );
                    vst1q_f32(
                        po.add(i),
                        vfmaq_f32(vld1q_f32(pb.add(i)), norm, vld1q_f32(pw.add(i))),
                    );
                    i += 4;
                }
                while i < len {
                    *po.add(i) = ((*px.add(i) - mean) * inv_std).mul_add(*pw.add(i), *pb.add(i));
                    i += 1;
                }
            }
            (Some(w), None) => {
                let pw = w.as_ptr();
                i = 0;
                while i + 4 <= len {
                    let norm = vmulq_f32(
                        vfmsq_f32(vld1q_f32(px.add(i)), v_mean, vdupq_n_f32(1.0)),
                        v_inv_std,
                    );
                    vst1q_f32(po.add(i), vmulq_f32(norm, vld1q_f32(pw.add(i))));
                    i += 4;
                }
                while i < len {
                    *po.add(i) = ((*px.add(i) - mean) * inv_std) * *pw.add(i);
                    i += 1;
                }
            }
            (None, Some(b)) => {
                let pb = b.as_ptr();
                i = 0;
                while i + 4 <= len {
                    let norm = vmulq_f32(
                        vfmsq_f32(vld1q_f32(px.add(i)), v_mean, vdupq_n_f32(1.0)),
                        v_inv_std,
                    );
                    vst1q_f32(po.add(i), vaddq_f32(norm, vld1q_f32(pb.add(i))));
                    i += 4;
                }
                while i < len {
                    *po.add(i) = (*px.add(i) - mean) * inv_std + *pb.add(i);
                    i += 1;
                }
            }
            (None, None) => {
                i = 0;
                while i + 4 <= len {
                    let norm = vmulq_f32(
                        vfmsq_f32(vld1q_f32(px.add(i)), v_mean, vdupq_n_f32(1.0)),
                        v_inv_std,
                    );
                    vst1q_f32(po.add(i), norm);
                    i += 4;
                }
                while i < len {
                    *po.add(i) = (*px.add(i) - mean) * inv_std;
                    i += 1;
                }
            }
        }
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
    let _small_blas_guard =
        (m.saturating_mul(n).saturating_mul(k) < 524_288).then(SingleThreadedBlasGuard::enter);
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
    let _small_blas_guard =
        (m.saturating_mul(n).saturating_mul(k) < 524_288).then(SingleThreadedBlasGuard::enter);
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

/// Fused 2-pass `NEON` `RWKV-7` head delta-rule step:
/// Pass 1: `sa_i = dot(s_row, a_h)`
/// Pass 2: `s_new = s_row * clamp(w_h, 0, 1) + sa_i * b_h + v_i * k_h`, `out_h[i] = dot(s_new, r_h)`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]
pub(crate) fn rwkv7_wkv_head_step_neon(
    s_h: &mut [f32],
    out_h: &mut [f32],
    r_h: &[f32],
    w_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    a_h: &[f32],
    b_h: &[f32],
    head_size: usize,
) {
    // SAFETY: Caller guarantees `s_h.len() == head_size * head_size` and all vectors have `head_size`.
    unsafe {
        let v_zero = vdupq_n_f32(0.0);
        let v_one = vdupq_n_f32(1.0);
        let pr = r_h.as_ptr();
        let pw = w_h.as_ptr();
        let pk = k_h.as_ptr();
        let pa = a_h.as_ptr();
        let pb = b_h.as_ptr();
        for row_idx in 0..head_size {
            let s_row = &mut s_h[row_idx * head_size..(row_idx + 1) * head_size];
            let ps = s_row.as_mut_ptr();
            let mut sa0 = vdupq_n_f32(0.0);
            let mut sa1 = vdupq_n_f32(0.0);
            let mut i = 0_usize;
            while i + 8 <= head_size {
                sa0 = vfmaq_f32(sa0, vld1q_f32(ps.add(i)), vld1q_f32(pa.add(i)));
                sa1 = vfmaq_f32(sa1, vld1q_f32(ps.add(i + 4)), vld1q_f32(pa.add(i + 4)));
                i += 8;
            }
            while i + 4 <= head_size {
                sa0 = vfmaq_f32(sa0, vld1q_f32(ps.add(i)), vld1q_f32(pa.add(i)));
                i += 4;
            }
            let mut sa_i = vaddvq_f32(vaddq_f32(sa0, sa1));
            while i < head_size {
                sa_i += *ps.add(i) * *pa.add(i);
                i += 1;
            }

            let v_sa = vdupq_n_f32(sa_i);
            let v_i = v_h[row_idx];
            let v_vi = vdupq_n_f32(v_i);
            let mut o0 = vdupq_n_f32(0.0);
            let mut o1 = vdupq_n_f32(0.0);
            let mut j = 0_usize;
            while j + 8 <= head_size {
                let s0 = vld1q_f32(ps.add(j));
                let w0 = vminq_f32(vmaxq_f32(vld1q_f32(pw.add(j)), v_zero), v_one);
                let n0 = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(s0, w0), v_sa, vld1q_f32(pb.add(j))),
                    v_vi,
                    vld1q_f32(pk.add(j)),
                );
                vst1q_f32(ps.add(j), n0);
                o0 = vfmaq_f32(o0, n0, vld1q_f32(pr.add(j)));

                let s1 = vld1q_f32(ps.add(j + 4));
                let w1 = vminq_f32(vmaxq_f32(vld1q_f32(pw.add(j + 4)), v_zero), v_one);
                let n1 = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(s1, w1), v_sa, vld1q_f32(pb.add(j + 4))),
                    v_vi,
                    vld1q_f32(pk.add(j + 4)),
                );
                vst1q_f32(ps.add(j + 4), n1);
                o1 = vfmaq_f32(o1, n1, vld1q_f32(pr.add(j + 4)));
                j += 8;
            }
            while j + 4 <= head_size {
                let s0 = vld1q_f32(ps.add(j));
                let w0 = vminq_f32(vmaxq_f32(vld1q_f32(pw.add(j)), v_zero), v_one);
                let n0 = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(s0, w0), v_sa, vld1q_f32(pb.add(j))),
                    v_vi,
                    vld1q_f32(pk.add(j)),
                );
                vst1q_f32(ps.add(j), n0);
                o0 = vfmaq_f32(o0, n0, vld1q_f32(pr.add(j)));
                j += 4;
            }
            let mut out_val = vaddvq_f32(vaddq_f32(o0, o1));
            while j < head_size {
                let wc = w_h[j].clamp(0.0_f32, 1.0_f32);
                let nv = (s_row[j] * wc) + (sa_i * b_h[j]) + (v_i * k_h[j]);
                s_row[j] = nv;
                out_val += nv * r_h[j];
                j += 1;
            }
            out_h[row_idx] = out_val;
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

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[derive(Default)]
struct BidirectionalAttnScratch {
    q_h: Vec<f32>,
    k_h: Vec<f32>,
    v_h: Vec<f32>,
    scores: Vec<f32>,
    o_h: Vec<f32>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[derive(Default)]
struct DebertaAttnScratch {
    q_h: Vec<f32>,
    k_h: Vec<f32>,
    v_h: Vec<f32>,
    qp_h: Vec<f32>,
    kp_h: Vec<f32>,
    b_kn: Vec<f32>,
    scores: Vec<f32>,
    c2p: Vec<f32>,
    p2c: Vec<f32>,
    o_h: Vec<f32>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
pub(crate) fn softmax_scores_inplace_neon(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    // SAFETY: `row` is non-empty and valid for read/write across `row.len()`.
    unsafe { softmax_row_inplace_neon(row) };
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn softmax_row_inplace_neon(row: &mut [f32]) {
    let len = row.len();
    if len == 0 {
        return;
    }
    // SAFETY: All loads/stores stay strictly `< len`.
    unsafe {
        let ptr = row.as_mut_ptr();
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut i = 0_usize;
        while i + 4 <= len {
            vmax = vmaxq_f32(vmax, vld1q_f32(ptr.add(i)));
            i += 4;
        }
        let mut max_s = vmaxvq_f32(vmax);
        while i < len {
            let v = *ptr.add(i);
            if v > max_s {
                max_s = v;
            }
            i += 1;
        }
        let v_row_max = vdupq_n_f32(max_s);
        let v_min_x = vdupq_n_f32(-88.0_f32);
        let v_zero = vdupq_n_f32(0.0_f32);
        let v_one = vdupq_n_f32(1.0_f32);
        let v_log2e = vdupq_n_f32(core::f32::consts::LOG2_E);
        let v_ln2_hi = vdupq_n_f32(0.693_145_75_f32);
        let v_ln2_lo = vdupq_n_f32(1.428_606_8e-6_f32);
        let v_c6 = vdupq_n_f32(1.0_f32 / 720.0_f32);
        let v_c5 = vdupq_n_f32(1.0_f32 / 120.0_f32);
        let v_c4 = vdupq_n_f32(1.0_f32 / 24.0_f32);
        let v_c3 = vdupq_n_f32(1.0_f32 / 6.0_f32);
        let v_c2 = vdupq_n_f32(0.5_f32);
        let v_bias = vdupq_n_s32(127);

        let mut vsum = vdupq_n_f32(0.0_f32);
        i = 0;
        while i + 4 <= len {
            let raw = vsubq_f32(vld1q_f32(ptr.add(i)), v_row_max);
            let vx = vmaxq_f32(raw, v_min_x);
            let k_i = vcvtaq_s32_f32(vmulq_f32(vx, v_log2e));
            let k_f = vcvtq_f32_s32(k_i);
            let rem = vfmsq_f32(vfmsq_f32(vx, k_f, v_ln2_hi), k_f, v_ln2_lo);
            let mut poly = vfmaq_f32(v_c5, v_c6, rem);
            poly = vfmaq_f32(v_c4, poly, rem);
            poly = vfmaq_f32(v_c3, poly, rem);
            poly = vfmaq_f32(v_c2, poly, rem);
            poly = vfmaq_f32(v_one, poly, rem);
            poly = vfmaq_f32(v_one, poly, rem);
            let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_i, v_bias)));
            let w = vbslq_f32(vcltq_f32(raw, v_min_x), v_zero, vmulq_f32(poly, pow2));
            vst1q_f32(ptr.add(i), w);
            vsum = vaddq_f32(vsum, w);
            i += 4;
        }
        let mut sum = vaddvq_f32(vsum);
        while i < len {
            let w = (*ptr.add(i) - max_s).exp();
            *ptr.add(i) = w;
            sum += w;
            i += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let inv = if sum > 0.0 && sum.is_finite() {
            1.0_f32 / sum
        } else {
            1.0_f32 / (len as f32)
        };
        let v_inv = vdupq_n_f32(inv);
        i = 0;
        while i + 4 <= len {
            vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), v_inv));
            i += 4;
        }
        while i < len {
            *ptr.add(i) *= inv;
            i += 1;
        }
    }
}

/// Evaluates unmasked bidirectional multi-head scaled dot-product attention via bounded Cluster
/// `SME2` workers (`min(threads, 3)` matching M5 Pro's 3 shared SME2 engines) and `Accelerate`
/// `cblas_sgemm`.
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
    thread_local! {
        static TLS_BI_ATTN: core::cell::RefCell<BidirectionalAttnScratch> =
            core::cell::RefCell::new(BidirectionalAttnScratch::default());
    }

    let hidden = n_heads * head_dim;
    let out_ptr = SendPtr(out.as_mut_ptr());
    let parallel = n_heads > 1 && rayon::current_num_threads() > 1;

    let run_head_with = |h: usize, sc: &mut BidirectionalAttnScratch| -> bool {
        let qkv_len = seq_len * head_dim;
        let s_len = seq_len * seq_len;
        if sc.q_h.len() < qkv_len {
            sc.q_h.resize(qkv_len, 0.0_f32);
        }
        if sc.k_h.len() < qkv_len {
            sc.k_h.resize(qkv_len, 0.0_f32);
        }
        if sc.v_h.len() < qkv_len {
            sc.v_h.resize(qkv_len, 0.0_f32);
        }
        if sc.scores.len() < s_len {
            sc.scores.resize(s_len, 0.0_f32);
        }
        if sc.o_h.len() < qkv_len {
            sc.o_h.resize(qkv_len, 0.0_f32);
        }
        let q_h = &mut sc.q_h[..qkv_len];
        let k_h = &mut sc.k_h[..qkv_len];
        let v_h = &mut sc.v_h[..qkv_len];
        let scores = &mut sc.scores[..s_len];
        let o_h = &mut sc.o_h[..qkv_len];
        for t in 0..seq_len {
            let src_off = t * hidden + h * head_dim;
            let dst_off = t * head_dim;
            q_h[dst_off..dst_off + head_dim].copy_from_slice(&q[src_off..src_off + head_dim]);
            k_h[dst_off..dst_off + head_dim].copy_from_slice(&k[src_off..src_off + head_dim]);
            v_h[dst_off..dst_off + head_dim].copy_from_slice(&v[src_off..src_off + head_dim]);
        }
        // SAFETY: `q_h`, `k_h`, and `scores` are sized to `seq_len * head_dim` / `seq_len * seq_len`.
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
            // SAFETY: `row` is a valid mutable slice of length `seq_len`.
            unsafe { softmax_row_inplace_neon(row) };
        }
        // SAFETY: `scores`, `v_h`, and `out_h` are sized to `seq_len * seq_len` / `seq_len * head_dim`.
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

    let run_head = |h: usize| -> bool {
        let _blas_guard = parallel.then(SingleThreadedBlasGuard::enter);
        if let Ok(Some(ok)) = TLS_BI_ATTN.try_with(|cell| {
            cell.try_borrow_mut()
                .ok()
                .map(|mut sc| run_head_with(h, &mut sc))
        }) {
            ok
        } else {
            let mut local = BidirectionalAttnScratch::default();
            run_head_with(h, &mut local)
        }
    };

    if parallel {
        let workers = rayon::current_num_threads().min(n_heads);
        let _blas_guard = SingleThreadedBlasGuard::enter();
        if workers > 1 {
            let all_ok = core::sync::atomic::AtomicBool::new(true);
            if try_spin_parallel_tiles(workers, workers, &|w| {
                let mut h = w;
                while h < n_heads {
                    if !run_head(h) {
                        all_ok.store(false, core::sync::atomic::Ordering::Release);
                    }
                    h += workers;
                }
            }) {
                return all_ok.load(core::sync::atomic::Ordering::Acquire);
            }
        }
        (0..n_heads).into_par_iter().all(run_head)
    } else {
        (0..n_heads).all(run_head)
    }
}

/// Public wrapper for [`deberta_disentangled_attention_prevalidated`] that skips re-scanning
/// prevalidated `q_pos`, `k_pos`, and `rel_pos_buckets` across encoder layers.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn deberta_disentangled_attention_prevalidated(
    out: &mut [f32],
    q_content: &[f32],
    k_content: &[f32],
    v_content: &[f32],
    q_pos: &[f32],
    k_pos: &[f32],
    rel_pos_buckets: &[usize],
    min_b: usize,
    max_b: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        deberta_disentangled_attention_accelerate_inner(
            out,
            q_content,
            k_content,
            v_content,
            q_pos,
            k_pos,
            rel_pos_buckets,
            Some((min_b, max_b)),
            seq_len,
            n_heads,
            head_dim,
            scale,
        )
    }
    #[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
    {
        let _ = (
            out,
            q_content,
            k_content,
            v_content,
            q_pos,
            k_pos,
            rel_pos_buckets,
            min_b,
            max_b,
            seq_len,
            n_heads,
            head_dim,
            scale,
        );
        false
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
    deberta_disentangled_attention_accelerate_inner(
        out,
        q_content,
        k_content,
        v_content,
        q_pos,
        k_pos,
        rel_pos_buckets,
        None,
        seq_len,
        n_heads,
        head_dim,
        scale,
    )
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn deberta_disentangled_attention_accelerate_inner(
    out: &mut [f32],
    q_content: &[f32],
    k_content: &[f32],
    v_content: &[f32],
    q_pos: &[f32],
    k_pos: &[f32],
    rel_pos_buckets: &[usize],
    bucket_bounds: Option<(usize, usize)>,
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
    {
        return false;
    }
    let (min_b, max_b) = if let Some((mn, mx)) = bucket_bounds {
        if mn > mx || mx >= num_buckets {
            return false;
        }
        (mn, mx)
    } else {
        if !is_slice_finite_neon(q_pos) || !is_slice_finite_neon(k_pos) {
            return false;
        }
        let mut mn = num_buckets - 1;
        let mut mx = 0_usize;
        for &b in &rel_pos_buckets[..seq_len * seq_len] {
            if b < mn {
                mn = b;
            }
            if b > mx {
                mx = b;
            }
        }
        (mn, mx)
    };
    thread_local! {
        static TLS_DEBERTA_ATTN: core::cell::RefCell<DebertaAttnScratch> =
            core::cell::RefCell::new(DebertaAttnScratch::default());
    }
    let active_buckets = (max_b - min_b + 1).min(num_buckets);

    let out_ptr = SendPtr(out.as_mut_ptr());
    let parallel = n_heads > 1 && rayon::current_num_threads() > 1;

    let run_head_with = |h: usize, sc: &mut DebertaAttnScratch| -> bool {
        let qkv_len = seq_len * head_dim;
        let pos_len = active_buckets * head_dim;
        let s_len = seq_len * seq_len;
        let rel_len = seq_len * active_buckets;
        if sc.q_h.len() < qkv_len {
            sc.q_h.resize(qkv_len, 0.0_f32);
        }
        if sc.k_h.len() < qkv_len {
            sc.k_h.resize(qkv_len, 0.0_f32);
        }
        if sc.v_h.len() < qkv_len {
            sc.v_h.resize(qkv_len, 0.0_f32);
        }
        if sc.qp_h.len() < pos_len {
            sc.qp_h.resize(pos_len, 0.0_f32);
        }
        if sc.kp_h.len() < pos_len {
            sc.kp_h.resize(pos_len, 0.0_f32);
        }
        if sc.scores.len() < s_len {
            sc.scores.resize(s_len, 0.0_f32);
        }
        if sc.c2p.len() < rel_len {
            sc.c2p.resize(rel_len, 0.0_f32);
        }
        if sc.p2c.len() < rel_len {
            sc.p2c.resize(rel_len, 0.0_f32);
        }
        if sc.o_h.len() < qkv_len {
            sc.o_h.resize(qkv_len, 0.0_f32);
        }
        let q_h = &mut sc.q_h[..qkv_len];
        let k_h = &mut sc.k_h[..qkv_len];
        let v_h = &mut sc.v_h[..qkv_len];
        let qp_h = &mut sc.qp_h[..pos_len];
        let kp_h = &mut sc.kp_h[..pos_len];
        let scores = &mut sc.scores[..s_len];
        let c2p = &mut sc.c2p[..rel_len];
        let p2c = &mut sc.p2c[..rel_len];
        let o_h = &mut sc.o_h[..qkv_len];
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
        for b in 0..active_buckets {
            let src_off = (min_b + b) * hidden + h * head_dim;
            let dst_off = b * head_dim;
            qp_h[dst_off..dst_off + head_dim].copy_from_slice(&q_pos[src_off..src_off + head_dim]);
            kp_h[dst_off..dst_off + head_dim].copy_from_slice(&k_pos[src_off..src_off + head_dim]);
        }
        // Pure-NEON L1-resident transposed-B 4x8 outer-product GEMMs avoid vaddvq and Accelerate overhead.
        // SAFETY: All slices are contiguous, finite, and sized per `seq_len`, `active_buckets`, `head_dim`.
        unsafe {
            neon_gemm_nt_small_k(seq_len, seq_len, head_dim, q_h, k_h, &mut sc.b_kn, scores);
            neon_gemm_nt_small_k(
                seq_len,
                active_buckets,
                head_dim,
                q_h,
                kp_h,
                &mut sc.b_kn,
                c2p,
            );
            neon_gemm_nt_small_k(
                seq_len,
                active_buckets,
                head_dim,
                k_h,
                qp_h,
                &mut sc.b_kn,
                p2c,
            );
        }
        for i in 0..seq_len {
            let row = &mut scores[i * seq_len..(i + 1) * seq_len];
            let c2p_row = &c2p[i * active_buckets..(i + 1) * active_buckets];
            for (j, slot) in row.iter_mut().enumerate() {
                let bij = rel_pos_buckets[i * seq_len + j] - min_b;
                let bji = rel_pos_buckets[j * seq_len + i] - min_b;
                *slot = (*slot + c2p_row[bij] + p2c[j * active_buckets + bji]) * scale;
            }
            // SAFETY: `row` is a valid mutable slice of length `seq_len`.
            unsafe { softmax_row_inplace_neon(row) };
        }
        // SAFETY: All slices are contiguous and sized per `seq_len` and `head_dim`.
        unsafe { neon_gemm_nn_small_n(seq_len, head_dim, seq_len, scores, v_h, o_h) };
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

    let run_head = |h: usize| -> bool {
        if let Ok(Some(ok)) = TLS_DEBERTA_ATTN.try_with(|cell| {
            cell.try_borrow_mut()
                .ok()
                .map(|mut sc| run_head_with(h, &mut sc))
        }) {
            ok
        } else {
            let mut local = DebertaAttnScratch::default();
            run_head_with(h, &mut local)
        }
    };

    if parallel {
        let workers = rayon::current_num_threads().min(n_heads);
        let all_ok = core::sync::atomic::AtomicBool::new(true);
        if workers > 1
            && try_spin_parallel_tiles(workers, n_heads, &|h| {
                if !run_head(h) {
                    all_ok.store(false, core::sync::atomic::Ordering::Release);
                }
            })
        {
            return all_ok.load(core::sync::atomic::Ordering::Acquire);
        }
        (0..n_heads).into_par_iter().all(run_head)
    } else {
        (0..n_heads).all(run_head)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
unsafe fn neon_gemm_nt_small_k(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_nk: &[f32],
    b_kn_scratch: &mut Vec<f32>,
    c: &mut [f32],
) {
    let n_pad = n.next_multiple_of(8);
    let need = k * n_pad;
    if b_kn_scratch.len() < need {
        b_kn_scratch.resize(need, 0.0_f32);
    }
    let b_kn = &mut b_kn_scratch[..need];
    // Transpose B[n, k] -> B_kn[k, n_pad] once so inner loops use contiguous 4x8 outer products.
    for col in 0..n {
        let src = &b_nk[col * k..(col + 1) * k];
        for (p, &val) in src.iter().enumerate() {
            b_kn[p * n_pad + col] = val;
        }
    }
    if n_pad > n {
        for p in 0..k {
            b_kn[p * n_pad + n..p * n_pad + n_pad].fill(0.0_f32);
        }
    }
    // SAFETY: Caller guarantees `a.len() >= m * k`, `c.len() >= m * n`, and `b_kn` holds `k * n_pad`.
    unsafe {
        let a_ptr = a.as_ptr();
        let b_ptr = b_kn.as_ptr();
        let c_ptr = c.as_mut_ptr();
        let mut j0 = 0_usize;
        while j0 < n_pad {
            let mut i = 0_usize;
            while i + 4 <= m {
                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c10 = vdupq_n_f32(0.0);
                let mut c11 = vdupq_n_f32(0.0);
                let mut c20 = vdupq_n_f32(0.0);
                let mut c21 = vdupq_n_f32(0.0);
                let mut c30 = vdupq_n_f32(0.0);
                let mut c31 = vdupq_n_f32(0.0);
                let r0 = a_ptr.add(i * k);
                let r1 = a_ptr.add((i + 1) * k);
                let r2 = a_ptr.add((i + 2) * k);
                let r3 = a_ptr.add((i + 3) * k);
                for p in 0..k {
                    let bp = b_ptr.add(p * n_pad + j0);
                    let b0 = vld1q_f32(bp);
                    let b1 = vld1q_f32(bp.add(4));
                    let a0 = *r0.add(p);
                    let a1 = *r1.add(p);
                    let a2 = *r2.add(p);
                    let a3 = *r3.add(p);
                    c00 = vfmaq_n_f32(c00, b0, a0);
                    c01 = vfmaq_n_f32(c01, b1, a0);
                    c10 = vfmaq_n_f32(c10, b0, a1);
                    c11 = vfmaq_n_f32(c11, b1, a1);
                    c20 = vfmaq_n_f32(c20, b0, a2);
                    c21 = vfmaq_n_f32(c21, b1, a2);
                    c30 = vfmaq_n_f32(c30, b0, a3);
                    c31 = vfmaq_n_f32(c31, b1, a3);
                }
                if j0 + 8 <= n {
                    vst1q_f32(c_ptr.add(i * n + j0), c00);
                    vst1q_f32(c_ptr.add(i * n + j0 + 4), c01);
                    vst1q_f32(c_ptr.add((i + 1) * n + j0), c10);
                    vst1q_f32(c_ptr.add((i + 1) * n + j0 + 4), c11);
                    vst1q_f32(c_ptr.add((i + 2) * n + j0), c20);
                    vst1q_f32(c_ptr.add((i + 2) * n + j0 + 4), c21);
                    vst1q_f32(c_ptr.add((i + 3) * n + j0), c30);
                    vst1q_f32(c_ptr.add((i + 3) * n + j0 + 4), c31);
                } else {
                    let rem = n - j0;
                    let mut tmp = [0.0_f32; 8];
                    for (r, (lo, hi)) in [(c00, c01), (c10, c11), (c20, c21), (c30, c31)]
                        .into_iter()
                        .enumerate()
                    {
                        vst1q_f32(tmp.as_mut_ptr(), lo);
                        vst1q_f32(tmp.as_mut_ptr().add(4), hi);
                        core::ptr::copy_nonoverlapping(
                            tmp.as_ptr(),
                            c_ptr.add((i + r) * n + j0),
                            rem,
                        );
                    }
                }
                i += 4;
            }
            while i < m {
                let mut c0 = vdupq_n_f32(0.0);
                let mut c1 = vdupq_n_f32(0.0);
                let rp = a_ptr.add(i * k);
                for p in 0..k {
                    let bp = b_ptr.add(p * n_pad + j0);
                    let av = *rp.add(p);
                    c0 = vfmaq_n_f32(c0, vld1q_f32(bp), av);
                    c1 = vfmaq_n_f32(c1, vld1q_f32(bp.add(4)), av);
                }
                if j0 + 8 <= n {
                    vst1q_f32(c_ptr.add(i * n + j0), c0);
                    vst1q_f32(c_ptr.add(i * n + j0 + 4), c1);
                } else {
                    let mut tmp = [0.0_f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), c0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), c1);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), c_ptr.add(i * n + j0), n - j0);
                }
                i += 1;
            }
            j0 += 8;
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
#[allow(clippy::many_single_char_names)]
#[allow(clippy::needless_range_loop)]
unsafe fn neon_gemm_nn_small_n(
    m: usize,
    n: usize,
    k: usize,
    a_mk: &[f32],
    b_kn: &[f32],
    c_mn: &mut [f32],
) {
    // SAFETY: Caller guarantees `a_mk.len() >= m * k`, `b_kn.len() >= k * n`, `c_mn.len() >= m * n`.
    unsafe {
        let a_ptr = a_mk.as_ptr();
        let b_ptr = b_kn.as_ptr();
        let c_ptr = c_mn.as_mut_ptr();
        let mut j0 = 0_usize;
        while j0 + 16 <= n {
            let mut i = 0_usize;
            while i + 4 <= m {
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                for p in 0..k {
                    let bp = b_ptr.add(p * n + j0);
                    let bv = [
                        vld1q_f32(bp),
                        vld1q_f32(bp.add(4)),
                        vld1q_f32(bp.add(8)),
                        vld1q_f32(bp.add(12)),
                    ];
                    for r in 0..4 {
                        let av = *a_ptr.add((i + r) * k + p);
                        for col in 0..4 {
                            acc[r][col] = vfmaq_n_f32(acc[r][col], bv[col], av);
                        }
                    }
                }
                for r in 0..4 {
                    let cp = c_ptr.add((i + r) * n + j0);
                    for col in 0..4 {
                        vst1q_f32(cp.add(col * 4), acc[r][col]);
                    }
                }
                i += 4;
            }
            while i < m {
                let mut acc = [vdupq_n_f32(0.0); 4];
                for p in 0..k {
                    let bp = b_ptr.add(p * n + j0);
                    let av = *a_ptr.add(i * k + p);
                    for col in 0..4 {
                        acc[col] = vfmaq_n_f32(acc[col], vld1q_f32(bp.add(col * 4)), av);
                    }
                }
                let cp = c_ptr.add(i * n + j0);
                for col in 0..4 {
                    vst1q_f32(cp.add(col * 4), acc[col]);
                }
                i += 1;
            }
            j0 += 16;
        }
        while j0 + 4 <= n {
            for i in 0..m {
                let mut acc = vdupq_n_f32(0.0);
                for p in 0..k {
                    acc = vfmaq_n_f32(acc, vld1q_f32(b_ptr.add(p * n + j0)), *a_ptr.add(i * k + p));
                }
                vst1q_f32(c_ptr.add(i * n + j0), acc);
            }
            j0 += 4;
        }
        while j0 < n {
            for i in 0..m {
                let mut s = 0.0_f32;
                for p in 0..k {
                    s += *a_ptr.add(i * k + p) * *b_ptr.add(p * n + j0);
                }
                *c_ptr.add(i * n + j0) = s;
            }
            j0 += 1;
        }
    }
}

/// Register-resident single-query GQA head attention kernel on `aarch64` NEON.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_attend_head_neon(
    out_slice: &mut [f32],
    q_slice: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    head_dim: usize,
    kv_row_stride: usize,
    kv_head_offset: usize,
    valid_start: usize,
    valid_end: usize,
    scale: f32,
    scores: &mut [f32],
) {
    // SAFETY: Caller ensures `head_dim` is a multiple of 16 in `16..=256`, `valid_start < valid_end`,
    // and slice bounds hold for `k_cache`, `v_cache`, `q_slice`, `out_slice`, and `scores`.
    unsafe {
        gqa_attend_head_neon_impl(
            out_slice,
            q_slice,
            k_cache,
            v_cache,
            head_dim,
            kv_row_stride,
            kv_head_offset,
            valid_start,
            valid_end,
            scale,
            scores,
        );
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
unsafe fn gqa_attend_head_neon_impl(
    out_slice: &mut [f32],
    q_slice: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    head_dim: usize,
    kv_row_stride: usize,
    kv_head_offset: usize,
    valid_start: usize,
    valid_end: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let active_len = valid_end.saturating_sub(valid_start);
    // SAFETY: Preconditions validated in `attention::gqa_attend_head_into`.
    unsafe {
        let qp = q_slice.as_ptr();
        let kp = k_cache.as_ptr();
        let vp = v_cache.as_ptr();
        let mut idx = 0_usize;
        while idx + 4 <= active_len {
            let s0 = valid_start + idx;
            let k0 = kp.add(s0 * kv_row_stride + kv_head_offset);
            let k1 = k0.add(kv_row_stride);
            let k2 = k1.add(kv_row_stride);
            let k3 = k2.add(kv_row_stride);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut d = 0_usize;
            while d < head_dim {
                let q0 = vld1q_f32(qp.add(d));
                let q1 = vld1q_f32(qp.add(d + 4));
                let q2 = vld1q_f32(qp.add(d + 8));
                let q3 = vld1q_f32(qp.add(d + 12));
                a0 = vfmaq_f32(a0, q0, vld1q_f32(k0.add(d)));
                a0 = vfmaq_f32(a0, q1, vld1q_f32(k0.add(d + 4)));
                a0 = vfmaq_f32(a0, q2, vld1q_f32(k0.add(d + 8)));
                a0 = vfmaq_f32(a0, q3, vld1q_f32(k0.add(d + 12)));
                a1 = vfmaq_f32(a1, q0, vld1q_f32(k1.add(d)));
                a1 = vfmaq_f32(a1, q1, vld1q_f32(k1.add(d + 4)));
                a1 = vfmaq_f32(a1, q2, vld1q_f32(k1.add(d + 8)));
                a1 = vfmaq_f32(a1, q3, vld1q_f32(k1.add(d + 12)));
                a2 = vfmaq_f32(a2, q0, vld1q_f32(k2.add(d)));
                a2 = vfmaq_f32(a2, q1, vld1q_f32(k2.add(d + 4)));
                a2 = vfmaq_f32(a2, q2, vld1q_f32(k2.add(d + 8)));
                a2 = vfmaq_f32(a2, q3, vld1q_f32(k2.add(d + 12)));
                a3 = vfmaq_f32(a3, q0, vld1q_f32(k3.add(d)));
                a3 = vfmaq_f32(a3, q1, vld1q_f32(k3.add(d + 4)));
                a3 = vfmaq_f32(a3, q2, vld1q_f32(k3.add(d + 8)));
                a3 = vfmaq_f32(a3, q3, vld1q_f32(k3.add(d + 12)));
                d += 16;
            }
            scores[idx] = vaddvq_f32(a0) * scale;
            scores[idx + 1] = vaddvq_f32(a1) * scale;
            scores[idx + 2] = vaddvq_f32(a2) * scale;
            scores[idx + 3] = vaddvq_f32(a3) * scale;
            idx += 4;
        }
        while idx < active_len {
            let k0 = kp.add((valid_start + idx) * kv_row_stride + kv_head_offset);
            let mut a0 = vdupq_n_f32(0.0);
            let mut d = 0_usize;
            while d < head_dim {
                a0 = vfmaq_f32(a0, vld1q_f32(qp.add(d)), vld1q_f32(k0.add(d)));
                a0 = vfmaq_f32(a0, vld1q_f32(qp.add(d + 4)), vld1q_f32(k0.add(d + 4)));
                a0 = vfmaq_f32(a0, vld1q_f32(qp.add(d + 8)), vld1q_f32(k0.add(d + 8)));
                a0 = vfmaq_f32(a0, vld1q_f32(qp.add(d + 12)), vld1q_f32(k0.add(d + 12)));
                d += 16;
            }
            scores[idx] = vaddvq_f32(a0) * scale;
            idx += 1;
        }

        softmax_row_inplace_neon(&mut scores[..active_len]);

        let op = out_slice.as_mut_ptr();
        let mut d_base = 0_usize;
        while d_base + 32 <= head_dim {
            let mut o0 = vdupq_n_f32(0.0);
            let mut o1 = vdupq_n_f32(0.0);
            let mut o2 = vdupq_n_f32(0.0);
            let mut o3 = vdupq_n_f32(0.0);
            let mut o4 = vdupq_n_f32(0.0);
            let mut o5 = vdupq_n_f32(0.0);
            let mut o6 = vdupq_n_f32(0.0);
            let mut o7 = vdupq_n_f32(0.0);
            for i in 0..active_len {
                let w = scores[i];
                if w == 0.0_f32 {
                    continue;
                }
                let vr = vp.add((valid_start + i) * kv_row_stride + kv_head_offset + d_base);
                o0 = vfmaq_n_f32(o0, vld1q_f32(vr), w);
                o1 = vfmaq_n_f32(o1, vld1q_f32(vr.add(4)), w);
                o2 = vfmaq_n_f32(o2, vld1q_f32(vr.add(8)), w);
                o3 = vfmaq_n_f32(o3, vld1q_f32(vr.add(12)), w);
                o4 = vfmaq_n_f32(o4, vld1q_f32(vr.add(16)), w);
                o5 = vfmaq_n_f32(o5, vld1q_f32(vr.add(20)), w);
                o6 = vfmaq_n_f32(o6, vld1q_f32(vr.add(24)), w);
                o7 = vfmaq_n_f32(o7, vld1q_f32(vr.add(28)), w);
            }
            vst1q_f32(op.add(d_base), o0);
            vst1q_f32(op.add(d_base + 4), o1);
            vst1q_f32(op.add(d_base + 8), o2);
            vst1q_f32(op.add(d_base + 12), o3);
            vst1q_f32(op.add(d_base + 16), o4);
            vst1q_f32(op.add(d_base + 20), o5);
            vst1q_f32(op.add(d_base + 24), o6);
            vst1q_f32(op.add(d_base + 28), o7);
            d_base += 32;
        }
        if d_base + 16 <= head_dim {
            let mut o0 = vdupq_n_f32(0.0);
            let mut o1 = vdupq_n_f32(0.0);
            let mut o2 = vdupq_n_f32(0.0);
            let mut o3 = vdupq_n_f32(0.0);
            for i in 0..active_len {
                let w = scores[i];
                if w == 0.0_f32 {
                    continue;
                }
                let vr = vp.add((valid_start + i) * kv_row_stride + kv_head_offset + d_base);
                o0 = vfmaq_n_f32(o0, vld1q_f32(vr), w);
                o1 = vfmaq_n_f32(o1, vld1q_f32(vr.add(4)), w);
                o2 = vfmaq_n_f32(o2, vld1q_f32(vr.add(8)), w);
                o3 = vfmaq_n_f32(o3, vld1q_f32(vr.add(12)), w);
            }
            vst1q_f32(op.add(d_base), o0);
            vst1q_f32(op.add(d_base + 4), o1);
            vst1q_f32(op.add(d_base + 8), o2);
            vst1q_f32(op.add(d_base + 12), o3);
        }
    }
}

/// Accelerates multi-token causal GQA prefill on macOS `aarch64` via `Accelerate` `cblas_sgemm`
/// tiled across `(kv_h, q_tile)` (`q_tile = 32` query positions).
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub(crate) fn gqa_causal_prefill_accelerate(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    n_heads_q: usize,
    head_dim: usize,
    total_seq_len: usize,
    kv_row_stride: usize,
    kv_head_range: &core::ops::Range<usize>,
    group_size: usize,
    config: crate::attention::AttentionMaskConfig,
) -> bool {
    const Q_TILE: usize = 32;
    if m < 16 || head_dim < 16 || config.logit_softcap.is_some() || !config.scale.is_finite() {
        return false;
    }
    let num_kv = kv_head_range.len();
    let num_q_tiles = m.div_ceil(Q_TILE);
    let total_tasks = num_kv * num_q_tiles;
    if total_tasks == 0 {
        return false;
    }
    let local_q_heads = num_kv * group_size;
    let q_stride = local_q_heads * head_dim;
    #[allow(clippy::items_after_statements, clippy::struct_field_names)]
    #[derive(Default)]
    struct GqaTileScratch {
        q_buf: Vec<f32>,
        k_buf: Vec<f32>,
        v_buf: Vec<f32>,
        s_buf: Vec<f32>,
        o_buf: Vec<f32>,
    }
    thread_local! {
        static TLS_GQA_TILE: core::cell::RefCell<GqaTileScratch> =
            core::cell::RefCell::new(GqaTileScratch::default());
    }
    let out_addr = out.as_mut_ptr() as usize;
    let ok = core::sync::atomic::AtomicBool::new(true);
    let run_task = |task: usize| {
        if !ok.load(core::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let kv_local = task / num_q_tiles;
        let qt = task % num_q_tiles;
        let kv_h = kv_head_range.start + kv_local;
        let q_start = qt * Q_TILE;
        let q_len = (m - q_start).min(Q_TILE);
        let first_pos = config.start_pos + q_start;
        let last_pos = config.start_pos + q_start + q_len - 1;
        let min_valid = config
            .sliding_window
            .map_or(0, |w| first_pos.saturating_add(1).saturating_sub(w));
        let max_valid_end = (last_pos + 1).min(total_seq_len);
        let k_len = max_valid_end.saturating_sub(min_valid);
        let q_rows = q_len * group_size;
        if k_len == 0 || q_rows == 0 {
            return;
        }
        let run_with = |sc: &mut GqaTileScratch| -> bool {
            let q_sz = q_rows * head_dim;
            let kv_sz = k_len * head_dim;
            let s_sz = q_rows * k_len;
            if sc.q_buf.len() < q_sz {
                sc.q_buf.resize(q_sz, 0.0);
            }
            if sc.k_buf.len() < kv_sz {
                sc.k_buf.resize(kv_sz, 0.0);
            }
            if sc.v_buf.len() < kv_sz {
                sc.v_buf.resize(kv_sz, 0.0);
            }
            if sc.s_buf.len() < s_sz {
                sc.s_buf.resize(s_sz, 0.0);
            }
            if sc.o_buf.len() < q_sz {
                sc.o_buf.resize(q_sz, 0.0);
            }
            let q_buf = &mut sc.q_buf[..q_sz];
            let k_buf = &mut sc.k_buf[..kv_sz];
            let v_buf = &mut sc.v_buf[..kv_sz];
            let s_buf = &mut sc.s_buf[..s_sz];
            let o_buf = &mut sc.o_buf[..q_sz];
            let kv_head_off = kv_h * head_dim;
            for t in 0..q_len {
                let m_idx = q_start + t;
                for g in 0..group_size {
                    let global_qh = kv_h * group_size + g;
                    let src = (m_idx * n_heads_q + global_qh) * head_dim;
                    let dst = (t * group_size + g) * head_dim;
                    q_buf[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                }
            }
            for s in 0..k_len {
                let src = (min_valid + s) * kv_row_stride + kv_head_off;
                let dst = s * head_dim;
                k_buf[dst..dst + head_dim].copy_from_slice(&k_cache[src..src + head_dim]);
                v_buf[dst..dst + head_dim].copy_from_slice(&v_cache[src..src + head_dim]);
            }
            if !is_slice_finite_neon(q_buf)
                || !is_slice_finite_neon(k_buf)
                || !is_slice_finite_neon(v_buf)
            {
                return false;
            }
            // SAFETY: Matrices sized to `q_rows`, `k_len`, `head_dim` and checked finite above.
            if !unsafe {
                sgemm_nt_accelerate_alpha_prevalidated(
                    q_rows,
                    k_len,
                    head_dim,
                    config.scale,
                    q_buf.as_ptr(),
                    head_dim,
                    k_buf.as_ptr(),
                    head_dim,
                    s_buf.as_mut_ptr(),
                    k_len,
                )
            } {
                return false;
            }
            for t in 0..q_len {
                let qpos = config.start_pos + q_start + t;
                let v_end = (qpos + 1).min(total_seq_len);
                let v_start = config
                    .sliding_window
                    .map_or(0, |w| qpos.saturating_add(1).saturating_sub(w));
                let rel_start = v_start.saturating_sub(min_valid);
                let rel_end = v_end.saturating_sub(min_valid);
                for g in 0..group_size {
                    let row_idx = t * group_size + g;
                    let row = &mut s_buf[row_idx * k_len..(row_idx + 1) * k_len];
                    if rel_start > 0 {
                        row[..rel_start].fill(0.0);
                    }
                    if rel_end < k_len {
                        row[rel_end..].fill(0.0);
                    }
                    if rel_end > rel_start {
                        // SAFETY: `row[rel_start..rel_end]` is non-empty and in bounds.
                        unsafe { softmax_row_inplace_neon(&mut row[rel_start..rel_end]) };
                    }
                }
            }
            // SAFETY: Matrices sized to `q_rows`, `head_dim`, `k_len` and finite after softmax.
            if !unsafe {
                sgemm_nn_accelerate_prevalidated(
                    q_rows,
                    head_dim,
                    k_len,
                    1.0,
                    s_buf.as_ptr(),
                    k_len,
                    v_buf.as_ptr(),
                    head_dim,
                    o_buf.as_mut_ptr(),
                    head_dim,
                )
            } {
                return false;
            }
            let local_q_base = kv_local * group_size;
            for t in 0..q_len {
                let m_idx = q_start + t;
                for g in 0..group_size {
                    let src = (t * group_size + g) * head_dim;
                    let dst = m_idx * q_stride + (local_q_base + g) * head_dim;
                    // SAFETY: `(kv_local, q_start + t)` output slices are strictly disjoint.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            o_buf.as_ptr().add(src),
                            (out_addr as *mut f32).add(dst),
                            head_dim,
                        );
                    }
                }
            }
            true
        };
        let res = TLS_GQA_TILE
            .try_with(|cell| cell.try_borrow_mut().ok().map(|mut sc| run_with(&mut sc)))
            .ok()
            .flatten()
            .unwrap_or_else(|| {
                let mut local = GqaTileScratch::default();
                run_with(&mut local)
            });
        if !res {
            ok.store(false, core::sync::atomic::Ordering::Release);
        }
    };
    let parallel = total_tasks > 1 && rayon::current_num_threads() > 1;
    let _blas_guard = parallel.then(SingleThreadedBlasGuard::enter);
    if parallel && try_spin_parallel_tiles(rayon::current_num_threads(), total_tasks, &run_task) {
        return ok.load(core::sync::atomic::Ordering::Acquire);
    }
    for task in 0..total_tasks {
        run_task(task);
    }
    ok.load(core::sync::atomic::Ordering::Acquire)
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
    let _small_blas_guard =
        (m.saturating_mul(n).saturating_mul(k) < 524_288).then(SingleThreadedBlasGuard::enter);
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

/// 4x-unrolled `NEON` `out[i] += alpha * x[i]` (`vfmaq_n_f32`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(crate) fn axpy_f32_neon(out: &mut [f32], x: &[f32], alpha: f32) {
    let len = out.len().min(x.len());
    if len == 0 {
        return;
    }
    // SAFETY: Loop accesses strictly `< len` elements of disjoint `out` and `x`.
    unsafe {
        let po = out.as_mut_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 16 <= len {
            vst1q_f32(
                po.add(i),
                vfmaq_n_f32(vld1q_f32(po.add(i)), vld1q_f32(px.add(i)), alpha),
            );
            vst1q_f32(
                po.add(i + 4),
                vfmaq_n_f32(vld1q_f32(po.add(i + 4)), vld1q_f32(px.add(i + 4)), alpha),
            );
            vst1q_f32(
                po.add(i + 8),
                vfmaq_n_f32(vld1q_f32(po.add(i + 8)), vld1q_f32(px.add(i + 8)), alpha),
            );
            vst1q_f32(
                po.add(i + 12),
                vfmaq_n_f32(vld1q_f32(po.add(i + 12)), vld1q_f32(px.add(i + 12)), alpha),
            );
            i += 16;
        }
        while i + 4 <= len {
            vst1q_f32(
                po.add(i),
                vfmaq_n_f32(vld1q_f32(po.add(i)), vld1q_f32(px.add(i)), alpha),
            );
            i += 4;
        }
        while i < len {
            *po.add(i) += alpha * *px.add(i);
            i += 1;
        }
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
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q8_0_q8_0_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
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
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::too_many_lines)]
unsafe fn dot_q8_0_q8_0_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q8_0_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mut vacc0_a = vdupq_n_f32(0.0);
        let mut vacc0_b = vdupq_n_f32(0.0);
        let mut vacc1_a = vdupq_n_f32(0.0);
        let mut vacc1_b = vdupq_n_f32(0.0);
        let mut vacc2_a = vdupq_n_f32(0.0);
        let mut vacc2_b = vdupq_n_f32(0.0);
        let mut vacc3_a = vdupq_n_f32(0.0);
        let mut vacc3_b = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let n_blks = x_blocks.len();
        let mut blk_idx = 0_usize;
        let mut off = 0_usize;
        while blk_idx + 2 <= n_blks {
            if blk_idx + 4 < n_blks {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #136]",
                    "prfm pldl1keep, [{p1}, #136]",
                    "prfm pldl1keep, [{p2}, #136]",
                    "prfm pldl1keep, [{p3}, #136]",
                    p0 = in(reg) p0.add(off),
                    p1 = in(reg) p1.add(off),
                    p2 = in(reg) p2.add(off),
                    p3 = in(reg) p3.add(off),
                    options(nostack, preserves_flags),
                );
            }
            let xb0 = &x_blocks[blk_idx];
            if xb0.d != 0.0 {
                let x0 = vld1q_s8(xb0.qs.as_ptr());
                let x1 = vld1q_s8(xb0.qs.as_ptr().add(16));
                let w0 = p0.add(off);
                let w1 = p1.add(off);
                let w2 = p2.add(off);
                let w3 = p3.add(off);
                let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb0.d);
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
                vacc0_a = vfmaq_laneq_f32::<0>(vacc0_a, vcvtq_f32_s32(a0), dv);
                vacc1_a = vfmaq_laneq_f32::<1>(vacc1_a, vcvtq_f32_s32(a1), dv);
                vacc2_a = vfmaq_laneq_f32::<2>(vacc2_a, vcvtq_f32_s32(a2), dv);
                vacc3_a = vfmaq_laneq_f32::<3>(vacc3_a, vcvtq_f32_s32(a3), dv);
            }
            let xb1 = &x_blocks[blk_idx + 1];
            let off1 = off + Q8_0_BLOCK_BYTES;
            if xb1.d != 0.0 {
                let x0 = vld1q_s8(xb1.qs.as_ptr());
                let x1 = vld1q_s8(xb1.qs.as_ptr().add(16));
                let w0 = p0.add(off1);
                let w1 = p1.add(off1);
                let w2 = p2.add(off1);
                let w3 = p3.add(off1);
                let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb1.d);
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
                vacc0_b = vfmaq_laneq_f32::<0>(vacc0_b, vcvtq_f32_s32(a0), dv);
                vacc1_b = vfmaq_laneq_f32::<1>(vacc1_b, vcvtq_f32_s32(a1), dv);
                vacc2_b = vfmaq_laneq_f32::<2>(vacc2_b, vcvtq_f32_s32(a2), dv);
                vacc3_b = vfmaq_laneq_f32::<3>(vacc3_b, vcvtq_f32_s32(a3), dv);
            }
            blk_idx += 2;
            off += Q8_0_BLOCK_BYTES * 2;
        }
        let mut vacc0 = vaddq_f32(vacc0_a, vacc0_b);
        let mut vacc1 = vaddq_f32(vacc1_a, vacc1_b);
        let mut vacc2 = vaddq_f32(vacc2_a, vacc2_b);
        let mut vacc3 = vaddq_f32(vacc3_a, vacc3_b);
        if blk_idx < n_blks {
            let xb = &x_blocks[blk_idx];
            if xb.d != 0.0 {
                let x0 = vld1q_s8(xb.qs.as_ptr());
                let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
                let w0 = p0.add(off);
                let w1 = p1.add(off);
                let w2 = p2.add(off);
                let w3 = p3.add(off);
                let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb.d);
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
                vacc0 = vfmaq_laneq_f32::<0>(vacc0, vcvtq_f32_s32(a0), dv);
                vacc1 = vfmaq_laneq_f32::<1>(vacc1, vcvtq_f32_s32(a1), dv);
                vacc2 = vfmaq_laneq_f32::<2>(vacc2, vcvtq_f32_s32(a2), dv);
                vacc3 = vfmaq_laneq_f32::<3>(vacc3, vcvtq_f32_s32(a3), dv);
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
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q4_0_q8_0_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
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
#[target_feature(enable = "neon,dotprod,fp16")]
unsafe fn dot_q4_0_q8_0_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q4_0_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let neg8 = vdupq_n_s8(-8);
        let mut vacc0 = vdupq_n_f32(0.0);
        let mut vacc1 = vdupq_n_f32(0.0);
        let mut vacc2 = vdupq_n_f32(0.0);
        let mut vacc3 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let n_blks = x_blocks.len();
        let mut off = 0_usize;
        for (blk_idx, xb) in x_blocks.iter().enumerate() {
            if blk_idx + 4 < n_blks {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #72]",
                    "prfm pldl1keep, [{p1}, #72]",
                    "prfm pldl1keep, [{p2}, #72]",
                    "prfm pldl1keep, [{p3}, #72]",
                    p0 = in(reg) p0.add(off),
                    p1 = in(reg) p1.add(off),
                    p2 = in(reg) p2.add(off),
                    p3 = in(reg) p3.add(off),
                    options(nostack, preserves_flags),
                );
            }
            if xb.d == 0.0 {
                off += Q4_0_BLOCK_BYTES;
                continue;
            }
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let xbias = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), x0, neg8), x1, neg8);
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);

            let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb.d);

            let q0 = vld1q_u8(w0.add(2));
            let a0 = sdot_i8x16(
                sdot_i8x16(xbias, vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)),
                x1,
            );
            let q1 = vld1q_u8(w1.add(2));
            let a1 = sdot_i8x16(
                sdot_i8x16(xbias, vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                x1,
            );
            let q2 = vld1q_u8(w2.add(2));
            let a2 = sdot_i8x16(
                sdot_i8x16(xbias, vreinterpretq_s8_u8(vandq_u8(q2, mask_lo)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q2)),
                x1,
            );
            let q3 = vld1q_u8(w3.add(2));
            let a3 = sdot_i8x16(
                sdot_i8x16(xbias, vreinterpretq_s8_u8(vandq_u8(q3, mask_lo)), x0),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q3)),
                x1,
            );
            vacc0 = vfmaq_laneq_f32::<0>(vacc0, vcvtq_f32_s32(a0), dv);
            vacc1 = vfmaq_laneq_f32::<1>(vacc1, vcvtq_f32_s32(a1), dv);
            vacc2 = vfmaq_laneq_f32::<2>(vacc2, vcvtq_f32_s32(a2), dv);
            vacc3 = vfmaq_laneq_f32::<3>(vacc3, vcvtq_f32_s32(a3), dv);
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

/// `Q5_0 x Q8_0` 1-row dot using `SDOT` (with `NEON` fallback).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q5_0_q8_0_row_aarch64(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    if probe_aarch64_capabilities().dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q5_0_q8_0_row_sdot(w_blocks, x_blocks) }
    } else {
        let mut acc = 0.0_f32;
        for (wb, xb) in w_blocks.chunks_exact(Q5_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            if xb.d == 0.0 {
                continue;
            }
            let dw = f16_to_f32_finite(u16::from_le_bytes([wb[0], wb[1]]));
            if dw == 0.0 {
                continue;
            }
            let qh = u32::from_le_bytes([wb[2], wb[3], wb[4], wb[5]]);
            let mut w_i8 = [0_i8; 32];
            for j in 0..16 {
                let b = wb[6 + j];
                let xh0 = if ((qh >> j) & 1) != 0 { 16_i8 } else { 0_i8 };
                let xh1 = if ((qh >> (j + 16)) & 1) != 0 {
                    16_i8
                } else {
                    0_i8
                };
                w_i8[j] = (i8::from_ne_bytes([b & 0x0F]) | xh0) - 16;
                w_i8[16 + j] = (i8::from_ne_bytes([b >> 4]) | xh1) - 16;
            }
            acc += i32_to_f32(dot_i8_vector_aarch64(&w_i8, &xb.qs)) * (dw * xb.d);
        }
        acc
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn unpack_q5_0_block_neon(
    wp: *const u8,
    mask_lo: core::arch::aarch64::uint8x16_t,
    mask_bit: core::arch::aarch64::uint8x16_t,
    bit16: core::arch::aarch64::uint8x16_t,
    bias16: int8x16_t,
) -> (int8x16_t, int8x16_t) {
    // SAFETY: Caller guarantees `wp` holds 22 readable bytes (`Q5_0_BLOCK_BYTES`).
    unsafe {
        let qh_lo = vcombine_u8(vdup_n_u8(*wp.add(2)), vdup_n_u8(*wp.add(3)));
        let qh_hi = vcombine_u8(vdup_n_u8(*wp.add(4)), vdup_n_u8(*wp.add(5)));
        let q = vld1q_u8(wp.add(6));
        let hb0 = vandq_u8(vtstq_u8(qh_lo, mask_bit), bit16);
        let hb1 = vandq_u8(vtstq_u8(qh_hi, mask_bit), bit16);
        let w0 = vsubq_s8(
            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, mask_lo), hb0)),
            bias16,
        );
        let w1 = vsubq_s8(
            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q), hb1)),
            bias16,
        );
        (w0, w1)
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q5_0_q8_0_row_sdot(w_blocks: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    const BIT_LANES: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let mut acc = 0.0_f32;
    // SAFETY: Each `wb` holds 22 bytes and `xb.qs` holds 32 bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_bit = vld1q_u8(BIT_LANES.as_ptr());
        let bit16 = vdupq_n_u8(16);
        let bias16 = vdupq_n_s8(16);
        for (wb, xb) in w_blocks.chunks_exact(Q5_0_BLOCK_BYTES).zip(x_blocks.iter()) {
            if xb.d == 0.0 {
                continue;
            }
            let dw = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
            if dw == 0.0 {
                continue;
            }
            let (w0, w1) = unpack_q5_0_block_neon(wb.as_ptr(), mask_lo, mask_bit, bit16, bias16);
            let a = sdot_i8x16(vdupq_n_s32(0), w0, vld1q_s8(xb.qs.as_ptr()));
            let a = sdot_i8x16(a, w1, vld1q_s8(xb.qs.as_ptr().add(16)));
            acc += i32_to_f32(vaddvq_s32(a)) * (dw * xb.d);
        }
    }
    acc
}

/// `Q5_0 x Q8_0` 4-row dot sharing `x_blocks` loads across 4 weight rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q5_0_q8_0_4row_aarch64(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q5_0_q8_0_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
        // SAFETY: `dotprod` confirmed above.
        unsafe { dot_q5_0_q8_0_4row_sdot(r0, r1, r2, r3, x_blocks) }
    } else {
        [
            dot_q5_0_q8_0_row_aarch64(r0, x_blocks),
            dot_q5_0_q8_0_row_aarch64(r1, x_blocks),
            dot_q5_0_q8_0_row_aarch64(r2, x_blocks),
            dot_q5_0_q8_0_row_aarch64(r3, x_blocks),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
unsafe fn dot_q5_0_q8_0_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    const BIT_LANES: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q5_0_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_bit = vld1q_u8(BIT_LANES.as_ptr());
        let bit16 = vdupq_n_u8(16);
        let bias16 = vdupq_n_s8(16);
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
                off += Q5_0_BLOCK_BYTES;
                continue;
            }
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);
            let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb.d);
            let (a00, a01) = unpack_q5_0_block_neon(w0, mask_lo, mask_bit, bit16, bias16);
            let (a10, a11) = unpack_q5_0_block_neon(w1, mask_lo, mask_bit, bit16, bias16);
            let (a20, a21) = unpack_q5_0_block_neon(w2, mask_lo, mask_bit, bit16, bias16);
            let (a30, a31) = unpack_q5_0_block_neon(w3, mask_lo, mask_bit, bit16, bias16);
            let s0 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a00, x0), a01, x1);
            let s1 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a10, x0), a11, x1);
            let s2 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a20, x0), a21, x1);
            let s3 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a30, x0), a31, x1);
            vacc0 = vfmaq_laneq_f32::<0>(vacc0, vcvtq_f32_s32(s0), dv);
            vacc1 = vfmaq_laneq_f32::<1>(vacc1, vcvtq_f32_s32(s1), dv);
            vacc2 = vfmaq_laneq_f32::<2>(vacc2, vcvtq_f32_s32(s2), dv);
            vacc3 = vfmaq_laneq_f32::<3>(vacc3, vcvtq_f32_s32(s3), dv);
            off += Q5_0_BLOCK_BYTES;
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
unsafe fn dot_q5_0_q8_0_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8_0],
) -> [f32; 4] {
    const BIT_LANES: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q5_0_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_bit = vld1q_u8(BIT_LANES.as_ptr());
        let bit16 = vdupq_n_u8(16);
        let bias16 = vdupq_n_s8(16);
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
                off += Q5_0_BLOCK_BYTES;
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

            let (a00, a01) = unpack_q5_0_block_neon(w0, mask_lo, mask_bit, bit16, bias16);
            let (a10, a11) = unpack_q5_0_block_neon(w1, mask_lo, mask_bit, bit16, bias16);
            let (a20, a21) = unpack_q5_0_block_neon(w2, mask_lo, mask_bit, bit16, bias16);
            let (a30, a31) = unpack_q5_0_block_neon(w3, mask_lo, mask_bit, bit16, bias16);

            let s0 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a00, x0), a01, x1);
            let s1 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a10, x0), a11, x1);
            let s2 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a20, x0), a21, x1);
            let s3 = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), a30, x0), a31, x1);

            vacc0 = vfmaq_n_f32(vacc0, vcvtq_f32_s32(s0), d0);
            vacc1 = vfmaq_n_f32(vacc1, vcvtq_f32_s32(s1), d1);
            vacc2 = vfmaq_n_f32(vacc2, vcvtq_f32_s32(s2), d2);
            vacc3 = vfmaq_n_f32(vacc3, vcvtq_f32_s32(s3), d3);
            off += Q5_0_BLOCK_BYTES;
        }
        [
            vaddvq_f32(vacc0),
            vaddvq_f32(vacc1),
            vaddvq_f32(vacc2),
            vaddvq_f32(vacc3),
        ]
    }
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
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q4_k_q8_k_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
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
#[inline]
#[target_feature(enable = "neon")]
unsafe fn hsum4_s32x4(v0: int32x4_t, v1: int32x4_t, v2: int32x4_t, v3: int32x4_t) -> int32x4_t {
    let p01 = vpaddq_s32(v0, v1);
    let p23 = vpaddq_s32(v2, v3);
    vpaddq_s32(p01, p23)
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::similar_names, clippy::too_many_lines)]
unsafe fn dot_q4_k_q8_k_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q4_K_M_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let z_s32 = vdupq_n_s32(0);
        let mut vacc = vdupq_n_f32(0.0);
        let mut off = 0_usize;
        for (blk_idx, xb) in x_blocks.iter().enumerate() {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q4_K_M_BLOCK_BYTES;
                continue;
            }
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);
            if blk_idx + 2 < x_blocks.len() {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}]",
                    "prfm pldl1keep, [{p0}, #128]",
                    "prfm pldl1keep, [{p1}]",
                    "prfm pldl1keep, [{p1}, #128]",
                    "prfm pldl1keep, [{p2}]",
                    "prfm pldl1keep, [{p2}, #128]",
                    "prfm pldl1keep, [{p3}]",
                    "prfm pldl1keep, [{p3}, #128]",
                    p0 = in(reg) w0.add(Q4_K_M_BLOCK_BYTES * 2),
                    p1 = in(reg) w1.add(Q4_K_M_BLOCK_BYTES * 2),
                    p2 = in(reg) w2.add(Q4_K_M_BLOCK_BYTES * 2),
                    p3 = in(reg) w3.add(Q4_K_M_BLOCK_BYTES * 2),
                    options(nostack, preserves_flags),
                );
            }
            let bsums8 = [
                i32::from(xb.bsums[0]) + i32::from(xb.bsums[1]),
                i32::from(xb.bsums[2]) + i32::from(xb.bsums[3]),
                i32::from(xb.bsums[4]) + i32::from(xb.bsums[5]),
                i32::from(xb.bsums[6]) + i32::from(xb.bsums[7]),
                i32::from(xb.bsums[8]) + i32::from(xb.bsums[9]),
                i32::from(xb.bsums[10]) + i32::from(xb.bsums[11]),
                i32::from(xb.bsums[12]) + i32::from(xb.bsums[13]),
                i32::from(xb.bsums[14]) + i32::from(xb.bsums[15]),
            ];
            let (sc0, mn0) = unpack_q4_q5_k_scales_mins_fast(w0.add(4));
            let (sc1, mn1) = unpack_q4_q5_k_scales_mins_fast(w1.add(4));
            let (sc2, mn2) = unpack_q4_q5_k_scales_mins_fast(w2.add(4));
            let (sc3, mn3) = unpack_q4_q5_k_scales_mins_fast(w3.add(4));
            let mut vsum0_a = z_s32;
            let mut vsum0_b = z_s32;
            let mut vsum1_a = z_s32;
            let mut vsum1_b = z_s32;
            let mut vsum2_a = z_s32;
            let mut vsum2_b = z_s32;
            let mut vsum3_a = z_s32;
            let mut vsum3_b = z_s32;
            let mut summ0 = 0_i32;
            let mut summ1 = 0_i32;
            let mut summ2 = 0_i32;
            let mut summ3 = 0_i32;
            macro_rules! q4k_chunk_step {
                ($chunk:expr, $is0:expr, $is1:expr) => {{
                    let q_off = 16 + $chunk * 32;
                    let xp = xb.qs.as_ptr().add($chunk * 64);
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(16));
                    let x2 = vld1q_s8(xp.add(32));
                    let x3 = vld1q_s8(xp.add(48));
                    let bsum_lo = bsums8[$is0];
                    let bsum_hi = bsums8[$is1];

                    macro_rules! accum_q4k_row {
                        ($wp:expr, $sc:expr, $mn:expr, $va:expr, $vb:expr, $summ:expr) => {{
                            let qp = $wp.add(q_off);
                            let ql0 = vld1q_u8(qp);
                            let ql1 = vld1q_u8(qp.add(16));
                            let slo = sdot_i8x16(
                                sdot_i8x16(z_s32, vreinterpretq_s8_u8(vandq_u8(ql0, mask_lo)), x0),
                                vreinterpretq_s8_u8(vandq_u8(ql1, mask_lo)),
                                x1,
                            );
                            let shi = sdot_i8x16(
                                sdot_i8x16(z_s32, vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql0)), x2),
                                vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql1)),
                                x3,
                            );
                            $va = vmlaq_s32($va, slo, vdupq_n_s32(i32::from($sc[$is0])));
                            $vb = vmlaq_s32($vb, shi, vdupq_n_s32(i32::from($sc[$is1])));
                            $summ +=
                                i32::from($mn[$is0]) * bsum_lo + i32::from($mn[$is1]) * bsum_hi;
                        }};
                    }
                    accum_q4k_row!(w0, sc0, mn0, vsum0_a, vsum0_b, summ0);
                    accum_q4k_row!(w1, sc1, mn1, vsum1_a, vsum1_b, summ1);
                    accum_q4k_row!(w2, sc2, mn2, vsum2_a, vsum2_b, summ2);
                    accum_q4k_row!(w3, sc3, mn3, vsum3_a, vsum3_b, summ3);
                }};
            }
            q4k_chunk_step!(0, 0, 1);
            q4k_chunk_step!(1, 2, 3);
            q4k_chunk_step!(2, 4, 5);
            q4k_chunk_step!(3, 6, 7);
            let vsum0 = vaddq_s32(vsum0_a, vsum0_b);
            let vsum1 = vaddq_s32(vsum1_a, vsum1_b);
            let vsum2 = vaddq_s32(vsum2_a, vsum2_b);
            let vsum3 = vaddq_s32(vsum3_a, vsum3_b);
            let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xd);
            let dmv = vmulq_n_f32(
                f16x4_from_ptr_scales(w0.add(2), w1.add(2), w2.add(2), w3.add(2)),
                xd,
            );
            let si_v = hsum4_s32x4(vsum0, vsum1, vsum2, vsum3);
            let summ_arr = [summ0, summ1, summ2, summ3];
            vacc = vfmaq_f32(vacc, dv, vcvtq_f32_s32(si_v));
            vacc = vfmsq_f32(vacc, dmv, vcvtq_f32_s32(vld1q_s32(summ_arr.as_ptr())));
            off += Q4_K_M_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 4];
        vst1q_f32(out.as_mut_ptr(), vacc);
        out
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
            let mut vsumi = [vdupq_n_s32(0); 4];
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
                    vsumi[k] = vmlaq_s32(vsumi[k], slo, vdupq_n_s32(i32::from(sc_r[k][is])));
                    vsumi[k] = vmlaq_s32(vsumi[k], shi, vdupq_n_s32(i32::from(sc_r[k][is + 1])));
                    summ[k] +=
                        i32::from(mn_r[k][is]) * bsum_lo + i32::from(mn_r[k][is + 1]) * bsum_hi;
                }
            }
            for k in 0..4 {
                acc[k] += d_r[k] * i32_to_f32(vaddvq_s32(vsumi[k])) - dm_r[k] * i32_to_f32(summ[k]);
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
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q5_k_q8_k_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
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
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::similar_names, clippy::too_many_lines)]
unsafe fn dot_q5_k_q8_k_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q5_K_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        let z_s32 = vdupq_n_s32(0);
        let mut vacc = vdupq_n_f32(0.0);
        let mut off = 0_usize;
        for (blk_idx, xb) in x_blocks.iter().enumerate() {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q5_K_BLOCK_BYTES;
                continue;
            }
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);
            if blk_idx + 2 < x_blocks.len() {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}]",
                    "prfm pldl1keep, [{p0}, #128]",
                    "prfm pldl1keep, [{p1}]",
                    "prfm pldl1keep, [{p1}, #128]",
                    "prfm pldl1keep, [{p2}]",
                    "prfm pldl1keep, [{p2}, #128]",
                    "prfm pldl1keep, [{p3}]",
                    "prfm pldl1keep, [{p3}, #128]",
                    p0 = in(reg) w0.add(Q5_K_BLOCK_BYTES * 2),
                    p1 = in(reg) w1.add(Q5_K_BLOCK_BYTES * 2),
                    p2 = in(reg) w2.add(Q5_K_BLOCK_BYTES * 2),
                    p3 = in(reg) w3.add(Q5_K_BLOCK_BYTES * 2),
                    options(nostack, preserves_flags),
                );
            }
            let bsums8 = [
                i32::from(xb.bsums[0]) + i32::from(xb.bsums[1]),
                i32::from(xb.bsums[2]) + i32::from(xb.bsums[3]),
                i32::from(xb.bsums[4]) + i32::from(xb.bsums[5]),
                i32::from(xb.bsums[6]) + i32::from(xb.bsums[7]),
                i32::from(xb.bsums[8]) + i32::from(xb.bsums[9]),
                i32::from(xb.bsums[10]) + i32::from(xb.bsums[11]),
                i32::from(xb.bsums[12]) + i32::from(xb.bsums[13]),
                i32::from(xb.bsums[14]) + i32::from(xb.bsums[15]),
            ];
            let (sc0, mn0) = unpack_q4_q5_k_scales_mins_fast(w0.add(4));
            let (sc1, mn1) = unpack_q4_q5_k_scales_mins_fast(w1.add(4));
            let (sc2, mn2) = unpack_q4_q5_k_scales_mins_fast(w2.add(4));
            let (sc3, mn3) = unpack_q4_q5_k_scales_mins_fast(w3.add(4));
            let qh0_0 = vld1q_u8(w0.add(16));
            let qh1_0 = vld1q_u8(w0.add(32));
            let qh0_1 = vld1q_u8(w1.add(16));
            let qh1_1 = vld1q_u8(w1.add(32));
            let qh0_2 = vld1q_u8(w2.add(16));
            let qh1_2 = vld1q_u8(w2.add(32));
            let qh0_3 = vld1q_u8(w3.add(16));
            let qh1_3 = vld1q_u8(w3.add(32));
            let mut vsum0_a = z_s32;
            let mut vsum0_b = z_s32;
            let mut vsum1_a = z_s32;
            let mut vsum1_b = z_s32;
            let mut vsum2_a = z_s32;
            let mut vsum2_b = z_s32;
            let mut vsum3_a = z_s32;
            let mut vsum3_b = z_s32;
            let mut summ0 = 0_i32;
            let mut summ1 = 0_i32;
            let mut summ2 = 0_i32;
            let mut summ3 = 0_i32;
            macro_rules! q5k_chunk_step {
                ($chunk:expr, $is0:expr, $is1:expr) => {{
                    let q_off = 48 + $chunk * 32;
                    let u1 = vdupq_n_u8(1_u8 << ($chunk * 2));
                    let u2 = vdupq_n_u8(2_u8 << ($chunk * 2));
                    let xp = xb.qs.as_ptr().add($chunk * 64);
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(16));
                    let x2 = vld1q_s8(xp.add(32));
                    let x3 = vld1q_s8(xp.add(48));
                    let bsum_lo = bsums8[$is0];
                    let bsum_hi = bsums8[$is1];

                    macro_rules! accum_q5k_row {
                        ($wp:expr, $qh0:expr, $qh1:expr, $sc:expr, $mn:expr, $va:expr, $vb:expr, $summ:expr) => {{
                            let qp = $wp.add(q_off);
                            let ql0 = vld1q_u8(qp);
                            let ql1 = vld1q_u8(qp.add(16));
                            let hb0_lo = vandq_u8(vtstq_u8($qh0, u1), bit16);
                            let hb1_lo = vandq_u8(vtstq_u8($qh1, u1), bit16);
                            let hb0_hi = vandq_u8(vtstq_u8($qh0, u2), bit16);
                            let hb1_hi = vandq_u8(vtstq_u8($qh1, u2), bit16);
                            let w0_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_lo), hb0_lo));
                            let w1_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_lo), hb1_lo));
                            let w0_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), hb0_hi));
                            let w1_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), hb1_hi));
                            let slo = sdot_i8x16(sdot_i8x16(z_s32, w0_lo, x0), w1_lo, x1);
                            let shi = sdot_i8x16(sdot_i8x16(z_s32, w0_hi, x2), w1_hi, x3);
                            $va = vmlaq_s32($va, slo, vdupq_n_s32(i32::from($sc[$is0])));
                            $vb = vmlaq_s32($vb, shi, vdupq_n_s32(i32::from($sc[$is1])));
                            $summ += i32::from($mn[$is0]) * bsum_lo
                                + i32::from($mn[$is1]) * bsum_hi;
                        }};
                    }
                    accum_q5k_row!(w0, qh0_0, qh1_0, sc0, mn0, vsum0_a, vsum0_b, summ0);
                    accum_q5k_row!(w1, qh0_1, qh1_1, sc1, mn1, vsum1_a, vsum1_b, summ1);
                    accum_q5k_row!(w2, qh0_2, qh1_2, sc2, mn2, vsum2_a, vsum2_b, summ2);
                    accum_q5k_row!(w3, qh0_3, qh1_3, sc3, mn3, vsum3_a, vsum3_b, summ3);
                }};
            }
            q5k_chunk_step!(0, 0, 1);
            q5k_chunk_step!(1, 2, 3);
            q5k_chunk_step!(2, 4, 5);
            q5k_chunk_step!(3, 6, 7);
            let vsum0 = vaddq_s32(vsum0_a, vsum0_b);
            let vsum1 = vaddq_s32(vsum1_a, vsum1_b);
            let vsum2 = vaddq_s32(vsum2_a, vsum2_b);
            let vsum3 = vaddq_s32(vsum3_a, vsum3_b);
            let dv = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xd);
            let dmv = vmulq_n_f32(
                f16x4_from_ptr_scales(w0.add(2), w1.add(2), w2.add(2), w3.add(2)),
                xd,
            );
            let si_v = hsum4_s32x4(vsum0, vsum1, vsum2, vsum3);
            let summ_arr = [summ0, summ1, summ2, summ3];
            vacc = vfmaq_f32(vacc, dv, vcvtq_f32_s32(si_v));
            vacc = vfmsq_f32(vacc, dmv, vcvtq_f32_s32(vld1q_s32(summ_arr.as_ptr())));
            off += Q5_K_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 4];
        vst1q_f32(out.as_mut_ptr(), vacc);
        out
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
            let mut vsumi = [vdupq_n_s32(0); 4];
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
                    vsumi[k] = vmlaq_s32(vsumi[k], slo, vdupq_n_s32(i32::from(sc_r[k][is])));
                    vsumi[k] = vmlaq_s32(vsumi[k], shi, vdupq_n_s32(i32::from(sc_r[k][is + 1])));
                    summ[k] +=
                        i32::from(mn_r[k][is]) * bsum_lo + i32::from(mn_r[k][is + 1]) * bsum_hi;
                }
            }
            for k in 0..4 {
                acc[k] += d_r[k] * i32_to_f32(vaddvq_s32(vsumi[k])) - dm_r[k] * i32_to_f32(summ[k]);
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

/// Branchless `u32` unpack of `Q4_K`/`Q5_K` 12-byte packed 6-bit `(scales, mins)`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn unpack_q4_q5_k_scales_mins_fast(s: *const u8) -> ([u8; 8], [u8; 8]) {
    // SAFETY: Caller guarantees `s` points to at least 12 readable bytes.
    let (a, b, c) = unsafe {
        (
            u32::from_le_bytes([*s, *s.add(1), *s.add(2), *s.add(3)]),
            u32::from_le_bytes([*s.add(4), *s.add(5), *s.add(6), *s.add(7)]),
            u32::from_le_bytes([*s.add(8), *s.add(9), *s.add(10), *s.add(11)]),
        )
    };
    let sc_lo = (a & 0x3F3F_3F3F).to_le_bytes();
    let sc_hi = ((c & 0x0F0F_0F0F) | ((a >> 2) & 0x3030_3030)).to_le_bytes();
    let mn_lo = (b & 0x3F3F_3F3F).to_le_bytes();
    let mn_hi = (((c >> 4) & 0x0F0F_0F0F) | ((b >> 2) & 0x3030_3030)).to_le_bytes();
    (
        [
            sc_lo[0], sc_lo[1], sc_lo[2], sc_lo[3], sc_hi[0], sc_hi[1], sc_hi[2], sc_hi[3],
        ],
        [
            mn_lo[0], mn_lo[1], mn_lo[2], mn_lo[3], mn_hi[0], mn_hi[1], mn_hi[2], mn_hi[3],
        ],
    )
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,fp16")]
unsafe fn f16x4_from_ptr_scales(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> float32x4_t {
    // SAFETY: Caller guarantees each pointer has 2 readable bytes and `fp16` is active.
    unsafe {
        let bits = u64::from(u16::from_le_bytes([*p0, *p0.add(1)]))
            | (u64::from(u16::from_le_bytes([*p1, *p1.add(1)])) << 16)
            | (u64::from(u16::from_le_bytes([*p2, *p2.add(1)])) << 32)
            | (u64::from(u16::from_le_bytes([*p3, *p3.add(1)])) << 48);
        f16_to_f32_finite_neon(vcreate_u16(bits))
    }
}

/// `Q8_0 x Q8_0` 8-row dot sharing `x_blocks` loads and batching `f16` scale decoding via `fcvtl`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q8_0_q8_0_8row_aarch64(rows: [&[u8]; 8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q8_0_q8_0_8row_sdot_fp16(rows, x_blocks) }
    } else {
        let lo = dot_q8_0_q8_0_4row_aarch64(rows[0], rows[1], rows[2], rows[3], x_blocks);
        let hi = dot_q8_0_q8_0_4row_aarch64(rows[4], rows[5], rows[6], rows[7], x_blocks);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
unsafe fn dot_q8_0_q8_0_8row_sdot_fp16(rows: [&[u8]; 8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    // SAFETY: Caller passes 8 rows sized to `x_blocks.len() * Q8_0_BLOCK_BYTES`.
    unsafe {
        let mut vacc_lo = vdupq_n_f32(0.0);
        let mut vacc_hi = vdupq_n_f32(0.0);
        let ptrs: [*const u8; 8] = core::array::from_fn(|i| rows[i].as_ptr());
        let mut off = 0_usize;
        for xb in x_blocks {
            if xb.d == 0.0 {
                off += Q8_0_BLOCK_BYTES;
                continue;
            }
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let w0 = ptrs[0].add(off);
            let w1 = ptrs[1].add(off);
            let w2 = ptrs[2].add(off);
            let w3 = ptrs[3].add(off);
            let w4 = ptrs[4].add(off);
            let w5 = ptrs[5].add(off);
            let w6 = ptrs[6].add(off);
            let w7 = ptrs[7].add(off);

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
            let s_lo = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            let d_lo = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb.d);
            vacc_lo = vfmaq_f32(vacc_lo, vcvtq_f32_s32(s_lo), d_lo);

            let a4 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w4.add(2).cast::<i8>()), x0),
                vld1q_s8(w4.add(18).cast::<i8>()),
                x1,
            );
            let a5 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w5.add(2).cast::<i8>()), x0),
                vld1q_s8(w5.add(18).cast::<i8>()),
                x1,
            );
            let a6 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w6.add(2).cast::<i8>()), x0),
                vld1q_s8(w6.add(18).cast::<i8>()),
                x1,
            );
            let a7 = sdot_i8x16(
                sdot_i8x16(vdupq_n_s32(0), vld1q_s8(w7.add(2).cast::<i8>()), x0),
                vld1q_s8(w7.add(18).cast::<i8>()),
                x1,
            );
            let s_hi = vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7));
            let d_hi = vmulq_n_f32(f16x4_from_ptr_scales(w4, w5, w6, w7), xb.d);
            vacc_hi = vfmaq_f32(vacc_hi, vcvtq_f32_s32(s_hi), d_hi);
            off += Q8_0_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 8];
        vst1q_f32(out.as_mut_ptr(), vacc_lo);
        vst1q_f32(out.as_mut_ptr().add(4), vacc_hi);
        out
    }
}

/// `Q4_0 x Q8_0` 8-row dot using unsigned nibble `SDOT` minus `8 * x_sum` and hardware `fcvtl`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_0_q8_0_8row_aarch64(rows: [&[u8]; 8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q4_0_q8_0_8row_sdot_fp16(rows, x_blocks) }
    } else {
        let lo = dot_q4_0_q8_0_4row_aarch64(rows[0], rows[1], rows[2], rows[3], x_blocks);
        let hi = dot_q4_0_q8_0_4row_aarch64(rows[4], rows[5], rows[6], rows[7], x_blocks);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::too_many_lines)]
unsafe fn dot_q4_0_q8_0_8row_sdot_fp16(rows: [&[u8]; 8], x_blocks: &[BlockQ8_0]) -> [f32; 8] {
    // SAFETY: Caller passes 8 rows sized to `x_blocks.len() * Q4_0_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mut vacc_lo = vdupq_n_f32(0.0);
        let mut vacc_hi = vdupq_n_f32(0.0);
        let ptrs: [*const u8; 8] = core::array::from_fn(|i| rows[i].as_ptr());
        let mut off = 0_usize;
        for xb in x_blocks {
            if xb.d == 0.0 {
                off += Q4_0_BLOCK_BYTES;
                continue;
            }
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let v_xsum8 = vdupq_n_s32((i32::from(vaddlvq_s8(x0)) + i32::from(vaddlvq_s8(x1))) << 3);
            let w0 = ptrs[0].add(off);
            let w1 = ptrs[1].add(off);
            let w2 = ptrs[2].add(off);
            let w3 = ptrs[3].add(off);
            let w4 = ptrs[4].add(off);
            let w5 = ptrs[5].add(off);
            let w6 = ptrs[6].add(off);
            let w7 = ptrs[7].add(off);

            let q0 = vld1q_u8(w0.add(2));
            let q1 = vld1q_u8(w1.add(2));
            let q2 = vld1q_u8(w2.add(2));
            let q3 = vld1q_u8(w3.add(2));
            let a0 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q0, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)),
                x1,
            );
            let a1 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q1, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                x1,
            );
            let a2 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q2, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q2)),
                x1,
            );
            let a3 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q3, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q3)),
                x1,
            );
            let s_lo = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), v_xsum8);
            let d_lo = vmulq_n_f32(f16x4_from_ptr_scales(w0, w1, w2, w3), xb.d);
            vacc_lo = vfmaq_f32(vacc_lo, vcvtq_f32_s32(s_lo), d_lo);

            let q4 = vld1q_u8(w4.add(2));
            let q5 = vld1q_u8(w5.add(2));
            let q6 = vld1q_u8(w6.add(2));
            let q7 = vld1q_u8(w7.add(2));
            let a4 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q4, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q4)),
                x1,
            );
            let a5 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q5, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q5)),
                x1,
            );
            let a6 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q6, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q6)),
                x1,
            );
            let a7 = sdot_i8x16(
                sdot_i8x16(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vandq_u8(q7, mask_lo)),
                    x0,
                ),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(q7)),
                x1,
            );
            let s_hi = vsubq_s32(vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7)), v_xsum8);
            let d_hi = vmulq_n_f32(f16x4_from_ptr_scales(w4, w5, w6, w7), xb.d);
            vacc_hi = vfmaq_f32(vacc_hi, vcvtq_f32_s32(s_hi), d_hi);
            off += Q4_0_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 8];
        vst1q_f32(out.as_mut_ptr(), vacc_lo);
        vst1q_f32(out.as_mut_ptr().add(4), vacc_hi);
        out
    }
}

/// `Q4_K_M x Q8_K` 8-row shared-activation `SDOT` dot with branchless scale unpack and `fcvtl`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q4_k_q8_k_8row_aarch64(rows: [&[u8]; 8], x_blocks: &[BlockQ8K]) -> [f32; 8] {
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q4_k_q8_k_8row_sdot_fp16(rows, x_blocks) }
    } else {
        let lo = dot_q4_k_q8_k_4row_aarch64(rows[0], rows[1], rows[2], rows[3], x_blocks);
        let hi = dot_q4_k_q8_k_4row_aarch64(rows[4], rows[5], rows[6], rows[7], x_blocks);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::similar_names)]
unsafe fn dot_q4_k_q8_k_8row_sdot_fp16(rows: [&[u8]; 8], x_blocks: &[BlockQ8K]) -> [f32; 8] {
    // SAFETY: Caller passes 8 rows sized to `x_blocks.len() * Q4_K_M_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mut vacc_lo = vdupq_n_f32(0.0);
        let mut vacc_hi = vdupq_n_f32(0.0);
        let ptrs: [*const u8; 8] = core::array::from_fn(|i| rows[i].as_ptr());
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q4_K_M_BLOCK_BYTES;
                continue;
            }
            let w: [*const u8; 8] = core::array::from_fn(|k| ptrs[k].add(off));
            let mut sc_r = [[0_u8; 8]; 8];
            let mut mn_r = [[0_u8; 8]; 8];
            for k in 0..8 {
                let (sc, mn) = unpack_q4_q5_k_scales_mins_fast(w[k].add(4));
                sc_r[k] = sc;
                mn_r[k] = mn;
            }
            let mut vsumi = [vdupq_n_s32(0); 8];
            let mut summ = [0_i32; 8];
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
                for k in 0..8 {
                    let qp = w[k].add(16 + chunk * 32);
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
                    vsumi[k] = vmlaq_s32(vsumi[k], slo, vdupq_n_s32(i32::from(sc_r[k][is])));
                    vsumi[k] = vmlaq_s32(vsumi[k], shi, vdupq_n_s32(i32::from(sc_r[k][is + 1])));
                    summ[k] +=
                        i32::from(mn_r[k][is]) * bsum_lo + i32::from(mn_r[k][is + 1]) * bsum_hi;
                }
            }
            let d_lo = vmulq_n_f32(f16x4_from_ptr_scales(w[0], w[1], w[2], w[3]), xd);
            let dm_lo = vmulq_n_f32(
                f16x4_from_ptr_scales(w[0].add(2), w[1].add(2), w[2].add(2), w[3].add(2)),
                xd,
            );
            let si_lo = vpaddq_s32(
                vpaddq_s32(vsumi[0], vsumi[1]),
                vpaddq_s32(vsumi[2], vsumi[3]),
            );
            vacc_lo = vfmaq_f32(vacc_lo, d_lo, vcvtq_f32_s32(si_lo));
            vacc_lo = vfmsq_f32(vacc_lo, dm_lo, vcvtq_f32_s32(vld1q_s32(summ.as_ptr())));

            let d_hi = vmulq_n_f32(f16x4_from_ptr_scales(w[4], w[5], w[6], w[7]), xd);
            let dm_hi = vmulq_n_f32(
                f16x4_from_ptr_scales(w[4].add(2), w[5].add(2), w[6].add(2), w[7].add(2)),
                xd,
            );
            let si_hi = vpaddq_s32(
                vpaddq_s32(vsumi[4], vsumi[5]),
                vpaddq_s32(vsumi[6], vsumi[7]),
            );
            vacc_hi = vfmaq_f32(vacc_hi, d_hi, vcvtq_f32_s32(si_hi));
            vacc_hi = vfmsq_f32(
                vacc_hi,
                dm_hi,
                vcvtq_f32_s32(vld1q_s32(summ.as_ptr().add(4))),
            );
            off += Q4_K_M_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 8];
        vst1q_f32(out.as_mut_ptr(), vacc_lo);
        vst1q_f32(out.as_mut_ptr().add(4), vacc_hi);
        out
    }
}

/// `Q5_K x Q8_K` 8-row shared-activation `SDOT` dot with branchless scale unpack and `fcvtl`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q5_k_q8_k_8row_aarch64(rows: [&[u8]; 8], x_blocks: &[BlockQ8K]) -> [f32; 8] {
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q5_k_q8_k_8row_sdot_fp16(rows, x_blocks) }
    } else {
        let lo = dot_q5_k_q8_k_4row_aarch64(rows[0], rows[1], rows[2], rows[3], x_blocks);
        let hi = dot_q5_k_q8_k_4row_aarch64(rows[4], rows[5], rows[6], rows[7], x_blocks);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::similar_names)]
unsafe fn dot_q5_k_q8_k_8row_sdot_fp16(rows: [&[u8]; 8], x_blocks: &[BlockQ8K]) -> [f32; 8] {
    // SAFETY: Caller passes 8 rows sized to `x_blocks.len() * Q5_K_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        let mut vacc_lo = vdupq_n_f32(0.0);
        let mut vacc_hi = vdupq_n_f32(0.0);
        let ptrs: [*const u8; 8] = core::array::from_fn(|i| rows[i].as_ptr());
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q5_K_BLOCK_BYTES;
                continue;
            }
            let w: [*const u8; 8] = core::array::from_fn(|k| ptrs[k].add(off));
            let mut sc_r = [[0_u8; 8]; 8];
            let mut mn_r = [[0_u8; 8]; 8];
            let mut qh0_r = [vdupq_n_u8(0); 8];
            let mut qh1_r = [vdupq_n_u8(0); 8];
            for k in 0..8 {
                let (sc, mn) = unpack_q4_q5_k_scales_mins_fast(w[k].add(4));
                sc_r[k] = sc;
                mn_r[k] = mn;
                qh0_r[k] = vld1q_u8(w[k].add(16));
                qh1_r[k] = vld1q_u8(w[k].add(32));
            }
            let mut vsumi = [vdupq_n_s32(0); 8];
            let mut summ = [0_i32; 8];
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
                for k in 0..8 {
                    let qp = w[k].add(48 + chunk * 32);
                    let ql0 = vld1q_u8(qp);
                    let ql1 = vld1q_u8(qp.add(16));
                    let w0_lo = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql0, mask_lo),
                        vandq_u8(vtstq_u8(qh0_r[k], u1), bit16),
                    ));
                    let w1_lo = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql1, mask_lo),
                        vandq_u8(vtstq_u8(qh1_r[k], u1), bit16),
                    ));
                    let w0_hi = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql0),
                        vandq_u8(vtstq_u8(qh0_r[k], u2), bit16),
                    ));
                    let w1_hi = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql1),
                        vandq_u8(vtstq_u8(qh1_r[k], u2), bit16),
                    ));
                    let slo = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w0_lo, x0), w1_lo, x1);
                    let shi = sdot_i8x16(sdot_i8x16(vdupq_n_s32(0), w0_hi, x2), w1_hi, x3);
                    vsumi[k] = vmlaq_s32(vsumi[k], slo, vdupq_n_s32(i32::from(sc_r[k][is])));
                    vsumi[k] = vmlaq_s32(vsumi[k], shi, vdupq_n_s32(i32::from(sc_r[k][is + 1])));
                    summ[k] +=
                        i32::from(mn_r[k][is]) * bsum_lo + i32::from(mn_r[k][is + 1]) * bsum_hi;
                }
            }
            let d_lo = vmulq_n_f32(f16x4_from_ptr_scales(w[0], w[1], w[2], w[3]), xd);
            let dm_lo = vmulq_n_f32(
                f16x4_from_ptr_scales(w[0].add(2), w[1].add(2), w[2].add(2), w[3].add(2)),
                xd,
            );
            let si_lo = vpaddq_s32(
                vpaddq_s32(vsumi[0], vsumi[1]),
                vpaddq_s32(vsumi[2], vsumi[3]),
            );
            vacc_lo = vfmaq_f32(vacc_lo, d_lo, vcvtq_f32_s32(si_lo));
            vacc_lo = vfmsq_f32(vacc_lo, dm_lo, vcvtq_f32_s32(vld1q_s32(summ.as_ptr())));

            let d_hi = vmulq_n_f32(f16x4_from_ptr_scales(w[4], w[5], w[6], w[7]), xd);
            let dm_hi = vmulq_n_f32(
                f16x4_from_ptr_scales(w[4].add(2), w[5].add(2), w[6].add(2), w[7].add(2)),
                xd,
            );
            let si_hi = vpaddq_s32(
                vpaddq_s32(vsumi[4], vsumi[5]),
                vpaddq_s32(vsumi[6], vsumi[7]),
            );
            vacc_hi = vfmaq_f32(vacc_hi, d_hi, vcvtq_f32_s32(si_hi));
            vacc_hi = vfmsq_f32(
                vacc_hi,
                dm_hi,
                vcvtq_f32_s32(vld1q_s32(summ.as_ptr().add(4))),
            );
            off += Q5_K_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 8];
        vst1q_f32(out.as_mut_ptr(), vacc_lo);
        vst1q_f32(out.as_mut_ptr().add(4), vacc_hi);
        out
    }
}

/// `Q6_K x Q8_K` 8-row unsigned-6-bit `SDOT` dot subtracting `32 * sc * bsum` once per sub-block.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_q6_k_q8_k_8row_aarch64(rows: [&[u8]; 8], x_blocks: &[BlockQ8K]) -> [f32; 8] {
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q6_k_q8_k_8row_sdot_fp16(rows, x_blocks) }
    } else {
        let lo = dot_q6_k_q8_k_4row_aarch64(rows[0], rows[1], rows[2], rows[3], x_blocks);
        let hi = dot_q6_k_q8_k_4row_aarch64(rows[4], rows[5], rows[6], rows[7], x_blocks);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::similar_names, clippy::too_many_lines)]
unsafe fn dot_q6_k_q8_k_8row_sdot_fp16(rows: [&[u8]; 8], x_blocks: &[BlockQ8K]) -> [f32; 8] {
    // SAFETY: Caller passes 8 rows sized to `x_blocks.len() * Q6_K_BLOCK_BYTES`.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_2 = vdupq_n_u8(0x03);
        let mut vacc_lo = vdupq_n_f32(0.0);
        let mut vacc_hi = vdupq_n_f32(0.0);
        let ptrs: [*const u8; 8] = core::array::from_fn(|i| rows[i].as_ptr());
        let mut off = 0_usize;
        for xb in x_blocks {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q6_K_BLOCK_BYTES;
                continue;
            }
            let w: [*const u8; 8] = core::array::from_fn(|k| ptrs[k].add(off));
            let mut vsumi = [vdupq_n_s32(0); 8];
            let mut sbias = [0_i32; 8];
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
                    let b_idx = (n + l_base) / 16;
                    let bs0 = i32::from(xb.bsums[b_idx]);
                    let bs1 = i32::from(xb.bsums[b_idx + 2]);
                    let bs2 = i32::from(xb.bsums[b_idx + 4]);
                    let bs3 = i32::from(xb.bsums[b_idx + 6]);
                    for k in 0..8 {
                        let p = w[k];
                        let sc = p.add(192 + sc_base + is);
                        let sc1 = i32::from(i8::from_ne_bytes([*sc]));
                        let sc2 = i32::from(i8::from_ne_bytes([*sc.add(2)]));
                        let sc3 = i32::from(i8::from_ne_bytes([*sc.add(4)]));
                        let sc4 = i32::from(i8::from_ne_bytes([*sc.add(6)]));
                        let b_lo = vld1q_u8(p.add(q_lo_off + l_base));
                        let b_hi = vld1q_u8(p.add(q_lo_off + l_base + 32));
                        let hb = vld1q_u8(p.add(128 + q_hi_off + l_base));
                        let q1 = vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(b_lo, mask_lo),
                            vshlq_n_u8::<4>(vandq_u8(hb, mask_2)),
                        ));
                        let q2 = vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(b_hi, mask_lo),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb), mask_2)),
                        ));
                        let q3 = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(b_lo),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb), mask_2)),
                        ));
                        let q4 = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(b_hi),
                            vshlq_n_u8::<4>(vshrq_n_u8::<6>(hb)),
                        ));
                        let mut vk = vmlaq_s32(
                            vsumi[k],
                            sdot_i8x16(vdupq_n_s32(0), q1, x0),
                            vdupq_n_s32(sc1),
                        );
                        vk = vmlaq_s32(vk, sdot_i8x16(vdupq_n_s32(0), q2, x1), vdupq_n_s32(sc2));
                        vk = vmlaq_s32(vk, sdot_i8x16(vdupq_n_s32(0), q3, x2), vdupq_n_s32(sc3));
                        vsumi[k] =
                            vmlaq_s32(vk, sdot_i8x16(vdupq_n_s32(0), q4, x3), vdupq_n_s32(sc4));
                        sbias[k] += sc1 * bs0 + sc2 * bs1 + sc3 * bs2 + sc4 * bs3;
                    }
                }
            }
            let d_lo = vmulq_n_f32(
                f16x4_from_ptr_scales(w[0].add(208), w[1].add(208), w[2].add(208), w[3].add(208)),
                xd,
            );
            let si_lo = vsubq_s32(
                vpaddq_s32(
                    vpaddq_s32(vsumi[0], vsumi[1]),
                    vpaddq_s32(vsumi[2], vsumi[3]),
                ),
                vshlq_n_s32::<5>(vld1q_s32(sbias.as_ptr())),
            );
            vacc_lo = vfmaq_f32(vacc_lo, d_lo, vcvtq_f32_s32(si_lo));

            let d_hi = vmulq_n_f32(
                f16x4_from_ptr_scales(w[4].add(208), w[5].add(208), w[6].add(208), w[7].add(208)),
                xd,
            );
            let si_hi = vsubq_s32(
                vpaddq_s32(
                    vpaddq_s32(vsumi[4], vsumi[5]),
                    vpaddq_s32(vsumi[6], vsumi[7]),
                ),
                vshlq_n_s32::<5>(vld1q_s32(sbias.as_ptr().add(4))),
            );
            vacc_hi = vfmaq_f32(vacc_hi, d_hi, vcvtq_f32_s32(si_hi));
            off += Q6_K_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 8];
        vst1q_f32(out.as_mut_ptr(), vacc_lo);
        vst1q_f32(out.as_mut_ptr().add(4), vacc_hi);
        out
    }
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
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_q6_k_q8_k_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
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
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::too_many_lines)]
unsafe fn dot_q6_k_q8_k_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    // SAFETY: Caller passes rows sized to `x_blocks.len() * Q6_K_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_2 = vdupq_n_u8(0x03);
        let z_s32 = vdupq_n_s32(0);
        let mut vacc = vdupq_n_f32(0.0);
        let mut off = 0_usize;
        for (blk_idx, xb) in x_blocks.iter().enumerate() {
            let xd = xb.d;
            if xd == 0.0 {
                off += Q6_K_BLOCK_BYTES;
                continue;
            }
            let w0 = p0.add(off);
            let w1 = p1.add(off);
            let w2 = p2.add(off);
            let w3 = p3.add(off);
            if blk_idx + 2 < x_blocks.len() {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}]",
                    "prfm pldl1keep, [{p0}, #128]",
                    "prfm pldl1keep, [{p1}]",
                    "prfm pldl1keep, [{p1}, #128]",
                    "prfm pldl1keep, [{p2}]",
                    "prfm pldl1keep, [{p2}, #128]",
                    "prfm pldl1keep, [{p3}]",
                    "prfm pldl1keep, [{p3}, #128]",
                    p0 = in(reg) w0.add(Q6_K_BLOCK_BYTES * 2),
                    p1 = in(reg) w1.add(Q6_K_BLOCK_BYTES * 2),
                    p2 = in(reg) w2.add(Q6_K_BLOCK_BYTES * 2),
                    p3 = in(reg) w3.add(Q6_K_BLOCK_BYTES * 2),
                    options(nostack, preserves_flags),
                );
            }
            let mut vsum0_a = z_s32;
            let mut vsum0_b = z_s32;
            let mut vsum1_a = z_s32;
            let mut vsum1_b = z_s32;
            let mut vsum2_a = z_s32;
            let mut vsum2_b = z_s32;
            let mut vsum3_a = z_s32;
            let mut vsum3_b = z_s32;
            let mut summ0 = 0_i32;
            let mut summ1 = 0_i32;
            let mut summ2 = 0_i32;
            let mut summ3 = 0_i32;
            for half_idx in 0..2 {
                let n = half_idx * 128;
                let q_lo_off = half_idx * 64;
                let q_hi_off = half_idx * 32;
                let sc_base = half_idx * 8;
                for is in 0..2 {
                    let l_base = is * 16;
                    let b0 = half_idx * 8 + is;
                    let bs0 = i32::from(xb.bsums[b0]);
                    let bs1 = i32::from(xb.bsums[b0 + 2]);
                    let bs2 = i32::from(xb.bsums[b0 + 4]);
                    let bs3 = i32::from(xb.bsums[b0 + 6]);
                    let xp = xb.qs.as_ptr().add(n + l_base);
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(32));
                    let x2 = vld1q_s8(xp.add(64));
                    let x3 = vld1q_s8(xp.add(96));

                    macro_rules! accum_q6k_row {
                        ($wp:expr, $va:expr, $vb:expr, $summ:expr) => {{
                            let sc = $wp.add(192 + sc_base + is);
                            let sc1 = i32::from(i8::from_ne_bytes([*sc]));
                            let sc2 = i32::from(i8::from_ne_bytes([*sc.add(2)]));
                            let sc3 = i32::from(i8::from_ne_bytes([*sc.add(4)]));
                            let sc4 = i32::from(i8::from_ne_bytes([*sc.add(6)]));
                            let b_lo = vld1q_u8($wp.add(q_lo_off + l_base));
                            let b_hi = vld1q_u8($wp.add(q_lo_off + l_base + 32));
                            let hb = vld1q_u8($wp.add(128 + q_hi_off + l_base));
                            let q1 = vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(b_lo, mask_lo),
                                vshlq_n_u8::<4>(vandq_u8(hb, mask_2)),
                            ));
                            let q2 = vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(b_hi, mask_lo),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb), mask_2)),
                            ));
                            let q3 = vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(b_lo),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb), mask_2)),
                            ));
                            let q4 = vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(b_hi),
                                vshlq_n_u8::<4>(vshrq_n_u8::<6>(hb)),
                            ));
                            let s1 = sdot_i8x16(z_s32, q1, x0);
                            let s2 = sdot_i8x16(z_s32, q2, x1);
                            let s3 = sdot_i8x16(z_s32, q3, x2);
                            let s4 = sdot_i8x16(z_s32, q4, x3);
                            let va0 = vmlaq_s32($va, s1, vdupq_n_s32(sc1));
                            let vb0 = vmlaq_s32($vb, s2, vdupq_n_s32(sc2));
                            $va = vmlaq_s32(va0, s3, vdupq_n_s32(sc3));
                            $vb = vmlaq_s32(vb0, s4, vdupq_n_s32(sc4));
                            $summ += sc1 * bs0 + sc2 * bs1 + sc3 * bs2 + sc4 * bs3;
                        }};
                    }
                    accum_q6k_row!(w0, vsum0_a, vsum0_b, summ0);
                    accum_q6k_row!(w1, vsum1_a, vsum1_b, summ1);
                    accum_q6k_row!(w2, vsum2_a, vsum2_b, summ2);
                    accum_q6k_row!(w3, vsum3_a, vsum3_b, summ3);
                }
            }
            let vsum0 = vaddq_s32(vsum0_a, vsum0_b);
            let vsum1 = vaddq_s32(vsum1_a, vsum1_b);
            let vsum2 = vaddq_s32(vsum2_a, vsum2_b);
            let vsum3 = vaddq_s32(vsum3_a, vsum3_b);
            let dv = vmulq_n_f32(
                f16x4_from_ptr_scales(w0.add(208), w1.add(208), w2.add(208), w3.add(208)),
                xd,
            );
            let summ_arr = [summ0, summ1, summ2, summ3];
            let si_v = vsubq_s32(
                hsum4_s32x4(vsum0, vsum1, vsum2, vsum3),
                vshlq_n_s32::<5>(vld1q_s32(summ_arr.as_ptr())),
            );
            vacc = vfmaq_f32(vacc, dv, vcvtq_f32_s32(si_v));
            off += Q6_K_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 4];
        vst1q_f32(out.as_mut_ptr(), vacc);
        out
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
            let mut vsumi = [vdupq_n_s32(0); 4];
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
                        let s1 = sdot_i8x16(vdupq_n_s32(0), q1, x0);
                        let s2 = sdot_i8x16(vdupq_n_s32(0), q2, x1);
                        let s3 = sdot_i8x16(vdupq_n_s32(0), q3, x2);
                        let s4 = sdot_i8x16(vdupq_n_s32(0), q4, x3);
                        let mut vk = vmlaq_s32(vsumi[k], s1, vdupq_n_s32(sc1));
                        vk = vmlaq_s32(vk, s2, vdupq_n_s32(sc2));
                        vk = vmlaq_s32(vk, s3, vdupq_n_s32(sc3));
                        vsumi[k] = vmlaq_s32(vk, s4, vdupq_n_s32(sc4));
                    }
                }
            }
            for k in 0..4 {
                acc[k] += d_r[k] * i32_to_f32(vaddvq_s32(vsumi[k]));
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
    let caps = probe_aarch64_capabilities();
    if caps.dotprod && caps.fp16 {
        // SAFETY: `dotprod` and `fp16` confirmed above.
        unsafe { dot_tq2_0_q8_k_4row_sdot_fp16(r0, r1, r2, r3, x_blocks) }
    } else if caps.dotprod {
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
#[target_feature(enable = "neon,dotprod,fp16")]
#[allow(clippy::too_many_lines)]
unsafe fn dot_tq2_0_q8_k_4row_sdot_fp16(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    // SAFETY: Caller passes rows sized to `x_blocks.len() * TQ2_0_BLOCK_BYTES` and `fp16` is active.
    unsafe {
        let mask2 = vdupq_n_u8(0x03);
        let mut vacc = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let n_blks = x_blocks.len();
        let mut off = 0_usize;
        for (blk_idx, xb) in x_blocks.iter().enumerate() {
            if blk_idx + 3 < n_blks {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #198]",
                    "prfm pldl1keep, [{p1}, #198]",
                    "prfm pldl1keep, [{p2}, #198]",
                    "prfm pldl1keep, [{p3}, #198]",
                    p0 = in(reg) p0.add(off),
                    p1 = in(reg) p1.add(off),
                    p2 = in(reg) p2.add(off),
                    p3 = in(reg) p3.add(off),
                    options(nostack, preserves_flags),
                );
            }
            let xd = xb.d;
            if xd == 0.0 {
                off += TQ2_0_BLOCK_BYTES;
                continue;
            }
            let x_sum: i32 = xb.bsums.iter().map(|&b| i32::from(b)).sum();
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
                    a0 = sdot_i8x16(a0, vreinterpretq_s8_u8(vandq_u8(q0, mask2)), x0);
                    a0 = sdot_i8x16(
                        a0,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q0), mask2)),
                        x1,
                    );
                    a0 = sdot_i8x16(
                        a0,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q0), mask2)),
                        x2,
                    );
                    a0 = sdot_i8x16(a0, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q0)), x3);
                    let q1 = vld1q_u8(w1p.add(jh));
                    a1 = sdot_i8x16(a1, vreinterpretq_s8_u8(vandq_u8(q1, mask2)), x0);
                    a1 = sdot_i8x16(
                        a1,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q1), mask2)),
                        x1,
                    );
                    a1 = sdot_i8x16(
                        a1,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q1), mask2)),
                        x2,
                    );
                    a1 = sdot_i8x16(a1, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q1)), x3);
                    let q2 = vld1q_u8(w2p.add(jh));
                    a2 = sdot_i8x16(a2, vreinterpretq_s8_u8(vandq_u8(q2, mask2)), x0);
                    a2 = sdot_i8x16(
                        a2,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q2), mask2)),
                        x1,
                    );
                    a2 = sdot_i8x16(
                        a2,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q2), mask2)),
                        x2,
                    );
                    a2 = sdot_i8x16(a2, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q2)), x3);
                    let q3 = vld1q_u8(w3p.add(jh));
                    a3 = sdot_i8x16(a3, vreinterpretq_s8_u8(vandq_u8(q3, mask2)), x0);
                    a3 = sdot_i8x16(
                        a3,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q3), mask2)),
                        x1,
                    );
                    a3 = sdot_i8x16(
                        a3,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q3), mask2)),
                        x2,
                    );
                    a3 = sdot_i8x16(a3, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q3)), x3);
                }
            }
            let si_v = vsubq_s32(hsum4_s32x4(a0, a1, a2, a3), vdupq_n_s32(x_sum));
            let dv = vmulq_n_f32(
                f16x4_from_ptr_scales(w0p.add(64), w1p.add(64), w2p.add(64), w3p.add(64)),
                xd,
            );
            vacc = vfmaq_f32(vacc, dv, vcvtq_f32_s32(si_v));
            off += TQ2_0_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 4];
        vst1q_f32(out.as_mut_ptr(), vacc);
        out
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
        let mut vacc = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let n_blks = x_blocks.len();
        let mut off = 0_usize;
        for (blk_idx, xb) in x_blocks.iter().enumerate() {
            if blk_idx + 3 < n_blks {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #198]",
                    "prfm pldl1keep, [{p1}, #198]",
                    "prfm pldl1keep, [{p2}, #198]",
                    "prfm pldl1keep, [{p3}, #198]",
                    p0 = in(reg) p0.add(off),
                    p1 = in(reg) p1.add(off),
                    p2 = in(reg) p2.add(off),
                    p3 = in(reg) p3.add(off),
                    options(nostack, preserves_flags),
                );
            }
            let xd = xb.d;
            if xd == 0.0 {
                off += TQ2_0_BLOCK_BYTES;
                continue;
            }
            let x_sum: i32 = xb.bsums.iter().map(|&b| i32::from(b)).sum();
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
                    a0 = sdot_i8x16(a0, vreinterpretq_s8_u8(vandq_u8(q0, mask2)), x0);
                    a0 = sdot_i8x16(
                        a0,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q0), mask2)),
                        x1,
                    );
                    a0 = sdot_i8x16(
                        a0,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q0), mask2)),
                        x2,
                    );
                    a0 = sdot_i8x16(a0, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q0)), x3);
                    let q1 = vld1q_u8(w1p.add(jh));
                    a1 = sdot_i8x16(a1, vreinterpretq_s8_u8(vandq_u8(q1, mask2)), x0);
                    a1 = sdot_i8x16(
                        a1,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q1), mask2)),
                        x1,
                    );
                    a1 = sdot_i8x16(
                        a1,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q1), mask2)),
                        x2,
                    );
                    a1 = sdot_i8x16(a1, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q1)), x3);
                    let q2 = vld1q_u8(w2p.add(jh));
                    a2 = sdot_i8x16(a2, vreinterpretq_s8_u8(vandq_u8(q2, mask2)), x0);
                    a2 = sdot_i8x16(
                        a2,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q2), mask2)),
                        x1,
                    );
                    a2 = sdot_i8x16(
                        a2,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q2), mask2)),
                        x2,
                    );
                    a2 = sdot_i8x16(a2, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q2)), x3);
                    let q3 = vld1q_u8(w3p.add(jh));
                    a3 = sdot_i8x16(a3, vreinterpretq_s8_u8(vandq_u8(q3, mask2)), x0);
                    a3 = sdot_i8x16(
                        a3,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q3), mask2)),
                        x1,
                    );
                    a3 = sdot_i8x16(
                        a3,
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q3), mask2)),
                        x2,
                    );
                    a3 = sdot_i8x16(a3, vreinterpretq_s8_u8(vshrq_n_u8::<6>(q3)), x3);
                }
            }
            let si_v = vsubq_s32(hsum4_s32x4(a0, a1, a2, a3), vdupq_n_s32(x_sum));
            let dv = vld1q_f32(
                [
                    f16_to_f32_finite_fast(u16::from_le_bytes([*w0p.add(64), *w0p.add(65)])) * xd,
                    f16_to_f32_finite_fast(u16::from_le_bytes([*w1p.add(64), *w1p.add(65)])) * xd,
                    f16_to_f32_finite_fast(u16::from_le_bytes([*w2p.add(64), *w2p.add(65)])) * xd,
                    f16_to_f32_finite_fast(u16::from_le_bytes([*w3p.add(64), *w3p.add(65)])) * xd,
                ]
                .as_ptr(),
            );
            vacc = vfmaq_f32(vacc, dv, vcvtq_f32_s32(si_v));
            off += TQ2_0_BLOCK_BYTES;
        }
        let mut out = [0.0_f32; 4];
        vst1q_f32(out.as_mut_ptr(), vacc);
        out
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
        let mut a0_lo = vdupq_n_f32(0.0);
        let mut a0_hi = vdupq_n_f32(0.0);
        let mut a1_lo = vdupq_n_f32(0.0);
        let mut a1_hi = vdupq_n_f32(0.0);
        let mut a2_lo = vdupq_n_f32(0.0);
        let mut a2_hi = vdupq_n_f32(0.0);
        let mut a3_lo = vdupq_n_f32(0.0);
        let mut a3_hi = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            if i + 128 <= cols {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #256]",
                    "prfm pldl1keep, [{p1}, #256]",
                    "prfm pldl1keep, [{p2}, #256]",
                    "prfm pldl1keep, [{p3}, #256]",
                    p0 = in(reg) p0.add(i * 2),
                    p1 = in(reg) p1.add(i * 2),
                    p2 = in(reg) p2.add(i * 2),
                    p3 = in(reg) p3.add(i * 2),
                    options(nostack, preserves_flags),
                );
            }
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let h0 = vreinterpretq_u16_u8(vld1q_u8(p0.add(i * 2)));
            a0_lo = vfmaq_f32(a0_lo, f16_to_f32_finite_neon(vget_low_u16(h0)), xlo);
            a0_hi = vfmaq_f32(a0_hi, f16_to_f32_finite_neon(vget_high_u16(h0)), xhi);
            let h1 = vreinterpretq_u16_u8(vld1q_u8(p1.add(i * 2)));
            a1_lo = vfmaq_f32(a1_lo, f16_to_f32_finite_neon(vget_low_u16(h1)), xlo);
            a1_hi = vfmaq_f32(a1_hi, f16_to_f32_finite_neon(vget_high_u16(h1)), xhi);
            let h2 = vreinterpretq_u16_u8(vld1q_u8(p2.add(i * 2)));
            a2_lo = vfmaq_f32(a2_lo, f16_to_f32_finite_neon(vget_low_u16(h2)), xlo);
            a2_hi = vfmaq_f32(a2_hi, f16_to_f32_finite_neon(vget_high_u16(h2)), xhi);
            let h3 = vreinterpretq_u16_u8(vld1q_u8(p3.add(i * 2)));
            a3_lo = vfmaq_f32(a3_lo, f16_to_f32_finite_neon(vget_low_u16(h3)), xlo);
            a3_hi = vfmaq_f32(a3_hi, f16_to_f32_finite_neon(vget_high_u16(h3)), xhi);
            i += 8;
        }
        let mut a0 = vaddq_f32(a0_lo, a0_hi);
        let mut a1 = vaddq_f32(a1_lo, a1_hi);
        let mut a2 = vaddq_f32(a2_lo, a2_hi);
        let mut a3 = vaddq_f32(a3_lo, a3_hi);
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

/// 8-row `NEON` `F16` dot product sharing `x` vector loads across eight rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_f16_8row_neon(rows: [&[u8]; 8], x: &[f32]) -> [f32; 8] {
    let cols = x.len();
    if cols == 0 {
        return [0.0; 8];
    }
    if probe_aarch64_capabilities().fp16 {
        // SAFETY: `fp16` confirmed above.
        unsafe { dot_f16_8row_fp16(rows, x, cols) }
    } else {
        let lo = dot_f16_4row_neon(rows[0], rows[1], rows[2], rows[3], x);
        let hi = dot_f16_4row_neon(rows[4], rows[5], rows[6], rows[7], x);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_f16_8row_fp16(rows: [&[u8]; 8], x: &[f32], cols: usize) -> [f32; 8] {
    // SAFETY: Caller passes 8 rows sized to `cols * 2` bytes and `x` with `cols` floats.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); 8];
        let ptrs: [*const u8; 8] = core::array::from_fn(|k| rows[k].as_ptr());
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            if i + 128 <= cols {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #256]",
                    "prfm pldl1keep, [{p1}, #256]",
                    "prfm pldl1keep, [{p2}, #256]",
                    "prfm pldl1keep, [{p3}, #256]",
                    "prfm pldl1keep, [{p4}, #256]",
                    "prfm pldl1keep, [{p5}, #256]",
                    "prfm pldl1keep, [{p6}, #256]",
                    "prfm pldl1keep, [{p7}, #256]",
                    p0 = in(reg) ptrs[0].add(i * 2),
                    p1 = in(reg) ptrs[1].add(i * 2),
                    p2 = in(reg) ptrs[2].add(i * 2),
                    p3 = in(reg) ptrs[3].add(i * 2),
                    p4 = in(reg) ptrs[4].add(i * 2),
                    p5 = in(reg) ptrs[5].add(i * 2),
                    p6 = in(reg) ptrs[6].add(i * 2),
                    p7 = in(reg) ptrs[7].add(i * 2),
                    options(nostack, preserves_flags),
                );
            }
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let byte_off = i * 2;
            for k in 0..8 {
                let h = vreinterpretq_u16_u8(vld1q_u8(ptrs[k].add(byte_off)));
                acc[k] = vfmaq_f32(acc[k], f16_to_f32_finite_neon(vget_low_u16(h)), xlo);
                acc[k] = vfmaq_f32(acc[k], f16_to_f32_finite_neon(vget_high_u16(h)), xhi);
            }
            i += 8;
        }
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            let byte_off = i * 2;
            for k in 0..8 {
                let h4 = vreinterpret_u16_u8(vld1_u8(ptrs[k].add(byte_off)));
                acc[k] = vfmaq_f32(acc[k], f16_to_f32_finite_neon(h4), xv);
            }
            i += 4;
        }
        let mut out: [f32; 8] = core::array::from_fn(|k| vaddvq_f32(acc[k]));
        while i < cols {
            let xv = *px.add(i);
            let o = i * 2;
            for k in 0..8 {
                out[k] += f16_to_f32_finite_fast(u16::from_le_bytes([
                    *ptrs[k].add(o),
                    *ptrs[k].add(o + 1),
                ])) * xv;
            }
            i += 1;
        }
        out
    }
}

/// 8-row `NEON` `BF16` dot product sharing `x` loads with hoisted finite masking.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_bf16_8row_neon(rows: [&[u8]; 8], x: &[f32]) -> [f32; 8] {
    let cols = x.len();
    if cols == 0 {
        return [0.0; 8];
    }
    // SAFETY: Caller passes 8 rows sized to `cols * 2` bytes and `x` with `cols` floats.
    unsafe {
        let v_7f80 = vdupq_n_u16(0x7F80);
        let mut acc = [vdupq_n_f32(0.0); 8];
        let ptrs: [*const u8; 8] = core::array::from_fn(|k| rows[k].as_ptr());
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            if i + 128 <= cols {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #256]",
                    "prfm pldl1keep, [{p1}, #256]",
                    "prfm pldl1keep, [{p2}, #256]",
                    "prfm pldl1keep, [{p3}, #256]",
                    "prfm pldl1keep, [{p4}, #256]",
                    "prfm pldl1keep, [{p5}, #256]",
                    "prfm pldl1keep, [{p6}, #256]",
                    "prfm pldl1keep, [{p7}, #256]",
                    p0 = in(reg) ptrs[0].add(i * 2),
                    p1 = in(reg) ptrs[1].add(i * 2),
                    p2 = in(reg) ptrs[2].add(i * 2),
                    p3 = in(reg) ptrs[3].add(i * 2),
                    p4 = in(reg) ptrs[4].add(i * 2),
                    p5 = in(reg) ptrs[5].add(i * 2),
                    p6 = in(reg) ptrs[6].add(i * 2),
                    p7 = in(reg) ptrs[7].add(i * 2),
                    options(nostack, preserves_flags),
                );
            }
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let byte_off = i * 2;
            for k in 0..8 {
                let h = vreinterpretq_u16_u8(vld1q_u8(ptrs[k].add(byte_off)));
                let hc = vbicq_u16(h, vceqq_u16(vandq_u16(h, v_7f80), v_7f80));
                let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(hc)));
                let w1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(hc)));
                acc[k] = vfmaq_f32(acc[k], w0, xlo);
                acc[k] = vfmaq_f32(acc[k], w1, xhi);
            }
            i += 8;
        }
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            let byte_off = i * 2;
            for k in 0..8 {
                let h4 = vreinterpret_u16_u8(vld1_u8(ptrs[k].add(byte_off)));
                let h8 = vcombine_u16(h4, h4);
                let hc = vget_low_u16(vbicq_u16(h8, vceqq_u16(vandq_u16(h8, v_7f80), v_7f80)));
                let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(hc));
                acc[k] = vfmaq_f32(acc[k], w0, xv);
            }
            i += 4;
        }
        let mut out: [f32; 8] = core::array::from_fn(|k| vaddvq_f32(acc[k]));
        while i < cols {
            let xv = *px.add(i);
            let o = i * 2;
            for k in 0..8 {
                out[k] +=
                    bf16_to_f32_finite(u16::from_le_bytes([*ptrs[k].add(o), *ptrs[k].add(o + 1)]))
                        * xv;
            }
            i += 1;
        }
        out
    }
}

/// 4-row `NEON` `BF16` dot product sharing `x` vector loads across four rows.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn dot_bf16_4row_neon(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    if cols == 0 {
        return [0.0; 4];
    }
    // SAFETY: Caller passes rows sized to `cols * 2` bytes and `x` with `cols` floats.
    unsafe {
        let v_7f80 = vdupq_n_u16(0x7F80);
        let mut a0_lo = vdupq_n_f32(0.0);
        let mut a0_hi = vdupq_n_f32(0.0);
        let mut a1_lo = vdupq_n_f32(0.0);
        let mut a1_hi = vdupq_n_f32(0.0);
        let mut a2_lo = vdupq_n_f32(0.0);
        let mut a2_hi = vdupq_n_f32(0.0);
        let mut a3_lo = vdupq_n_f32(0.0);
        let mut a3_hi = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            if i + 128 <= cols {
                core::arch::asm!(
                    "prfm pldl1keep, [{p0}, #256]",
                    "prfm pldl1keep, [{p1}, #256]",
                    "prfm pldl1keep, [{p2}, #256]",
                    "prfm pldl1keep, [{p3}, #256]",
                    p0 = in(reg) p0.add(i * 2),
                    p1 = in(reg) p1.add(i * 2),
                    p2 = in(reg) p2.add(i * 2),
                    p3 = in(reg) p3.add(i * 2),
                    options(nostack, preserves_flags),
                );
            }
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let h0 = vreinterpretq_u16_u8(vld1q_u8(p0.add(i * 2)));
            let h0c = vbicq_u16(h0, vceqq_u16(vandq_u16(h0, v_7f80), v_7f80));
            a0_lo = vfmaq_f32(
                a0_lo,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h0c))),
                xlo,
            );
            a0_hi = vfmaq_f32(
                a0_hi,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h0c))),
                xhi,
            );
            let h1 = vreinterpretq_u16_u8(vld1q_u8(p1.add(i * 2)));
            let h1c = vbicq_u16(h1, vceqq_u16(vandq_u16(h1, v_7f80), v_7f80));
            a1_lo = vfmaq_f32(
                a1_lo,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h1c))),
                xlo,
            );
            a1_hi = vfmaq_f32(
                a1_hi,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h1c))),
                xhi,
            );
            let h2 = vreinterpretq_u16_u8(vld1q_u8(p2.add(i * 2)));
            let h2c = vbicq_u16(h2, vceqq_u16(vandq_u16(h2, v_7f80), v_7f80));
            a2_lo = vfmaq_f32(
                a2_lo,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h2c))),
                xlo,
            );
            a2_hi = vfmaq_f32(
                a2_hi,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h2c))),
                xhi,
            );
            let h3 = vreinterpretq_u16_u8(vld1q_u8(p3.add(i * 2)));
            let h3c = vbicq_u16(h3, vceqq_u16(vandq_u16(h3, v_7f80), v_7f80));
            a3_lo = vfmaq_f32(
                a3_lo,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h3c))),
                xlo,
            );
            a3_hi = vfmaq_f32(
                a3_hi,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h3c))),
                xhi,
            );
            i += 8;
        }
        let mut a0 = vaddq_f32(a0_lo, a0_hi);
        let mut a1 = vaddq_f32(a1_lo, a1_hi);
        let mut a2 = vaddq_f32(a2_lo, a2_hi);
        let mut a3 = vaddq_f32(a3_lo, a3_hi);
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            let h0 = vcombine_u16(
                vreinterpret_u16_u8(vld1_u8(p0.add(i * 2))),
                vreinterpret_u16_u8(vld1_u8(p1.add(i * 2))),
            );
            let h0c = vbicq_u16(h0, vceqq_u16(vandq_u16(h0, v_7f80), v_7f80));
            let h1 = vcombine_u16(
                vreinterpret_u16_u8(vld1_u8(p2.add(i * 2))),
                vreinterpret_u16_u8(vld1_u8(p3.add(i * 2))),
            );
            let h1c = vbicq_u16(h1, vceqq_u16(vandq_u16(h1, v_7f80), v_7f80));
            a0 = vfmaq_f32(
                a0,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h0c))),
                xv,
            );
            a1 = vfmaq_f32(
                a1,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h0c))),
                xv,
            );
            a2 = vfmaq_f32(
                a2,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h1c))),
                xv,
            );
            a3 = vfmaq_f32(
                a3,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(h1c))),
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

/// Converts finite `f32` activations to raw IEEE `BF16` bits (`0x0000` for non-finite lanes).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn f32_to_bf16_bits_row(x: &[f32], dst_u16: &mut [u16]) {
    let n = x.len().min(dst_u16.len());
    if probe_aarch64_capabilities().bf16 && n >= 8 {
        #[target_feature(enable = "neon,bf16")]
        #[allow(clippy::many_single_char_names)]
        unsafe fn inner(x: &[f32], dst: &mut [u16], n: usize) {
            let fmax = vdupq_n_f32(f32::MAX);
            let zero = vdupq_n_f32(0.0);
            let px = x.as_ptr();
            let pd = dst.as_mut_ptr();
            let mut i = 0_usize;
            while i + 8 <= n {
                // SAFETY: `i + 8 <= n <= x.len(), dst.len()`.
                unsafe {
                    let a = vld1q_f32(px.add(i));
                    let b = vld1q_f32(px.add(i + 4));
                    let ac = vbslq_f32(vcleq_f32(vabsq_f32(a), fmax), a, zero);
                    let bc = vbslq_f32(vcleq_f32(vabsq_f32(b), fmax), b, zero);
                    let out: uint16x8_t;
                    core::arch::asm!(
                        "bfcvtn {out:v}.4h, {a:v}.4s",
                        "bfcvtn2 {out:v}.8h, {b:v}.4s",
                        a = in(vreg) ac,
                        b = in(vreg) bc,
                        out = lateout(vreg) out,
                        options(nomem, nostack, pure),
                    );
                    core::arch::aarch64::vst1q_u16(pd.add(i), out);
                }
                i += 8;
            }
            while i < n {
                let v = x[i];
                dst[i] = if v.is_finite() {
                    let bits = v.to_bits();
                    let r = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
                    u16::try_from((bits.wrapping_add(r)) >> 16).unwrap_or(0)
                } else {
                    0
                };
                i += 1;
            }
        }
        // SAFETY: `probe_aarch64_capabilities().bf16` verified above.
        unsafe { inner(x, dst_u16, n) };
        return;
    }
    for i in 0..n {
        let v = x[i];
        dst_u16[i] = if v.is_finite() {
            let bits = v.to_bits();
            let r = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
            u16::try_from((bits.wrapping_add(r)) >> 16).unwrap_or(0)
        } else {
            0
        };
    }
}

/// Evaluates 4 raw `BF16` rows against pre-converted `BF16` activation bits via `FEAT_BF16` `bfdot`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn dot_bf16_4row_preconverted(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_bf16: &[u16],
) -> [f32; 4] {
    let cols = x_bf16.len();
    if cols == 0 {
        return [0.0; 4];
    }
    #[target_feature(enable = "neon,bf16")]
    #[allow(clippy::items_after_statements, clippy::too_many_lines)]
    unsafe fn inner(r0: &[u8], r1: &[u8], r2: &[u8], r3: &[u8], x_bf16: &[u16]) -> [f32; 4] {
        let cols = x_bf16.len();
        let v_7f80 = vdupq_n_u16(0x7F80);
        let mut a0_0 = vdupq_n_f32(0.0);
        let mut a0_1 = vdupq_n_f32(0.0);
        let mut a1_0 = vdupq_n_f32(0.0);
        let mut a1_1 = vdupq_n_f32(0.0);
        let mut a2_0 = vdupq_n_f32(0.0);
        let mut a2_1 = vdupq_n_f32(0.0);
        let mut a3_0 = vdupq_n_f32(0.0);
        let mut a3_1 = vdupq_n_f32(0.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let px = x_bf16.as_ptr();
        let mut i = 0_usize;
        macro_rules! bfdot16 {
            ($p:expr, $idx:expr, $xv0:expr, $xv1:expr, $acc0:expr, $acc1:expr) => {{
                let h0 = vreinterpretq_u16_u8(vld1q_u8($p.add($idx * 2)));
                let h1 = vreinterpretq_u16_u8(vld1q_u8($p.add($idx * 2 + 16)));
                let c0 = vbicq_u16(h0, vceqq_u16(vandq_u16(h0, v_7f80), v_7f80));
                let c1 = vbicq_u16(h1, vceqq_u16(vandq_u16(h1, v_7f80), v_7f80));
                core::arch::asm!(
                    "bfdot {a0:v}.4s, {w0:v}.8h, {x0:v}.8h",
                    "bfdot {a1:v}.4s, {w1:v}.8h, {x1:v}.8h",
                    a0 = inout(vreg) $acc0,
                    a1 = inout(vreg) $acc1,
                    w0 = in(vreg) c0,
                    w1 = in(vreg) c1,
                    x0 = in(vreg) $xv0,
                    x1 = in(vreg) $xv1,
                    options(nomem, nostack, pure),
                );
            }};
        }
        while i + 32 <= cols {
            // SAFETY: Caller passes rows sized to `cols * 2` bytes and `x_bf16` with `cols` elements.
            unsafe {
                if i + 128 < cols {
                    core::arch::asm!(
                        "prfm pldl1keep, [{p0}, #256]",
                        "prfm pldl1keep, [{p1}, #256]",
                        "prfm pldl1keep, [{p2}, #256]",
                        "prfm pldl1keep, [{p3}, #256]",
                        p0 = in(reg) p0.add(i * 2),
                        p1 = in(reg) p1.add(i * 2),
                        p2 = in(reg) p2.add(i * 2),
                        p3 = in(reg) p3.add(i * 2),
                        options(nostack, preserves_flags),
                    );
                }
                let x0 = core::arch::aarch64::vld1q_u16(px.add(i));
                let x1 = core::arch::aarch64::vld1q_u16(px.add(i + 8));
                let x2 = core::arch::aarch64::vld1q_u16(px.add(i + 16));
                let x3 = core::arch::aarch64::vld1q_u16(px.add(i + 24));
                bfdot16!(p0, i, x0, x1, a0_0, a0_1);
                bfdot16!(p1, i, x0, x1, a1_0, a1_1);
                bfdot16!(p2, i, x0, x1, a2_0, a2_1);
                bfdot16!(p3, i, x0, x1, a3_0, a3_1);
                bfdot16!(p0, i + 16, x2, x3, a0_0, a0_1);
                bfdot16!(p1, i + 16, x2, x3, a1_0, a1_1);
                bfdot16!(p2, i + 16, x2, x3, a2_0, a2_1);
                bfdot16!(p3, i + 16, x2, x3, a3_0, a3_1);
            }
            i += 32;
        }
        while i + 16 <= cols {
            // SAFETY: Caller passes rows sized to `cols * 2` bytes and `x_bf16` with `cols` elements.
            unsafe {
                let x0 = core::arch::aarch64::vld1q_u16(px.add(i));
                let x1 = core::arch::aarch64::vld1q_u16(px.add(i + 8));
                bfdot16!(p0, i, x0, x1, a0_0, a0_1);
                bfdot16!(p1, i, x0, x1, a1_0, a1_1);
                bfdot16!(p2, i, x0, x1, a2_0, a2_1);
                bfdot16!(p3, i, x0, x1, a3_0, a3_1);
            }
            i += 16;
        }
        let mut a0 = vaddq_f32(a0_0, a0_1);
        let mut a1 = vaddq_f32(a1_0, a1_1);
        let mut a2 = vaddq_f32(a2_0, a2_1);
        let mut a3 = vaddq_f32(a3_0, a3_1);
        while i + 8 <= cols {
            // SAFETY: `i + 8 <= cols`.
            unsafe {
                let x0 = core::arch::aarch64::vld1q_u16(px.add(i));
                macro_rules! bfdot8 {
                    ($p:expr, $acc:expr) => {{
                        let h0 = vreinterpretq_u16_u8(vld1q_u8($p.add(i * 2)));
                        let c0 = vbicq_u16(h0, vceqq_u16(vandq_u16(h0, v_7f80), v_7f80));
                        core::arch::asm!(
                            "bfdot {a:v}.4s, {w:v}.8h, {x:v}.8h",
                            a = inout(vreg) $acc,
                            w = in(vreg) c0,
                            x = in(vreg) x0,
                            options(nomem, nostack, pure),
                        );
                    }};
                }
                bfdot8!(p0, a0);
                bfdot8!(p1, a1);
                bfdot8!(p2, a2);
                bfdot8!(p3, a3);
            }
            i += 8;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < cols {
            let xv = bf16_to_f32_finite(x_bf16[i]);
            let o = i * 2;
            // SAFETY: `o + 1 < cols * 2`.
            unsafe {
                out[0] += bf16_to_f32_finite(u16::from_le_bytes([*p0.add(o), *p0.add(o + 1)])) * xv;
                out[1] += bf16_to_f32_finite(u16::from_le_bytes([*p1.add(o), *p1.add(o + 1)])) * xv;
                out[2] += bf16_to_f32_finite(u16::from_le_bytes([*p2.add(o), *p2.add(o + 1)])) * xv;
                out[3] += bf16_to_f32_finite(u16::from_le_bytes([*p3.add(o), *p3.add(o + 1)])) * xv;
            }
            i += 1;
        }
        out
    }
    // SAFETY: Caller only dispatches when `probe_aarch64_capabilities().bf16` is `true`.
    unsafe { inner(r0, r1, r2, r3, x_bf16) }
}

/// Evaluates 1 raw `BF16` row against pre-converted `BF16` activation bits via `FEAT_BF16` `bfdot`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[must_use]
pub fn dot_bf16_row_preconverted(r0: &[u8], x_bf16: &[u16]) -> f32 {
    dot_bf16_4row_preconverted(r0, r0, r0, r0, x_bf16)[0]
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

/// Dequantizes a `Q5_0` row into finite-clamped `out`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub fn dequantize_q5_0_row_neon(raw: &[u8], out: &mut [f32]) {
    const BIT_LANES: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `raw` has `(out.len() / 32) * 22` bytes.
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_bit = vld1q_u8(BIT_LANES.as_ptr());
        let bit16 = vdupq_n_u8(16);
        let bias16 = vdupq_n_s8(16);
        for (wb, dst) in raw
            .chunks_exact(Q5_0_BLOCK_BYTES)
            .zip(out.chunks_exact_mut(32))
        {
            let d = f16_to_f32_finite_fast(u16::from_le_bytes([wb[0], wb[1]]));
            if d == 0.0 {
                dst.fill(0.0);
                continue;
            }
            let sv = vdupq_n_f32(d);
            let wp = wb.as_ptr();
            let qh_lo = vcombine_u8(vdup_n_u8(*wp.add(2)), vdup_n_u8(*wp.add(3)));
            let qh_hi = vcombine_u8(vdup_n_u8(*wp.add(4)), vdup_n_u8(*wp.add(5)));
            let q = vld1q_u8(wp.add(6));
            let hb0 = vandq_u8(vtstq_u8(qh_lo, mask_bit), bit16);
            let hb1 = vandq_u8(vtstq_u8(qh_hi, mask_bit), bit16);
            let w0 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q, mask_lo), hb0)),
                bias16,
            );
            let w1 = vsubq_s8(
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q), hb1)),
                bias16,
            );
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
                let r0 = 2 * ib;
                let r1 = r0 + 1;
                let r0_lo = vreinterpretq_s32_s64(vzip1q_s64(
                    vreinterpretq_s64_s32(acc_row[0]),
                    vreinterpretq_s64_s32(acc_row[1]),
                ));
                let r0_hi = vreinterpretq_s32_s64(vzip1q_s64(
                    vreinterpretq_s64_s32(acc_row[2]),
                    vreinterpretq_s64_s32(acc_row[3]),
                ));
                let x_sc0 = *x_scales.add(b32 * TILE_M + r0);
                f_lo[r0] = vfmaq_f32(f_lo[r0], vmulq_n_f32(vcvtq_f32_s32(r0_lo), x_sc0), ws_lo);
                f_hi[r0] = vfmaq_f32(f_hi[r0], vmulq_n_f32(vcvtq_f32_s32(r0_hi), x_sc0), ws_hi);
                if has_mins {
                    let vsm0 =
                        vdupq_n_f32(*x_sums.add((if cps == 2 { b32 } else { sg }) * TILE_M + r0));
                    f_lo[r0] = vfmsq_f32(f_lo[r0], vsm0, wm_lo);
                    f_hi[r0] = vfmsq_f32(f_hi[r0], vsm0, wm_hi);
                }
                if r1 < m_bound {
                    let r1_lo = vreinterpretq_s32_s64(vzip2q_s64(
                        vreinterpretq_s64_s32(acc_row[0]),
                        vreinterpretq_s64_s32(acc_row[1]),
                    ));
                    let r1_hi = vreinterpretq_s32_s64(vzip2q_s64(
                        vreinterpretq_s64_s32(acc_row[2]),
                        vreinterpretq_s64_s32(acc_row[3]),
                    ));
                    let x_sc1 = *x_scales.add(b32 * TILE_M + r1);
                    f_lo[r1] = vfmaq_f32(f_lo[r1], vmulq_n_f32(vcvtq_f32_s32(r1_lo), x_sc1), ws_lo);
                    f_hi[r1] = vfmaq_f32(f_hi[r1], vmulq_n_f32(vcvtq_f32_s32(r1_hi), x_sc1), ws_hi);
                    if has_mins {
                        let vsm1 = vdupq_n_f32(
                            *x_sums.add((if cps == 2 { b32 } else { sg }) * TILE_M + r1),
                        );
                        f_lo[r1] = vfmsq_f32(f_lo[r1], vsm1, wm_lo);
                        f_hi[r1] = vfmsq_f32(f_hi[r1], vsm1, wm_hi);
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

// ============================================================================
// Direct Per-Core FEAT_I8MM (SMMLA) 8x8 Batched Quantized GEMM (M >= 4)
// ============================================================================

/// Pre-zipped `FEAT_I8MM` (`SMMLA`) activation pairs packed once per layer activation group
/// and shared across sibling projections (`Q/K/V`, `gate/up`) and all Rayon `N`-chunks.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[derive(Debug, Default)]
pub(crate) struct PackedI8mmAct {
    m: usize,
    m_tiles: usize,
    b_per_row: usize,
    zip_bytes: Vec<i8>,
    scales: Vec<f32>,
    bsums: Vec<i32>,
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
impl PackedI8mmAct {
    #[inline]
    pub(crate) fn pack_q8_0(&mut self, x_all: &[BlockQ8_0], m: usize, b_per_row: usize) {
        let m_tiles = m.div_ceil(8);
        let zip_len = m_tiles * b_per_row * 256;
        let sc_len = m_tiles * b_per_row * 8;
        self.m = m;
        self.m_tiles = m_tiles;
        self.b_per_row = b_per_row;
        self.zip_bytes.resize(zip_len, 0);
        self.scales.resize(sc_len, 0.0);
        // SAFETY: `vzip1q_s64`/`vzip2q_s64` operate on 16-byte slices from `BlockQ8_0::qs`.
        unsafe {
            let zero = vdupq_n_s8(0);
            for mt in 0..m_tiles {
                let m_base = mt * 8;
                let active_m = (m - m_base).min(8);
                let active_ib = active_m.div_ceil(2);
                for blk in 0..b_per_row {
                    let dst_base = (mt * b_per_row + blk) * 256;
                    let sc_base = (mt * b_per_row + blk) * 8;
                    for t in 0..active_m {
                        self.scales[sc_base + t] = x_all[(m_base + t) * b_per_row + blk].d;
                    }
                    for t in active_m..8 {
                        self.scales[sc_base + t] = 0.0;
                    }
                    for ch in 0..2 {
                        let c_off = ch * 16;
                        for ib in 0..active_ib {
                            let r0 = &x_all[(m_base + 2 * ib) * b_per_row + blk].qs[c_off..];
                            let a0 = vreinterpretq_s64_s8(vld1q_s8(r0.as_ptr()));
                            let a1 = if 2 * ib + 1 < active_m {
                                let r1 =
                                    &x_all[(m_base + 2 * ib + 1) * b_per_row + blk].qs[c_off..];
                                vreinterpretq_s64_s8(vld1q_s8(r1.as_ptr()))
                            } else {
                                vreinterpretq_s64_s8(zero)
                            };
                            let alo = vreinterpretq_s8_s64(vzip1q_s64(a0, a1));
                            let ahi = vreinterpretq_s8_s64(vzip2q_s64(a0, a1));
                            let dp = self
                                .zip_bytes
                                .as_mut_ptr()
                                .add(dst_base + ch * 128 + ib * 32);
                            vst1q_s8(dp, alo);
                            vst1q_s8(dp.add(16), ahi);
                        }
                        for ib in active_ib..4 {
                            let dp = self
                                .zip_bytes
                                .as_mut_ptr()
                                .add(dst_base + ch * 128 + ib * 32);
                            vst1q_s8(dp, zero);
                            vst1q_s8(dp.add(16), zero);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn pack_q8k(&mut self, x_all: &[BlockQ8K], m: usize, b_per_row: usize) {
        let m_tiles = m.div_ceil(8);
        let zip_len = m_tiles * b_per_row * 2048;
        let sc_len = m_tiles * b_per_row * 8;
        let bs_len = m_tiles * b_per_row * 64;
        self.m = m;
        self.m_tiles = m_tiles;
        self.b_per_row = b_per_row;
        self.zip_bytes.resize(zip_len, 0);
        self.scales.resize(sc_len, 0.0);
        self.bsums.resize(bs_len, 0);
        // SAFETY: `BlockQ8K::qs` holds 256 signed bytes and `bsums` holds 16 `i16` values.
        unsafe {
            let zero = vdupq_n_s8(0);
            for mt in 0..m_tiles {
                let m_base = mt * 8;
                let active_m = (m - m_base).min(8);
                let active_ib = active_m.div_ceil(2);
                for blk in 0..b_per_row {
                    let dst_base = (mt * b_per_row + blk) * 2048;
                    let sc_base = (mt * b_per_row + blk) * 8;
                    let bs_base = (mt * b_per_row + blk) * 64;
                    for t in 0..active_m {
                        let xb = &x_all[(m_base + t) * b_per_row + blk];
                        self.scales[sc_base + t] = xb.d;
                        for sb in 0..8 {
                            self.bsums[bs_base + sb * 8 + t] =
                                i32::from(xb.bsums[sb * 2]) + i32::from(xb.bsums[sb * 2 + 1]);
                        }
                    }
                    for t in active_m..8 {
                        self.scales[sc_base + t] = 0.0;
                        for sb in 0..8 {
                            self.bsums[bs_base + sb * 8 + t] = 0;
                        }
                    }
                    for ch in 0..16 {
                        let c_off = ch * 16;
                        for ib in 0..active_ib {
                            let r0 = &x_all[(m_base + 2 * ib) * b_per_row + blk].qs[c_off..];
                            let a0 = vreinterpretq_s64_s8(vld1q_s8(r0.as_ptr()));
                            let a1 = if 2 * ib + 1 < active_m {
                                let r1 =
                                    &x_all[(m_base + 2 * ib + 1) * b_per_row + blk].qs[c_off..];
                                vreinterpretq_s64_s8(vld1q_s8(r1.as_ptr()))
                            } else {
                                vreinterpretq_s64_s8(zero)
                            };
                            let alo = vreinterpretq_s8_s64(vzip1q_s64(a0, a1));
                            let ahi = vreinterpretq_s8_s64(vzip2q_s64(a0, a1));
                            let dp = self
                                .zip_bytes
                                .as_mut_ptr()
                                .add(dst_base + ch * 128 + ib * 32);
                            vst1q_s8(dp, alo);
                            vst1q_s8(dp.add(16), ahi);
                        }
                        for ib in active_ib..4 {
                            let dp = self
                                .zip_bytes
                                .as_mut_ptr()
                                .add(dst_base + ch * 128 + ib * 32);
                            vst1q_s8(dp, zero);
                            vst1q_s8(dp.add(16), zero);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn smmla_2x2(
    mut acc: int32x4_t,
    alo: int8x16_t,
    ahi: int8x16_t,
    blo: int8x16_t,
    bhi: int8x16_t,
) -> int32x4_t {
    // SAFETY: Caller ensures `i8mm` feature is active.
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {alo:v}.16b, {blo:v}.16b",
            "smmla {acc:v}.4s, {ahi:v}.16b, {bhi:v}.16b",
            acc = inout(vreg) acc,
            alo = in(vreg) alo,
            blo = in(vreg) blo,
            ahi = in(vreg) ahi,
            bhi = in(vreg) bhi,
            options(nomem, nostack, pure),
        );
    }
    acc
}

/// Zips 8 row vectors (`16` `i8` elements each) into 4 `(lo, hi)` `SMMLA` operand pairs.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn zip8_i8x16(rows: [int8x16_t; 8]) -> [[int8x16_t; 2]; 4] {
    [
        [
            vreinterpretq_s8_s64(vzip1q_s64(
                vreinterpretq_s64_s8(rows[0]),
                vreinterpretq_s64_s8(rows[1]),
            )),
            vreinterpretq_s8_s64(vzip2q_s64(
                vreinterpretq_s64_s8(rows[0]),
                vreinterpretq_s64_s8(rows[1]),
            )),
        ],
        [
            vreinterpretq_s8_s64(vzip1q_s64(
                vreinterpretq_s64_s8(rows[2]),
                vreinterpretq_s64_s8(rows[3]),
            )),
            vreinterpretq_s8_s64(vzip2q_s64(
                vreinterpretq_s64_s8(rows[2]),
                vreinterpretq_s64_s8(rows[3]),
            )),
        ],
        [
            vreinterpretq_s8_s64(vzip1q_s64(
                vreinterpretq_s64_s8(rows[4]),
                vreinterpretq_s64_s8(rows[5]),
            )),
            vreinterpretq_s8_s64(vzip2q_s64(
                vreinterpretq_s64_s8(rows[4]),
                vreinterpretq_s64_s8(rows[5]),
            )),
        ],
        [
            vreinterpretq_s8_s64(vzip1q_s64(
                vreinterpretq_s64_s8(rows[6]),
                vreinterpretq_s64_s8(rows[7]),
            )),
            vreinterpretq_s8_s64(vzip2q_s64(
                vreinterpretq_s64_s8(rows[6]),
                vreinterpretq_s64_s8(rows[7]),
            )),
        ],
    ]
}

/// Accumulates `4x8` `SMMLA` over `k=16` from pre-zipped activation half `ap_half` (`64B`) and `b_zip`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn smmla_4x8x16_prezipped(
    accs: &mut [[int32x4_t; 4]; 2],
    ap_half: *const i8,
    b_zip: &[[int8x16_t; 2]; 4],
    active_local_ib: usize,
) {
    // SAFETY: Caller guarantees `ap_half` has `active_local_ib * 32` readable bytes and `i8mm` is active.
    unsafe {
        for (local_ib, acc_row) in accs.iter_mut().enumerate().take(active_local_ib) {
            let alo = vld1q_s8(ap_half.add(local_ib * 32));
            let ahi = vld1q_s8(ap_half.add(local_ib * 32 + 16));
            acc_row[0] = smmla_2x2(acc_row[0], alo, ahi, b_zip[0][0], b_zip[0][1]);
            acc_row[1] = smmla_2x2(acc_row[1], alo, ahi, b_zip[1][0], b_zip[1][1]);
            acc_row[2] = smmla_2x2(acc_row[2], alo, ahi, b_zip[2][0], b_zip[2][1]);
            acc_row[3] = smmla_2x2(acc_row[3], alo, ahi, b_zip[3][0], b_zip[3][1]);
        }
    }
}

/// Zero-spill `4x8` accumulation keeping `f_acc` in `2x2` `SMMLA` layout across the entire `K` loop.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn accum_smmla_4x8_2x2(
    f_acc: &mut [[float32x4_t; 4]; 2],
    accs: &[[int32x4_t; 4]; 2],
    w_d_lo: float32x4_t,
    w_d_hi: float32x4_t,
    x_sc_half: *const f32,
    active_sub_m: usize,
) {
    // SAFETY: Caller guarantees `x_sc_half` holds at least `active_sub_m` readable `f32` values.
    unsafe {
        let wd_pair = [
            vcombine_f32(vget_low_f32(w_d_lo), vget_low_f32(w_d_lo)),
            vcombine_f32(vget_high_f32(w_d_lo), vget_high_f32(w_d_lo)),
            vcombine_f32(vget_low_f32(w_d_hi), vget_low_f32(w_d_hi)),
            vcombine_f32(vget_high_f32(w_d_hi), vget_high_f32(w_d_hi)),
        ];
        let active_local_ib = active_sub_m.div_ceil(2);
        for local_ib in 0..active_local_ib {
            let xs0 = *x_sc_half.add(2 * local_ib);
            let xs1 = if 2 * local_ib + 1 < active_sub_m {
                *x_sc_half.add(2 * local_ib + 1)
            } else {
                0.0
            };
            let xs_pair = vcombine_f32(vdup_n_f32(xs0), vdup_n_f32(xs1));
            for jb in 0..4 {
                f_acc[local_ib][jb] = vfmaq_f32(
                    f_acc[local_ib][jb],
                    vcvtq_f32_s32(accs[local_ib][jb]),
                    vmulq_f32(xs_pair, wd_pair[jb]),
                );
            }
        }
    }
}

/// Zero-spill `4x8` `Q4_K`/`Q5_K` accumulation subtracting `dmin * xs * summ` in `2x2` layout.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::similar_names)]
unsafe fn accum_smmla_4x8_kmin_2x2(
    f_acc: &mut [[float32x4_t; 4]; 2],
    accs: &[[int32x4_t; 4]; 2],
    w_d_lo: float32x4_t,
    w_d_hi: float32x4_t,
    w_dm_lo: float32x4_t,
    w_dm_hi: float32x4_t,
    summ_2x2: &[[int32x4_t; 4]; 2],
    x_sc_half: *const f32,
    active_sub_m: usize,
) {
    // SAFETY: Caller guarantees `x_sc_half` holds at least `active_sub_m` readable `f32` values.
    unsafe {
        let wd_pair = [
            vcombine_f32(vget_low_f32(w_d_lo), vget_low_f32(w_d_lo)),
            vcombine_f32(vget_high_f32(w_d_lo), vget_high_f32(w_d_lo)),
            vcombine_f32(vget_low_f32(w_d_hi), vget_low_f32(w_d_hi)),
            vcombine_f32(vget_high_f32(w_d_hi), vget_high_f32(w_d_hi)),
        ];
        let wdm_pair = [
            vcombine_f32(vget_low_f32(w_dm_lo), vget_low_f32(w_dm_lo)),
            vcombine_f32(vget_high_f32(w_dm_lo), vget_high_f32(w_dm_lo)),
            vcombine_f32(vget_low_f32(w_dm_hi), vget_low_f32(w_dm_hi)),
            vcombine_f32(vget_high_f32(w_dm_hi), vget_high_f32(w_dm_hi)),
        ];
        let active_local_ib = active_sub_m.div_ceil(2);
        for local_ib in 0..active_local_ib {
            let xs0 = *x_sc_half.add(2 * local_ib);
            let xs1 = if 2 * local_ib + 1 < active_sub_m {
                *x_sc_half.add(2 * local_ib + 1)
            } else {
                0.0
            };
            let xs_pair = vcombine_f32(vdup_n_f32(xs0), vdup_n_f32(xs1));
            for jb in 0..4 {
                let v = vfmaq_f32(
                    f_acc[local_ib][jb],
                    vcvtq_f32_s32(accs[local_ib][jb]),
                    vmulq_f32(xs_pair, wd_pair[jb]),
                );
                f_acc[local_ib][jb] = vfmsq_f32(
                    v,
                    vcvtq_f32_s32(summ_2x2[local_ib][jb]),
                    vmulq_f32(xs_pair, wdm_pair[jb]),
                );
            }
        }
    }
}

/// Unzips `2x2` `float32x4_t` accumulators to row-major `tile` once after the entire `K` loop.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn store_2x2_fregs_to_tile_half(
    f_acc: &[[float32x4_t; 4]; 2],
    tile: &mut [f32; 64],
    m_sub_base: usize,
    active_sub_m: usize,
) {
    // SAFETY: Caller guarantees `m_sub_base + active_sub_m <= 8`.
    unsafe {
        let ptr = tile.as_mut_ptr();
        let active_local_ib = active_sub_m.div_ceil(2);
        for (local_ib, acc_row) in f_acc.iter().enumerate().take(active_local_ib) {
            let r0 = m_sub_base + 2 * local_ib;
            let r0_lo = vreinterpretq_f32_s64(vzip1q_s64(
                vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[0])),
                vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[1])),
            ));
            let r0_hi = vreinterpretq_f32_s64(vzip1q_s64(
                vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[2])),
                vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[3])),
            ));
            vst1q_f32(ptr.add(r0 * 8), r0_lo);
            vst1q_f32(ptr.add(r0 * 8 + 4), r0_hi);
            if 2 * local_ib + 1 < active_sub_m {
                let r1 = r0 + 1;
                let r1_lo = vreinterpretq_f32_s64(vzip2q_s64(
                    vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[0])),
                    vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[1])),
                ));
                let r1_hi = vreinterpretq_f32_s64(vzip2q_s64(
                    vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[2])),
                    vreinterpretq_s64_s32(vreinterpretq_s32_f32(acc_row[3])),
                ));
                vst1q_f32(ptr.add(r1 * 8), r1_lo);
                vst1q_f32(ptr.add(r1 * 8 + 4), r1_hi);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn vreinterpretq_s32_f32(v: float32x4_t) -> int32x4_t {
    // SAFETY: Bitwise register reinterpret of 128-bit NEON vector.
    unsafe { core::arch::aarch64::vreinterpretq_s32_f32(v) }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline]
unsafe fn vreinterpretq_f32_s64(v: core::arch::aarch64::int64x2_t) -> float32x4_t {
    // SAFETY: Bitwise register reinterpret of 128-bit NEON vector.
    unsafe { core::arch::aarch64::vreinterpretq_f32_s64(v) }
}

/// Reusable L1-resident scratch storing 8 unpacked/pre-zipped weight rows across all `m_tiles`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[derive(Default)]
struct I8mmWeightRow8Scratch {
    bz: Vec<[[int8x16_t; 2]; 4]>,
    w_d: Vec<[f32; 8]>,
    w_dm: Vec<[f32; 8]>,
    sc_pairs: Vec<[int32x4_t; 4]>,
    mn_pairs: Vec<[int32x4_t; 4]>,
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
fn with_i8mm_w8_scratch<R>(f: impl FnOnce(&mut I8mmWeightRow8Scratch) -> R) -> R {
    thread_local! {
        static TLS_W8: core::cell::RefCell<I8mmWeightRow8Scratch> =
            core::cell::RefCell::new(I8mmWeightRow8Scratch::default());
    }
    let mut f = Some(f);
    if let Ok(Some(res)) = TLS_W8.try_with(|cell| {
        cell.try_borrow_mut()
            .ok()
            .and_then(|mut g| f.take().map(|cb| cb(&mut g)))
    }) {
        return res;
    }
    let mut local = I8mmWeightRow8Scratch::default();
    f.take().map_or_else(|| unreachable!(), |cb| cb(&mut local))
}

/// Executes `Q8_0` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
/// Returns the number of rows consumed (multiple of `8`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) unsafe fn gemm_q8_0_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 2, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        let mut r_off = 0_usize;
        let mut tile = [0.0_f32; 64];
        // SAFETY: Caller guarantees `raw_bytes` covers all rows up to `n_start + n_aligned` and `i8mm`.
        unsafe {
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * Q8_0_BLOCK_BYTES;
                    ws.w_d[blk] = core::array::from_fn(|j| {
                        let p = row_ptrs[j].add(boff);
                        f16_to_f32_finite_fast(u16::from_le_bytes([*p, *p.add(1)]))
                    });
                    ws.bz[blk * 2] = zip8_i8x16(core::array::from_fn(|j| {
                        vld1q_s8(row_ptrs[j].add(boff + 2).cast::<i8>())
                    }));
                    ws.bz[blk * 2 + 1] = zip8_i8x16(core::array::from_fn(|j| {
                        vld1q_s8(row_ptrs[j].add(boff + 18).cast::<i8>())
                    }));
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 256);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap = ap_mt.add(blk * 256 + half * 64);
                            let mut accs = [[vdupq_n_s32(0); 4]; 2];
                            smmla_4x8x16_prezipped(&mut accs, ap, &ws.bz[blk * 2], active_local_ib);
                            smmla_4x8x16_prezipped(
                                &mut accs,
                                ap.add(128),
                                &ws.bz[blk * 2 + 1],
                                active_local_ib,
                            );
                            let wd = ws.w_d[blk].as_ptr();
                            accum_smmla_4x8_2x2(
                                &mut f_acc,
                                &accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `Q4_0` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) unsafe fn gemm_q4_0_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 2, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        let mut r_off = 0_usize;
        let mut tile = [0.0_f32; 64];
        // SAFETY: Caller guarantees `raw_bytes` bounds and `i8mm`.
        unsafe {
            let mask_lo = vdupq_n_u8(0x0F);
            let bias = vdupq_n_s8(8);
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * Q4_0_BLOCK_BYTES;
                    ws.w_d[blk] = core::array::from_fn(|j| {
                        let p = row_ptrs[j].add(boff);
                        f16_to_f32_finite_fast(u16::from_le_bytes([*p, *p.add(1)]))
                    });
                    let qv: [core::arch::aarch64::uint8x16_t; 8] =
                        core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(boff + 2)));
                    ws.bz[blk * 2] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qv[j], mask_lo)), bias)
                    }));
                    ws.bz[blk * 2 + 1] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qv[j])), bias)
                    }));
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 256);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap = ap_mt.add(blk * 256 + half * 64);
                            let mut accs = [[vdupq_n_s32(0); 4]; 2];
                            smmla_4x8x16_prezipped(&mut accs, ap, &ws.bz[blk * 2], active_local_ib);
                            smmla_4x8x16_prezipped(
                                &mut accs,
                                ap.add(128),
                                &ws.bz[blk * 2 + 1],
                                active_local_ib,
                            );
                            let wd = ws.w_d[blk].as_ptr();
                            accum_smmla_4x8_2x2(
                                &mut f_acc,
                                &accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `Q5_0` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) unsafe fn gemm_q5_0_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    const BIT_LANES: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 2, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        let mut r_off = 0_usize;
        let mut tile = [0.0_f32; 64];
        // SAFETY: Caller guarantees `raw_bytes` bounds and `i8mm`.
        unsafe {
            let mask_lo = vdupq_n_u8(0x0F);
            let mask_bit = vld1q_u8(BIT_LANES.as_ptr());
            let bit16 = vdupq_n_u8(16);
            let bias16 = vdupq_n_s8(16);
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * Q5_0_BLOCK_BYTES;
                    ws.w_d[blk] = core::array::from_fn(|j| {
                        let p = row_ptrs[j].add(boff);
                        f16_to_f32_finite_fast(u16::from_le_bytes([*p, *p.add(1)]))
                    });
                    let mut b0 = [vdupq_n_s8(0); 8];
                    let mut b1 = [vdupq_n_s8(0); 8];
                    for j in 0..8 {
                        let wp = row_ptrs[j].add(boff);
                        let qh_lo = vcombine_u8(vdup_n_u8(*wp.add(2)), vdup_n_u8(*wp.add(3)));
                        let qh_hi = vcombine_u8(vdup_n_u8(*wp.add(4)), vdup_n_u8(*wp.add(5)));
                        let q = vld1q_u8(wp.add(6));
                        b0[j] = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(q, mask_lo),
                                vandq_u8(vtstq_u8(qh_lo, mask_bit), bit16),
                            )),
                            bias16,
                        );
                        b1[j] = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(q),
                                vandq_u8(vtstq_u8(qh_hi, mask_bit), bit16),
                            )),
                            bias16,
                        );
                    }
                    ws.bz[blk * 2] = zip8_i8x16(b0);
                    ws.bz[blk * 2 + 1] = zip8_i8x16(b1);
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 256);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap = ap_mt.add(blk * 256 + half * 64);
                            let mut accs = [[vdupq_n_s32(0); 4]; 2];
                            smmla_4x8x16_prezipped(&mut accs, ap, &ws.bz[blk * 2], active_local_ib);
                            smmla_4x8x16_prezipped(
                                &mut accs,
                                ap.add(128),
                                &ws.bz[blk * 2 + 1],
                                active_local_ib,
                            );
                            let wd = ws.w_d[blk].as_ptr();
                            accum_smmla_4x8_2x2(
                                &mut f_acc,
                                &accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `I2_S` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) unsafe fn gemm_i2_s_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    i2_s_scale: f32,
    n_start: usize,
    chunk_n: usize,
    b_per_row_q8: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    let i2_blocks = b_per_row_q8 / 4;
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row_q8 * 2, z0);
        let mut r_off = 0_usize;
        let mut tile = [0.0_f32; 64];
        // SAFETY: Caller guarantees `raw_bytes` bounds, `b_per_row_q8 % 4 == 0`, and `i8mm`.
        unsafe {
            let mask2 = vdupq_n_u8(0x03);
            let one = vdupq_n_s8(1);
            let w_scale_v = vdupq_n_f32(i2_s_scale);
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..i2_blocks {
                    let boff = blk * I2_S_BLOCK_BYTES;
                    let qa: [core::arch::aarch64::uint8x16_t; 8] =
                        core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(boff)));
                    let qb: [core::arch::aarch64::uint8x16_t; 8] =
                        core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(boff + 16)));
                    let dst = (blk * 4) * 2;
                    ws.bz[dst] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(qa[j])), one)
                    }));
                    ws.bz[dst + 1] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(qb[j])), one)
                    }));
                    ws.bz[dst + 2] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(qa[j]), mask2)),
                            one,
                        )
                    }));
                    ws.bz[dst + 3] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(qb[j]), mask2)),
                            one,
                        )
                    }));
                    ws.bz[dst + 4] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(qa[j]), mask2)),
                            one,
                        )
                    }));
                    ws.bz[dst + 5] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(qb[j]), mask2)),
                            one,
                        )
                    }));
                    ws.bz[dst + 6] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qa[j], mask2)), one)
                    }));
                    ws.bz[dst + 7] = zip8_i8x16(core::array::from_fn(|j| {
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb[j], mask2)), one)
                    }));
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row_q8 * 256);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row_q8 * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for q8_blk in 0..b_per_row_q8 {
                            let ap = ap_mt.add(q8_blk * 256 + half * 64);
                            let mut accs = [[vdupq_n_s32(0); 4]; 2];
                            smmla_4x8x16_prezipped(
                                &mut accs,
                                ap,
                                &ws.bz[q8_blk * 2],
                                active_local_ib,
                            );
                            smmla_4x8x16_prezipped(
                                &mut accs,
                                ap.add(128),
                                &ws.bz[q8_blk * 2 + 1],
                                active_local_ib,
                            );
                            accum_smmla_4x8_2x2(
                                &mut f_acc,
                                &accs,
                                w_scale_v,
                                w_scale_v,
                                xs_mt.add(q8_blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `Q4_K_M` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) unsafe fn gemm_q4_k_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 16, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        ws.w_dm.resize(b_per_row, [0.0; 8]);
        // SAFETY: Caller guarantees `raw_bytes` bounds and `i8mm`.
        unsafe {
            ws.sc_pairs.resize(b_per_row * 8, [vdupq_n_s32(0); 4]);
            ws.mn_pairs.resize(b_per_row * 8, [vdupq_n_s32(0); 4]);
            let mask_lo = vdupq_n_u8(0x0F);
            let mut r_off = 0_usize;
            let mut tile = [0.0_f32; 64];
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * Q4_K_M_BLOCK_BYTES;
                    let mut sc_all = [[0_u8; 8]; 8];
                    let mut mn_all = [[0_u8; 8]; 8];
                    for j in 0..8 {
                        let wb = row_ptrs[j].add(boff);
                        ws.w_d[blk][j] =
                            f16_to_f32_finite_fast(u16::from_le_bytes([*wb, *wb.add(1)]));
                        ws.w_dm[blk][j] =
                            f16_to_f32_finite_fast(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
                        let (sc, mn) = unpack_q4_q5_k_scales_mins_fast(wb.add(4));
                        sc_all[j] = sc;
                        mn_all[j] = mn;
                    }
                    for sb in 0..8 {
                        ws.sc_pairs[blk * 8 + sb] = core::array::from_fn(|jb| {
                            vld1q_s32(
                                [
                                    i32::from(sc_all[2 * jb][sb]),
                                    i32::from(sc_all[2 * jb + 1][sb]),
                                    i32::from(sc_all[2 * jb][sb]),
                                    i32::from(sc_all[2 * jb + 1][sb]),
                                ]
                                .as_ptr(),
                            )
                        });
                        ws.mn_pairs[blk * 8 + sb] = core::array::from_fn(|jb| {
                            vld1q_s32(
                                [
                                    i32::from(mn_all[2 * jb][sb]),
                                    i32::from(mn_all[2 * jb + 1][sb]),
                                    i32::from(mn_all[2 * jb][sb]),
                                    i32::from(mn_all[2 * jb + 1][sb]),
                                ]
                                .as_ptr(),
                            )
                        });
                    }
                    for chunk in 0..4 {
                        let q_off = boff + 16 + chunk * 32;
                        let ql0: [core::arch::aarch64::uint8x16_t; 8] =
                            core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(q_off)));
                        let ql1: [core::arch::aarch64::uint8x16_t; 8] =
                            core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(q_off + 16)));
                        let sb_base = blk * 16 + chunk * 4;
                        ws.bz[sb_base] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vandq_u8(ql0[j], mask_lo))
                        }));
                        ws.bz[sb_base + 1] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vandq_u8(ql1[j], mask_lo))
                        }));
                        ws.bz[sb_base + 2] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql0[j]))
                        }));
                        ws.bz[sb_base + 3] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql1[j]))
                        }));
                    }
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 2048);
                    let bs_mt = act.bsums.as_ptr().add(mt * b_per_row * 64);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap_blk = ap_mt.add(blk * 2048);
                            let bs_blk = bs_mt.add(blk * 64);
                            let mut sumi_accs = [[vdupq_n_s32(0); 4]; 2];
                            let mut summ_2x2 = [[vdupq_n_s32(0); 4]; 2];
                            for sb in 0..8 {
                                let mut sb_accs = [[vdupq_n_s32(0); 4]; 2];
                                let ap0 = ap_blk.add(sb * 256 + half * 64);
                                let bz_off = blk * 16 + sb * 2;
                                smmla_4x8x16_prezipped(
                                    &mut sb_accs,
                                    ap0,
                                    &ws.bz[bz_off],
                                    active_local_ib,
                                );
                                smmla_4x8x16_prezipped(
                                    &mut sb_accs,
                                    ap0.add(128),
                                    &ws.bz[bz_off + 1],
                                    active_local_ib,
                                );
                                let scp = &ws.sc_pairs[blk * 8 + sb];
                                let mnp = &ws.mn_pairs[blk * 8 + sb];
                                for local_ib in 0..active_local_ib {
                                    let t0 = m_sub_base + 2 * local_ib;
                                    let bs0 = *bs_blk.add(sb * 8 + t0);
                                    let bs1 = if 2 * local_ib + 1 < active_sub_m {
                                        *bs_blk.add(sb * 8 + t0 + 1)
                                    } else {
                                        0
                                    };
                                    let bs_pair = vcombine_s32(vdup_n_s32(bs0), vdup_n_s32(bs1));
                                    for jb in 0..4 {
                                        sumi_accs[local_ib][jb] = vmlaq_s32(
                                            sumi_accs[local_ib][jb],
                                            sb_accs[local_ib][jb],
                                            scp[jb],
                                        );
                                        summ_2x2[local_ib][jb] =
                                            vmlaq_s32(summ_2x2[local_ib][jb], mnp[jb], bs_pair);
                                    }
                                }
                            }
                            let wd = ws.w_d[blk].as_ptr();
                            let wdm = ws.w_dm[blk].as_ptr();
                            accum_smmla_4x8_kmin_2x2(
                                &mut f_acc,
                                &sumi_accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                vld1q_f32(wdm),
                                vld1q_f32(wdm.add(4)),
                                &summ_2x2,
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `Q5_K` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) unsafe fn gemm_q5_k_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 16, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        ws.w_dm.resize(b_per_row, [0.0; 8]);
        // SAFETY: Caller guarantees `raw_bytes` bounds and `i8mm`.
        unsafe {
            ws.sc_pairs.resize(b_per_row * 8, [vdupq_n_s32(0); 4]);
            ws.mn_pairs.resize(b_per_row * 8, [vdupq_n_s32(0); 4]);
            let mask_lo = vdupq_n_u8(0x0F);
            let bit16 = vdupq_n_u8(16);
            let mut r_off = 0_usize;
            let mut tile = [0.0_f32; 64];
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * Q5_K_BLOCK_BYTES;
                    let mut sc_all = [[0_u8; 8]; 8];
                    let mut mn_all = [[0_u8; 8]; 8];
                    let mut qh0_all = [vdupq_n_u8(0); 8];
                    let mut qh1_all = [vdupq_n_u8(0); 8];
                    for j in 0..8 {
                        let wb = row_ptrs[j].add(boff);
                        ws.w_d[blk][j] =
                            f16_to_f32_finite_fast(u16::from_le_bytes([*wb, *wb.add(1)]));
                        ws.w_dm[blk][j] =
                            f16_to_f32_finite_fast(u16::from_le_bytes([*wb.add(2), *wb.add(3)]));
                        let (sc, mn) = unpack_q4_q5_k_scales_mins_fast(wb.add(4));
                        sc_all[j] = sc;
                        mn_all[j] = mn;
                        qh0_all[j] = vld1q_u8(wb.add(16));
                        qh1_all[j] = vld1q_u8(wb.add(32));
                    }
                    for sb in 0..8 {
                        ws.sc_pairs[blk * 8 + sb] = core::array::from_fn(|jb| {
                            vld1q_s32(
                                [
                                    i32::from(sc_all[2 * jb][sb]),
                                    i32::from(sc_all[2 * jb + 1][sb]),
                                    i32::from(sc_all[2 * jb][sb]),
                                    i32::from(sc_all[2 * jb + 1][sb]),
                                ]
                                .as_ptr(),
                            )
                        });
                        ws.mn_pairs[blk * 8 + sb] = core::array::from_fn(|jb| {
                            vld1q_s32(
                                [
                                    i32::from(mn_all[2 * jb][sb]),
                                    i32::from(mn_all[2 * jb + 1][sb]),
                                    i32::from(mn_all[2 * jb][sb]),
                                    i32::from(mn_all[2 * jb + 1][sb]),
                                ]
                                .as_ptr(),
                            )
                        });
                    }
                    for chunk in 0..4 {
                        let u1 = vdupq_n_u8(1_u8 << (chunk * 2));
                        let u2 = vdupq_n_u8(2_u8 << (chunk * 2));
                        let q_off = boff + 48 + chunk * 32;
                        let ql0: [core::arch::aarch64::uint8x16_t; 8] =
                            core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(q_off)));
                        let ql1: [core::arch::aarch64::uint8x16_t; 8] =
                            core::array::from_fn(|j| vld1q_u8(row_ptrs[j].add(q_off + 16)));
                        let sb_base = blk * 16 + chunk * 4;
                        ws.bz[sb_base] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql0[j], mask_lo),
                                vandq_u8(vtstq_u8(qh0_all[j], u1), bit16),
                            ))
                        }));
                        ws.bz[sb_base + 1] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql1[j], mask_lo),
                                vandq_u8(vtstq_u8(qh1_all[j], u1), bit16),
                            ))
                        }));
                        ws.bz[sb_base + 2] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql0[j]),
                                vandq_u8(vtstq_u8(qh0_all[j], u2), bit16),
                            ))
                        }));
                        ws.bz[sb_base + 3] = zip8_i8x16(core::array::from_fn(|j| {
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql1[j]),
                                vandq_u8(vtstq_u8(qh1_all[j], u2), bit16),
                            ))
                        }));
                    }
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 2048);
                    let bs_mt = act.bsums.as_ptr().add(mt * b_per_row * 64);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap_blk = ap_mt.add(blk * 2048);
                            let bs_blk = bs_mt.add(blk * 64);
                            let mut sumi_accs = [[vdupq_n_s32(0); 4]; 2];
                            let mut summ_2x2 = [[vdupq_n_s32(0); 4]; 2];
                            for sb in 0..8 {
                                let mut sb_accs = [[vdupq_n_s32(0); 4]; 2];
                                let ap0 = ap_blk.add(sb * 256 + half * 64);
                                let bz_off = blk * 16 + sb * 2;
                                smmla_4x8x16_prezipped(
                                    &mut sb_accs,
                                    ap0,
                                    &ws.bz[bz_off],
                                    active_local_ib,
                                );
                                smmla_4x8x16_prezipped(
                                    &mut sb_accs,
                                    ap0.add(128),
                                    &ws.bz[bz_off + 1],
                                    active_local_ib,
                                );
                                let scp = &ws.sc_pairs[blk * 8 + sb];
                                let mnp = &ws.mn_pairs[blk * 8 + sb];
                                for local_ib in 0..active_local_ib {
                                    let t0 = m_sub_base + 2 * local_ib;
                                    let bs0 = *bs_blk.add(sb * 8 + t0);
                                    let bs1 = if 2 * local_ib + 1 < active_sub_m {
                                        *bs_blk.add(sb * 8 + t0 + 1)
                                    } else {
                                        0
                                    };
                                    let bs_pair = vcombine_s32(vdup_n_s32(bs0), vdup_n_s32(bs1));
                                    for jb in 0..4 {
                                        sumi_accs[local_ib][jb] = vmlaq_s32(
                                            sumi_accs[local_ib][jb],
                                            sb_accs[local_ib][jb],
                                            scp[jb],
                                        );
                                        summ_2x2[local_ib][jb] =
                                            vmlaq_s32(summ_2x2[local_ib][jb], mnp[jb], bs_pair);
                                    }
                                }
                            }
                            let wd = ws.w_d[blk].as_ptr();
                            let wdm = ws.w_dm[blk].as_ptr();
                            accum_smmla_4x8_kmin_2x2(
                                &mut f_acc,
                                &sumi_accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                vld1q_f32(wdm),
                                vld1q_f32(wdm.add(4)),
                                &summ_2x2,
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `Q6_K` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) unsafe fn gemm_q6_k_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 16, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        // SAFETY: Caller guarantees `raw_bytes` bounds and `i8mm`.
        unsafe {
            ws.sc_pairs.resize(b_per_row * 16, [vdupq_n_s32(0); 4]);
            let mask_lo = vdupq_n_u8(0x0F);
            let mask_2 = vdupq_n_u8(0x03);
            let bias32 = vdupq_n_s8(32);
            let mut r_off = 0_usize;
            let mut tile = [0.0_f32; 64];
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * Q6_K_BLOCK_BYTES;
                    ws.w_d[blk] = core::array::from_fn(|j| {
                        let p = row_ptrs[j].add(boff);
                        f16_to_f32_finite_fast(u16::from_le_bytes([*p.add(208), *p.add(209)]))
                    });
                    let mut sc_all = [[0_i32; 16]; 8];
                    for half_idx in 0..2 {
                        let q_lo_off = half_idx * 64;
                        let q_hi_off = half_idx * 32;
                        let sc_base = half_idx * 8;
                        for is in 0..2 {
                            let l_base = is * 16;
                            for (j, sc_row) in sc_all.iter_mut().enumerate() {
                                let sc = row_ptrs[j].add(boff + 192 + sc_base + is);
                                sc_row[sc_base + is] = i32::from(i8::from_ne_bytes([*sc]));
                                sc_row[sc_base + is + 2] =
                                    i32::from(i8::from_ne_bytes([*sc.add(2)]));
                                sc_row[sc_base + is + 4] =
                                    i32::from(i8::from_ne_bytes([*sc.add(4)]));
                                sc_row[sc_base + is + 6] =
                                    i32::from(i8::from_ne_bytes([*sc.add(6)]));
                            }
                            let b_lo: [core::arch::aarch64::uint8x16_t; 8] =
                                core::array::from_fn(|j| {
                                    vld1q_u8(row_ptrs[j].add(boff + q_lo_off + l_base))
                                });
                            let b_hi: [core::arch::aarch64::uint8x16_t; 8] =
                                core::array::from_fn(|j| {
                                    vld1q_u8(row_ptrs[j].add(boff + q_lo_off + l_base + 32))
                                });
                            let hb: [core::arch::aarch64::uint8x16_t; 8] =
                                core::array::from_fn(|j| {
                                    vld1q_u8(row_ptrs[j].add(boff + 128 + q_hi_off + l_base))
                                });
                            let bz_base = blk * 16 + sc_base + is;
                            ws.bz[bz_base] = zip8_i8x16(core::array::from_fn(|j| {
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vandq_u8(b_lo[j], mask_lo),
                                        vshlq_n_u8::<4>(vandq_u8(hb[j], mask_2)),
                                    )),
                                    bias32,
                                )
                            }));
                            ws.bz[bz_base + 2] = zip8_i8x16(core::array::from_fn(|j| {
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vandq_u8(b_hi[j], mask_lo),
                                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(hb[j]), mask_2)),
                                    )),
                                    bias32,
                                )
                            }));
                            ws.bz[bz_base + 4] = zip8_i8x16(core::array::from_fn(|j| {
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vshrq_n_u8::<4>(b_lo[j]),
                                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(hb[j]), mask_2)),
                                    )),
                                    bias32,
                                )
                            }));
                            ws.bz[bz_base + 6] = zip8_i8x16(core::array::from_fn(|j| {
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vshrq_n_u8::<4>(b_hi[j]),
                                        vshlq_n_u8::<4>(vshrq_n_u8::<6>(hb[j])),
                                    )),
                                    bias32,
                                )
                            }));
                        }
                    }
                    #[allow(clippy::needless_range_loop)]
                    for ch in 0..16 {
                        ws.sc_pairs[blk * 16 + ch] = core::array::from_fn(|jb| {
                            vld1q_s32(
                                [
                                    sc_all[2 * jb][ch],
                                    sc_all[2 * jb + 1][ch],
                                    sc_all[2 * jb][ch],
                                    sc_all[2 * jb + 1][ch],
                                ]
                                .as_ptr(),
                            )
                        });
                    }
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 2048);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap_blk = ap_mt.add(blk * 2048);
                            let mut sumi_accs = [[vdupq_n_s32(0); 4]; 2];
                            for ch in 0..16 {
                                let mut ch_accs = [[vdupq_n_s32(0); 4]; 2];
                                smmla_4x8x16_prezipped(
                                    &mut ch_accs,
                                    ap_blk.add(ch * 128 + half * 64),
                                    &ws.bz[blk * 16 + ch],
                                    active_local_ib,
                                );
                                let scp = &ws.sc_pairs[blk * 16 + ch];
                                for local_ib in 0..active_local_ib {
                                    for jb in 0..4 {
                                        sumi_accs[local_ib][jb] = vmlaq_s32(
                                            sumi_accs[local_ib][jb],
                                            ch_accs[local_ib][jb],
                                            scp[jb],
                                        );
                                    }
                                }
                            }
                            let wd = ws.w_d[blk].as_ptr();
                            accum_smmla_4x8_2x2(
                                &mut f_acc,
                                &sumi_accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
}

/// Executes `TQ2_0` `8`-row L1-cached register-accumulated batched `I8MM` (`SMMLA`) GEMM (`m >= 4`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) unsafe fn gemm_tq2_0_i8mm_8row_chunk(
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    b_per_row: usize,
    act: &PackedI8mmAct,
    mut write_tile: impl FnMut(usize, usize, &[[f32; 64]], usize),
) -> usize {
    let n_aligned = (chunk_n / 8) * 8;
    if n_aligned == 0 {
        return 0;
    }
    with_i8mm_w8_scratch(|ws| {
        let z0 = [[vdupq_n_s8(0); 2]; 4];
        ws.bz.resize(b_per_row * 16, z0);
        ws.w_d.resize(b_per_row, [0.0; 8]);
        let mut r_off = 0_usize;
        let mut tile = [0.0_f32; 64];
        // SAFETY: Caller guarantees `raw_bytes` bounds and `i8mm`.
        unsafe {
            let mask2 = vdupq_n_u8(0x03);
            let one = vdupq_n_s8(1);
            while r_off < n_aligned {
                let row_ptrs: [*const u8; 8] = core::array::from_fn(|j| {
                    raw_bytes
                        .as_ptr()
                        .add((n_start + r_off + j) * row_stride_bytes)
                });
                for blk in 0..b_per_row {
                    let boff = blk * TQ2_0_BLOCK_BYTES;
                    ws.w_d[blk] = core::array::from_fn(|j| {
                        let p = row_ptrs[j].add(boff);
                        f16_to_f32_finite_fast(u16::from_le_bytes([*p.add(64), *p.add(65)]))
                    });
                    for j_off in [0_usize, 32] {
                        let ch_base = blk * 16 + (j_off * 4) / 16;
                        for half in [0_usize, 16] {
                            let h_ch = ch_base + half / 16;
                            let qv: [core::arch::aarch64::uint8x16_t; 8] =
                                core::array::from_fn(|r| {
                                    vld1q_u8(row_ptrs[r].add(boff + j_off + half))
                                });
                            ws.bz[h_ch] = zip8_i8x16(core::array::from_fn(|r| {
                                vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qv[r], mask2)), one)
                            }));
                            ws.bz[h_ch + 2] = zip8_i8x16(core::array::from_fn(|r| {
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(qv[r]), mask2)),
                                    one,
                                )
                            }));
                            ws.bz[h_ch + 4] = zip8_i8x16(core::array::from_fn(|r| {
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(qv[r]), mask2)),
                                    one,
                                )
                            }));
                            ws.bz[h_ch + 6] = zip8_i8x16(core::array::from_fn(|r| {
                                vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(qv[r])), one)
                            }));
                        }
                    }
                }
                for mt in 0..act.m_tiles {
                    let active_m = (act.m - mt * 8).min(8);
                    let ap_mt = act.zip_bytes.as_ptr().add(mt * b_per_row * 2048);
                    let xs_mt = act.scales.as_ptr().add(mt * b_per_row * 8);
                    for half in 0..active_m.div_ceil(4) {
                        let m_sub_base = half * 4;
                        let active_sub_m = (active_m - m_sub_base).min(4);
                        let active_local_ib = active_sub_m.div_ceil(2);
                        let mut f_acc = [[vdupq_n_f32(0.0); 4]; 2];
                        for blk in 0..b_per_row {
                            let ap_blk = ap_mt.add(blk * 2048);
                            let mut accs = [[vdupq_n_s32(0); 4]; 2];
                            for ch in 0..16 {
                                smmla_4x8x16_prezipped(
                                    &mut accs,
                                    ap_blk.add(ch * 128 + half * 64),
                                    &ws.bz[blk * 16 + ch],
                                    active_local_ib,
                                );
                            }
                            let wd = ws.w_d[blk].as_ptr();
                            accum_smmla_4x8_2x2(
                                &mut f_acc,
                                &accs,
                                vld1q_f32(wd),
                                vld1q_f32(wd.add(4)),
                                xs_mt.add(blk * 8 + m_sub_base),
                                active_sub_m,
                            );
                        }
                        store_2x2_fregs_to_tile_half(&f_acc, &mut tile, m_sub_base, active_sub_m);
                    }
                    write_tile(r_off, mt, core::slice::from_ref(&tile), 1);
                }
                r_off += 8;
            }
        }
    });
    n_aligned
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

        assert_eq!(parse_simulated_m5_caps("unknown"), None);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[test]
    #[allow(clippy::many_single_char_names)]
    fn test_mps_fp16_gemm_parity_and_determinism() {
        let (m, n, k) = (32_usize, 1024_usize, 1024_usize);
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| (((i * 17 + 5) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let mut c1 = vec![0.0_f32; m * n];
        let mut c2 = vec![0.0_f32; m * n];
        assert!(try_mps_gemm_f32_nt(m, n, k, &a, &b, &mut c1));
        assert!(try_mps_gemm_f32_nt(m, n, k, &a, &b, &mut c2));
        assert_eq!(c1, c2, "MPS FP16 GEMM must be bit-identical across repeats");
        for row in [0_usize, 7, 31] {
            for col in [0_usize, 123, 1023] {
                let ref_val =
                    dot_product_f32_neon(&a[row * k..(row + 1) * k], &b[col * k..(col + 1) * k]);
                let got = c1[row * n + col];
                let tol = ref_val.abs().max(1.0) * 2e-2;
                assert!(
                    (got - ref_val).abs() <= tol,
                    "MPS f32 ({row},{col}): got={got} ref={ref_val}"
                );
            }
        }

        // Quantized MPS parity & determinism across Q4_0, Q8_0, Q4_K_M.
        for quant in [
            jero_core::QuantType::Q4_0,
            jero_core::QuantType::Q8_0,
            jero_core::QuantType::Q4_K_M,
        ] {
            let b_elems = quant.block_elements();
            let b_bytes = quant.block_bytes();
            let row_b = (k / b_elems) * b_bytes;
            let mut raw = vec![0x23_u8; n * row_b];
            for r in 0..n {
                for bi in 0..(k / b_elems) {
                    let off = r * row_b + bi * b_bytes;
                    raw[off..off + 2].copy_from_slice(&0x3400_u16.to_le_bytes()); // 0.25
                    if quant == jero_core::QuantType::Q4_K_M {
                        raw[off + 2..off + 4].copy_from_slice(&0x2C00_u16.to_le_bytes()); // 0.0625
                    }
                    for (p, byte) in raw.iter_mut().enumerate().take(off + b_bytes).skip(off + 4) {
                        *byte = ((r * 7 + bi * 13 + p * 3) % 127) as u8;
                    }
                }
            }
            let mut q1 = vec![0.0_f32; m * n];
            let mut q2 = vec![0.0_f32; m * n];
            assert!(try_mps_gemm_quant_nt(
                m, n, k, &a, quant, &raw, row_b, 1.0, "mps_test", true, &mut q1
            ));
            assert!(try_mps_gemm_quant_nt(
                m, n, k, &a, quant, &raw, row_b, 1.0, "mps_test", true, &mut q2
            ));
            assert_eq!(q1, q2, "MPS quant {quant:?} must be bit-identical");
            let mut w_row = vec![0.0_f32; k];
            for col in [0_usize, 333, 1023] {
                crate::quant_gemm::dequant_row_aarch64_fast(
                    "mps_test",
                    quant,
                    &raw[col * row_b..(col + 1) * row_b],
                    k,
                    1.0,
                    &mut w_row,
                )
                .expect("dequant ref");
                for row in [0_usize, 15, 31] {
                    let ref_val = dot_product_f32_neon(&a[row * k..(row + 1) * k], &w_row);
                    let got = q1[row * n + col];
                    let tol = ref_val.abs().max(1.0) * 2e-2;
                    assert!(
                        (got - ref_val).abs() <= tol,
                        "MPS {quant:?} ({row},{col}): got={got} ref={ref_val}"
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_8row_sdot_and_half_gemv_parity() {
        // 1. Branchless Q4_K/Q5_K scale unpack bit identity
        for seed in 0..64_u8 {
            let s: [u8; 12] =
                core::array::from_fn(|i| seed.wrapping_mul(37).wrapping_add((i as u8) * 19));
            let exp = unpack_q4_q5_k_scales_mins(&s);
            // SAFETY: `s` has 12 readable bytes.
            let got = unsafe { unpack_q4_q5_k_scales_mins_fast(s.as_ptr()) };
            assert_eq!(exp, got, "unpack_q4_q5_k_scales_mins_fast seed={seed}");
        }

        let k = 256_usize;
        let x_f32: Vec<f32> = (0..k)
            .map(|i| ((i * 11 + 3) % 41) as f32 * 0.05 - 1.0)
            .collect();
        let mut x8 = vec![BlockQ8_0::ZERO; k / 32];
        for (src, dst) in x_f32.chunks_exact(32).zip(&mut x8) {
            quantize_block_q8_0_neon(src, dst);
        }
        let mut x8k = [BlockQ8K::ZERO; 1];
        quantize_block_q8_k_neon(&x_f32, &mut x8k[0]);

        let make_rows = |row_len: usize, tag: u8| -> Vec<Vec<u8>> {
            (0..8_usize)
                .map(|r| {
                    let mut buf: Vec<u8> = (0..row_len)
                        .map(|i| ((r * 29 + i * 17 + tag as usize * 7) % 256) as u8)
                        .collect();
                    if tag == 1 || tag == 2 {
                        let blk = if tag == 1 {
                            Q8_0_BLOCK_BYTES
                        } else {
                            Q4_0_BLOCK_BYTES
                        };
                        for bi in 0..(row_len / blk) {
                            let off = bi * blk;
                            buf[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
                        }
                    } else if tag == 3 || tag == 4 {
                        buf[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
                        buf[2..4].copy_from_slice(&0x3400_u16.to_le_bytes());
                    } else if tag == 5 {
                        buf[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
                    } else if tag == 6 || tag == 7 {
                        // F16 / BF16 reasonable values
                        for i in 0..(row_len / 2) {
                            let bits = if tag == 6 {
                                0x3400_u16 | (((r + i) & 0x01FF) as u16)
                            } else {
                                0x3E00_u16 | (((r + i) & 0x007F) as u16)
                            };
                            buf[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    buf
                })
                .collect()
        };

        let r_q8 = make_rows(8 * Q8_0_BLOCK_BYTES, 1);
        let got_q8 = dot_q8_0_q8_0_8row_aarch64(core::array::from_fn(|i| r_q8[i].as_slice()), &x8);
        for (i, &g) in got_q8.iter().enumerate() {
            let e = dot_q8_0_q8_0_row_aarch64(&r_q8[i], &x8);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-4,
                "q8_0 8row[{i}]: {g} vs {e}"
            );
        }

        let r_q4 = make_rows(8 * Q4_0_BLOCK_BYTES, 2);
        let got_q4 = dot_q4_0_q8_0_8row_aarch64(core::array::from_fn(|i| r_q4[i].as_slice()), &x8);
        for (i, &g) in got_q4.iter().enumerate() {
            let e = dot_q4_0_q8_0_row_aarch64(&r_q4[i], &x8);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-4,
                "q4_0 8row[{i}]: {g} vs {e}"
            );
        }

        let r_q4k = make_rows(Q4_K_M_BLOCK_BYTES, 3);
        let got_q4k =
            dot_q4_k_q8_k_8row_aarch64(core::array::from_fn(|i| r_q4k[i].as_slice()), &x8k);
        for (i, &g) in got_q4k.iter().enumerate() {
            let e = dot_q4_k_q8_k_row_aarch64(&r_q4k[i], &x8k);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-3,
                "q4_k 8row[{i}]: {g} vs {e}"
            );
        }

        let r_q5k = make_rows(Q5_K_BLOCK_BYTES, 4);
        let got_q5k =
            dot_q5_k_q8_k_8row_aarch64(core::array::from_fn(|i| r_q5k[i].as_slice()), &x8k);
        for (i, &g) in got_q5k.iter().enumerate() {
            let e = dot_q5_k_q8_k_row_aarch64(&r_q5k[i], &x8k);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-3,
                "q5_k 8row[{i}]: {g} vs {e}"
            );
        }

        let r_q6k = make_rows(Q6_K_BLOCK_BYTES, 5);
        let got_q6k =
            dot_q6_k_q8_k_8row_aarch64(core::array::from_fn(|i| r_q6k[i].as_slice()), &x8k);
        for (i, &g) in got_q6k.iter().enumerate() {
            let e = dot_q6_k_q8_k_row_aarch64(&r_q6k[i], &x8k);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-3,
                "q6_k 8row[{i}]: {g} vs {e}"
            );
        }

        let r_f16 = make_rows(k * 2, 6);
        let got_f16 = dot_f16_8row_neon(core::array::from_fn(|i| r_f16[i].as_slice()), &x_f32);
        for (i, &g) in got_f16.iter().enumerate() {
            let e = dot_f16_row_neon(&r_f16[i], &x_f32);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-4,
                "f16 8row[{i}]: {g} vs {e}"
            );
        }

        let r_bf16 = make_rows(k * 2, 7);
        let got_bf16 = dot_bf16_8row_neon(core::array::from_fn(|i| r_bf16[i].as_slice()), &x_f32);
        for (i, &g) in got_bf16.iter().enumerate() {
            let e = dot_bf16_row_neon(&r_bf16[i], &x_f32);
            assert!(
                (g - e).abs() <= e.abs().max(1.0) * 1e-4,
                "bf16 8row[{i}]: {g} vs {e}"
            );
        }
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
            // Verify `m=1` SDOT/Repacked matches Q8_K closely, and batched `m >= 4` `I8MM`
            // matches `m=1` Q8 per-row across both `RepackedWeight` and `matmul_prequant_q8_parallel`.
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
                    let mut pq1 = vec![0.0_f32; 16];
                    let mut pq_ctx = crate::quant_gemm::PreQuantizedInput::new();
                    crate::quant_gemm::matmul_prequant_q8_parallel(
                        &mut pq1,
                        &view_q4k,
                        x_tok,
                        &mut pq_ctx,
                        1,
                    )
                    .expect("pq1");
                    let act1 =
                        crate::repack::QuantizedActQ8::quantize(x_tok, 1, 256).expect("act1");
                    let mut rep1 = vec![0.0_f32; 16];
                    repacked_q4k.gemm(&mut rep1, &act1).expect("gemm1");
                    for col in 0..16 {
                        let pq_v = out_pq[tok * 16 + col];
                        let pq_tol = pq1[col].abs().max(1.0) * 1e-3;
                        assert!(
                            (pq_v - pq1[col]).abs() <= pq_tol,
                            "m={m} tok={tok} col={col} i8mm pq {pq_v} vs m=1 sdot {}",
                            pq1[col]
                        );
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
        let _ = w_q4k_f32;
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_i8mm_batched_gemm_all_quants_match_m1_sdot() {
        let k = 256_usize;
        let q8_0_row: Vec<u8> = (0..8 * Q8_0_BLOCK_BYTES)
            .map(|i| {
                let off = i % Q8_0_BLOCK_BYTES;
                if off == 0 {
                    0x00
                } else if off == 1 {
                    0x38
                } else {
                    (((i * 19 + 7) % 63) as i8 - 31).to_ne_bytes()[0]
                }
            })
            .collect();
        let q4_0_row: Vec<u8> = (0..8 * Q4_0_BLOCK_BYTES)
            .map(|i| {
                let off = i % Q4_0_BLOCK_BYTES;
                if off == 0 {
                    0x00
                } else if off == 1 {
                    0x38
                } else {
                    ((i * 29 + 11) % 256) as u8
                }
            })
            .collect();
        let q5_0_row: Vec<u8> = (0..8 * Q5_0_BLOCK_BYTES)
            .map(|i| {
                let off = i % Q5_0_BLOCK_BYTES;
                if off == 0 {
                    0x00
                } else if off == 1 {
                    0x38
                } else {
                    ((i * 37 + 13) % 256) as u8
                }
            })
            .collect();
        let mut q4k_row = vec![0_u8; Q4_K_M_BLOCK_BYTES];
        q4k_row[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        q4k_row[2..4].copy_from_slice(&0x3400_u16.to_le_bytes());
        for (i, b) in q4k_row[4..16].iter_mut().enumerate() {
            *b = ((i * 5 + 3) % 63) as u8;
        }
        for (i, b) in q4k_row[16..].iter_mut().enumerate() {
            *b = ((i * 31 + 17) % 256) as u8;
        }
        let mut q5k_row = vec![0_u8; Q5_K_BLOCK_BYTES];
        q5k_row[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        q5k_row[2..4].copy_from_slice(&0x3400_u16.to_le_bytes());
        for (i, b) in q5k_row[4..16].iter_mut().enumerate() {
            *b = ((i * 7 + 1) % 63) as u8;
        }
        for (i, b) in q5k_row[16..].iter_mut().enumerate() {
            *b = ((i * 37 + 9) % 256) as u8;
        }
        let mut q6k_row = vec![0_u8; Q6_K_BLOCK_BYTES];
        q6k_row[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
        for (i, b) in q6k_row[0..208].iter_mut().enumerate() {
            *b = ((i * 41 + 13) % 256) as u8;
        }
        let mut tq2_row = vec![0_u8; TQ2_0_BLOCK_BYTES];
        tq2_row[64..66].copy_from_slice(&0x3800_u16.to_le_bytes());
        for (i, b) in tq2_row[0..64].iter_mut().enumerate() {
            *b = ((i * 23 + 5) % 256) as u8;
        }
        let i2s_row: Vec<u8> = (0..2 * I2_S_BLOCK_BYTES)
            .map(|i| ((i * 43 + 3) % 256) as u8)
            .collect();

        let cases: &[(jero_core::QuantType, &[u8], &[u8])] = &[
            (jero_core::QuantType::Q8_0, &q8_0_row, &[]),
            (jero_core::QuantType::Q4_0, &q4_0_row, &[]),
            (jero_core::QuantType::Q5_0, &q5_0_row, &[]),
            (jero_core::QuantType::Q4_K_M, &q4k_row, &[]),
            (jero_core::QuantType::Q5_K, &q5k_row, &[]),
            (jero_core::QuantType::Q6_K, &q6k_row, &[]),
            (jero_core::QuantType::TQ2_0, &tq2_row, &[]),
            (
                jero_core::QuantType::I2_S,
                &i2s_row,
                &[0x00, 0x00, 0x00, 0x3F],
            ),
        ];

        for &(quant, row_bytes, trailer) in cases {
            for n in [8_usize, 12, 19] {
                let mut raw = Vec::with_capacity(row_bytes.len() * n + 32);
                for r in 0..n {
                    for (i, &b) in row_bytes.iter().enumerate() {
                        let keep_scale = match quant {
                            jero_core::QuantType::Q8_0 => (i % Q8_0_BLOCK_BYTES) < 2,
                            jero_core::QuantType::Q4_0 => (i % Q4_0_BLOCK_BYTES) < 2,
                            jero_core::QuantType::Q5_0 => (i % Q5_0_BLOCK_BYTES) < 2,
                            jero_core::QuantType::Q4_K_M | jero_core::QuantType::Q5_K => i < 4,
                            jero_core::QuantType::Q6_K => i >= 208,
                            jero_core::QuantType::TQ2_0 => i >= 64,
                            _ => false,
                        };
                        raw.push(if keep_scale {
                            b
                        } else {
                            b.wrapping_add((r * 13) as u8)
                        });
                    }
                }
                if !trailer.is_empty() {
                    raw.extend_from_slice(trailer);
                    raw.resize(raw.len() + 28, 0);
                }
                let shape = [k, n];
                let view =
                    jero_core::TensorView::from_bytes("t", quant, &shape, 0, &raw).expect("view");
                for m in [4_usize, 5, 8, 15] {
                    let inp: Vec<f32> = (0..m * k)
                        .map(|i| ((i * 7 + 3) % 31) as f32 * 0.0625 - 0.9)
                        .collect();
                    let mut out_m = vec![0.0_f32; m * n];
                    let mut pq = crate::quant_gemm::PreQuantizedInput::new();
                    crate::quant_gemm::matmul_prequant_q8_parallel(
                        &mut out_m, &view, &inp, &mut pq, m,
                    )
                    .expect("gemm");
                    for tok in 0..m {
                        let mut out_1 = vec![0.0_f32; n];
                        let mut pq1 = crate::quant_gemm::PreQuantizedInput::new();
                        crate::quant_gemm::matmul_prequant_q8_parallel(
                            &mut out_1,
                            &view,
                            &inp[tok * k..(tok + 1) * k],
                            &mut pq1,
                            1,
                        )
                        .expect("gemv");
                        for col in 0..n {
                            let got = out_m[tok * n + col];
                            let exp = out_1[col];
                            let tol = exp.abs().max(1.0) * 1e-3;
                            assert!(
                                (got - exp).abs() <= tol,
                                "{quant:?} m={m} n={n} tok={tok} col={col}: got={got} exp={exp}"
                            );
                        }
                    }
                }
                for m in [17_usize, 33] {
                    let inp: Vec<f32> = (0..m * k)
                        .map(|i| ((i * 7 + 3) % 31) as f32 * 0.0625 - 0.9)
                        .collect();
                    let mut out_m = vec![0.0_f32; m * n];
                    let mut pq = crate::quant_gemm::PreQuantizedInput::new();
                    crate::quant_gemm::matmul_prequant_q8_parallel(
                        &mut out_m, &view, &inp, &mut pq, m,
                    )
                    .expect("gemm_i8mm_large_m");
                    for tok in 0..m {
                        let mut out_1 = vec![0.0_f32; n];
                        let mut pq1 = crate::quant_gemm::PreQuantizedInput::new();
                        crate::quant_gemm::matmul_prequant_q8_parallel(
                            &mut out_1,
                            &view,
                            &inp[tok * k..(tok + 1) * k],
                            &mut pq1,
                            1,
                        )
                        .expect("gemv");
                        for col in 0..n {
                            let got = out_m[tok * n + col];
                            let exp = out_1[col];
                            let tol = exp.abs().max(1.0) * 1e-3;
                            assert!(
                                (got - exp).abs() <= tol,
                                "{quant:?} i8mm m={m} n={n} tok={tok} col={col}: got={got} exp={exp}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_metal_q4_0_gemm_parity_and_non_finite_reject() {
        let (m, n, k) = (32_usize, 512_usize, 512_usize);
        let nb = k / 32;
        let row_b = nb * 18;
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 11 + 3) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let mut raw = vec![0_u8; n * row_b];
        for r in 0..n {
            for bi in 0..nb {
                let off = r * row_b + bi * 18;
                let d_bits: u16 = 0x2C00; // 0.0625
                raw[off] = d_bits as u8;
                raw[off + 1] = (d_bits >> 8) as u8;
                for p in 2..18 {
                    raw[off + p] = ((r * 7 + bi * 13 + p * 5) & 0xFF) as u8;
                }
            }
        }
        let mut c1 = vec![0.0_f32; m * n];
        let mut c2 = vec![0.0_f32; m * n];
        assert!(try_metal_q4_0_gemm_nt(m, n, k, &a, &raw, row_b, &mut c1));
        assert!(try_metal_q4_0_gemm_nt(m, n, k, &a, &raw, row_b, &mut c2));
        assert_eq!(
            c1, c2,
            "Metal Q4_0 GEMM must be bit-identical across repeats"
        );
        let mut w_row = vec![0.0_f32; k];
        for col in [0_usize, 173, 511] {
            crate::quant_gemm::dequant_row_aarch64_fast(
                "q4_0_metal_test",
                jero_core::QuantType::Q4_0,
                &raw[col * row_b..(col + 1) * row_b],
                k,
                1.0,
                &mut w_row,
            )
            .expect("dequant");
            for row in [0_usize, 7, 31] {
                let exp = dot_product_f32_neon(&a[row * k..(row + 1) * k], &w_row);
                let got = c1[row * n + col];
                let tol = exp.abs().max(1.0) * 1e-3;
                assert!(
                    (got - exp).abs() <= tol,
                    "Metal Q4_0 ({row},{col}): got={got} exp={exp}"
                );
            }
        }
        let mut bad_raw = raw.clone();
        bad_raw[0] = 0x00;
        bad_raw[1] = 0x7C; // +Inf in f16
        assert!(!try_metal_q4_0_gemm_nt(
            m, n, k, &a, &bad_raw, row_b, &mut c1
        ));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_gqa_causal_prefill_accelerate_parity() {
        for group_size in [1_usize, 4, 7] {
            let n_heads_kv = 2_usize;
            let n_heads_q = n_heads_kv * group_size;
            let head_dim = 64_usize;
            let m = 24_usize;
            let start_pos = 8_usize;
            let total_seq = start_pos + m;
            let kv_row_stride = n_heads_kv * head_dim;
            let q: Vec<f32> = (0..m * n_heads_q * head_dim)
                .map(|i| (((i * 7 + 3) % 53) as f32 - 26.0) * 0.02)
                .collect();
            let k_cache: Vec<f32> = (0..total_seq * kv_row_stride)
                .map(|i| (((i * 5 + 11) % 47) as f32 - 23.0) * 0.02)
                .collect();
            let v_cache: Vec<f32> = (0..total_seq * kv_row_stride)
                .map(|i| (((i * 13 + 1) % 59) as f32 - 29.0) * 0.02)
                .collect();
            for sw in [None, Some(12_usize)] {
                let cfg = crate::attention::AttentionMaskConfig {
                    start_pos,
                    sliding_window: sw,
                    logit_softcap: None,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                };
                let mut got = vec![0.0_f32; m * n_heads_q * head_dim];
                let mut exp = vec![0.0_f32; m * n_heads_q * head_dim];
                let mut scratch = vec![0.0_f32; total_seq];
                assert!(gqa_causal_prefill_accelerate(
                    &mut got,
                    &q,
                    &k_cache,
                    &v_cache,
                    m,
                    n_heads_q,
                    head_dim,
                    total_seq,
                    kv_row_stride,
                    &(0..n_heads_kv),
                    group_size,
                    cfg,
                ));
                for m_idx in 0..m {
                    let qpos = start_pos + m_idx;
                    let v_end = (qpos + 1).min(total_seq);
                    let v_start = sw.map_or(0, |w| qpos.saturating_add(1).saturating_sub(w));
                    for kv_h in 0..n_heads_kv {
                        let kv_off = kv_h * head_dim;
                        for g in 0..group_size {
                            let qh = kv_h * group_size + g;
                            let q_slice = &q[(m_idx * n_heads_q + qh) * head_dim..][..head_dim];
                            let mut sc_row = vec![0.0_f32; v_end - v_start];
                            for (dst, s) in sc_row.iter_mut().zip(v_start..v_end) {
                                *dst = dot_product_f32_neon(
                                    q_slice,
                                    &k_cache[s * kv_row_stride + kv_off..][..head_dim],
                                ) * cfg.scale;
                            }
                            let max_s = sc_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut sum = 0.0_f32;
                            for v in &mut sc_row {
                                *v = (*v - max_s).exp();
                                sum += *v;
                            }
                            for v in &mut sc_row {
                                *v /= sum;
                            }
                            let dst = &mut exp[(m_idx * n_heads_q + qh) * head_dim..][..head_dim];
                            dst.fill(0.0);
                            for (s, &w) in (v_start..v_end).zip(&sc_row) {
                                axpy_f32_neon(
                                    dst,
                                    &v_cache[s * kv_row_stride + kv_off..][..head_dim],
                                    w,
                                );
                            }
                        }
                    }
                }
                let _ = &mut scratch;
                assert!(got.iter().all(|v| v.is_finite()));
                let max_diff = got
                    .iter()
                    .zip(exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff <= 1e-4,
                    "gqa accel g={group_size} sw={sw:?} max_diff={max_diff}"
                );
            }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_metal_simdgroup_gemm_aligned_and_unaligned() {
        let (f16_ok, q4_ok, err) = macos_mps_gemm::metal_shader_status();
        assert!(
            f16_ok && q4_ok,
            "Metal simdgroup shaders failed to compile (f16={f16_ok}, q4_0={q4_ok}): {err:?}"
        );
        for (m, n, k) in [(32_usize, 64, 64), (37, 71, 64), (19, 67, 48)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 11 + 5) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let b: Vec<f32> = (0..n * k)
                .map(|i| (((i * 7 + 13) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let mut c1 = vec![0.0_f32; m * n];
            let mut c2 = vec![0.0_f32; m * n];
            assert!(try_mps_gemm_f32_nt(m, n, k, &a, &b, &mut c1));
            assert!(try_mps_gemm_f32_nt(m, n, k, &a, &b, &mut c2));
            assert_eq!(c1, c2, "f16 simdgroup must be deterministic ({m},{n},{k})");
            for r in [0_usize, m / 2, m - 1] {
                for col in [0_usize, n / 2, n - 1] {
                    let exp =
                        dot_product_f32_neon(&a[r * k..(r + 1) * k], &b[col * k..(col + 1) * k]);
                    let got = c1[r * n + col];
                    assert!(
                        (got - exp).abs() <= 2e-2,
                        "f16 simdgroup ({m},{n},{k}) ({r},{col}): got={got} exp={exp}"
                    );
                }
            }
        }
        // Unaligned Q4_0 edge case (k divisible by 32)
        for (m, n, k) in [(32_usize, 64, 64), (37, 71, 64)] {
            let nb = k / 32;
            let row_b = nb * 18;
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 13 + 3) % 31) as f32 - 15.0) * 0.04)
                .collect();
            let mut raw = vec![0_u8; n * row_b];
            for r in 0..n {
                for bi in 0..nb {
                    let off = r * row_b + bi * 18;
                    let d_bits: u16 = 0x2C00; // 0.0625 in f16
                    raw[off] = d_bits as u8;
                    raw[off + 1] = (d_bits >> 8) as u8;
                    for p in 2..18 {
                        raw[off + p] = ((r * 7 + bi * 13 + p * 5) & 0xFF) as u8;
                    }
                }
            }
            let mut c1 = vec![0.0_f32; m * n];
            assert!(try_metal_q4_0_gemm_nt(m, n, k, &a, &raw, row_b, &mut c1));
            let mut w_row = vec![0.0_f32; k];
            for col in [0_usize, n / 2, n - 1] {
                crate::quant_gemm::dequant_row_aarch64_fast(
                    "q4_0_edge_test",
                    jero_core::QuantType::Q4_0,
                    &raw[col * row_b..(col + 1) * row_b],
                    k,
                    1.0,
                    &mut w_row,
                )
                .expect("dequant q4_0");
                for row in [0_usize, m / 2, m - 1] {
                    let exp = dot_product_f32_neon(&a[row * k..(row + 1) * k], &w_row);
                    let got = c1[row * n + col];
                    assert!(
                        (got - exp).abs() <= 2e-2,
                        "q4_0 simdgroup ({m},{n},{k}) ({row},{col}): got={got} exp={exp}"
                    );
                }
            }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_macos_spin_team_varying_worker_counts() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(15)
            .build()
            .expect("rayon pool");
        let counts = [15_usize, 5, 10, 2, 15];
        pool.install(|| {
            for iter in 0..200_usize {
                let workers = counts[iter % counts.len()];
                let num_tiles = 64_usize;
                let hits: Vec<AtomicUsize> = (0..num_tiles).map(|_| AtomicUsize::new(0)).collect();
                let mut dispatched = false;
                for _ in 0..500 {
                    dispatched = try_spin_parallel_tiles(workers, num_tiles, &|tile| {
                        hits[tile].fetch_add(1, Ordering::Relaxed);
                    });
                    if dispatched {
                        break;
                    }
                    std::thread::yield_now();
                }
                assert!(dispatched, "iter={iter} workers={workers} not dispatched");
                for (tile, count) in hits.iter().enumerate() {
                    assert_eq!(
                        count.load(Ordering::Relaxed),
                        1,
                        "iter={iter} workers={workers} tile={tile}"
                    );
                }
            }
        });
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn test_dot_bf16_4row_bfdot_matches_neon() {
        if !probe_aarch64_capabilities().bf16 {
            return;
        }
        let cols = 135_usize;
        let mut x = vec![0.0_f32; cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin();
        }
        x[7] = f32::NAN;
        x[19] = f32::INFINITY;
        let mut x_bf16 = vec![0_u16; cols];
        f32_to_bf16_bits_row(&x, &mut x_bf16);
        let mut rows: [Vec<u8>; 4] = core::array::from_fn(|r| {
            let mut bytes = Vec::with_capacity(cols * 2);
            for c in 0..cols {
                let b: u16 = if c == (r * 11 + 3) {
                    0x7FC0 // quiet NaN
                } else if c == (r * 17 + 5) {
                    0x7F80 // +Inf
                } else {
                    let v = (((r * 31 + c * 7) as f32) * 0.07).cos();
                    (v.to_bits() >> 16) as u16
                };
                bytes.extend_from_slice(&b.to_le_bytes());
            }
            bytes
        });
        let got = dot_bf16_4row_preconverted(&rows[0], &rows[1], &rows[2], &rows[3], &x_bf16);
        let mut x_clean = x.clone();
        x_clean[7] = 0.0;
        x_clean[19] = 0.0;
        let exp = dot_bf16_4row_neon(&rows[0], &rows[1], &rows[2], &rows[3], &x_clean);
        for r in 0..4 {
            assert!(got[r].is_finite(), "row {r} non-finite");
            let tol = exp[r].abs().max(1.0) * 2e-2;
            assert!(
                (got[r] - exp[r]).abs() <= tol,
                "bfdot row {r}: got={} exp={} tol={tol}",
                got[r],
                exp[r]
            );
        }
        let _ = &mut rows;
    }
}

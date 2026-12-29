//! Batched integer `Q8` (`X100` RVV) and `8x16` `XSMTVDotII` (`A100` IME) GEMM kernels plus
//! shared [`PreQuantizedInput`] activation caching across sibling linear projections.

use jero_core::{K3Error, QuantType, TensorView};
#[cfg(not(miri))]
use rayon::prelude::*;

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
use crate::f16_to_f32_finite;
#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
use crate::ime::{TILE_C, TILE_K, TILE_M, TILE_N};
#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
use crate::quant::{
    I2_S_BLOCK_ELEMENTS, IQ4_NL_BLOCK_ELEMENTS, Q2_K_BLOCK_ELEMENTS, Q3_K_BLOCK_ELEMENTS,
    Q4_1_BLOCK_ELEMENTS, Q5_0_BLOCK_ELEMENTS, Q5_1_BLOCK_ELEMENTS, unpack_i2_s_block_i8,
    unpack_iq4_nl_block_i8, unpack_q2_k_block_i8, unpack_q3_k_block_i8, unpack_q4_1_block_i8,
    unpack_q5_0_block_i8, unpack_q5_1_block_i8,
};
use crate::quant::{
    dequantize_packed_row_bytes, dot_f32_4row_dispatch, dot_f32_dispatch, read_i2_s_trailer_scale,
    validate_quant_matvec_dimensions, vec_dot_bf16, vec_dot_f16,
};
use crate::quant_iq::{
    dot_iq1_m_q8_k_4row, dot_iq1_m_q8_k_row, dot_iq1_s_q8_k_4row, dot_iq1_s_q8_k_row,
    dot_iq2_s_q8_k_4row, dot_iq2_s_q8_k_row, dot_iq2_xs_q8_k_4row, dot_iq2_xs_q8_k_row,
    dot_iq2_xxs_q8_k_4row, dot_iq2_xxs_q8_k_row, dot_iq3_s_q8_k_4row, dot_iq3_s_q8_k_row,
    dot_iq3_xxs_q8_k_4row, dot_iq3_xxs_q8_k_row, dot_iq4_xs_q8_k_4row, dot_iq4_xs_q8_k_row,
    gemv_iq1_m_q8_k, gemv_iq1_s_q8_k, gemv_iq2_s_q8_k, gemv_iq2_xs_q8_k, gemv_iq2_xxs_q8_k,
    gemv_iq3_s_q8_k, gemv_iq3_xxs_q8_k, gemv_iq4_xs_q8_k,
};
#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
use crate::quant_iq::{
    unpack_iq1_m_block_i8, unpack_iq1_s_block_i8, unpack_iq2_s_block_i8, unpack_iq2_xs_block_i8,
    unpack_iq2_xxs_block_i8, unpack_iq3_s_block_i8, unpack_iq3_xxs_block_i8,
    unpack_iq4_xs_block_i8,
};
use crate::quant_q8::{
    BlockQ8_0, BlockQ8K, dot_i2_s_q8_0_4row, dot_i2_s_q8_0_row, dot_iq4_nl_q8_0_4row,
    dot_iq4_nl_q8_0_row, dot_q2_k_q8_k_4row, dot_q2_k_q8_k_row, dot_q3_k_q8_k_4row,
    dot_q3_k_q8_k_row, dot_q4_0_q8_0_4row, dot_q4_0_q8_0_row, dot_q4_1_q8_0_4row,
    dot_q4_1_q8_0_row, dot_q4_k_q8_k_4row_dispatch, dot_q4_k_q8_k_row_dispatch, dot_q5_0_q8_0_4row,
    dot_q5_0_q8_0_row, dot_q5_1_q8_0_4row, dot_q5_1_q8_0_row, dot_q5_k_q8_k_4row_dispatch,
    dot_q5_k_q8_k_row_dispatch, dot_q6_k_q8_k_4row_dispatch, dot_q6_k_q8_k_row_dispatch,
    dot_q8_0_q8_0_4row, dot_q8_0_q8_0_row, dot_tq1_0_q8_k_4row, dot_tq1_0_q8_k_row,
    dot_tq2_0_q8_k_4row, dot_tq2_0_q8_k_row, gemv_i2_s_q8_0, gemv_iq4_nl_q8_0, gemv_q2_k_q8_k,
    gemv_q3_k_q8_k, gemv_q4_0_q8_0, gemv_q4_1_q8_0, gemv_q4_k_q8_k, gemv_q5_0_q8_0, gemv_q5_1_q8_0,
    gemv_q5_k_q8_k, gemv_q6_k_q8_k, gemv_q8_0_q8_0, gemv_tq1_0_q8_k, gemv_tq2_0_q8_k,
    quantize_row_q8_0, quantize_row_q8_k,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
use crate::quant_q8::{
    dot_q4_0_q8_0_1row_8tok, dot_q4_k_q8_k_1row_4tok, dot_q4_k_q8_k_4row_4tok_v256,
    dot_q8_0_q8_0_1row_4tok, dot_q8_0_q8_0_4row_4tok_v256,
};
#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
use crate::repack::{Aligned128, QuantizedActQ8};

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
const IME_TILE_SUPER_ELEMS: usize = 256;
#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
const IME_CHUNKS_PER_SUPER: usize = IME_TILE_SUPER_ELEMS / TILE_K;

/// Reusable activation quantization cache shared across sibling linear projections (`Q/K/V`,
/// `gate/up`, `MoE` projections) for both `M = 1` decode and `M >= 2` batched prefill.
#[derive(Debug, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct PreQuantizedInput {
    m: usize,
    k: usize,
    has_q8k: bool,
    has_q8_0: bool,
    #[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
    has_act_ime: bool,
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    has_q8_0_i8mm: bool,
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    has_q8k_i8mm: bool,
    q8k: Vec<BlockQ8K>,
    q8_0: Vec<BlockQ8_0>,
    #[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
    act_ime: QuantizedActQ8,
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    q8_0_i8mm: crate::aarch64_m5::PackedI8mmAct,
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    q8k_i8mm: crate::aarch64_m5::PackedI8mmAct,
}

impl PreQuantizedInput {
    /// Creates an empty reusable activation quantization cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks cached quantizations stale for a new token or batch without freeing capacity.
    pub fn begin_batch(&mut self, m: usize, k: usize) {
        self.m = m;
        self.k = k;
        self.has_q8k = false;
        self.has_q8_0 = false;
        #[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
        {
            self.has_act_ime = false;
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            self.has_q8_0_i8mm = false;
            self.has_q8k_i8mm = false;
        }
    }

    /// Pre-quantizes `[m, k]` activations into `BlockQ8K` (or skips if already cached).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] when `k % 256 != 0` or `inputs.len() != m * k`.
    pub fn prepare_q8k(
        &mut self,
        inputs: &[f32],
        m: usize,
        k: usize,
    ) -> Result<&[BlockQ8K], K3Error> {
        if self.m != m || self.k != k {
            self.begin_batch(m, k);
        } else if self.has_q8k {
            return Ok(&self.q8k);
        }
        validate_batch_dims("PreQuantizedInput::prepare_q8k", inputs.len(), m, k, 256)?;
        let b_per_row = k / 256;
        self.q8k.resize(m * b_per_row, BlockQ8K::ZERO);
        for tok in 0..m {
            let x_row = &inputs[tok * k..(tok + 1) * k];
            let q_row = &mut self.q8k[tok * b_per_row..(tok + 1) * b_per_row];
            quantize_row_q8_k(x_row, q_row)?;
        }
        self.has_q8k = true;
        Ok(&self.q8k)
    }

    /// Pre-quantizes `[m, k]` activations into `BlockQ8_0` (or skips if already cached).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] when `k % 32 != 0` or `inputs.len() != m * k`.
    pub fn prepare_q8_0(
        &mut self,
        inputs: &[f32],
        m: usize,
        k: usize,
    ) -> Result<&[BlockQ8_0], K3Error> {
        if self.m != m || self.k != k {
            self.begin_batch(m, k);
        } else if self.has_q8_0 {
            return Ok(&self.q8_0);
        }
        validate_batch_dims("PreQuantizedInput::prepare_q8_0", inputs.len(), m, k, 32)?;
        let b_per_row = k / 32;
        self.q8_0.resize(m * b_per_row, BlockQ8_0::ZERO);
        for tok in 0..m {
            let x_row = &inputs[tok * k..(tok + 1) * k];
            let q_row = &mut self.q8_0[tok * b_per_row..(tok + 1) * b_per_row];
            quantize_row_q8_0(x_row, q_row)?;
        }
        self.has_q8_0 = true;
        Ok(&self.q8_0)
    }

    #[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
    pub(crate) fn prepare_act_ime(
        &mut self,
        inputs: &[f32],
        m: usize,
        k: usize,
    ) -> Result<&QuantizedActQ8, K3Error> {
        if self.m != m || self.k != k {
            self.begin_batch(m, k);
        } else if self.has_act_ime {
            return Ok(&self.act_ime);
        }
        self.act_ime.quantize_into(inputs, m, k)?;
        self.has_act_ime = true;
        Ok(&self.act_ime)
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    pub(crate) fn prepare_q8_0_and_i8mm(
        &mut self,
        inputs: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(&[BlockQ8_0], &crate::aarch64_m5::PackedI8mmAct), K3Error> {
        if self.m != m || self.k != k {
            self.begin_batch(m, k);
        }
        if !self.has_q8_0 {
            let _ = self.prepare_q8_0(inputs, m, k)?;
        }
        if !self.has_q8_0_i8mm {
            self.q8_0_i8mm.pack_q8_0(&self.q8_0, m, k / 32);
            self.has_q8_0_i8mm = true;
        }
        Ok((&self.q8_0, &self.q8_0_i8mm))
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    pub(crate) fn prepare_q8k_and_i8mm(
        &mut self,
        inputs: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(&[BlockQ8K], &crate::aarch64_m5::PackedI8mmAct), K3Error> {
        if self.m != m || self.k != k {
            self.begin_batch(m, k);
        }
        if !self.has_q8k {
            let _ = self.prepare_q8k(inputs, m, k)?;
        }
        if !self.has_q8k_i8mm {
            self.q8k_i8mm.pack_q8k(&self.q8k, m, k / 256);
            self.has_q8k_i8mm = true;
        }
        Ok((&self.q8k, &self.q8k_i8mm))
    }
}

fn validate_batch_dims(
    name: &str,
    inputs_len: usize,
    m: usize,
    k: usize,
    align: usize,
) -> Result<(), K3Error> {
    if m == 0 || k == 0 || inputs_len != m * k || k % align != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: name.to_owned(),
            offset: 0,
            byte_len: inputs_len * size_of::<f32>(),
            buffer_len: m * k * size_of::<f32>(),
            reason: format!(
                "{name}: invalid batch m={m}, k={k} (align {align}), inputs len={inputs_len}"
            ),
        });
    }
    Ok(())
}

#[inline]
const fn quant_uses_q8k(quant: QuantType) -> Option<bool> {
    match quant {
        QuantType::Q4_K_M
        | QuantType::Q5_K
        | QuantType::Q6_K
        | QuantType::Q2_K
        | QuantType::Q3_K
        | QuantType::TQ1_0
        | QuantType::TQ2_0
        | QuantType::IQ2_XXS
        | QuantType::IQ2_XS
        | QuantType::IQ2_S
        | QuantType::IQ3_XXS
        | QuantType::IQ3_S
        | QuantType::IQ1_S
        | QuantType::IQ1_M
        | QuantType::IQ4_XS => Some(true),
        QuantType::Q4_0
        | QuantType::Q4_1
        | QuantType::Q5_0
        | QuantType::Q5_1
        | QuantType::Q8_0
        | QuantType::IQ4_NL
        | QuantType::I2_S => Some(false),
        QuantType::F32
        | QuantType::F16
        | QuantType::BF16
        | QuantType::NVFP4
        | QuantType::MXFP8
        | QuantType::Q8_1
        | QuantType::MXFP4 => None,
    }
}

#[cfg(all(not(miri), not(target_arch = "aarch64")))]
#[inline]
fn adaptive_n_chunk(n: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    n.div_ceil(threads * 6).max(32).next_multiple_of(8)
}

#[cfg(not(miri))]
#[repr(transparent)]
#[derive(Clone, Copy)]
struct SendMutF32Ptr(*mut f32);

// SAFETY: `dispatch_adaptive_n_chunks` assigns strictly disjoint `[n_start..n_start + n_len]`
// column ranges per Rayon worker within `[0..m, 0..n]`, so concurrent writes never alias.
#[cfg(not(miri))]
unsafe impl Send for SendMutF32Ptr {}
// SAFETY: Same disjoint-column invariant as `Send` above.
#[cfg(not(miri))]
unsafe impl Sync for SendMutF32Ptr {}

#[cfg(not(miri))]
#[derive(Clone, Copy)]
struct DisjointColOut {
    ptr: SendMutF32Ptr,
    m: usize,
    n: usize,
}

enum GemmDst<'a> {
    Slice {
        buf: &'a mut [f32],
        stride: usize,
    },
    #[cfg(not(miri))]
    DisjointCol {
        base: *mut f32,
        n_start: usize,
        n_len: usize,
        stride: usize,
        m: usize,
    },
}

impl GemmDst<'_> {
    #[inline]
    fn copy_row_slice(&mut self, tok: usize, col_off: usize, src: &[f32]) {
        match self {
            Self::Slice { buf, stride } => {
                let off = tok * *stride + col_off;
                buf[off..off + src.len()].copy_from_slice(src);
            }
            #[cfg(not(miri))]
            Self::DisjointCol {
                base,
                n_start,
                n_len,
                stride,
                m,
            } => {
                assert!(
                    tok < *m && *n_start + *n_len <= *stride && col_off + src.len() <= *n_len,
                    "GemmDst::DisjointCol write out of bounds: tok={tok}/{m}, n_start={n_start}, col_off={col_off}, len={}, n_len={n_len}, stride={stride}",
                    src.len()
                );
                // SAFETY: `dispatch_adaptive_n_chunks` assigns disjoint `[n_start..n_start + n_len]`
                // column ranges per Rayon worker within `[0..m, 0..stride]`, so writes do not alias.
                unsafe {
                    let dst_ptr = base.add(tok * *stride + *n_start + col_off);
                    core::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
                }
            }
        }
    }

    #[inline]
    fn set_scalar(&mut self, tok: usize, col_off: usize, val: f32) {
        self.copy_row_slice(tok, col_off, core::slice::from_ref(&val));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    #[inline]
    fn panel_ptr_and_stride(
        &mut self,
        col_off: usize,
        m: usize,
        sub_n: usize,
    ) -> (*mut f32, usize) {
        match self {
            Self::Slice { buf, stride } => {
                assert!(m > 0 && col_off + sub_n <= *stride && buf.len() >= m * *stride);
                // SAFETY: `col_off` within exclusive mutable `buf` row stride.
                (unsafe { buf.as_mut_ptr().add(col_off) }, *stride)
            }
            Self::DisjointCol {
                base,
                n_start,
                n_len,
                stride,
                m: dm,
            } => {
                assert!(m <= *dm && *n_start + *n_len <= *stride && col_off + sub_n <= *n_len);
                // SAFETY: Disjoint column range owned exclusively by this Rayon worker.
                (unsafe { base.add(*n_start + col_off) }, *stride)
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
#[inline]
pub(crate) fn dequant_row_aarch64_fast(
    tensor_name: &str,
    quant: QuantType,
    row_bytes: &[u8],
    k: usize,
    i2_s_scale: f32,
    out: &mut [f32],
) -> Result<(), K3Error> {
    match quant {
        QuantType::F32 => {
            crate::aarch64_m5::dequantize_f32_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::F16 => {
            crate::aarch64_m5::dequantize_f16_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::BF16 => {
            crate::aarch64_m5::dequantize_bf16_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::Q8_0 => {
            crate::aarch64_m5::dequantize_q8_0_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::Q4_0 => {
            crate::aarch64_m5::dequantize_q4_0_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::Q5_0 => {
            crate::aarch64_m5::dequantize_q5_0_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::Q4_K_M => {
            crate::aarch64_m5::dequantize_q4_k_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::Q5_K => {
            crate::aarch64_m5::dequantize_q5_k_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::Q6_K => {
            crate::aarch64_m5::dequantize_q6_k_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::TQ2_0 => {
            crate::aarch64_m5::dequantize_tq2_0_row_neon(row_bytes, out);
            Ok(())
        }
        QuantType::I2_S => {
            crate::aarch64_m5::dequantize_i2_s_row_neon(row_bytes, i2_s_scale, out);
            Ok(())
        }
        _ => dequantize_packed_row_bytes(tensor_name, quant, row_bytes, k, i2_s_scale, out),
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
const AARCH64_MIN_PAR_BYTES: usize = 24_576;

#[cfg_attr(
    miri,
    expect(unused_variables, reason = "rayon threshold not needed under miri")
)]
fn dispatch_adaptive_n_chunks<F>(
    output: &mut [f32],
    m: usize,
    n: usize,
    compute_n_tile: F,
) -> Result<(), K3Error>
where
    F: Fn(usize, usize, &mut GemmDst<'_>) -> Result<(), K3Error> + Sync,
{
    dispatch_adaptive_n_chunks_with_bytes(output, m, n, 0, compute_n_tile)
}

#[cfg_attr(
    miri,
    expect(unused_variables, reason = "rayon threshold not needed under miri")
)]
fn dispatch_adaptive_n_chunks_with_bytes<F>(
    output: &mut [f32],
    m: usize,
    n: usize,
    row_bytes: usize,
    compute_n_tile: F,
) -> Result<(), K3Error>
where
    F: Fn(usize, usize, &mut GemmDst<'_>) -> Result<(), K3Error> + Sync,
{
    #[cfg(not(miri))]
    if (n >= 128 || m.saturating_mul(n) >= 256) && rayon::current_num_threads() > 1 {
        let threads = rayon::current_num_threads().max(1);
        let chunk_sz = {
            #[cfg(target_arch = "aarch64")]
            {
                if row_bytes > 0 {
                    let work_bytes = n.saturating_mul(row_bytes).saturating_mul(m.clamp(1, 8));
                    if work_bytes < AARCH64_MIN_PAR_BYTES {
                        let mut dst = GemmDst::Slice {
                            buf: output,
                            stride: n,
                        };
                        return compute_n_tile(0, n, &mut dst);
                    }
                    n.div_ceil(threads * 4).clamp(16, 128).next_multiple_of(8)
                } else {
                    n.div_ceil(threads * 4).clamp(16, 128).next_multiple_of(8)
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = (row_bytes, threads);
                adaptive_n_chunk(n)
            }
        };
        if n > chunk_sz || (row_bytes == 0 && m * n >= 64) {
            let n_chunks = n.div_ceil(chunk_sz);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let out_desc = DisjointColOut {
                    ptr: SendMutF32Ptr(output.as_mut_ptr()),
                    m,
                    n,
                };
                if let Some(res) =
                    crate::aarch64_m5::try_spin_parallel_tiles_try(threads, n_chunks, |c_idx| {
                        let d = out_desc;
                        let n_start = c_idx * chunk_sz;
                        let chunk_n = (d.n - n_start).min(chunk_sz);
                        assert!(n_start + chunk_n <= d.n);
                        let mut dst = GemmDst::DisjointCol {
                            base: d.ptr.0,
                            n_start,
                            n_len: chunk_n,
                            stride: d.n,
                            m: d.m,
                        };
                        compute_n_tile(n_start, chunk_n, &mut dst)
                    })
                {
                    return res;
                }
            }
            if m == 1 {
                output.par_chunks_mut(chunk_sz).enumerate().try_for_each(
                    |(c_idx, out_chunk)| {
                        let chunk_n = out_chunk.len();
                        let mut dst = GemmDst::Slice {
                            buf: out_chunk,
                            stride: chunk_n,
                        };
                        compute_n_tile(c_idx * chunk_sz, chunk_n, &mut dst)
                    },
                )?;
                return Ok(());
            }
            let out_desc = DisjointColOut {
                ptr: SendMutF32Ptr(output.as_mut_ptr()),
                m,
                n,
            };
            (0..n_chunks).into_par_iter().try_for_each(|c_idx| {
                let d = out_desc;
                let n_start = c_idx * chunk_sz;
                let chunk_n = (d.n - n_start).min(chunk_sz);
                assert!(n_start + chunk_n <= d.n);
                let mut dst = GemmDst::DisjointCol {
                    base: d.ptr.0,
                    n_start,
                    n_len: chunk_n,
                    stride: d.n,
                    m: d.m,
                };
                compute_n_tile(n_start, chunk_n, &mut dst)
            })?;
            return Ok(());
        }
    }

    let mut dst = GemmDst::Slice {
        buf: output,
        stride: n,
    };
    compute_n_tile(0, n, &mut dst)
}

/// Computes batched/single matrix multiplication using a caller-owned [`PreQuantizedInput`]
/// cache to avoid re-quantizing shared activations (`Q/K/V`, `gate/up`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid shapes or [`K3Error::CapabilityMismatch`] on
/// unsupported quant formats (`Q8_1`, `MXFP4`).
#[expect(
    clippy::too_many_lines,
    reason = "dispatches M=1 GEMV, X100 Q8 RVV GEMM, A100 IME GEMM, and dense float fallback cleanly"
)]
pub fn matmul_prequant_q8_parallel(
    output: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    prequant: &mut PreQuantizedInput,
    m: usize,
) -> Result<(), K3Error> {
    let quant = weights.quant();
    if matches!(quant, QuantType::Q8_1 | QuantType::MXFP4) {
        return Err(K3Error::unsupported_tensor_quant(
            "matmul",
            weights.name(),
            quant,
        ));
    }
    if m == 0
        || inputs.is_empty()
        || output.is_empty()
        || inputs.len() % m != 0
        || output.len() % m != 0
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "matmul_prequant_q8_parallel".to_owned(),
            offset: 0,
            byte_len: size_of_val(output),
            buffer_len: size_of_val(inputs),
            reason: format!(
                "invalid batch m={m}, output len={}, inputs len={}",
                output.len(),
                inputs.len()
            ),
        });
    }
    let n = output.len() / m;
    let k = inputs.len() / m;
    let _ = validate_quant_matvec_dimensions(quant, n, weights, k)?;

    if m == 1 {
        return match quant {
            QuantType::F16 => vec_dot_f16(output, weights, inputs),
            QuantType::BF16 => vec_dot_bf16(output, weights, inputs),
            QuantType::F32 => {
                let raw = weights.as_bytes();
                let stride = k * 4;
                dispatch_adaptive_n_chunks_with_bytes(
                    output,
                    1,
                    n,
                    stride,
                    |n_start, chunk_n, dst| {
                        #[cfg(all(target_arch = "aarch64", not(miri)))]
                        {
                            let mut row_idx = 0_usize;
                            while row_idx + 4 <= chunk_n {
                                let b0 = (n_start + row_idx) * stride;
                                let dots = crate::aarch64_m5::dot_f32_bytes_4row_neon(
                                    &raw[b0..b0 + stride],
                                    &raw[b0 + stride..b0 + 2 * stride],
                                    &raw[b0 + 2 * stride..b0 + 3 * stride],
                                    &raw[b0 + 3 * stride..b0 + 4 * stride],
                                    inputs,
                                );
                                dst.copy_row_slice(0, row_idx, &dots);
                                row_idx += 4;
                            }
                            while row_idx < chunk_n {
                                let b = (n_start + row_idx) * stride;
                                dst.set_scalar(
                                    0,
                                    row_idx,
                                    crate::aarch64_m5::dot_f32_bytes_row_neon(
                                        &raw[b..b + stride],
                                        inputs,
                                    ),
                                );
                                row_idx += 1;
                            }
                            Ok(())
                        }
                        #[cfg(any(not(target_arch = "aarch64"), miri))]
                        {
                            const K_TILE: usize = 256;
                            let mut w_tile = [[0.0_f32; K_TILE]; 4];
                            let mut row_idx = 0_usize;
                            while row_idx < chunk_n {
                                let r_rem = (chunk_n - row_idx).min(4);
                                let mut acc = [0.0_f32; 4];
                                let mut col = 0_usize;
                                while col < k {
                                    let c_len = (k - col).min(K_TILE);
                                    let c_bytes = c_len * 4;
                                    let c_off = col * 4;
                                    for (j, w_slot) in w_tile.iter_mut().enumerate().take(r_rem) {
                                        let row_off = (n_start + row_idx + j) * stride + c_off;
                                        dequantize_packed_row_bytes(
                                            weights.name(),
                                            QuantType::F32,
                                            &raw[row_off..row_off + c_bytes],
                                            c_len,
                                            1.0,
                                            &mut w_slot[..c_len],
                                        )?;
                                    }
                                    let x_slice = &inputs[col..col + c_len];
                                    if r_rem == 4 {
                                        let dots = dot_f32_4row_dispatch(
                                            &w_tile[0][..c_len],
                                            &w_tile[1][..c_len],
                                            &w_tile[2][..c_len],
                                            &w_tile[3][..c_len],
                                            x_slice,
                                        );
                                        for j in 0..4 {
                                            acc[j] += dots[j];
                                        }
                                    } else {
                                        for (j, w_slot) in w_tile.iter().enumerate().take(r_rem) {
                                            acc[j] += dot_f32_dispatch(&w_slot[..c_len], x_slice);
                                        }
                                    }
                                    col += c_len;
                                }
                                dst.copy_row_slice(0, row_idx, &acc[..r_rem]);
                                row_idx += r_rem;
                            }
                            Ok(())
                        }
                    },
                )
            }
            QuantType::I2_S => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_i2_s_q8_0(output, weights, q)
            }
            QuantType::Q4_0 => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_q4_0_q8_0(output, weights, q)
            }
            QuantType::Q4_1 => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_q4_1_q8_0(output, weights, q)
            }
            QuantType::Q5_0 => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_q5_0_q8_0(output, weights, q)
            }
            QuantType::Q5_1 => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_q5_1_q8_0(output, weights, q)
            }
            QuantType::Q8_0 => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_q8_0_q8_0(output, weights, q)
            }
            QuantType::IQ4_NL => {
                let q = prequant.prepare_q8_0(inputs, 1, k)?;
                gemv_iq4_nl_q8_0(output, weights, q)
            }
            QuantType::Q2_K => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_q2_k_q8_k(output, weights, q)
            }
            QuantType::Q3_K => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_q3_k_q8_k(output, weights, q)
            }
            QuantType::Q4_K_M => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_q4_k_q8_k(output, weights, q)
            }
            QuantType::Q5_K => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_q5_k_q8_k(output, weights, q)
            }
            QuantType::Q6_K => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_q6_k_q8_k(output, weights, q)
            }
            QuantType::TQ1_0 => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_tq1_0_q8_k(output, weights, q)
            }
            QuantType::TQ2_0 => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_tq2_0_q8_k(output, weights, q)
            }
            QuantType::IQ2_XXS => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq2_xxs_q8_k(output, weights, q)
            }
            QuantType::IQ2_XS => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq2_xs_q8_k(output, weights, q)
            }
            QuantType::IQ2_S => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq2_s_q8_k(output, weights, q)
            }
            QuantType::IQ3_XXS => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq3_xxs_q8_k(output, weights, q)
            }
            QuantType::IQ3_S => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq3_s_q8_k(output, weights, q)
            }
            QuantType::IQ1_S => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq1_s_q8_k(output, weights, q)
            }
            QuantType::IQ1_M => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq1_m_q8_k(output, weights, q)
            }
            QuantType::IQ4_XS => {
                let q = prequant.prepare_q8k(inputs, 1, k)?;
                gemv_iq4_xs_q8_k(output, weights, q)
            }
            QuantType::NVFP4 => crate::microscaling::gemv_nvfp4_f32(output, weights, inputs, 1.0),
            QuantType::MXFP8 => crate::microscaling::gemv_mxfp8_f32(output, weights, inputs),
            QuantType::Q8_1 | QuantType::MXFP4 => unreachable!("rejected above"),
        };
    }

    if matches!(quant, QuantType::NVFP4) {
        return crate::microscaling::gemm_nvfp4_f32(output, weights, inputs, m, 1.0);
    }
    if matches!(quant, QuantType::MXFP8) {
        return crate::microscaling::gemm_mxfp8_f32(output, weights, inputs, m);
    }

    let raw_bytes = weights.as_bytes();
    let block_elems = quant.block_elements();
    let block_bytes = quant.block_bytes();
    let row_stride_bytes = (k / block_elems) * block_bytes;
    let payload_bytes = n * row_stride_bytes;
    let i2_s_scale = if quant == QuantType::I2_S {
        read_i2_s_trailer_scale(&raw_bytes[payload_bytes..])
    } else {
        1.0_f32
    };
    if quant == QuantType::I2_S && i2_s_scale == 0.0 {
        output.fill(0.0);
        return Ok(());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        let has_i8mm = crate::aarch64_m5::probe_aarch64_capabilities().i8mm
            && matches!(
                quant,
                QuantType::Q8_0
                    | QuantType::Q4_0
                    | QuantType::Q5_0
                    | QuantType::Q4_K_M
                    | QuantType::Q5_K
                    | QuantType::Q6_K
                    | QuantType::TQ2_0
                    | QuantType::I2_S
            );
        if quant == QuantType::Q4_0
            && m >= 8
            && n >= 512
            && k >= 512
            && (k % 32 == 0)
            && m.saturating_mul(n).saturating_mul(k) >= 64_000_000
            && crate::aarch64_m5::try_metal_q4_0_gemm_nt(
                m,
                n,
                k,
                inputs,
                raw_bytes,
                row_stride_bytes,
                output,
            )
        {
            return Ok(());
        }
        let min_quant_mps_macs = 220_000_000;
        let quant_mps_ok = m >= 16
            && n >= 512
            && k >= 256
            && m.saturating_mul(n).saturating_mul(k) >= min_quant_mps_macs
            && quant_uses_q8k(quant).is_some();
        let dense_mps_ok = match quant {
            QuantType::F16 | QuantType::BF16 => {
                m >= 16
                    && n >= 256
                    && k >= 256
                    && m.saturating_mul(n).saturating_mul(k) >= 180_000_000
            }
            QuantType::F32 => {
                m >= 64
                    && n >= 1024
                    && k >= 1024
                    && m.saturating_mul(n).saturating_mul(k) >= 1_000_000_000
            }
            _ => false,
        };
        if (quant_mps_ok || dense_mps_ok)
            && crate::aarch64_m5::try_mps_gemm_quant_nt(
                m,
                n,
                k,
                inputs,
                quant,
                raw_bytes,
                row_stride_bytes,
                i2_s_scale,
                weights.name(),
                !has_i8mm,
                output,
            )
        {
            return Ok(());
        }
        if quant == QuantType::F32
            && m >= 8
            && (raw_bytes.as_ptr() as usize) % align_of::<f32>() == 0
            && crate::is_f32_slice_finite_fast(inputs)
        {
            let elems = n.saturating_mul(k);
            // SAFETY: Alignment to `f32` and `raw_bytes.len() >= elems * 4` validated above.
            #[allow(clippy::cast_ptr_alignment)]
            let w_f32 =
                unsafe { core::slice::from_raw_parts(raw_bytes.as_ptr().cast::<f32>(), elems) };
            if crate::is_f32_slice_finite_fast(w_f32)
                && crate::aarch64_m5::sgemm_nt_accelerate_prevalidated(
                    m, n, k, inputs, w_f32, output,
                )
            {
                return Ok(());
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if m >= 4
        && crate::aarch64_m5::probe_aarch64_capabilities().i8mm
        && matches!(
            quant,
            QuantType::Q8_0
                | QuantType::Q4_0
                | QuantType::Q5_0
                | QuantType::Q4_K_M
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::TQ2_0
                | QuantType::I2_S
        )
    {
        let uses_q8k = matches!(
            quant,
            QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K | QuantType::TQ2_0
        );
        if uses_q8k {
            let b_per_row = k / 256;
            let (x_all, act_i8mm) = prequant.prepare_q8k_and_i8mm(inputs, m, k)?;
            return dispatch_adaptive_n_chunks_with_bytes(
                output,
                m,
                n,
                row_stride_bytes,
                |n_start, chunk_n, dst| {
                    let write_tile =
                        |r_off: usize, mt_start: usize, tiles: &[[f32; 64]], win_mts: usize| {
                            for (w, tile) in tiles.iter().enumerate().take(win_mts) {
                                let m_base = (mt_start + w) * 8;
                                let active_m = (m - m_base).min(8);
                                for i in 0..active_m {
                                    dst.copy_row_slice(m_base + i, r_off, &tile[i * 8..i * 8 + 8]);
                                }
                            }
                        };
                    // SAFETY: `i8mm` verified above; `raw_bytes` covers `n * row_stride_bytes`;
                    // `act_i8mm` matches `(m, b_per_row)`.
                    let aligned = unsafe {
                        match quant {
                            QuantType::Q4_K_M => crate::aarch64_m5::gemm_q4_k_i8mm_8row_chunk(
                                raw_bytes,
                                row_stride_bytes,
                                n_start,
                                chunk_n,
                                b_per_row,
                                act_i8mm,
                                write_tile,
                            ),
                            QuantType::Q5_K => crate::aarch64_m5::gemm_q5_k_i8mm_8row_chunk(
                                raw_bytes,
                                row_stride_bytes,
                                n_start,
                                chunk_n,
                                b_per_row,
                                act_i8mm,
                                write_tile,
                            ),
                            QuantType::Q6_K => crate::aarch64_m5::gemm_q6_k_i8mm_8row_chunk(
                                raw_bytes,
                                row_stride_bytes,
                                n_start,
                                chunk_n,
                                b_per_row,
                                act_i8mm,
                                write_tile,
                            ),
                            QuantType::TQ2_0 => crate::aarch64_m5::gemm_tq2_0_i8mm_8row_chunk(
                                raw_bytes,
                                row_stride_bytes,
                                n_start,
                                chunk_n,
                                b_per_row,
                                act_i8mm,
                                write_tile,
                            ),
                            _ => unreachable!(),
                        }
                    };
                    if aligned < chunk_n {
                        let tail_n = chunk_n - aligned;
                        let tail_start = n_start + aligned;
                        let mut tail_dst = match dst {
                            GemmDst::Slice { buf, stride } => GemmDst::Slice {
                                buf: &mut buf[aligned..],
                                stride: *stride,
                            },
                            GemmDst::DisjointCol {
                                base,
                                n_start: dn,
                                n_len,
                                stride,
                                m: dm,
                            } => GemmDst::DisjointCol {
                                base: *base,
                                n_start: *dn + aligned,
                                n_len: *n_len - aligned,
                                stride: *stride,
                                m: *dm,
                            },
                        };
                        execute_q8k_gemm_chunk(
                            quant,
                            raw_bytes,
                            row_stride_bytes,
                            tail_start,
                            tail_n,
                            m,
                            b_per_row,
                            x_all,
                            &mut tail_dst,
                        );
                    }
                    Ok(())
                },
            );
        }
        let b_per_row = k / 32;
        let (x_all, act_i8mm) = prequant.prepare_q8_0_and_i8mm(inputs, m, k)?;
        return dispatch_adaptive_n_chunks_with_bytes(
            output,
            m,
            n,
            row_stride_bytes,
            |n_start, chunk_n, dst| {
                let write_tile =
                    |r_off: usize, mt_start: usize, tiles: &[[f32; 64]], win_mts: usize| {
                        for (w, tile) in tiles.iter().enumerate().take(win_mts) {
                            let m_base = (mt_start + w) * 8;
                            let active_m = (m - m_base).min(8);
                            for i in 0..active_m {
                                dst.copy_row_slice(m_base + i, r_off, &tile[i * 8..i * 8 + 8]);
                            }
                        }
                    };
                // SAFETY: `i8mm` verified above; `raw_bytes` covers `n * row_stride_bytes`;
                // `act_i8mm` matches `(m, b_per_row)`.
                let aligned = unsafe {
                    match quant {
                        QuantType::Q8_0 => crate::aarch64_m5::gemm_q8_0_i8mm_8row_chunk(
                            raw_bytes,
                            row_stride_bytes,
                            n_start,
                            chunk_n,
                            b_per_row,
                            act_i8mm,
                            write_tile,
                        ),
                        QuantType::Q4_0 => crate::aarch64_m5::gemm_q4_0_i8mm_8row_chunk(
                            raw_bytes,
                            row_stride_bytes,
                            n_start,
                            chunk_n,
                            b_per_row,
                            act_i8mm,
                            write_tile,
                        ),
                        QuantType::Q5_0 => crate::aarch64_m5::gemm_q5_0_i8mm_8row_chunk(
                            raw_bytes,
                            row_stride_bytes,
                            n_start,
                            chunk_n,
                            b_per_row,
                            act_i8mm,
                            write_tile,
                        ),
                        QuantType::I2_S => crate::aarch64_m5::gemm_i2_s_i8mm_8row_chunk(
                            raw_bytes,
                            row_stride_bytes,
                            i2_s_scale,
                            n_start,
                            chunk_n,
                            b_per_row,
                            act_i8mm,
                            write_tile,
                        ),
                        _ => unreachable!(),
                    }
                };
                if aligned < chunk_n {
                    let tail_n = chunk_n - aligned;
                    let tail_start = n_start + aligned;
                    let mut tail_dst = match dst {
                        GemmDst::Slice { buf, stride } => GemmDst::Slice {
                            buf: &mut buf[aligned..],
                            stride: *stride,
                        },
                        GemmDst::DisjointCol {
                            base,
                            n_start: dn,
                            n_len,
                            stride,
                            m: dm,
                        } => GemmDst::DisjointCol {
                            base: *base,
                            n_start: *dn + aligned,
                            n_len: *n_len - aligned,
                            stride: *stride,
                            m: *dm,
                        },
                    };
                    execute_q8_0_gemm_chunk(
                        quant,
                        raw_bytes,
                        row_stride_bytes,
                        i2_s_scale,
                        tail_start,
                        tail_n,
                        m,
                        b_per_row,
                        x_all,
                        &mut tail_dst,
                    );
                }
                Ok(())
            },
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        let dense_ok = m >= 2 && matches!(quant, QuantType::F32 | QuantType::F16 | QuantType::BF16);
        let quant_ok = m >= 16 && quant_uses_q8k(quant).is_some();
        if (dense_ok || quant_ok)
            && n >= 8
            && k >= 16
            && crate::aarch64_m5::is_slice_finite_neon(&inputs[..m * k])
        {
            if quant == QuantType::F32
                && raw_bytes.as_ptr() as usize % align_of::<f32>() == 0
                && raw_bytes.len() >= n * k * 4
            {
                // SAFETY: Alignment and byte length verified immediately above.
                #[allow(clippy::cast_ptr_alignment)]
                let w_f32 =
                    unsafe { core::slice::from_raw_parts(raw_bytes.as_ptr().cast::<f32>(), n * k) };
                if crate::aarch64_m5::is_slice_finite_neon(w_f32)
                    && crate::aarch64_m5::sgemm_nt_accelerate_prevalidated_b(
                        m, n, k, inputs, w_f32, output,
                    )
                {
                    return Ok(());
                }
            }
            let par_blas = rayon::current_num_threads() > 1;
            let _blas_guard = par_blas.then(crate::aarch64_m5::SingleThreadedBlasGuard::enter);
            dispatch_adaptive_n_chunks_with_bytes(
                output,
                m,
                n,
                row_stride_bytes,
                |n_start, chunk_n, dst| {
                    thread_local! {
                        static TLS_DEQUANT_W: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
                    }
                    let max_panel = 256_usize.min(chunk_n);
                    let mut run_panel = |w_buf: &mut Vec<f32>| -> Result<(), K3Error> {
                        w_buf.resize(max_panel * k, 0.0_f32);
                        let mut sub_off = 0_usize;
                        while sub_off < chunk_n {
                            let rem = chunk_n - sub_off;
                            let sub_n = if rem > max_panel && rem - max_panel < 8 {
                                max_panel - 8
                            } else {
                                rem.min(max_panel)
                            };
                            for r in 0..sub_n {
                                let rb = &raw_bytes[(n_start + sub_off + r) * row_stride_bytes
                                    ..(n_start + sub_off + r + 1) * row_stride_bytes];
                                let w_row = &mut w_buf[r * k..(r + 1) * k];
                                dequant_row_aarch64_fast(
                                    weights.name(),
                                    quant,
                                    rb,
                                    k,
                                    i2_s_scale,
                                    w_row,
                                )?;
                            }
                            if sub_n < 8 {
                                for tok in 0..m {
                                    let x_row = &inputs[tok * k..(tok + 1) * k];
                                    for r in 0..sub_n {
                                        let val =
                                            dot_f32_dispatch(&w_buf[r * k..(r + 1) * k], x_row);
                                        dst.set_scalar(tok, sub_off + r, val);
                                    }
                                }
                            } else {
                                let (c_ptr, ldc) = dst.panel_ptr_and_stride(sub_off, m, sub_n);
                                // SAFETY: `inputs` and `w_buf` are verified/clamped finite, lengths
                                // cover `[m, k]` and `[sub_n, k]`, and `dst` guarantees disjoint panel.
                                let ok = unsafe {
                                    crate::aarch64_m5::sgemm_nt_accelerate_prevalidated_ldc(
                                        m,
                                        sub_n,
                                        k,
                                        inputs.as_ptr(),
                                        k,
                                        w_buf.as_ptr(),
                                        k,
                                        c_ptr,
                                        ldc,
                                    )
                                };
                                if !ok {
                                    return Err(K3Error::CapabilityMismatch {
                                        architecture: "aarch64".to_owned(),
                                        reason: "cblas_sgemm rejected panel dimensions".to_owned(),
                                    });
                                }
                            }
                            sub_off += sub_n;
                        }
                        Ok(())
                    };
                    if let Ok(res) = TLS_DEQUANT_W.try_with(|cell| {
                        if let Ok(mut buf) = cell.try_borrow_mut() {
                            Some(run_panel(&mut buf))
                        } else {
                            None
                        }
                    }) && let Some(inner) = res
                    {
                        return inner;
                    }
                    let mut local = Vec::new();
                    run_panel(&mut local)
                },
            )?;
            return Ok(());
        }
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if crate::ime::should_use_ime_for_batch(m) && quant_uses_q8k(quant).is_some() {
            let act_ime = prequant.prepare_act_ime(inputs, m, k)?;
            return dispatch_adaptive_n_chunks(output, m, n, |n_start, chunk_n, dst| {
                execute_ime_gemm_chunk_dst(
                    quant,
                    raw_bytes,
                    row_stride_bytes,
                    i2_s_scale,
                    n_start,
                    chunk_n,
                    act_ime,
                    dst,
                );
                Ok(())
            });
        }
    }

    match quant_uses_q8k(quant) {
        Some(true) => {
            let x_all = prequant.prepare_q8k(inputs, m, k)?;
            let b_per_row = k / 256;
            dispatch_adaptive_n_chunks(output, m, n, |n_start, chunk_n, dst| {
                execute_q8k_gemm_chunk(
                    quant,
                    raw_bytes,
                    row_stride_bytes,
                    n_start,
                    chunk_n,
                    m,
                    b_per_row,
                    x_all,
                    dst,
                );
                Ok(())
            })
        }
        Some(false) => {
            let x_all = prequant.prepare_q8_0(inputs, m, k)?;
            let b_per_row = k / 32;
            dispatch_adaptive_n_chunks(output, m, n, |n_start, chunk_n, dst| {
                execute_q8_0_gemm_chunk(
                    quant,
                    raw_bytes,
                    row_stride_bytes,
                    i2_s_scale,
                    n_start,
                    chunk_n,
                    m,
                    b_per_row,
                    x_all,
                    dst,
                );
                Ok(())
            })
        }
        None => {
            // F16 / BF16 batched dense path
            dispatch_adaptive_n_chunks(output, m, n, |n_start, chunk_n, dst| {
                const K_TILE: usize = 256;
                let mut w_tile = [[0.0_f32; K_TILE]; 4];
                let mut m_start = 0_usize;
                while m_start < m {
                    let m_tile = (m - m_start).min(8);
                    let mut row_idx = 0_usize;
                    while row_idx < chunk_n {
                        let r_rem = (chunk_n - row_idx).min(4);
                        let mut acc = [[0.0_f32; 4]; 8];
                        let mut col = 0_usize;
                        while col < k {
                            let c_len = (k - col).min(K_TILE);
                            let c_bytes = (c_len / block_elems) * block_bytes;
                            let c_blk_off = (col / block_elems) * block_bytes;
                            for (j, w_slot) in w_tile.iter_mut().enumerate().take(r_rem) {
                                let row_off =
                                    (n_start + row_idx + j) * row_stride_bytes + c_blk_off;
                                dequantize_packed_row_bytes(
                                    weights.name(),
                                    quant,
                                    &raw_bytes[row_off..row_off + c_bytes],
                                    c_len,
                                    1.0,
                                    &mut w_slot[..c_len],
                                )?;
                            }
                            for (tok, row_acc) in acc.iter_mut().enumerate().take(m_tile) {
                                let x_off = (m_start + tok) * k + col;
                                let x_slice = &inputs[x_off..x_off + c_len];
                                if r_rem == 4 {
                                    let dots = dot_f32_4row_dispatch(
                                        &w_tile[0][..c_len],
                                        &w_tile[1][..c_len],
                                        &w_tile[2][..c_len],
                                        &w_tile[3][..c_len],
                                        x_slice,
                                    );
                                    for j in 0..4 {
                                        row_acc[j] += dots[j];
                                    }
                                } else {
                                    for (j, w_slot) in w_tile.iter().enumerate().take(r_rem) {
                                        row_acc[j] += dot_f32_dispatch(&w_slot[..c_len], x_slice);
                                    }
                                }
                            }
                            col += c_len;
                        }
                        for (tok, row_acc) in acc.iter().enumerate().take(m_tile) {
                            dst.copy_row_slice(m_start + tok, row_idx, &row_acc[..r_rem]);
                        }
                        row_idx += r_rem;
                    }
                    m_start += m_tile;
                }
                Ok(())
            })
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper dispatching 4-row integer Q8K batch products across all K/IQ/TQ types"
)]
fn execute_q8k_gemm_chunk(
    quant: QuantType,
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    n_start: usize,
    chunk_n: usize,
    m: usize,
    b_per_row: usize,
    x_all: &[BlockQ8K],
    dst: &mut GemmDst<'_>,
) {
    const M_TILE: usize = 8;
    type Fn4 = fn(&[u8], &[u8], &[u8], &[u8], &[BlockQ8K]) -> [f32; 4];
    type Fn1 = fn(&[u8], &[BlockQ8K]) -> f32;
    let (k4, k1): (Fn4, Fn1) = match quant {
        QuantType::Q4_K_M => (dot_q4_k_q8_k_4row_dispatch, dot_q4_k_q8_k_row_dispatch),
        QuantType::Q5_K => (dot_q5_k_q8_k_4row_dispatch, dot_q5_k_q8_k_row_dispatch),
        QuantType::Q6_K => (dot_q6_k_q8_k_4row_dispatch, dot_q6_k_q8_k_row_dispatch),
        QuantType::Q2_K => (dot_q2_k_q8_k_4row, dot_q2_k_q8_k_row),
        QuantType::Q3_K => (dot_q3_k_q8_k_4row, dot_q3_k_q8_k_row),
        QuantType::TQ1_0 => (dot_tq1_0_q8_k_4row, dot_tq1_0_q8_k_row),
        QuantType::TQ2_0 => (dot_tq2_0_q8_k_4row, dot_tq2_0_q8_k_row),
        QuantType::IQ2_XXS => (dot_iq2_xxs_q8_k_4row, dot_iq2_xxs_q8_k_row),
        QuantType::IQ2_XS => (dot_iq2_xs_q8_k_4row, dot_iq2_xs_q8_k_row),
        QuantType::IQ2_S => (dot_iq2_s_q8_k_4row, dot_iq2_s_q8_k_row),
        QuantType::IQ3_XXS => (dot_iq3_xxs_q8_k_4row, dot_iq3_xxs_q8_k_row),
        QuantType::IQ3_S => (dot_iq3_s_q8_k_4row, dot_iq3_s_q8_k_row),
        QuantType::IQ1_S => (dot_iq1_s_q8_k_4row, dot_iq1_s_q8_k_row),
        QuantType::IQ1_M => (dot_iq1_m_q8_k_4row, dot_iq1_m_q8_k_row),
        QuantType::IQ4_XS => (dot_iq4_xs_q8_k_4row, dot_iq4_xs_q8_k_row),
        _ => unreachable!("handled by quant_uses_q8k"),
    };

    let mut m_start = 0_usize;
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if quant == QuantType::Q4_K_M && m >= 4 {
        while m_start + 4 <= m {
            let mut row_idx = 0_usize;
            while row_idx + 4 <= chunk_n {
                let base = (n_start + row_idx) * row_stride_bytes;
                let r0 = &raw_bytes[base..base + row_stride_bytes];
                let r1 = &raw_bytes[base + row_stride_bytes..base + 2 * row_stride_bytes];
                let r2 = &raw_bytes[base + 2 * row_stride_bytes..base + 3 * row_stride_bytes];
                let r3 = &raw_bytes[base + 3 * row_stride_bytes..base + 4 * row_stride_bytes];
                let tile = dot_q4_k_q8_k_4row_4tok_v256(r0, r1, r2, r3, x_all, m_start, b_per_row);
                for (t, row_vals) in tile.iter().enumerate() {
                    dst.copy_row_slice(m_start + t, row_idx, row_vals);
                }
                row_idx += 4;
            }
            while row_idx < chunk_n {
                let base = (n_start + row_idx) * row_stride_bytes;
                let r = &raw_bytes[base..base + row_stride_bytes];
                let dots = dot_q4_k_q8_k_1row_4tok(r, x_all, m_start, b_per_row);
                for (t, &val) in dots.iter().enumerate() {
                    dst.set_scalar(m_start + t, row_idx, val);
                }
                row_idx += 1;
            }
            m_start += 4;
        }
    }

    while m_start < m {
        let m_end = (m_start + M_TILE).min(m);
        let mut row_idx = 0_usize;
        while row_idx + 4 <= chunk_n {
            let base = (n_start + row_idx) * row_stride_bytes;
            let r0 = &raw_bytes[base..base + row_stride_bytes];
            let r1 = &raw_bytes[base + row_stride_bytes..base + 2 * row_stride_bytes];
            let r2 = &raw_bytes[base + 2 * row_stride_bytes..base + 3 * row_stride_bytes];
            let r3 = &raw_bytes[base + 3 * row_stride_bytes..base + 4 * row_stride_bytes];
            for tok in m_start..m_end {
                let x_tok = &x_all[tok * b_per_row..(tok + 1) * b_per_row];
                let dots = k4(r0, r1, r2, r3, x_tok);
                dst.copy_row_slice(tok, row_idx, &dots);
            }
            row_idx += 4;
        }
        while row_idx < chunk_n {
            let base = (n_start + row_idx) * row_stride_bytes;
            let r = &raw_bytes[base..base + row_stride_bytes];
            for tok in m_start..m_end {
                let x_tok = &x_all[tok * b_per_row..(tok + 1) * b_per_row];
                dst.set_scalar(tok, row_idx, k1(r, x_tok));
            }
            row_idx += 1;
        }
        m_start = m_end;
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper dispatching 4-row integer Q8_0 batch products with M-blocked tile writes"
)]
fn execute_q8_0_gemm_chunk(
    quant: QuantType,
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    i2_s_scale: f32,
    n_start: usize,
    chunk_n: usize,
    m: usize,
    b_per_row: usize,
    x_all: &[BlockQ8_0],
    dst: &mut GemmDst<'_>,
) {
    const M_TILE: usize = 8;
    type Fn4 = fn(&[u8], &[u8], &[u8], &[u8], &[BlockQ8_0]) -> [f32; 4];
    type Fn1 = fn(&[u8], &[BlockQ8_0]) -> f32;
    let (k4, k1): (Fn4, Fn1) = match quant {
        QuantType::Q4_0 => (dot_q4_0_q8_0_4row, dot_q4_0_q8_0_row),
        QuantType::Q5_0 => (dot_q5_0_q8_0_4row, dot_q5_0_q8_0_row),
        QuantType::Q8_0 => (dot_q8_0_q8_0_4row, dot_q8_0_q8_0_row),
        QuantType::Q4_1 => (dot_q4_1_q8_0_4row, dot_q4_1_q8_0_row),
        QuantType::Q5_1 => (dot_q5_1_q8_0_4row, dot_q5_1_q8_0_row),
        QuantType::IQ4_NL => (dot_iq4_nl_q8_0_4row, dot_iq4_nl_q8_0_row),
        QuantType::I2_S => (dot_i2_s_q8_0_4row, dot_i2_s_q8_0_row),
        _ => unreachable!("handled by quant_uses_q8k"),
    };

    let scale_mul = if quant == QuantType::I2_S {
        i2_s_scale
    } else {
        1.0
    };
    let mut m_start = 0_usize;
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if quant == QuantType::Q4_0 && m >= 8 {
        while m_start + 8 <= m {
            let mut row_idx = 0_usize;
            while row_idx + 4 <= chunk_n {
                let mut tile = [[0.0_f32; 4]; 8];
                for col in 0..4_usize {
                    let base = (n_start + row_idx + col) * row_stride_bytes;
                    let r = &raw_bytes[base..base + row_stride_bytes];
                    let dots = dot_q4_0_q8_0_1row_8tok(r, x_all, m_start, b_per_row);
                    for (row_vals, &d) in tile.iter_mut().zip(dots.iter()) {
                        row_vals[col] = d;
                    }
                }
                for (t, row_vals) in tile.iter().enumerate() {
                    dst.copy_row_slice(m_start + t, row_idx, row_vals);
                }
                row_idx += 4;
            }
            while row_idx < chunk_n {
                let base = (n_start + row_idx) * row_stride_bytes;
                let r = &raw_bytes[base..base + row_stride_bytes];
                let dots = dot_q4_0_q8_0_1row_8tok(r, x_all, m_start, b_per_row);
                for (t, &val) in dots.iter().enumerate() {
                    dst.set_scalar(m_start + t, row_idx, val);
                }
                row_idx += 1;
            }
            m_start += 8;
        }
    } else if quant == QuantType::Q8_0 && m >= 4 {
        while m_start + 4 <= m {
            let mut row_idx = 0_usize;
            while row_idx + 4 <= chunk_n {
                let base = (n_start + row_idx) * row_stride_bytes;
                let r0 = &raw_bytes[base..base + row_stride_bytes];
                let r1 = &raw_bytes[base + row_stride_bytes..base + 2 * row_stride_bytes];
                let r2 = &raw_bytes[base + 2 * row_stride_bytes..base + 3 * row_stride_bytes];
                let r3 = &raw_bytes[base + 3 * row_stride_bytes..base + 4 * row_stride_bytes];
                let tile = dot_q8_0_q8_0_4row_4tok_v256(r0, r1, r2, r3, x_all, m_start, b_per_row);
                for (t, row_vals) in tile.iter().enumerate() {
                    dst.copy_row_slice(m_start + t, row_idx, row_vals);
                }
                row_idx += 4;
            }
            while row_idx < chunk_n {
                let base = (n_start + row_idx) * row_stride_bytes;
                let r = &raw_bytes[base..base + row_stride_bytes];
                let dots = dot_q8_0_q8_0_1row_4tok(r, x_all, m_start, b_per_row);
                for (t, &val) in dots.iter().enumerate() {
                    dst.set_scalar(m_start + t, row_idx, val);
                }
                row_idx += 1;
            }
            m_start += 4;
        }
    }

    while m_start < m {
        let m_end = (m_start + M_TILE).min(m);
        let mut row_idx = 0_usize;
        while row_idx + 4 <= chunk_n {
            let base = (n_start + row_idx) * row_stride_bytes;
            let r0 = &raw_bytes[base..base + row_stride_bytes];
            let r1 = &raw_bytes[base + row_stride_bytes..base + 2 * row_stride_bytes];
            let r2 = &raw_bytes[base + 2 * row_stride_bytes..base + 3 * row_stride_bytes];
            let r3 = &raw_bytes[base + 3 * row_stride_bytes..base + 4 * row_stride_bytes];
            for tok in m_start..m_end {
                let x_tok = &x_all[tok * b_per_row..(tok + 1) * b_per_row];
                let mut dots = k4(r0, r1, r2, r3, x_tok);
                if (scale_mul - 1.0).abs() > f32::EPSILON {
                    for v in &mut dots {
                        *v *= scale_mul;
                    }
                }
                dst.copy_row_slice(tok, row_idx, &dots);
            }
            row_idx += 4;
        }
        while row_idx < chunk_n {
            let base = (n_start + row_idx) * row_stride_bytes;
            let r = &raw_bytes[base..base + row_stride_bytes];
            for tok in m_start..m_end {
                let x_tok = &x_all[tok * b_per_row..(tok + 1) * b_per_row];
                dst.set_scalar(tok, row_idx, k1(r, x_tok) * scale_mul);
            }
            row_idx += 1;
        }
        m_start = m_end;
    }
}

/// Unpacks one `256`-element slice (or full row tail on `128`/`32`-elem formats) across up to 8 rows
/// into `16` `8x16` `i8` B-tiles and per-chunk `(scale, min)` arrays for `A100` `smt.vmadot`.
#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "uniform 8x16 IME tile unpacker across all 22 quantized block formats"
)]
pub(crate) fn unpack_super_block_to_ime_tiles(
    quant: QuantType,
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    i2_s_scale: f32,
    row_start: usize,
    r_count: usize,
    k_elem_start: usize,
    k_elems: usize,
    b_tiles: &mut [Aligned128; IME_CHUNKS_PER_SUPER],
    w_scales16: &mut [[f32; TILE_N]; IME_CHUNKS_PER_SUPER],
    w_mins16: &mut [[f32; TILE_N]; IME_CHUNKS_PER_SUPER],
) -> bool {
    let c_chunks = k_elems / TILE_K;
    if r_count < TILE_N {
        for tile in b_tiles.iter_mut().take(c_chunks) {
            tile.0.fill(0);
        }
        for s in w_scales16.iter_mut().take(c_chunks) {
            s.fill(0.0);
        }
        for m in w_mins16.iter_mut().take(c_chunks) {
            m.fill(0.0);
        }
    }

    let mut has_any_min = false;
    let blk_elems = quant.block_elements();
    let blk_bytes = quant.block_bytes();
    let b_start = k_elem_start / blk_elems;
    let n_blks = k_elems / blk_elems;

    let mut q_i8 = [0_i8; 256];
    for j in 0..r_count {
        let row_off = (row_start + j) * row_stride_bytes;
        for bi in 0..n_blks {
            let off = row_off + (b_start + bi) * blk_bytes;
            let blk = &raw_bytes[off..off + blk_bytes];
            let chunk_base = (bi * blk_elems) / TILE_K;
            match quant {
                QuantType::Q4_0 => {
                    let d = f16_to_f32_finite(u16::from_le_bytes([blk[0], blk[1]]));
                    #[cfg(all(target_arch = "riscv64", not(miri)))]
                    {
                        let (lo_sl, hi_sl) = b_tiles[chunk_base..chunk_base + 2].split_at_mut(1);
                        let dst0 = Aligned128::slice_as_i8_mut(&mut lo_sl[..1]);
                        let dst1 = Aligned128::slice_as_i8_mut(&mut hi_sl[..1]);
                        // SAFETY: `blk[2..18]` holds 16 readable bytes; `dst0`/`dst1` hold 16 writable `i8`s at `j * 16`.
                        unsafe {
                            core::arch::asm!(
                                "vsetivli zero, 16, e8, m1, ta, ma",
                                "vle8.v v2, ({ps})",
                                "vand.vi v3, v2, 15",
                                "vadd.vi v3, v3, -8",
                                "vsrl.vi v4, v2, 4",
                                "vadd.vi v4, v4, -8",
                                "vse8.v v3, ({pd0})",
                                "vse8.v v4, ({pd1})",
                                ps = in(reg) blk[2..].as_ptr(),
                                pd0 = in(reg) dst0[j * TILE_K..].as_mut_ptr(),
                                pd1 = in(reg) dst1[j * TILE_K..].as_mut_ptr(),
                                out("v2") _, out("v3") _, out("v4") _,
                                options(nostack),
                            );
                        }
                    }
                    #[cfg(any(not(target_arch = "riscv64"), miri))]
                    {
                        for l in 0..16 {
                            let b = blk[2 + l];
                            q_i8[l] = i8::from_ne_bytes([b & 0x0f]) - 8;
                            q_i8[16 + l] = i8::from_ne_bytes([b >> 4]) - 8;
                        }
                        fill_row_chunks_2(&q_i8[..32], j, chunk_base, b_tiles);
                    }
                    w_scales16[chunk_base][j] = d;
                    w_scales16[chunk_base + 1][j] = d;
                }
                QuantType::Q4_1 => {
                    has_any_min = true;
                    let (d, mn) = unpack_q4_1_block_i8(
                        blk.try_into().expect("Q4_1 block len"),
                        (&mut q_i8[..Q4_1_BLOCK_ELEMENTS]).try_into().unwrap(),
                    );
                    fill_row_chunks_2(&q_i8[..32], j, chunk_base, b_tiles);
                    w_scales16[chunk_base][j] = d;
                    w_scales16[chunk_base + 1][j] = d;
                    w_mins16[chunk_base][j] = -mn;
                    w_mins16[chunk_base + 1][j] = -mn;
                }
                QuantType::Q5_0 => {
                    let d = unpack_q5_0_block_i8(
                        blk.try_into().expect("Q5_0 block len"),
                        (&mut q_i8[..Q5_0_BLOCK_ELEMENTS]).try_into().unwrap(),
                    );
                    fill_row_chunks_2(&q_i8[..32], j, chunk_base, b_tiles);
                    w_scales16[chunk_base][j] = d;
                    w_scales16[chunk_base + 1][j] = d;
                }
                QuantType::Q5_1 => {
                    has_any_min = true;
                    let (d, mn) = unpack_q5_1_block_i8(
                        blk.try_into().expect("Q5_1 block len"),
                        (&mut q_i8[..Q5_1_BLOCK_ELEMENTS]).try_into().unwrap(),
                    );
                    fill_row_chunks_2(&q_i8[..32], j, chunk_base, b_tiles);
                    w_scales16[chunk_base][j] = d;
                    w_scales16[chunk_base + 1][j] = d;
                    w_mins16[chunk_base][j] = -mn;
                    w_mins16[chunk_base + 1][j] = -mn;
                }
                QuantType::Q8_0 => {
                    let d = f16_to_f32_finite(u16::from_le_bytes([blk[0], blk[1]]));
                    let (lo_sl, hi_sl) = b_tiles[chunk_base..chunk_base + 2].split_at_mut(1);
                    let dst0 = &mut lo_sl[0].0[j * TILE_K..j * TILE_K + TILE_K];
                    let dst1 = &mut hi_sl[0].0[j * TILE_K..j * TILE_K + TILE_K];
                    dst0.copy_from_slice(&blk[2..18]);
                    dst1.copy_from_slice(&blk[18..34]);
                    w_scales16[chunk_base][j] = d;
                    w_scales16[chunk_base + 1][j] = d;
                }
                QuantType::IQ4_NL => {
                    let d = unpack_iq4_nl_block_i8(
                        blk.try_into().expect("IQ4_NL block len"),
                        (&mut q_i8[..IQ4_NL_BLOCK_ELEMENTS]).try_into().unwrap(),
                    );
                    fill_row_chunks_2(&q_i8[..32], j, chunk_base, b_tiles);
                    w_scales16[chunk_base][j] = d;
                    w_scales16[chunk_base + 1][j] = d;
                }
                QuantType::I2_S => {
                    unpack_i2_s_block_i8(
                        blk.try_into().expect("I2_S block len"),
                        (&mut q_i8[..I2_S_BLOCK_ELEMENTS]).try_into().unwrap(),
                    );
                    for c in 0..8 {
                        fill_row_chunk(&q_i8[c * 16..(c + 1) * 16], j, chunk_base + c, b_tiles);
                        w_scales16[chunk_base + c][j] = i2_s_scale;
                    }
                }
                QuantType::Q4_K_M => {
                    has_any_min = true;
                    let d = f16_to_f32_finite(u16::from_le_bytes([blk[0], blk[1]]));
                    let dmin = f16_to_f32_finite(u16::from_le_bytes([blk[2], blk[3]]));
                    let (sc, mn) = crate::quant_q8::unpack_q4_q5_k_scales_mins(&blk[4..16]);
                    #[cfg(all(target_arch = "riscv64", not(miri)))]
                    {
                        for ch in 0..4 {
                            let q_slice = &blk[16 + ch * 32..48 + ch * 32];
                            let c0 = ch * 4;
                            let (t0, rest) = b_tiles[c0..c0 + 4].split_at_mut(1);
                            let (t1, rest) = rest.split_at_mut(1);
                            let (t2, t3) = rest.split_at_mut(1);
                            let d0 = Aligned128::slice_as_i8_mut(t0);
                            let d1 = Aligned128::slice_as_i8_mut(t1);
                            let d2 = Aligned128::slice_as_i8_mut(t2);
                            let d3 = Aligned128::slice_as_i8_mut(t3);
                            // SAFETY: `q_slice` holds 32 readable bytes; `d0..d3` hold 16 writable `i8`s at `j * 16`.
                            unsafe {
                                core::arch::asm!(
                                    "vsetivli zero, 16, e8, m1, ta, ma",
                                    "vle8.v v2, ({ps0})",
                                    "vand.vi v3, v2, 15", "vsrl.vi v4, v2, 4",
                                    "vse8.v v3, ({pd0})", "vse8.v v4, ({pd2})",
                                    "vle8.v v2, ({ps1})",
                                    "vand.vi v3, v2, 15", "vsrl.vi v4, v2, 4",
                                    "vse8.v v3, ({pd1})", "vse8.v v4, ({pd3})",
                                    ps0 = in(reg) q_slice.as_ptr(),
                                    ps1 = in(reg) q_slice[16..].as_ptr(),
                                    pd0 = in(reg) d0[j * TILE_K..].as_mut_ptr(),
                                    pd1 = in(reg) d1[j * TILE_K..].as_mut_ptr(),
                                    pd2 = in(reg) d2[j * TILE_K..].as_mut_ptr(),
                                    pd3 = in(reg) d3[j * TILE_K..].as_mut_ptr(),
                                    out("v2") _, out("v3") _, out("v4") _,
                                    options(nostack),
                                );
                            }
                        }
                    }
                    #[cfg(any(not(target_arch = "riscv64"), miri))]
                    {
                        for ch in 0..4 {
                            let q_slice = &blk[16 + ch * 32..48 + ch * 32];
                            for l in 0..32 {
                                q_i8[ch * 64 + l] = i8::from_ne_bytes([q_slice[l] & 0x0f]);
                                q_i8[ch * 64 + 32 + l] = i8::from_ne_bytes([q_slice[l] >> 4]);
                            }
                        }
                        for sb32 in 0..8 {
                            fill_row_chunks_2(
                                &q_i8[sb32 * 32..sb32 * 32 + 32],
                                j,
                                sb32 * 2,
                                b_tiles,
                            );
                        }
                    }
                    for sb32 in 0..8 {
                        let dl = d * f32::from(sc[sb32]);
                        let ml = dmin * f32::from(mn[sb32]);
                        w_scales16[sb32 * 2][j] = dl;
                        w_scales16[sb32 * 2 + 1][j] = dl;
                        w_mins16[sb32 * 2][j] = ml;
                        w_mins16[sb32 * 2 + 1][j] = ml;
                    }
                }
                QuantType::Q5_K => {
                    has_any_min = true;
                    let d = f16_to_f32_finite(u16::from_le_bytes([blk[0], blk[1]]));
                    let dmin = f16_to_f32_finite(u16::from_le_bytes([blk[2], blk[3]]));
                    let (sc, mn) = crate::quant_q8::unpack_q4_q5_k_scales_mins(&blk[4..16]);
                    let qh = &blk[16..48];
                    let qs = &blk[48..176];
                    for ch in 0..4 {
                        let m0 = 1_u8 << (2 * ch);
                        let m1 = 1_u8 << (2 * ch + 1);
                        for l in 0..32 {
                            let b = qs[ch * 32 + l];
                            let h0 = if (qh[l] & m0) != 0 { 16_i8 } else { 0_i8 };
                            let h1 = if (qh[l] & m1) != 0 { 16_i8 } else { 0_i8 };
                            q_i8[ch * 64 + l] = i8::from_ne_bytes([b & 0x0f]) | h0;
                            q_i8[ch * 64 + 32 + l] = i8::from_ne_bytes([b >> 4]) | h1;
                        }
                    }
                    for sb32 in 0..8 {
                        let dl = d * f32::from(sc[sb32]);
                        let ml = dmin * f32::from(mn[sb32]);
                        fill_row_chunks_2(&q_i8[sb32 * 32..sb32 * 32 + 32], j, sb32 * 2, b_tiles);
                        w_scales16[sb32 * 2][j] = dl;
                        w_scales16[sb32 * 2 + 1][j] = dl;
                        w_mins16[sb32 * 2][j] = ml;
                        w_mins16[sb32 * 2 + 1][j] = ml;
                    }
                }
                QuantType::Q6_K => {
                    let d = f16_to_f32_finite(u16::from_le_bytes([blk[208], blk[209]]));
                    let ql = &blk[0..128];
                    let qh = &blk[128..192];
                    let sc = &blk[192..208];
                    for h in 0..2 {
                        let ql_h = &ql[h * 64..];
                        let hi_h = &qh[h * 32..];
                        for l in 0..32 {
                            let is = h * 8 + l / 16;
                            q_i8[h * 128 + l] =
                                i8::from_ne_bytes([(ql_h[l] & 0x0f) | ((hi_h[l] & 3) << 4)]) - 32;
                            q_i8[h * 128 + 32 + l] = i8::from_ne_bytes([
                                (ql_h[32 + l] & 0x0f) | (((hi_h[l] >> 2) & 3) << 4)
                            ]) - 32;
                            q_i8[h * 128 + 64 + l] =
                                i8::from_ne_bytes([(ql_h[l] >> 4) | (((hi_h[l] >> 4) & 3) << 4)])
                                    - 32;
                            q_i8[h * 128 + 96 + l] = i8::from_ne_bytes([
                                (ql_h[32 + l] >> 4) | (((hi_h[l] >> 6) & 3) << 4)
                            ]) - 32;
                            let _ = is;
                        }
                    }
                    for is in 0..16 {
                        fill_row_chunk(&q_i8[is * 16..(is + 1) * 16], j, is, b_tiles);
                        w_scales16[is][j] = d * f32::from(i8::from_ne_bytes([sc[is]]));
                    }
                }
                QuantType::Q2_K => {
                    has_any_min = true;
                    let mut sc = [0.0_f32; 16];
                    let mut mn = [0.0_f32; 16];
                    unpack_q2_k_block_i8(
                        blk.try_into().expect("Q2_K block len"),
                        (&mut q_i8[..Q2_K_BLOCK_ELEMENTS]).try_into().unwrap(),
                        &mut sc,
                        &mut mn,
                    );
                    for is in 0..16 {
                        fill_row_chunk(&q_i8[is * 16..(is + 1) * 16], j, is, b_tiles);
                        w_scales16[is][j] = sc[is];
                        w_mins16[is][j] = mn[is];
                    }
                }
                QuantType::Q3_K => {
                    let mut sc = [0.0_f32; 16];
                    unpack_q3_k_block_i8(
                        blk.try_into().expect("Q3_K block len"),
                        (&mut q_i8[..Q3_K_BLOCK_ELEMENTS]).try_into().unwrap(),
                        &mut sc,
                    );
                    for is in 0..16 {
                        fill_row_chunk(&q_i8[is * 16..(is + 1) * 16], j, is, b_tiles);
                        w_scales16[is][j] = sc[is];
                    }
                }
                QuantType::TQ1_0 => {
                    let d = crate::ime::unpack_tq1_0_block_i8(
                        blk.try_into().expect("TQ1_0 block len"),
                        &mut q_i8,
                    );
                    for is in 0..16 {
                        fill_row_chunk(&q_i8[is * 16..(is + 1) * 16], j, is, b_tiles);
                        w_scales16[is][j] = d;
                    }
                }
                QuantType::TQ2_0 => {
                    let d = crate::ime::unpack_tq2_0_block_i8(
                        blk.try_into().expect("TQ2_0 block len"),
                        &mut q_i8,
                    );
                    for is in 0..16 {
                        fill_row_chunk(&q_i8[is * 16..(is + 1) * 16], j, is, b_tiles);
                        w_scales16[is][j] = d;
                    }
                }
                QuantType::IQ2_XXS => {
                    let mut sc = [0_i32; 8];
                    let d = unpack_iq2_xxs_block_i8(
                        blk.try_into().expect("IQ2_XXS block len"),
                        &mut q_i8,
                        &mut sc,
                    );
                    fill_iq32_tiles(&q_i8, &sc, d, j, b_tiles, w_scales16);
                }
                QuantType::IQ3_XXS => {
                    let mut sc = [0_i32; 8];
                    let d = unpack_iq3_xxs_block_i8(
                        blk.try_into().expect("IQ3_XXS block len"),
                        &mut q_i8,
                        &mut sc,
                    );
                    fill_iq32_tiles(&q_i8, &sc, d, j, b_tiles, w_scales16);
                }
                QuantType::IQ3_S => {
                    let mut sc = [0_i32; 8];
                    let d = unpack_iq3_s_block_i8(
                        blk.try_into().expect("IQ3_S block len"),
                        &mut q_i8,
                        &mut sc,
                    );
                    fill_iq32_tiles(&q_i8, &sc, d, j, b_tiles, w_scales16);
                }
                QuantType::IQ4_XS => {
                    let mut sc = [0_i32; 8];
                    let d = unpack_iq4_xs_block_i8(
                        blk.try_into().expect("IQ4_XS block len"),
                        &mut q_i8,
                        &mut sc,
                    );
                    fill_iq32_tiles(&q_i8, &sc, d, j, b_tiles, w_scales16);
                }
                QuantType::IQ2_XS => {
                    let mut sc = [0_i32; 16];
                    let d = unpack_iq2_xs_block_i8(
                        blk.try_into().expect("IQ2_XS block len"),
                        &mut q_i8,
                        &mut sc,
                    );
                    fill_iq16_tiles(&q_i8, &sc, d, j, b_tiles, w_scales16);
                }
                QuantType::IQ2_S => {
                    let mut sc = [0_i32; 16];
                    let d = unpack_iq2_s_block_i8(
                        blk.try_into().expect("IQ2_S block len"),
                        &mut q_i8,
                        &mut sc,
                    );
                    fill_iq16_tiles(&q_i8, &sc, d, j, b_tiles, w_scales16);
                }
                QuantType::IQ1_S => {
                    let mut sc = [0_i32; 8];
                    let mut dsigns = [0_i32; 8];
                    let d = unpack_iq1_s_block_i8(
                        blk.try_into().expect("IQ1_S block len"),
                        &mut q_i8,
                        &mut sc,
                        &mut dsigns,
                    );
                    // Scale by 0.125 and absorb exact +-1 delta into `8 * q + dsign` in [-9..=9] (fits i8!).
                    for ib in 0..8 {
                        let ds = i8::try_from(dsigns[ib]).unwrap_or(1);
                        for l in 0..32 {
                            q_i8[ib * 32 + l] = q_i8[ib * 32 + l] * 8 + ds;
                        }
                    }
                    fill_iq32_tiles(&q_i8, &sc, d * 0.125, j, b_tiles, w_scales16);
                }
                QuantType::IQ1_M => {
                    let mut sc = [0_i32; 16];
                    let mut dsigns = [0_i32; 32];
                    let d = unpack_iq1_m_block_i8(
                        blk.try_into().expect("IQ1_M block len"),
                        &mut q_i8,
                        &mut sc,
                        &mut dsigns,
                    );
                    for g in 0..32 {
                        let ds = i8::try_from(dsigns[g]).unwrap_or(1);
                        for l in 0..8 {
                            q_i8[g * 8 + l] = q_i8[g * 8 + l] * 8 + ds;
                        }
                    }
                    fill_iq16_tiles(&q_i8, &sc, d * 0.125, j, b_tiles, w_scales16);
                }
                QuantType::F32
                | QuantType::F16
                | QuantType::BF16
                | QuantType::NVFP4
                | QuantType::MXFP8
                | QuantType::Q8_1
                | QuantType::MXFP4 => unreachable!("non-integer quant handled earlier"),
            }
        }
    }
    has_any_min
}

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[inline]
fn fill_row_chunk(src16: &[i8], j: usize, chunk_idx: usize, b_tiles: &mut [Aligned128]) {
    let dst = Aligned128::slice_as_i8_mut(core::slice::from_mut(&mut b_tiles[chunk_idx]));
    dst[j * TILE_K..(j + 1) * TILE_K].copy_from_slice(&src16[..TILE_K]);
}

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[inline]
fn fill_row_chunks_2(src32: &[i8], j: usize, chunk_base: usize, b_tiles: &mut [Aligned128]) {
    fill_row_chunk(&src32[..16], j, chunk_base, b_tiles);
    fill_row_chunk(&src32[16..32], j, chunk_base + 1, b_tiles);
}

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "IQ integer scale fits exact f32"
)]
fn fill_iq32_tiles(
    q: &[i8; 256],
    sc: &[i32; 8],
    d: f32,
    j: usize,
    b_tiles: &mut [Aligned128; IME_CHUNKS_PER_SUPER],
    w_scales16: &mut [[f32; TILE_N]; IME_CHUNKS_PER_SUPER],
) {
    for ib in 0..8 {
        let dl = d * (sc[ib] as f32);
        fill_row_chunks_2(&q[ib * 32..ib * 32 + 32], j, ib * 2, b_tiles);
        w_scales16[ib * 2][j] = dl;
        w_scales16[ib * 2 + 1][j] = dl;
    }
}

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "IQ integer scale fits exact f32"
)]
fn fill_iq16_tiles(
    q: &[i8; 256],
    sc: &[i32; 16],
    d: f32,
    j: usize,
    b_tiles: &mut [Aligned128; IME_CHUNKS_PER_SUPER],
    w_scales16: &mut [[f32; TILE_N]; IME_CHUNKS_PER_SUPER],
) {
    for is in 0..16 {
        let dl = d * (sc[is] as f32);
        fill_row_chunk(&q[is * 16..(is + 1) * 16], j, is, b_tiles);
        w_scales16[is][j] = dl;
    }
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "executes 8x16 IME tiles across one N-chunk with portable host/target parity"
)]
pub(crate) fn execute_ime_gemm_chunk(
    quant: QuantType,
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    i2_s_scale: f32,
    n_start: usize,
    chunk_n: usize,
    act_ime: &QuantizedActQ8,
    dst: &mut [f32],
) {
    let mut slice_dst = GemmDst::Slice {
        buf: dst,
        stride: chunk_n,
    };
    execute_ime_gemm_chunk_dst(
        quant,
        raw_bytes,
        row_stride_bytes,
        i2_s_scale,
        n_start,
        chunk_n,
        act_ime,
        &mut slice_dst,
    );
}

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[inline]
fn tile_vec_bits_eq(a: &[f32; TILE_N], b: &[f32; TILE_N]) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "fuses A100 smt.vmadot and VLEN=1024 RVV post-scaling with zero c_i32 round-trip"
)]
unsafe fn ime_dot_and_postscale_rvv(
    a_ptr: *const i8,
    b_ptr: *const i8,
    k_pair: usize,
    active_m: usize,
    r_rem: usize,
    has_min: bool,
    w_sc_ptr: *const f32,
    w_mn_ptr: *const f32,
    x_sc_ptr: *const f32,
    x_sum_ptr: *const f32,
    acc_ptr: *mut f32,
) {
    if k_pair == 0 || active_m == 0 || r_rem == 0 {
        return;
    }
    let has_min_flag = usize::from(has_min);
    // SAFETY: Caller guarantees `crate::ime::has_ime()` is true on this executing thread
    // (`vlenb == 128`, `XSMTVDotII`), `a_ptr`/`b_ptr` hold `k_pair * 128` readable bytes,
    // `w_sc_ptr`/`w_mn_ptr` hold `r_rem` readable `f32`s, `x_sc_ptr`/`x_sum_ptr` hold `active_m`
    // readable `f32`s (when `has_min`), and `acc_ptr` holds `active_m * TILE_N` writable `f32`s.
    // `vslidedown.vi v2, v2, 8` with `vd == vs2` is legal in RVV 1.0.
    unsafe {
        let pa = a_ptr;
        let pb = b_ptr;
        let n = k_pair;
        let m_rem = active_m;
        let px_sc = x_sc_ptr;
        let px_sum = x_sum_ptr;
        let p_acc = acc_ptr;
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
            "vfcvt.f.x.v v2, v0",
            "vsetvli zero, {rrem}, e32, m1, ta, ma",
            "vle32.v v4, ({pwsc})",
            "beqz {hmin}, 3f",
            "vle32.v v5, ({pwmn})",
            "3:",
            "4:",
            "flw ft0, 0({pxsc})",
            "vsetvli zero, {rrem}, e32, m1, ta, ma",
            "vle32.v v7, ({pacc})",
            "vfmul.vf v6, v4, ft0",
            "vfmacc.vv v7, v6, v2",
            "beqz {hmin}, 5f",
            "flw ft1, 0({pxsum})",
            "vfnmacc.vf v7, ft1, v5",
            "addi {pxsum}, {pxsum}, 4",
            "5:",
            "vse32.v v7, ({pacc})",
            "addi {pxsc}, {pxsc}, 4",
            "addi {pacc}, {pacc}, 32",
            "addi {mrem}, {mrem}, -1",
            "beqz {mrem}, 6f",
            "li t0, 64",
            "vsetvli zero, t0, e32, m2, ta, ma",
            "vslidedown.vi v2, v2, 8",
            "j 4b",
            "6:",
            pa = inout(reg) pa => _,
            pb = inout(reg) pb => _,
            n = inout(reg) n => _,
            mrem = inout(reg) m_rem => _,
            rrem = in(reg) r_rem,
            hmin = in(reg) has_min_flag,
            pwsc = in(reg) w_sc_ptr,
            pwmn = in(reg) w_mn_ptr,
            pxsc = inout(reg) px_sc => _,
            pxsum = inout(reg) px_sum => _,
            pacc = inout(reg) p_acc => _,
            out("t0") _,
            out("ft0") _,
            out("ft1") _,
            out("v0") _, out("v1") _,
            out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v16") _,
            options(nostack),
        );
    }
}

#[cfg(any(test, all(target_arch = "riscv64", not(miri))))]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "executes 8x16 paired RVV/IME tiles writing directly into disjoint column strips"
)]
fn execute_ime_gemm_chunk_dst(
    quant: QuantType,
    raw_bytes: &[u8],
    row_stride_bytes: usize,
    i2_s_scale: f32,
    n_start: usize,
    chunk_n: usize,
    act_ime: &QuantizedActQ8,
    dst: &mut GemmDst<'_>,
) {
    let m = act_ime.m();
    let k = act_ime.k();
    let k_chunks_total = act_ime.k_chunks();
    let k_blocks32 = k / 32;
    let m_tiles = act_ime.m_tiles();
    let a_tiles = act_ime.tiles();
    let x_scales = act_ime.x_scales();
    let x_sums_16 = act_ime.x_sums_16();

    let mut b_tiles = [Aligned128::zeroed(); IME_CHUNKS_PER_SUPER];
    let mut w_scales16 = [[0.0_f32; TILE_N]; IME_CHUNKS_PER_SUPER];
    let mut w_mins16 = [[0.0_f32; TILE_N]; IME_CHUNKS_PER_SUPER];
    let mut c_i32 = [0_i32; TILE_C];
    let mut sums_tmp = [0.0_f32; TILE_M];
    let mut local_acc_owned = Vec::new();
    thread_local! {
        static TLS_IME_ACC: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let acc_len = m * TILE_N;
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    let mut issued_vmadots = 0_u64;
    let mut run_chunk = |local_acc: &mut Vec<f32>| {
        local_acc.resize(acc_len, 0.0);
        let mut row_off = 0_usize;
        while row_off < chunk_n {
            let r_rem = (chunk_n - row_off).min(TILE_N);
            local_acc[..acc_len].fill(0.0);

            let mut col = 0_usize;
            while col < k {
                let c_elems = (k - col).min(IME_TILE_SUPER_ELEMS);
                let c_chunks = c_elems / TILE_K;
                let has_min = unpack_super_block_to_ime_tiles(
                    quant,
                    raw_bytes,
                    row_stride_bytes,
                    i2_s_scale,
                    n_start + row_off,
                    r_rem,
                    col,
                    c_elems,
                    &mut b_tiles,
                    &mut w_scales16,
                    &mut w_mins16,
                );
                let chunk_start = col / TILE_K;

                for mt in 0..m_tiles {
                    let active_m = (m - mt * TILE_M).min(TILE_M);
                    let mut ci = 0_usize;
                    while ci < c_chunks {
                        let g_chunk = chunk_start + ci;
                        let pair_fuse = (ci & 1) == 0
                            && ci + 1 < c_chunks
                            && (g_chunk & 1) == 0
                            && tile_vec_bits_eq(&w_scales16[ci], &w_scales16[ci + 1])
                            && (!has_min || tile_vec_bits_eq(&w_mins16[ci], &w_mins16[ci + 1]));
                        let k_pair = if pair_fuse { 2 } else { 1 };
                        let a_idx = mt * k_chunks_total + g_chunk;
                        let b32 = g_chunk / 2;
                        let sc_base = (mt * k_blocks32 + b32) * TILE_M;
                        let sum16_base = (mt * k_chunks_total + g_chunk) * TILE_M;

                        #[cfg(all(target_arch = "riscv64", not(miri)))]
                        if crate::ime::has_ime() {
                            let a_sl = Aligned128::slice_as_i8(&a_tiles[a_idx..a_idx + k_pair]);
                            let b_sl = Aligned128::slice_as_i8(&b_tiles[ci..ci + k_pair]);
                            let sum_ptr = if has_min {
                                if pair_fuse {
                                    for i in 0..active_m {
                                        sums_tmp[i] = x_sums_16[sum16_base + i]
                                            + x_sums_16[sum16_base + TILE_M + i];
                                    }
                                    sums_tmp.as_ptr()
                                } else {
                                    x_sums_16[sum16_base..].as_ptr()
                                }
                            } else {
                                x_scales[sc_base..].as_ptr()
                            };
                            let mn_ptr = if has_min {
                                w_mins16[ci].as_ptr()
                            } else {
                                w_scales16[ci].as_ptr()
                            };
                            // SAFETY: `a_sl`/`b_sl` hold `k_pair` contiguous `128B` tiles, `has_ime()`
                            // is verified immediately prior on this executing thread, and `local_acc`
                            // holds `active_m * TILE_N` writable `f32`s starting at `mt * TILE_M * TILE_N`.
                            unsafe {
                                ime_dot_and_postscale_rvv(
                                    a_sl.as_ptr(),
                                    b_sl.as_ptr(),
                                    k_pair,
                                    active_m,
                                    r_rem,
                                    has_min,
                                    w_scales16[ci].as_ptr(),
                                    mn_ptr,
                                    x_scales[sc_base..].as_ptr(),
                                    sum_ptr,
                                    local_acc[mt * TILE_M * TILE_N..].as_mut_ptr(),
                                );
                            }
                            issued_vmadots += k_pair as u64;
                            ci += k_pair;
                            continue;
                        }
                        #[cfg(all(target_arch = "riscv64", not(miri)))]
                        {
                            let a_sl = Aligned128::slice_as_i8(&a_tiles[a_idx..a_idx + k_pair]);
                            let b_sl = Aligned128::slice_as_i8(&b_tiles[ci..ci + k_pair]);
                            crate::ime::tile_dot_rvv_rows(a_sl, b_sl, k_pair, active_m, &mut c_i32);
                        }
                        #[cfg(any(not(target_arch = "riscv64"), miri))]
                        {
                            let _ = &mut sums_tmp;
                            let a_sl = Aligned128::slice_as_i8(&a_tiles[a_idx..a_idx + k_pair]);
                            let b_sl = Aligned128::slice_as_i8(&b_tiles[ci..ci + k_pair]);
                            crate::ime::tile_dot_scalar_rows(
                                a_sl, b_sl, k_pair, active_m, &mut c_i32,
                            );
                        }

                        for i in 0..active_m {
                            let a_sc = x_scales[sc_base + i];
                            let a_sum = if has_min {
                                if pair_fuse {
                                    x_sums_16[sum16_base + i] + x_sums_16[sum16_base + TILE_M + i]
                                } else {
                                    x_sums_16[sum16_base + i]
                                }
                            } else {
                                0.0
                            };
                            let out_row = &mut local_acc[(mt * TILE_M + i) * TILE_N..];
                            for j in 0..r_rem {
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "up to 32-element i8 dot product fits exact f32"
                                )]
                                let dot_f = c_i32[i * TILE_N + j] as f32;
                                out_row[j] += (a_sc * w_scales16[ci][j]) * dot_f
                                    - if has_min {
                                        w_mins16[ci][j] * a_sum
                                    } else {
                                        0.0
                                    };
                            }
                        }
                        ci += k_pair;
                    }
                }
                col += c_elems;
            }

            for tok in 0..m {
                let src_r = &local_acc[tok * TILE_N..tok * TILE_N + r_rem];
                dst.copy_row_slice(tok, row_off, src_r);
            }
            row_off += r_rem;
        }
    };
    let ran_tls = TLS_IME_ACC.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            run_chunk(&mut buf);
            true
        } else {
            false
        }
    });
    if !matches!(ran_tls, Ok(true)) {
        run_chunk(&mut local_acc_owned);
    }
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if issued_vmadots > 0 {
        crate::ime::record_ime_vmadot(issued_vmadots);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantType;
    use crate::quant::matmul_quant_parallel;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_ime_tiling_matches_reference_across_quant_formats_and_batches() {
        let m = 5_usize;
        let n = if cfg!(miri) { 4_usize } else { 10_usize };
        let k = 256_usize;
        let inputs: Vec<f32> = (0..m * k)
            .map(|i| (f32::from(u8::try_from((i * 17) % 31).unwrap_or(0)) - 15.0) * 0.0625)
            .collect();

        let quant_cases: &[(QuantType, u8)] = if cfg!(miri) {
            &[
                (QuantType::Q4_K_M, 9_u8),
                (QuantType::IQ2_XXS, 12_u8),
                (QuantType::IQ1_S, 14_u8),
            ]
        } else {
            &[
                (QuantType::Q4_0, 1_u8),
                (QuantType::Q4_1, 2_u8),
                (QuantType::Q5_0, 3_u8),
                (QuantType::Q5_1, 4_u8),
                (QuantType::Q8_0, 5_u8),
                (QuantType::IQ4_NL, 6_u8),
                (QuantType::Q2_K, 7_u8),
                (QuantType::Q3_K, 8_u8),
                (QuantType::Q4_K_M, 9_u8),
                (QuantType::Q5_K, 10_u8),
                (QuantType::Q6_K, 11_u8),
                (QuantType::IQ2_XXS, 12_u8),
                (QuantType::IQ3_S, 13_u8),
                (QuantType::IQ1_S, 14_u8),
                (QuantType::IQ1_M, 15_u8),
                (QuantType::IQ4_XS, 16_u8),
            ]
        };

        let mut act_cache = PreQuantizedInput::new();
        act_cache.begin_batch(m, k);
        let first_len = act_cache
            .prepare_act_ime(&inputs, m, k)
            .unwrap()
            .x_sums_16()
            .len();
        let act = act_cache.prepare_act_ime(&inputs, m, k).unwrap();
        assert_eq!(first_len, act.x_sums_16().len());

        for &(quant, seed) in quant_cases {
            let b_bytes = quant.block_bytes();
            let b_elems = quant.block_elements();
            let row_b = (k / b_elems) * b_bytes;
            let mut raw = vec![0x2B_u8; n * row_b];
            for r in 0..n {
                for b in 0..(k / b_elems) {
                    let off = r * row_b + b * b_bytes;
                    let d16 = 0x3C00_u16.to_le_bytes();
                    match quant {
                        QuantType::Q2_K => {
                            raw[off + 80..off + 82].copy_from_slice(&d16);
                            raw[off + 82..off + 84].copy_from_slice(&0x3400_u16.to_le_bytes());
                        }
                        QuantType::Q3_K => {
                            raw[off + 108..off + 110].copy_from_slice(&d16);
                        }
                        QuantType::Q6_K => {
                            raw[off + 208..off + 210].copy_from_slice(&d16);
                        }
                        QuantType::IQ1_M => {
                            raw[off + 48 + 1] = 0x05 + (seed & 7);
                            raw[off + 48 + 3] = 0x05;
                            raw[off + 48 + 5] = 0xc5;
                            raw[off + 48 + 7] = 0x35;
                        }
                        QuantType::Q4_1 | QuantType::Q5_1 | QuantType::Q4_K_M | QuantType::Q5_K => {
                            raw[off..off + 2].copy_from_slice(&d16);
                            raw[off + 2..off + 4].copy_from_slice(&0xB400_u16.to_le_bytes());
                        }
                        _ => {
                            raw[off..off + 2].copy_from_slice(&d16);
                        }
                    }
                }
            }

            let shape_nk = [n, k];
            let tv = TensorView::from_bytes("w_test", quant, &shape_nk, 0, &raw).unwrap();
            let mut out_ime = vec![0.0_f32; m * n];
            execute_ime_gemm_chunk(quant, &raw, row_b, 1.0, 0, n, act, &mut out_ime);

            let mut out_q8 = vec![0.0_f32; m * n];
            matmul_quant_parallel(&mut out_q8, &tv, &inputs, m).unwrap();

            // On macOS aarch64, `matmul_quant_parallel` dispatches exact-f32 `Accelerate`
            // `cblas_sgemm` for `m >= 4`, so compare `out_ime` directly against the `m = 1`
            // Q8-quantized reference rows and separately verify `out_q8` against exact f32.
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            let mut out_ref_q8 = vec![0.0_f32; m * n];
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            for tok in 0..m {
                matmul_quant_parallel(
                    &mut out_ref_q8[tok * n..(tok + 1) * n],
                    &tv,
                    &inputs[tok * k..(tok + 1) * k],
                    1,
                )
                .unwrap();
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            {
                let uses_i8mm = matches!(
                    quant,
                    QuantType::Q8_0
                        | QuantType::Q4_0
                        | QuantType::Q5_0
                        | QuantType::Q4_K_M
                        | QuantType::Q5_K
                        | QuantType::Q6_K
                        | QuantType::TQ2_0
                        | QuantType::I2_S
                ) && crate::aarch64_m5::probe_aarch64_capabilities().i8mm;
                let uses_f32_sgemm = m >= 16 && !uses_i8mm;
                if uses_f32_sgemm {
                    let mut w_f32 = vec![0.0_f32; k];
                    for r in 0..n {
                        let rb = &raw[r * row_b..(r + 1) * row_b];
                        dequant_row_aarch64_fast("w_test", quant, rb, k, 1.0, &mut w_f32).unwrap();
                        for tok in 0..m {
                            let ref_f32: f32 = w_f32
                                .iter()
                                .zip(&inputs[tok * k..(tok + 1) * k])
                                .map(|(&wv, &xv)| wv * xv)
                                .sum();
                            let got = out_q8[tok * n + r];
                            let tol = ref_f32.abs().max(1.0) * 1e-3;
                            assert!(
                                (got - ref_f32).abs() <= tol,
                                "{quant:?} f32 sgemm tok={tok} row={r}: got={got} vs exact={ref_f32}"
                            );
                        }
                    }
                } else {
                    for idx in 0..out_q8.len() {
                        let got = out_q8[idx];
                        let exp = out_ref_q8[idx];
                        let tol = exp.abs().max(1.0) * 1e-3;
                        assert!(
                            (got - exp).abs() <= tol,
                            "{quant:?} q8 gemm idx={idx}: got={got} vs m1_q8={exp}"
                        );
                    }
                }
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            let cmp_q8 = &out_ref_q8;
            #[cfg(any(not(all(target_os = "macos", target_arch = "aarch64")), miri))]
            let cmp_q8 = &out_q8;

            for idx in 0..cmp_q8.len() {
                let diff = (out_ime[idx] - cmp_q8[idx]).abs();
                let tol = cmp_q8[idx].abs().max(1.0) * 0.04;
                assert!(
                    diff <= tol,
                    "{quant:?} idx {idx}: ime={} vs q8={} (diff={diff})",
                    out_ime[idx],
                    cmp_q8[idx]
                );
            }
        }
    }

    #[test]
    fn test_prequantized_input_shared_cache_decode_and_prefill() {
        let m_prefill = 3_usize;
        let n = 8_usize;
        let k = 256_usize;
        let x: Vec<f32> = (0..m_prefill * k)
            .map(|i| (f32::from(u8::try_from(i % 23).unwrap_or(0)) - 11.0) * 0.05)
            .collect();
        let raw_q4k = vec![0x33_u8; n * crate::Q4_K_M_BLOCK_BYTES];
        let shape_nk = [n, k];
        let tv = TensorView::from_bytes("q4k", QuantType::Q4_K_M, &shape_nk, 0, &raw_q4k).unwrap();
        let mut cache = PreQuantizedInput::new();
        cache.begin_batch(m_prefill, k);
        let mut out_a = vec![0.0_f32; m_prefill * n];
        let mut out_b = vec![0.0_f32; m_prefill * n];
        matmul_prequant_q8_parallel(&mut out_a, &tv, &x, &mut cache, m_prefill).unwrap();
        matmul_prequant_q8_parallel(&mut out_b, &tv, &x, &mut cache, m_prefill).unwrap();
        assert_eq!(out_a, out_b);

        // Reuse same cache for M=1 without allocating
        cache.begin_batch(1, k);
        let mut d_a = vec![0.0_f32; n];
        let mut d_b = vec![0.0_f32; n];
        matmul_prequant_q8_parallel(&mut d_a, &tv, &x[..k], &mut cache, 1).unwrap();
        matmul_quant_parallel(&mut d_b, &tv, &x[..k], 1).unwrap();
        assert_eq!(d_a, d_b);
    }

    #[test]
    fn test_prequantized_input_invalidates_sibling_flags_on_shape_change() {
        let k_small = 256_usize;
        let k_large = 512_usize;
        let x_small: Vec<f32> = (0..2 * k_small)
            .map(|i| (f32::from(u8::try_from(i % 19).unwrap_or(0)) - 9.0) * 0.04)
            .collect();
        let x_large: Vec<f32> = (0..2 * k_large)
            .map(|i| (f32::from(u8::try_from(i % 29).unwrap_or(0)) - 14.0) * 0.03)
            .collect();

        let mut cache = PreQuantizedInput::new();
        let q8_0_small_len = cache.prepare_q8_0(&x_small, 2, k_small).unwrap().len();
        assert_eq!(q8_0_small_len, 2 * (k_small / 32));
        assert!(cache.has_q8_0);

        // Changing (m, k) via prepare_q8k without explicit begin_batch must clear has_q8_0.
        let q8k_large_len = cache.prepare_q8k(&x_large, 2, k_large).unwrap().len();
        assert_eq!(q8k_large_len, 2 * (k_large / 256));
        assert!(cache.has_q8k);
        assert!(!cache.has_q8_0);

        // Subsequent prepare_q8_0 must recompute for k_large instead of returning stale k_small data.
        let q8_0_large_len = cache.prepare_q8_0(&x_large, 2, k_large).unwrap().len();
        assert_eq!(q8_0_large_len, 2 * (k_large / 32));
    }
}

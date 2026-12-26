//! Zero-allocation streaming `NVFP4`/`MXFP8` microscaling kernels, vectorized `xIELU`
//! activation, and `NVMe`-file-backed derived `ime_tile_8x16` layout writer/reader.
//!
//! # Layout & Hardware Dispatch
//!
//! - `NVFP4` micro-blocks hold `16` `E2M1` elements (`[fp8_e4m3_scale, 8 packed nibble bytes]`,
//!   `9` bytes total) multiplied by a tensor-level `global_scale: f32`. Because `16 == TILE_K`,
//!   `8` rows x `1` micro-block map directly to one `128-byte` `8 x 16` `i8` `XSMTVDotII` tile
//!   with exact lossless `E2M1 * 2 -> [-12..=12]` scaling.
//! - `MXFP8` blocks hold `32` `E4M3FN` elements (`[e8m0_exp, 32 element bytes]`, `33` bytes
//!   total), mapping to two consecutive `8 x 16` `i8` tiles via symmetric per-block `absmax / 127`
//!   quantization on `XSMTVDotII` paths.
//! - Streaming `f32` dot/GEMV/GEMM kernels decode directly into fixed stack buffers with zero
//!   heap allocation, dispatching to VLA RVV 1.0 loops (`e32, m1` / `e32, m2`, compatible with
//!   both `VLEN = 256` and `VLEN = 1024`) on `riscv64` targets and portable scalar arithmetic
//!   elsewhere and under Miri.
//! - Block-scaled `IME` entry points delegate strictly to [`crate::ime::gemm_i8_ime`], which
//!   guards `smt.vmadot` behind `is_ime_enabled() && vlen_bytes() == 128` so non-`A100` cores
//!   execute RVV/scalar fallbacks without raising `SIGILL`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use jero_core::{
    K3Error, QuantType, TensorView, decode_mxfp8_block, decode_nvfp4_block, e8m0_to_f32,
    fp4_e2m1_to_f32, fp8_e4m3_to_f32,
};

use crate::f16_to_f32_finite;
use crate::ime::{TILE_BYTES, TILE_C, TILE_K, TILE_M, TILE_N, gemm_i8_ime, tile_count};
use crate::quant::{
    I2_S_BLOCK_BYTES, I2_S_BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
    read_i2_s_trailer_scale, unpack_i2_s_block_i8, validate_quant_matvec_dimensions,
};

/// Number of scalar elements in one `NVFP4` micro-block.
pub const NVFP4_BLOCK_ELEMENTS: usize = 16;

/// Storage size in bytes of one `NVFP4` micro-block (`1B` `E4M3FN` scale + `8B` packed `E2M1`).
pub const NVFP4_BLOCK_BYTES: usize = 9;

/// Number of scalar elements in one `MXFP8` microscaling block.
pub const MXFP8_BLOCK_ELEMENTS: usize = 32;

/// Storage size in bytes of one `MXFP8` block (`1B` `E8M0` exponent + `32B` `E4M3FN` elements).
pub const MXFP8_BLOCK_BYTES: usize = 33;

/// Magic identifier for derived `ime_tile_8x16` layout files (`"JRIME816"`).
pub const IME_TILE_FILE_MAGIC: [u8; 8] = *b"JRIME816";

/// Format version for derived `ime_tile_8x16` layout files.
pub const IME_TILE_FILE_VERSION: u32 = 1;

/// Byte alignment required for derived `ime_tile_8x16` header and tile payloads (`128` bytes).
pub const IME_TILE_FILE_ALIGN: usize = 128;

/// Fixed byte length of [`ImeTileFileHeader`] (`128` bytes so tile data starts 128-byte aligned).
pub const IME_TILE_FILE_HEADER_BYTES: usize = 128;

/// Header flag indicating per-row, per-`k_chunk` `f32` scales follow the tile payload.
pub const IME_TILE_FLAG_HAS_SCALES: u32 = 1;

const IME_RAW_I8_QUANT_ID: u32 = u32::MAX;
const FNV1A_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a_update(FNV1A_OFFSET_BASIS, bytes)
}

/// Decodes one 9-byte `NVFP4` micro-block into `16` finite `f32` values using
/// [`jero_core::decode_nvfp4_block`], clamping non-finite scales or overflowed products to `0.0`.
#[inline]
pub fn unpack_nvfp4_block_f32(
    block: &[u8; NVFP4_BLOCK_BYTES],
    global_scale: f32,
    out: &mut [f32; NVFP4_BLOCK_ELEMENTS],
) {
    let raw_scale = fp8_e4m3_to_f32(block[0]);
    let scale = raw_scale * global_scale;
    if !raw_scale.is_finite() || !global_scale.is_finite() || !scale.is_finite() {
        out.fill(0.0);
        return;
    }
    let decoded = decode_nvfp4_block(block, global_scale);
    for (dst, val) in out.iter_mut().zip(decoded) {
        *dst = if val.is_finite() { val } else { 0.0 };
    }
}

/// Decodes one 33-byte `MXFP8` block into `32` finite `f32` values using
/// [`jero_core::decode_mxfp8_block`], clamping non-finite `E8M0` (`0xFF`), `E4M3FN` (`0x7F`/`0xFF`),
/// or overflowed products to `0.0`.
#[inline]
pub fn unpack_mxfp8_block_f32(
    block: &[u8; MXFP8_BLOCK_BYTES],
    out: &mut [f32; MXFP8_BLOCK_ELEMENTS],
) {
    let scale = e8m0_to_f32(block[0]);
    if !scale.is_finite() {
        out.fill(0.0);
        return;
    }
    let decoded = decode_mxfp8_block(block);
    for (dst, val) in out.iter_mut().zip(decoded) {
        *dst = if val.is_finite() { val } else { 0.0 };
    }
}

/// Maps a 4-bit `FP4` (`E2M1`) nibble losslessly to `i8` scaled by `2` (`[-12..=12]`).
///
/// Every representable `E2M1` value is an exact half-integer (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`),
/// so multiplying by `2` encodes weights into `i8` with zero quantization error.
#[must_use]
#[inline]
pub fn nvfp4_e2m1_to_i8_x2(nibble: u8) -> i8 {
    let exact = fp4_e2m1_to_f32(nibble) * 2.0_f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "E2M1 * 2 lies strictly in exact integer set {-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}"
    )]
    {
        exact as i8
    }
}

/// Unpacks one 9-byte `NVFP4` micro-block into `16` exact `i8` values (`E2M1 * 2`) and returns
/// the effective `f32` block scale (`0.5 * fp8_e4m3_to_f32(block[0]) * global_scale`).
///
/// Non-finite scales collapse cleanly to `0.0` with zeroed `out`.
#[must_use]
#[inline]
pub fn unpack_nvfp4_block_i8(
    block: &[u8; NVFP4_BLOCK_BYTES],
    global_scale: f32,
    out: &mut [i8; NVFP4_BLOCK_ELEMENTS],
) -> f32 {
    let raw_scale = fp8_e4m3_to_f32(block[0]);
    let eff = raw_scale * global_scale * 0.5_f32;
    if !raw_scale.is_finite() || !global_scale.is_finite() || !eff.is_finite() {
        out.fill(0);
        return 0.0;
    }
    for (i, &packed) in block[1..NVFP4_BLOCK_BYTES].iter().enumerate() {
        out[2 * i] = nvfp4_e2m1_to_i8_x2(packed & 0x0F);
        out[2 * i + 1] = nvfp4_e2m1_to_i8_x2(packed >> 4);
    }
    eff
}

/// Unpacks one 33-byte `MXFP8` block into `32` symmetrically quantized `i8` values (`[-127..=127]`)
/// and returns the effective `f32` scale (`e8m0_scale * (absmax / 127.0)`).
///
/// Non-finite `E8M0` (`0xFF`) scales collapse cleanly to `0.0` with zeroed `out`, and non-finite
/// `E4M3FN` (`0x7F`/`0xFF`) elements map to `0`.
#[must_use]
pub fn unpack_mxfp8_block_i8(
    block: &[u8; MXFP8_BLOCK_BYTES],
    out: &mut [i8; MXFP8_BLOCK_ELEMENTS],
) -> f32 {
    let block_scale = e8m0_to_f32(block[0]);
    if !block_scale.is_finite() || block_scale == 0.0 {
        out.fill(0);
        return 0.0;
    }

    let mut vals = [0.0_f32; MXFP8_BLOCK_ELEMENTS];
    let mut absmax = 0.0_f32;
    for (dst, &byte) in vals.iter_mut().zip(block[1..MXFP8_BLOCK_BYTES].iter()) {
        let v = fp8_e4m3_to_f32(byte);
        let clean = if v.is_finite() { v } else { 0.0 };
        *dst = clean;
        let a = clean.abs();
        if a > absmax {
            absmax = a;
        }
    }

    if absmax == 0.0 {
        out.fill(0);
        return 0.0;
    }

    let eff = block_scale * (absmax / 127.0_f32);
    if !eff.is_finite() {
        out.fill(0);
        return 0.0;
    }

    let inv_q = 127.0_f32 / absmax;
    for (dst, &v) in out.iter_mut().zip(vals.iter()) {
        let q = (v * inv_q).round().clamp(-127.0_f32, 127.0_f32);
        #[expect(clippy::cast_possible_truncation, reason = "clamped to [-127, 127]")]
        {
            *dst = q as i8;
        }
    }
    eff
}

/// Dequantizes a single row of packed `NVFP4` micro-blocks into `out` with zero heap allocation.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] when `global_scale` is non-finite, `out` is empty or
/// not divisible by `16`, or `row_bytes.len()` does not equal `(out.len() / 16) * 9`.
pub fn dequantize_nvfp4_row_bytes(
    row_bytes: &[u8],
    global_scale: f32,
    out: &mut [f32],
) -> Result<(), K3Error> {
    if !global_scale.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "NVFP4".to_owned(),
            offset: 0,
            byte_len: row_bytes.len(),
            buffer_len: out.len(),
            reason: format!("NVFP4 global_scale must be finite, got {global_scale}"),
        });
    }
    if out.is_empty() || out.len() % NVFP4_BLOCK_ELEMENTS != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "NVFP4".to_owned(),
            offset: 0,
            byte_len: row_bytes.len(),
            buffer_len: out.len(),
            reason: format!(
                "NVFP4 row length {} must be a positive multiple of {NVFP4_BLOCK_ELEMENTS}",
                out.len()
            ),
        });
    }
    let expected = (out.len() / NVFP4_BLOCK_ELEMENTS) * NVFP4_BLOCK_BYTES;
    if row_bytes.len() != expected {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "NVFP4".to_owned(),
            offset: 0,
            byte_len: row_bytes.len(),
            buffer_len: expected,
            reason: format!(
                "NVFP4 row byte length {} != expected {expected}",
                row_bytes.len()
            ),
        });
    }

    let mut tmp = [0.0_f32; NVFP4_BLOCK_ELEMENTS];
    for (chunk, dst) in row_bytes
        .chunks_exact(NVFP4_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(NVFP4_BLOCK_ELEMENTS))
    {
        if let Ok(blk) = chunk.try_into() {
            unpack_nvfp4_block_f32(blk, global_scale, &mut tmp);
            dst.copy_from_slice(&tmp);
        }
    }
    Ok(())
}

/// Dequantizes a single row of packed `MXFP8` blocks into `out` with zero heap allocation.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] when `out` is empty or not divisible by `32`, or
/// `row_bytes.len()` does not equal `(out.len() / 32) * 33`.
pub fn dequantize_mxfp8_row_bytes(row_bytes: &[u8], out: &mut [f32]) -> Result<(), K3Error> {
    if out.is_empty() || out.len() % MXFP8_BLOCK_ELEMENTS != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "MXFP8".to_owned(),
            offset: 0,
            byte_len: row_bytes.len(),
            buffer_len: out.len(),
            reason: format!(
                "MXFP8 row length {} must be a positive multiple of {MXFP8_BLOCK_ELEMENTS}",
                out.len()
            ),
        });
    }
    let expected = (out.len() / MXFP8_BLOCK_ELEMENTS) * MXFP8_BLOCK_BYTES;
    if row_bytes.len() != expected {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "MXFP8".to_owned(),
            offset: 0,
            byte_len: row_bytes.len(),
            buffer_len: expected,
            reason: format!(
                "MXFP8 row byte length {} != expected {expected}",
                row_bytes.len()
            ),
        });
    }

    let mut tmp = [0.0_f32; MXFP8_BLOCK_ELEMENTS];
    for (chunk, dst) in row_bytes
        .chunks_exact(MXFP8_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(MXFP8_BLOCK_ELEMENTS))
    {
        if let Ok(blk) = chunk.try_into() {
            unpack_mxfp8_block_f32(blk, &mut tmp);
            dst.copy_from_slice(&tmp);
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
#[inline]
fn dot_f32_vla_rvv(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    let mut rem = len;
    let sum: f32;
    // SAFETY: `pa` and `pb` each address at least `len` readable `f32` elements.
    // `vsetvli t0, zero, e32, m1, ta, ma` selects `VLMAX` across all RVV 1.0 `VLEN >= 128`
    // cores (`VLEN = 256` and `VLEN = 1024`), avoiding reserved `rd = x0, rs1 != x0` encodings.
    unsafe {
        core::arch::asm!(
            "vsetvli t0, zero, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "2:",
            "vsetvli t0, {rem}, e32, m1, tu, ma",
            "vle32.v v1, ({pa})",
            "vle32.v v2, ({pb})",
            "vfmacc.vv v0, v1, v2",
            "slli t1, t0, 2",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            "vsetvli t0, zero, e32, m1, ta, ma",
            "vmv.v.i v3, 0",
            "vfredusum.vs v3, v0, v3",
            "vfmv.f.s {sum}, v3",
            pa = inout(reg) pa,
            pb = inout(reg) pb,
            rem = inout(reg) rem,
            sum = out(freg) sum,
            out("t0") _,
            out("t1") _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            options(nostack, readonly),
        );
    }
    sum
}

#[inline]
fn dot_block_f32_dispatch(w: &[f32], x: &[f32]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_f32_vla_rvv(w, x)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        let mut acc = 0.0_f32;
        for (&wi, &xi) in w.iter().zip(x.iter()) {
            acc += wi * xi;
        }
        acc
    }
}

/// Computes a streaming zero-allocation `NVFP4` row dot product using portable scalar arithmetic.
#[must_use]
pub fn dot_nvfp4_row_f32_scalar(row_bytes: &[u8], input: &[f32], global_scale: f32) -> f32 {
    let mut acc = 0.0_f32;
    let mut w_buf = [0.0_f32; NVFP4_BLOCK_ELEMENTS];
    for (chunk, x_chunk) in row_bytes
        .chunks_exact(NVFP4_BLOCK_BYTES)
        .zip(input.chunks_exact(NVFP4_BLOCK_ELEMENTS))
    {
        if let Ok(blk) = chunk.try_into() {
            unpack_nvfp4_block_f32(blk, global_scale, &mut w_buf);
            for (&wi, &xi) in w_buf.iter().zip(x_chunk.iter()) {
                acc += wi * xi;
            }
        }
    }
    acc
}

/// Computes a streaming zero-allocation `NVFP4` row dot product using VLA RVV 1.0 (`VLEN=256/1024`).
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[must_use]
pub fn dot_nvfp4_row_f32_rvv(row_bytes: &[u8], input: &[f32], global_scale: f32) -> f32 {
    let mut acc = 0.0_f32;
    let mut w_buf = [0.0_f32; NVFP4_BLOCK_ELEMENTS];
    for (chunk, x_chunk) in row_bytes
        .chunks_exact(NVFP4_BLOCK_BYTES)
        .zip(input.chunks_exact(NVFP4_BLOCK_ELEMENTS))
    {
        if let Ok(blk) = chunk.try_into() {
            unpack_nvfp4_block_f32(blk, global_scale, &mut w_buf);
            acc += dot_f32_vla_rvv(&w_buf, x_chunk);
        }
    }
    acc
}

/// Computes a streaming zero-allocation `NVFP4` row dot product, dispatching to RVV 1.0 on
/// `riscv64` targets and [`dot_nvfp4_row_f32_scalar`] elsewhere.
#[must_use]
pub fn dot_nvfp4_row_f32(row_bytes: &[u8], input: &[f32], global_scale: f32) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_nvfp4_row_f32_rvv(row_bytes, input, global_scale)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        dot_nvfp4_row_f32_scalar(row_bytes, input, global_scale)
    }
}

/// Computes a streaming zero-allocation `MXFP8` row dot product using portable scalar arithmetic.
#[must_use]
pub fn dot_mxfp8_row_f32_scalar(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    let mut w_buf = [0.0_f32; MXFP8_BLOCK_ELEMENTS];
    for (chunk, x_chunk) in row_bytes
        .chunks_exact(MXFP8_BLOCK_BYTES)
        .zip(input.chunks_exact(MXFP8_BLOCK_ELEMENTS))
    {
        if let Ok(blk) = chunk.try_into() {
            unpack_mxfp8_block_f32(blk, &mut w_buf);
            for (&wi, &xi) in w_buf.iter().zip(x_chunk.iter()) {
                acc += wi * xi;
            }
        }
    }
    acc
}

/// Computes a streaming zero-allocation `MXFP8` row dot product using VLA RVV 1.0 (`VLEN=256/1024`).
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[must_use]
pub fn dot_mxfp8_row_f32_rvv(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    let mut w_buf = [0.0_f32; MXFP8_BLOCK_ELEMENTS];
    for (chunk, x_chunk) in row_bytes
        .chunks_exact(MXFP8_BLOCK_BYTES)
        .zip(input.chunks_exact(MXFP8_BLOCK_ELEMENTS))
    {
        if let Ok(blk) = chunk.try_into() {
            unpack_mxfp8_block_f32(blk, &mut w_buf);
            acc += dot_f32_vla_rvv(&w_buf, x_chunk);
        }
    }
    acc
}

/// Computes a streaming zero-allocation `MXFP8` row dot product, dispatching to RVV 1.0 on
/// `riscv64` targets and [`dot_mxfp8_row_f32_scalar`] elsewhere.
#[must_use]
pub fn dot_mxfp8_row_f32(row_bytes: &[u8], input: &[f32]) -> f32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dot_mxfp8_row_f32_rvv(row_bytes, input)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        dot_mxfp8_row_f32_scalar(row_bytes, input)
    }
}

fn validate_micro_gemm_args(
    op_name: &str,
    expected_quant: QuantType,
    output_len: usize,
    weights: &TensorView<'_>,
    inputs_len: usize,
    m: usize,
    extra_scale: Option<f32>,
) -> Result<(usize, usize), K3Error> {
    if let Some(s) = extra_scale {
        if !s.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: weights.name().to_owned(),
                offset: weights.offset(),
                byte_len: weights.byte_len(),
                buffer_len: weights.as_bytes().len(),
                reason: format!("{op_name}: scale parameter must be finite, got {s}"),
            });
        }
    }
    if m == 0 || output_len == 0 || inputs_len == 0 || output_len % m != 0 || inputs_len % m != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: output_len.saturating_mul(size_of::<f32>()),
            buffer_len: inputs_len.saturating_mul(size_of::<f32>()),
            reason: format!(
                "{op_name}: invalid batch m={m}, output_len={output_len}, inputs_len={inputs_len}"
            ),
        });
    }
    let n = output_len / m;
    let k = inputs_len / m;
    validate_quant_matvec_dimensions(expected_quant, n, weights, k)
}

/// Computes zero-allocation streaming matrix-vector multiplication for `QuantType::NVFP4`
/// (`[N, K] * [K] -> [N]`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `QuantType`, non-finite `global_scale`,
/// misaligned shapes, or truncated weight buffers.
pub fn gemv_nvfp4_f32(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
    global_scale: f32,
) -> Result<(), K3Error> {
    gemm_nvfp4_f32(output, weights, input, 1, global_scale)
}

/// Computes zero-allocation streaming batched matrix multiplication for `QuantType::NVFP4`
/// (`[M, K] * [N, K]^T -> [M, N]`), decoding each weight micro-block once per `8`-token tile.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `QuantType`, non-finite `global_scale`,
/// invalid batch dimensions, or truncated weight buffers.
pub fn gemm_nvfp4_f32(
    output: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    m: usize,
    global_scale: f32,
) -> Result<(), K3Error> {
    const M_TILE: usize = 8;
    let (n, k) = validate_micro_gemm_args(
        "gemm_nvfp4_f32",
        QuantType::NVFP4,
        output.len(),
        weights,
        inputs.len(),
        m,
        Some(global_scale),
    )?;
    let blocks_per_row = k / NVFP4_BLOCK_ELEMENTS;
    let row_bytes = blocks_per_row * NVFP4_BLOCK_BYTES;
    let raw = weights.as_bytes();
    let mut w_buf = [0.0_f32; NVFP4_BLOCK_ELEMENTS];

    for m_start in (0..m).step_by(M_TILE) {
        let m_len = (m - m_start).min(M_TILE);
        for r in 0..n {
            let row_off = r * row_bytes;
            let mut acc = [0.0_f32; M_TILE];
            for b in 0..blocks_per_row {
                let blk_off = row_off + b * NVFP4_BLOCK_BYTES;
                if let Ok(blk) = raw[blk_off..blk_off + NVFP4_BLOCK_BYTES].try_into() {
                    unpack_nvfp4_block_f32(blk, global_scale, &mut w_buf);
                    let col = b * NVFP4_BLOCK_ELEMENTS;
                    for (t, slot) in acc.iter_mut().enumerate().take(m_len) {
                        let x_off = (m_start + t) * k + col;
                        *slot += dot_block_f32_dispatch(
                            &w_buf,
                            &inputs[x_off..x_off + NVFP4_BLOCK_ELEMENTS],
                        );
                    }
                }
            }
            for (t, &val) in acc.iter().enumerate().take(m_len) {
                output[(m_start + t) * n + r] = val;
            }
        }
    }
    Ok(())
}

/// Computes zero-allocation streaming matrix-vector multiplication for `QuantType::MXFP8`
/// (`[N, K] * [K] -> [N]`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `QuantType`, misaligned shapes, or truncated
/// weight buffers.
pub fn gemv_mxfp8_f32(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    gemm_mxfp8_f32(output, weights, input, 1)
}

/// Computes zero-allocation streaming batched matrix multiplication for `QuantType::MXFP8`
/// (`[M, K] * [N, K]^T -> [M, N]`), decoding each weight block once per `8`-token tile.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `QuantType`, invalid batch dimensions, or
/// truncated weight buffers.
pub fn gemm_mxfp8_f32(
    output: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    m: usize,
) -> Result<(), K3Error> {
    const M_TILE: usize = 8;
    let (n, k) = validate_micro_gemm_args(
        "gemm_mxfp8_f32",
        QuantType::MXFP8,
        output.len(),
        weights,
        inputs.len(),
        m,
        None,
    )?;
    let blocks_per_row = k / MXFP8_BLOCK_ELEMENTS;
    let row_bytes = blocks_per_row * MXFP8_BLOCK_BYTES;
    let raw = weights.as_bytes();
    let mut w_buf = [0.0_f32; MXFP8_BLOCK_ELEMENTS];

    for m_start in (0..m).step_by(M_TILE) {
        let m_len = (m - m_start).min(M_TILE);
        for r in 0..n {
            let row_off = r * row_bytes;
            let mut acc = [0.0_f32; M_TILE];
            for b in 0..blocks_per_row {
                let blk_off = row_off + b * MXFP8_BLOCK_BYTES;
                if let Ok(blk) = raw[blk_off..blk_off + MXFP8_BLOCK_BYTES].try_into() {
                    unpack_mxfp8_block_f32(blk, &mut w_buf);
                    let col = b * MXFP8_BLOCK_ELEMENTS;
                    for (t, slot) in acc.iter_mut().enumerate().take(m_len) {
                        let x_off = (m_start + t) * k + col;
                        *slot += dot_block_f32_dispatch(
                            &w_buf,
                            &inputs[x_off..x_off + MXFP8_BLOCK_ELEMENTS],
                        );
                    }
                }
            }
            for (t, &val) in acc.iter().enumerate().take(m_len) {
                output[(m_start + t) * n + r] = val;
            }
        }
    }
    Ok(())
}

fn pack_a_tile_stack(
    act_i8: &[i8],
    m_start: usize,
    m_len: usize,
    k: usize,
    col: usize,
    a_tile: &mut [i8; TILE_BYTES],
) {
    a_tile.fill(0);
    for r in 0..m_len {
        let src_off = (m_start + r) * k + col;
        let dst_off = r * TILE_K;
        a_tile[dst_off..dst_off + TILE_K].copy_from_slice(&act_i8[src_off..src_off + TILE_K]);
    }
}

/// Computes zero-allocation block-scaled `8 x 16` `i8` GEMM for `QuantType::NVFP4` via
/// [`crate::ime::gemm_i8_ime`] (`smt.vmadot` on `A100` `vlenb = 128`, RVV 1.0 on `X100`, scalar
/// elsewhere and under Miri).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `QuantType`, non-finite `act_scale` or
/// `global_scale`, invalid batch dimensions, or truncated weight buffers.
pub fn gemm_nvfp4_ime_i8(
    output: &mut [f32],
    weights: &TensorView<'_>,
    act_i8: &[i8],
    act_scale: f32,
    m: usize,
    global_scale: f32,
) -> Result<(), K3Error> {
    if !global_scale.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!("gemm_nvfp4_ime_i8: global_scale must be finite, got {global_scale}"),
        });
    }
    let (n, k) = validate_micro_gemm_args(
        "gemm_nvfp4_ime_i8",
        QuantType::NVFP4,
        output.len(),
        weights,
        act_i8.len(),
        m,
        Some(act_scale),
    )?;
    let k_chunks = k / TILE_K;
    let row_bytes = k_chunks * NVFP4_BLOCK_BYTES;
    let raw = weights.as_bytes();
    let m_tiles = tile_count(m);
    let n_tiles = tile_count(n);

    let mut a_tile = [0_i8; TILE_BYTES];
    let mut b_tile = [0_i8; TILE_BYTES];
    let mut w_chunk = [0_i8; TILE_K];
    let mut w_scales = [0.0_f32; TILE_N];

    for mt in 0..m_tiles {
        let m_start = mt * TILE_M;
        let m_len = (m - m_start).min(TILE_M);
        for nt in 0..n_tiles {
            let n_start = nt * TILE_N;
            let n_len = (n - n_start).min(TILE_N);
            let mut acc = [0.0_f32; TILE_C];

            for ch in 0..k_chunks {
                pack_a_tile_stack(act_i8, m_start, m_len, k, ch * TILE_K, &mut a_tile);
                b_tile.fill(0);
                w_scales.fill(0.0);
                for (j, sc_slot) in w_scales.iter_mut().enumerate().take(n_len) {
                    let off = (n_start + j) * row_bytes + ch * NVFP4_BLOCK_BYTES;
                    if let Ok(blk) = raw[off..off + NVFP4_BLOCK_BYTES].try_into() {
                        *sc_slot = unpack_nvfp4_block_i8(blk, global_scale, &mut w_chunk);
                        b_tile[j * TILE_K..(j + 1) * TILE_K].copy_from_slice(&w_chunk);
                    }
                }
                gemm_i8_ime(&a_tile, 1, &b_tile, 0..1, 1, |_, _, tile_c| {
                    for i in 0..m_len {
                        for j in 0..n_len {
                            let eff = w_scales[j] * act_scale;
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "8x16 i8 tile dot fits comfortably in f32 mantissa"
                            )]
                            {
                                acc[i * TILE_N + j] += (tile_c[i * TILE_N + j] as f32) * eff;
                            }
                        }
                    }
                });
            }

            for i in 0..m_len {
                let dst_off = (m_start + i) * n + n_start;
                output[dst_off..dst_off + n_len]
                    .copy_from_slice(&acc[i * TILE_N..i * TILE_N + n_len]);
            }
        }
    }
    Ok(())
}

/// Computes zero-allocation block-scaled `8 x 16` `i8` GEMM for `QuantType::MXFP8` via
/// [`crate::ime::gemm_i8_ime`] (`smt.vmadot` on `A100` `vlenb = 128`, RVV 1.0 on `X100`, scalar
/// elsewhere and under Miri).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `QuantType`, non-finite `act_scale`, invalid
/// batch dimensions, or truncated weight buffers.
pub fn gemm_mxfp8_ime_i8(
    output: &mut [f32],
    weights: &TensorView<'_>,
    act_i8: &[i8],
    act_scale: f32,
    m: usize,
) -> Result<(), K3Error> {
    let (n, k) = validate_micro_gemm_args(
        "gemm_mxfp8_ime_i8",
        QuantType::MXFP8,
        output.len(),
        weights,
        act_i8.len(),
        m,
        Some(act_scale),
    )?;
    let blocks_per_row = k / MXFP8_BLOCK_ELEMENTS;
    let row_bytes = blocks_per_row * MXFP8_BLOCK_BYTES;
    let raw = weights.as_bytes();
    let m_tiles = tile_count(m);
    let n_tiles = tile_count(n);

    let mut a_tile = [0_i8; TILE_BYTES];
    let mut b_tile0 = [0_i8; TILE_BYTES];
    let mut b_tile1 = [0_i8; TILE_BYTES];
    let mut w_blk = [0_i8; MXFP8_BLOCK_ELEMENTS];
    let mut w_scales = [0.0_f32; TILE_N];

    for mt in 0..m_tiles {
        let m_start = mt * TILE_M;
        let m_len = (m - m_start).min(TILE_M);
        for nt in 0..n_tiles {
            let n_start = nt * TILE_N;
            let n_len = (n - n_start).min(TILE_N);
            let mut acc = [0.0_f32; TILE_C];

            for b in 0..blocks_per_row {
                b_tile0.fill(0);
                b_tile1.fill(0);
                w_scales.fill(0.0);
                for (j, sc_slot) in w_scales.iter_mut().enumerate().take(n_len) {
                    let off = (n_start + j) * row_bytes + b * MXFP8_BLOCK_BYTES;
                    if let Ok(blk) = raw[off..off + MXFP8_BLOCK_BYTES].try_into() {
                        *sc_slot = unpack_mxfp8_block_i8(blk, &mut w_blk);
                        b_tile0[j * TILE_K..(j + 1) * TILE_K].copy_from_slice(&w_blk[..TILE_K]);
                        b_tile1[j * TILE_K..(j + 1) * TILE_K].copy_from_slice(&w_blk[TILE_K..]);
                    }
                }
                let col = b * MXFP8_BLOCK_ELEMENTS;
                for (half, b_half) in [(0_usize, &b_tile0), (TILE_K, &b_tile1)] {
                    pack_a_tile_stack(act_i8, m_start, m_len, k, col + half, &mut a_tile);
                    gemm_i8_ime(&a_tile, 1, b_half, 0..1, 1, |_, _, tile_c| {
                        for i in 0..m_len {
                            for j in 0..n_len {
                                let eff = w_scales[j] * act_scale;
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "8x16 i8 tile dot fits comfortably in f32 mantissa"
                                )]
                                {
                                    acc[i * TILE_N + j] += (tile_c[i * TILE_N + j] as f32) * eff;
                                }
                            }
                        }
                    });
                }
            }

            for i in 0..m_len {
                let dst_off = (m_start + i) * n + n_start;
                output[dst_off..dst_off + n_len]
                    .copy_from_slice(&acc[i * TILE_N..i * TILE_N + n_len]);
            }
        }
    }
    Ok(())
}

fn validate_xielu_args(
    out: &[f32],
    input: &[f32],
    alpha_p: f32,
    alpha_n: f32,
    beta: f32,
    eps: f32,
) -> Result<(), K3Error> {
    if !alpha_p.is_finite() || !alpha_n.is_finite() || !beta.is_finite() || !eps.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: size_of_val(out),
            buffer_len: size_of_val(input),
            reason: format!(
                "xIELU parameters must be finite: alpha_p={alpha_p}, alpha_n={alpha_n}, beta={beta}, eps={eps}"
            ),
        });
    }
    if input.is_empty() || out.len() != input.len() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: 0,
            byte_len: size_of_val(out),
            buffer_len: size_of_val(input),
            reason: format!(
                "dimension mismatch: input={}, out={}",
                input.len(),
                out.len()
            ),
        });
    }
    if let Some((idx, &val)) = input.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: idx * size_of::<f32>(),
            byte_len: size_of::<f32>(),
            buffer_len: size_of_val(input),
            reason: format!("non-finite xIELU input at index {idx}: {val}"),
        });
    }
    Ok(())
}

/// Evaluates the trainable piecewise `xIELU` activation (`apertus`) using portable scalar math:
/// - `x > 0`: `alpha_p * x^2 + beta * x`
/// - `x <= 0`: `alpha_n * (expm1(min(x, eps)) - x) + beta * x` (when `eps < 0`, otherwise `min(x, eps) == x`)
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched slices or non-finite inputs/parameters.
pub fn xielu_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    alpha_p: f32,
    alpha_n: f32,
    beta: f32,
    eps: f32,
) -> Result<(), K3Error> {
    validate_xielu_args(out, input, alpha_p, alpha_n, beta, eps)?;
    for (dst, &x) in out.iter_mut().zip(input.iter()) {
        let y = if x > 0.0_f32 {
            (alpha_p * x + beta) * x
        } else {
            let xc = if eps < 0.0_f32 && x > eps { eps } else { x };
            alpha_n * (xc.exp_m1() - x) + beta * x
        };
        if !y.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "xielu".to_owned(),
                offset: 0,
                byte_len: size_of_val(out),
                buffer_len: size_of_val(input),
                reason: format!("xIELU evaluation overflowed to non-finite output for input {x}"),
            });
        }
        *dst = y;
    }
    Ok(())
}

/// Evaluates the trainable piecewise `xIELU` activation (`apertus`) using VLA RVV 1.0
/// (`e32, m2`, compatible with both `VLEN = 256` and `VLEN = 1024`) with Cody-Waite range
/// reduction and degree-6 Taylor `expm1` (preserving full precision when `k == 0`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched slices or non-finite inputs/parameters.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
#[expect(
    clippy::too_many_lines,
    reason = "VLA RVV 1.0 piecewise xIELU inline assembly with Cody-Waite expm1 reduction"
)]
pub fn xielu_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    alpha_p: f32,
    alpha_n: f32,
    beta: f32,
    eps: f32,
) -> Result<(), K3Error> {
    validate_xielu_args(out, input, alpha_p, alpha_n, beta, eps)?;

    let zero_f = 0.0_f32;
    let neg_one = -1.0_f32;
    let neg20 = -20.0_f32;
    let one = 1.0_f32;
    let inv_ln2 = std::f32::consts::LOG2_E;
    let ln2_hi = 0.693_145_75_f32;
    let ln2_lo = 1.428_606_8e-6_f32;
    let c6 = 1.0_f32 / 720.0_f32;
    let c5 = 1.0_f32 / 120.0_f32;
    let c4 = 1.0_f32 / 24.0_f32;
    let c3 = 1.0_f32 / 6.0_f32;
    let c2 = 0.5_f32;
    let bias127: i32 = 127;
    let kmin: i32 = -126;
    let neg_cap = if eps < 0.0_f32 { eps } else { 0.0_f32 };

    let mut pin = input.as_ptr();
    let mut pout = out.as_mut_ptr();
    let mut rem = input.len();

    // SAFETY: `validate_xielu_args` verified identical non-zero lengths and finite inputs/params.
    // Register groups use `e32, m2` (even registers `v2..v30`) so mask register `v0` never aliases
    // any data operand, and `vsetvli` strip-mining is safe for every `VLEN >= 128` (`256`/`1024`).
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m2, ta, ma",
            "vle32.v v2, ({pin})",
            // pos = (alpha_p * x + beta) * x
            "vfmul.vf v4, v2, {alpha_p}",
            "vfadd.vf v4, v4, {beta}",
            "vfmul.vv v4, v4, v2",
            // xc = clamp(min(x, neg_cap), -20.0, 0.0)
            "vfmin.vf v6, v2, {neg_cap}",
            "vfmax.vf v8, v6, {neg20}",
            "vfmin.vf v8, v8, {zero_f}",
            // k = round(xc / ln2)
            "vfmul.vf v10, v8, {inv_ln2}",
            "vfcvt.x.f.v v12, v10",
            "vfcvt.f.x.v v10, v12",
            // r = (xc - k * ln2_hi) - k * ln2_lo
            "vfmul.vf v14, v10, {ln2_hi}",
            "vfsub.vv v16, v8, v14",
            "vfmul.vf v14, v10, {ln2_lo}",
            "vfsub.vv v16, v16, v14",
            // poly_m1 = expm1(r) = (((((c6*r + c5)*r + c4)*r + c3)*r + c2)*r + 1)*r
            "vfmv.v.f v18, {c6}",
            "vfmul.vv v18, v18, v16",
            "vfadd.vf v18, v18, {c5}",
            "vfmul.vv v18, v18, v16",
            "vfadd.vf v18, v18, {c4}",
            "vfmul.vv v18, v18, v16",
            "vfadd.vf v18, v18, {c3}",
            "vfmul.vv v18, v18, v16",
            "vfadd.vf v18, v18, {c2}",
            "vfmul.vv v18, v18, v16",
            "vfadd.vf v18, v18, {one}",
            "vfmul.vv v18, v18, v16",
            // pow2k = 2^clamp(k, -126, 0)
            "vmax.vx v20, v12, {kmin}",
            "vmin.vx v20, v20, zero",
            "vadd.vx v20, v20, {bias127}",
            "vsll.vi v20, v20, 23",
            // general = (poly_m1 + 1.0) * pow2k - 1.0
            "vfadd.vf v22, v18, {one}",
            "vfmul.vv v22, v22, v20",
            "vfsub.vf v22, v22, {one}",
            // Keep cancellation-free poly_m1 when k == 0
            "vmseq.vi v0, v12, 0",
            "vmerge.vvm v22, v22, v18, v0",
            // Clamp xc < -20.0 to expm1 = -1.0
            "vmflt.vf v0, v6, {neg20}",
            "vfmerge.vfm v22, v22, {neg_one}, v0",
            // neg = alpha_n * (expm1 - x) + beta * x
            "vfsub.vv v24, v22, v2",
            "vfmul.vf v24, v24, {alpha_n}",
            "vfmul.vf v26, v2, {beta}",
            "vfadd.vv v24, v24, v26",
            // Select positive branch where x > 0.0
            "vmfgt.vf v0, v2, {zero_f}",
            "vmerge.vvm v28, v24, v4, v0",
            "vse32.v v28, ({pout})",
            "slli t1, t0, 2",
            "add {pin}, {pin}, t1",
            "add {pout}, {pout}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pin = inout(reg) pin,
            pout = inout(reg) pout,
            rem = inout(reg) rem,
            bias127 = in(reg) bias127,
            kmin = in(reg) kmin,
            alpha_p = in(freg) alpha_p,
            alpha_n = in(freg) alpha_n,
            beta = in(freg) beta,
            neg_cap = in(freg) neg_cap,
            zero_f = in(freg) zero_f,
            neg_one = in(freg) neg_one,
            neg20 = in(freg) neg20,
            one = in(freg) one,
            inv_ln2 = in(freg) inv_ln2,
            ln2_hi = in(freg) ln2_hi,
            ln2_lo = in(freg) ln2_lo,
            c6 = in(freg) c6,
            c5 = in(freg) c5,
            c4 = in(freg) c4,
            c3 = in(freg) c3,
            c2 = in(freg) c2,
            out("t0") _,
            out("t1") _,
            out("v0") _,
            out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v6") _, out("v7") _,
            out("v8") _, out("v9") _,
            out("v10") _, out("v11") _,
            out("v12") _, out("v13") _,
            out("v14") _, out("v15") _,
            out("v16") _, out("v17") _,
            out("v18") _, out("v19") _,
            out("v20") _, out("v21") _,
            out("v22") _, out("v23") _,
            out("v24") _, out("v25") _,
            out("v26") _, out("v27") _,
            out("v28") _, out("v29") _,
            options(nostack),
        );
    }

    if let Some((idx, &val)) = out.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "xielu".to_owned(),
            offset: idx * size_of::<f32>(),
            byte_len: size_of::<f32>(),
            buffer_len: size_of_val(out),
            reason: format!(
                "xIELU evaluation overflowed to non-finite output {val} at index {idx}"
            ),
        });
    }
    Ok(())
}

/// Evaluates the trainable piecewise `xIELU` activation (`apertus`), dispatching to RVV 1.0 on
/// `riscv64` targets and [`xielu_f32_scalar`] elsewhere.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched slices or non-finite inputs/parameters.
pub fn xielu_f32(
    out: &mut [f32],
    input: &[f32],
    alpha_p: f32,
    alpha_n: f32,
    beta: f32,
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        xielu_f32_rvv(out, input, alpha_p, alpha_n, beta, eps)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        xielu_f32_scalar(out, input, alpha_p, alpha_n, beta, eps)
    }
}

/// Fixed 128-byte little-endian header describing a derived `ime_tile_8x16` layout file.
///
/// Tile bytes begin at `tiles_offset == 128` (`[n_tile][k_chunk][8][16]` `i8`), guaranteeing
/// `128-byte` alignment for every tile under read-only `MAP_SHARED` `mmap` execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImeTileFileHeader {
    /// Original quantization format ID (`QuantType::ggml_type_id()` or `u32::MAX` for raw `i8`).
    pub quant_type_id: u32,
    /// Logical output row count `N`.
    pub rows: u64,
    /// Logical inner dimension `K`.
    pub cols: u64,
    /// Padded inner dimension (`>= cols`, exact multiple of [`TILE_K`]).
    pub k_padded: u64,
    /// Number of `8`-row output tiles (`rows.div_ceil(8)`).
    pub n_tiles: u64,
    /// Number of `16`-element reduction chunks (`k_padded / 16`).
    pub k_chunks: u64,
    /// Byte offset to packed `8 x 16` `i8` tiles (always `128`).
    pub tiles_offset: u64,
    /// Exact byte length of packed tile payload (`n_tiles * k_chunks * 128`).
    pub tiles_bytes: u64,
    /// Byte offset to per-row per-chunk `f32` scale table (`tiles_offset + tiles_bytes`).
    pub scales_offset: u64,
    /// Number of `f32` scale entries (`n_tiles * k_chunks * 8` when [`IME_TILE_FLAG_HAS_SCALES`] is set).
    pub scales_count: u64,
    /// Tensor-level global scale factor recorded for `NVFP4` (`1.0` otherwise).
    pub global_scale: f32,
    /// Bitmask of format flags (`IME_TILE_FLAG_HAS_SCALES`).
    pub flags: u32,
    /// `FNV-1a` 64-bit checksum over `[tiles_offset..total_bytes]`.
    pub payload_fnv1a64: u64,
}

impl ImeTileFileHeader {
    /// Returns the total byte size of the header plus tile and scale payloads.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if the computed size overflows `usize`.
    pub fn total_bytes(&self) -> Result<usize, K3Error> {
        let scale_bytes = self
            .scales_count
            .checked_mul(size_of::<f32>() as u64)
            .ok_or_else(|| header_err("scale table byte size overflow"))?;
        let total = self
            .scales_offset
            .checked_add(scale_bytes)
            .ok_or_else(|| header_err("derived IME file size overflow"))?;
        usize::try_from(total).map_err(|_| header_err("derived IME file size exceeds usize"))
    }

    /// Serializes this header into a canonical zero-padded `128-byte` little-endian record.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; IME_TILE_FILE_HEADER_BYTES] {
        let mut buf = [0_u8; IME_TILE_FILE_HEADER_BYTES];
        buf[0..8].copy_from_slice(&IME_TILE_FILE_MAGIC);
        buf[8..12].copy_from_slice(&IME_TILE_FILE_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&self.quant_type_id.to_le_bytes());
        buf[16..24].copy_from_slice(&self.rows.to_le_bytes());
        buf[24..32].copy_from_slice(&self.cols.to_le_bytes());
        buf[32..40].copy_from_slice(&self.k_padded.to_le_bytes());
        buf[40..48].copy_from_slice(&self.n_tiles.to_le_bytes());
        buf[48..56].copy_from_slice(&self.k_chunks.to_le_bytes());
        buf[56..64].copy_from_slice(&self.tiles_offset.to_le_bytes());
        buf[64..72].copy_from_slice(&self.tiles_bytes.to_le_bytes());
        buf[72..80].copy_from_slice(&self.scales_offset.to_le_bytes());
        buf[80..88].copy_from_slice(&self.scales_count.to_le_bytes());
        buf[88..92].copy_from_slice(&self.global_scale.to_le_bytes());
        buf[92..96].copy_from_slice(&self.flags.to_le_bytes());
        buf[96..104].copy_from_slice(&self.payload_fnv1a64.to_le_bytes());
        buf
    }

    /// Parses and strictly validates a `128-byte` header prefix from `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if the header is truncated, has an invalid magic,
    /// version, flags, reserved bytes, alignment, or inconsistent dimensions.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, K3Error> {
        if bytes.len() < IME_TILE_FILE_HEADER_BYTES {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ime_tile_8x16".to_owned(),
                offset: 0,
                byte_len: IME_TILE_FILE_HEADER_BYTES,
                buffer_len: bytes.len(),
                reason: format!(
                    "header truncated: got {} bytes, need {IME_TILE_FILE_HEADER_BYTES}",
                    bytes.len()
                ),
            });
        }
        if bytes[0..8] != IME_TILE_FILE_MAGIC {
            return Err(header_err("invalid ime_tile_8x16 magic header"));
        }
        let version = read_u32_le(bytes, 8);
        if version != IME_TILE_FILE_VERSION {
            return Err(header_err(&format!(
                "unsupported ime_tile_8x16 format version {version}"
            )));
        }
        if bytes[104..IME_TILE_FILE_HEADER_BYTES]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(header_err(
                "non-zero reserved bytes in ime_tile_8x16 header",
            ));
        }

        let header = Self {
            quant_type_id: read_u32_le(bytes, 12),
            rows: read_u64_le(bytes, 16),
            cols: read_u64_le(bytes, 24),
            k_padded: read_u64_le(bytes, 32),
            n_tiles: read_u64_le(bytes, 40),
            k_chunks: read_u64_le(bytes, 48),
            tiles_offset: read_u64_le(bytes, 56),
            tiles_bytes: read_u64_le(bytes, 64),
            scales_offset: read_u64_le(bytes, 72),
            scales_count: read_u64_le(bytes, 80),
            global_scale: f32::from_le_bytes([bytes[88], bytes[89], bytes[90], bytes[91]]),
            flags: read_u32_le(bytes, 92),
            payload_fnv1a64: read_u64_le(bytes, 96),
        };
        header.validate_invariants()?;
        Ok(header)
    }

    fn validate_invariants(&self) -> Result<(), K3Error> {
        if self.quant_type_id != IME_RAW_I8_QUANT_ID
            && QuantType::from_gguf_type_id(self.quant_type_id).is_none()
        {
            return Err(header_err(&format!(
                "unknown quant_type_id {} in ime_tile_8x16 header",
                self.quant_type_id
            )));
        }
        if !self.global_scale.is_finite() {
            return Err(header_err(
                "non-finite global_scale in ime_tile_8x16 header",
            ));
        }
        if (self.flags & !IME_TILE_FLAG_HAS_SCALES) != 0 {
            return Err(header_err(&format!(
                "unknown flags 0x{:08X} in ime_tile_8x16 header",
                self.flags
            )));
        }
        if self.rows == 0
            || self.cols == 0
            || self.k_padded < self.cols
            || self.k_padded % (TILE_K as u64) != 0
        {
            return Err(header_err(
                "invalid rows/cols/k_padded in ime_tile_8x16 header",
            ));
        }
        if self.tiles_offset != IME_TILE_FILE_HEADER_BYTES as u64
            || self.tiles_offset % (IME_TILE_FILE_ALIGN as u64) != 0
        {
            return Err(header_err(
                "tiles_offset must equal 128 and be 128-byte aligned",
            ));
        }
        let expected_n_tiles = self.rows.div_ceil(TILE_N as u64);
        let expected_k_chunks = self.k_padded / (TILE_K as u64);
        if self.n_tiles != expected_n_tiles || self.k_chunks != expected_k_chunks {
            return Err(header_err(
                "n_tiles or k_chunks mismatch in ime_tile_8x16 header",
            ));
        }
        let expected_tiles_bytes = self
            .n_tiles
            .checked_mul(self.k_chunks)
            .and_then(|t| t.checked_mul(TILE_BYTES as u64))
            .ok_or_else(|| header_err("tiles_bytes overflow in ime_tile_8x16 header"))?;
        if self.tiles_bytes != expected_tiles_bytes {
            return Err(header_err("tiles_bytes mismatch in ime_tile_8x16 header"));
        }
        let expected_scales_offset = self
            .tiles_offset
            .checked_add(self.tiles_bytes)
            .ok_or_else(|| header_err("scales_offset overflow in ime_tile_8x16 header"))?;
        if self.scales_offset != expected_scales_offset {
            return Err(header_err("scales_offset mismatch in ime_tile_8x16 header"));
        }
        let expected_scales = if (self.flags & IME_TILE_FLAG_HAS_SCALES) != 0 {
            self.n_tiles
                .checked_mul(self.k_chunks)
                .and_then(|t| t.checked_mul(TILE_N as u64))
                .ok_or_else(|| header_err("scales_count overflow in ime_tile_8x16 header"))?
        } else {
            0
        };
        if self.scales_count != expected_scales {
            return Err(header_err("scales_count mismatch in ime_tile_8x16 header"));
        }
        let _ = self.total_bytes()?;
        Ok(())
    }
}

fn header_err(reason: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: "ime_tile_8x16".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.to_owned(),
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[expect(
    clippy::too_many_arguments,
    reason = "streams one 16-element row chunk across supported quant types without heap allocation"
)]
fn pack_single_row_chunk_i8(
    quant: QuantType,
    raw: &[u8],
    row: usize,
    row_bytes: usize,
    ch: usize,
    i2_s_scale: f32,
    global_scale: f32,
    dst: &mut [i8; TILE_K],
) -> f32 {
    let row_off = row * row_bytes;
    match quant {
        QuantType::NVFP4 => {
            let off = row_off + ch * NVFP4_BLOCK_BYTES;
            if let Ok(blk) = raw[off..off + NVFP4_BLOCK_BYTES].try_into() {
                unpack_nvfp4_block_i8(blk, global_scale, dst)
            } else {
                dst.fill(0);
                0.0
            }
        }
        QuantType::MXFP8 => {
            let blk_idx = ch / 2;
            let half = ch % 2;
            let off = row_off + blk_idx * MXFP8_BLOCK_BYTES;
            let mut full = [0_i8; MXFP8_BLOCK_ELEMENTS];
            if let Ok(blk) = raw[off..off + MXFP8_BLOCK_BYTES].try_into() {
                let scale = unpack_mxfp8_block_i8(blk, &mut full);
                dst.copy_from_slice(&full[half * TILE_K..(half + 1) * TILE_K]);
                scale
            } else {
                dst.fill(0);
                0.0
            }
        }
        QuantType::Q8_0 => {
            let blk_idx = ch / 2;
            let half = ch % 2;
            let off = row_off + blk_idx * Q8_0_BLOCK_BYTES;
            let d = f16_to_f32_finite(u16::from_le_bytes([raw[off], raw[off + 1]]));
            let q_off = off + 2 + half * TILE_K;
            for (slot, &b) in dst.iter_mut().zip(&raw[q_off..q_off + TILE_K]) {
                *slot = i8::from_ne_bytes([b]);
            }
            d
        }
        QuantType::Q4_0 => {
            let blk_idx = ch / 2;
            let half = ch % 2;
            let off = row_off + blk_idx * Q4_0_BLOCK_BYTES;
            let d = f16_to_f32_finite(u16::from_le_bytes([raw[off], raw[off + 1]]));
            for (i, slot) in dst.iter_mut().enumerate() {
                let byte = raw[off + 2 + i];
                let nibble = if half == 0 { byte & 0x0F } else { byte >> 4 };
                *slot = i8::from_ne_bytes([nibble]) - 8;
            }
            d
        }
        QuantType::I2_S => {
            let blk_idx = ch / (I2_S_BLOCK_ELEMENTS / TILE_K);
            let sub = ch % (I2_S_BLOCK_ELEMENTS / TILE_K);
            let off = row_off + blk_idx * I2_S_BLOCK_BYTES;
            let mut trits = [0_i8; I2_S_BLOCK_ELEMENTS];
            if let Ok(blk) = raw[off..off + I2_S_BLOCK_BYTES].try_into() {
                unpack_i2_s_block_i8(blk, &mut trits);
                dst.copy_from_slice(&trits[sub * TILE_K..(sub + 1) * TILE_K]);
                i2_s_scale
            } else {
                dst.fill(0);
                0.0
            }
        }
        _ => unreachable!("validated before streaming"),
    }
}

fn validate_tile_stream_input(
    weights: &TensorView<'_>,
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<(usize, f32), K3Error> {
    let quant = weights.quant();
    if !matches!(
        quant,
        QuantType::NVFP4 | QuantType::MXFP8 | QuantType::Q8_0 | QuantType::Q4_0 | QuantType::I2_S
    ) {
        return Err(K3Error::unsupported_tensor_quant(
            "write_ime_tile_8x16_stream",
            weights.name(),
            quant,
        ));
    }
    if !global_scale.is_finite() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!("global_scale must be finite, got {global_scale}"),
        });
    }
    if rows == 0 || cols == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!("invalid matrix dimensions rows={rows}, cols={cols}"),
        });
    }
    let block_elems = quant.block_elements();
    if cols % block_elems != 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "cols ({cols}) must be divisible by {quant:?} block size {block_elems}"
            ),
        });
    }
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| header_err("rows * cols overflow"))?;
    let required_bytes = quant.storage_bytes(weights.name(), total_elems)?;
    if weights.as_bytes().len() < required_bytes {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "{quant:?} buffer length {} < required {required_bytes}",
                weights.as_bytes().len()
            ),
        });
    }
    let row_bytes = (cols / block_elems) * quant.block_bytes();
    let i2_s_scale = if quant == QuantType::I2_S {
        read_i2_s_trailer_scale(&weights.as_bytes()[rows * row_bytes..])
    } else {
        1.0_f32
    };
    Ok((row_bytes, i2_s_scale))
}

fn write_io_err(path_label: &str, err: &std::io::Error) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: path_label.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: format!("I/O error writing ime_tile_8x16 layout: {err}"),
    }
}

struct TileStreamCtx<'a> {
    quant: QuantType,
    raw: &'a [u8],
    rows: usize,
    row_bytes: usize,
    n_tiles: usize,
    k_chunks: usize,
    i2_s_scale: f32,
    global_scale: f32,
}

impl TileStreamCtx<'_> {
    fn visit_tiles<E>(
        &self,
        mut on_tile: impl FnMut(&[u8; TILE_BYTES]) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut row_i8 = [0_i8; TILE_K];
        let mut block_buf = [0_u8; TILE_BYTES];
        for nt in 0..self.n_tiles {
            let n_start = nt * TILE_N;
            let n_len = (self.rows - n_start).min(TILE_N);
            for ch in 0..self.k_chunks {
                block_buf.fill(0);
                for j in 0..n_len {
                    let _ = pack_single_row_chunk_i8(
                        self.quant,
                        self.raw,
                        n_start + j,
                        self.row_bytes,
                        ch,
                        self.i2_s_scale,
                        self.global_scale,
                        &mut row_i8,
                    );
                    let dst = &mut block_buf[j * TILE_K..(j + 1) * TILE_K];
                    for (d, &q) in dst.iter_mut().zip(row_i8.iter()) {
                        *d = q.to_ne_bytes()[0];
                    }
                }
                on_tile(&block_buf)?;
            }
        }
        Ok(())
    }

    fn visit_scales<E>(
        &self,
        mut on_scales: impl FnMut(&[u8; TILE_N * size_of::<f32>()]) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut row_i8 = [0_i8; TILE_K];
        let mut scale_buf = [0_u8; TILE_N * size_of::<f32>()];
        for nt in 0..self.n_tiles {
            let n_start = nt * TILE_N;
            let n_len = (self.rows - n_start).min(TILE_N);
            for ch in 0..self.k_chunks {
                scale_buf.fill(0);
                for j in 0..n_len {
                    let sc = pack_single_row_chunk_i8(
                        self.quant,
                        self.raw,
                        n_start + j,
                        self.row_bytes,
                        ch,
                        self.i2_s_scale,
                        self.global_scale,
                        &mut row_i8,
                    );
                    scale_buf[j * 4..(j + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                }
                on_scales(&scale_buf)?;
            }
        }
        Ok(())
    }
}

/// Streams a derived `128-byte`-aligned `ime_tile_8x16` layout straight to `writer` without
/// materializing the repacked weight matrix in RAM.
///
/// Uses fixed stack buffers (`128` bytes per `8 x 16` tile and `32` bytes per `8`-row scale
/// group) across three sequential streaming passes (checksum, tiles, scales) so arbitrary
/// [`Write`] sinks without `Seek` receive a complete checksum-verified header first.
///
/// Supported source formats: `NVFP4`, `MXFP8`, `Q8_0`, `Q4_0`, and `I2_S`.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported source formats, or
/// [`K3Error::TensorBoundsError`] on invalid dimensions, non-finite `global_scale`, or I/O failure.
pub fn write_ime_tile_8x16_stream<W: Write>(
    writer: &mut W,
    weights: &TensorView<'_>,
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<ImeTileFileHeader, K3Error> {
    let (row_bytes, i2_s_scale) = validate_tile_stream_input(weights, rows, cols, global_scale)?;
    let quant = weights.quant();
    let k_padded = cols;
    let n_tiles = tile_count(rows);
    let k_chunks = k_padded / TILE_K;
    let tiles_bytes = (n_tiles as u64)
        .checked_mul(k_chunks as u64)
        .and_then(|t| t.checked_mul(TILE_BYTES as u64))
        .ok_or_else(|| header_err("tiles_bytes overflow"))?;
    let scales_offset = (IME_TILE_FILE_HEADER_BYTES as u64)
        .checked_add(tiles_bytes)
        .ok_or_else(|| header_err("scales_offset overflow"))?;
    let scales_count = (n_tiles as u64)
        .checked_mul(k_chunks as u64)
        .and_then(|t| t.checked_mul(TILE_N as u64))
        .ok_or_else(|| header_err("scales_count overflow"))?;
    let recorded_global_scale = if quant == QuantType::NVFP4 {
        global_scale
    } else {
        1.0_f32
    };
    let ctx = TileStreamCtx {
        quant,
        raw: weights.as_bytes(),
        rows,
        row_bytes,
        n_tiles,
        k_chunks,
        i2_s_scale,
        global_scale: recorded_global_scale,
    };

    // Pass 1: compute FNV-1a payload checksum (tiles followed by scales) with zero heap allocation.
    let mut hash = FNV1A_OFFSET_BASIS;
    ctx.visit_tiles::<K3Error>(|blk| {
        hash = fnv1a_update(hash, blk);
        Ok(())
    })?;
    ctx.visit_scales::<K3Error>(|sc| {
        hash = fnv1a_update(hash, sc);
        Ok(())
    })?;

    let header = ImeTileFileHeader {
        quant_type_id: quant.ggml_type_id(),
        rows: rows as u64,
        cols: cols as u64,
        k_padded: k_padded as u64,
        n_tiles: n_tiles as u64,
        k_chunks: k_chunks as u64,
        tiles_offset: IME_TILE_FILE_HEADER_BYTES as u64,
        tiles_bytes,
        scales_offset,
        scales_count,
        global_scale: recorded_global_scale,
        flags: IME_TILE_FLAG_HAS_SCALES,
        payload_fnv1a64: hash,
    };
    let _ = header.total_bytes()?;

    writer
        .write_all(&header.to_bytes())
        .map_err(|e| write_io_err(weights.name(), &e))?;
    // Pass 2 & Pass 3: stream 128-byte-aligned 8x16 i8 tiles, then per-row f32 scales.
    ctx.visit_tiles(|blk| {
        writer
            .write_all(blk)
            .map_err(|e| write_io_err(weights.name(), &e))
    })?;
    ctx.visit_scales(|sc| {
        writer
            .write_all(sc)
            .map_err(|e| write_io_err(weights.name(), &e))
    })?;
    writer
        .flush()
        .map_err(|e| write_io_err(weights.name(), &e))?;
    Ok(header)
}

/// Atomically writes a derived `ime_tile_8x16` file suitable for read-only `MAP_SHARED` `mmap`
/// execution by streaming to a sibling temp file, syncing, and renaming into `path`.
///
/// # Errors
///
/// Returns [`K3Error::CapabilityMismatch`] for unsupported source formats, or
/// [`K3Error::TensorBoundsError`] on invalid inputs or filesystem errors.
pub fn write_ime_tile_8x16_file(
    path: &Path,
    weights: &TensorView<'_>,
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<ImeTileFileHeader, K3Error> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| header_err("target ime_tile_8x16 path must have a valid file name"))?;
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    let path_label = path.to_string_lossy();

    let result = (|| -> Result<ImeTileFileHeader, K3Error> {
        let file = File::create(&tmp_path).map_err(|e| write_io_err(&path_label, &e))?;
        let mut writer = BufWriter::new(file);
        let header = write_ime_tile_8x16_stream(&mut writer, weights, rows, cols, global_scale)?;
        let inner = writer
            .into_inner()
            .map_err(|e| write_io_err(&path_label, e.error()))?;
        inner
            .sync_all()
            .map_err(|e| write_io_err(&path_label, &e))?;
        fs::rename(&tmp_path, path).map_err(|e| write_io_err(&path_label, &e))?;
        Ok(header)
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

/// Zero-copy validated reader view over a derived `ime_tile_8x16` byte slice (e.g. from `mmap`).
#[derive(Debug, Clone, Copy)]
pub struct ImeTileFileView<'a> {
    header: ImeTileFileHeader,
    tiles: &'a [u8],
    scales: &'a [u8],
}

impl<'a> ImeTileFileView<'a> {
    /// Parses, bounds-checks, and verifies the `FNV-1a` payload checksum of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid headers, truncated payloads, or checksum
    /// mismatches.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, K3Error> {
        let header = ImeTileFileHeader::from_bytes(bytes)?;
        let total = header.total_bytes()?;
        if bytes.len() < total {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ime_tile_8x16".to_owned(),
                offset: 0,
                byte_len: total,
                buffer_len: bytes.len(),
                reason: format!(
                    "ime_tile_8x16 payload truncated: got {} bytes, need {total}",
                    bytes.len()
                ),
            });
        }
        let tiles_off = usize::try_from(header.tiles_offset)
            .map_err(|_| header_err("tiles_offset exceeds usize"))?;
        let scales_off = usize::try_from(header.scales_offset)
            .map_err(|_| header_err("scales_offset exceeds usize"))?;
        let observed_hash = fnv1a64(&bytes[tiles_off..total]);
        if observed_hash != header.payload_fnv1a64 {
            return Err(header_err(&format!(
                "ime_tile_8x16 payload checksum mismatch: expected 0x{:016X}, got 0x{observed_hash:016X}",
                header.payload_fnv1a64
            )));
        }
        Ok(Self {
            header,
            tiles: &bytes[tiles_off..scales_off],
            scales: &bytes[scales_off..total],
        })
    }

    /// Returns the validated header descriptor.
    #[must_use]
    pub const fn header(&self) -> &ImeTileFileHeader {
        &self.header
    }

    /// Returns `true` when the packed tile region begins on a `128-byte` address boundary.
    #[must_use]
    pub fn is_tiles_aligned_128(&self) -> bool {
        (self.tiles.as_ptr() as usize) % IME_TILE_FILE_ALIGN == 0
    }

    /// Borrows the raw contiguous packed tile bytes (`[n_tile][k_chunk][8][16]`).
    #[must_use]
    pub const fn tiles_bytes(&self) -> &'a [u8] {
        self.tiles
    }

    /// Borrows the packed tile region zero-copy as signed `i8` elements.
    #[must_use]
    pub fn tiles_i8(&self) -> &'a [i8] {
        // SAFETY: `i8` has alignment 1 and every byte pattern is valid `i8`; `self.tiles` is valid
        // for `'a` with identical element count.
        unsafe { core::slice::from_raw_parts(self.tiles.as_ptr().cast::<i8>(), self.tiles.len()) }
    }

    /// Returns a zero-copy reference to the `8 x 16` `i8` tile at `(n_tile, k_chunk)`.
    #[must_use]
    pub fn tile_i8(&self, n_tile: usize, k_chunk: usize) -> Option<&'a [i8; TILE_BYTES]> {
        let n_tiles = usize::try_from(self.header.n_tiles).ok()?;
        let k_chunks = usize::try_from(self.header.k_chunks).ok()?;
        if n_tile >= n_tiles || k_chunk >= k_chunks {
            return None;
        }
        let off = (n_tile * k_chunks + k_chunk) * TILE_BYTES;
        self.tiles_i8()[off..off + TILE_BYTES].try_into().ok()
    }

    /// Reads the `f32` scale for `(n_tile, k_chunk, row_in_tile)` without assuming 4-byte
    /// buffer alignment.
    #[must_use]
    pub fn scale_at(&self, n_tile: usize, k_chunk: usize, row_in_tile: usize) -> Option<f32> {
        if (self.header.flags & IME_TILE_FLAG_HAS_SCALES) == 0 {
            return None;
        }
        let n_tiles = usize::try_from(self.header.n_tiles).ok()?;
        let k_chunks = usize::try_from(self.header.k_chunks).ok()?;
        if n_tile >= n_tiles || k_chunk >= k_chunks || row_in_tile >= TILE_N {
            return None;
        }
        let idx = ((n_tile * k_chunks + k_chunk) * TILE_N + row_in_tile) * size_of::<f32>();
        let slice = self.scales.get(idx..idx + 4)?;
        Some(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    /// Executes block-scaled `8 x 16` `i8` GEMM directly over this zero-copy tile view via
    /// [`crate::ime::gemm_i8_ime`] with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on missing scale table, non-finite `act_scale`, or
    /// mismatched `[m, k]` / `[m, n]` dimensions.
    pub fn gemm_i8(
        &self,
        output: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        m: usize,
    ) -> Result<(), K3Error> {
        if (self.header.flags & IME_TILE_FLAG_HAS_SCALES) == 0 {
            return Err(header_err(
                "ime_tile_8x16 view has no scale table for gemm_i8",
            ));
        }
        if !act_scale.is_finite() {
            return Err(header_err(&format!(
                "act_scale must be finite, got {act_scale}"
            )));
        }
        let n = usize::try_from(self.header.rows).map_err(|_| header_err("rows exceeds usize"))?;
        let k = usize::try_from(self.header.k_padded)
            .map_err(|_| header_err("k_padded exceeds usize"))?;
        let expected_in = m
            .checked_mul(k)
            .ok_or_else(|| header_err("m * k overflow"))?;
        let expected_out = m
            .checked_mul(n)
            .ok_or_else(|| header_err("m * n overflow"))?;
        if m == 0 || act_i8.len() != expected_in || output.len() != expected_out {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ime_tile_8x16".to_owned(),
                offset: 0,
                byte_len: output.len().saturating_mul(size_of::<f32>()),
                buffer_len: act_i8.len(),
                reason: format!(
                    "shape mismatch: m={m}, n={n}, k={k}, act_i8={}, output={}",
                    act_i8.len(),
                    output.len()
                ),
            });
        }
        let n_tiles = usize::try_from(self.header.n_tiles)
            .map_err(|_| header_err("n_tiles exceeds usize"))?;
        let k_chunks = usize::try_from(self.header.k_chunks)
            .map_err(|_| header_err("k_chunks exceeds usize"))?;
        let m_tiles = tile_count(m);
        let mut a_tile = [0_i8; TILE_BYTES];

        for mt in 0..m_tiles {
            let m_start = mt * TILE_M;
            let m_len = (m - m_start).min(TILE_M);
            for nt in 0..n_tiles {
                let n_start = nt * TILE_N;
                let n_len = (n - n_start).min(TILE_N);
                let mut acc = [0.0_f32; TILE_C];
                for ch in 0..k_chunks {
                    let Some(b_tile) = self.tile_i8(nt, ch) else {
                        return Err(header_err("missing ime_tile_8x16 tile index"));
                    };
                    pack_a_tile_stack(act_i8, m_start, m_len, k, ch * TILE_K, &mut a_tile);
                    gemm_i8_ime(&a_tile, 1, b_tile, 0..1, 1, |_, _, tile_c| {
                        for i in 0..m_len {
                            for j in 0..n_len {
                                let w_sc = self.scale_at(nt, ch, j).unwrap_or(0.0);
                                let eff = w_sc * act_scale;
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "8x16 i8 tile dot fits comfortably in f32 mantissa"
                                )]
                                {
                                    acc[i * TILE_N + j] += (tile_c[i * TILE_N + j] as f32) * eff;
                                }
                            }
                        }
                    });
                }
                for i in 0..m_len {
                    let dst_off = (m_start + i) * n + n_start;
                    output[dst_off..dst_off + n_len]
                        .copy_from_slice(&acc[i * TILE_N..i * TILE_N + n_len]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_nvfp4_tensor(rows: usize, cols: usize) -> Vec<u8> {
        let blocks = (rows * cols) / NVFP4_BLOCK_ELEMENTS;
        let mut raw = Vec::with_capacity(blocks * NVFP4_BLOCK_BYTES);
        // E4M3FN finite scales: 0.5 (0x30), 1.0 (0x38), -0.5 (0xB0), subnormal 2^-9 (0x01)
        let scales = [0x30_u8, 0x38_u8, 0xB0_u8, 0x01_u8];
        for b in 0..blocks {
            raw.push(scales[b % scales.len()]);
            for i in 0..8_u8 {
                let lo = (i
                    .wrapping_mul(2)
                    .wrapping_add(u8::try_from(b % 16).unwrap()))
                    & 0x0F;
                let hi = (i
                    .wrapping_mul(2)
                    .wrapping_add(1)
                    .wrapping_add(u8::try_from((b * 3) % 16).unwrap()))
                    & 0x0F;
                raw.push(lo | (hi << 4));
            }
        }
        raw
    }

    fn make_mxfp8_tensor(rows: usize, cols: usize) -> Vec<u8> {
        let blocks = (rows * cols) / MXFP8_BLOCK_ELEMENTS;
        let mut raw = Vec::with_capacity(blocks * MXFP8_BLOCK_BYTES);
        // E8M0 exponents: 0.5 (126), 1.0 (127), 2.0 (128), min subnormal 2^-127 (0)
        let exps = [126_u8, 127_u8, 128_u8, 0_u8];
        for b in 0..blocks {
            raw.push(exps[b % exps.len()]);
            for i in 0..32_u8 {
                // Keep finite E4M3FN values (avoid 0x7F/0xFF except when explicitly tested).
                let idx = (b * 13 + usize::from(i) * 5) % 126;
                let sign = if (b + usize::from(i)) % 3 == 0 {
                    0x80_u8
                } else {
                    0x00_u8
                };
                raw.push(sign | u8::try_from(idx).unwrap());
            }
        }
        raw
    }

    fn xielu_vla_sim(
        out: &mut [f32],
        input: &[f32],
        alpha_p: f32,
        alpha_n: f32,
        beta: f32,
        eps: f32,
        vlen_bits: usize,
    ) {
        const INV_LN2: f32 = std::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693_145_75_f32;
        const LN2_LO: f32 = 1.428_606_8e-6_f32;
        const C6: f32 = 1.0_f32 / 720.0_f32;
        const C5: f32 = 1.0_f32 / 120.0_f32;
        const C4: f32 = 1.0_f32 / 24.0_f32;
        const C3: f32 = 1.0_f32 / 6.0_f32;
        const C2: f32 = 0.5_f32;

        let vlmax = (vlen_bits / 32).max(1);
        let neg_cap = if eps < 0.0_f32 { eps } else { 0.0_f32 };
        let mut off = 0_usize;
        while off < input.len() {
            let vl = (input.len() - off).min(vlmax);
            for i in 0..vl {
                let x = input[off + i];
                if x > 0.0_f32 {
                    out[off + i] = (alpha_p * x + beta) * x;
                } else {
                    let xc_raw = x.min(neg_cap);
                    let xc = xc_raw.clamp(-20.0_f32, 0.0_f32);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "clamped range yields small integer k"
                    )]
                    let k = (xc * INV_LN2).round_ties_even() as i32;
                    #[expect(clippy::cast_precision_loss, reason = "small k is exact in f32")]
                    let kf = k as f32;
                    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
                    let poly_m1 =
                        (((((C6 * r + C5) * r + C4) * r + C3) * r + C2) * r + 1.0_f32) * r;
                    let expm1 = if xc_raw < -20.0_f32 {
                        -1.0_f32
                    } else if k == 0 {
                        poly_m1
                    } else {
                        #[expect(clippy::cast_sign_loss, reason = "k clamped to -126..=0")]
                        let pow2k = f32::from_bits(((k.clamp(-126, 0) + 127) as u32) << 23);
                        (poly_m1 + 1.0_f32) * pow2k - 1.0_f32
                    };
                    out[off + i] = alpha_n * (expm1 - x) + beta * x;
                }
            }
            off += vl;
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises NVFP4 edge cases, GEMV/GEMM parity, IME parity, and bounds rejections together"
    )]
    fn nvfp4_unpack_edge_cases_and_gemv_gemm_parity() {
        // Subnormal scale, negative scale, NaN E4M3FN scale (0x7F, 0xFF), and overflow guard.
        let mut blk = [0_u8; NVFP4_BLOCK_BYTES];
        blk[0] = 0x01; // 2^-9 subnormal E4M3FN
        for i in 0..8_u8 {
            blk[1 + usize::from(i)] = (i & 0x0F) | (((i + 8) & 0x0F) << 4);
        }
        let mut out16 = [0.0_f32; NVFP4_BLOCK_ELEMENTS];
        unpack_nvfp4_block_f32(&blk, 0.5, &mut out16);
        let oracle = decode_nvfp4_block(&blk, 0.5);
        for i in 0..16 {
            assert_eq!(out16[i].to_bits(), oracle[i].to_bits());
        }

        // Negative zero preserved on E2M1 nibble 0x08 when scale is positive
        let mut neg_zero_blk = [0_u8; NVFP4_BLOCK_BYTES];
        neg_zero_blk[0] = 0x38; // 1.0
        neg_zero_blk[1] = 0x08;
        unpack_nvfp4_block_f32(&neg_zero_blk, 1.0, &mut out16);
        assert!(out16[0].is_sign_negative() && out16[0] == 0.0);

        // NaN E4M3FN scale (0x7F / 0xFF) and global_scale overflow clamp cleanly to 0.0
        for &nan_sc in &[0x7F_u8, 0xFF_u8] {
            blk[0] = nan_sc;
            unpack_nvfp4_block_f32(&blk, 1.0, &mut out16);
            assert!(out16.iter().all(|&v| v == 0.0));
        }
        blk[0] = 0x7E; // 448.0
        unpack_nvfp4_block_f32(&blk, 1e37, &mut out16);
        assert!(out16.iter().all(|&v| v == 0.0));

        // Exact lossless E2M1 * 2 -> i8 mapping
        let expected_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
        for (n, &exp) in expected_x2.iter().enumerate() {
            assert_eq!(nvfp4_e2m1_to_i8_x2(u8::try_from(n).unwrap()), exp);
        }

        // Multi-token GEMV/GEMM parity across M = 1, 3, 9 (exceeds M_TILE = 8)
        let (rows, cols) = (9_usize, 32_usize);
        let raw = make_nvfp4_tensor(rows, cols);
        let rm_shape = [rows, cols];
        let gguf_shape = [cols, rows];
        let view_rm = TensorView::from_bytes("w_nv", QuantType::NVFP4, &rm_shape, 0, &raw)
            .expect("valid NVFP4 row-major view");
        let view_gguf = TensorView::from_bytes("w_nv_g", QuantType::NVFP4, &gguf_shape, 0, &raw)
            .expect("valid NVFP4 GGUF view");
        let global_scale = -1.25_f32;

        let mut oracle_w = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            let row_off = r * 2 * NVFP4_BLOCK_BYTES;
            dequantize_nvfp4_row_bytes(
                &raw[row_off..row_off + 2 * NVFP4_BLOCK_BYTES],
                global_scale,
                &mut oracle_w[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }

        for &m in &[1_usize, 3, 9] {
            let inputs: Vec<f32> = (0..m * cols)
                .map(|i| {
                    #[expect(clippy::cast_precision_loss, reason = "small test index")]
                    {
                        ((i % 19) as f32 - 9.0) * 0.125
                    }
                })
                .collect();
            let mut out_rm = vec![0.0_f32; m * rows];
            let mut out_g = vec![0.0_f32; m * rows];
            if m == 1 {
                gemv_nvfp4_f32(&mut out_rm, &view_rm, &inputs, global_scale).unwrap();
                let row0_dot =
                    dot_nvfp4_row_f32(&raw[..2 * NVFP4_BLOCK_BYTES], &inputs, global_scale);
                let row0_sc =
                    dot_nvfp4_row_f32_scalar(&raw[..2 * NVFP4_BLOCK_BYTES], &inputs, global_scale);
                assert!((row0_dot - row0_sc).abs() < 1e-5);
            } else {
                gemm_nvfp4_f32(&mut out_rm, &view_rm, &inputs, m, global_scale).unwrap();
            }
            gemm_nvfp4_f32(&mut out_g, &view_gguf, &inputs, m, global_scale).unwrap();
            assert_eq!(out_rm, out_g);

            for tok in 0..m {
                for r in 0..rows {
                    let expected: f32 = oracle_w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(&inputs[tok * cols..(tok + 1) * cols])
                        .map(|(&w, &x)| w * x)
                        .sum();
                    assert!(
                        (out_rm[tok * rows + r] - expected).abs() < 1e-4,
                        "NVFP4 M={m} tok={tok} r={r}: got {}, expected {expected}",
                        out_rm[tok * rows + r]
                    );
                }
            }
        }

        // Exact IME block-scaled i8 parity (E2M1 * 2 is lossless)
        let m_ime = 10_usize;
        let act_i8: Vec<i8> = (0..m_ime * cols)
            .map(|i| i8::try_from(i % 13).unwrap() - 6)
            .collect();
        let act_scale = 0.25_f32;
        let mut out_ime = vec![0.0_f32; m_ime * rows];
        gemm_nvfp4_ime_i8(
            &mut out_ime,
            &view_rm,
            &act_i8,
            act_scale,
            m_ime,
            global_scale,
        )
        .unwrap();
        for tok in 0..m_ime {
            for r in 0..rows {
                let expected: f32 = oracle_w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&act_i8[tok * cols..(tok + 1) * cols])
                    .map(|(&w, &a)| w * (f32::from(a) * act_scale))
                    .sum();
                assert!(
                    (out_ime[tok * rows + r] - expected).abs() < 1e-4,
                    "NVFP4 IME tok={tok} r={r}: got {}, expected {expected}",
                    out_ime[tok * rows + r]
                );
            }
        }

        // OOB, misalignment, non-finite global_scale, m=0, and wrong quant rejection
        let mut bad_out = [0.0_f32; 9];
        let x32 = [1.0_f32; 32];
        assert!(matches!(
            dequantize_nvfp4_row_bytes(&raw[..8], 1.0, &mut [0.0_f32; 16]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            dequantize_nvfp4_row_bytes(&raw[..9], 1.0, &mut [0.0_f32; 15]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            dequantize_nvfp4_row_bytes(&raw[..9], f32::NAN, &mut [0.0_f32; 16]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            gemv_nvfp4_f32(&mut bad_out, &view_rm, &x32, f32::INFINITY),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            gemm_nvfp4_f32(&mut bad_out, &view_rm, &x32, 0, 1.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            gemm_nvfp4_ime_i8(&mut bad_out, &view_rm, &[1_i8; 32], f32::NAN, 1, 1.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            gemm_nvfp4_ime_i8(
                &mut bad_out,
                &view_rm,
                &[1_i8; 32],
                1.0,
                1,
                f32::NEG_INFINITY
            ),
            Err(K3Error::TensorBoundsError { .. })
        ));
        let mx_raw = make_mxfp8_tensor(1, 32);
        let mx_view =
            TensorView::from_bytes("wrong", QuantType::MXFP8, &[1, 32], 0, &mx_raw).unwrap();
        assert!(matches!(
            gemv_nvfp4_f32(&mut [0.0_f32; 1], &mx_view, &x32, 1.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises MXFP8 edge cases, GEMV/GEMM parity, IME cosine parity, and bounds rejections together"
    )]
    fn mxfp8_unpack_edge_cases_and_gemv_gemm_parity() {
        let mut blk = [0_u8; MXFP8_BLOCK_BYTES];
        blk[0] = 0; // E8M0 minimum 2^-127
        blk[1] = 0x01; // E4M3FN subnormal 2^-9
        blk[2] = 0x38; // 1.0
        blk[3] = 0x7F; // NaN -> clamped to 0.0
        blk[4] = 0xFF; // NaN -> clamped to 0.0
        blk[5] = 0xFE; // -448.0
        let mut out32 = [0.0_f32; MXFP8_BLOCK_ELEMENTS];
        unpack_mxfp8_block_f32(&blk, &mut out32);
        let oracle = decode_mxfp8_block(&blk);
        assert_eq!(out32[0].to_bits(), oracle[0].to_bits());
        assert_eq!(out32[1].to_bits(), oracle[1].to_bits());
        assert_eq!(out32[2], 0.0);
        assert_eq!(out32[3], 0.0);
        assert_eq!(out32[4].to_bits(), oracle[4].to_bits());

        // E8M0 NaN (0xFF) zeros the whole block
        blk[0] = 0xFF;
        unpack_mxfp8_block_f32(&blk, &mut out32);
        assert!(out32.iter().all(|&v| v == 0.0));
        let mut q32 = [1_i8; MXFP8_BLOCK_ELEMENTS];
        assert_eq!(unpack_mxfp8_block_i8(&blk, &mut q32), 0.0);
        assert!(q32.iter().all(|&v| v == 0));

        // Multi-token GEMV/GEMM parity across M = 1, 4, 10
        let (rows, cols) = (9_usize, 64_usize);
        let raw = make_mxfp8_tensor(rows, cols);
        let rm_shape = [rows, cols];
        let gguf_shape = [cols, rows];
        let view_rm = TensorView::from_bytes("w_mx", QuantType::MXFP8, &rm_shape, 0, &raw)
            .expect("valid MXFP8 view");
        let view_gguf = TensorView::from_bytes("w_mx_g", QuantType::MXFP8, &gguf_shape, 0, &raw)
            .expect("valid MXFP8 GGUF view");
        let mut oracle_w = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            let row_off = r * 2 * MXFP8_BLOCK_BYTES;
            dequantize_mxfp8_row_bytes(
                &raw[row_off..row_off + 2 * MXFP8_BLOCK_BYTES],
                &mut oracle_w[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }

        for &m in &[1_usize, 4, 10] {
            let inputs: Vec<f32> = (0..m * cols)
                .map(|i| {
                    #[expect(clippy::cast_precision_loss, reason = "small test index")]
                    {
                        ((i % 23) as f32 - 11.0) * 0.0625
                    }
                })
                .collect();
            let mut out_rm = vec![0.0_f32; m * rows];
            let mut out_g = vec![0.0_f32; m * rows];
            if m == 1 {
                gemv_mxfp8_f32(&mut out_rm, &view_rm, &inputs).unwrap();
                let d0 = dot_mxfp8_row_f32(&raw[..2 * MXFP8_BLOCK_BYTES], &inputs);
                let ds = dot_mxfp8_row_f32_scalar(&raw[..2 * MXFP8_BLOCK_BYTES], &inputs);
                assert!((d0 - ds).abs() < 1e-5);
            } else {
                gemm_mxfp8_f32(&mut out_rm, &view_rm, &inputs, m).unwrap();
            }
            gemm_mxfp8_f32(&mut out_g, &view_gguf, &inputs, m).unwrap();
            assert_eq!(out_rm, out_g);

            for tok in 0..m {
                for r in 0..rows {
                    let expected: f32 = oracle_w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(&inputs[tok * cols..(tok + 1) * cols])
                        .map(|(&w, &x)| w * x)
                        .sum();
                    let tol = 1e-4_f32.max(expected.abs() * 1e-5);
                    assert!(
                        (out_rm[tok * rows + r] - expected).abs() <= tol,
                        "MXFP8 M={m} tok={tok} r={r}: got {}, expected {expected}",
                        out_rm[tok * rows + r]
                    );
                }
            }
        }

        // IME i8 quantized parity check against dequantized oracle
        let act_i8: Vec<i8> = (0..5 * cols)
            .map(|i| i8::try_from(i % 17).unwrap() - 8)
            .collect();
        let mut out_ime = vec![0.0_f32; 5 * rows];
        gemm_mxfp8_ime_i8(&mut out_ime, &view_rm, &act_i8, 0.5, 5).unwrap();
        let mut expected_ime = vec![0.0_f32; 5 * rows];
        for tok in 0..5 {
            for r in 0..rows {
                expected_ime[tok * rows + r] = oracle_w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&act_i8[tok * cols..(tok + 1) * cols])
                    .map(|(&w, &a)| w * (f32::from(a) * 0.5))
                    .sum();
            }
        }
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut ne = 0.0_f64;
        for (&a, &e) in out_ime.iter().zip(&expected_ime) {
            dot += f64::from(a) * f64::from(e);
            na += f64::from(a) * f64::from(a);
            ne += f64::from(e) * f64::from(e);
        }
        let cosine_sim = dot / (na.sqrt() * ne.sqrt()).max(1e-12);
        assert!(
            cosine_sim > 0.999,
            "MXFP8 IME cosine similarity too low: {cosine_sim}"
        );

        // OOB/alignment rejections
        assert!(matches!(
            dequantize_mxfp8_row_bytes(&raw[..32], &mut [0.0_f32; 32]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            dequantize_mxfp8_row_bytes(&raw[..33], &mut [0.0_f32; 16]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            gemm_mxfp8_ime_i8(&mut [0.0_f32; 9], &view_rm, &[1_i8; 64], f32::INFINITY, 1),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn xielu_piecewise_math_vla_sim_and_non_finite_rejection() {
        let input = [
            -100.0_f32, -25.0, -5.0, -1.0, -1e-5, -1e-7, -0.0, 0.0, 1e-5, 0.5, 2.0, 7.5,
        ];
        let (alpha_p, alpha_n, beta) = (0.8_f32, 0.4_f32, 0.5_f32);
        for &eps in &[0.0_f32, -1e-6_f32] {
            let mut out = [0.0_f32; 12];
            let mut sim256 = [0.0_f32; 12];
            let mut sim1024 = [0.0_f32; 12];
            xielu_f32(&mut out, &input, alpha_p, alpha_n, beta, eps).unwrap();
            xielu_vla_sim(&mut sim256, &input, alpha_p, alpha_n, beta, eps, 256);
            xielu_vla_sim(&mut sim1024, &input, alpha_p, alpha_n, beta, eps, 1024);
            assert_eq!(sim256, sim1024);

            for (i, &x) in input.iter().enumerate() {
                let expected = if x > 0.0 {
                    alpha_p * x * x + beta * x
                } else {
                    let xc = if eps < 0.0 && x > eps { eps } else { x };
                    alpha_n * (xc.exp_m1() - x) + beta * x
                };
                let tol = 1e-5_f32.max(expected.abs() * 1e-5);
                assert!(
                    (out[i] - expected).abs() <= tol,
                    "xielu eps={eps} x={x}: got {}, expected {expected}",
                    out[i]
                );
                assert!(
                    (sim256[i] - expected).abs() <= tol,
                    "xielu vla_sim eps={eps} x={x}: got {}, expected {expected}",
                    sim256[i]
                );
            }
            // Continuity at zero when eps == 0.0
            if eps == 0.0 {
                assert_eq!(out[6], 0.0);
                assert_eq!(out[7], 0.0);
            }
        }

        // Reject non-finite inputs and parameters, empty/mismatched slices, and overflow
        let mut out = [0.0_f32; 2];
        assert!(matches!(
            xielu_f32(&mut out, &[1.0, f32::NAN], 0.8, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[f32::INFINITY, 1.0], 0.8, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[f32::NEG_INFINITY, 1.0], 0.8, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[1.0, 2.0], f32::NAN, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[1.0, 2.0], 0.8, f32::INFINITY, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[1.0, 2.0], 0.8, 0.4, f32::NEG_INFINITY, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[1.0, 2.0], 0.8, 0.4, 0.5, f32::NAN),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[1e25, 1.0], 1.0, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut [], &[], 0.8, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            xielu_f32(&mut out, &[1.0], 0.8, 0.4, 0.5, 0.0),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn ime_tile_8x16_stream_roundtrip_and_corruption_checks() {
        // Test NVFP4 (rows=10 exercises non-multiple-of-8 padding), MXFP8, Q8_0, Q4_0, I2_S
        let (rows, cols) = (10_usize, 32_usize);
        let nv_raw = make_nvfp4_tensor(rows, cols);
        let nv_shape = [rows, cols];
        let nv_view =
            TensorView::from_bytes("nv", QuantType::NVFP4, &nv_shape, 0, &nv_raw).unwrap();
        let mut cursor = Cursor::new(Vec::<u8>::new());
        let hdr = write_ime_tile_8x16_stream(&mut cursor, &nv_view, rows, cols, 0.75).unwrap();
        let buf = cursor.into_inner();

        assert_eq!(hdr.tiles_offset, IME_TILE_FILE_HEADER_BYTES as u64);
        assert_eq!(hdr.scales_offset % (IME_TILE_FILE_ALIGN as u64), 0);
        assert_eq!(hdr.n_tiles, 2);
        assert_eq!(hdr.k_chunks, 2);
        assert_eq!(buf.len(), hdr.total_bytes().unwrap());

        let parsed = ImeTileFileView::parse(&buf).unwrap();
        assert_eq!(parsed.header(), &hdr);
        assert_eq!(parsed.tiles_i8().len(), 2 * 2 * TILE_BYTES);
        // Padded rows 10..16 in tile 1 must be strictly zero
        let tile1 = parsed.tile_i8(1, 0).unwrap();
        assert!(tile1[2 * TILE_K..].iter().all(|&v| v == 0));
        assert_eq!(parsed.scale_at(1, 0, 2), Some(0.0));
        assert!(parsed.scale_at(2, 0, 0).is_none());

        // Compare ImeTileFileView::gemm_i8 against gemm_nvfp4_ime_i8 bit-for-bit
        let act_i8: Vec<i8> = (0..3 * cols)
            .map(|i| i8::try_from(i % 11).unwrap() - 5)
            .collect();
        let mut out_view = vec![0.0_f32; 3 * rows];
        let mut out_direct = vec![0.0_f32; 3 * rows];
        parsed.gemm_i8(&mut out_view, &act_i8, 0.5, 3).unwrap();
        gemm_nvfp4_ime_i8(&mut out_direct, &nv_view, &act_i8, 0.5, 3, 0.75).unwrap();
        assert_eq!(out_view, out_direct);

        // MXFP8 stream round-trip matches gemm_mxfp8_ime_i8
        let mx_raw = make_mxfp8_tensor(9, 64);
        let mx_view = TensorView::from_bytes("mx", QuantType::MXFP8, &[9, 64], 0, &mx_raw).unwrap();
        let mut mx_buf = Vec::new();
        let mx_hdr = write_ime_tile_8x16_stream(&mut mx_buf, &mx_view, 9, 64, 1.0).unwrap();
        let mx_parsed = ImeTileFileView::parse(&mx_buf).unwrap();
        assert_eq!(mx_hdr.k_chunks, 4);
        let act_mx: Vec<i8> = (0..2 * 64)
            .map(|i| i8::try_from(i % 9).unwrap() - 4)
            .collect();
        let mut mx_out_view = vec![0.0_f32; 2 * 9];
        let mut mx_out_dir = vec![0.0_f32; 2 * 9];
        mx_parsed
            .gemm_i8(&mut mx_out_view, &act_mx, 0.25, 2)
            .unwrap();
        gemm_mxfp8_ime_i8(&mut mx_out_dir, &mx_view, &act_mx, 0.25, 2).unwrap();
        assert_eq!(mx_out_view, mx_out_dir);

        // Q8_0, Q4_0, and I2_S stream round-trips
        let q8_raw = vec![0_u8; 2 * Q8_0_BLOCK_BYTES];
        let q8_view = TensorView::from_bytes("q8", QuantType::Q8_0, &[32, 2], 0, &q8_raw).unwrap();
        let mut q8_buf = Vec::new();
        write_ime_tile_8x16_stream(&mut q8_buf, &q8_view, 2, 32, 1.0).unwrap();
        assert!(ImeTileFileView::parse(&q8_buf).is_ok());

        let q4_raw = vec![0_u8; 2 * Q4_0_BLOCK_BYTES];
        let q4_view = TensorView::from_bytes("q4", QuantType::Q4_0, &[32, 2], 0, &q4_raw).unwrap();
        let mut q4_buf = Vec::new();
        write_ime_tile_8x16_stream(&mut q4_buf, &q4_view, 2, 32, 1.0).unwrap();
        assert!(ImeTileFileView::parse(&q4_buf).is_ok());

        let i2_raw = vec![0_u8; 2 * I2_S_BLOCK_BYTES + 32];
        let i2_view =
            TensorView::from_bytes("i2s", QuantType::I2_S, &[128, 2], 0, &i2_raw).unwrap();
        let mut i2_buf = Vec::new();
        write_ime_tile_8x16_stream(&mut i2_buf, &i2_view, 2, 128, 1.0).unwrap();
        assert!(ImeTileFileView::parse(&i2_buf).is_ok());

        // Unsupported quant rejected
        let unsup_raw = vec![0_u8; 36];
        let unsup_view =
            TensorView::from_bytes("q81", QuantType::Q8_1, &[32, 1], 0, &unsup_raw).unwrap();
        let mut dummy = Vec::new();
        assert!(matches!(
            write_ime_tile_8x16_stream(&mut dummy, &unsup_view, 1, 32, 1.0),
            Err(K3Error::CapabilityMismatch { .. })
        ));

        // Corruption / header validation checks
        assert!(matches!(
            ImeTileFileView::parse(&buf[..buf.len() - 1]),
            Err(K3Error::TensorBoundsError { .. })
        ));
        let mut bad_magic = buf.clone();
        bad_magic[0] ^= 0xFF;
        assert!(ImeTileFileView::parse(&bad_magic).is_err());

        let mut bad_ver = buf.clone();
        bad_ver[8..12].copy_from_slice(&99_u32.to_le_bytes());
        assert!(ImeTileFileView::parse(&bad_ver).is_err());

        let mut bad_reserved = buf.clone();
        bad_reserved[120] = 1;
        assert!(ImeTileFileView::parse(&bad_reserved).is_err());

        let mut bad_tile_bit = buf.clone();
        bad_tile_bit[IME_TILE_FILE_HEADER_BYTES + 3] ^= 0x01;
        assert!(ImeTileFileView::parse(&bad_tile_bit).is_err());

        let mut bad_scale_bit = buf.clone();
        let last = bad_scale_bit.len() - 1;
        bad_scale_bit[last] ^= 0x01;
        assert!(ImeTileFileView::parse(&bad_scale_bit).is_err());

        let mut bad_off = buf.clone();
        bad_off[56..64].copy_from_slice(&64_u64.to_le_bytes());
        assert!(ImeTileFileView::parse(&bad_off).is_err());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn ime_tile_8x16_file_atomic_write_roundtrip() {
        let rows = 8_usize;
        let cols = 32_usize;
        let raw = make_nvfp4_tensor(rows, cols);
        let shape = [rows, cols];
        let view = TensorView::from_bytes("nv_file", QuantType::NVFP4, &shape, 0, &raw).unwrap();
        let path = std::env::temp_dir().join(format!(
            "jero_kernels_rvv_ime_tile_{}.bin",
            std::process::id()
        ));
        let hdr = write_ime_tile_8x16_file(&path, &view, rows, cols, 0.5).unwrap();
        let bytes = fs::read(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(bytes.len(), hdr.total_bytes().unwrap());
        let parsed = ImeTileFileView::parse(&bytes).unwrap();
        assert_eq!(parsed.header(), &hdr);
    }
}

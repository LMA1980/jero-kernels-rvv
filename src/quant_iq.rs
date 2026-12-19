//! Block unpackers, `f32` dequantizers, and integer `BlockQ8K` 4-row parallel GEMV kernels for
//! GGML `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS` formats.

use jero_core::{K3Error, QuantType, TensorView};

use crate::f16_to_f32_finite;
use crate::iq_tables::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL_I8,
};
use crate::quant::validate_quant_matvec_dimensions;
use crate::quant_q8::{BlockQ8K, QuantizedInputQ8K, run_4row_parallel_gemv};

/// Number of scalar elements per `IQ1_*` / `IQ2_*` / `IQ3_*` / `IQ4_XS` super-block.
pub const IQ_SUPER_BLOCK_ELEMENTS: usize = 256;

/// Storage bytes per `IQ2_XXS` super-block (`ggml_type = 16`).
pub const IQ2_XXS_BLOCK_BYTES: usize = 66;
/// Storage bytes per `IQ2_XS` super-block (`ggml_type = 17`).
pub const IQ2_XS_BLOCK_BYTES: usize = 74;
/// Storage bytes per `IQ3_XXS` super-block (`ggml_type = 18`).
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;
/// Storage bytes per `IQ1_S` super-block (`ggml_type = 19`).
pub const IQ1_S_BLOCK_BYTES: usize = 50;
/// Storage bytes per `IQ3_S` super-block (`ggml_type = 21`).
pub const IQ3_S_BLOCK_BYTES: usize = 110;
/// Storage bytes per `IQ2_S` super-block (`ggml_type = 22`).
pub const IQ2_S_BLOCK_BYTES: usize = 82;
/// Storage bytes per `IQ4_XS` super-block (`ggml_type = 23`).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;
/// Storage bytes per `IQ1_M` super-block (`ggml_type = 29`).
pub const IQ1_M_BLOCK_BYTES: usize = 56;

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "24-bit significand matches GGML integer-to-f32 block accumulation semantics"
)]
const fn i32_to_f32(val: i32) -> f32 {
    val as f32
}

#[inline]
fn signed_u8_grid_i8(grid_byte: u8, signs: u8, mask: u8) -> i8 {
    let val = i8::try_from(grid_byte).expect("IQ2/IQ3 unsigned grid value fits i8 (<= 62)");
    if (signs & mask) != 0 { -val } else { val }
}

#[inline]
fn write_u8_grid8_i8(grid: [u8; 8], signs: u8, dst: &mut [i8]) {
    for j in 0..8 {
        dst[j] = signed_u8_grid_i8(grid[j], signs, KMASK_IQ2XS[j]);
    }
}

/// Unpacks a 66-byte `IQ2_XXS` block into signed `i8` weights (`[-43..=43]`) and 8 sub-block integer
/// multipliers `(2*scale + 1)` scaled by `0.125 * d`.
#[must_use]
pub fn unpack_iq2_xxs_block_i8(
    block: &[u8; IQ2_XXS_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales32: &mut [i32; 8],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    for (ib32, scale_slot) in sub_scales32.iter_mut().enumerate() {
        let base = ib32 * 8;
        let aux0 = u32::from_le_bytes([qs[base], qs[base + 1], qs[base + 2], qs[base + 3]]);
        let aux1 = u32::from_le_bytes([qs[base + 4], qs[base + 5], qs[base + 6], qs[base + 7]]);
        *scale_slot = 2 * i32::try_from(aux1 >> 28).unwrap_or(0) + 1;
        let idx_bytes = aux0.to_le_bytes();
        for (l, &idx_b) in idx_bytes.iter().enumerate() {
            let grid = IQ2XXS_GRID[usize::from(idx_b)].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            write_u8_grid8_i8(grid, signs, &mut out_q[ib32 * 32 + l * 8..]);
        }
    }
    d * 0.125
}

/// Unpacks a 74-byte `IQ2_XS` block into signed `i8` weights and 16 sub-block integer multipliers
/// (`16` elements each) scaled by `0.125 * d`.
#[must_use]
pub fn unpack_iq2_xs_block_i8(
    block: &[u8; IQ2_XS_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales16: &mut [i32; 16],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    let scales = &block[66..74];
    for (ib32, &sc_byte) in scales.iter().enumerate() {
        sub_scales16[ib32 * 2] = 2 * i32::from(sc_byte & 0x0f) + 1;
        sub_scales16[ib32 * 2 + 1] = 2 * i32::from(sc_byte >> 4) + 1;
        for l in 0..4 {
            let q_off = ib32 * 8 + l * 2;
            let val = u16::from_le_bytes([qs[q_off], qs[q_off + 1]]);
            let grid = IQ2XS_GRID[usize::from(val & 511)].to_le_bytes();
            let signs = KSIGNS_IQ2XS[usize::from(val >> 9)];
            write_u8_grid8_i8(grid, signs, &mut out_q[ib32 * 32 + l * 8..]);
        }
    }
    d * 0.125
}

/// Unpacks an 82-byte `IQ2_S` block into signed `i8` weights and 16 sub-block integer multipliers
/// (`16` elements each) scaled by `0.125 * d`.
#[must_use]
pub fn unpack_iq2_s_block_i8(
    block: &[u8; IQ2_S_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales16: &mut [i32; 16],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..34];
    let signs = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..82];
    for (ib32, &sc_byte) in scales.iter().enumerate() {
        sub_scales16[ib32 * 2] = 2 * i32::from(sc_byte & 0x0f) + 1;
        sub_scales16[ib32 * 2 + 1] = 2 * i32::from(sc_byte >> 4) + 1;
        let qh_word = usize::from(qh[ib32]);
        for l in 0..4 {
            let grid_idx = usize::from(qs[ib32 * 4 + l]) | ((qh_word << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[grid_idx].to_le_bytes();
            write_u8_grid8_i8(grid, signs[ib32 * 4 + l], &mut out_q[ib32 * 32 + l * 8..]);
        }
    }
    d * 0.125
}

/// Unpacks a 98-byte `IQ3_XXS` block into signed `i8` weights and 8 sub-block integer multipliers
/// (`32` elements each) scaled by `0.25 * d`.
#[must_use]
pub fn unpack_iq3_xxs_block_i8(
    block: &[u8; IQ3_XXS_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales32: &mut [i32; 8],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    let scales_and_signs = &block[66..98];
    for (ib32, scale_slot) in sub_scales32.iter_mut().enumerate() {
        let sb = ib32 * 4;
        let aux32 = u32::from_le_bytes([
            scales_and_signs[sb],
            scales_and_signs[sb + 1],
            scales_and_signs[sb + 2],
            scales_and_signs[sb + 3],
        ]);
        *scale_slot = 2 * i32::try_from(aux32 >> 28).unwrap_or(0) + 1;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let q_off = ib32 * 8 + l * 2;
            let grid1 = IQ3XXS_GRID[usize::from(qs[q_off])].to_le_bytes();
            let grid2 = IQ3XXS_GRID[usize::from(qs[q_off + 1])].to_le_bytes();
            let dst = &mut out_q[ib32 * 32 + l * 8..];
            for j in 0..4 {
                dst[j] = signed_u8_grid_i8(grid1[j], signs, KMASK_IQ2XS[j]);
                dst[j + 4] = signed_u8_grid_i8(grid2[j], signs, KMASK_IQ2XS[j + 4]);
            }
        }
    }
    d * 0.25
}

/// Unpacks a 110-byte `IQ3_S` block into signed `i8` weights and 8 sub-block integer multipliers
/// (`32` elements each) scaled by `d`.
#[must_use]
pub fn unpack_iq3_s_block_i8(
    block: &[u8; IQ3_S_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales32: &mut [i32; 8],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];
    for (pair, &sc_byte) in scales.iter().enumerate() {
        sub_scales32[pair * 2] = 1 + 2 * i32::from(sc_byte & 0x0f);
        sub_scales32[pair * 2 + 1] = 1 + 2 * i32::from(sc_byte >> 4);
        for half in 0..2 {
            let ib32 = pair * 2 + half;
            let qh_word = usize::from(qh[ib32]);
            let q_base = ib32 * 8;
            let s_base = ib32 * 4;
            for l in 0..4 {
                let idx1 = usize::from(qs[q_base + 2 * l]) | ((qh_word << (8 - 2 * l)) & 256);
                let idx2 = usize::from(qs[q_base + 2 * l + 1]) | ((qh_word << (7 - 2 * l)) & 256);
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let sign_b = signs[s_base + l];
                let dst = &mut out_q[ib32 * 32 + l * 8..];
                for j in 0..4 {
                    dst[j] = signed_u8_grid_i8(grid1[j], sign_b, KMASK_IQ2XS[j]);
                    dst[j + 4] = signed_u8_grid_i8(grid2[j], sign_b, KMASK_IQ2XS[j + 4]);
                }
            }
        }
    }
    d
}

/// Unpacks a 50-byte `IQ1_S` block into signed `i8` ternary grid weights (`-1..=1`), 8 sub-block
/// integer scales (`32` elements each), and 8 sub-block delta signs (`-1` or `+1` * `IQ1S_DELTA`).
#[must_use]
pub fn unpack_iq1_s_block_i8(
    block: &[u8; IQ1_S_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales32: &mut [i32; 8],
    delta_signs32: &mut [i32; 8],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..34];
    let qh_bytes = &block[34..50];
    for ib in 0..8 {
        let qh = u16::from_le_bytes([qh_bytes[ib * 2], qh_bytes[ib * 2 + 1]]);
        sub_scales32[ib] = 2 * i32::from((qh >> 12) & 7) + 1;
        delta_signs32[ib] = if (qh & 0x8000) != 0 { -1 } else { 1 };
        for l in 0..4 {
            let idx = usize::from(qs[ib * 4 + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
            let grid = IQ1S_GRID[idx].to_le_bytes();
            let dst = &mut out_q[ib * 32 + l * 8..];
            for j in 0..8 {
                dst[j] = i8::from_ne_bytes([grid[j]]);
            }
        }
    }
    d
}

/// Unpacks a 56-byte `IQ1_M` block into signed `i8` ternary grid weights (`-1..=1`), 16 sub-block
/// integer scales (`16` elements each), and 32 group delta signs (`8` elements each * `IQ1S_DELTA`).
#[must_use]
pub fn unpack_iq1_m_block_i8(
    block: &[u8; IQ1_M_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales16: &mut [i32; 16],
    delta_signs8: &mut [i32; 32],
) -> f32 {
    let qs = &block[0..32];
    let qh = &block[32..48];
    let sc_bytes = &block[48..56];
    let sc = [
        u16::from_le_bytes([sc_bytes[0], sc_bytes[1]]),
        u16::from_le_bytes([sc_bytes[2], sc_bytes[3]]),
        u16::from_le_bytes([sc_bytes[4], sc_bytes[5]]),
        u16::from_le_bytes([sc_bytes[6], sc_bytes[7]]),
    ];
    let d_bits =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32_finite(d_bits);

    for ib in 0..8 {
        let shift_base = 6 * (ib % 2);
        let sc_word = sc[ib / 2];
        sub_scales16[ib * 2] = 2 * i32::from((sc_word >> shift_base) & 0x7) + 1;
        sub_scales16[ib * 2 + 1] = 2 * i32::from((sc_word >> (shift_base + 3)) & 0x7) + 1;
        let q0 = qh[ib * 2];
        let q1 = qh[ib * 2 + 1];
        let idxs = [
            usize::from(qs[ib * 4]) | ((usize::from(q0) << 8) & 0x700),
            usize::from(qs[ib * 4 + 1]) | ((usize::from(q0) << 4) & 0x700),
            usize::from(qs[ib * 4 + 2]) | ((usize::from(q1) << 8) & 0x700),
            usize::from(qs[ib * 4 + 3]) | ((usize::from(q1) << 4) & 0x700),
        ];
        delta_signs8[ib * 4] = if (q0 & 0x08) != 0 { -1 } else { 1 };
        delta_signs8[ib * 4 + 1] = if (q0 & 0x80) != 0 { -1 } else { 1 };
        delta_signs8[ib * 4 + 2] = if (q1 & 0x08) != 0 { -1 } else { 1 };
        delta_signs8[ib * 4 + 3] = if (q1 & 0x80) != 0 { -1 } else { 1 };
        for l in 0..4 {
            let grid = IQ1S_GRID[idxs[l]].to_le_bytes();
            let dst = &mut out_q[ib * 32 + l * 8..];
            for j in 0..8 {
                dst[j] = i8::from_ne_bytes([grid[j]]);
            }
        }
    }
    d
}

/// Unpacks a 136-byte `IQ4_XS` block into signed `i8` non-linear weights (`-127..=113`) and
/// 8 signed sub-block integer multipliers (`ls - 32`, `32` elements each).
#[must_use]
pub fn unpack_iq4_xs_block_i8(
    block: &[u8; IQ4_XS_BLOCK_BYTES],
    out_q: &mut [i8; IQ_SUPER_BLOCK_ELEMENTS],
    sub_scales32: &mut [i32; 8],
) -> f32 {
    let d = f16_to_f32_finite(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    for (ib, scale_slot) in sub_scales32.iter_mut().enumerate() {
        let ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
        let ls_high = ((scales_h >> (2 * ib)) & 3) << 4;
        let ls = i32::from(ls_low) | i32::from(ls_high);
        *scale_slot = ls - 32;
        let q_off = ib * 16;
        let dst = &mut out_q[ib * 32..ib * 32 + 32];
        for j in 0..16 {
            let b = qs[q_off + j];
            dst[j] = KVALUES_IQ4NL_I8[usize::from(b & 0x0f)];
            dst[j + 16] = KVALUES_IQ4NL_I8[usize::from(b >> 4)];
        }
    }
    d
}

#[inline]
fn write_scaled32(base_d: f32, sub_scales32: &[i32; 8], q: &[i8; 256], out: &mut [f32; 256]) {
    if base_d == 0.0 {
        out.fill(0.0);
        return;
    }
    for (ib, &ls) in sub_scales32.iter().enumerate() {
        let dl = base_d * i32_to_f32(ls);
        let start = ib * 32;
        for j in 0..32 {
            out[start + j] = dl * f32::from(q[start + j]);
        }
    }
}

#[inline]
fn write_scaled16(base_d: f32, sub_scales16: &[i32; 16], q: &[i8; 256], out: &mut [f32; 256]) {
    if base_d == 0.0 {
        out.fill(0.0);
        return;
    }
    for (is, &ls) in sub_scales16.iter().enumerate() {
        let dl = base_d * i32_to_f32(ls);
        let start = is * 16;
        for j in 0..16 {
            out[start + j] = dl * f32::from(q[start + j]);
        }
    }
}

/// Dequantizes a 66-byte `IQ2_XXS` block into 256 `f32` values.
pub fn dequantize_iq2_xxs_block(
    block: &[u8; IQ2_XXS_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 8];
    let d = unpack_iq2_xxs_block_i8(block, &mut q, &mut scales);
    write_scaled32(d, &scales, &q, out);
}

/// Dequantizes a 74-byte `IQ2_XS` block into 256 `f32` values.
pub fn dequantize_iq2_xs_block(
    block: &[u8; IQ2_XS_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 16];
    let d = unpack_iq2_xs_block_i8(block, &mut q, &mut scales);
    write_scaled16(d, &scales, &q, out);
}

/// Dequantizes an 82-byte `IQ2_S` block into 256 `f32` values.
pub fn dequantize_iq2_s_block(
    block: &[u8; IQ2_S_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 16];
    let d = unpack_iq2_s_block_i8(block, &mut q, &mut scales);
    write_scaled16(d, &scales, &q, out);
}

/// Dequantizes a 98-byte `IQ3_XXS` block into 256 `f32` values.
pub fn dequantize_iq3_xxs_block(
    block: &[u8; IQ3_XXS_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 8];
    let d = unpack_iq3_xxs_block_i8(block, &mut q, &mut scales);
    write_scaled32(d, &scales, &q, out);
}

/// Dequantizes a 110-byte `IQ3_S` block into 256 `f32` values.
pub fn dequantize_iq3_s_block(
    block: &[u8; IQ3_S_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 8];
    let d = unpack_iq3_s_block_i8(block, &mut q, &mut scales);
    write_scaled32(d, &scales, &q, out);
}

/// Dequantizes a 50-byte `IQ1_S` block into 256 `f32` values.
pub fn dequantize_iq1_s_block(
    block: &[u8; IQ1_S_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 8];
    let mut dsigns = [0_i32; 8];
    let d = unpack_iq1_s_block_i8(block, &mut q, &mut scales, &mut dsigns);
    if d == 0.0 {
        out.fill(0.0);
        return;
    }
    for ib in 0..8 {
        let dl = d * i32_to_f32(scales[ib]);
        let delta = if dsigns[ib] < 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        let start = ib * 32;
        for j in 0..32 {
            out[start + j] = dl * (f32::from(q[start + j]) + delta);
        }
    }
}

/// Dequantizes a 56-byte `IQ1_M` block into 256 `f32` values.
pub fn dequantize_iq1_m_block(
    block: &[u8; IQ1_M_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 16];
    let mut dsigns = [0_i32; 32];
    let d = unpack_iq1_m_block_i8(block, &mut q, &mut scales, &mut dsigns);
    if d == 0.0 {
        out.fill(0.0);
        return;
    }
    for g in 0..32 {
        let dl = d * i32_to_f32(scales[g / 2]);
        let delta = if dsigns[g] < 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        let start = g * 8;
        for j in 0..8 {
            out[start + j] = dl * (f32::from(q[start + j]) + delta);
        }
    }
}

/// Dequantizes a 136-byte `IQ4_XS` block into 256 `f32` values.
pub fn dequantize_iq4_xs_block(
    block: &[u8; IQ4_XS_BLOCK_BYTES],
    out: &mut [f32; IQ_SUPER_BLOCK_ELEMENTS],
) {
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 8];
    let d = unpack_iq4_xs_block_i8(block, &mut q, &mut scales);
    write_scaled32(d, &scales, &q, out);
}

#[inline]
fn dot32_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0_i32;
    for j in 0..32 {
        s += i32::from(a[j]) * i32::from(b[j]);
    }
    s
}

#[inline]
fn dot16_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0_i32;
    for j in 0..16 {
        s += i32::from(a[j]) * i32::from(b[j]);
    }
    s
}

#[inline]
fn sum8_i8(x: &[i8]) -> i32 {
    i32::from(x[0])
        + i32::from(x[1])
        + i32::from(x[2])
        + i32::from(x[3])
        + i32::from(x[4])
        + i32::from(x[5])
        + i32::from(x[6])
        + i32::from(x[7])
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_iq_scaled32_block_v256(q: &[i8; 256], x: &[i8; 256], scales: &[i32; 8]) -> i32 {
    let out: i32;
    // SAFETY: Caller guarantees `vlenb >= 32`, `q`/`x` hold 256 `i8` bytes (`8 x 32`), and
    // `scales` holds 8 `i32` values. Accumulates `sc * q * x` in `v16..v19` (`e32,m4`) with
    // zero inner reductions and executes exactly one `vredsum.vs` per 256-element block.
    unsafe {
        let pq = q.as_ptr();
        let px = x.as_ptr();
        let ps = scales.as_ptr();
        let rem = 8_usize;
        core::arch::asm!(
            "vsetvli zero, {vl32}, e32, m4, ta, ma",
            "vmv.v.i v16, 0",
            "2:",
            "vsetvli zero, {vl32}, e8, m1, ta, ma",
            "vle8.v v2, ({pq})",
            "vle8.v v3, ({px})",
            "vwmul.vv v4, v2, v3",
            "lw t0, 0({ps})",
            "vsetvli zero, {vl32}, e16, m2, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "addi {pq}, {pq}, 32",
            "addi {px}, {px}, 32",
            "addi {ps}, {ps}, 4",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli zero, {vl32}, e32, m4, ta, ma",
            "vredsum.vs v0, v16, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v0",
            pq = inout(reg) pq => _,
            px = inout(reg) px => _,
            ps = inout(reg) ps => _,
            rem = inout(reg) rem => _,
            vl32 = in(reg) 32_usize,
            out = lateout(reg) out,
            out("t0") _,
            out("v0") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(nostack, readonly),
        );
    }
    out
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn dot_iq_scaled16_block_v256(q: &[i8; 256], x: &[i8; 256], scales: &[i32; 16]) -> i32 {
    let out: i32;
    // SAFETY: Caller guarantees `vlenb >= 32`, `q`/`x` hold 256 `i8` bytes (`16 x 16`), and
    // `scales` holds 16 `i32` values. Accumulates `sc * q * x` in `v16:v17` (`e32,m2`) with
    // zero inner reductions and executes exactly one `vredsum.vs` per 256-element block.
    unsafe {
        let pq = q.as_ptr();
        let px = x.as_ptr();
        let ps = scales.as_ptr();
        let rem = 16_usize;
        core::arch::asm!(
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vmv.v.i v16, 0",
            "2:",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v2, ({pq})",
            "vle8.v v3, ({px})",
            "vwmul.vv v4, v2, v3",
            "lw t0, 0({ps})",
            "vsetivli zero, 16, e16, m1, ta, ma",
            "vwmacc.vx v16, t0, v4",
            "addi {pq}, {pq}, 16",
            "addi {px}, {px}, 16",
            "addi {ps}, {ps}, 4",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetivli zero, 16, e32, m2, ta, ma",
            "vredsum.vs v0, v16, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s {out}, v0",
            pq = inout(reg) pq => _,
            px = inout(reg) px => _,
            ps = inout(reg) ps => _,
            rem = inout(reg) rem => _,
            out = lateout(reg) out,
            out("t0") _,
            out("v0") _, out("v2") _, out("v3") _, out("v4") _,
            out("v16") _, out("v17") _,
            options(nostack, readonly),
        );
    }
    out
}

#[inline]
fn dot_iq_scaled32_block(q: &[i8; 256], x: &[i8; 256], scales: &[i32; 8]) -> i32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        return dot_iq_scaled32_block_v256(q, x, scales);
    }
    let mut sumi = 0_i32;
    for (ib, &sc) in scales.iter().enumerate() {
        sumi += sc * dot32_i8(&q[ib * 32..], &x[ib * 32..]);
    }
    sumi
}

#[inline]
fn dot_iq_scaled16_block(q: &[i8; 256], x: &[i8; 256], scales: &[i32; 16]) -> i32 {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if crate::ime::vlen_bytes() >= 32 {
        return dot_iq_scaled16_block_v256(q, x, scales);
    }
    let mut sumi = 0_i32;
    for (is, &sc) in scales.iter().enumerate() {
        sumi += sc * dot16_i8(&q[is * 16..], &x[is * 16..]);
    }
    sumi
}

macro_rules! impl_iq_scaled32_dot {
    ($fn_row:ident, $fn_4row:ident, $blk_bytes:expr, $unpack_fn:ident) => {
        #[inline]
        pub(crate) fn $fn_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
            let mut acc = 0.0_f32;
            let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
            let mut scales = [0_i32; 8];
            for (wb, xb) in w_blocks.chunks_exact($blk_bytes).zip(x_blocks.iter()) {
                if xb.d == 0.0 {
                    continue;
                }
                let Ok(blk) = <&[u8; $blk_bytes]>::try_from(wb) else {
                    break;
                };
                let d_eff = $unpack_fn(blk, &mut q, &mut scales);
                if d_eff == 0.0 {
                    continue;
                }
                let sumi = dot_iq_scaled32_block(&q, &xb.qs, &scales);
                acc += (d_eff * xb.d) * i32_to_f32(sumi);
            }
            acc
        }

        #[inline]
        pub(crate) fn $fn_4row(
            r0: &[u8],
            r1: &[u8],
            r2: &[u8],
            r3: &[u8],
            x_blocks: &[BlockQ8K],
        ) -> [f32; 4] {
            let mut acc = [0.0_f32; 4];
            let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
            let mut scales = [0_i32; 8];
            for (idx, xb) in x_blocks.iter().enumerate() {
                if xb.d == 0.0 {
                    continue;
                }
                let off = idx * $blk_bytes;
                let rows = [
                    &r0[off..off + $blk_bytes],
                    &r1[off..off + $blk_bytes],
                    &r2[off..off + $blk_bytes],
                    &r3[off..off + $blk_bytes],
                ];
                for r in 0..4 {
                    let Ok(blk) = <&[u8; $blk_bytes]>::try_from(rows[r]) else {
                        continue;
                    };
                    let d_eff = $unpack_fn(blk, &mut q, &mut scales);
                    if d_eff == 0.0 {
                        continue;
                    }
                    let sumi = dot_iq_scaled32_block(&q, &xb.qs, &scales);
                    acc[r] += (d_eff * xb.d) * i32_to_f32(sumi);
                }
            }
            acc
        }
    };
}

macro_rules! impl_iq_scaled16_dot {
    ($fn_row:ident, $fn_4row:ident, $blk_bytes:expr, $unpack_fn:ident) => {
        #[inline]
        pub(crate) fn $fn_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
            let mut acc = 0.0_f32;
            let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
            let mut scales = [0_i32; 16];
            for (wb, xb) in w_blocks.chunks_exact($blk_bytes).zip(x_blocks.iter()) {
                if xb.d == 0.0 {
                    continue;
                }
                let Ok(blk) = <&[u8; $blk_bytes]>::try_from(wb) else {
                    break;
                };
                let d_eff = $unpack_fn(blk, &mut q, &mut scales);
                if d_eff == 0.0 {
                    continue;
                }
                let sumi = dot_iq_scaled16_block(&q, &xb.qs, &scales);
                acc += (d_eff * xb.d) * i32_to_f32(sumi);
            }
            acc
        }

        #[inline]
        pub(crate) fn $fn_4row(
            r0: &[u8],
            r1: &[u8],
            r2: &[u8],
            r3: &[u8],
            x_blocks: &[BlockQ8K],
        ) -> [f32; 4] {
            let mut acc = [0.0_f32; 4];
            let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
            let mut scales = [0_i32; 16];
            for (idx, xb) in x_blocks.iter().enumerate() {
                if xb.d == 0.0 {
                    continue;
                }
                let off = idx * $blk_bytes;
                let rows = [
                    &r0[off..off + $blk_bytes],
                    &r1[off..off + $blk_bytes],
                    &r2[off..off + $blk_bytes],
                    &r3[off..off + $blk_bytes],
                ];
                for r in 0..4 {
                    let Ok(blk) = <&[u8; $blk_bytes]>::try_from(rows[r]) else {
                        continue;
                    };
                    let d_eff = $unpack_fn(blk, &mut q, &mut scales);
                    if d_eff == 0.0 {
                        continue;
                    }
                    let sumi = dot_iq_scaled16_block(&q, &xb.qs, &scales);
                    acc[r] += (d_eff * xb.d) * i32_to_f32(sumi);
                }
            }
            acc
        }
    };
}

impl_iq_scaled32_dot!(
    dot_iq2_xxs_q8_k_row,
    dot_iq2_xxs_q8_k_4row,
    IQ2_XXS_BLOCK_BYTES,
    unpack_iq2_xxs_block_i8
);
impl_iq_scaled16_dot!(
    dot_iq2_xs_q8_k_row,
    dot_iq2_xs_q8_k_4row,
    IQ2_XS_BLOCK_BYTES,
    unpack_iq2_xs_block_i8
);
impl_iq_scaled16_dot!(
    dot_iq2_s_q8_k_row,
    dot_iq2_s_q8_k_4row,
    IQ2_S_BLOCK_BYTES,
    unpack_iq2_s_block_i8
);
impl_iq_scaled32_dot!(
    dot_iq3_xxs_q8_k_row,
    dot_iq3_xxs_q8_k_4row,
    IQ3_XXS_BLOCK_BYTES,
    unpack_iq3_xxs_block_i8
);
impl_iq_scaled32_dot!(
    dot_iq3_s_q8_k_row,
    dot_iq3_s_q8_k_4row,
    IQ3_S_BLOCK_BYTES,
    unpack_iq3_s_block_i8
);
impl_iq_scaled32_dot!(
    dot_iq4_xs_q8_k_row,
    dot_iq4_xs_q8_k_4row,
    IQ4_XS_BLOCK_BYTES,
    unpack_iq4_xs_block_i8
);

#[inline]
pub(crate) fn dot_iq1_s_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 8];
    let mut dsigns = [0_i32; 8];
    for (wb, xb) in w_blocks
        .chunks_exact(IQ1_S_BLOCK_BYTES)
        .zip(x_blocks.iter())
    {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; IQ1_S_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        let d = unpack_iq1_s_block_i8(blk, &mut q, &mut scales, &mut dsigns);
        if d == 0.0 {
            continue;
        }
        let sumi = dot_iq_scaled32_block(&q, &xb.qs, &scales);
        let mut sum_delta = 0_i32;
        for ib in 0..8 {
            let x_sum = i32::from(xb.bsums[ib * 2]) + i32::from(xb.bsums[ib * 2 + 1]);
            sum_delta += dsigns[ib] * scales[ib] * x_sum;
        }
        acc += (d * xb.d) * (i32_to_f32(sumi) + IQ1S_DELTA * i32_to_f32(sum_delta));
    }
    acc
}

#[inline]
pub(crate) fn dot_iq1_s_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    [
        dot_iq1_s_q8_k_row(r0, x_blocks),
        dot_iq1_s_q8_k_row(r1, x_blocks),
        dot_iq1_s_q8_k_row(r2, x_blocks),
        dot_iq1_s_q8_k_row(r3, x_blocks),
    ]
}

#[inline]
pub(crate) fn dot_iq1_m_q8_k_row(w_blocks: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    let mut acc = 0.0_f32;
    let mut q = [0_i8; IQ_SUPER_BLOCK_ELEMENTS];
    let mut scales = [0_i32; 16];
    let mut dsigns = [0_i32; 32];
    for (wb, xb) in w_blocks
        .chunks_exact(IQ1_M_BLOCK_BYTES)
        .zip(x_blocks.iter())
    {
        if xb.d == 0.0 {
            continue;
        }
        let Ok(blk) = <&[u8; IQ1_M_BLOCK_BYTES]>::try_from(wb) else {
            break;
        };
        let d = unpack_iq1_m_block_i8(blk, &mut q, &mut scales, &mut dsigns);
        if d == 0.0 {
            continue;
        }
        let sumi = dot_iq_scaled16_block(&q, &xb.qs, &scales);
        let mut sum_delta = 0_i32;
        for g in 0..32 {
            let ls = scales[g / 2];
            let x_slice = &xb.qs[g * 8..g * 8 + 8];
            sum_delta += dsigns[g] * ls * sum8_i8(x_slice);
        }
        acc += (d * xb.d) * (i32_to_f32(sumi) + IQ1S_DELTA * i32_to_f32(sum_delta));
    }
    acc
}

#[inline]
pub(crate) fn dot_iq1_m_q8_k_4row(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_blocks: &[BlockQ8K],
) -> [f32; 4] {
    [
        dot_iq1_m_q8_k_row(r0, x_blocks),
        dot_iq1_m_q8_k_row(r1, x_blocks),
        dot_iq1_m_q8_k_row(r2, x_blocks),
        dot_iq1_m_q8_k_row(r3, x_blocks),
    ]
}

macro_rules! impl_iq_gemv_and_prequant {
    ($gemv_fn:ident, $prequant_fn:ident, $quant:expr, $blk_bytes:expr, $dot4:ident, $dot1:ident) => {
        /// Computes 4-row parallel integer `BlockQ8K` GEMV over quantized weight rows.
        ///
        /// # Errors
        ///
        /// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
        pub fn $gemv_fn(
            output: &mut [f32],
            weights: &TensorView<'_>,
            x_blocks: &[BlockQ8K],
        ) -> Result<(), K3Error> {
            let cols = x_blocks.len() * IQ_SUPER_BLOCK_ELEMENTS;
            let (rows, _) = validate_quant_matvec_dimensions($quant, output.len(), weights, cols)?;
            let blocks_per_row = cols / IQ_SUPER_BLOCK_ELEMENTS;
            run_4row_parallel_gemv(
                output,
                weights.as_bytes(),
                rows,
                blocks_per_row * $blk_bytes,
                x_blocks,
                $dot4,
                $dot1,
            );
            Ok(())
        }

        /// Computes 4-row parallel integer GEMV using a shared [`QuantizedInputQ8K`].
        ///
        /// # Errors
        ///
        /// Returns [`K3Error::TensorBoundsError`] on quantization type, dimension, or block count mismatch.
        pub fn $prequant_fn(
            output: &mut [f32],
            weights: &TensorView<'_>,
            input: &QuantizedInputQ8K,
        ) -> Result<(), K3Error> {
            $gemv_fn(output, weights, input.blocks())
        }
    };
}

impl_iq_gemv_and_prequant!(
    gemv_iq2_xxs_q8_k,
    matvec_prequant_iq2_xxs,
    QuantType::IQ2_XXS,
    IQ2_XXS_BLOCK_BYTES,
    dot_iq2_xxs_q8_k_4row,
    dot_iq2_xxs_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq2_xs_q8_k,
    matvec_prequant_iq2_xs,
    QuantType::IQ2_XS,
    IQ2_XS_BLOCK_BYTES,
    dot_iq2_xs_q8_k_4row,
    dot_iq2_xs_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq2_s_q8_k,
    matvec_prequant_iq2_s,
    QuantType::IQ2_S,
    IQ2_S_BLOCK_BYTES,
    dot_iq2_s_q8_k_4row,
    dot_iq2_s_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq3_xxs_q8_k,
    matvec_prequant_iq3_xxs,
    QuantType::IQ3_XXS,
    IQ3_XXS_BLOCK_BYTES,
    dot_iq3_xxs_q8_k_4row,
    dot_iq3_xxs_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq3_s_q8_k,
    matvec_prequant_iq3_s,
    QuantType::IQ3_S,
    IQ3_S_BLOCK_BYTES,
    dot_iq3_s_q8_k_4row,
    dot_iq3_s_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq1_s_q8_k,
    matvec_prequant_iq1_s,
    QuantType::IQ1_S,
    IQ1_S_BLOCK_BYTES,
    dot_iq1_s_q8_k_4row,
    dot_iq1_s_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq1_m_q8_k,
    matvec_prequant_iq1_m,
    QuantType::IQ1_M,
    IQ1_M_BLOCK_BYTES,
    dot_iq1_m_q8_k_4row,
    dot_iq1_m_q8_k_row
);
impl_iq_gemv_and_prequant!(
    gemv_iq4_xs_q8_k,
    matvec_prequant_iq4_xs,
    QuantType::IQ4_XS,
    IQ4_XS_BLOCK_BYTES,
    dot_iq4_xs_q8_k_4row,
    dot_iq4_xs_q8_k_row
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantizedInputQ8K;

    fn fill_pseudo_random(bytes: &mut [u8], seed: u8) {
        for (i, slot) in bytes.iter_mut().enumerate() {
            let v =
                u32::try_from(i).unwrap_or(0).wrapping_mul(73) ^ u32::from(seed).wrapping_mul(19);
            *slot = u8::try_from(v & 0xff).unwrap_or(0);
        }
    }

    type IqDequantFn<const BLK_BYTES: usize> = fn(&[u8; BLK_BYTES], &mut [f32; 256]);
    type IqGemvFn = fn(&mut [f32], &TensorView<'_>, &[BlockQ8K]) -> Result<(), K3Error>;

    fn verify_iq_parity<const BLK_BYTES: usize>(
        quant: QuantType,
        dequant: IqDequantFn<BLK_BYTES>,
        gemv: IqGemvFn,
        seed: u8,
        rel_tol: f32,
    ) {
        let rows = if cfg!(miri) { 2_usize } else { 5_usize };
        let cols = 512_usize;
        let n_blocks = rows * (cols / 256);
        let mut raw = vec![0_u8; n_blocks * BLK_BYTES];
        fill_pseudo_random(&mut raw, seed);
        // Set finite positive f16 scale (`0x3c00` = 1.0) on blocks that start with f16 `d`
        for b in 0..n_blocks {
            let off = b * BLK_BYTES;
            if quant == QuantType::IQ1_M {
                // Ensure `f16` exponent reconstructed from upper scale nibbles is 0x3c00 (1.0)
                raw[off + 48 + 1] &= 0x0f;
                raw[off + 48 + 3] &= 0x0f;
                raw[off + 48 + 5] = (raw[off + 48 + 5] & 0x0f) | 0xc0;
                raw[off + 48 + 7] = (raw[off + 48 + 7] & 0x0f) | 0x30;
            } else {
                raw[off] = 0x00;
                raw[off + 1] = 0x3c;
            }
        }
        let shape_cr = [cols, rows];
        let view = TensorView::from_bytes("w_iq", quant, &shape_cr, 0, &raw).expect("view");
        let input: Vec<f32> = (0..cols)
            .map(|i| (f32::from(u8::try_from(i % 19).unwrap_or(0)) - 9.0) * 0.0625)
            .collect();
        let q_in = QuantizedInputQ8K::from_f32(&input).expect("q8k");
        let mut x_q8_f32 = Vec::with_capacity(cols);
        for blk in q_in.blocks() {
            for &q_val in &blk.qs {
                x_q8_f32.push(blk.d * f32::from(q_val));
            }
        }
        let mut out_q8 = vec![0.0_f32; rows];
        gemv(&mut out_q8, &view, q_in.blocks()).expect("gemv iq");

        let mut row_f32 = [0.0_f32; 256];
        let mut out_f32 = Vec::with_capacity(rows);
        for (r, &got) in out_q8.iter().enumerate() {
            let mut ref_q8_sum = 0.0_f32;
            let mut ref_f32_sum = 0.0_f32;
            for bi in 0..2 {
                let b_off = (r * 2 + bi) * BLK_BYTES;
                let blk: &[u8; BLK_BYTES] = raw[b_off..b_off + BLK_BYTES].try_into().unwrap();
                dequant(blk, &mut row_f32);
                for j in 0..256 {
                    ref_q8_sum += row_f32[j] * x_q8_f32[bi * 256 + j];
                    ref_f32_sum += row_f32[j] * input[bi * 256 + j];
                }
            }
            let exact_diff = (got - ref_q8_sum).abs();
            let exact_tol = ref_q8_sum.abs().max(1.0) * 1e-4;
            assert!(
                exact_diff <= exact_tol,
                "{quant:?} row {r}: q8={got} vs exact_q8_ref={ref_q8_sum} (diff={exact_diff})"
            );
            out_f32.push(ref_f32_sum);
        }
        let (mut dot, mut na, mut nb) = (0.0_f32, 0.0_f32, 0.0_f32);
        for (&a, &b) in out_q8.iter().zip(&out_f32) {
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let similarity = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            similarity >= 1.0 - rel_tol,
            "{quant:?} cosine similarity {similarity} < {}",
            1.0 - rel_tol
        );
    }

    #[test]
    fn test_all_iq_dequant_and_q8k_gemv_parity() {
        verify_iq_parity(
            QuantType::IQ2_XXS,
            dequantize_iq2_xxs_block,
            gemv_iq2_xxs_q8_k,
            1,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ2_XS,
            dequantize_iq2_xs_block,
            gemv_iq2_xs_q8_k,
            2,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ2_S,
            dequantize_iq2_s_block,
            gemv_iq2_s_q8_k,
            3,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ3_XXS,
            dequantize_iq3_xxs_block,
            gemv_iq3_xxs_q8_k,
            4,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ3_S,
            dequantize_iq3_s_block,
            gemv_iq3_s_q8_k,
            5,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ1_S,
            dequantize_iq1_s_block,
            gemv_iq1_s_q8_k,
            6,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ1_M,
            dequantize_iq1_m_block,
            gemv_iq1_m_q8_k,
            7,
            0.03,
        );
        verify_iq_parity(
            QuantType::IQ4_XS,
            dequantize_iq4_xs_block,
            gemv_iq4_xs_q8_k,
            8,
            0.03,
        );
    }
}

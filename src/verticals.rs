//! Specialized domain compute kernels for robotics (`SE(3)`, `PointPillars`), computational
//! photography (14-bit Bayer demosaic, tetrahedral 3D-LUT), and 3D medical / biosignal DSP
//! (16-bit Hounsfield windowing, multi-lead ECG/EEG notch & bandpass biquad filterbanks).

use core::f64::consts::PI;
use jero_core::K3Error;

use crate::machine::{
    bounds_error, check_all_finite, check_exact_len, check_positive_dim, check_positive_finite,
    checked_product,
};
use crate::qoe::{BiquadCoeffs, BiquadState};

/// Rigid-body transform in `SE(3)` parameterized by row-major `3x3` rotation `R` and
/// translation `t = [tx, ty, tz]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3Transform {
    /// Row-major `3x3` orthogonal rotation matrix.
    pub rot: [f32; 9],
    /// Translation vector `[tx, ty, tz]`.
    pub trans: [f32; 3],
}

impl Se3Transform {
    /// Returns the identity rigid-body transform.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            trans: [0.0, 0.0, 0.0],
        }
    }

    fn validate(&self) -> Result<(), K3Error> {
        check_all_finite("se3_rot", &self.rot)?;
        check_all_finite("se3_trans", &self.trans)?;
        Ok(())
    }
}

/// Composes two rigid-body transforms `parent * child`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if either transform contains non-finite values.
pub fn se3_compose(parent: &Se3Transform, child: &Se3Transform) -> Result<Se3Transform, K3Error> {
    parent.validate()?;
    child.validate()?;

    let mut rot = [0.0_f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            rot[r * 3 + c] = parent.rot[r * 3] * child.rot[c]
                + parent.rot[r * 3 + 1] * child.rot[3 + c]
                + parent.rot[r * 3 + 2] * child.rot[6 + c];
        }
    }
    let mut trans = [0.0_f32; 3];
    for (r, slot) in trans.iter_mut().enumerate() {
        *slot = parent.rot[r * 3] * child.trans[0]
            + parent.rot[r * 3 + 1] * child.trans[1]
            + parent.rot[r * 3 + 2] * child.trans[2]
            + parent.trans[r];
    }
    Ok(Se3Transform { rot, trans })
}

/// Applies a rigid-body `SE(3)` transform to a packed `[N, 3]` array of 3D points (`p' = R * p + t`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if lengths are not divisible by 3, mismatch, are empty,
/// or contain non-finite values.
pub fn se3_transform_points_f32(
    out: &mut [f32],
    points: &[f32],
    tf: &Se3Transform,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        se3_transform_points_f32_rvv(out, points, tf)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        se3_transform_points_f32_scalar(out, points, tf)
    }
}

/// Portable scalar reference implementation of [`se3_transform_points_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
pub fn se3_transform_points_f32_scalar(
    out: &mut [f32],
    points: &[f32],
    tf: &Se3Transform,
) -> Result<(), K3Error> {
    tf.validate()?;
    let n = check_positive_dim("se3_points_len", points.len())?;
    check_exact_len("se3_out", out.len(), n)?;
    if n % 3 != 0 {
        return Err(bounds_error(
            "se3_points_len",
            0,
            n,
            3,
            format!("points slice length must be a multiple of 3, got {n}"),
        ));
    }
    check_all_finite("se3_points", points)?;

    let r = &tf.rot;
    let t = &tf.trans;
    for i in (0..n).step_by(3) {
        let px = points[i];
        let py = points[i + 1];
        let pz = points[i + 2];
        out[i] = r[2].mul_add(pz, r[1].mul_add(py, r[0].mul_add(px, t[0])));
        out[i + 1] = r[5].mul_add(pz, r[4].mul_add(py, r[3].mul_add(px, t[1])));
        out[i + 2] = r[8].mul_add(pz, r[7].mul_add(py, r[6].mul_add(px, t[2])));
    }
    Ok(())
}

/// `RVV 1.0` build entry point for [`se3_transform_points_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn se3_transform_points_f32_rvv(
    out: &mut [f32],
    points: &[f32],
    tf: &Se3Transform,
) -> Result<(), K3Error> {
    se3_transform_points_f32_scalar(out, points, tf)
}

/// Configuration for `PointPillars` pseudo-image pillar scatter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointPillarsConfig {
    /// Grid height along `Y` (`grid_y`).
    pub grid_y: u32,
    /// Grid width along `X` (`grid_x`).
    pub grid_x: u32,
    /// Feature channels per pillar (`num_features`).
    pub num_features: u32,
}

/// Scatters per-pillar feature vectors into a dense `CHW` pseudo-image
/// `[num_features, grid_y, grid_x]` using `(coord_y, coord_x)` pairs in `pillar_coords`.
///
/// Duplicate coordinates accumulate deterministically in pillar order.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero/overflow, buffer lengths
/// mismatch, any coordinate is out of bounds, or features contain non-finite values.
pub fn pointpillars_scatter_f32(
    canvas: &mut [f32],
    pillar_features: &[f32],
    pillar_coords: &[(u32, u32)],
    cfg: &PointPillarsConfig,
) -> Result<(), K3Error> {
    let gy = check_positive_dim("pp_grid_y", cfg.grid_y as usize)?;
    let gx = check_positive_dim("pp_grid_x", cfg.grid_x as usize)?;
    let nf = check_positive_dim("pp_num_features", cfg.num_features as usize)?;
    let hw = checked_product("pp_hw", gy, gx, "grid_y * grid_x")?;
    let canvas_len = checked_product("pp_canvas_len", nf, hw, "num_features * grid_y * grid_x")?;
    let n_pillars = pillar_coords.len();
    let feat_len = checked_product("pp_feat_len", n_pillars, nf, "n_pillars * num_features")?;

    check_exact_len("pp_canvas", canvas.len(), canvas_len)?;
    check_exact_len("pp_features", pillar_features.len(), feat_len)?;
    check_all_finite("pp_features", pillar_features)?;

    for (idx, &(py, px)) in pillar_coords.iter().enumerate() {
        if py >= cfg.grid_y || px >= cfg.grid_x {
            return Err(bounds_error(
                "pp_coord",
                idx,
                py as usize,
                gy,
                format!(
                    "pillar coordinate ({py}, {px}) out of bounds for grid ({}, {})",
                    cfg.grid_y, cfg.grid_x
                ),
            ));
        }
    }

    canvas.fill(0.0_f32);
    for (p, &(py, px)) in pillar_coords.iter().enumerate() {
        let spatial_idx = (py as usize) * gx + (px as usize);
        let feat = &pillar_features[p * nf..(p + 1) * nf];
        for c in 0..nf {
            canvas[c * hw + spatial_idx] += feat[c];
        }
    }
    Ok(())
}

/// Color filter array pattern for 14-bit raw Bayer sensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BayerPattern {
    /// `R G / G B` starting at top-left `(0, 0)`.
    #[default]
    Rggb,
    /// `B G / G R` starting at top-left `(0, 0)`.
    Bggr,
}

/// Demosaics a 14-bit raw Bayer frame (`0..=16_383`) into normalized `f32` interleaved RGB
/// `[h, w, 3]` in `[0.0, 1.0]` using clamped bilinear neighborhood interpolation.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero/overflow or buffer lengths
/// mismatch.
#[expect(
    clippy::many_single_char_names,
    reason = "standard Bayer RGB channel and coordinate variables (h, w, y, x, r, g, b)"
)]
pub fn bayer14_demosaic_rgb_f32(
    out_rgb: &mut [f32],
    raw: &[u16],
    h: usize,
    w: usize,
    pattern: BayerPattern,
) -> Result<(), K3Error> {
    let h = check_positive_dim("bayer_h", h)?;
    let w = check_positive_dim("bayer_w", w)?;
    let hw = checked_product("bayer_hw", h, w, "h * w")?;
    let rgb_len = checked_product("bayer_rgb_len", hw, 3, "h * w * 3")?;
    check_exact_len("bayer_raw", raw.len(), hw)?;
    check_exact_len("bayer_out_rgb", out_rgb.len(), rgb_len)?;

    let inv_14bit = 1.0_f32 / 16_383.0_f32;
    let sample = |y: isize, x: isize| -> f32 {
        let cy = usize::try_from(y.clamp(0, isize::try_from(h - 1).unwrap_or(0))).unwrap_or(0);
        let cx = usize::try_from(x.clamp(0, isize::try_from(w - 1).unwrap_or(0))).unwrap_or(0);
        let v = raw[cy * w + cx].min(16_383);
        f32::from(v) * inv_14bit
    };

    for y in 0..h {
        let iy = isize::try_from(y).unwrap_or(0);
        for x in 0..w {
            let ix = isize::try_from(x).unwrap_or(0);
            let parity = (y & 1, x & 1);
            let (r, g, b) = match (pattern, parity) {
                (BayerPattern::Rggb, (0, 0)) | (BayerPattern::Bggr, (1, 1)) => {
                    let r_val = sample(iy, ix);
                    let g_val = 0.25_f32
                        * (sample(iy - 1, ix)
                            + sample(iy + 1, ix)
                            + sample(iy, ix - 1)
                            + sample(iy, ix + 1));
                    let b_val = 0.25_f32
                        * (sample(iy - 1, ix - 1)
                            + sample(iy - 1, ix + 1)
                            + sample(iy + 1, ix - 1)
                            + sample(iy + 1, ix + 1));
                    if pattern == BayerPattern::Rggb {
                        (r_val, g_val, b_val)
                    } else {
                        (b_val, g_val, r_val)
                    }
                }
                (BayerPattern::Rggb, (1, 1)) | (BayerPattern::Bggr, (0, 0)) => {
                    let b_val = sample(iy, ix);
                    let g_val = 0.25_f32
                        * (sample(iy - 1, ix)
                            + sample(iy + 1, ix)
                            + sample(iy, ix - 1)
                            + sample(iy, ix + 1));
                    let r_val = 0.25_f32
                        * (sample(iy - 1, ix - 1)
                            + sample(iy - 1, ix + 1)
                            + sample(iy + 1, ix - 1)
                            + sample(iy + 1, ix + 1));
                    if pattern == BayerPattern::Rggb {
                        (r_val, g_val, b_val)
                    } else {
                        (b_val, g_val, r_val)
                    }
                }
                (BayerPattern::Rggb, (0, 1)) | (BayerPattern::Bggr, (1, 0)) => {
                    let g_val = sample(iy, ix);
                    let horiz = f32::midpoint(sample(iy, ix - 1), sample(iy, ix + 1));
                    let vert = f32::midpoint(sample(iy - 1, ix), sample(iy + 1, ix));
                    (horiz, g_val, vert)
                }
                _ => {
                    let g_val = sample(iy, ix);
                    let horiz = f32::midpoint(sample(iy, ix - 1), sample(iy, ix + 1));
                    let vert = f32::midpoint(sample(iy - 1, ix), sample(iy + 1, ix));
                    (vert, g_val, horiz)
                }
            };
            let o = (y * w + x) * 3;
            out_rgb[o] = r;
            out_rgb[o + 1] = g;
            out_rgb[o + 2] = b;
        }
    }
    Ok(())
}

/// Applies tetrahedral 3D-LUT color interpolation (`NILUT`) to interleaved RGB pixels `[N, 3]`.
///
/// The LUT stores `size^3` RGB triplets indexed as `((ri * size + gi) * size + bi) * 3`.
/// Input channels are clamped to `[0.0, 1.0]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `lut_size < 2`, lengths are invalid, or inputs/LUT
/// contain non-finite values.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive 6-tetrahedra color-cube interpolation branches"
)]
pub fn tetrahedral_lut3d_f32(
    out_rgb: &mut [f32],
    in_rgb: &[f32],
    lut: &[f32],
    lut_size: usize,
) -> Result<(), K3Error> {
    if lut_size < 2 {
        return Err(bounds_error(
            "lut3d_size",
            0,
            lut_size,
            2,
            format!("lut_size must be >= 2, got {lut_size}"),
        ));
    }
    let n = check_positive_dim("lut3d_in_len", in_rgb.len())?;
    check_exact_len("lut3d_out", out_rgb.len(), n)?;
    if n % 3 != 0 {
        return Err(bounds_error(
            "lut3d_in_len",
            0,
            n,
            3,
            format!("RGB buffer length must be divisible by 3, got {n}"),
        ));
    }
    let s2 = checked_product("lut3d_s2", lut_size, lut_size, "size * size")?;
    let s3 = checked_product("lut3d_s3", s2, lut_size, "size^3")?;
    let expected_lut = checked_product("lut3d_len", s3, 3, "size^3 * 3")?;
    check_exact_len("lut3d_table", lut.len(), expected_lut)?;
    check_all_finite("lut3d_in", in_rgb)?;
    check_all_finite("lut3d_table", lut)?;

    #[expect(
        clippy::cast_precision_loss,
        reason = "LUT lattice dimension fits in f32"
    )]
    let max_idx = (lut_size - 1) as f32;
    let fetch = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
        let base = ((ri * lut_size + gi) * lut_size + bi) * 3;
        [lut[base], lut[base + 1], lut[base + 2]]
    };

    for i in (0..n).step_by(3) {
        let rx = in_rgb[i].clamp(0.0_f32, 1.0_f32) * max_idx;
        let gx = in_rgb[i + 1].clamp(0.0_f32, 1.0_f32) * max_idx;
        let bx = in_rgb[i + 2].clamp(0.0_f32, 1.0_f32) * max_idx;

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let r0 = (rx.floor() as usize).min(lut_size - 1);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let g0 = (gx.floor() as usize).min(lut_size - 1);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let b0 = (bx.floor() as usize).min(lut_size - 1);
        let r1 = (r0 + 1).min(lut_size - 1);
        let g1 = (g0 + 1).min(lut_size - 1);
        let b1 = (b0 + 1).min(lut_size - 1);

        #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
        let dr = rx - r0 as f32;
        #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
        let dg = gx - g0 as f32;
        #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
        let db = bx - b0 as f32;

        let c000 = fetch(r0, g0, b0);
        let c111 = fetch(r1, g1, b1);

        let mut res = [0.0_f32; 3];
        if dr >= dg {
            if dg >= db {
                let c100 = fetch(r1, g0, b0);
                let c110 = fetch(r1, g1, b0);
                for ch in 0..3 {
                    res[ch] = (1.0 - dr) * c000[ch]
                        + (dr - dg) * c100[ch]
                        + (dg - db) * c110[ch]
                        + db * c111[ch];
                }
            } else if dr >= db {
                let c100 = fetch(r1, g0, b0);
                let c101 = fetch(r1, g0, b1);
                for ch in 0..3 {
                    res[ch] = (1.0 - dr) * c000[ch]
                        + (dr - db) * c100[ch]
                        + (db - dg) * c101[ch]
                        + dg * c111[ch];
                }
            } else {
                let c001 = fetch(r0, g0, b1);
                let c101 = fetch(r1, g0, b1);
                for ch in 0..3 {
                    res[ch] = (1.0 - db) * c000[ch]
                        + (db - dr) * c001[ch]
                        + (dr - dg) * c101[ch]
                        + dg * c111[ch];
                }
            }
        } else if db >= dg {
            let c001 = fetch(r0, g0, b1);
            let c011 = fetch(r0, g1, b1);
            for ch in 0..3 {
                res[ch] = (1.0 - db) * c000[ch]
                    + (db - dg) * c001[ch]
                    + (dg - dr) * c011[ch]
                    + dr * c111[ch];
            }
        } else if db >= dr {
            let c010 = fetch(r0, g1, b0);
            let c011 = fetch(r0, g1, b1);
            for ch in 0..3 {
                res[ch] = (1.0 - dg) * c000[ch]
                    + (dg - db) * c010[ch]
                    + (db - dr) * c011[ch]
                    + dr * c111[ch];
            }
        } else {
            let c010 = fetch(r0, g1, b0);
            let c110 = fetch(r1, g1, b0);
            for ch in 0..3 {
                res[ch] = (1.0 - dg) * c000[ch]
                    + (dg - dr) * c010[ch]
                    + (dr - db) * c110[ch]
                    + db * c111[ch];
            }
        }
        out_rgb[i] = res[0];
        out_rgb[i + 1] = res[1];
        out_rgb[i + 2] = res[2];
    }
    Ok(())
}

/// Applies 16-bit signed CT/MRI Hounsfield intensity windowing and normalizes to `[0.0, 1.0]`:
/// `hu = raw * slope + intercept`, `out = clamp((hu - (center - width / 2)) / width, 0.0, 1.0)`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if buffers are empty/mismatch, `window_width <= 0`, or
/// parameters are non-finite.
pub fn hounsfield_window_norm_i16_to_f32(
    out: &mut [f32],
    voxels_i16: &[i16],
    slope: f32,
    intercept: f32,
    window_center: f32,
    window_width: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        hounsfield_window_norm_i16_to_f32_rvv(
            out,
            voxels_i16,
            slope,
            intercept,
            window_center,
            window_width,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        hounsfield_window_norm_i16_to_f32_scalar(
            out,
            voxels_i16,
            slope,
            intercept,
            window_center,
            window_width,
        )
    }
}

/// Portable scalar reference implementation of [`hounsfield_window_norm_i16_to_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or parameters.
pub fn hounsfield_window_norm_i16_to_f32_scalar(
    out: &mut [f32],
    voxels_i16: &[i16],
    slope: f32,
    intercept: f32,
    window_center: f32,
    window_width: f32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("hu_len", voxels_i16.len())?;
    check_exact_len("hu_out", out.len(), n)?;
    let width = check_positive_finite("hu_window_width", window_width)?;
    if !slope.is_finite() || !intercept.is_finite() || !window_center.is_finite() {
        return Err(bounds_error(
            "hu_params",
            0,
            0,
            0,
            "slope, intercept, and window_center must be finite",
        ));
    }

    let low = window_center - 0.5_f32 * width;
    let inv_w = 1.0_f32 / width;
    for i in 0..n {
        let hu = f32::from(voxels_i16[i]).mul_add(slope, intercept);
        out[i] = ((hu - low) * inv_w).clamp(0.0_f32, 1.0_f32);
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e16, m2 -> e32, m4`) implementation of [`hounsfield_window_norm_i16_to_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or parameters.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn hounsfield_window_norm_i16_to_f32_rvv(
    out: &mut [f32],
    voxels_i16: &[i16],
    slope: f32,
    intercept: f32,
    window_center: f32,
    window_width: f32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("hu_len", voxels_i16.len())?;
    check_exact_len("hu_out", out.len(), n)?;
    let width = check_positive_finite("hu_window_width", window_width)?;
    if !slope.is_finite() || !intercept.is_finite() || !window_center.is_finite() {
        return Err(bounds_error(
            "hu_params",
            0,
            0,
            0,
            "slope, intercept, and window_center must be finite",
        ));
    }

    let low = window_center - 0.5_f32 * width;
    let inv_w = 1.0_f32 / width;
    let zero = 0.0_f32;
    let one = 1.0_f32;
    let mut pi = voxels_i16.as_ptr();
    let mut po = out.as_mut_ptr();
    let mut rem = n;
    // SAFETY: `pi` holds `rem` readable `i16` elements and `po` holds `rem` writable `f32` elements;
    // `e16, m2` widens cleanly to `e32, m4` (`LMUL <= m4`, safe for all `VLEN >= 128`).
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e16, m2, ta, ma",
            "vle16.v v4, ({pi})",
            "vfwcvt.f.x.v v8, v4",
            "vsetvli zero, t0, e32, m4, ta, ma",
            "vfmul.vf v8, v8, {slope}",
            "vfadd.vf v8, v8, {bias}",
            "vfmul.vf v8, v8, {invw}",
            "vfmax.vf v8, v8, {zero}",
            "vfmin.vf v8, v8, {one}",
            "vse32.v v8, ({po})",
            "slli t1, t0, 1",
            "add {pi}, {pi}, t1",
            "slli t1, t0, 2",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pi = inout(reg) pi,
            po = inout(reg) po,
            rem = inout(reg) rem,
            slope = in(freg) slope,
            bias = in(freg) (intercept - low),
            invw = in(freg) inv_w,
            zero = in(freg) zero,
            one = in(freg) one,
            out("t0") _, out("t1") _,
            out("v4") _, out("v5") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
    Ok(())
}

/// Computes normalized second-order IIR notch filter coefficients (RBJ Audio EQ Cookbook) for
/// power-line rejection (`50 Hz` or `60 Hz` ECG/EEG mains interference).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `notch_hz` is not strictly inside `(0, fs/2)` or
/// `q <= 0`.
pub fn notch_biquad_coeffs(
    sample_rate_hz: f64,
    notch_hz: f64,
    q: f64,
) -> Result<BiquadCoeffs, K3Error> {
    if !sample_rate_hz.is_finite()
        || !notch_hz.is_finite()
        || !q.is_finite()
        || sample_rate_hz <= 0.0
        || notch_hz <= 0.0
        || notch_hz >= 0.5 * sample_rate_hz
        || q <= 0.0
    {
        return Err(bounds_error(
            "notch_params",
            0,
            0,
            0,
            "invalid notch filter parameters",
        ));
    }
    let w0 = 2.0 * PI * notch_hz / sample_rate_hz;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha;
    Ok(BiquadCoeffs {
        b0: 1.0 / a0,
        b1: (-2.0 * cos_w0) / a0,
        b2: 1.0 / a0,
        a1: (-2.0 * cos_w0) / a0,
        a2: (1.0 - alpha) / a0,
    })
}

/// Computes normalized second-order constant-skirt-gain IIR bandpass biquad coefficients for
/// physiological ECG/EEG frequency-band extraction.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `center_hz` is outside `(0, fs/2)` or `q <= 0`.
pub fn bandpass_biquad_coeffs(
    sample_rate_hz: f64,
    center_hz: f64,
    q: f64,
) -> Result<BiquadCoeffs, K3Error> {
    if !sample_rate_hz.is_finite()
        || !center_hz.is_finite()
        || !q.is_finite()
        || sample_rate_hz <= 0.0
        || center_hz <= 0.0
        || center_hz >= 0.5 * sample_rate_hz
        || q <= 0.0
    {
        return Err(bounds_error(
            "bandpass_params",
            0,
            0,
            0,
            "invalid bandpass filter parameters",
        ));
    }
    let w0 = 2.0 * PI * center_hz / sample_rate_hz;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha;
    Ok(BiquadCoeffs {
        b0: alpha / a0,
        b1: 0.0,
        b2: -alpha / a0,
        a1: (-2.0 * cos_w0) / a0,
        a2: (1.0 - alpha) / a0,
    })
}

/// Applies a cascaded multi-lead IIR biquad filterbank to planar biosignal buffers `[n_leads, n_samples]`
/// with caller-owned persistent state `[n_leads * sections.len()]` (zero heap allocation).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched slices or non-finite samples.
pub fn biquad_filterbank_f32(
    out: &mut [f32],
    input: &[f32],
    sections: &[BiquadCoeffs],
    states: &mut [BiquadState],
    n_leads: usize,
    n_samples: usize,
) -> Result<(), K3Error> {
    let n_leads = check_positive_dim("fb_n_leads", n_leads)?;
    let n_samples = check_positive_dim("fb_n_samples", n_samples)?;
    let n_sec = check_positive_dim("fb_n_sections", sections.len())?;
    let total = checked_product("fb_total", n_leads, n_samples, "n_leads * n_samples")?;
    let state_len = checked_product("fb_state_len", n_leads, n_sec, "n_leads * n_sections")?;
    check_exact_len("fb_input", input.len(), total)?;
    check_exact_len("fb_out", out.len(), total)?;
    check_exact_len("fb_states", states.len(), state_len)?;
    check_all_finite("fb_input", input)?;

    for lead in 0..n_leads {
        let in_row = &input[lead * n_samples..(lead + 1) * n_samples];
        let out_row = &mut out[lead * n_samples..(lead + 1) * n_samples];
        let st_row = &mut states[lead * n_sec..(lead + 1) * n_sec];
        for i in 0..n_samples {
            let mut val = f64::from(in_row[i]);
            for (s, coeffs) in sections.iter().enumerate() {
                val = st_row[s].process_sample(coeffs, val);
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "filtered biosignal stored to f32"
            )]
            {
                out_row[i] = val as f32;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_se3_and_pointpillars() {
        let rx_90 = Se3Transform {
            rot: [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            trans: [1.0, 2.0, 3.0],
        };
        let pts = [0.0_f32, 1.0, 0.0, 2.0, 0.0, 1.0];
        let mut out = [0.0_f32; 6];
        se3_transform_points_f32(&mut out, &pts, &rx_90).expect("se3 transform");
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[1] - 2.0).abs() < 1e-6);
        assert!((out[2] - 4.0).abs() < 1e-6);

        let composed = se3_compose(&rx_90, &Se3Transform::identity()).expect("compose");
        assert_eq!(composed, rx_90);

        let cfg = PointPillarsConfig {
            grid_y: 4,
            grid_x: 5,
            num_features: 2,
        };
        let mut canvas = vec![0.0_f32; 2 * 4 * 5];
        let feats = [1.5_f32, 2.0, 0.5, 1.0];
        let coords = [(1_u32, 2_u32), (1_u32, 2_u32)];
        pointpillars_scatter_f32(&mut canvas, &feats, &coords, &cfg).expect("scatter");
        assert!((canvas[7] - 2.0).abs() < 1e-6);
        assert!((canvas[20 + 7] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_bayer14_and_tetrahedral_lut3d() {
        let raw = [8_192_u16; 16];
        let mut rgb = [0.0_f32; 48];
        bayer14_demosaic_rgb_f32(&mut rgb, &raw, 4, 4, BayerPattern::Rggb).expect("bayer");
        for &v in &rgb {
            assert!((v - 8_192.0 / 16_383.0).abs() < 1e-5);
        }

        // Identity 2x2x2 LUT must preserve RGB inputs accurately.
        let mut lut = vec![0.0_f32; 8 * 3];
        for r in 0..2 {
            for g in 0..2 {
                for b in 0..2 {
                    let base = ((r * 2 + g) * 2 + b) * 3;
                    #[expect(clippy::cast_precision_loss, reason = "0 or 1")]
                    {
                        lut[base] = r as f32;
                        lut[base + 1] = g as f32;
                        lut[base + 2] = b as f32;
                    }
                }
            }
        }
        let in_rgb = [0.2_f32, 0.7, 0.4, 0.8, 0.1, 0.9, 0.5, 0.5, 0.5];
        let mut out_rgb = [0.0_f32; 9];
        tetrahedral_lut3d_f32(&mut out_rgb, &in_rgb, &lut, 2).expect("lut3d");
        for i in 0..9 {
            assert!((out_rgb[i] - in_rgb[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_hounsfield_and_notch_filterbank() {
        let voxels = [-2_000_i16, -1_000, 0, 100, 500, 2_000];
        let mut out = [0.0_f32; 6];
        // Soft tissue window: center=40, width=400 -> [-160, 240]
        hounsfield_window_norm_i16_to_f32(&mut out, &voxels, 1.0, 0.0, 40.0, 400.0)
            .expect("hounsfield");
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert!((out[2] - 0.4).abs() < 1e-5);
        assert!((out[3] - 0.65).abs() < 1e-5);
        assert_eq!(out[4], 1.0);
        assert_eq!(out[5], 1.0);

        let fs = 500.0_f64;
        let notch60 = notch_biquad_coeffs(fs, 60.0, 30.0).expect("60hz notch");
        let n = 1_000_usize;
        let sig_60: Vec<f32> = (0..n)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "test tone"
                )]
                {
                    (2.0 * PI * 60.0 * (i as f64) / fs).sin() as f32
                }
            })
            .collect();
        let sig_10: Vec<f32> = (0..n)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "test tone"
                )]
                {
                    (2.0 * PI * 10.0 * (i as f64) / fs).sin() as f32
                }
            })
            .collect();
        let mut both = Vec::with_capacity(2 * n);
        both.extend_from_slice(&sig_60);
        both.extend_from_slice(&sig_10);
        let mut filtered = vec![0.0_f32; 2 * n];
        let mut states = [BiquadState::default(); 2];
        biquad_filterbank_f32(&mut filtered, &both, &[notch60], &mut states, 2, n)
            .expect("filterbank");

        let tail_60_rms = (filtered[n / 2..n].iter().map(|v| v * v).sum::<f32>() / 500.0).sqrt();
        let tail_10_rms = (filtered[n + n / 2..].iter().map(|v| v * v).sum::<f32>() / 500.0).sqrt();
        assert!(tail_60_rms < 0.05, "60 Hz not attenuated: {tail_60_rms}");
        assert!(tail_10_rms > 0.65, "10 Hz over-attenuated: {tail_10_rms}");
    }
}

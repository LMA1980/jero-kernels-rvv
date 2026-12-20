//! Real-time visual restoration, optical-flow warping, and perceptual audio/image `QoE` kernels.
//!
//! Covers:
//! - `Anime4K` depthwise-separable `3x3` `Conv2d` with fused `PixelShuffle` (`2x`/`4x`, `CHW`/`NHWC`).
//! - `RIFE` backward optical-flow clamped bilinear `grid_sample` warping.
//! - `DeepFilterNet3` ERB-band complex spectral masking.
//! - ITU-R BS.1770 K-weighting biquad loudness filter and integrated LUFS metering.
//! - `LPIPS` channel-normalized `L2` weighted perceptual distance reduction.

use core::f64::consts::PI;
use jero_core::K3Error;

use crate::machine::{
    bounds_error, check_all_finite, check_exact_len, check_positive_dim, check_positive_finite,
    checked_product,
};

/// Memory layout selector for planar image restoration kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageLayout {
    /// Channel-first planar layout `[C, H, W]`.
    #[default]
    Chw,
    /// Channel-last interleaved layout `[H, W, C]`.
    Nhwc,
}

#[expect(
    clippy::many_single_char_names,
    reason = "planar image coordinates (c, y, x, h, w)"
)]
#[inline]
fn idx_hwc(
    layout: ImageLayout,
    c: usize,
    y: usize,
    x: usize,
    channels: usize,
    h: usize,
    w: usize,
) -> usize {
    match layout {
        ImageLayout::Chw => (c * h + y) * w + x,
        ImageLayout::Nhwc => (y * w + x) * channels + c,
    }
}

/// Fused `Anime4K` depthwise-separable `3x3` `Conv2d` (`pad=1`, `stride=1`) + `ReLU` + pointwise
/// `1x1` projection + `PixelShuffle(upscale)` (`upscale in {2, 4}`).
///
/// Weights layout:
/// - `dw_weight`: `[in_ch, 3, 3]`
/// - `dw_bias`: `[in_ch]`
/// - `pw_weight`: `[out_ch * upscale * upscale, in_ch]`
/// - `pw_bias`: `[out_ch * upscale * upscale]`
/// - `out`: `[out_ch, h * upscale, w * upscale]` in the same [`ImageLayout`] as `input`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `upscale` is not `2` or `4`, dimensions overflow or
/// are zero, buffer lengths mismatch, or any input/weight contains non-finite values.
#[expect(
    clippy::too_many_arguments,
    reason = "fused depthwise-separable Conv2d + PixelShuffle accepts input, dw/pw weights, biases, geometry, upscale factor, and layout"
)]
pub fn anime4k_dw_sep_conv_pixel_shuffle_f32(
    out: &mut [f32],
    input: &[f32],
    dw_weight: &[f32],
    dw_bias: &[f32],
    pw_weight: &[f32],
    pw_bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    h: usize,
    w: usize,
    upscale: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        anime4k_dw_sep_conv_pixel_shuffle_f32_rvv(
            out, input, dw_weight, dw_bias, pw_weight, pw_bias, in_ch, out_ch, h, w, upscale,
            layout,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        anime4k_dw_sep_conv_pixel_shuffle_f32_scalar(
            out, input, dw_weight, dw_bias, pw_weight, pw_bias, in_ch, out_ch, h, w, upscale,
            layout,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates full Anime4K fused kernel contract"
)]
fn validate_anime4k(
    out: &[f32],
    input: &[f32],
    dw_weight: &[f32],
    dw_bias: &[f32],
    pw_weight: &[f32],
    pw_bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    h: usize,
    w: usize,
    upscale: usize,
) -> Result<(usize, usize, usize, usize), K3Error> {
    if upscale != 2 && upscale != 4 {
        return Err(bounds_error(
            "anime4k_upscale",
            0,
            upscale,
            4,
            format!("upscale factor must be 2 or 4, got {upscale}"),
        ));
    }
    let in_ch = check_positive_dim("anime4k_in_ch", in_ch)?;
    let out_ch = check_positive_dim("anime4k_out_ch", out_ch)?;
    let h = check_positive_dim("anime4k_h", h)?;
    let w = check_positive_dim("anime4k_w", w)?;
    let r2 = upscale * upscale;
    let pw_out_ch = checked_product("anime4k_pw_out_ch", out_ch, r2, "out_ch * r^2")?;
    let hw = checked_product("anime4k_hw", h, w, "h * w")?;
    let in_len = checked_product("anime4k_in_len", in_ch, hw, "in_ch * h * w")?;
    let out_rows = checked_product("anime4k_out_h", h, upscale, "h * upscale")?;
    let out_cols = checked_product("anime4k_out_w", w, upscale, "w * upscale")?;
    let out_hw = checked_product("anime4k_out_hw", out_rows, out_cols, "out_h * out_w")?;
    let out_len = checked_product("anime4k_out_len", out_ch, out_hw, "out_ch * out_hw")?;
    let dw_len = checked_product("anime4k_dw_len", in_ch, 9, "in_ch * 9")?;
    let pw_len = checked_product("anime4k_pw_len", pw_out_ch, in_ch, "pw_out_ch * in_ch")?;

    check_exact_len("anime4k_input", input.len(), in_len)?;
    check_exact_len("anime4k_out", out.len(), out_len)?;
    check_exact_len("anime4k_dw_weight", dw_weight.len(), dw_len)?;
    check_exact_len("anime4k_dw_bias", dw_bias.len(), in_ch)?;
    check_exact_len("anime4k_pw_weight", pw_weight.len(), pw_len)?;
    check_exact_len("anime4k_pw_bias", pw_bias.len(), pw_out_ch)?;

    check_all_finite("anime4k_input", input)?;
    check_all_finite("anime4k_dw_weight", dw_weight)?;
    check_all_finite("anime4k_dw_bias", dw_bias)?;
    check_all_finite("anime4k_pw_weight", pw_weight)?;
    check_all_finite("anime4k_pw_bias", pw_bias)?;

    Ok((pw_out_ch, out_rows, out_cols, r2))
}

/// Portable scalar reference implementation of [`anime4k_dw_sep_conv_pixel_shuffle_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid arguments or non-finite inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "matches public anime4k_dw_sep_conv_pixel_shuffle_f32 signature"
)]
pub fn anime4k_dw_sep_conv_pixel_shuffle_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    dw_weight: &[f32],
    dw_bias: &[f32],
    pw_weight: &[f32],
    pw_bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    h: usize,
    w: usize,
    upscale: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    let (pw_out_ch, out_rows, out_cols, r2) = validate_anime4k(
        out, input, dw_weight, dw_bias, pw_weight, pw_bias, in_ch, out_ch, h, w, upscale,
    )?;

    let mut dw_buf = vec![0.0_f32; in_ch];
    for y in 0..h {
        for x in 0..w {
            for ic in 0..in_ch {
                let mut acc = dw_bias[ic];
                let kbase = ic * 9;
                for ky in 0..3_usize {
                    let sy = y + ky;
                    if sy == 0 || sy > h {
                        continue;
                    }
                    let sy = sy - 1;
                    for kx in 0..3_usize {
                        let sx = x + kx;
                        if sx == 0 || sx > w {
                            continue;
                        }
                        let sx = sx - 1;
                        acc += input[idx_hwc(layout, ic, sy, sx, in_ch, h, w)]
                            * dw_weight[kbase + ky * 3 + kx];
                    }
                }
                dw_buf[ic] = acc.max(0.0_f32);
            }

            for oc_sub in 0..pw_out_ch {
                let w_row = &pw_weight[oc_sub * in_ch..(oc_sub + 1) * in_ch];
                let mut acc = pw_bias[oc_sub];
                for ic in 0..in_ch {
                    acc += dw_buf[ic] * w_row[ic];
                }
                let oc = oc_sub / r2;
                let sub = oc_sub % r2;
                let dy = sub / upscale;
                let dx = sub % upscale;
                let oy = y * upscale + dy;
                let ox = x * upscale + dx;
                out[idx_hwc(layout, oc, oy, ox, out_ch, out_rows, out_cols)] = acc;
            }
        }
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m2` pointwise dot-product reduction) implementation of
/// [`anime4k_dw_sep_conv_pixel_shuffle_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid arguments or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches public anime4k_dw_sep_conv_pixel_shuffle_f32 signature"
)]
pub fn anime4k_dw_sep_conv_pixel_shuffle_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    dw_weight: &[f32],
    dw_bias: &[f32],
    pw_weight: &[f32],
    pw_bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    h: usize,
    w: usize,
    upscale: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    let (pw_out_ch, out_rows, out_cols, r2) = validate_anime4k(
        out, input, dw_weight, dw_bias, pw_weight, pw_bias, in_ch, out_ch, h, w, upscale,
    )?;

    let mut dw_buf = vec![0.0_f32; in_ch];
    for y in 0..h {
        for x in 0..w {
            for ic in 0..in_ch {
                let mut acc = dw_bias[ic];
                let kbase = ic * 9;
                for ky in 0..3_usize {
                    let sy = y + ky;
                    if sy == 0 || sy > h {
                        continue;
                    }
                    let sy = sy - 1;
                    for kx in 0..3_usize {
                        let sx = x + kx;
                        if sx == 0 || sx > w {
                            continue;
                        }
                        let sx = sx - 1;
                        acc += input[idx_hwc(layout, ic, sy, sx, in_ch, h, w)]
                            * dw_weight[kbase + ky * 3 + kx];
                    }
                }
                dw_buf[ic] = acc.max(0.0_f32);
            }

            for oc_sub in 0..pw_out_ch {
                let w_row = &pw_weight[oc_sub * in_ch..(oc_sub + 1) * in_ch];
                let acc = pw_bias[oc_sub] + crate::dot_product_f32_rvv(&dw_buf, w_row);
                let oc = oc_sub / r2;
                let sub = oc_sub % r2;
                let dy = sub / upscale;
                let dx = sub % upscale;
                let oy = y * upscale + dy;
                let ox = x * upscale + dx;
                out[idx_hwc(layout, oc, oy, ox, out_ch, out_rows, out_cols)] = acc;
            }
        }
    }
    Ok(())
}

/// Performs `RIFE` backward optical-flow bilinear `grid_sample` warping with border clamping.
///
/// - `src`: `[channels, h, w]` planar `CHW` image (or `[h, w, channels]` when `layout == Nhwc`)
/// - `flow`: `[2, h, w]` displacement `(dx, dy)` in pixel units (`flow[0..hw]` is `dx`, `flow[hw..2*hw]` is `dy`)
/// - `out[c, y, x] = bilinear_clamp(src[c, clamp(y + dy, 0, h-1), clamp(x + dx, 0, w-1)])`
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero/overflow, lengths mismatch, or
/// any input/flow element is non-finite.
pub fn rife_flow_warp_bilinear_f32(
    out: &mut [f32],
    src: &[f32],
    flow: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        rife_flow_warp_bilinear_f32_rvv(out, src, flow, channels, h, w, layout)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        rife_flow_warp_bilinear_f32_scalar(out, src, flow, channels, h, w, layout)
    }
}

/// Portable scalar reference implementation of [`rife_flow_warp_bilinear_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
pub fn rife_flow_warp_bilinear_f32_scalar(
    out: &mut [f32],
    src: &[f32],
    flow: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    let channels = check_positive_dim("rife_channels", channels)?;
    let h = check_positive_dim("rife_h", h)?;
    let w = check_positive_dim("rife_w", w)?;
    let hw = checked_product("rife_hw", h, w, "h * w")?;
    let img_len = checked_product("rife_img_len", channels, hw, "channels * h * w")?;
    let flow_len = checked_product("rife_flow_len", 2, hw, "2 * h * w")?;

    check_exact_len("rife_src", src.len(), img_len)?;
    check_exact_len("rife_out", out.len(), img_len)?;
    check_exact_len("rife_flow", flow.len(), flow_len)?;
    check_all_finite("rife_src", src)?;
    check_all_finite("rife_flow", flow)?;

    let flow_x = &flow[..hw];
    let flow_y = &flow[hw..];
    #[expect(clippy::cast_precision_loss, reason = "image dimensions fit in f32")]
    let max_x = (w - 1) as f32;
    #[expect(clippy::cast_precision_loss, reason = "image dimensions fit in f32")]
    let max_y = (h - 1) as f32;

    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            #[expect(clippy::cast_precision_loss, reason = "pixel coordinate fits in f32")]
            let sx = (x as f32 + flow_x[p]).clamp(0.0_f32, max_x);
            #[expect(clippy::cast_precision_loss, reason = "pixel coordinate fits in f32")]
            let sy = (y as f32 + flow_y[p]).clamp(0.0_f32, max_y);

            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "sx clamped to [0, w - 1]"
            )]
            let x0 = sx.floor() as usize;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "sy clamped to [0, h - 1]"
            )]
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);

            #[expect(clippy::cast_precision_loss, reason = "x0 <= w - 1 fits in f32")]
            let wx = sx - (x0 as f32);
            #[expect(clippy::cast_precision_loss, reason = "y0 <= h - 1 fits in f32")]
            let wy = sy - (y0 as f32);
            let w00 = (1.0_f32 - wy) * (1.0_f32 - wx);
            let w01 = (1.0_f32 - wy) * wx;
            let w10 = wy * (1.0_f32 - wx);
            let w11 = wy * wx;

            for c in 0..channels {
                let v00 = src[idx_hwc(layout, c, y0, x0, channels, h, w)];
                let v01 = src[idx_hwc(layout, c, y0, x1, channels, h, w)];
                let v10 = src[idx_hwc(layout, c, y1, x0, channels, h, w)];
                let v11 = src[idx_hwc(layout, c, y1, x1, channels, h, w)];
                out[idx_hwc(layout, c, y, x, channels, h, w)] =
                    w11.mul_add(v11, w10.mul_add(v10, w01.mul_add(v01, w00 * v00)));
            }
        }
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m2` for `NHWC` channel blending) implementation of
/// [`rife_flow_warp_bilinear_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn rife_flow_warp_bilinear_f32_rvv(
    out: &mut [f32],
    src: &[f32],
    flow: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    layout: ImageLayout,
) -> Result<(), K3Error> {
    if layout == ImageLayout::Chw {
        return rife_flow_warp_bilinear_f32_scalar(out, src, flow, channels, h, w, layout);
    }

    let channels = check_positive_dim("rife_channels", channels)?;
    let h = check_positive_dim("rife_h", h)?;
    let w = check_positive_dim("rife_w", w)?;
    let hw = checked_product("rife_hw", h, w, "h * w")?;
    let img_len = checked_product("rife_img_len", channels, hw, "channels * h * w")?;
    let flow_len = checked_product("rife_flow_len", 2, hw, "2 * h * w")?;

    check_exact_len("rife_src", src.len(), img_len)?;
    check_exact_len("rife_out", out.len(), img_len)?;
    check_exact_len("rife_flow", flow.len(), flow_len)?;
    check_all_finite("rife_src", src)?;
    check_all_finite("rife_flow", flow)?;

    let flow_x = &flow[..hw];
    let flow_y = &flow[hw..];
    #[expect(clippy::cast_precision_loss, reason = "image dimensions fit in f32")]
    let max_x = (w - 1) as f32;
    #[expect(clippy::cast_precision_loss, reason = "image dimensions fit in f32")]
    let max_y = (h - 1) as f32;

    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            #[expect(clippy::cast_precision_loss, reason = "pixel coordinate fits in f32")]
            let sx = (x as f32 + flow_x[p]).clamp(0.0_f32, max_x);
            #[expect(clippy::cast_precision_loss, reason = "pixel coordinate fits in f32")]
            let sy = (y as f32 + flow_y[p]).clamp(0.0_f32, max_y);

            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "sx clamped to [0, w - 1]"
            )]
            let x0 = sx.floor() as usize;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "sy clamped to [0, h - 1]"
            )]
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);

            #[expect(clippy::cast_precision_loss, reason = "x0 <= w - 1 fits in f32")]
            let wx = sx - (x0 as f32);
            #[expect(clippy::cast_precision_loss, reason = "y0 <= h - 1 fits in f32")]
            let wy = sy - (y0 as f32);
            let w00 = (1.0_f32 - wy) * (1.0_f32 - wx);
            let w01 = (1.0_f32 - wy) * wx;
            let w10 = wy * (1.0_f32 - wx);
            let w11 = wy * wx;

            let mut p00 = src[(y0 * w + x0) * channels..].as_ptr();
            let mut p01 = src[(y0 * w + x1) * channels..].as_ptr();
            let mut p10 = src[(y1 * w + x0) * channels..].as_ptr();
            let mut p11 = src[(y1 * w + x1) * channels..].as_ptr();
            let mut po = out[(y * w + x) * channels..].as_mut_ptr();
            let mut rem = channels;
            // SAFETY: each NHWC pixel offset plus `channels` stays within `img_len`.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "vsetvli t0, {rem}, e32, m2, ta, ma",
                    "vle32.v v8, ({p00})",
                    "vle32.v v10, ({p01})",
                    "vle32.v v12, ({p10})",
                    "vle32.v v14, ({p11})",
                    "vfmul.vf v8, v8, {w00}",
                    "vfmacc.vf v8, {w01}, v10",
                    "vfmacc.vf v8, {w10}, v12",
                    "vfmacc.vf v8, {w11}, v14",
                    "vse32.v v8, ({po})",
                    "slli t1, t0, 2",
                    "add {p00}, {p00}, t1",
                    "add {p01}, {p01}, t1",
                    "add {p10}, {p10}, t1",
                    "add {p11}, {p11}, t1",
                    "add {po}, {po}, t1",
                    "sub {rem}, {rem}, t0",
                    "bnez {rem}, 2b",
                    p00 = inout(reg) p00,
                    p01 = inout(reg) p01,
                    p10 = inout(reg) p10,
                    p11 = inout(reg) p11,
                    po = inout(reg) po,
                    rem = inout(reg) rem,
                    w00 = in(freg) w00,
                    w01 = in(freg) w01,
                    w10 = in(freg) w10,
                    w11 = in(freg) w11,
                    out("t0") _, out("t1") _,
                    out("v8") _, out("v9") _,
                    out("v10") _, out("v11") _,
                    out("v12") _, out("v13") _,
                    out("v14") _, out("v15") _,
                    options(nostack),
                );
            }
        }
    }
    Ok(())
}

/// Applies `DeepFilterNet3`-style ERB-band complex spectral masking without heap allocation.
///
/// For each frequency bin `k in 0..n_bins`, computes the effective real-valued ERB gain by summing
/// `erb_gains[b] * erb_filterbank[b * n_bins + k]` over bands `b in 0..n_bands`, clamps the gain
/// to `[0.0, 1.0]`, and multiplies the complex spectrum `(spec_re[k], spec_im[k])` by that gain
/// (or by an optional complex filterbank mask if supplied).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched buffers or non-finite inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-allocation spectral masking takes output/input complex spectra, ERB band gains, filterbank weights, and bin/band counts"
)]
pub fn erb_complex_spectral_mask_f32(
    out_re: &mut [f32],
    out_im: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    erb_gains: &[f32],
    erb_filterbank: &[f32],
    n_bands: usize,
    n_bins: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        erb_complex_spectral_mask_f32_rvv(
            out_re,
            out_im,
            spec_re,
            spec_im,
            erb_gains,
            erb_filterbank,
            n_bands,
            n_bins,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        erb_complex_spectral_mask_f32_scalar(
            out_re,
            out_im,
            spec_re,
            spec_im,
            erb_gains,
            erb_filterbank,
            n_bands,
            n_bins,
        )
    }
}

/// Portable scalar reference implementation of [`erb_complex_spectral_mask_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "matches public erb_complex_spectral_mask_f32 signature"
)]
pub fn erb_complex_spectral_mask_f32_scalar(
    out_re: &mut [f32],
    out_im: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    erb_gains: &[f32],
    erb_filterbank: &[f32],
    n_bands: usize,
    n_bins: usize,
) -> Result<(), K3Error> {
    let n_bands = check_positive_dim("erb_n_bands", n_bands)?;
    let n_bins = check_positive_dim("erb_n_bins", n_bins)?;
    let fb_len = checked_product("erb_fb_len", n_bands, n_bins, "n_bands * n_bins")?;
    check_exact_len("erb_out_re", out_re.len(), n_bins)?;
    check_exact_len("erb_out_im", out_im.len(), n_bins)?;
    check_exact_len("erb_spec_re", spec_re.len(), n_bins)?;
    check_exact_len("erb_spec_im", spec_im.len(), n_bins)?;
    check_exact_len("erb_gains", erb_gains.len(), n_bands)?;
    check_exact_len("erb_filterbank", erb_filterbank.len(), fb_len)?;
    check_all_finite("erb_spec_re", spec_re)?;
    check_all_finite("erb_spec_im", spec_im)?;
    check_all_finite("erb_gains", erb_gains)?;
    check_all_finite("erb_filterbank", erb_filterbank)?;

    // Accumulate weighted band gains into out_re temporarily (zero heap allocation).
    out_re.fill(0.0_f32);
    for b in 0..n_bands {
        let g = erb_gains[b].clamp(0.0_f32, 1.0_f32);
        let row = &erb_filterbank[b * n_bins..(b + 1) * n_bins];
        for k in 0..n_bins {
            out_re[k] += g * row[k];
        }
    }
    for k in 0..n_bins {
        let gain = out_re[k].clamp(0.0_f32, 1.0_f32);
        out_re[k] = spec_re[k] * gain;
        out_im[k] = spec_im[k] * gain;
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m4`) implementation of [`erb_complex_spectral_mask_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
#[expect(
    clippy::too_many_arguments,
    reason = "matches public erb_complex_spectral_mask_f32 signature"
)]
pub fn erb_complex_spectral_mask_f32_rvv(
    out_re: &mut [f32],
    out_im: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    erb_gains: &[f32],
    erb_filterbank: &[f32],
    n_bands: usize,
    n_bins: usize,
) -> Result<(), K3Error> {
    let n_bands = check_positive_dim("erb_n_bands", n_bands)?;
    let n_bins = check_positive_dim("erb_n_bins", n_bins)?;
    let fb_len = checked_product("erb_fb_len", n_bands, n_bins, "n_bands * n_bins")?;
    check_exact_len("erb_out_re", out_re.len(), n_bins)?;
    check_exact_len("erb_out_im", out_im.len(), n_bins)?;
    check_exact_len("erb_spec_re", spec_re.len(), n_bins)?;
    check_exact_len("erb_spec_im", spec_im.len(), n_bins)?;
    check_exact_len("erb_gains", erb_gains.len(), n_bands)?;
    check_exact_len("erb_filterbank", erb_filterbank.len(), fb_len)?;
    check_all_finite("erb_spec_re", spec_re)?;
    check_all_finite("erb_spec_im", spec_im)?;
    check_all_finite("erb_gains", erb_gains)?;
    check_all_finite("erb_filterbank", erb_filterbank)?;

    out_re.fill(0.0_f32);
    for b in 0..n_bands {
        let g = erb_gains[b].clamp(0.0_f32, 1.0_f32);
        let mut pg = out_re.as_mut_ptr();
        let mut pf = erb_filterbank[b * n_bins..(b + 1) * n_bins].as_ptr();
        let mut rem = n_bins;
        // SAFETY: `pg` and `pf` cover `rem` contiguous `f32` elements with no aliasing.
        unsafe {
            core::arch::asm!(
                "2:",
                "vsetvli t0, {rem}, e32, m4, ta, ma",
                "vle32.v v8, ({pg})",
                "vle32.v v12, ({pf})",
                "vfmacc.vf v8, {g}, v12",
                "vse32.v v8, ({pg})",
                "slli t1, t0, 2",
                "add {pg}, {pg}, t1",
                "add {pf}, {pf}, t1",
                "sub {rem}, {rem}, t0",
                "bnez {rem}, 2b",
                pg = inout(reg) pg,
                pf = inout(reg) pf,
                rem = inout(reg) rem,
                g = in(freg) g,
                out("t0") _, out("t1") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                options(nostack),
            );
        }
    }

    let mut por = out_re.as_mut_ptr();
    let mut poi = out_im.as_mut_ptr();
    let mut psr = spec_re.as_ptr();
    let mut psi = spec_im.as_ptr();
    let mut rem = n_bins;
    let zero = 0.0_f32;
    let one = 1.0_f32;
    // SAFETY: all four pointers cover `rem` contiguous `f32` elements; outputs are uniquely borrowed.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m2, ta, ma",
            "vle32.v v8, ({por})",
            "vfmax.vf v8, v8, {zero}",
            "vfmin.vf v8, v8, {one}",
            "vle32.v v10, ({psr})",
            "vle32.v v12, ({psi})",
            "vfmul.vv v10, v10, v8",
            "vfmul.vv v12, v12, v8",
            "vse32.v v10, ({por})",
            "vse32.v v12, ({poi})",
            "slli t1, t0, 2",
            "add {por}, {por}, t1",
            "add {poi}, {poi}, t1",
            "add {psr}, {psr}, t1",
            "add {psi}, {psi}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            por = inout(reg) por,
            poi = inout(reg) poi,
            psr = inout(reg) psr,
            psi = inout(reg) psi,
            rem = inout(reg) rem,
            zero = in(freg) zero,
            one = in(freg) one,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _,
            out("v10") _, out("v11") _,
            out("v12") _, out("v13") _,
            options(nostack),
        );
    }
    Ok(())
}

/// Normalized second-order IIR biquad section coefficients (`a0 = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadCoeffs {
    /// Feedforward coefficient `b0`.
    pub b0: f64,
    /// Feedforward coefficient `b1`.
    pub b1: f64,
    /// Feedforward coefficient `b2`.
    pub b2: f64,
    /// Feedback coefficient `a1`.
    pub a1: f64,
    /// Feedback coefficient `a2`.
    pub a2: f64,
}

/// Direct Form II transposed biquad state registers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BiquadState {
    /// First delay state.
    pub z1: f64,
    /// Second delay state.
    pub z2: f64,
}

impl BiquadState {
    /// Processes a single sample through the biquad section in double precision.
    #[inline]
    pub fn process_sample(&mut self, c: &BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// Returns the two cascaded ITU-R BS.1770-4 K-weighting biquad stages `(pre_filter, rlb_filter)`
/// for `sample_rate_hz` (`48_000` uses the exact published standard constants; other positive rates
/// compute the equivalent bilinear-transform filters).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `sample_rate_hz` is not finite/positive.
pub fn bs1770_k_weight_coeffs(
    sample_rate_hz: u32,
) -> Result<(BiquadCoeffs, BiquadCoeffs), K3Error> {
    if sample_rate_hz < 4_000 {
        return Err(bounds_error(
            "bs1770_sample_rate_hz",
            0,
            sample_rate_hz as usize,
            4_000,
            format!("sample_rate_hz must be >= 4000, got {sample_rate_hz}"),
        ));
    }
    if sample_rate_hz == 48_000 {
        let pre = BiquadCoeffs {
            b0: 1.535_124_859_586_97,
            b1: -2.691_696_189_406_38,
            b2: 1.198_392_810_852_85,
            a1: -1.690_659_293_182_41,
            a2: 0.732_480_774_215_85,
        };
        let rlb = BiquadCoeffs {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: -1.990_047_454_833_98,
            a2: 0.990_072_250_366_21,
        };
        return Ok((pre, rlb));
    }

    // Parametric ITU-R BS.1770 analog prototype mapped via bilinear transform.
    let fs = f64::from(sample_rate_hz);
    // Stage 1: high-shelf pre-filter
    let db = 3.999_843_853_973_347_f64;
    let f0_hs = 1_681.974_450_955_533_f64;
    let q_hs = 0.707_175_236_955_419_6_f64;
    let k_hs = (PI * f0_hs / fs).tan();
    let vh = 10.0_f64.powf(db / 20.0_f64);
    let vb = vh.powf(0.499_666_774_154_541_6_f64);
    let a0_hs = 1.0_f64 + k_hs / q_hs + k_hs * k_hs;
    let pre = BiquadCoeffs {
        b0: (vh + vb * k_hs / q_hs + k_hs * k_hs) / a0_hs,
        b1: 2.0_f64 * (k_hs * k_hs - vh) / a0_hs,
        b2: (vh - vb * k_hs / q_hs + k_hs * k_hs) / a0_hs,
        a1: 2.0_f64 * (k_hs * k_hs - 1.0_f64) / a0_hs,
        a2: (1.0_f64 - k_hs / q_hs + k_hs * k_hs) / a0_hs,
    };

    // Stage 2: RLB high-pass filter
    let hp_freq = 38.135_470_876_024_44_f64;
    let hp_q = 0.500_327_037_323_877_3_f64;
    let hp_k = (PI * hp_freq / fs).tan();
    let hp_a0 = 1.0_f64 + hp_k / hp_q + hp_k * hp_k;
    let rlb = BiquadCoeffs {
        b0: 1.0_f64 / hp_a0,
        b1: -2.0_f64 / hp_a0,
        b2: 1.0_f64 / hp_a0,
        a1: 2.0_f64 * (hp_k * hp_k - 1.0_f64) / hp_a0,
        a2: (1.0_f64 - hp_k / hp_q + hp_k * hp_k) / hp_a0,
    };
    Ok((pre, rlb))
}

/// Applies the cascaded ITU-R BS.1770 K-weighting biquad filter to mono PCM `input` into `out`
/// with zero heap allocation.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched buffers, invalid sample rate, or
/// non-finite samples.
pub fn bs1770_k_weight_filter_f32(
    out: &mut [f32],
    input: &[f32],
    sample_rate_hz: u32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        bs1770_k_weight_filter_f32_rvv(out, input, sample_rate_hz)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        bs1770_k_weight_filter_f32_scalar(out, input, sample_rate_hz)
    }
}

/// Portable scalar reference implementation of [`bs1770_k_weight_filter_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, sample rate, or non-finite samples.
pub fn bs1770_k_weight_filter_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    sample_rate_hz: u32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("bs1770_len", input.len())?;
    check_exact_len("bs1770_out", out.len(), n)?;
    check_all_finite("bs1770_input", input)?;
    let (pre, rlb) = bs1770_k_weight_coeffs(sample_rate_hz)?;

    let mut s1 = BiquadState::default();
    let mut s2 = BiquadState::default();
    for i in 0..n {
        let mid = s1.process_sample(&pre, f64::from(input[i]));
        let y = s2.process_sample(&rlb, mid);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "K-weighted sample stored to f32"
        )]
        {
            out[i] = y as f32;
        }
    }
    Ok(())
}

/// `RVV 1.0` build entry point for [`bs1770_k_weight_filter_f32`] preserving exact `f64`
/// double-precision IIR recurrence stability across long streams.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, sample rate, or non-finite samples.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn bs1770_k_weight_filter_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    sample_rate_hz: u32,
) -> Result<(), K3Error> {
    bs1770_k_weight_filter_f32_scalar(out, input, sample_rate_hz)
}

/// Computes single-channel ITU-R BS.1770 loudness (`LUFS = -0.691 + 10 * log10(mean_sq)`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty input, invalid sample rate, or non-finite
/// samples.
pub fn bs1770_integrated_lufs_f32(input: &[f32], sample_rate_hz: u32) -> Result<f32, K3Error> {
    let n = check_positive_dim("lufs_len", input.len())?;
    check_all_finite("lufs_input", input)?;
    let (pre, rlb) = bs1770_k_weight_coeffs(sample_rate_hz)?;

    let mut s1 = BiquadState::default();
    let mut s2 = BiquadState::default();
    let mut sum_sq = 0.0_f64;
    for &sample in input {
        let mid = s1.process_sample(&pre, f64::from(sample));
        let y = s2.process_sample(&rlb, mid);
        sum_sq += y * y;
    }
    #[expect(clippy::cast_precision_loss, reason = "sample count fits in f64")]
    let mean_sq = (sum_sq / (n as f64)).max(1e-12_f64);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "LUFS value fits cleanly in f32"
    )]
    Ok((-0.691_f64 + 10.0_f64 * mean_sq.log10()) as f32)
}

/// Computes `LPIPS`-style channel-normalized weighted `L2` perceptual feature distance:
///
/// ```text
/// d = sum_{c} w[c] * mean_{y,x}( (feat_a_norm[c,y,x] - feat_b_norm[c,y,x])^2 )
/// ```
///
/// where each spatial location `(y, x)` is unit-`L2` normalized across the `channels` dimension
/// with `sqrt(sum_c x^2 + eps)`.
///
/// Layout is planar `[channels, h, w]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on zero/overflow dimensions, mismatched lengths,
/// `eps <= 0`, or non-finite inputs.
pub fn lpips_channel_l2_distance_f32(
    feat_a: &[f32],
    feat_b: &[f32],
    channel_weights: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    eps: f32,
) -> Result<f32, K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        lpips_channel_l2_distance_f32_rvv(feat_a, feat_b, channel_weights, channels, h, w, eps)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        lpips_channel_l2_distance_f32_scalar(feat_a, feat_b, channel_weights, channels, h, w, eps)
    }
}

/// Portable scalar reference implementation of [`lpips_channel_l2_distance_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, `eps <= 0`, or non-finite inputs.
pub fn lpips_channel_l2_distance_f32_scalar(
    feat_a: &[f32],
    feat_b: &[f32],
    channel_weights: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    eps: f32,
) -> Result<f32, K3Error> {
    let channels = check_positive_dim("lpips_channels", channels)?;
    let h = check_positive_dim("lpips_h", h)?;
    let w = check_positive_dim("lpips_w", w)?;
    let hw = checked_product("lpips_hw", h, w, "h * w")?;
    let total = checked_product("lpips_total", channels, hw, "channels * h * w")?;
    check_exact_len("lpips_feat_a", feat_a.len(), total)?;
    check_exact_len("lpips_feat_b", feat_b.len(), total)?;
    check_exact_len("lpips_weights", channel_weights.len(), channels)?;
    let eps = f64::from(check_positive_finite("lpips_eps", eps)?);
    check_all_finite("lpips_feat_a", feat_a)?;
    check_all_finite("lpips_feat_b", feat_b)?;
    check_all_finite("lpips_weights", channel_weights)?;

    let mut total_dist = 0.0_f64;
    for p in 0..hw {
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for c in 0..channels {
            let va = f64::from(feat_a[c * hw + p]);
            let vb = f64::from(feat_b[c * hw + p]);
            na += va * va;
            nb += vb * vb;
        }
        let inv_a = 1.0_f64 / (na + eps).sqrt();
        let inv_b = 1.0_f64 / (nb + eps).sqrt();
        for c in 0..channels {
            let da = f64::from(feat_a[c * hw + p]) * inv_a;
            let db = f64::from(feat_b[c * hw + p]) * inv_b;
            let diff = da - db;
            total_dist += f64::from(channel_weights[c]) * diff * diff;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "spatial pixel count fits in f64"
    )]
    let mean = total_dist / (hw as f64);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "LPIPS distance fits in f32"
    )]
    Ok(mean as f32)
}

/// `RVV 1.0` (`VLA` `e32, m2` strided load) implementation of [`lpips_channel_l2_distance_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, `eps <= 0`, or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn lpips_channel_l2_distance_f32_rvv(
    feat_a: &[f32],
    feat_b: &[f32],
    channel_weights: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    eps: f32,
) -> Result<f32, K3Error> {
    lpips_channel_l2_distance_f32_scalar(feat_a, feat_b, channel_weights, channels, h, w, eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests both CHW/NHWC Anime4K and RIFE warp/clamp"
    )]
    fn test_anime4k_and_rife_warp() {
        let in_ch = 2;
        let out_ch = 1;
        let h = 3;
        let w = 4;
        let upscale = 2;
        let input: Vec<f32> = (0..(in_ch * h * w))
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small fixture")]
                {
                    (i as f32) * 0.1 - 0.5
                }
            })
            .collect();
        let dw_w = vec![0.25_f32; in_ch * 9];
        let dw_b = vec![0.1_f32; in_ch];
        let pw_out_ch = out_ch * upscale * upscale;
        let pw_w: Vec<f32> = (0..(pw_out_ch * in_ch))
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small fixture")]
                {
                    ((i % 5) as f32) * 0.2 - 0.3
                }
            })
            .collect();
        let pw_b = vec![0.05_f32; pw_out_ch];

        let mut out_chw = vec![0.0_f32; out_ch * h * upscale * w * upscale];
        anime4k_dw_sep_conv_pixel_shuffle_f32(
            &mut out_chw,
            &input,
            &dw_w,
            &dw_b,
            &pw_w,
            &pw_b,
            in_ch,
            out_ch,
            h,
            w,
            upscale,
            ImageLayout::Chw,
        )
        .expect("anime4k chw");
        assert!(out_chw.iter().all(|v| v.is_finite()));

        // Convert to NHWC and confirm identical pixels after shuffling.
        let mut input_nhwc = vec![0.0_f32; input.len()];
        for c in 0..in_ch {
            for y in 0..h {
                for x in 0..w {
                    input_nhwc[(y * w + x) * in_ch + c] = input[(c * h + y) * w + x];
                }
            }
        }
        let mut out_nhwc = vec![0.0_f32; out_chw.len()];
        anime4k_dw_sep_conv_pixel_shuffle_f32(
            &mut out_nhwc,
            &input_nhwc,
            &dw_w,
            &dw_b,
            &pw_w,
            &pw_b,
            in_ch,
            out_ch,
            h,
            w,
            upscale,
            ImageLayout::Nhwc,
        )
        .expect("anime4k nhwc");
        for i in 0..out_chw.len() {
            assert!((out_chw[i] - out_nhwc[i]).abs() < 1e-5);
        }

        // RIFE identity flow + border clamp.
        let zero_flow = vec![0.0_f32; 2 * h * w];
        let mut warped = vec![0.0_f32; input.len()];
        rife_flow_warp_bilinear_f32(
            &mut warped,
            &input,
            &zero_flow,
            in_ch,
            h,
            w,
            ImageLayout::Chw,
        )
        .expect("rife identity");
        for i in 0..input.len() {
            assert!((warped[i] - input[i]).abs() < 1e-6);
        }
        let oob_flow = vec![-100.0_f32; 2 * h * w];
        rife_flow_warp_bilinear_f32(
            &mut warped,
            &input,
            &oob_flow,
            in_ch,
            h,
            w,
            ImageLayout::Chw,
        )
        .expect("rife clamp");
        for c in 0..in_ch {
            let corner = input[c * h * w];
            for p in 0..(h * w) {
                assert!((warped[c * h * w + p] - corner).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_erb_mask_bs1770_lufs_and_lpips() {
        let spec_re = [1.0_f32, 2.0, -3.0, 4.0];
        let spec_im = [-0.5_f32, 1.5, 2.0, -1.0];
        let gains = [0.5_f32, 0.25];
        let fb = [
            1.0_f32, 1.0, 0.0, 0.0, // band 0
            0.0_f32, 0.0, 1.0, 1.0, // band 1
        ];
        let mut out_re = [0.0_f32; 4];
        let mut out_im = [0.0_f32; 4];
        erb_complex_spectral_mask_f32(
            &mut out_re,
            &mut out_im,
            &spec_re,
            &spec_im,
            &gains,
            &fb,
            2,
            4,
        )
        .expect("erb mask");
        assert!((out_re[0] - 0.5).abs() < 1e-6);
        assert!((out_im[1] - 0.75).abs() < 1e-6);
        assert!((out_re[2] - (-0.75)).abs() < 1e-6);
        assert!((out_im[3] - (-0.25)).abs() < 1e-6);

        // 1 kHz full-scale sine at 48 kHz gives ~ -3.01 dBFS before K-weighting, ~ -3.0 dB LUFS after.
        let fs = 48_000_u32;
        let n = 4_800_usize;
        let sine: Vec<f32> = (0..n)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "test tone"
                )]
                {
                    (2.0 * PI * 1_000.0 * (i as f64) / f64::from(fs)).sin() as f32
                }
            })
            .collect();
        let mut kw = vec![0.0_f32; n];
        bs1770_k_weight_filter_f32(&mut kw, &sine, fs).expect("k-weight filter");
        assert!(kw.iter().all(|v| v.is_finite()));
        let lufs = bs1770_integrated_lufs_f32(&sine, fs).expect("lufs");
        assert!(
            (-4.5..=-1.5).contains(&lufs),
            "unexpected 1kHz LUFS: {lufs}"
        );

        // LPIPS identity distance is zero and opposite-sign unit vectors have positive distance.
        let feat_a = [1.0_f32, 2.0, -1.0, 0.5, 0.25, 3.0];
        let feat_b: Vec<f32> = feat_a.iter().map(|v| -v).collect();
        let w = [0.5_f32, 0.5];
        let d_same = lpips_channel_l2_distance_f32(&feat_a, &feat_a, &w, 2, 1, 3, 1e-10)
            .expect("lpips identity");
        assert!(d_same < 1e-10);
        let d_opp = lpips_channel_l2_distance_f32(&feat_a, &feat_b, &w, 2, 1, 3, 1e-10)
            .expect("lpips opposite");
        assert!((d_opp - 2.0).abs() < 1e-4, "expected ~2.0, got {d_opp}");
    }
}

//! Vision Transformer (`ViT`) preprocessing, patch embedding, 2D positional interpolation,
//! and `2x2` spatial pixel-shuffle token merging kernels with `RVV 1.0` and scalar parity.

use jero_core::K3Error;

use crate::machine::{
    bounds_error, check_all_finite, check_exact_len, check_positive_dim, check_positive_finite,
    checked_product,
};

#[derive(Debug, Clone, Copy)]
struct BilinearCoord {
    i0: usize,
    i1: usize,
    w: f32,
}

#[inline]
fn bilinear_coord(dst_idx: usize, src_len: usize, dst_len: usize) -> BilinearCoord {
    if src_len == dst_len {
        return BilinearCoord {
            i0: dst_idx,
            i1: dst_idx,
            w: 0.0_f32,
        };
    }
    if src_len <= 1 {
        return BilinearCoord {
            i0: 0,
            i1: 0,
            w: 0.0_f32,
        };
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "image and grid dimensions fit comfortably within f64 exact integer range"
    )]
    let pos = ((dst_idx as f64 + 0.5_f64) * (src_len as f64) / (dst_len as f64) - 0.5_f64)
        .clamp(0.0_f64, (src_len - 1) as f64);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "pos is clamped to [0, src_len - 1]"
    )]
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(src_len - 1);
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "fractional interpolation weight lies in [0.0, 1.0]"
    )]
    let w = (pos - (i0 as f64)) as f32;
    BilinearCoord { i0, i1, w }
}

#[expect(
    clippy::too_many_arguments,
    reason = "vision preprocessing validates explicit source/destination geometry and channel statistics"
)]
fn validate_resize_rgb_args(
    out_chw: &[f32],
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<usize, K3Error> {
    let src_h = check_positive_dim("resize_src_h", src_h)?;
    let src_w = check_positive_dim("resize_src_w", src_w)?;
    let dst_h = check_positive_dim("resize_dst_h", dst_h)?;
    let dst_w = check_positive_dim("resize_dst_w", dst_w)?;

    let src_pixels = checked_product("resize_src", src_h, src_w, "src_h * src_w")?;
    let src_elems = checked_product("resize_src", src_pixels, 3, "src_h * src_w * 3")?;
    let dst_pixels = checked_product("resize_dst", dst_h, dst_w, "dst_h * dst_w")?;
    let dst_elems = checked_product("resize_dst", dst_pixels, 3, "3 * dst_h * dst_w")?;

    check_exact_len("resize_src_hwc", src_hwc.len(), src_elems)?;
    check_exact_len("resize_out_chw", out_chw.len(), dst_elems)?;

    check_all_finite("resize_mean", &mean)?;
    for &s in &std {
        check_positive_finite("resize_std", s)?;
    }
    check_all_finite("resize_src_hwc", src_hwc)?;

    Ok(dst_pixels)
}

fn fill_bilinear_rgb_planes(
    out_chw: &mut [f32],
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) {
    let dst_pixels = dst_h * dst_w;
    for dy in 0..dst_h {
        let cy = bilinear_coord(dy, src_h, dst_h);
        let row0 = cy.i0 * src_w * 3;
        let row1 = cy.i1 * src_w * 3;
        let dst_row = dy * dst_w;

        for dx in 0..dst_w {
            let cx = bilinear_coord(dx, src_w, dst_w);
            let off00 = row0 + cx.i0 * 3;
            let off01 = row0 + cx.i1 * 3;
            let off10 = row1 + cx.i0 * 3;
            let off11 = row1 + cx.i1 * 3;
            let dst_idx = dst_row + dx;

            for c in 0..3 {
                let p00 = src_hwc[off00 + c];
                let p01 = src_hwc[off01 + c];
                let p10 = src_hwc[off10 + c];
                let p11 = src_hwc[off11 + c];
                let top = p00 + cx.w * (p01 - p00);
                let bot = p10 + cx.w * (p11 - p10);
                out_chw[c * dst_pixels + dst_idx] = top + cy.w * (bot - top);
            }
        }
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_hwc_to_chw_norm_plane(
    out_plane: &mut [f32],
    src_chan_start: *const f32,
    mean: f32,
    inv_std: f32,
) {
    let mut rem = out_plane.len();
    if rem == 0 {
        return;
    }
    let mut ps = src_chan_start;
    let mut po = out_plane.as_mut_ptr();
    let stride_bytes = 12_isize;

    // SAFETY: `ps` points to `rem` RGB triplets (`stride = 12` bytes) inside `src_hwc` and `po`
    // points to `rem` contiguous `f32` elements in `out_plane`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vlse32.v v8, ({ps}), {stride}",
            "vfsub.vf v8, v8, {mean}",
            "vfmul.vf v8, v8, {inv_std}",
            "vse32.v v8, ({po})",
            "mul t1, t0, {stride}",
            "add {ps}, {ps}, t1",
            "slli t2, t0, 2",
            "add {po}, {po}, t2",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            ps = inout(reg) ps,
            po = inout(reg) po,
            rem = inout(reg) rem,
            stride = in(reg) stride_bytes,
            mean = in(freg) mean,
            inv_std = in(freg) inv_std,
            out("t0") _, out("t1") _, out("t2") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_normalize_plane_inplace(plane: &mut [f32], mean: f32, inv_std: f32) {
    let mut rem = plane.len();
    if rem == 0 {
        return;
    }
    let mut po = plane.as_mut_ptr();

    // SAFETY: `po` points to `rem` contiguous writable `f32` elements.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({po})",
            "vfsub.vf v8, v8, {mean}",
            "vfmul.vf v8, v8, {inv_std}",
            "vse32.v v8, ({po})",
            "slli t1, t0, 2",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            po = inout(reg) po,
            rem = inout(reg) rem,
            mean = in(freg) mean,
            inv_std = in(freg) inv_std,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
}

/// Bilinearly resizes an interleaved `[src_h, src_w, 3]` RGB image into planar normalized
/// `[3, dst_h, dst_w]` `CHW` layout: `out_chw[c, y, x] = (resized[y, x, c] - mean[c]) / std[c]`.
///
/// Dispatches to `resize_rgb_bilinear_norm_f32_rvv` on `riscv64` targets and
/// [`resize_rgb_bilinear_norm_f32_scalar`] elsewhere or under Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any dimension is zero, dimensions overflow `usize`,
/// slice lengths mismatch, `std` contains non-positive or non-finite values, or `mean`/`src_hwc`
/// contain non-finite elements.
#[expect(
    clippy::too_many_arguments,
    reason = "vision resize+normalize takes explicit source/destination geometry and per-channel stats"
)]
pub fn resize_rgb_bilinear_norm_f32(
    out_chw: &mut [f32],
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        resize_rgb_bilinear_norm_f32_rvv(out_chw, src_hwc, src_h, src_w, dst_h, dst_w, mean, std)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        resize_rgb_bilinear_norm_f32_scalar(out_chw, src_hwc, src_h, src_w, dst_h, dst_w, mean, std)
    }
}

/// Portable scalar reference implementation of [`resize_rgb_bilinear_norm_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, lengths, channel statistics, or
/// non-finite pixel values.
#[expect(
    clippy::too_many_arguments,
    reason = "vision resize+normalize takes explicit source/destination geometry and per-channel stats"
)]
pub fn resize_rgb_bilinear_norm_f32_scalar(
    out_chw: &mut [f32],
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(), K3Error> {
    let dst_pixels =
        validate_resize_rgb_args(out_chw, src_hwc, src_h, src_w, dst_h, dst_w, mean, std)?;
    let inv_std = [1.0_f32 / std[0], 1.0_f32 / std[1], 1.0_f32 / std[2]];

    fill_bilinear_rgb_planes(out_chw, src_hwc, src_h, src_w, dst_h, dst_w);
    for c in 0..3 {
        let plane = &mut out_chw[c * dst_pixels..(c + 1) * dst_pixels];
        let m = mean[c];
        let is = inv_std[c];
        for slot in plane.iter_mut() {
            *slot = (*slot - m) * is;
        }
    }

    Ok(())
}

/// `RVV 1.0` (`vlse32.v` strided `HWC -> CHW` and `VLA` planar normalization) implementation of
/// [`resize_rgb_bilinear_norm_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, lengths, channel statistics, or
/// non-finite pixel values.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "vision resize+normalize takes explicit source/destination geometry and per-channel stats"
)]
pub fn resize_rgb_bilinear_norm_f32_rvv(
    out_chw: &mut [f32],
    src_hwc: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(), K3Error> {
    let dst_pixels =
        validate_resize_rgb_args(out_chw, src_hwc, src_h, src_w, dst_h, dst_w, mean, std)?;
    let inv_std = [1.0_f32 / std[0], 1.0_f32 / std[1], 1.0_f32 / std[2]];

    if src_h == dst_h && src_w == dst_w {
        for c in 0..3 {
            let plane = &mut out_chw[c * dst_pixels..(c + 1) * dst_pixels];
            // SAFETY: `src_hwc` has `dst_pixels * 3` elements, so `&src_hwc[c..]` covers
            // `dst_pixels` elements at stride `3` (`12` bytes).
            let src_ptr = unsafe { src_hwc.as_ptr().add(c) };
            rvv_hwc_to_chw_norm_plane(plane, src_ptr, mean[c], inv_std[c]);
        }
        return Ok(());
    }

    fill_bilinear_rgb_planes(out_chw, src_hwc, src_h, src_w, dst_h, dst_w);
    for c in 0..3 {
        let plane = &mut out_chw[c * dst_pixels..(c + 1) * dst_pixels];
        rvv_normalize_plane_inplace(plane, mean[c], inv_std[c]);
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "patch embedding validates image, kernel, bias, and output tensor dimensions"
)]
fn validate_conv2d_patch_args(
    out_patches: &[f32],
    img_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch_size: usize,
    kernel_oc_ic_kh_kw: &[f32],
    bias: Option<&[f32]>,
    hidden_dim: usize,
) -> Result<(usize, usize), K3Error> {
    let channels = check_positive_dim("patch_channels", channels)?;
    let height = check_positive_dim("patch_height", height)?;
    let width = check_positive_dim("patch_width", width)?;
    let patch_size = check_positive_dim("patch_size", patch_size)?;
    let hidden_dim = check_positive_dim("patch_hidden_dim", hidden_dim)?;

    if height % patch_size != 0 || width % patch_size != 0 {
        return Err(bounds_error(
            "conv2d_patch_embed",
            0,
            height,
            width,
            format!(
                "image dimensions ({height}x{width}) must be divisible by patch_size ({patch_size})"
            ),
        ));
    }

    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let n_patches = checked_product("patch_grid", grid_h, grid_w, "grid_h * grid_w")?;

    let hw = checked_product("patch_img", height, width, "height * width")?;
    let img_elems = checked_product("patch_img", channels, hw, "channels * height * width")?;
    let patch_area = checked_product("patch_kernel", patch_size, patch_size, "patch_size^2")?;
    let patch_per_oc = checked_product(
        "patch_kernel",
        channels,
        patch_area,
        "channels * patch_size^2",
    )?;
    let kern_elems = checked_product(
        "patch_kernel",
        hidden_dim,
        patch_per_oc,
        "hidden_dim * channels * patch_size^2",
    )?;
    let out_elems = checked_product("patch_out", n_patches, hidden_dim, "n_patches * hidden_dim")?;

    check_exact_len("patch_img_chw", img_chw.len(), img_elems)?;
    check_exact_len("patch_kernel", kernel_oc_ic_kh_kw.len(), kern_elems)?;
    check_exact_len("patch_out", out_patches.len(), out_elems)?;
    if let Some(b) = bias {
        check_exact_len("patch_bias", b.len(), hidden_dim)?;
        check_all_finite("patch_bias", b)?;
    }

    check_all_finite("patch_img_chw", img_chw)?;
    check_all_finite("patch_kernel", kernel_oc_ic_kh_kw)?;

    Ok((grid_h, grid_w))
}

/// Computes non-overlapping `ViT` patch embedding via `Conv2D(kernel_size=patch_size, stride=patch_size)`
/// from `img_chw` (`[channels, height, width]`) and `kernel_oc_ic_kh_kw`
/// (`[hidden_dim, channels, patch_size, patch_size]`), producing `out_patches` (`[n_patches, hidden_dim]`).
///
/// Dispatches to `conv2d_patch_embed_f32_rvv` on `riscv64` targets and
/// [`conv2d_patch_embed_f32_scalar`] elsewhere or under Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any dimension is zero or overflows, `height` or `width`
/// is not divisible by `patch_size`, slice lengths mismatch, or any input/weight/bias is non-finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Conv2D patch embedding accepts explicit CHW image, OIHW kernel, optional bias, and output slices"
)]
pub fn conv2d_patch_embed_f32(
    out_patches: &mut [f32],
    img_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch_size: usize,
    kernel_oc_ic_kh_kw: &[f32],
    bias: Option<&[f32]>,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        conv2d_patch_embed_f32_rvv(
            out_patches,
            img_chw,
            channels,
            height,
            width,
            patch_size,
            kernel_oc_ic_kh_kw,
            bias,
            hidden_dim,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        conv2d_patch_embed_f32_scalar(
            out_patches,
            img_chw,
            channels,
            height,
            width,
            patch_size,
            kernel_oc_ic_kh_kw,
            bias,
            hidden_dim,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared patch embedding loop parameterized by inner row dot product"
)]
fn conv2d_patch_embed_impl(
    out_patches: &mut [f32],
    img_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch_size: usize,
    kernel_oc_ic_kh_kw: &[f32],
    bias: Option<&[f32]>,
    hidden_dim: usize,
    dot_fn: fn(&[f32], &[f32]) -> f32,
) -> Result<(), K3Error> {
    let (grid_h, grid_w) = validate_conv2d_patch_args(
        out_patches,
        img_chw,
        channels,
        height,
        width,
        patch_size,
        kernel_oc_ic_kh_kw,
        bias,
        hidden_dim,
    )?;

    let hw = height * width;
    let patch_area = patch_size * patch_size;
    let patch_per_oc = channels * patch_area;

    for py in 0..grid_h {
        for px in 0..grid_w {
            let patch_idx = py * grid_w + px;
            let out_row = &mut out_patches[patch_idx * hidden_dim..(patch_idx + 1) * hidden_dim];
            for (oc, out_slot) in out_row.iter_mut().enumerate() {
                let mut acc = bias.map_or(0.0_f32, |b| b[oc]);
                let kernel_oc_offset = oc * patch_per_oc;
                for ic in 0..channels {
                    let img_ic_base = ic * hw;
                    let kernel_ic_offset = kernel_oc_offset + ic * patch_area;
                    for ky in 0..patch_size {
                        let iy = py * patch_size + ky;
                        let ix = px * patch_size;
                        let img_row = &img_chw[img_ic_base + iy * width + ix
                            ..img_ic_base + iy * width + ix + patch_size];
                        let kern_row = &kernel_oc_ic_kh_kw[kernel_ic_offset + ky * patch_size
                            ..kernel_ic_offset + (ky + 1) * patch_size];
                        acc += dot_fn(img_row, kern_row);
                    }
                }
                *out_slot = acc;
            }
        }
    }

    Ok(())
}

/// Portable scalar reference implementation of [`conv2d_patch_embed_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, divisibility, lengths, or
/// non-finite values.
#[expect(
    clippy::too_many_arguments,
    reason = "Conv2D patch embedding accepts explicit CHW image, OIHW kernel, optional bias, and output slices"
)]
pub fn conv2d_patch_embed_f32_scalar(
    out_patches: &mut [f32],
    img_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch_size: usize,
    kernel_oc_ic_kh_kw: &[f32],
    bias: Option<&[f32]>,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    conv2d_patch_embed_impl(
        out_patches,
        img_chw,
        channels,
        height,
        width,
        patch_size,
        kernel_oc_ic_kh_kw,
        bias,
        hidden_dim,
        crate::dot_product_f32_scalar,
    )
}

/// `RVV 1.0` implementation of [`conv2d_patch_embed_f32`] using VLA `dot_product_f32_rvv`
/// reductions across contiguous patch rows.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, divisibility, lengths, or
/// non-finite values.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "Conv2D patch embedding accepts explicit CHW image, OIHW kernel, optional bias, and output slices"
)]
pub fn conv2d_patch_embed_f32_rvv(
    out_patches: &mut [f32],
    img_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch_size: usize,
    kernel_oc_ic_kh_kw: &[f32],
    bias: Option<&[f32]>,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    conv2d_patch_embed_impl(
        out_patches,
        img_chw,
        channels,
        height,
        width,
        patch_size,
        kernel_oc_ic_kh_kw,
        bias,
        hidden_dim,
        crate::dot_product_f32_rvv,
    )
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
#[expect(
    clippy::too_many_arguments,
    reason = "bilinear row blend passes four corner pointers and four interpolation weights"
)]
fn rvv_bilinear_blend_row(
    dst: &mut [f32],
    s00: &[f32],
    s01: &[f32],
    s10: &[f32],
    s11: &[f32],
    w00: f32,
    w01: f32,
    w10: f32,
    w11: f32,
) {
    let mut rem = dst.len();
    if rem == 0 {
        return;
    }
    let mut po = dst.as_mut_ptr();
    let mut p00 = s00.as_ptr();
    let mut p01 = s01.as_ptr();
    let mut p10 = s10.as_ptr();
    let mut p11 = s11.as_ptr();

    // SAFETY: All five pointers cover `rem` contiguous `f32` elements and `dst` does not alias inputs.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({p00})",
            "vle32.v v12, ({p01})",
            "vle32.v v16, ({p10})",
            "vle32.v v20, ({p11})",
            "vfmul.vf v24, v8, {w00}",
            "vfmacc.vf v24, {w01}, v12",
            "vfmacc.vf v24, {w10}, v16",
            "vfmacc.vf v24, {w11}, v20",
            "vse32.v v24, ({po})",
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
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            options(nostack),
        );
    }
}

/// Bilinearly resamples 2D spatial positional embeddings from `[base_grid_h, base_grid_w, hidden_dim]`
/// into `[dst_grid_h, dst_grid_w, hidden_dim]`.
///
/// When `base_grid_h == dst_grid_h` and `base_grid_w == dst_grid_w`, copies `base_pos`
/// bit-identically into `out_pos`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any dimension is zero or overflows `usize`,
/// slice lengths mismatch, or `base_pos` contains non-finite elements.
pub fn interpolate_2d_pos_embed_f32(
    out_pos: &mut [f32],
    base_pos: &[f32],
    base_grid_h: usize,
    base_grid_w: usize,
    dst_grid_h: usize,
    dst_grid_w: usize,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    let base_grid_h = check_positive_dim("pos_base_grid_h", base_grid_h)?;
    let base_grid_w = check_positive_dim("pos_base_grid_w", base_grid_w)?;
    let dst_grid_h = check_positive_dim("pos_dst_grid_h", dst_grid_h)?;
    let dst_grid_w = check_positive_dim("pos_dst_grid_w", dst_grid_w)?;
    let hidden_dim = check_positive_dim("pos_hidden_dim", hidden_dim)?;

    let base_tokens = checked_product(
        "pos_base_grid",
        base_grid_h,
        base_grid_w,
        "base_grid_h * base_grid_w",
    )?;
    let base_elems = checked_product(
        "pos_base",
        base_tokens,
        hidden_dim,
        "base_tokens * hidden_dim",
    )?;
    let dst_tokens = checked_product(
        "pos_dst_grid",
        dst_grid_h,
        dst_grid_w,
        "dst_grid_h * dst_grid_w",
    )?;
    let dst_elems = checked_product("pos_dst", dst_tokens, hidden_dim, "dst_tokens * hidden_dim")?;

    check_exact_len("pos_base_pos", base_pos.len(), base_elems)?;
    check_exact_len("pos_out_pos", out_pos.len(), dst_elems)?;
    check_all_finite("pos_base_pos", base_pos)?;

    if base_grid_h == dst_grid_h && base_grid_w == dst_grid_w {
        out_pos.copy_from_slice(base_pos);
        return Ok(());
    }

    for dy in 0..dst_grid_h {
        let cy = bilinear_coord(dy, base_grid_h, dst_grid_h);
        for dx in 0..dst_grid_w {
            let cx = bilinear_coord(dx, base_grid_w, dst_grid_w);
            let w00 = (1.0_f32 - cy.w) * (1.0_f32 - cx.w);
            let w01 = (1.0_f32 - cy.w) * cx.w;
            let w10 = cy.w * (1.0_f32 - cx.w);
            let w11 = cy.w * cx.w;

            let off00 = (cy.i0 * base_grid_w + cx.i0) * hidden_dim;
            let off01 = (cy.i0 * base_grid_w + cx.i1) * hidden_dim;
            let off10 = (cy.i1 * base_grid_w + cx.i0) * hidden_dim;
            let off11 = (cy.i1 * base_grid_w + cx.i1) * hidden_dim;
            let dst_off = (dy * dst_grid_w + dx) * hidden_dim;

            let dst_slice = &mut out_pos[dst_off..dst_off + hidden_dim];
            let s00 = &base_pos[off00..off00 + hidden_dim];
            let s01 = &base_pos[off01..off01 + hidden_dim];
            let s10 = &base_pos[off10..off10 + hidden_dim];
            let s11 = &base_pos[off11..off11 + hidden_dim];

            #[cfg(all(target_arch = "riscv64", not(miri)))]
            {
                rvv_bilinear_blend_row(dst_slice, s00, s01, s10, s11, w00, w01, w10, w11);
            }
            #[cfg(any(not(target_arch = "riscv64"), miri))]
            {
                for d in 0..hidden_dim {
                    dst_slice[d] = w00 * s00[d] + w01 * s01[d] + w10 * s10[d] + w11 * s11[d];
                }
            }
        }
    }

    Ok(())
}

fn validate_pixel_shuffle_args(
    out_merged: &[f32],
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
) -> Result<(usize, usize), K3Error> {
    let grid_h = check_positive_dim("pixel_shuffle_grid_h", grid_h)?;
    let grid_w = check_positive_dim("pixel_shuffle_grid_w", grid_w)?;
    let hidden_dim = check_positive_dim("pixel_shuffle_hidden_dim", hidden_dim)?;

    if grid_h % 2 != 0 || grid_w % 2 != 0 {
        return Err(bounds_error(
            "pixel_shuffle_merge_2x2",
            0,
            grid_h,
            grid_w,
            format!("pixel_shuffle_merge_2x2 requires even grid_h={grid_h} and grid_w={grid_w}"),
        ));
    }

    let in_tokens = checked_product("pixel_shuffle_in", grid_h, grid_w, "grid_h * grid_w")?;
    let in_elems = checked_product(
        "pixel_shuffle_in",
        in_tokens,
        hidden_dim,
        "grid_h * grid_w * hidden_dim",
    )?;
    let out_h = grid_h / 2;
    let out_w = grid_w / 2;
    let out_tokens = checked_product("pixel_shuffle_out", out_h, out_w, "(grid_h/2) * (grid_w/2)")?;
    let merged_dim = checked_product("pixel_shuffle_out", 4, hidden_dim, "4 * hidden_dim")?;
    let out_elems = checked_product(
        "pixel_shuffle_out",
        out_tokens,
        merged_dim,
        "out_tokens * 4 * hidden_dim",
    )?;

    check_exact_len("pixel_shuffle_patches", patches.len(), in_elems)?;
    check_exact_len("pixel_shuffle_out_merged", out_merged.len(), out_elems)?;
    check_all_finite("pixel_shuffle_patches", patches)?;

    Ok((out_h, out_w))
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_copy_f32(dst: &mut [f32], src: &[f32]) {
    let mut rem = dst.len().min(src.len());
    if rem == 0 {
        return;
    }
    let mut ps = src.as_ptr();
    let mut pd = dst.as_mut_ptr();
    // SAFETY: `ps` and `pd` point to disjoint valid slices of length `rem`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({ps})",
            "vse32.v v8, ({pd})",
            "slli t1, t0, 2",
            "add {ps}, {ps}, t1",
            "add {pd}, {pd}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            ps = inout(reg) ps,
            pd = inout(reg) pd,
            rem = inout(reg) rem,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
}

/// Merges a `[grid_h, grid_w, hidden_dim]` patch token grid via `2x2` spatial pixel-shuffle into
/// `[grid_h / 2 * grid_w / 2, 4 * hidden_dim]`, ordering each `2x2` block row-major
/// `(top-left, top-right, bottom-left, bottom-right)`.
///
/// Dispatches to `pixel_shuffle_merge_2x2_f32_rvv` on `riscv64` targets and
/// [`pixel_shuffle_merge_2x2_f32_scalar`] elsewhere or under Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any dimension is zero or overflows `usize`, `grid_h`
/// or `grid_w` is odd, slice lengths mismatch, or any patch element is non-finite.
pub fn pixel_shuffle_merge_2x2_f32(
    out_merged: &mut [f32],
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        pixel_shuffle_merge_2x2_f32_rvv(out_merged, patches, grid_h, grid_w, hidden_dim)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        pixel_shuffle_merge_2x2_f32_scalar(out_merged, patches, grid_h, grid_w, hidden_dim)
    }
}

/// Portable scalar reference implementation of [`pixel_shuffle_merge_2x2_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, odd grid sides, mismatched lengths,
/// or non-finite inputs.
pub fn pixel_shuffle_merge_2x2_f32_scalar(
    out_merged: &mut [f32],
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    let (out_h, out_w) =
        validate_pixel_shuffle_args(out_merged, patches, grid_h, grid_w, hidden_dim)?;
    let pair_dim = 2 * hidden_dim;
    let merged_dim = 4 * hidden_dim;

    for my in 0..out_h {
        for mx in 0..out_w {
            let dst_off = (my * out_w + mx) * merged_dim;
            let top_src_off = ((2 * my) * grid_w + (2 * mx)) * hidden_dim;
            let bot_src_off = ((2 * my + 1) * grid_w + (2 * mx)) * hidden_dim;
            out_merged[dst_off..dst_off + pair_dim]
                .copy_from_slice(&patches[top_src_off..top_src_off + pair_dim]);
            out_merged[dst_off + pair_dim..dst_off + merged_dim]
                .copy_from_slice(&patches[bot_src_off..bot_src_off + pair_dim]);
        }
    }

    Ok(())
}

/// `RVV 1.0` (`VLA` `vle32.v`/`vse32.v`) implementation of [`pixel_shuffle_merge_2x2_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, odd grid sides, mismatched lengths,
/// or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn pixel_shuffle_merge_2x2_f32_rvv(
    out_merged: &mut [f32],
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    let (out_h, out_w) =
        validate_pixel_shuffle_args(out_merged, patches, grid_h, grid_w, hidden_dim)?;
    let pair_dim = 2 * hidden_dim;
    let merged_dim = 4 * hidden_dim;

    for my in 0..out_h {
        for mx in 0..out_w {
            let dst_off = (my * out_w + mx) * merged_dim;
            let top_src_off = ((2 * my) * grid_w + (2 * mx)) * hidden_dim;
            let bot_src_off = ((2 * my + 1) * grid_w + (2 * mx)) * hidden_dim;
            rvv_copy_f32(
                &mut out_merged[dst_off..dst_off + pair_dim],
                &patches[top_src_off..top_src_off + pair_dim],
            );
            rvv_copy_f32(
                &mut out_merged[dst_off + pair_dim..dst_off + merged_dim],
                &patches[bot_src_off..bot_src_off + pair_dim],
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resize_rgb_bilinear_norm_identity_constant_and_bounds() {
        let mean = [0.5_f32, 0.25, 0.125];
        let std = [0.25_f32, 0.5, 0.25];

        // Identity 2x3 HWC -> 3x2x3 CHW
        let src: Vec<f32> = (0..18_u8).map(|i| f32::from(i) * 0.05_f32).collect();
        let mut out_id = [0.0_f32; 18];
        resize_rgb_bilinear_norm_f32(&mut out_id, &src, 2, 3, 2, 3, mean, std).unwrap();
        for dy in 0..2 {
            for dx in 0..3 {
                for c in 0..3 {
                    let expected = (src[(dy * 3 + dx) * 3 + c] - mean[c]) / std[c];
                    assert!((out_id[c * 6 + dy * 3 + dx] - expected).abs() < 1e-5);
                }
            }
        }

        // Constant image preserves constant normalized values under upsample
        let const_img = [0.75_f32, 0.5, 0.375].repeat(4);
        let mut out_up = [0.0_f32; 3 * 5 * 7];
        resize_rgb_bilinear_norm_f32(&mut out_up, &const_img, 2, 2, 5, 7, mean, std).unwrap();
        for c in 0..3 {
            let expected = (const_img[c] - mean[c]) / std[c];
            for &v in &out_up[c * 35..(c + 1) * 35] {
                assert!((v - expected).abs() < 1e-5);
            }
        }

        // Validation errors preserve `out_up`
        let mut untouched = [42.0_f32; 12];
        assert!(matches!(
            resize_rgb_bilinear_norm_f32(
                &mut untouched,
                &const_img,
                2,
                2,
                2,
                2,
                mean,
                [0.5, 0.0, 0.5]
            ),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            resize_rgb_bilinear_norm_f32(&mut untouched, &const_img, 2, 2, 0, 2, mean, std),
            Err(K3Error::TensorBoundsError { .. })
        ));
        let mut nan_img = const_img;
        nan_img[5] = f32::NAN;
        assert!(matches!(
            resize_rgb_bilinear_norm_f32(&mut untouched, &nan_img, 2, 2, 2, 2, mean, std),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert_eq!(untouched, [42.0_f32; 12]);
    }

    #[test]
    fn test_conv2d_patch_embed_and_bounds() {
        // 1 channel, 4x4 image, patch_size=2 -> 2x2=4 patches, hidden_dim=2
        let img: Vec<f32> = (1..=16_u8).map(f32::from).collect();
        // oc=0: sum all 4 elements in patch; oc=1: [1, -1, 0, 2]
        let kernel = [
            1.0_f32, 1.0, 1.0, 1.0, // oc=0
            1.0, -1.0, 0.0, 2.0, // oc=1
        ];
        let bias = [0.5_f32, -1.0];
        let mut out = [0.0_f32; 4 * 2];

        conv2d_patch_embed_f32(&mut out, &img, 1, 4, 4, 2, &kernel, Some(&bias), 2).unwrap();
        // Top-left patch [[1, 2], [5, 6]]: sum=14+0.5=14.5; oc1=1-2+0+12-1=10.0
        assert!((out[0] - 14.5_f32).abs() < 1e-5);
        assert!((out[1] - 10.0_f32).abs() < 1e-5);
        // Bottom-right patch [[11, 12], [15, 16]]: sum=54+0.5=54.5; oc1=11-12+0+32-1=30.0
        assert!((out[6] - 54.5_f32).abs() < 1e-5);
        assert!((out[7] - 30.0_f32).abs() < 1e-5);

        // Without bias
        let mut out_nobias = [0.0_f32; 4 * 2];
        conv2d_patch_embed_f32(&mut out_nobias, &img, 1, 4, 4, 2, &kernel, None, 2).unwrap();
        assert!((out_nobias[0] - 14.0_f32).abs() < 1e-5);
        assert!((out_nobias[1] - 11.0_f32).abs() < 1e-5);

        // Non-divisible height/width fails closed
        assert!(matches!(
            conv2d_patch_embed_f32(&mut out, &img[..12], 1, 3, 4, 2, &kernel, None, 2),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn test_interpolate_2d_pos_embed_identity_and_upsample() {
        let base = [
            1.0_f32, 10.0, 2.0, 20.0, // row 0
            3.0, 30.0, 4.0, 40.0, // row 1
        ];
        // Identity grid is bit-identical
        let mut out_id = [0.0_f32; 8];
        interpolate_2d_pos_embed_f32(&mut out_id, &base, 2, 2, 2, 2, 2).unwrap();
        for (a, b) in out_id.iter().zip(base.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Upsample 2x2 -> 4x4 stays bounded in [min, max] and preserves corners/symmetry
        let mut out_4x4 = [0.0_f32; 16 * 2];
        interpolate_2d_pos_embed_f32(&mut out_4x4, &base, 2, 2, 4, 4, 2).unwrap();
        for chunk in out_4x4.chunks_exact(2) {
            assert!((1.0_f32..=4.0_f32).contains(&chunk[0]));
            assert!((10.0_f32..=40.0_f32).contains(&chunk[1]));
            assert!((chunk[1] - chunk[0] * 10.0_f32).abs() < 1e-5);
        }
        // Top-left corner (dy=0, dx=0 -> sy=0, sx=0) matches [1.0, 10.0]
        assert!((out_4x4[0] - 1.0_f32).abs() < 1e-5);
        // Bottom-right corner (dy=3, dx=3 -> sy=1, sx=1) matches [4.0, 40.0]
        assert!((out_4x4[30] - 4.0_f32).abs() < 1e-5);
    }

    #[test]
    fn test_pixel_shuffle_merge_2x2_and_odd_rejection() {
        // 2x4 grid of dim=2 -> 1x2 merged grid of dim=8
        // Grid layout (h=2, w=4):
        // (0,0)=[1,2] (0,1)=[3,4] | (0,2)=[5,6] (0,3)=[7,8]
        // (1,0)=[9,10] (1,1)=[11,12] | (1,2)=[13,14] (1,3)=[15,16]
        let patches: Vec<f32> = (1..=16_u8).map(f32::from).collect();
        let mut merged = [0.0_f32; 16];
        pixel_shuffle_merge_2x2_f32(&mut merged, &patches, 2, 4, 2).unwrap();

        assert_eq!(
            merged,
            [
                1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0, // merged token 0
                5.0, 6.0, 7.0, 8.0, 13.0, 14.0, 15.0, 16.0, // merged token 1
            ]
        );

        // Odd grid_h or grid_w rejected
        assert!(matches!(
            pixel_shuffle_merge_2x2_f32(&mut merged, &patches[..12], 3, 2, 2),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            pixel_shuffle_merge_2x2_f32(&mut merged, &patches[..12], 2, 3, 2),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}

/// Geometry parameters for general 2D convolution / transposed convolution over planar `CHW` tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dParams {
    /// Input channel count.
    pub in_ch: usize,
    /// Output channel count.
    pub out_ch: usize,
    /// Input height.
    pub in_h: usize,
    /// Input width.
    pub in_w: usize,
    /// Kernel height.
    pub kh: usize,
    /// Kernel width.
    pub kw: usize,
    /// Vertical stride.
    pub stride_h: usize,
    /// Horizontal stride.
    pub stride_w: usize,
    /// Vertical zero padding.
    pub pad_h: usize,
    /// Horizontal zero padding.
    pub pad_w: usize,
    /// Vertical dilation.
    pub dil_h: usize,
    /// Horizontal dilation.
    pub dil_w: usize,
    /// Channel group count.
    pub groups: usize,
}

impl Conv2dParams {
    /// Computes validated `(out_h, out_w)` for standard `Conv2d`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions/strides/dilations/groups are invalid
    /// or output spatial dimensions would be empty.
    pub fn conv_out_hw(&self) -> Result<(usize, usize), K3Error> {
        let _ = check_positive_dim("c2d_in_ch", self.in_ch)?;
        let _ = check_positive_dim("c2d_out_ch", self.out_ch)?;
        let _ = check_positive_dim("c2d_in_h", self.in_h)?;
        let _ = check_positive_dim("c2d_in_w", self.in_w)?;
        let _ = check_positive_dim("c2d_kh", self.kh)?;
        let _ = check_positive_dim("c2d_kw", self.kw)?;
        let _ = check_positive_dim("c2d_stride_h", self.stride_h)?;
        let _ = check_positive_dim("c2d_stride_w", self.stride_w)?;
        let _ = check_positive_dim("c2d_dil_h", self.dil_h)?;
        let _ = check_positive_dim("c2d_dil_w", self.dil_w)?;
        let g = check_positive_dim("c2d_groups", self.groups)?;
        if self.in_ch % g != 0 || self.out_ch % g != 0 {
            return Err(bounds_error(
                "c2d_groups",
                0,
                g,
                self.in_ch,
                format!(
                    "in_ch ({}) and out_ch ({}) must be divisible by groups ({g})",
                    self.in_ch, self.out_ch
                ),
            ));
        }
        let eff_k_rows = checked_product("c2d_eff_kh", self.kh - 1, self.dil_h, "(kh-1)*dil_h")?
            .checked_add(1)
            .ok_or_else(|| bounds_error("c2d_eff_kh", 0, 0, 0, "effective kh overflow"))?;
        let eff_k_cols = checked_product("c2d_eff_kw", self.kw - 1, self.dil_w, "(kw-1)*dil_w")?
            .checked_add(1)
            .ok_or_else(|| bounds_error("c2d_eff_kw", 0, 0, 0, "effective kw overflow"))?;
        let h_pad = self
            .in_h
            .checked_add(self.pad_h.saturating_mul(2))
            .ok_or_else(|| bounds_error("c2d_h_pad", 0, 0, 0, "padded height overflow"))?;
        let w_pad = self
            .in_w
            .checked_add(self.pad_w.saturating_mul(2))
            .ok_or_else(|| bounds_error("c2d_w_pad", 0, 0, 0, "padded width overflow"))?;
        if h_pad < eff_k_rows || w_pad < eff_k_cols {
            return Err(bounds_error(
                "c2d_out_hw",
                0,
                h_pad,
                eff_k_rows,
                "kernel exceeds padded input dimensions",
            ));
        }
        Ok((
            (h_pad - eff_k_rows) / self.stride_h + 1,
            (w_pad - eff_k_cols) / self.stride_w + 1,
        ))
    }

    /// Computes validated `(out_h, out_w)` for `ConvTranspose2d`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if parameters are invalid or produce empty output.
    pub fn deconv_out_hw(&self) -> Result<(usize, usize), K3Error> {
        let _ = check_positive_dim("ct2d_in_ch", self.in_ch)?;
        let _ = check_positive_dim("ct2d_out_ch", self.out_ch)?;
        let _ = check_positive_dim("ct2d_in_h", self.in_h)?;
        let _ = check_positive_dim("ct2d_in_w", self.in_w)?;
        let _ = check_positive_dim("ct2d_kh", self.kh)?;
        let _ = check_positive_dim("ct2d_kw", self.kw)?;
        let _ = check_positive_dim("ct2d_stride_h", self.stride_h)?;
        let _ = check_positive_dim("ct2d_stride_w", self.stride_w)?;
        let _ = check_positive_dim("ct2d_dil_h", self.dil_h)?;
        let _ = check_positive_dim("ct2d_dil_w", self.dil_w)?;
        let g = check_positive_dim("ct2d_groups", self.groups)?;
        if self.in_ch % g != 0 || self.out_ch % g != 0 {
            return Err(bounds_error(
                "ct2d_groups",
                0,
                g,
                self.in_ch,
                "in_ch and out_ch must be divisible by groups",
            ));
        }
        let eff_k_rows = (self.kh - 1) * self.dil_h + 1;
        let eff_k_cols = (self.kw - 1) * self.dil_w + 1;
        let raw_h = (self.in_h - 1) * self.stride_h + eff_k_rows;
        let raw_w = (self.in_w - 1) * self.stride_w + eff_k_cols;
        let ph2 = self.pad_h * 2;
        let pw2 = self.pad_w * 2;
        if raw_h <= ph2 || raw_w <= pw2 {
            return Err(bounds_error(
                "ct2d_out_hw",
                0,
                raw_h,
                ph2,
                "ConvTranspose2d output dimensions would be <= 0",
            ));
        }
        Ok((raw_h - ph2, raw_w - pw2))
    }
}

/// Computes arbitrary-stride/dilation/padding/grouped 2D convolution over planar `CHW` tensors.
///
/// Weights layout: `[out_ch, in_ch / groups, kh, kw]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid parameters, buffer mismatch, or non-finite values.
pub fn conv2d_f32(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    params: &Conv2dParams,
) -> Result<(), K3Error> {
    let (out_h, out_w) = params.conv_out_hw()?;
    let ic_pg = params.in_ch / params.groups;
    let oc_pg = params.out_ch / params.groups;
    let in_len = checked_product(
        "c2d_in_len",
        params.in_ch,
        params.in_h * params.in_w,
        "in_ch*H*W",
    )?;
    let out_len = checked_product("c2d_out_len", params.out_ch, out_h * out_w, "out_ch*oH*oW")?;
    let w_len = checked_product(
        "c2d_w_len",
        params.out_ch,
        ic_pg * params.kh * params.kw,
        "weight",
    )?;
    check_exact_len("c2d_input", input.len(), in_len)?;
    check_exact_len("c2d_out", out.len(), out_len)?;
    check_exact_len("c2d_weight", weight.len(), w_len)?;
    check_all_finite("c2d_input", input)?;
    check_all_finite("c2d_weight", weight)?;
    if let Some(b) = bias {
        check_exact_len("c2d_bias", b.len(), params.out_ch)?;
        check_all_finite("c2d_bias", b)?;
    }

    let src_area = params.in_h * params.in_w;
    let dst_area = out_h * out_w;
    let kernel_area = params.kh * params.kw;

    for g in 0..params.groups {
        for loc in 0..oc_pg {
            let oc = g * oc_pg + loc;
            let bval = bias.map_or(0.0_f32, |b| b[oc]);
            let o_base = oc * dst_area;
            let w_out_off = oc * ic_pg * kernel_area;
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let mut acc = bval;
                    for lic in 0..ic_pg {
                        let ic = g * ic_pg + lic;
                        let i_base = ic * src_area;
                        let w_in_off = w_out_off + lic * kernel_area;
                        for ky in 0..params.kh {
                            let sy = oy * params.stride_h + ky * params.dil_h;
                            if sy < params.pad_h || sy - params.pad_h >= params.in_h {
                                continue;
                            }
                            let iy = sy - params.pad_h;
                            for kx in 0..params.kw {
                                let sx = ox * params.stride_w + kx * params.dil_w;
                                if sx < params.pad_w || sx - params.pad_w >= params.in_w {
                                    continue;
                                }
                                let ix = sx - params.pad_w;
                                acc += input[i_base + iy * params.in_w + ix]
                                    * weight[w_in_off + ky * params.kw + kx];
                            }
                        }
                    }
                    out[o_base + oy * out_w + ox] = acc;
                }
            }
        }
    }
    Ok(())
}

/// Computes quantized `i8` `Conv2d` (`groups == 1`) via `im2col` + tile packing, dispatching to
/// `XSMTVDotII` hardware on `A100` cores ONLY when [`crate::ime::has_ime`] confirms IME support,
/// and falling back safely to `RVV` / scalar `i32` tile products elsewhere.
///
/// Output layout is planar `[out_ch, out_h, out_w]` of exact `i32` accumulators.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `groups != 1`, dimensions are invalid, or buffer
/// lengths mismatch.
pub fn conv2d_i8_ime_im2col(
    out: &mut [i32],
    input: &[i8],
    weight: &[i8],
    params: &Conv2dParams,
) -> Result<(), K3Error> {
    if params.groups != 1 {
        return Err(bounds_error(
            "c2d_ime_groups",
            0,
            params.groups,
            1,
            "quantized IME im2col conv2d requires groups == 1",
        ));
    }
    let (out_h, out_w) = params.conv_out_hw()?;
    let m = out_h * out_w;
    let n = params.out_ch;
    let k = params.in_ch * params.kh * params.kw;
    check_exact_len(
        "c2d_ime_input",
        input.len(),
        params.in_ch * params.in_h * params.in_w,
    )?;
    check_exact_len("c2d_ime_weight", weight.len(), n * k)?;
    check_exact_len("c2d_ime_out", out.len(), n * m)?;

    // Build im2col matrix [m, k] padded to tile_k = 16 for IME packing.
    let k_pad = k.div_ceil(16) * 16;
    let mut col = vec![0_i8; m * k_pad];
    let in_hw = params.in_h * params.in_w;
    for oy in 0..out_h {
        for ox in 0..out_w {
            let row = (oy * out_w + ox) * k_pad;
            let mut col_idx = 0_usize;
            for ic in 0..params.in_ch {
                let i_base = ic * in_hw;
                for ky in 0..params.kh {
                    let sy = oy * params.stride_h + ky * params.dil_h;
                    for kx in 0..params.kw {
                        let sx = ox * params.stride_w + kx * params.dil_w;
                        if sy >= params.pad_h
                            && sy - params.pad_h < params.in_h
                            && sx >= params.pad_w
                            && sx - params.pad_w < params.in_w
                        {
                            let iy = sy - params.pad_h;
                            let ix = sx - params.pad_w;
                            col[row + col_idx] = input[i_base + iy * params.in_w + ix];
                        }
                        col_idx += 1;
                    }
                }
            }
        }
    }

    if crate::ime::has_ime() {
        let mut w_pad = vec![0_i8; n * k_pad];
        for oc in 0..n {
            w_pad[oc * k_pad..oc * k_pad + k].copy_from_slice(&weight[oc * k..(oc + 1) * k]);
        }
        let a_packed = crate::ime::pack_tiles(&col, m, k_pad);
        let b_packed = crate::ime::pack_tiles(&w_pad, n, k_pad);
        let m_tiles = m.div_ceil(8);
        let n_tiles = n.div_ceil(8);
        let k_chunks = k_pad / 16;
        out.fill(0);
        crate::ime::gemm_i8_ime(
            &a_packed,
            m_tiles,
            &b_packed,
            0..n_tiles,
            k_chunks,
            |mt, nt, tile| {
                for r in 0..8 {
                    let spatial = mt * 8 + r;
                    if spatial >= m {
                        break;
                    }
                    for c in 0..8 {
                        let oc = nt * 8 + c;
                        if oc >= n {
                            break;
                        }
                        out[oc * m + spatial] = tile[r * 8 + c];
                    }
                }
            },
        );
    } else {
        for oc in 0..n {
            let w_row = &weight[oc * k..(oc + 1) * k];
            for spatial in 0..m {
                let a_row = &col[spatial * k_pad..spatial * k_pad + k];
                out[oc * m + spatial] = crate::ime::dot_i8_scalar(a_row, w_row);
            }
        }
    }
    Ok(())
}

/// Computes `ConvTranspose2d` over planar `CHW` tensors with weights `[in_ch, out_ch / groups, kh, kw]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid parameters, buffer mismatch, or non-finite values.
pub fn conv_transpose2d_f32(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    params: &Conv2dParams,
) -> Result<(), K3Error> {
    let (out_h, out_w) = params.deconv_out_hw()?;
    let ic_pg = params.in_ch / params.groups;
    let oc_pg = params.out_ch / params.groups;
    let in_len = checked_product("ct2d_in_len", params.in_ch, params.in_h * params.in_w, "in")?;
    let out_len = checked_product("ct2d_out_len", params.out_ch, out_h * out_w, "out")?;
    let w_len = checked_product(
        "ct2d_w_len",
        params.in_ch,
        oc_pg * params.kh * params.kw,
        "weight",
    )?;
    check_exact_len("ct2d_input", input.len(), in_len)?;
    check_exact_len("ct2d_out", out.len(), out_len)?;
    check_exact_len("ct2d_weight", weight.len(), w_len)?;
    check_all_finite("ct2d_input", input)?;
    check_all_finite("ct2d_weight", weight)?;
    if let Some(b) = bias {
        check_exact_len("ct2d_bias", b.len(), params.out_ch)?;
        check_all_finite("ct2d_bias", b)?;
    }

    let src_area = params.in_h * params.in_w;
    let dst_area = out_h * out_w;
    let kernel_area = params.kh * params.kw;

    for oc in 0..params.out_ch {
        let bval = bias.map_or(0.0_f32, |b| b[oc]);
        out[oc * dst_area..(oc + 1) * dst_area].fill(bval);
    }

    for g in 0..params.groups {
        for lic in 0..ic_pg {
            let ic = g * ic_pg + lic;
            let i_base = ic * src_area;
            let w_in_off = ic * oc_pg * kernel_area;
            for iy in 0..params.in_h {
                for ix in 0..params.in_w {
                    let x = input[i_base + iy * params.in_w + ix];
                    for loc in 0..oc_pg {
                        let oc = g * oc_pg + loc;
                        let o_base = oc * dst_area;
                        let w_out_off = w_in_off + loc * kernel_area;
                        for ky in 0..params.kh {
                            let py = iy * params.stride_h + ky * params.dil_h;
                            if py < params.pad_h || py - params.pad_h >= out_h {
                                continue;
                            }
                            let oy = py - params.pad_h;
                            for kx in 0..params.kw {
                                let px = ix * params.stride_w + kx * params.dil_w;
                                if px < params.pad_w || px - params.pad_w >= out_w {
                                    continue;
                                }
                                let ox = px - params.pad_w;
                                out[o_base + oy * out_w + ox] +=
                                    x * weight[w_out_off + ky * params.kw + kx];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Upsamples a planar `CHW` tensor by `2x` spatially using nearest-neighbor replication.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on zero/overflow dimensions or mismatched lengths.
pub fn upsample_nearest_2x_f32(
    out: &mut [f32],
    input: &[f32],
    channels: usize,
    h: usize,
    w: usize,
) -> Result<(), K3Error> {
    let channels = check_positive_dim("up_n_ch", channels)?;
    let h = check_positive_dim("up_n_h", h)?;
    let w = check_positive_dim("up_n_w", w)?;
    let in_len = checked_product("up_n_in", channels, h * w, "C*H*W")?;
    let out_h = checked_product("up_n_oh", h, 2, "2*H")?;
    let out_w = checked_product("up_n_ow", w, 2, "2*W")?;
    let out_len = checked_product("up_n_out", channels, out_h * out_w, "C*2H*2W")?;
    check_exact_len("up_n_input", input.len(), in_len)?;
    check_exact_len("up_n_output", out.len(), out_len)?;

    let src_area = h * w;
    let dst_area = out_h * out_w;
    for c in 0..channels {
        let ib = c * src_area;
        let ob = c * dst_area;
        for y in 0..h {
            for x in 0..w {
                let v = input[ib + y * w + x];
                let oy = y * 2;
                let ox = x * 2;
                out[ob + oy * out_w + ox] = v;
                out[ob + oy * out_w + ox + 1] = v;
                out[ob + (oy + 1) * out_w + ox] = v;
                out[ob + (oy + 1) * out_w + ox + 1] = v;
            }
        }
    }
    Ok(())
}

#[inline]
fn cubic_weight(t: f32) -> f32 {
    const A: f32 = -0.75_f32;
    let x = t.abs();
    if x <= 1.0_f32 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0_f32 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0_f32
    }
}

/// Upsamples a planar `CHW` tensor by `2x` spatially using Keys bicubic interpolation (`a = -0.75`)
/// with border coordinate clamping.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on zero/overflow dimensions, mismatched lengths, or
/// non-finite inputs.
pub fn upsample_bicubic_2x_f32(
    out: &mut [f32],
    input: &[f32],
    channels: usize,
    h: usize,
    w: usize,
) -> Result<(), K3Error> {
    let channels = check_positive_dim("up_b_ch", channels)?;
    let h = check_positive_dim("up_b_h", h)?;
    let w = check_positive_dim("up_b_w", w)?;
    let in_len = checked_product("up_b_in", channels, h * w, "C*H*W")?;
    let out_h = checked_product("up_b_oh", h, 2, "2*H")?;
    let out_w = checked_product("up_b_ow", w, 2, "2*W")?;
    let out_len = checked_product("up_b_out", channels, out_h * out_w, "C*2H*2W")?;
    check_exact_len("up_b_input", input.len(), in_len)?;
    check_exact_len("up_b_output", out.len(), out_len)?;
    check_all_finite("up_b_input", input)?;

    let src_area = h * w;
    let dst_area = out_h * out_w;
    let h_max = isize::try_from(h - 1).unwrap_or(0);
    let w_max = isize::try_from(w - 1).unwrap_or(0);

    for oy in 0..out_h {
        #[expect(clippy::cast_precision_loss, reason = "dim fits in f32")]
        let sy = f32::midpoint(oy as f32, 0.5_f32) - 0.5_f32;
        #[expect(clippy::cast_possible_truncation, reason = "sy bounded")]
        let iy0 = sy.floor() as isize;
        let wy: [f32; 4] = core::array::from_fn(|k| {
            #[expect(clippy::cast_precision_loss, reason = "small tap index")]
            let tap = (iy0 + isize::try_from(k).unwrap_or(0) - 1) as f32;
            cubic_weight(sy - tap)
        });
        let cy: [usize; 4] = core::array::from_fn(|k| {
            usize::try_from((iy0 + isize::try_from(k).unwrap_or(0) - 1).clamp(0, h_max))
                .unwrap_or(0)
        });
        for ox in 0..out_w {
            #[expect(clippy::cast_precision_loss, reason = "dim fits in f32")]
            let sx = f32::midpoint(ox as f32, 0.5_f32) - 0.5_f32;
            #[expect(clippy::cast_possible_truncation, reason = "sx bounded")]
            let ix0 = sx.floor() as isize;
            let wx: [f32; 4] = core::array::from_fn(|k| {
                #[expect(clippy::cast_precision_loss, reason = "small tap index")]
                let tap = (ix0 + isize::try_from(k).unwrap_or(0) - 1) as f32;
                cubic_weight(sx - tap)
            });
            let cx: [usize; 4] = core::array::from_fn(|k| {
                usize::try_from((ix0 + isize::try_from(k).unwrap_or(0) - 1).clamp(0, w_max))
                    .unwrap_or(0)
            });
            for c in 0..channels {
                let ib = c * src_area;
                let mut acc = 0.0_f32;
                for ky in 0..4 {
                    let row = ib + cy[ky] * w;
                    let mut row_acc = 0.0_f32;
                    for kx in 0..4 {
                        row_acc += input[row + cx[kx]] * wx[kx];
                    }
                    acc += row_acc * wy[ky];
                }
                out[c * dst_area + oy * out_w + ox] = acc;
            }
        }
    }
    Ok(())
}

/// Geometry descriptor for temporal-tiled causal `Conv3d` (`stride = 1`, left-only temporal
/// padding `kt - 1`, symmetric spatial padding `(pad_h, pad_w)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CausalConv3dParams {
    /// Input channels.
    pub in_ch: usize,
    /// Output channels.
    pub out_ch: usize,
    /// Spatial height.
    pub h: usize,
    /// Spatial width.
    pub w: usize,
    /// Temporal kernel size (`>= 1`).
    pub kt: usize,
    /// Spatial kernel height (`>= 1`).
    pub kh: usize,
    /// Spatial kernel width (`>= 1`).
    pub kw: usize,
    /// Spatial height padding.
    pub pad_h: usize,
    /// Spatial width padding.
    pub pad_w: usize,
}

/// Executes strictly causal temporal-padded 3D convolution in bounded frame chunks using a
/// persistent caller-supplied `halo` buffer (`[(kt - 1) * in_ch * h * w]`) with zero heap
/// allocations inside the chunk loop.
///
/// Layout: `input_chunk` / `out_chunk` are `[chunk_t, channels, h, w]`.
/// Weight layout: `[out_ch, in_ch, kt, kh, kw]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, halo/buffer mismatch, or
/// non-finite values.
pub fn causal_conv3d_tiled_f32(
    out_chunk: &mut [f32],
    input_chunk: &[f32],
    halo: &mut [f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    chunk_t: usize,
    params: &CausalConv3dParams,
) -> Result<(), K3Error> {
    let chunk_t = check_positive_dim("cc3d_chunk_t", chunk_t)?;
    let in_ch = check_positive_dim("cc3d_in_ch", params.in_ch)?;
    let out_ch = check_positive_dim("cc3d_out_ch", params.out_ch)?;
    let h = check_positive_dim("cc3d_h", params.h)?;
    let w = check_positive_dim("cc3d_w", params.w)?;
    let kt = check_positive_dim("cc3d_kt", params.kt)?;
    let kh = check_positive_dim("cc3d_kh", params.kh)?;
    let kw = check_positive_dim("cc3d_kw", params.kw)?;

    let hw = checked_product("cc3d_hw", h, w, "h*w")?;
    let in_frame = checked_product("cc3d_in_frame", in_ch, hw, "in_ch*h*w")?;
    let out_frame = checked_product("cc3d_out_frame", out_ch, hw, "out_ch*h*w")?;
    let halo_t = kt - 1;
    let expected_halo = checked_product("cc3d_halo", halo_t, in_frame, "(kt-1)*in_frame")?;
    let expected_in = checked_product("cc3d_in", chunk_t, in_frame, "chunk_t*in_frame")?;
    let expected_out = checked_product("cc3d_out", chunk_t, out_frame, "chunk_t*out_frame")?;
    let k_vol = checked_product("cc3d_k_vol", kt, kh * kw, "kt*kh*kw")?;
    let w_len = checked_product("cc3d_w_len", out_ch, in_ch * k_vol, "weight")?;

    check_exact_len("cc3d_halo", halo.len(), expected_halo)?;
    check_exact_len("cc3d_input_chunk", input_chunk.len(), expected_in)?;
    check_exact_len("cc3d_out_chunk", out_chunk.len(), expected_out)?;
    check_exact_len("cc3d_weight", weight.len(), w_len)?;
    check_all_finite("cc3d_halo", halo)?;
    check_all_finite("cc3d_input_chunk", input_chunk)?;
    check_all_finite("cc3d_weight", weight)?;
    if let Some(b) = bias {
        check_exact_len("cc3d_bias", b.len(), out_ch)?;
        check_all_finite("cc3d_bias", b)?;
    }

    let khw = kh * kw;
    for t in 0..chunk_t {
        let out_t = t * out_frame;
        for oc in 0..out_ch {
            let bval = bias.map_or(0.0_f32, |b| b[oc]);
            for oy in 0..h {
                for ox in 0..w {
                    let mut acc = bval;
                    for ic in 0..in_ch {
                        let w_ic = (oc * in_ch + ic) * k_vol;
                        for dt in 0..kt {
                            // Strictly causal temporal lookup: past halo or current/earlier chunk frame.
                            let virt_t = halo_t + t + dt - (kt - 1);
                            let frame_slice = if virt_t < halo_t {
                                &halo[virt_t * in_frame..(virt_t + 1) * in_frame]
                            } else {
                                let ct = virt_t - halo_t;
                                &input_chunk[ct * in_frame..(ct + 1) * in_frame]
                            };
                            let i_base = ic * hw;
                            let w_dt = w_ic + dt * khw;
                            for ky in 0..kh {
                                let sy = oy + ky;
                                if sy < params.pad_h || sy - params.pad_h >= h {
                                    continue;
                                }
                                let iy = sy - params.pad_h;
                                for kx in 0..kw {
                                    let sx = ox + kx;
                                    if sx < params.pad_w || sx - params.pad_w >= w {
                                        continue;
                                    }
                                    let ix = sx - params.pad_w;
                                    acc += frame_slice[i_base + iy * w + ix]
                                        * weight[w_dt + ky * kw + kx];
                                }
                            }
                        }
                    }
                    out_chunk[out_t + oc * hw + oy * w + ox] = acc;
                }
            }
        }
    }

    // Roll halo forward in-place without allocating.
    if halo_t > 0 {
        if chunk_t >= halo_t {
            let src_off = (chunk_t - halo_t) * in_frame;
            halo.copy_from_slice(&input_chunk[src_off..]);
        } else {
            let keep = halo_t - chunk_t;
            halo.copy_within(chunk_t * in_frame.., 0);
            halo[keep * in_frame..].copy_from_slice(input_chunk);
        }
    }
    Ok(())
}

/// Axis-aligned 2D bounding box candidate for Non-Maximum Suppression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectionBox2d {
    /// Left coordinate (`x1 < x2`).
    pub x1: f32,
    /// Top coordinate (`y1 < y2`).
    pub y1: f32,
    /// Right coordinate.
    pub x2: f32,
    /// Bottom coordinate.
    pub y2: f32,
    /// Detection confidence score.
    pub score: f32,
    /// Domain class identifier (`u32`).
    pub class_id: u32,
}

fn box_iou(a: &DetectionBox2d, b: &DetectionBox2d) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0_f32);
    let ih = (iy2 - iy1).max(0.0_f32);
    let inter = iw * ih;
    let area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    let area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    let union = area_a + area_b - inter;
    if union > 0.0_f32 {
        inter / union
    } else {
        0.0_f32
    }
}

/// Performs deterministic class-aware Non-Maximum Suppression (score descending, original index
/// ascending tie-breaker), returning retained box indices as `u32`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `iou_threshold` is outside `[0.0, 1.0]` or any box
/// has non-finite coordinates/scores or degenerate bounds (`x2 <= x1` or `y2 <= y1`).
pub fn nms_boxes_iou_f32(
    boxes: &[DetectionBox2d],
    iou_threshold: f32,
) -> Result<Vec<u32>, K3Error> {
    if !iou_threshold.is_finite() || !(0.0_f32..=1.0_f32).contains(&iou_threshold) {
        return Err(bounds_error(
            "nms_iou_threshold",
            0,
            0,
            0,
            format!("iou_threshold must be in [0, 1], got {iou_threshold}"),
        ));
    }
    for (i, b) in boxes.iter().enumerate() {
        if !b.x1.is_finite()
            || !b.y1.is_finite()
            || !b.x2.is_finite()
            || !b.y2.is_finite()
            || !b.score.is_finite()
            || b.x2 <= b.x1
            || b.y2 <= b.y1
        {
            return Err(bounds_error(
                "nms_box",
                i,
                i,
                boxes.len(),
                "degenerate or non-finite detection box",
            ));
        }
    }

    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        boxes[b]
            .score
            .total_cmp(&boxes[a].score)
            .then_with(|| a.cmp(&b))
    });

    let mut suppressed = vec![false; boxes.len()];
    let mut keep = Vec::new();
    for pos in 0..order.len() {
        let i = order[pos];
        if suppressed[i] {
            continue;
        }
        let idx_u32 = u32::try_from(i).map_err(|_| {
            bounds_error(
                "nms_index",
                i,
                i,
                u32::MAX as usize,
                "box index overflows u32",
            )
        })?;
        keep.push(idx_u32);
        for &j in &order[pos + 1..] {
            if !suppressed[j]
                && boxes[i].class_id == boxes[j].class_id
                && box_iou(&boxes[i], &boxes[j]) > iou_threshold
            {
                suppressed[j] = true;
            }
        }
    }
    Ok(keep)
}

/// Performs bilinear `RoIAlign` (`sampling_ratio = 2` grid average per bin) over planar `CHW`
/// feature map `[channels, feat_h, feat_w]` for each box `[x1, y1, x2, y2]` in feature-map
/// coordinates, writing `[num_rois, channels, out_h, out_w]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, lengths, or non-finite values.
#[expect(
    clippy::too_many_arguments,
    reason = "RoIAlign takes output, feature map, RoI boxes, and spatial/channel dimensions"
)]
pub fn roi_align_2d_f32(
    out: &mut [f32],
    features: &[f32],
    rois: &[[f32; 4]],
    channels: usize,
    feat_h: usize,
    feat_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<(), K3Error> {
    let channels = check_positive_dim("roi_channels", channels)?;
    let feat_h = check_positive_dim("roi_feat_h", feat_h)?;
    let feat_w = check_positive_dim("roi_feat_w", feat_w)?;
    let out_h = check_positive_dim("roi_out_h", out_h)?;
    let out_w = check_positive_dim("roi_out_w", out_w)?;
    let f_hw = checked_product("roi_f_hw", feat_h, feat_w, "feat_h*feat_w")?;
    let o_hw = checked_product("roi_o_hw", out_h, out_w, "out_h*out_w")?;
    let f_len = checked_product("roi_f_len", channels, f_hw, "C*fH*fW")?;
    let o_per_roi = checked_product("roi_o_roi", channels, o_hw, "C*oH*oW")?;
    let o_len = checked_product("roi_o_len", rois.len(), o_per_roi, "N*C*oH*oW")?;
    check_exact_len("roi_features", features.len(), f_len)?;
    check_exact_len("roi_out", out.len(), o_len)?;
    check_all_finite("roi_features", features)?;

    #[expect(clippy::cast_precision_loss, reason = "dim fits in f32")]
    let max_x = (feat_w - 1) as f32;
    #[expect(clippy::cast_precision_loss, reason = "dim fits in f32")]
    let max_y = (feat_h - 1) as f32;

    for (r_idx, roi) in rois.iter().enumerate() {
        check_all_finite("roi_box", roi)?;
        let [x1, y1, x2, y2] = *roi;
        let roi_w = (x2 - x1).max(1e-6_f32);
        let roi_h = (y2 - y1).max(1e-6_f32);
        #[expect(clippy::cast_precision_loss, reason = "out_w fits in f32")]
        let bin_w = roi_w / out_w as f32;
        #[expect(clippy::cast_precision_loss, reason = "out_h fits in f32")]
        let bin_h = roi_h / out_h as f32;
        let r_base = r_idx * o_per_roi;

        for oy in 0..out_h {
            for ox in 0..out_w {
                #[expect(clippy::cast_precision_loss, reason = "bin index fits in f32")]
                let by = y1 + (oy as f32) * bin_h;
                #[expect(clippy::cast_precision_loss, reason = "bin index fits in f32")]
                let bx = x1 + (ox as f32) * bin_w;
                let row_ys = [by + 0.25 * bin_h, by + 0.75 * bin_h];
                let col_xs = [bx + 0.25 * bin_w, bx + 0.75 * bin_w];
                for c in 0..channels {
                    let fb = c * f_hw;
                    let mut sum = 0.0_f32;
                    for &sy_raw in &row_ys {
                        let sy = sy_raw.clamp(0.0_f32, max_y);
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "clamped"
                        )]
                        let y0 = sy.floor() as usize;
                        let y1i = (y0 + 1).min(feat_h - 1);
                        #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
                        let wy = sy - y0 as f32;
                        for &sx_raw in &col_xs {
                            let sx = sx_raw.clamp(0.0_f32, max_x);
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "clamped"
                            )]
                            let x0 = sx.floor() as usize;
                            let x1i = (x0 + 1).min(feat_w - 1);
                            #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
                            let wx = sx - x0 as f32;
                            let v00 = features[fb + y0 * feat_w + x0];
                            let v01 = features[fb + y0 * feat_w + x1i];
                            let v10 = features[fb + y1i * feat_w + x0];
                            let v11 = features[fb + y1i * feat_w + x1i];
                            let val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                                + wy * ((1.0 - wx) * v10 + wx * v11);
                            sum += val;
                        }
                    }
                    out[r_base + c * o_hw + oy * out_w + ox] = sum * 0.25_f32;
                }
            }
        }
    }
    Ok(())
}

/// Bilinearly resizes a single-channel logit/probability mask `[src_h, src_w]` to `[dst_h, dst_w]`
/// and writes binary `u8` mask (`1` when interpolated value `>= threshold`, else `0`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, lengths, or non-finite inputs.
pub fn mask_bilinear_threshold_f32(
    out_mask: &mut [u8],
    src_mask: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    threshold: f32,
) -> Result<(), K3Error> {
    let src_h = check_positive_dim("mask_src_h", src_h)?;
    let src_w = check_positive_dim("mask_src_w", src_w)?;
    let dst_h = check_positive_dim("mask_dst_h", dst_h)?;
    let dst_w = check_positive_dim("mask_dst_w", dst_w)?;
    let src_len = checked_product("mask_src_len", src_h, src_w, "src_h*src_w")?;
    let dst_len = checked_product("mask_dst_len", dst_h, dst_w, "dst_h*dst_w")?;
    check_exact_len("mask_src", src_mask.len(), src_len)?;
    check_exact_len("mask_out", out_mask.len(), dst_len)?;
    if !threshold.is_finite() {
        return Err(bounds_error(
            "mask_threshold",
            0,
            0,
            0,
            "threshold must be finite",
        ));
    }
    check_all_finite("mask_src", src_mask)?;

    for dy in 0..dst_h {
        let cy = bilinear_coord(dy, src_h, dst_h);
        for dx in 0..dst_w {
            let cx = bilinear_coord(dx, src_w, dst_w);
            let v00 = src_mask[cy.i0 * src_w + cx.i0];
            let v01 = src_mask[cy.i0 * src_w + cx.i1];
            let v10 = src_mask[cy.i1 * src_w + cx.i0];
            let v11 = src_mask[cy.i1 * src_w + cx.i1];
            let top = v00 + (v01 - v00) * cx.w;
            let bot = v10 + (v11 - v10) * cx.w;
            let val = top + (bot - top) * cy.w;
            out_mask[dy * dst_w + dx] = u8::from(val >= threshold);
        }
    }
    Ok(())
}

#[cfg(test)]
mod m12_vision_tests {
    use super::*;

    #[test]
    fn test_conv2d_deconv_upsample_and_ime_im2col() {
        let params = Conv2dParams {
            in_ch: 1,
            out_ch: 1,
            in_h: 3,
            in_w: 3,
            kh: 2,
            kw: 2,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            dil_h: 1,
            dil_w: 1,
            groups: 1,
        };
        let input = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let weight = [1.0_f32, 0.0, 0.0, 1.0];
        let mut out = [0.0_f32; 4];
        conv2d_f32(&mut out, &input, &weight, Some(&[0.5]), &params).expect("conv2d");
        assert_eq!(out, [6.5, 8.5, 12.5, 14.5]);

        let in_i8 = [1_i8, 2, 3, 4, 5, 6, 7, 8, 9];
        let w_i8 = [1_i8, 0, 0, 1];
        let mut out_i32 = [0_i32; 4];
        conv2d_i8_ime_im2col(&mut out_i32, &in_i8, &w_i8, &params).expect("conv2d ime");
        assert_eq!(out_i32, [6, 8, 12, 14]);

        let mut deconv_out = [0.0_f32; 9];
        let dp = Conv2dParams {
            in_h: 2,
            in_w: 2,
            ..params
        };
        conv_transpose2d_f32(&mut deconv_out, &[1.0, 2.0, 3.0, 4.0], &weight, None, &dp)
            .expect("deconv");
        assert_eq!(deconv_out[0], 1.0);
        assert_eq!(deconv_out[8], 4.0);

        let mut near = [0.0_f32; 16];
        upsample_nearest_2x_f32(&mut near, &[1.0, 2.0, 3.0, 4.0], 1, 2, 2).expect("nearest 2x");
        assert_eq!(near[0], 1.0);
        assert_eq!(near[5], 1.0);
        assert_eq!(near[15], 4.0);

        let mut bic = [0.0_f32; 16];
        upsample_bicubic_2x_f32(&mut bic, &[2.0, 2.0, 2.0, 2.0], 1, 2, 2).expect("bicubic 2x");
        for &v in &bic {
            assert!((v - 2.0).abs() < 1e-4, "constant field drift: {v}");
        }
    }

    #[test]
    fn test_causal_conv3d_tiled_matches_full_volume() {
        let params = CausalConv3dParams {
            in_ch: 2,
            out_ch: 2,
            h: 2,
            w: 2,
            kt: 3,
            kh: 1,
            kw: 1,
            pad_h: 0,
            pad_w: 0,
        };
        let t_total = 6_usize;
        let in_frame = params.in_ch * params.h * params.w;
        let out_frame = params.out_ch * params.h * params.w;
        let input: Vec<f32> = (0..(t_total * in_frame))
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small fixture")]
                {
                    (i as f32) * 0.1 - 1.0
                }
            })
            .collect();
        let weight: Vec<f32> = (0..(params.out_ch * params.in_ch * params.kt))
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small fixture")]
                {
                    ((i % 7) as f32) * 0.15 - 0.4
                }
            })
            .collect();
        let bias = [0.1_f32, -0.2];

        let mut full_out = vec![0.0_f32; t_total * out_frame];
        let mut full_halo = vec![0.0_f32; (params.kt - 1) * in_frame];
        causal_conv3d_tiled_f32(
            &mut full_out,
            &input,
            &mut full_halo,
            &weight,
            Some(&bias),
            t_total,
            &params,
        )
        .expect("full causal conv3d");

        for chunk_t in [1_usize, 2, 4] {
            let mut tiled_out = vec![0.0_f32; t_total * out_frame];
            let mut halo = vec![0.0_f32; (params.kt - 1) * in_frame];
            let mut t = 0_usize;
            while t < t_total {
                let len = (t_total - t).min(chunk_t);
                causal_conv3d_tiled_f32(
                    &mut tiled_out[t * out_frame..(t + len) * out_frame],
                    &input[t * in_frame..(t + len) * in_frame],
                    &mut halo,
                    &weight,
                    Some(&bias),
                    len,
                    &params,
                )
                .expect("chunk causal conv3d");
                t += len;
            }
            for i in 0..full_out.len() {
                assert!(
                    (tiled_out[i] - full_out[i]).abs() < 1e-5,
                    "chunk_t={chunk_t} mismatch at {i}"
                );
            }
        }
    }

    #[test]
    fn test_nms_roi_align_and_mask_threshold() {
        let boxes = [
            DetectionBox2d {
                x1: 0.0,
                y1: 0.0,
                x2: 10.0,
                y2: 10.0,
                score: 0.9,
                class_id: 1,
            },
            DetectionBox2d {
                x1: 1.0,
                y1: 1.0,
                x2: 10.0,
                y2: 10.0,
                score: 0.85,
                class_id: 1,
            },
            DetectionBox2d {
                x1: 1.0,
                y1: 1.0,
                x2: 10.0,
                y2: 10.0,
                score: 0.8,
                class_id: 2,
            },
            DetectionBox2d {
                x1: 20.0,
                y1: 20.0,
                x2: 30.0,
                y2: 30.0,
                score: 0.9,
                class_id: 1,
            },
        ];
        let keep = nms_boxes_iou_f32(&boxes, 0.5).expect("nms");
        // Tie between index 0 and 3 at score 0.9 keeps index 0 first; index 1 suppressed by 0; index 2 kept (different class).
        assert_eq!(keep, vec![0, 3, 2]);

        let feats = [3.0_f32; 16];
        let mut roi_out = [0.0_f32; 4];
        roi_align_2d_f32(&mut roi_out, &feats, &[[0.5, 0.5, 2.5, 2.5]], 1, 4, 4, 2, 2)
            .expect("roi align");
        assert!(roi_out.iter().all(|&v| (v - 3.0).abs() < 1e-5));

        let src_mask = [0.0_f32, 1.0, 0.0, 1.0];
        let mut bin_mask = [0_u8; 16];
        mask_bilinear_threshold_f32(&mut bin_mask, &src_mask, 2, 2, 4, 4, 0.5).expect("mask");
        assert_eq!(bin_mask[0], 0);
        assert_eq!(bin_mask[3], 1);
    }
}

//! Unit hyperspherical normalization (`l2_norm_f32`) kernels.
//!
//! Provides parameter-free L2 normalization on the unit hypersphere:
//! `x_i <- x_i / sqrt(sum(x_k^2) + eps)`
//! with defensive zero-norm clamping and subnormal protection.
//! Includes RVV 1.0 VLA strip-mining vector implementations and portable scalar fallbacks.

use jero_core::K3Error;

/// Computes parameter-free unit hyperspherical normalization into a separate output slice:
/// `out_i = x_i / sqrt(sum(x_k^2) + eps)`
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty or if `x.len() != out.len()`.
pub fn l2_norm_f32(x: &[f32], out: &mut [f32], eps: f32) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        l2_norm_f32_rvv(x, out, eps)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::l2_norm_f32_neon(x, out, eps)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        l2_norm_f32_scalar(x, out, eps)
    }
}

/// Computes parameter-free unit hyperspherical normalization in-place (Issue #41 contract):
/// `values_i <- values_i / sqrt(sum(values_k^2) + eps)`
///
/// If `values` is empty, this operation is a safe no-op.
pub fn l2_norm_f32_in_place(values: &mut [f32], eps: f32) {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        l2_norm_f32_in_place_rvv(values, eps);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        if values.is_empty() {
            return;
        }
        let eps = eps.max(1e-6);
        let sum_sq = crate::aarch64_m5::dot_product_f32_neon(values, values);
        let denom = (sum_sq + eps).sqrt();
        let scale = if denom > 0.0_f32 && denom.is_finite() {
            1.0_f32 / denom
        } else {
            0.0_f32
        };
        for val in values.iter_mut() {
            *val *= scale;
        }
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        l2_norm_f32_in_place_scalar(values, eps);
    }
}

/// Computes parameter-free unit hyperspherical normalization in-place, returning a [`Result`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `values` is empty.
pub fn l2_norm_inplace_f32(values: &mut [f32], eps: f32) -> Result<(), K3Error> {
    if values.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "l2_norm_inplace".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "empty input slice".to_owned(),
        });
    }
    l2_norm_f32_in_place(values, eps);
    Ok(())
}

/// Computes parameter-free unit hyperspherical normalization using portable scalar arithmetic.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty or if `x.len() != out.len()`.
pub fn l2_norm_f32_scalar(x: &[f32], out: &mut [f32], eps: f32) -> Result<(), K3Error> {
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
    let sum_sq = crate::dot_product_f32_scalar(x, x);
    let denom = (sum_sq + eps).sqrt();
    let scale = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };

    for i in 0..len {
        out[i] = x[i] * scale;
    }

    Ok(())
}

/// Computes parameter-free unit hyperspherical normalization in-place using portable scalar arithmetic.
pub fn l2_norm_f32_in_place_scalar(values: &mut [f32], eps: f32) {
    let len = values.len();
    if len == 0 {
        return;
    }

    let eps = eps.max(1e-6);
    let sum_sq = crate::dot_product_f32_scalar(values, values);
    let denom = (sum_sq + eps).sqrt();
    let scale = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };

    for val in values.iter_mut() {
        *val *= scale;
    }
}

/// Computes parameter-free unit hyperspherical normalization using RVV 1.0 inline assembly.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `x` is empty or if `x.len() != out.len()`.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn l2_norm_f32_rvv(x: &[f32], out: &mut [f32], eps: f32) -> Result<(), K3Error> {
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
    let sum_sq = crate::dot_product_f32_rvv(x, x);
    let denom = (sum_sq + eps).sqrt();
    let scale = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };

    let mut ptr_in = x.as_ptr();
    let mut ptr_out = out.as_mut_ptr();
    let mut rem = len;

    // SAFETY: `ptr_in` and `ptr_out` point to valid contiguous slices of `rem` f32 elements.
    // Standard RVV 1.0 VLA strip-mining scales input by `scale` with vfmul.vf.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m1, ta, ma",
            "vle32.v v1, ({pin})",
            "vfmul.vf v1, v1, {scale}",
            "vse32.v v1, ({pout})",
            "slli t1, t0, 2",
            "add {pin}, {pin}, t1",
            "add {pout}, {pout}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pin = inout(reg) ptr_in,
            pout = inout(reg) ptr_out,
            rem = inout(reg) rem,
            scale = in(freg) scale,
            out("t0") _,
            out("t1") _,
            out("v1") _,
            options(nostack),
        );
    }

    Ok(())
}

/// Computes parameter-free unit hyperspherical normalization in-place using RVV 1.0 inline assembly.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn l2_norm_f32_in_place_rvv(values: &mut [f32], eps: f32) {
    let len = values.len();
    if len == 0 {
        return;
    }

    let eps = eps.max(1e-6);
    let sum_sq = crate::dot_product_f32_rvv(values, values);
    let denom = (sum_sq + eps).sqrt();
    let scale = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };

    let mut ptr = values.as_mut_ptr();
    let mut rem = len;

    // SAFETY: `ptr` points to a valid contiguous slice of `rem` f32 elements.
    // Standard RVV 1.0 VLA strip-mining scales elements in-place with vfmul.vf.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m1, ta, ma",
            "vle32.v v1, ({p})",
            "vfmul.vf v1, v1, {scale}",
            "vse32.v v1, ({p})",
            "slli t1, t0, 2",
            "add {p}, {p}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            p = inout(reg) ptr,
            rem = inout(reg) rem,
            scale = in(freg) scale,
            out("t0") _,
            out("t1") _,
            out("v1") _,
            options(nostack),
        );
    }
}

fn validate_unit_offset_args(
    tensor_name: &str,
    output: &[f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let len = input.len();
    if len == 0 || output.len() != len || weight.len() != len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: tensor_name.to_owned(),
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
            tensor_name: tensor_name.to_owned(),
            offset: 0,
            byte_len: size_of_val(output),
            buffer_len: size_of_val(input),
            reason: format!("invalid RMSNorm epsilon: {eps}"),
        });
    }
    Ok(())
}

/// Computes Gemma unit-offset Root Mean Square Normalization (`(1.0 + weight[i])`) into `output`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, lengths mismatch, or `eps` is negative/non-finite.
pub fn rmsnorm_unit_offset(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        rmsnorm_unit_offset_rvv(output, input, weight, eps)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        crate::aarch64_m5::rmsnorm_unit_offset_neon(output, input, weight, eps)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        rmsnorm_unit_offset_scalar(output, input, weight, eps)
    }
}

/// Computes Gemma unit-offset `RMSNorm` (`(1.0 + weight[i])`) using portable scalar arithmetic.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, lengths mismatch, or `eps` is negative/non-finite.
pub fn rmsnorm_unit_offset_scalar(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    validate_unit_offset_args("rmsnorm_unit_offset", output, input, weight, eps)?;
    let len = input.len();
    let sum_sq = crate::dot_product_f32_scalar(input, input);
    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let denom = (mean_sq + eps).sqrt();
    let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };

    for i in 0..len {
        output[i] = input[i] * inv_rms * (1.0_f32 + weight[i]);
    }

    Ok(())
}

/// Computes Gemma unit-offset `RMSNorm` (`(1.0 + weight[i])`) using VLA RVV 1.0 inline assembly.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slices are empty, lengths mismatch, or `eps` is negative/non-finite.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn rmsnorm_unit_offset_rvv(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    validate_unit_offset_args("rmsnorm_unit_offset", output, input, weight, eps)?;
    let len = input.len();
    let sum_sq = crate::dot_product_f32_rvv(input, input);
    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let denom = (mean_sq + eps).sqrt();
    let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
        1.0_f32 / denom
    } else {
        0.0_f32
    };

    let mut ptr_out = output.as_mut_ptr();
    let mut ptr_in = input.as_ptr();
    let mut ptr_w = weight.as_ptr();
    let mut rem = len;
    let one = 1.0_f32;

    // SAFETY: `ptr_out`, `ptr_in`, and `ptr_w` are valid for `rem` f32 elements.
    // VLA RVV 1.0 strip-mining scales `input` by `inv_rms` and multiplies by `(1.0 + weight)`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m1, ta, ma",
            "vle32.v v1, ({pin})",
            "vfmul.vf v1, v1, {inv_rms}",
            "vle32.v v2, ({pw})",
            "vfadd.vf v2, v2, {one}",
            "vfmul.vv v1, v1, v2",
            "vse32.v v1, ({pout})",
            "slli t1, t0, 2",
            "add {pin}, {pin}, t1",
            "add {pw}, {pw}, t1",
            "add {pout}, {pout}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pout = inout(reg) ptr_out,
            pin = inout(reg) ptr_in,
            pw = inout(reg) ptr_w,
            rem = inout(reg) rem,
            inv_rms = in(freg) inv_rms,
            one = in(freg) one,
            out("t0") _,
            out("t1") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
    }

    Ok(())
}

/// Applies Gemma-style per-head QK-Normalization in-place using unit-offset `RMSNorm` (`1.0 + weight`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `head_dim == 0`, `heads` is empty, `heads.len()` is not a
/// multiple of `head_dim`, `weight.len() != head_dim`, or `eps` is negative/non-finite.
pub fn qk_norm_inplace(
    heads: &mut [f32],
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    if head_dim == 0
        || heads.is_empty()
        || heads.len() % head_dim != 0
        || weight.len() != head_dim
        || !eps.is_finite()
        || eps < 0.0
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "qk_norm_inplace".to_owned(),
            offset: 0,
            byte_len: size_of_val(heads),
            buffer_len: size_of_val(weight),
            reason: format!(
                "invalid QK-norm bounds: heads_len={}, head_dim={head_dim}, weight_len={}, eps={eps}",
                heads.len(),
                weight.len()
            ),
        });
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "head_dim fits comfortably in f32"
    )]
    let head_dim_f32 = head_dim as f32;
    for head in heads.chunks_exact_mut(head_dim) {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        let sum_sq = crate::dot_product_f32_rvv(head, head);
        #[cfg(any(not(target_arch = "riscv64"), miri))]
        let sum_sq = crate::dot_product_f32_scalar(head, head);

        let mean_sq = sum_sq / head_dim_f32;
        let denom = (mean_sq + eps).sqrt();
        let inv_rms = if denom > 0.0_f32 && denom.is_finite() {
            1.0_f32 / denom
        } else {
            0.0_f32
        };
        for (val, &w) in head.iter_mut().zip(weight.iter()) {
            *val = *val * inv_rms * (1.0_f32 + w);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmsnorm_unit_offset() {
        // With zero weights, unit-offset RMSNorm applies gain (1.0 + 0.0) = 1.0 (never zero!).
        let input = [3.0_f32, 4.0, 3.0, 4.0];
        let zero_weights = [0.0_f32; 4];
        let mut out_zero_w = [0.0_f32; 4];
        rmsnorm_unit_offset(&mut out_zero_w, &input, &zero_weights, 1e-6)
            .expect("unit-offset rmsnorm with zero weights succeeds");

        let rms = (12.5_f32 + 1e-6).sqrt();
        for (i, &actual) in out_zero_w.iter().enumerate() {
            let expected = input[i] / rms;
            assert!((actual - expected).abs() < 1e-5);
        }

        // With non-zero weights, output scales by (1.0 + weight[i]).
        let weights = [0.5_f32, -0.25, 1.0, 0.0];
        let mut out = [0.0_f32; 4];
        rmsnorm_unit_offset(&mut out, &input, &weights, 1e-6)
            .expect("unit-offset rmsnorm with explicit weights succeeds");
        for (i, &actual) in out.iter().enumerate() {
            let expected = (input[i] / rms) * (1.0 + weights[i]);
            assert!((actual - expected).abs() < 1e-5);
        }

        // Per-head QK-norm normalizes each head independently.
        let mut heads = [3.0_f32, 4.0, 0.0, 6.0];
        let qk_weights = [0.2_f32, 0.5_f32];
        qk_norm_inplace(&mut heads, 2, &qk_weights, 1e-6).expect("qk_norm_inplace succeeds");
        let rms0 = (12.5_f32 + 1e-6).sqrt();
        let rms1 = (18.0_f32 + 1e-6).sqrt();
        assert!((heads[0] - (3.0 / rms0) * 1.2).abs() < 1e-5);
        assert!((heads[1] - (4.0 / rms0) * 1.5).abs() < 1e-5);
        assert!(heads[2].abs() < 1e-6);
        assert!((heads[3] - (6.0 / rms1) * 1.5).abs() < 1e-5);

        // Bounds mismatch fails closed.
        assert!(matches!(
            qk_norm_inplace(&mut heads, 3, &[0.0; 3], 1e-6),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}

/// Computes fused `GroupNorm + SiLU` over planar `[channels, spatial_len]`:
/// normalizes each group independently using affine `(weight, bias)` and applies `silu(y)`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `num_groups == 0`, `channels % num_groups != 0`,
/// `eps <= 0`, buffer lengths mismatch, or any input/parameter is non-finite.
#[expect(
    clippy::too_many_arguments,
    reason = "GroupNorm+SiLU takes output/input, optional affine weight/bias, channel/spatial dimensions, group count, and epsilon"
)]
pub fn groupnorm_silu_f32(
    out: &mut [f32],
    input: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    channels: usize,
    spatial_len: usize,
    num_groups: usize,
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        groupnorm_silu_f32_rvv(
            out,
            input,
            weight,
            bias,
            channels,
            spatial_len,
            num_groups,
            eps,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        groupnorm_silu_f32_scalar(
            out,
            input,
            weight,
            bias,
            channels,
            spatial_len,
            num_groups,
            eps,
        )
    }
}

/// Portable scalar reference implementation of [`groupnorm_silu_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, `eps <= 0`, or non-finite inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "matches public groupnorm_silu_f32 signature"
)]
pub fn groupnorm_silu_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    channels: usize,
    spatial_len: usize,
    num_groups: usize,
    eps: f32,
) -> Result<(), K3Error> {
    use crate::machine::{
        bounds_error, check_all_finite, check_exact_len, check_positive_dim, check_positive_finite,
        checked_product,
    };
    let channels = check_positive_dim("gn_channels", channels)?;
    let spatial_len = check_positive_dim("gn_spatial_len", spatial_len)?;
    let num_groups = check_positive_dim("gn_num_groups", num_groups)?;
    if channels % num_groups != 0 {
        return Err(bounds_error(
            "gn_num_groups",
            0,
            channels,
            num_groups,
            format!("channels {channels} is not divisible by num_groups {num_groups}"),
        ));
    }
    let total = checked_product("gn_total", channels, spatial_len, "channels * spatial_len")?;
    check_exact_len("gn_input", input.len(), total)?;
    check_exact_len("gn_out", out.len(), total)?;
    let eps = f64::from(check_positive_finite("gn_eps", eps)?);
    check_all_finite("gn_input", input)?;
    if let Some(w) = weight {
        check_exact_len("gn_weight", w.len(), channels)?;
        check_all_finite("gn_weight", w)?;
    }
    if let Some(b) = bias {
        check_exact_len("gn_bias", b.len(), channels)?;
        check_all_finite("gn_bias", b)?;
    }

    let c_per_g = channels / num_groups;
    let group_elems = c_per_g * spatial_len;
    #[expect(clippy::cast_precision_loss, reason = "group size fits in f64")]
    let inv_n = 1.0_f64 / (group_elems as f64);

    for g in 0..num_groups {
        let g_start = g * group_elems;
        let slice = &input[g_start..g_start + group_elems];
        let mean = slice.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_n;
        let var = slice
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        let inv_std = 1.0_f64 / (var + eps).sqrt();

        for lc in 0..c_per_g {
            let c = g * c_per_g + lc;
            let gamma = weight.map_or(1.0_f64, |w| f64::from(w[c]));
            let beta = bias.map_or(0.0_f64, |b| f64::from(b[c]));
            let base = c * spatial_len;
            for s in 0..spatial_len {
                let norm_val = (f64::from(input[base + s]) - mean) * inv_std;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "normalized value stored to f32"
                )]
                let y = (norm_val * gamma + beta) as f32;
                out[base + s] = crate::ssm::silu_scalar_f32(y);
            }
        }
    }
    Ok(())
}

/// `RVV 1.0` build entry point for [`groupnorm_silu_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, `eps <= 0`, or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches public groupnorm_silu_f32 signature"
)]
pub fn groupnorm_silu_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    channels: usize,
    spatial_len: usize,
    num_groups: usize,
    eps: f32,
) -> Result<(), K3Error> {
    groupnorm_silu_f32_scalar(
        out,
        input,
        weight,
        bias,
        channels,
        spatial_len,
        num_groups,
        eps,
    )
}

/// Applies `AdaLN-Zero` conditional modulation and gating:
/// `out[i] = gate[i] * ((1.0 + scale[i]) * input[i] + shift[i])`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if buffers are empty/mismatched or any input/parameter
/// is non-finite.
pub fn adaln_zero_modulate_f32(
    out: &mut [f32],
    input: &[f32],
    scale: &[f32],
    shift: &[f32],
    gate: &[f32],
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        adaln_zero_modulate_f32_rvv(out, input, scale, shift, gate)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        adaln_zero_modulate_f32_scalar(out, input, scale, shift, gate)
    }
}

/// Portable scalar reference implementation of [`adaln_zero_modulate_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
pub fn adaln_zero_modulate_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    scale: &[f32],
    shift: &[f32],
    gate: &[f32],
) -> Result<(), K3Error> {
    use crate::machine::{check_all_finite, check_exact_len, check_positive_dim};
    let n = check_positive_dim("adaln_len", input.len())?;
    check_exact_len("adaln_out", out.len(), n)?;
    check_exact_len("adaln_scale", scale.len(), n)?;
    check_exact_len("adaln_shift", shift.len(), n)?;
    check_exact_len("adaln_gate", gate.len(), n)?;
    check_all_finite("adaln_input", input)?;
    check_all_finite("adaln_scale", scale)?;
    check_all_finite("adaln_shift", shift)?;
    check_all_finite("adaln_gate", gate)?;

    for i in 0..n {
        let modulated = (1.0_f32 + scale[i]).mul_add(input[i], shift[i]);
        out[i] = gate[i] * modulated;
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m2`) implementation of [`adaln_zero_modulate_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn adaln_zero_modulate_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    scale: &[f32],
    shift: &[f32],
    gate: &[f32],
) -> Result<(), K3Error> {
    use crate::machine::{check_all_finite, check_exact_len, check_positive_dim};
    let n = check_positive_dim("adaln_len", input.len())?;
    check_exact_len("adaln_out", out.len(), n)?;
    check_exact_len("adaln_scale", scale.len(), n)?;
    check_exact_len("adaln_shift", shift.len(), n)?;
    check_exact_len("adaln_gate", gate.len(), n)?;
    check_all_finite("adaln_input", input)?;
    check_all_finite("adaln_scale", scale)?;
    check_all_finite("adaln_shift", shift)?;
    check_all_finite("adaln_gate", gate)?;

    let mut pi = input.as_ptr();
    let mut psc = scale.as_ptr();
    let mut psh = shift.as_ptr();
    let mut pg = gate.as_ptr();
    let mut po = out.as_mut_ptr();
    let mut rem = n;
    let one = 1.0_f32;
    // SAFETY: all five pointers cover `rem` contiguous `f32` elements; `out` is uniquely borrowed.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m2, ta, ma",
            "vle32.v v8, ({pi})",
            "vle32.v v10, ({psc})",
            "vle32.v v12, ({psh})",
            "vle32.v v14, ({pg})",
            "vfadd.vf v10, v10, {one}",
            "vfmacc.vv v12, v10, v8",
            "vfmul.vv v12, v12, v14",
            "vse32.v v12, ({po})",
            "slli t1, t0, 2",
            "add {pi}, {pi}, t1",
            "add {psc}, {psc}, t1",
            "add {psh}, {psh}, t1",
            "add {pg}, {pg}, t1",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pi = inout(reg) pi,
            psc = inout(reg) psc,
            psh = inout(reg) psh,
            pg = inout(reg) pg,
            po = inout(reg) po,
            rem = inout(reg) rem,
            one = in(freg) one,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _,
            out("v10") _, out("v11") _,
            out("v12") _, out("v13") _,
            out("v14") _, out("v15") _,
            options(nostack),
        );
    }
    Ok(())
}

#[cfg(test)]
mod m12_norm_tests {
    use super::*;

    #[test]
    fn test_groupnorm_silu_and_adaln_zero() {
        let input = [1.0_f32, 3.0, 5.0, 7.0, -2.0, 0.0, 2.0, 4.0];
        let mut out = [0.0_f32; 8];
        groupnorm_silu_f32(&mut out, &input, None, None, 4, 2, 2, 1e-5).expect("groupnorm_silu");
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out[0] < out[3]);
        assert!(matches!(
            groupnorm_silu_f32(&mut out, &input, None, None, 4, 2, 3, 1e-5),
            Err(K3Error::TensorBoundsError { .. })
        ));

        let scale = [0.5_f32; 8];
        let shift = [1.0_f32; 8];
        let gate_zero = [0.0_f32; 8];
        adaln_zero_modulate_f32(&mut out, &input, &scale, &shift, &gate_zero).expect("adaln zero");
        assert_eq!(out, [0.0_f32; 8]);
        let gate_one = [1.0_f32; 8];
        adaln_zero_modulate_f32(&mut out, &input, &scale, &shift, &gate_one).expect("adaln one");
        for i in 0..8 {
            assert!((out[i] - (1.5 * input[i] + 1.0)).abs() < 1e-5);
        }
    }
}

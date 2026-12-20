//! Spatiotemporal diffusion, flow-matching, classifier-free guidance, and `O(N)` linear
//! attention kernels for `DiT` and `Sana`-style generative backbones.
//!
//! All public entry points provide portable scalar references and `VLEN`-agnostic `RVV 1.0`
//! (`e32, m4` / `e32, m2`) implementations compatible with both `VLEN = 256` and `VLEN = 1024`.
//! Invalid geometry, mismatched lengths, or non-finite parameters fail closed with
//! [`K3Error::TensorBoundsError`].

use jero_core::K3Error;

use crate::machine::{
    bounds_error, check_all_finite, check_exact_len, check_positive_dim, check_positive_finite,
    checked_product,
};

#[inline]
fn check_finite_scalar(name: &str, value: f32) -> Result<f32, K3Error> {
    if !value.is_finite() {
        return Err(bounds_error(
            name,
            0,
            0,
            0,
            format!("{name} must be finite, got {value}"),
        ));
    }
    Ok(value)
}

/// Applies one rectified-flow Euler denoising step:
/// `out[i] = x[i] + dt * velocity[i]`.
///
/// Dispatches to `euler_flow_step_f32_rvv` on `riscv64` (non-Miri) and
/// [`euler_flow_step_f32_scalar`] elsewhere.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if buffers are empty, lengths differ, `dt` is
/// non-finite, or any input value is non-finite.
pub fn euler_flow_step_f32(
    out: &mut [f32],
    x: &[f32],
    velocity: &[f32],
    dt: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        euler_flow_step_f32_rvv(out, x, velocity, dt)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        euler_flow_step_f32_scalar(out, x, velocity, dt)
    }
}

/// Portable scalar reference implementation of [`euler_flow_step_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
pub fn euler_flow_step_f32_scalar(
    out: &mut [f32],
    x: &[f32],
    velocity: &[f32],
    dt: f32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("euler_len", x.len())?;
    check_exact_len("euler_velocity", velocity.len(), n)?;
    check_exact_len("euler_out", out.len(), n)?;
    let dt = check_finite_scalar("euler_dt", dt)?;
    check_all_finite("euler_x", x)?;
    check_all_finite("euler_velocity", velocity)?;

    for i in 0..n {
        out[i] = velocity[i].mul_add(dt, x[i]);
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m4`) implementation of [`euler_flow_step_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn euler_flow_step_f32_rvv(
    out: &mut [f32],
    x: &[f32],
    velocity: &[f32],
    dt: f32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("euler_len", x.len())?;
    check_exact_len("euler_velocity", velocity.len(), n)?;
    check_exact_len("euler_out", out.len(), n)?;
    let dt = check_finite_scalar("euler_dt", dt)?;
    check_all_finite("euler_x", x)?;
    check_all_finite("euler_velocity", velocity)?;

    let mut px = x.as_ptr();
    let mut pv = velocity.as_ptr();
    let mut po = out.as_mut_ptr();
    let mut rem = n;
    // SAFETY: `px`, `pv`, and `po` each point to `rem` valid contiguous `f32` elements; `out` is
    // exclusively borrowed so it cannot alias `x` or `velocity`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({px})",
            "vle32.v v12, ({pv})",
            "vfmacc.vf v8, {dt}, v12",
            "vse32.v v8, ({po})",
            "slli t1, t0, 2",
            "add {px}, {px}, t1",
            "add {pv}, {pv}, t1",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            px = inout(reg) px,
            pv = inout(reg) pv,
            po = inout(reg) po,
            rem = inout(reg) rem,
            dt = in(freg) dt,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            options(nostack),
        );
    }
    Ok(())
}

/// Computes one `DPM-Solver++ 2M` multistep update in data-prediction parameterization:
///
/// - When `prev_model_out` is `None` (first step):
///   `out = (sigma_next / sigma_curr) * x - expm1(-h) * model_out`
/// - When `prev_model_out` is `Some(d_prev)` (second-order step with `h_prev > 0`):
///   `d_corr = (1 + 1 / (2 * r)) * model_out - (1 / (2 * r)) * d_prev`, `r = h_prev / h`,
///   `out = (sigma_next / sigma_curr) * x - expm1(-h) * d_corr`
///
/// where `h = ln(sigma_curr) - ln(sigma_next)`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if buffers mismatch/are empty, sigmas are non-positive
/// or non-finite, `h_prev` is non-positive/non-finite when `prev_model_out` is `Some`, or inputs
/// contain non-finite values.
pub fn dpm_solver_pp_2m_step_f32(
    out: &mut [f32],
    x: &[f32],
    model_out: &[f32],
    prev_model_out: Option<&[f32]>,
    sigma_curr: f32,
    sigma_next: f32,
    h_prev: Option<f32>,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        dpm_solver_pp_2m_step_f32_rvv(
            out,
            x,
            model_out,
            prev_model_out,
            sigma_curr,
            sigma_next,
            h_prev,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        dpm_solver_pp_2m_step_f32_scalar(
            out,
            x,
            model_out,
            prev_model_out,
            sigma_curr,
            sigma_next,
            h_prev,
        )
    }
}

fn dpm_solver_coeffs(
    sigma_curr: f32,
    sigma_next: f32,
    has_prev: bool,
    h_prev: Option<f32>,
) -> Result<(f32, f32, f32), K3Error> {
    let sc = check_positive_finite("dpm_sigma_curr", sigma_curr)?;
    let sn = check_finite_scalar("dpm_sigma_next", sigma_next)?;
    if sn < 0.0_f32 {
        return Err(bounds_error(
            "dpm_sigma_next",
            0,
            0,
            0,
            format!("dpm_sigma_next must be >= 0, got {sn}"),
        ));
    }
    // Terminal step directly emits the denoised prediction.
    if sn == 0.0_f32 {
        return Ok((0.0_f32, 1.0_f32, 0.0_f32));
    }

    let sig_c = f64::from(sc);
    let sig_n = f64::from(sn);
    let h = sig_c.ln() - sig_n.ln();
    if !h.is_finite() || h.abs() <= 1e-12_f64 {
        return Err(bounds_error(
            "dpm_h",
            0,
            0,
            0,
            format!("degenerate sigma step: sigma_curr={sc}, sigma_next={sn}"),
        ));
    }
    let alpha_x = sig_n / sig_c;
    let coeff_d = -(-h).exp_m1(); // 1 - exp(-h) = 1 - sigma_next/sigma_curr

    let (w_curr, w_prev) = if has_prev {
        let hp = check_positive_finite(
            "dpm_h_prev",
            h_prev.ok_or_else(|| {
                bounds_error(
                    "dpm_h_prev",
                    0,
                    0,
                    0,
                    "h_prev is required when prev_model_out is Some",
                )
            })?,
        )?;
        let r = f64::from(hp) / h;
        if !r.is_finite() || r.abs() <= 1e-12_f64 {
            return Err(bounds_error(
                "dpm_r",
                0,
                0,
                0,
                "invalid step ratio r = h_prev / h in DPM-Solver++ 2M",
            ));
        }
        let inv_2r = 0.5_f64 / r;
        (coeff_d * (1.0_f64 + inv_2r), -coeff_d * inv_2r)
    } else {
        (coeff_d, 0.0_f64)
    };

    #[expect(
        clippy::cast_possible_truncation,
        reason = "f64 coefficients computed accurately then narrowed to f32 for kernel execution"
    )]
    Ok((alpha_x as f32, w_curr as f32, w_prev as f32))
}

/// Portable scalar reference implementation of [`dpm_solver_pp_2m_step_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, sigmas, or non-finite inputs.
pub fn dpm_solver_pp_2m_step_f32_scalar(
    out: &mut [f32],
    x: &[f32],
    model_out: &[f32],
    prev_model_out: Option<&[f32]>,
    sigma_curr: f32,
    sigma_next: f32,
    h_prev: Option<f32>,
) -> Result<(), K3Error> {
    let n = check_positive_dim("dpm_len", x.len())?;
    check_exact_len("dpm_model_out", model_out.len(), n)?;
    check_exact_len("dpm_out", out.len(), n)?;
    check_all_finite("dpm_x", x)?;
    check_all_finite("dpm_model_out", model_out)?;
    if let Some(prev) = prev_model_out {
        check_exact_len("dpm_prev_model_out", prev.len(), n)?;
        check_all_finite("dpm_prev_model_out", prev)?;
    }

    let (alpha_x, w_curr, w_prev) =
        dpm_solver_coeffs(sigma_curr, sigma_next, prev_model_out.is_some(), h_prev)?;

    if let Some(prev) = prev_model_out {
        for i in 0..n {
            out[i] = w_prev.mul_add(prev[i], w_curr.mul_add(model_out[i], alpha_x * x[i]));
        }
    } else {
        for i in 0..n {
            out[i] = w_curr.mul_add(model_out[i], alpha_x * x[i]);
        }
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m2`) implementation of [`dpm_solver_pp_2m_step_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, sigmas, or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn dpm_solver_pp_2m_step_f32_rvv(
    out: &mut [f32],
    x: &[f32],
    model_out: &[f32],
    prev_model_out: Option<&[f32]>,
    sigma_curr: f32,
    sigma_next: f32,
    h_prev: Option<f32>,
) -> Result<(), K3Error> {
    let n = check_positive_dim("dpm_len", x.len())?;
    check_exact_len("dpm_model_out", model_out.len(), n)?;
    check_exact_len("dpm_out", out.len(), n)?;
    check_all_finite("dpm_x", x)?;
    check_all_finite("dpm_model_out", model_out)?;
    if let Some(prev) = prev_model_out {
        check_exact_len("dpm_prev_model_out", prev.len(), n)?;
        check_all_finite("dpm_prev_model_out", prev)?;
    }

    let (alpha_x, w_curr, w_prev) =
        dpm_solver_coeffs(sigma_curr, sigma_next, prev_model_out.is_some(), h_prev)?;

    let mut px = x.as_ptr();
    let mut pm = model_out.as_ptr();
    let mut po = out.as_mut_ptr();
    let mut rem = n;
    if let Some(prev) = prev_model_out {
        let mut pp = prev.as_ptr();
        // SAFETY: all four pointers cover `rem` valid `f32` elements; `out` is uniquely borrowed.
        unsafe {
            core::arch::asm!(
                "2:",
                "vsetvli t0, {rem}, e32, m2, ta, ma",
                "vle32.v v8, ({px})",
                "vle32.v v10, ({pm})",
                "vle32.v v12, ({pp})",
                "vfmul.vf v8, v8, {ax}",
                "vfmacc.vf v8, {wc}, v10",
                "vfmacc.vf v8, {wp}, v12",
                "vse32.v v8, ({po})",
                "slli t1, t0, 2",
                "add {px}, {px}, t1",
                "add {pm}, {pm}, t1",
                "add {pp}, {pp}, t1",
                "add {po}, {po}, t1",
                "sub {rem}, {rem}, t0",
                "bnez {rem}, 2b",
                px = inout(reg) px,
                pm = inout(reg) pm,
                pp = inout(reg) pp,
                po = inout(reg) po,
                rem = inout(reg) rem,
                ax = in(freg) alpha_x,
                wc = in(freg) w_curr,
                wp = in(freg) w_prev,
                out("t0") _, out("t1") _,
                out("v8") _, out("v9") _,
                out("v10") _, out("v11") _,
                out("v12") _, out("v13") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: `px`, `pm`, and `po` cover `rem` valid `f32` elements; `out` is uniquely borrowed.
        unsafe {
            core::arch::asm!(
                "2:",
                "vsetvli t0, {rem}, e32, m2, ta, ma",
                "vle32.v v8, ({px})",
                "vle32.v v10, ({pm})",
                "vfmul.vf v8, v8, {ax}",
                "vfmacc.vf v8, {wc}, v10",
                "vse32.v v8, ({po})",
                "slli t1, t0, 2",
                "add {px}, {px}, t1",
                "add {pm}, {pm}, t1",
                "add {po}, {po}, t1",
                "sub {rem}, {rem}, t0",
                "bnez {rem}, 2b",
                px = inout(reg) px,
                pm = inout(reg) pm,
                po = inout(reg) po,
                rem = inout(reg) rem,
                ax = in(freg) alpha_x,
                wc = in(freg) w_curr,
                out("t0") _, out("t1") _,
                out("v8") _, out("v9") _,
                out("v10") _, out("v11") _,
                options(nostack),
            );
        }
    }
    Ok(())
}

/// Blends unconditional and conditional predictions using Classifier-Free Guidance:
/// `out[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i])`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched buffers or non-finite inputs.
pub fn cfg_guidance_blend_f32(
    out: &mut [f32],
    uncond: &[f32],
    cond: &[f32],
    guidance_scale: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        cfg_guidance_blend_f32_rvv(out, uncond, cond, guidance_scale)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        cfg_guidance_blend_f32_scalar(out, uncond, cond, guidance_scale)
    }
}

/// Portable scalar reference implementation of [`cfg_guidance_blend_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched buffers or non-finite inputs.
pub fn cfg_guidance_blend_f32_scalar(
    out: &mut [f32],
    uncond: &[f32],
    cond: &[f32],
    guidance_scale: f32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("cfg_len", uncond.len())?;
    check_exact_len("cfg_cond", cond.len(), n)?;
    check_exact_len("cfg_out", out.len(), n)?;
    let scale = check_finite_scalar("cfg_guidance_scale", guidance_scale)?;
    check_all_finite("cfg_uncond", uncond)?;
    check_all_finite("cfg_cond", cond)?;

    for i in 0..n {
        let u = uncond[i];
        out[i] = (cond[i] - u).mul_add(scale, u);
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m4`) implementation of [`cfg_guidance_blend_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched buffers or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn cfg_guidance_blend_f32_rvv(
    out: &mut [f32],
    uncond: &[f32],
    cond: &[f32],
    guidance_scale: f32,
) -> Result<(), K3Error> {
    let n = check_positive_dim("cfg_len", uncond.len())?;
    check_exact_len("cfg_cond", cond.len(), n)?;
    check_exact_len("cfg_out", out.len(), n)?;
    let scale = check_finite_scalar("cfg_guidance_scale", guidance_scale)?;
    check_all_finite("cfg_uncond", uncond)?;
    check_all_finite("cfg_cond", cond)?;

    let mut pu = uncond.as_ptr();
    let mut pc = cond.as_ptr();
    let mut po = out.as_mut_ptr();
    let mut rem = n;
    // SAFETY: `pu`, `pc`, `po` each span `rem` valid `f32` elements; `out` is uniquely borrowed.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({pu})",
            "vle32.v v12, ({pc})",
            "vfsub.vv v12, v12, v8",
            "vfmacc.vf v8, {s}, v12",
            "vse32.v v8, ({po})",
            "slli t1, t0, 2",
            "add {pu}, {pu}, t1",
            "add {pc}, {pc}, t1",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pu = inout(reg) pu,
            pc = inout(reg) pc,
            po = inout(reg) po,
            rem = inout(reg) rem,
            s = in(freg) scale,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            options(nostack),
        );
    }
    Ok(())
}

/// Evaluates `ReLU`-kernelized `O(N)` linear attention used by `Sana DiT`:
///
/// ```text
/// phi(x) = max(x, 0)
/// KV     = sum_{j=0}^{N-1} phi(K[j])^T V[j]     (in f64 for numerical stability)
/// z_k    = sum_{j=0}^{N-1} phi(K[j])            (in f64)
/// out[i] = (phi(Q[i]) * KV) / max(phi(Q[i]) . z_k, eps)
/// ```
///
/// Layouts are row-major `[seq_len, head_dim]` for `q`, `k`, `v`, and `out`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero or overflow, buffer lengths
/// mismatch, `eps <= 0` / non-finite, or any input value is non-finite.
pub fn linear_attention_dit_f32(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        linear_attention_dit_f32_rvv(out, q, k, v, seq_len, head_dim, eps)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        linear_attention_dit_f32_scalar(out, q, k, v, seq_len, head_dim, eps)
    }
}

/// Portable scalar reference implementation of [`linear_attention_dit_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, `eps <= 0`, or non-finite values.
pub fn linear_attention_dit_f32_scalar(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), K3Error> {
    let seq_len = check_positive_dim("lin_attn_seq_len", seq_len)?;
    let head_dim = check_positive_dim("lin_attn_head_dim", head_dim)?;
    let total = checked_product("lin_attn_total", seq_len, head_dim, "seq_len * head_dim")?;
    let d2 = checked_product("lin_attn_kv", head_dim, head_dim, "head_dim * head_dim")?;
    check_exact_len("lin_attn_q", q.len(), total)?;
    check_exact_len("lin_attn_k", k.len(), total)?;
    check_exact_len("lin_attn_v", v.len(), total)?;
    check_exact_len("lin_attn_out", out.len(), total)?;
    let eps = f64::from(check_positive_finite("lin_attn_eps", eps)?);
    check_all_finite("lin_attn_q", q)?;
    check_all_finite("lin_attn_k", k)?;
    check_all_finite("lin_attn_v", v)?;

    let mut kv = vec![0.0_f64; d2];
    let mut k_sum = vec![0.0_f64; head_dim];

    for t in 0..seq_len {
        let k_row = &k[t * head_dim..(t + 1) * head_dim];
        let v_row = &v[t * head_dim..(t + 1) * head_dim];
        for r in 0..head_dim {
            let kr = f64::from(k_row[r].max(0.0_f32));
            if kr == 0.0_f64 {
                continue;
            }
            k_sum[r] += kr;
            let kv_slice = &mut kv[r * head_dim..(r + 1) * head_dim];
            for c in 0..head_dim {
                kv_slice[c] += kr * f64::from(v_row[c]);
            }
        }
    }

    let mut num = vec![0.0_f64; head_dim];
    for t in 0..seq_len {
        let q_row = &q[t * head_dim..(t + 1) * head_dim];
        let out_row = &mut out[t * head_dim..(t + 1) * head_dim];
        num.fill(0.0_f64);
        let mut denom = 0.0_f64;
        for r in 0..head_dim {
            let qr = f64::from(q_row[r].max(0.0_f32));
            if qr == 0.0_f64 {
                continue;
            }
            denom += qr * k_sum[r];
            let kv_row = &kv[r * head_dim..(r + 1) * head_dim];
            for c in 0..head_dim {
                num[c] += qr * kv_row[c];
            }
        }
        let inv_denom = 1.0_f64 / denom.max(eps);
        for c in 0..head_dim {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ratio accumulated in f64 then stored to f32 output buffer"
            )]
            {
                out_row[c] = (num[c] * inv_denom) as f32;
            }
        }
    }

    Ok(())
}

/// `RVV 1.0` (`VLA` `e64, m2` accumulation / `e32, m2` `ReLU` feature map) implementation of
/// [`linear_attention_dit_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, `eps <= 0`, or non-finite values.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
#[expect(
    clippy::too_many_lines,
    reason = "two-pass RVV e64,m2 KV accumulation and query projection loops"
)]
pub fn linear_attention_dit_f32_rvv(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), K3Error> {
    let seq_len = check_positive_dim("lin_attn_seq_len", seq_len)?;
    let head_dim = check_positive_dim("lin_attn_head_dim", head_dim)?;
    let total = checked_product("lin_attn_total", seq_len, head_dim, "seq_len * head_dim")?;
    let d2 = checked_product("lin_attn_kv", head_dim, head_dim, "head_dim * head_dim")?;
    check_exact_len("lin_attn_q", q.len(), total)?;
    check_exact_len("lin_attn_k", k.len(), total)?;
    check_exact_len("lin_attn_v", v.len(), total)?;
    check_exact_len("lin_attn_out", out.len(), total)?;
    let eps = f64::from(check_positive_finite("lin_attn_eps", eps)?);
    check_all_finite("lin_attn_q", q)?;
    check_all_finite("lin_attn_k", k)?;
    check_all_finite("lin_attn_v", v)?;

    let mut kv = vec![0.0_f64; d2];
    let mut k_sum = vec![0.0_f64; head_dim];
    let mut v_f64 = vec![0.0_f64; head_dim];

    for t in 0..seq_len {
        let k_row = &k[t * head_dim..(t + 1) * head_dim];
        let v_row = &v[t * head_dim..(t + 1) * head_dim];
        for c in 0..head_dim {
            v_f64[c] = f64::from(v_row[c]);
        }
        for r in 0..head_dim {
            let kr = f64::from(k_row[r].max(0.0_f32));
            if kr == 0.0_f64 {
                continue;
            }
            k_sum[r] += kr;
            let mut pkv = kv[r * head_dim..(r + 1) * head_dim].as_mut_ptr();
            let mut pv = v_f64.as_ptr();
            let mut rem = head_dim;
            // SAFETY: `pkv` and `pv` cover `rem` contiguous `f64` elements with no aliasing.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "vsetvli t0, {rem}, e64, m2, ta, ma",
                    "vle64.v v8, ({pkv})",
                    "vle64.v v10, ({pv})",
                    "vfmacc.vf v8, {kr}, v10",
                    "vse64.v v8, ({pkv})",
                    "slli t1, t0, 3",
                    "add {pkv}, {pkv}, t1",
                    "add {pv}, {pv}, t1",
                    "sub {rem}, {rem}, t0",
                    "bnez {rem}, 2b",
                    pkv = inout(reg) pkv,
                    pv = inout(reg) pv,
                    rem = inout(reg) rem,
                    kr = in(freg) kr,
                    out("t0") _, out("t1") _,
                    out("v8") _, out("v9") _,
                    out("v10") _, out("v11") _,
                    options(nostack),
                );
            }
        }
    }

    let mut num = vec![0.0_f64; head_dim];
    for t in 0..seq_len {
        let q_row = &q[t * head_dim..(t + 1) * head_dim];
        let out_row = &mut out[t * head_dim..(t + 1) * head_dim];
        num.fill(0.0_f64);
        let mut denom = 0.0_f64;
        for r in 0..head_dim {
            let qr = f64::from(q_row[r].max(0.0_f32));
            if qr == 0.0_f64 {
                continue;
            }
            denom += qr * k_sum[r];
            let mut p_num = num.as_mut_ptr();
            let mut pkv = kv[r * head_dim..(r + 1) * head_dim].as_ptr();
            let mut rem = head_dim;
            // SAFETY: `p_num` and `pkv` cover `rem` contiguous `f64` elements with no aliasing.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "vsetvli t0, {rem}, e64, m2, ta, ma",
                    "vle64.v v8, ({pnum})",
                    "vle64.v v10, ({pkv})",
                    "vfmacc.vf v8, {qr}, v10",
                    "vse64.v v8, ({pnum})",
                    "slli t1, t0, 3",
                    "add {pnum}, {pnum}, t1",
                    "add {pkv}, {pkv}, t1",
                    "sub {rem}, {rem}, t0",
                    "bnez {rem}, 2b",
                    pnum = inout(reg) p_num,
                    pkv = inout(reg) pkv,
                    rem = inout(reg) rem,
                    qr = in(freg) qr,
                    out("t0") _, out("t1") _,
                    out("v8") _, out("v9") _,
                    out("v10") _, out("v11") _,
                    options(nostack),
                );
            }
        }
        let inv_denom = 1.0_f64 / denom.max(eps);
        for c in 0..head_dim {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ratio accumulated in f64 then stored to f32 output buffer"
            )]
            {
                out_row[c] = (num[c] * inv_denom) as f32;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_euler_flow_and_cfg_guidance() {
        // Integrate dx/dt = -x from x(0) = 1.0 using 100 Euler steps to t = 1.0.
        let mut x = [1.0_f32; 7];
        let mut next = [0.0_f32; 7];
        let dt = 0.01_f32;
        for _ in 0..100 {
            let v: Vec<f32> = x.iter().map(|&val| -val).collect();
            euler_flow_step_f32(&mut next, &x, &v, dt).expect("euler step");
            x = next;
        }
        let expected = (-1.0_f32).exp();
        for &val in &x {
            assert!(
                (val - expected).abs() < 3e-3,
                "got {val}, expected {expected}"
            );
        }

        let uncond = [1.0_f32, -2.0, 0.5, 4.0, 3.0];
        let cond = [3.0_f32, 0.0, -1.5, 4.0, 7.0];
        let mut out = [0.0_f32; 5];
        cfg_guidance_blend_f32(&mut out, &uncond, &cond, 7.5).expect("cfg blend");
        for i in 0..5 {
            let exp = uncond[i] + 7.5 * (cond[i] - uncond[i]);
            assert!((out[i] - exp).abs() < 1e-5);
        }

        assert!(matches!(
            euler_flow_step_f32(&mut next, &x, &[f32::NAN; 7], 0.1),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn test_dpm_solver_pp_2m_exact_linear_trajectory() {
        // Under data prediction x_0 = c (constant), DPM-Solver++ 2M is exact on both order 1 and 2.
        let x0 = [1.2_f32, -0.7, 3.4, 0.0, 2.5];
        let s_curr = 1.0_f32;
        let s_mid = 0.5_f32;
        let s_end = 0.2_f32;
        let eps = [0.3_f32, -0.4, 0.2, 0.8, -0.1];

        let x_s0: Vec<f32> = x0.iter().zip(&eps).map(|(c, e)| c + s_curr * e).collect();
        let mut x_s1 = [0.0_f32; 5];
        dpm_solver_pp_2m_step_f32(&mut x_s1, &x_s0, &x0, None, s_curr, s_mid, None)
            .expect("dpm first-order step");
        for i in 0..5 {
            let expected = x0[i] + s_mid * eps[i];
            assert!((x_s1[i] - expected).abs() < 1e-5);
        }

        let h0 = s_curr.ln() - s_mid.ln();
        let mut x_s2 = [0.0_f32; 5];
        dpm_solver_pp_2m_step_f32(&mut x_s2, &x_s1, &x0, Some(&x0), s_mid, s_end, Some(h0))
            .expect("dpm second-order step");
        for i in 0..5 {
            let expected = x0[i] + s_end * eps[i];
            assert!((x_s2[i] - expected).abs() < 1e-5);
        }

        // Terminal sigma_next == 0 outputs denoised prediction directly.
        let mut x_end = [0.0_f32; 5];
        dpm_solver_pp_2m_step_f32(&mut x_end, &x_s2, &x0, Some(&x0), s_end, 0.0, Some(h0))
            .expect("dpm terminal step");
        for i in 0..5 {
            assert!((x_end[i] - x0[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_linear_attention_matches_naive_quadratic() {
        let seq_len = 9;
        let head_dim = 5;
        let eps = 1e-6_f32;
        let mut q = vec![0.0_f32; seq_len * head_dim];
        let mut k = vec![0.0_f32; seq_len * head_dim];
        let mut v = vec![0.0_f32; seq_len * head_dim];
        for i in 0..q.len() {
            #[expect(clippy::cast_precision_loss, reason = "small test fixture indices")]
            let fi = i as f32;
            q[i] = (fi * 0.37).sin();
            k[i] = (fi * 0.53 + 0.2).cos();
            v[i] = (fi * 0.19 - 0.5).sin() * 2.0;
        }

        let mut out = vec![0.0_f32; seq_len * head_dim];
        linear_attention_dit_f32(&mut out, &q, &k, &v, seq_len, head_dim, eps)
            .expect("linear attention");

        // Compare against naive O(N^2) kernelized attention.
        for i in 0..seq_len {
            let mut denom = 0.0_f64;
            let mut num = vec![0.0_f64; head_dim];
            for j in 0..seq_len {
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    let qd = f64::from(q[i * head_dim + d].max(0.0));
                    let kd = f64::from(k[j * head_dim + d].max(0.0));
                    dot += qd * kd;
                }
                denom += dot;
                for d in 0..head_dim {
                    num[d] += dot * f64::from(v[j * head_dim + d]);
                }
            }
            let inv = 1.0_f64 / denom.max(f64::from(eps));
            for d in 0..head_dim {
                #[expect(clippy::cast_possible_truncation, reason = "reference check cast")]
                let exp = (num[d] * inv) as f32;
                assert!((out[i * head_dim + d] - exp).abs() < 1e-4);
            }
        }
    }
}

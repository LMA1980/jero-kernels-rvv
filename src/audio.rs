//! Whisper audio DSP preprocessing (`hann_window_f32`, `rfft_power_spectrum_512_f32`,
//! `log_mel_spectrogram_whisper_f32`) and `Conv1D(k=3, padding=1) + GELU` encoder stem kernels
//! with `RVV 1.0` and portable scalar fallbacks.

use core::f64::consts::PI;
use jero_core::K3Error;

use crate::machine::{
    bounds_error, check_all_finite, check_exact_len, check_positive_dim, checked_product,
};
use crate::swiglu::gelu_scalar_f32;

/// Whisper STFT frame / Hann window length in samples (`25 ms` at `16 kHz`).
pub const WHISPER_N_FFT: usize = 400;

/// Radix-2 FFT transform length used to evaluate zero-padded Whisper STFT frames.
pub const WHISPER_FFT_POINTS: usize = 512;

/// Whisper hop length in samples (`10 ms` at `16 kHz`).
pub const WHISPER_HOP_LENGTH: usize = 160;

/// Standard Whisper STFT unique real-FFT frequency bin count (`400 / 2 + 1`).
pub const WHISPER_N_BINS_201: usize = 201;

/// Full 512-point real-FFT unique frequency bin count (`512 / 2 + 1`).
pub const WHISPER_N_BINS_257: usize = 257;

/// Evaluates the periodic Hann window `w[n] = 0.5 * (1 - cos(2 * pi * n / n_fft))` for
/// `n in 0..n_fft` into `out`.
///
/// Dispatches to `hann_window_f32_rvv` on `riscv64` targets and [`hann_window_f32_scalar`]
/// elsewhere or under Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `n_fft == 0` or `out.len() != n_fft`.
pub fn hann_window_f32(out: &mut [f32], n_fft: usize) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        hann_window_f32_rvv(out, n_fft)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        hann_window_f32_scalar(out, n_fft)
    }
}

/// Portable scalar reference implementation of [`hann_window_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `n_fft == 0` or `out.len() != n_fft`.
pub fn hann_window_f32_scalar(out: &mut [f32], n_fft: usize) -> Result<(), K3Error> {
    let n_fft = check_positive_dim("hann_n_fft", n_fft)?;
    check_exact_len("hann_out", out.len(), n_fft)?;

    #[expect(
        clippy::cast_precision_loss,
        reason = "FFT length fits losslessly within f64 exact integer range"
    )]
    let denom = n_fft as f64;
    for (n, slot) in out.iter_mut().enumerate() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sample index fits losslessly within f64 exact integer range"
        )]
        let theta = 2.0_f64 * PI * (n as f64) / denom;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Hann coefficient lies strictly in [0.0, 1.0]"
        )]
        {
            *slot = (0.5_f64 * (1.0_f64 - theta.cos())) as f32;
        }
    }

    Ok(())
}

/// `RVV 1.0` (`VLA` `vfrsub.vf` + `vfmul.vf`) implementation of [`hann_window_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `n_fft == 0` or `out.len() != n_fft`.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn hann_window_f32_rvv(out: &mut [f32], n_fft: usize) -> Result<(), K3Error> {
    let n_fft = check_positive_dim("hann_n_fft", n_fft)?;
    check_exact_len("hann_out", out.len(), n_fft)?;

    #[expect(
        clippy::cast_precision_loss,
        reason = "FFT length fits losslessly within f64 exact integer range"
    )]
    let denom = n_fft as f64;
    for (n, slot) in out.iter_mut().enumerate() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sample index fits losslessly within f64 exact integer range"
        )]
        let theta = 2.0_f64 * PI * (n as f64) / denom;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "1.0 - cos(theta) lies strictly in [0.0, 2.0]"
        )]
        {
            *slot = (1.0_f64 - theta.cos()) as f32;
        }
    }

    let mut po = out.as_mut_ptr();
    let mut rem = n_fft;
    // SAFETY: `po` covers `rem` contiguous `f32` elements; `vfmul.vf` scales by `0.5`
    // in VLA `e32, m4` strips without `f32` cancellation near `cos = 1.0`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({po})",
            "vfmul.vf v8, v8, {half}",
            "vse32.v v8, ({po})",
            "slli t1, t0, 2",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            po = inout(reg) po,
            rem = inout(reg) rem,
            half = in(freg) 0.5_f32,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }

    Ok(())
}

fn fft_512_power_bins(
    re: &mut [f32; WHISPER_FFT_POINTS],
    im: &mut [f32; WHISPER_FFT_POINTS],
    out_bins: &mut [f32],
) {
    // 9-bit bit-reversal permutation over 512 elements.
    for i in 0..WHISPER_FFT_POINTS {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "i < 512 fits in u16; reversing 16 bits and shifting by 7 yields 9-bit reversal"
        )]
        let j = usize::from((i as u16).reverse_bits() >> 7);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // 9 radix-2 Cooley-Tukey decimation-in-time butterfly stages.
    for stage in 1..=9_u32 {
        let m = 1_usize << stage;
        let half = m >> 1;
        #[expect(
            clippy::cast_precision_loss,
            reason = "radix-2 stage width <= 512 fits losslessly in f64"
        )]
        let m_f64 = m as f64;
        for j in 0..half {
            #[expect(
                clippy::cast_precision_loss,
                reason = "butterfly index < 256 fits losslessly in f64"
            )]
            let angle = -2.0_f64 * PI * (j as f64) / m_f64;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "unit-circle twiddle factor fits in f32"
            )]
            let w_re = angle.cos() as f32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "unit-circle twiddle factor fits in f32"
            )]
            let w_im = angle.sin() as f32;

            let mut k = 0_usize;
            while k < WHISPER_FFT_POINTS {
                let i1 = k + j;
                let i2 = i1 + half;
                let r2 = re[i2];
                let im2 = im[i2];
                let t_re = w_re * r2 - w_im * im2;
                let t_im = w_re * im2 + w_im * r2;
                let u_re = re[i1];
                let u_im = im[i1];
                re[i1] = u_re + t_re;
                im[i1] = u_im + t_im;
                re[i2] = u_re - t_re;
                im[i2] = u_im - t_im;
                k += m;
            }
        }
    }

    for (k, bin_slot) in out_bins.iter_mut().enumerate() {
        let r = re[k];
        let x = im[k];
        *bin_slot = r * r + x * x;
    }
}

/// Computes an authentic radix-2 Cooley-Tukey 512-point real `FFT` on a zero-padded
/// 400-sample windowed frame, writing the first `201` power spectrum bins (`|X[k]|^2`) into
/// `out_bins_201` without heap allocation.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `windowed_frame_400.len() != 400`,
/// `out_bins_201.len() != 201`, or any input sample is non-finite.
pub fn rfft_power_spectrum_512_f32(
    out_bins_201: &mut [f32],
    windowed_frame_400: &[f32],
) -> Result<(), K3Error> {
    check_exact_len(
        "rfft_windowed_frame_400",
        windowed_frame_400.len(),
        WHISPER_N_FFT,
    )?;
    check_exact_len("rfft_out_bins_201", out_bins_201.len(), WHISPER_N_BINS_201)?;
    check_all_finite("rfft_windowed_frame_400", windowed_frame_400)?;

    let mut re = [0.0_f32; WHISPER_FFT_POINTS];
    let mut im = [0.0_f32; WHISPER_FFT_POINTS];
    re[..WHISPER_N_FFT].copy_from_slice(windowed_frame_400);
    fft_512_power_bins(&mut re, &mut im, out_bins_201);

    Ok(())
}

fn validate_log_mel_args(
    out_mel: &[f32],
    pcm_16khz: &[f32],
    mel_filters: &[f32],
    n_mels: usize,
    n_frames: usize,
) -> Result<usize, K3Error> {
    if n_mels != 80 && n_mels != 128 {
        return Err(bounds_error(
            "whisper_n_mels",
            0,
            n_mels,
            128,
            format!("Whisper log-mel expects n_mels in {{80, 128}}, got {n_mels}"),
        ));
    }
    let n_frames = check_positive_dim("whisper_n_frames", n_frames)?;
    let out_elems = checked_product("whisper_out_mel", n_mels, n_frames, "n_mels * n_frames")?;
    check_exact_len("whisper_out_mel", out_mel.len(), out_elems)?;

    let min_pcm = checked_product(
        "whisper_pcm_16khz",
        n_frames,
        WHISPER_HOP_LENGTH,
        "n_frames * 160",
    )?;
    if pcm_16khz.len() < min_pcm {
        return Err(bounds_error(
            "whisper_pcm_16khz",
            0,
            min_pcm.saturating_mul(size_of::<f32>()),
            size_of_val(pcm_16khz),
            format!(
                "pcm_16khz length {} is shorter than required {} samples for {n_frames} frames",
                pcm_16khz.len(),
                min_pcm
            ),
        ));
    }

    let expected_201 = n_mels * WHISPER_N_BINS_201;
    let expected_257 = n_mels * WHISPER_N_BINS_257;
    let n_bins = if mel_filters.len() == expected_201 {
        WHISPER_N_BINS_201
    } else if mel_filters.len() == expected_257 {
        WHISPER_N_BINS_257
    } else {
        return Err(bounds_error(
            "whisper_mel_filters",
            0,
            expected_201.saturating_mul(size_of::<f32>()),
            size_of_val(mel_filters),
            format!(
                "mel_filters length {} must equal {expected_201} ([{n_mels}, 201]) or {expected_257} ([{n_mels}, 257])",
                mel_filters.len()
            ),
        ));
    };

    check_all_finite("whisper_pcm_16khz", pcm_16khz)?;
    check_all_finite("whisper_mel_filters", mel_filters)?;

    Ok(n_bins)
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_mul_slices_f32(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let mut rem = dst.len().min(a.len()).min(b.len());
    if rem == 0 {
        return;
    }
    let mut pd = dst.as_mut_ptr();
    let mut pa = a.as_ptr();
    let mut pb = b.as_ptr();
    // SAFETY: `pd`, `pa`, and `pb` point to valid slices of length `rem` (`dst` does not alias inputs).
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({pa})",
            "vle32.v v12, ({pb})",
            "vfmul.vv v8, v8, v12",
            "vse32.v v8, ({pd})",
            "slli t1, t0, 2",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "add {pd}, {pd}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pa = inout(reg) pa,
            pb = inout(reg) pb,
            pd = inout(reg) pd,
            rem = inout(reg) rem,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_max_f32(data: &[f32]) -> f32 {
    if data.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut p = data.as_ptr();
    let mut rem = data.len();
    let max_val: f32;
    // SAFETY: `p` covers `rem` readable `f32` elements; `vfredmax.vs` reduces across VLA `e32, m1`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.s.f v0, {ninf}",
            "2:",
            "vsetvli t0, {rem}, e32, m1, ta, ma",
            "vle32.v v8, ({p})",
            "vfredmax.vs v0, v8, v0",
            "slli t1, t0, 2",
            "add {p}, {p}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {maxv}, v0",
            p = inout(reg) p,
            rem = inout(reg) rem,
            ninf = in(freg) f32::NEG_INFINITY,
            maxv = out(freg) max_val,
            out("t0") _, out("t1") _,
            out("v0") _, out("v8") _,
            options(nostack, readonly),
        );
    }
    max_val
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_whisper_clamp_scale_inplace(out_mel: &mut [f32], min_floor: f32) {
    let mut rem = out_mel.len();
    if rem == 0 {
        return;
    }
    let mut po = out_mel.as_mut_ptr();
    // SAFETY: `po` covers `rem` contiguous writable `f32` elements.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({po})",
            "vfmax.vf v8, v8, {floor}",
            "vfadd.vf v8, v8, {four}",
            "vfmul.vf v8, v8, {quarter}",
            "vse32.v v8, ({po})",
            "slli t1, t0, 2",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            po = inout(reg) po,
            rem = inout(reg) rem,
            floor = in(freg) min_floor,
            four = in(freg) 4.0_f32,
            quarter = in(freg) 0.25_f32,
            out("t0") _, out("t1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
}

/// Computes Whisper log-mel spectrogram `[n_mels, n_frames]` from 16 kHz PCM samples using
/// `n_fft = 400`, `hop = 160`, 512-point radix-2 FFT power bins, `log10(max(energy, 1e-10))`,
/// dynamic-range clamping (`>= max_val - 8.0`), and `(x + 4.0) / 4.0` normalization.
///
/// Supports `n_mels` of `80` or `128` and filterbanks shaped `[n_mels, 201]` or `[n_mels, 257]`.
///
/// Dispatches to `log_mel_spectrogram_whisper_f32_rvv` on `riscv64` targets and
/// [`log_mel_spectrogram_whisper_f32_scalar`] elsewhere or under Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `n_mels` is not `80` or `128`, `n_frames == 0`,
/// dimensions overflow `usize`, slices mismatch, `pcm_16khz.len() < n_frames * 160`, or inputs
/// contain non-finite values.
pub fn log_mel_spectrogram_whisper_f32(
    out_mel: &mut [f32],
    pcm_16khz: &[f32],
    mel_filters: &[f32],
    n_mels: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        log_mel_spectrogram_whisper_f32_rvv(out_mel, pcm_16khz, mel_filters, n_mels, n_frames)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        log_mel_spectrogram_whisper_f32_scalar(out_mel, pcm_16khz, mel_filters, n_mels, n_frames)
    }
}

/// Portable scalar reference implementation of [`log_mel_spectrogram_whisper_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `n_mels`, zero/overflow dimensions, slice
/// mismatches, or non-finite inputs.
pub fn log_mel_spectrogram_whisper_f32_scalar(
    out_mel: &mut [f32],
    pcm_16khz: &[f32],
    mel_filters: &[f32],
    n_mels: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    let n_bins = validate_log_mel_args(out_mel, pcm_16khz, mel_filters, n_mels, n_frames)?;

    let mut hann = [0.0_f32; WHISPER_N_FFT];
    hann_window_f32_scalar(&mut hann, WHISPER_N_FFT)?;

    let mut raw_frame = [0.0_f32; WHISPER_N_FFT];
    let mut windowed = [0.0_f32; WHISPER_N_FFT];
    let mut re = [0.0_f32; WHISPER_FFT_POINTS];
    let mut im = [0.0_f32; WHISPER_FFT_POINTS];
    let mut power = [0.0_f32; WHISPER_N_BINS_257];

    let mut max_val = f32::NEG_INFINITY;
    for frame_idx in 0..n_frames {
        let start = frame_idx * WHISPER_HOP_LENGTH;
        let avail = (pcm_16khz.len() - start).min(WHISPER_N_FFT);
        raw_frame[..avail].copy_from_slice(&pcm_16khz[start..start + avail]);
        raw_frame[avail..].fill(0.0_f32);
        for i in 0..WHISPER_N_FFT {
            windowed[i] = raw_frame[i] * hann[i];
        }

        re[..WHISPER_N_FFT].copy_from_slice(&windowed);
        re[WHISPER_N_FFT..].fill(0.0_f32);
        im.fill(0.0_f32);
        fft_512_power_bins(&mut re, &mut im, &mut power[..n_bins]);

        for m in 0..n_mels {
            let filter_row = &mel_filters[m * n_bins..(m + 1) * n_bins];
            let energy = crate::dot_product_f32_scalar(filter_row, &power[..n_bins]);
            let log_e = energy.max(1e-10_f32).log10();
            out_mel[m * n_frames + frame_idx] = log_e;
            if log_e > max_val {
                max_val = log_e;
            }
        }
    }

    let min_floor = max_val - 8.0_f32;
    for slot in out_mel.iter_mut() {
        *slot = (slot.max(min_floor) + 4.0_f32) * 0.25_f32;
    }

    Ok(())
}

/// `RVV 1.0` (`VLA` window multiplication, filterbank dot product, max reduction, and clamp/scale)
/// implementation of [`log_mel_spectrogram_whisper_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid `n_mels`, zero/overflow dimensions, slice
/// mismatches, or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn log_mel_spectrogram_whisper_f32_rvv(
    out_mel: &mut [f32],
    pcm_16khz: &[f32],
    mel_filters: &[f32],
    n_mels: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    let n_bins = validate_log_mel_args(out_mel, pcm_16khz, mel_filters, n_mels, n_frames)?;

    let mut hann = [0.0_f32; WHISPER_N_FFT];
    hann_window_f32_rvv(&mut hann, WHISPER_N_FFT)?;

    let mut raw_frame = [0.0_f32; WHISPER_N_FFT];
    let mut windowed = [0.0_f32; WHISPER_N_FFT];
    let mut re = [0.0_f32; WHISPER_FFT_POINTS];
    let mut im = [0.0_f32; WHISPER_FFT_POINTS];
    let mut power = [0.0_f32; WHISPER_N_BINS_257];

    for frame_idx in 0..n_frames {
        let start = frame_idx * WHISPER_HOP_LENGTH;
        let avail = (pcm_16khz.len() - start).min(WHISPER_N_FFT);
        raw_frame[..avail].copy_from_slice(&pcm_16khz[start..start + avail]);
        raw_frame[avail..].fill(0.0_f32);
        rvv_mul_slices_f32(&mut windowed, &raw_frame, &hann);

        re[..WHISPER_N_FFT].copy_from_slice(&windowed);
        re[WHISPER_N_FFT..].fill(0.0_f32);
        im.fill(0.0_f32);
        fft_512_power_bins(&mut re, &mut im, &mut power[..n_bins]);

        for m in 0..n_mels {
            let filter_row = &mel_filters[m * n_bins..(m + 1) * n_bins];
            let energy = crate::dot_product_f32_rvv(filter_row, &power[..n_bins]);
            out_mel[m * n_frames + frame_idx] = energy.max(1e-10_f32).log10();
        }
    }

    let max_val = rvv_max_f32(out_mel);
    let min_floor = max_val - 8.0_f32;
    rvv_whisper_clamp_scale_inplace(out_mel, min_floor);

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Conv1D k=3 validation accepts input/weight/bias/output dimensions and stride"
)]
fn validate_conv1d_k3_args(
    out: &[f32],
    input: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    stride: usize,
) -> Result<usize, K3Error> {
    let in_channels = check_positive_dim("conv1d_in_channels", in_channels)?;
    let in_len = check_positive_dim("conv1d_in_len", in_len)?;
    let out_channels = check_positive_dim("conv1d_out_channels", out_channels)?;
    let stride = check_positive_dim("conv1d_stride", stride)?;

    let out_len = (in_len - 1) / stride + 1;
    let input_elems = checked_product("conv1d_input", in_channels, in_len, "in_channels * in_len")?;
    let oc_ic = checked_product(
        "conv1d_weight",
        out_channels,
        in_channels,
        "out_channels * in_channels",
    )?;
    let weight_elems =
        checked_product("conv1d_weight", oc_ic, 3, "out_channels * in_channels * 3")?;
    let out_elems = checked_product(
        "conv1d_out",
        out_channels,
        out_len,
        "out_channels * out_len",
    )?;

    check_exact_len("conv1d_input", input.len(), input_elems)?;
    check_exact_len("conv1d_weight", weight.len(), weight_elems)?;
    check_exact_len("conv1d_bias", bias.len(), out_channels)?;
    check_exact_len("conv1d_out", out.len(), out_elems)?;

    check_all_finite("conv1d_input", input)?;
    check_all_finite("conv1d_weight", weight)?;
    check_all_finite("conv1d_bias", bias)?;

    Ok(out_len)
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
fn rvv_strided_axpy_f32(dst: &mut [f32], src: &[f32], src_stride_elems: usize, weight: f32) {
    let mut rem = dst.len();
    if rem == 0 {
        return;
    }
    if src_stride_elems == 1 {
        crate::attention::axpy_f32(dst, &src[..rem], weight);
        return;
    }
    let mut pd = dst.as_mut_ptr();
    let mut ps = src.as_ptr();
    #[expect(
        clippy::cast_possible_wrap,
        reason = "Conv1D stride in bytes fits well within isize"
    )]
    let stride_bytes = (src_stride_elems * size_of::<f32>()) as isize;

    // SAFETY: Caller guarantees `src` contains at least `(rem - 1) * src_stride_elems + 1` elements
    // and `dst` is an exclusively borrowed slice of length `rem`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m4, ta, ma",
            "vle32.v v8, ({pd})",
            "vlse32.v v16, ({ps}), {stride}",
            "vfmacc.vf v8, {w}, v16",
            "vse32.v v8, ({pd})",
            "slli t1, t0, 2",
            "add {pd}, {pd}, t1",
            "mul t2, t0, {stride}",
            "add {ps}, {ps}, t2",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pd = inout(reg) pd,
            ps = inout(reg) ps,
            rem = inout(reg) rem,
            stride = in(reg) stride_bytes,
            w = in(freg) weight,
            out("t0") _, out("t1") _, out("t2") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(nostack),
        );
    }
}

/// Evaluates `Conv1D(kernel_size=3, padding=1, stride=stride) + GELU_tanh` over `[in_channels, in_len]`
/// input with `[out_channels, in_channels, 3]` weights and `[out_channels]` bias into
/// `[out_channels, (in_len - 1) / stride + 1]`.
///
/// Dispatches to `conv1d_k3_gelu_f32_rvv` on `riscv64` targets and
/// [`conv1d_k3_gelu_f32_scalar`] elsewhere or under Miri.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any dimension or `stride` is zero, dimensions overflow
/// `usize`, slice lengths mismatch, or any input/weight/bias element is non-finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Conv1D k=3 + GELU kernel accepts input, geometry, weights, bias, stride, and output slice"
)]
pub fn conv1d_k3_gelu_f32(
    out: &mut [f32],
    input: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    stride: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        conv1d_k3_gelu_f32_rvv(
            out,
            input,
            in_channels,
            in_len,
            weight,
            bias,
            out_channels,
            stride,
        )
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    {
        let out_len = validate_conv1d_k3_args(
            out,
            input,
            in_channels,
            in_len,
            weight,
            bias,
            out_channels,
            stride,
        )?;
        if crate::aarch64_m5::conv1d_k3_gelu_accelerate(
            out,
            input,
            in_channels,
            in_len,
            weight,
            bias,
            out_channels,
            stride,
            out_len,
        ) {
            return Ok(());
        }
        conv1d_k3_gelu_f32_scalar(
            out,
            input,
            in_channels,
            in_len,
            weight,
            bias,
            out_channels,
            stride,
        )
    }
    #[cfg(any(
        not(any(
            target_arch = "riscv64",
            all(target_os = "macos", target_arch = "aarch64")
        )),
        miri
    ))]
    {
        conv1d_k3_gelu_f32_scalar(
            out,
            input,
            in_channels,
            in_len,
            weight,
            bias,
            out_channels,
            stride,
        )
    }
}

/// Portable scalar reference implementation of [`conv1d_k3_gelu_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry/stride, mismatched slice lengths, or
/// non-finite values.
#[expect(
    clippy::too_many_arguments,
    reason = "Conv1D k=3 + GELU kernel accepts input, geometry, weights, bias, stride, and output slice"
)]
pub fn conv1d_k3_gelu_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    stride: usize,
) -> Result<(), K3Error> {
    let out_len = validate_conv1d_k3_args(
        out,
        input,
        in_channels,
        in_len,
        weight,
        bias,
        out_channels,
        stride,
    )?;

    for oc in 0..out_channels {
        let out_row = &mut out[oc * out_len..(oc + 1) * out_len];
        let b = bias[oc];
        for (t_out, out_slot) in out_row.iter_mut().enumerate() {
            let center = t_out * stride;
            let mut acc = b;
            for ic in 0..in_channels {
                let in_row = &input[ic * in_len..(ic + 1) * in_len];
                let w_base = (oc * in_channels + ic) * 3;
                let left = if center > 0 {
                    in_row[center - 1]
                } else {
                    0.0_f32
                };
                let mid = in_row[center];
                let right = if center + 1 < in_len {
                    in_row[center + 1]
                } else {
                    0.0_f32
                };
                acc +=
                    left * weight[w_base] + mid * weight[w_base + 1] + right * weight[w_base + 2];
            }
            *out_slot = gelu_scalar_f32(acc);
        }
    }

    Ok(())
}

/// `RVV 1.0` (`VLA` unit/strided `vfmacc.vf` taps + `gelu_inplace_f32`) implementation of
/// [`conv1d_k3_gelu_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry/stride, mismatched slice lengths, or
/// non-finite values.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "Conv1D k=3 + GELU kernel accepts input, geometry, weights, bias, stride, and output slice"
)]
pub fn conv1d_k3_gelu_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    in_channels: usize,
    in_len: usize,
    weight: &[f32],
    bias: &[f32],
    out_channels: usize,
    stride: usize,
) -> Result<(), K3Error> {
    let out_len = validate_conv1d_k3_args(
        out,
        input,
        in_channels,
        in_len,
        weight,
        bias,
        out_channels,
        stride,
    )?;

    let right_count = if in_len < 2 {
        0
    } else {
        ((in_len - 2) / stride + 1).min(out_len)
    };

    for oc in 0..out_channels {
        let out_row = &mut out[oc * out_len..(oc + 1) * out_len];
        out_row.fill(bias[oc]);

        for ic in 0..in_channels {
            let in_row = &input[ic * in_len..(ic + 1) * in_len];
            let w_base = (oc * in_channels + ic) * 3;
            let w0 = weight[w_base];
            let w1 = weight[w_base + 1];
            let w2 = weight[w_base + 2];

            // Center tap: out[t_out] += w1 * in[t_out * stride]
            rvv_strided_axpy_f32(out_row, in_row, stride, w1);
            // Left tap (t_out >= 1): out[t_out] += w0 * in[t_out * stride - 1]
            if out_len > 1 {
                rvv_strided_axpy_f32(&mut out_row[1..], &in_row[stride - 1..], stride, w0);
            }
            // Right tap (t_out * stride + 1 < in_len): out[t_out] += w2 * in[t_out * stride + 1]
            if right_count > 0 {
                rvv_strided_axpy_f32(&mut out_row[..right_count], &in_row[1..], stride, w2);
            }
        }
    }

    crate::machine::gelu_inplace_f32(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window_periodic_properties() {
        let mut w = [0.0_f32; WHISPER_N_FFT];
        hann_window_f32(&mut w, WHISPER_N_FFT).unwrap();

        assert!((w[0] - 0.0_f32).abs() < 1e-6);
        assert!((w[WHISPER_N_FFT / 2] - 1.0_f32).abs() < 1e-6);
        for n in 1..WHISPER_N_FFT / 2 {
            assert!((w[n] - w[WHISPER_N_FFT - n]).abs() < 1e-6);
            assert!((0.0_f32..=1.0_f32).contains(&w[n]));
        }

        // n_fft == 1 and validation failures
        let mut w1 = [9.0_f32; 1];
        hann_window_f32(&mut w1, 1).unwrap();
        assert_eq!(w1[0], 0.0_f32);
        assert!(matches!(
            hann_window_f32(&mut [], 0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            hann_window_f32(&mut w1, 4),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn test_rfft_power_spectrum_512_pure_cosine_and_dc() {
        // Pure DC frame of ones: bin 0 = 400^2 = 160_000, positive power everywhere
        let dc_frame = [1.0_f32; WHISPER_N_FFT];
        let mut bins_dc = [0.0_f32; WHISPER_N_BINS_201];
        rfft_power_spectrum_512_f32(&mut bins_dc, &dc_frame).unwrap();
        assert!((bins_dc[0] - 160_000.0_f32).abs() < 1e-1);
        assert!(bins_dc.iter().all(|&b| b >= 0.0_f32 && b.is_finite()));

        // Pure cosine aligned to bin k0 = 32 of the 512-pt FFT
        let k0 = 32_usize;
        let mut tone = [0.0_f32; WHISPER_N_FFT];
        for (n, slot) in tone.iter_mut().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "n < 400 fits losslessly in f64")]
            let arg = 2.0_f64 * PI * (k0 as f64) * (n as f64) / 512.0_f64;
            #[expect(clippy::cast_possible_truncation, reason = "cosine lies in [-1, 1]")]
            {
                *slot = arg.cos() as f32;
            }
        }
        let mut bins_tone = [0.0_f32; WHISPER_N_BINS_201];
        rfft_power_spectrum_512_f32(&mut bins_tone, &tone).unwrap();
        let (peak_bin, _) = bins_tone
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert_eq!(peak_bin, k0);
        assert!(bins_tone[k0] > 35_000.0_f32);
        assert!(bins_tone.iter().all(|&b| b >= 0.0_f32 && b.is_finite()));

        // Non-finite and length mismatch rejected
        let mut bad_frame = tone;
        bad_frame[10] = f32::NAN;
        assert!(matches!(
            rfft_power_spectrum_512_f32(&mut bins_tone, &bad_frame),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            rfft_power_spectrum_512_f32(&mut bins_tone[..200], &tone),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn test_log_mel_spectrogram_whisper_dynamic_range_and_filters() {
        let n_mels = 80_usize;
        let n_frames = 4_usize;
        let pcm: Vec<f32> = (0..n_frames * WHISPER_HOP_LENGTH + WHISPER_N_FFT)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small test index")]
                let x = (i as f32) * 0.05_f32;
                0.5_f32 * x.sin()
            })
            .collect();

        // Synthetic normalized triangular-like filterbank across 201 bins
        let mut filters_201 = vec![0.0_f32; n_mels * WHISPER_N_BINS_201];
        for m in 0..n_mels {
            let bin = (m * 2 + 2).min(WHISPER_N_BINS_201 - 1);
            filters_201[m * WHISPER_N_BINS_201 + bin] = 1.0_f32;
        }

        let mut mel = vec![0.0_f32; n_mels * n_frames];
        log_mel_spectrogram_whisper_f32(&mut mel, &pcm, &filters_201, n_mels, n_frames).unwrap();
        assert!(mel.iter().all(|v| v.is_finite()));

        // Whisper clamp bounds: after (x + 4) / 4, max - min <= 8.0 / 4.0 = 2.0
        let max_v = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_v - min_v <= 2.0_f32 + 1e-5_f32);

        // 128-bin mel filterbank also supported
        let filters_128 = vec![1.0_f32; 128 * WHISPER_N_BINS_201];
        let mut mel_128 = vec![0.0_f32; 128 * n_frames];
        log_mel_spectrogram_whisper_f32(&mut mel_128, &pcm, &filters_128, 128, n_frames).unwrap();
        assert!(mel_128.iter().all(|v| v.is_finite()));

        // Invalid n_mels and short PCM fail closed
        assert!(matches!(
            log_mel_spectrogram_whisper_f32(&mut mel, &pcm, &filters_201, 64, n_frames),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            log_mel_spectrogram_whisper_f32(&mut mel, &pcm[..100], &filters_201, n_mels, n_frames),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }

    #[test]
    fn test_conv1d_k3_gelu_stride1_and_stride2() {
        // in_channels=2, in_len=5, out_channels=2
        let input = [
            1.0_f32, 2.0, 3.0, 4.0, 5.0, // ic=0
            -1.0, 0.5, 1.5, -2.0, 1.0, // ic=1
        ];
        // weight: [out_channels=2, in_channels=2, k=3]
        let weight = [
            0.5_f32, 1.0, -0.5, 0.25, -0.5, 0.75, // oc=0
            -1.0, 0.5, 0.5, 1.0, 1.0, -1.0, // oc=1
        ];
        let bias = [0.1_f32, -0.2];

        // Stride 1 -> out_len = 5
        let mut out_s1 = [0.0_f32; 2 * 5];
        conv1d_k3_gelu_f32(&mut out_s1, &input, 2, 5, &weight, &bias, 2, 1).unwrap();
        // Verify t_out = 0 for oc = 0:
        // center=0: ic0 (0*0.5 + 1*1.0 + 2*(-0.5) = 0) + ic1 (0*0.25 + (-1)*(-0.5) + 0.5*0.75 = 0.875) + 0.1 = 0.975
        let expected_0_0 = gelu_scalar_f32(0.975_f32);
        assert!((out_s1[0] - expected_0_0).abs() < 1e-5);
        // Verify t_out = 4 (right boundary padding=0) for oc = 0:
        // center=4: ic0 (4*0.5 + 5*1.0 + 0 = 7.0) + ic1 ((-2)*0.25 + 1*(-0.5) + 0 = -1.0) + 0.1 = 6.1
        let expected_0_4 = gelu_scalar_f32(6.1_f32);
        assert!((out_s1[4] - expected_0_4).abs() < 1e-5);

        // Stride 2 -> out_len = (5 - 1)/2 + 1 = 3 (matches t_out*2 = 0, 2, 4 from stride 1!)
        let mut out_s2 = [0.0_f32; 2 * 3];
        conv1d_k3_gelu_f32(&mut out_s2, &input, 2, 5, &weight, &bias, 2, 2).unwrap();
        assert!((out_s2[0] - out_s1[0]).abs() < 1e-5);
        assert!((out_s2[1] - out_s1[2]).abs() < 1e-5);
        assert!((out_s2[2] - out_s1[4]).abs() < 1e-5);
        assert!((out_s2[3] - out_s1[5]).abs() < 1e-5);
        assert!((out_s2[4] - out_s1[7]).abs() < 1e-5);
        assert!((out_s2[5] - out_s1[9]).abs() < 1e-5);

        // Edge case: in_len = 2, stride = 2 -> out_len = 1
        let mut out_len1 = [0.0_f32; 2];
        conv1d_k3_gelu_f32(
            &mut out_len1,
            &[1.0, 2.0, -1.0, 0.5],
            2,
            2,
            &weight,
            &bias,
            2,
            2,
        )
        .unwrap();
        assert!((out_len1[0] - expected_0_0).abs() < 1e-5);

        // Zero stride and non-finite inputs fail closed
        assert!(matches!(
            conv1d_k3_gelu_f32(&mut out_s1, &input, 2, 5, &weight, &bias, 2, 0),
            Err(K3Error::TensorBoundsError { .. })
        ));
        assert!(matches!(
            conv1d_k3_gelu_f32(&mut out_s1, &input, 2, 5, &weight, &[f32::NAN, 0.0], 2, 1),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}

/// Computes an in-place radix-2 Cooley-Tukey complex FFT (when `inverse == false`) or inverse
/// FFT scaled by `1 / n` (when `inverse == true`). `re.len() == im.len()` must be a power of 2.
fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    let log_n = n.trailing_zeros();
    if log_n == 0 {
        return;
    }
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log_n);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    for stage in 1..=log_n {
        let m = 1_usize << stage;
        let half = m >> 1;
        #[expect(clippy::cast_precision_loss, reason = "FFT stage width fits in f64")]
        let m_f64 = m as f64;
        for j in 0..half {
            #[expect(clippy::cast_precision_loss, reason = "butterfly index fits in f64")]
            let angle = sign * 2.0_f64 * PI * (j as f64) / m_f64;
            #[expect(clippy::cast_possible_truncation, reason = "twiddle fits in f32")]
            let w_re = angle.cos() as f32;
            #[expect(clippy::cast_possible_truncation, reason = "twiddle fits in f32")]
            let w_im = angle.sin() as f32;
            let mut k = 0_usize;
            while k < n {
                let i1 = k + j;
                let i2 = i1 + half;
                let r2 = re[i2];
                let im2 = im[i2];
                let t_re = w_re * r2 - w_im * im2;
                let t_im = w_re * im2 + w_im * r2;
                let u_re = re[i1];
                let u_im = im[i1];
                re[i1] = u_re + t_re;
                im[i1] = u_im + t_im;
                re[i2] = u_re - t_re;
                im[i2] = u_im - t_im;
                k += m;
            }
        }
    }

    if inverse {
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "FFT size fits in f64 and 1/n fits in f32"
        )]
        let inv_n = (1.0_f64 / (n as f64)) as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Computes a Hann-windowed forward real STFT producing `[n_frames, n_fft / 2 + 1]` split
/// real/imaginary frequency bins (centered reflection/zero padding matches [`istft_hann_overlap_add_f32`]).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `n_fft` is not a power of 2 (`>= 2`), `hop_length == 0`,
/// `hop_length > n_fft`, buffer lengths mismatch, or inputs are non-finite.
pub fn stft_hann_f32(
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    signal: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    if n_fft < 2 || !n_fft.is_power_of_two() {
        return Err(bounds_error(
            "stft_n_fft",
            0,
            n_fft,
            2,
            format!("n_fft must be a power of 2 >= 2, got {n_fft}"),
        ));
    }
    let hop = check_positive_dim("stft_hop_length", hop_length)?;
    if hop > n_fft {
        return Err(bounds_error(
            "stft_hop_length",
            0,
            hop,
            n_fft,
            format!("hop_length {hop} exceeds n_fft {n_fft}"),
        ));
    }
    let n_frames = check_positive_dim("stft_n_frames", n_frames)?;
    let n_bins = n_fft / 2 + 1;
    let spec_len = checked_product("stft_spec_len", n_frames, n_bins, "n_frames * n_bins")?;
    check_exact_len("stft_spec_re", spec_re.len(), spec_len)?;
    check_exact_len("stft_spec_im", spec_im.len(), spec_len)?;
    check_all_finite("stft_signal", signal)?;

    let mut win = vec![0.0_f32; n_fft];
    hann_window_f32_scalar(&mut win, n_fft)?;
    let mut re = vec![0.0_f32; n_fft];
    let mut im = vec![0.0_f32; n_fft];

    for f in 0..n_frames {
        let start = f * hop;
        for i in 0..n_fft {
            let idx = start + i;
            re[i] = if idx < signal.len() {
                signal[idx] * win[i]
            } else {
                0.0_f32
            };
            im[i] = 0.0_f32;
        }
        fft_radix2_inplace(&mut re, &mut im, false);
        let row = f * n_bins;
        spec_re[row..row + n_bins].copy_from_slice(&re[..n_bins]);
        spec_im[row..row + n_bins].copy_from_slice(&im[..n_bins]);
    }
    Ok(())
}

/// Computes Hann-windowed inverse STFT with squared-window overlap-add normalization.
///
/// Reconstructs `out` of length `(n_frames - 1) * hop_length + n_fft` from split complex frames
/// `[n_frames, n_fft / 2 + 1]`. Caller supplies `norm_scratch` of the same length as `out` to
/// avoid heap allocation inside frame loops (zero-energy tail bins are safely epsilon-guarded).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `n_fft` is not a power of 2 (`>= 2`),
/// `hop_length == 0` or `> n_fft`, buffer lengths mismatch, or inputs are non-finite.
pub fn istft_hann_overlap_add_f32(
    out: &mut [f32],
    norm_scratch: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        istft_hann_overlap_add_f32_rvv(
            out,
            norm_scratch,
            spec_re,
            spec_im,
            n_fft,
            hop_length,
            n_frames,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        istft_hann_overlap_add_f32_scalar(
            out,
            norm_scratch,
            spec_re,
            spec_im,
            n_fft,
            hop_length,
            n_frames,
        )
    }
}

fn validate_istft(
    out_len: usize,
    norm_len: usize,
    spec_re: &[f32],
    spec_im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(usize, usize), K3Error> {
    if n_fft < 2 || !n_fft.is_power_of_two() {
        return Err(bounds_error(
            "istft_n_fft",
            0,
            n_fft,
            2,
            format!("n_fft must be a power of 2 >= 2, got {n_fft}"),
        ));
    }
    let hop = check_positive_dim("istft_hop_length", hop_length)?;
    if hop > n_fft {
        return Err(bounds_error(
            "istft_hop_length",
            0,
            hop,
            n_fft,
            format!("hop_length {hop} exceeds n_fft {n_fft}"),
        ));
    }
    let n_frames = check_positive_dim("istft_n_frames", n_frames)?;
    let n_bins = n_fft / 2 + 1;
    let spec_len = checked_product("istft_spec_len", n_frames, n_bins, "n_frames * n_bins")?;
    let expected_out = checked_product("istft_span", n_frames - 1, hop, "(n_frames-1)*hop")?
        .checked_add(n_fft)
        .ok_or_else(|| bounds_error("istft_out_len", 0, 0, 0, "ISTFT output length overflow"))?;
    check_exact_len("istft_spec_re", spec_re.len(), spec_len)?;
    check_exact_len("istft_spec_im", spec_im.len(), spec_len)?;
    check_exact_len("istft_out", out_len, expected_out)?;
    check_exact_len("istft_norm_scratch", norm_len, expected_out)?;
    check_all_finite("istft_spec_re", spec_re)?;
    check_all_finite("istft_spec_im", spec_im)?;
    Ok((n_bins, expected_out))
}

/// Portable scalar reference implementation of [`istft_hann_overlap_add_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, lengths, or non-finite values.
pub fn istft_hann_overlap_add_f32_scalar(
    out: &mut [f32],
    norm_scratch: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    let (n_bins, expected_out) = validate_istft(
        out.len(),
        norm_scratch.len(),
        spec_re,
        spec_im,
        n_fft,
        hop_length,
        n_frames,
    )?;

    out.fill(0.0_f32);
    norm_scratch.fill(0.0_f32);
    let mut win = vec![0.0_f32; n_fft];
    hann_window_f32_scalar(&mut win, n_fft)?;
    let mut re = vec![0.0_f32; n_fft];
    let mut im = vec![0.0_f32; n_fft];

    for f in 0..n_frames {
        let row = f * n_bins;
        re[..n_bins].copy_from_slice(&spec_re[row..row + n_bins]);
        im[..n_bins].copy_from_slice(&spec_im[row..row + n_bins]);
        // Hermitian conjugate mirror for real-valued synthesis.
        for k in 1..(n_fft / 2) {
            re[n_fft - k] = re[k];
            im[n_fft - k] = -im[k];
        }
        im[0] = 0.0_f32;
        im[n_fft / 2] = 0.0_f32;

        fft_radix2_inplace(&mut re, &mut im, true);
        let start = f * hop_length;
        for i in 0..n_fft {
            let w = win[i];
            out[start + i] += re[i] * w;
            norm_scratch[start + i] += w * w;
        }
    }

    let eps = 1e-8_f32;
    for i in 0..expected_out {
        let energy = norm_scratch[i];
        out[i] = if energy > eps {
            out[i] / energy
        } else {
            0.0_f32
        };
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m4` overlap-add accumulation) implementation of
/// [`istft_hann_overlap_add_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid geometry, lengths, or non-finite values.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn istft_hann_overlap_add_f32_rvv(
    out: &mut [f32],
    norm_scratch: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    let (n_bins, expected_out) = validate_istft(
        out.len(),
        norm_scratch.len(),
        spec_re,
        spec_im,
        n_fft,
        hop_length,
        n_frames,
    )?;

    out.fill(0.0_f32);
    norm_scratch.fill(0.0_f32);
    let mut win = vec![0.0_f32; n_fft];
    hann_window_f32_rvv(&mut win, n_fft)?;
    let mut re = vec![0.0_f32; n_fft];
    let mut im = vec![0.0_f32; n_fft];

    for f in 0..n_frames {
        let row = f * n_bins;
        re[..n_bins].copy_from_slice(&spec_re[row..row + n_bins]);
        im[..n_bins].copy_from_slice(&spec_im[row..row + n_bins]);
        for k in 1..(n_fft / 2) {
            re[n_fft - k] = re[k];
            im[n_fft - k] = -im[k];
        }
        im[0] = 0.0_f32;
        im[n_fft / 2] = 0.0_f32;

        fft_radix2_inplace(&mut re, &mut im, true);
        let start = f * hop_length;
        let mut po = out[start..start + n_fft].as_mut_ptr();
        let mut pn = norm_scratch[start..start + n_fft].as_mut_ptr();
        let mut pr = re.as_ptr();
        let mut pw = win.as_ptr();
        let mut rem = n_fft;
        // SAFETY: all four slices span `n_fft` contiguous `f32` elements with no aliasing.
        unsafe {
            core::arch::asm!(
                "2:",
                "vsetvli t0, {rem}, e32, m2, ta, ma",
                "vle32.v v8, ({po})",
                "vle32.v v10, ({pn})",
                "vle32.v v12, ({pr})",
                "vle32.v v14, ({pw})",
                "vfmacc.vv v8, v12, v14",
                "vfmacc.vv v10, v14, v14",
                "vse32.v v8, ({po})",
                "vse32.v v10, ({pn})",
                "slli t1, t0, 2",
                "add {po}, {po}, t1",
                "add {pn}, {pn}, t1",
                "add {pr}, {pr}, t1",
                "add {pw}, {pw}, t1",
                "sub {rem}, {rem}, t0",
                "bnez {rem}, 2b",
                po = inout(reg) po,
                pn = inout(reg) pn,
                pr = inout(reg) pr,
                pw = inout(reg) pw,
                rem = inout(reg) rem,
                out("t0") _, out("t1") _,
                out("v8") _, out("v9") _,
                out("v10") _, out("v11") _,
                out("v12") _, out("v13") _,
                out("v14") _, out("v15") _,
                options(nostack),
            );
        }
    }

    let eps = 1e-8_f32;
    for i in 0..expected_out {
        let energy = norm_scratch[i];
        out[i] = if energy > eps {
            out[i] / energy
        } else {
            0.0_f32
        };
    }
    Ok(())
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Computes the exact expected output sample length when resampling `in_len` samples from
/// `src_rate_hz` to `dst_rate_hz`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if either rate is zero or arithmetic overflows.
pub fn resampled_len(in_len: usize, src_rate_hz: u32, dst_rate_hz: u32) -> Result<usize, K3Error> {
    if src_rate_hz == 0 || dst_rate_hz == 0 {
        return Err(bounds_error(
            "resample_rate",
            0,
            src_rate_hz as usize,
            dst_rate_hz as usize,
            "sample rates must be > 0",
        ));
    }
    let g = gcd_u32(src_rate_hz, dst_rate_hz);
    let up = u128::from(dst_rate_hz / g);
    let down = u128::from(src_rate_hz / g);
    let num = (in_len as u128) * up;
    let out_len = num.div_ceil(down);
    usize::try_from(out_len).map_err(|_| {
        bounds_error(
            "resample_out_len",
            0,
            0,
            0,
            "resampled length overflows usize",
        )
    })
}

/// Resamples mono PCM audio between speech and music sample rates (e.g. `16_000`, `24_000`,
/// `44_100`, `48_000` Hz) using a deterministic Hann-windowed sinc polyphase FIR filter.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if input is empty, rates are zero, output length does
/// not match [`resampled_len`], or input contains non-finite values.
pub fn resample_polyphase_f32(
    out: &mut [f32],
    input: &[f32],
    src_rate_hz: u32,
    dst_rate_hz: u32,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        resample_polyphase_f32_rvv(out, input, src_rate_hz, dst_rate_hz)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        resample_polyphase_f32_scalar(out, input, src_rate_hz, dst_rate_hz)
    }
}

/// Portable scalar reference implementation of [`resample_polyphase_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, rates, or non-finite samples.
pub fn resample_polyphase_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    src_rate_hz: u32,
    dst_rate_hz: u32,
) -> Result<(), K3Error> {
    let in_len = check_positive_dim("resample_in_len", input.len())?;
    let expected = resampled_len(in_len, src_rate_hz, dst_rate_hz)?;
    check_exact_len("resample_out", out.len(), expected)?;
    check_all_finite("resample_input", input)?;

    if src_rate_hz == dst_rate_hz {
        out.copy_from_slice(input);
        return Ok(());
    }

    let g = gcd_u32(src_rate_hz, dst_rate_hz);
    let up = f64::from(dst_rate_hz / g);
    let down = f64::from(src_rate_hz / g);
    let cutoff = 0.9_f64 * (up / down).min(1.0_f64);
    let half_taps = 12_isize;

    for (o, slot) in out.iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "sample index fits in f64")]
        let t_src = (o as f64) * down / up;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "t_src bounded by input len"
        )]
        let center = t_src.floor() as isize;
        let mut acc = 0.0_f64;
        let mut wsum = 0.0_f64;
        for k in -half_taps..=half_taps {
            let idx = center + k;
            if idx < 0 {
                continue;
            }
            let Ok(uidx) = usize::try_from(idx) else {
                continue;
            };
            if uidx >= in_len {
                continue;
            }
            #[expect(clippy::cast_precision_loss, reason = "tap offset fits in f64")]
            let d = t_src - (idx as f64);
            let x = cutoff * d;
            let sinc = if x.abs() < 1e-12_f64 {
                1.0_f64
            } else {
                (PI * x).sin() / (PI * x)
            };
            #[expect(clippy::cast_precision_loss, reason = "half_taps is small constant")]
            let norm_d = (d / (half_taps as f64 + 1.0_f64)).clamp(-1.0_f64, 1.0_f64);
            let window = f64::midpoint(1.0_f64, (PI * norm_d).cos());
            let coeff = sinc * window;
            acc += f64::from(input[uidx]) * coeff;
            wsum += coeff;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "resampled sample stored to f32"
        )]
        {
            *slot = if wsum.abs() > 1e-12_f64 {
                (acc / wsum) as f32
            } else {
                0.0_f32
            };
        }
    }
    Ok(())
}

/// `RVV 1.0` build entry point for [`resample_polyphase_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, rates, or non-finite samples.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn resample_polyphase_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    src_rate_hz: u32,
    dst_rate_hz: u32,
) -> Result<(), K3Error> {
    resample_polyphase_f32_scalar(out, input, src_rate_hz, dst_rate_hz)
}

/// Computes `ConvTranspose1d` over planar `[in_ch, in_len]` with weights `[in_ch, out_ch, k]`
/// and optional bias `[out_ch]`.
///
/// Output length: `out_len = (in_len - 1) * stride + k - 2 * padding`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on zero/overflow dimensions, mismatched lengths, or
/// non-finite values.
#[expect(
    clippy::too_many_arguments,
    reason = "ConvTranspose1d takes output/input, weights/bias, channel/length counts, kernel size, stride, and padding"
)]
pub fn conv_transpose1d_f32(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_ch: usize,
    out_ch: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        conv_transpose1d_f32_rvv(
            out,
            input,
            weight,
            bias,
            in_ch,
            out_ch,
            in_len,
            kernel_size,
            stride,
            padding,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        conv_transpose1d_f32_scalar(
            out,
            input,
            weight,
            bias,
            in_ch,
            out_ch,
            in_len,
            kernel_size,
            stride,
            padding,
        )
    }
}

/// Portable scalar reference implementation of [`conv_transpose1d_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid arguments or non-finite inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "matches public conv_transpose1d_f32 signature"
)]
pub fn conv_transpose1d_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_ch: usize,
    out_ch: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
) -> Result<(), K3Error> {
    let in_ch = check_positive_dim("ct1d_in_ch", in_ch)?;
    let out_ch = check_positive_dim("ct1d_out_ch", out_ch)?;
    let in_len = check_positive_dim("ct1d_in_len", in_len)?;
    let k = check_positive_dim("ct1d_kernel_size", kernel_size)?;
    let stride = check_positive_dim("ct1d_stride", stride)?;
    let raw_out = checked_product("ct1d_span", in_len - 1, stride, "(in_len-1)*stride")?
        .checked_add(k)
        .ok_or_else(|| bounds_error("ct1d_out_len", 0, 0, 0, "out_len overflow"))?;
    let two_pad = checked_product("ct1d_pad", padding, 2, "2 * padding")?;
    if raw_out <= two_pad {
        return Err(bounds_error(
            "ct1d_out_len",
            0,
            raw_out,
            two_pad,
            "ConvTranspose1d output length would be <= 0",
        ));
    }
    let out_len = raw_out - two_pad;
    let in_total = checked_product("ct1d_in_total", in_ch, in_len, "in_ch * in_len")?;
    let out_total = checked_product("ct1d_out_total", out_ch, out_len, "out_ch * out_len")?;
    let w_io = checked_product("ct1d_w_io", in_ch, out_ch, "in_ch * out_ch")?;
    let w_total = checked_product("ct1d_w_total", w_io, k, "in_ch * out_ch * k")?;
    check_exact_len("ct1d_input", input.len(), in_total)?;
    check_exact_len("ct1d_out", out.len(), out_total)?;
    check_exact_len("ct1d_weight", weight.len(), w_total)?;
    check_all_finite("ct1d_input", input)?;
    check_all_finite("ct1d_weight", weight)?;
    if let Some(b) = bias {
        check_exact_len("ct1d_bias", b.len(), out_ch)?;
        check_all_finite("ct1d_bias", b)?;
    }

    for oc in 0..out_ch {
        let bval = bias.map_or(0.0_f32, |b| b[oc]);
        out[oc * out_len..(oc + 1) * out_len].fill(bval);
    }

    for ic in 0..in_ch {
        for t in 0..in_len {
            let x = input[ic * in_len + t];
            let base_out = t * stride;
            for oc in 0..out_ch {
                let w_base = (ic * out_ch + oc) * k;
                let o_base = oc * out_len;
                for ki in 0..k {
                    let pos = base_out + ki;
                    if pos >= padding && pos - padding < out_len {
                        out[o_base + (pos - padding)] += x * weight[w_base + ki];
                    }
                }
            }
        }
    }
    Ok(())
}

/// `RVV 1.0` build entry point for [`conv_transpose1d_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid arguments or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches public conv_transpose1d_f32 signature"
)]
pub fn conv_transpose1d_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_ch: usize,
    out_ch: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
) -> Result<(), K3Error> {
    conv_transpose1d_f32_scalar(
        out,
        input,
        weight,
        bias,
        in_ch,
        out_ch,
        in_len,
        kernel_size,
        stride,
        padding,
    )
}

/// Evaluates periodic `Snake1d` activation over planar `[channels, seq_len]`:
/// `out[c, t] = x[c, t] + (1 / alpha[c]) * sin^2(alpha[c] * x[c, t])`.
///
/// Guards `alpha[c]` against zero or non-finite values fail-closed.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched buffers, zero/non-finite `alpha`,
/// or non-finite inputs.
pub fn snake1d_activation_f32(
    out: &mut [f32],
    input: &[f32],
    alpha: &[f32],
    channels: usize,
    seq_len: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        snake1d_activation_f32_rvv(out, input, alpha, channels, seq_len)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        snake1d_activation_f32_scalar(out, input, alpha, channels, seq_len)
    }
}

/// Portable scalar reference implementation of [`snake1d_activation_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, `alpha`, or non-finite inputs.
pub fn snake1d_activation_f32_scalar(
    out: &mut [f32],
    input: &[f32],
    alpha: &[f32],
    channels: usize,
    seq_len: usize,
) -> Result<(), K3Error> {
    let channels = check_positive_dim("snake1d_channels", channels)?;
    let seq_len = check_positive_dim("snake1d_seq_len", seq_len)?;
    let total = checked_product("snake1d_total", channels, seq_len, "channels * seq_len")?;
    check_exact_len("snake1d_input", input.len(), total)?;
    check_exact_len("snake1d_out", out.len(), total)?;
    check_exact_len("snake1d_alpha", alpha.len(), channels)?;
    check_all_finite("snake1d_input", input)?;
    for (c, &a) in alpha.iter().enumerate() {
        if !a.is_finite() || a.abs() <= 1e-12_f32 {
            return Err(bounds_error(
                "snake1d_alpha",
                c,
                0,
                0,
                format!("snake1d alpha[{c}] must be finite and non-zero, got {a}"),
            ));
        }
    }

    for (c, &a) in alpha.iter().enumerate() {
        let inv_a = 1.0_f32 / a;
        let row = c * seq_len;
        for t in 0..seq_len {
            let x = input[row + t];
            let s = (a * x).sin();
            out[row + t] = (s * s).mul_add(inv_a, x);
        }
    }
    Ok(())
}

/// `RVV 1.0` build entry point for [`snake1d_activation_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, `alpha`, or non-finite inputs.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn snake1d_activation_f32_rvv(
    out: &mut [f32],
    input: &[f32],
    alpha: &[f32],
    channels: usize,
    seq_len: usize,
) -> Result<(), K3Error> {
    snake1d_activation_f32_scalar(out, input, alpha, channels, seq_len)
}

/// Gathers and sums residual vector quantization (`RVQ`) embeddings across multiple codebooks
/// (`DAC`, `EnCodec`, `Mimi`).
///
/// Layout:
/// - `codebooks`: `[n_codebooks, codebook_size, dim]` contiguous `f32` table
/// - `code_ids`: `[n_codebooks, n_frames]` `u32` indices in `0..codebook_size`
/// - `out`: `[n_frames, dim]` summed latent vectors
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any dimension is zero/overflow, any `u32` codebook
/// ID is `>= codebook_size`, buffer lengths mismatch, or table entries are non-finite.
pub fn rvq_dequant_sum_codebooks_f32(
    out: &mut [f32],
    codebooks: &[f32],
    code_ids: &[u32],
    n_codebooks: usize,
    codebook_size: usize,
    n_frames: usize,
    dim: usize,
) -> Result<(), K3Error> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        rvq_dequant_sum_codebooks_f32_rvv(
            out,
            codebooks,
            code_ids,
            n_codebooks,
            codebook_size,
            n_frames,
            dim,
        )
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        rvq_dequant_sum_codebooks_f32_scalar(
            out,
            codebooks,
            code_ids,
            n_codebooks,
            codebook_size,
            n_frames,
            dim,
        )
    }
}

fn validate_rvq(
    out_len: usize,
    codebooks: &[f32],
    code_ids: &[u32],
    n_codebooks: usize,
    codebook_size: usize,
    n_frames: usize,
    dim: usize,
) -> Result<usize, K3Error> {
    let n_codebooks = check_positive_dim("rvq_n_codebooks", n_codebooks)?;
    let codebook_size = check_positive_dim("rvq_codebook_size", codebook_size)?;
    let n_frames = check_positive_dim("rvq_n_frames", n_frames)?;
    let dim = check_positive_dim("rvq_dim", dim)?;
    let cb_stride = checked_product("rvq_cb_stride", codebook_size, dim, "codebook_size * dim")?;
    let cb_total = checked_product(
        "rvq_cb_total",
        n_codebooks,
        cb_stride,
        "n_codebooks * cb_stride",
    )?;
    let ids_total = checked_product(
        "rvq_ids_total",
        n_codebooks,
        n_frames,
        "n_codebooks * n_frames",
    )?;
    let out_total = checked_product("rvq_out_total", n_frames, dim, "n_frames * dim")?;
    check_exact_len("rvq_codebooks", codebooks.len(), cb_total)?;
    check_exact_len("rvq_code_ids", code_ids.len(), ids_total)?;
    check_exact_len("rvq_out", out_len, out_total)?;
    check_all_finite("rvq_codebooks", codebooks)?;

    let max_id = u32::try_from(codebook_size).unwrap_or(u32::MAX);
    for (idx, &cid) in code_ids.iter().enumerate() {
        if cid >= max_id {
            return Err(bounds_error(
                "rvq_code_id",
                idx,
                cid as usize,
                codebook_size,
                format!("RVQ code ID {cid} out of bounds for codebook_size={codebook_size}"),
            ));
        }
    }
    Ok(cb_stride)
}

/// Portable scalar reference implementation of [`rvq_dequant_sum_codebooks_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, out-of-range IDs, or non-finite data.
pub fn rvq_dequant_sum_codebooks_f32_scalar(
    out: &mut [f32],
    codebooks: &[f32],
    code_ids: &[u32],
    n_codebooks: usize,
    codebook_size: usize,
    n_frames: usize,
    dim: usize,
) -> Result<(), K3Error> {
    let cb_stride = validate_rvq(
        out.len(),
        codebooks,
        code_ids,
        n_codebooks,
        codebook_size,
        n_frames,
        dim,
    )?;

    out.fill(0.0_f32);
    for cb in 0..n_codebooks {
        let cb_base = cb * cb_stride;
        for f in 0..n_frames {
            let cid = code_ids[cb * n_frames + f] as usize;
            let src = &codebooks[cb_base + cid * dim..cb_base + (cid + 1) * dim];
            let dst = &mut out[f * dim..(f + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d];
            }
        }
    }
    Ok(())
}

/// `RVV 1.0` (`VLA` `e32, m4` vector accumulate) implementation of [`rvq_dequant_sum_codebooks_f32`].
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on invalid buffers, out-of-range IDs, or non-finite data.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn rvq_dequant_sum_codebooks_f32_rvv(
    out: &mut [f32],
    codebooks: &[f32],
    code_ids: &[u32],
    n_codebooks: usize,
    codebook_size: usize,
    n_frames: usize,
    dim: usize,
) -> Result<(), K3Error> {
    let cb_stride = validate_rvq(
        out.len(),
        codebooks,
        code_ids,
        n_codebooks,
        codebook_size,
        n_frames,
        dim,
    )?;

    out.fill(0.0_f32);
    for cb in 0..n_codebooks {
        let cb_base = cb * cb_stride;
        for f in 0..n_frames {
            let cid = code_ids[cb * n_frames + f] as usize;
            let mut ps = codebooks[cb_base + cid * dim..].as_ptr();
            let mut pd = out[f * dim..].as_mut_ptr();
            let mut rem = dim;
            // SAFETY: `ps` and `pd` span `dim` contiguous `f32` elements with no aliasing.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "vsetvli t0, {rem}, e32, m4, ta, ma",
                    "vle32.v v8, ({pd})",
                    "vle32.v v12, ({ps})",
                    "vfadd.vv v8, v8, v12",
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
                    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    options(nostack),
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod m12_audio_synth_tests {
    use super::*;

    #[test]
    fn test_stft_istft_round_trip() {
        let n_fft = 64_usize;
        let hop = 16_usize;
        let n_frames = 12_usize;
        let n_bins = n_fft / 2 + 1;
        let sig_len = (n_frames - 1) * hop + n_fft;
        let signal: Vec<f32> = (0..sig_len)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "test tone"
                )]
                {
                    (2.0 * PI * 5.0 * (i as f64) / (n_fft as f64)).sin() as f32
                }
            })
            .collect();
        let mut re = vec![0.0_f32; n_frames * n_bins];
        let mut im = vec![0.0_f32; n_frames * n_bins];
        stft_hann_f32(&mut re, &mut im, &signal, n_fft, hop, n_frames).expect("stft");
        let mut recon = vec![0.0_f32; sig_len];
        let mut norm_s = vec![0.0_f32; sig_len];
        istft_hann_overlap_add_f32(&mut recon, &mut norm_s, &re, &im, n_fft, hop, n_frames)
            .expect("istft");

        for i in n_fft..(sig_len - n_fft) {
            assert!(
                (recon[i] - signal[i]).abs() < 1e-4,
                "ISTFT mismatch at {i}: recon={}, orig={}",
                recon[i],
                signal[i]
            );
        }
    }

    #[test]
    fn test_resample_polyphase_rates() {
        let n24 = 240_usize;
        let tone24: Vec<f32> = (0..n24)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "test tone"
                )]
                {
                    (2.0 * PI * 440.0 * (i as f64) / 24_000.0).sin() as f32
                }
            })
            .collect();
        let out16_len = resampled_len(n24, 24_000, 16_000).expect("len 16k");
        assert_eq!(out16_len, 160);
        let mut out16 = vec![0.0_f32; out16_len];
        resample_polyphase_f32(&mut out16, &tone24, 24_000, 16_000).expect("24k->16k");
        assert!(out16.iter().all(|v| v.is_finite()));

        let n44 = 441_usize;
        let tone44: Vec<f32> = (0..n44)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "test tone"
                )]
                {
                    (2.0 * PI * 1_000.0 * (i as f64) / 44_100.0).sin() as f32
                }
            })
            .collect();
        let out48_len = resampled_len(n44, 44_100, 48_000).expect("len 48k");
        assert_eq!(out48_len, 480);
        let mut out48 = vec![0.0_f32; out48_len];
        resample_polyphase_f32(&mut out48, &tone44, 44_100, 48_000).expect("44.1k->48k");
        assert!(out48.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_conv_transpose1d_snake1d_and_rvq() {
        let mut out_ct = [0.0_f32; 3];
        conv_transpose1d_f32(
            &mut out_ct,
            &[1.0, 2.0],
            &[1.0, 0.5, 0.25],
            Some(&[0.1]),
            1,
            1,
            2,
            3,
            2,
            1,
        )
        .expect("conv_transpose1d");
        // (2 - 1) * 2 + 3 - 2 * 1 = 3 outputs:
        // pos 0: 1*0.5 + 0.1 = 0.6; pos 1: 1*0.25 + 2*1.0 + 0.1 = 2.35; pos 2: 2*0.5 + 0.1 = 1.1
        assert!((out_ct[0] - 0.6).abs() < 1e-5);
        assert!((out_ct[1] - 2.35).abs() < 1e-5);
        assert!((out_ct[2] - 1.1).abs() < 1e-5);

        let x = [-1.0_f32, 0.0, 0.5, 1.5];
        let mut s_out = [0.0_f32; 4];
        snake1d_activation_f32(&mut s_out, &x, &[2.0], 1, 4).expect("snake1d");
        for i in 0..4 {
            let s = (2.0 * x[i]).sin();
            let exp = x[i] + 0.5 * s * s;
            assert!((s_out[i] - exp).abs() < 1e-5);
        }
        assert!(matches!(
            snake1d_activation_f32(&mut s_out, &x, &[0.0], 1, 4),
            Err(K3Error::TensorBoundsError { .. })
        ));

        let cb = [
            1.0_f32, 2.0, 3.0, 4.0, // cb 0: id0=[1,2], id1=[3,4]
            10.0, 20.0, 30.0, 40.0, // cb 1: id0=[10,20], id1=[30,40]
        ];
        let mut rvq_out = [0.0_f32; 4];
        rvq_dequant_sum_codebooks_f32(&mut rvq_out, &cb, &[0, 1, 1, 0], 2, 2, 2, 2).expect("rvq");
        assert_eq!(rvq_out, [31.0, 42.0, 13.0, 24.0]);
        assert!(matches!(
            rvq_dequant_sum_codebooks_f32(&mut rvq_out, &cb, &[2, 0, 0, 0], 2, 2, 2, 2),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}

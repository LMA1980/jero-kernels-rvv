//! `jero-kernels-rvv`: VLA RVV 1.0 compute kernels and portable scalar fallbacks.
//!
//! Provides vector primitives (dot product, `RMSNorm`, and `Q4_K_M` block dequantization /
//! matrix-vector dot product) designed for RISC-V RVV 1.0 vector-length agnostic (`VLA`)
//! strip-mining loops compatible with both `zvl256b` (`X100`) and `zvl1024b` (`A100`) per ADR-029,
//! alongside bit-equivalent portable scalar fallbacks for cross-platform verification.

use jero_core::{K3Error, QuantType, TensorView};

pub mod aarch64_m5;
pub mod attention;
pub mod audio;
pub mod cad_dfm;
pub mod diffusion;
pub mod embed;
pub mod geometry3d;
pub mod ime;
pub mod iq_tables;
pub mod machine;
pub mod microscaling;
pub mod norm;
pub mod qoe;
pub mod quant;
pub mod quant_gemm;
pub mod quant_iq;
pub mod repack;
pub mod residual;
pub mod rope;
pub mod ssm;
pub mod swiglu;
pub mod verticals;
pub mod vision;

pub use embed as embedding;

pub use aarch64_m5::{
    Aarch64IsaCapabilities, DebertaMpsLayerRef, SingleThreadedBlasScope,
    deberta_disentangled_attention_prevalidated, enter_single_threaded_blas_scope,
    is_f32_slice_finite_fast, parse_simulated_m5_caps, probe_aarch64_capabilities,
    sgemm_nt_accelerate_prevalidated, try_mps_bitnet_mlp_sublayer_nt, try_mps_deberta_all_layers,
    try_mps_deberta_post_attn_and_next_qkv, try_mps_deberta_qkv, try_mps_dory_mlp_sublayer_nt,
    try_mps_dory_wo_l2norm_nt, try_mps_gemm_cached_with_id, try_mps_gemm_quant_group_nt,
    try_mps_relu2_ffn_nt, try_mps_swiglu_ffn_nt, try_parallel_for_m5,
};
pub use attention::{
    AttentionMaskConfig, bidirectional_attention_f32, compute_deberta_rel_pos_bucket,
    deberta_attention_scale, deberta_disentangled_attention_f32, gated_deltanet_step_f32,
    gqa_causal_attention_f32, gqa_causal_attention_prefill_f32,
    gqa_causal_attention_prefill_kv_heads_f32, gqa_causal_attention_prefill_strided_kv_f32,
    gqa_causal_attention_with_scratch_f32, gqa_kv_head_partition, mla_absorbed_attention_f32,
    pool_sequence_f32,
};
pub use audio::{
    WHISPER_FFT_POINTS, WHISPER_HOP_LENGTH, WHISPER_N_BINS_201, WHISPER_N_BINS_257, WHISPER_N_FFT,
    conv_transpose1d_f32, conv_transpose1d_f32_scalar, conv1d_k3_gelu_f32,
    conv1d_k3_gelu_f32_scalar, hann_window_f32, hann_window_f32_scalar, istft_hann_overlap_add_f32,
    istft_hann_overlap_add_f32_scalar, log_mel_spectrogram_whisper_f32,
    log_mel_spectrogram_whisper_f32_scalar, resample_polyphase_f32, resample_polyphase_f32_scalar,
    resampled_len, rfft_power_spectrum_512_f32, rvq_dequant_sum_codebooks_f32,
    rvq_dequant_sum_codebooks_f32_scalar, snake1d_activation_f32, snake1d_activation_f32_scalar,
    stft_hann_f32,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use audio::{
    conv_transpose1d_f32_rvv, conv1d_k3_gelu_f32_rvv, hann_window_f32_rvv,
    istft_hann_overlap_add_f32_rvv, log_mel_spectrogram_whisper_f32_rvv,
    resample_polyphase_f32_rvv, rvq_dequant_sum_codebooks_f32_rvv, snake1d_activation_f32_rvv,
};
pub use cad_dfm::{
    Aabb3, OverhangHistogram, Segment2d, ThicknessClearanceReport, TriangleBvh, VolumeDiffReport,
    VoxelCollisionReport, WatertightReport, bvh_ray_thickness_clearance_f32,
    face_normal_overhang_histogram_f32, mesh_watertight_edge_parity, slice_mesh_z_plane_f32,
    voxel_csg_intersection_f32, voxel_stl_volume_diff_f32,
};
pub use diffusion::{
    cfg_guidance_blend_f32, cfg_guidance_blend_f32_scalar, dpm_solver_pp_2m_step_f32,
    dpm_solver_pp_2m_step_f32_scalar, euler_flow_step_f32, euler_flow_step_f32_scalar,
    linear_attention_dit_f32, linear_attention_dit_f32_scalar,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use diffusion::{
    cfg_guidance_blend_f32_rvv, dpm_solver_pp_2m_step_f32_rvv, euler_flow_step_f32_rvv,
    linear_attention_dit_f32_rvv,
};
pub use embed::{
    EMBED_POOL_CLS, EMBED_POOL_LAST_TOKEN, EMBED_POOL_MEAN, cosine_similarity_batch_f32,
    cosine_similarity_batch_f32_scalar, pool_and_l2_normalize_f32,
    pool_and_l2_normalize_f32_scalar, rerank_sigmoid_scores_f32, rerank_sigmoid_scores_f32_scalar,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use embed::{
    cosine_similarity_batch_f32_rvv, pool_and_l2_normalize_f32_rvv, rerank_sigmoid_scores_f32_rvv,
};
pub use geometry3d::{TriMesh, marching_cubes_extract_f32, sample_triplane_f32};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use ime::tile_dot_rvv;
pub use ime::{
    TQ1_0_BLOCK_BYTES, TQ1_0_BLOCK_ELEMENTS, TQ1_LUT, TQ2_0_BLOCK_BYTES, TQ2_0_BLOCK_ELEMENTS,
    bitlinear_i8_ime, bitlinear_i8_rvv, convert_i2_s_blocks_to_tq2_0, has_ime, is_ime_enabled,
    pack_tiles_aligned128, set_ime_enabled, should_use_ime_for_batch, unpack_tq1_0_block_i8,
    unpack_tq2_0_block_i8, vlen_bytes,
};
pub use machine::{
    AxisMlpWeights, TabPfnAttentionAxis, TabPfnAttentionShape, edge_softmax_gat_f32, gelu_f32,
    gelu_f32_scalar, gelu_inplace_f32, layernorm_f32, layernorm_f32_scalar,
    layernorm_f32_vla_stripmined, spectral_mul_1d_f32, spectral_mul_2d_f32, spmm_csr_f32,
    tabpfn_dual_axis_attention_f32, tabpfn_dual_axis_self_attention_f32,
    tabpfn_feature_attention_f32, tabpfn_sample_attention_f32, tokenize_continuous_features_f32,
    tokenize_continuous_features_f32_scalar, tokenize_continuous_features_f32_vla_stripmined,
    ttm_channel_mix_f32, ttm_patch_mix_f32, ttm_time_channel_mix_f32,
    ttm_time_channel_mix_scratch_len, ttm_time_channel_mix_with_scratch_f32,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use machine::{layernorm_f32_rvv, tokenize_continuous_features_f32_rvv};
pub use microscaling::{
    IME_TILE_FILE_ALIGN, IME_TILE_FILE_HEADER_BYTES, IME_TILE_FILE_MAGIC, IME_TILE_FILE_VERSION,
    IME_TILE_FLAG_HAS_SCALES, ImeTileFileHeader, ImeTileFileView, MXFP8_BLOCK_BYTES,
    MXFP8_BLOCK_ELEMENTS, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMENTS, dequantize_mxfp8_row_bytes,
    dequantize_nvfp4_row_bytes, dot_mxfp8_row_f32, dot_mxfp8_row_f32_scalar, dot_nvfp4_row_f32,
    dot_nvfp4_row_f32_scalar, gemm_mxfp8_f32, gemm_mxfp8_ime_i8, gemm_nvfp4_f32, gemm_nvfp4_ime_i8,
    gemv_mxfp8_f32, gemv_nvfp4_f32, nvfp4_e2m1_to_i8_x2, unpack_mxfp8_block_f32,
    unpack_mxfp8_block_i8, unpack_nvfp4_block_f32, unpack_nvfp4_block_i8, write_ime_tile_8x16_file,
    write_ime_tile_8x16_stream, xielu_f32, xielu_f32_scalar,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use microscaling::{dot_mxfp8_row_f32_rvv, dot_nvfp4_row_f32_rvv, xielu_f32_rvv};
pub use norm::{
    adaln_zero_modulate_f32, adaln_zero_modulate_f32_scalar, groupnorm_silu_f32,
    groupnorm_silu_f32_scalar, l2_norm_f32, l2_norm_f32_in_place, l2_norm_f32_in_place_scalar,
    l2_norm_f32_scalar, l2_norm_inplace_f32, qk_norm_inplace, rmsnorm_unit_offset,
    rmsnorm_unit_offset_scalar,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use norm::{adaln_zero_modulate_f32_rvv, groupnorm_silu_f32_rvv, rmsnorm_unit_offset_rvv};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use norm::{l2_norm_f32_in_place_rvv, l2_norm_f32_rvv};
pub use qoe::{
    BiquadCoeffs, BiquadState, ImageLayout, anime4k_dw_sep_conv_pixel_shuffle_f32,
    anime4k_dw_sep_conv_pixel_shuffle_f32_scalar, bs1770_integrated_lufs_f32,
    bs1770_k_weight_coeffs, bs1770_k_weight_filter_f32, bs1770_k_weight_filter_f32_scalar,
    erb_complex_spectral_mask_f32, erb_complex_spectral_mask_f32_scalar,
    lpips_channel_l2_distance_f32, lpips_channel_l2_distance_f32_scalar,
    rife_flow_warp_bilinear_f32, rife_flow_warp_bilinear_f32_scalar,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use qoe::{
    anime4k_dw_sep_conv_pixel_shuffle_f32_rvv, bs1770_k_weight_filter_f32_rvv,
    erb_complex_spectral_mask_f32_rvv, lpips_channel_l2_distance_f32_rvv,
    rife_flow_warp_bilinear_f32_rvv,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use quant::dequantize_iq4_nl_row_rvv;
pub use quant::{
    BlockQ8_0, BlockQ8K, I2_S_BLOCK_BYTES, I2_S_BLOCK_ELEMENTS, I2_S_SCALE_TRAILER_BYTES,
    IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMENTS, KVALUES_IQ4NL, Q2_K_BLOCK_BYTES,
    Q2_K_BLOCK_ELEMENTS, Q3_K_BLOCK_BYTES, Q3_K_BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_ELEMENTS, Q4_1_BLOCK_BYTES, Q4_1_BLOCK_ELEMENTS, Q5_0_BLOCK_BYTES,
    Q5_0_BLOCK_ELEMENTS, Q5_1_BLOCK_BYTES, Q5_1_BLOCK_ELEMENTS, Q5_K_BLOCK_BYTES,
    Q5_K_BLOCK_ELEMENTS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMENTS, Q8_K_BLOCK_ELEMENTS, QuantizedInputQ8_0, QuantizedInputQ8K,
    bf16_to_f32_finite_fast, dequantize_i2_s_block, dequantize_i2_s_row_with_scale,
    dequantize_iq4_nl_block, dequantize_q2_k_block, dequantize_q3_k_block, dequantize_q4_0_block,
    dequantize_q4_1_block, dequantize_q5_0, dequantize_q5_0_block, dequantize_q5_1_block,
    dequantize_q5_k_block, dequantize_q5_k_block_struct, dequantize_q6_k_block,
    dequantize_q8_0_block, dequantize_row_bytes, dequantize_tensor_row, dequantize_token_row,
    f16_to_f32_finite_fast, gemv_i2_s_q8_0, gemv_iq4_nl_q8_0, gemv_multi_input_bf16_group,
    gemv_multi_input_q8_0_group, gemv_prequant_group_q8_0, gemv_prequant_group_q8k, gemv_q2_k_q8_k,
    gemv_q3_k_q8_k, gemv_q4_0_q8_0, gemv_q4_0_q8_0_4x, gemv_q4_1_q8_0, gemv_q4_k_q8_k,
    gemv_q5_0_q8_0, gemv_q5_0_q8_0_4x, gemv_q5_1_q8_0, gemv_q5_k_q8_k, gemv_q6_k_q8_k,
    gemv_q8_0_q8_0, gemv_q8_0_q8_0_4x, gemv_swiglu_pair_q8_0, gemv_swiglu_pair_q8k,
    gemv_tq1_0_q8_k, gemv_tq2_0_q8_k, matmul_f32_rows_parallel, matmul_quant_parallel,
    matvec_prequant_i2_s, matvec_prequant_iq4_nl, matvec_prequant_q2_k, matvec_prequant_q3_k,
    matvec_prequant_q4_0, matvec_prequant_q4_1, matvec_prequant_q4_k, matvec_prequant_q5_0,
    matvec_prequant_q5_1, matvec_prequant_q5_k, matvec_prequant_q6_k, matvec_prequant_q8_0,
    matvec_prequant_tq1_0, matvec_prequant_tq2_0, matvec_q5_k, matvec_q5_k_slice, quant_q8,
    quantize_row_q8_0, quantize_row_q8_0_f32, quantize_row_q8_0_in_scope,
    quantize_row_q8_0_in_scratch, quantize_row_q8_k, quantize_row_q8_k_in_scope,
    quantize_row_q8_k_in_scratch, read_i2_s_trailer_scale, unpack_i2_s_block_i8,
    unpack_iq4_nl_block_i8, unpack_q2_k_block_i8, unpack_q3_k_block_i8, unpack_q4_1_block_i8,
    unpack_q5_0_block_i8, unpack_q5_1_block_i8, validate_q5_k_dimensions, vec_dot_bf16,
    vec_dot_bf16_scalar, vec_dot_f16, vec_dot_f16_scalar, vec_dot_i2_s, vec_dot_iq4_nl,
    vec_dot_q2_k, vec_dot_q3_k, vec_dot_q4_0, vec_dot_q4_0_q8_0, vec_dot_q4_0_scalar, vec_dot_q4_1,
    vec_dot_q4_k_q8_k, vec_dot_q5_0, vec_dot_q5_0_q8_0, vec_dot_q5_0_q8_0_blocks, vec_dot_q5_1,
    vec_dot_q5_k, vec_dot_q5_k_q8_k, vec_dot_q5_k_scalar, vec_dot_q6_k, vec_dot_q6_k_q8_k,
    vec_dot_q6_k_scalar, vec_dot_q8_0, vec_dot_q8_0_q8_0, vec_dot_q8_0_scalar, vec_dot_tq1_0_q8_k,
    vec_dot_tq2_0_q8_k,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use quant::{
    vec_dot_bf16_rvv, vec_dot_f16_rvv, vec_dot_q4_0_rvv, vec_dot_q5_k_rvv, vec_dot_q6_k_rvv,
    vec_dot_q8_0_rvv,
};
pub use quant_gemm::{PreQuantizedInput, matmul_prequant_q8_parallel};
pub use quant_iq::{
    IQ_SUPER_BLOCK_ELEMENTS, IQ1_M_BLOCK_BYTES, IQ1_S_BLOCK_BYTES, IQ2_S_BLOCK_BYTES,
    IQ2_XS_BLOCK_BYTES, IQ2_XXS_BLOCK_BYTES, IQ3_S_BLOCK_BYTES, IQ3_XXS_BLOCK_BYTES,
    IQ4_XS_BLOCK_BYTES, dequantize_iq1_m_block, dequantize_iq1_s_block, dequantize_iq2_s_block,
    dequantize_iq2_xs_block, dequantize_iq2_xxs_block, dequantize_iq3_s_block,
    dequantize_iq3_xxs_block, dequantize_iq4_xs_block, gemv_iq1_m_q8_k, gemv_iq1_s_q8_k,
    gemv_iq2_s_q8_k, gemv_iq2_xs_q8_k, gemv_iq2_xxs_q8_k, gemv_iq3_s_q8_k, gemv_iq3_xxs_q8_k,
    gemv_iq4_xs_q8_k, matvec_prequant_iq1_m, matvec_prequant_iq1_s, matvec_prequant_iq2_s,
    matvec_prequant_iq2_xs, matvec_prequant_iq2_xxs, matvec_prequant_iq3_s,
    matvec_prequant_iq3_xxs, matvec_prequant_iq4_xs,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use repack::quantize_row_f32_to_q8_32_rvv;
pub use repack::{
    Aligned128, AlignedQuantMatrix, BlockScaledTileLayout, PackedNibbleMatrix, QuantizedActQ8,
    QuantizedActQ8View, RepackedWeight, gemm_q4_0_ime, gemm_q4_k_ime, gemm_repacked,
    gemm_repacked_f32, gemm_repacked_f32_rows, gemm_repacked_rows, gemm_repacked_vla_sim,
    gemv_repacked, gemv_repacked_f32, gemv_repacked_f32_rows, gemv_repacked_rows,
    gemv_repacked_view, gemv_repacked_view_rows, quantize_row_f32_to_q8_32,
    quantize_row_f32_to_q8_32_scalar, repack_into_tile_range, repack_nibble_into_tile_range,
    repack_q4_k_m_parallel_slices, repack_q5_0_to_ime_8x16,
};
pub use residual::{
    ngpt_residual_lerp_f32, ngpt_residual_lerp_f32_scalar, ngpt_residual_lerp_in_place,
    ngpt_residual_lerp_in_place_scalar, ngpt_residual_lerp_inplace_f32,
    ngpt_residual_lerp_inplace_scalar,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use residual::{
    ngpt_residual_lerp_f32_rvv, ngpt_residual_lerp_in_place_rvv, ngpt_residual_lerp_inplace_rvv,
};
pub use rope::{
    RopeScalingConfig, RopeType, apply_rope_2d_axial_f32, apply_rope_3d_axial_f32,
    apply_rope_inplace, apply_rope_inplace_with_layout, apply_rope_with_cos_sin,
    apply_rope_with_inv_freq, apply_rope_with_inv_freq_and_layout, compute_rope_cos_sin,
    precompute_rope_inv_freq,
};
pub use ssm::{
    lfm2_shortconv_step_f32, mamba2_conv1d_silu_chunk_f32, mamba2_conv1d_silu_step,
    mamba2_ssd_chunk_scan_f32, mamba2_ssd_intra_chunk_ime_i8, mamba2_ssd_state_step_f32,
    rwkv_token_shift_lerp_f32, rwkv_token_shift_lerp_sequence_f32,
    rwkv7_wkv_delta_rule_sequence_f32, rwkv7_wkv_delta_rule_step_f32, silu_scalar_f32,
    softplus_f32,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use swiglu::swiglu_f32_rvv;
pub use swiglu::{
    bf16_to_f32_finite, bf16_to_f32_ieee, geglu_f32, gelu_scalar_f32, logit_softcap_tanh_inplace,
    swiglu_f32, swiglu_f32_scalar,
};
pub use verticals::{
    BayerPattern, PointPillarsConfig, Se3Transform, bandpass_biquad_coeffs,
    bayer14_demosaic_rgb_f32, biquad_filterbank_f32, hounsfield_window_norm_i16_to_f32,
    hounsfield_window_norm_i16_to_f32_scalar, notch_biquad_coeffs, pointpillars_scatter_f32,
    se3_compose, se3_transform_points_f32, se3_transform_points_f32_scalar, tetrahedral_lut3d_f32,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use verticals::{hounsfield_window_norm_i16_to_f32_rvv, se3_transform_points_f32_rvv};
pub use vision::{
    CausalConv3dParams, Conv2dParams, DetectionBox2d, causal_conv3d_tiled_f32,
    conv_transpose2d_f32, conv2d_f32, conv2d_i8_ime_im2col, conv2d_patch_embed_f32,
    conv2d_patch_embed_f32_scalar, interpolate_2d_pos_embed_f32, mask_bilinear_threshold_f32,
    nms_boxes_iou_f32, pixel_shuffle_merge_2x2_f32, pixel_shuffle_merge_2x2_f32_scalar,
    resize_rgb_bilinear_norm_f32, resize_rgb_bilinear_norm_f32_scalar, roi_align_2d_f32,
    upsample_bicubic_2x_f32, upsample_nearest_2x_f32,
};
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub use vision::{
    conv2d_patch_embed_f32_rvv, pixel_shuffle_merge_2x2_f32_rvv, resize_rgb_bilinear_norm_f32_rvv,
};

/// Number of scalar elements per `Q4_K_M` super-block.
pub const Q4_K_M_BLOCK_ELEMENTS: usize = 256;

/// Storage size in bytes of a single `Q4_K_M` super-block.
pub const Q4_K_M_BLOCK_BYTES: usize = 144;

/// Vector kernel dispatch trait for dense and quantized tensor operations.
pub trait VectorKernel: Send + Sync + std::fmt::Debug {
    /// Computes the dot product of two single-precision floating-point slices.
    fn dot_product_f32(&self, a: &[f32], b: &[f32]) -> f32;

    /// Computes Root Mean Square Normalization (`RMSNorm`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if slice lengths do not match or are empty.
    fn rmsnorm(
        &self,
        output: &mut [f32],
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<(), K3Error>;

    /// Computes matrix-vector multiplication with `Q4_K_M` quantized weights.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions do not align or weights are malformed.
    fn vec_dot_q4_k_m(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error>;

    /// Computes matrix-vector multiplication with `Q8_0` quantized weights.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions do not align or weights are malformed.
    fn vec_dot_q8_0(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error>;

    /// Computes matrix-vector multiplication with `Q6_K` quantized weights.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions do not align or weights are malformed.
    fn vec_dot_q6_k(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error>;

    /// Computes matrix-vector multiplication with `Q5_K` quantized weights.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions do not align or weights are malformed.
    fn vec_dot_q5_k(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error>;

    /// Computes gated `SwiGLU` activation (`silu(gate) * up`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if slice lengths mismatch or are empty.
    fn swiglu_f32(&self, out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<(), K3Error> {
        swiglu_f32(out, gate, up)
    }

    /// Computes `RoPE` cosine/sine tables into caller-supplied scratch slices without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if slice lengths mismatch or frequency parameters are invalid.
    fn compute_rope_cos_sin(
        &self,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        inv_freq: Option<&[f32]>,
        cos_out: &mut [f32],
        sin_out: &mut [f32],
    ) -> Result<(), K3Error> {
        compute_rope_cos_sin(pos, freq_base, freq_scale, inv_freq, cos_out, sin_out)
    }

    /// Applies rotary position embeddings in-place using precomputed `cos`/`sin` tables.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if head/rotary dimensions or table lengths are invalid.
    #[expect(
        clippy::too_many_arguments,
        reason = "zero-allocation RoPE kernel takes explicit head geometry, layout, and cos/sin slices"
    )]
    fn apply_rope_with_cos_sin(
        &self,
        x: &mut [f32],
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_type: RopeType,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), K3Error> {
        apply_rope_with_cos_sin(x, num_heads, head_dim, rotary_dim, rope_type, cos, sin)
    }

    fn argmax_f32(&self, logits: &[f32]) -> Option<usize> {
        argmax_f32(logits)
    }

    /// Tokenizes continuous scalar features (`raw[i] * weight[i, d] + bias[i, d]`) for
    /// `FT-Transformer`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on zero/overflow dimensions, mismatched slice
    /// lengths, or non-finite inputs.
    fn tokenize_continuous_features_f32(
        &self,
        out: &mut [f32],
        raw: &[f32],
        weight: &[f32],
        bias: &[f32],
        n_features: usize,
        d_token: usize,
    ) -> Result<(), K3Error> {
        tokenize_continuous_features_f32(out, raw, weight, bias, n_features, d_token)
    }

    /// Evaluates element-wise `GELU_tanh` activation into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if slices mismatch/are empty or `input` is non-finite.
    fn gelu_f32(&self, out: &mut [f32], input: &[f32]) -> Result<(), K3Error> {
        gelu_f32(out, input)
    }

    /// Evaluates Layer Normalization over `input` with optional affine scale/bias into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if geometry is invalid, `eps <= 0`, or entries are non-finite.
    fn layernorm_f32(
        &self,
        out: &mut [f32],
        input: &[f32],
        weight: Option<&[f32]>,
        bias: Option<&[f32]>,
        eps: f32,
    ) -> Result<(), K3Error> {
        layernorm_f32(out, input, weight, bias, eps)
    }

    /// Executes a `TinyTimeMixers` (`TTM`) dual-axis (`time/patch` + `channel`) residual MLP mixer.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on geometry mismatch, `eps <= 0`, or non-finite values.
    #[expect(
        clippy::too_many_arguments,
        reason = "TTM kernel receives tensor dimensions, dual axis weights, and normalization epsilon"
    )]
    fn ttm_time_channel_mix_f32(
        &self,
        out: &mut [f32],
        input: &[f32],
        n_patches: usize,
        n_channels: usize,
        time_weights: &AxisMlpWeights<'_>,
        channel_weights: &AxisMlpWeights<'_>,
        eps: f32,
    ) -> Result<(), K3Error> {
        ttm_time_channel_mix_f32(
            out,
            input,
            n_patches,
            n_channels,
            time_weights,
            channel_weights,
            eps,
        )
    }

    /// Dispatches `TabPFN-v2` dual-axis attention along `axis` (`Feature` or `Sample`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid geometry/scale, buffer mismatch, or non-finite inputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "dual-axis attention dispatches explicit Q/K/V slices, table shape, axis selector, and scale"
    )]
    fn tabpfn_dual_axis_attention_f32(
        &self,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        shape: TabPfnAttentionShape,
        axis: TabPfnAttentionAxis,
        scale: f32,
    ) -> Result<(), K3Error> {
        tabpfn_dual_axis_attention_f32(out, q, k, v, shape, axis, scale)
    }
}

/// Baseline RVV 1.0 / portable scalar kernel dispatcher (US-01.6.2, ADR-029).
#[derive(Debug, Clone, Copy, Default)]
pub struct BaselineKernel;

/// Alias for [`BaselineKernel`] exposing RVV-dispatched kernel methods on `riscv64` targets.
pub type RvvKernel = BaselineKernel;

impl BaselineKernel {
    /// Creates a new baseline kernel dispatcher.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl VectorKernel for BaselineKernel {
    fn dot_product_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            dot_product_f32_rvv(a, b)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64_m5::dot_product_f32_neon(a, b)
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            dot_product_f32_scalar(a, b)
        }
    }

    fn rmsnorm(
        &self,
        output: &mut [f32],
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<(), K3Error> {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            rmsnorm_rvv(output, input, weight, eps)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            aarch64_m5::rmsnorm_neon(output, input, weight, eps)
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            rmsnorm_scalar(output, input, weight, eps)
        }
    }

    fn vec_dot_q4_k_m(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error> {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            vec_dot_q4_k_m_rvv(output, weights, input)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            quant::vec_dot_q4_k_m_aarch64(output, weights, input)
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            vec_dot_q4_k_m_scalar(output, weights, input)
        }
    }

    fn vec_dot_q8_0(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error> {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            vec_dot_q8_0_rvv(output, weights, input)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            quant::vec_dot_q8_0_aarch64(output, weights, input)
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            vec_dot_q8_0_scalar(output, weights, input)
        }
    }

    fn vec_dot_q6_k(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error> {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            vec_dot_q6_k_rvv(output, weights, input)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            quant::vec_dot_q6_k_aarch64(output, weights, input)
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            vec_dot_q6_k_scalar(output, weights, input)
        }
    }

    fn vec_dot_q5_k(
        &self,
        output: &mut [f32],
        weights: &TensorView<'_>,
        input: &[f32],
    ) -> Result<(), K3Error> {
        #[cfg(all(target_arch = "riscv64", not(miri)))]
        {
            vec_dot_q5_k_rvv(output, weights, input)
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            quant::vec_dot_q5_k_aarch64(output, weights, input)
        }
        #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
        {
            vec_dot_q5_k_scalar(output, weights, input)
        }
    }

    fn swiglu_f32(&self, out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<(), K3Error> {
        swiglu_f32(out, gate, up)
    }

    fn compute_rope_cos_sin(
        &self,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        inv_freq: Option<&[f32]>,
        cos_out: &mut [f32],
        sin_out: &mut [f32],
    ) -> Result<(), K3Error> {
        compute_rope_cos_sin(pos, freq_base, freq_scale, inv_freq, cos_out, sin_out)
    }

    fn apply_rope_with_cos_sin(
        &self,
        x: &mut [f32],
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_type: RopeType,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), K3Error> {
        apply_rope_with_cos_sin(x, num_heads, head_dim, rotary_dim, rope_type, cos, sin)
    }

    fn argmax_f32(&self, logits: &[f32]) -> Option<usize> {
        argmax_f32(logits)
    }

    fn tokenize_continuous_features_f32(
        &self,
        out: &mut [f32],
        raw: &[f32],
        weight: &[f32],
        bias: &[f32],
        n_features: usize,
        d_token: usize,
    ) -> Result<(), K3Error> {
        tokenize_continuous_features_f32(out, raw, weight, bias, n_features, d_token)
    }

    fn gelu_f32(&self, out: &mut [f32], input: &[f32]) -> Result<(), K3Error> {
        gelu_f32(out, input)
    }

    fn layernorm_f32(
        &self,
        out: &mut [f32],
        input: &[f32],
        weight: Option<&[f32]>,
        bias: Option<&[f32]>,
        eps: f32,
    ) -> Result<(), K3Error> {
        layernorm_f32(out, input, weight, bias, eps)
    }

    fn ttm_time_channel_mix_f32(
        &self,
        out: &mut [f32],
        input: &[f32],
        n_patches: usize,
        n_channels: usize,
        time_weights: &AxisMlpWeights<'_>,
        channel_weights: &AxisMlpWeights<'_>,
        eps: f32,
    ) -> Result<(), K3Error> {
        ttm_time_channel_mix_f32(
            out,
            input,
            n_patches,
            n_channels,
            time_weights,
            channel_weights,
            eps,
        )
    }

    fn tabpfn_dual_axis_attention_f32(
        &self,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        shape: TabPfnAttentionShape,
        axis: TabPfnAttentionAxis,
        scale: f32,
    ) -> Result<(), K3Error> {
        tabpfn_dual_axis_attention_f32(out, q, k, v, shape, axis, scale)
    }
}

/// Returns the deterministic lowest index of the maximum non-`NaN` element in `logits` using
/// portable scalar scan (`None` when `logits` is empty or all `NaN`).
#[must_use]
pub fn argmax_f32_scalar(logits: &[f32]) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }
    best_idx
}

/// Returns the deterministic lowest index of the maximum non-`NaN` element in `logits` using VLA
/// RVV 1.0 (`vfredmax.vs` + `vmfeq.vf` + `vfirst.m`), returning `None` for empty or all-`NaN` slices.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[must_use]
pub fn argmax_f32_rvv(logits: &[f32]) -> Option<usize> {
    if logits.is_empty() {
        return None;
    }

    let neg_inf = f32::NEG_INFINITY;
    let ptr = logits.as_ptr();
    let rem = logits.len();
    let max_val: f32;
    // SAFETY: `logits` has `rem` readable `f32` elements; Pass 1 scans VLA `e32, m2` (`LMUL <= m2`,
    // `VLEN >= 128`-safe) masking non-NaN lanes via `vmfeq.vv` before `vfredmax.vs`.
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.v.f v24, {ninf}",
            "2:",
            "vsetvli {vl}, {rem}, e32, m2, ta, ma",
            "vle32.v v8, ({px})",
            "vmfeq.vv v0, v8, v8",
            "vfredmax.vs v24, v8, v24, v0.t",
            "slli t0, {vl}, 2",
            "add {px}, {px}, t0",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {maxv}, v24",
            px = inout(reg) ptr => _,
            rem = inout(reg) rem => _,
            ninf = in(freg) neg_inf,
            maxv = out(freg) max_val,
            vl = out(reg) _,
            out("t0") _,
            out("v0") _,
            out("v8") _,
            out("v9") _,
            out("v24") _,
            options(nostack, readonly),
        );
    }

    let ptr2 = logits.as_ptr();
    let rem2 = logits.len();
    let base_idx = 0_usize;
    let found_idx: isize;
    // SAFETY: `logits` has `rem2` readable `f32` elements; Pass 2 finds the lowest index matching
    // `max_val` via `vmfeq.vf` + `vfirst.m`. If all elements are `NaN`, `max_val` stays `-Inf`
    // and `vmfeq.vf` matches zero elements so `found_idx == -1`.
    unsafe {
        core::arch::asm!(
            "li {found}, -1",
            "2:",
            "vsetvli {vl}, {rem}, e32, m2, ta, ma",
            "vle32.v v8, ({px})",
            "vmfeq.vf v0, v8, {maxv}",
            "vfirst.m t1, v0",
            "bgez t1, 3f",
            "slli t0, {vl}, 2",
            "add {px}, {px}, t0",
            "add {base}, {base}, {vl}",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "j 4f",
            "3:",
            "add {found}, {base}, t1",
            "4:",
            px = inout(reg) ptr2 => _,
            rem = inout(reg) rem2 => _,
            base = inout(reg) base_idx => _,
            maxv = in(freg) max_val,
            found = out(reg) found_idx,
            vl = out(reg) _,
            out("t0") _,
            out("t1") _,
            out("v0") _,
            out("v8") _,
            out("v9") _,
            options(nostack, readonly),
        );
    }

    usize::try_from(found_idx).ok()
}

/// Returns the deterministic lowest index of the maximum non-`NaN` logit, or `None` when `logits`
/// is empty or contains only `NaN` values.
///
/// Dispatches to `argmax_f32_rvv` on `riscv64` targets and [`argmax_f32_scalar`] elsewhere.
#[must_use]
pub fn argmax_f32(logits: &[f32]) -> Option<usize> {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        argmax_f32_rvv(logits)
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64_m5::argmax_f32_neon(logits)
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        argmax_f32_scalar(logits)
    }
}

/// Strictly converts an IEEE 754 half-precision `f16` bit pattern (`u16`) to single-precision `f32`,
/// preserving `NaN`, `±Inf`, signed zeros, subnormals, and normal values.
#[must_use]
pub fn f16_to_f32_ieee(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x0001);
    let exp = u32::from((bits >> 10) & 0x001F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e = 127u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_bits = (sign << 31) | (e << 23) | (m << 13);
        f32::from_bits(f32_bits)
    } else if exp == 0x1F {
        let f32_bits = if mant == 0 {
            (sign << 31) | 0x7F80_0000
        } else {
            // Preserve non-zero NaN payload while setting canonical quiet NaN bit.
            (sign << 31) | 0x7FC0_0000 | (mant << 13)
        };
        f32::from_bits(f32_bits)
    } else {
        let f32_exp = exp + (127 - 15);
        let f32_bits = (sign << 31) | (f32_exp << 23) | (mant << 13);
        f32::from_bits(f32_bits)
    }
}

/// Converts an IEEE 754 half-precision `f16` bit pattern (`u16`) to single-precision `f32`.
/// Non-finite (`NaN`/`±Inf`) half-precision bit patterns are clamped deterministically to `0.0_f32`
/// so malformed or sentinel block headers never poison activations or inject non-zero scales.
#[must_use]
pub fn f16_to_f32_finite(bits: u16) -> f32 {
    let val = f16_to_f32_ieee(bits);
    if val.is_finite() { val } else { 0.0_f32 }
}

/// Dequantizes a single 144-byte `Q4_K_M` super-block into 256 `f32` elements (ADR-017, US-01.6.2).
pub fn dequantize_q4_k_m_block(
    block: &[u8; Q4_K_M_BLOCK_BYTES],
    out: &mut [f32; Q4_K_M_BLOCK_ELEMENTS],
) {
    let d_bits = u16::from_le_bytes([block[0], block[1]]);
    let dmin_bits = u16::from_le_bytes([block[2], block[3]]);
    let d = f16_to_f32_finite(d_bits);
    let dmin = f16_to_f32_finite(dmin_bits);

    let scales = &block[4..16];
    let qs = &block[16..144];

    // Extract 8 sub-block scales (sc) and mins (m) from the 12-byte packed scale table
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 0x3F;
        m[j] = scales[j + 4] & 0x3F;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }

    // Dequantize 256 4-bit values in 4 chunks of 64 elements (32 low nibbles + 32 high nibbles)
    let mut out_idx = 0usize;
    let mut q_offset = 0usize;
    for chunk in 0..4 {
        let is = chunk * 2;
        let d1 = d * f32::from(sc[is]);
        let m1 = dmin * f32::from(m[is]);
        let d2 = d * f32::from(sc[is + 1]);
        let m2 = dmin * f32::from(m[is + 1]);

        for l in 0..32 {
            let q_low = qs[q_offset + l] & 0x0F;
            out[out_idx + l] = d1 * f32::from(q_low) - m1;
        }
        for l in 0..32 {
            let q_high = (qs[q_offset + l] >> 4) & 0x0F;
            out[out_idx + 32 + l] = d2 * f32::from(q_high) - m2;
        }

        out_idx += 64;
        q_offset += 32;
    }
}

/// Computes the dot product of two `f32` slices using portable scalar arithmetic.
#[must_use]
pub fn dot_product_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut sum = 0.0_f32;
    for i in 0..len {
        sum += a[i] * b[i];
    }
    sum
}

/// Simulates VLA RVV 1.0 strip-mining dot product with an explicit hardware `vlen_bits`
/// (`256` for `zvl256b` on `X100` or `1024` for `zvl1024b` on `A100`) to verify bit-identical
/// ordered reductions across vector register widths.
#[must_use]
pub fn dot_product_f32_vla_stripmined(a: &[f32], b: &[f32], vlen_bits: usize) -> f32 {
    let len = a.len().min(b.len());
    let vlmax = (vlen_bits / 32).max(1);
    let mut acc = 0.0_f32;
    let mut idx = 0usize;
    while idx < len {
        let vl = (len - idx).min(vlmax);
        // Simulate vfmul.vv + ordered vfredusum.vs into scalar accumulator `acc`
        for lane in 0..vl {
            acc += a[idx + lane] * b[idx + lane];
        }
        idx += vl;
    }
    acc
}

/// Computes the dot product of two `f32` slices using a 4x-unrolled VLA RVV 1.0 `e32, m4`
/// (`vfmacc.vv` + `vfredusum.vs`) loop compatible with both `zvl256b` (`X100`) and `zvl1024b` (`A100`).
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[must_use]
#[allow(unused_assignments)]
pub fn dot_product_f32_rvv(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }

    let mut ptr_a = a.as_ptr();
    let mut ptr_b = b.as_ptr();
    let mut rem = len;
    let sum: f32;

    // SAFETY: `ptr_a` and `ptr_b` are valid for `rem` `f32` elements.
    // Two independent `e32, m4` accumulators (`v0` and `v4`) unroll 4 `vlmax` chunks per loop
    // iteration, followed by a `tu, ma` (tail-undisturbed) strip-mined tail loop and a final
    // `vlmax` `vfredusum.vs` reduction into `v24[0]`.
    unsafe {
        core::arch::asm!(
            "vsetvli t0, zero, e32, m4, ta, ma",
            "vmv.v.i v0, 0",
            "vmv.v.i v4, 0",
            "slli t1, t0, 2",
            "slli t2, t0, 2",
            "bltu {rem}, t2, 3f",
            "2:",
            "vle32.v v8, ({pa})",
            "vle32.v v12, ({pb})",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "vfmacc.vv v0, v8, v12",
            "vle32.v v16, ({pa})",
            "vle32.v v20, ({pb})",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "vfmacc.vv v4, v16, v20",
            "vle32.v v8, ({pa})",
            "vle32.v v12, ({pb})",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "vfmacc.vv v0, v8, v12",
            "vle32.v v16, ({pa})",
            "vle32.v v20, ({pb})",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "vfmacc.vv v4, v16, v20",
            "sub {rem}, {rem}, t2",
            "bgeu {rem}, t2, 2b",
            "3:",
            "vfadd.vv v0, v0, v4",
            "beqz {rem}, 5f",
            "4:",
            "vsetvli t3, {rem}, e32, m4, tu, ma",
            "vle32.v v8, ({pa})",
            "vle32.v v12, ({pb})",
            "vfmacc.vv v0, v8, v12",
            "slli t1, t3, 2",
            "add {pa}, {pa}, t1",
            "add {pb}, {pb}, t1",
            "sub {rem}, {rem}, t3",
            "bnez {rem}, 4b",
            "5:",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v24, 0",
            "vsetvli zero, t0, e32, m4, ta, ma",
            "vfredusum.vs v24, v0, v24",
            "vfmv.f.s {sum}, v24",
            pa = inout(reg) ptr_a,
            pb = inout(reg) ptr_b,
            rem = inout(reg) rem,
            sum = out(freg) sum,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("t3") _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            options(nostack, readonly),
        );
    }

    sum
}

/// Computes Root Mean Square Normalization (`RMSNorm`) using scalar arithmetic.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `output`, `input`, and `weight` lengths
/// do not match or if the slice is empty.
pub fn rmsnorm_scalar(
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

    let sum_sq = dot_product_f32_scalar(input, input);
    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let scale = 1.0_f32 / (mean_sq + eps).sqrt();

    for i in 0..len {
        output[i] = input[i] * scale * weight[i];
    }

    Ok(())
}

/// Computes Root Mean Square Normalization (`RMSNorm`) using VLA RVV 1.0 inline assembly.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `output`, `input`, and `weight` lengths
/// do not match or if the slice is empty.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn rmsnorm_rvv(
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

    let sum_sq = dot_product_f32_rvv(input, input);
    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let scale = 1.0_f32 / (mean_sq + eps).sqrt();

    let mut ptr_out = output.as_mut_ptr();
    let mut ptr_in = input.as_ptr();
    let mut ptr_w = weight.as_ptr();
    let mut rem = len;

    // SAFETY: `ptr_out`, `ptr_in`, and `ptr_w` are valid for `rem` f32 elements.
    // VLA RVV 1.0 strip-mining scales `input` by `scale` and multiplies elementwise by `weight`.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m1, ta, ma",
            "vle32.v v1, ({pin})",
            "vfmul.vf v1, v1, {scale}",
            "vle32.v v2, ({pw})",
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
            scale = in(freg) scale,
            out("t0") _,
            out("t1") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
    }

    Ok(())
}

/// Computes Sub-Layer Normalization (`SubLN`): `RMSNorm` followed by dynamic per-token `absmax`
/// quantization into signed 8-bit integers (`i8`).
///
/// # Mathematical Formulation
///
/// 1. Computes `RMSNorm`:
///    `x_norm[i] = (input[i] / sqrt(mean(input^2) + eps)) * norm_weight[i]`
/// 2. Determines dynamic per-token absolute maximum:
///    `max_val = max_i |x_norm[i]|`
/// 3. Computes dequantization scale:
///    `scale = max_val / 127.0`
/// 4. Quantizes symmetrically to `i8`:
///    `out_i8[i] = round(x_norm[i] / scale).clamp(-128.0, 127.0) as i8`
///
/// # Safety and Numerical Stability
///
/// If $max\_val < 10^{-12}$ or is non-finite (`NaN`), `out_i8` is filled with zeroes and a safe
/// scale of `1.0 / 127.0` is returned without division by zero or NaN propagation.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if slice lengths do not match or are empty.
pub fn subln_quantize_absmax_i8(
    out_i8: &mut [i8],
    input: &[f32],
    norm_weight: &[f32],
    eps: f32,
) -> Result<f32, K3Error> {
    let len = input.len();
    if len == 0 || out_i8.len() != len || norm_weight.len() != len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "subln".to_owned(),
            offset: 0,
            byte_len: size_of_val(out_i8),
            buffer_len: size_of_val(input),
            reason: format!(
                "dimension mismatch: input={len}, out_i8={}, norm_weight={}",
                out_i8.len(),
                norm_weight.len()
            ),
        });
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    let sum_sq = dot_product_f32_rvv(input, input);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    let sum_sq = aarch64_m5::dot_product_f32_neon(input, input);
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    let sum_sq = dot_product_f32_scalar(input, input);

    #[expect(clippy::cast_precision_loss, reason = "length fits comfortably in f32")]
    let mean_sq = sum_sq / (len as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();

    // Pass 1: compute max absolute value of normalized activation without heap allocation
    let mut max_val = 0.0_f32;
    for i in 0..len {
        let x_norm = input[i] * inv_rms * norm_weight[i];
        let abs_val = x_norm.abs();
        if abs_val > max_val {
            max_val = abs_val;
        }
    }

    // Defensive guard: all-zero, near-zero, or NaN inputs
    if max_val.is_nan() || max_val < 1e-12_f32 {
        out_i8.fill(0);
        return Ok(1.0_f32 / 127.0_f32);
    }

    let scale = max_val / 127.0_f32;

    // Pass 2: quantize into out_i8
    for i in 0..len {
        let x_norm = input[i] * inv_rms * norm_weight[i];
        let q = (x_norm / scale).round().clamp(-128.0_f32, 127.0_f32);
        #[expect(clippy::cast_possible_truncation, reason = "clamped to [-128, 127]")]
        {
            out_i8[i] = q as i8;
        }
    }

    Ok(scale)
}

/// Computes the gated $\text{ReLU}^2$ activation: `out[i] = max(0.0, gate[i])^2 * up[i]`.
///
/// Used in `bitnet-b1.58-2B-4T` feed-forward networks (FFN) to provide strong non-linear gating
/// while maintaining sparsity.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `out`, `gate`, and `up` lengths do not match or are empty.
pub fn relu_squared_gate_f32(out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<(), K3Error> {
    let len = gate.len();
    if len == 0 || out.len() != len || up.len() != len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "relu_squared".to_owned(),
            offset: 0,
            byte_len: size_of_val(out),
            buffer_len: size_of_val(gate),
            reason: format!(
                "dimension mismatch: gate={len}, up={}, out={}",
                up.len(),
                out.len()
            ),
        });
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        relu_squared_gate_rvv(out, gate, up);
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        aarch64_m5::relu_squared_gate_neon(out, gate, up);
    }
    #[cfg(any(not(any(target_arch = "riscv64", target_arch = "aarch64")), miri))]
    {
        relu_squared_gate_scalar(out, gate, up);
    }

    Ok(())
}

/// Portable scalar $\text{ReLU}^2$ gating.
pub fn relu_squared_gate_scalar(out: &mut [f32], gate: &[f32], up: &[f32]) {
    let len = gate.len().min(out.len()).min(up.len());
    for i in 0..len {
        let g = gate[i];
        let relu = if g > 0.0_f32 { g } else { 0.0_f32 };
        out[i] = relu * relu * up[i];
    }
}

/// VLA RVV 1.0 SIMD accelerated $\text{ReLU}^2$ gating.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[allow(unused_assignments)]
pub fn relu_squared_gate_rvv(out: &mut [f32], gate: &[f32], up: &[f32]) {
    let len = gate.len().min(out.len()).min(up.len());
    if len == 0 {
        return;
    }
    let mut pg = gate.as_ptr();
    let mut pu = up.as_ptr();
    let mut po = out.as_mut_ptr();
    let mut rem = len;
    let zero = 0.0_f32;

    // SAFETY: `pg`, `pu`, and `po` point to valid slices of length at least `rem` f32 elements.
    // Strip-mined RVV 1.0 loop computes max(0.0, gate[i])^2 * up[i] compatible with both X100 and A100.
    unsafe {
        core::arch::asm!(
            "2:",
            "vsetvli t0, {rem}, e32, m1, ta, ma",
            "vle32.v v1, ({pg})",
            "vfmax.vf v1, v1, {zero}",
            "vfmul.vv v1, v1, v1",
            "vle32.v v2, ({pu})",
            "vfmul.vv v1, v1, v2",
            "vse32.v v1, ({po})",
            "slli t1, t0, 2",
            "add {pg}, {pg}, t1",
            "add {pu}, {pu}, t1",
            "add {po}, {po}, t1",
            "sub {rem}, {rem}, t0",
            "bnez {rem}, 2b",
            pg = inout(reg) pg,
            pu = inout(reg) pu,
            po = inout(reg) po,
            rem = inout(reg) rem,
            zero = in(freg) zero,
            out("t0") _,
            out("t1") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
    }
}

pub(crate) fn validate_q4_k_m_dimensions(
    output_len: usize,
    weights: &TensorView<'_>,
    input_len: usize,
) -> Result<(usize, usize), K3Error> {
    if weights.quant() != QuantType::Q4_K_M {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!("expected Q4_K_M quant type, got {:?}", weights.quant()),
        });
    }

    let shape = weights.shape();
    if shape.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: "empty tensor shape".to_owned(),
        });
    }

    if shape.len() == 2 {
        let dim0 = shape[0];
        let dim1 = shape[1];
        // Support both [rows, cols] (row-major) and [cols, rows] (GGUF ne[0]=cols, ne[1]=rows)
        if output_len == dim0 && input_len == dim1 && dim1 % Q4_K_M_BLOCK_ELEMENTS == 0 {
            return Ok((dim0, dim1));
        }
        if output_len == dim1 && input_len == dim0 && dim0 % Q4_K_M_BLOCK_ELEMENTS == 0 {
            return Ok((dim1, dim0));
        }
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "matrix shape [{dim0}, {dim1}] does not match output len {output_len} and Q4_K_M-aligned input len {input_len}"
            ),
        });
    }

    let total_elems = weights.num_elements();
    if input_len == 0
        || output_len == 0
        || input_len % Q4_K_M_BLOCK_ELEMENTS != 0
        || output_len * input_len != total_elems
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "tensor elements {total_elems} do not match output len {output_len} * input len {input_len}"
            ),
        });
    }

    Ok((output_len, input_len))
}

/// Computes matrix-vector multiplication with `Q4_K_M` quantized weights using portable scalar arithmetic.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the tensor quantization type is not
/// `Q4_K_M` or dimensions mismatch.
pub fn vec_dot_q4_k_m_scalar(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let (rows, cols) = validate_q4_k_m_dimensions(output.len(), weights, input.len())?;
    let blocks_per_row = cols / Q4_K_M_BLOCK_ELEMENTS;
    let raw_bytes = weights.as_bytes();
    let mut dequant_buf = [0.0_f32; Q4_K_M_BLOCK_ELEMENTS];

    for (row, out_slot) in output.iter_mut().enumerate().take(rows) {
        let mut row_sum = 0.0_f32;
        for blk_idx in 0..blocks_per_row {
            let block_index = row * blocks_per_row + blk_idx;
            let byte_start = block_index * Q4_K_M_BLOCK_BYTES;
            let byte_end = byte_start + Q4_K_M_BLOCK_BYTES;
            let block_slice: &[u8; Q4_K_M_BLOCK_BYTES] = raw_bytes[byte_start..byte_end]
                .try_into()
                .map_err(|_| K3Error::TensorBoundsError {
                    tensor_name: weights.name().to_owned(),
                    offset: byte_start,
                    byte_len: Q4_K_M_BLOCK_BYTES,
                    buffer_len: raw_bytes.len(),
                    reason: "failed to slice Q4_K_M block".to_owned(),
                })?;

            dequantize_q4_k_m_block(block_slice, &mut dequant_buf);
            let input_sub =
                &input[blk_idx * Q4_K_M_BLOCK_ELEMENTS..(blk_idx + 1) * Q4_K_M_BLOCK_ELEMENTS];
            row_sum += dot_product_f32_scalar(&dequant_buf, input_sub);
        }
        *out_slot = row_sum;
    }

    Ok(())
}

/// Computes matrix-vector multiplication with `Q4_K_M` quantized weights using 4-row RVV integer
/// `Q4_K_M x Q8_K` GEMV over stack-chunked `BlockQ8K` activations (zero heap allocations).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the tensor quantization type is not
/// `Q4_K_M` or dimensions mismatch.
#[cfg(all(target_arch = "riscv64", not(miri)))]
pub fn vec_dot_q4_k_m_rvv(
    output: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    quant::vec_dot_q4_k_m_4row_rvv(output, weights, input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product_f32_scalar_and_vla_equivalence() {
        let a: Vec<f32> = (0..64_u8).map(|i| f32::from(i) * 0.25 - 3.0).collect();
        let b: Vec<f32> = (0..64_u8).map(|i| f32::from(i % 7) * 0.5 + 0.1).collect();

        let scalar = dot_product_f32_scalar(&a, &b);
        let zvl256b = dot_product_f32_vla_stripmined(&a, &b, 256);
        let zvl1024b = dot_product_f32_vla_stripmined(&a, &b, 1024);
        let kernel = BaselineKernel::new().dot_product_f32(&a, &b);

        assert_eq!(scalar.to_bits(), zvl256b.to_bits());
        assert_eq!(scalar.to_bits(), zvl1024b.to_bits());
        assert!((scalar - kernel).abs() < 1e-4);
    }

    #[test]
    fn test_rmsnorm_scalar() {
        let input = [2.0_f32, 2.0, 2.0, 2.0];
        let weight = [1.0_f32, 1.0, 1.0, 1.0];
        let mut output = [0.0_f32; 4];
        let eps = 1e-5_f32;

        BaselineKernel::new()
            .rmsnorm(&mut output, &input, &weight, eps)
            .expect("rmsnorm succeeds");
        for &val in &output {
            assert!((val - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_rmsnorm_mismatch_errors() {
        let input = [1.0_f32; 4];
        let weight = [1.0_f32; 3];
        let mut output = [0.0_f32; 4];
        let err = rmsnorm_scalar(&mut output, &input, &weight, 1e-5);
        assert!(matches!(err, Err(K3Error::TensorBoundsError { .. })));
    }

    #[test]
    fn test_q4_k_m_dequantization_and_vec_dot_us01_6_2() {
        // Construct 2 blocks (288 bytes) representing a [2, 256] or [256, 2] Q4_K_M matrix
        let mut raw = [0u8; 288];
        for blk in 0..2_u8 {
            let base = usize::from(blk) * Q4_K_M_BLOCK_BYTES;
            // d = 1.0 in f16 (0x3C00), dmin = 0.0 in f16 (0x0000)
            raw[base..base + 2].copy_from_slice(&0x3C00_u16.to_le_bytes());
            raw[base + 2..base + 4].copy_from_slice(&0x0000_u16.to_le_bytes());
            // scales = 1 for all sub-blocks
            for s in &mut raw[base + 4..base + 8] {
                *s = 1;
            }
            // qs nibbles: low nibble = (blk + 1), high nibble = (blk + 2)
            let nibble_byte = ((blk + 2) << 4) | (blk + 1);
            for q in &mut raw[base + 16..base + 144] {
                *q = nibble_byte;
            }
        }

        let view =
            TensorView::from_bytes("blk.0.attn_q.weight", QuantType::Q4_K_M, &[256, 2], 0, &raw)
                .expect("create Q4_K_M view");
        let input = [1.0_f32; 256];
        let mut output = [0.0_f32; 2];

        BaselineKernel::new()
            .vec_dot_q4_k_m(&mut output, &view, &input)
            .expect("vec_dot_q4_k_m succeeds");

        assert!(output[0] > 0.0);
        assert!(output[1] > output[0]);
    }

    #[test]
    fn test_argmax_f32_edge_cases_and_trait_dispatch() {
        assert_eq!(argmax_f32(&[]), None);
        assert_eq!(argmax_f32(&[f32::NAN, f32::NAN, f32::NAN]), None);
        assert_eq!(argmax_f32(&[f32::NEG_INFINITY, f32::NAN]), Some(0));
        assert_eq!(argmax_f32(&[-0.0_f32, 0.0_f32, -0.0_f32]), Some(0));
        // Lowest index wins on ties, NaNs skipped anywhere in long (>16) VLA slice.
        let mut logits = [1.5_f32; 37];
        logits[0] = f32::NAN;
        logits[5] = 42.25;
        logits[19] = f32::NAN;
        logits[23] = 42.25;
        logits[36] = 42.0;
        assert_eq!(argmax_f32(&logits), Some(5));
        assert_eq!(argmax_f32_scalar(&logits), Some(5));
        assert_eq!(BaselineKernel::new().argmax_f32(&logits), Some(5));
        assert_eq!(RvvKernel::new().argmax_f32(&logits), Some(5));
    }
}

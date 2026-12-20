//! 3D geometry primitives: triplane bilinear feature sampling and watertight lookup-table
//! iso-surface extraction (`marching_cubes_extract_f32`) with outward unit normals and `u32`
//! triangle indices.

use jero_core::K3Error;

use crate::machine::{
    bounds_error, check_all_finite, check_exact_len, check_positive_dim, checked_product,
};

/// Extracted indexed triangle mesh with `u32` vertex indices and unit outward normals.
#[derive(Debug, Clone, PartialEq)]
pub struct TriMesh {
    /// Vertex positions `[x, y, z]`.
    pub vertices: Vec<[f32; 3]>,
    /// Per-vertex outward unit normals `[nx, ny, nz]`.
    pub normals: Vec<[f32; 3]>,
    /// Triangle index triplets referencing `vertices` / `normals`.
    pub indices: Vec<[u32; 3]>,
}

/// Bilinearly samples a single planar feature map `[channels, res, res]` at normalized
/// coordinates `(u, v) in [-1.0, 1.0]` into `out` (accumulating with `+=` so three orthogonal
/// planes can be summed cleanly without temporary buffers).
fn sample_plane_accumulate(
    out: &mut [f32],
    plane: &[f32],
    channels: usize,
    res: usize,
    u: f32,
    v: f32,
) {
    let hw = res * res;
    #[expect(
        clippy::cast_precision_loss,
        reason = "triplane resolution fits in f32"
    )]
    let max_idx = (res - 1) as f32;
    let fx = (f32::midpoint(u.clamp(-1.0_f32, 1.0_f32), 1.0_f32) * max_idx).clamp(0.0_f32, max_idx);
    let fy = (f32::midpoint(v.clamp(-1.0_f32, 1.0_f32), 1.0_f32) * max_idx).clamp(0.0_f32, max_idx);

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped"
    )]
    let x0 = fx.floor() as usize;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped"
    )]
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(res - 1);
    let y1 = (y0 + 1).min(res - 1);

    #[expect(clippy::cast_precision_loss, reason = "x0 <= res - 1 fits in f32")]
    let wx = fx - x0 as f32;
    #[expect(clippy::cast_precision_loss, reason = "y0 <= res - 1 fits in f32")]
    let wy = fy - y0 as f32;
    let w00 = (1.0_f32 - wy) * (1.0_f32 - wx);
    let w01 = (1.0_f32 - wy) * wx;
    let w10 = wy * (1.0_f32 - wx);
    let w11 = wy * wx;

    let i00 = y0 * res + x0;
    let i01 = y0 * res + x1;
    let i10 = y1 * res + x0;
    let i11 = y1 * res + x1;

    for (c, out_slot) in out.iter_mut().enumerate().take(channels) {
        let base = c * hw;
        *out_slot += w11.mul_add(
            plane[base + i11],
            w10.mul_add(
                plane[base + i10],
                w01.mul_add(plane[base + i01], w00 * plane[base + i00]),
            ),
        );
    }
}

/// Bilinearly samples a triplane representation `(xy, xz, yz)` at normalized 3D coordinates
/// `coords` (`[n_points, 3]` in `[-1, 1]^3`) and sums the three plane features per point into
/// `out` (`[n_points, channels]`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero/overflow, slice lengths
/// mismatch, or inputs contain non-finite values.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "triplane sampling takes output buffer, orthogonal XY/XZ/YZ plane slices, coordinates, point/channel counts, and plane resolution"
)]
pub fn sample_triplane_f32(
    out: &mut [f32],
    plane_xy: &[f32],
    plane_xz: &[f32],
    plane_yz: &[f32],
    coords: &[f32],
    n_points: usize,
    channels: usize,
    res: usize,
) -> Result<(), K3Error> {
    let point_count = check_positive_dim("triplane_n_points", n_points)?;
    let channels = check_positive_dim("triplane_channels", channels)?;
    let res = check_positive_dim("triplane_res", res)?;
    let hw = checked_product("triplane_hw", res, res, "res * res")?;
    let plane_len = checked_product("triplane_len", channels, hw, "channels * res * res")?;
    let coord_len = checked_product("triplane_coord_len", point_count, 3, "n_points * 3")?;
    let out_len = checked_product(
        "triplane_out_len",
        point_count,
        channels,
        "n_points * channels",
    )?;

    check_exact_len("triplane_xy", plane_xy.len(), plane_len)?;
    check_exact_len("triplane_xz", plane_xz.len(), plane_len)?;
    check_exact_len("triplane_yz", plane_yz.len(), plane_len)?;
    check_exact_len("triplane_coords", coords.len(), coord_len)?;
    check_exact_len("triplane_out", out.len(), out_len)?;

    check_all_finite("triplane_xy", plane_xy)?;
    check_all_finite("triplane_xz", plane_xz)?;
    check_all_finite("triplane_yz", plane_yz)?;
    check_all_finite("triplane_coords", coords)?;

    out.fill(0.0_f32);
    for p in 0..point_count {
        let x = coords[p * 3];
        let y = coords[p * 3 + 1];
        let z = coords[p * 3 + 2];
        let out_row = &mut out[p * channels..(p + 1) * channels];
        sample_plane_accumulate(out_row, plane_xy, channels, res, x, y);
        sample_plane_accumulate(out_row, plane_xz, channels, res, x, z);
        sample_plane_accumulate(out_row, plane_yz, channels, res, y, z);
    }
    Ok(())
}

/// Cube corner offsets `[dx, dy, dz]` for indices `0..8`.
const CUBE_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// Kuhn 6-tetrahedra decomposition of the unit cube along the main diagonal `(0 -> 6)`.
///
/// Sharing the diagonal across adjacent voxels guarantees identical triangulation on every cube
/// face, producing strictly crack-free watertight meshes for any continuous scalar field (avoiding
/// the ambiguous-face holes of unpatched 256-case marching cubes).
const CUBE_TETS: [[usize; 4]; 6] = [
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
    [0, 5, 1, 6],
];

/// Interpolates the iso-surface crossing between endpoints `p0` (value `v0`) and `p1` (value `v1`).
fn interp_edge(p0: [f32; 3], v0: f32, p1: [f32; 3], v1: f32, iso: f32) -> [f32; 3] {
    let denom = v1 - v0;
    let t = if denom.abs() > 1e-12_f32 {
        ((iso - v0) / denom).clamp(0.0_f32, 1.0_f32)
    } else {
        0.5_f32
    };
    [
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    ]
}

fn orient_and_normalize(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    grad: [f32; 3],
) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let mut n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 1e-12_f32 {
        n[0] /= len;
        n[1] /= len;
        n[2] /= len;
    } else {
        n = [0.0, 0.0, 1.0];
    }
    let dot_g = n[0] * grad[0] + n[1] * grad[1] + n[2] * grad[2];
    if dot_g < 0.0_f32 {
        (p0, p2, p1, [-n[0], -n[1], -n[2]])
    } else {
        (p0, p1, p2, n)
    }
}

/// Samples the central-difference gradient of `field` at voxel coordinates `[x, y, z]`.
fn field_grad(
    field: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
    ix: usize,
    iy: usize,
    iz: usize,
) -> [f32; 3] {
    let idx = |x: usize, y: usize, z: usize| -> f32 { field[(z * ny + y) * nx + x] };
    let xm = ix.saturating_sub(1);
    let xp = (ix + 1).min(nx - 1);
    let ym = iy.saturating_sub(1);
    let yp = (iy + 1).min(ny - 1);
    let zm = iz.saturating_sub(1);
    let zp = (iz + 1).min(nz - 1);
    let gx = idx(xp, iy, iz) - idx(xm, iy, iz);
    let gy = idx(ix, yp, iz) - idx(ix, ym, iz);
    let gz = idx(ix, iy, zp) - idx(ix, iy, zm);
    [gx, gy, gz]
}

fn push_tri_with_grad(
    mesh: &mut TriMesh,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    grad: [f32; 3],
) -> Result<(), K3Error> {
    let (v0, v1, v2, n) = orient_and_normalize(a, b, c, grad);
    let base_idx = u32::try_from(mesh.vertices.len()).map_err(|_| {
        bounds_error(
            "mc_vertex_count",
            0,
            mesh.vertices.len(),
            u32::MAX as usize,
            "mesh vertex count exceeded u32 index range",
        )
    })?;
    if mesh.vertices.len() > (u32::MAX as usize) - 3 {
        return Err(bounds_error(
            "mc_vertex_count",
            0,
            mesh.vertices.len(),
            u32::MAX as usize,
            "mesh vertex count would overflow u32",
        ));
    }
    mesh.vertices.extend_from_slice(&[v0, v1, v2]);
    mesh.normals.extend_from_slice(&[n, n, n]);
    mesh.indices.push([base_idx, base_idx + 1, base_idx + 2]);
    Ok(())
}

/// Extracts a watertight iso-surface triangle mesh from a 3D scalar field `[nz, ny, nx]` using
/// lookup-table marching extraction (`CUBE_TETS` Kuhn decomposition for crack-free face parity).
///
/// Convention matches signed distance fields (SDFs): `field < iso_level` is **inside** the solid,
/// `field > iso_level` is **outside**, so triangle winding and unit normals point outward along
/// `+grad(field)`.
///
/// Returns vertex positions in world coordinates `origin + [x * dx, y * dy, z * dz]`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if any grid dimension is `< 2`, buffer length
/// mismatches, `iso_level` / `spacing` / `origin` are non-finite, or `field` contains non-finite
/// values.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass marching cube cell traversal and normal refinement"
)]
pub fn marching_cubes_extract_f32(
    field: &[f32],
    dims: [usize; 3],
    iso_level: f32,
    origin: [f32; 3],
    spacing: [f32; 3],
) -> Result<TriMesh, K3Error> {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return Err(bounds_error(
            "mc_dims",
            0,
            nx.min(ny).min(nz),
            2,
            format!("all marching-cubes grid dims must be >= 2, got [{nx}, {ny}, {nz}]"),
        ));
    }
    let nxy = checked_product("mc_nxy", nx, ny, "nx * ny")?;
    let total = checked_product("mc_total", nxy, nz, "nx * ny * nz")?;
    check_exact_len("mc_field", field.len(), total)?;
    if !iso_level.is_finite()
        || !origin.iter().all(|v| v.is_finite())
        || !spacing.iter().all(|v| v.is_finite() && *v > 0.0_f32)
    {
        return Err(bounds_error(
            "mc_params",
            0,
            0,
            0,
            "iso_level, origin must be finite and spacing must be strictly positive",
        ));
    }
    check_all_finite("mc_field", field)?;

    let mut mesh = TriMesh {
        vertices: Vec::new(),
        normals: Vec::new(),
        indices: Vec::new(),
    };

    for z in 0..(nz - 1) {
        for y in 0..(ny - 1) {
            for x in 0..(nx - 1) {
                let mut pos = [[0.0_f32; 3]; 8];
                let mut val = [0.0_f32; 8];
                let mut inside_mask = 0_u8;
                for (c, &[cx, cy, cz]) in CUBE_CORNERS.iter().enumerate() {
                    let ix = x + cx;
                    let iy = y + cy;
                    let iz = z + cz;
                    #[expect(clippy::cast_precision_loss, reason = "grid indices fit in f32")]
                    {
                        pos[c] = [
                            origin[0] + (ix as f32) * spacing[0],
                            origin[1] + (iy as f32) * spacing[1],
                            origin[2] + (iz as f32) * spacing[2],
                        ];
                    }
                    let v = field[(iz * ny + iy) * nx + ix];
                    val[c] = v;
                    if v < iso_level {
                        inside_mask |= 1_u8 << c;
                    }
                }
                if inside_mask == 0 || inside_mask == 0xFF {
                    continue;
                }

                // Approximate outward gradient direction at cube center.
                let g_raw = field_grad(field, nx, ny, nz, x, y, z);
                let g_raw1 = field_grad(field, nx, ny, nz, x + 1, y + 1, z + 1);
                let grad = [
                    g_raw[0] + g_raw1[0],
                    g_raw[1] + g_raw1[1],
                    g_raw[2] + g_raw1[2],
                ];

                for tet in &CUBE_TETS {
                    let mut inside = [0_usize; 4];
                    let mut outside = [0_usize; 4];
                    let mut ni = 0_usize;
                    let mut no = 0_usize;
                    for &corner in tet {
                        if val[corner] < iso_level {
                            inside[ni] = corner;
                            ni += 1;
                        } else {
                            outside[no] = corner;
                            no += 1;
                        }
                    }
                    match (ni, no) {
                        (1, 3) | (3, 1) => {
                            let (solo, others) = if ni == 1 {
                                (inside[0], [outside[0], outside[1], outside[2]])
                            } else {
                                (outside[0], [inside[0], inside[1], inside[2]])
                            };
                            let p0 = interp_edge(
                                pos[solo],
                                val[solo],
                                pos[others[0]],
                                val[others[0]],
                                iso_level,
                            );
                            let p1 = interp_edge(
                                pos[solo],
                                val[solo],
                                pos[others[1]],
                                val[others[1]],
                                iso_level,
                            );
                            let p2 = interp_edge(
                                pos[solo],
                                val[solo],
                                pos[others[2]],
                                val[others[2]],
                                iso_level,
                            );
                            push_tri_with_grad(&mut mesh, p0, p1, p2, grad)?;
                        }
                        (2, 2) => {
                            let i0 = inside[0];
                            let i1 = inside[1];
                            let o0 = outside[0];
                            let o1 = outside[1];
                            let p00 = interp_edge(pos[i0], val[i0], pos[o0], val[o0], iso_level);
                            let p01 = interp_edge(pos[i0], val[i0], pos[o1], val[o1], iso_level);
                            let p10 = interp_edge(pos[i1], val[i1], pos[o0], val[o0], iso_level);
                            let p11 = interp_edge(pos[i1], val[i1], pos[o1], val[o1], iso_level);
                            push_tri_with_grad(&mut mesh, p00, p01, p11, grad)?;
                            push_tri_with_grad(&mut mesh, p00, p11, p10, grad)?;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Refine per-vertex normals from the smooth SDF gradient so unit normals point outward.
    for (idx, v) in mesh.vertices.iter().enumerate() {
        let coord_x = ((v[0] - origin[0]) / spacing[0]).clamp(0.0_f32, {
            #[expect(clippy::cast_precision_loss, reason = "grid dim fits in f32")]
            {
                (nx - 1) as f32
            }
        });
        let coord_y = ((v[1] - origin[1]) / spacing[1]).clamp(0.0_f32, {
            #[expect(clippy::cast_precision_loss, reason = "grid dim fits in f32")]
            {
                (ny - 1) as f32
            }
        });
        let coord_z = ((v[2] - origin[2]) / spacing[2]).clamp(0.0_f32, {
            #[expect(clippy::cast_precision_loss, reason = "grid dim fits in f32")]
            {
                (nz - 1) as f32
            }
        });
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let ix = (coord_x.round() as usize).min(nx - 1);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let iy = (coord_y.round() as usize).min(ny - 1);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped"
        )]
        let iz = (coord_z.round() as usize).min(nz - 1);
        let g = field_grad(field, nx, ny, nz, ix, iy, iz);
        let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if len > 1e-12_f32 {
            mesh.normals[idx] = [g[0] / len, g[1] / len, g[2] / len];
        }
    }

    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_sample_triplane_constant_sum() {
        let xy = vec![1.0_f32; 2 * 4 * 4];
        let xz = vec![2.0_f32; 2 * 4 * 4];
        let yz = vec![3.0_f32; 2 * 4 * 4];
        let coords = [0.0_f32, 0.0, 0.0, -0.5, 0.5, 0.25];
        let mut out = [0.0_f32; 4];
        sample_triplane_f32(&mut out, &xy, &xz, &yz, &coords, 2, 2, 4).expect("triplane");
        for &v in &out {
            assert!((v - 6.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_marching_cubes_analytic_sphere_watertight_and_outward() {
        let n = 16_usize;
        let spacing = [0.2_f32; 3];
        let origin = [-1.5_f32; 3];
        let radius = 1.0_f32;
        let mut field = vec![0.0_f32; n * n * n];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    #[expect(clippy::cast_precision_loss, reason = "small grid")]
                    let px = origin[0] + (x as f32) * spacing[0];
                    #[expect(clippy::cast_precision_loss, reason = "small grid")]
                    let py = origin[1] + (y as f32) * spacing[1];
                    #[expect(clippy::cast_precision_loss, reason = "small grid")]
                    let pz = origin[2] + (z as f32) * spacing[2];
                    field[(z * n + y) * n + x] = (px * px + py * py + pz * pz).sqrt() - radius;
                }
            }
        }

        let mesh = marching_cubes_extract_f32(&field, [n, n, n], 0.0, origin, spacing)
            .expect("sphere extract");
        assert_ne!(mesh.indices, [] as [[u32; 3]; 0]);

        // Quantize vertex positions to weld shared cube-edge crossings and verify edge parity == 2.
        let quant = |p: [f32; 3]| -> [i64; 3] {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bounded sphere coordinates scaled by 10_000 fit safely in i64"
            )]
            [
                (f64::from(p[0]) * 10_000.0).round() as i64,
                (f64::from(p[1]) * 10_000.0).round() as i64,
                (f64::from(p[2]) * 10_000.0).round() as i64,
            ]
        };
        let mut edge_counts: HashMap<([i64; 3], [i64; 3]), u32> = HashMap::new();
        for tri in &mesh.indices {
            let q = [
                quant(mesh.vertices[tri[0] as usize]),
                quant(mesh.vertices[tri[1] as usize]),
                quant(mesh.vertices[tri[2] as usize]),
            ];
            for e in [(q[0], q[1]), (q[1], q[2]), (q[2], q[0])] {
                let key = if e.0 <= e.1 { e } else { (e.1, e.0) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let non_manifold = edge_counts.values().filter(|&&c| c != 2).count();
        assert_eq!(
            non_manifold, 0,
            "sphere mesh is not watertight: {non_manifold} bad edges"
        );

        // Verify unit outward normals and approximate radius.
        for (v, nrm) in mesh.vertices.iter().zip(&mesh.normals) {
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((r - radius).abs() < 0.08, "vertex radius drift: {r}");
            let nlen = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
            assert!((nlen - 1.0).abs() < 1e-4);
            let dot = v[0] * nrm[0] + v[1] * nrm[1] + v[2] * nrm[2];
            assert!(dot > 0.0, "normal does not point outward: dot={dot}");
        }
    }
}

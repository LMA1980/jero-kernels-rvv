//! Compiled triangle-mesh 3D-printability DFM analysis, cross-section slicing, and bounded
//! volumetric CSG collision / STL revision diff kernels.
//!
//! Uses `u32` triangle/vertex indices and explicit voxel-grid RAM caps to keep all memory
//! usage bounded.

use std::collections::HashMap;

use jero_core::K3Error;

use crate::machine::{bounds_error, check_all_finite, check_positive_dim, checked_product};

/// Axis-aligned bounding box in millimeters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb3 {
    /// Minimum corner `[x, y, z]`.
    pub min: [f32; 3],
    /// Maximum corner `[x, y, z]`.
    pub max: [f32; 3],
}

impl Aabb3 {
    fn from_points(pts: &[[f32; 3]]) -> Self {
        let mut min = pts[0];
        let mut max = pts[0];
        for p in &pts[1..] {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        Self { min, max }
    }

    fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    fn intersect_ray(&self, origin: [f32; 3], inv_dir: [f32; 3], max_t: f32) -> bool {
        let mut tmin = 0.0_f32;
        let mut tmax = max_t;
        for k in 0..3 {
            let t1 = (self.min[k] - origin[k]) * inv_dir[k];
            let t2 = (self.max[k] - origin[k]) * inv_dir[k];
            let lo = t1.min(t2);
            let hi = t1.max(t2);
            tmin = tmin.max(lo);
            tmax = tmax.min(hi);
            if tmax < tmin {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: Aabb3,
    left: u32,
    right: u32,
    tri_start: u32,
    tri_count: u32,
}

/// Compact median-split triangle BVH for fast Moller-Trumbore ray-thickness probing.
#[derive(Debug, Clone)]
pub struct TriangleBvh {
    nodes: Vec<BvhNode>,
    tri_order: Vec<u32>,
    triangles: Vec<[[f32; 3]; 3]>,
}

impl TriangleBvh {
    /// Builds a BVH over an explicit triangle soup (`[[p0, p1, p2], ...]`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `triangles` is empty or contains non-finite
    /// coordinates.
    pub fn build(triangles: Vec<[[f32; 3]; 3]>) -> Result<Self, K3Error> {
        let count = check_positive_dim("bvh_triangles", triangles.len())?;
        for (i, tri) in triangles.iter().enumerate() {
            for p in tri {
                check_all_finite(&format!("bvh_tri_{i}"), p)?;
            }
        }
        let tri_count_u32 = u32::try_from(count).map_err(|_| {
            bounds_error(
                "bvh_tri_count",
                0,
                count,
                u32::MAX as usize,
                "triangle count exceeds u32::MAX",
            )
        })?;
        let mut bvh = Self {
            nodes: Vec::new(),
            tri_order: (0..tri_count_u32).collect(),
            triangles,
        };
        bvh.build_node(0, count);
        Ok(bvh)
    }

    fn tri_bounds(&self, tri_idx: u32) -> Aabb3 {
        let t = &self.triangles[tri_idx as usize];
        Aabb3::from_points(t)
    }

    fn build_node(&mut self, start: usize, end: usize) -> u32 {
        let mut bounds = self.tri_bounds(self.tri_order[start]);
        for &idx in &self.tri_order[start + 1..end] {
            bounds = bounds.union(&self.tri_bounds(idx));
        }
        let node_id = u32::try_from(self.nodes.len()).expect("node count fits u32");
        self.nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            tri_start: u32::try_from(start).expect("start fits u32"),
            tri_count: u32::try_from(end - start).expect("count fits u32"),
        });

        let len = end - start;
        if len <= 4 {
            return node_id;
        }
        let ext = [
            bounds.max[0] - bounds.min[0],
            bounds.max[1] - bounds.min[1],
            bounds.max[2] - bounds.min[2],
        ];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let tris = &self.triangles;
        self.tri_order[start..end].sort_by(|&a, &b| {
            let ca =
                tris[a as usize][0][axis] + tris[a as usize][1][axis] + tris[a as usize][2][axis];
            let cb =
                tris[b as usize][0][axis] + tris[b as usize][1][axis] + tris[b as usize][2][axis];
            ca.total_cmp(&cb)
        });
        let mid = start + len / 2;
        let left = self.build_node(start, mid);
        let right = self.build_node(mid, end);
        self.nodes[node_id as usize].left = left;
        self.nodes[node_id as usize].right = right;
        self.nodes[node_id as usize].tri_count = 0;
        node_id
    }

    /// Returns the nearest strictly positive intersection distance `t >= t_min` (`t <= max_t`)
    /// using Moller-Trumbore ray-triangle tests.
    #[must_use]
    pub fn closest_hit(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        max_t: f32,
    ) -> Option<f32> {
        let inv_dir = [
            if dir[0].abs() > 1e-12 {
                1.0 / dir[0]
            } else {
                f32::INFINITY.copysign(dir[0])
            },
            if dir[1].abs() > 1e-12 {
                1.0 / dir[1]
            } else {
                f32::INFINITY.copysign(dir[1])
            },
            if dir[2].abs() > 1e-12 {
                1.0 / dir[2]
            } else {
                f32::INFINITY.copysign(dir[2])
            },
        ];
        let mut best_t = max_t;
        let mut hit = false;
        let mut stack = Vec::with_capacity(32);
        stack.push(0_u32);
        while let Some(nid) = stack.pop() {
            let node = &self.nodes[nid as usize];
            if !node.bounds.intersect_ray(origin, inv_dir, best_t) {
                continue;
            }
            if node.tri_count > 0 {
                let s = node.tri_start as usize;
                let e = s + node.tri_count as usize;
                for &tid in &self.tri_order[s..e] {
                    if let Some(t) = moller_trumbore(&self.triangles[tid as usize], origin, dir)
                        && t >= t_min
                        && t < best_t
                    {
                        best_t = t;
                        hit = true;
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        hit.then_some(best_t)
    }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard Moller-Trumbore ray-triangle variable names (h, s, u, q, v, t)"
)]
fn moller_trumbore(tri: &[[f32; 3]; 3], origin: [f32; 3], dir: [f32; 3]) -> Option<f32> {
    let e1 = sub3(tri[1], tri[0]);
    let e2 = sub3(tri[2], tri[0]);
    let h = cross3(dir, e2);
    let det = dot3(e1, h);
    if det.abs() < 1e-9_f32 {
        return None;
    }
    let inv_det = 1.0_f32 / det;
    let s = sub3(origin, tri[0]);
    let u = inv_det * dot3(s, h);
    if !(0.0_f32..=1.0_f32).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = inv_det * dot3(dir, q);
    if v < 0.0_f32 || u + v > 1.0_f32 {
        return None;
    }
    let t = inv_det * dot3(e2, q);
    (t > 1e-6_f32 && t.is_finite()).then_some(t)
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn tri_normal_and_area(tri: &[[f32; 3]; 3]) -> Option<([f32; 3], f32)> {
    let n = cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0]));
    let double_area = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if double_area <= 1e-12_f32 || !double_area.is_finite() {
        return None;
    }
    Some((
        [n[0] / double_area, n[1] / double_area, n[2] / double_area],
        0.5_f32 * double_area,
    ))
}

/// Summary of BVH inward wall-thickness and outward clearance probes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThicknessClearanceReport {
    /// Minimum measured inward wall thickness in millimeters (if any hit).
    pub min_wall_mm: Option<f32>,
    /// Minimum measured outward gap / nozzle clearance in millimeters (if any hit).
    pub min_clearance_mm: Option<f32>,
    /// Count of non-degenerate triangles probed.
    pub probed_triangles: u32,
    /// Count of probes below `min_wall_threshold_mm`.
    pub thin_wall_violations: u32,
    /// Count of outward clearance probes below `min_clearance_threshold_mm`.
    pub clearance_violations: u32,
}

/// Probes every non-degenerate triangle centroid along `-normal` (wall thickness) and `+normal`
/// (clearance) using `TriangleBvh`.
#[must_use]
pub fn bvh_ray_thickness_clearance_f32(
    bvh: &TriangleBvh,
    min_wall_threshold_mm: f32,
    min_clearance_threshold_mm: f32,
    max_probe_mm: f32,
) -> ThicknessClearanceReport {
    let mut min_wall: Option<f32> = None;
    let mut min_clear: Option<f32> = None;
    let mut probed = 0_u32;
    let mut thin_v = 0_u32;
    let mut clear_v = 0_u32;

    for tri in &bvh.triangles {
        let Some((nrm, _area)) = tri_normal_and_area(tri) else {
            continue;
        };
        probed += 1;
        let c = [
            (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0_f32,
            (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0_f32,
            (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0_f32,
        ];
        let eps = 1e-4_f32;
        let inward_o = [
            c[0] - nrm[0] * eps,
            c[1] - nrm[1] * eps,
            c[2] - nrm[2] * eps,
        ];
        let inward_d = [-nrm[0], -nrm[1], -nrm[2]];
        if let Some(d) = bvh.closest_hit(inward_o, inward_d, 1e-4_f32, max_probe_mm) {
            let wall = d + eps;
            min_wall = Some(min_wall.map_or(wall, |m| m.min(wall)));
            if wall < min_wall_threshold_mm {
                thin_v += 1;
            }
        }
        let outward_o = [
            c[0] + nrm[0] * eps,
            c[1] + nrm[1] * eps,
            c[2] + nrm[2] * eps,
        ];
        if let Some(d) = bvh.closest_hit(outward_o, nrm, 1e-4_f32, max_probe_mm) {
            let gap = d + eps;
            min_clear = Some(min_clear.map_or(gap, |m| m.min(gap)));
            if gap < min_clearance_threshold_mm {
                clear_v += 1;
            }
        }
    }

    ThicknessClearanceReport {
        min_wall_mm: min_wall,
        min_clearance_mm: min_clear,
        probed_triangles: probed,
        thin_wall_violations: thin_v,
        clearance_violations: clear_v,
    }
}

/// Overhang angle histogram relative to the `+Z` build plate (`18` bins of `10°` spanning `[0°, 180°]`).
#[derive(Debug, Clone, PartialEq)]
pub struct OverhangHistogram {
    /// Area (`mm^2`) accumulated per `10°` bin (`0°` = straight up `+Z`, `180°` = straight down `-Z`).
    pub area_bins_mm2: [f32; 18],
    /// Triangle count per `10°` bin.
    pub count_bins: [u32; 18],
    /// Total downward-facing surface area exceeding `45°` overhang (`nz < -cos(45°)`).
    pub overhang_area_mm2: f32,
    /// Total triangles exceeding `45°` overhang.
    pub overhang_triangles: u32,
    /// Total non-degenerate triangle area (`mm^2`).
    pub total_area_mm2: f32,
}

/// Buckets triangle face normals relative to `+Z` build-plate normal into `10°` bins and flags
/// printable overhangs steeper than `45°` from vertical (`nz < -cos(45°)`).
#[must_use]
pub fn face_normal_overhang_histogram_f32(triangles: &[[[f32; 3]; 3]]) -> OverhangHistogram {
    let mut area_bins_mm2 = [0.0_f32; 18];
    let mut count_bins = [0_u32; 18];
    let mut overhang_area_mm2 = 0.0_f32;
    let mut overhang_triangles = 0_u32;
    let mut total_area_mm2 = 0.0_f32;
    let overhang_thresh = -core::f32::consts::FRAC_1_SQRT_2; // -cos(45 deg)

    for tri in triangles {
        let Some((nrm, area)) = tri_normal_and_area(tri) else {
            continue;
        };
        total_area_mm2 += area;
        let nz = nrm[2].clamp(-1.0_f32, 1.0_f32);
        let deg = nz.acos().to_degrees();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "deg in [0, 180]"
        )]
        let bin = ((deg / 10.0_f32).floor() as usize).min(17);
        area_bins_mm2[bin] += area;
        count_bins[bin] += 1;
        if nz < overhang_thresh {
            overhang_area_mm2 += area;
            overhang_triangles += 1;
        }
    }

    OverhangHistogram {
        area_bins_mm2,
        count_bins,
        overhang_area_mm2,
        overhang_triangles,
        total_area_mm2,
    }
}

/// Edge-incidence watertightness audit report (`shared == 2` per undirected edge).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatertightReport {
    /// True when every undirected edge is shared by exactly 2 triangles.
    pub is_watertight: bool,
    /// Number of boundary edges (`incidence == 1`).
    pub boundary_edges: u32,
    /// Number of non-manifold edges (`incidence > 2`).
    pub non_manifold_edges: u32,
    /// Total distinct undirected edges checked.
    pub total_edges: u32,
}

/// Verifies mesh watertightness via undirected edge incidence (`shared == 2`).
#[must_use]
pub fn mesh_watertight_edge_parity(indices: &[[u32; 3]]) -> WatertightReport {
    let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in indices {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut boundary_edges = 0_u32;
    let mut non_manifold_edges = 0_u32;
    for &c in counts.values() {
        if c == 1 {
            boundary_edges += 1;
        } else if c > 2 {
            non_manifold_edges += 1;
        }
    }
    WatertightReport {
        is_watertight: !counts.is_empty() && boundary_edges == 0 && non_manifold_edges == 0,
        boundary_edges,
        non_manifold_edges,
        total_edges: u32::try_from(counts.len()).unwrap_or(u32::MAX),
    }
}

/// 2D line segment produced by Z-plane mesh slicing (`OpenSCAD projection(cut = true)` parity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment2d {
    /// First endpoint `[x, y]`.
    pub a: [f32; 2],
    /// Second endpoint `[x, y]`.
    pub b: [f32; 2],
}

/// Extracts all 2D cross-section line segments where `triangles` intersect the horizontal plane
/// `z = z_plane`. Coplanar triangles and degenerate points are skipped cleanly.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if `z_plane` is non-finite.
pub fn slice_mesh_z_plane_f32(
    triangles: &[[[f32; 3]; 3]],
    z_plane: f32,
) -> Result<Vec<Segment2d>, K3Error> {
    if !z_plane.is_finite() {
        return Err(bounds_error(
            "slice_z_plane",
            0,
            0,
            0,
            format!("z_plane must be finite, got {z_plane}"),
        ));
    }
    let mut segments = Vec::new();
    for tri in triangles {
        let mut pts = Vec::with_capacity(3);
        let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (p0, p1) in edges {
            let d0 = p0[2] - z_plane;
            let d1 = p1[2] - z_plane;
            // Half-open edge crossing avoids double-counting vertices touching the plane.
            if (d0 <= 0.0_f32 && d1 > 0.0_f32) || (d1 <= 0.0_f32 && d0 > 0.0_f32) {
                let t = d0 / (d0 - d1);
                pts.push([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])]);
            }
        }
        if pts.len() == 2 {
            let dx = pts[1][0] - pts[0][0];
            let dy = pts[1][1] - pts[0][1];
            if dx * dx + dy * dy > 1e-12_f32 {
                segments.push(Segment2d {
                    a: pts[0],
                    b: pts[1],
                });
            }
        }
    }
    Ok(segments)
}

/// Result of bounded voxel CSG solid-intersection checking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoxelCollisionReport {
    /// Count of overlapping occupied voxels.
    pub overlap_voxels: u32,
    /// Overlapping volume in cubic millimeters.
    pub overlap_mm3: f32,
    /// Collision bounding box `[min_x, min_y, min_z, max_x, max_y, max_z]` when overlap > 0.
    pub collision_bbox: Option<Aabb3>,
    /// Voxel edge length used in millimeters.
    pub voxel_pitch_mm: f32,
}

/// Result of volumetric STL revision diffing (`prev -> next`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeDiffReport {
    /// Volume added in `next` (`mm^3`).
    pub added_mm3: f32,
    /// Volume removed from `prev` (`mm^3`).
    pub removed_mm3: f32,
    /// Volume occupied in both revisions (`mm^3`).
    pub unchanged_mm3: f32,
    /// Voxel edge length used in millimeters.
    pub voxel_pitch_mm: f32,
}

/// Voxelizes a closed triangle mesh into a dense `u8` bit-grid (`1` = inside, `0` = outside)
/// using `+X` parity ray casting along each `(y, z)` scanline.
fn voxelize_parity(
    triangles: &[[[f32; 3]; 3]],
    bounds: &Aabb3,
    dims: [usize; 3],
    pitch: f32,
) -> Vec<u8> {
    let [nx, ny, nz] = dims;
    let mut grid = vec![0_u8; nx * ny * nz];
    let mut x_hits = Vec::with_capacity(16);

    for iz in 0..nz {
        #[expect(clippy::cast_precision_loss, reason = "grid index fits in f32")]
        let z = bounds.min[2] + (iz as f32 + 0.5_f32) * pitch;
        for iy in 0..ny {
            #[expect(clippy::cast_precision_loss, reason = "grid index fits in f32")]
            let y = bounds.min[1] + (iy as f32 + 0.5_f32) * pitch;
            x_hits.clear();
            for tri in triangles {
                let p0 = tri[0];
                let p1 = tri[1];
                let p2 = tri[2];
                // Project onto (Y, Z) and test point-in-triangle using half-open edge rule.
                let min_y = p0[1].min(p1[1]).min(p2[1]);
                let max_y = p0[1].max(p1[1]).max(p2[1]);
                let min_z = p0[2].min(p1[2]).min(p2[2]);
                let max_z = p0[2].max(p1[2]).max(p2[2]);
                if y < min_y || y > max_y || z < min_z || z > max_z {
                    continue;
                }
                if let Some(t) = moller_trumbore(tri, [bounds.min[0] - 1.0, y, z], [1.0, 0.0, 0.0])
                {
                    let hx = (bounds.min[0] - 1.0) + t;
                    x_hits.push(hx);
                }
            }
            if x_hits.len() < 2 {
                continue;
            }
            x_hits.sort_by(f32::total_cmp);
            let mut k = 0_usize;
            while k + 1 < x_hits.len() {
                let xa = x_hits[k];
                let xb = x_hits[k + 1];
                for ix in 0..nx {
                    #[expect(clippy::cast_precision_loss, reason = "grid index fits in f32")]
                    let x = bounds.min[0] + (ix as f32 + 0.5_f32) * pitch;
                    if x >= xa && x <= xb {
                        grid[(iz * ny + iy) * nx + ix] = 1;
                    }
                }
                k += 2;
            }
        }
    }
    grid
}

fn compute_voxel_grid(
    a: &[[[f32; 3]; 3]],
    b: &[[[f32; 3]; 3]],
    voxel_pitch_mm: f32,
    max_voxels: usize,
) -> Result<(Aabb3, [usize; 3]), K3Error> {
    if a.is_empty() && b.is_empty() {
        return Err(bounds_error(
            "voxel_meshes",
            0,
            0,
            0,
            "both input meshes are empty",
        ));
    }
    if !voxel_pitch_mm.is_finite() || voxel_pitch_mm <= 0.0_f32 {
        return Err(bounds_error(
            "voxel_pitch_mm",
            0,
            0,
            0,
            format!("voxel_pitch_mm must be > 0, got {voxel_pitch_mm}"),
        ));
    }
    let first_tri = a.first().or_else(|| b.first()).expect("non-empty checked");
    let mut bounds = Aabb3::from_points(first_tri);
    for tri in a.iter().chain(b.iter()) {
        bounds = bounds.union(&Aabb3::from_points(tri));
    }
    let mut dims = [0_usize; 3];
    for (k, dim) in dims.iter_mut().enumerate() {
        let span = (bounds.max[k] - bounds.min[k]).max(voxel_pitch_mm);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "positive span / pitch"
        )]
        let d = (span / voxel_pitch_mm).ceil().max(1.0_f32) as usize;
        *dim = d;
    }
    let xy = checked_product("voxel_xy", dims[0], dims[1], "nx * ny")?;
    let total = checked_product("voxel_total", xy, dims[2], "nx * ny * nz")?;
    if total > max_voxels {
        return Err(bounds_error(
            "voxel_budget",
            0,
            total,
            max_voxels,
            format!("voxel grid {dims:?} ({total}) exceeds max_voxels={max_voxels}"),
        ));
    }
    Ok((bounds, dims))
}

/// Checks bounded voxelized CSG solid-intersection overlap between two triangle meshes
/// (e.g., articulated hinge/thread states at `0°`, `45°`, and `90°`).
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the required voxel grid exceeds `max_voxels` or
/// parameters are invalid.
pub fn voxel_csg_intersection_f32(
    mesh_a: &[[[f32; 3]; 3]],
    mesh_b: &[[[f32; 3]; 3]],
    voxel_pitch_mm: f32,
    max_voxels: usize,
) -> Result<VoxelCollisionReport, K3Error> {
    let (bounds, dims) = compute_voxel_grid(mesh_a, mesh_b, voxel_pitch_mm, max_voxels)?;
    let va = voxelize_parity(mesh_a, &bounds, dims, voxel_pitch_mm);
    let vb = voxelize_parity(mesh_b, &bounds, dims, voxel_pitch_mm);
    let [nx, ny, nz] = dims;

    let mut overlap_voxels = 0_u32;
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = (iz * ny + iy) * nx + ix;
                if va[idx] != 0 && vb[idx] != 0 {
                    overlap_voxels += 1;
                    #[expect(clippy::cast_precision_loss, reason = "grid index fits in f32")]
                    let x0 = bounds.min[0] + (ix as f32) * voxel_pitch_mm;
                    #[expect(clippy::cast_precision_loss, reason = "grid index fits in f32")]
                    let y0 = bounds.min[1] + (iy as f32) * voxel_pitch_mm;
                    #[expect(clippy::cast_precision_loss, reason = "grid index fits in f32")]
                    let z0 = bounds.min[2] + (iz as f32) * voxel_pitch_mm;
                    cmin[0] = cmin[0].min(x0);
                    cmin[1] = cmin[1].min(y0);
                    cmin[2] = cmin[2].min(z0);
                    cmax[0] = cmax[0].max(x0 + voxel_pitch_mm);
                    cmax[1] = cmax[1].max(y0 + voxel_pitch_mm);
                    cmax[2] = cmax[2].max(z0 + voxel_pitch_mm);
                }
            }
        }
    }
    let voxel_vol = voxel_pitch_mm * voxel_pitch_mm * voxel_pitch_mm;
    #[expect(clippy::cast_precision_loss, reason = "overlap count fits in f32")]
    let overlap_mm3 = (overlap_voxels as f32) * voxel_vol;
    Ok(VoxelCollisionReport {
        overlap_voxels,
        overlap_mm3,
        collision_bbox: (overlap_voxels > 0).then_some(Aabb3 {
            min: cmin,
            max: cmax,
        }),
        voxel_pitch_mm,
    })
}

/// Computes exact volumetric diff (`added_mm3`, `removed_mm3`, `unchanged_mm3`) between two STL
/// mesh revisions `prev` and `next` on a bounded voxel grid.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the required voxel grid exceeds `max_voxels` or
/// parameters are invalid.
pub fn voxel_stl_volume_diff_f32(
    prev_mesh: &[[[f32; 3]; 3]],
    next_mesh: &[[[f32; 3]; 3]],
    voxel_pitch_mm: f32,
    max_voxels: usize,
) -> Result<VolumeDiffReport, K3Error> {
    let (bounds, dims) = compute_voxel_grid(prev_mesh, next_mesh, voxel_pitch_mm, max_voxels)?;
    let vp = voxelize_parity(prev_mesh, &bounds, dims, voxel_pitch_mm);
    let vn = voxelize_parity(next_mesh, &bounds, dims, voxel_pitch_mm);

    let mut added = 0_u32;
    let mut removed = 0_u32;
    let mut unchanged = 0_u32;
    for (&p, &n) in vp.iter().zip(&vn) {
        match (p != 0, n != 0) {
            (false, true) => added += 1,
            (true, false) => removed += 1,
            (true, true) => unchanged += 1,
            (false, false) => {}
        }
    }
    let voxel_vol = voxel_pitch_mm * voxel_pitch_mm * voxel_pitch_mm;
    #[expect(clippy::cast_precision_loss, reason = "voxel counts fit in f32")]
    Ok(VolumeDiffReport {
        added_mm3: (added as f32) * voxel_vol,
        removed_mm3: (removed as f32) * voxel_vol,
        unchanged_mm3: (unchanged as f32) * voxel_vol,
        voxel_pitch_mm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box(min: [f32; 3], max: [f32; 3]) -> (Vec<[[f32; 3]; 3]>, Vec<[u32; 3]>) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let v = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        // Outward CCW winding
        let idx: Vec<[u32; 3]> = vec![
            [0, 2, 1],
            [0, 3, 2], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [2, 3, 7],
            [2, 7, 6], // +Y
            [0, 4, 7],
            [0, 7, 3], // -X
            [1, 2, 6],
            [1, 6, 5], // +X
        ];
        let tris = idx
            .iter()
            .map(|t| [v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]])
            .collect();
        (tris, idx)
    }

    #[test]
    fn test_bvh_wall_thickness_overhang_watertight_and_slice() {
        let (tris, idx) = unit_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        let wt = mesh_watertight_edge_parity(&idx);
        assert!(wt.is_watertight);
        assert_eq!(wt.boundary_edges, 0);
        assert_eq!(wt.non_manifold_edges, 0);

        let oh = face_normal_overhang_histogram_f32(&tris);
        assert!((oh.total_area_mm2 - 24.0).abs() < 1e-4);
        // Bottom face (-Z, area = 4.0) is > 45 deg overhang.
        assert!((oh.overhang_area_mm2 - 4.0).abs() < 1e-4);
        assert_eq!(oh.overhang_triangles, 2);

        let bvh = TriangleBvh::build(tris.clone()).expect("bvh build");
        let rep = bvh_ray_thickness_clearance_f32(&bvh, 1.0, 1.0, 10.0);
        assert_eq!(rep.probed_triangles, 12);
        let wall = rep.min_wall_mm.expect("wall hit");
        assert!(
            (wall - 2.0).abs() < 0.05,
            "expected ~2.0 mm wall, got {wall}"
        );
        assert_eq!(rep.thin_wall_violations, 0);

        let segs = slice_mesh_z_plane_f32(&tris, 1.0).expect("z slice");
        assert_eq!(
            segs.len(),
            8,
            "square cross-section across 4 side faces = 8 segments"
        );
    }

    #[test]
    fn test_voxel_csg_collision_and_stl_diff() {
        let (box_a, _) = unit_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        let (box_clear, _) = unit_box([2.2, 0.0, 0.0], [4.2, 2.0, 2.0]);
        let (box_overlap, _) = unit_box([1.5, 0.0, 0.0], [3.5, 2.0, 2.0]);

        let clean =
            voxel_csg_intersection_f32(&box_a, &box_clear, 0.25, 200_000).expect("clean clearance");
        assert_eq!(clean.overlap_voxels, 0);
        assert!(clean.collision_bbox.is_none());

        let hit =
            voxel_csg_intersection_f32(&box_a, &box_overlap, 0.25, 200_000).expect("overlap check");
        assert!(hit.overlap_voxels > 0);
        assert!(
            (hit.overlap_mm3 - 2.0).abs() < 0.6,
            "expected ~2.0 mm3 overlap, got {}",
            hit.overlap_mm3
        );
        assert!(hit.collision_bbox.is_some());

        let (next_box, _) = unit_box([0.5, 0.0, 0.0], [2.5, 2.0, 2.0]);
        let diff = voxel_stl_volume_diff_f32(&box_a, &next_box, 0.25, 200_000).expect("vol diff");
        assert!((diff.added_mm3 - 2.0).abs() < 0.6);
        assert!((diff.removed_mm3 - 2.0).abs() < 0.6);
        assert!((diff.unchanged_mm3 - 6.0).abs() < 0.8);

        // Exceeding max_voxels must fail closed.
        assert!(matches!(
            voxel_csg_intersection_f32(&box_a, &box_overlap, 0.01, 1_000),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}

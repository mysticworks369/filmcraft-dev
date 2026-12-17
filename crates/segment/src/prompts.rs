//! Prompt representations (positive/negative clicks, bounding boxes, and freehand lasso)
//! and conversion into SAM 2.1 model coordinates (`1024 × 1024`) and optional `256 × 256` dense
//! mask prompts.

use serde::{Deserialize, Serialize};

/// A user prompt expressed in normalized `[0, 1]` clip coordinates (`(0, 0)` top-left,
/// `(1, 1)` bottom-right) so prompts stay resolution-independent across proxy and full-res renders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Prompt {
    /// Positive (`positive = true`) or negative (`positive = false`) click.
    Point { x: f32, y: f32, positive: bool },
    /// Dragged bounding box around the subject.
    Box { x0: f32, y0: f32, x1: f32, y1: f32 },
    /// Freehand lasso polygon drawn around a region to include (`positive = true`) or exclude
    /// (`positive = false`).
    Lasso { points: Vec<[f32; 2]>, positive: bool },
}

/// Prepared SAM 2.1 prompt tensors in `1024 × 1024` input space.
#[derive(Clone, Debug)]
pub struct EncodedPrompts {
    /// `(x, y)` coordinates in `[0, 1024]`.
    pub coords: Vec<[f32; 2]>,
    /// SAM 2.1 point labels: `0` negative, `1` positive, `2` box top-left, `3` box bottom-right,
    /// `-1` padding ("not a point").
    pub labels: Vec<i32>,
    /// Optional coarse `256 × 256` mask logits derived from a lasso polygon (or previous mask).
    pub mask_logits: Option<Vec<f32>>,
    /// Whether the prompt set contains a bounding box (if false, SAM expects a trailing `-1` pad).
    pub has_box: bool,
}

const INPUT_SIZE: f32 = 1024.0;
pub const MASK_GRID: usize = 256;

/// Convert a slice of high-level user [`Prompt`]s into SAM 2.1 prompt coordinates, labels, and
/// optional dense `256 × 256` mask logits (when freehand lasso prompts are present).
pub fn prepare_prompts(prompts: &[Prompt], prev_mask_logits: Option<&[f32]>) -> EncodedPrompts {
    let mut coords: Vec<[f32; 2]> = Vec::new();
    let mut labels: Vec<i32> = Vec::new();
    let mut has_box = false;

    // 1. Explicit bounding box (SAM expects box corners first when combined with points).
    for p in prompts {
        if let Prompt::Box { x0, y0, x1, y1 } = *p {
            let (lx, rx) = (x0.min(x1).clamp(0.0, 1.0), x0.max(x1).clamp(0.0, 1.0));
            let (ty, by) = (y0.min(y1).clamp(0.0, 1.0), y0.max(y1).clamp(0.0, 1.0));
            coords.push([lx * INPUT_SIZE, ty * INPUT_SIZE]);
            labels.push(2);
            coords.push([rx * INPUT_SIZE, by * INPUT_SIZE]);
            labels.push(3);
            has_box = true;
            break;
        }
    }

    // 2. Positive lassos: derive tight box (if no explicit box) + interior positive seed point(s)
    //    + optional coarse 256×256 mask prompt.
    let mut lasso_mask: Option<Vec<f32>> = None;
    for p in prompts {
        let Prompt::Lasso { points, positive } = p else { continue };
        if points.len() < 3 {
            continue;
        }
        let (x0, y0, x1, y1) = polygon_bounds(points);
        if *positive {
            if !has_box {
                coords.push([x0 * INPUT_SIZE, y0 * INPUT_SIZE]);
                labels.push(2);
                coords.push([x1 * INPUT_SIZE, y1 * INPUT_SIZE]);
                labels.push(3);
                has_box = true;
            }
            for seed in interior_seeds(points, 3) {
                coords.push([seed[0] * INPUT_SIZE, seed[1] * INPUT_SIZE]);
                labels.push(1);
            }
            let raster = rasterize_polygon_mask(points, MASK_GRID);
            // A hand-drawn outline is an approximate region. Give the decoder a weak
            // prior so image features can move the boundary inside or outside it.
            let m = lasso_mask.get_or_insert_with(|| vec![-1.0f32; MASK_GRID * MASK_GRID]);
            for (dst, inside) in m.iter_mut().zip(raster) {
                if inside {
                    *dst = 1.0;
                }
            }
        } else {
            for seed in interior_seeds(points, 5) {
                coords.push([seed[0] * INPUT_SIZE, seed[1] * INPUT_SIZE]);
                labels.push(0);
            }
            if let Some(m) = lasso_mask.as_mut() {
                for (dst, inside) in m.iter_mut().zip(rasterize_polygon_mask(points, MASK_GRID)) {
                    if inside {
                        *dst = -6.0;
                    }
                }
            }
        }
    }

    // 3. Explicit positive/negative click points.
    for p in prompts {
        if let Prompt::Point { x, y, positive } = *p {
            coords.push([x.clamp(0.0, 1.0) * INPUT_SIZE, y.clamp(0.0, 1.0) * INPUT_SIZE]);
            labels.push(if positive { 1 } else { 0 });
        }
    }

    // SAM appends one padding point `(0, 0)` with label `-1` when no box prompt is present.
    if !has_box {
        coords.push([0.0, 0.0]);
        labels.push(-1);
    }

    let mask_logits = match prev_mask_logits {
        Some(prev) if prev.len() == MASK_GRID * MASK_GRID => Some(prev.to_vec()),
        _ => lasso_mask,
    };

    EncodedPrompts { coords, labels, mask_logits, has_box }
}

fn polygon_bounds(pts: &[[f32; 2]]) -> (f32, f32, f32, f32) {
    let (mut x0, mut y0, mut x1, mut y1) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
    for &[x, y] in pts {
        let (cx, cy) = (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0));
        x0 = x0.min(cx);
        y0 = y0.min(cy);
        x1 = x1.max(cx);
        y1 = y1.max(cy);
    }
    (x0, y0, x1, y1)
}

/// Standard ray-casting even-odd point-in-polygon test.
pub fn point_in_polygon(px: f32, py: f32, poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Find up to `max_seeds` well-spaced points strictly inside `poly` (always preferring the
/// polygon centroid or deepest interior sample first).
fn interior_seeds(poly: &[[f32; 2]], max_seeds: usize) -> Vec<[f32; 2]> {
    let (x0, y0, x1, y1) = polygon_bounds(poly);
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    for &[x, y] in poly {
        cx += x;
        cy += y;
    }
    cx /= poly.len() as f32;
    cy /= poly.len() as f32;

    let mut seeds = Vec::new();
    if point_in_polygon(cx, cy, poly) {
        seeds.push([cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)]);
    }
    if seeds.len() >= max_seeds {
        return seeds;
    }

    // Sample a 7×7 grid inside the bounding box, keeping interior points furthest from the edges.
    let mut candidates: Vec<(f32, [f32; 2])> = Vec::new();
    for gy in 1..=7 {
        let py = y0 + (y1 - y0) * (gy as f32 / 8.0);
        for gx in 1..=7 {
            let px = x0 + (x1 - x0) * (gx as f32 / 8.0);
            if point_in_polygon(px, py, poly) {
                let d2 = min_dist_sq_to_edges(px, py, poly);
                candidates.push((d2, [px, py]));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let min_sep_sq = ((x1 - x0).hypot(y1 - y0) * 0.22).powi(2);
    for (_, pt) in candidates {
        if seeds.len() >= max_seeds {
            break;
        }
        if seeds.iter().all(|s| (s[0] - pt[0]).powi(2) + (s[1] - pt[1]).powi(2) >= min_sep_sq) {
            seeds.push(pt);
        }
    }
    if seeds.is_empty() {
        seeds.push([cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)]);
    }
    seeds
}

fn min_dist_sq_to_edges(px: f32, py: f32, poly: &[[f32; 2]]) -> f32 {
    let mut best = f32::MAX;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let (vx, vy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = vx * vx + vy * vy;
        let t = if len2 > 1e-12 { (((px - a[0]) * vx + (py - a[1]) * vy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let dx = px - (a[0] + t * vx);
        let dy = py - (a[1] + t * vy);
        best = best.min(dx * dx + dy * dy);
    }
    best
}

/// Rasterize a normalized polygon onto a `size × size` boolean grid.
pub fn rasterize_polygon_mask(poly: &[[f32; 2]], size: usize) -> Vec<bool> {
    let mut out = vec![false; size * size];
    if poly.len() < 3 || size == 0 {
        return out;
    }
    let (x0, y0, x1, y1) = polygon_bounds(poly);
    let ix0 = ((x0 * size as f32).floor() as isize).clamp(0, size as isize - 1) as usize;
    let ix1 = ((x1 * size as f32).ceil() as isize).clamp(0, size as isize - 1) as usize;
    let iy0 = ((y0 * size as f32).floor() as isize).clamp(0, size as isize - 1) as usize;
    let iy1 = ((y1 * size as f32).ceil() as isize).clamp(0, size as isize - 1) as usize;
    let inv = 1.0 / size as f32;
    for y in iy0..=iy1 {
        let py = (y as f32 + 0.5) * inv;
        for x in ix0..=ix1 {
            let px = (x as f32 + 0.5) * inv;
            if point_in_polygon(px, py, poly) {
                out[y * size + x] = true;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_click_appends_not_a_point_pad() {
        let ep = prepare_prompts(&[Prompt::Point { x: 0.5, y: 0.25, positive: true }], None);
        assert!(!ep.has_box);
        assert_eq!(ep.coords, vec![[512.0, 256.0], [0.0, 0.0]]);
        assert_eq!(ep.labels, vec![1, -1]);
        assert!(ep.mask_logits.is_none());
    }

    #[test]
    fn positive_lasso_produces_box_interior_seeds_and_dense_mask() {
        let square = vec![[0.2, 0.2], [0.6, 0.2], [0.6, 0.8], [0.2, 0.8]];
        let ep = prepare_prompts(&[Prompt::Lasso { points: square, positive: true }], None);
        assert!(ep.has_box);
        assert_eq!(ep.labels[0], 2);
        assert_eq!(ep.labels[1], 3);
        assert!(ep.labels[2..].iter().all(|&l| l == 1));
        let mask = ep.mask_logits.expect("lasso produces coarse mask logits");
        assert_eq!(mask.len(), MASK_GRID * MASK_GRID);
        // Center of square (0.4, 0.5) is positive, corner (0.05, 0.05) is negative.
        let cx = (0.4 * MASK_GRID as f32) as usize;
        let cy = (0.5 * MASK_GRID as f32) as usize;
        assert!(mask[cy * MASK_GRID + cx] > 0.0);
        assert!(mask[4 * MASK_GRID + 4] < 0.0);
    }

    #[test]
    fn negative_lasso_adds_negative_seeds_and_carves_mask() {
        let outer = vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        let hole = vec![[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]];
        let ep = prepare_prompts(&[Prompt::Lasso { points: outer, positive: true }, Prompt::Lasso { points: hole, positive: false }], None);
        assert!(ep.labels.contains(&0));
        let mask = ep.mask_logits.unwrap();
        let mid = MASK_GRID / 2;
        assert!(mask[mid * MASK_GRID + mid] < 0.0);
        assert!(mask[(MASK_GRID / 4) * MASK_GRID + (MASK_GRID / 4)] > 0.0);
    }
}

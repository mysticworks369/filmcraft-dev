//! Mask coverage (CPU reference; `filmcraft_gpu::GpuMask` runs the same math in WGSL).
//!
//! Each [`Mask`] is flattened to a polygon in working-image pixels (chord error ≤ 0.05 px). For
//! a pixel centre `p` the signed distance `sd` to the polygon (positive inside, nonzero winding)
//! gives the coverage
//!
//! ```text
//! s  = sd + expansion
//! w  = max(feather, 1)
//! u  = clamp(s / w + 0.5, 0, 1)
//! c  = lerp(u, smoothstep(u), min(feather, 1))
//! m  = opacity · (inverted ? 1 − c : c)
//! ```
//!
//! so a hard mask (feather 0) is the analytic box-filtered coverage of the edge (a one-pixel
//! linear ramp across the boundary: exact for straight edges, antialiased everywhere), and a
//! feathered mask falls off smoothly over `feather` pixels centred on the (expanded) edge — a true
//! distance falloff, so corners round off and the width is the same along the whole contour.
//! Masks combine top to bottom with their [`MaskMode`]. All of this runs in linear light on the
//! premultiplied working image: a masked effect is `lerp(original, effected, coverage)` per
//! channel, an opacity mask scales the layer's premultiplied pixels.

use filmcraft_project::{EffectInstance, Mask, MaskMode};
use filmcraft_time::Tick;
use rayon::prelude::*;

use crate::image::Image;

/// Flattening tolerance in working pixels.
pub const FLATTEN_TOLERANCE: f64 = 0.05;

/// One mask ready for rasterizing, in working-image pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatMask {
    /// Closed polygon (last vertex connects to the first).
    pub pts: Vec<[f32; 2]>,
    pub feather: f32,
    pub expansion: f32,
    /// 0..1.
    pub opacity: f32,
    pub inverted: bool,
    pub mode: MaskMode,
}

/// Flatten the active masks (mode ≠ None) at clip time `t`. `px_scale` = working pixels per clip pixel.
pub fn prepare(masks: &[Mask], t: Tick, px_scale: f32) -> Vec<FlatMask> {
    let s = px_scale as f64;
    masks
        .iter()
        .filter(|m| m.mode != MaskMode::None)
        .map(|m| {
            let path = m.path_at(t);
            let pts = path.flatten(FLATTEN_TOLERANCE / s.max(1e-6)).into_iter().map(|p| [(p.x * s) as f32, (p.y * s) as f32]).collect();
            FlatMask {
                pts,
                feather: (m.feather.f64_at(t).max(0.0) * s) as f32,
                expansion: (m.expansion.f64_at(t) * s) as f32,
                opacity: (m.opacity.f64_at(t) / 100.0).clamp(0.0, 1.0) as f32,
                inverted: m.inverted,
                mode: m.mode,
            }
        })
        .collect()
}

/// The falloff of a signed (expanded) distance for a feather width.
#[inline]
pub fn falloff(s: f32, feather: f32) -> f32 {
    let w = feather.max(1.0);
    let u = (s / w + 0.5).clamp(0.0, 1.0);
    let smooth = u * u * (3.0 - 2.0 * u);
    u + (smooth - u) * feather.min(1.0)
}

/// Distance band beyond which coverage is saturated (0 or 1).
fn band(m: &FlatMask) -> f32 {
    m.expansion.abs() + m.feather.max(1.0) * 0.5 + 1.0
}

#[inline]
fn seg_dist2(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (qx, qy) = (px - a[0], py - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { ((qx * dx + qy * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (ex, ey) = (qx - dx * t, qy - dy * t);
    ex * ex + ey * ey
}

/// Coverage of one mask for row `y` into `out` (length = width). Reference per-row algorithm:
/// winding from the row's sorted edge crossings, distance only against edges within the band.
fn mask_row(m: &FlatMask, y: usize, out: &mut [f32]) {
    let n = m.pts.len();
    let py = y as f32 + 0.5;
    let b = band(m);
    let value = |sd: f32| {
        let c = falloff(sd + m.expansion, m.feather);
        m.opacity * if m.inverted { 1.0 - c } else { c }
    };
    if n < 3 {
        out.fill(value(-b));
        return;
    }
    // crossings of the scanline with the polygon edges (x, direction)
    let mut cross: Vec<(f32, i32)> = Vec::new();
    // edges within the band of this row: (a, b, min x, max x)
    let mut near: Vec<([f32; 2], [f32; 2], f32, f32)> = Vec::new();
    for i in 0..n {
        let a = m.pts[i];
        let c = m.pts[(i + 1) % n];
        if (a[1] <= py) != (c[1] <= py) {
            let t = (py - a[1]) / (c[1] - a[1]);
            cross.push((a[0] + (c[0] - a[0]) * t, if c[1] > a[1] { 1 } else { -1 }));
        }
        if py >= a[1].min(c[1]) - b && py <= a[1].max(c[1]) + b {
            near.push((a, c, a[0].min(c[0]) - b, a[0].max(c[0]) + b));
        }
    }
    cross.sort_by(|p, q| p.0.total_cmp(&q.0));
    let mut ci = 0;
    let mut wind = 0;
    let b2 = b * b;
    for (x, o) in out.iter_mut().enumerate() {
        let px = x as f32 + 0.5;
        while ci < cross.len() && cross[ci].0 < px {
            wind += cross[ci].1;
            ci += 1;
        }
        let inside = wind != 0;
        let mut d2 = b2;
        for (a, c, x0, x1) in &near {
            if px >= *x0 && px <= *x1 {
                d2 = d2.min(seg_dist2(px, py, *a, *c));
            }
        }
        let d = d2.sqrt();
        *o = value(if inside { d } else { -d });
    }
}

/// Combined coverage of `masks` over a `w`×`h` image, or `None` when there is no active mask
/// (the effect applies everywhere).
pub fn coverage(masks: &[FlatMask], w: usize, h: usize) -> Option<Vec<f32>> {
    let first = masks.iter().find(|m| m.mode != MaskMode::None)?;
    let start = first.mode.start();
    let mut acc = vec![start; w * h];
    if w == 0 {
        return Some(acc);
    }
    acc.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut tmp = vec![0.0f32; w];
        for m in masks.iter().filter(|m| m.mode != MaskMode::None) {
            mask_row(m, y, &mut tmp);
            for (a, v) in row.iter_mut().zip(&tmp) {
                *a = m.mode.combine(*a, *v).clamp(0.0, 1.0);
            }
        }
    });
    Some(acc)
}

/// Coverage of an effect's masks on a working image (`px_scale` working px per clip px).
pub fn effect_coverage(masks: &[Mask], t: Tick, px_scale: f32, w: usize, h: usize) -> Option<Vec<f32>> {
    effect_coverage_guided(masks, t, px_scale, w, h, None)
}

/// Coverage of an effect's masks on a working image, using `guide` (the working premultiplied
/// linear image) for edge-aware guided filtering of any SAM 2.1 Object Masks.
pub fn effect_coverage_guided(masks: &[Mask], t: Tick, px_scale: f32, w: usize, h: usize, guide: Option<&Image>) -> Option<Vec<f32>> {
    if masks.is_empty() {
        return None;
    }
    let has_object = masks.iter().any(|m| m.mode != MaskMode::None && m.object.is_some());
    if !has_object {
        return coverage(&prepare(masks, t, px_scale), w, h);
    }
    let active: Vec<&Mask> = masks
        .iter()
        .filter(|m| m.mode != MaskMode::None)
        // An Object Mask that hasn't been prompted yet passes through so the user can see the
        // picture on the Program monitor while clicking/lassoing the subject.
        .filter(|m| m.object.as_ref().is_none_or(|o| o.frame_at(t).is_some()))
        .collect();
    let first = active.first()?;
    let mut acc = vec![first.mode.start(); w * h];
    if w == 0 || h == 0 {
        return Some(acc);
    }
    let guide_luma = guide.map(|g| working_luma(g, w, h));
    for m in active {
        if let Some(obj) = &m.object {
            let matte = raster_mask_coverage(obj, m, t, px_scale, (w, h), guide_luma.as_deref());
            for (a, v) in acc.iter_mut().zip(matte) {
                *a = m.mode.combine(*a, v).clamp(0.0, 1.0);
            }
        } else {
            let flat = prepare(std::slice::from_ref(m), t, px_scale);
            let Some(fm) = flat.first() else { continue };
            acc.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let mut tmp = vec![0.0f32; w];
                mask_row(fm, y, &mut tmp);
                for (a, v) in row.iter_mut().zip(&tmp) {
                    *a = fm.mode.combine(*a, *v).clamp(0.0, 1.0);
                }
            });
        }
    }
    Some(acc)
}

fn working_luma(img: &Image, w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = Vec::with_capacity(n);
    for px in img.px.as_chunks::<4>().0.iter().take(n) {
        let a = px[3].max(1e-5);
        let r = (px[0] / a).clamp(0.0, 1.0);
        let g = (px[1] / a).clamp(0.0, 1.0);
        let b = (px[2] / a).clamp(0.0, 1.0);
        let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0).sqrt();
        out.push(y);
    }
    out.resize(n, 0.0);
    out
}

fn raster_mask_coverage(
    obj: &filmcraft_project::ObjectMaskData,
    m: &Mask,
    t: Tick,
    px_scale: f32,
    size: (usize, usize),
    guide_luma: Option<&[f32]>,
) -> Vec<f32> {
    let (w, h) = size;
    let Some(frame) = obj.frame_at(t) else {
        return vec![0.0; w * h];
    };
    let raw = frame.decode();
    let src_f: Vec<f32> = raw.into_iter().map(|b| b as f32 * (1.0 / 255.0)).collect();
    let mut cov = filmcraft_segment::guided::resize_bilinear(&src_f, frame.width as usize, frame.height as usize, w, h);

    if obj.edge_refine
        && let Some(luma) = guide_luma
    {
        let radius = ((w.max(h) as f32 / 240.0).round() as usize).clamp(2, 6);
        cov = filmcraft_segment::guided::guided_filter_luma(luma, &cov, w, h, radius, 1e-3);
    }

    let expansion = (m.expansion.f64_at(t) * px_scale as f64).round() as isize;
    if expansion != 0 {
        let r = expansion.unsigned_abs().min(64);
        cov = morph_box(&cov, w, h, r, expansion > 0);
    }

    let feather = (m.feather.f64_at(t).max(0.0) * px_scale as f64) as f32;
    if feather > 0.5 {
        let r = ((feather * 0.5).round() as usize).clamp(1, 64);
        cov = blur_box(&cov, w, h, r);
        cov = blur_box(&cov, w, h, r);
    }

    let opacity = (m.opacity.f64_at(t) / 100.0).clamp(0.0, 1.0) as f32;
    for v in &mut cov {
        let c = if m.inverted { 1.0 - *v } else { *v };
        *v = (c * opacity).clamp(0.0, 1.0);
    }
    cov
}

/// Fast separable morphological dilation (`dilate = true`) or erosion (`dilate = false`).
fn morph_box(src: &[f32], w: usize, h: usize, r: usize, dilate: bool) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut acc = row[x0];
            for &v in &row[x0 + 1..=x1] {
                acc = if dilate { acc.max(v) } else { acc.min(v) };
            }
            out[x] = acc;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut acc = tmp[y0 * w + x];
            for yy in y0 + 1..=y1 {
                let v = tmp[yy * w + x];
                acc = if dilate { acc.max(v) } else { acc.min(v) };
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// Fast O(N) separable box blur for feathering raster mattes.
fn blur_box(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r_i = r as isize;
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for x in 0..=r.min(w - 1) {
            sum += row[x];
            cnt += 1;
        }
        out[0] = sum / cnt as f32;
        for x in 1..w {
            let add = x as isize + r_i;
            if add < w as isize {
                sum += row[add as usize];
                cnt += 1;
            }
            let rem = x as isize - r_i - 1;
            if rem >= 0 {
                sum -= row[rem as usize];
                cnt -= 1;
            }
            out[x] = sum / cnt as f32;
        }
    }
    let mut col = vec![0.0f32; w];
    let mut cnt = 0usize;
    for y in 0..=r.min(h - 1) {
        let row = &tmp[y * w..(y + 1) * w];
        for x in 0..w {
            col[x] += row[x];
        }
        cnt += 1;
    }
    let inv = 1.0 / cnt as f32;
    for x in 0..w {
        dst[x] = col[x] * inv;
    }
    for y in 1..h {
        let add = y as isize + r_i;
        if add < h as isize {
            let row = &tmp[add as usize * w..(add as usize + 1) * w];
            for x in 0..w {
                col[x] += row[x];
            }
            cnt += 1;
        }
        let rem = y as isize - r_i - 1;
        if rem >= 0 {
            let row = &tmp[rem as usize * w..(rem as usize + 1) * w];
            for x in 0..w {
                col[x] -= row[x];
            }
            cnt -= 1;
        }
        let inv = 1.0 / cnt as f32;
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            out[x] = col[x] * inv;
        }
    }
    dst
}

/// `img = lerp(original, img, cov)` on premultiplied pixels.
pub fn mix(img: &mut Image, original: &Image, cov: &[f32]) {
    img.px.par_chunks_mut(4).zip(original.px.par_chunks(4)).zip(cov.par_iter()).for_each(|((p, o), &c)| {
        for k in 0..4 {
            p[k] = o[k] + (p[k] - o[k]) * c;
        }
    });
}

/// Scale premultiplied pixels by coverage (opacity masks).
pub fn scale_by(img: &mut Image, cov: &[f32]) {
    img.px.par_chunks_mut(4).zip(cov.par_iter()).for_each(|(p, &c)| {
        for v in p {
            *v *= c;
        }
    });
}

/// Apply an effect limited to its masks (Premiere: a masked effect only applies inside the mask).
pub fn apply_effect(img: &mut Image, e: &EffectInstance, cx: &crate::effects::FxCtx) {
    if !e.enabled || e.masks.is_empty() {
        crate::effects::apply(img, e, cx);
        return;
    }
    let Some(cov) = effect_coverage_guided(&e.masks, cx.t, cx.mask_scale, img.w, img.h, Some(img)) else {
        crate::effects::apply(img, e, cx);
        return;
    };
    let original = img.clone();
    crate::effects::apply(img, e, cx);
    mix(img, &original, &cov);
}

/// Apply the masks of an item's Opacity effect to its layer (before Motion), if any.
pub fn apply_opacity_masks(img: &mut Image, item: &filmcraft_project::TrackItem, t: Tick, px_scale: f32) {
    let Some(op) = item.effect("opacity").filter(|e| e.enabled && !e.masks.is_empty()) else { return };
    if let Some(cov) = effect_coverage_guided(&op.masks, t, px_scale, img.w, img.h, Some(img)) {
        scale_by(img, &cov);
    }
}

/// Brute-force coverage of one pixel (every edge; the definition the row algorithm and the WGSL
/// shader implement). For tests and documentation.
pub fn coverage_at(masks: &[FlatMask], x: f32, y: f32) -> Option<f32> {
    let first = masks.iter().find(|m| m.mode != MaskMode::None)?;
    let mut acc = first.mode.start();
    for m in masks.iter().filter(|m| m.mode != MaskMode::None) {
        let n = m.pts.len();
        let mut wind = 0;
        let mut d2 = f32::INFINITY;
        for i in 0..n {
            let a = m.pts[i];
            let c = m.pts[(i + 1) % n];
            if (a[1] <= y) != (c[1] <= y) {
                let t = (y - a[1]) / (c[1] - a[1]);
                if a[0] + (c[0] - a[0]) * t < x {
                    wind += if c[1] > a[1] { 1 } else { -1 };
                }
            }
            d2 = d2.min(seg_dist2(x, y, a, c));
        }
        let d = if n < 3 { band(m) } else { d2.sqrt().min(band(m)) };
        let sd = if wind != 0 && n >= 3 { d } else { -d };
        let c = falloff(sd + m.expansion, m.feather);
        let v = m.opacity * if m.inverted { 1.0 - c } else { c };
        acc = m.mode.combine(acc, v).clamp(0.0, 1.0);
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_geom::Vec2;
    use filmcraft_project::MaskPath;

    fn mask(path: MaskPath, feather: f64) -> Mask {
        let mut m = Mask::new("m", path);
        m.feather.value = filmcraft_project::ParamValue::Float(feather);
        m
    }

    #[test]
    fn hard_rect_is_exact_box_coverage() {
        // rect edges on pixel boundaries → exactly 1 inside, 0 outside; half-pixel edge → 0.5
        let m = mask(MaskPath::rect(2.0, 2.0, 6.5, 6.0), 0.0);
        let c = effect_coverage(&[m], Tick(0), 1.0, 10, 10).unwrap();
        assert_eq!(c[3 * 10 + 3], 1.0);
        assert_eq!(c[3 * 10 + 1], 0.0);
        assert!((c[3 * 10 + 6] - 0.5).abs() < 1e-6, "{}", c[3 * 10 + 6]);
        assert_eq!(c[8 * 10 + 3], 0.0);
    }

    #[test]
    fn ellipse_area_matches_analytic() {
        let (rx, ry) = (37.3, 21.7);
        let m = mask(MaskPath::ellipse(Vec2::new(50.2, 40.1), Vec2::new(rx, ry)), 0.0);
        let c = effect_coverage(&[m], Tick(0), 1.0, 100, 80).unwrap();
        let area: f64 = c.iter().map(|v| *v as f64).sum();
        let exact = std::f64::consts::PI * rx * ry;
        assert!((area - exact).abs() / exact < 0.002, "{area} vs {exact}");
    }

    #[test]
    fn feather_is_a_symmetric_distance_falloff() {
        let m = mask(MaskPath::rect(20.0, -100.0, 200.0, 200.0), 10.0);
        let c = effect_coverage(&[m], Tick(0), 1.0, 60, 4).unwrap();
        // edge at x = 20: 0.5 there, saturated 5 px away, symmetric
        let at = |x: usize| c[x];
        assert!((at(19) + at(20) - 1.0).abs() < 1e-5, "{} {}", at(19), at(20));
        assert!(at(13) < 1e-6 && at(26) > 1.0 - 1e-6, "{} {}", at(13), at(26));
        for x in 14..26 {
            assert!(at(x + 1) >= at(x), "monotonic");
        }
    }

    #[test]
    fn expansion_inverted_opacity_modes() {
        let mut m = mask(MaskPath::rect(10.0, 10.0, 20.0, 20.0), 0.0);
        m.expansion.value = filmcraft_project::ParamValue::Float(5.0);
        let c = effect_coverage(std::slice::from_ref(&m), Tick(0), 1.0, 30, 30).unwrap();
        assert_eq!(c[15 * 30 + 6], 1.0, "expanded by 5");
        assert_eq!(c[15 * 30 + 4], 0.0);
        m.inverted = true;
        m.opacity.value = filmcraft_project::ParamValue::Float(50.0);
        let c = effect_coverage(&[m.clone()], Tick(0), 1.0, 30, 30).unwrap();
        assert_eq!(c[15 * 30 + 15], 0.0);
        assert_eq!(c[2], 0.5);
        // subtract a hole from a big rect
        let mut big = mask(MaskPath::rect(0.0, 0.0, 30.0, 30.0), 0.0);
        big.mode = MaskMode::Add;
        let mut hole = mask(MaskPath::rect(10.0, 10.0, 20.0, 20.0), 0.0);
        hole.mode = MaskMode::Subtract;
        let c = effect_coverage(&[big, hole], Tick(0), 1.0, 30, 30).unwrap();
        assert_eq!(c[15 * 30 + 15], 0.0);
        assert_eq!(c[5 * 30 + 5], 1.0);
    }

    #[test]
    fn row_algorithm_matches_brute_force() {
        let mut a = mask(MaskPath::ellipse(Vec2::new(30.0, 25.0), Vec2::new(20.0, 12.0)), 6.0);
        a.expansion.value = filmcraft_project::ParamValue::Float(-2.0);
        let mut b = mask(MaskPath::polygon(&[Vec2::new(5.0, 5.0), Vec2::new(50.0, 10.0), Vec2::new(20.0, 45.0)]), 0.0);
        b.mode = MaskMode::Difference;
        b.inverted = true;
        let flat = prepare(&[a, b], Tick(0), 0.8);
        let (w, h) = (48, 40);
        let c = coverage(&flat, w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let r = coverage_at(&flat, x as f32 + 0.5, y as f32 + 0.5).unwrap();
                assert!((r - c[y * w + x]).abs() < 1e-5, "({x},{y}) {r} vs {}", c[y * w + x]);
            }
        }
    }

    /// An effect's mask outline is placed by the uncapped ratio, not the capped effect-size scale.
    #[test]
    fn effect_masks_use_the_uncapped_scale() {
        let mut e = filmcraft_project::find_effect("invert").unwrap().instance();
        e.masks.push(mask(MaskPath::rect(0.0, 0.0, 4.0, 8.0), 0.0));
        let cx = crate::effects::FxCtx {
            t: Tick(0),
            px_scale: 0.1,
            mask_scale: 2.0,
            seconds: 0.0,
            timecode: "",
            clip_name: "",
            project: None,
            env: None,
            frame_rate: 24.0,
            working: filmcraft_color::WorkingSpace::Rec709,
        };
        let mut img = Image::filled(8, 8, [1.0, 1.0, 1.0, 1.0]);
        apply_effect(&mut img, &e, &cx);
        // the 4-wide mask covers all 8 working pixels at 2 working px per clip px
        assert!(img.px.chunks(4).all(|p| p[0] < 0.5), "mask did not cover the whole image");
    }

    #[test]
    fn separate_object_changes_only_its_own_samples_in_either_mode() {
        let mut person = Mask::new_object("person", filmcraft_project::ObjectMaskModel::BasePlus);
        let mut prop = Mask::new_object("prop", filmcraft_project::ObjectMaskModel::BasePlus);
        let sample = |pixels: &[u8]| filmcraft_project::RasterMaskFrame::encode(3, 1, pixels, 1., 1.);
        person.object.as_mut().unwrap().frames.insert(0, sample(&[255, 255, 0]));
        let track = prop.object.as_mut().unwrap();
        track.sample_ticks = Some(10);
        track.frames.insert(20, sample(&[0, 255, 255]));
        track.frames.insert(50, sample(&[0, 255, 255]));
        let mut masks = [person, prop];
        let coverage = |m: &[Mask], t| effect_coverage(m, Tick(t), 1., 3, 1).unwrap();
        assert_eq!(coverage(&masks, 20), [1., 1., 1.]);
        masks[1].mode = MaskMode::Subtract;
        assert_eq!(coverage(&masks, 51), [1., 0., 0.]);
        for t in [0, 30, 70] {
            assert_eq!(coverage(&masks, t), [1., 1., 0.]);
        }
    }

    #[test]
    fn object_mask_empty_passes_through_and_populated_masks_expand_invert_and_combine() {
        let mut obj = Mask::new_object("Object Mask (1)", filmcraft_project::ObjectMaskModel::BasePlus);
        // Empty object mask passes through (returns None so monitor stays visible before first click).
        assert!(effect_coverage_guided(std::slice::from_ref(&obj), Tick(0), 1.0, 16, 16, None).is_none());

        // Populate a centered 6×6 white square on a 16×16 matte.
        let mut matte = vec![0u8; 16 * 16];
        for y in 5..11 {
            for x in 5..11 {
                matte[y * 16 + x] = 255;
            }
        }
        let frame = filmcraft_project::RasterMaskFrame::encode(16, 16, &matte, 0.95, 2.0);
        obj.object.as_mut().unwrap().frames.insert(0, frame);

        let cov = effect_coverage_guided(std::slice::from_ref(&obj), Tick(0), 1.0, 16, 16, None).unwrap();
        assert_eq!(cov[8 * 16 + 8], 1.0);
        assert_eq!(cov[2 * 16 + 2], 0.0);

        // Expansion grows the matte outward.
        obj.expansion.value = filmcraft_project::ParamValue::Float(2.0);
        let cov_exp = effect_coverage_guided(std::slice::from_ref(&obj), Tick(0), 1.0, 16, 16, None).unwrap();
        assert_eq!(cov_exp[8 * 16 + 3], 1.0, "expanded outward by 2px");
        assert_eq!(cov_exp[8 * 16 + 1], 0.0);

        // Inverted flips inside/outside.
        obj.expansion.value = filmcraft_project::ParamValue::Float(0.0);
        obj.inverted = true;
        let cov_inv = effect_coverage_guided(std::slice::from_ref(&obj), Tick(0), 1.0, 16, 16, None).unwrap();
        assert_eq!(cov_inv[8 * 16 + 8], 0.0);
        assert_eq!(cov_inv[2 * 16 + 2], 1.0);
    }
}

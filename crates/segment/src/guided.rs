//! Edge-aware Guided Image Filter (He, Sun, Tang 2013) in O(N) time.
//!
//! SAM 2.1 predicts masks at 256×256. Bilinearly upsampling to 1080p/4K blurs thin boundaries
//! (hair, foliage, clothing silhouettes). Running a fast box-filter guided filter against the
//! high-resolution working video frame snaps the soft mask edge directly onto the real image
//! luminance/color discontinuity in ~1–2 ms, with zero extra neural network cost.

/// Fast O(N) separable box filter on a single-channel `w × h` buffer with radius `r`.
fn box_filter(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r_i = r as isize;
    let w_i = w as isize;
    let h_i = h as isize;

    // Horizontal pass with running sum.
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let mut sum = 0.0f32;
        let mut count = 0usize;
        let init_end = r.min(w - 1);
        for x in 0..=init_end {
            sum += row[x];
            count += 1;
        }
        out[0] = sum / count as f32;
        for x in 1..w {
            let add_x = x as isize + r_i;
            if add_x < w_i {
                sum += row[add_x as usize];
                count += 1;
            }
            let rem_x = x as isize - r_i - 1;
            if rem_x >= 0 {
                sum -= row[rem_x as usize];
                count -= 1;
            }
            out[x] = sum / count as f32;
        }
    }

    // Vertical pass with running sum.
    let mut col_sum = vec![0.0f32; w];
    let init_end = r.min(h - 1);
    let mut count = 0usize;
    for y in 0..=init_end {
        let row = &tmp[y * w..(y + 1) * w];
        for x in 0..w {
            col_sum[x] += row[x];
        }
        count += 1;
    }
    let inv = 1.0 / count as f32;
    for x in 0..w {
        dst[x] = col_sum[x] * inv;
    }
    for y in 1..h {
        let add_y = y as isize + r_i;
        if add_y < h_i {
            let row = &tmp[add_y as usize * w..(add_y as usize + 1) * w];
            for x in 0..w {
                col_sum[x] += row[x];
            }
            count += 1;
        }
        let rem_y = y as isize - r_i - 1;
        if rem_y >= 0 {
            let row = &tmp[rem_y as usize * w..(rem_y as usize + 1) * w];
            for x in 0..w {
                col_sum[x] -= row[x];
            }
            count -= 1;
        }
        let inv = 1.0 / count as f32;
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            out[x] = col_sum[x] * inv;
        }
    }
    dst
}

/// Bilinearly resize a single-channel `[0, 1]` matte from `sw × sh` to `dw × dh`.
pub fn resize_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return vec![0.0; dw * dh];
    }
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        let row0 = &src[y0 * sw..(y0 + 1) * sw];
        let row1 = &src[y1 * sw..(y1 + 1) * sw];
        let dst = &mut out[y * dw..(y + 1) * dw];
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let top = row0[x0] + (row0[x1] - row0[x0]) * wx;
            let bot = row1[x0] + (row1[x1] - row1[x0]) * wx;
            dst[x] = top + (bot - top) * wy;
        }
    }
    out
}

/// Refine a `[0, 1]` soft alpha matte `p` using a single-channel luminance guide `guide` (`[0, 1]`),
/// both of size `w × h`. `radius` is the local linear window radius in pixels (e.g. `4..8`) and
/// `eps` controls edge tightness (e.g. `1e-3`).
pub fn guided_filter_luma(guide: &[f32], p: &[f32], w: usize, h: usize, radius: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    if n == 0 || guide.len() < n || p.len() < n || radius == 0 {
        return p.iter().take(n).copied().collect();
    }
    let mean_i = box_filter(guide, w, h, radius);
    let mean_p = box_filter(p, w, h, radius);
    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for k in 0..n {
        ii[k] = guide[k] * guide[k];
        ip[k] = guide[k] * p[k];
    }
    let mean_ii = box_filter(&ii, w, h, radius);
    let mean_ip = box_filter(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for k in 0..n {
        let var_i = (mean_ii[k] - mean_i[k] * mean_i[k]).max(0.0);
        let cov_ip = mean_ip[k] - mean_i[k] * mean_p[k];
        let ak = cov_ip / (var_i + eps);
        a[k] = ak;
        b[k] = mean_p[k] - ak * mean_i[k];
    }
    let mean_a = box_filter(&a, w, h, radius);
    let mean_b = box_filter(&b, w, h, radius);

    let mut q = vec![0.0f32; n];
    for k in 0..n {
        q[k] = (mean_a[k] * guide[k] + mean_b[k]).clamp(0.0, 1.0);
    }
    q
}

/// Extract Rec.709 luminance in `[0, 1]` from interleaved RGBA8 pixels.
pub fn luma_from_rgba8(rgba: &[u8], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = Vec::with_capacity(n);
    for px in rgba.as_chunks::<4>().0.iter().take(n) {
        let l = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) * (1.0 / 255.0);
        out.push(l);
    }
    out.resize(n, 0.0);
    out
}

/// Upsample a coarse `[0, 1]` matte `src_size` to `dst_size` and snap edges onto an RGBA8 guide.
pub fn refine_matte_rgba8(coarse: &[f32], src_size: (usize, usize), guide_rgba: &[u8], dst_size: (usize, usize), radius: usize, eps: f32) -> Vec<f32> {
    let (sw, sh) = src_size;
    let (dw, dh) = dst_size;
    let up = resize_bilinear(coarse, sw, sh, dw, dh);
    if radius == 0 || guide_rgba.len() < dw * dh * 4 {
        return up;
    }
    let luma = luma_from_rgba8(guide_rgba, dw, dh);
    guided_filter_luma(&luma, &up, dw, dh, radius, eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guided_filter_sharpens_blurry_edge_onto_guide_step() {
        // 32×16 image: left half dark (0.1), right half bright (0.9) cleanly at x = 16.
        let (w, h) = (32, 16);
        let mut guide = vec![0.0f32; w * h];
        let mut blurry_mask = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                guide[y * w + x] = if x < 16 { 0.1 } else { 0.9 };
                // Blurry ramp across x = 13..19
                blurry_mask[y * w + x] = ((x as f32 - 12.5) / 6.0).clamp(0.0, 1.0);
            }
        }
        let refined = guided_filter_luma(&guide, &blurry_mask, w, h, 3, 1e-4);
        let row = 8 * w;
        // Just left of the sharp guide edge should drop close to 0; just right should snap close to 1.
        assert!(refined[row + 15] < blurry_mask[row + 15] - 0.15, "left edge didn't sharpen: {} vs {}", refined[row + 15], blurry_mask[row + 15]);
        assert!(refined[row + 16] > blurry_mask[row + 16] + 0.15, "right edge didn't sharpen: {} vs {}", refined[row + 16], blurry_mask[row + 16]);
    }

    #[test]
    fn resize_bilinear_preserves_constant_field() {
        let src = vec![0.42f32; 8 * 8];
        let dst = resize_bilinear(&src, 8, 8, 25, 19);
        assert_eq!(dst.len(), 25 * 19);
        assert!(dst.iter().all(|v| (*v - 0.42).abs() < 1e-5));
    }
}

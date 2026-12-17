//! Motion-compensated interpolation between two SAM predictions. Both endpoint silhouettes
//! travel to the current frame. The endpoint whose warped colours agree locally has more weight.
use opencv::{
    Result,
    core::{self, Mat, Ptr, Scalar, Size, Vec2f, Vec3b},
    imgproc,
    prelude::*,
    video,
};

fn plane<T: core::DataType>(pixels: &[T], rows: i32) -> Result<Mat> {
    Mat::from_slice(pixels)?.reshape(0, rows)?.try_clone()
}

/// Bound the working set even when a decoder ignores its requested scale.
pub fn proxy(rgba: Vec<u8>, w: u32, h: u32) -> Result<(Vec<u8>, u32, u32)> {
    let side = w.max(h);
    if side <= 512 {
        return Ok((rgba, w, h));
    }
    let size = Size::new(((w as f64 * 512. / side as f64).round() as i32).max(1), ((h as f64 * 512. / side as f64).round() as i32).max(1));
    let bytes = Mat::from_slice(&rgba)?;
    let src = bytes.reshape(4, h as i32)?;
    let mut dst = Mat::default();
    imgproc::resize(&src, &mut dst, size, 0., 0., imgproc::INTER_AREA)?;
    Ok((dst.data_bytes()?.to_vec(), size.width as u32, size.height as u32))
}

fn images(rgba: &[u8], rows: i32) -> Result<(Mat, Mat)> {
    let bytes = Mat::from_slice(rgba)?;
    let src = bytes.reshape(4, rows)?;
    let (mut rgb, mut gray) = (Mat::default(), Mat::default());
    imgproc::cvt_color_def(&src, &mut rgb, imgproc::COLOR_RGBA2RGB)?;
    imgproc::cvt_color_def(&src, &mut gray, imgproc::COLOR_RGBA2GRAY)?;
    Ok((rgb, gray))
}

fn warp(image: &Mat, coords: &Mat) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::remap(image, &mut out, coords, &Mat::default(), imgproc::INTER_LINEAR, core::BORDER_REPLICATE, Scalar::default())?;
    Ok(out)
}

fn distances(mask: &Mat) -> Result<Mat> {
    let (mut outside, mut inside, mut inverse, mut signed) = (Mat::default(), Mat::default(), Mat::default(), Mat::default());
    core::bitwise_not_def(mask, &mut inverse)?;
    imgproc::distance_transform_def(mask, &mut inside, imgproc::DIST_L2, 3)?;
    imgproc::distance_transform_def(&inverse, &mut outside, imgproc::DIST_L2, 3)?;
    core::subtract_def(&inside, &outside, &mut signed)?;
    Ok(signed)
}

fn silhouette(alpha: &[u8], rows: i32) -> Result<Mat> {
    let bytes = Mat::from_slice(alpha)?;
    let mut binary = Mat::default();
    imgproc::threshold(&bytes.reshape(1, rows)?, &mut binary, 127., 255., imgproc::THRESH_BINARY)?;
    Ok(binary)
}

fn color_error(origin: &Mat, coords: &Mat, current: &Mat) -> Result<Mat> {
    let aligned = warp(origin, coords)?;
    let errors: Vec<f32> = aligned
        .data_typed::<Vec3b>()?
        .iter()
        .zip(current.data_typed::<Vec3b>()?)
        .map(|(a, b)| f32::from(a[0].abs_diff(b[0]).max(a[1].abs_diff(b[1])).max(a[2].abs_diff(b[2]))))
        .collect();
    let mut local = Mat::default();
    imgproc::blur_def(&plane(&errors, current.rows())?, &mut local, Size::new(3, 3))?;
    Ok(local)
}

struct Step {
    rgb: Mat,
    to_left: Mat,
    from_previous: Mat,
}

/// One tracking direction starting at a real prediction. Holds at most one prediction interval.
pub struct ColorTrack {
    grid: Mat,
    gray: Mat,
    left_rgb: Mat,
    left_mask: Mat,
    projected: Mat,
    travel: f32,
    burst_left: usize,
    flow: Ptr<video::DISOpticalFlow>,
    pending: Vec<Step>,
}

impl ColorTrack {
    pub fn new(rgba: &[u8], rows: i32, alpha: &[u8]) -> Result<Self> {
        let (rgb, gray) = images(rgba, rows)?;
        let grid: Vec<_> = (0..rows).flat_map(|y| (0..rgb.cols()).map(move |x| Vec2f::from([x as f32, y as f32]))).collect();
        let mask = silhouette(alpha, rows)?;
        if mask.size()? != rgb.size()? {
            return Err(opencv::Error::new(core::StsBadArg, "mask and image sizes differ"));
        }
        Ok(Self {
            grid: plane(&grid, rows)?,
            gray,
            left_rgb: rgb,
            projected: mask.try_clone()?,
            left_mask: mask,
            travel: 0.,
            burst_left: 0,
            flow: video::DISOpticalFlow::create(video::DISOpticalFlow_PRESET_ULTRAFAST)?,
            pending: Vec::new(),
        })
    }

    /// Buffer a frame and report whether its motion or the elapsed interval needs a fresh prediction.
    pub fn advance(&mut self, rgba: &[u8]) -> Result<bool> {
        let (rgb, gray) = images(rgba, self.grid.rows())?;
        let mut backward = Mat::default();
        let mut forward = Mat::default();
        self.flow.calc(&gray, &self.gray, &mut backward)?;
        self.flow.calc(&self.gray, &gray, &mut forward)?;
        self.travel += upper_motion(&self.projected, &backward)?;
        let mut to_previous = Mat::default();
        let mut from_previous = Mat::default();
        core::add_def(&self.grid, &backward, &mut to_previous)?;
        core::add_def(&self.grid, &forward, &mut from_previous)?;
        // Unexplained motion on a small part of the outline (e.g. a hand or a
        // carried object) warrants fresh predictions before the travel limit.
        if self.outline_error(&gray, &from_previous)? >= 15. {
            self.burst_left = 5;
        }
        let burst = self.burst_left > 0;
        self.burst_left = self.burst_left.saturating_sub(1);
        let last = self.pending.last().map_or(&self.grid, |s| &s.to_left);
        let to_left = warp(last, &to_previous)?;
        self.projected = warp(&self.left_mask, &to_left)?;
        self.pending.push(Step { rgb, to_left, from_previous });
        self.gray = gray;
        Ok((burst && self.pending.len() >= 3) || self.pending.len() >= 60 || (self.pending.len() >= 12 && self.travel >= 14.))
    }

    /// A burst that survives three more steps guarantees a new prediction
    /// three frames after the current interval. It never changes the schedule.
    pub fn burst_continues(&self) -> bool {
        self.burst_left >= 3
    }

    fn outline_error(&self, gray: &Mat, from_previous: &Mat) -> Result<f32> {
        // Compare consecutive frames in the previous outline's coordinates.
        let aligned = warp(gray, from_previous)?;
        let mut residual = Mat::default();
        core::absdiff(&aligned, &self.gray, &mut residual)?;
        let mut local = Mat::default();
        imgproc::blur_def(&residual, &mut local, Size::new(15, 15))?;
        let mut edge = Mat::default();
        let kernel = imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(11, 11))?;
        imgproc::morphology_ex_def(&self.projected, &mut edge, imgproc::MORPH_GRADIENT, &kernel)?;
        let mut histogram = [0usize; 256];
        let mut count = 0;
        for (&gradient, &diff) in edge.data_bytes()?.iter().zip(local.data_bytes()?) {
            if gradient > 64 {
                histogram[diff as usize] += 1;
                count += 1;
            }
        }
        // Follow the worst tenth of the border so a stationary torso cannot hide a wrist.
        let samples = (count / 10).max(1);
        let mut remaining = samples;
        let mut total = 0;
        for (value, frequency) in histogram.into_iter().enumerate().rev() {
            let take = remaining.min(frequency);
            total += value * take;
            remaining -= take;
            if remaining == 0 {
                break;
            }
        }
        Ok(total as f32 / samples as f32)
    }

    /// Resolve each buffered frame against the new right-hand prediction, in processing order.
    pub fn finish_interval(&mut self, alpha: &[u8]) -> Result<Vec<Vec<u8>>> {
        let right = self.pending.pop().ok_or_else(|| opencv::Error::new(core::StsBadArg, "empty tracking interval"))?;
        let right_mask = silhouette(alpha, self.grid.rows())?;
        if right_mask.size()? != self.grid.size()? {
            return Err(opencv::Error::new(core::StsBadArg, "mask size changed"));
        }
        let l = distances(&self.left_mask)?;
        let r = distances(&right_mask)?;
        let length = self.pending.len() + 1;
        let mut result = Vec::with_capacity(length);
        result.push(right_mask.data_bytes()?.to_vec());
        let mut to_right = right.from_previous;
        for (i, step) in self.pending.drain(..).enumerate().rev() {
            let dl = warp(&l, &step.to_left)?;
            let dr = warp(&r, &to_right)?;
            let el = color_error(&self.left_rgb, &step.to_left, &step.rgb)?;
            let er = color_error(&right.rgb, &to_right, &step.rgb)?;
            let t = (i + 1) as f32 / length as f32;
            let binary: Vec<u8> = dl
                .data_typed::<f32>()?
                .iter()
                .zip(dr.data_typed::<f32>()?)
                .zip(el.data_typed::<f32>()?)
                .zip(er.data_typed::<f32>()?)
                .map(|(((&a, &b), &ea), &eb)| if a * (1. - t) / (7. + ea).powi(2) + b * t / (7. + eb).powi(2) > 0. { 255 } else { 0 })
                .collect();
            result.push(binary);
            if i > 0 {
                to_right = warp(&to_right, &step.from_previous)?;
            }
        }
        result.reverse();
        self.left_rgb = right.rgb;
        self.projected = right_mask.try_clone()?;
        self.left_mask = right_mask;
        self.travel = 0.;
        Ok(result)
    }
}

fn upper_motion(mask: &Mat, flow: &Mat) -> Result<f32> {
    let w = mask.cols() as usize;
    let h = mask.rows() as usize;
    let pixels = mask.data_bytes()?;
    let vectors = flow.data_typed::<Vec2f>()?;
    let mut rows = (0..h).step_by(4).filter(|&y| (0..w).step_by(4).any(|x| pixels[y * w + x] > 127));
    let Some(top) = rows.next() else { return Ok(0.) };
    let bottom = rows.next_back().unwrap_or(top);
    let mut speeds = Vec::new();
    for y in (top..h).step_by(4).take_while(|&y| 2 * y < top + bottom) {
        for x in (0..w).step_by(4) {
            if pixels[y * w + x] > 127 {
                let v = vectors[y * w + x];
                speeds.push(v[0].hypot(v[1]));
            }
        }
    }
    if speeds.is_empty() {
        return Ok(0.);
    }
    speeds.sort_unstable_by(f32::total_cmp);
    let pos = 0.9 * (speeds.len() - 1) as f32;
    let lo = pos.floor() as usize;
    Ok(speeds[lo] + pos.fract() * (speeds[pos.ceil() as usize] - speeds[lo]))
}

/// Map each destination pixel to the nearest source pixel for a discrete edit label.
/// Invalid matches leave the original prediction untouched.
pub fn edit_motion(source: &[u8], target: &[u8], rows: i32) -> Result<Vec<usize>> {
    let (_, a) = images(source, rows)?;
    let (_, b) = images(target, rows)?;
    let mut flow = video::DISOpticalFlow::create(video::DISOpticalFlow_PRESET_FAST)?;
    let mut field = Mat::default();
    flow.calc(&b, &a, &mut field)?;
    let mut reverse = Mat::default();
    flow.calc(&a, &b, &mut reverse)?;
    let inverse = reverse.data_typed::<Vec2f>()?;
    let w = b.cols() as usize;
    let left = a.data_bytes()?;
    let right = b.data_bytes()?;
    Ok(field
        .data_typed::<Vec2f>()?
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let x = (i % w) as i32 + d[0].round() as i32;
            let y = (i / w) as i32 + d[1].round() as i32;
            if x < 0 || x >= b.cols() || y < 0 || y >= rows {
                return usize::MAX;
            }
            let j = y as usize * w + x as usize;
            let back = inverse[j];
            let cycle = (d[0] + back[0]).hypot(d[1] + back[1]);
            if cycle > 1.75 || left[j].abs_diff(right[i]) > 26 || (0..3).any(|c| source[4 * j + c].abs_diff(target[4 * i + c]) > 42) { usize::MAX } else { j }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(offset: usize) -> (Vec<u8>, Vec<u8>) {
        let (w, h) = (96, 64);
        let mut rgba = Vec::with_capacity(w * h * 4);
        let mut mask = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let inside = (offset..offset + 30).contains(&x) && (10..52).contains(&y);
                let v = if inside { 150 + ((x - offset) * 7 + y * 13) % 100 } else { 10 + (x + y) % 10 };
                rgba.extend_from_slice(&[v as u8, v as u8, v as u8, 255]);
                mask.push(if inside { 255 } else { 0 });
            }
        }
        (rgba, mask)
    }

    #[test]
    fn outline_change_requests_a_prediction_before_a_stationary_subject() -> Result<()> {
        let (start, mask) = frame(16);
        let mut moving = ColorTrack::new(&start, 64, &mask)?;
        let mut still = ColorTrack::new(&start, 64, &mask)?;
        let mut changed = start.clone();
        for y in 8..54 {
            for x in 35..55 {
                changed[(y * 96 + x) * 4..(y * 96 + x) * 4 + 3].fill(255);
            }
        }
        for _ in 0..10 {
            assert!(!still.advance(&start)?);
            if moving.advance(&changed)? {
                return Ok(());
            }
        }
        panic!("motion near the object went unchecked");
    }

    #[test]
    fn moving_silhouette_follows_subject_in_both_directions() -> Result<()> {
        for positions in [[16, 22, 28], [28, 22, 16]] {
            let (left, mask) = frame(positions[0]);
            let mut job = ColorTrack::new(&left, 64, &mask)?;
            job.advance(&frame(positions[1]).0)?;
            let (right, end) = frame(positions[2]);
            job.advance(&right)?;
            let out = job.finish_interval(&end)?;
            assert_eq!(out.len(), 2);
            let wanted = frame(positions[1]).1;
            let error = |a: &[u8]| a.iter().zip(&wanted).filter(|(x, y)| (**x > 127) != (**y > 127)).count();
            assert!(error(&out[0]) < error(&mask) / 2);
            assert_eq!(out[1], end);
            assert!(out[0].iter().all(|&alpha| alpha == 0 || alpha == 255));
        }
        Ok(())
    }
}

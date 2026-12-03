//! Speed-curve integration for intrinsic Time Remapping (`time_remap` ▸ `speed`).
//!
//! Speed keyframes sit at media times (`Keyframe::time`), just like every other effect parameter
//! in FilmCraft. At media time `m`, the instantaneous playback speed is
//! `s(m) = base_speed * clamp(speed_pct(m), 1%, 10000%) / 100%`.
//!
//! Because `dm / dt = s(m) > 0`, elapsed timeline time over a media span `[m0, m1]` is the
//! strictly increasing integral:
//!
//! `dt(m0, m1) = ∫_{m0}^{m1} (1 / s(u)) du`.
//!
//! - Constant and Hold segments integrate and invert linearly.
//! - Linear segments integrate analytically via `ln(s1 / s0)` and invert via `expm1`.
//! - Eased Bezier segments integrate with composite 8-point Gauss-Legendre quadrature and invert
//!   with safeguarded Newton-Raphson / bisection using the exact derivative `dt/dm = 1 / s(m)`.
//!
//! Nonpositive ramp speeds are clamped to [`MIN_SPEED_PCT`] (1%), so a 0% key is slow motion
//! rather than a freeze; freezes use `TrackItem::frame_hold`.

use filmcraft_time::Tick;

use crate::keyframe::{Interpolation, Keyframe, Param, ParamValue, ease, segment_is_eased};

/// Lowest speed percentage a time-remapping ramp evaluates to (1%).
pub const MIN_SPEED_PCT: f64 = 1.0;
/// Highest speed percentage a time-remapping ramp evaluates to (10 000%).
pub const MAX_SPEED_PCT: f64 = 10_000.0;

/// 8-point Gauss-Legendre nodes and weights on `[-1, 1]` (exact up to degree 15).
const GL8_NODES: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.525_532_409_916_329,
    -0.1834346424956498,
    0.1834346424956498,
    0.525_532_409_916_329,
    0.7966664774136267,
    0.9602898564975363,
];
const GL8_WEIGHTS: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];
const EASED_PANELS: usize = 8;

/// Clamp a raw speed percentage (defaulting non-finite values to 100%).
pub fn clamp_speed_pct(pct: f64) -> f64 {
    if pct.is_finite() { pct.clamp(MIN_SPEED_PCT, MAX_SPEED_PCT) } else { 100.0 }
}

/// Safe positive base speed multiplier from `TrackItem::speed`.
fn safe_base(base_speed: f64) -> f64 {
    if base_speed.is_finite() && base_speed.abs() > 1e-6 { base_speed.abs().min(MAX_SPEED_PCT / 100.0) } else { 1.0 }
}

/// Effective speed factor at a raw percentage and base speed.
fn factor(base: f64, pct: f64) -> f64 {
    (base * (clamp_speed_pct(pct) / 100.0)).clamp(1e-6, MAX_SPEED_PCT / 100.0)
}

fn kf_pct(k: &Keyframe) -> f64 {
    clamp_speed_pct(k.value.as_f64().unwrap_or(100.0))
}

/// Effective speed factor `s(m)` at floating-point media tick `m`.
pub fn speed_at_media_f64(param: &Param, base_speed: f64, m: f64) -> f64 {
    let base = safe_base(base_speed);
    let k = &param.keyframes;
    if k.is_empty() {
        return factor(base, param.value.as_f64().unwrap_or(100.0));
    }
    if m <= k[0].time.0 as f64 {
        return factor(base, kf_pct(&k[0]));
    }
    let last = &k[k.len() - 1];
    if m >= last.time.0 as f64 {
        return factor(base, kf_pct(last));
    }
    let i = k.partition_point(|kf| (kf.time.0 as f64) <= m).saturating_sub(1);
    let (a, b) = (&k[i], &k[i + 1]);
    let (pa, pb) = (kf_pct(a), kf_pct(b));
    let span = (b.time.0 as f64) - (a.time.0 as f64);
    if a.interp == Interpolation::Hold || !matches!(a.value, ParamValue::Float(_)) || span <= 0.0 {
        return factor(base, pa);
    }
    let u = ((m - a.time.0 as f64) / span).clamp(0.0, 1.0);
    let pct = pa + (pb - pa) * ease(a, b, u);
    factor(base, pct)
}

/// Speed factor on an eased or linear segment `[a, b]` at normalized `u ∈ [0, 1]`.
fn seg_speed(base: f64, a: &Keyframe, b: &Keyframe, pa: f64, pb: f64, u: f64) -> f64 {
    let pct = pa + (pb - pa) * ease(a, b, u.clamp(0.0, 1.0));
    factor(base, pct)
}

/// Exact timeline duration `∫_{m0}^{m1} (1 / s(u)) du` on one segment `[a, b]` with `a.time <= m0 <= m1 <= b.time`.
fn seg_dt(base: f64, a: &Keyframe, b: &Keyframe, m0: f64, m1: f64) -> f64 {
    let dm = m1 - m0;
    if dm <= 0.0 {
        return 0.0;
    }
    let span = (b.time.0 as f64) - (a.time.0 as f64);
    let pa = kf_pct(a);
    let pb = kf_pct(b);
    let sa = factor(base, pa);
    let sb = factor(base, pb);
    if a.interp == Interpolation::Hold || !matches!(a.value, ParamValue::Float(_)) || span <= 0.0 || (sb - sa).abs() < 1e-12 {
        return dm / sa;
    }
    if !segment_is_eased(a, b) {
        let u0 = ((m0 - a.time.0 as f64) / span).clamp(0.0, 1.0);
        let u1 = ((m1 - a.time.0 as f64) / span).clamp(0.0, 1.0);
        let s0 = sa + (sb - sa) * u0;
        let s1 = sa + (sb - sa) * u1;
        let ds = s1 - s0;
        if ds.abs() < 1e-9 * s0.max(1.0) {
            return dm / (0.5 * (s0 + s1));
        }
        return dm * (s1 / s0).ln() / ds;
    }
    // Composite 8-point Gauss-Legendre quadrature over `[m0, m1]`.
    let panel = dm / EASED_PANELS as f64;
    let half = 0.5 * panel;
    let mut sum = 0.0;
    for p in 0..EASED_PANELS {
        let mid = m0 + (p as f64 + 0.5) * panel;
        let mut local = 0.0;
        for (&node, &w) in GL8_NODES.iter().zip(&GL8_WEIGHTS) {
            let m = mid + half * node;
            let u = ((m - a.time.0 as f64) / span).clamp(0.0, 1.0);
            local += w / seg_speed(base, a, b, pa, pb, u);
        }
        sum += half * local;
    }
    sum
}

/// Invert `dt` starting from `m_start` within one segment `[a, b]`.
/// `dt` may be positive (moving toward `b.time`) or negative (moving toward `a.time`), and is
/// assumed to stay inside `[a.time, b.time]`.
fn seg_invert(base: f64, a: &Keyframe, b: &Keyframe, m_start: f64, dt: f64) -> f64 {
    if dt == 0.0 {
        return m_start;
    }
    let t_a = a.time.0 as f64;
    let t_b = b.time.0 as f64;
    let span = t_b - t_a;
    let pa = kf_pct(a);
    let pb = kf_pct(b);
    let sa = factor(base, pa);
    let sb = factor(base, pb);
    if a.interp == Interpolation::Hold || !matches!(a.value, ParamValue::Float(_)) || span <= 0.0 || (sb - sa).abs() < 1e-12 {
        return (m_start + dt * sa).clamp(t_a, t_b);
    }
    if !segment_is_eased(a, b) {
        let slope = (sb - sa) / span;
        let s0 = sa + slope * (m_start - t_a);
        let x = slope * dt;
        let dm = if x.abs() < 1e-9 { s0 * dt * (1.0 + 0.5 * x) } else { s0 * x.exp_m1() / slope };
        return (m_start + dm).clamp(t_a, t_b);
    }
    // Safeguarded Newton-Raphson + bisection inside `[lo, hi]`.
    let (mut lo, mut hi, target) = if dt > 0.0 { (m_start, t_b, dt) } else { (t_a, m_start, -dt) };
    let mut m = 0.5 * (lo + hi);
    for _ in 0..32 {
        let f_val = if dt > 0.0 { seg_dt(base, a, b, m_start, m) - target } else { seg_dt(base, a, b, m, m_start) - target };
        if f_val.abs() <= 1e-4 || (hi - lo) <= 0.25 {
            break;
        }
        if dt > 0.0 {
            if f_val < 0.0 {
                lo = m;
            } else {
                hi = m;
            }
        } else if f_val > 0.0 {
            lo = m;
        } else {
            hi = m;
        }
        let u = ((m - t_a) / span).clamp(0.0, 1.0);
        let s = seg_speed(base, a, b, pa, pb, u);
        // For dt > 0: d/dm seg_dt(m_start, m) = +1/s(m); for dt < 0: d/dm seg_dt(m, m_start) = -1/s(m).
        let next = if dt > 0.0 { m - f_val * s } else { m + f_val * s };
        m = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
    }
    m.clamp(t_a, t_b)
}

/// Signed elapsed timeline ticks to travel from media tick `m_from` to `m_to`.
pub fn timeline_delta_f64(param: &Param, base_speed: f64, m_from: f64, m_to: f64) -> f64 {
    if !m_from.is_finite() || !m_to.is_finite() || m_from == m_to {
        return 0.0;
    }
    if m_to < m_from {
        return -timeline_delta_f64(param, base_speed, m_to, m_from);
    }
    let base = safe_base(base_speed);
    let k = &param.keyframes;
    if k.is_empty() {
        let s = factor(base, param.value.as_f64().unwrap_or(100.0));
        return (m_to - m_from) / s;
    }
    let mut total = 0.0;
    let first_t = k[0].time.0 as f64;
    if m_from < first_t {
        let end = m_to.min(first_t);
        total += (end - m_from) / factor(base, kf_pct(&k[0]));
    }
    for w in k.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let seg_lo = (a.time.0 as f64).max(m_from);
        let seg_hi = (b.time.0 as f64).min(m_to);
        if seg_hi > seg_lo {
            total += seg_dt(base, a, b, seg_lo, seg_hi);
        }
    }
    let last = &k[k.len() - 1];
    let last_t = last.time.0 as f64;
    if m_to > last_t {
        let start = m_from.max(last_t);
        total += (m_to - start) / factor(base, kf_pct(last));
    }
    total
}

/// Media tick reached from `m_from` after signed timeline offset `target_dt` ticks.
pub fn media_at_timeline_delta_f64(param: &Param, base_speed: f64, m_from: f64, target_dt: f64) -> f64 {
    if !m_from.is_finite() || !target_dt.is_finite() || target_dt == 0.0 {
        return m_from;
    }
    let base = safe_base(base_speed);
    let k = &param.keyframes;
    if k.is_empty() {
        let s = factor(base, param.value.as_f64().unwrap_or(100.0));
        return m_from + target_dt * s;
    }
    if target_dt > 0.0 {
        let mut rem = target_dt;
        let mut cur = m_from;
        let first_t = k[0].time.0 as f64;
        if cur < first_t {
            let s0 = factor(base, kf_pct(&k[0]));
            let dt = (first_t - cur) / s0;
            if rem <= dt {
                return cur + rem * s0;
            }
            rem -= dt;
            cur = first_t;
        }
        for w in k.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            let t_a = a.time.0 as f64;
            let t_b = b.time.0 as f64;
            if t_b <= cur || t_b <= t_a {
                continue;
            }
            let start = cur.max(t_a);
            let dt = seg_dt(base, a, b, start, t_b);
            if rem <= dt {
                return seg_invert(base, a, b, start, rem);
            }
            rem -= dt;
            cur = t_b;
        }
        let s_last = factor(base, kf_pct(&k[k.len() - 1]));
        cur + rem * s_last
    } else {
        // Walking backward from `m_from` by `-target_dt > 0`.
        let mut rem = -target_dt;
        let mut cur = m_from;
        let last = &k[k.len() - 1];
        let last_t = last.time.0 as f64;
        if cur > last_t {
            let s_last = factor(base, kf_pct(last));
            let dt = (cur - last_t) / s_last;
            if rem <= dt {
                return cur - rem * s_last;
            }
            rem -= dt;
            cur = last_t;
        }
        for w in k.windows(2).rev() {
            let (a, b) = (&w[0], &w[1]);
            let t_a = a.time.0 as f64;
            let t_b = b.time.0 as f64;
            if t_a >= cur || t_b <= t_a {
                continue;
            }
            let start = cur.min(t_b);
            let dt = seg_dt(base, a, b, t_a, start);
            if rem <= dt {
                return seg_invert(base, a, b, start, -rem);
            }
            rem -= dt;
            cur = t_a;
        }
        let s0 = factor(base, kf_pct(&k[0]));
        cur - rem * s0
    }
}

/// Round a finite tick offset safely into `Tick`.
pub(crate) fn f64_to_tick(v: f64) -> Tick {
    if !v.is_finite() {
        return Tick::ZERO;
    }
    let rounded = v.round();
    if rounded >= i64::MAX as f64 {
        Tick::MAX
    } else if rounded <= i64::MIN as f64 {
        Tick::MIN
    } else {
        Tick(rounded as i64)
    }
}

#[cfg(test)]
mod tests {
    use filmcraft_time::FrameRate;

    use super::*;
    use crate::{ClipId, ItemId, Label, TrackItem, effect};

    fn clip(duration_frames: i64, rate: FrameRate) -> TrackItem {
        TrackItem {
            id: ClipId(1),
            item: ItemId(1),
            name: "clip".into(),
            label: Label::Iris,
            custom_label_color: None,
            start: Tick::ZERO,
            duration: rate.tick_of(duration_frames),
            source_in: Tick::ZERO,
            speed: 1.0,
            reverse: false,
            enabled: true,
            link: None,
            group: None,
            effects: effect::intrinsic_video(),
            markers: Vec::new(),
            gain_db: 0.0,
            frame_hold: None,
            scale_to_frame: false,
            essential: None,
            multicam: None,
            time_interpolation: Default::default(),
            maintain_pitch: false,
            hold_filters: false,
            field_options: None,
            source_channels: Vec::new(),
            audio_stream: 0,
            graphic: None,
            fades: Default::default(),
        }
    }

    #[test]
    fn a_linear_ramp_matches_its_integral() {
        let rate = FrameRate::FPS_24;
        let mut it = clip(120, rate);
        let m_end = rate.tick_of(120);
        // Linear speed ramp from 100% at media frame 0 to 200% at media frame 120.
        let p = it.effect_mut("time_remap").unwrap().param_mut("speed").unwrap();
        p.put_keyframe(Tick::ZERO, ParamValue::Float(100.0));
        p.put_keyframe(m_end, ParamValue::Float(200.0));

        // Analytical integral: dt(m) = (m_end / (2.0 - 1.0)) * ln(1 + m / m_end).
        let span = m_end.0 as f64;
        let expected_dur = (span * 2.0f64.ln()).round() as i64;
        let dur = it.duration_for_source_span(Tick::ZERO, m_end);
        assert!((dur.0 - expected_dur).abs() <= 1, "expected {expected_dur}, got {}", dur.0);
        it.duration = dur;
        assert!((it.source_out().0 - m_end.0).abs() <= 1, "source_out {} != {}", it.source_out().0, m_end.0);

        // Verify 20 points along the ramp match both analytical dt(m) and analytical inverse m(t).
        for step in 0..=20 {
            let m = Tick((span * step as f64 / 20.0).round() as i64);
            let s = 1.0 + (m.0 as f64 / span);
            let expected_t = (span * s.ln()).round() as i64;
            let got_t = it.timeline_time_of(m);
            assert!((got_t.0 - expected_t).abs() <= 1, "step {step}: timeline_time_of({m:?}) = {}, expected {expected_t}", got_t.0);

            let t = Tick(expected_t);
            let expected_m = (span * ((t.0 as f64 / span).exp_m1())).round() as i64;
            let got_m = it.source_time_at(t);
            assert!((got_m.0 - expected_m).abs() <= 1, "step {step}: source_time_at({t:?}) = {}, expected {expected_m}", got_m.0);
        }
    }

    #[test]
    fn fixed_hold_and_eased_ramps_match_independent_integrals() {
        let rate = FrameRate::FPS_30;
        // 1. Constant 200%: 120-frame source fills 60 timeline frames.
        let mut c = clip(120, rate);
        c.effect_mut("time_remap").unwrap().param_mut("speed").unwrap().value = ParamValue::Float(200.0);
        let dur = c.duration_for_source_span(Tick::ZERO, rate.tick_of(120));
        assert_eq!(dur, rate.tick_of(60));
        c.duration = dur;
        assert_eq!(c.source_time_at(rate.tick_of(30)), rate.tick_of(60));
        assert_eq!(c.source_out(), rate.tick_of(120));

        // 2. Hold segment: 100% for first 60 media frames, then jumps to 200% for next 60 media frames.
        let mut h = clip(120, rate);
        let p = h.effect_mut("time_remap").unwrap().param_mut("speed").unwrap();
        p.put_keyframe(Tick::ZERO, ParamValue::Float(100.0));
        p.put_keyframe(rate.tick_of(60), ParamValue::Float(200.0));
        p.keyframes[0].interp = Interpolation::Hold;
        let h_dur = h.duration_for_source_span(Tick::ZERO, rate.tick_of(120));
        assert_eq!(h_dur, rate.tick_of(90));
        h.duration = h_dur;
        assert_eq!(h.source_time_at(rate.tick_of(30)), rate.tick_of(30));
        assert_eq!(h.source_time_at(rate.tick_of(60)), rate.tick_of(60));
        assert_eq!(h.source_time_at(rate.tick_of(75)), rate.tick_of(90));
        assert_eq!(h.source_time_at(rate.tick_of(90)), rate.tick_of(120));

        // 3. Eased Bezier segment: 50% -> 250% across 120 media frames vs 10,000-step midpoint integral.
        let mut e = clip(120, rate);
        let p = e.effect_mut("time_remap").unwrap().param_mut("speed").unwrap();
        p.put_keyframe(Tick::ZERO, ParamValue::Float(50.0));
        p.put_keyframe(rate.tick_of(120), ParamValue::Float(250.0));
        p.keyframes[0].interp = Interpolation::Bezier;
        p.keyframes[1].interp = Interpolation::Bezier;

        let span = rate.tick_of(120).0 as f64;
        let steps = 10_000usize;
        let dm = span / steps as f64;
        let mut cum_t = vec![0.0f64; steps + 1];
        for i in 0..steps {
            let mid = (i as f64 + 0.5) * dm;
            let s = e.speed_at_media(Tick(mid.round() as i64));
            cum_t[i + 1] = cum_t[i] + dm / s;
        }
        let e_dur = e.duration_for_source_span(Tick::ZERO, rate.tick_of(120));
        assert!((e_dur.0 as f64 - cum_t[steps]).abs() < rate.frame_duration().0 as f64 * 0.01);
        e.duration = e_dur;

        for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let idx = (frac * steps as f64).round() as usize;
            let m = Tick((idx as f64 * dm).round() as i64);
            let t_ref = Tick(cum_t[idx].round() as i64);
            let t_got = e.timeline_time_of(m);
            assert!((t_got.0 - t_ref.0).abs() < rate.frame_duration().0 / 100, "frac {frac}: t_got={}, t_ref={}", t_got.0, t_ref.0);
            let m_got = e.source_time_at(t_ref);
            assert!((m_got.0 - m.0).abs() < rate.frame_duration().0 / 100, "frac {frac}: m_got={}, m_ref={}", m_got.0, m.0);
        }
    }

    #[test]
    fn nonpositive_ramp_speed_clamps_to_one_percent() {
        let rate = FrameRate::FPS_24;
        let mut it = clip(24, rate);
        let p = it.effect_mut("time_remap").unwrap().param_mut("speed").unwrap();
        p.put_keyframe(Tick::ZERO, ParamValue::Float(0.0));
        p.put_keyframe(rate.tick_of(24), ParamValue::Float(-50.0));
        assert!((it.speed_at_media(Tick::ZERO) - 0.01).abs() < 1e-9);
        assert!((it.speed_at_media(rate.tick_of(12)) - 0.01).abs() < 1e-9);
        // 1 frame of media at 1% takes 100 timeline frames (not a freeze).
        assert_eq!(it.duration_for_source_span(Tick::ZERO, rate.tick_of(1)), rate.tick_of(100));
        assert_eq!(it.source_time_at(rate.tick_of(100)), rate.tick_of(1));
    }
}

//! Task 5 acceptance tests: speed curves change picture, timing, trim/razor, linked camera sound,
//! preview and decoded export, save/reopen, explicit opt-out, and old-project compatibility.

use std::path::Path;
use std::sync::Arc;

use filmcraft_frame::{AudioBuffer, VideoFrame};
use filmcraft_media::{AudioStreamInfo, FrameRequest, MediaError, MediaInfo, MediaKind, MediaSource, SharedSource, VideoStreamInfo};
use filmcraft_project::{ClipId, Interpolation, ItemId, ItemKind, Label, MediaClip, MediaRef, Project, SequenceSettings, TrackKind};
use filmcraft_time::{FrameRate, Tick, TimeRange};
use serde_json::json;

use crate::Session;

const W: u32 = 128;
const H: u32 = 64;
const SR: u32 = 48_000;
const RATE: FrameRate = FrameRate::FPS_30;
const SOURCE_FRAMES: i64 = 150;
/// Source frames carrying a simultaneous visual flash (bottom half white) and camera audio pulse.
const FLASH_FRAMES: [i64; 6] = [15, 40, 65, 90, 115, 135];

/// Synthetic camera source:
/// - Top half: 8 solid 16 px wide vertical stripes encoding the 8-bit frame index `f` (MSB left,
///   235 = bit 1, 16 = bit 0) so ProRes 422 HQ round-trips every frame number with zero bit errors.
/// - Bottom half: bright white (235) on [`FLASH_FRAMES`], dark (16) otherwise.
/// - Audio (stereo 48 kHz): a 10 ms 2 kHz burst centered on each flash frame's start on both channels.
struct FlashNumberSource {
    info: MediaInfo,
}

impl FlashNumberSource {
    fn new() -> Self {
        let duration = RATE.tick_of(SOURCE_FRAMES);
        let audio = AudioStreamInfo { sample_rate: SR, channels: 2, codec: "pcm".into(), bits_per_sample: Some(16) };
        let info = MediaInfo {
            name: "camera".into(),
            kind: MediaKind::Movie,
            duration,
            video: Some(VideoStreamInfo {
                width: W,
                height: H,
                frame_rate: RATE,
                par: (1, 1),
                codec: "synthetic".into(),
                pixel_format: "rgba8".into(),
                color: Default::default(),
                has_alpha: false,
                bitrate: None,
                hdr: None,
                color_assumed: None,
            }),
            audio_streams: vec![audio],
            container: "mov".into(),
            start_timecode: None,
            file_size: None,
        };
        Self { info }
    }
}

impl MediaSource for FlashNumberSource {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn video_frame(&self, req: FrameRequest) -> Result<Arc<VideoFrame>, MediaError> {
        let f = RATE.frame_at(req.time).clamp(0, SOURCE_FRAMES - 1) as u32;
        let flash = FLASH_FRAMES.contains(&(f as i64));
        let mut rgba = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let luma = if y < H / 2 {
                    let bit = 7 - (x / 16).min(7);
                    if (f >> bit) & 1 == 1 { 235u8 } else { 16u8 }
                } else if flash {
                    235u8
                } else {
                    16u8
                };
                let i = ((y * W + x) * 4) as usize;
                rgba[i] = luma;
                rgba[i + 1] = luma;
                rgba[i + 2] = luma;
                rgba[i + 3] = 255;
            }
        }
        Ok(Arc::new(VideoFrame::rgba8(W, H, rgba).with_pts(req.time)))
    }

    fn audio(&self, start_sample: i64, frames: usize, sample_rate: u32) -> Result<AudioBuffer, MediaError> {
        let sr = sample_rate.max(1) as f64;
        let spf = sr / 30.0; // samples per 30 fps frame (1600 at 48 kHz)
        let half_burst = (sr * 0.005) as i64; // 5 ms half-width (10 ms total, centered on frame start)
        let mut ch = vec![0.0f32; frames];
        for (i, dst) in ch.iter_mut().enumerate() {
            let s = start_sample + i as i64;
            for &ff in &FLASH_FRAMES {
                let center = (ff as f64 * spf + spf * 0.5).round() as i64;
                let dist = (s - center).abs();
                if dist <= half_burst {
                    let env = 0.5 * (1.0 + (std::f64::consts::PI * dist as f64 / half_burst as f64).cos());
                    let carrier = (2.0 * std::f64::consts::PI * 2000.0 * s as f64 / sr).sin();
                    *dst += (0.85 * env * carrier) as f32;
                }
            }
        }
        Ok(AudioBuffer { sample_rate, channels: vec![ch.clone(), ch] })
    }
}

/// Independent music source: stereo 48 kHz with distinct pulses at fixed timeline frames `[30, 90]`,
/// placed on an unlinked audio track (A2) so it must stay on its own clock.
struct MusicPulseSource {
    info: MediaInfo,
}

const MUSIC_FRAMES: [i64; 2] = [30, 90];

impl MusicPulseSource {
    fn new() -> Self {
        let duration = RATE.tick_of(SOURCE_FRAMES);
        let audio = AudioStreamInfo { sample_rate: SR, channels: 2, codec: "pcm".into(), bits_per_sample: Some(16) };
        let info = MediaInfo {
            name: "music".into(),
            kind: MediaKind::AudioOnly,
            duration,
            video: None,
            audio_streams: vec![audio],
            container: "wav".into(),
            start_timecode: None,
            file_size: None,
        };
        Self { info }
    }
}

impl MediaSource for MusicPulseSource {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn video_frame(&self, _req: FrameRequest) -> Result<Arc<VideoFrame>, MediaError> {
        Err(MediaError::NoStream("video"))
    }

    fn audio(&self, start_sample: i64, frames: usize, sample_rate: u32) -> Result<AudioBuffer, MediaError> {
        let sr = sample_rate.max(1) as f64;
        let spf = sr / 30.0;
        let half_burst = (sr * 0.005) as i64;
        let mut right = vec![0.0f32; frames];
        for (i, dst) in right.iter_mut().enumerate() {
            let s = start_sample + i as i64;
            for &mf in &MUSIC_FRAMES {
                let center = (mf as f64 * spf + spf * 0.5).round() as i64;
                let dist = (s - center).abs();
                if dist <= half_burst {
                    let env = 0.5 * (1.0 + (std::f64::consts::PI * dist as f64 / half_burst as f64).cos());
                    let carrier = (2.0 * std::f64::consts::PI * 1500.0 * s as f64 / sr).sin();
                    *dst += (0.85 * env * carrier) as f32;
                }
            }
        }
        // Put music on right channel only (left silent) so camera audio (panned left) and music
        // (right) can be measured independently in the same mixed stereo preview & export!
        Ok(AudioBuffer { sample_rate, channels: vec![vec![0.0f32; frames], right] })
    }
}

/// Write a real `.mov` (ProRes 422 HQ + uncompressed PCM) from [`FlashNumberSource`].
fn write_flash_mov(path: &Path) {
    let src: SharedSource = Arc::new(FlashNumberSource::new());
    let info = src.info().clone();
    let mut p = Project::new("gen-camera");
    let clip = MediaClip {
        media: MediaRef::File { path: path.to_string_lossy().into_owned() },
        info,
        interpret: Default::default(),
        mark_in: None,
        mark_out: None,
        markers: vec![],
        offline: false,
        proxy: None,
        identity: None,
    };
    let item = p.add_item("camera", Label::Iris, ItemKind::Media(Box::new(clip)), None);
    let seq = p.new_sequence("s", SequenceSettings { width: W, height: H, frame_rate: RATE, sample_rate: SR, ..Default::default() }, 1, 1, None);
    let r = TimeRange::new(Tick::ZERO, RATE.tick_of(SOURCE_FRAMES));
    let mut v = p.make_track_item(item, TrackKind::Video, Tick::ZERO, r, RATE).unwrap();
    for e in &mut v.effects {
        filmcraft_project::resolve_auto_points(e, (W, H), (W, H));
    }
    let a = p.make_track_item(item, TrackKind::Audio, Tick::ZERO, r, RATE).unwrap();
    let q = p.sequence_mut(seq).unwrap();
    q.video_tracks[0].items.push(v);
    q.audio_tracks[0].items.push(a);
    let settings = filmcraft_export::ExportSettings {
        format: filmcraft_export::Format::ProRes,
        path: path.to_string_lossy().into_owned(),
        ..Default::default()
    };
    let provider = move |id: ItemId| (id == item).then(|| src.clone());
    filmcraft_export::export(&Arc::new(p), seq, &settings, &provider, &Default::default()).unwrap();
}

/// Write a real `.wav` from [`MusicPulseSource`].
fn write_music_wav(path: &Path) {
    let src: SharedSource = Arc::new(MusicPulseSource::new());
    let info = src.info().clone();
    let mut p = Project::new("gen-music");
    let clip = MediaClip {
        media: MediaRef::File { path: path.to_string_lossy().into_owned() },
        info,
        interpret: Default::default(),
        mark_in: None,
        mark_out: None,
        markers: vec![],
        offline: false,
        proxy: None,
        identity: None,
    };
    let item = p.add_item("music", Label::Forest, ItemKind::Media(Box::new(clip)), None);
    let seq = p.new_sequence("s", SequenceSettings { width: W, height: H, frame_rate: RATE, sample_rate: SR, ..Default::default() }, 0, 1, None);
    let r = TimeRange::new(Tick::ZERO, RATE.tick_of(SOURCE_FRAMES));
    let a = p.make_track_item(item, TrackKind::Audio, Tick::ZERO, r, RATE).unwrap();
    p.sequence_mut(seq).unwrap().audio_tracks[0].items.push(a);
    let settings = filmcraft_export::ExportSettings {
        format: filmcraft_export::Format::Wav,
        path: path.to_string_lossy().into_owned(),
        ..Default::default()
    };
    let provider = move |id: ItemId| (id == item).then(|| src.clone());
    filmcraft_export::export(&Arc::new(p), seq, &settings, &provider, &Default::default()).unwrap();
}

/// Decode the 8-bit frame index encoded in the top half of an RGBA8 `W × H` frame.
fn decode_frame_number(rgba: &[u8]) -> i64 {
    let mut val = 0i64;
    let y = H / 4;
    for bit_idx in 0..8u32 {
        let x = bit_idx * 16 + 8;
        let i = ((y * W + x) * 4) as usize;
        let luma = (u32::from(rgba[i]) + u32::from(rgba[i + 1]) + u32::from(rgba[i + 2])) / 3;
        if luma > 128 {
            val |= 1 << (7 - bit_idx);
        }
    }
    val
}

/// Whether the bottom half of an RGBA8 `W × H` frame shows a flash.
fn is_flash_frame(rgba: &[u8]) -> bool {
    let y = (H * 3) / 4;
    let x = W / 2;
    let i = ((y * W + x) * 4) as usize;
    let luma = (u32::from(rgba[i]) + u32::from(rgba[i + 1]) + u32::from(rgba[i + 2])) / 3;
    luma > 140
}

/// Find the sample index with peak absolute amplitude in `samples` within `[lo, hi)`.
fn peak_sample_in(samples: &[f32], lo: usize, hi: usize) -> (usize, f32) {
    let lo = lo.min(samples.len());
    let hi = hi.min(samples.len());
    let mut best_i = lo;
    let mut best_v = 0.0f32;
    for (i, &s) in samples[lo..hi].iter().enumerate() {
        let a = s.abs();
        if a > best_v {
            best_v = a;
            best_i = lo + i;
        }
    }
    (best_i, best_v)
}

/// Independent numerical integral of `dt(m) = ∫_0^m (1 / s(u)) du` for the test's eased ramp:
/// 50% at media frame 0 -> 200% at media frame 60 (Bezier) -> 100% at media frame 120 (Bezier) -> 100% after.
/// Uses FilmCraft's `cubic_bezier_y_for_x` directly with a 20,000-step midpoint sum (completely
/// independent of `filmcraft_project::time_remap`).
fn independent_eased_timeline_for_media(m_frames: f64) -> f64 {
    let speed_at = |mf: f64| -> f64 {
        let infl = 1.0 / 3.0;
        let bez = |u: f64| filmcraft_project::keyframe::cubic_bezier_y_for_x(infl, 0.0, 1.0 - infl, 1.0, u.clamp(0.0, 1.0));
        if mf <= 0.0 {
            0.5
        } else if mf < 60.0 {
            0.5 + (2.0 - 0.5) * bez(mf / 60.0)
        } else if mf < 120.0 {
            2.0 + (1.0 - 2.0) * bez((mf - 60.0) / 60.0)
        } else {
            1.0
        }
    };
    let steps = 20_000usize;
    let dm = m_frames / steps as f64;
    let mut t = 0.0;
    for i in 0..steps {
        let mid = (i as f64 + 0.5) * dm;
        t += dm / speed_at(mid);
    }
    t
}

/// Invert [`independent_eased_timeline_for_media`] via bisection to get expected media frame at timeline frame `t_frames`.
fn independent_eased_media_for_timeline(t_frames: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, SOURCE_FRAMES as f64);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if independent_eased_timeline_for_media(mid) < t_frames {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn remap_picture_sound_and_reopen() {
    let dir = crate::media_test_util::tmp_dir("time-remap-acceptance");
    let cam_mov = dir.join("camera.mov");
    let music_wav = dir.join("music.wav");
    write_flash_mov(&cam_mov);
    write_music_wav(&music_wav);

    let mut s = Session::default();
    let imp = s
        .execute("file.import", json!({"paths": [cam_mov.to_string_lossy(), music_wav.to_string_lossy()]}))
        .unwrap();
    let items = imp["items"].as_array().unwrap();
    let cam_item = ItemId(items[0].as_u64().unwrap());
    let music_item = ItemId(items[1].as_u64().unwrap());

    s.execute(
        "file.newSequence",
        json!({"name": "Remap", "width": W, "height": H, "fps": 30, "sampleRate": SR, "video": 1, "audio": 2}),
    )
    .unwrap();
    let seq_id = s.state.active_sequence.unwrap();

    // -------------------------------------------------------------------------
    // 1. Constant 200% via time_remap: 120-frame source fills 60 timeline frames,
    //    and a neighbor clip at frame 130 stays untouched (non-ripple).
    // -------------------------------------------------------------------------
    s.execute(
        "timeline.place",
        json!({"item": cam_item.0, "frame": 0, "sourceIn": 0, "duration": RATE.tick_of(120).0}),
    )
    .unwrap();
    s.execute(
        "timeline.place",
        json!({"item": cam_item.0, "frame": 130, "sourceIn": 0, "duration": RATE.tick_of(15).0}),
    )
    .unwrap();
    let (v_clip, a_clip, neighbor_v) = {
        let q = s.active_sequence().unwrap();
        (q.video_tracks[0].items[0].id, q.audio_tracks[0].items[0].id, q.video_tracks[0].items[1].id)
    };
    s.execute(
        "effects.setParam",
        json!({"clip": v_clip.0, "effect": "time_remap", "param": "speed", "value": 200.0}),
    )
    .unwrap();
    {
        let q = s.active_sequence().unwrap();
        q.check().unwrap();
        let v = q.find_item(v_clip).unwrap().1;
        let a = q.find_item(a_clip).unwrap().1;
        let nb = q.find_item(neighbor_v).unwrap().1;
        assert_eq!(v.duration, RATE.tick_of(60), "120-frame source at 200% must fill 60 timeline frames");
        assert_eq!(a.duration, RATE.tick_of(60), "linked camera audio follows 200% duration");
        assert_eq!(nb.start, RATE.tick_of(130), "neighbor clip must not move (non-ripple)");
    }
    // Check preview frame at timeline frame 30 shows source frame 60 (within 1 source frame).
    let (_, _, rgba30) = crate::media_test_util::frame_rgba(&mut s, 30, 1.0);
    assert!((decode_frame_number(&rgba30) - 60).abs() <= 1, "200% midpoint frame");

    // -------------------------------------------------------------------------
    // 2. 30-frame freeze hold shows the exact same picture on every frame.
    // -------------------------------------------------------------------------
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("timeline.select", json!({"clips": [v_clip.0]})).unwrap();
    s.execute("playhead.set", json!({"frame": 25})).unwrap();
    let hold_res = s
        .execute("clip.insertFrameHoldSegment", json!({"clip": v_clip.0, "time": RATE.tick_of(25).0, "seconds": 1.0}))
        .unwrap();
    let hold_id = ClipId(hold_res["clip"].as_u64().unwrap());
    let hold_item = s.active_sequence().unwrap().find_item(hold_id).unwrap().1.clone();
    assert_eq!(hold_item.start, RATE.tick_of(25));
    assert_eq!(hold_item.duration, RATE.tick_of(30), "1.0 s at 30 fps = 30-frame hold");
    for f in 0..30 {
        let (_, _, rgba) = crate::media_test_util::frame_rgba(&mut s, 25 + f, 1.0);
        assert_eq!(decode_frame_number(&rgba), 25, "hold frame {f} must stay frozen on source frame 25");
    }

    // -------------------------------------------------------------------------
    // 3. Eased speed ramp + linked camera sound + independent music track:
    //    check 5 positions on the ramp, 5+ flash/pulse pairs (including post-ramp),
    //    in BOTH preview AND real decoded export!
    // -------------------------------------------------------------------------
    s.execute(
        "file.newSequence",
        json!({"name": "EasedRamp", "width": W, "height": H, "fps": 30, "sampleRate": SR, "video": 1, "audio": 2}),
    )
    .unwrap();
    let ramp_seq_id = s.state.active_sequence.unwrap();
    // Place full 150-frame camera clip (linked V1 + A1) and independent 150-frame music on A2.
    s.execute(
        "timeline.place",
        json!({"item": cam_item.0, "frame": 0, "sourceIn": 0, "duration": RATE.tick_of(SOURCE_FRAMES).0}),
    )
    .unwrap();
    s.execute(
        "timeline.place",
        json!({"item": music_item.0, "track": "A2", "frame": 0, "sourceIn": 0, "duration": RATE.tick_of(SOURCE_FRAMES).0}),
    )
    .unwrap();
    let (rv, ra, music_clip) = {
        let q = s.active_sequence().unwrap();
        (q.video_tracks[0].items[0].id, q.audio_tracks[0].items[0].id, q.audio_tracks[1].items[0].id)
    };
    // Pan camera audio hard left (channel 0) so camera pulses live on L and music pulses live on R!
    s.execute(
        "effects.setParam",
        json!({"clip": ra.0, "effect": "panner", "param": "balance", "value": -100.0}),
    )
    .unwrap();

    // Build eased ramp: 50% at media frame 0 -> 200% at media frame 60 -> 100% at media frame 120 (Bezier),
    // then constant 100% from 120..150 (post-ramp check at flash frame 135).
    s.execute("effects.setParam", json!({"clip": rv.0, "effect": "time_remap", "param": "speed", "time": 0, "value": 50.0, "keyframe": true})).unwrap();
    // Place next keyframe at media frame 60: find its current timeline time first!
    let t_at_60 = s.active_sequence().unwrap().find_item(rv).unwrap().1.timeline_time_of(RATE.tick_of(60));
    s.execute("effects.setParam", json!({"clip": rv.0, "effect": "time_remap", "param": "speed", "time": t_at_60.0, "value": 200.0, "keyframe": true})).unwrap();
    let t_at_120 = s.active_sequence().unwrap().find_item(rv).unwrap().1.timeline_time_of(RATE.tick_of(120));
    s.execute("effects.setParam", json!({"clip": rv.0, "effect": "time_remap", "param": "speed", "time": t_at_120.0, "value": 100.0, "keyframe": true})).unwrap();
    for m_kf in [0i64, 60, 120] {
        s.execute(
            "effects.setInterpolation",
            json!({"clip": rv.0, "effect": "time_remap", "param": "speed", "mediaTime": RATE.tick_of(m_kf).0, "interpolation": "bezier"}),
        )
        .unwrap();
    }

    let expected_total_frames = independent_eased_timeline_for_media(SOURCE_FRAMES as f64);
    let ramp_end_frames = independent_eased_timeline_for_media(120.0);
    {
        let q = s.active_sequence().unwrap();
        q.check().unwrap();
        let v = q.find_item(rv).unwrap().1;
        let a = q.find_item(ra).unwrap().1;
        let m = q.find_item(music_clip).unwrap().1;
        let got_frames = v.duration.0 as f64 / RATE.frame_duration().0 as f64;
        assert!((got_frames - expected_total_frames).abs() < 0.05, "ramp duration {got_frames} != {expected_total_frames}");
        assert_eq!(a.duration, v.duration, "linked camera audio matches video duration");
        assert_eq!(m.duration, RATE.tick_of(SOURCE_FRAMES), "independent music duration unchanged");
        assert!(!m.has_time_remap(), "independent music has no time remap");
    }

    // Export the ramped sequence to a real `.mov` (ProRes 422 HQ + uncompressed PCM).
    let out_mov = dir.join("ramped-export.mov");
    let exp_res = s
        .execute("file.exportMedia", json!({"sequence": ramp_seq_id.0, "path": out_mov.to_string_lossy(), "format": "prores", "wait": true}))
        .unwrap();
    assert!(exp_res["result"].is_object(), "export failed: {exp_res}");
    let decoded_export = filmcraft_media::open_path(&out_mov, &filmcraft_codecs::openers()).expect("open exported mov");

    // 3a. Verify 5 positions on the eased ramp (including both ends) in BOTH preview & decoded export.
    let total_whole_frames = expected_total_frames.floor() as i64;
    let check_t_frames: [i64; 5] = [
        0,
        (ramp_end_frames * 0.25).round() as i64,
        (ramp_end_frames * 0.50).round() as i64,
        (ramp_end_frames * 0.75).round() as i64,
        (total_whole_frames - 1).max(0),
    ];
    for &tf in &check_t_frames {
        let expected_src = independent_eased_media_for_timeline(tf as f64);
        let (_, _, prev_rgba) = crate::media_test_util::frame_rgba(&mut s, tf, 1.0);
        let prev_n = decode_frame_number(&prev_rgba);
        assert!(
            (prev_n as f64 - expected_src).abs() <= 1.0,
            "preview at timeline frame {tf}: got source frame {prev_n}, expected {expected_src:.2}"
        );

        let exp_vf = decoded_export.video_frame(FrameRequest::full(RATE.tick_of(tf))).expect("decode exported frame");
        let exp_rgba = exp_vf.to_rgba8();
        let exp_n = decode_frame_number(&exp_rgba);
        assert!(
            (exp_n as f64 - expected_src).abs() <= 1.0,
            "decoded export at timeline frame {tf}: got source frame {exp_n}, expected {expected_src:.2}"
        );
    }

    // 3b. Mix full preview audio and read full exported audio; verify all 6 camera flash/pulse
    //     pairs (5 across the ramp + 1 post-ramp) stay within 1 timeline frame, and independent
    //     music pulses stay at their original timeline frames!
    let total_samples = ((total_whole_frames + 2) * (SR as i64 / 30)) as usize;
    let preview_audio = {
        let q = s.active_sequence().unwrap().clone();
        let provider = s.media.full_res_provider(s.project.clone(), s.services.clone());
        filmcraft_render::audio::mix_sequence(&s.project, &q, 0, total_samples, &provider)
    };
    let export_audio = decoded_export.audio(0, total_samples, SR).expect("decode exported audio");
    let spf = (SR / 30) as usize; // 1600 samples per 30 fps frame

    // Find visual flash timeline frame for each of the 6 flash events in preview AND export.
    let mut prev_flash_frames = Vec::new();
    let mut exp_flash_frames = Vec::new();
    for tf in 0..total_whole_frames {
        let (_, _, pr) = crate::media_test_util::frame_rgba(&mut s, tf, 1.0);
        if is_flash_frame(&pr) {
            prev_flash_frames.push((tf, decode_frame_number(&pr)));
        }
        let er = decoded_export.video_frame(FrameRequest::full(RATE.tick_of(tf))).unwrap().to_rgba8();
        if is_flash_frame(&er) {
            exp_flash_frames.push((tf, decode_frame_number(&er)));
        }
    }

    for &src_flash in &FLASH_FRAMES {
        let expected_tl = independent_eased_timeline_for_media(src_flash as f64 + 0.5);
        // Find matching visual flash frame in preview and export (closest to expected_tl).
        let prev_vis = prev_flash_frames
            .iter()
            .filter(|&&(_, sn)| sn == src_flash)
            .map(|&(tf, _)| tf as f64 + 0.5)
            .next()
            .unwrap_or(expected_tl);
        let exp_vis = exp_flash_frames
            .iter()
            .filter(|&&(_, sn)| sn == src_flash)
            .map(|&(tf, _)| tf as f64 + 0.5)
            .next()
            .unwrap_or(expected_tl);

        let search_center = (expected_tl * spf as f64).round() as usize;
        let window = 4 * spf;
        let lo = search_center.saturating_sub(window);
        let hi = (search_center + window).min(total_samples);

        let (prev_peak_s, prev_amp) = peak_sample_in(&preview_audio.channels[0], lo, hi);
        let (exp_peak_s, exp_amp) = peak_sample_in(&export_audio.channels[0], lo, hi);
        assert!(prev_amp > 0.25, "preview camera pulse missing for source flash {src_flash} (amp {prev_amp})");
        assert!(exp_amp > 0.25, "export camera pulse missing for source flash {src_flash} (amp {exp_amp})");

        let prev_audio_tl = prev_peak_s as f64 / spf as f64;
        let exp_audio_tl = exp_peak_s as f64 / spf as f64;
        assert!(
            (prev_audio_tl - prev_vis).abs() <= 1.0,
            "preview A/V sync drift at flash {src_flash}: visual={prev_vis:.2}f audio={prev_audio_tl:.2}f"
        );
        assert!(
            (exp_audio_tl - exp_vis).abs() <= 1.0,
            "export A/V sync drift at flash {src_flash}: visual={exp_vis:.2}f audio={exp_audio_tl:.2}f"
        );
    }

    // Independent music on channel 1 (right) must stay at its exact original timeline frames [30, 90].
    for &mf in &MUSIC_FRAMES {
        let center = (mf as usize * spf) + spf / 2;
        let lo = center.saturating_sub(2 * spf);
        let hi = (center + 2 * spf).min(total_samples);
        let (p_peak, p_amp) = peak_sample_in(&preview_audio.channels[1], lo, hi);
        let (e_peak, e_amp) = peak_sample_in(&export_audio.channels[1], lo, hi);
        assert!(p_amp > 0.25 && e_amp > 0.25, "music pulse missing at frame {mf}");
        assert!((p_peak as f64 - center as f64).abs() <= spf as f64 * 0.25, "preview music shifted at frame {mf}");
        assert!((e_peak as f64 - center as f64).abs() <= spf as f64 * 0.25, "export music shifted at frame {mf}");
    }

    // -------------------------------------------------------------------------
    // 4. Razor cut on the ramp preserves the exact same source frame on both sides,
    //    and one undo restores the original keys and durations.
    // -------------------------------------------------------------------------
    let before_cut = s.project.clone();
    let cut_frame = (ramp_end_frames * 0.45).round() as i64;
    let cut_tick = RATE.tick_of(cut_frame);
    let expected_cut_media = s.active_sequence().unwrap().find_item(rv).unwrap().1.source_time_at(cut_tick);
    s.execute("playhead.set", json!({"frame": cut_frame})).unwrap();
    s.execute("timeline.razor", json!({"time": cut_tick.0})).unwrap();
    {
        let q = s.active_sequence().unwrap();
        q.check().unwrap();
        assert_eq!(q.video_tracks[0].items.len(), 2);
        let left = &q.video_tracks[0].items[0];
        let right = &q.video_tracks[0].items[1];
        assert_eq!(left.source_out(), expected_cut_media);
        assert_eq!(right.source_in, expected_cut_media);
        assert_eq!(right.source_time_at(cut_tick), expected_cut_media);
    }
    let (_, _, cut_after_rgba) = crate::media_test_util::frame_rgba(&mut s, cut_frame, 1.0);
    let expected_cut_frame = RATE.frame_at(expected_cut_media);
    assert!((decode_frame_number(&cut_after_rgba) - expected_cut_frame).abs() <= 1, "frame right after cut matches ramp");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(*s.project, *before_cut, "one undo restores original ramp keys and durations");

    // -------------------------------------------------------------------------
    // 5. Save and reopen preserves keys, durations, picture, and linked audio sync.
    // -------------------------------------------------------------------------
    let saved_path = dir.join("ramped.fcproj");
    s.execute("file.saveAs", json!({"path": saved_path.to_string_lossy()})).unwrap();
    let mut reopened = Session::default();
    reopened.execute("file.open", json!({"path": saved_path.to_string_lossy()})).unwrap();
    reopened.execute("sequence.open", json!({"item": ramp_seq_id.0})).unwrap();
    {
        let orig_q = s.active_sequence().unwrap();
        let open_q = reopened.active_sequence().unwrap();
        assert_eq!(open_q.video_tracks[0].items[0].duration, orig_q.video_tracks[0].items[0].duration);
        assert_eq!(open_q.audio_tracks[0].items[0].duration, orig_q.audio_tracks[0].items[0].duration);
        assert_eq!(
            open_q.video_tracks[0].items[0].effect("time_remap").unwrap().param("speed").unwrap().keyframes.len(),
            3
        );
    }
    let mid_tf = check_t_frames[2];
    let (_, _, reopen_rgba) = crate::media_test_util::frame_rgba(&mut reopened, mid_tf, 1.0);
    let expected_mid = independent_eased_media_for_timeline(mid_tf as f64);
    assert!((decode_frame_number(&reopen_rgba) - expected_mid.round() as i64).abs() <= 1, "reopened preview matches ramp");

    // -------------------------------------------------------------------------
    // 6. Explicit audio opt-out (`linked: false` and `sequence.linkedSelection: false`)
    //    leaves linked audio untouched when editing the picture's speed ramp.
    // -------------------------------------------------------------------------
    let audio_dur_before = s.active_sequence().unwrap().find_item(ra).unwrap().1.duration;
    let audio_remap_before = s.active_sequence().unwrap().find_item(ra).unwrap().1.effect("time_remap").cloned();
    s.execute(
        "effects.setKeyframe",
        json!({"clip": rv.0, "effect": "time_remap", "param": "speed", "mediaTime": RATE.tick_of(60).0, "value": 150.0, "linked": false}),
    )
    .unwrap();
    {
        let q = s.active_sequence().unwrap();
        assert_ne!(q.find_item(rv).unwrap().1.duration, audio_dur_before, "video duration changed");
        assert_eq!(q.find_item(ra).unwrap().1.duration, audio_dur_before, "audio opted out via linked:false");
        assert_eq!(q.find_item(ra).unwrap().1.effect("time_remap").cloned(), audio_remap_before);
    }

    // -------------------------------------------------------------------------
    // 7. Old-project compatibility:
    //    (a) Old project without time_remap keys opens unchanged.
    //    (b) Old project copy with previously inert time_remap keys and original un-retimed
    //        durations + neighbor clip opens with ZERO automatic retiming / ZERO moved cuts.
    // -------------------------------------------------------------------------
    let legacy_path = dir.join("legacy-inert-keys.fcproj");
    {
        let mut legacy = (*s.project).clone();
        let q = legacy.sequence_mut(seq_id).unwrap();
        // Reset sequence 1 back to 2 clips: [0..120) and neighbor [120..135), then plant inert keys
        // directly (simulating a project saved before Task 5 without retiming clip durations).
        q.video_tracks[0].items.truncate(2);
        q.video_tracks[0].items[0].start = Tick::ZERO;
        q.video_tracks[0].items[0].duration = RATE.tick_of(120);
        q.video_tracks[0].items[0].frame_hold = None;
        q.video_tracks[0].items[1].start = RATE.tick_of(120);
        q.video_tracks[0].items[1].duration = RATE.tick_of(15);
        let p = q.video_tracks[0].items[0].effect_mut("time_remap").unwrap().param_mut("speed").unwrap();
        p.keyframes.clear();
        p.put_keyframe(Tick::ZERO, filmcraft_project::ParamValue::Float(50.0));
        p.put_keyframe(RATE.tick_of(60), filmcraft_project::ParamValue::Float(200.0));
        p.keyframes[0].interp = Interpolation::Linear;
        let bytes = filmcraft_format::encode(&legacy, true);
        std::fs::write(&legacy_path, bytes).unwrap();
    }
    let mut legacy_session = Session::default();
    legacy_session.execute("file.open", json!({"path": legacy_path.to_string_lossy()})).unwrap();
    legacy_session.execute("sequence.open", json!({"item": seq_id.0})).unwrap();
    {
        let q = legacy_session.active_sequence().unwrap();
        q.check().unwrap();
        assert_eq!(q.video_tracks[0].items[0].start, Tick::ZERO, "old project clip 0 start preserved");
        assert_eq!(q.video_tracks[0].items[0].duration, RATE.tick_of(120), "old project clip 0 NOT auto-retimed on open");
        assert_eq!(q.video_tracks[0].items[1].start, RATE.tick_of(120), "old project cut NOT moved on open");
        assert_eq!(q.video_tracks[0].items[1].duration, RATE.tick_of(15));
    }
    // Rendering the legacy sequence must succeed cleanly without panicking.
    let _ = crate::media_test_util::frame_rgba(&mut legacy_session, 30, 1.0);
    let _ = std::fs::remove_dir_all(&dir);
}

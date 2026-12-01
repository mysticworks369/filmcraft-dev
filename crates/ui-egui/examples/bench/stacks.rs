//! Opt-in 30 fps portrait playback baseline with cold source and monitor caches.
//! Example: cargo xtask bench --sections playback --only gopro-stack2-live --repeat 3 --hw auto
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use filmcraft_engine::Session;
use filmcraft_project::ItemId;
use filmcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use crate::{Opts, fixtures, playback, sections};

fn session(paths: &[PathBuf]) -> (Session, ItemId) {
    let mut s = Session::default();
    let mut layers = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let item = playback::import(&mut s, path);
        let clip = s.project.item(item).and_then(|it| it.as_media()).expect("imported media");
        let video = clip.info.video.as_ref().expect("fixture video stream");
        assert_eq!((video.width, video.height, video.frame_rate), (5312, 2988, FrameRate::FPS_30));
        assert_eq!(video.codec, "HEVC");
        assert!(clip.info.duration >= FrameRate::FPS_30.tick_of(240) && clip.proxy.is_none());
        // The base fills the portrait canvas. Translucent upper layers expose every lower layer.
        let opacity = if index == 0 { 100.0 } else { 45.0 };
        layers.push((item, 65.0, Some((540.0, 960.0)), 0.0, opacity));
    }
    let seq = playback::build_sequence_fx(&mut s, (1080, 1920), FrameRate::FPS_30, &layers, &[], 8.0);
    s.media.clear();
    assert!(!s.media.use_proxies());
    (s, seq)
}

/// Prove each track affects visible pixels, in a session that is dropped before timing.
fn verify_contributions(paths: &[PathBuf]) {
    let (mut s, seq) = session(paths);
    s.set_playhead(FrameRate::FPS_30.tick_of(15));
    let reference = s.render_program(0.25).expect("reference frame").over_black_rgba8();
    for index in 0..paths.len() {
        let toggle = |s: &mut Session, enabled| {
            s.edit("benchmark visibility", |project, _| {
                project.sequence_mut(seq).expect("sequence").video_tracks[index].enabled = enabled;
                Ok(())
            })
            .expect("toggle track");
        };
        toggle(&mut s, false);
        let without = s.render_program(0.25).expect("reference without track").over_black_rgba8();
        assert!(without != reference, "track {} contributes no visible pixels", index + 1);
        toggle(&mut s, true);
    }
}

fn signature(path: &Path) -> String {
    let output = Command::new("git").args(["hash-object", "--no-filters"]).arg(path).output().expect("hash fixture");
    assert!(output.status.success(), "cannot fingerprint {}", path.display());
    String::from_utf8(output.stdout).expect("git object id").trim().to_owned()
}

fn measure_run(paths: &[PathBuf], hashes: &[String], scenario: &str, res: &str, scale: f32, draft: bool, rep: usize) -> Value {
    let mut display = playback::Display::new(true);
    assert!(display.gpu_available(), "hardware baseline requires a GPU");
    let (s, seq) = session(paths);
    let mut bench = sections::new_bench(&s, 8.0);
    bench.draft = draft;
    let before = filmcraft_codecs::hw::hw_stats();
    assert_eq!(s.media.open_sources(), 0, "source cache must start cold");
    assert_eq!(bench.server.cache_entries(), (0, 0, 0, 0), "monitor cache must start cold");
    let r = bench.play(&s, seq, &mut display, scale, Tick::ZERO, &format!("{scenario} {res} #{rep}"));
    let after = filmcraft_codecs::hw::hw_stats();
    let tracks = &s.project.sequence(seq).expect("sequence").video_tracks;
    assert!(tracks.iter().all(|track| s.media.offline_status(track.items[0].item).is_none()), "a layer rendered offline");
    let frames = after.frames - before.frames;
    assert!(frames > 0 && after.sessions - before.sessions >= paths.len() as u64, "expected hardware decoding on every source");
    assert_eq!((after.fallbacks - before.fallbacks, after.declined - before.declined, r.preview_jobs), (0, 0, 0));
    assert_eq!(r.exact_slots.len(), 240, "incomplete timeline");
    let shown = r.exact_slots.iter().filter(|seen| **seen).count();
    let dropped = r.exact_slots.len() - shown;
    let longest_miss = r.exact_slots.split(|seen| *seen).map(|run| run.len()).max().unwrap_or(0);
    let mut row = playback::to_json(&r, scenario, res, "gpu");
    let extra = json!({
        "layers": paths.len(), "sequence_size": [1080,1920], "sequence_fps": 30, "workers": bench.server.workers(), "draft": draft,
        "refresh_hz": bench.refresh_hz, "fixture_git_blobs": hashes, "slots": r.exact_slots.len(),
        "shown": shown, "dropped": dropped, "longest_miss": longest_miss, "drop_pct": 100.0 * dropped as f64 / r.exact_slots.len() as f64,
        "first_motion_ms": r.first_motion_ms, "source_p95_ms": playback::pct(&r.src_wall, 0.95),
        "decoder_ms_per_sample": r.gop.decode_ms_per_sample(), "decode_ms": r.src_wall.iter().sum::<f64>() / r.src_wall.len().max(1) as f64, "ui_p95_ms": playback::pct(&r.present, 0.95),
        "uploaded_mb_per_shown": (shown > 0).then(|| r.uploaded_mb / shown as f64), "cache_bytes_after": filmcraft_codecs::cached_bytes(),
        "backend": filmcraft_codecs::hw::hw_backend(), "hw_frames": frames, "hw_sessions": after.sessions - before.sessions,
        "hw_fallbacks": after.fallbacks - before.fallbacks, "hw_declined": after.declined - before.declined,
        "seeks": r.gop.seeks, "skipped": r.gop.skipped, "draft_frames": r.gop.draft, "load": r.load
    });
    if let (Value::Object(row), Value::Object(extra)) = (&mut row, extra) {
        row.extend(extra);
    }
    eprintln!("{scenario} {res} #{rep}: {shown}/240 on time, {dropped} dropped");
    // FrameServer cancels workers on drop. Wait for their source pool to be released
    // before taking process-wide decoder counters in the next run.
    let pool = Arc::downgrade(&s.media);
    drop(bench);
    drop(s);
    let deadline = Instant::now() + Duration::from_secs(15);
    while pool.strong_count() > 0 {
        assert!(Instant::now() < deadline, "previous playback workers did not stop");
        std::thread::sleep(Duration::from_millis(10));
    }
    row
}

pub(super) fn measure(opts: &Opts, filter: &str) -> Vec<Value> {
    let mut rows = Vec::new();
    assert!(opts.gpu && opts.hw == "auto" && !opts.quick, "live stacks require GPU, --hw auto and the eight-second run");
    for count in 2..=4 {
        let scenario = format!("gopro-stack{count}-live");
        if !scenario.contains(filter) {
            continue;
        }
        let paths: Vec<_> = (0..count).map(|i| fixtures::fixture(&format!("stack53-v1-{i}.mp4")).expect("missing 5.3K fixture")).collect();
        let hashes: Vec<_> = paths.iter().map(|p| signature(p)).collect();
        verify_contributions(&paths);
        for (res, scale, draft) in [("full", 1.0, false), ("half", 0.5, false), ("quarter", 0.25, false), ("half draft", 0.5, true)] {
            for rep in 1..=opts.repeat {
                rows.push(measure_run(&paths, &hashes, &scenario, res, scale, draft, rep));
            }
        }
    }
    assert!(!rows.is_empty(), "no 5.3K playback cases matched {filter}");
    rows
}

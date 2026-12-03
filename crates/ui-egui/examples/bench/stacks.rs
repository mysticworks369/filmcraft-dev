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
    bench.attach_display(&display);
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
    finish_run(bench, s);
    row
}

fn finish_run(bench: playback::Bench, s: Session) {
    let pool = Arc::downgrade(&s.media);
    drop(bench);
    drop(s);
    let deadline = Instant::now() + Duration::from_secs(15);
    while pool.strong_count() > 0 {
        assert!(Instant::now() < deadline, "previous playback workers did not stop");
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub(super) fn measure(opts: &Opts, filter: &str) -> Vec<Value> {
    let mut rows = Vec::new();
    assert!(opts.gpu && opts.hw == "auto" && !opts.quick, "live stacks require GPU, --hw auto and the eight-second run");
    for count in 2..=4 {
        let scenario = format!("gopro-stack{count}-live");
        if !scenario.contains(filter) {
            continue;
        }
        let (paths, hashes) = checked_fixtures(count);
        for (res, scale, draft) in [("full", 1.0, false), ("half", 0.5, false), ("quarter", 0.25, false), ("half draft", 0.5, true)] {
            for rep in 1..=opts.repeat {
                rows.push(measure_run(&paths, &hashes, &scenario, res, scale, draft, rep));
            }
        }
    }
    assert!(!rows.is_empty(), "no 5.3K playback cases matched {filter}");
    rows
}

fn checked_fixtures(count: usize) -> (Vec<PathBuf>, Vec<String>) {
    let paths: Vec<_> = (0..count).map(|i| fixtures::fixture(&format!("stack53-v1-{i}.mp4")).expect("missing 5.3K fixture")).collect();
    let hashes = paths.iter().map(|p| signature(p)).collect();
    verify_contributions(&paths);
    (paths, hashes)
}

pub(super) fn measure_scrub(opts: &Opts, filter: &str) -> Vec<Value> {
    assert!(opts.gpu && opts.hw == "auto" && !opts.quick && opts.repeat > 0, "live scrub requires GPU, hardware and full-length sources");
    #[cfg(feature = "reverse-trace")]
    if matches!(filter, "gopro-stack2-reverse-trace" | "gopro-stack2-predecode") {
        return varied_releases(opts.repeat, filter);
    }
    #[cfg(feature = "layer-probe")]
    if matches!(filter, "gopro-stack2-varied-release" | "gopro-stack2-monitor-selection") {
        return varied_releases(opts.repeat, filter);
    }
    let mut rows = Vec::new();
    for layers in 2..=4 {
        let scenario = format!("gopro-stack{layers}-scrub");
        if scenario.contains(filter) {
            let (paths, hashes) = checked_fixtures(layers);
            for rep in 1..=opts.repeat {
                rows.push(scrub_run(&paths, &hashes, &scenario, rep));
            }
        }
    }
    assert!(!rows.is_empty(), "no live scrub cases matched {filter}");
    rows
}

fn scrub_run(paths: &[PathBuf], hashes: &[String], scenario: &str, repetition: usize) -> Value {
    // The second phase revisits the last released frame after a real upper-track move.
    // Every sampled frame still contains every source after that two-frame shift.
    let original_jumps = [63, 156, 27, 208, 68, 46, 183, 114, 224, 35, 92, 174];
    let edited_jumps = [87, 212, 44, 178, 32, 126, 204, 56, 166, 98, 222, 77];
    let drags = [(34, 57), (185, 162), (95, 118), (110, 87)];
    let resume_frame = drags.last().expect("last drag").1;
    let (mut s, seq) = session(paths);
    let bench = sections::new_bench(&s, 1.0);
    let mut display = playback::Display::new(true);
    assert!(display.gpu_available(), "live scrub requires GPU composition");
    bench.attach_display(&display);
    assert_eq!(s.media.open_sources(), 0);
    assert_eq!(bench.server.cache_entries(), (0, 0, 0, 0));
    let hw0 = filmcraft_codecs::hw::hw_stats();
    let load = playback::load_avg();
    let mut phases = Vec::new();
    let mut seeks = Vec::new();
    let mut releases = Vec::new();
    let mut steps = 0;
    let mut moving = 0;
    let mut timeouts = 0;
    let mut decoded = 0;
    for (phase, jumps) in [("original", original_jumps), ("after_move", edited_jumps)] {
        if phase == "after_move" {
            let track = &s.project.sequence(seq).expect("sequence").video_tracks[1];
            let clip = track.items[0].id;
            let start = FrameRate::FPS_30.tick_of(2);
            let revision = s.revision;
            s.execute("timeline.move", json!({"moves":[{"clip":clip.0,"track":track.id.0,"time":start.0}],"linked":false})).expect("move upper clip");
            assert!(s.revision > revision);
            assert_eq!(s.project.sequence(seq).expect("sequence").video_tracks[1].items[0].start, start);
        }
        let r = bench.scrub_path(&s, seq, &mut display, 0.5, playback::ScrubPath { jumps: &jumps, drags: &drags, timeout: Duration::from_secs(8) });
        assert_eq!((r.seek_samples.len(), r.release_samples.len(), r.drag_steps), (12, 4, 96));
        let records = bench.server.take_records();
        assert!(records.iter().all(|j| !j.preview));
        let completed: Vec<_> = records.iter().filter(|j| !j.cancelled && j.key.revision == s.revision).collect();
        let source: Vec<_> = completed.iter().map(|j| playback::ms(j.source_wall)).collect();
        let service: Vec<_> = completed.iter().map(|j| playback::ms(j.finished - j.started)).collect();
        let queued: Vec<_> = completed.iter().map(|j| playback::ms(j.started - j.queued)).collect();
        let resume = bench.play(&s, seq, &mut display, 0.5, FrameRate::FPS_30.tick_of(resume_frame), phase);
        assert_eq!(resume.preview_jobs, 0);
        // Process-wide worker time accumulated during each click-to-picture interval.
        // Concurrent decoder calls can sum to more than the displayed latency.
        let seek_work: Vec<_> = r
            .seek_work
            .iter()
            .map(|g| {
                json!({
                    "lookup_lock_ns": g.lookup_lock_ns, "decode_ns": g.decode_ns,
                    "samples": g.decoded, "cache_hits": g.hits, "cache_misses": g.misses, "decoder_restarts": g.seeks
                })
            })
            .collect();
        #[cfg(feature = "layer-probe")]
        let layer_spans: Vec<_> = jumps
            .iter()
            .map(|&f| {
                completed.iter().find(|r| r.key.frame == f).map(|r| {
                    r.layer_spans
                        .iter()
                        .flatten()
                        .map(|(id, start, end)| json!({"item":id.0,"start_ms":playback::ms(*start),"end_ms":playback::ms(*end)}))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        phases.push(json!({
            "seek_work":seek_work, "seek_pixel_hashes":r.seek_pixel_hashes,
            "phase":phase, "revision":s.revision, "seek_frames":jumps, "seek_ms":r.seek_samples, "drags":drags,
            "release_ms":r.release_samples, "distinct_frames_per_drag":r.distinct_per_drag, "drag_steps":r.drag_steps,
            "resume_frame":resume_frame,"resume_first_motion_ms":resume.first_motion_ms,"resume_preroll_ms":resume.preroll_ms,
            "completed_scrub_jobs":completed.len(), "cancelled_scrub_jobs":records.iter().filter(|j| j.cancelled).count(),
            "present_p95_ms":playback::pct(&r.present_ms,0.95), "source_p95_ms":playback::pct(&source,0.95), "service_p95_ms":playback::pct(&service,0.95), "queue_p95_ms":playback::pct(&queued,0.95),
            "decoded":r.gop.decoded, "decoder_ms_per_sample":r.gop.decode_ms_per_sample(), "gop_seeks":r.gop.seeks
        }));
        #[cfg(feature = "layer-probe")]
        if let Some(phase) = phases.last_mut() {
            phase["release_pixel_hashes"] = json!(r.release_hashes);
            phase["resume_exact_slots"] = json!(resume.exact_slots);
            phase["resume_batches"] = json!([resume.playback_batches, resume.overlapping_batches]);
            phase["seek_layer_spans"] = json!(layer_spans);
            let mut superseded = Vec::new();
            for drag in &r.drag_requests {
                for steps in drag.windows(2) {
                    let (frame, requested) = steps[0];
                    let next = steps[1].1;
                    if let Some(job) = records.iter().find(|j| j.key.revision == s.revision && j.key.frame == frame && j.queued >= requested && j.queued < next)
                    {
                        let late = job.finished.saturating_duration_since(next.max(job.started));
                        let source_tail = job.layer_batch_start.map(|start| {
                            job.layer_spans
                                .iter()
                                .flatten()
                                .map(|(_, a, b)| playback::ms((start + *b).saturating_duration_since(next.max(start + *a))))
                                .collect::<Vec<_>>()
                        });
                        superseded.push(json!({"frame":frame,"cancelled":job.cancelled,"worker_ms_after_next_request":playback::ms(late),"source_ms_after_next_request":source_tail}));
                    }
                }
            }
            phase["superseded_drag_jobs"] = json!(superseded);
        }
        seeks.extend(r.seek_ms);
        releases.extend(r.settle_ms);
        timeouts += r.timeouts;
        decoded += r.gop.decoded;
        moving += r.distinct_per_drag.iter().sum::<usize>();
        steps += r.drag_steps;
    }
    let after = filmcraft_codecs::hw::hw_stats();
    let sessions = after.sessions - hw0.sessions;
    let frames = after.frames - hw0.frames;
    assert!(frames > 0 && sessions >= paths.len() as u64);
    assert_eq!((after.declined - hw0.declined, after.fallbacks - hw0.fallbacks), (0, 0));
    assert!(s.project.sequence(seq).expect("sequence").video_tracks.iter().all(|t| s.media.offline_status(t.items[0].item).is_none()));
    let row = json!({
        "scenario":scenario, "layers":paths.len(), "rep":repetition, "resolution":"half", "draft":false, "fixture_git_blobs":hashes,
        "refresh_hz":bench.refresh_hz, "workers":bench.server.workers(), "decoded_per_seek":decoded as f64 / 32.0, "backend":filmcraft_codecs::hw::hw_backend(), "hw_frames":frames, "hw_sessions":sessions,
        "hw_fallbacks":after.fallbacks-hw0.fallbacks,"preview_jobs":0,"cold_first_seek_ms":phases[0]["seek_ms"][0],
        "seek_p50_ms":playback::pct(&seeks,0.5),"seek_p95_ms":playback::pct(&seeks,0.95),
        "settle_p50_ms":playback::pct(&releases,0.5),"settle_p95_ms":playback::pct(&releases,0.95),
        "drag_shown_pct":100.0*moving as f64/steps as f64,"timeouts":timeouts,"load":load,"phases":phases
    });
    eprintln!("{scenario} #{repetition}: first click {} ms, {} timeouts", row["cold_first_seek_ms"], timeouts);
    finish_run(bench, s);
    row
}

/// Approach the same presentation frame from either side with fresh monitor and source caches.
/// The generated HEVC sources have sync samples every 60 presentation frames.
#[cfg(feature = "layer-probe")]
fn varied_releases(repeat: usize, scenario: &str) -> Vec<Value> {
    use filmcraft_ui_egui::frames::FrameKey;
    assert!(std::env::var_os("FILMCRAFT_RESUME_PROBE").is_some());
    assert!(std::env::var_os("FILMCRAFT_SEEK_VERIFY_PIXELS").is_some());
    let (paths, hashes) = checked_fixtures(2);
    let mut results = Vec::new();
    for rep in 1..=repeat {
        for (index, endpoint) in [62, 150, 118, 122, 90, 178].into_iter().enumerate() {
            for step in [1, -1] {
                let direction = if index % 2 == 0 { step } else { -step };
                #[cfg(feature = "reverse-trace")]
                if matches!(scenario, "gopro-stack2-reverse-trace" | "gopro-stack2-predecode") && !matches!(endpoint, 118 | 178) {
                    continue;
                }
                if scenario == "gopro-stack2-monitor-selection" && !matches!(endpoint, 118 | 178) {
                    continue;
                }
                let predecode = scenario == "gopro-stack2-predecode";
                let boundary = endpoint + 2;
                let reverse_course = predecode && direction > 0;
                let from = if predecode { boundary + 21 } else { endpoint - direction * 23 };
                let frame = if reverse_course { boundary + 14 } else { endpoint };
                let probe = predecode.then(|| playback::BoundaryProbe {
                    boundary,
                    reverse_course,
                    mode: match std::env::var("FILMCRAFT_PREDECODE").as_deref() {
                        Ok("1") => playback::BoundaryMode::Continuous,
                        Ok("sliced") => playback::BoundaryMode::Sliced,
                        _ => playback::BoundaryMode::Control,
                    },
                });
                let (s, seq) = session(&paths);
                let bench = sections::new_bench(&s, 1.0);
                let mut display = playback::Display::new(true);
                assert!(display.gpu_available());
                bench.attach_display(&display);
                assert_eq!(s.media.open_sources(), 0);
                assert_eq!(bench.server.cache_entries(), (0, 0, 0, 0));
                let before = filmcraft_codecs::hw::hw_stats();
                #[cfg(feature = "reverse-trace")]
                if scenario == "gopro-stack2-reverse-trace" || predecode {
                    filmcraft_codecs::gop::reverse_trace::start();
                }
                let phase = bench.scrub_with_boundary(
                    &s,
                    seq,
                    &mut display,
                    0.5,
                    playback::ScrubPath { jumps: &[from], drags: &[(from, frame)], timeout: Duration::from_secs(8) },
                    probe,
                );
                assert_eq!((phase.timeouts, phase.drag_steps, phase.release_hashes.len()), (0, 24, 1));
                #[cfg(feature = "reverse-trace")]
                let trace: Vec<_> = filmcraft_codecs::gop::reverse_trace::finish()
                    .into_iter()
                    .map(|r| {
                        json!({
                            "cache":r.cache, "target_pts":r.target_pts, "cached_pts":r.cached_pts,
                            "restart_pts":r.restart_pts, "fed_pts":r.fed_pts, "output_pts":r.output_pts
                        })
                    })
                    .collect();
                let monitor_trace = if scenario == "gopro-stack2-monitor-selection" || predecode {
                    let start = phase.drag_requests[0][0].1;
                    let stamp = |t: Instant| if t >= start { playback::ms(t - start) } else { -playback::ms(start - t) };
                    let jobs:Vec<_> = bench.server.take_records().into_iter().map(|j|json!({
                        "frame":j.key.frame,"queued_ms":stamp(j.queued),"started_ms":stamp(j.started),"plan_ready_ms":j.plan_ready.map(stamp),"cancelled":j.cancelled
                    })).collect();
                    let steps: Vec<_> = phase
                        .selections
                        .iter()
                        .map(|(wanted, a, b, shown)| {
                            json!({
                                "wanted":wanted,"lookup_ms":stamp(*a),"presented_ms":stamp(*b),"shown":shown
                            })
                        })
                        .collect();
                    Some(json!({"jobs":jobs,"steps":steps, "stop_ms":stamp(phase.release_start.expect("release"))}))
                } else {
                    None
                };
                #[cfg(feature = "reverse-trace")]
                let release_decoders = filmcraft_codecs::gop::live_decoders();
                let key = FrameKey { target: display.target(seq), frame, size: 500, revision: s.revision, draft: false };
                let rate = FrameRate::FPS_30;
                let ready = bench.server.preroll_ready(key, 1.0, 239);
                let following_ready: Vec<_> = (1..=4).map(|n| bench.server.is_ready(&FrameKey { frame: frame + n, ..key })).collect();
                #[cfg(feature = "reverse-trace")]
                let release_peak = filmcraft_codecs::gop::reverse_trace::peak_bytes();
                #[cfg(feature = "reverse-trace")]
                let handoff = predecode.then(|| std::env::var("FILMCRAFT_PLAYBACK_HANDOFF").ok()).flatten();
                #[cfg(feature = "reverse-trace")]
                if let Some(mode) = &handoff {
                    filmcraft_codecs::gop::reverse_trace::start_playback(mode == "warm" && frame < boundary);
                }
                let play = bench.play(&s, seq, &mut display, 0.5, rate.tick_of(frame), scenario);
                #[cfg(feature = "reverse-trace")]
                let play_trace = handoff.map(|_| {
                    let anchor = play.play_anchor;
                    let stamp = |t: Instant| anchor.map(|a| if t >= a { playback::ms(t - a) } else { -playback::ms(a - t) });
                    filmcraft_codecs::gop::reverse_trace::finish()
                        .into_iter()
                        .map(|r| {
                            json!({
                                "cache":r.cache, "target_pts":r.target_pts, "restart_pts":r.restart_pts,
                                "hit":r.cached_pts.contains(&r.target_pts), "fed":r.fed_pts.len(),
                                "started_ms": r.started.and_then(stamp),
                                "finished_ms": r.finished.and_then(stamp),
                            })
                        })
                        .collect::<Vec<_>>()
                });
                let after = filmcraft_codecs::hw::hw_stats();
                assert!(after.frames > before.frames && after.sessions - before.sessions >= 2);
                assert_eq!((after.fallbacks - before.fallbacks, after.declined - before.declined, play.preview_jobs, play.overlapping_batches), (0, 0, 0, 0));
                assert!(play.playback_batches > 0 && play.exact_slots.len() == 30 && play.exact_slots[0]);
                assert!(s.project.sequence(seq).expect("sequence").video_tracks.iter().all(|t| s.media.offline_status(t.items[0].item).is_none()));
                results.push(json!({
                    "scenario":scenario, "rep":rep, "from":from, "release_frame":frame, "sync_offset":frame%60,
                    "direction":direction, "fixture_git_blobs":hashes, "release_ms":phase.release_samples[0],
                    "pixel_hash":phase.release_hashes[0], "anchor_hash":phase.seek_pixel_hashes[0],
                    "drag_shown":phase.distinct_per_drag[0], "preroll_ready_at_release":ready, "following_monitor_frames_ready":following_ready,
                    "preroll_ms":play.preroll_ms, "first_motion_ms":play.first_motion_ms.expect("resume showed motion"),
                    "exact_slots":play.exact_slots, "serial_playback_batches":play.playback_batches, "hw_frames":after.frames-before.frames,
                    "load": play.load,
                }));
                #[cfg(feature = "reverse-trace")]
                if let Some(row) = results.last_mut() {
                    row["source_trace"] = json!(trace);
                    if predecode {
                        row["release_decoders"] = json!(release_decoders);
                        row["peak_source_bytes"] = json!(release_peak);
                        if let Some(trace) = play_trace {
                            row["playback_source_trace"] = json!(trace);
                            row["playback_start_order"] = json!(play.started_frames);
                            row["playback_peak_bytes"] = json!(filmcraft_codecs::gop::reverse_trace::peak_bytes());
                        }
                        if let Some(dt) = play.deadline_trace {
                            row["deadline_trace"] = dt;
                        }
                        row["boundary"] = json!(boundary);
                        row["turned"] = json!(reverse_course);
                    }
                }
                if let (Some(row), Some(trace)) = (results.last_mut(), monitor_trace) {
                    row["monitor_trace"] = trace;
                }
                finish_run(bench, s);
            }
        }
    }
    results
}

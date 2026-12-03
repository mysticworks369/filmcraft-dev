//! Headless playback benchmark (`bench_playback`; also the playback and scrub sections of
//! `bench`): drives the Program monitor's frame scheduler, prefetch and cache ([`FrameServer`],
//! [`PlaybackMeter`]) exactly as the UI does, without a window.
//!
//! ```sh
//! cargo xtask bench-playback                      # all scenarios, GPU path, Full + Half
//! cargo run --release -p filmcraft-ui-egui --example bench_playback -- --scenario stack3 --res full --cpu
//! ```
//!
//! Each play simulates display refreshes at `--refresh` Hz on the wall clock (as the app does
//! without an audio device) and counts shown/dropped frames with the same meter as the app. Wall-
//! clock numbers depend on machine load, so every run also reports CPU time (process and per
//! frame-worker thread), which does not. See `docs/testing.md` §5.
//!
//! Fixtures are generated with ffmpeg into `target/fixtures/playback/` on first use (never
//! committed). Scenarios that need them are skipped when ffmpeg is missing.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use filmcraft_engine::Session;
use filmcraft_project::{ItemId, ParamValue, Project, SequenceSettings, TrackKind, find_effect, resolve_auto_points};
use filmcraft_time::{FrameRate, Tick, TimeRange};
use filmcraft_ui_egui::frames::{FrameKey, FrameServer, JobRecord, Lookback, PREROLL_TIMEOUT_S, PlaybackMeter, Target, process_cpu_time, thread_cpu_time};
use serde_json::{Value, json};

use crate::fixtures::fixture;

// ------------------------------------------------------------------------------------ projects

pub fn import(s: &mut Session, path: &Path) -> ItemId {
    let r = s.execute("file.import", json!({ "paths": [path.to_string_lossy()] })).expect("import");
    ItemId(r["items"].as_array().and_then(|a| a.first()).and_then(Value::as_u64).unwrap_or_else(|| panic!("import {}: {r}", path.display())))
}

/// One clip per track from t = 0 (`layers[0]` on V1), with (scale %, position, rotation°,
/// opacity %) Motion/Opacity settings per layer.
pub fn build_sequence(s: &mut Session, w: u32, h: u32, layers: &[(ItemId, f64, Option<(f64, f64)>, f64, f64)], effects: &[&str], secs: f64) -> ItemId {
    let per_layer: Vec<&[&str]> = (0..layers.len()).map(|i| if i == 0 { effects } else { &[][..] }).collect();
    build_sequence_fx(s, (w, h), FrameRate::FPS_23_976, layers, &per_layer, secs)
}

/// As [`build_sequence`], with the effect ids of each layer (`per_layer[i]` on V(i+1)).
pub fn build_sequence_fx(
    s: &mut Session,
    size: (u32, u32),
    rate: FrameRate,
    layers: &[(ItemId, f64, Option<(f64, f64)>, f64, f64)],
    per_layer: &[&[&str]],
    secs: f64,
) -> ItemId {
    let (w, h) = size;
    let sizes: Vec<(u32, u32)> = layers
        .iter()
        .map(|l| match s.project.item(l.0).map(|i| &i.kind) {
            Some(filmcraft_project::ItemKind::Media(m)) => m.info.video.as_ref().map(|v| (v.width, v.height)).unwrap_or((w, h)),
            _ => (w, h),
        })
        .collect();
    s.edit("bench sequence", |p: &mut Project, st| {
        let settings = SequenceSettings { width: w, height: h, frame_rate: rate, ..SequenceSettings::default() };
        let seq = p.new_sequence("Bench", settings, layers.len().max(1), 1, None);
        for (i, &(item, scale, pos, rot, opacity)) in layers.iter().enumerate() {
            let range = TimeRange::new(Tick::ZERO, rate.snap(Tick::from_seconds_f64(secs)));
            let mut v = p.make_track_item(item, TrackKind::Video, Tick::ZERO, range, rate).expect("track item");
            for e in &mut v.effects {
                resolve_auto_points(e, (w, h), sizes[i]);
            }
            if let Some(m) = v.effect_mut("motion") {
                if let Some(x) = m.params.get_mut("scale") {
                    x.value = ParamValue::Float(scale);
                }
                if let (Some(x), Some((px, py))) = (m.params.get_mut("position"), pos) {
                    x.value = ParamValue::Vec2(filmcraft_geom::Vec2::new(px, py));
                }
                if let Some(x) = m.params.get_mut("rotation") {
                    x.value = ParamValue::Float(rot);
                }
            }
            if let Some(o) = v.effect_mut("opacity").and_then(|o| o.params.get_mut("opacity")) {
                o.value = ParamValue::Float(opacity);
            }
            {
                for (k, id) in per_layer.get(i).copied().unwrap_or(&[]).iter().enumerate() {
                    let mut e = find_effect(id).unwrap_or_else(|| panic!("effect {id}")).instance();
                    let set: &[(&str, f64)] = match *id {
                        "lumetri" => &[("temperature", 18.0), ("contrast", 22.0)],
                        "sharpen" => &[("amount", 40.0)],
                        "gaussian_blur" => &[("blurriness", 8.0)],
                        "brightness_contrast" => &[("brightness", 10.0), ("contrast", 15.0)],
                        "proc_amp" => &[("contrast", 110.0)],
                        _ => &[],
                    };
                    for (name, val) in set {
                        if let Some(p) = e.params.get_mut(*name) {
                            p.value = ParamValue::Float(*val);
                        }
                    }
                    v.effects.insert(k, e);
                }
            }
            p.sequence_mut(seq).expect("seq").video_tracks[i].items.push(v);
        }
        st.active_sequence = Some(seq);
        st.open_sequences = vec![seq];
        st.playheads.insert(seq, Tick::ZERO);
        Ok(seq)
    })
    .expect("sequence")
}

// ------------------------------------------------------------------------------------ display

#[derive(Clone, Copy)]
enum DragSelection {
    Editor,
    Directional,
}

/// The UI side of a monitor: presents the frame it gets (GPU composite or texture conversion)
/// and times that work, as `gpu_present` / `texture_for` do in the app.
pub struct Display {
    drag_selection: Option<(DragSelection, i64, i64, f64)>,
    asked: std::collections::VecDeque<FrameKey>,
    gpu: Option<(filmcraft_gpu::GpuCompositor, eframe::wgpu::Device)>,
    last: Option<FrameKey>,
    present: Vec<Duration>,
    ui_cpu: Duration,
    uploaded: u64,
}

struct RefreshOutcome {
    exact: bool,
    lookup_start: Instant,
    lookup_done: Instant,
    selected: Option<i64>,
    presented: bool,
    presented_at: Instant,
    #[cfg(feature = "reverse-trace")]
    poll_ms: f64,
    #[cfg(feature = "reverse-trace")]
    gpu_timing: Option<filmcraft_gpu::PresentTiming>,
}

impl Display {
    pub fn new(gpu: bool) -> Self {
        let gpu = if gpu {
            // wgpu's instance environment variables apply (`WGPU_BACKEND`, ...), as for the app's window
            let instance = eframe::wgpu::Instance::new(eframe::wgpu::InstanceDescriptor::new_without_display_handle().with_env());
            let adapter = pollster::block_on(instance.request_adapter(&eframe::wgpu::RequestAdapterOptions::default())).ok();
            adapter.and_then(|a| pollster::block_on(a.request_device(&eframe::wgpu::DeviceDescriptor::default())).ok()).map(|(d, q)| {
                let c = filmcraft_gpu::GpuCompositor::new(&d, &q);
                (c, d)
            })
        } else {
            None
        };
        Self { gpu, drag_selection: None, asked: Default::default(), last: None, present: Vec::new(), ui_cpu: Duration::ZERO, uploaded: 0 }
    }

    fn pixel_hash(&self) -> String {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let (comp, _) = self.gpu.as_ref().expect("GPU picture comparison");
        let output = comp.read_output().expect("read displayed GPU pixels");
        assert!(!output.2.is_empty());
        let mut hash = DefaultHasher::new();
        output.hash(&mut hash);
        format!("{:016x}", hash.finish())
    }

    pub fn gpu_available(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn uploader(&self) -> Option<filmcraft_gpu::GpuUploader> {
        self.gpu.as_ref().map(|(c, _)| c.uploader())
    }

    pub(super) fn target(&self, seq: ItemId) -> Target {
        match &self.gpu {
            Some((c, _)) => Target::SequencePlan(seq, c.caps()),
            None => Target::Sequence(seq),
        }
    }

    /// Show the exact frame, or the nearest earlier cached one; returns whether it was exact.
    fn refresh(&mut self, server: &FrameServer, key: FrameKey) -> bool {
        self.refresh_outcome(server, key).exact
    }

    fn refresh_outcome(&mut self, server: &FrameServer, key: FrameKey) -> RefreshOutcome {
        let (c0, t0) = (thread_cpu_time().unwrap_or_default(), Instant::now());
        let exact;
        let selected_frame;
        let lookup_done;
        let mut presented = false;
        #[cfg(feature = "reverse-trace")]
        let mut poll_ms = 0.0;
        #[cfg(feature = "reverse-trace")]
        let mut gpu_timing = None;
        if let Some((comp, dev)) = self.gpu.as_mut() {
            let selected = if let Some((policy, dir, anchor, fps)) = self.drag_selection {
                let asked = filmcraft_ui_egui::frames::previous_monitor_requests(&mut self.asked, key, false);
                match policy {
                    DragSelection::Editor => server.monitor_plan(key, Lookback::backward(server.plan_lookback(key.target, fps)), &asked),
                    DragSelection::Directional => {
                        // Only positions already traversed on this drag, nearest to the pointer first.
                        let lo = anchor.min(key.frame);
                        let hi = anchor.max(key.frame);
                        std::iter::once(key)
                            .chain(asked)
                            .filter(|k| {
                                *k == FrameKey { frame: k.frame, ..key }
                                    && (lo..=hi).contains(&k.frame)
                                    && self.last.is_none_or(|old| (k.frame - old.frame) * dir >= 0)
                            })
                            .find_map(|k| server.get_plan(&k).map(|p| (k, p)))
                    }
                }
            } else {
                server.monitor_plan(key, Lookback::backward(6), &[])
            };
            lookup_done = Instant::now();
            selected_frame = selected.as_ref().map(|(k, _)| k.frame);
            exact = selected.as_ref().is_some_and(|(k, _)| *k == key);
            if let Some((k, plan)) = selected
                && self.last != Some(k)
            {
                let before = comp.uploaded_bytes;
                let _ = comp.composite_prepared(&plan.plan, Some(&plan.prepared));
                // Wait for the GPU so the time includes the upload and the draw.
                #[cfg(feature = "reverse-trace")]
                let t_poll = Instant::now();
                let _ = dev.poll(eframe::wgpu::PollType::wait_indefinitely());
                #[cfg(feature = "reverse-trace")]
                {
                    poll_ms = ms(t_poll.elapsed());
                    gpu_timing = Some(comp.last_timing);
                }
                self.uploaded += comp.uploaded_bytes - before;
                self.last = Some(k);
                presented = true;
            }
        } else {
            let img = server.get(&key).map(|i| (key, i));
            exact = img.is_some();
            let near = img.or_else(|| server.nearest(key.target, key.frame, key.size, key.revision, 6).map(|i| (FrameKey { frame: key.frame - 1, ..key }, i)));
            lookup_done = Instant::now();
            selected_frame = near.as_ref().map(|(k, _)| k.frame);
            if let Some((k, img)) = near
                && self.last != Some(k)
            {
                let ci = egui::ColorImage::from_rgba_unmultiplied([img.w, img.h], &img.px);
                std::hint::black_box(&ci);
                self.uploaded += img.px.len() as u64;
                self.last = Some(k);
                presented = true;
            }
        }
        let presented_at = Instant::now();
        if presented {
            self.present.push(presented_at.saturating_duration_since(t0));
        }
        self.ui_cpu += thread_cpu_time().unwrap_or_default().saturating_sub(c0);
        RefreshOutcome {
            exact,
            lookup_start: t0,
            lookup_done,
            selected: selected_frame,
            presented,
            presented_at,
            #[cfg(feature = "reverse-trace")]
            poll_ms,
            #[cfg(feature = "reverse-trace")]
            gpu_timing,
        }
    }
}

// ------------------------------------------------------------------------------------ measuring

#[derive(Default)]
pub struct PlayReport {
    pub label: String,
    pub seconds: f64,
    pub shown: u64,
    pub dropped: u64,
    /// Due frames whose job finished before the frame was due.
    pub on_time: usize,
    pub due: usize,
    /// ms: queue→done latency, service time, (due − done) slack of due frames.
    pub latency: Vec<f64>,
    pub service: Vec<f64>,
    pub slack: Vec<f64>,
    /// ms per job: worker thread CPU, source fetch (decode) wall and thread CPU.
    pub job_cpu: Vec<f64>,
    pub src_wall: Vec<f64>,
    pub src_cpu: Vec<f64>,
    pub present: Vec<f64>,
    pub process_cpu: f64,
    pub ui_cpu: f64,
    pub jobs: usize,
    pub wasted_jobs: usize,
    pub cancelled_jobs: usize,
    pub preview_jobs: usize,
    pub gop: filmcraft_codecs::GopStats,
    pub uploaded_mb: f64,
    pub load: String,
    pub preroll_ms: f64,
    /// Slots whose exact picture was on screen before the slot ended, including the tail.
    pub exact_slots: Vec<bool>,
    #[cfg(feature = "reverse-trace")]
    pub started_frames: Vec<i64>,
    #[cfg(feature = "reverse-trace")]
    pub play_anchor: Option<Instant>,
    #[cfg(feature = "reverse-trace")]
    pub deadline_trace: Option<Value>,
    /// First presented picture after the initial frame, measured from Play (including preroll).
    pub first_motion_ms: Option<f64>,
    #[cfg(feature = "layer-probe")]
    pub playback_batches: usize,
    #[cfg(feature = "layer-probe")]
    pub overlapping_batches: usize,
}

pub fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}

pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

pub fn load_avg() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/loadavg") {
        let parts: Vec<&str> = s.split_whitespace().take(3).collect();
        if !parts.is_empty() {
            return parts.join(", ");
        }
    }
    Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().trim_matches(['{', '}', ' ']).to_string())
        .unwrap_or_default()
}

pub struct Bench {
    pub server: FrameServer,
    pub refresh_hz: f64,
    pub seconds: f64,
    /// Play with draft decoding (Settings ▸ Playback ▸ Draft decoding), as the monitor does at
    /// 1/2 resolution or lower.
    pub draft: bool,
}

impl Bench {
    pub fn attach_display(&self, display: &Display) {
        if std::env::var("FILMCRAFT_GPU_PREUPLOAD").as_deref() == Ok("1") {
            self.server.set_gpu_uploader(display.uploader());
        }
    }

    /// Play `seconds` from `start` at `scale`, refreshing like the UI.
    pub fn play(&self, s: &Session, seq: ItemId, display: &mut Display, scale: f32, start: Tick, label: &str) -> PlayReport {
        let q = s.project.sequence(seq).expect("seq");
        let rate = q.settings.frame_rate;
        let end = (start + Tick::from_seconds_f64(self.seconds)).min(q.duration());
        let project = s.project.clone();
        let target = display.target(seq);
        let size = (scale * 1000.0) as u32;
        let mut meter = PlaybackMeter::default();
        meter.start(1.0);
        self.server.take_records();
        let gop0 = filmcraft_codecs::gop_stats();
        let (p0, ui0, up0) = (process_cpu_time().unwrap_or_default(), display.ui_cpu, display.uploaded);
        display.present.clear();
        let period = Duration::from_secs_f64(1.0 / self.refresh_hz);
        // Preroll as the app does: refresh without moving the playhead until the first frames are
        // ready (or the timeout), then start the clock.
        let first = rate.frame_at(start);
        let last_frame = rate.frame_at(q.duration()) - 1;
        let slots = (rate.frame_at(end - Tick(1)) - first + 1).max(0) as usize;
        let mut exact_slots = vec![false; slots];
        let mut first_motion_ms = None;
        let t_pre = Instant::now();
        #[cfg(feature = "reverse-trace")]
        let trace_deadlines = std::env::var("FILMCRAFT_DEADLINE_TRACE").as_deref() == Ok("1");
        #[cfg(feature = "reverse-trace")]
        if trace_deadlines {
            self.server.set_deadline_trace(true);
        }
        loop {
            let key = FrameKey { target, frame: first, size, revision: s.revision, draft: self.draft };
            self.server.schedule_playback(key, rate, scale, &project, 1.0, true);
            let exact = display.refresh(&self.server, key);
            meter.refresh(first, exact);
            if self.server.preroll_ready(key, 1.0, last_frame) || t_pre.elapsed().as_secs_f64() >= PREROLL_TIMEOUT_S {
                break;
            }
            std::thread::sleep(period);
        }
        let preroll_ms = ms(t_pre.elapsed());
        let anchor = Instant::now();
        #[cfg(feature = "reverse-trace")]
        let ready_at_play: Vec<bool> = if trace_deadlines {
            (0..slots).map(|i| self.server.is_ready(&FrameKey { target, frame: first + i as i64, size, revision: s.revision, draft: self.draft })).collect()
        } else {
            Vec::new()
        };
        #[cfg(feature = "reverse-trace")]
        let mut refreshes: Vec<(Instant, i64, f64, Instant, Instant, Option<i64>, bool, bool, Instant, Option<i64>)> = Vec::new();
        #[cfg(feature = "reverse-trace")]
        let gpu_probe_print = std::env::var("FILMCRAFT_GPU_PROBE_PRINT").as_deref() == Ok("1");
        #[cfg(feature = "reverse-trace")]
        let mut gpu_samples: Vec<(filmcraft_gpu::PresentTiming, f64, f64)> = Vec::new();
        if let Some(slot) = exact_slots.first_mut() {
            *slot = display.last.is_some_and(|k| k.target == target && k.frame == first && k.revision == s.revision && k.size == size && k.draft == self.draft);
        }
        let mut due_at: HashMap<i64, Instant> = HashMap::new();
        let mut next = anchor;
        let mut frame;
        loop {
            let now = Instant::now();
            let t = start + Tick::from_seconds_f64((now - anchor).as_secs_f64());
            if t >= end {
                break;
            }
            frame = rate.frame_at(t);
            due_at.entry(frame).or_insert(now);
            let key = FrameKey { target, frame, size, revision: s.revision, draft: self.draft };
            self.server.schedule_playback(key, rate, scale, &project, 1.0, false);
            let outcome = display.refresh_outcome(&self.server, key);
            let exact = outcome.exact;
            meter.refresh(frame, exact);
            let presented_at = outcome.presented_at;
            #[cfg(feature = "reverse-trace")]
            if (gpu_probe_print || trace_deadlines)
                && outcome.presented
                && let Some(gt) = outcome.gpu_timing
            {
                gpu_samples.push((gt, outcome.poll_ms, ms(presented_at.saturating_duration_since(outcome.lookup_done))));
            }
            #[cfg(feature = "reverse-trace")]
            if trace_deadlines {
                let deadline_ms = (rate.tick_of(frame + 1) - start).seconds() * 1000.0;
                refreshes.push((
                    now,
                    frame,
                    deadline_ms,
                    outcome.lookup_start,
                    outcome.lookup_done,
                    outcome.selected,
                    exact,
                    outcome.presented,
                    presented_at,
                    display.last.map(|k| k.frame),
                ));
            }
            if first_motion_ms.is_none()
                && display.last.is_some_and(|k| k.target == target && k.frame > first && k.revision == s.revision && k.size == size && k.draft == self.draft)
            {
                first_motion_ms = Some(ms(presented_at - t_pre));
            }
            if exact
                && (presented_at - anchor).as_secs_f64() < (rate.tick_of(frame + 1) - start).seconds()
                && let Some(slot) = exact_slots.get_mut((frame - first) as usize)
            {
                *slot = true;
            }
            next += period;
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else {
                next = now;
            }
        }
        meter.finish();
        #[cfg(feature = "reverse-trace")]
        if gpu_probe_print && !gpu_samples.is_empty() {
            let s = |f: fn(&(filmcraft_gpu::PresentTiming, f64, f64)) -> f64| {
                let v: Vec<f64> = gpu_samples.iter().map(f).collect();
                (pct(&v, 0.5), pct(&v, 0.95), pct(&v, 1.0))
            };
            let cr = s(|x| x.0.create_texture_ms);
            let wr = s(|x| x.0.write_texture_ms);
            let ev = s(|x| x.0.evict_ms);
            let sb = s(|x| x.0.split_blit_poll_ms);
            let en = s(|x| x.0.encode_submit_ms);
            let po = s(|x| x.1);
            let to = s(|x| x.2);
            let hits: u32 = gpu_samples.iter().map(|x| x.0.upload_hits).sum();
            let misses: u32 = gpu_samples.iter().map(|x| x.0.upload_misses).sum();
            let mb = gpu_samples.iter().map(|x| x.0.uploaded_bytes).sum::<u64>() as f64 / 1e6;
            eprintln!(
                "GPU_PROBE label={label} n={} shown={} mb={mb:.1} hits={hits} misses={misses} | create={:.2}/{:.2}/{:.2} write={:.2}/{:.2}/{:.2} evict={:.2}/{:.2}/{:.2} split_blit={:.2}/{:.2}/{:.2} encode={:.2}/{:.2}/{:.2} poll={:.2}/{:.2}/{:.2} total={:.2}/{:.2}/{:.2}",
                gpu_samples.len(),
                meter.shown,
                cr.0,
                cr.1,
                cr.2,
                wr.0,
                wr.1,
                wr.2,
                ev.0,
                ev.1,
                ev.2,
                sb.0,
                sb.1,
                sb.2,
                en.0,
                en.1,
                en.2,
                po.0,
                po.1,
                po.2,
                to.0,
                to.1,
                to.2,
            );
        }
        let wall = anchor.elapsed().as_secs_f64();
        // Stop as the app does (drop and cancel prefetch), letting running jobs wind down so their
        // CPU is counted.
        self.server.stop_prefetch();
        std::thread::sleep(Duration::from_millis(50));
        let process_cpu = ms(process_cpu_time().unwrap_or_default().saturating_sub(p0));
        let recs: Vec<JobRecord> = self.server.take_records();
        #[cfg(feature = "reverse-trace")]
        let deadline_trace = if trace_deadlines {
            use filmcraft_ui_egui::frames::DeadlineEventKind;
            let raw_events = self.server.take_deadline_events();
            self.server.set_deadline_trace(false);
            let stamp = |t: Instant| if t >= anchor { ms(t - anchor) } else { -ms(anchor - t) };
            let slot_rows: Vec<Value> = (0..slots)
                .map(|i| {
                    let f = first + i as i64;
                    json!({
                        "slot": i + 1,
                        "frame": f,
                        "deadline_ms": (rate.tick_of(f + 1) - start).seconds() * 1000.0,
                        "ready_at_play": ready_at_play[i],
                        "exact": exact_slots[i],
                        "skipped": !due_at.contains_key(&f),
                    })
                })
                .collect();
            let refresh_rows: Vec<Value> = refreshes
                .iter()
                .map(|&(tick, wanted, deadline_ms, lookup_start, lookup_done, selected, exact, presented, presented_at, shown_after)| {
                    json!({
                        "tick_ms": stamp(tick),
                        "wanted": wanted,
                        "deadline_ms": deadline_ms,
                        "lookup_start_ms": stamp(lookup_start),
                        "lookup_done_ms": stamp(lookup_done),
                        "selected": selected,
                        "exact": exact,
                        "presented": presented,
                        "presented_ms": stamp(presented_at),
                        "shown_after": shown_after,
                    })
                })
                .collect();
            let job_rows: Vec<Value> = recs
                .iter()
                .filter(|r| r.key.target == target && r.key.size == size)
                .map(|r| {
                    let layers: Vec<Value> = match r.layer_batch_start {
                        Some(origin) => r
                            .layer_spans
                            .iter()
                            .flatten()
                            .map(|(item, a, b)| {
                                json!({
                                    "item": item.0,
                                    "start_ms": stamp(origin + *a),
                                    "end_ms": stamp(origin + *b),
                                })
                            })
                            .collect(),
                        None => Vec::new(),
                    };
                    json!({
                        "frame": r.key.frame,
                        "revision": r.key.revision,
                        "prio": r.prio,
                        "queued_ms": stamp(r.queued),
                        "started_ms": stamp(r.started),
                        "plan_ready_ms": r.plan_ready.map(stamp),
                        "finished_ms": stamp(r.finished),
                        "source_wall_ms": ms(r.source_wall),
                        "cancelled": r.cancelled,
                        "layers": layers,
                    })
                })
                .collect();
            let event_rows: Vec<Value> = raw_events
                .iter()
                .filter(|e| e.key.target == target && e.key.size == size)
                .map(|e| {
                    let mut obj = json!({
                        "at_ms": stamp(e.at),
                        "frame": e.key.frame,
                        "revision": e.key.revision,
                    });
                    match e.kind {
                        DeadlineEventKind::Enqueued { prio, prefetch } => {
                            obj["kind"] = json!("enqueued");
                            obj["prio"] = json!(prio);
                            obj["prefetch"] = json!(prefetch);
                        }
                        DeadlineEventKind::DedupReady { prio, prefetch } => {
                            obj["kind"] = json!("dedup_ready");
                            obj["prio"] = json!(prio);
                            obj["prefetch"] = json!(prefetch);
                        }
                        DeadlineEventKind::DedupInFlight { prio, prefetch } => {
                            obj["kind"] = json!("dedup_in_flight");
                            obj["prio"] = json!(prio);
                            obj["prefetch"] = json!(prefetch);
                        }
                        DeadlineEventKind::DedupQueued { prio, prefetch } => {
                            obj["kind"] = json!("dedup_queued");
                            obj["prio"] = json!(prio);
                            obj["prefetch"] = json!(prefetch);
                        }
                        DeadlineEventKind::Replaced { by_frame } => {
                            obj["kind"] = json!("replaced");
                            obj["by_frame"] = json!(by_frame);
                        }
                        DeadlineEventKind::DroppedQueued { reason } => {
                            obj["kind"] = json!("dropped_queued");
                            obj["reason"] = json!(reason);
                        }
                        DeadlineEventKind::CancelledRunning { reason } => {
                            obj["kind"] = json!("cancelled_running");
                            obj["reason"] = json!(reason);
                        }
                        DeadlineEventKind::PlanEvicted => {
                            obj["kind"] = json!("plan_evicted");
                        }
                    }
                    obj
                })
                .collect();
            Some(json!({
                "first_frame": first,
                "revision": s.revision,
                "size": size,
                "preroll_ms": preroll_ms,
                "slots": slot_rows,
                "refreshes": refresh_rows,
                "jobs": job_rows,
                "events": event_rows,
            }))
        } else {
            None
        };
        let mut by_frame: HashMap<i64, JobRecord> = HashMap::new();
        for r in &recs {
            if r.key.target == target && r.key.size == size {
                by_frame.insert(r.key.frame, *r);
            }
        }
        let mut rep = PlayReport {
            label: label.to_string(),
            seconds: wall,
            shown: meter.shown,
            dropped: meter.dropped,
            process_cpu,
            ui_cpu: ms(display.ui_cpu - ui0),
            jobs: recs.len(),
            gop: filmcraft_codecs::gop_stats() - gop0,
            uploaded_mb: (display.uploaded - up0) as f64 / 1e6,
            load: load_avg(),
            preroll_ms,
            exact_slots,
            #[cfg(feature = "reverse-trace")]
            started_frames: {
                let mut jobs: Vec<_> = recs.iter().filter(|r| r.key.target == target && r.key.size == size).collect();
                jobs.sort_by_key(|r| r.started);
                jobs.iter().map(|r| r.key.frame).collect()
            },
            #[cfg(feature = "reverse-trace")]
            play_anchor: Some(anchor),
            #[cfg(feature = "reverse-trace")]
            deadline_trace,
            first_motion_ms,
            ..Default::default()
        };
        let last = rate.frame_at(end - Tick(1));
        for f in first..=last {
            let Some(due) = due_at.get(&f) else { continue };
            rep.due += 1;
            if let Some(r) = by_frame.get(&f) {
                if r.finished <= *due {
                    rep.on_time += 1;
                    rep.slack.push(ms(*due - r.finished));
                } else {
                    rep.slack.push(-ms(r.finished - *due));
                }
            }
        }
        for r in &recs {
            #[cfg(feature = "layer-probe")]
            if let [Some((_, a, b)), Some((_, c, d)), _] = r.layer_spans {
                rep.playback_batches += 1;
                rep.overlapping_batches += usize::from(a.max(c) < b.min(d));
            }
            // Preroll jobs run before the play clock; counting them as on-clock latency made
            // the LongGOP seek look like a mid-play stall (`lat.max` ≈ `preroll_ms`).
            let on_clock = r.queued >= anchor && due_at.contains_key(&r.key.frame) && r.key.target == target;
            if on_clock {
                rep.latency.push(ms(r.finished - r.queued));
                rep.service.push(ms(r.finished - r.started));
                rep.job_cpu.push(ms(r.cpu));
                rep.src_wall.push(ms(r.source_wall));
                rep.src_cpu.push(ms(r.source_cpu));
            }
            if !due_at.contains_key(&r.key.frame) || r.key.target != target {
                rep.wasted_jobs += 1;
            }
            if r.preview {
                rep.preview_jobs += 1;
            }
            if r.cancelled {
                rep.cancelled_jobs += 1;
            }
        }
        rep.present = display.present.iter().map(|d| ms(*d)).collect();
        rep
    }

    /// Scrub: jump to a new random frame every `dwell` and measure how long the exact frame takes.
    pub fn seek_storm(&self, s: &Session, seq: ItemId, display: &mut Display, scale: f32, jumps: usize, dwell: Duration) -> PlayReport {
        let q = s.project.sequence(seq).expect("seq");
        let rate = q.settings.frame_rate;
        let frames = rate.frame_at(q.duration()).max(1);
        let project = s.project.clone();
        let target = display.target(seq);
        let size = (scale * 1000.0) as u32;
        self.server.take_records();
        let gop0 = filmcraft_codecs::gop_stats();
        let p0 = process_cpu_time().unwrap_or_default();
        let t0 = Instant::now();
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut rep = PlayReport { label: format!("seek storm ({jumps} jumps, {} ms)", dwell.as_millis()), ..Default::default() };
        let period = Duration::from_secs_f64(1.0 / self.refresh_hz);
        for _ in 0..jumps {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let frame = (rng % frames as u64) as i64;
            let key = FrameKey { target, frame, size, revision: s.revision, draft: false };
            let start = Instant::now();
            rep.due += 1;
            loop {
                // As the monitor does while not playing: request the frame under the playhead.
                self.server.request(key, rate.tick_of(frame), scale, &project, 0);
                if display.refresh(&self.server, key) {
                    rep.on_time += 1;
                    rep.latency.push(ms(start.elapsed()));
                    break;
                }
                if start.elapsed() >= dwell {
                    rep.dropped += 1;
                    break;
                }
                std::thread::sleep(period);
            }
            let left = dwell.saturating_sub(start.elapsed());
            std::thread::sleep(left);
        }
        self.server.retain_queue(|_| false);
        std::thread::sleep(Duration::from_millis(50));
        rep.seconds = t0.elapsed().as_secs_f64();
        rep.process_cpu = ms(process_cpu_time().unwrap_or_default().saturating_sub(p0));
        let recs = self.server.take_records();
        rep.jobs = recs.len();
        for r in &recs {
            rep.service.push(ms(r.finished - r.started));
            rep.job_cpu.push(ms(r.cpu));
            rep.src_wall.push(ms(r.source_wall));
            rep.src_cpu.push(ms(r.source_cpu));
        }
        rep.shown = rep.on_time as u64;
        rep.gop = filmcraft_codecs::gop_stats() - gop0;
        rep.load = load_avg();
        rep
    }

    /// Scrub latency, two ways, through the monitor's request path:
    /// - `seeks` random jumps: time from the request to the exact frame on screen (no dwell cap:
    ///   every jump waits for its frame, up to `timeout`);
    /// - `drags` playhead drags: the playhead moves `drag_frames` frames, one step per display
    ///   refresh (each refresh asks for the frame under the playhead, superseding the previous
    ///   request), then stops; time from the stop until the frame under it is on screen.
    pub fn scrub(&self, s: &Session, seq: ItemId, display: &mut Display, scale: f32, plan: ScrubPlan) -> ScrubReport {
        let ScrubPlan { seeks, drags, drag_frames, timeout } = plan;
        let q = s.project.sequence(seq).expect("seq");
        let rate = q.settings.frame_rate;
        let frames = rate.frame_at(q.duration()).max(1);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let jumps: Vec<_> = (0..seeks).map(|_| (next() % frames as u64) as i64).collect();
        let paths: Vec<_> = (0..drags)
            .map(|_| {
                let from = (next() % (frames - drag_frames).max(1) as u64) as i64;
                (from, (from + drag_frames - 1).min(frames - 1))
            })
            .collect();
        self.scrub_path(s, seq, display, scale, ScrubPath { jumps: &jumps, drags: &paths, timeout })
    }

    pub fn scrub_path(&self, s: &Session, seq: ItemId, display: &mut Display, scale: f32, path: ScrubPath<'_>) -> ScrubReport {
        self.scrub_with_boundary(s, seq, display, scale, path, None)
    }

    pub fn scrub_with_boundary(
        &self,
        s: &Session,
        seq: ItemId,
        display: &mut Display,
        scale: f32,
        path: ScrubPath<'_>,
        probe: Option<BoundaryProbe>,
    ) -> ScrubReport {
        display.present.clear();
        let rate = s.project.sequence(seq).expect("sequence").settings.frame_rate;
        let project = s.project.clone();
        let target = display.target(seq);
        let size = (scale * 1000.0) as u32;
        let period = Duration::from_secs_f64(1.0 / self.refresh_hz);
        let gop0 = filmcraft_codecs::gop_stats();
        let p0 = process_cpu_time().unwrap_or_default();
        let mut rep = ScrubReport { load: load_avg(), ..Default::default() };
        let key = |frame| FrameKey { target, frame, size, revision: s.revision, draft: false };
        let wait = |display: &mut Display, key: FrameKey, start: Instant| -> Option<f64> {
            loop {
                self.server.request(key, rate.tick_of(key.frame), scale, &project, 0);
                let exact = display.refresh(&self.server, key);
                let elapsed = start.elapsed();
                if elapsed >= path.timeout {
                    return None;
                }
                if exact && display.last == Some(key) {
                    return Some(ms(elapsed));
                }
                std::thread::sleep(period);
            }
        };
        let verify_pixels = std::env::var_os("FILMCRAFT_SEEK_VERIFY_PIXELS").is_some();
        for &frame in path.jumps {
            let before = filmcraft_codecs::gop_stats();
            let elapsed = wait(display, key(frame), Instant::now());
            rep.seek_work.push(filmcraft_codecs::gop_stats() - before);
            rep.seek_samples.push(elapsed);
            if verify_pixels {
                assert!(elapsed.is_some(), "cannot verify a timed-out seek");
                rep.seek_pixel_hashes.push(display.pixel_hash());
            }
            match elapsed {
                Some(l) => rep.seek_ms.push(l),
                None => rep.timeouts += 1,
            }
        }
        let monitor_probe = std::env::var("FILMCRAFT_MONITOR_SELECTION").ok();
        for &(from, to) in path.drags {
            display.asked.clear();
            display.drag_selection = monitor_probe
                .as_deref()
                .and_then(|mode| match mode {
                    "editor" => Some(DragSelection::Editor),
                    "directional" => Some(DragSelection::Directional),
                    "legacy" => None,
                    _ => panic!("unknown monitor selection mode"),
                })
                .map(|mode| (mode, (to - from).signum(), from, rate.as_f64()));
            let mut seen = std::collections::BTreeSet::new();
            let mut previous = display.last;
            #[cfg(feature = "layer-probe")]
            let mut requests = Vec::new();
            let mut prior = from;
            let mut speculative = None;
            let turn = probe.filter(|p| p.reverse_course).map(|p| p.boundary + 6).unwrap_or(to);
            let points = (0..=from.abs_diff(turn))
                .map(|n| from + (turn - from).signum() * n as i64)
                .chain((1..=turn.abs_diff(to)).map(|n| turn + (to - turn).signum() * n as i64));
            for frame in points {
                let backward = frame < prior;
                if let Some(p) = probe {
                    if frame > prior
                        && let Some(k) = speculative.take()
                    {
                        self.server.retain_jobs(|q| *q != k, |q| *q != k);
                    }
                    if p.mode == BoundaryMode::Continuous && backward && frame == p.boundary + 12 {
                        let predicted = key(p.boundary - 1);
                        self.server.request_in_view(predicted, rate.tick_of(predicted.frame), scale, &project, 1);
                        speculative = Some(predicted);
                    }
                }
                prior = frame;
                let wanted = key(frame);
                #[cfg(feature = "layer-probe")]
                requests.push((frame, Instant::now()));
                self.server.request(wanted, rate.tick_of(frame), scale, &project, 0);
                let lookup = Instant::now();
                if display.refresh(&self.server, wanted) {
                    rep.drag_shown += 1;
                }
                if let Some(shown) = display.last
                    && previous != Some(shown)
                    && shown == key(shown.frame)
                    && (from.min(frame)..=from.max(frame)).contains(&shown.frame)
                {
                    seen.insert(shown.frame);
                }
                if monitor_probe.is_some() {
                    rep.selections.push((frame, lookup, Instant::now(), display.last.map(|k| k.frame)));
                }
                previous = display.last;
                rep.drag_steps += 1;
                if let Some(p) = probe.filter(|p| p.mode == BoundaryMode::Sliced && backward && (p.boundary..=p.boundary + 12).contains(&frame)) {
                    let deadline = Instant::now() + period;
                    while Instant::now() < deadline && !self.server.is_ready(&wanted) {
                        std::thread::sleep(Duration::from_micros(500).min(deadline.saturating_duration_since(Instant::now())));
                    }
                    let predicted = key(p.boundary - 1);
                    if Instant::now() < deadline && self.server.is_ready(&wanted) && !self.server.is_ready(&predicted) {
                        self.server.request_in_view(predicted, rate.tick_of(predicted.frame), scale, &project, 1);
                        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                        self.server.retain_jobs(|q| *q != predicted, |q| *q != predicted);
                    } else {
                        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                    }
                } else {
                    std::thread::sleep(period);
                }
            }
            #[cfg(feature = "layer-probe")]
            rep.drag_requests.push(requests);
            display.drag_selection = None;
            rep.distinct_per_drag.push(seen.len());
            let stop = Instant::now();
            rep.release_start = Some(stop);
            let elapsed = wait(display, key(to), stop);
            rep.release_samples.push(elapsed);
            if verify_pixels && std::env::var_os("FILMCRAFT_RESUME_PROBE").is_some() {
                assert!(elapsed.is_some() && display.last == Some(key(to)));
                rep.release_hashes.push(display.pixel_hash());
            }
            match elapsed {
                Some(l) => rep.settle_ms.push(l),
                None => rep.timeouts += 1,
            }
        }
        if std::env::var_os("FILMCRAFT_RESUME_PROBE").is_none() {
            self.server.retain_queue(|_| false);
            std::thread::sleep(Duration::from_millis(50));
        }
        rep.process_cpu_ms = ms(process_cpu_time().unwrap_or_default().saturating_sub(p0));
        rep.present_ms = display.present.iter().map(|&t| ms(t)).collect();
        rep.gop = filmcraft_codecs::gop_stats() - gop0;
        rep
    }
}

/// What [`Bench::scrub`] does: seek and drag counts, drag length in frames, per-request timeout.
#[derive(Clone, Copy)]
pub struct ScrubPlan {
    pub seeks: usize,
    pub drags: usize,
    pub drag_frames: i64,
    pub timeout: Duration,
}

#[derive(Clone, Copy, PartialEq)]
pub enum BoundaryMode {
    Control,
    Continuous,
    Sliced,
}

#[derive(Clone, Copy)]
pub struct BoundaryProbe {
    pub boundary: i64,
    pub mode: BoundaryMode,
    pub reverse_course: bool,
}

pub struct ScrubPath<'a> {
    pub jumps: &'a [i64],
    /// Inclusive endpoints, in pointer order.
    pub drags: &'a [(i64, i64)],
    pub timeout: Duration,
}

/// Result of [`Bench::scrub`].
#[derive(Default)]
pub struct ScrubReport {
    pub seek_ms: Vec<f64>,
    pub seek_samples: Vec<Option<f64>>,
    pub seek_work: Vec<filmcraft_codecs::GopStats>,
    pub seek_pixel_hashes: Vec<String>,
    pub release_hashes: Vec<String>,
    pub release_start: Option<Instant>,
    pub release_samples: Vec<Option<f64>>,
    pub present_ms: Vec<f64>,
    pub selections: Vec<(i64, Instant, Instant, Option<i64>)>,
    pub distinct_per_drag: Vec<usize>,
    #[cfg(feature = "layer-probe")]
    pub drag_requests: Vec<Vec<(i64, Instant)>>,
    pub settle_ms: Vec<f64>,
    pub timeouts: usize,
    pub drag_steps: usize,
    pub drag_shown: usize,
    pub process_cpu_ms: f64,
    pub gop: filmcraft_codecs::GopStats,
    pub load: String,
}

pub fn print_header() {
    println!(
        "{:<34} {:>6} {:>5} {:>5} {:>7} | {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>7} {:>6} | {:>5} {:>5} {:>5} {:>4} | load",
        "scenario",
        "wall s",
        "shown",
        "drop",
        "ontime",
        "lat50",
        "lat95",
        "lat99",
        "svc50",
        "svc95",
        "cpu/j",
        "src/j",
        "srcC/j",
        "ui p50",
        "ui p95",
        "cpu ms/f",
        "cores",
        "seeks",
        "dec",
        "waste",
        "canc"
    );
}

pub fn print_row(r: &PlayReport, fps: f64) {
    let frames = (r.shown + r.dropped).max(1) as f64;
    let cpu_per_frame = r.process_cpu / frames;
    println!(
        "{:<34} {:>6.2} {:>5} {:>5} {:>6.0}% | {:>6.1} {:>6.1} {:>6.1} | {:>6.1} {:>6.1} | {:>6.1} {:>6.1} {:>6.1} | {:>6.2} {:>6.2} | {:>7.1} {:>6.2} | {:>5} {:>5} {:>5} {:>4} | {}",
        r.label,
        r.seconds,
        r.shown,
        r.dropped,
        100.0 * r.on_time as f64 / r.due.max(1) as f64,
        pct(&r.latency, 0.5),
        pct(&r.latency, 0.95),
        pct(&r.latency, 0.99),
        pct(&r.service, 0.5),
        pct(&r.service, 0.95),
        r.job_cpu.iter().sum::<f64>() / r.jobs.max(1) as f64,
        r.src_wall.iter().sum::<f64>() / r.jobs.max(1) as f64,
        r.src_cpu.iter().sum::<f64>() / r.jobs.max(1) as f64,
        pct(&r.present, 0.5),
        pct(&r.present, 0.95),
        cpu_per_frame,
        cpu_per_frame * fps / 1000.0,
        r.gop.seeks,
        r.gop.decoded,
        r.wasted_jobs,
        r.cancelled_jobs,
        r.load
    );
}

pub fn to_json(r: &PlayReport, scenario: &str, res: &str, path: &str) -> Value {
    let frames = (r.shown + r.dropped).max(1) as f64;
    json!({
        "scenario": scenario, "res": res, "path": path, "play": r.label, "wall_s": r.seconds,
        "shown": r.shown, "dropped": r.dropped, "on_time": r.on_time, "due": r.due,
        "latency_ms": {"p50": pct(&r.latency, 0.5), "p95": pct(&r.latency, 0.95), "p99": pct(&r.latency, 0.99), "max": pct(&r.latency, 1.0)},
        "service_ms": {"p50": pct(&r.service, 0.5), "p95": pct(&r.service, 0.95)},
        "slack_ms": {"p5": pct(&r.slack, 0.05), "p50": pct(&r.slack, 0.5)},
        "job_cpu_ms_mean": r.job_cpu.iter().sum::<f64>() / r.jobs.max(1) as f64,
        "source_wall_ms_mean": r.src_wall.iter().sum::<f64>() / r.jobs.max(1) as f64,
        "source_cpu_ms_mean": r.src_cpu.iter().sum::<f64>() / r.jobs.max(1) as f64,
        "present_ms": {"p50": pct(&r.present, 0.5), "p95": pct(&r.present, 0.95), "max": pct(&r.present, 1.0)},
        "ui_cpu_ms": r.ui_cpu, "process_cpu_ms": r.process_cpu, "cpu_ms_per_frame": r.process_cpu / frames,
        "jobs": r.jobs, "wasted_jobs": r.wasted_jobs, "cancelled_jobs": r.cancelled_jobs, "preview_jobs": r.preview_jobs, "uploaded_mb": r.uploaded_mb,
        "gop": {"hits": r.gop.hits, "misses": r.gop.misses, "seeks": r.gop.seeks, "decoded": r.gop.decoded, "evicted": r.gop.evicted, "skipped": r.gop.skipped, "decode_ms": r.gop.decode_ns as f64 / 1e6},
        "loadavg": r.load, "preroll_ms": r.preroll_ms,
    })
}

// ------------------------------------------------------------------------------------ main

struct Args {
    scenarios: Vec<String>,
    res: Vec<(String, f32)>,
    gpu: bool,
    seconds: f64,
    refresh: f64,
    workers: usize,
    json: Option<String>,
    repeat: usize,
}

fn parse_args() -> Args {
    let mut a = Args {
        scenarios: vec![],
        res: vec![("full".into(), 1.0), ("half".into(), 0.5)],
        gpu: true,
        seconds: 8.0,
        refresh: 60.0,
        workers: FrameServer::default_workers(),
        json: None,
        repeat: 1,
    };
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        match x.as_str() {
            "--scenario" | "-s" => a.scenarios.extend(it.next().unwrap_or_default().split(',').map(str::to_string)),
            "--res" => {
                a.res = it
                    .next()
                    .unwrap_or_default()
                    .split(',')
                    .map(|r| match r {
                        "half" => ("half".to_string(), 0.5),
                        "quarter" => ("quarter".to_string(), 0.25),
                        _ => ("full".to_string(), 1.0),
                    })
                    .collect()
            }
            "--cpu" => a.gpu = false,
            "--gpu" => a.gpu = true,
            "--seconds" => a.seconds = it.next().and_then(|v| v.parse().ok()).unwrap_or(8.0),
            "--refresh" => a.refresh = it.next().and_then(|v| v.parse().ok()).unwrap_or(60.0),
            "--workers" => a.workers = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.workers),
            "--repeat" => a.repeat = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--json" => a.json = it.next(),
            "--help" | "-h" => {
                println!(
                    "bench_playback [--scenario h264-1080,stack3,stack3-blend,stack3-fx,h264-2160,hevc-2160,vp9-2160,av1-2160,demo,after-preview,seek-storm] [--res full,half] [--cpu|--gpu] [--seconds 8] [--refresh 60] [--workers N] [--repeat N] [--json out.json]"
                );
                std::process::exit(0);
            }
            other => eprintln!("ignoring argument {other}"),
        }
    }
    if a.scenarios.is_empty() {
        a.scenarios = ["h264-1080", "stack3", "stack3-blend", "stack3-fx", "h264-2160", "hevc-2160", "demo", "after-preview", "seek-storm"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    }
    a
}

/// Build the session for a scenario (None when its fixtures are unavailable).
pub fn scenario_session(name: &str) -> Option<(Session, ItemId)> {
    let mut s = Session::default();
    let seq = match name {
        "h264-1080" | "seek-storm" => {
            let a = import(&mut s, &fixture("a1080.mp4")?);
            build_sequence(&mut s, 1920, 1080, &[(a, 100.0, None, 0.0, 100.0)], &[], 20.0)
        }
        "stack3" | "stack3-blend" | "stack3-fx" => {
            let (a, b, c) = (fixture("a1080.mp4")?, fixture("b1080.mp4")?, fixture("c1080.mp4")?);
            let (a, b, c) = (import(&mut s, &a), import(&mut s, &b), import(&mut s, &c));
            let seq = build_sequence(
                &mut s,
                1920,
                1080,
                &[(a, 100.0, None, 0.0, 100.0), (b, 60.0, Some((700.0, 420.0)), 0.0, 70.0), (c, 40.0, Some((1450.0, 760.0)), 12.0, 85.0)],
                &[],
                20.0,
            );
            if name == "stack3-blend" {
                // V2 in Screen, V3 in Overlay
                s.edit("blend modes", |p, _| {
                    let q = p.sequence_mut(seq).expect("seq");
                    for (track, mode) in [(1, "Screen"), (2, "Overlay")] {
                        let i = filmcraft_project::effect::BLEND_MODES.iter().position(|b| *b == mode).expect("blend mode") as u32;
                        for it in &mut q.video_tracks[track].items {
                            if let Some(b) = it.effect_mut("opacity").and_then(|o| o.params.get_mut("blend")) {
                                b.value = ParamValue::Choice(i);
                            }
                        }
                    }
                    Ok(())
                })
                .ok()?;
            }
            if name == "stack3-fx" {
                // V2: Brightness & Contrast + Gaussian Blur; V3: Tint
                s.edit("effects", |p, _| {
                    let q = p.sequence_mut(seq).expect("seq");
                    let fx: [(usize, &str, &[(&str, f64)]); 3] = [
                        (1, "brightness_contrast", &[("brightness", 12.0), ("contrast", 25.0)]),
                        (1, "gaussian_blur", &[("blurriness", 8.0)]),
                        (2, "tint", &[("amount", 70.0)]),
                    ];
                    for (track, id, params) in fx {
                        for it in &mut q.video_tracks[track].items {
                            let mut e = find_effect(id).expect("effect").instance();
                            for (k, v) in params {
                                if let Some(x) = e.params.get_mut(*k) {
                                    x.value = ParamValue::Float(*v);
                                }
                            }
                            it.effects.push(e);
                        }
                    }
                    Ok(())
                })
                .ok()?;
            }
            seq
        }
        "h264-2160" | "seek-storm-2160" => {
            let a = import(&mut s, &fixture("a2160.mp4")?);
            build_sequence(&mut s, 3840, 2160, &[(a, 100.0, None, 0.0, 100.0)], &[], 10.0)
        }
        "hevc-2160" | "seek-storm-hevc-2160" => {
            let a = import(&mut s, &fixture("hevc2160.mp4")?);
            build_sequence(&mut s, 3840, 2160, &[(a, 100.0, None, 0.0, 100.0)], &[], 10.0)
        }
        "vp9-2160" => {
            let a = import(&mut s, &fixture("vp92160.webm")?);
            build_sequence(&mut s, 3840, 2160, &[(a, 100.0, None, 0.0, 100.0)], &[], 10.0)
        }
        "av1-2160" => {
            let a = import(&mut s, &fixture("av12160.mp4")?);
            build_sequence(&mut s, 3840, 2160, &[(a, 100.0, None, 0.0, 100.0)], &[], 10.0)
        }
        "after-preview" => {
            let a = import(&mut s, &fixture("a1080.mp4")?);
            let seq = build_sequence(&mut s, 1920, 1080, &[(a, 100.0, None, 0.0, 100.0)], &["lumetri", "sharpen", "levels", "tint"], 20.0);
            s.edit("marks", |p, _| {
                let q = p.sequence_mut(seq).expect("seq");
                q.mark_in = Some(Tick::ZERO);
                q.mark_out = Some(q.settings.frame_rate.tick_of(8 * 24));
                Ok(())
            })
            .ok()?;
            seq
        }
        "demo" => {
            s.execute("file.openDemoProject", json!({})).ok()?;
            s.state.active_sequence?
        }
        _ => {
            eprintln!("unknown scenario {name}");
            return None;
        }
    };
    Some((s, seq))
}

/// `bench_playback` / `cargo xtask bench-playback`.
pub fn cli_main() {
    let args = parse_args();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!(
        "FilmCraft playback bench: {} path, {} frame workers, {} cores, refresh {} Hz, {} s per play; load avg {}",
        if args.gpu { "GPU" } else { "CPU" },
        args.workers,
        cores,
        args.refresh,
        args.seconds,
        load_avg()
    );
    println!(
        "lat = queue→ready per job, svc = worker time per job, cpu/j = worker thread CPU, src/j = source fetch (decode) wall, srcC/j = its thread CPU,\nui = present time on the UI thread (GPU upload+draw / texture conversion), cpu ms/f = process CPU per due frame, cores = CPU cores that rate needs at the sequence fps,\nseeks/dec = decoder restarts / samples decoded, waste = finished jobs for frames never due, canc = jobs cancelled while running (all times ms)\n"
    );
    print_header();
    let mut out = Vec::new();
    for name in &args.scenarios {
        for (res_name, scale) in &args.res {
            if name == "seek-storm" && res_name != "full" && args.res.len() > 1 {
                continue;
            }
            let Some((mut s, seq)) = scenario_session(name) else {
                println!("{name}: skipped (fixtures unavailable: is ffmpeg installed?)");
                continue;
            };
            let fps = s.project.sequence(seq).map(|q| q.settings.frame_rate.as_f64()).unwrap_or(24.0);
            for rep_i in 0..args.repeat {
                // A fresh frame server per run so caches start cold, as after opening a project.
                let server = FrameServer::new(s.media.clone(), s.services.clone(), s.previews.clone(), args.workers);
                server.set_profiling(true);
                let bench = Bench { server, refresh_hz: args.refresh, seconds: args.seconds, draft: false };
                let mut display = Display::new(args.gpu);
                if args.gpu && display.gpu.is_none() {
                    eprintln!("no GPU adapter; using the CPU path");
                }
                let path = if display.gpu.is_some() { "gpu" } else { "cpu" };
                let tag = |l: &str| if args.repeat > 1 { format!("{name} {res_name} {l} #{}", rep_i + 1) } else { format!("{name} {res_name} {l}") };
                let mut reports = Vec::new();
                match name.as_str() {
                    "seek-storm" => {
                        let mut r = bench.seek_storm(&s, seq, &mut display, *scale, 40, Duration::from_millis(150));
                        r.label = tag("seek");
                        reports.push(r);
                    }
                    "after-preview" => {
                        // Live play (effects rendered per frame), render previews, then play twice.
                        reports.push(bench.play(&s, seq, &mut display, *scale, Tick::ZERO, &tag("live")));
                        let t0 = Instant::now();
                        // every segment, not only red ones: the bench compares playing previews with playing live
                        match s.execute("sequence.renderInToOut", json!({"wait": true})) {
                            Ok(_) => {
                                eprintln!("  rendered previews in {:.1}s (load {})", t0.elapsed().as_secs_f64(), load_avg());
                                reports.push(bench.play(&s, seq, &mut display, *scale, Tick::ZERO, &tag("1st after")));
                                reports.push(bench.play(&s, seq, &mut display, *scale, Tick::ZERO, &tag("2nd after")));
                            }
                            Err(e) => eprintln!("  rendering previews failed, so no runs after it: {e}"),
                        }
                        s.previews.delete(None);
                    }
                    _ => reports.push(bench.play(&s, seq, &mut display, *scale, Tick::ZERO, &tag("play"))),
                }
                for r in &reports {
                    print_row(r, fps);
                    out.push(to_json(r, name, res_name, path));
                }
            }
        }
    }
    if let Some(p) = args.json {
        let doc = json!({"cores": cores, "workers": args.workers, "refresh_hz": args.refresh, "seconds": args.seconds, "runs": out});
        if let Err(e) = std::fs::write(&p, serde_json::to_string_pretty(&doc).unwrap_or_default()) {
            eprintln!("{p}: {e}");
        }
    }
}

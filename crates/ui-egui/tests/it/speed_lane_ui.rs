//! Task 6: Show and edit Speed (`time_remap` ▸ `speed`) directly on video clips in the Timeline,
//! staying in sync with Effect Controls and keeping drags anchored to one key as clip length changes.

use crate::support::{Drive, Launch, builder, demo_session, driver, with_shots};
use filmcraft_project::{ClipId, Interpolation, TrackItem};
use filmcraft_time::Tick;
use serde_json::json;

driver!(Driver);

struct Pair {
    video: u64,
    audio: u64,
    second_video: u64,
}

impl Driver {
    fn demo(panels: &[&str]) -> (Self, Pair) {
        let mut d = Driver::open(demo_session(), with_shots(builder().with_size(egui::vec2(1600.0, 1100.0))));
        let seq = d.exec("sequence.inspect", json!({}));
        let v0 = &seq["video"][0]["items"][0];
        let v1 = &seq["video"][0]["items"][1];
        let a0 = seq["audio"][0]["items"].as_array().unwrap().iter().find(|a| a["link"] == v0["link"]).expect("linked audio").clone();
        let pair = Pair { video: v0["clip"].as_u64().unwrap(), audio: a0["clip"].as_u64().unwrap(), second_video: v1["clip"].as_u64().unwrap() };
        for panel in panels {
            d.ok("ui.panel.show", json!({"panel": panel}));
        }
        d.frames(3);
        (d, pair)
    }

    fn find(&mut self, id: &str) -> Option<[f64; 4]> {
        self.frames(2);
        self.element_rect(id)
    }

    fn rect(&mut self, id: &str) -> [f64; 4] {
        self.find(id).unwrap_or_else(|| panic!("no element {id}"))
    }

    fn click(&mut self, id: &str) {
        self.rect(id);
        self.ok("ui.click", json!({"id": id}));
        self.frames(3);
    }

    fn item(&self, clip: u64) -> TrackItem {
        self.harness.state().session.active_sequence().unwrap().find_item(ClipId(clip)).unwrap().1.clone()
    }

    fn speed_keys(&self, clip: u64) -> Vec<(i64, f64, Interpolation)> {
        let it = self.item(clip);
        let p = it.effect("time_remap").unwrap().param("speed").unwrap();
        p.keyframes.iter().map(|k| (k.time.0, k.value.as_f64().unwrap(), k.interp)).collect()
    }

    fn drag_steps(&mut self, from: (f64, f64), by: (f64, f64), steps: usize) {
        self.ok("ui.drag", json!({"from": {"x": from.0, "y": from.1}, "to": {"x": from.0 + by.0, "y": from.1 + by.1}, "steps": steps}));
        self.frames(3);
    }

    fn open_speed_lane(&mut self, clip: u64) {
        self.ok("ui.click", json!({"id": format!("timeline.clip.{clip}"), "button": "right"}));
        self.frames(3);
        let menu = self.rect("timeline.clipMenu.clip.showKeyframes");
        self.ok("ui.move", json!({"x": menu[0] + menu[2] / 2.0, "y": menu[1] + menu[3] / 2.0}));
        self.frames(4);
        self.click("timeline.clipMenu.clipKeyframes.speed");
        self.frames(3);
    }
}

fn centre(r: [f64; 4]) -> (f64, f64) {
    (r[0] + r[2] / 2.0, r[1] + r[3] / 2.0)
}

#[test]
fn speed_lane_round_trip() {
    let (mut d, pair) = Driver::demo(&["EffectControls"]);
    // Select video clip and open Time Remapping in Effect Controls so both views are visible.
    d.exec("timeline.select", json!({"clips": [pair.video]}));
    d.frames(3);
    // Capture un-ramped baseline picture at 60% of the clip (past the ramp peak) before editing.
    let orig_it = d.item(pair.video);
    let rate = d.harness.state().session.sequence_rate();
    let mid_t = rate.snap(orig_it.start + Tick((orig_it.duration.0 * 3) / 5));
    let baseline_mid = d.harness.state().session.render_program_at(0.25, mid_t).unwrap().over_black_rgba8();

    // Open the on-clip Speed lane via the Clip Keyframes context submenu.
    d.open_speed_lane(pair.video);
    let line_id = format!("timeline.clip.{}.speed", pair.video);
    let clip_rect = d.rect(&format!("timeline.clip.{}", pair.video));
    let (_, line_y) = centre(d.rect(&line_id));

    // Place 3 speed keys directly on the clip with the Pen tool (clear of the demo's opening fade-in).
    d.ok("ui.set", json!({"tool": "Pen"}));
    for frac in [0.25, 0.50, 0.75] {
        d.ok("ui.click", json!({"x": clip_rect[0] + clip_rect[2] * frac, "y": line_y}));
        d.frames(3);
    }
    let keys_initial = d.speed_keys(pair.video);
    assert_eq!(keys_initial.len(), 3, "expected 3 speed keys after Pen clicks: {keys_initial:?}");
    // Verify all 3 keys appear on the clip AND in Effect Controls.
    for i in 0..3 {
        d.rect(&format!("{line_id}.kf.{i}"));
    }
    let ec_count = keys_initial.iter().filter(|(mt, _, _)| d.find(&format!("effectControls.time_remap.speed.keyframe.{mt}")).is_some()).count();
    assert_eq!(ec_count, 3, "Effect Controls must show all 3 speed keys");

    // Drag the middle key through 10 pointer updates (upward to increase speed, shortening the clip).
    d.ok("ui.set", json!({"tool": "Selection"}));
    let mid_kf_rect = d.rect(&format!("{line_id}.kf.1"));
    let dur_before = d.item(pair.video).duration;
    d.drag_steps(centre(mid_kf_rect), (6.0, -14.0), 10);

    let keys_dragged = d.speed_keys(pair.video);
    assert_eq!(keys_dragged.len(), 3, "10-step drag must stay anchored to one key and keep 3 keys: {keys_dragged:?}");
    assert!(keys_dragged[1].1 > 120.0, "middle key speed should rise during upward drag: {:?}", keys_dragged[1]);
    let dur_after = d.item(pair.video).duration;
    assert!(dur_after < dur_before, "raising speed must shorten the clip: {dur_before:?} -> {dur_after:?}");
    assert_eq!(d.item(pair.audio).duration, dur_after, "linked camera audio follows clip length");
    for i in 0..3 {
        d.rect(&format!("{line_id}.kf.{i}"));
    }
    let ec_after_drag = keys_dragged.iter().filter(|(mt, _, _)| d.find(&format!("effectControls.time_remap.speed.keyframe.{mt}")).is_some()).count();
    assert_eq!(ec_after_drag, 3, "Effect Controls must agree with all 3 keys after drag");

    // Change easing on the first and middle keys through the on-clip keyframe context menu.
    for idx in [0usize, 1] {
        d.ok("ui.click", json!({"id": format!("{line_id}.kf.{idx}"), "button": "right"}));
        d.frames(3);
        d.click(&format!("{line_id}.kf.{idx}.interp.bezier"));
    }
    let keys_eased = d.speed_keys(pair.video);
    assert_eq!(keys_eased[0].2, Interpolation::Bezier);
    assert_eq!(keys_eased[1].2, Interpolation::Bezier);

    // Measure actual rendered picture mid-ramp: must reflect the ramped source time (not inert!).
    let ramped_it = d.item(pair.video);
    let probe_t = mid_t.min(rate.snap((ramped_it.end() - Tick(1)).max(ramped_it.start)));
    let baseline_probe = if probe_t == mid_t {
        baseline_mid
    } else {
        // Compute what un-ramped 100% would show at `probe_t`
        let un_ramped_mt = orig_it.source_in + (probe_t - orig_it.start);
        let src = d.harness.state().session.media.provider(d.harness.state().session.project.clone(), d.harness.state().session.services.clone());
        filmcraft_render::render_item(&d.harness.state().session.project, orig_it.item, un_ramped_mt, 0.25, &src).unwrap().over_black_rgba8()
    };
    assert_ne!(
        rate.frame_at(ramped_it.source_time_at(probe_t)),
        rate.frame_at(orig_it.source_in + (probe_t - orig_it.start)),
        "mid-ramp source frame must diverge from 100% playback"
    );
    let ramped_mid = d.harness.state().session.render_program_at(0.25, probe_t).unwrap().over_black_rgba8();
    assert_ne!(ramped_mid, baseline_probe, "rendered picture mid-ramp must change when speed curve changes");

    // Remove the middle key via context menu, then undo once to restore all 3 keys.
    d.ok("ui.click", json!({"id": format!("{line_id}.kf.1"), "button": "right"}));
    d.frames(3);
    d.click(&format!("{line_id}.kf.1.delete"));
    assert_eq!(d.speed_keys(pair.video).len(), 2, "delete must remove one key");
    d.exec("edit.undo", json!({}));
    d.frames(3);
    assert_eq!(d.speed_keys(pair.video), keys_eased, "one undo restores deleted key and eased ramp");

    // Edge case 1: Last playable frame keying stays reachable and visible in both views.
    let it_now = d.item(pair.video);
    let last_frame = rate.snap((it_now.end() - Tick(1)).max(it_now.start));
    d.exec("effects.addKeyframe", json!({"clip": pair.video, "effect": "time_remap", "param": "speed", "time": last_frame.0}));
    d.frames(3);
    let keys_last = d.speed_keys(pair.video);
    assert_eq!(keys_last.len(), 4, "keyframe on last playable frame must be added");
    let last_mt = keys_last.last().unwrap().0;
    d.rect(&format!("{line_id}.kf.3"));
    assert!(d.find(&format!("effectControls.time_remap.speed.keyframe.{last_mt}")).is_some(), "last-frame key visible in Effect Controls");

    // Edge case 2: Reverse constant-speed clip supports Speed lane keying and dragging.
    d.exec("timeline.select", json!({"clips": [pair.second_video]}));
    d.exec("clip.speedDuration", json!({"clips": [pair.second_video], "speed": 100, "reverse": true, "ripple": false}));
    d.frames(3);
    d.open_speed_lane(pair.second_video);
    let rev_line = format!("timeline.clip.{}.speed", pair.second_video);
    let rev_rect = d.rect(&format!("timeline.clip.{}", pair.second_video));
    let (_, rev_y) = centre(d.rect(&rev_line));
    d.ok("ui.set", json!({"tool": "Pen"}));
    d.ok("ui.click", json!({"x": rev_rect[0] + rev_rect[2] * 0.5, "y": rev_y}));
    d.frames(3);
    assert_eq!(d.speed_keys(pair.second_video).len(), 1, "reverse clip accepts speed keyframes on clip");
    let rev_dur0 = d.item(pair.second_video).duration;
    d.ok("ui.set", json!({"tool": "Selection"}));
    let rev_kf = d.rect(&format!("{rev_line}.kf.0"));
    d.drag_steps(centre(rev_kf), (0.0, -12.0), 6);
    assert!(d.item(pair.second_video).duration < rev_dur0, "dragging speed key on reverse clip changes duration");

    // Edge case 3: Frozen clip (Frame Hold) must NOT expose an inert Speed curve on the clip.
    d.exec("clip.frameHoldOptions", json!({"clips": [pair.second_video], "holdOn": "in"}));
    d.frames(3);
    assert!(d.item(pair.second_video).frame_hold.is_some());
    assert!(d.find(&rev_line).is_none(), "frozen clip must not show an inert editable Speed curve");
}

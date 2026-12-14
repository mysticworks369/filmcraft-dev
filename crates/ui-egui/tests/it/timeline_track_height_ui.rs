//! Headless UI tests of changing track heights by dragging the lines between track headers,
//! including the outer edges: the top of the highest video track and the bottom of the last audio
//! track.

use crate::support::{Drive, Launch, builder, demo_session, driver};
use filmcraft_ui_egui::FilmcraftApp;
use serde_json::json;

driver!(Driver);

impl Driver {
    fn demo() -> Self {
        let mut d = Driver::open(demo_session(), builder().with_size(egui::vec2(1600.0, 1400.0)));
        // short enough that every track is in view, with empty space above and below them
        d.ok("ui.set", json!({"timeline": {"videoTrackHeight": 24.0, "audioTrackHeight": 24.0}}));
        d.frames(3);
        d
    }

    fn app(&self) -> &FilmcraftApp {
        self.harness.state()
    }

    fn track_heights(&self) -> (Vec<f32>, Vec<f32>) {
        let seq = self.app().session.active_sequence().unwrap();
        let v = &self.app().ui.timeline;
        let vh = seq.video_tracks.iter().map(|t| v.track_height(t.id, filmcraft_project::TrackKind::Video)).collect();
        let ah = seq.audio_tracks.iter().map(|t| v.track_height(t.id, filmcraft_project::TrackKind::Audio)).collect();
        (vh, ah)
    }

    fn heights(&self) -> (f32, f32) {
        let (vh, ah) = self.track_heights();
        (*vh.last().unwrap(), *ah.last().unwrap())
    }

    /// Drag from the middle of the element `id` by `dy` points.
    fn drag(&mut self, id: &str, fy: f32, dy: f32) {
        let v = self.ok("ui.elements", json!({"prefix": id}));
        let e = v.as_array().unwrap().iter().find(|e| e["id"] == json!(id)).unwrap_or_else(|| panic!("no element {id}")).clone();
        let r: Vec<f32> = e["rect"].as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect();
        let (x, y) = (r[0] + r[2] / 2.0, r[1] + r[3] * fy);
        self.ok("ui.drag", json!({"from": {"x": x, "y": y}, "to": {"x": x, "y": y + dy}}));
        self.frames(3);
    }

    fn labels(&self) -> (String, String) {
        let seq = self.app().session.active_sequence().unwrap();
        (format!("V{}", seq.video_tracks.len()), format!("A{}", seq.audio_tracks.len()))
    }
}

#[test]
fn the_top_edge_of_the_highest_video_track_resizes_the_video_tracks() {
    let mut d = Driver::demo();
    let (top, _) = d.labels();
    let (v0, a0) = d.heights();
    // dragging the outer edge up makes the video tracks taller, as the line below it does
    d.drag(&format!("timeline.track.{top}.resizeTop"), 0.5, -15.0);
    let (v1, a1) = d.heights();
    assert!(v1 > v0 + 5.0, "video tracks grow: {v0} -> {v1}");
    assert_eq!(a1, a0, "audio tracks are left alone");
    // and down makes them shorter again
    d.drag(&format!("timeline.track.{top}.resizeTop"), 0.5, 15.0);
    assert!(d.heights().0 < v1 - 5.0);
    // the line below it still works the same way
    let v2 = d.heights().0;
    d.drag(&format!("timeline.track.{top}.resize"), 0.5, -15.0);
    assert!(d.heights().0 > v2 + 5.0);
}

#[test]
fn the_bottom_edge_of_the_last_audio_track_resizes_the_audio_tracks_from_either_side_of_the_line() {
    let mut d = Driver::demo();
    let (_, last) = d.labels();
    let id = format!("timeline.track.{last}.resize");
    let (v0, a0) = d.heights();
    // from just past the line, in the empty space below the last track
    d.drag(&id, 0.9, 15.0);
    let (v1, a1) = d.heights();
    assert!(a1 > a0 + 5.0, "audio tracks grow: {a0} -> {a1}");
    assert_eq!(v1, v0, "video tracks are left alone");
    // and from just inside it
    d.drag(&id, 0.1, -15.0);
    assert!(d.heights().1 < a1 - 5.0);
}

/// Every shape drawn this frame, flattened.
fn flat_shapes(d: &Driver) -> Vec<egui::Shape> {
    fn walk(s: &egui::Shape, out: &mut Vec<egui::Shape>) {
        match s {
            egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
            other => out.push(other.clone()),
        }
    }
    let mut out = Vec::new();
    d.harness.output().shapes.iter().for_each(|c| walk(&c.shape, &mut out));
    out
}

fn rect_of(d: &mut Driver, id: &str) -> egui::Rect {
    let v = d.ok("ui.elements", json!({"prefix": id}));
    let e = v.as_array().unwrap().iter().find(|e| e["id"] == json!(id)).unwrap_or_else(|| panic!("no element {id}")).clone();
    let r: Vec<f32> = e["rect"].as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect();
    egui::Rect::from_min_size(egui::pos2(r[0], r[1]), egui::vec2(r[2], r[3]))
}

// Regression test for #703: the lines between the timeline's tracks were drawn in the timeline's own
// background colour, so they were invisible, and nothing marked the top of the highest video track.
#[test]
fn timeline_draws_visible_lines_between_tracks_and_above_the_top_video_track() {
    let mut d = Driver::demo();
    let (top, _) = d.labels();
    let separator = d.app().tokens.separator;
    let ruler = rect_of(&mut d, "timeline.ruler");
    let top_edge = rect_of(&mut d, &format!("timeline.track.{top}.resizeTop"));
    let seq = d.app().session.active_sequence().unwrap();
    let tracks = seq.video_tracks.len() + seq.audio_tracks.len();
    // horizontal separator lines across the track area (the headers' own lines start left of the ruler)
    let mut ys: Vec<f32> = flat_shapes(&d)
        .into_iter()
        .filter_map(|s| match s {
            egui::Shape::LineSegment { points, stroke }
                if stroke.color == separator
                    && points[0].y == points[1].y
                    && points[0].x >= ruler.min.x - 1.0
                    && points[1].x - points[0].x > 200.0
                    && points[0].y > ruler.max.y =>
            {
                Some(points[0].y)
            }
            _ => None,
        })
        .collect();
    ys.sort_by(f32::total_cmp);
    ys.dedup_by(|a, b| (*a - *b).abs() < 0.1);
    assert!(ys.len() > tracks, "a line under each of the {tracks} tracks and one above the top video track, found {ys:?}");
    let first = ys[0];
    assert!((first - top_edge.center().y).abs() < 1.5, "the first line ({first}) is at the top edge of the highest video track ({})", top_edge.center().y);
}

// Regression test for #703: the playhead's head spanned the whole ruler and covered the markers and
// the timecode labels; it must be a short head on the tick row at the bottom of the ruler.
#[test]
fn playhead_head_is_short_and_sits_on_the_ruler_tick_row() {
    let mut d = Driver::demo();
    let playhead = d.app().tokens.playhead;
    let ruler = rect_of(&mut d, "timeline.ruler");
    let heads: Vec<egui::Rect> = flat_shapes(&d)
        .into_iter()
        .filter_map(|s| match s {
            egui::Shape::Path(p) if p.fill == playhead && p.points.len() == 5 => Some(egui::Rect::from_points(&p.points)),
            _ => None,
        })
        .filter(|r| r.max.y <= ruler.max.y + 1.0 && r.min.y >= ruler.min.y)
        .collect();
    assert_eq!(heads.len(), 1, "one playhead head over the ruler: {heads:?}");
    let head = heads[0];
    assert!(head.height() <= 14.0, "the head is {} tall, ruler is {}", head.height(), ruler.height());
    assert!(
        head.min.y >= ruler.max.y - 14.0,
        "the head starts at y={}, leaving the ruler's marker and label rows (above y={}) clear",
        head.min.y,
        ruler.max.y - 14.0
    );
}

/// Task 9: Dragging one track's line resizes only that track; sibling tracks keep their heights,
/// the per-track heights survive save + reopen, and "All tracks" still resizes all 3.
#[test]
fn dragging_a_line_resizes_only_the_track_it_belongs_to() {
    let mut d = Driver::demo();
    // Ensure at least 3 video and 3 audio tracks exist.
    {
        let seq = d.app().session.active_sequence().unwrap();
        let add_v = 3usize.saturating_sub(seq.video_tracks.len());
        let add_a = 3usize.saturating_sub(seq.audio_tracks.len());
        if add_v > 0 || add_a > 0 {
            d.ok("engine.execute", json!({"command": "sequence.addTracks", "params": {"video": add_v, "audio": add_a}}));
        }
    }
    d.ok("ui.set", json!({"timeline": {"videoTrackHeight": 32.0, "audioTrackHeight": 32.0}}));
    d.frames(3);
    let (v0, a0) = d.track_heights();
    assert!(v0.len() >= 3 && a0.len() >= 3);

    // Drag V2's top edge up: only V2 grows; V1 and V3 keep their height.
    d.drag("timeline.track.V2.resize", 0.5, -24.0);
    let (v1, a1) = d.track_heights();
    assert!(v1[1] > v0[1] + 10.0, "V2 grew: {} -> {}", v0[1], v1[1]);
    assert_eq!(v1[0], v0[0], "V1 unchanged");
    assert_eq!(v1[2], v0[2], "V3 unchanged");
    assert_eq!(a1, a0, "audio tracks unchanged");

    // Drag A2's bottom edge down: only A2 grows; A1 and A3 keep their height.
    d.drag("timeline.track.A2.resize", 0.5, 24.0);
    let (v2, a2) = d.track_heights();
    assert_eq!(v2, v1, "video tracks unchanged");
    assert!(a2[1] > a0[1] + 10.0, "A2 grew: {} -> {}", a0[1], a2[1]);
    assert_eq!(a2[0], a0[0], "A1 unchanged");
    assert_eq!(a2[2], a0[2], "A3 unchanged");

    // Save project and reopen in a fresh Driver: per-track heights survive.
    let dir = std::env::temp_dir().join(format!("filmcraft-track-heights-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("heights.fcproj");
    d.frames(2);
    d.ok("engine.execute", json!({"command": "file.save", "params": {"path": path.to_string_lossy()}}));

    let mut reopen = filmcraft_engine::Session::default();
    reopen.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let mut d2 = Driver::open(reopen, builder().with_size(egui::vec2(1600.0, 1400.0)));
    d2.frames(3);
    let (vr, ar) = d2.track_heights();
    assert_eq!(vr, v2, "video per-track heights survive reopen");
    assert_eq!(ar, a2, "audio per-track heights survive reopen");

    // "Expand All Tracks" and "Minimize All Tracks" still resize all tracks together.
    d2.ok("ui.menu.invoke", json!({"id": "timeline.expandAllTracks"}));
    d2.frames(2);
    let (ve, ae) = d2.track_heights();
    assert!(ve.iter().all(|&h| h == 120.0), "all video tracks expanded: {ve:?}");
    assert!(ae.iter().all(|&h| h == 120.0), "all audio tracks expanded: {ae:?}");

    d2.ok("ui.menu.invoke", json!({"id": "timeline.minimizeAllTracks"}));
    d2.frames(2);
    let (vm, am) = d2.track_heights();
    assert!(vm.iter().all(|&h| h < 40.0), "all video tracks minimized: {vm:?}");
    assert!(am.iter().all(|&h| h < 40.0), "all audio tracks minimized: {am:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn footer_slider_and_shift_drag_resize_all_tracks_together() {
    let mut d = Driver::demo();
    d.ok("engine.execute", json!({"command": "sequence.addTracks", "params": {"video": 1, "audio": 1}}));
    d.frames(3);

    // 1. Plain drag resizes ONLY V1; V2 and audio tracks stay untouched.
    let (v0, a0) = d.track_heights();
    d.drag("timeline.track.V1.resize", 0.5, -20.0);
    let (v1, a1) = d.track_heights();
    assert!(v1[0] > v0[0] + 10.0, "plain drag grew V1: {} -> {}", v0[0], v1[0]);
    assert_eq!(v1[1], v0[1], "V2 unchanged on plain drag");
    assert_eq!(a1, a0, "audio tracks unchanged on plain drag");

    // 2. Shift+Drag on V1's resize edge scales ALL tracks together while keeping relative heights.
    let edge = rect_of(&mut d, "timeline.track.V1.resize");
    let from = edge.center();
    let to = egui::pos2(from.x, from.y - 20.0);
    let mods = egui::Modifiers::SHIFT;
    d.harness.input_mut().events.push(egui::Event::ModifiersChanged(mods));
    d.harness.input_mut().events.push(egui::Event::PointerMoved(from));
    d.frames(1);
    d.harness.input_mut().events.push(egui::Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: mods });
    d.frames(1);
    for i in 1..=5 {
        let f = i as f32 / 5.0;
        d.harness.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(from.x, from.y + (to.y - from.y) * f)));
        d.frames(1);
    }
    d.harness.input_mut().events.push(egui::Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: mods });
    d.harness.input_mut().events.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
    d.frames(3);
    let (v2, a2) = d.track_heights();
    assert!(v2[0] > v1[0] + 8.0 && v2[1] > v1[1] + 8.0, "Shift+Drag grew all video tracks: {v1:?} -> {v2:?}");
    assert!(a2[0] > a1[0] + 8.0 && a2[1] > a1[1] + 8.0, "Shift+Drag grew all audio tracks: {a1:?} -> {a2:?}");

    // 3. Footer + / − buttons step all tracks together.
    let plus = rect_of(&mut d, "timeline.trackHeight.plus");
    d.ok("ui.click", json!({"x": plus.center().x, "y": plus.center().y}));
    d.frames(2);
    let (v3, a3) = d.track_heights();
    assert!(v3[0] > v2[0] + 5.0 && a3[0] > a2[0] + 5.0, "footer + grew all tracks");

    let minus = rect_of(&mut d, "timeline.trackHeight.minus");
    d.ok("ui.click", json!({"x": minus.center().x, "y": minus.center().y}));
    d.frames(2);
    let (v4, a4) = d.track_heights();
    assert!((v4[0] - v2[0]).abs() < 1.0 && (a4[0] - a2[0]).abs() < 1.0, "footer − reversed footer +");

    // 4. Footer Equalize clears per-track overrides so every track matches uniformly.
    let eq = rect_of(&mut d, "timeline.trackHeight.equalize");
    d.ok("ui.click", json!({"x": eq.center().x, "y": eq.center().y}));
    d.frames(2);
    let (veq, aeq) = d.track_heights();
    assert!((veq[0] - veq[1]).abs() < 0.5 && (veq[0] - aeq[0]).abs() < 0.5, "Equalize unified all tracks: {veq:?} / {aeq:?}");

    // 5. Footer slider smoothly resizes all tracks.
    let slider = rect_of(&mut d, "timeline.trackHeight.slider");
    d.ok("ui.click", json!({"x": slider.min.x + slider.width() * 0.8, "y": slider.center().y}));
    d.frames(2);
    let (vs, as_) = d.track_heights();
    assert!(vs[0] > 100.0 && as_[0] > 100.0 && (vs[0] - vs[1]).abs() < 0.5, "footer slider resized all tracks together: {vs:?} / {as_:?}");
}

/// With many audio tracks (A1..A8), scrolling down leaves generous empty space below the last
/// audio track above the Mix bar so the user can freely drag A8's bottom edge to make it taller.
#[test]
fn bottom_audio_track_scrolls_past_end_and_resizes_freely() {
    let mut d = Driver::open(demo_session(), builder().with_size(egui::vec2(1400.0, 1100.0)));
    {
        let seq = d.app().session.active_sequence().unwrap();
        let add_a = 8usize.saturating_sub(seq.audio_tracks.len());
        if add_a > 0 {
            d.ok("engine.execute", json!({"command": "sequence.addTracks", "params": {"video": 0, "audio": add_a}}));
        }
    }
    d.ok("ui.set", json!({"timeline": {"videoTrackHeight": 36.0, "audioTrackHeight": 40.0}}));
    d.frames(3);

    // Scroll all the way to the bottom of the audio pane.
    d.harness.state_mut().ui.timeline.a_scroll = 10_000.0;
    d.frames(3);
    let layout = d.app().tl.layout.clone().expect("timeline layout");
    let a8_row = layout.rows.iter().rfind(|r| r.kind == filmcraft_project::TrackKind::Audio).expect("A8 row");
    let audio_bottom = layout.content.max.y - 34.0; // MASTER_H
    assert!(
        a8_row.rect.min.y >= layout.split_y && audio_bottom - a8_row.rect.max.y >= 60.0,
        "scrolling past A8 must keep A8 visible with generous empty room below it above Mix (a8={:?}, split_y={}, audio_bottom={})",
        a8_row.rect,
        layout.split_y,
        audio_bottom
    );

    // Drag A8's bottom edge downward by 90 px: A8 grows freely while A1..A7 keep their heights.
    let (_, a_before) = d.track_heights();
    d.drag("timeline.track.A8.resize", 0.5, 90.0);
    let (_, a_after) = d.track_heights();
    assert!(a_after[7] > a_before[7] + 60.0, "A8 grew generously: {} -> {}", a_before[7], a_after[7]);
    assert_eq!(&a_after[..7], &a_before[..7], "A1..A7 heights unchanged");
}

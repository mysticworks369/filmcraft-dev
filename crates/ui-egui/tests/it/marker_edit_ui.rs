//! Headless UI tests of the Edit Marker dialog (#3023): double-clicking a marker on the Timeline
//! ruler opens it, OK applies the fields in one undo step, Cancel changes nothing.

use crate::support::{Drive, Launch, builder, demo_session, driver};
use serde_json::json;

driver!(Driver);

impl Driver {
    fn demo() -> Self {
        Self::open(demo_session(), builder().with_step_dt(1.0 / 60.0))
    }
    fn has_element(&mut self, id: &str) -> bool {
        self.ok("ui.elements", json!({"prefix": id})).as_array().is_some_and(|v| v.iter().any(|e| e["id"] == id))
    }

    fn marker(&self, id: u64) -> filmcraft_project::Marker {
        self.harness.state().session.active_sequence().unwrap().markers.iter().find(|m| m.id.0 == id).unwrap().clone()
    }

    /// One new marker at 2 s (the demo has others), and the Timeline focused.
    fn setup(&mut self) -> u64 {
        self.ok("ui.set", json!({"focused": "Timeline"}));
        let id = self.exec("markers.add", json!({"time": filmcraft_time::Tick::from_seconds_f64(2.0).0, "name": "First"}))["marker"].as_u64().unwrap();
        self.frames(4);
        id
    }

    fn click(&mut self, id: &str, count: u64) {
        self.ok("ui.click", json!({"id": id, "count": count}));
        self.frames(2);
    }

    fn type_into(&mut self, id: &str, text: &str) {
        self.click(id, 3);
        self.ok("ui.type", json!({"text": text}));
        self.frames(2);
    }
}

#[test]
fn double_clicking_a_marker_opens_the_dialog_and_ok_applies_the_fields() {
    let mut d = Driver::demo();
    let id = d.setup();
    let undo_before = d.harness.state().session.history.undo.len();
    assert!(!d.has_element("markerProperties.apply"), "no dialog before the double-click");
    d.click(&format!("timeline.marker.{id}"), 1);
    assert!(!d.has_element("markerProperties.apply"), "one click only moves the playhead");
    d.click(&format!("timeline.marker.{id}"), 2);
    assert!(d.has_element("markerProperties.apply"), "a double-click opens Edit Marker");
    d.type_into("markerProperties.name", "Renamed");
    d.type_into("markerProperties.comment", "A note");
    d.click("markerProperties.apply", 1);
    assert!(!d.has_element("markerProperties.apply"), "OK closes the dialog");
    let m = d.marker(id);
    assert_eq!((m.name.as_str(), m.comment.as_str()), ("Renamed", "A note"));
    assert_eq!(d.harness.state().session.history.undo.len(), undo_before + 1, "one OK is one undo step");
}

#[test]
fn cancel_leaves_the_marker_alone() {
    let mut d = Driver::demo();
    let id = d.setup();
    let before = d.marker(id);
    d.click(&format!("timeline.marker.{id}"), 2);
    d.type_into("markerProperties.name", "Nope");
    d.click("markerProperties.cancel", 1);
    assert!(!d.has_element("markerProperties.cancel"));
    assert_eq!(d.marker(id), before);
}

/// Renaming a marker keeps a duration the dialog cannot show exactly: one that is not a whole number
/// of frames, and one beyond the duration control's range.
#[test]
fn ok_keeps_a_duration_that_was_not_edited() {
    for ticks in [|frame: i64| frame * 10 + 1, |frame: i64| frame * 20_000_000] {
        let mut d = Driver::demo();
        let id = d.setup();
        let frame = d.harness.state().session.sequence_rate().tick_of(1).0;
        let want = filmcraft_time::Tick(ticks(frame));
        d.harness
            .state_mut()
            .session
            .edit_sequence("Set duration", |q, _, _| {
                q.markers.iter_mut().filter(|m| m.id.0 == id).for_each(|m| m.duration = want);
                Ok(())
            })
            .expect("set the duration");
        d.click(&format!("timeline.marker.{id}"), 2);
        d.type_into("markerProperties.name", "Renamed");
        d.click("markerProperties.apply", 1);
        let m = d.marker(id);
        assert_eq!((m.name.as_str(), m.duration), ("Renamed", want), "only the name changed");
    }
}

/// Unified markers overhaul:
/// - `M` drops on Sequence when no clip is selected, and on the selected clip when covered.
/// - Clip markers appear in Markers panel under both `All` and `Clip`, and clicking jumps playhead.
/// - 12-color curated filter bar filters both panel and timeline.
/// - Picking a color updates the default color for subsequent `M` presses.
/// - Dragging ruler & clip markers repositions them in 1 undo step.
/// - Double-clicking a clip marker opens Edit Marker (not Source monitor).
/// - Pressing Delete while a marker is selected removes only that marker, keeping the clip intact.
#[test]
fn markers_hotkey_panel_clip_scope_default_color_drag_and_delete() {
    let mut d = Driver::demo();
    d.exec("markers.clearAll", json!({}));
    d.ok("ui.panel.show", json!({"panel": "Markers"}));
    d.ok("ui.set", json!({"timeline": {"pps": 80.0, "videoTrackHeight": 56.0, "audioTrackHeight": 56.0}, "focused": "Timeline"}));
    d.frames(3);

    // Exactly 12 curated marker filter colors (6 primary/secondary hues x Light/Deep).
    let filter_ids: Vec<_> =
        d.ok("ui.elements", json!({"prefix": "markers.filter."})).as_array().unwrap().iter().filter_map(|e| e["id"].as_str().map(str::to_owned)).collect();
    assert_eq!(filter_ids.len(), 12, "12 curated marker filter swatches: {filter_ids:?}");

    // 1. With no clip selected, `M` drops a Sequence marker and highlights it.
    let rate = d.harness.state().session.sequence_rate();
    d.exec("timeline.select", json!({"clips": []}));
    d.exec("playhead.set", json!({"time": rate.tick_of(15).0}));
    d.frames(2);
    d.ok("ui.key", json!({"key": "M"}));
    d.frames(3);
    assert_eq!(d.harness.state().session.active_sequence().unwrap().markers.len(), 1);
    let seq_mid = d.harness.state().session.active_sequence().unwrap().markers[0].id.0;
    assert_eq!(d.harness.state().ui.selected_marker, Some(filmcraft_ui_egui::state::SelectedMarker::Sequence(seq_mid)));

    // 2. With a clip selected, `M` drops a Clip marker on that clip and lists it in Markers panel (`All` & `Clip`).
    let seq_info = d.exec("sequence.inspect", json!({}));
    let v_clip = seq_info["video"][0]["items"][0]["clip"].as_u64().unwrap();
    let v_start = d.harness.state().session.active_sequence().unwrap().find_item(filmcraft_project::ClipId(v_clip)).unwrap().1.start;
    d.exec("timeline.select", json!({"clips": [v_clip], "linked": false}));
    let clip_m_time = v_start + rate.tick_of(30);
    d.exec("playhead.set", json!({"time": clip_m_time.0}));
    d.frames(2);
    d.ok("ui.key", json!({"key": "M"}));
    d.frames(3);
    let clip_markers = &d.harness.state().session.active_sequence().unwrap().find_item(filmcraft_project::ClipId(v_clip)).unwrap().1.markers;
    assert_eq!(clip_markers.len(), 1, "M dropped a clip marker on the selected clip");
    let clip_mid = clip_markers[0].id.0;
    assert!(d.has_element(&format!("markers.row.{seq_mid}")), "All scope shows sequence marker");
    assert!(d.has_element(&format!("markers.row.{clip_mid}")), "All scope shows clip marker");

    // Switch to `Clip` scope: only clip marker shown; clicking row jumps playhead to that frame.
    d.click("markers.scope.Clip", 1);
    assert!(!d.has_element(&format!("markers.row.{seq_mid}")));
    assert!(d.has_element(&format!("markers.row.{clip_mid}")));
    d.exec("playhead.set", json!({"time": 0}));
    d.frames(2);
    d.click(&format!("markers.row.{clip_mid}"), 1);
    assert_eq!(d.harness.state().session.playhead(), clip_m_time, "clicking clip marker row jumps playhead");
    assert_eq!(d.harness.state().ui.selected_marker, Some(filmcraft_ui_egui::state::SelectedMarker::Clip { clip: v_clip, marker: clip_mid }));

    // 3. Double-clicking the clip marker on the timeline opens Edit Marker (renames & changes color -> becomes new default).
    d.ok("ui.set", json!({"focused": "Timeline"}));
    d.frames(40);
    let cm_id = format!("timeline.clip.{v_clip}.marker.{clip_mid}");
    let cm_rect = d.ok("ui.elements", json!({"prefix": cm_id.clone()})).as_array().unwrap().iter().find(|e| e["id"] == cm_id).unwrap()["rect"].clone();
    let cm_pos = egui::pos2(
        (cm_rect[0].as_f64().unwrap() + cm_rect[2].as_f64().unwrap() * 0.5) as f32,
        (cm_rect[1].as_f64().unwrap() + cm_rect[3].as_f64().unwrap() * 0.5) as f32,
    );
    d.harness.input_mut().events.push(egui::Event::PointerMoved(cm_pos));
    d.frames(1);
    for _ in 0..2 {
        for pressed in [true, false] {
            d.harness.input_mut().events.push(egui::Event::PointerButton {
                pos: cm_pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            d.frames(1);
        }
    }
    d.frames(3);
    assert!(d.has_element("markerProperties.apply"), "double-clicking clip marker opened Edit Marker");
    d.type_into("markerProperties.name", "Hero Cut");
    d.click("markerProperties.preset.Rose", 1);
    d.click("markerProperties.apply", 1);
    let updated = d.harness.state().session.active_sequence().unwrap().find_item(filmcraft_project::ClipId(v_clip)).unwrap().1.markers[0].clone();
    assert_eq!(updated.name, "Hero Cut");
    assert_eq!(updated.color, filmcraft_project::Label::Rose);

    // 4. Next `M` press inherits `Rose` as the new default color.
    d.exec("playhead.set", json!({"time": (v_start + rate.tick_of(45)).0}));
    d.frames(2);
    d.ok("ui.key", json!({"key": "M"}));
    d.frames(3);
    let clip_markers2 = &d.harness.state().session.active_sequence().unwrap().find_item(filmcraft_project::ClipId(v_clip)).unwrap().1.markers;
    assert_eq!(clip_markers2.len(), 2);
    let second_clip_mid = clip_markers2.iter().find(|m| m.id.0 != clip_mid).unwrap().id.0;
    assert_eq!(clip_markers2.iter().find(|m| m.id.0 == second_clip_mid).unwrap().color, filmcraft_project::Label::Rose);

    // 5. Dragging the ruler marker horizontally moves it in 1 undo step.
    let before_start = d.marker(seq_mid).start;
    let r = d.ok("ui.elements", json!({"prefix": format!("timeline.marker.{seq_mid}")})).as_array().unwrap()[0]["rect"].clone();
    let cx = r[0].as_f64().unwrap() + r[2].as_f64().unwrap() * 0.5;
    let cy = r[1].as_f64().unwrap() + r[3].as_f64().unwrap() * 0.5;
    let from = egui::pos2(cx as f32, cy as f32);
    let to = egui::pos2((cx + 48.0) as f32, cy as f32);
    d.harness.input_mut().events.push(egui::Event::PointerMoved(from));
    d.frames(1);
    d.harness.input_mut().events.push(egui::Event::PointerButton {
        pos: from,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    d.frames(1);
    for i in 1..=6 {
        let f = i as f32 / 6.0;
        d.harness.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(from.x + (to.x - from.x) * f, cy as f32)));
        d.frames(1);
    }
    d.harness.input_mut().events.push(egui::Event::PointerButton {
        pos: to,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    d.frames(3);
    assert!(d.marker(seq_mid).start > before_start, "dragging ruler marker moved it forward");
    d.exec("edit.undo", json!({}));
    assert_eq!(d.marker(seq_mid).start, before_start, "marker drag is 1 undo step");

    // 6. Pressing Delete on Timeline while a clip marker is selected deletes ONLY that marker, keeping the clip intact.
    d.click(&format!("timeline.clip.{v_clip}.marker.{second_clip_mid}"), 1);
    d.ok("ui.key", json!({"key": "Delete"}));
    d.frames(2);
    let seq = d.harness.state().session.active_sequence().unwrap();
    let (_, it) = seq.find_item(filmcraft_project::ClipId(v_clip)).expect("clip must remain intact");
    assert_eq!(it.markers.len(), 1, "Delete removed only the selected clip marker");
    assert_eq!(it.markers[0].id.0, clip_mid);
}

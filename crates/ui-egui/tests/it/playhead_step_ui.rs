//! #4655: Step 1 Frame and Go to Edit Point stop playback where they land.
//!
//! `Session::execute` moved the playhead, but the UI's playback clock stayed on, so
//! `advance_playback` recomputed the playhead from its running anchor on the next pass and
//! overwrote the step. These commands now stop the transport on the frame they chose, as in
//! Premiere Pro.

use egui_kittest::Harness;
use filmcraft_engine::Session;
use filmcraft_ui_egui::{FilmcraftApp, menus};
use serde_json::json;

/// A demo project with the playhead on frame 24 and playback running.
fn playing() -> Harness<'static, FilmcraftApp> {
    let mut session = Session::default();
    session.execute("file.openDemoProject", json!({})).unwrap();
    let rate = session.sequence_rate();
    session.set_playhead(rate.tick_of(24));
    let mut harness = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        filmcraft_ui_egui::framework::install_headless(&cc.egui_ctx);
        FilmcraftApp::new(session)
    });
    harness.step();
    harness.state_mut().play(1.0);
    harness.step();
    assert!(harness.state().playback.playing, "playback is running before the key");
    harness
}

/// The step keys stop playback and keep the frame they chose.
#[test]
fn stepping_the_playhead_stops_playback() {
    for (command, frames) in [("playhead.stepForward", 1), ("playhead.stepBack", -1)] {
        let mut harness = playing();
        let ctx = harness.ctx.clone();
        let rate = harness.state().session.sequence_rate();
        let want = rate.tick_of(rate.frame_at(harness.state().session.playhead()) + frames);
        menus::invoke(harness.state_mut(), &ctx, command, json!({})).expect(command);
        assert!(!harness.state().playback.playing, "{command} stops playback");
        assert_eq!(harness.state().session.playhead(), want, "{command} lands on its frame");
        // The bug: a running clock overwrote the step on the next pass.
        harness.step();
        assert_eq!(harness.state().session.playhead(), want, "{command} keeps its frame on the next pass");
    }
    // Settings ▸ Playback ▸ Step forward/back many.
    for (command, direction) in [("playhead.stepForward5", 1), ("playhead.stepBack5", -1)] {
        let mut harness = playing();
        let ctx = harness.ctx.clone();
        let rate = harness.state().session.sequence_rate();
        let n = i64::from(harness.state().session.prefs.playback.step_many_frames) * direction;
        let want = rate.tick_of(rate.frame_at(harness.state().session.playhead()) + n);
        menus::invoke(harness.state_mut(), &ctx, command, json!({})).expect(command);
        assert!(!harness.state().playback.playing, "{command} stops playback");
        assert_eq!(harness.state().session.playhead(), want, "{command} lands on its frame");
        harness.step();
        assert_eq!(harness.state().session.playhead(), want, "{command} keeps its frame on the next pass");
    }
    // Go to Edit Point: the demo's next edit is ahead of frame 24, its previous one behind it.
    for (command, forward) in [("playhead.nextEdit", true), ("playhead.prevEdit", false)] {
        let mut harness = playing();
        let ctx = harness.ctx.clone();
        let start = harness.state().session.playhead();
        menus::invoke(harness.state_mut(), &ctx, command, json!({})).expect(command);
        assert!(!harness.state().playback.playing, "{command} stops playback");
        let landed = harness.state().session.playhead();
        assert!(if forward { landed > start } else { landed < start }, "{command} moved the playhead: {landed:?}");
        harness.step();
        assert_eq!(harness.state().session.playhead(), landed, "{command} keeps its frame on the next pass");
    }
}

/// A step while stopped is unchanged: there is no transport to stop.
#[test]
fn stepping_while_stopped_leaves_the_transport_alone() {
    let mut session = Session::default();
    session.execute("file.openDemoProject", json!({})).unwrap();
    let rate = session.sequence_rate();
    session.set_playhead(rate.tick_of(24));
    let mut harness = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(move |cc| {
        filmcraft_ui_egui::framework::install_headless(&cc.egui_ctx);
        FilmcraftApp::new(session)
    });
    harness.step();
    let ctx = harness.ctx.clone();
    menus::invoke(harness.state_mut(), &ctx, "playhead.stepForward", json!({})).unwrap();
    assert!(!harness.state().playback.playing);
    assert_eq!(harness.state().session.playhead(), rate.tick_of(25));
}

/// Scrubbing the ruler past the right edge of the Timeline must pan smoothly at a bounded rate
/// instead of triggering per-frame `scroll_to_reveal` page-jumps minutes down the timeline.
#[test]
fn scrubbing_past_the_right_edge_pans_smoothly_without_runaway_jumps() {
    let mut session = Session::default();
    session.execute("file.openDemoProject", json!({})).unwrap();
    let mut harness = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        filmcraft_ui_egui::framework::install_headless(&cc.egui_ctx);
        FilmcraftApp::new(session)
    });
    harness.step();
    {
        let tv = &mut harness.state_mut().ui.timeline;
        tv.pps = 80.0;
        tv.target_pps = 80.0;
        tv.scroll = 0.0;
        tv.target_scroll = 0.0;
        tv.fit_pending = false;
    }
    harness.step();
    let layout = harness.state().tl.layout.clone().expect("timeline layout");
    let ruler_y = layout.ruler.center().y;
    let start_x = layout.content.min.x + 80.0;
    let past_right_x = layout.content.max.x + 40.0;
    let visible_seconds = f64::from(layout.content.width()) / harness.state().ui.timeline.pps;

    // Press on the ruler and drag past the right edge, holding for 30 frames (0.5 s at 60 fps).
    harness.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(start_x, ruler_y)));
    harness.input_mut().events.push(egui::Event::PointerButton {
        pos: egui::pos2(start_x, ruler_y),
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    harness.step();
    for _ in 0..30 {
        harness.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(past_right_x, ruler_y)));
        harness.step();
    }
    let scroll_after = harness.state().ui.timeline.scroll;
    let playhead_after = harness.state().session.playhead().seconds();
    harness.input_mut().events.push(egui::Event::PointerButton {
        pos: egui::pos2(past_right_x, ruler_y),
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    harness.step();

    // Must have panned gently rightward (positive scroll), but far less than a single viewport
    // width in 0.5 s — before the fix, 30 frames jumped ~28 viewport widths (~300+ seconds!).
    assert!(scroll_after > 0.2, "holding past right edge should pan gently right: scroll={scroll_after}");
    assert!(
        scroll_after < visible_seconds * 0.5,
        "0.5 s edge scrub must not rocket multiple viewports (scroll={scroll_after:.2}s, viewport={visible_seconds:.2}s)"
    );
    assert!(
        playhead_after <= scroll_after + visible_seconds + 0.1,
        "scrubbed playhead must stay inside the visible viewport (ph={playhead_after:.2}s, scroll={scroll_after:.2}s)"
    );
}

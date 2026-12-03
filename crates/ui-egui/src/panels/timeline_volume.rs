//! The Volume line on audio clips (#223): the clip's Volume level over time, with its keyframes,
//! on the same scale as the track faders. As in Premiere, drag the line up or down to change the
//! level (with keyframes: the stretch between the two around the pointer), Cmd/Ctrl-click it or
//! click it with the Pen tool to add a keyframe, drag keyframes, right-click one to delete it.
//! Presses on the line go through the Timeline's own hit-testing ([`super::timeline_hit`]), so a
//! right-click on it still opens the clip menu.
//!
//! Automation ids: `timeline.clip.<id>.volume` (a point on the line),
//! `timeline.clip.<id>.volume.kf.<n>` (the keyframes) and `….kf.<n>.delete` (their menu).

use egui::{Color32, CursorIcon, Pos2, Rect, Sense, Stroke, pos2, vec2};
use filmcraft_project::mixer::{FADER_MAX_DB, FADER_MIN_DB};
use filmcraft_project::time_remap::{MAX_SPEED_PCT, MIN_SPEED_PCT, clamp_speed_pct};
use filmcraft_project::{ClipId, Interpolation, Param, Sequence, TrackItem, TrackKind};
use filmcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use super::mixer::{db_to_pos, pos_to_db};
use super::timeline::{Layout, Row};
use super::timeline_hit::EDGE_PX;
use crate::FilmcraftApp;
use crate::icons::{self, Icon};
use crate::state::{KeyframeRef, TimelineView, Tool, VideoClipLane};
use crate::theme::Tokens;

const LINE_HIT_PX: f32 = 6.0;
const KEY_COL: Color32 = Color32::from_rgb(0xc8, 0xc8, 0xc8);
const KEY_SEL_COL: Color32 = Color32::from_rgb(0xfb, 0xbf, 0x24);
const SPEED_LINE_COL: Color32 = Color32::from_rgb(0xf0, 0xc0, 0x50);
const SPEED_KEY_COL: Color32 = Color32::from_rgb(0xff, 0xd8, 0x70);
const SPEED_TOP_PCT: f64 = 400.0;

fn kf_ref(it: &TrackItem, effect_id: &str, param: &str, time: Tick) -> Option<KeyframeRef> {
    let effect = it.effects.iter().position(|e| e.effect == effect_id)?;
    Some(KeyframeRef { clip: it.id.0, effect, param: param.to_string(), mask: None, time })
}

fn is_kf_selected(app: &FilmcraftApp, r: &KeyframeRef) -> bool {
    app.ui.timeline_keyframe_focus && app.ui.keyframe_selection.contains(r)
}

fn select_kf(app: &mut FilmcraftApp, r: KeyframeRef, toggle: bool) {
    app.ui.timeline_keyframe_focus = true;
    if toggle {
        if let Some(i) = app.ui.keyframe_selection.iter().position(|x| x == &r) {
            app.ui.keyframe_selection.remove(i);
            if app.ui.keyframe_selection.is_empty() {
                app.ui.timeline_keyframe_focus = false;
            }
        } else {
            app.ui.keyframe_selection.push(r);
        }
    } else {
        app.ui.keyframe_selection = vec![r];
    }
}

fn paint_ghost_diamond(p: &egui::Painter, at: Pos2) {
    p.circle_filled(at, 7.5, Color32::from_rgba_unmultiplied(251, 191, 36, 55));
    icons::paint(p, Rect::from_center_size(at, vec2(9.5, 9.5)), Icon::Keyframe, KEY_SEL_COL.gamma_multiply(0.9));
}

fn paint_selected_diamond(p: &egui::Painter, at: Pos2) {
    p.circle_filled(at, 8.0, Color32::from_rgba_unmultiplied(251, 191, 36, 90));
    icons::paint(p, Rect::from_center_size(at, vec2(10.5, 10.5)), Icon::Keyframe, KEY_SEL_COL);
}

/// Where the line goes in a clip drawn at `body`: under the name strip when there is room, or
/// across the compact clip body at minimized track heights so Volume / Speed / Opacity keyframes
/// stay visible and draggable.
fn band(body: Rect) -> Rect {
    let top = if body.height() >= 28.0 { body.min.y + 17.0 } else { body.min.y + 3.0 };
    Rect::from_min_max(pos2(body.min.x, top), pos2(body.max.x, body.max.y - 3.0))
}

fn level(it: &TrackItem) -> Option<&Param> {
    it.effect("volume")?.param("level")
}

/// The level (dB) the clip plays at timeline time `t`.
fn level_at(it: &TrackItem, t: Tick) -> f64 {
    level(it).map_or(0.0, |p| p.f64_at(it.source_time_at(t)))
}

/// The clip's Volume as a gain at timeline time `t`, for its waveform (1 when Volume is off or
/// bypassed, as the mixer plays it).
pub fn gain_at(it: &TrackItem, t: Tick) -> f32 {
    match it.effect("volume").filter(|e| e.enabled && !e.param("bypass").and_then(|p| p.value.as_bool()).unwrap_or(false)) {
        Some(e) => filmcraft_render::audio::db_to_gain(e.f64_at("level", it.source_time_at(t))),
        None => 1.0,
    }
}

/// Timeline time of media time `m`, the inverse of [`TrackItem::moving_source_time_at`].
fn timeline_time(it: &TrackItem, m: Tick) -> Tick {
    it.timeline_time_of(m)
}

fn x_of(it: &TrackItem, body: Rect, t: Tick) -> f32 {
    body.min.x + (t.0.saturating_sub(it.start.0) as f64 / it.duration.0.max(1) as f64) as f32 * body.width()
}

fn t_at(it: &TrackItem, body: Rect, x: f32) -> Tick {
    let f = ((x - body.min.x) / body.width().max(1.0)).clamp(0.0, 1.0) as f64;
    Tick(it.start.0.saturating_add((f * it.duration.0 as f64) as i64))
}

fn y_of(body: Rect, db: f64) -> f32 {
    let b = band(body);
    b.max.y - db_to_pos(db) * b.height()
}

/// The line from `x0` to `x1`; keyframes bend it, so it then gets a point every 2 px.
fn line(it: &TrackItem, body: Rect, x0: f32, x1: f32) -> Vec<Pos2> {
    let n = if level(it).is_some_and(Param::is_animated) { (((x1 - x0) / 2.0).ceil() as usize).clamp(1, 4096) } else { 1 };
    (0..=n)
        .map(|i| {
            let x = x0 + (x1 - x0) * i as f32 / n as f32;
            pos2(x, y_of(body, level_at(it, t_at(it, body, x))))
        })
        .collect()
}

/// The keyframes: media time and where each is drawn.
fn keys(it: &TrackItem, body: Rect) -> Vec<(Tick, Pos2)> {
    let Some(p) = level(it) else { return Vec::new() };
    p.keyframes.iter().map(|k| (k.time, pos2(x_of(it, body, timeline_time(it, k.time)), y_of(body, k.value.as_f64().unwrap_or(0.0))))).collect()
}

/// Draw the line over an audio clip drawn at `body`: white with a dark shadow.
pub fn paint(p: &egui::Painter, body: Rect, it: &TrackItem) {
    let vis = p.clip_rect().intersect(body);
    if band(body).height() < 6.0 || vis.width() <= 0.0 {
        return;
    }
    let p = p.with_clip_rect(vis);
    let pts = line(it, body, vis.min.x, vis.max.x);
    p.add(egui::Shape::line(pts.iter().map(|q| *q + vec2(0.0, 1.0)).collect(), Stroke::new(1.0, Color32::BLACK)));
    p.add(egui::Shape::line(pts, Stroke::new(1.0, Color32::WHITE)));
    for (_, c) in keys(it, body).into_iter().filter(|(_, c)| vis.expand(6.0).contains(*c)) {
        icons::paint(&p, Rect::from_center_size(c, vec2(9.0, 9.0)), Icon::Keyframe, KEY_COL);
    }
}

/// Which on-clip keyframe line a [`LineDrag`] is editing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragKind {
    Volume,
    Speed,
    Opacity,
}

/// A drag of a clip's keyframe line (Volume on audio; Speed or Opacity on video), pressed at
/// height `y` where the line was at `from`. `keys` are the keyframes on either side of that point,
/// which move with it (none: not animated). `last` is the value sent last: the first change starts
/// the drag's undo step.
#[derive(Clone, Debug)]
pub struct LineDrag {
    clip: ClipId,
    kind: DragKind,
    from: f64,
    y: f32,
    band_h: f32,
    keys: [Option<(Tick, f64)>; 2],
    last: Option<f64>,
}

impl LineDrag {
    /// Whether the drag has changed the volume yet (its first change began an undo step).
    pub fn changed(&self) -> bool {
        self.last.is_some()
    }
}

fn find<'a>(seq: &'a Sequence, layout: &'a Layout, clip: ClipId) -> Option<(&'a Row, &'a TrackItem)> {
    let (tid, it) = seq.find_item(clip)?;
    Some((layout.rows.iter().find(|r| r.track == tid)?, it))
}

fn body(layout: &Layout, r: &Row, it: &TrackItem) -> Rect {
    Rect::from_min_max(pos2(layout.x_of(it.start), r.rect.min.y + 1.0), pos2(layout.x_of(it.end()), r.rect.max.y - 1.0))
}

/// Whether `pos` is on `clip`'s Volume line, within [`LINE_HIT_PX`] px.
pub fn on_line(seq: &Sequence, layout: &Layout, clip: ClipId, pos: Pos2) -> bool {
    let Some((r, it)) = find(seq, layout, clip) else { return false };
    if r.kind != TrackKind::Audio || r.lane || seq.track(r.track).is_none_or(|t| t.locked) {
        return false;
    }
    let body = body(layout, r, it);
    band(body).height() >= 6.0 && (pos.y - y_of(body, level_at(it, t_at(it, body, pos.x)))).abs() <= LINE_HIT_PX
}

/// A press on `clip`'s line at `at` that became a drag.
pub fn start(seq: &Sequence, layout: &Layout, clip: ClipId, at: Pos2) -> Option<LineDrag> {
    let (r, it) = find(seq, layout, clip)?;
    let b = body(layout, r, it);
    let t = t_at(it, b, at.x);
    let m = it.source_time_at(t);
    let keys = level(it).filter(|p| p.is_animated()).map_or([None, None], |p| {
        let i = p.keyframes.partition_point(|k| k.time <= m);
        let kv = |j: Option<usize>| j.and_then(|j| p.keyframes.get(j)).map(|k| (k.time, k.value.as_f64().unwrap_or(0.0)));
        [kv(i.checked_sub(1)), kv(Some(i))]
    });
    Some(LineDrag { clip, kind: DragKind::Volume, from: level_at(it, t), y: at.y, band_h: band(b).height().max(1.0), keys, last: None })
}

/// Follow the pointer, now at height `y`. The clip changes as the line moves.
pub fn drag(app: &mut FilmcraftApp, ui: &egui::Ui, seq: &Sequence, layout: &Layout, mut d: LineDrag, y: f32) -> LineDrag {
    let Some((r, it)) = find(seq, layout, d.clip) else { return d };
    let h = match d.kind {
        DragKind::Volume => band(body(layout, r, it)).height().max(1.0),
        DragKind::Speed | DragKind::Opacity => d.band_h.max(1.0),
    };
    let val = match d.kind {
        DragKind::Volume => pos_to_db(db_to_pos(d.from) + (d.y - y) / h),
        DragKind::Speed => pos_to_speed(speed_to_pos(d.from) + (d.y - y) / h),
        DragKind::Opacity => ((d.from / 100.0 + ((d.y - y) / h) as f64).clamp(0.0, 1.0)) * 100.0,
    };
    match d.kind {
        DragKind::Volume => tip(ui, val),
        DragKind::Speed | DragKind::Opacity => percent_tip(ui, val),
    }
    if d.last == Some(val) {
        return d;
    }
    let begin = d.last.is_none();
    let (effect, param, min_v, max_v) = match d.kind {
        DragKind::Volume => ("volume", "level", FADER_MIN_DB, FADER_MAX_DB),
        DragKind::Speed => ("time_remap", "speed", MIN_SPEED_PCT, MAX_SPEED_PCT),
        DragKind::Opacity => ("opacity", "opacity", 0.0, 100.0),
    };
    let mut acts = Vec::new();
    if d.keys.iter().all(Option::is_none) {
        acts.push(("effects.setParam", json!({"clip": d.clip.0, "effect": effect, "param": param, "value": val, "merge": true, "begin": begin})));
    }
    for (n, (m, v)) in d.keys.iter().flatten().enumerate() {
        let v = (v + val - d.from).clamp(min_v, max_v);
        let p = json!({"clip": d.clip.0, "effect": effect, "param": param, "mediaTime": m.0, "value": v, "merge": true, "begin": begin && n == 0});
        acts.push(("effects.setKeyframe", p));
    }
    run(app, acts);
    d.last = Some(val);
    d
}

/// Pen tool, double-click, or Cmd/Ctrl-click on `clip`'s line at `x`: add a keyframe there and
/// select it on the Timeline.
pub fn add_keyframe(app: &mut FilmcraftApp, seq: &Sequence, layout: &Layout, clip: ClipId, x: f32) -> Option<(usize, Tick)> {
    let (r, it) = find(seq, layout, clip)?;
    let rate = seq.settings.frame_rate;
    let last_f = last_playable_frame(it, rate);
    let t = rate.snap_nearest(t_at(it, body(layout, r, it), x)).clamp(it.start, last_f);
    let mt = it.moving_source_time_at(t);
    run(app, vec![("effects.addKeyframe", json!({"clip": clip.0, "effect": "volume", "param": "level", "time": t.0}))]);
    let (idx, kf_time, kr) = {
        let seq_after = app.session.active_sequence()?;
        let (_, it_after) = seq_after.find_item(clip)?;
        let p = level(it_after)?;
        let (idx, kf) = p.keyframes.iter().enumerate().min_by_key(|(_, k)| (k.time.0 - mt.0).abs())?;
        (idx, kf.time, kf_ref(it_after, "volume", "level", kf.time))
    };
    if let Some(kr) = kr {
        select_kf(app, kr, false);
    }
    Some((idx, kf_time))
}

/// Add a keyframe on `clip`'s Volume line at `at` and immediately begin dragging it so Cmd-drag,
/// Pen-drag, and double-click-drag never shift the whole clip's flat volume instead of pulling the
/// newly added keyframe.
pub fn add_and_drag_audio(app: &mut FilmcraftApp, ui: &egui::Ui, seq: &Sequence, layout: &Layout, clip: ClipId, at: Pos2) {
    if let Some((idx, _)) = add_keyframe(app, seq, layout, clip, at.x) {
        ui.data_mut(|d| {
            d.insert_temp(key_drag_id(), KeyDrag { clip, index: idx, grab: egui::Vec2::ZERO, begun: false });
        });
    }
}

fn run(app: &mut FilmcraftApp, acts: Vec<(&str, Value)>) {
    for (id, p) in acts {
        if let Err(e) = app.session.execute(id, p) {
            app.ui.status = e.to_string();
        }
    }
}

/// The level next to the pointer while dragging: one line, always as wide, so it does not jump.
fn tip(ui: &egui::Ui, db: f64) {
    let text = if db <= FADER_MIN_DB { format!("{:>7} dB", "-∞") } else { format!("{db:>+7.2} dB") };
    egui::Tooltip::always_open(ui.ctx().clone(), ui.layer_id(), egui::Id::unique("tl-volume-tip"), egui::PopupAnchor::Pointer).show(|ui| {
        ui.add(egui::Label::new(egui::RichText::new(text).font(Tokens::mono(12.0))).wrap_mode(egui::TextWrapMode::Extend));
    });
}

/// A keyframe being dragged: `index` of `clip`, grabbed `grab` away from its centre.
#[derive(Clone, Copy)]
struct KeyDrag {
    clip: ClipId,
    index: usize,
    grab: egui::Vec2,
    begun: bool,
}

/// Single stable id for the in-flight audio keyframe drag; interaction runs above the clips.
fn key_drag_id() -> egui::Id {
    egui::Id::unique("tl-volume-key-drag")
}

/// The keyframes on the lines of the audio clips in view: drag one in time and level, right-click
/// it to delete it. Runs after the timeline's own interaction, so they are above the clip.
pub fn interact(app: &mut FilmcraftApp, ui: &mut egui::Ui, seq: &Sequence, layout: &Layout, aclip: Rect) {
    let held: Option<KeyDrag> = ui.data(|d| d.get_temp(key_drag_id()));
    if held.is_some() && crate::framework::escape_pressed(ui.ctx()) {
        if let Some(h) = held
            && h.begun
        {
            let _ = app.session.execute("edit.undo", json!({}));
        }
        ui.data_mut(|d| d.remove::<KeyDrag>(key_drag_id()));
        return;
    }
    if held.is_none() && (app.tl.drag.is_some() || !matches!(app.ui.tool, Tool::Selection | Tool::Pen)) {
        return;
    }
    let area = aclip.intersect(layout.content);
    let pointer = ui.input(|i| i.pointer.interact_pos());
    let hover_pos = ui.input(|i| i.pointer.hover_pos());
    let primary_down = ui.input(|i| i.pointer.primary_down());
    let shift_held = ui.input(|i| i.modifiers.shift);
    let rate = seq.settings.frame_rate;
    let mut next = held;
    let mut acts: Vec<(&str, Value)> = Vec::new();
    let mut selected_after_move: Option<KeyframeRef> = None;

    // Update an active audio keyframe drag first (supports add-and-drag immediately on the same gesture).
    if let (Some(h), Some(p)) = (held, pointer)
        && primary_down
        && let Some((r, it)) = find(seq, layout, h.clip)
        && let Some(param) = level(it)
        && let Some(cur_kf) = param.keyframes.get(h.index)
    {
        let b = body(layout, r, it);
        let q = p - h.grab;
        let fd = rate.frame_duration();
        let now = timeline_time(it, cur_kf.time);
        let (mut lo, mut hi) = (it.start, Tick(it.end().0.saturating_sub(fd.0)));
        for j in [h.index.checked_sub(1), h.index.checked_add(1)].into_iter().flatten() {
            if let Some(other) = param.keyframes.get(j) {
                let n = timeline_time(it, other.time);
                if n < now {
                    lo = lo.max(Tick(n.0.saturating_add(fd.0)));
                } else {
                    hi = hi.min(Tick(n.0.saturating_sub(fd.0)));
                }
            }
        }
        let t = if lo <= hi { rate.snap_nearest(t_at(it, b, q.x)).max(lo).min(hi) } else { now };
        let db = pos_to_db((band(b).max.y - q.y) / band(b).height().max(1.0));
        let cur_db = cur_kf.value.as_f64().unwrap_or(0.0);
        let to = it.moving_source_time_at(t);
        if to != cur_kf.time || (db - cur_db).abs() > 1e-3 {
            let params = json!({
                "clip": h.clip.0,
                "effect": "volume",
                "param": "level",
                "mediaTime": cur_kf.time.0,
                "to": to.0,
                "value": db,
                "merge": true,
                "begin": !h.begun,
            });
            acts.push(("effects.moveKeyframe", params));
            next = Some(KeyDrag { begun: true, ..h });
            selected_after_move = kf_ref(it, "volume", "level", to);
        }
        tip(ui, db);
        ui.ctx().set_cursor_icon(CursorIcon::Move);
    }

    for r in layout.rows.iter().filter(|r| r.kind == TrackKind::Audio && !r.lane) {
        let Some(tr) = seq.track(r.track).filter(|t| !t.locked) else { continue };
        let row = r.rect.intersect(area);
        if row.height() <= 0.0 {
            continue;
        }
        for it in &tr.items {
            let body = body(layout, r, it);
            let vis = body.intersect(row);
            if vis.width() <= 0.0 || band(body).height() < 6.0 {
                continue;
            }
            // a point on the line for agents, away from the trim zones at the edges
            let edge = EDGE_PX.min(body.width() / 3.0);
            let (x0, x1) = (vis.min.x.max(body.min.x + edge), vis.max.x.min(body.max.x - edge));
            if x1 > x0 {
                let xm = (x0 + x1) / 2.0;
                let c = pos2(xm, y_of(body, level_at(it, t_at(it, body, xm))));
                app.auto.add(&format!("timeline.clip.{}.volume", it.id.0), Rect::from_center_size(c, vec2(12.0, 8.0)), "Volume");
            }
            let ks = keys(it, body);
            let mut hovered_any_kf = false;
            for (i, &(time, c)) in ks.iter().enumerate() {
                if !vis.expand2(vec2(5.0, 0.0)).contains(c) {
                    continue;
                }
                let kr = Rect::from_center_size(c, vec2(11.0, 11.0));
                let resp = ui.interact(kr, egui::Id::unique(("tl-volume-kf", it.id.0, i)), Sense::click_and_drag());
                app.auto.add(&format!("timeline.clip.{}.volume.kf.{i}", it.id.0), kr, "Volume keyframe");
                let mine = next.filter(|h| h.clip == it.id && h.index == i);
                let sel_ref = kf_ref(it, "volume", "level", time);
                let is_sel = sel_ref.as_ref().is_some_and(|sr| is_kf_selected(app, sr));
                if resp.hovered() {
                    hovered_any_kf = true;
                }
                if is_sel || mine.is_some() {
                    paint_selected_diamond(&ui.painter().with_clip_rect(area), c);
                } else if resp.hovered() {
                    icons::paint(&ui.painter().with_clip_rect(area), Rect::from_center_size(c, vec2(9.5, 9.5)), Icon::Keyframe, Color32::WHITE);
                }
                if resp.hovered() || mine.is_some() {
                    ui.ctx().set_cursor_icon(CursorIcon::Move);
                }
                if resp.clicked_by(egui::PointerButton::Primary)
                    && let Some(sr) = sel_ref.clone()
                {
                    select_kf(app, sr, shift_held);
                }
                if next.is_none()
                    && resp.drag_started_by(egui::PointerButton::Primary)
                    && let Some(p) = pointer
                {
                    if let Some(sr) = sel_ref {
                        select_kf(app, sr, false);
                    }
                    next = Some(KeyDrag { clip: it.id, index: i, grab: p - c, begun: false });
                }
                resp.context_menu(|ui| {
                    let b = ui.button(tl!("Delete"));
                    app.auto.add(&format!("timeline.clip.{}.volume.kf.{i}.delete", it.id.0), b.rect, "Delete");
                    if b.clicked() {
                        acts.push(("effects.deleteKeyframe", json!({"clip": it.id.0, "effect": "volume", "param": "level", "mediaTime": time.0})));
                        ui.close();
                    }
                });
            }
            // Hover ghost diamond on the volume curve when not over an existing keyframe
            if next.is_none()
                && !hovered_any_kf
                && let Some(hp) = hover_pos
                && hp.x >= x0
                && hp.x <= x1
                && vis.contains(hp)
            {
                let line_y = y_of(body, level_at(it, t_at(it, body, hp.x)));
                if (hp.y - line_y).abs() <= LINE_HIT_PX {
                    let snapped = rate.snap_nearest(t_at(it, body, hp.x)).clamp(it.start, last_playable_frame(it, rate));
                    let gx = x_of(it, body, snapped);
                    let gy = y_of(body, level_at(it, snapped));
                    paint_ghost_diamond(&ui.painter().with_clip_rect(vis.expand(6.0)), pos2(gx, gy));
                }
            }
        }
    }
    if !primary_down {
        next = None;
    }
    match next {
        Some(h) => ui.data_mut(|d| {
            d.insert_temp(key_drag_id(), h);
        }),
        None => ui.data_mut(|d| d.remove::<KeyDrag>(key_drag_id())),
    }
    run(app, acts);
    if let Some(sr) = selected_after_move {
        select_kf(app, sr, false);
    }
}

// ---------------------------------------------------------------------------------------------
// On-clip video keyframe lanes (Time Remapping ▸ Speed, Opacity ▸ Opacity)
// ---------------------------------------------------------------------------------------------

fn speed_to_pos(pct: f64) -> f32 {
    let p = clamp_speed_pct(pct);
    if p <= 100.0 {
        (0.5 * (p - MIN_SPEED_PCT) / (100.0 - MIN_SPEED_PCT)) as f32
    } else {
        (0.5 + 0.5 * ((p - 100.0) / (SPEED_TOP_PCT - 100.0)).clamp(0.0, 1.0)) as f32
    }
}

fn pos_to_speed(pos: f32) -> f64 {
    let p = pos.clamp(0.0, 1.0) as f64;
    if p <= 0.5 { MIN_SPEED_PCT + (p / 0.5) * (100.0 - MIN_SPEED_PCT) } else { 100.0 + ((p - 0.5) / 0.5) * (SPEED_TOP_PCT - 100.0) }
}

fn percent_tip(ui: &egui::Ui, pct: f64) {
    let text = format!("{pct:>6.1}%");
    egui::Tooltip::always_open(ui.ctx().clone(), ui.layer_id(), egui::Id::unique("tl-video-lane-tip"), egui::PopupAnchor::Pointer).show(|ui| {
        ui.add(egui::Label::new(egui::RichText::new(text).font(Tokens::mono(12.0))).wrap_mode(egui::TextWrapMode::Extend));
    });
}

fn video_lane_spec(lane: VideoClipLane) -> Option<(&'static str, &'static str, &'static str)> {
    match lane {
        VideoClipLane::None => None,
        VideoClipLane::Speed => Some(("time_remap", "speed", "speed")),
        VideoClipLane::Opacity => Some(("opacity", "opacity", "opacity")),
    }
}

fn video_param(it: &TrackItem, lane: VideoClipLane) -> Option<&Param> {
    let (eff, pid, _) = video_lane_spec(lane)?;
    it.effect(eff)?.param(pid)
}

fn video_val_at(it: &TrackItem, lane: VideoClipLane, t: Tick) -> f64 {
    let Some(p) = video_param(it, lane) else {
        return 100.0;
    };
    let mt = it.effect_time_at(t.clamp(it.start, (it.end() - Tick(1)).max(it.start)));
    let raw = p.f64_at(mt);
    match lane {
        VideoClipLane::Speed => clamp_speed_pct(raw),
        VideoClipLane::Opacity => raw.clamp(0.0, 100.0),
        VideoClipLane::None => 100.0,
    }
}

fn video_y_of(body: Rect, lane: VideoClipLane, val: f64) -> f32 {
    let b = band(body);
    let pos = match lane {
        VideoClipLane::Speed => speed_to_pos(val),
        VideoClipLane::Opacity => (val.clamp(0.0, 100.0) / 100.0) as f32,
        VideoClipLane::None => 0.5,
    };
    b.max.y - pos * b.height()
}

fn video_line(it: &TrackItem, body: Rect, lane: VideoClipLane, x0: f32, x1: f32) -> Vec<Pos2> {
    let n = if video_param(it, lane).is_some_and(Param::is_animated) { (((x1 - x0) / 2.0).ceil() as usize).clamp(1, 4096) } else { 1 };
    (0..=n)
        .map(|i| {
            let x = x0 + (x1 - x0) * i as f32 / n as f32;
            pos2(x, video_y_of(body, lane, video_val_at(it, lane, t_at(it, body, x))))
        })
        .collect()
}

fn video_keys(it: &TrackItem, body: Rect, lane: VideoClipLane) -> Vec<(Tick, f64, Pos2, Interpolation)> {
    let Some(p) = video_param(it, lane) else { return Vec::new() };
    p.keyframes
        .iter()
        .map(|k| {
            let v = match lane {
                VideoClipLane::Speed => clamp_speed_pct(k.value.as_f64().unwrap_or(100.0)),
                VideoClipLane::Opacity => k.value.as_f64().unwrap_or(100.0).clamp(0.0, 100.0),
                VideoClipLane::None => 100.0,
            };
            (k.time, v, pos2(x_of(it, body, timeline_time(it, k.time)), video_y_of(body, lane, v)), k.interp)
        })
        .collect()
}

/// Last playable timeline frame start inside `it`.
fn last_playable_frame(it: &TrackItem, rate: FrameRate) -> Tick {
    let last_tick = (it.end() - Tick(1)).max(it.start);
    rate.snap(last_tick).max(it.start)
}

/// Media time bounds `[lo, hi]` for keyframes inside `it` (handling both forward and reversed clips).
fn clip_media_bounds(it: &TrackItem, rate: FrameRate) -> (Tick, Tick) {
    let a = it.moving_source_time_at(it.start);
    let b = it.moving_source_time_at(last_playable_frame(it, rate));
    (a.min(b), a.max(b))
}

/// Draw the active video keyframe lane (Speed or Opacity) over a video clip at `body`.
pub fn paint_video(p: &egui::Painter, body: Rect, it: &TrackItem, lane: VideoClipLane) {
    if lane == VideoClipLane::None || (lane == VideoClipLane::Speed && it.frame_hold.is_some()) {
        return;
    }
    let vis = p.clip_rect().intersect(body);
    if band(body).height() < 6.0 || vis.width() <= 0.0 {
        return;
    }
    let p = p.with_clip_rect(vis);
    let pts = video_line(it, body, lane, vis.min.x, vis.max.x);
    let (line_col, key_col) = match lane {
        VideoClipLane::Speed => (SPEED_LINE_COL, SPEED_KEY_COL),
        VideoClipLane::Opacity => (Color32::WHITE, KEY_COL),
        VideoClipLane::None => return,
    };
    p.add(egui::Shape::line(pts.iter().map(|q| *q + vec2(0.0, 1.0)).collect(), Stroke::new(1.5, Color32::BLACK)));
    p.add(egui::Shape::line(pts, Stroke::new(1.5, line_col)));
    for (_, _, c, _) in video_keys(it, body, lane).into_iter().filter(|(_, _, c, _)| vis.expand(6.0).contains(*c)) {
        icons::paint(&p, Rect::from_center_size(c, vec2(9.0, 9.0)), Icon::Keyframe, key_col);
    }
}

/// Whether `pos` is on `clip`'s active video keyframe line, within 4 px.
pub fn on_video_line(seq: &Sequence, layout: &Layout, clip: ClipId, pos: Pos2, view: &TimelineView) -> Option<VideoClipLane> {
    let (r, it) = find(seq, layout, clip)?;
    if r.kind != TrackKind::Video || r.lane || seq.track(r.track).is_none_or(|t| t.locked) {
        return None;
    }
    let lane = view.video_clip_lane(it);
    if lane == VideoClipLane::None {
        return None;
    }
    let b = body(layout, r, it);
    if band(b).height() < 6.0 {
        return None;
    }
    let line_y = video_y_of(b, lane, video_val_at(it, lane, t_at(it, b, pos.x)));
    ((pos.y - line_y).abs() <= LINE_HIT_PX).then_some(lane)
}

/// Start dragging a video clip's Speed or Opacity line vertically.
pub fn start_video(seq: &Sequence, layout: &Layout, clip: ClipId, lane: VideoClipLane, at: Pos2) -> Option<LineDrag> {
    let kind = match lane {
        VideoClipLane::Speed => DragKind::Speed,
        VideoClipLane::Opacity => DragKind::Opacity,
        VideoClipLane::None => return None,
    };
    let (r, it) = find(seq, layout, clip)?;
    let b = body(layout, r, it);
    let t = t_at(it, b, at.x);
    let m = it.effect_time_at(t.clamp(it.start, (it.end() - Tick(1)).max(it.start)));
    let keys = video_param(it, lane).filter(|p| p.is_animated()).map_or([None, None], |p| {
        let i = p.keyframes.partition_point(|k| k.time <= m);
        let kv = |j: Option<usize>| j.and_then(|j| p.keyframes.get(j)).map(|k| (k.time, k.value.as_f64().unwrap_or(100.0)));
        [kv(i.checked_sub(1)), kv(Some(i))]
    });
    Some(LineDrag { clip, kind, from: video_val_at(it, lane, t), y: at.y, band_h: band(b).height().max(1.0), keys, last: None })
}

/// Pen tool, double-click, or Cmd/Ctrl-click on a video clip's Speed or Opacity line at `x`: add a
/// keyframe there, clamped to `[it.start, last_playable_frame]` so the last frame is reachable,
/// and select it on the Timeline.
pub fn add_video_keyframe(app: &mut FilmcraftApp, seq: &Sequence, layout: &Layout, clip: ClipId, lane: VideoClipLane, x: f32) -> Option<(usize, Tick, f64)> {
    let (eff, pid, _) = video_lane_spec(lane)?;
    let (r, it) = find(seq, layout, clip)?;
    let rate = seq.settings.frame_rate;
    let last_f = last_playable_frame(it, rate);
    let t = rate.snap_nearest(t_at(it, body(layout, r, it), x)).clamp(it.start, last_f);
    let mt = it.effect_time_at(t);
    run(app, vec![("effects.addKeyframe", json!({"clip": clip.0, "effect": eff, "param": pid, "time": t.0}))]);
    let (idx, kf_time, val, kr) = {
        let seq_after = app.session.active_sequence()?;
        let (_, it_after) = seq_after.find_item(clip)?;
        let p = video_param(it_after, lane)?;
        let (idx, kf) = p.keyframes.iter().enumerate().min_by_key(|(_, k)| (k.time.0 - mt.0).abs())?;
        let val = kf.value.as_f64().unwrap_or(100.0);
        (idx, kf.time, val, kf_ref(it_after, eff, pid, kf.time))
    };
    if let Some(kr) = kr {
        select_kf(app, kr, false);
    }
    Some((idx, kf_time, val))
}

/// Add a keyframe on a video clip's Speed or Opacity line at `at` and immediately start an anchored
/// drag on that keyframe.
pub fn add_and_drag_video(app: &mut FilmcraftApp, ui: &egui::Ui, seq: &Sequence, layout: &Layout, clip: ClipId, lane: VideoClipLane, at: Pos2) {
    let Some((idx, time, val)) = add_video_keyframe(app, seq, layout, clip, lane, at.x) else { return };
    let Some(seq_after) = app.session.active_sequence() else { return };
    let Some((r, it)) = find(seq_after, layout, clip) else { return };
    let b = body(layout, r, it);
    let (clip_lo, clip_hi) = clip_media_bounds(it, seq_after.settings.frame_rate);
    ui.data_mut(|d| {
        d.insert_temp(
            video_key_drag_id(),
            VideoKeyDrag {
                clip,
                lane,
                index: idx,
                media_time: time,
                orig_media_time: time,
                orig_value: val,
                press_pos: at,
                orig_body_w: b.width().max(1.0),
                orig_band_h: band(b).height().max(1.0),
                orig_source_span: (clip_hi - clip_lo).0.max(1) as f64,
                reverse: it.reverse,
                begun: false,
            },
        );
    });
}

/// An in-flight anchored drag of one video keyframe (Speed or Opacity). Anchoring to the drag's
/// initial snapshot prevents feedback oscillation when dragging a Speed key changes clip length.
#[derive(Clone, Copy)]
struct VideoKeyDrag {
    clip: ClipId,
    lane: VideoClipLane,
    index: usize,
    media_time: Tick,
    orig_media_time: Tick,
    orig_value: f64,
    press_pos: Pos2,
    orig_body_w: f32,
    orig_band_h: f32,
    orig_source_span: f64,
    reverse: bool,
    begun: bool,
}

fn video_key_drag_id() -> egui::Id {
    egui::Id::unique("tl-video-key-drag")
}

fn interp_name(i: Interpolation) -> &'static str {
    match i {
        Interpolation::Linear => "linear",
        Interpolation::Hold => "hold",
        Interpolation::Bezier => "bezier",
        Interpolation::AutoBezier => "autoBezier",
        Interpolation::ContinuousBezier => "continuousBezier",
        Interpolation::EaseIn => "easeIn",
        Interpolation::EaseOut => "easeOut",
    }
}

/// Interactive keyframes on video clips showing Speed or Opacity lanes: anchored drag in time &
/// value, plus right-click menu for interpolation and deletion.
pub fn interact_video(app: &mut FilmcraftApp, ui: &mut egui::Ui, seq: &Sequence, layout: &Layout, vclip: Rect) {
    let held: Option<VideoKeyDrag> = ui.data(|d| d.get_temp(video_key_drag_id()));
    if held.is_some() && crate::framework::escape_pressed(ui.ctx()) {
        if let Some(h) = held
            && h.begun
        {
            let _ = app.session.execute("edit.undo", json!({}));
        }
        ui.data_mut(|d| d.remove::<VideoKeyDrag>(video_key_drag_id()));
        return;
    }
    if held.is_none() && (app.tl.drag.is_some() || !matches!(app.ui.tool, Tool::Selection | Tool::Pen)) {
        return;
    }
    let area = vclip.intersect(layout.content);
    let pointer = ui.input(|i| i.pointer.interact_pos());
    let hover_pos = ui.input(|i| i.pointer.hover_pos());
    let primary_down = ui.input(|i| i.pointer.primary_down());
    let shift_held = ui.input(|i| i.modifiers.shift);
    let rate = seq.settings.frame_rate;
    let mut next = held;
    let mut acts: Vec<(&str, Value)> = Vec::new();
    let mut selected_after_move: Option<KeyframeRef> = None;

    // Update an active anchored drag first so moving the keyframe (or shortening the clip) never
    // loses the drag or jumps to another key.
    if let (Some(mut h), Some(p)) = (held, pointer)
        && primary_down
        && let Some((eff, pid, _)) = video_lane_spec(h.lane)
        && let Some((_, it)) = find(seq, layout, h.clip)
        && let Some(param) = video_param(it, h.lane)
        && let Some(cur_kf) = param.keyframes.get(h.index)
    {
        let dy = h.press_pos.y - p.y;
        let dx = p.x - h.press_pos.x;
        let new_val = match h.lane {
            VideoClipLane::Speed => pos_to_speed(speed_to_pos(h.orig_value) + dy / h.orig_band_h.max(1.0)),
            VideoClipLane::Opacity => ((h.orig_value / 100.0 + (dy / h.orig_band_h.max(1.0)) as f64).clamp(0.0, 1.0)) * 100.0,
            VideoClipLane::None => h.orig_value,
        };
        let (clip_lo, clip_hi) = clip_media_bounds(it, rate);
        let lo = h.index.checked_sub(1).and_then(|j| param.keyframes.get(j)).map(|k| Tick(k.time.0.saturating_add(1))).unwrap_or(clip_lo).max(clip_lo);
        let hi = param.keyframes.get(h.index + 1).map(|k| Tick(k.time.0.saturating_sub(1))).unwrap_or(clip_hi).min(clip_hi);
        let to = if dx.abs() < 2.0 {
            h.orig_media_time
        } else if lo <= hi {
            let dir = if h.reverse { -1.0 } else { 1.0 };
            let dm = (dx as f64 / h.orig_body_w.max(1.0) as f64) * h.orig_source_span * dir;
            let raw = Tick(h.orig_media_time.0.saturating_add(dm.round() as i64));
            let snapped = rate.snap_nearest(raw);
            if snapped >= lo && snapped <= hi { snapped } else { raw.clamp(lo, hi) }
        } else {
            cur_kf.time
        };
        let cur_val = cur_kf.value.as_f64().unwrap_or(100.0);
        if to != cur_kf.time || (new_val - cur_val).abs() > 1e-4 {
            let params = json!({
                "clip": h.clip.0,
                "effect": eff,
                "param": pid,
                "mediaTime": cur_kf.time.0,
                "to": to.0,
                "value": new_val,
                "merge": true,
                "begin": !h.begun,
            });
            acts.push(("effects.moveKeyframe", params));
            h.media_time = to;
            h.begun = true;
            selected_after_move = kf_ref(it, eff, pid, to);
        }
        next = Some(h);
        percent_tip(ui, new_val);
        ui.ctx().set_cursor_icon(CursorIcon::Move);
    }

    for r in layout.rows.iter().filter(|r| r.kind == TrackKind::Video && !r.lane) {
        let Some(tr) = seq.track(r.track).filter(|t| !t.locked) else { continue };
        let row = r.rect.intersect(area);
        if row.height() <= 0.0 {
            continue;
        }
        for it in &tr.items {
            let lane = app.ui.timeline.video_clip_lane(it);
            let Some((eff, pid, auto_kind)) = video_lane_spec(lane) else { continue };
            let b = body(layout, r, it);
            let vis = b.intersect(row);
            if vis.width() <= 0.0 || band(b).height() < 6.0 {
                continue;
            }
            let edge = EDGE_PX.min(b.width() / 3.0);
            let (x0, x1) = (vis.min.x.max(b.min.x + edge), vis.max.x.min(b.max.x - edge));
            if x1 > x0 {
                let xm = (x0 + x1) / 2.0;
                let c = pos2(xm, video_y_of(b, lane, video_val_at(it, lane, t_at(it, b, xm))));
                app.auto.add(&format!("timeline.clip.{}.{auto_kind}", it.id.0), Rect::from_center_size(c, vec2(12.0, 8.0)), eff);
            }
            let ks = video_keys(it, b, lane);
            let mut hovered_any_kf = false;
            for (i, &(time, val, c, interp)) in ks.iter().enumerate() {
                if !vis.expand2(vec2(6.0, 0.0)).contains(c) {
                    continue;
                }
                let kr = Rect::from_center_size(c, vec2(11.0, 11.0));
                let resp = ui.interact(kr, egui::Id::unique(("tl-video-kf", it.id.0, lane, i)), Sense::click_and_drag());
                app.auto.add(&format!("timeline.clip.{}.{auto_kind}.kf.{i}", it.id.0), kr, "Keyframe");
                let mine = next.filter(|h| h.clip == it.id && h.lane == lane && h.index == i);
                let sel_ref = kf_ref(it, eff, pid, time);
                let is_sel = sel_ref.as_ref().is_some_and(|sr| is_kf_selected(app, sr));
                if resp.hovered() {
                    hovered_any_kf = true;
                }
                if is_sel || mine.is_some() {
                    paint_selected_diamond(&ui.painter().with_clip_rect(area), c);
                } else if resp.hovered() {
                    icons::paint(&ui.painter().with_clip_rect(area), Rect::from_center_size(c, vec2(9.5, 9.5)), Icon::Keyframe, Color32::WHITE);
                }
                if resp.hovered() || mine.is_some() {
                    ui.ctx().set_cursor_icon(CursorIcon::Move);
                }
                if resp.clicked_by(egui::PointerButton::Primary)
                    && let Some(sr) = sel_ref.clone()
                {
                    select_kf(app, sr, shift_held);
                }
                if next.is_none()
                    && resp.drag_started_by(egui::PointerButton::Primary)
                    && let Some(p) = pointer
                {
                    if let Some(sr) = sel_ref {
                        select_kf(app, sr, false);
                    }
                    let (clip_lo, clip_hi) = clip_media_bounds(it, rate);
                    next = Some(VideoKeyDrag {
                        clip: it.id,
                        lane,
                        index: i,
                        media_time: time,
                        orig_media_time: time,
                        orig_value: val,
                        press_pos: p,
                        orig_body_w: b.width().max(1.0),
                        orig_band_h: band(b).height().max(1.0),
                        orig_source_span: (clip_hi - clip_lo).0.max(1) as f64,
                        reverse: it.reverse,
                        begun: false,
                    });
                }
                resp.context_menu(|ui| {
                    for kind in Interpolation::ALL {
                        let label = crate::i18n::t(kind.label());
                        let text = if kind == interp { format!("✓ {label}") } else { label.to_string() };
                        let btn = ui.button(text);
                        app.auto.add(&format!("timeline.clip.{}.{auto_kind}.kf.{i}.interp.{}", it.id.0, interp_name(kind)), btn.rect, label);
                        if btn.clicked() {
                            acts.push((
                                "effects.setInterpolation",
                                json!({"clip": it.id.0, "effect": eff, "param": pid, "mediaTime": time.0, "interpolation": interp_name(kind)}),
                            ));
                            ui.close();
                        }
                    }
                    ui.separator();
                    let b = ui.button(tl!("Delete"));
                    app.auto.add(&format!("timeline.clip.{}.{auto_kind}.kf.{i}.delete", it.id.0), b.rect, "Delete");
                    if b.clicked() {
                        acts.push(("effects.deleteKeyframe", json!({"clip": it.id.0, "effect": eff, "param": pid, "mediaTime": time.0})));
                        ui.close();
                    }
                });
            }
            // Hover ghost diamond on video curve when not over an existing keyframe
            if next.is_none()
                && !hovered_any_kf
                && let Some(hp) = hover_pos
                && hp.x >= x0
                && hp.x <= x1
                && vis.contains(hp)
            {
                let line_y = video_y_of(b, lane, video_val_at(it, lane, t_at(it, b, hp.x)));
                if (hp.y - line_y).abs() <= LINE_HIT_PX {
                    let snapped = rate.snap_nearest(t_at(it, b, hp.x)).clamp(it.start, last_playable_frame(it, rate));
                    let gx = x_of(it, b, snapped);
                    let gy = video_y_of(b, lane, video_val_at(it, lane, snapped));
                    paint_ghost_diamond(&ui.painter().with_clip_rect(vis.expand(6.0)), pos2(gx, gy));
                }
            }
        }
    }
    if !primary_down {
        next = None;
    }
    match next {
        Some(h) => ui.data_mut(|d| {
            d.insert_temp(video_key_drag_id(), h);
        }),
        None => ui.data_mut(|d| d.remove::<VideoKeyDrag>(video_key_drag_id())),
    }
    run(app, acts);
    if let Some(sr) = selected_after_move {
        select_kf(app, sr, false);
    }
}

/// Step to the previous (`dir < 0`) or next (`dir > 0`) keyframe on `(clip, effect, param)`,
/// moving the playhead there and selecting that keyframe on the Timeline.
pub fn step_track_clip_keyframe(app: &mut FilmcraftApp, clip: ClipId, effect: &str, param: &str, dir: i32) -> bool {
    let Some(seq) = app.session.active_sequence() else { return false };
    let Some((_, it)) = seq.find_item(clip) else { return false };
    let Some(p) = it.effect(effect).and_then(|e| e.param(param)) else { return false };
    if p.keyframes.is_empty() {
        return false;
    }
    let mut times: Vec<(Tick, Tick)> = p.keyframes.iter().map(|k| (timeline_time(it, k.time), k.time)).collect();
    times.sort_by_key(|&(tl, _)| tl);
    // Anchor on the currently selected timeline keyframe on this parameter if any, else the playhead.
    let anchor = app
        .ui
        .timeline_keyframe_focus
        .then(|| {
            app.ui
                .keyframe_selection
                .iter()
                .find(|k| k.clip == clip.0 && k.param == param && it.effects.get(k.effect).is_some_and(|e| e.effect == effect))
                .map(|k| timeline_time(it, k.time))
        })
        .flatten()
        .unwrap_or_else(|| app.session.playhead());
    let picked = if dir < 0 {
        times.iter().rev().find(|&&(tl, _)| tl < anchor).or_else(|| times.first()).copied()
    } else {
        times.iter().find(|&&(tl, _)| tl > anchor).or_else(|| times.last()).copied()
    };
    let Some((tl_t, media_t)) = picked else { return false };
    if let Some(kr) = kf_ref(it, effect, param, media_t) {
        select_kf(app, kr, false);
    }
    app.session.set_playhead(tl_t.max(Tick::ZERO));
    true
}

/// Arrow-key navigation across keyframes on the Timeline when a timeline keyframe is selected.
pub fn step_selected_clip_keyframe(app: &mut FilmcraftApp, dir: i32) -> bool {
    if !app.ui.timeline_keyframe_focus {
        return false;
    }
    let target = app.session.active_sequence().and_then(|seq| {
        app.ui.keyframe_selection.iter().find_map(|k| {
            let (_, it) = seq.find_item(ClipId(k.clip))?;
            let eff = it.effects.get(k.effect)?.effect.clone();
            Some((it.id, eff, k.param.clone()))
        })
    });
    let Some((clip, eff, param)) = target else {
        app.ui.timeline_keyframe_focus = false;
        return false;
    };
    step_track_clip_keyframe(app, clip, &eff, &param, dir)
}

/// Toggle (add or delete) a keyframe at the current playhead on `(clip, effect, param)` — used by
/// the track-header `◆` button.
pub fn toggle_keyframe_at_playhead(app: &mut FilmcraftApp, clip: ClipId, effect: &str, param: &str) {
    let Some(seq) = app.session.active_sequence() else { return };
    let Some((_, it)) = seq.find_item(clip) else { return };
    let ph = app.session.playhead();
    let rate = seq.settings.frame_rate;
    let clamped = rate.snap_nearest(ph).clamp(it.start, last_playable_frame(it, rate));
    let tol = rate.frame_duration().0 / 2 + 1;
    let existing = it
        .effect(effect)
        .and_then(|e| e.param(param))
        .and_then(|p| p.keyframes.iter().find(|k| (timeline_time(it, k.time).0 - clamped.0).abs() <= tol).map(|k| k.time));
    if let Some(mt) = existing {
        run(app, vec![("effects.deleteKeyframe", json!({"clip": clip.0, "effect": effect, "param": param, "mediaTime": mt.0}))]);
        app.ui.keyframe_selection.retain(|k| !(k.clip == clip.0 && k.param == param && k.time == mt));
        if app.ui.keyframe_selection.is_empty() {
            app.ui.timeline_keyframe_focus = false;
        }
    } else {
        let mt = it.effect_time_at(clamped);
        run(app, vec![("effects.addKeyframe", json!({"clip": clip.0, "effect": effect, "param": param, "time": clamped.0}))]);
        if let Some(seq_after) = app.session.active_sequence()
            && let Some((_, it_after)) = seq_after.find_item(clip)
            && let Some(p) = it_after.effect(effect).and_then(|e| e.param(param))
            && let Some(kf) = p.keyframes.iter().min_by_key(|k| (k.time.0 - mt.0).abs())
            && let Some(kr) = kf_ref(it_after, effect, param, kf.time)
        {
            select_kf(app, kr, false);
        }
    }
}

/// Delete the timeline-selected keyframes (on Timeline Delete/Backspace) without deleting the clip,
/// then select a remaining keyframe on the same parameter if one exists.
pub fn delete_selected_timeline_keyframes(app: &mut FilmcraftApp) -> bool {
    if !app.ui.timeline_keyframe_focus {
        return false;
    }
    let live: Vec<KeyframeRef> = app
        .session
        .active_sequence()
        .map(|seq| {
            app.ui
                .keyframe_selection
                .iter()
                .filter(|k| {
                    seq.find_item(ClipId(k.clip))
                        .and_then(|(_, it)| it.effects.get(k.effect))
                        .and_then(|e| e.params.get(&k.param))
                        .is_some_and(|p| p.keyframes.iter().any(|kf| kf.time == k.time))
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    if live.is_empty() {
        app.ui.timeline_keyframe_focus = false;
        return false;
    }
    let anchor = live[0].clone();
    if let Err(e) = app.session.execute("effects.deleteKeyframe", json!({"keyframes": live})) {
        app.ui.status = e.to_string();
        return true;
    }
    let next_sel = app.session.active_sequence().and_then(|seq| {
        let (_, it) = seq.find_item(ClipId(anchor.clip))?;
        let p = it.effects.get(anchor.effect)?.params.get(&anchor.param)?;
        let nearest = p.keyframes.iter().min_by_key(|kf| (kf.time.0 - anchor.time.0).abs())?;
        Some(KeyframeRef { time: nearest.time, ..anchor.clone() })
    });
    match next_sel {
        Some(kr) => select_kf(app, kr, false),
        None => {
            app.ui.keyframe_selection.clear();
            app.ui.timeline_keyframe_focus = false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_project::{ItemId, Label};

    fn clip(speed: f64, reverse: bool) -> TrackItem {
        TrackItem {
            custom_label_color: None,
            id: ClipId(1),
            item: ItemId(1),
            name: String::new(),
            label: Label::Iris,
            start: Tick(1_000),
            duration: Tick(4_000),
            source_in: Tick(500),
            speed,
            reverse,
            enabled: true,
            link: None,
            group: None,
            effects: filmcraft_project::effect::intrinsic_audio(),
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
    fn keyframes_sit_where_their_media_time_plays() {
        for (speed, reverse) in [(1.0, false), (2.0, false), (0.5, false), (1.0, true), (2.0, true)] {
            let it = clip(speed, reverse);
            for t in [1_000, 1_001, 2_500, 4_999] {
                let m = it.moving_source_time_at(Tick(t));
                assert!((timeline_time(&it, m).0 - t).abs() <= 1, "speed {speed} reverse {reverse}: {t}");
            }
        }
    }

    #[test]
    fn damaged_keyframe_times_do_not_panic() {
        for (speed, reverse) in [(1.0, false), (1e-12, true), (f64::NAN, false), (-3.0, true)] {
            let mut it = clip(speed, reverse);
            let p = it.effect_mut("volume").and_then(|e| e.param_mut("level")).unwrap();
            p.put_keyframe(Tick(i64::MIN), filmcraft_project::ParamValue::Float(f64::NAN));
            p.put_keyframe(Tick(i64::MAX), filmcraft_project::ParamValue::Float(1e300));
            let body = Rect::from_min_max(pos2(0.0, 0.0), pos2(400.0, 80.0));
            assert_eq!(keys(&it, body).len(), 2);
        }
    }

    #[test]
    fn the_waveform_gain_is_the_volume_that_plays() {
        let mut it = clip(1.0, false);
        assert_eq!(gain_at(&it, Tick(2_000)), 1.0);
        let e = it.effect_mut("volume").unwrap();
        e.param_mut("level").unwrap().value = filmcraft_project::ParamValue::Float(-6.0);
        assert!((gain_at(&it, Tick(2_000)) - 0.501).abs() < 0.01);
        let e = it.effect_mut("volume").unwrap();
        e.param_mut("bypass").unwrap().value = filmcraft_project::ParamValue::Bool(true);
        assert_eq!(gain_at(&it, Tick(2_000)), 1.0, "bypassed");
    }

    #[test]
    fn the_line_follows_the_level() {
        let mut it = clip(1.0, false);
        let body = Rect::from_min_max(pos2(0.0, 0.0), pos2(400.0, 80.0));
        let flat = line(&it, body, 0.0, 400.0);
        assert_eq!(flat.len(), 2);
        assert!(flat.iter().all(|p| (p.y - y_of(body, 0.0)).abs() < 1e-3));
        let p = it.effect_mut("volume").and_then(|e| e.param_mut("level")).unwrap();
        p.put_keyframe(Tick(500), filmcraft_project::ParamValue::Float(0.0));
        p.put_keyframe(Tick(4_500), filmcraft_project::ParamValue::Float(-20.0));
        let ramp = line(&it, body, 0.0, 400.0);
        assert!(ramp.len() > 100);
        assert!(ramp.windows(2).all(|w| w[1].y >= w[0].y), "goes down as the level falls");
        assert!(ramp.last().unwrap().y > y_of(body, -19.0));
        // damaged geometry draws nothing silly rather than looping or panicking
        assert_eq!(line(&it, body, 0.0, f32::NAN).len(), 2);
        assert!(line(&it, body, 0.0, f32::INFINITY).len() <= 4097);
    }
}

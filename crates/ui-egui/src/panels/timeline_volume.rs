//! On-clip keyframe lines in the Timeline (#223): audio Volume and Panner (Balance) and video
//! Opacity, drawn and edited with the framework's value line. This module maps each clip parameter
//! to the line's points and keyframes, plus track-header keyframe navigation and toggling.
//!
//! Automation ids: `timeline.clip.<id>.<volume|panner|opacity>` (the line) and
//! `timeline.clip.<id>.<volume|panner|opacity>.kf.<n>` (the keyframes).

use craft::behavior::GestureId;
use craft::timeline::ValueKey;
use filmcraft_project::{ClipId, Param, ParamValue, Sequence, TrackId, TrackItem};
use filmcraft_time::{FrameRate, Tick};
use serde_json::json;

use super::mixer::{FADER_RANGE, FADER_SCALE, FLOOR_LABEL};
use super::timeline::lines::{LineData, sampled};
use crate::state::{AudioClipLane, TimelineView, VideoClipLane};

/// Which clip parameter an on-clip Timeline value line edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClipLaneSpec {
    AudioVolume,
    AudioPanner,
    VideoOpacity,
}

impl ClipLaneSpec {
    pub(crate) fn effect(self) -> &'static str {
        match self {
            Self::AudioVolume => "volume",
            Self::AudioPanner => "panner",
            Self::VideoOpacity => "opacity",
        }
    }

    pub(crate) fn param(self) -> &'static str {
        match self {
            Self::AudioVolume => "level",
            Self::AudioPanner => "balance",
            Self::VideoOpacity => "opacity",
        }
    }

    pub(crate) fn key_suffix(self) -> &'static str {
        match self {
            Self::AudioVolume => "volume",
            Self::AudioPanner => "panner",
            Self::VideoOpacity => "opacity",
        }
    }

    /// The `kind` token reported by `ui.timeline.hit` for a press on this line.
    pub(crate) fn hit_kind(self) -> &'static str {
        self.key_suffix()
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::AudioVolume => tl!("Volume").to_string(),
            Self::AudioPanner => tl!("Panner").to_string(),
            Self::VideoOpacity => tl!("Opacity").to_string(),
        }
    }

    pub(crate) fn default_value(self) -> f64 {
        match self {
            Self::AudioVolume | Self::AudioPanner => 0.0,
            Self::VideoOpacity => 100.0,
        }
    }

    pub(crate) fn clamp(self, value: f64) -> f64 {
        match self {
            Self::AudioVolume => value.clamp(*FADER_RANGE.start(), *FADER_RANGE.end()),
            Self::AudioPanner => value.clamp(-100.0, 100.0),
            Self::VideoOpacity => value.clamp(0.0, 100.0),
        }
    }

    /// Normalised vertical position (0 bottom to 1 top) for `value`.
    pub(crate) fn position(self, value: f64) -> f32 {
        let p = match self {
            Self::AudioVolume => FADER_SCALE.position(&FADER_RANGE, value) as f32,
            Self::AudioPanner => ((value + 100.0) / 200.0) as f32,
            Self::VideoOpacity => (value / 100.0) as f32,
        };
        if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Parameter value corresponding to normalised position `p` (0 bottom to 1 top).
    pub(crate) fn value_at(self, p: f32) -> f64 {
        let n = f64::from(p.clamp(0.0, 1.0));
        match self {
            Self::AudioVolume => FADER_SCALE.value_at(&FADER_RANGE, n),
            Self::AudioPanner => -100.0 + 200.0 * n,
            Self::VideoOpacity => 100.0 * n,
        }
    }

    /// Drag tooltip text for `value`.
    pub(crate) fn format_tip(self, value: f64) -> String {
        match self {
            Self::AudioVolume => {
                let db = if value <= filmcraft_project::mixer::FADER_MIN_DB { FLOOR_LABEL.to_owned() } else { format!("{value:+.2}") };
                tlf!("{db} dB", db)
            }
            Self::AudioPanner => {
                if value.abs() < 0.5 {
                    tl!("C").to_string()
                } else if value < 0.0 {
                    format!("L {:.0}", -value)
                } else {
                    format!("R {:.0}", value)
                }
            }
            Self::VideoOpacity => format!("{value:.0}%"),
        }
    }
}

/// Active on-clip lane for `clip` in `seq`, or `None` when the clip shows no line (video `None`
/// or an audio clip whose track currently displays a track-automation lane).
pub(crate) fn active_lane(view: &TimelineView, seq: &Sequence, clip: ClipId) -> Option<ClipLaneSpec> {
    if let Some(tr) = seq.audio_tracks.iter().find(|t| t.item(clip).is_some()) {
        if view.track_lanes.get(&tr.id.0).is_some_and(|lane| super::timeline_automation::has_lane(tr, lane)) {
            return None;
        }
        return Some(match view.audio_clip_lane(clip) {
            AudioClipLane::Volume => ClipLaneSpec::AudioVolume,
            AudioClipLane::Panner => ClipLaneSpec::AudioPanner,
        });
    }
    if seq.video_tracks.iter().any(|t| t.item(clip).is_some()) {
        return match view.video_clip_lane(clip) {
            VideoClipLane::None => None,
            VideoClipLane::Opacity => Some(ClipLaneSpec::VideoOpacity),
        };
    }
    None
}

fn param_of(it: &TrackItem, spec: ClipLaneSpec) -> Option<&Param> {
    it.effect(spec.effect())?.param(spec.param())
}

fn value_of_at(it: &TrackItem, spec: ClipLaneSpec, t: Tick) -> f64 {
    let mt = match spec {
        ClipLaneSpec::VideoOpacity => it.effect_time_at(t),
        ClipLaneSpec::AudioVolume | ClipLaneSpec::AudioPanner => it.source_time_at(t),
    };
    param_of(it, spec).map_or(spec.default_value(), |p| p.f64_at(mt))
}

fn level(it: &TrackItem) -> Option<&Param> {
    param_of(it, ClipLaneSpec::AudioVolume)
}

/// The level (dB) the clip plays at timeline time `t`.
#[cfg(test)]
fn level_at(it: &TrackItem, t: Tick) -> f64 {
    value_of_at(it, ClipLaneSpec::AudioVolume, t)
}

/// The clip's Volume as a gain at timeline time `t`, for its waveform (1 when Volume is off or
/// bypassed, as the mixer plays it).
pub fn gain_at(it: &TrackItem, t: Tick) -> f32 {
    match it.effect("volume").filter(|e| e.enabled && !e.param("bypass").and_then(|p| p.value.as_bool()).unwrap_or(false)) {
        Some(e) => filmcraft_render::audio::db_to_gain(e.f64_at("level", it.source_time_at(t))),
        None => 1.0,
    }
}

/// Evaluate unanimated gain once per visible waveform. For animated
/// volume, preserve source-time mapping, interpolation and bypass rules.
pub(super) fn waveform_gain(it: &TrackItem) -> impl Fn(Tick) -> f32 + '_ {
    let constant = level(it).is_none_or(|p| p.keyframes.is_empty()).then(|| gain_at(it, it.start));
    move |t| constant.unwrap_or_else(|| gain_at(it, t))
}

/// Timeline time of media time `m`, the inverse of [`TrackItem::moving_source_time_at`].
fn timeline_time(it: &TrackItem, m: Tick) -> Tick {
    let rel = if it.reverse { it.source_out().0.saturating_sub(1).saturating_sub(m.0) } else { m.0.saturating_sub(it.source_in.0) };
    Tick(it.start.0.saturating_add((rel as f64 / it.speed.abs().max(1e-6)).round() as i64))
}

/// The fader position (0 to 1) of `db`; a level that is not a number sits at the bottom.
#[cfg(test)]
fn position(db: f64) -> f32 {
    ClipLaneSpec::AudioVolume.position(db)
}

/// The keyframes of `spec` on `it` that play inside the clip, each with the timeline time it plays at. A key trimmed
/// off (before the clip's In or after its Out) still shapes the line's ends but is not one of its keys: held at the
/// clip's edge it would stand on the key there, and a pick there could take it instead.
fn shown_keys_for(it: &TrackItem, spec: ClipLaneSpec) -> impl Iterator<Item = (Tick, &filmcraft_project::Keyframe)> {
    let end = Tick(it.start.0.saturating_add(it.duration.0.max(0)));
    param_of(it, spec).into_iter().flat_map(|param| param.keyframes.iter()).filter_map(move |k| {
        let t = timeline_time(it, k.time);
        (it.start <= t && t <= end).then_some((t, k))
    })
}

/// The value line of `it` for `spec`: straight when unanimated and sampled through its keyframes
/// otherwise. Keys trimmed off the clip are not shown. `None` when the clip lacks the effect.
pub(super) fn clip_line_for(it: &TrackItem, spec: ClipLaneSpec) -> Option<LineData> {
    let param = param_of(it, spec)?;
    let end = Tick(it.start.0.saturating_add(it.duration.0.max(0)));
    let key = format!("timeline.clip.{}.{}", it.id.0, spec.key_suffix());
    // Two endpoints exactly describe a constant level. Check the source
    // curve, since keys outside the trim can still shape the visible line.
    if param.keyframes.is_empty() {
        let y = spec.position(value_of_at(it, spec, it.start));
        let mut points = vec![(it.start, y)];
        if end != it.start {
            points.push((end, y));
        }
        return Some(LineData { points, keys: Vec::new(), name: None, key });
    }
    let keys: Vec<ValueKey> =
        shown_keys_for(it, spec).map(|(t, k)| ValueKey::new(t, spec.position(k.value.as_f64().unwrap_or(spec.default_value())))).collect();
    let mut anchors = vec![it.start, end];
    anchors.extend(keys.iter().map(|k| k.at));
    let points = sampled(anchors, |t| spec.position(value_of_at(it, spec, t)));
    Some(LineData { points, keys, name: None, key })
}

#[cfg(test)]
pub(super) fn clip_line(it: &TrackItem) -> Option<LineData> {
    clip_line_for(it, ClipLaneSpec::AudioVolume)
}

/// The media time and value of each keyframe of `spec` on `it` shown at one of the timeline times `at`.
pub(crate) fn keys_at_for(it: &TrackItem, spec: ClipLaneSpec, at: &[Tick]) -> Vec<(Tick, f64)> {
    shown_keys_for(it, spec).filter(|(t, _)| at.contains(t)).map(|(_, k)| (k.time, k.value.as_f64().unwrap_or(spec.default_value()))).collect()
}

#[cfg(test)]
pub(crate) fn keys_at(it: &TrackItem, at: &[Tick]) -> Vec<(Tick, f64)> {
    keys_at_for(it, ClipLaneSpec::AudioVolume, at)
}

/// Sorted, deduplicated timeline times of `spec` keyframes that are visible inside `[it.start, it.end()]`.
pub(crate) fn visible_keyframe_times(it: &TrackItem, spec: ClipLaneSpec) -> Vec<Tick> {
    let mut times: Vec<Tick> = shown_keys_for(it, spec).map(|(t, _)| t).collect();
    times.sort_unstable();
    times.dedup();
    times
}

/// Whether `playhead` sits inside `it`'s playable timeline span `[it.start, it.end())`.
pub(crate) fn playhead_inside_clip(it: &TrackItem, playhead: Tick) -> bool {
    it.range().contains(playhead)
}

/// Add or remove a keyframe for `spec` on `clip` at the current playhead. Rejects locked tracks
/// and playhead positions outside the clip's playable span `[it.start, it.end())`.
pub(crate) fn toggle_clip_keyframe_at_playhead(
    session: &mut filmcraft_engine::Session,
    track: TrackId,
    clip: ClipId,
    spec: ClipLaneSpec,
) -> Result<bool, String> {
    let playhead = session.playhead();
    let (existing_media, current_val) = {
        let seq = session.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
        let tr = seq.track(track).ok_or_else(|| "track not found".to_string())?;
        if tr.locked {
            return Err(tl!("Track is locked").to_string());
        }
        let it = tr.item(clip).ok_or_else(|| "clip not found".to_string())?;
        if !playhead_inside_clip(it, playhead) {
            return Err(tl!("Playhead is outside the selected clip").to_string());
        }
        let rate = seq.settings.frame_rate;
        let frame = |t: Tick| rate.frame_at(rate.snap_nearest(t));
        let playhead_frame = frame(playhead);
        let existing = shown_keys_for(it, spec).find(|(t, _)| frame(*t) == playhead_frame).map(|(_, k)| k.time);
        (existing, value_of_at(it, spec, playhead))
    };
    if let Some(media) = existing_media {
        session
            .execute("effects.deleteKeyframe", json!({"clip": clip.0, "effect": spec.effect(), "param": spec.param(), "mediaTime": media.0}))
            .map_err(|e| e.to_string())?;
        Ok(false)
    } else {
        session
            .execute("effects.addKeyframe", json!({"clip": clip.0, "effect": spec.effect(), "param": spec.param(), "time": playhead.0, "value": current_val}))
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}

/// Move the playhead to the previous or next visible keyframe of `spec` on `clip` (strictly inside
/// the clip's timeline range). Returns true if the playhead moved.
pub(crate) fn step_clip_keyframe(session: &mut filmcraft_engine::Session, clip: ClipId, spec: ClipLaneSpec, forward: bool) -> bool {
    let playhead = session.playhead();
    let target = session.active_sequence().and_then(|seq| {
        let (_, it) = seq.find_item(clip)?;
        let times = visible_keyframe_times(it, spec);
        if forward { times.into_iter().find(|&t| t > playhead) } else { times.into_iter().rev().find(|&t| t < playhead) }
    });
    if let Some(t) = target {
        let _ = session.execute("playhead.set", json!({"time": t.0}));
        true
    } else {
        false
    }
}

/// Remove any `keyframe_selection` entries that belong to `it` when its visible lane switches away
/// from their `(effect, param)`, leaving selections on other clips intact.
pub(crate) fn prune_hidden_keyframe_selection(selection: &mut Vec<crate::state::KeyframeRef>, it: &TrackItem, visible: Option<ClipLaneSpec>) {
    selection.retain(|k| {
        if k.clip != it.id.0 {
            return true;
        }
        visible.is_some_and(|spec| it.effects.get(k.effect).is_some_and(|e| e.effect == spec.effect()) && k.param == spec.param())
    });
}

/// The active single-clip Keyframe Edit target `(track, clip, spec)` for the focused Timeline pane,
/// or `None` when the Keyframe Edit light is off or its clip no longer exists.
pub(crate) fn active_keyframe_edit(app: &crate::FilmcraftApp) -> Option<(TrackId, ClipId, ClipLaneSpec)> {
    let secondary = app.ui.focused == crate::dock::PanelKind::Timeline2;
    let tv = if secondary { &app.ui.timeline2 } else { &app.ui.timeline };
    let clip = tv.keyframe_edit_clip?;
    let seq = app.session.active_sequence()?;
    let (track, _) = seq.find_item(clip)?;
    let spec = active_lane(tv, seq, clip)?;
    Some((track, clip, spec))
}

/// Toggle the single-clip Keyframe Edit light in `pane`. When turning on, picks the selected clip
/// (preferring one under the playhead), or the topmost clip under the playhead if nothing is
/// selected, ensures its on-clip keyframe curve is visible, and selects it.
pub(crate) fn toggle_keyframe_edit(app: &mut crate::FilmcraftApp, pane: crate::dock::PanelKind) {
    let secondary = pane == crate::dock::PanelKind::Timeline2;
    let already_on = {
        let tv = if secondary { &mut app.ui.timeline2 } else { &mut app.ui.timeline };
        tv.keyframe_edit_clip.take().is_some()
    };
    if already_on {
        app.ui.status = tl!("Keyframe Edit OFF").to_string();
        return;
    }
    let playhead = app.session.playhead();
    let picked = app.session.active_sequence().and_then(|seq| {
        let sel = &app.session.state.selection;
        let selected_under = sel.iter().copied().find_map(|c| {
            let (tr, it) = seq.find_item(c)?;
            playhead_inside_clip(it, playhead).then_some((tr, c, seq.video_tracks.iter().any(|t| t.id == tr)))
        });
        if selected_under.is_some() {
            return selected_under;
        }
        let first_selected = sel.iter().copied().find_map(|c| {
            let (tr, _) = seq.find_item(c)?;
            Some((tr, c, seq.video_tracks.iter().any(|t| t.id == tr)))
        });
        if first_selected.is_some() {
            return first_selected;
        }
        // Fallback: topmost clip under the playhead (audio or video).
        seq.video_tracks
            .iter()
            .rev()
            .find_map(|t| t.items.iter().find(|it| playhead_inside_clip(it, playhead)).map(|it| (t.id, it.id, true)))
            .or_else(|| seq.audio_tracks.iter().find_map(|t| t.items.iter().find(|it| playhead_inside_clip(it, playhead)).map(|it| (t.id, it.id, false))))
    });
    let Some((track, clip, is_video)) = picked else {
        app.ui.status = tl!("Select a clip or move the playhead over one to turn on Keyframe Edit").to_string();
        return;
    };
    let lane_name = {
        let tv = if secondary { &mut app.ui.timeline2 } else { &mut app.ui.timeline };
        if is_video {
            if tv.video_clip_lane(clip) == VideoClipLane::None {
                tv.video_clip_lanes.insert(clip.0, VideoClipLane::Opacity);
            }
            ClipLaneSpec::VideoOpacity.label()
        } else {
            // Show the clip's own curve if the track was displaying track automation.
            tv.track_lanes.remove(&track.0);
            match tv.audio_clip_lane(clip) {
                AudioClipLane::Volume => ClipLaneSpec::AudioVolume.label(),
                AudioClipLane::Panner => ClipLaneSpec::AudioPanner.label(),
            }
        }
    };
    {
        let tv = if secondary { &mut app.ui.timeline2 } else { &mut app.ui.timeline };
        tv.keyframe_edit_clip = Some(clip);
    }
    let _ = app.session.execute("timeline.select", json!({"clips": [clip.0]}));
    app.focus_timeline_pane(pane, None);
    app.dock_focus = Some(pane);
    app.ui.status = format!("Keyframe Edit ON ({lane_name}) · ←/→ step frame · Return drop key · ↑/↓ adjust · Del remove · Esc done");
}

/// Drop a keyframe right at the playhead on the lit clip's active lane (preserving any existing
/// keyframe on that frame rather than toggling it away).
pub(crate) fn drop_keyframe_at_playhead(app: &mut crate::FilmcraftApp) -> Result<String, String> {
    app.stop();
    let Some((track, clip, spec)) = active_keyframe_edit(app) else {
        return Err(tl!("Keyframe Edit is off").to_string());
    };
    let playhead = app.session.playhead();
    let (existing, current_val) = {
        let seq = app.session.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
        let tr = seq.track(track).ok_or_else(|| "track not found".to_string())?;
        if tr.locked {
            return Err(tl!("Track is locked").to_string());
        }
        let it = tr.item(clip).ok_or_else(|| "clip not found".to_string())?;
        if !playhead_inside_clip(it, playhead) {
            return Err(tl!("Move playhead inside the lit clip to drop a keyframe").to_string());
        }
        let rate = seq.settings.frame_rate;
        let frame = |t: Tick| rate.frame_at(rate.snap_nearest(t));
        let playhead_frame = frame(playhead);
        let existing = shown_keys_for(it, spec).find(|(t, _)| frame(*t) == playhead_frame).map(|(_, k)| k.time);
        (existing, value_of_at(it, spec, playhead))
    };
    let lane = spec.label();
    let val_str = spec.format_tip(current_val);
    if existing.is_some() {
        return Ok(format!("{lane} keyframe at playhead ({val_str}) — use ↑/↓ to adjust or Del to remove"));
    }
    app.session
        .execute("effects.addKeyframe", json!({"clip": clip.0, "effect": spec.effect(), "param": spec.param(), "time": playhead.0, "value": current_val}))
        .map_err(|e| e.to_string())?;
    Ok(format!("Dropped {lane} keyframe ({val_str})"))
}

/// Nudge the keyframe at the playhead up or down on the lit clip's active lane. If no keyframe
/// exists on the playhead's frame yet, drops one right at the playhead with the nudged value.
pub(crate) fn nudge_keyframe_at_playhead(app: &mut crate::FilmcraftApp, up: bool, coarse: bool) -> Result<String, String> {
    app.stop();
    let Some((track, clip, spec)) = active_keyframe_edit(app) else {
        return Err(tl!("Keyframe Edit is off").to_string());
    };
    let playhead = app.session.playhead();
    let (existing_media, current_val) = {
        let seq = app.session.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
        let tr = seq.track(track).ok_or_else(|| "track not found".to_string())?;
        if tr.locked {
            return Err(tl!("Track is locked").to_string());
        }
        let it = tr.item(clip).ok_or_else(|| "clip not found".to_string())?;
        if !playhead_inside_clip(it, playhead) {
            return Err(tl!("Move playhead inside the lit clip to adjust keyframes").to_string());
        }
        let rate = seq.settings.frame_rate;
        let frame = |t: Tick| rate.frame_at(rate.snap_nearest(t));
        let playhead_frame = frame(playhead);
        let existing = shown_keys_for(it, spec).find(|(t, _)| frame(*t) == playhead_frame).map(|(_, k)| k.time);
        (existing, value_of_at(it, spec, playhead))
    };
    let step = match (spec, coarse) {
        (ClipLaneSpec::AudioVolume, false) => 1.5,
        (ClipLaneSpec::AudioVolume, true) => 6.0,
        (ClipLaneSpec::AudioPanner, false) => 10.0,
        (ClipLaneSpec::AudioPanner, true) => 25.0,
        (ClipLaneSpec::VideoOpacity, false) => 5.0,
        (ClipLaneSpec::VideoOpacity, true) => 20.0,
    };
    let next_val = spec.clamp(current_val + if up { step } else { -step });
    if let Some(media) = existing_media {
        app.session
            .execute("effects.setKeyframe", json!({"clip": clip.0, "effect": spec.effect(), "param": spec.param(), "mediaTime": media.0, "value": next_val}))
            .map_err(|e| e.to_string())?;
    } else {
        app.session
            .execute("effects.addKeyframe", json!({"clip": clip.0, "effect": spec.effect(), "param": spec.param(), "time": playhead.0, "value": next_val}))
            .map_err(|e| e.to_string())?;
    }
    Ok(format!("{}: {}", spec.label(), spec.format_tip(next_val)))
}

/// Key actions intercepted directly in `raw_input_hook` while single-clip Timeline Keyframe Edit
/// mode is active, so dock focus or alternate shortcut presets never swallow Return / Up / Down /
/// Delete while Left / Right keep stepping frames normally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyframeEditKey {
    Drop,
    Nudge { up: bool, coarse: bool },
    Delete,
    Exit,
}

fn kf_key_queue_id() -> egui::Id {
    egui::Id::unique("filmcraft-keyframe-edit-keys")
}

fn kf_nudge_frame_id() -> egui::Id {
    egui::Id::unique("filmcraft-keyframe-edit-nudge-frame")
}

/// Whether single-clip Keyframe Edit consumed an `ArrowUp`/`ArrowDown` nudge on this pass, so
/// `craft-timeline`'s built-in `NavMove::Up/Down` edit-point jump is ignored on the same frame.
pub(crate) fn nudged_this_frame(ctx: &egui::Context) -> bool {
    let frame = ctx.cumulative_frame_nr();
    ctx.data(|d| d.get_temp::<u64>(kf_nudge_frame_id())) == Some(frame)
}

/// Intercepts Return, Up/Down (with optional Shift), and Delete/Backspace in `raw_input_hook`
/// while single-clip Timeline Keyframe Edit is active and no text field has focus. Consumes the
/// matched key press from `raw_input.events` so nothing else handles it, and queues the action
/// for [`drain_keyframe_edit_keys`].
pub(crate) fn intercept_keyframe_edit_keys(app: &crate::FilmcraftApp, ctx: &egui::Context, events: &mut Vec<egui::Event>) {
    if !matches!(app.ui.focused, crate::dock::PanelKind::Timeline | crate::dock::PanelKind::Timeline2)
        || crate::framework::field_focused(ctx, None)
        || active_keyframe_edit(app).is_none()
    {
        return;
    }
    let mut queued: Vec<KeyframeEditKey> = Vec::new();
    events.retain(|ev| {
        let egui::Event::Key { key, pressed, repeat, modifiers, .. } = ev else {
            return true;
        };
        if !*pressed || modifiers.command || modifiers.ctrl || modifiers.alt {
            return true;
        }
        let action = match (*key, modifiers.shift) {
            (egui::Key::Enter, false) if !*repeat => Some(KeyframeEditKey::Drop),
            (egui::Key::Enter, false) => return false, // ignore key-repeat on Return
            (egui::Key::ArrowUp, shift) => Some(KeyframeEditKey::Nudge { up: true, coarse: shift }),
            (egui::Key::ArrowDown, shift) => Some(KeyframeEditKey::Nudge { up: false, coarse: shift }),
            (egui::Key::Backspace | egui::Key::Delete, false) if !*repeat => Some(KeyframeEditKey::Delete),
            (egui::Key::Backspace | egui::Key::Delete, false) => return false,
            (egui::Key::Escape, false) if !*repeat => Some(KeyframeEditKey::Exit),
            _ => None,
        };
        if let Some(a) = action {
            queued.push(a);
            false
        } else {
            true
        }
    });
    if !queued.is_empty() {
        ctx.data_mut(|d| {
            let buf = d.get_temp_mut_or_default::<Vec<KeyframeEditKey>>(kf_key_queue_id());
            buf.extend(queued);
        });
    }
}

/// Drains and runs any key actions queued by [`intercept_keyframe_edit_keys`] or observed in
/// `pass_events` (deduplicated per frame so desktop and synthetic input never double-run).
pub(crate) fn drain_keyframe_edit_keys(app: &mut crate::FilmcraftApp, ctx: &egui::Context) -> Vec<KeyframeEditKey> {
    let mut actions: Vec<KeyframeEditKey> = ctx.data_mut(|d| {
        let buf = d.get_temp_mut_or_default::<Vec<KeyframeEditKey>>(kf_key_queue_id());
        std::mem::take(buf)
    });
    if actions.is_empty()
        && matches!(app.ui.focused, crate::dock::PanelKind::Timeline | crate::dock::PanelKind::Timeline2)
        && !crate::framework::field_focused(ctx, None)
        && active_keyframe_edit(app).is_some()
    {
        actions = crate::framework::pass_keyframe_edit_keys(ctx);
    }
    for &action in &actions {
        match action {
            KeyframeEditKey::Drop => match drop_keyframe_at_playhead(app) {
                Ok(msg) | Err(msg) => app.ui.status = msg,
            },
            KeyframeEditKey::Nudge { up, coarse } => {
                let frame = ctx.cumulative_frame_nr();
                ctx.data_mut(|d| d.insert_temp(kf_nudge_frame_id(), frame));
                match nudge_keyframe_at_playhead(app, up, coarse) {
                    Ok(msg) | Err(msg) => app.ui.status = msg,
                }
            }
            KeyframeEditKey::Delete => match delete_keyframe_at_playhead(app) {
                Ok(Some(msg)) => app.ui.status = msg,
                Ok(None) => app.ui.status = tl!("No keyframe at playhead (press Esc to exit Keyframe Edit)").to_string(),
                Err(msg) => app.ui.status = msg,
            },
            KeyframeEditKey::Exit => {
                if app.ui.focused == crate::dock::PanelKind::Timeline2 {
                    app.ui.timeline2.keyframe_edit_clip = None;
                } else {
                    app.ui.timeline.keyframe_edit_clip = None;
                }
                app.ui.status = tl!("Keyframe Edit OFF").to_string();
            }
        }
    }
    actions
}

/// Delete the keyframe on the playhead's frame of the lit clip's active lane, returning `Ok(None)`
/// if no keyframe sits on that frame.
pub(crate) fn delete_keyframe_at_playhead(app: &mut crate::FilmcraftApp) -> Result<Option<String>, String> {
    app.stop();
    let Some((track, clip, spec)) = active_keyframe_edit(app) else {
        return Ok(None);
    };
    let playhead = app.session.playhead();
    let existing_media = {
        let seq = app.session.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
        let tr = seq.track(track).ok_or_else(|| "track not found".to_string())?;
        if tr.locked {
            return Err(tl!("Track is locked").to_string());
        }
        let it = tr.item(clip).ok_or_else(|| "clip not found".to_string())?;
        if !playhead_inside_clip(it, playhead) {
            return Ok(None);
        }
        let rate = seq.settings.frame_rate;
        let frame = |t: Tick| rate.frame_at(rate.snap_nearest(t));
        let playhead_frame = frame(playhead);
        shown_keys_for(it, spec).find(|(t, _)| frame(*t) == playhead_frame).map(|(_, k)| k.time)
    };
    let Some(media) = existing_media else {
        return Ok(None);
    };
    app.session
        .execute("effects.deleteKeyframe", json!({"clip": clip.0, "effect": spec.effect(), "param": spec.param(), "mediaTime": media.0}))
        .map_err(|e| e.to_string())?;
    Ok(Some(format!("Removed {} keyframe", spec.label())))
}

/// A level (dB) a Shift drag moves: a keyframe's, named by its media time, or with `None` the one of a clip without any.
type Level = (Option<Tick>, f64);

/// A Shift drag of the Volume line of one of several selected audio clips: it moves the level of all of them.
#[derive(Clone, Debug)]
pub(crate) struct VolumesDrag {
    /// The gesture.
    pub id: GestureId,
    /// The level (dB) under the pointer when it began.
    pub from: f64,
    /// The levels it moves, as they were then.
    pub levels: Vec<(ClipId, Level)>,
}

impl VolumesDrag {
    /// The drag that starts on the line of `clip` at `from` dB; `None` when no other selected clip has a Volume to move
    /// with it, so the drag is that line's alone.
    pub(crate) fn begin(session: &filmcraft_engine::Session, id: GestureId, clip: ClipId, from: f64) -> Option<Self> {
        let selection = &session.state.selection;
        let seq = session.active_sequence().filter(|_| selection.contains(&clip))?;
        let items = || seq.audio_tracks.iter().filter(|t| !t.locked).flat_map(|t| &t.items).filter(|it| selection.contains(&it.id) && level(it).is_some());
        items().nth(1)?;
        let levels = items().flat_map(|it| levels_at(it, session.playhead(), seq.settings.frame_rate).into_iter().map(|l| (it.id, l))).collect();
        Some(VolumesDrag { id, from, levels })
    }

    /// What the levels change by (dB) with the pointer at `to` dB: the same for all, so it ends where the first of them
    /// reaches an end of the range. One that is there from the start stays there and does not hold the others.
    pub(crate) fn change(&self, to: f64) -> f64 {
        let (floor, top) = (*FADER_RANGE.start(), *FADER_RANGE.end());
        let levels = || self.levels.iter().map(|(_, (_, level))| *level);
        let down = levels().filter(|l| *l > floor).map(|l| floor - l).fold(floor - top, f64::max);
        let up = levels().filter(|l| *l < top).map(|l| top - l).fold(top - floor, f64::min);
        (to - self.from).clamp(down, up)
    }
}

/// The levels of `it` that a Shift drag moves with the playhead at `playhead`: the keyframe on the playhead's frame, or
/// the two around it (one where the clip has none on the other side), also one trimmed off the clip, which still shapes
/// the line there. A clip the playhead is not on moves as a whole, with all its keyframes, and so does one that has none.
fn levels_at(it: &TrackItem, playhead: Tick, rate: FrameRate) -> Vec<Level> {
    let Some(param) = level(it) else { return Vec::new() };
    let db = |value: &ParamValue| value.as_f64().unwrap_or(0.0);
    if param.keyframes.is_empty() {
        return vec![(None, db(&param.value))];
    }
    let mut keys: Vec<(Tick, Level)> = param.keyframes.iter().map(|k| (timeline_time(it, k.time), (Some(k.time), db(&k.value)))).collect();
    if !it.range().contains(playhead) {
        return param.keyframes.iter().map(|k| (Some(k.time), db(&k.value))).collect();
    }
    keys.sort_by_key(|(t, _)| *t);
    // a keyframe can sit a little off the frame it belongs to: its media's frames are not the sequence's
    let frame = |t: Tick| rate.frame_at(rate.snap_nearest(t));
    let on: Vec<Level> = keys.iter().filter(|(t, _)| frame(*t) == frame(playhead)).map(|(_, l)| *l).collect();
    if !on.is_empty() {
        return on;
    }
    let after = keys.partition_point(|(t, _)| *t < playhead);
    keys[after.saturating_sub(1)..(after + 1).min(keys.len())].iter().map(|(_, l)| *l).collect()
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
    fn a_flat_volume_uses_two_points_but_trimmed_curves_keep_their_shape() {
        let mut it = clip(1.0, false);
        let line = clip_line(&it).unwrap();
        assert_eq!(line.points, vec![(it.start, position(0.0)), (it.end(), position(0.0))]);
        let param = it.effect_mut("volume").unwrap().param_mut("level").unwrap();
        param.put_keyframe(Tick(0), filmcraft_project::ParamValue::Float(-12.0));
        param.put_keyframe(Tick(5000), filmcraft_project::ParamValue::Float(0.0));
        let curve = clip_line(&it).unwrap();
        assert!(curve.keys.is_empty());
        assert!(curve.points.len() > 2);
        for (t, y) in curve.points {
            assert_eq!(y, position(level_at(&it, t)));
        }
    }

    #[test]
    fn damaged_keyframe_times_do_not_panic() {
        for (speed, reverse) in [(1.0, false), (1e-12, true), (f64::NAN, false), (-3.0, true)] {
            let mut it = clip(speed, reverse);
            let p = it.effect_mut("volume").and_then(|e| e.param_mut("level")).unwrap();
            p.put_keyframe(Tick(i64::MIN), filmcraft_project::ParamValue::Float(f64::NAN));
            p.put_keyframe(Tick(i64::MAX), filmcraft_project::ParamValue::Float(1e300));
            let line = clip_line(&it).expect("the clip has a Volume effect");
            let end = Tick(it.start.0.saturating_add(it.duration.0));
            assert!(line.keys.iter().all(|k| it.start <= k.at && k.at <= end), "keys far off the clip are not shown, speed {speed}");
            assert!(line.keys.iter().all(|k| k.position.is_finite() && (0.0..=1.0).contains(&k.position)), "speed {speed}");
            assert!(line.points.iter().all(|(_, p)| p.is_finite()), "speed {speed}");
            assert!(line.points.windows(2).all(|w| w[0].0 <= w[1].0), "points stay in time order, speed {speed}");
        }
    }

    /// A key trimmed off before the clip's In is not shown, so the key at the In is the only one there and a pick of
    /// it (its menu's Delete) takes that one.
    #[test]
    fn keys_trimmed_off_the_clip_are_not_shown() {
        let mut it = clip(1.0, false);
        let p = it.effect_mut("volume").and_then(|e| e.param_mut("level")).unwrap();
        p.put_keyframe(Tick(100), filmcraft_project::ParamValue::Float(-20.0));
        p.put_keyframe(Tick(500), filmcraft_project::ParamValue::Float(-6.0));
        p.put_keyframe(Tick(2_500), filmcraft_project::ParamValue::Float(0.0));
        let line = clip_line(&it).unwrap();
        assert_eq!(line.keys.iter().map(|k| k.at).collect::<Vec<_>>(), vec![it.start, Tick(3_000)], "the trimmed-off key is not shown");
        assert_eq!(keys_at(&it, &[it.start]), vec![(Tick(500), -6.0)], "the key at the In, not the one trimmed off");
    }

    #[test]
    fn sampled_waveform_matches_animated_volume_at_each_position() {
        for reverse in [false, true] {
            let mut it = clip(1.0, reverse);
            let level = it.effect_mut("volume").unwrap().param_mut("level").unwrap();
            level.put_keyframe(Tick(500), filmcraft_project::ParamValue::Float(-18.0));
            level.put_keyframe(Tick(3500), filmcraft_project::ParamValue::Float(0.0));
            let sample = waveform_gain(&it);
            assert_ne!(sample(Tick(1000)), sample(Tick(4999)));
            for time in [1000, 1500, 3000, 4999] {
                assert_eq!(sample(Tick(time)), gain_at(&it, Tick(time)));
            }
        }
    }

    #[test]
    fn the_waveform_gain_is_the_volume_that_plays() {
        let mut it = clip(1.0, false);
        assert_eq!(waveform_gain(&it)(Tick(2_000)), gain_at(&it, Tick(2_000)));
        assert_eq!(gain_at(&it, Tick(2_000)), 1.0);
        let e = it.effect_mut("volume").unwrap();
        e.param_mut("level").unwrap().value = filmcraft_project::ParamValue::Float(-6.0);
        assert!((gain_at(&it, Tick(2_000)) - 0.501).abs() < 0.01);
        let e = it.effect_mut("volume").unwrap();
        e.param_mut("bypass").unwrap().value = filmcraft_project::ParamValue::Bool(true);
        assert_eq!(gain_at(&it, Tick(2_000)), 1.0, "bypassed");
    }
}

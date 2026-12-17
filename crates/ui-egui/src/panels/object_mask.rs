//! SAM 2.1 Object Mask UI: Effect Controls rows (model selector Tiny/Small/Base+/Large with
//! inline download progress, prompt tool selector Add/Sub/Box/Lasso, forward/backward tracking
//! transport, Refine Edges toggle, and mask repair controls) and interactive Program Monitor
//! overlay (cyan glowing contour, green/red prompt dots, live box & freehand lasso drawing).

pub(crate) mod repair;

use craft::behavior::kurbo::{Affine as KurboAffine, Point};
use craft::behavior::{CanvasView, IconId};
use craft::theme::ControlSize;
use craft::timeline::ui::{PropertyRowInfo, RowKind};
use craft::ui::buttons::{Button, IconButton, ToggleButton};
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Shade, Text};
use craft::ui::layout_components::Row;
use craft::ui::pickers::Select;
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::env::Env;
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, pos2, vec2};
use filmcraft_engine::masks::MaskSel;
use filmcraft_engine::object_mask as om;
use filmcraft_project::{ClipId, EffectInstance, Mask, ObjectMaskData, ObjectMaskModel, ObjectPrompt, TrackItem};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::panels::effect_controls::{
    keys::LaneKeys,
    rows::{self, RowContent, RowsBuild},
};
use crate::state::ObjectMaskTool;

pub(crate) const CYAN: Color32 = Color32::from_rgb(0x38, 0xbd, 0xf8);
pub(crate) const GREEN: Color32 = Color32::from_rgb(0x22, 0xc5, 0x5e);
pub(crate) const RED: Color32 = Color32::from_rgb(0xef, 0x44, 0x44);

pub(crate) fn editing(app: &FilmcraftApp, ctx: &egui::Context) -> bool {
    repair::editing(app, ctx)
}

/// Distinct Effect Controls rows emitted for one SAM 2.1 Object Mask.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum ObjectRowKind {
    Model,
    Tools,
    SeparateObject,
    Track,
    RefineEdges,
    RepairMain,
    RepairDetail,
    RepairNav,
    RepairOptions,
    RepairRun,
}

fn push_row(b: &mut RowsBuild, clip: ClipId, effect: usize, mask: usize, kind: ObjectRowKind, label: impl Into<String>) {
    let content = RowContent::ObjectMask { effect, mask, kind };
    b.infos.push(PropertyRowInfo::new(rows::row_key(clip, &content), RowKind::Plain, label.into()).depth(2));
    b.content.push(content);
    b.lanes.push(LaneKeys::default());
}

/// Adds the SAM 2.1 Object Mask rows under an open mask group in Effect Controls.
pub(crate) fn effect_rows(app: &FilmcraftApp, b: &mut RowsBuild, clip: ClipId, effect: usize, mask: usize, obj: &ObjectMaskData, _mt: Tick) {
    push_row(b, clip, effect, mask, ObjectRowKind::Model, tl!("Model"));
    push_row(b, clip, effect, mask, ObjectRowKind::Tools, tl!("Prompt"));
    if obj.sample_ticks.is_none() && !obj.frames.is_empty() {
        push_row(b, clip, effect, mask, ObjectRowKind::SeparateObject, "");
    }
    push_row(b, clip, effect, mask, ObjectRowKind::Track, tl!("Track"));
    push_row(b, clip, effect, mask, ObjectRowKind::RefineEdges, tl!("Refine Edges"));
    if !obj.frames.is_empty() {
        let sel = MaskSel { clip, effect, mask };
        let has_preview = app.session.mask_preview.as_ref().is_some_and(|p| p.matches(&app.session, sel));
        push_row(b, clip, effect, mask, ObjectRowKind::RepairMain, tl!("Refine"));
        push_row(b, clip, effect, mask, ObjectRowKind::RepairDetail, "");
        if !has_preview {
            if !obj.pins.is_empty() {
                push_row(b, clip, effect, mask, ObjectRowKind::RepairNav, "");
            }
            push_row(b, clip, effect, mask, ObjectRowKind::RepairOptions, "");
            push_row(b, clip, effect, mask, ObjectRowKind::RepairRun, "");
        }
    }
}

/// Renders one SAM 2.1 Object Mask row cell in Effect Controls.
pub(crate) fn row_cell(app: &mut FilmcraftApp, ui: &mut egui::Ui, clip: ClipId, effect_idx: usize, mask_idx: usize, kind: ObjectRowKind) {
    let Some(item) = app.session.active_sequence().and_then(|s| s.find_item(clip)).map(|(_, it)| it.clone()) else { return };
    let Some(effect) = item.effects.get(effect_idx) else { return };
    let Some(mask) = effect.masks.get(mask_idx) else { return };
    let Some(obj) = mask.object.as_ref() else { return };
    let mt = crate::panels::effect_controls::effect_time_now(&item, app.session.playhead());
    let mut actions: Vec<(String, Value)> = Vec::new();
    let ctx = RowCtx { clip, effect_idx, effect, mask_idx, obj, mt };

    match kind {
        ObjectRowKind::Model => model_cell(app, ui, &ctx, &mut actions),
        ObjectRowKind::Tools => tools_cell(app, ui, &ctx, &mut actions),
        ObjectRowKind::SeparateObject => separate_object_cell(app, ui, &ctx, &mut actions),
        ObjectRowKind::Track => track_cell(app, ui, &ctx, &mut actions),
        ObjectRowKind::RefineEdges => refine_edges_cell(ui, &ctx, &mut actions),
        ObjectRowKind::RepairMain | ObjectRowKind::RepairDetail | ObjectRowKind::RepairNav | ObjectRowKind::RepairOptions | ObjectRowKind::RepairRun => {
            repair::row_cell(app, ui, &ctx, kind, &mut actions)
        }
    }

    for (cmd, params) in actions {
        if let Err(err) = app.session.execute(&cmd, params) {
            app.ui.status = err.to_string();
        }
    }
}

pub(crate) struct RowCtx<'a> {
    pub clip: ClipId,
    pub effect_idx: usize,
    pub effect: &'a EffectInstance,
    pub mask_idx: usize,
    pub obj: &'a ObjectMaskData,
    pub mt: Tick,
}

fn model_cell(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &RowCtx<'_>, actions: &mut Vec<(String, Value)>) {
    let base = format!("effectControls.{}.mask{}", ctx.effect.effect, ctx.mask_idx);
    let installed = om::model_installed(ctx.obj.model);
    let current = ObjectMaskModel::ALL.iter().position(|m| *m == ctx.obj.model).unwrap_or_default() as u32;
    let entries: Vec<_> = ObjectMaskModel::ALL
        .iter()
        .enumerate()
        .map(|(i, variant)| {
            let info = om::to_variant(*variant).info();
            let mb = info.size() as f64 / 1_048_576.0;
            let ready = om::model_installed(*variant);
            Entry::new(i as u32, format!("{} ({mb:.0} MB){}", info.name, if ready { " ✓" } else { "" }))
        })
        .collect();

    Row::new().show(ui, |ui, _| {
        let select = Select::new(tl!("SAM 2.1 Model"), Bind::given(current), &entries)
            .look(craft::ui::pickers::SelectLook::Fitted)
            .sizing(craft::ui::contract::Sizing::Content)
            .size(ControlSize::Sm)
            .automation_key(format!("{base}.model"));
        for event in select.show(ui).events {
            if let Some(variant) = event.value().and_then(|i| ObjectMaskModel::ALL.get(*i as usize)).copied() {
                let target = json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "mask": ctx.mask_idx});
                let mut set_p = target.clone();
                set_p["model"] = json!(variant.id());
                actions.push(("masks.setObject".into(), set_p));
                if om::model_installed(variant) && !ctx.obj.prompts_at(ctx.mt).is_empty() {
                    let mut re_p = target;
                    re_p["action"] = json!("resegment");
                    actions.push(("masks.objectPrompt".into(), re_p));
                }
            }
        }

        if let Some((job_id, frac, status)) = om::active_download(&app.session, ctx.obj.model) {
            Text::new(format!("{:.0}%", frac * 100.0)).shade(Shade::Muted).show(ui);
            if IconButton::new(IconId::new("close"))
                .label(tl!("Cancel download"))
                .tooltip(status)
                .size(ControlSize::Sm)
                .automation_key(format!("{base}.download.cancel"))
                .show(ui)
                .clicks
                > 0
            {
                actions.push(("masks.objectCancel".into(), json!({"job": job_id})));
            }
            ui.ctx().request_repaint();
        } else if !installed {
            let info = om::to_variant(ctx.obj.model).info();
            let tip = format!("Download {} ({:.0} MB, Apache-2.0) from Hugging Face", info.name, info.size() as f64 / 1_048_576.0);
            if Button::new(tl!("Download"))
                .size(ControlSize::Sm)
                .enabled(om::download_available())
                .tooltip(tip)
                .automation_key(format!("{base}.download"))
                .show(ui)
                .clicks
                > 0
            {
                actions.push(("masks.objectDownloadModel".into(), json!({"model": ctx.obj.model.id()})));
            }
        }
    });
}

fn tools_cell(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &RowCtx<'_>, actions: &mut Vec<(String, Value)>) {
    let base = format!("effectControls.{}.mask{}", ctx.effect.effect, ctx.mask_idx);
    let tools = [
        (ObjectMaskTool::AddClick, "+ Add", "add", "Click subject on Program monitor (drag for box)"),
        (ObjectMaskTool::SubtractClick, "− Sub", "sub", "Click background / area to exclude (or Alt+click)"),
        (ObjectMaskTool::Box, "Box", "box", "Drag a bounding box around the subject"),
        (ObjectMaskTool::Lasso, "Lasso", "lasso", "Draw a freehand loop around the subject (Alt+drag to exclude)"),
    ];
    Row::new().show(ui, |ui, _| {
        for (tool, label, id, tip) in tools {
            let active = app.ui.object_mask_tool == tool;
            let resp = ToggleButton::new(label, Bind::given(active)).size(ControlSize::Sm).tooltip(tip).automation_key(format!("{base}.tool.{id}")).show(ui);
            if resp.value().is_some() {
                app.ui.object_mask_tool = tool;
                actions.push(("masks.select".into(), json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "mask": ctx.mask_idx})));
            }
        }
        let shift = ui.input(|i| i.modifiers.shift);
        if IconButton::new(IconId::new("trash"))
            .label(tl!("Clear object mask prompts"))
            .tooltip(tl!("Clear prompts on current frame (Shift+click: clear all frames)"))
            .size(ControlSize::Sm)
            .automation_key(format!("{base}.clear"))
            .show(ui)
            .clicks
            > 0
        {
            actions.push((
                "masks.objectPrompt".into(),
                json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "mask": ctx.mask_idx, "action": if shift { "clearAll" } else { "clear" }}),
            ));
        }
    });
}

fn separate_object_cell(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &RowCtx<'_>, actions: &mut Vec<(String, Value)>) {
    let base = format!("effectControls.{}.mask{}", ctx.effect.effect, ctx.mask_idx);
    let enabled = ctx.effect.masks[ctx.mask_idx].mode != filmcraft_project::MaskMode::None;
    Row::new().show(ui, |ui, _| {
        for (combine, label, hint) in [
            ("include", tl!("Include object"), tl!("Draw a box around another object, then track it separately to keep it in the mask.")),
            ("exclude", tl!("Exclude object"), tl!("Draw a box around another object, then track it separately to remove it from the mask.")),
        ] {
            if Button::new(label).size(ControlSize::Sm).enabled(enabled).tooltip(hint).automation_key(format!("{base}.{combine}")).show(ui).clicks > 0 {
                app.ui.object_mask_tool = ObjectMaskTool::Box;
                actions
                    .push(("masks.addObject".into(), json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "model": ctx.obj.model.id(), "combine": combine})));
            }
        }
    });
}

fn track_cell(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &RowCtx<'_>, actions: &mut Vec<(String, Value)>) {
    let target = MaskSel { clip: ctx.clip, effect: ctx.effect_idx, mask: ctx.mask_idx };
    let running = om::active_mask_job(&app.session, target);
    let base = format!("effectControls.{}.mask{}", ctx.effect.effect, ctx.mask_idx);

    Row::new().show(ui, |ui, _| {
        for (icon, dir, frames, id, tip) in [
            ("track_mask_backward", "backward", None, "back", tl!("Track object mask backward")),
            ("track_mask_backward_frame", "backward", Some(1), "backFrame", tl!("Track object mask backward 1 frame")),
            ("track_mask_forward_frame", "forward", Some(1), "fwdFrame", tl!("Track object mask forward 1 frame")),
            ("track_mask_forward", "forward", None, "fwd", tl!("Track object mask forward")),
        ] {
            let key = format!("{base}.track.{id}");
            let clicked = if running.is_some() {
                ToggleButton::new(tl!("Cancel object mask job"), Bind::given(true))
                    .icon(IconSpec::svg(IconId::new(icon)))
                    .icon_only()
                    .size(ControlSize::Sm)
                    .automation_key(key)
                    .show(ui)
                    .value()
                    .is_some()
            } else {
                IconButton::new(IconId::new(icon)).label(tip.to_string()).tooltip(tip).size(ControlSize::Sm).automation_key(key).show(ui).clicks > 0
            };
            if clicked {
                if let Some((jid, _, _, _)) = &running {
                    actions.push(("masks.objectCancel".into(), json!({"job": jid})));
                } else {
                    let mut p = json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "mask": ctx.mask_idx, "direction": dir});
                    if let Some(n) = frames {
                        p["frames"] = json!(n);
                    }
                    actions.push(("masks.select".into(), json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "mask": ctx.mask_idx})));
                    actions.push(("masks.objectTrack".into(), p));
                }
            }
        }
        if let Some((_, _, status, _)) = &running {
            Text::new(status.clone()).shade(Shade::Muted).show(ui);
            ui.ctx().request_repaint();
        } else if !ctx.obj.frames.is_empty() {
            let count = ctx.obj.frames.len();
            Text::new(format!("{count} frame{}", if count == 1 { "" } else { "s" })).shade(Shade::Muted).show(ui);
        }
    });
}

fn refine_edges_cell(ui: &mut egui::Ui, ctx: &RowCtx<'_>, actions: &mut Vec<(String, Value)>) {
    let base = format!("effectControls.{}.mask{}", ctx.effect.effect, ctx.mask_idx);
    let shown = Checkbox::new(Bind::given(ctx.obj.edge_refine)).automation_key(format!("{base}.edgeRefine")).show(ui);
    for event in shown.events {
        if let Some(refine) = event.value() {
            actions.push(("masks.setObject".into(), json!({"clip": ctx.clip.0, "effect": ctx.effect_idx, "mask": ctx.mask_idx, "edgeRefine": refine})));
        }
    }
}

// ---------------------------------------------------------------- monitor overlay

#[derive(Clone)]
struct CachedContour {
    key: (u64, usize, usize, i64, usize, usize),
    segments: Vec<([f32; 2], [f32; 2])>,
}

/// Parameters for the Program Monitor Object Mask overlay.
pub(crate) struct MonitorOverlayCtx<'a> {
    pub pic: Rect,
    pub sel: MaskSel,
    pub item: &'a TrackItem,
    pub mt: Tick,
    pub mask: &'a Mask,
    pub obj: &'a ObjectMaskData,
}

pub(crate) struct ScreenCoordMap<'a> {
    view: &'a CanvasView,
    to_doc: KurboAffine,
    to_clip: KurboAffine,
    pub sw: f64,
    pub sh: f64,
}

impl ScreenCoordMap<'_> {
    pub(crate) fn norm_to_screen(&self, nx: f32, ny: f32) -> Pos2 {
        let doc = self.to_doc * Point::new(f64::from(nx) * self.sw, f64::from(ny) * self.sh);
        self.view.to_screen(doc)
    }

    pub(crate) fn screen_to_norm(&self, pos: Pos2) -> [f32; 2] {
        let doc = self.view.to_doc(pos);
        let c = self.to_clip * doc;
        [(c.x / self.sw).clamp(0.0, 1.0) as f32, (c.y / self.sh).clamp(0.0, 1.0) as f32]
    }
}

/// The object to select can be outside the existing cutout. Ask the source cache
/// for this exact frame, leaving the composite and export graph untouched.
pub(crate) fn selection_source(app: &mut FilmcraftApp, ui: &egui::Ui, ctx: &MonitorOverlayCtx<'_>, map: &ScreenCoordMap<'_>) {
    use crate::frames::{FrameKey, Target};
    let item = ctx.item.item;
    let Some(rate) = app.session.project.item(item).map(|i| i.frame_rate()) else { return };
    let frame = rate.frame_at(ctx.mt);
    let scale = (1280. / map.sw.max(map.sh)).min(1.) as f32;
    let key = FrameKey { target: Target::Item(item), frame, size: (scale * 1000.) as u32, revision: app.item_revision(item), draft: false };
    app.frames.request(key, rate.tick_of(frame), scale, &app.session.project, 0);
    let Some(img) = app.frames.get(&key) else {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
        return;
    };
    let texture = app.texture_for(ui.ctx(), "object-selection-source", key, &img);
    let mut mesh = egui::Mesh::with_texture(texture);
    for (x, y) in [(0., 0.), (1., 0.), (1., 1.), (0., 1.)] {
        mesh.vertices.push(egui::epaint::Vertex { pos: map.norm_to_screen(x, y), uv: pos2(x, y), color: Color32::WHITE });
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    ui.painter().with_clip_rect(ctx.pic).add(mesh);
}

/// Program Monitor canvas overlay for a selected SAM 2.1 Object Mask.
pub(crate) fn canvas_controls(app: &mut FilmcraftApp, ui: &mut egui::Ui, view: &CanvasView, pic: Rect) {
    if app.mask_pen.is_some() {
        return;
    }
    let Some(sel) = app.session.state.selected_mask else { return };
    if !app.session.state.selection.contains(&sel.clip) {
        return;
    }
    let ph = app.session.playhead();
    let Some(item) = app.session.active_sequence().and_then(|seq| seq.find_item(sel.clip)).map(|(_, it)| it.clone()) else { return };
    if ph < item.start || ph >= item.end() {
        return;
    }
    let Some(mask) = item.effects.get(sel.effect).and_then(|e| e.masks.get(sel.mask)) else { return };
    let Some(obj) = mask.object.as_ref() else { return };
    let mt = item.effect_time_at(ph);
    let Some(to_doc) = crate::panels::masks::clip_to_doc(app, &item, mt) else { return };
    let to_clip = to_doc.inverse();
    let Some(seq) = app.session.active_sequence() else { return };
    let src_size = filmcraft_render::source_size(&app.session.project, item.item).unwrap_or((seq.settings.width, seq.settings.height));
    let map = ScreenCoordMap { view, to_doc, to_clip, sw: src_size.0.max(1) as f64, sh: src_size.1.max(1) as f64 };
    let ctx = MonitorOverlayCtx { pic, sel, item: &item, mt, mask, obj };
    monitor_overlay(app, ui, &ctx, &map);
}

fn monitor_overlay(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &MonitorOverlayCtx<'_>, map: &ScreenCoordMap<'_>) {
    let painter = ui.painter().with_clip_rect(ctx.pic.expand(8.0));

    if repair::monitor(app, ui, ctx, map) {
        return;
    }
    if ctx.obj.sample_ticks.is_some() && ctx.obj.frame_at(ctx.mt).is_none() && !app.transport_running() {
        selection_source(app, ui, ctx, map);
    }

    // 1. Draw cached glowing contour of the matte at clip time `mt`.
    if let Some(frame) = ctx.obj.frame_at(ctx.mt) {
        let cache_id = egui::Id::unique("obj-mask-contour-cache");
        let rle_sig = frame.rle.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize)) ^ ((frame.x0 as usize) << 16) ^ frame.y0 as usize;
        let key = (ctx.sel.clip.0, ctx.sel.effect, ctx.sel.mask, ctx.mt.0, frame.rle.len(), rle_sig);
        let segments = match ui.data(|d| d.get_temp::<CachedContour>(cache_id)) {
            Some(c) if c.key == key => c.segments,
            _ => {
                let segs = frame.contour_segments();
                ui.data_mut(|d| d.insert_temp(cache_id, CachedContour { key, segments: segs.clone() }));
                segs
            }
        };
        let glow_stroke = Stroke::new(3.0, CYAN.gamma_multiply(0.28));
        let core_stroke = Stroke::new(1.3, CYAN);
        for &(a, b) in &segments {
            let pa = map.norm_to_screen(a[0], a[1]);
            let pb = map.norm_to_screen(b[0], b[1]);
            painter.line_segment([pa, pb], glow_stroke);
            painter.line_segment([pa, pb], core_stroke);
        }
    }

    // 2. Draw existing prompts on this frame.
    let prompts = ctx.obj.prompts_at(ctx.mt);
    draw_prompts(&painter, prompts, map);

    // 3. Interactive click / box / lasso gestures on the picture rect.
    let resp = ui.interact(ctx.pic, egui::Id::unique(("obj-mask-canvas", ctx.sel.clip.0, ctx.sel.effect, ctx.sel.mask)), Sense::click_and_drag());
    crate::automation::access_region(ui, "program.objectMask", ctx.pic, &ctx.mask.name);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
    }

    let mut actions: Vec<(String, Value)> = Vec::new();
    let gctx = GestureCtx { painter: &painter, resp: &resp, sel: ctx.sel, prompts, map };
    handle_gestures(app, ui, &gctx, &mut actions);

    // 4. Compact floating instruction / job status pill at the top of the Program Monitor.
    draw_status_pill(app, ui, &painter, ctx.pic, ctx.sel, ctx.obj);

    if crate::framework::escape_pressed(ui.ctx()) && !crate::framework::field_focused(ui.ctx(), None) {
        actions.push(("masks.select".into(), json!({"none": true})));
    }
    for (c, p) in actions {
        if let Err(e) = app.session.execute(&c, p) {
            app.ui.status = e.to_string();
        }
    }
}

fn draw_prompts(painter: &egui::Painter, prompts: &[ObjectPrompt], map: &ScreenCoordMap<'_>) {
    for prompt in prompts {
        match prompt {
            ObjectPrompt::Point { x, y, positive } => {
                let p = map.norm_to_screen(*x, *y);
                let fill = if *positive { GREEN } else { RED };
                painter.circle_filled(p, 5.5, fill);
                painter.circle_stroke(p, 5.5, Stroke::new(1.5, Color32::WHITE));
                painter.text(p, Align2::CENTER_CENTER, if *positive { "+" } else { "−" }, FontId::proportional(10.0), Color32::WHITE);
            }
            ObjectPrompt::Box { x0, y0, x1, y1 } => {
                let r = Rect::from_two_pos(map.norm_to_screen(*x0, *y0), map.norm_to_screen(*x1, *y1));
                painter.rect_filled(r, 0.0, CYAN.gamma_multiply(0.08));
                painter.rect_stroke(r, 0.0, Stroke::new(1.5, CYAN), egui::StrokeKind::Middle);
            }
            ObjectPrompt::Lasso { points, positive } => {
                if points.len() >= 3 {
                    let mut pts: Vec<Pos2> = points.iter().map(|p| map.norm_to_screen(p[0], p[1])).collect();
                    pts.push(pts[0]);
                    let col = if *positive { CYAN } else { RED };
                    painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.4, col), 5.0, 3.0));
                }
            }
        }
    }
}

struct GestureCtx<'a> {
    painter: &'a egui::Painter,
    resp: &'a egui::Response,
    sel: MaskSel,
    prompts: &'a [ObjectPrompt],
    map: &'a ScreenCoordMap<'a>,
}

fn handle_gestures(app: &FilmcraftApp, ui: &egui::Ui, g: &GestureCtx<'_>, actions: &mut Vec<(String, Value)>) {
    let GestureCtx { painter, resp, sel, prompts, map } = *g;
    let target = |extra: Value| -> Value {
        let mut v = json!({"clip": sel.clip.0, "effect": sel.effect, "mask": sel.mask});
        if let (Some(o), Some(x)) = (v.as_object_mut(), extra.as_object()) {
            for (k, val) in x {
                o.insert(k.clone(), val.clone());
            }
        }
        v
    };

    let alt = ui.input(|i| i.modifiers.alt);
    let tool = app.ui.object_mask_tool;
    let primary = egui::PointerButton::Primary;

    // Right-click near a prompt dot removes that prompt.
    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let hit = prompts.iter().enumerate().find_map(|(i, pr)| match pr {
            ObjectPrompt::Point { x, y, .. } if map.norm_to_screen(*x, *y).distance(pos) <= 12.0 => Some(i),
            _ => None,
        });
        if let Some(i) = hit {
            actions.push(("masks.objectPrompt".into(), target(json!({"action": "remove", "index": i}))));
            return;
        }
    }

    let lasso_id = egui::Id::unique("obj-mask-lasso-pts");
    let box_id = egui::Id::unique("obj-mask-box-origin");

    if tool == ObjectMaskTool::Lasso {
        if resp.drag_started_by(primary)
            && let Some(p) = resp.interact_pointer_pos()
        {
            ui.data_mut(|d| d.insert_temp(lasso_id, vec![p]));
        }
        if resp.dragged_by(primary)
            && let Some(p) = ui.input(|i| i.pointer.latest_pos())
        {
            let mut pts: Vec<Pos2> = ui.data(|d| d.get_temp(lasso_id)).unwrap_or_default();
            if pts.last().is_none_or(|last| last.distance(p) >= 4.0) {
                pts.push(p);
                ui.data_mut(|d| d.insert_temp(lasso_id, pts.clone()));
            }
            if pts.len() >= 2 {
                let col = if alt { RED } else { CYAN };
                painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.8, col), 5.0, 3.0));
                if let Some(&first) = pts.first() {
                    painter.line_segment([*pts.last().unwrap_or(&first), first], Stroke::new(1.0, col.gamma_multiply(0.5)));
                }
            }
        }
        if resp.drag_stopped_by(primary) {
            let pts: Vec<Pos2> = ui.data_mut(|d| d.remove_temp(lasso_id)).unwrap_or_default();
            if pts.len() >= 3 {
                let norm_pts: Vec<[f32; 2]> = pts.into_iter().map(|p| map.screen_to_norm(p)).collect();
                actions
                    .push(("masks.objectPrompt".into(), target(json!({"action": "add", "prompt": {"kind": "lasso", "points": norm_pts, "positive": !alt}}))));
            }
        }
        return;
    }

    // Click (point prompt) or Drag (bounding box prompt).
    if resp.drag_started_by(primary)
        && let Some(o) = ui.input(|i| i.pointer.press_origin())
    {
        ui.data_mut(|d| d.insert_temp(box_id, o));
    }
    if resp.dragged_by(primary)
        && let (Some(o), Some(p)) = (ui.data(|d| d.get_temp::<Pos2>(box_id)), ui.input(|i| i.pointer.latest_pos()))
        && o.distance(p) >= 6.0
    {
        let r = Rect::from_two_pos(o, p);
        painter.rect_filled(r, 0.0, CYAN.gamma_multiply(0.14));
        painter.rect_stroke(r, 0.0, Stroke::new(1.5, CYAN), egui::StrokeKind::Middle);
    }
    if resp.drag_stopped_by(primary)
        && let (Some(o), Some(p)) = (ui.data_mut(|d| d.remove_temp::<Pos2>(box_id)), ui.input(|i| i.pointer.latest_pos()))
        && o.distance(p) >= 6.0
    {
        let a = map.screen_to_norm(o);
        let b = map.screen_to_norm(p);
        actions
            .push(("masks.objectPrompt".into(), target(json!({"action": "add", "prompt": {"kind": "box", "x0": a[0], "y0": a[1], "x1": b[0], "y1": b[1]}}))));
        return;
    }

    if resp.clicked_by(primary)
        && tool != ObjectMaskTool::Box
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let pt = map.screen_to_norm(pos);
        let positive = tool != ObjectMaskTool::SubtractClick && !alt;
        actions
            .push(("masks.objectPrompt".into(), target(json!({"action": "add", "prompt": {"kind": "point", "x": pt[0], "y": pt[1], "positive": positive}}))));
    }
}

fn draw_status_pill(app: &FilmcraftApp, ui: &egui::Ui, painter: &egui::Painter, pic: Rect, sel: MaskSel, obj: &ObjectMaskData) {
    let text = if let Some((_, _, status, _)) = om::active_mask_job(&app.session, sel) {
        ui.ctx().request_repaint();
        status
    } else if !om::available() {
        "Object Masking unavailable (built without `sam2` feature)".to_string()
    } else if !om::model_installed(obj.model) {
        format!("Download SAM 2.1 {} in Effect Controls to segment", obj.model.short_label())
    } else if obj.sample_ticks.is_some() && obj.frames.is_empty() {
        tl!("Select the separate object on the source, then track it in Effect Controls.").to_string()
    } else {
        let mode_hint = match app.ui.object_mask_tool {
            ObjectMaskTool::AddClick => "Click subject (+), drag box, or Alt+click (−)",
            ObjectMaskTool::SubtractClick => "Click area to exclude (−)",
            ObjectMaskTool::Box => "Drag box around subject",
            ObjectMaskTool::Lasso => "Drag freehand lasso around subject (Alt+drag to exclude)",
        };
        format!("SAM 2.1 {} · {mode_hint}", obj.model.short_label())
    };

    let bg = {
        let c = Env::of(ui).tokens.color.surface.panel.0;
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 215)
    };
    let galley = painter.layout_no_wrap(text, FontId::proportional(11.0), Color32::WHITE);
    let pad = vec2(10.0, 4.0);
    let sz = galley.size() + pad * 2.0;
    let pill = Rect::from_center_size(pos2(pic.center().x, pic.min.y + 18.0), sz);
    painter.rect_filled(pill, 10.0, bg);
    painter.rect_stroke(pill, 10.0, Stroke::new(1.0, CYAN.gamma_multiply(0.55)), egui::StrokeKind::Inside);
    painter.galley(pill.min + pad, galley, Color32::WHITE);
}

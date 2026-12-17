//! Stage curve edits in the monitor. Only explicit acceptance changes the project.
use super::{CYAN, FilmcraftApp, GREEN, MaskSel, MonitorOverlayCtx, ObjectRowKind, RED, RowCtx, ScreenCoordMap, Tick, selection_source};
use craft::theme::ControlSize;
use craft::ui::buttons::Button;
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Shade, Text};
use craft::ui::layout_components::Row;
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, pos2, vec2};
use filmcraft_engine::{
    masks::path_to_json,
    object_mask::repair::{outline, tick_within},
};
use filmcraft_geom::Vec2;
use filmcraft_project::{MaskMode, MaskPath, MaskVertex};
use serde_json::{Value, json};
use std::sync::Arc;

#[derive(Clone)]
struct Pen {
    at: i64,
    op: &'static str,
    path: MaskPath,
    selected: usize,
    handle: i8,
    original: filmcraft_project::RasterMaskFrame,
}

#[derive(Clone)]
struct Controls {
    pen: Option<Pen>,
    from: Option<i64>,
    to: Option<i64>,
    holes: bool,
    smooth: bool,
    temporal: bool,
    seam: bool,
    original: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self { pen: None, from: None, to: None, holes: true, smooth: true, temporal: true, seam: false, original: false }
    }
}

fn key(app: &FilmcraftApp, sel: MaskSel) -> egui::Id {
    egui::Id::unique(("correction", Arc::as_ptr(&app.session.project_instance) as usize, sel.clip.0, sel.effect, sel.mask))
}

pub(super) fn editing(app: &FilmcraftApp, ctx: &egui::Context) -> bool {
    app.session.state.selected_mask.is_some_and(|sel| ctx.data(|d| d.get_temp::<Controls>(key(app, sel))).is_some_and(|st| st.pen.is_some()))
}

fn repair_button(ui: &mut egui::Ui, base: &str, action: &str, label: &str, enabled: bool) -> bool {
    Button::new(label.to_owned()).size(ControlSize::Sm).enabled(enabled).automation_key(format!("{base}.{action}")).show(ui).clicks > 0
}

fn repair_check(ui: &mut egui::Ui, base: &str, action: &str, label: &str, v: &mut bool) {
    let shown = Checkbox::new(Bind::given(*v)).label(label.to_owned()).automation_key(format!("{base}.{action}")).show(ui);
    for event in shown.events {
        if let Some(val) = event.value() {
            *v = *val;
        }
    }
}

pub(super) fn row_cell(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &RowCtx<'_>, kind: ObjectRowKind, actions: &mut Vec<(String, Value)>) {
    if ctx.obj.frames.is_empty() {
        return;
    }
    let sel = MaskSel { clip: ctx.clip, effect: ctx.effect_idx, mask: ctx.mask_idx };
    let id = key(app, sel);
    let mut state = ui.data(|d| d.get_temp::<Controls>(id)).unwrap_or_default();
    let k = tick_within(ctx.obj, ctx.mt.0);
    let target = json!({"clip":ctx.clip.0,"effect":ctx.effect_idx,"mask":ctx.mask_idx,"tick":k});
    let base = format!("effectControls.{}.mask{}.repair", ctx.effect.effect, ctx.mask_idx);
    let preview = app.session.mask_preview.as_ref().filter(|p| p.matches(&app.session, sel)).map(|p| p.status());

    Row::new().show(ui, |ui, _| match kind {
        ObjectRowKind::RepairMain => {
            if let Some(status) = &preview {
                let ready = matches!(status, Some(Ok(n)) if *n > 0);
                let label = if state.original { tl!("Show preview") } else { tl!("Show original") };
                if repair_button(ui, &base, "compare", label, ready) {
                    state.original = !state.original;
                }
                if repair_button(ui, &base, "apply", tl!("Apply"), ready) {
                    let mut params = app.session.mask_preview.as_ref().map(|p| p.params.clone()).unwrap_or_default();
                    params["usePreview"] = json!(true);
                    actions.push(("masks.refineRange".into(), params));
                }
                if repair_button(ui, &base, "discard", tl!("Discard"), true) {
                    actions.push(("masks.discardPreview".into(), json!({})));
                }
            } else if let Some(pen) = &mut state.pen {
                let current = k == Some(pen.at) && ctx.obj.frames.get(&pen.at) == Some(&pen.original);
                let save = repair_button(ui, &base, "save", tl!("Save key"), current && pen.path.len() >= 3);
                if repair_button(ui, &base, "remove", tl!("Delete point"), !pen.path.is_empty()) {
                    pen.path.vertices.remove(pen.selected);
                    pen.selected = pen.selected.saturating_sub(1);
                }
                let cancel = repair_button(ui, &base, "cancel", tl!("Cancel"), true);
                if save {
                    let mut p = target.clone();
                    p["op"] = json!(pen.op);
                    p["path"] = path_to_json(&pen.path);
                    actions.push(("masks.correctObject".into(), p));
                }
                if save || cancel {
                    state.pen = None;
                }
            } else {
                for (op, label) in [("edit", tl!("Edit points")), ("add", tl!("Add area")), ("erase", tl!("Erase area"))] {
                    if repair_button(ui, &base, op, label, k.is_some())
                        && let Some(at) = k
                    {
                        let original = ctx.obj.frames[&at].clone();
                        let path = if op == "edit" {
                            let Some(path) = outline(&original) else {
                                app.ui.status = tl!("No outline here. Use Add area.").into();
                                continue;
                            };
                            path
                        } else {
                            MaskPath { vertices: Vec::new(), closed: true }
                        };
                        state.pen = Some(Pen { at, op, path, original, selected: 0, handle: 0 });
                        actions.push(("masks.select".into(), target.clone()));
                    }
                }
            }
        }
        ObjectRowKind::RepairDetail => {
            if let Some(status) = &preview {
                match status {
                    None => {
                        Text::new(tl!("Analyzing motion…")).shade(Shade::Muted).show(ui);
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(80));
                    }
                    Some(Err(e)) => {
                        ui.label(egui::RichText::new(e).color(RED)).on_hover_text(e);
                    }
                    Some(Ok(n)) => {
                        Text::new(format!("{} {n}   ·   {}", tl!("Changed frames"), tl!("Scrub to review"))).shade(Shade::Muted).show(ui);
                    }
                }
            } else if let Some(pen) = &state.pen {
                let current = k == Some(pen.at) && ctx.obj.frames.get(&pen.at) == Some(&pen.original);
                let hint = if !current {
                    tl!("Return to the edit frame or cancel")
                } else if pen.op == "edit" {
                    tl!("Drag points or their curve handles")
                } else {
                    tl!("Click for points, drag for curves")
                };
                Text::new(hint).shade(Shade::Muted).show(ui);
            } else {
                let rate = app
                    .session
                    .active_sequence()
                    .and_then(|q| q.find_item(ctx.clip))
                    .and_then(|(_, it)| app.session.project.item(it.item))
                    .map(|it| it.frame_rate());
                let mark = |name: &str, time: Option<i64>| match (time, rate) {
                    (Some(t), Some(r)) => format!("{name} {}", r.frame_at(Tick(t))),
                    _ => name.to_owned(),
                };
                if repair_button(ui, &base, "in", &mark(tl!("Start"), state.from), k.is_some()) {
                    state.from = k;
                }
                if repair_button(ui, &base, "out", &mark(tl!("End"), state.to), k.is_some()) {
                    state.to = k;
                }
                let pinned = k.is_some_and(|t| ctx.obj.pins.contains_key(&t));
                if repair_button(ui, &base, "pin", if pinned { tl!("Unpin") } else { tl!("Pin key") }, k.is_some()) {
                    let mut p = target.clone();
                    p["op"] = json!(if pinned { "release" } else { "hold" });
                    actions.push(("masks.correctObject".into(), p));
                }
            }
        }
        ObjectRowKind::RepairNav => {
            if state.pen.is_none() && preview.is_none() && !ctx.obj.pins.is_empty() {
                let keys = app
                    .session
                    .active_sequence()
                    .and_then(|q| q.find_item(ctx.clip))
                    .map(|(_, it)| {
                        let speed = it.speed.abs().max(1e-6);
                        let mut times = ctx
                            .obj
                            .pins
                            .keys()
                            .filter(|&&time| Some(time) != k)
                            .map(|&time| {
                                let rel = if it.reverse {
                                    Tick((((it.source_out().0 - time - 1) as f64) / speed).round() as i64)
                                } else {
                                    Tick((((time - it.source_in.0) as f64) / speed).round() as i64)
                                };
                                it.start + rel
                            })
                            .filter(|&time| time >= it.start && time < it.end())
                            .collect::<Vec<_>>();
                        times.sort_unstable();
                        times
                    })
                    .unwrap_or_default();
                let now = app.session.playhead();
                let prev = keys.iter().rev().find(|&&v| v < now);
                let next = keys.iter().find(|&&v| v > now);
                for (action, label, time) in [("previous", tl!("Previous key"), prev), ("next", tl!("Next key"), next)] {
                    if repair_button(ui, &base, action, label, time.is_some())
                        && let Some(t) = time
                    {
                        actions.push(("playhead.set".into(), json!({"time": t.0})));
                    }
                }
            }
        }
        ObjectRowKind::RepairOptions => {
            if state.pen.is_none() && preview.is_none() {
                repair_check(ui, &base, "holes", tl!("Fill holes"), &mut state.holes);
                repair_check(ui, &base, "smooth", tl!("Smooth"), &mut state.smooth);
                repair_check(ui, &base, "temporal", tl!("Temporal"), &mut state.temporal);
            }
        }
        ObjectRowKind::RepairRun => {
            if state.pen.is_none() && preview.is_none() {
                let can_join =
                    ctx.mask_idx > 0 && ctx.effect.masks[..=ctx.mask_idx].iter().all(|m| m.mode == MaskMode::Add && !m.inverted && m.object.is_some());
                let ready = matches!((state.from, state.to), (Some(a), Some(b)) if a != b && ctx.obj.frames.range(a.min(b)..=a.max(b)).take(3).count() == 3);
                if repair_button(ui, &base, "preview", tl!("Preview range"), ready) {
                    actions.push(("masks.select".into(), target.clone()));
                    state.original = false;
                    let mut p = target.clone();
                    p["fromTick"] = json!(state.from.min(state.to));
                    p["toTick"] = json!(state.from.max(state.to));
                    p["smooth"] = json!(state.smooth);
                    p["holes"] = json!(state.holes);
                    p["temporal"] = json!(state.temporal);
                    p["seam"] = json!(if can_join && state.seam { 4 } else { 0 });
                    p["background"] = json!(!cfg!(target_arch = "wasm32"));
                    actions.push(("masks.previewRange".into(), p));
                }
                if can_join {
                    repair_check(ui, &base, "join", tl!("Join seams"), &mut state.seam);
                } else {
                    Text::new(format!("{} {}", ctx.obj.pins.len(), tl!("pinned"))).shade(Shade::Muted).show(ui);
                }
            }
        }
        _ => {}
    });

    ui.data_mut(|d| d.insert_temp(id, state));
}

pub(super) fn monitor(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &MonitorOverlayCtx<'_>, map: &ScreenCoordMap<'_>) -> bool {
    let id = key(app, ctx.sel);
    let mut controls = ui.data(|d| d.get_temp::<Controls>(id)).unwrap_or_default();
    let k = tick_within(ctx.obj, ctx.mt.0);
    let painter = ui.painter().with_clip_rect(ctx.pic);
    if let Some(preview) = app.session.mask_preview.as_ref().filter(|p| p.matches(&app.session, ctx.sel)) {
        if let (Some(t), Some(Ok(_))) = (k, preview.status()) {
            let candidate = if controls.original { None } else { preview.frame(t) };
            let Some(frame) = candidate.as_ref().or_else(|| ctx.obj.frames.get(&t)) else { return true };
            let (w, h) = (frame.width as usize, frame.height as usize);
            let mut masks = ctx.item.effects[ctx.sel.effect].masks.clone();
            if let Some(f) = candidate
                && let Some(obj) = masks[ctx.sel.mask].object.as_mut()
            {
                obj.frames.insert(t, f);
            }
            if w > 0
                && h > 0
                && w <= 4096
                && h <= 4096
                && let Some(cov) = filmcraft_render::mask::effect_coverage(&masks, Tick(t), w as f32 / map.sw as f32, w, h)
            {
                selection_source(app, ui, ctx, map);
                let rgba: Vec<_> = cov.iter().flat_map(|v| [255, 255, 255, ((1. - v) * 255.) as u8]).collect();
                let tex = ui.ctx().load_texture("mask-preview", egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba), egui::TextureOptions::LINEAR);
                let mut mesh = egui::Mesh::with_texture(tex.id());
                for (x, y) in [(0., 0.), (1., 0.), (1., 1.), (0., 1.)] {
                    mesh.vertices.push(egui::epaint::Vertex { pos: map.norm_to_screen(x, y), uv: pos2(x, y), color: Color32::WHITE });
                }
                mesh.add_triangle(0, 1, 2);
                mesh.add_triangle(0, 2, 3);
                painter.add(mesh);
                ui.data_mut(|d| d.insert_temp(id.with("texture"), tex));
                let label = if controls.original { tl!("Original mask") } else { tl!("Range preview") };
                let r = Rect::from_min_size(ctx.pic.min + vec2(10., 10.), vec2(128., 24.));
                painter.rect_filled(r, 4., Color32::BLACK);
                painter.text(r.center(), Align2::CENTER_CENTER, label, FontId::proportional(12.), Color32::WHITE);
            }
        }
        return true;
    }
    let Some(pen) = controls.pen.as_mut() else { return false };
    if crate::framework::escape_pressed(ui.ctx()) && !crate::framework::field_focused(ui.ctx(), None) {
        controls.pen = None;
        ui.data_mut(|d| d.insert_temp(id, controls));
        return true;
    }
    if k != Some(pen.at) || ctx.obj.frames.get(&pen.at) != Some(&pen.original) {
        return true;
    }
    selection_source(app, ui, ctx, map);
    let screen = |p: Vec2| map.norm_to_screen(p.x as f32, p.y as f32);
    let norm = |pos: Pos2| {
        let [x, y] = map.screen_to_norm(pos);
        Vec2::new(f64::from(x), f64::from(y))
    };
    let canvas = ui.interact(ctx.pic, id.with("pen"), Sense::click_and_drag());
    let label = tl!("Correction curve");
    canvas.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
    crate::automation::access_region(ui, "program.correction", canvas.rect, label);
    let alt = ui.input(|i| i.modifiers.alt);
    if (canvas.clicked() || canvas.drag_started())
        && let Some(pos) = ui.input(|i| i.pointer.press_origin()).or_else(|| canvas.interact_pointer_pos())
    {
        canvas.request_focus();
        let mut best = None;
        let mut distance = 8.;
        for (i, v) in pen.path.vertices.iter().enumerate() {
            for (h, p) in [(0, v.p), (-1, v.p + v.t_in), (1, v.p + v.t_out)] {
                if h != 0 && i != pen.selected {
                    continue;
                }
                let d = pos.distance(screen(p));
                if d < distance {
                    distance = d;
                    best = Some((i, h));
                }
            }
        }
        if let Some((i, h)) = best {
            pen.selected = i;
            pen.handle = if alt { 2 } else { h };
        } else if pen.op != "edit" && pen.path.len() < 2048 {
            pen.selected = pen.path.len();
            pen.path.vertices.push(MaskVertex::corner(norm(pos)));
            pen.handle = 2;
        } else {
            pen.handle = 3;
        }
    }
    if let Some(v) = pen.path.vertices.get_mut(pen.selected) {
        if (canvas.dragged() || canvas.drag_stopped())
            && let Some(pos) = canvas.interact_pointer_pos()
        {
            let p = norm(pos);
            match pen.handle {
                0 => v.p = p,
                -1 => v.t_in = p - v.p,
                1 => v.t_out = p - v.p,
                2 => {
                    v.t_out = p - v.p;
                    v.t_in = v.p - p;
                }
                _ => {}
            }
        }
        if canvas.has_focus() {
            let (dx, dy, next) = ui.input_mut(|i| {
                let mut take = |k| i.consume_key(egui::Modifiers::NONE, k) as i32;
                (take(egui::Key::ArrowRight) - take(egui::Key::ArrowLeft), take(egui::Key::ArrowDown) - take(egui::Key::ArrowUp), take(egui::Key::Enter) > 0)
            });
            v.p.x = (v.p.x + f64::from(dx) / f64::from(pen.original.width.max(1))).clamp(0., 1.);
            v.p.y = (v.p.y + f64::from(dy) / f64::from(pen.original.height.max(1))).clamp(0., 1.);
            if next {
                pen.selected = (pen.selected + 1) % pen.path.len();
            }
        }
    }
    for (a, b) in pen.original.contour_segments() {
        painter.line_segment([map.norm_to_screen(a[0], a[1]), map.norm_to_screen(b[0], b[1])], Stroke::new(1., CYAN));
    }
    let color = if pen.op == "erase" { RED } else { GREEN };
    if pen.path.len() > 1 {
        let points = pen.path.flatten(0.0005).into_iter().map(screen).collect::<Vec<_>>();
        painter.add(egui::Shape::closed_line(points.clone(), Stroke::new(3., Color32::BLACK)));
        painter.add(egui::Shape::closed_line(points, Stroke::new(1.5, color)));
    }
    for (i, v) in pen.path.vertices.iter().enumerate() {
        let p = screen(v.p);
        if i == pen.selected {
            for h in [v.p + v.t_in, v.p + v.t_out] {
                painter.line_segment([p, screen(h)], Stroke::new(1., Color32::WHITE));
                painter.circle(screen(h), 3., CYAN, Stroke::new(1., Color32::BLACK));
            }
        }
        painter.circle(p, if i == pen.selected { 5. } else { 3. }, if i == pen.selected { color } else { Color32::WHITE }, Stroke::new(1., Color32::BLACK));
    }
    ui.data_mut(|d| d.insert_temp(id, controls));
    true
}

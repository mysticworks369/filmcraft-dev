//! AI Storyboard panel (`Window ▸ AI Storyboard`): one row per story beat, horizontal strip of
//! generated image/video takes (newest on the right), a small "new" dot until opened, an exclusive
//! single star pick per beat, one click to open in the Source Monitor, and drag straight onto the
//! Timeline (identical to dragging from a Project bin).
//!
//! Every persistent mutation dispatches through registered `storyboard.*` engine commands so the
//! control bridge (`docs/control-protocol.md`), `filmcraft_ctl.py`, MCP, and GUI stay in sync.

use egui::{Align2, Color32, Key, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_media::MediaKind;
use filmcraft_project::{BeatId, ItemId, StoryboardBeat, StoryboardTake};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::dock::PanelKind;
use crate::icons::{self, Icon};
use crate::panels::project_views::{item_icon, media_badge};
use crate::theme::Tokens;

const MIN_THUMB_W: f32 = 88.0;
const MAX_THUMB_W: f32 = 220.0;
const DEFAULT_THUMB_W: f32 = 136.0;
const STAR_AMBER: Color32 = Color32::from_rgb(0xfb, 0xbf, 0x24);
const CARD_FOOTER_H: f32 = 20.0;

fn default_thumb_w() -> f32 {
    DEFAULT_THUMB_W
}

fn default_true() -> bool {
    true
}

/// View-only UI state for the AI Storyboard panel (persisted beat/take data lives on `Project`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoryboardUi {
    #[serde(default = "default_thumb_w")]
    pub thumb_width: f32,
    #[serde(default)]
    pub picks_only: bool,
    #[serde(default = "default_true")]
    pub show_images: bool,
    #[serde(default = "default_true")]
    pub show_videos: bool,
    #[serde(skip)]
    pub selected: Option<(BeatId, ItemId)>,
    #[serde(skip)]
    pub adding_beat: Option<String>,
    #[serde(skip)]
    pub renaming_beat: Option<(BeatId, String)>,
}

impl Default for StoryboardUi {
    fn default() -> Self {
        Self { thumb_width: DEFAULT_THUMB_W, picks_only: false, show_images: true, show_videos: true, selected: None, adding_beat: None, renaming_beat: None }
    }
}

fn is_still_item(app: &FilmcraftApp, item_id: ItemId) -> bool {
    app.session.project.item(item_id).and_then(|it| it.as_media()).is_some_and(|m| matches!(m.info.kind, MediaKind::Still | MediaKind::ImageSequence))
}

fn take_matches_filters(app: &FilmcraftApp, take: &StoryboardTake) -> bool {
    let ui = &app.ui.storyboard;
    if ui.picks_only && !take.starred {
        return false;
    }
    let is_still = is_still_item(app, take.item);
    if is_still { ui.show_images } else { ui.show_videos }
}

/// Deferred engine commands collected during layout so immutable project snapshots never conflict.
type Actions = Vec<(String, Value)>;

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let mut actions: Actions = Vec::new();
    let project = app.session.project.clone();
    let beats = &project.storyboard.beats;

    // Keyboard navigation when AI Storyboard has focus and no text field is active.
    if app.ui.focused == PanelKind::Storyboard && !ctx.text_edit_focused() {
        handle_keyboard(app, &ctx, beats, &mut actions);
    }

    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let inner = rect.shrink2(vec2(6.0, 4.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner));
    let ui = &mut child;

    // 1. Header toolbar
    draw_toolbar(app, ui, beats, project.storyboard.unseen_count(), &t, &mut actions);
    ui.add_space(4.0);

    // Inline "+ Beat" creation bar (when active)
    draw_add_beat_bar(app, ui, &t, &mut actions);

    // 2. Beat rows or empty state
    if beats.is_empty() {
        draw_empty_state(app, ui, &t);
    } else {
        egui::ScrollArea::vertical().id_salt("ai-storyboard-rows").auto_shrink([false, false]).show(ui, |ui| {
            let beat_count = beats.len();
            for (beat_idx, beat) in beats.iter().enumerate() {
                draw_beat_row(app, ui, &ctx, beat, beat_idx, beat_count, &t, &mut actions);
                ui.add_space(6.0);
            }
        });
    }

    for (cmd, params) in actions {
        if let Err(e) = crate::menus::invoke(app, &ctx, &cmd, params) {
            app.ui.status = e;
        }
    }
}

fn draw_toolbar(app: &mut FilmcraftApp, ui: &mut egui::Ui, beats: &[StoryboardBeat], unseen: usize, t: &Tokens, _actions: &mut Actions) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        let add_btn = ui.button(tl!("+ Beat"));
        app.auto.add("storyboard.addBeat", add_btn.rect, "Add Beat");
        if add_btn.clicked() {
            app.ui.storyboard.adding_beat = Some(String::new());
            app.ui.storyboard.renaming_beat = None;
        }

        let picks = app.ui.storyboard.picks_only;
        let pick_label = if picks { tl!("★ Picks only") } else { tl!("☆ Picks only") };
        let pick_btn = ui.selectable_label(picks, pick_label).on_hover_text(tl!("Show only the starred pick for each beat"));
        app.auto.add("storyboard.filterPicks", pick_btn.rect, "Filter starred picks");
        if pick_btn.clicked() {
            app.ui.storyboard.picks_only = !picks;
        }

        // Media-kind filter buttons: Camera (photos/stills) & Film (videos).
        // Both lit accent blue when both are visible; click either to toggle it off/on.
        let show_img = app.ui.storyboard.show_images;
        let show_vid = app.ui.storyboard.show_videos;
        if media_filter_button(app, ui, Icon::Camera, show_img, "storyboard.filterImages", "Photos (stills)", tl!("Show photos / stills"), t) {
            if show_img && !show_vid {
                app.ui.storyboard.show_images = true;
                app.ui.storyboard.show_videos = true;
            } else {
                app.ui.storyboard.show_images = !show_img;
            }
        }
        if media_filter_button(app, ui, Icon::Film, show_vid, "storyboard.filterVideos", "Videos", tl!("Show videos"), t) {
            if show_vid && !show_img {
                app.ui.storyboard.show_images = true;
                app.ui.storyboard.show_videos = true;
            } else {
                app.ui.storyboard.show_videos = !show_vid;
            }
        }

        ui.separator();
        ui.label(egui::RichText::new(tl!("Size")).size(11.0).color(t.text_dim));
        let slider = ui.add(
            egui::Slider::new(&mut app.ui.storyboard.thumb_width, MIN_THUMB_W..=MAX_THUMB_W).show_value(false).custom_formatter(|v, _| format!("{v:.0} px")),
        );
        app.auto.add("storyboard.thumbSize", slider.rect, "Thumbnail size");

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let summary = if unseen > 0 {
                tlf!("{beats} beats · {unseen} new", beats = beats.len(), unseen = unseen)
            } else {
                tlf!("{beats} beats", beats = beats.len())
            };
            let color = if unseen > 0 { t.accent } else { t.text_dim };
            let lbl = ui.label(egui::RichText::new(&summary).size(11.0).color(color));
            app.auto.add("storyboard.summary", lbl.rect, &summary);
        });
    });
    ui.separator();
}

/// Compact icon toggle button for Photos (`Icon::Camera`) / Videos (`Icon::Film`): lit accent blue
/// when enabled, muted when filtered out.
#[allow(clippy::too_many_arguments)]
fn media_filter_button(app: &mut FilmcraftApp, ui: &mut egui::Ui, icon: Icon, active: bool, auto_id: &str, auto_label: &str, tip: &str, t: &Tokens) -> bool {
    let (r, resp) = ui.allocate_exact_size(vec2(24.0, 20.0), Sense::click());
    let resp = resp.on_hover_text(tip);
    let fill = if active {
        t.accent.gamma_multiply(if resp.hovered() { 0.42 } else { 0.28 })
    } else if resp.hovered() {
        t.hover
    } else {
        t.panel_bg
    };
    let stroke_col = if active { t.accent } else { t.separator };
    let icon_col = if active { t.accent } else { t.text_dim };
    ui.painter().rect_filled(r, 3.0, fill);
    ui.painter().rect_stroke(r, 3.0, Stroke::new(1.0, stroke_col), StrokeKind::Inside);
    icons::paint(ui.painter(), r.shrink(3.5), icon, icon_col);
    let label = format!("{auto_label} ({})", if active { "on" } else { "off" });
    app.auto.add(auto_id, r, &label);
    resp.clicked()
}

fn draw_add_beat_bar(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens, actions: &mut Actions) {
    let Some(mut draft) = app.ui.storyboard.adding_beat.clone() else { return };
    let mut commit = false;
    let mut cancel = false;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(tl!("New beat:")).size(11.5).color(t.text_dim));
        let resp = ui.add(
            egui::TextEdit::singleline(&mut draft).id_salt("storyboard-new-beat").hint_text(tl!("Short label (e.g. She opens the box)")).desired_width(220.0),
        );
        app.auto.add("storyboard.addBeat.input", resp.rect, "New beat label");
        if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
            commit = true;
        }
        if ui.input(|i| i.key_pressed(Key::Escape)) {
            cancel = true;
        }
        let ok = ui.button(tl!("Add"));
        app.auto.add("storyboard.addBeat.confirm", ok.rect, "Confirm add beat");
        if ok.clicked() {
            commit = true;
        }
        let cn = ui.button(tl!("Cancel"));
        app.auto.add("storyboard.addBeat.cancel", cn.rect, "Cancel add beat");
        if cn.clicked() {
            cancel = true;
        }
    });
    if commit {
        actions.push(("storyboard.setBeat".into(), json!({"label": draft})));
        app.ui.storyboard.adding_beat = None;
    } else if cancel {
        app.ui.storyboard.adding_beat = None;
    } else {
        app.ui.storyboard.adding_beat = Some(draft);
    }
    ui.add_space(4.0);
}

fn draw_empty_state(app: &mut FilmcraftApp, ui: &mut egui::Ui, t: &Tokens) {
    ui.add_space(24.0);
    ui.vertical_centered(|ui| {
        ui.label(egui::RichText::new(tl!("AI Storyboard")).size(14.0).strong().color(t.text));
        ui.add_space(6.0);
        ui.label(egui::RichText::new(tl!("Add beats here, or send AI images and videos from Claude directly to a beat.")).size(11.5).color(t.text_dim));
        ui.add_space(10.0);
        let btn = ui.button(tl!("+ Add First Beat"));
        app.auto.add("storyboard.addFirstBeat", btn.rect, "Add First Beat");
        if btn.clicked() {
            app.ui.storyboard.adding_beat = Some(String::new());
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_beat_row(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    beat: &StoryboardBeat,
    beat_idx: usize,
    beat_count: usize,
    t: &Tokens,
    actions: &mut Actions,
) {
    let frame = egui::Frame::new().fill(t.tl_track_bg).stroke(Stroke::new(1.0, t.separator)).corner_radius(4.0).inner_margin(egui::Margin::symmetric(8, 6));
    frame.show(ui, |ui| {
        draw_beat_header(app, ui, beat, beat_idx, beat_count, t, actions);
        ui.add_space(5.0);
        draw_beat_takes(app, ui, ctx, beat, t, actions);
    });
}

fn draw_beat_header(app: &mut FilmcraftApp, ui: &mut egui::Ui, beat: &StoryboardBeat, beat_idx: usize, beat_count: usize, t: &Tokens, actions: &mut Actions) {
    let num = beat.number;
    let is_renaming = app.ui.storyboard.renaming_beat.as_ref().is_some_and(|(id, _)| *id == beat.id);

    let header_resp = ui
        .horizontal(|ui| {
            // Beat number chip
            let (badge_r, _) = ui.allocate_exact_size(vec2(24.0, 18.0), Sense::hover());
            ui.painter().rect_filled(badge_r, 3.0, t.accent.gamma_multiply(0.25));
            ui.painter().rect_stroke(badge_r, 3.0, Stroke::new(1.0, t.accent.gamma_multiply(0.6)), StrokeKind::Inside);
            ui.painter().text(badge_r.center(), Align2::CENTER_CENTER, format!("{num}"), Tokens::semibold(11.0), t.text);

            // Beat label (double-click to rename inline)
            if is_renaming {
                if let Some((_, mut draft)) = app.ui.storyboard.renaming_beat.clone() {
                    let resp = ui.add(egui::TextEdit::singleline(&mut draft).id_salt(("sb-rename", beat.id.0)).desired_width(220.0));
                    app.auto.add(&format!("storyboard.beat.{num}.rename"), resp.rect, "Rename beat");
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        actions.push(("storyboard.setBeat".into(), json!({"beatId": beat.id.0, "label": draft})));
                        app.ui.storyboard.renaming_beat = None;
                    } else if ui.input(|i| i.key_pressed(Key::Escape)) {
                        app.ui.storyboard.renaming_beat = None;
                    } else {
                        app.ui.storyboard.renaming_beat = Some((beat.id, draft));
                    }
                }
            } else {
                let title = format!("{num} · {}", beat.label);
                let lbl = ui.add(egui::Label::new(egui::RichText::new(&beat.label).size(12.5).strong().color(t.text)).sense(Sense::click()));
                app.auto.add(&format!("storyboard.beat.{num}"), lbl.rect, &title);
                if lbl.double_clicked() {
                    app.ui.storyboard.renaming_beat = Some((beat.id, beat.label.clone()));
                }
                lbl.context_menu(|ui| {
                    if ui.button(tl!("Rename Beat")).clicked() {
                        app.ui.storyboard.renaming_beat = Some((beat.id, beat.label.clone()));
                        ui.close();
                    }
                    if beat_idx > 0 && ui.button(tl!("Move Up")).clicked() {
                        queue_swap_beats(app, beat_idx, beat_idx - 1, actions);
                        ui.close();
                    }
                    if beat_idx + 1 < beat_count && ui.button(tl!("Move Down")).clicked() {
                        queue_swap_beats(app, beat_idx, beat_idx + 1, actions);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button(tl!("Remove Beat")).clicked() {
                        actions.push(("storyboard.removeBeat".into(), json!({"beatId": beat.id.0})));
                        ui.close();
                    }
                });
            }

            let count_text = if beat.takes.len() == 1 { tl!("1 take").to_string() } else { tlf!("{n} takes", n = beat.takes.len()) };
            ui.label(egui::RichText::new(count_text).size(10.5).color(t.text_dim));
            if beat.starred_item().is_some() {
                ui.label(egui::RichText::new(tl!("★ Picked")).size(10.5).color(STAR_AMBER));
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let rm = ui.small_button("×").on_hover_text(tl!("Remove beat (keeps project media)"));
                app.auto.add(&format!("storyboard.beat.{num}.remove"), rm.rect, "Remove Beat");
                if rm.clicked() {
                    actions.push(("storyboard.removeBeat".into(), json!({"beatId": beat.id.0})));
                }
                let down = ui.add_enabled(beat_idx + 1 < beat_count, egui::Button::new("↓").small()).on_hover_text(tl!("Move beat down"));
                app.auto.add(&format!("storyboard.beat.{num}.down"), down.rect, "Move beat down");
                if down.clicked() {
                    queue_swap_beats(app, beat_idx, beat_idx + 1, actions);
                }
                let up = ui.add_enabled(beat_idx > 0, egui::Button::new("↑").small()).on_hover_text(tl!("Move beat up"));
                app.auto.add(&format!("storyboard.beat.{num}.up"), up.rect, "Move beat up");
                if up.clicked() {
                    queue_swap_beats(app, beat_idx, beat_idx - 1, actions);
                }
            });
        })
        .response;
    let _ = header_resp;
}

fn queue_swap_beats(app: &FilmcraftApp, a: usize, b: usize, actions: &mut Actions) {
    let mut ids: Vec<u64> = app.session.project.storyboard.beats.iter().map(|beat| beat.id.0).collect();
    if a < ids.len() && b < ids.len() {
        ids.swap(a, b);
        actions.push(("storyboard.reorderBeats".into(), json!({"beats": ids})));
    }
}

fn draw_beat_takes(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, beat: &StoryboardBeat, t: &Tokens, actions: &mut Actions) {
    let visible_takes: Vec<&StoryboardTake> = beat.takes.iter().filter(|tk| take_matches_filters(app, tk)).collect();

    if beat.takes.is_empty() {
        ui.label(egui::RichText::new(tlf!("No takes yet — send files to beat {n} from Claude.", n = beat.number)).size(11.0).color(t.text_faint));
        return;
    }
    if visible_takes.is_empty() {
        let msg = if app.ui.storyboard.picks_only && beat.starred_item().is_none() {
            tlf!("No pick starred yet ({n} takes hidden).", n = beat.takes.len())
        } else {
            tlf!("No matching takes ({n} hidden by filter).", n = beat.takes.len())
        };
        ui.label(egui::RichText::new(msg).size(11.0).color(t.text_faint));
        return;
    }

    egui::ScrollArea::horizontal().id_salt(("sb-takes", beat.id.0)).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            for take in visible_takes {
                draw_take_card(app, ui, ctx, beat, take, t, actions);
            }
        });
    });
}

fn draw_take_card(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    beat: &StoryboardBeat,
    take: &StoryboardTake,
    t: &Tokens,
    actions: &mut Actions,
) {
    let Some(item) = app.session.project.item(take.item).cloned() else { return };
    let thumb_w = app.ui.storyboard.thumb_width.clamp(MIN_THUMB_W, MAX_THUMB_W);
    let thumb_h = (thumb_w * 0.72).clamp(68.0, 160.0);
    let card_size = vec2(thumb_w, thumb_h + CARD_FOOTER_H);
    let (card_r, card_resp) = ui.allocate_exact_size(card_size, Sense::click_and_drag());

    let thumb_r = Rect::from_min_size(card_r.min, vec2(thumb_w, thumb_h));
    let footer_r = Rect::from_min_max(pos2(card_r.min.x, thumb_r.max.y), card_r.max);
    let selected = app.ui.storyboard.selected == Some((beat.id, take.item));

    // Card background & thumbnail well
    let p = ui.painter();
    p.rect_filled(card_r, 4.0, t.panel_bg);
    p.rect_filled(thumb_r, egui::CornerRadius { nw: 4, ne: 4, sw: 0, se: 0 }, Color32::from_rgb(16, 16, 18));

    // Thumbnail via existing FilmCraft async thumbnail cache (2x width for Retina clarity)
    let poster = filmcraft_engine::keyboard::poster_frame(&item).unwrap_or(Tick(item.duration().0 / 3));
    let request_w = (thumb_w * 2.0).round() as u32;
    if let Some((tex, sz)) = app.thumbnail(ctx, take.item, poster, request_w) {
        let fit = fit_rect(thumb_r.shrink(2.0), sz);
        p.image(tex, fit, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    } else {
        let icon_r = Rect::from_center_size(thumb_r.center(), vec2(22.0, 22.0));
        icons::paint(p, icon_r, item_icon(&item.kind), t.text_dim);
    }

    // Bottom-right type / duration pill
    let media_pill = match item.as_media().map(|m| m.info.kind) {
        Some(MediaKind::Still | MediaKind::ImageSequence) => "IMG".to_string(),
        _ => format_short_duration(item.duration()),
    };
    let pill_w = (media_pill.len() as f32 * 6.2 + 8.0).max(28.0);
    let pill_r = Rect::from_min_size(pos2(thumb_r.max.x - pill_w - 4.0, thumb_r.max.y - 17.0), vec2(pill_w, 14.0));
    p.rect_filled(pill_r, 2.5, Color32::from_rgba_unmultiplied(12, 12, 14, 210));
    p.text(pill_r.center(), Align2::CENTER_CENTER, &media_pill, Tokens::mono(9.5), Color32::from_rgb(235, 235, 238));

    // Offline badge if source file is missing/unreadable
    let badge = media_badge(app, &item);
    if badge.offline {
        let off_r = Rect::from_min_size(pos2(thumb_r.min.x + 4.0, thumb_r.max.y - 17.0), vec2(15.0, 14.0));
        p.rect_filled(off_r, 2.5, Color32::from_rgba_unmultiplied(40, 12, 12, 220));
        icons::paint(p, off_r.shrink(1.5), Icon::Offline, Color32::from_rgb(0xe8, 0x5c, 0x5c));
    }

    // Top-left "new" dot while unseen
    if take.unseen {
        let dot = pos2(thumb_r.min.x + 9.0, thumb_r.min.y + 9.0);
        p.circle_filled(dot, 5.5, Color32::from_rgba_unmultiplied(12, 12, 14, 210));
        p.circle_filled(dot, 4.0, t.accent);
        app.auto.add(&format!("storyboard.take.{}.{}.new", beat.number, take.item.0), Rect::from_center_size(dot, vec2(12.0, 12.0)), "New take");
    }

    // Top-right exclusive star pick button (interacted BEFORE card click consumes pointer)
    let star_r = Rect::from_min_size(pos2(thumb_r.max.x - 22.0, thumb_r.min.y + 4.0), vec2(18.0, 18.0));
    let star_resp = ui.interact(star_r, ui.make_persistent_id(("sb-star", beat.id.0, take.item.0)), Sense::click()).on_hover_text(if take.starred {
        tl!("Remove beat pick")
    } else {
        tl!("Star as pick for this beat")
    });
    app.auto.add(&format!("storyboard.take.{}.{}.star", beat.number, take.item.0), star_r, if take.starred { "Starred pick" } else { "Star as pick" });
    let star_bg_alpha = if take.starred || star_resp.hovered() { 205 } else { 130 };
    p.rect_filled(star_r, 3.0, Color32::from_rgba_unmultiplied(16, 16, 20, star_bg_alpha));
    let (star_glyph, star_col) = if take.starred {
        ("★", STAR_AMBER)
    } else if star_resp.hovered() {
        ("★", Color32::from_rgb(235, 235, 235))
    } else {
        ("☆", Color32::from_rgb(175, 175, 180))
    };
    p.text(star_r.center(), Align2::CENTER_CENTER, star_glyph, Tokens::ui(12.5), star_col);

    // Clip name footer
    let text_r = footer_r.shrink2(vec2(5.0, 0.0));
    p.with_clip_rect(text_r).text(pos2(text_r.min.x, text_r.center().y), Align2::LEFT_CENTER, &item.name, Tokens::ui(10.5), t.text);

    // Card outline (starred > focused/selected > hovered > idle)
    let stroke = if take.starred {
        Stroke::new(2.0, STAR_AMBER)
    } else if selected || card_resp.has_focus() {
        Stroke::new(1.5, t.accent)
    } else if card_resp.hovered() {
        Stroke::new(1.0, t.text_dim)
    } else {
        Stroke::new(1.0, t.separator)
    };
    p.rect_stroke(card_r, 4.0, stroke, StrokeKind::Inside);

    // Accessible name with non-color state signals
    let mut accessible = format!("{} · Beat {}", item.name, beat.number);
    if take.unseen {
        accessible.push_str(" (new)");
    }
    if take.starred {
        accessible.push_str(" (pick)");
    }
    let card_id = format!("storyboard.take.{}.{}", beat.number, take.item.0);
    app.auto.add(&card_id, card_r, &accessible);

    // Star click takes priority over opening the card
    if star_resp.clicked() {
        actions.push(("storyboard.starTake".into(), json!({"beatId": beat.id.0, "item": take.item.0})));
    } else if card_resp.clicked() {
        // The selection ring stays on the take. Keyboard input now belongs to Source.
        card_resp.surrender_focus();
        app.ui.storyboard.selected = Some((beat.id, take.item));
        let cmd = if card_resp.double_clicked() { "source.audition" } else { "source.open" };
        actions.push((cmd.into(), json!({"item": take.item.0})));
        if take.unseen {
            actions.push(("storyboard.markSeen".into(), json!({"beatId": beat.id.0, "item": take.item.0, "seen": true})));
        }
    }

    // Drag straight onto the Timeline, identical to dragging from a Project bin
    if card_resp.drag_started_by(egui::PointerButton::Primary) {
        app.ui.storyboard.selected = Some((beat.id, take.item));
        crate::panels::start_drag_item(ui, take.item);
    }

    // Tooltip & context menu
    let tip = if take.unseen {
        format!("{}\n{}", item.name, tl!("New take — click to open in Source Monitor, drag onto Timeline"))
    } else {
        format!("{}\n{}", item.name, tl!("Click to open in Source Monitor, drag onto Timeline"))
    };
    let card_resp = card_resp.on_hover_text(tip);
    card_resp.context_menu(|ui| {
        if ui.button(tl!("Open in Source Monitor")).clicked() {
            actions.push(("source.open".into(), json!({"item": take.item.0})));
            if take.unseen {
                actions.push(("storyboard.markSeen".into(), json!({"beatId": beat.id.0, "item": take.item.0, "seen": true})));
            }
            ui.close();
        }
        if ui.button(if take.starred { tl!("Remove Beat Pick") } else { tl!("Star as Beat Pick") }).clicked() {
            actions.push(("storyboard.starTake".into(), json!({"beatId": beat.id.0, "item": take.item.0})));
            ui.close();
        }
        if ui.button(if take.unseen { tl!("Mark as Seen") } else { tl!("Mark as New") }).clicked() {
            actions.push(("storyboard.markSeen".into(), json!({"beatId": beat.id.0, "item": take.item.0, "seen": take.unseen})));
            ui.close();
        }
        ui.separator();
        if ui.button(tl!("Remove from Beat")).clicked() {
            actions.push(("storyboard.removeTake".into(), json!({"beatId": beat.id.0, "item": take.item.0})));
            ui.close();
        }
    });
}

fn handle_keyboard(app: &mut FilmcraftApp, ctx: &egui::Context, beats: &[StoryboardBeat], actions: &mut Actions) {
    let (left, right, up, down, open, star, del) = ctx.input_mut(|i| {
        let m = egui::Modifiers::NONE;
        (
            i.consume_key(m, Key::ArrowLeft),
            i.consume_key(m, Key::ArrowRight),
            i.consume_key(m, Key::ArrowUp),
            i.consume_key(m, Key::ArrowDown),
            i.consume_key(m, Key::Enter) || i.consume_key(m, Key::Space),
            i.consume_key(m, Key::S),
            i.consume_key(m, Key::Delete) || i.consume_key(m, Key::Backspace),
        )
    });
    if !(left || right || up || down || open || star || del) {
        return;
    }
    let visible = |b: &StoryboardBeat| -> Vec<ItemId> { b.takes.iter().filter(|tk| take_matches_filters(app, tk)).map(|tk| tk.item).collect() };
    let cur = app.ui.storyboard.selected.and_then(|(bid, item)| {
        let bi = beats.iter().position(|b| b.id == bid)?;
        let items = visible(&beats[bi]);
        let ti = items.iter().position(|x| *x == item)?;
        Some((bi, ti))
    });
    let Some((bi, ti)) = cur.or_else(|| beats.iter().enumerate().find_map(|(i, b)| (!visible(b).is_empty()).then_some((i, 0)))) else {
        return;
    };
    let items = visible(&beats[bi]);
    let (mut nbi, mut nti) = (bi, ti);
    if left && nti > 0 {
        nti -= 1;
    } else if right && nti + 1 < items.len() {
        nti += 1;
    } else if up {
        if let Some(prev) = (0..bi).rev().find(|&i| !visible(&beats[i]).is_empty()) {
            nbi = prev;
            nti = nti.min(visible(&beats[prev]).len().saturating_sub(1));
        }
    } else if down && let Some(next) = (bi + 1..beats.len()).find(|&i| !visible(&beats[i]).is_empty()) {
        nbi = next;
        nti = nti.min(visible(&beats[next]).len().saturating_sub(1));
    }
    let next_items = visible(&beats[nbi]);
    let Some(&item) = next_items.get(nti) else { return };
    let beat = &beats[nbi];
    app.ui.storyboard.selected = Some((beat.id, item));
    if open {
        actions.push(("source.open".into(), json!({"item": item.0})));
        if beat.takes.iter().any(|tk| tk.item == item && tk.unseen) {
            actions.push(("storyboard.markSeen".into(), json!({"beatId": beat.id.0, "item": item.0, "seen": true})));
        }
    } else if star {
        actions.push(("storyboard.starTake".into(), json!({"beatId": beat.id.0, "item": item.0})));
    } else if del {
        actions.push(("storyboard.removeTake".into(), json!({"beatId": beat.id.0, "item": item.0})));
    }
}

fn fit_rect(bounds: Rect, src: egui::Vec2) -> Rect {
    if src.x <= 0.0 || src.y <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / src.x).min(bounds.height() / src.y);
    Rect::from_center_size(bounds.center(), src * scale)
}

fn format_short_duration(dur: Tick) -> String {
    let secs = dur.seconds().max(0.0).round() as u64;
    let mins = secs / 60;
    let rem = secs % 60;
    format!("{mins}:{rem:02}")
}

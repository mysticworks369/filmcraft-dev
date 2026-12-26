//! AI Storyboard panel (`Window ▸ AI Storyboard`):
//! - Option 3 collapsible left Storyboards rail (stored in `Project::storyboard`, zero bin clutter).
//! - Split Rows / Mixed toggle to separate Photos (purple) and Videos (blue) inside each beat.
//! - William's custom tile design: full solid 2.5px purple (photo) / blue (video) / green (audio)
//!   box, 7px solid gold top bar + ★ for picked keepers (multiple per beat), clean corners (video
//!   duration shown only on video/audio), blue unseen dot, and a single gold outer glow for the
//!   clip currently active in the Source Monitor.
//!
//! Every persistent mutation dispatches through registered `storyboard.*` engine commands so the
//! control bridge (`docs/control-protocol.md`), `filmcraft_ctl.py`, MCP, and GUI stay in sync.

use egui::{Align2, Color32, Key, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_media::MediaKind;
use filmcraft_project::{BeatId, BoardId, ItemId, StoryboardBeat, StoryboardTake};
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
const PHOTO_PURPLE: Color32 = Color32::from_rgb(0xa8, 0x55, 0xf7);
const VIDEO_BLUE: Color32 = Color32::from_rgb(0x3b, 0x82, 0xf6);
const AUDIO_GREEN: Color32 = Color32::from_rgb(0x22, 0xc5, 0x5e);
const CARD_FOOTER_H: f32 = 20.0;
const GOLD_TOP_BAR_H: f32 = 7.0;
const RAIL_WIDTH: f32 = 148.0;

fn default_thumb_w() -> f32 {
    DEFAULT_THUMB_W
}

fn default_true() -> bool {
    true
}

/// View-only UI state for the AI Storyboard panel (persisted beat/take/board data lives on `Project`).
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
    #[serde(default = "default_true")]
    pub rail_open: bool,
    #[serde(default)]
    pub split_rows: bool,
    #[serde(skip)]
    pub selected: Option<(BeatId, ItemId)>,
    #[serde(skip)]
    pub adding_beat: Option<String>,
    #[serde(skip)]
    pub renaming_beat: Option<(BeatId, String)>,
    #[serde(skip)]
    pub adding_board: Option<String>,
    #[serde(skip)]
    pub renaming_board: Option<(BoardId, String)>,
}

impl Default for StoryboardUi {
    fn default() -> Self {
        Self {
            thumb_width: DEFAULT_THUMB_W,
            picks_only: false,
            show_images: true,
            show_videos: true,
            rail_open: true,
            split_rows: false,
            selected: None,
            adding_beat: None,
            renaming_beat: None,
            adding_board: None,
            renaming_board: None,
        }
    }
}

#[derive(Clone)]
struct BoardEntry {
    id: BoardId,
    name: String,
    beat_count: usize,
    unseen_count: usize,
    active: bool,
}

fn board_entries(app: &FilmcraftApp) -> Vec<BoardEntry> {
    let sb = &app.session.project.storyboard;
    if sb.boards.is_empty() {
        return vec![BoardEntry {
            id: BoardId(0),
            name: "Storyboard 1".into(),
            beat_count: sb.beats.len(),
            unseen_count: sb.beats.iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count(),
            active: true,
        }];
    }
    let active_id = sb.active_board_id();
    sb.boards
        .iter()
        .map(|b| BoardEntry {
            id: b.id,
            name: b.name.clone(),
            beat_count: b.beats.len(),
            unseen_count: b.unseen_count(),
            active: Some(b.id) == active_id,
        })
        .collect()
}

fn is_still_item(app: &FilmcraftApp, item_id: ItemId) -> bool {
    app.session.project.item(item_id).and_then(|it| it.as_media()).is_some_and(|m| matches!(m.info.kind, MediaKind::Still | MediaKind::ImageSequence))
}

fn is_audio_only_item(app: &FilmcraftApp, item_id: ItemId) -> bool {
    app.session.project.item(item_id).and_then(|it| it.as_media()).is_some_and(|m| matches!(m.info.kind, MediaKind::AudioOnly))
}

fn take_border_color(app: &FilmcraftApp, item_id: ItemId) -> Color32 {
    if is_still_item(app, item_id) {
        PHOTO_PURPLE
    } else if is_audio_only_item(app, item_id) {
        AUDIO_GREEN
    } else {
        VIDEO_BLUE
    }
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
    let beats = project.storyboard.active_beats();
    let boards = board_entries(app);

    // Keyboard navigation when AI Storyboard has focus and no text field is active.
    if app.ui.focused == PanelKind::Storyboard && !ctx.text_edit_focused() {
        handle_keyboard(app, &ctx, beats, &mut actions);
    }

    ui.painter().rect_filled(rect, 0.0, t.panel_bg);

    let (rail_rect, main_rect) = if app.ui.storyboard.rail_open && rect.width() > RAIL_WIDTH + 220.0 {
        let rr = Rect::from_min_max(rect.min, pos2(rect.min.x + RAIL_WIDTH, rect.max.y));
        let mr = Rect::from_min_max(pos2(rr.max.x, rect.min.y), rect.max);
        (Some(rr), mr)
    } else {
        (None, rect)
    };

    if let Some(rr) = rail_rect {
        draw_board_rail(app, ui, rr, &boards, &t, &mut actions);
    }

    let inner = main_rect.shrink2(vec2(5.0, 4.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner));
    let ui = &mut child;

    // 1. Header toolbar
    let active_name = boards.iter().find(|b| b.active).map(|b| b.name.as_str()).unwrap_or("Storyboard 1");
    draw_toolbar(app, ui, active_name, beats, project.storyboard.unseen_count(), rail_rect.is_some(), &t, &mut actions);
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
                draw_beat_row(app, ui, &ctx, beat, beat_idx, beat_count, &boards, &t, &mut actions);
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

fn draw_board_rail(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, boards: &[BoardEntry], t: &Tokens, actions: &mut Actions) {
    ui.painter().rect_filled(rect, 0.0, t.tl_header_bg);
    ui.painter().line_segment([rect.right_top(), rect.right_bottom()], Stroke::new(1.0, t.separator));

    let inner = rect.shrink2(vec2(8.0, 6.0));
    let mut rail = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));

    rail.horizontal(|ui| {
        ui.label(egui::RichText::new(tl!("Storyboards")).size(12.0).strong().color(t.text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let col_btn = ui.small_button("◂").on_hover_text(tl!("Collapse storyboards sidebar"));
            app.auto.add("storyboard.rail.collapse", col_btn.rect, "Collapse storyboards sidebar");
            if col_btn.clicked() {
                app.ui.storyboard.rail_open = false;
            }
        });
    });
    rail.add_space(4.0);
    rail.separator();
    rail.add_space(4.0);

    let can_delete = boards.len() > 1 || boards.first().is_some_and(|b| b.beat_count > 0);
    egui::ScrollArea::vertical().id_salt("ai-storyboard-rail-list").max_height((rect.height() - 108.0).max(60.0)).show(&mut rail, |ui| {
        for (idx, b) in boards.iter().enumerate() {
            let is_renaming = app.ui.storyboard.renaming_board.as_ref().is_some_and(|(id, _)| *id == b.id && b.id.0 != 0);
            if is_renaming {
                if let Some((_, mut draft)) = app.ui.storyboard.renaming_board.clone() {
                    let resp = ui.add(egui::TextEdit::singleline(&mut draft).id_salt(("sb-board-rename", b.id.0)).desired_width(ui.available_width()));
                    app.auto.add(&format!("storyboard.board.{idx}.rename"), resp.rect, "Rename storyboard");
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        if !draft.trim().is_empty() {
                            actions.push(("storyboard.renameBoard".into(), json!({"boardId": b.id.0, "name": draft.trim()})));
                        }
                        app.ui.storyboard.renaming_board = None;
                    } else if ui.input(|i| i.key_pressed(Key::Escape)) {
                        app.ui.storyboard.renaming_board = None;
                    } else {
                        app.ui.storyboard.renaming_board = Some((b.id, draft));
                    }
                }
                continue;
            }

            let row_w = ui.available_width();
            let (row_r, resp) = ui.allocate_exact_size(vec2(row_w, 26.0), Sense::click());
            let fill = if b.active {
                t.accent.gamma_multiply(0.24)
            } else if resp.hovered() {
                t.hover
            } else {
                Color32::TRANSPARENT
            };
            ui.painter().rect_filled(row_r, 4.0, fill);
            if b.active {
                ui.painter().rect_stroke(row_r, 4.0, Stroke::new(1.0, t.accent.gamma_multiply(0.55)), StrokeKind::Inside);
            }

            // Right counts: unseen blue pill + total beat count
            let mut right_x = row_r.max.x - 6.0;
            let count_g = ui.painter().layout_no_wrap(b.beat_count.to_string(), Tokens::ui(11.0), t.text_dim);
            right_x -= count_g.size().x;
            ui.painter().galley(pos2(right_x, row_r.center().y - count_g.size().y / 2.0), count_g, t.text_dim);
            right_x -= 5.0;

            if b.unseen_count > 0 {
                let utxt = b.unseen_count.to_string();
                let ug = ui.painter().layout_no_wrap(utxt, Tokens::semibold(10.0), Color32::WHITE);
                let pw = (ug.size().x + 8.0).max(16.0);
                let pr = Rect::from_min_size(pos2(right_x - pw, row_r.center().y - 7.5), vec2(pw, 15.0));
                ui.painter().rect_filled(pr, 7.5, VIDEO_BLUE);
                ui.painter().galley(pos2(pr.center().x - ug.size().x / 2.0, pr.center().y - ug.size().y / 2.0), ug, Color32::WHITE);
                right_x = pr.min.x - 5.0;
            }

            let name_r = Rect::from_min_max(pos2(row_r.min.x + 8.0, row_r.min.y), pos2(right_x.max(row_r.min.x + 20.0), row_r.max.y));
            let text_col = if b.active { t.text } else { t.text_dim };
            ui.painter().with_clip_rect(name_r).text(
                pos2(name_r.min.x, row_r.center().y),
                Align2::LEFT_CENTER,
                &b.name,
                if b.active { Tokens::semibold(12.0) } else { Tokens::ui(12.0) },
                text_col,
            );

            app.auto.add(&format!("storyboard.board.{idx}"), row_r, &format!("{} ({})", b.name, b.beat_count));
            if resp.double_clicked() && b.id.0 != 0 {
                app.ui.storyboard.renaming_board = Some((b.id, b.name.clone()));
            } else if resp.clicked() && !b.active {
                app.ui.storyboard.selected = None;
                actions.push(("storyboard.selectBoard".into(), json!({"boardId": b.id.0})));
            }

            resp.context_menu(|ui| {
                if ui.button(tl!("Rename")).clicked() {
                    if b.id.0 != 0 {
                        app.ui.storyboard.renaming_board = Some((b.id, b.name.clone()));
                    }
                    ui.close();
                }
                if ui.button(tl!("Duplicate")).clicked() {
                    let params = if b.id.0 != 0 { json!({"boardId": b.id.0}) } else { json!({}) };
                    actions.push(("storyboard.duplicateBoard".into(), params));
                    ui.close();
                }
                ui.separator();
                if ui.add_enabled(can_delete && b.id.0 != 0, egui::Button::new(tl!("Delete"))).clicked() {
                    actions.push(("storyboard.deleteBoard".into(), json!({"boardId": b.id.0})));
                    ui.close();
                }
            });
            ui.add_space(2.0);
        }
    });

    rail.add_space(6.0);
    if let Some(mut draft) = app.ui.storyboard.adding_board.clone() {
        let mut commit = false;
        let mut cancel = false;
        let resp = rail.add(egui::TextEdit::singleline(&mut draft).id_salt("sb-new-board-input").hint_text(tl!("Board name…")).desired_width(rail.available_width()));
        app.auto.add("storyboard.newBoard.input", resp.rect, "New storyboard name");
        if resp.lost_focus() && rail.input(|i| i.key_pressed(Key::Enter)) {
            commit = true;
        }
        if rail.input(|i| i.key_pressed(Key::Escape)) {
            cancel = true;
        }
        rail.horizontal(|ui| {
            let add = ui.button(tl!("Add"));
            app.auto.add("storyboard.newBoard.confirm", add.rect, "Confirm new storyboard");
            if add.clicked() {
                commit = true;
            }
            let cn = ui.button(tl!("Cancel"));
            app.auto.add("storyboard.newBoard.cancel", cn.rect, "Cancel new storyboard");
            if cn.clicked() {
                cancel = true;
            }
        });
        if commit {
            actions.push(("storyboard.createBoard".into(), json!({"name": draft.trim()})));
            app.ui.storyboard.adding_board = None;
            app.ui.storyboard.selected = None;
        } else if cancel {
            app.ui.storyboard.adding_board = None;
        } else {
            app.ui.storyboard.adding_board = Some(draft);
        }
    } else {
        let btn = rail.add_sized([rail.available_width(), 26.0], egui::Button::new(tl!("+ New Storyboard")));
        app.auto.add("storyboard.newBoard", btn.rect, "New Storyboard");
        if btn.clicked() {
            app.ui.storyboard.adding_board = Some(String::new());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_toolbar(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    active_name: &str,
    beats: &[StoryboardBeat],
    unseen: usize,
    rail_shown: bool,
    t: &Tokens,
    _actions: &mut Actions,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;

        if !rail_shown {
            let exp = ui.small_button(tl!("▸ Boards")).on_hover_text(tl!("Show storyboards sidebar"));
            app.auto.add("storyboard.rail.expand", exp.rect, "Show storyboards sidebar");
            if exp.clicked() {
                app.ui.storyboard.rail_open = true;
            }
            ui.label(egui::RichText::new(active_name).size(11.5).strong().color(t.text));
            ui.separator();
        }

        let add_btn = ui.small_button(tl!("+ Beat"));
        app.auto.add("storyboard.addBeat", add_btn.rect, "Add Beat");
        if add_btn.clicked() {
            app.ui.storyboard.adding_beat = Some(String::new());
            app.ui.storyboard.renaming_beat = None;
        }

        let picks = app.ui.storyboard.picks_only;
        let pick_label = if picks { tl!("★ Picks") } else { tl!("☆ Picks") };
        let pick_btn = ui.selectable_label(picks, pick_label).on_hover_text(tl!("Show only picked (gold top bar) takes"));
        app.auto.add("storyboard.filterPicks", pick_btn.rect, "Filter picked takes");
        if pick_btn.clicked() {
            app.ui.storyboard.picks_only = !picks;
        }

        // Media-kind filter buttons: Camera (photos/stills) & Film (videos).
        // Both lit when both are visible; click either to toggle it off/on.
        let show_img = app.ui.storyboard.show_images;
        let show_vid = app.ui.storyboard.show_videos;
        if !(show_img && show_vid) {
            let all_btn = ui.small_button(tl!("All")).on_hover_text(tl!("Show photos and videos"));
            app.auto.add("storyboard.filterAll", all_btn.rect, "Show all media");
            if all_btn.clicked() {
                app.ui.storyboard.show_images = true;
                app.ui.storyboard.show_videos = true;
            }
        }
        if media_filter_button(app, ui, Icon::Camera, show_img, "storyboard.filterImages", "Photos (stills)", tl!("Show photos / stills (purple)"), t) {
            if show_img && !show_vid {
                app.ui.storyboard.show_images = true;
                app.ui.storyboard.show_videos = true;
            } else {
                app.ui.storyboard.show_images = !show_img;
            }
        }
        if media_filter_button(app, ui, Icon::Film, show_vid, "storyboard.filterVideos", "Videos", tl!("Show videos (blue)"), t) {
            if show_vid && !show_img {
                app.ui.storyboard.show_images = true;
                app.ui.storyboard.show_videos = true;
            } else {
                app.ui.storyboard.show_videos = !show_vid;
            }
        }

        // Split Rows vs Mixed toggle
        let split = app.ui.storyboard.split_rows;
        let split_label = if split { tl!("Split") } else { tl!("Mixed") };
        let split_btn = ui.selectable_label(split, split_label).on_hover_text(tl!("Separate Photos (purple) and Videos (blue) into sub-rows per beat"));
        app.auto.add("storyboard.splitRows", split_btn.rect, "Toggle Split Rows");
        if split_btn.clicked() {
            app.ui.storyboard.split_rows = !split;
        }

        ui.label(egui::RichText::new(tl!("Size")).size(10.5).color(t.text_dim));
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
            let lbl = ui.label(egui::RichText::new(&summary).size(10.5).color(color));
            app.auto.add("storyboard.summary", lbl.rect, &summary);
        });
    });
    ui.separator();
}

/// Compact icon toggle button for Photos (`Icon::Camera`) / Videos (`Icon::Film`).
#[allow(clippy::too_many_arguments)]
fn media_filter_button(app: &mut FilmcraftApp, ui: &mut egui::Ui, icon: Icon, active: bool, auto_id: &str, auto_label: &str, tip: &str, t: &Tokens) -> bool {
    let (r, resp) = ui.allocate_exact_size(vec2(24.0, 20.0), Sense::click());
    let resp = resp.on_hover_text(tip);
    let accent = if auto_id.contains("Images") { PHOTO_PURPLE } else { VIDEO_BLUE };
    let fill = if active {
        accent.gamma_multiply(if resp.hovered() { 0.42 } else { 0.28 })
    } else if resp.hovered() {
        t.hover
    } else {
        t.panel_bg
    };
    let stroke_col = if active { accent } else { t.separator };
    let icon_col = if active { accent } else { t.text_dim };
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
    boards: &[BoardEntry],
    t: &Tokens,
    actions: &mut Actions,
) {
    let frame = egui::Frame::new().fill(t.tl_track_bg).stroke(Stroke::new(1.0, t.separator)).corner_radius(4.0).inner_margin(egui::Margin::symmetric(6, 5));
    frame.show(ui, |ui| {
        draw_beat_header(app, ui, beat, beat_idx, beat_count, boards, t, actions);
        ui.add_space(5.0);
        draw_beat_takes(app, ui, ctx, beat, t, actions);
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_beat_header(
    app: &mut FilmcraftApp,
    ui: &mut egui::Ui,
    beat: &StoryboardBeat,
    beat_idx: usize,
    beat_count: usize,
    boards: &[BoardEntry],
    t: &Tokens,
    actions: &mut Actions,
) {
    let num = beat.number;
    let is_renaming = app.ui.storyboard.renaming_beat.as_ref().is_some_and(|(id, _)| *id == beat.id);

    ui.horizontal(|ui| {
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
                let others: Vec<&BoardEntry> = boards.iter().filter(|b| !b.active && b.id.0 != 0).collect();
                if !others.is_empty() {
                    ui.separator();
                    ui.menu_button(tl!("Move Beat to"), |ui| {
                        for target in &others {
                            if ui.button(&target.name).clicked() {
                                actions.push(("storyboard.moveBeat".into(), json!({"beatId": beat.id.0, "targetBoardId": target.id.0, "copy": false})));
                                ui.close();
                            }
                        }
                    });
                    ui.menu_button(tl!("Copy Beat to"), |ui| {
                        for target in &others {
                            if ui.button(&target.name).clicked() {
                                actions.push(("storyboard.moveBeat".into(), json!({"beatId": beat.id.0, "targetBoardId": target.id.0, "copy": true})));
                                ui.close();
                            }
                        }
                    });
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
        let picked = beat.starred_count();
        if picked > 0 {
            ui.label(egui::RichText::new(tlf!("★ {n} picked", n = picked)).size(10.5).color(STAR_AMBER));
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
    });
}

fn queue_swap_beats(app: &FilmcraftApp, a: usize, b: usize, actions: &mut Actions) {
    let mut ids: Vec<u64> = app.session.project.storyboard.active_beats().iter().map(|beat| beat.id.0).collect();
    if a < ids.len() && b < ids.len() {
        ids.swap(a, b);
        actions.push(("storyboard.reorderBeats".into(), json!({"beats": ids})));
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_take_strip(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, beat: &StoryboardBeat, salt: (&str, u64), takes: &[&StoryboardTake], t: &Tokens, actions: &mut Actions) {
    egui::ScrollArea::horizontal().id_salt(salt).show(ui, |ui| {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.spacing_mut().item_spacing.x = 8.0;
            for take in takes {
                draw_take_card(app, ui, ctx, beat, take, t, actions);
            }
            ui.add_space(4.0);
        });
        ui.add_space(4.0);
    });
}

fn draw_beat_takes(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, beat: &StoryboardBeat, t: &Tokens, actions: &mut Actions) {
    let visible_takes: Vec<&StoryboardTake> = beat.takes.iter().filter(|tk| take_matches_filters(app, tk)).collect();

    if beat.takes.is_empty() {
        ui.label(egui::RichText::new(tlf!("No takes yet — send files to beat {n} from Claude.", n = beat.number)).size(11.0).color(t.text_faint));
        return;
    }
    if visible_takes.is_empty() {
        let msg = if app.ui.storyboard.picks_only && beat.starred_item().is_none() {
            tlf!("No picks starred yet ({n} takes hidden).", n = beat.takes.len())
        } else {
            tlf!("No matching takes ({n} hidden by filter).", n = beat.takes.len())
        };
        ui.label(egui::RichText::new(msg).size(11.0).color(t.text_faint));
        return;
    }

    if app.ui.storyboard.split_rows {
        let photos: Vec<&StoryboardTake> = visible_takes.iter().copied().filter(|tk| is_still_item(app, tk.item)).collect();
        let videos: Vec<&StoryboardTake> = visible_takes.iter().copied().filter(|tk| !is_still_item(app, tk.item)).collect();
        if !photos.is_empty() {
            ui.horizontal(|ui| {
                let (dot_r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                ui.painter().circle_filled(dot_r.center(), 3.5, PHOTO_PURPLE);
                let hdr = ui.label(egui::RichText::new(tlf!("Photos ({n})", n = photos.len())).size(11.0).strong().color(PHOTO_PURPLE));
                app.auto.add(&format!("storyboard.beat.{}.photosHeader", beat.number), hdr.rect, "Photos sub-row");
            });
            draw_take_strip(app, ui, ctx, beat, ("sb-photos", beat.id.0), &photos, t, actions);
        }
        if !photos.is_empty() && !videos.is_empty() {
            ui.separator();
        }
        if !videos.is_empty() {
            ui.horizontal(|ui| {
                let (dot_r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                ui.painter().circle_filled(dot_r.center(), 3.5, VIDEO_BLUE);
                let hdr = ui.label(egui::RichText::new(tlf!("Videos ({n})", n = videos.len())).size(11.0).strong().color(VIDEO_BLUE));
                app.auto.add(&format!("storyboard.beat.{}.videosHeader", beat.number), hdr.rect, "Videos sub-row");
            });
            draw_take_strip(app, ui, ctx, beat, ("sb-videos", beat.id.0), &videos, t, actions);
        }
    } else {
        draw_take_strip(app, ui, ctx, beat, ("sb-takes", beat.id.0), &visible_takes, t, actions);
    }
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

    let border_col = take_border_color(app, take.item);
    let is_still = is_still_item(app, take.item);
    let selected = app.ui.storyboard.selected == Some((beat.id, take.item));
    let bar_h = if take.starred { GOLD_TOP_BAR_H } else { 0.0 };

    // Single active-in-Source gold outer glow (drawn outside the card's media border)
    let p = ui.painter();
    if selected || card_resp.has_focus() {
        p.rect_stroke(card_r.expand(4.5), 8.5, Stroke::new(4.0, Color32::from_rgba_unmultiplied(251, 191, 36, 78)), StrokeKind::Outside);
        p.rect_stroke(card_r.expand(2.0), 6.5, Stroke::new(2.2, STAR_AMBER), StrokeKind::Outside);
    }

    // Inner geometry inside the 2.5px solid media border
    let inner_r = card_r.shrink(2.0);
    let bar_r = Rect::from_min_size(inner_r.min, vec2(inner_r.width(), bar_h));
    let thumb_r = Rect::from_min_max(pos2(inner_r.min.x, bar_r.max.y), pos2(inner_r.max.x, inner_r.max.y - CARD_FOOTER_H));
    let footer_r = Rect::from_min_max(pos2(inner_r.min.x, thumb_r.max.y), inner_r.max);

    // Card background & thumbnail well
    p.rect_filled(card_r, 5.0, Color32::from_rgb(20, 20, 24));
    p.rect_filled(thumb_r, 0.0, Color32::from_rgb(16, 16, 18));

    // Thumbnail via existing FilmCraft async thumbnail cache (2x width for Retina clarity)
    let poster = filmcraft_engine::keyboard::poster_frame(&item).unwrap_or(Tick(item.duration().0 / 3));
    let request_w = (thumb_w * 2.0).round() as u32;
    if let Some((tex, sz)) = app.thumbnail(ctx, take.item, poster, request_w) {
        let fit = fit_rect(thumb_r, sz);
        p.with_clip_rect(thumb_r).image(tex, fit, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    } else {
        let icon_r = Rect::from_center_size(thumb_r.center(), vec2(22.0, 22.0));
        icons::paint(p, icon_r, item_icon(&item.kind), t.text_dim);
    }

    // 7px solid gold top bar when picked/starred (no "KEEP" pill)
    if take.starred {
        p.rect_filled(bar_r, egui::CornerRadius { nw: 3, ne: 3, sw: 0, se: 0 }, STAR_AMBER);
    }

    // Bottom-right duration pill ONLY for video/audio takes (photos keep clean corners)
    if !is_still {
        let dur_txt = format_short_duration(item.duration());
        let pill_w = (dur_txt.len() as f32 * 6.2 + 8.0).max(30.0);
        let pill_r = Rect::from_min_size(pos2(thumb_r.max.x - pill_w - 4.0, thumb_r.max.y - 17.0), vec2(pill_w, 14.0));
        p.rect_filled(pill_r, 2.5, Color32::from_rgba_unmultiplied(12, 12, 14, 215));
        p.text(pill_r.center(), Align2::CENTER_CENTER, &dur_txt, Tokens::mono(9.5), Color32::from_rgb(240, 240, 244));
    }

    // Offline badge if source file is missing/unreadable
    let badge = media_badge(app, &item);
    if badge.offline {
        let off_r = Rect::from_min_size(pos2(thumb_r.min.x + 4.0, thumb_r.max.y - 17.0), vec2(15.0, 14.0));
        p.rect_filled(off_r, 2.5, Color32::from_rgba_unmultiplied(40, 12, 12, 220));
        icons::paint(p, off_r.shrink(1.5), Icon::Offline, Color32::from_rgb(0xe8, 0x5c, 0x5c));
    }

    // Top-left "new" blue dot while unseen (positioned cleanly below the 7px gold bar)
    if take.unseen {
        let dot = pos2(thumb_r.min.x + 9.0, thumb_r.min.y + 9.0);
        p.circle_filled(dot, 5.5, Color32::from_rgba_unmultiplied(12, 12, 14, 215));
        p.circle_filled(dot, 4.0, VIDEO_BLUE);
        app.auto.add(&format!("storyboard.take.{}.{}.new", beat.number, take.item.0), Rect::from_center_size(dot, vec2(12.0, 12.0)), "New take");
    }

    // Top-right keeper star pick button (multiple picks per beat allowed)
    let star_r = Rect::from_min_size(pos2(thumb_r.max.x - 22.0, thumb_r.min.y + 4.0), vec2(18.0, 18.0));
    let star_resp = ui.interact(star_r, ui.make_persistent_id(("sb-star", beat.id.0, take.item.0)), Sense::click()).on_hover_text(if take.starred {
        tl!("Remove keeper mark")
    } else {
        tl!("Mark as keeper (multiple allowed)")
    });
    app.auto.add(&format!("storyboard.take.{}.{}.star", beat.number, take.item.0), star_r, if take.starred { "Picked keeper" } else { "Pick as keeper" });
    let (star_bg, star_glyph, star_col) = if take.starred {
        (STAR_AMBER, "★", Color32::from_rgb(24, 24, 27))
    } else if star_resp.hovered() {
        (Color32::from_rgba_unmultiplied(16, 16, 20, 215), "★", STAR_AMBER)
    } else {
        (Color32::from_rgba_unmultiplied(16, 16, 20, 145), "☆", Color32::from_rgb(220, 220, 225))
    };
    p.rect_filled(star_r, 3.0, star_bg);
    p.text(star_r.center(), Align2::CENTER_CENTER, star_glyph, Tokens::ui(12.0), star_col);

    // Clip name footer
    p.rect_filled(footer_r, egui::CornerRadius { nw: 0, ne: 0, sw: 3, se: 3 }, Color32::from_rgb(32, 32, 38));
    let text_r = footer_r.shrink2(vec2(5.0, 0.0));
    p.with_clip_rect(text_r).text(pos2(text_r.min.x, text_r.center().y), Align2::LEFT_CENTER, &item.name, Tokens::ui(10.5), t.text);

    // Always-present 2.5px solid media border (purple = photo, blue = video, green = audio)
    let stroke_w = if card_resp.hovered() { 3.0 } else { 2.5 };
    p.rect_stroke(card_r, 5.0, Stroke::new(stroke_w, border_col), StrokeKind::Inside);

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
        if ui.button(if take.starred { tl!("Remove Keeper Mark") } else { tl!("Mark as Keeper") }).clicked() {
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

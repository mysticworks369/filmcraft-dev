//! Home / Project Picker screen (header Home / "Import"): blended layout with a "Welcome back"
//! left sidebar (live search, New Project, Open Project…, quick actions, discreet Demo Project link,
//! and community links) and a right Recent Projects area with a Finder-style Cards | List toggle.
//!
//! Card posters show each project's saved first frame cached under
//! `<data_dir>/project-posters/<hash>.png` (captured asynchronously on save, falling back cleanly
//! to a dark gradient card).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::json;

use crate::FilmcraftApp;
use crate::icons::{self, Icon};
use crate::theme::Tokens;

const SIDEBAR_W: f32 = 248.0;
const MAX_RECENT_SHOWN: usize = 24;
const CARD_MIN_W: f32 = 216.0;
const CARD_GAP: f32 = 14.0;
const STAR_AMBER: Color32 = Color32::from_rgb(0xfb, 0xbf, 0x24);

/// Cached poster textures keyed by project path (loaded lazily from disk).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct PosterCache {
    textures: HashMap<String, Option<egui::TextureHandle>>,
}

#[cfg(not(target_arch = "wasm32"))]
fn poster_cache() -> &'static Mutex<PosterCache> {
    static CACHE: OnceLock<Mutex<PosterCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PosterCache::default()))
}

#[cfg(not(target_arch = "wasm32"))]
fn fnv1a_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

#[cfg(not(target_arch = "wasm32"))]
fn poster_path_for(project_path: &str) -> Option<std::path::PathBuf> {
    let root = filmcraft_engine::autosave::default_data_dir()?;
    Some(root.join("project-posters").join(format!("{}.png", fnv1a_hex(project_path))))
}

/// Capture a lightweight first-frame poster PNG (~420px wide) for `project_path` on a background
/// thread when the user saves a project. Never blocks the UI thread or fails a save.
pub(crate) fn capture_project_poster(app: &FilmcraftApp, project_path: &str) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(seq_id) = app.session.state.active_sequence else { return };
        let Some(out_path) = poster_path_for(project_path) else { return };
        let project = app.session.project.clone();
        let Some(seq) = project.item(seq_id).and_then(|it| it.as_sequence()) else { return };
        let target_w: usize = 420;
        let src_w = seq.settings.width.max(1) as usize;
        let scale = (target_w as f32 / src_w as f32).clamp(0.1, 1.0);
        // Sample first video/still clip midpoint (up to 1s in) so black leader frames don't dominate.
        let sample_t = seq
            .video_tracks
            .iter()
            .flat_map(|tr| &tr.items)
            .min_by_key(|c| c.start.0)
            .map(|c| filmcraft_time::Tick(c.start.0 + (c.duration.0 / 4).min(filmcraft_time::TICKS_PER_SECOND)))
            .unwrap_or_else(|| app.session.playhead());
        let provider = app.session.media.full_res_provider(Arc::clone(&project), app.session.services.clone());
        let cache_key = project_path.to_string();
        std::thread::Builder::new()
            .name("fc-poster".into())
            .spawn(move || {
                let opts = filmcraft_render::RenderOptions { scale, ..filmcraft_render::RenderOptions::default() };
                let (w, h, rgba) = filmcraft_render::render_sequence_rgba8(&project, seq_id, sample_t, opts, &provider);
                if w == 0 || h == 0 || rgba.is_empty() {
                    return;
                }
                if let Some(parent) = out_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let tmp = out_path.with_extension("png.tmp");
                if image::save_buffer(&tmp, &rgba, w as u32, h as u32, image::ColorType::Rgba8).is_ok() {
                    let _ = std::fs::rename(&tmp, &out_path);
                    if let Ok(mut cache) = poster_cache().lock() {
                        cache.textures.remove(&cache_key);
                    }
                } else {
                    let _ = std::fs::remove_file(&tmp);
                }
            })
            .ok();
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (app, project_path);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_poster_texture(ctx: &egui::Context, project_path: &str) -> Option<egui::TextureId> {
    let mut cache = poster_cache().lock().ok()?;
    if let Some(entry) = cache.textures.get(project_path) {
        return entry.as_ref().map(|h| h.id());
    }
    if cache.textures.len() > 32 {
        cache.textures.clear();
    }
    let tex = poster_path_for(project_path)
        .filter(|p| p.exists())
        .and_then(|p| image::open(p).ok())
        .map(|img| {
            let rgba = img.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let ci = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            ctx.load_texture(format!("home-poster-{}", fnv1a_hex(project_path)), ci, egui::TextureOptions::LINEAR)
        });
    let id = tex.as_ref().map(|h| h.id());
    cache.textures.insert(project_path.to_string(), tex);
    id
}

#[cfg(target_arch = "wasm32")]
fn load_poster_texture(_ctx: &egui::Context, _project_path: &str) -> Option<egui::TextureId> {
    None
}

fn card_gradient(name: &str) -> Color32 {
    let mut h: u32 = 2166136261;
    for b in name.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(16777619);
    }
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(56, 38, 82),
        Color32::from_rgb(28, 52, 86),
        Color32::from_rgb(28, 66, 60),
        Color32::from_rgb(78, 42, 42),
        Color32::from_rgb(66, 54, 30),
        Color32::from_rgb(42, 44, 68),
    ];
    PALETTE[(h as usize) % PALETTE.len()]
}

fn modified_label(path: &str) -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(meta) = std::fs::metadata(path)
            && let Ok(mtime) = meta.modified()
            && let Ok(elapsed) = std::time::SystemTime::now().duration_since(mtime)
        {
            let secs = elapsed.as_secs();
            if secs < 60 {
                return "Just now".into();
            } else if secs < 3600 {
                return format!("{}m ago", secs / 60);
            } else if secs < 86400 {
                return format!("{}h ago", secs / 3600);
            } else if secs < 86400 * 2 {
                return "Yesterday".into();
            } else if secs < 86400 * 30 {
                return format!("{}d ago", secs / 86400);
            } else {
                return format!("{}mo ago", (secs / (86400 * 30)).max(1));
            }
        }
        String::new()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        String::new()
    }
}

fn set_home_view(app: &mut FilmcraftApp, view: &str) {
    if app.session.prefs.general.home_view == view {
        return;
    }
    let mut next = app.session.prefs.clone();
    next.general.home_view = view.to_string();
    let _ = app.session.set_prefs(next);
}

fn toggle_pin(app: &mut FilmcraftApp, path: &str) {
    let mut next = app.session.prefs.clone();
    if let Some(pos) = next.general.pinned_projects.iter().position(|p| p == path) {
        next.general.pinned_projects.remove(pos);
    } else {
        next.general.pinned_projects.push(path.to_string());
    }
    let _ = app.session.set_prefs(next);
}

fn remove_recent(app: &mut FilmcraftApp, path: &str) {
    let mut next = app.session.prefs.clone();
    next.general.recent_projects.retain(|p| p != path);
    next.general.pinned_projects.retain(|p| p != path);
    let _ = app.session.set_prefs(next);
}

fn open_recent_project(app: &mut FilmcraftApp, ctx: &egui::Context, path: &str) {
    // Unsaved changes: Save / Don't Save / Cancel first, asked over the project they were made in;
    // Home switches to Edit once the chosen project opens, and stays after Cancel.
    if crate::panels::clip_dialogs::ask_before_open(app, path).is_some() {
        if let Some(info) = app.ui.clip_dialog.as_mut().and_then(|d| d.info.as_object_mut()) {
            info.insert("editAfterOpen".into(), json!(true));
        }
    } else if crate::menus::invoke(app, ctx, "file.open", json!({"path": path})).is_ok() {
        app.ui.mode = crate::state::Mode::Edit;
    }
}

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().rect_filled(rect, t.radius, t.panel_bg);

    let (sidebar_r, main_r) = if rect.width() >= SIDEBAR_W + 300.0 {
        let sr = Rect::from_min_max(rect.min, pos2(rect.min.x + SIDEBAR_W, rect.max.y));
        let mr = Rect::from_min_max(pos2(sr.max.x, rect.min.y), rect.max);
        (sr, mr)
    } else {
        // Narrow fallback: stack sidebar gently above main
        let sr = Rect::from_min_size(rect.min, vec2(rect.width(), 240.0));
        let mr = Rect::from_min_max(pos2(rect.min.x, sr.max.y), rect.max);
        (sr, mr)
    };

    draw_sidebar(app, ui, &ctx, sidebar_r, &t);
    draw_recent_area(app, ui, &ctx, main_r, &t);
}

fn draw_sidebar(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, rect: Rect, t: &Tokens) {
    ui.painter().rect_filled(rect, 0.0, t.tl_header_bg);
    ui.painter().line_segment([rect.right_top(), rect.right_bottom()], Stroke::new(1.0, t.separator));

    let inner = rect.shrink2(vec2(18.0, 20.0));
    let mut sb = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));

    sb.label(egui::RichText::new(tl!("Welcome back")).size(20.0).strong().color(t.text));
    sb.add_space(2.0);
    sb.label(egui::RichText::new(tl!("Pick up where you left off.")).size(12.0).color(t.text_dim));
    sb.add_space(14.0);

    // Search projects
    let search_resp = sb.add(
        egui::TextEdit::singleline(&mut app.ui.home_search)
            .id_salt("home-project-search")
            .hint_text(tl!("Search projects…"))
            .desired_width(sb.available_width()),
    );
    app.auto.add("import.search", search_resp.rect, "Search projects");
    sb.add_space(12.0);

    // Primary actions: + New Project & Open Project…
    let w = sb.available_width();
    let (new_r, new_resp) = sb.allocate_exact_size(vec2(w, 34.0), Sense::click());
    app.auto.add("import.newProject", new_r, "New Project");
    sb.painter().rect_filled(new_r, 6.0, if new_resp.hovered() { t.accent_hover } else { t.accent });
    sb.painter().text(new_r.center(), Align2::CENTER_CENTER, tl!("+ New Project"), Tokens::semibold(13.0), Color32::WHITE);
    if new_resp.clicked() {
        let _ = crate::menus::invoke(app, ctx, "file.new", json!({}));
        app.ui.mode = crate::state::Mode::Edit;
    }

    sb.add_space(8.0);
    let (open_r, open_resp) = sb.allocate_exact_size(vec2(w, 32.0), Sense::click());
    app.auto.add("import.openProject", open_r, "Open Project");
    sb.painter().rect_filled(open_r, 6.0, if open_resp.hovered() { t.hover } else { t.panel_bg });
    sb.painter().rect_stroke(open_r, 6.0, Stroke::new(1.0, t.separator), StrokeKind::Inside);
    sb.painter().text(open_r.center(), Align2::CENTER_CENTER, tl!("Open Project…"), Tokens::ui(12.5), t.text);
    if open_resp.clicked() {
        let res = crate::menus::invoke(app, ctx, "file.open", json!({}));
        if res.as_ref().is_ok_and(|v| v.get("dialog").is_none()) {
            app.ui.mode = crate::state::Mode::Edit;
        }
    }

    sb.add_space(16.0);
    sb.separator();
    sb.add_space(10.0);
    sb.label(egui::RichText::new(tl!("Quick actions")).size(11.0).strong().color(t.text_dim));
    sb.add_space(4.0);

    let quick_actions = [
        (tl!("Import Media…"), "file.import", Icon::Folder),
        (tl!("Demo Footage"), "file.importDemoFootage", Icon::Film),
        (tl!("Bars and Tone"), "file.newBarsAndTone", Icon::Grid),
    ];
    for (label, cmd, icon) in quick_actions {
        let (r, resp) = sb.allocate_exact_size(vec2(sb.available_width(), 28.0), Sense::click());
        app.auto.add(&format!("import.{cmd}"), r, label);
        if resp.hovered() {
            sb.painter().rect_filled(r, 5.0, t.hover);
        }
        icons::paint(sb.painter(), Rect::from_center_size(pos2(r.min.x + 14.0, r.center().y), vec2(14.0, 14.0)), icon, t.text_dim);
        sb.painter().text(pos2(r.min.x + 28.0, r.center().y), Align2::LEFT_CENTER, label, Tokens::ui(12.0), t.text);
        if resp.clicked() {
            let res = crate::menus::invoke(app, ctx, cmd, json!({}));
            if res.as_ref().is_ok_and(|v| v.get("dialog").is_none()) {
                app.ui.mode = crate::state::Mode::Edit;
            }
        }
    }

    // Bottom footer: discreet Demo Project link + Community links (preserving test auto IDs)
    let footer_h = 84.0;
    let footer_min_y = (inner.max.y - footer_h).max(sb.cursor().top() + 12.0);
    let footer_r = Rect::from_min_max(pos2(inner.min.x, footer_min_y), inner.max);
    let mut ft = ui.new_child(egui::UiBuilder::new().max_rect(footer_r).layout(egui::Layout::top_down(egui::Align::Min)));
    ft.separator();
    ft.add_space(6.0);

    ft.horizontal(|ui| {
        let demo_lbl = ui.add(egui::Label::new(egui::RichText::new(tl!("Demo Project")).size(11.5).underline().color(t.text_dim)).sense(Sense::click()));
        app.auto.add("import.file.openDemoProject", demo_lbl.rect, "Demo Project");
        if demo_lbl.clicked() {
            let _ = crate::menus::invoke(app, ctx, "file.openDemoProject", json!({}));
            app.ui.mode = crate::state::Mode::Edit;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(tl!("Updates off")).size(11.0).color(t.text_faint));
        });
    });

    ft.add_space(8.0);
    let wm_y = ft.cursor().top() + 2.0;
    let _ = crate::brand::paint_wordmark(&ft, pos2(footer_r.min.x, wm_y), 12.0, app.ui.dark);
    ft.add_space(18.0);
    ft.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        for (i, (id, label, url)) in crate::links::ALL.iter().take(4).enumerate() {
            let short = match i {
                0 => "Discord",
                1 => "Web",
                2 => "App",
                _ => "GitHub",
            };
            let btn = ui.small_button(short).on_hover_text(*url);
            app.auto.add(&format!("import.link.{}", id.trim_start_matches("help.")), btn.rect, crate::i18n::t(label));
            if btn.clicked() {
                crate::links::open(app, ctx, url);
            }
        }
    });
}

fn draw_recent_area(app: &mut FilmcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, rect: Rect, t: &Tokens) {
    let inner = rect.shrink2(vec2(24.0, 20.0));
    let mut main = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));

    let all_recent: Vec<(usize, String)> = app.session.prefs.general.recent_projects.iter().take(MAX_RECENT_SHOWN).cloned().enumerate().collect();
    let pinned = app.session.prefs.general.pinned_projects.clone();
    let query = app.ui.home_search.trim().to_ascii_lowercase();

    let mut shown: Vec<(usize, String, bool)> = all_recent
        .into_iter()
        .filter(|(_, p)| {
            if query.is_empty() {
                return true;
            }
            let name = crate::menus::recent_name(p).to_ascii_lowercase();
            let folder = std::path::Path::new(p).parent().map(|d| d.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            name.contains(&query) || folder.contains(&query)
        })
        .map(|(orig_idx, p)| {
            let is_pin = pinned.iter().any(|x| x == &p);
            (orig_idx, p, is_pin)
        })
        .collect();
    // Pinned projects rise to the top while preserving recency order within each group.
    shown.sort_by_key(|&(_, _, is_pin)| !is_pin);

    let view_mode = if app.session.prefs.general.home_view == "list" { "list" } else { "cards" };

    // Header row: "Recent Projects · N" on left, Finder-style Cards | List toggle on right
    main.horizontal(|ui| {
        ui.label(egui::RichText::new(tl!("Recent Projects")).size(16.0).strong().color(t.text));
        ui.label(egui::RichText::new(format!("· {}", shown.len())).size(13.0).color(t.text_dim));

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let list_active = view_mode == "list";
            let cards_active = view_mode == "cards";

            let list_btn = ui.selectable_label(list_active, tl!("☰ List")).on_hover_text(tl!("Show recent projects as a compact list"));
            app.auto.add("import.view.list", list_btn.rect, "List view");
            if list_btn.clicked() {
                set_home_view(app, "list");
            }

            let cards_btn = ui.selectable_label(cards_active, tl!("⊞ Cards")).on_hover_text(tl!("Show recent projects as visual poster cards"));
            app.auto.add("import.view.cards", cards_btn.rect, "Cards view");
            if cards_btn.clicked() {
                set_home_view(app, "cards");
            }
        });
    });
    main.add_space(12.0);

    if shown.is_empty() {
        main.add_space(40.0);
        main.vertical_centered(|ui| {
            let msg = if query.is_empty() {
                tl!("No recent projects yet. Click + New Project or Open Project… to get started.")
            } else {
                tl!("No recent projects match your search.")
            };
            ui.label(egui::RichText::new(msg).size(13.0).color(t.text_dim));
        });
        return;
    }

    let mut open_path: Option<String> = None;
    let mut toggle_pin_path: Option<String> = None;
    let mut remove_path: Option<String> = None;

    egui::ScrollArea::vertical().id_salt("home-recent-scroll").auto_shrink([false, false]).show(&mut main, |ui| {
        if view_mode == "cards" {
            let avail_w = ui.available_width().max(CARD_MIN_W);
            let cols = ((avail_w + CARD_GAP) / (CARD_MIN_W + CARD_GAP)).floor().clamp(1.0, 4.0) as usize;
            let card_w = ((avail_w - CARD_GAP * (cols.saturating_sub(1) as f32)) / cols as f32).floor().max(180.0);
            let poster_h = (card_w * 0.56).round().clamp(100.0, 148.0);
            let card_h = poster_h + 52.0;

            for chunk in shown.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = CARD_GAP;
                    for (orig_idx, path, is_pin) in chunk {
                        let (card_r, resp) = ui.allocate_exact_size(vec2(card_w, card_h), Sense::click());
                        let name = crate::menus::recent_name(path);
                        let folder = std::path::Path::new(path).parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
                        let modified = modified_label(path);
                        let poster_r = Rect::from_min_size(card_r.min, vec2(card_w, poster_h));
                        let foot_r = Rect::from_min_max(pos2(card_r.min.x, poster_r.max.y), card_r.max);

                        // Card frame
                        let p = ui.painter();
                        p.rect_filled(card_r, 8.0, if resp.hovered() { t.hover } else { t.tl_header_bg });
                        p.rect_filled(poster_r, egui::CornerRadius { nw: 8, ne: 8, sw: 0, se: 0 }, card_gradient(&name));

                        // Saved first-frame poster PNG (if cached), else crisp icon fallback
                        if let Some(tex) = load_poster_texture(ctx, path) {
                            p.image(tex, poster_r.shrink(1.0), Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                        } else {
                            icons::paint(p, Rect::from_center_size(poster_r.center(), vec2(32.0, 32.0)), Icon::Sequence, Color32::from_rgba_unmultiplied(255, 255, 255, 110));
                        }

                        // Top-right pin star button
                        let pin_r = Rect::from_min_size(pos2(poster_r.max.x - 28.0, poster_r.min.y + 6.0), vec2(22.0, 22.0));
                        let pin_resp = ui.interact(pin_r, ui.make_persistent_id(("home-pin", *orig_idx)), Sense::click()).on_hover_text(if *is_pin {
                            tl!("Unpin project")
                        } else {
                            tl!("Pin project to top")
                        });
                        app.auto.add(&format!("import.pin.{orig_idx}"), pin_r, if *is_pin { "Unpin project" } else { "Pin project" });
                        p.rect_filled(pin_r, 5.0, Color32::from_rgba_unmultiplied(12, 12, 16, if *is_pin || pin_resp.hovered() { 200 } else { 130 }));
                        p.text(
                            pin_r.center(),
                            Align2::CENTER_CENTER,
                            if *is_pin { "★" } else { "☆" },
                            Tokens::ui(12.5),
                            if *is_pin { STAR_AMBER } else { Color32::from_rgb(225, 225, 232) },
                        );

                        // Footer text
                        let tr = foot_r.shrink2(vec2(10.0, 6.0));
                        p.with_clip_rect(Rect::from_min_max(tr.min, pos2(tr.max.x, tr.min.y + 20.0))).text(
                            pos2(tr.min.x, tr.min.y + 9.0),
                            Align2::LEFT_CENTER,
                            &name,
                            Tokens::semibold(12.5),
                            t.text,
                        );
                        let sub_text = if modified.is_empty() { folder } else { format!("{modified} · {folder}") };
                        p.with_clip_rect(Rect::from_min_max(pos2(tr.min.x, tr.min.y + 20.0), tr.max)).text(
                            pos2(tr.min.x, tr.min.y + 29.0),
                            Align2::LEFT_CENTER,
                            &sub_text,
                            Tokens::ui(11.0),
                            t.text_dim,
                        );

                        let border = if resp.hovered() { Stroke::new(1.5, t.accent) } else { Stroke::new(1.0, t.separator) };
                        p.rect_stroke(card_r, 8.0, border, StrokeKind::Inside);

                        app.auto.add(&format!("import.recent.{orig_idx}"), card_r, &name);
                        let resp = resp.on_hover_text(path.as_str());
                        if pin_resp.clicked() {
                            toggle_pin_path = Some(path.clone());
                        } else if resp.clicked() {
                            open_path = Some(path.clone());
                        }
                        resp.context_menu(|ui| {
                            if ui.button(tl!("Open Project")).clicked() {
                                open_path = Some(path.clone());
                                ui.close();
                            }
                            if ui.button(if *is_pin { tl!("Unpin") } else { tl!("Pin to Top") }).clicked() {
                                toggle_pin_path = Some(path.clone());
                                ui.close();
                            }
                            ui.separator();
                            if ui.button(tl!("Remove from Recent")).clicked() {
                                remove_path = Some(path.clone());
                                ui.close();
                            }
                        });
                    }
                });
                ui.add_space(CARD_GAP);
            }
        } else {
            // Compact Finder-style List view
            let row_w = ui.available_width().max(260.0);
            for (orig_idx, path, is_pin) in &shown {
                let (row_r, resp) = ui.allocate_exact_size(vec2(row_w, 38.0), Sense::click());
                let name = crate::menus::recent_name(path);
                let folder = std::path::Path::new(path).parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
                let modified = modified_label(path);
                let p = ui.painter();

                if resp.hovered() {
                    p.rect_filled(row_r, 5.0, t.hover);
                }

                // Pin star
                let pin_r = Rect::from_center_size(pos2(row_r.min.x + 14.0, row_r.center().y), vec2(22.0, 22.0));
                let pin_resp = ui.interact(pin_r, ui.make_persistent_id(("home-list-pin", *orig_idx)), Sense::click());
                app.auto.add(&format!("import.pin.{orig_idx}"), pin_r, if *is_pin { "Unpin project" } else { "Pin project" });
                p.text(
                    pin_r.center(),
                    Align2::CENTER_CENTER,
                    if *is_pin { "★" } else { "☆" },
                    Tokens::ui(12.5),
                    if *is_pin { STAR_AMBER } else { t.text_faint },
                );

                // Mini poster thumbnail (44x26)
                let thumb_r = Rect::from_center_size(pos2(row_r.min.x + 52.0, row_r.center().y), vec2(44.0, 26.0));
                p.rect_filled(thumb_r, 3.0, card_gradient(&name));
                if let Some(tex) = load_poster_texture(ctx, path) {
                    p.image(tex, thumb_r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                } else {
                    icons::paint(p, thumb_r.shrink(5.0), Icon::Sequence, Color32::from_rgba_unmultiplied(255, 255, 255, 130));
                }

                // Modified time right-aligned
                let right_x = row_r.max.x - 10.0;
                let mod_g = p.layout_no_wrap(modified, Tokens::ui(11.0), t.text_dim);
                let mod_x = right_x - mod_g.size().x;
                p.galley(pos2(mod_x, row_r.center().y - mod_g.size().y / 2.0), mod_g, t.text_dim);

                // Name & folder
                let text_clip = Rect::from_min_max(pos2(thumb_r.max.x + 12.0, row_r.min.y), pos2((mod_x - 12.0).max(thumb_r.max.x + 40.0), row_r.max.y));
                let tp = p.with_clip_rect(text_clip);
                let name_r = tp.text(pos2(text_clip.min.x, row_r.center().y), Align2::LEFT_CENTER, &name, Tokens::semibold(12.5), t.text);
                tp.text(pos2(name_r.max.x + 12.0, row_r.center().y), Align2::LEFT_CENTER, &folder, Tokens::ui(11.5), t.text_dim);

                app.auto.add(&format!("import.recent.{orig_idx}"), row_r, &name);
                let resp = resp.on_hover_text(path.as_str());
                if pin_resp.clicked() {
                    toggle_pin_path = Some(path.clone());
                } else if resp.clicked() {
                    open_path = Some(path.clone());
                }
                resp.context_menu(|ui| {
                    if ui.button(tl!("Open Project")).clicked() {
                        open_path = Some(path.clone());
                        ui.close();
                    }
                    if ui.button(if *is_pin { tl!("Unpin") } else { tl!("Pin to Top") }).clicked() {
                        toggle_pin_path = Some(path.clone());
                        ui.close();
                    }
                    ui.separator();
                    if ui.button(tl!("Remove from Recent")).clicked() {
                        remove_path = Some(path.clone());
                        ui.close();
                    }
                });
            }
        }
    });

    if let Some(p) = toggle_pin_path {
        toggle_pin(app, &p);
    } else if let Some(p) = remove_path {
        remove_recent(app, &p);
    } else if let Some(p) = open_path {
        open_recent_project(app, ctx, &p);
    }
}

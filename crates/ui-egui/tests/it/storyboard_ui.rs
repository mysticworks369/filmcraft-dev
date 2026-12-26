//! End-to-end headless UI tests for the AI Storyboard panel (`Window ▸ AI Storyboard`),
//! driven over the control channel (`docs/control-protocol.md`).

use crate::support::{Drive, Launch, builder, demo_session, driver};
use filmcraft_project::{BinEntry, ItemId};
use filmcraft_ui_egui::FilmcraftApp;
use filmcraft_ui_egui::dock::{LayoutExt, PanelKind};
use serde_json::json;

driver!(Driver);

impl Driver {
    fn app(&self) -> &FilmcraftApp {
        self.harness.state()
    }

    fn rect(&mut self, id: &str) -> [f64; 4] {
        self.frames(3);
        self.element_rect(id).unwrap_or_else(|| panic!("no element {id}"))
    }
}

fn write_test_png(path: &std::path::Path) {
    // Minimal 1x1 valid PNG bytes (standard CRC-verified image).
    const PNG_1X1: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08,
        0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x00,
        0x05, 0x00, 0x01, 0xff, 0x89, 0x99, 0x3d, 0x1d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    std::fs::write(path, PNG_1X1).unwrap();
}

#[test]
fn ai_storyboard_control_bridge_source_open_exclusive_star_timeline_drag_and_save() {
    let mut d = Driver::open(demo_session(), builder().with_size(egui::vec2(1600.0, 1000.0)));
    let dir = std::env::temp_dir().join(format!("fc-storyboard-ui-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img1 = dir.join("beat1_hook_v1.png");
    let img2 = dir.join("beat3_box_v1.png");
    write_test_png(&img1);
    write_test_png(&img2);

    // 1. Open AI Storyboard panel via control bridge.
    d.ok("ui.panel.show", json!({"panel": "AI Storyboard"}));
    d.frames(3);
    assert!(d.app().ui.dock.is_visible(PanelKind::Storyboard), "AI Storyboard panel is visible");

    // Pick an existing video media item from the demo project to attach as a second take on Beat 3.
    let demo_video = d.app().session.project.items.values().find(|it| it.has_video() && it.as_media().is_some()).expect("demo video item").id;

    // 2. Feed beats out-of-order via `storyboard.addTake`: Beat 3 first, then Beat 1 -> sorted 1 then 3.
    let r3a = d.exec("storyboard.addTake", json!({"beat": 3, "label": "She opens the box", "path": img2.to_string_lossy()}));
    assert_eq!(r3a["bin"], "Storyboard/Images");
    let item_3a = ItemId(r3a["item"].as_u64().unwrap());

    let r3b = d.exec("storyboard.addTake", json!({"beat": 3, "item": demo_video.0}));
    assert_eq!(r3b["takeCount"], 2);

    let r1 = d.exec("storyboard.addTake", json!({"beat": 1, "label": "Opening hook", "path": img1.to_string_lossy()}));
    let item_1 = ItemId(r1["item"].as_u64().unwrap());
    d.frames(4);

    // Verify Project panel bin structure: Storyboard / Images contains both imported stills.
    let sb_bin = d
        .app()
        .session
        .project
        .root
        .children
        .iter()
        .find_map(|c| match c {
            BinEntry::Bin(b) if b.name == "Storyboard" => Some(b),
            _ => None,
        })
        .expect("Storyboard bin created");
    let images_bin = sb_bin
        .children
        .iter()
        .find_map(|c| match c {
            BinEntry::Bin(b) if b.name == "Images" => Some(b),
            _ => None,
        })
        .expect("Images sub-bin created");
    let mut image_ids = Vec::new();
    images_bin.all_items(&mut image_ids);
    assert!(image_ids.contains(&item_1) && image_ids.contains(&item_3a));

    // Verify story order (Beat 1 above Beat 3) and newest-on-right (item_3b right of item_3a).
    let b1_r = d.rect("storyboard.beat.1");
    let b3_r = d.rect("storyboard.beat.3");
    assert!(b1_r[1] < b3_r[1], "Beat 1 appears above Beat 3: {b1_r:?} vs {b3_r:?}");
    let t3a_r = d.rect(&format!("storyboard.take.3.{}", item_3a.0));
    let t3b_r = d.rect(&format!("storyboard.take.3.{}", demo_video.0));
    assert!(t3a_r[0] < t3b_r[0], "newest take appears to the right: {t3a_r:?} vs {t3b_r:?}");

    // 3. Click a take card -> opens in Source Monitor and clears its "new" dot.
    assert!(d.element_rect(&format!("storyboard.take.3.{}.new", item_3a.0)).is_some(), "new dot visible before click");
    d.ok("ui.click", json!({"x": t3a_r[0] + t3a_r[2] * 0.5, "y": t3a_r[1] + t3a_r[3] * 0.40}));
    d.frames(3);
    assert_eq!(d.app().session.state.source_item, Some(item_3a), "clicking thumbnail opens it in Source Monitor");
    assert!(d.element_rect(&format!("storyboard.take.3.{}.new", item_3a.0)).is_none(), "clicking clears the new dot");

    // 4. Multiple keeper stars per beat + Picks-only filter.
    d.ok("ui.click", json!({"id": format!("storyboard.take.3.{}.star", item_3a.0)}));
    d.frames(3);
    assert_eq!(d.app().session.project.storyboard.find_by_number(3).unwrap().starred_items(), vec![item_3a]);

    d.ok("ui.click", json!({"id": format!("storyboard.take.3.{}.star", demo_video.0)}));
    d.frames(3);
    assert_eq!(
        d.app().session.project.storyboard.find_by_number(3).unwrap().starred_items(),
        vec![item_3a, demo_video],
        "starring a second take keeps both picks on that beat"
    );

    // Unstar item_3a so only demo_video remains picked for Picks-only check.
    d.ok("ui.click", json!({"id": format!("storyboard.take.3.{}.star", item_3a.0)}));
    d.frames(3);
    assert_eq!(d.app().session.project.storyboard.find_by_number(3).unwrap().starred_items(), vec![demo_video]);

    d.ok("ui.click", json!({"id": "storyboard.filterPicks"}));
    d.frames(3);
    assert!(d.element_rect(&format!("storyboard.take.3.{}", demo_video.0)).is_some(), "starred pick stays visible");
    assert!(d.element_rect(&format!("storyboard.take.3.{}", item_3a.0)).is_none(), "unstarred take hidden in Picks-only mode");
    d.ok("ui.click", json!({"id": "storyboard.filterPicks"}));
    d.frames(3);

    // 4b. Photo (Camera) and Video (Film) filter toggles: both on by default, toggle either independently.
    assert!(d.app().ui.storyboard.show_images && d.app().ui.storyboard.show_videos);
    // Turn off Photos -> still `item_3a` hides, video `demo_video` stays visible.
    d.ok("ui.click", json!({"id": "storyboard.filterImages"}));
    d.frames(3);
    assert!(!d.app().ui.storyboard.show_images && d.app().ui.storyboard.show_videos);
    assert!(d.element_rect(&format!("storyboard.take.3.{}", item_3a.0)).is_none(), "stills hidden when Photos filter is off");
    assert!(d.element_rect(&format!("storyboard.take.3.{}", demo_video.0)).is_some(), "videos stay visible when Photos filter is off");
    // Click the sole remaining lit filter (Video) -> resets both filters back on.
    d.ok("ui.click", json!({"id": "storyboard.filterVideos"}));
    d.frames(3);
    assert!(d.app().ui.storyboard.show_images && d.app().ui.storyboard.show_videos);
    // Turn off Videos -> only stills remain visible.
    d.ok("ui.click", json!({"id": "storyboard.filterVideos"}));
    d.frames(3);
    assert!(d.app().ui.storyboard.show_images && !d.app().ui.storyboard.show_videos);
    assert!(d.element_rect(&format!("storyboard.take.3.{}", item_3a.0)).is_some(), "stills stay visible when Videos filter is off");
    assert!(d.element_rect(&format!("storyboard.take.3.{}", demo_video.0)).is_none(), "videos hidden when Videos filter is off");
    // Turn Videos back on for the drag step.
    d.ok("ui.click", json!({"id": "storyboard.filterVideos"}));
    d.frames(3);
    assert!(d.app().ui.storyboard.show_images && d.app().ui.storyboard.show_videos);

    // 5. Drag take straight onto Timeline (V1, past existing clips).
    let before_clips: usize = d.app().session.active_sequence().unwrap().all_tracks().map(|t| t.items.len()).sum();
    let card = d.rect(&format!("storyboard.take.3.{}", item_3a.0));
    let tl = d.app().tl.layout.clone().expect("timeline layout");
    let v1 = tl.rows.iter().find(|r| r.kind == filmcraft_project::TrackKind::Video && r.index == 0).expect("V1 row");
    let drop_x = (v1.rect.max.x - 40.0).max(v1.rect.min.x + 20.0);
    let drop_y = v1.rect.center().y;
    d.ok(
        "ui.drag",
        json!({
            "from": {"x": card[0] + card[2] * 0.5, "y": card[1] + card[3] * 0.5},
            "to": {"x": drop_x, "y": drop_y},
            "steps": 8
        }),
    );
    d.frames(4);
    let after_clips: usize = d.app().session.active_sequence().unwrap().all_tracks().map(|t| t.items.len()).sum();
    assert!(after_clips > before_clips, "dragging storyboard take onto Timeline placed a clip ({before_clips} -> {after_clips})");
    assert!(
        d.app().session.active_sequence().unwrap().video_tracks[0].items.iter().any(|c| c.item == item_3a),
        "placed clip references the dragged storyboard media item"
    );

    // 6. Close AI Storyboard -> timeline clip and project media remain completely intact.
    d.ok("ui.panel.close", json!({"panel": "AI Storyboard"}));
    d.frames(3);
    assert!(!d.app().ui.dock.is_visible(PanelKind::Storyboard));
    assert!(d.app().session.project.item(item_3a).is_some());
    assert!(d.app().session.active_sequence().unwrap().video_tracks[0].items.iter().any(|c| c.item == item_3a));

    // 7. Save and reload .fcproj -> storyboard beats, labels, stars, and seen states persist.
    let proj_path = dir.join("storyboard.fcproj");
    d.exec("file.save", json!({"path": proj_path.to_string_lossy()}));
    let mut reopened = filmcraft_engine::Session::default();
    reopened.execute("file.open", json!({"path": proj_path.to_string_lossy()})).unwrap();
    assert_eq!(reopened.project.storyboard, d.app().session.project.storyboard);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_board_rail_split_rows_and_persistence() {
    let mut d = Driver::open(demo_session(), builder().with_size(egui::vec2(1600.0, 1000.0)));
    let dir = std::env::temp_dir().join(format!("fc-sb-multi-ui-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = dir.join("cat_mug.png");
    write_test_png(&img);

    let demo_video = d.app().session.project.items.values().find(|it| it.has_video() && it.as_media().is_some()).expect("demo video").id;
    d.exec("storyboard.addTake", json!({"beat": 1, "label": "Yule hook", "path": img.to_string_lossy()}));
    d.exec("storyboard.addTake", json!({"beat": 1, "item": demo_video.0}));
    d.ok("ui.panel.show", json!({"panel": "AI Storyboard"}));
    d.frames(4);

    // Split Rows separates Photos above Videos in Beat 1.
    assert!(d.element_rect("storyboard.beat.1.photosHeader").is_none());
    d.ok("ui.click", json!({"id": "storyboard.splitRows"}));
    d.frames(3);
    let ph = d.rect("storyboard.beat.1.photosHeader");
    let vh = d.rect("storyboard.beat.1.videosHeader");
    assert!(ph[1] < vh[1], "Photos sub-row appears above Videos sub-row: {ph:?} vs {vh:?}");

    // Create second board and switch back and forth via rail.
    let c = d.exec("storyboard.createBoard", json!({"name": "Cat Video"}));
    let cat_id = c["boardId"].as_u64().unwrap();
    d.exec("storyboard.setBeat", json!({"label": "Cat knocks mug"}));
    d.frames(3);
    assert!(d.element_rect("storyboard.board.0").is_some());
    assert!(d.element_rect("storyboard.board.1").is_some());
    d.ok("ui.click", json!({"id": "storyboard.board.0"}));
    d.frames(3);
    assert_eq!(d.app().session.project.storyboard.active_beats()[0].label, "Yule hook");

    // Move beat from board 0 to Cat Video.
    let yule_beat_id = d.app().session.project.storyboard.active_beats()[0].id.0;
    d.exec("storyboard.moveBeat", json!({"beatId": yule_beat_id, "targetBoardId": cat_id}));
    d.frames(3);
    assert!(d.app().session.project.storyboard.active_beats().is_empty());

    // Save & reload preserves multiple boards.
    let proj_path = dir.join("multi.fcproj");
    d.exec("file.save", json!({"path": proj_path.to_string_lossy()}));
    let mut reopened = filmcraft_engine::Session::default();
    reopened.execute("file.open", json!({"path": proj_path.to_string_lossy()})).unwrap();
    assert_eq!(reopened.project.storyboard.boards.len(), 2);
    assert_eq!(reopened.project.storyboard.board_by_name("Cat Video").unwrap().beats.len(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn take_hands_mark_shortcuts_to_source() {
    let mut d = Driver::open(demo_session(), builder().with_size(egui::vec2(1600.0, 1000.0)));
    let item = d.app().session.project.items.values().find(|it| it.has_video() && it.as_media().is_some()).unwrap().id;
    d.exec("storyboard.addTake", json!({"beat":1,"item":item.0}));
    d.ok("ui.panel.show", json!({"panel":"AI Storyboard"}));
    d.frames(4);
    d.ok("ui.click", json!({"id":format!("storyboard.take.1.{}",item.0)}));
    d.frames(4);
    assert_eq!(d.app().ui.focused, PanelKind::Source);
    for (frame, key, mark) in [(2, "I", "markIn"), (8, "O", "markOut")] {
        d.exec("source.setPlayhead", json!({"frame":frame}));
        d.ok("ui.key", json!({"key":key}));
        let info = d.exec("source.inspect", json!({}));
        assert!(info[mark].is_number(), "{info}");
        assert_eq!(info[mark], info["playhead"]);
    }
    for playing in [true, false] {
        d.ok("ui.key", json!({"key":"Space"}));
        d.frames(2);
        assert_eq!(d.app().ui.focused, PanelKind::Source);
        assert_eq!(d.app().source_playback.clock.playing, playing);
        assert!(!d.app().playback.playing);
    }
}

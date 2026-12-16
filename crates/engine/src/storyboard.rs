//! Engine commands for the AI Storyboard (`Window ▸ AI Storyboard`).
//!
//! Every mutation runs through registered commands so the UI, CLI, TCP control channel
//! (`docs/control-protocol.md`), `filmcraft_ctl.py`, and MCP `command_run` share one source of
//! truth. Media imported via `storyboard.addTake` are normal [`ProjectItem`]s placed inside
//! `Storyboard / Video` (video/audio) or `Storyboard / Images` (stills/image sequences), so
//! closing the panel never breaks timelines, relinking, proxies, or export.

use filmcraft_media::MediaKind;
use filmcraft_project::{BeatId, Bin, BinEntry, BinId, ItemId, MediaRef, Project, StoryboardBeat, StoryboardTake};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, bool_p, str_p, u64_p};
use crate::{EngineError, Result, Session};

/// Top-level bin name in the Project panel holding AI Storyboard media.
pub const STORYBOARD_BIN: &str = "Storyboard";
/// Sub-bin under `Storyboard` for video/audio takes.
pub const VIDEO_SUBBIN: &str = "Video";
/// Sub-bin under `Storyboard` for still-image takes.
pub const IMAGES_SUBBIN: &str = "Images";

fn always(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

/// Find or create a direct child bin with `name` (case-insensitive) inside `parent_id`.
fn ensure_child_bin(pr: &mut Project, parent_id: BinId, name: &str) -> BinId {
    if let Some(parent) = pr.root.find_bin(parent_id)
        && let Some(existing) = parent.children.iter().find_map(|c| match c {
            BinEntry::Bin(b) if b.name.eq_ignore_ascii_case(name) => Some(b.id),
            _ => None,
        })
    {
        return existing;
    }
    let id = BinId(pr.alloc_id());
    if let Some(parent) = pr.root.find_bin_mut(parent_id) {
        parent.children.push(BinEntry::Bin(Bin { id, name: name.to_string(), children: Vec::new() }));
    }
    id
}

/// Ensure `Storyboard / Video` or `Storyboard / Images` exists and return that sub-bin's id.
fn ensure_storyboard_subbin(pr: &mut Project, is_image: bool) -> BinId {
    let root_id = pr.root.id;
    let sb = ensure_child_bin(pr, root_id, STORYBOARD_BIN);
    ensure_child_bin(pr, sb, if is_image { IMAGES_SUBBIN } else { VIDEO_SUBBIN })
}

fn is_image_item(pr: &Project, id: ItemId) -> bool {
    pr.item(id).and_then(|it| it.as_media()).is_some_and(|m| matches!(m.info.kind, MediaKind::Still | MediaKind::ImageSequence))
}

/// Find an existing file-backed media item in `pr` matching `path` (exact or canonical path).
fn find_existing_media_by_path(pr: &Project, path: &str) -> Option<ItemId> {
    #[cfg(not(target_arch = "wasm32"))]
    let canon = std::fs::canonicalize(path).ok();
    for (id, item) in &pr.items {
        let Some(m) = item.as_media() else { continue };
        let MediaRef::File { path: stored } = &m.media else { continue };
        if stored == path {
            return Some(*id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref target) = canon
            && std::fs::canonicalize(stored).ok().as_ref() == Some(target)
        {
            return Some(*id);
        }
    }
    None
}

/// Locate a beat index in `pr.storyboard.beats` by `beatId` (preferred) or human `beat`/`number`.
fn resolve_beat_index(pr: &Project, p: &Value, cmd: &str) -> Result<usize> {
    if let Some(bid) = u64_p(p, "beatId") {
        return pr.storyboard.beats.iter().position(|b| b.id == BeatId(bid)).ok_or_else(|| bad(cmd, format!("no storyboard beat with id {bid}")));
    }
    if let Some(num) = u64_p(p, "beat").or_else(|| u64_p(p, "number")) {
        let n = u32::try_from(num).map_err(|_| bad(cmd, "`beat` number out of range"))?;
        return pr.storyboard.beats.iter().position(|b| b.number == n).ok_or_else(|| bad(cmd, format!("no storyboard beat #{n}")));
    }
    Err(bad(cmd, "need `beat` (number) or `beatId`"))
}

fn inspect(s: &Session) -> Value {
    let beats: Vec<Value> = s
        .project
        .storyboard
        .beats
        .iter()
        .map(|b| {
            let takes: Vec<Value> = b
                .takes
                .iter()
                .map(|t| {
                    let it = s.project.item(t.item);
                    let media = it.and_then(|i| i.as_media());
                    let path = media.and_then(|m| match &m.media {
                        MediaRef::File { path } => Some(path.as_str()),
                        _ => None,
                    });
                    let media_kind = media.map(|m| match m.info.kind {
                        MediaKind::Still => "still",
                        MediaKind::ImageSequence => "imageSequence",
                        MediaKind::Movie => "movie",
                        MediaKind::AudioOnly => "audio",
                        MediaKind::Synthetic => "synthetic",
                    });
                    let offline = media.is_some_and(|m| m.offline) || s.offline.missing.contains(&t.item);
                    json!({
                        "item": t.item.0,
                        "name": it.map(|i| i.name.as_str()).unwrap_or(""),
                        "mediaKind": media_kind,
                        "path": path,
                        "durationTicks": it.map(|i| i.duration().0).unwrap_or(0),
                        "unseen": t.unseen,
                        "starred": t.starred,
                        "offline": offline,
                    })
                })
                .collect();
            json!({
                "id": b.id.0,
                "number": b.number,
                "label": b.label,
                "starredItem": b.starred_item().map(|i| i.0),
                "takes": takes,
            })
        })
        .collect();
    json!({
        "beats": beats,
        "unseenCount": s.project.storyboard.unseen_count(),
    })
}

fn set_beat(s: &mut Session, p: &Value) -> Result<Value> {
    let beat_id = u64_p(p, "beatId").map(BeatId);
    let number_param = u64_p(p, "number").or_else(|| u64_p(p, "beat"));
    let number = match number_param {
        Some(v) => Some(u32::try_from(v).map_err(|_| bad("storyboard.setBeat", "`number` out of range"))?),
        None => None,
    };
    let label = str_p(p, "label").map(str::trim);
    let insert_at = u64_p(p, "insertAt").map(|v| v as usize);

    s.edit("Set Storyboard Beat", |pr, _| {
        let existing_idx = if let Some(bid) = beat_id {
            Some(
                pr.storyboard
                    .beats
                    .iter()
                    .position(|b| b.id == bid)
                    .ok_or_else(|| bad("storyboard.setBeat", format!("no storyboard beat with id {}", bid.0)))?,
            )
        } else if let Some(n) = number {
            pr.storyboard.beats.iter().position(|b| b.number == n)
        } else {
            None
        };

        if let Some(idx) = existing_idx {
            let beat = &mut pr.storyboard.beats[idx];
            if let Some(n) = number {
                beat.number = n;
            }
            if let Some(l) = label {
                beat.label = l.to_string();
            }
            let out = json!({"beatId": beat.id.0, "number": beat.number, "label": beat.label, "created": false});
            return Ok(out);
        }

        let num = number.unwrap_or_else(|| pr.storyboard.next_beat_number());
        let text = label.filter(|l| !l.is_empty()).map(str::to_string).unwrap_or_else(|| format!("Beat {num}"));
        let id = BeatId(pr.alloc_id());
        let beat = StoryboardBeat { id, number: num, label: text.clone(), takes: Vec::new() };
        let pos = match insert_at {
            Some(at) => at.min(pr.storyboard.beats.len()),
            None => pr.storyboard.beats.iter().position(|b| b.number > num).unwrap_or(pr.storyboard.beats.len()),
        };
        pr.storyboard.beats.insert(pos, beat);
        Ok(json!({"beatId": id.0, "number": num, "label": text, "created": true}))
    })
}

fn remove_beat(s: &mut Session, p: &Value) -> Result<Value> {
    let idx = resolve_beat_index(&s.project, p, "storyboard.removeBeat")?;
    s.edit("Remove Storyboard Beat", |pr, _| {
        let removed = pr.storyboard.beats.remove(idx);
        Ok(json!({"beatId": removed.id.0, "number": removed.number}))
    })
}

fn reorder_beats(s: &mut Session, p: &Value) -> Result<Value> {
    let arr = p.get("beats").and_then(Value::as_array).ok_or_else(|| bad("storyboard.reorderBeats", "need `beats` array of beat ids"))?;
    let order: Vec<BeatId> = arr
        .iter()
        .map(|v| v.as_u64().map(BeatId).ok_or_else(|| bad("storyboard.reorderBeats", "`beats` must contain integer beat ids")))
        .collect::<Result<_>>()?;
    if order.len() != s.project.storyboard.beats.len() {
        return Err(bad("storyboard.reorderBeats", "`beats` must list every beat exactly once"));
    }
    s.edit("Reorder Storyboard Beats", |pr, _| {
        let mut remaining = std::mem::take(&mut pr.storyboard.beats);
        let mut next = Vec::with_capacity(order.len());
        for id in &order {
            let pos =
                remaining.iter().position(|b| b.id == *id).ok_or_else(|| bad("storyboard.reorderBeats", format!("unknown or duplicate beat id {}", id.0)))?;
            next.push(remaining.remove(pos));
        }
        pr.storyboard.beats = next;
        Ok(json!({"beats": pr.storyboard.beats.iter().map(|b| b.id.0).collect::<Vec<_>>()}))
    })
}

fn add_take(s: &mut Session, p: &Value) -> Result<Value> {
    let beat_id_param = u64_p(p, "beatId").map(BeatId);
    let beat_num_param = match u64_p(p, "beat").or_else(|| u64_p(p, "number")) {
        Some(v) => Some(u32::try_from(v).map_err(|_| bad("storyboard.addTake", "`beat` number out of range"))?),
        None => None,
    };
    if beat_id_param.is_none() && beat_num_param.is_none() {
        return Err(bad("storyboard.addTake", "need `beat` (number) or `beatId`"));
    }
    let label_param = str_p(p, "label").map(str::trim).filter(|l| !l.is_empty()).map(str::to_string);
    let path_param = str_p(p, "path").map(str::to_string);
    let item_param = u64_p(p, "item").map(ItemId);
    if path_param.is_none() && item_param.is_none() {
        return Err(bad("storyboard.addTake", "need `path` or `item`"));
    }
    let unseen = bool_p(p, "unseen").unwrap_or(true);
    let starred = bool_p(p, "starred").unwrap_or(false);

    // Resolve or import the underlying ProjectItem (normal project media).
    let undo_before = s.history.undo.len();
    let (item_id, imported) = if let Some(id) = item_param {
        if s.project.item(id).is_none() {
            return Err(bad("storyboard.addTake", format!("no project item {}", id.0)));
        }
        (id, false)
    } else if let Some(ref path) = path_param {
        if let Some(existing) = find_existing_media_by_path(&s.project, path) {
            (existing, false)
        } else {
            let res = s.execute("file.import", json!({"paths": [path]}))?;
            let id = res["items"]
                .as_array()
                .and_then(|a| a.first())
                .and_then(Value::as_u64)
                .map(ItemId)
                .ok_or_else(|| EngineError::Other(format!("could not import storyboard media `{path}`")))?;
            (id, true)
        }
    } else {
        return Err(bad("storyboard.addTake", "need `path` or `item`"));
    };

    let result = s.edit("Add Storyboard Take", |pr, _| {
        // Place newly imported storyboard media into `Storyboard / Images` or `Storyboard / Video`.
        let subbin = if imported {
            let img = is_image_item(pr, item_id);
            let target_bin = ensure_storyboard_subbin(pr, img);
            pr.root.remove_item(item_id);
            if let Some(bin) = pr.root.find_bin_mut(target_bin) {
                bin.children.push(BinEntry::Item(item_id));
            }
            Some(if img { format!("{STORYBOARD_BIN}/{IMAGES_SUBBIN}") } else { format!("{STORYBOARD_BIN}/{VIDEO_SUBBIN}") })
        } else {
            None
        };

        let existing_idx = if let Some(bid) = beat_id_param {
            Some(
                pr.storyboard
                    .beats
                    .iter()
                    .position(|b| b.id == bid)
                    .ok_or_else(|| bad("storyboard.addTake", format!("no storyboard beat with id {}", bid.0)))?,
            )
        } else if let Some(n) = beat_num_param {
            pr.storyboard.beats.iter().position(|b| b.number == n)
        } else {
            None
        };

        let (idx, created_beat) = if let Some(idx) = existing_idx {
            // Update label only if it was still an auto-generated placeholder.
            if let Some(ref new_label) = label_param {
                let beat = &mut pr.storyboard.beats[idx];
                let placeholder = format!("Beat {}", beat.number);
                if beat.label.is_empty() || beat.label == placeholder {
                    beat.label = new_label.clone();
                }
            }
            (idx, false)
        } else {
            let num = beat_num_param.unwrap_or_else(|| pr.storyboard.next_beat_number());
            let label = label_param.clone().unwrap_or_else(|| format!("Beat {num}"));
            let id = BeatId(pr.alloc_id());
            let pos = pr.storyboard.beats.iter().position(|b| b.number > num).unwrap_or(pr.storyboard.beats.len());
            pr.storyboard.beats.insert(pos, StoryboardBeat { id, number: num, label, takes: Vec::new() });
            (pos, true)
        };

        let beat = &mut pr.storyboard.beats[idx];
        if let Some(pos) = beat.takes.iter().position(|t| t.item == item_id) {
            // Already on this beat: refresh unseen/star state without duplicating the card.
            beat.takes[pos].unseen = unseen;
        } else {
            beat.takes.push(StoryboardTake { item: item_id, unseen, starred: false });
        }
        if starred {
            beat.set_exclusive_star(item_id, true);
        }

        Ok(json!({
            "beatId": beat.id.0,
            "number": beat.number,
            "label": beat.label,
            "item": item_id.0,
            "takeCount": beat.takes.len(),
            "createdBeat": created_beat,
            "imported": imported,
            "bin": subbin,
        }))
    })?;

    // Collapse the `file.import` + storyboard edit into one atomic undo step.
    if s.history.undo.len() > undo_before + 1 {
        let (_, earliest_project, origin, extra) = s.history.undo.remove(undo_before);
        s.history.undo.truncate(undo_before);
        s.history.undo.push(("Add Storyboard Take".to_string(), earliest_project, origin, extra));
    }

    Ok(result)
}

fn remove_take(s: &mut Session, p: &Value) -> Result<Value> {
    let idx = resolve_beat_index(&s.project, p, "storyboard.removeTake")?;
    let item = ItemId(u64_p(p, "item").ok_or_else(|| bad("storyboard.removeTake", "need `item`"))?);
    s.edit("Remove Storyboard Take", |pr, _| {
        let beat = &mut pr.storyboard.beats[idx];
        let before = beat.takes.len();
        beat.takes.retain(|t| t.item != item);
        if beat.takes.len() == before {
            return Err(bad("storyboard.removeTake", format!("item {} is not on beat #{}", item.0, beat.number)));
        }
        Ok(json!({"beatId": beat.id.0, "number": beat.number, "item": item.0, "takeCount": beat.takes.len()}))
    })
}

fn mark_seen(s: &mut Session, p: &Value) -> Result<Value> {
    let item = ItemId(u64_p(p, "item").ok_or_else(|| bad("storyboard.markSeen", "need `item`"))?);
    let seen = bool_p(p, "seen").unwrap_or(true);
    let target_idx = if u64_p(p, "beatId").is_some() || u64_p(p, "beat").is_some() || u64_p(p, "number").is_some() {
        Some(resolve_beat_index(&s.project, p, "storyboard.markSeen")?)
    } else {
        None
    };

    // Marking a take seen/unseen when opening it in Source Monitor shouldn't clutter the user's
    // editing undo stack when nothing changed, so skip edit if already in the desired state.
    let needs_change = match target_idx {
        Some(idx) => s.project.storyboard.beats[idx].takes.iter().any(|t| t.item == item && t.unseen == seen),
        None => s.project.storyboard.beats.iter().flat_map(|b| &b.takes).any(|t| t.item == item && t.unseen == seen),
    };
    if !needs_change {
        return Ok(json!({"item": item.0, "seen": seen, "changed": false}));
    }

    // Mutate without pushing an undo step for passive "seen" clicks (so Undo reverts real edits,
    // not opening a clip in Source Monitor).
    let pr = std::sync::Arc::make_mut(&mut s.project);
    let mut updated = 0usize;
    for (i, beat) in pr.storyboard.beats.iter_mut().enumerate() {
        if target_idx.is_some_and(|t| t != i) {
            continue;
        }
        for take in &mut beat.takes {
            if take.item == item {
                take.unseen = !seen;
                updated += 1;
            }
        }
    }
    s.bump();
    Ok(json!({"item": item.0, "seen": seen, "changed": updated > 0}))
}

fn star_take(s: &mut Session, p: &Value) -> Result<Value> {
    let idx = resolve_beat_index(&s.project, p, "storyboard.starTake")?;
    let item = ItemId(u64_p(p, "item").ok_or_else(|| bad("storyboard.starTake", "need `item`"))?);
    let current = s.project.storyboard.beats[idx]
        .takes
        .iter()
        .find(|t| t.item == item)
        .map(|t| t.starred)
        .ok_or_else(|| bad("storyboard.starTake", format!("item {} is not on that beat", item.0)))?;
    let next_starred = bool_p(p, "starred").unwrap_or(!current);
    s.edit(if next_starred { "Pick Storyboard Take" } else { "Clear Storyboard Pick" }, |pr, _| {
        let beat = &mut pr.storyboard.beats[idx];
        beat.set_exclusive_star(item, next_starred);
        Ok(json!({
            "beatId": beat.id.0,
            "number": beat.number,
            "item": item.0,
            "starred": next_starred,
            "starredItem": beat.starred_item().map(|i| i.0),
        }))
    })
}

/// Remove references to deleted items from `pr.storyboard` (called from `project.delete`).
pub(crate) fn prune_deleted(pr: &mut Project) {
    pr.storyboard.prune_missing_items(&pr.items);
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "storyboard.inspect",
            label: "Inspect AI Storyboard",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: |s, _| Ok(inspect(s)),
            journal: false,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.setBeat",
            label: "Set Storyboard Beat",
            menu: &[],
            shortcut: None,
            params: r#"{"beatId":id?,"beat":u32?,"number":u32?,"label":str,"insertAt":usize?}"#,
            enabled: always,
            run: set_beat,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.removeBeat",
            label: "Remove Storyboard Beat",
            menu: &[],
            shortcut: None,
            params: r#"{"beatId":id?,"beat":u32?}"#,
            enabled: always,
            run: remove_beat,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.reorderBeats",
            label: "Reorder Storyboard Beats",
            menu: &[],
            shortcut: None,
            params: r#"{"beats":[beatId]}"#,
            enabled: always,
            run: reorder_beats,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.addTake",
            label: "Add Storyboard Take",
            menu: &[],
            shortcut: None,
            params: r#"{"beat":u32?,"beatId":id?,"label":str?,"path":str?,"item":itemId?,"unseen":bool?,"starred":bool?}"#,
            enabled: always,
            run: add_take,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.removeTake",
            label: "Remove Storyboard Take",
            menu: &[],
            shortcut: None,
            params: r#"{"beat":u32?,"beatId":id?,"item":itemId}"#,
            enabled: always,
            run: remove_take,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.markSeen",
            label: "Mark Storyboard Take Seen",
            menu: &[],
            shortcut: None,
            params: r#"{"beat":u32?,"beatId":id?,"item":itemId,"seen":bool?}"#,
            enabled: always,
            run: mark_seen,
            journal: false,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.starTake",
            label: "Pick Storyboard Take",
            menu: &[],
            shortcut: None,
            params: r#"{"beat":u32?,"beatId":id?,"item":itemId,"starred":bool?}"#,
            enabled: always,
            run: star_take,
            journal: true,
            named: Default::default(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_project::BinEntry;

    fn write_tiny_png(path: &std::path::Path) {
        use image::ImageEncoder;
        let px = [255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        let mut buf = Vec::new();
        image::codecs::png::PngEncoder::new(&mut buf).write_image(&px, 2, 2, image::ExtendedColorType::Rgba8).unwrap();
        std::fs::write(path, buf).unwrap();
    }

    fn bin_items_named(root: &Bin, outer: &str, inner: &str) -> Vec<ItemId> {
        let Some(sb) = root.children.iter().find_map(|c| match c {
            BinEntry::Bin(b) if b.name == outer => Some(b),
            _ => None,
        }) else {
            return Vec::new();
        };
        let Some(sub) = sb.children.iter().find_map(|c| match c {
            BinEntry::Bin(b) if b.name == inner => Some(b),
            _ => None,
        }) else {
            return Vec::new();
        };
        sub.children
            .iter()
            .filter_map(|c| match c {
                BinEntry::Item(id) => Some(*id),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn add_take_imports_into_storyboard_images_subbin_and_enforces_single_star_per_beat() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let dir = crate::temp_dir().join(format!("fc-sb-engine-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img1 = dir.join("beat3_box_v1.png");
        let vid1 = dir.join("beat3_box_v2.mov");
        write_tiny_png(&img1);
        crate::media_test_util::make_movie(&vid1, filmcraft_media::DemoScene::Aurora, 64, 64, 12);

        // 1. Add still image to Beat 3 -> auto-creates Beat 3, imports into Storyboard / Images, unseen=true.
        let r1 = s.execute("storyboard.addTake", json!({"beat": 3, "label": "She opens the box", "path": img1.to_string_lossy()})).unwrap();
        assert_eq!(r1["createdBeat"], true);
        assert_eq!(r1["imported"], true);
        assert_eq!(r1["bin"], "Storyboard/Images");
        let item1 = ItemId(r1["item"].as_u64().unwrap());
        assert_eq!(bin_items_named(&s.project.root, STORYBOARD_BIN, IMAGES_SUBBIN), vec![item1]);

        // Re-sending the same path reuses the existing project item (no duplicate import).
        let dup = s.execute("storyboard.addTake", json!({"beat": 3, "path": img1.to_string_lossy()})).unwrap();
        assert_eq!(dup["imported"], false);
        assert_eq!(dup["item"], r1["item"]);
        assert_eq!(dup["takeCount"], 1);

        // 2. Add a video take -> goes into Storyboard / Video, appears on the right; single undo removes import + take.
        let undo_before = s.history.undo.len();
        let r2 = s.execute("storyboard.addTake", json!({"beat": 3, "path": vid1.to_string_lossy()})).unwrap();
        assert_eq!(r2["bin"], "Storyboard/Video");
        let item2 = ItemId(r2["item"].as_u64().unwrap());
        assert_eq!(bin_items_named(&s.project.root, STORYBOARD_BIN, VIDEO_SUBBIN), vec![item2]);
        assert_eq!(s.history.undo.len(), undo_before + 1, "import + storyboard attach is 1 undo step");
        assert_eq!(s.project.storyboard.beats[0].takes.iter().map(|t| t.item).collect::<Vec<_>>(), vec![item1, item2]);

        // 3. Exclusive single star per beat.
        s.execute("storyboard.starTake", json!({"beat": 3, "item": item1.0})).unwrap();
        assert_eq!(s.project.storyboard.beats[0].starred_item(), Some(item1));
        s.execute("storyboard.starTake", json!({"beat": 3, "item": item2.0})).unwrap();
        assert_eq!(s.project.storyboard.beats[0].starred_item(), Some(item2));
        assert!(!s.project.storyboard.beats[0].takes[0].starred);
        assert!(s.project.storyboard.beats[0].takes[1].starred);

        // 4. Mark seen clears the "new" dot without polluting undo.
        let undo_pre_seen = s.history.undo.len();
        s.execute("storyboard.markSeen", json!({"beat": 3, "item": item2.0})).unwrap();
        assert!(!s.project.storyboard.beats[0].takes[1].unseen);
        assert_eq!(s.history.undo.len(), undo_pre_seen);

        // 5. Removing a take or beat keeps project media items intact.
        s.execute("storyboard.removeTake", json!({"beat": 3, "item": item1.0})).unwrap();
        assert!(s.project.item(item1).is_some(), "removing take never deletes media");

        // 6. Deleting the media item in Project panel prunes it from the storyboard.
        s.execute("project.delete", json!({"items": [item2.0]})).unwrap();
        assert!(s.project.storyboard.beats[0].takes.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Engine commands for the AI Storyboard (`Window ▸ AI Storyboard`).
//!
//! Every mutation runs through registered commands so the UI, CLI, TCP control channel
//! (`docs/control-protocol.md`), `filmcraft_ctl.py`, and MCP `command_run` share one source of
//! truth. Supports multiple named storyboards per project (stored inside `Project::storyboard`)
//! and multiple keeper stars per beat. Media imported via `storyboard.addTake` are normal
//! [`ProjectItem`]s placed inside `Storyboard / Video` (video/audio) or `Storyboard / Images`
//! (stills/image sequences), so closing the panel never breaks timelines, relinking, proxies, or
//! export.

use filmcraft_media::MediaKind;
use filmcraft_project::{BeatId, Bin, BinEntry, BinId, BoardId, ItemId, MediaRef, Project, StoryboardBeat, StoryboardBoard, StoryboardTake};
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

/// Ensure `pr.storyboard.boards` is populated without double-borrowing `pr`.
fn ensure_boards_in(pr: &mut Project) {
    if pr.storyboard.boards.is_empty() {
        let id = pr.alloc_id();
        pr.storyboard.ensure_boards(|| id);
    } else if pr.storyboard.active_board.is_none_or(|id| !pr.storyboard.boards.iter().any(|b| b.id == id)) {
        pr.storyboard.active_board = pr.storyboard.boards.first().map(|b| b.id);
    }
}

/// Resolve a target board index inside `pr.storyboard.boards` after `ensure_boards`.
fn resolve_board_index_mut(pr: &mut Project, p: &Value, cmd: &str) -> Result<usize> {
    ensure_boards_in(pr);
    if let Some(bid) = u64_p(p, "boardId") {
        return pr.storyboard.boards.iter().position(|b| b.id == BoardId(bid)).ok_or_else(|| bad(cmd, format!("no storyboard board with id {bid}")));
    }
    if let Some(name) = str_p(p, "board").map(str::trim).filter(|s| !s.is_empty()) {
        return pr
            .storyboard
            .boards
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| bad(cmd, format!("no storyboard named `{name}`")));
    }
    let active = pr.storyboard.active_board_id();
    pr.storyboard
        .boards
        .iter()
        .position(|b| Some(b.id) == active)
        .or_else(|| (!pr.storyboard.boards.is_empty()).then_some(0))
        .ok_or_else(|| bad(cmd, "no storyboard boards exist"))
}

/// Resolve a beat list slice for read-only inspection (optionally filtered by `boardId`/`board`).
fn resolve_beats_for_read<'a>(pr: &'a Project, p: &Value, cmd: &str) -> Result<(Option<BoardId>, String, &'a [StoryboardBeat])> {
    if let Some(bid) = u64_p(p, "boardId") {
        if bid == 0 && pr.storyboard.boards.is_empty() {
            return Ok((None, "Storyboard 1".into(), &pr.storyboard.beats));
        }
        let board = pr.storyboard.board_by_id(BoardId(bid)).ok_or_else(|| bad(cmd, format!("no storyboard board with id {bid}")))?;
        return Ok((Some(board.id), board.name.clone(), &board.beats));
    }
    if let Some(name) = str_p(p, "board").map(str::trim).filter(|s| !s.is_empty()) {
        if pr.storyboard.boards.is_empty() && name.eq_ignore_ascii_case("Storyboard 1") {
            return Ok((None, "Storyboard 1".into(), &pr.storyboard.beats));
        }
        let board = pr.storyboard.board_by_name(name).ok_or_else(|| bad(cmd, format!("no storyboard named `{name}`")))?;
        return Ok((Some(board.id), board.name.clone(), &board.beats));
    }
    if let Some(id) = pr.storyboard.active_board_id()
        && let Some(board) = pr.storyboard.board_by_id(id)
    {
        return Ok((Some(board.id), board.name.clone(), &board.beats));
    }
    Ok((None, "Storyboard 1".into(), &pr.storyboard.beats))
}

/// Locate a beat index in a beat slice by `beatId` (preferred) or human `beat`/`number`.
fn resolve_beat_index_in(beats: &[StoryboardBeat], p: &Value, cmd: &str) -> Result<usize> {
    if let Some(bid) = u64_p(p, "beatId") {
        return beats.iter().position(|b| b.id == BeatId(bid)).ok_or_else(|| bad(cmd, format!("no storyboard beat with id {bid}")));
    }
    if let Some(num) = u64_p(p, "beat").or_else(|| u64_p(p, "number")) {
        let n = u32::try_from(num).map_err(|_| bad(cmd, "`beat` number out of range"))?;
        return beats.iter().position(|b| b.number == n).ok_or_else(|| bad(cmd, format!("no storyboard beat #{n}")));
    }
    Err(bad(cmd, "need `beat` (number) or `beatId`"))
}

fn next_board_name(pr: &Project) -> String {
    let mut n = pr.storyboard.boards.len().saturating_add(1);
    loop {
        let candidate = format!("Storyboard {n}");
        if !pr.storyboard.boards.iter().any(|b| b.name.eq_ignore_ascii_case(&candidate)) {
            return candidate;
        }
        n += 1;
    }
}

fn inspect(s: &Session, p: &Value) -> Result<Value> {
    let (active_id, active_name, beat_slice) = resolve_beats_for_read(&s.project, p, "storyboard.inspect")?;
    let beats: Vec<Value> = beat_slice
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
            let starred_items: Vec<u64> = b.starred_items().into_iter().map(|i| i.0).collect();
            json!({
                "id": b.id.0,
                "number": b.number,
                "label": b.label,
                "starredItem": b.starred_item().map(|i| i.0),
                "starredItems": starred_items,
                "takes": takes,
            })
        })
        .collect();

    let boards: Vec<Value> = if s.project.storyboard.boards.is_empty() {
        if !s.project.storyboard.beats.is_empty() {
            let unseen = s.project.storyboard.beats.iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count();
            vec![json!({
                "id": 0,
                "name": "Storyboard 1",
                "beatCount": s.project.storyboard.beats.len(),
                "unseenCount": unseen,
            })]
        } else {
            Vec::new()
        }
    } else {
        s.project
            .storyboard
            .boards
            .iter()
            .map(|b| {
                json!({
                    "id": b.id.0,
                    "name": b.name,
                    "beatCount": b.beats.len(),
                    "unseenCount": b.unseen_count(),
                })
            })
            .collect()
    };

    let unseen_count = beat_slice.iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count();
    Ok(json!({
        "activeBoardId": active_id.map(|id| id.0),
        "activeBoardName": active_name,
        "boards": boards,
        "beats": beats,
        "unseenCount": unseen_count,
        "totalUnseenCount": s.project.storyboard.total_unseen_count(),
    }))
}

fn create_board(s: &mut Session, p: &Value) -> Result<Value> {
    let raw_name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).map(str::to_string);
    s.edit("Create Storyboard", |pr, _| {
        ensure_boards_in(pr);
        let name = raw_name.unwrap_or_else(|| next_board_name(pr));
        let id = BoardId(pr.alloc_id());
        pr.storyboard.boards.push(StoryboardBoard { id, name: name.clone(), beats: Vec::new() });
        pr.storyboard.active_board = Some(id);
        Ok(json!({"boardId": id.0, "name": name}))
    })
}

fn select_board(s: &mut Session, p: &Value) -> Result<Value> {
    let target_id = if let Some(bid) = u64_p(p, "boardId") {
        if bid == 0 && s.project.storyboard.boards.is_empty() {
            return Ok(json!({"boardId": 0, "name": "Storyboard 1"}));
        }
        let Some(b) = s.project.storyboard.board_by_id(BoardId(bid)) else {
            return Err(bad("storyboard.selectBoard", format!("no storyboard board with id {bid}")));
        };
        (b.id, b.name.clone())
    } else if let Some(name) = str_p(p, "name").or_else(|| str_p(p, "board")).map(str::trim).filter(|n| !n.is_empty()) {
        if s.project.storyboard.boards.is_empty() && name.eq_ignore_ascii_case("Storyboard 1") {
            return Ok(json!({"boardId": 0, "name": "Storyboard 1"}));
        }
        let Some(b) = s.project.storyboard.board_by_name(name) else {
            return Err(bad("storyboard.selectBoard", format!("no storyboard named `{name}`")));
        };
        (b.id, b.name.clone())
    } else {
        return Err(bad("storyboard.selectBoard", "need `boardId` or `name`"));
    };

    // Passive view switch: don't pollute the user's editing undo stack.
    let pr = std::sync::Arc::make_mut(&mut s.project);
    pr.storyboard.active_board = Some(target_id.0);
    s.bump();
    Ok(json!({"boardId": target_id.0.0, "name": target_id.1}))
}

fn rename_board(s: &mut Session, p: &Value) -> Result<Value> {
    let new_name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad("storyboard.renameBoard", "need non-empty `name`"))?.to_string();
    s.edit("Rename Storyboard", |pr, _| {
        let idx = resolve_board_index_mut(pr, p, "storyboard.renameBoard")?;
        let board = &mut pr.storyboard.boards[idx];
        board.name = new_name.clone();
        Ok(json!({"boardId": board.id.0, "name": board.name}))
    })
}

fn duplicate_board(s: &mut Session, p: &Value) -> Result<Value> {
    let raw_name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).map(str::to_string);
    s.edit("Duplicate Storyboard", |pr, _| {
        let idx = resolve_board_index_mut(pr, p, "storyboard.duplicateBoard")?;
        let source = pr.storyboard.boards[idx].clone();
        let new_board_id = BoardId(pr.alloc_id());
        let name = raw_name.unwrap_or_else(|| format!("{} Copy", source.name));
        let beats = source
            .beats
            .into_iter()
            .map(|b| StoryboardBeat { id: BeatId(pr.alloc_id()), number: b.number, label: b.label, takes: b.takes })
            .collect();
        pr.storyboard.boards.insert(idx + 1, StoryboardBoard { id: new_board_id, name: name.clone(), beats });
        pr.storyboard.active_board = Some(new_board_id);
        Ok(json!({"boardId": new_board_id.0, "name": name}))
    })
}

fn delete_board(s: &mut Session, p: &Value) -> Result<Value> {
    let board_id = u64_p(p, "boardId").map(BoardId).ok_or_else(|| bad("storyboard.deleteBoard", "need `boardId`"))?;
    s.edit("Delete Storyboard", |pr, _| {
        ensure_boards_in(pr);
        let Some(pos) = pr.storyboard.boards.iter().position(|b| b.id == board_id) else {
            return Err(bad("storyboard.deleteBoard", format!("no storyboard board with id {}", board_id.0)));
        };
        let removed = pr.storyboard.boards.remove(pos);
        if pr.storyboard.boards.is_empty() {
            let fresh_id = BoardId(pr.alloc_id());
            pr.storyboard.boards.push(StoryboardBoard { id: fresh_id, name: "Storyboard 1".into(), beats: Vec::new() });
            pr.storyboard.active_board = Some(fresh_id);
        } else if pr.storyboard.active_board == Some(removed.id) {
            let next_idx = pos.min(pr.storyboard.boards.len() - 1);
            pr.storyboard.active_board = Some(pr.storyboard.boards[next_idx].id);
        }
        Ok(json!({
            "deletedBoardId": removed.id.0,
            "activeBoardId": pr.storyboard.active_board.map(|id| id.0),
        }))
    })
}

fn move_beat(s: &mut Session, p: &Value) -> Result<Value> {
    let beat_id = u64_p(p, "beatId").map(BeatId).ok_or_else(|| bad("storyboard.moveBeat", "need `beatId`"))?;
    let target_id = u64_p(p, "targetBoardId").map(BoardId).ok_or_else(|| bad("storyboard.moveBeat", "need `targetBoardId`"))?;
    let copy = bool_p(p, "copy").unwrap_or(false);
    s.edit(if copy { "Copy Storyboard Beat" } else { "Move Storyboard Beat" }, |pr, _| {
        ensure_boards_in(pr);
        let Some(target_idx) = pr.storyboard.boards.iter().position(|b| b.id == target_id) else {
            return Err(bad("storyboard.moveBeat", format!("no target storyboard board with id {}", target_id.0)));
        };
        let Some(src_idx) = pr.storyboard.boards.iter().position(|b| b.beats.iter().any(|bt| bt.id == beat_id)) else {
            return Err(bad("storyboard.moveBeat", format!("no storyboard beat with id {}", beat_id.0)));
        };
        if src_idx == target_idx && !copy {
            return Ok(json!({"beatId": beat_id.0, "targetBoardId": target_id.0, "moved": false}));
        }
        let Some(pos) = pr.storyboard.boards[src_idx].beats.iter().position(|bt| bt.id == beat_id) else {
            return Err(bad("storyboard.moveBeat", format!("no storyboard beat with id {}", beat_id.0)));
        };
        let mut beat = if copy {
            let orig = pr.storyboard.boards[src_idx].beats[pos].clone();
            StoryboardBeat { id: BeatId(pr.alloc_id()), number: orig.number, label: orig.label, takes: orig.takes }
        } else {
            pr.storyboard.boards[src_idx].beats.remove(pos)
        };
        if pr.storyboard.boards[target_idx].beats.iter().any(|bt| bt.number == beat.number) {
            beat.number = pr.storyboard.boards[target_idx].next_beat_number();
        }
        let out_id = beat.id;
        let out_num = beat.number;
        pr.storyboard.boards[target_idx].beats.push(beat);
        Ok(json!({
            "beatId": out_id.0,
            "number": out_num,
            "targetBoardId": target_id.0,
            "copy": copy,
            "moved": true,
        }))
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
        let board_idx = resolve_board_index_mut(pr, p, "storyboard.setBeat")?;
        let new_beat_id = BeatId(pr.alloc_id());
        let board = &mut pr.storyboard.boards[board_idx];
        let existing_idx = if let Some(bid) = beat_id {
            Some(
                board
                    .beats
                    .iter()
                    .position(|b| b.id == bid)
                    .ok_or_else(|| bad("storyboard.setBeat", format!("no storyboard beat with id {}", bid.0)))?,
            )
        } else if let Some(n) = number {
            board.beats.iter().position(|b| b.number == n)
        } else {
            None
        };

        if let Some(idx) = existing_idx {
            let beat = &mut board.beats[idx];
            if let Some(n) = number {
                beat.number = n;
            }
            if let Some(l) = label {
                beat.label = l.to_string();
            }
            return Ok(json!({"beatId": beat.id.0, "number": beat.number, "label": beat.label, "created": false}));
        }

        let num = number.unwrap_or_else(|| board.next_beat_number());
        let text = label.filter(|l| !l.is_empty()).map(str::to_string).unwrap_or_else(|| format!("Beat {num}"));
        let beat = StoryboardBeat { id: new_beat_id, number: num, label: text.clone(), takes: Vec::new() };
        let pos = match insert_at {
            Some(at) => at.min(board.beats.len()),
            None => board.beats.iter().position(|b| b.number > num).unwrap_or(board.beats.len()),
        };
        board.beats.insert(pos, beat);
        Ok(json!({"beatId": new_beat_id.0, "number": num, "label": text, "created": true}))
    })
}

fn remove_beat(s: &mut Session, p: &Value) -> Result<Value> {
    s.edit("Remove Storyboard Beat", |pr, _| {
        let board_idx = resolve_board_index_mut(pr, p, "storyboard.removeBeat")?;
        let idx = resolve_beat_index_in(&pr.storyboard.boards[board_idx].beats, p, "storyboard.removeBeat")?;
        let removed = pr.storyboard.boards[board_idx].beats.remove(idx);
        Ok(json!({"beatId": removed.id.0, "number": removed.number}))
    })
}

fn reorder_beats(s: &mut Session, p: &Value) -> Result<Value> {
    let arr = p.get("beats").and_then(Value::as_array).ok_or_else(|| bad("storyboard.reorderBeats", "need `beats` array of beat ids"))?;
    let order: Vec<BeatId> = arr
        .iter()
        .map(|v| v.as_u64().map(BeatId).ok_or_else(|| bad("storyboard.reorderBeats", "`beats` must contain integer beat ids")))
        .collect::<Result<_>>()?;
    s.edit("Reorder Storyboard Beats", |pr, _| {
        let board_idx = resolve_board_index_mut(pr, p, "storyboard.reorderBeats")?;
        let board = &mut pr.storyboard.boards[board_idx];
        if order.len() != board.beats.len() {
            return Err(bad("storyboard.reorderBeats", "`beats` must list every beat exactly once"));
        }
        let mut remaining = std::mem::take(&mut board.beats);
        let mut next = Vec::with_capacity(order.len());
        for id in &order {
            let pos =
                remaining.iter().position(|b| b.id == *id).ok_or_else(|| bad("storyboard.reorderBeats", format!("unknown or duplicate beat id {}", id.0)))?;
            next.push(remaining.remove(pos));
        }
        board.beats = next;
        Ok(json!({"beats": board.beats.iter().map(|b| b.id.0).collect::<Vec<_>>()}))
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

        let board_idx = resolve_board_index_mut(pr, p, "storyboard.addTake")?;
        let new_beat_id = BeatId(pr.alloc_id());
        let board = &mut pr.storyboard.boards[board_idx];

        let existing_idx = if let Some(bid) = beat_id_param {
            Some(
                board
                    .beats
                    .iter()
                    .position(|b| b.id == bid)
                    .ok_or_else(|| bad("storyboard.addTake", format!("no storyboard beat with id {}", bid.0)))?,
            )
        } else if let Some(n) = beat_num_param {
            board.beats.iter().position(|b| b.number == n)
        } else {
            None
        };

        let (idx, created_beat) = if let Some(idx) = existing_idx {
            // Update label only if it was still an auto-generated placeholder.
            if let Some(ref new_label) = label_param {
                let beat = &mut board.beats[idx];
                let placeholder = format!("Beat {}", beat.number);
                if beat.label.is_empty() || beat.label == placeholder {
                    beat.label = new_label.clone();
                }
            }
            (idx, false)
        } else {
            let num = beat_num_param.unwrap_or_else(|| board.next_beat_number());
            let label = label_param.clone().unwrap_or_else(|| format!("Beat {num}"));
            let pos = board.beats.iter().position(|b| b.number > num).unwrap_or(board.beats.len());
            board.beats.insert(pos, StoryboardBeat { id: new_beat_id, number: num, label, takes: Vec::new() });
            (pos, true)
        };

        let beat = &mut board.beats[idx];
        if let Some(pos) = beat.takes.iter().position(|t| t.item == item_id) {
            // Already on this beat: refresh unseen state without duplicating the card.
            beat.takes[pos].unseen = unseen;
        } else {
            beat.takes.push(StoryboardTake { item: item_id, unseen, starred: false });
        }
        if starred {
            beat.set_star(item_id, true);
        }

        Ok(json!({
            "boardId": board.id.0,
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
        let (_, earliest_project, origin) = s.history.undo.remove(undo_before);
        s.history.undo.truncate(undo_before);
        s.history.undo.push(("Add Storyboard Take".to_string(), earliest_project, origin));
    }

    Ok(result)
}

fn remove_take(s: &mut Session, p: &Value) -> Result<Value> {
    let item = ItemId(u64_p(p, "item").ok_or_else(|| bad("storyboard.removeTake", "need `item`"))?);
    s.edit("Remove Storyboard Take", |pr, _| {
        let board_idx = resolve_board_index_mut(pr, p, "storyboard.removeTake")?;
        let idx = resolve_beat_index_in(&pr.storyboard.boards[board_idx].beats, p, "storyboard.removeTake")?;
        let beat = &mut pr.storyboard.boards[board_idx].beats[idx];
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
    let (_, _, beat_slice) = resolve_beats_for_read(&s.project, p, "storyboard.markSeen")?;
    let target_idx = if u64_p(p, "beatId").is_some() || u64_p(p, "beat").is_some() || u64_p(p, "number").is_some() {
        Some(resolve_beat_index_in(beat_slice, p, "storyboard.markSeen")?)
    } else {
        None
    };

    // Marking a take seen/unseen when opening it in Source Monitor shouldn't clutter the user's
    // editing undo stack when nothing changed, so skip edit if already in the desired state.
    let needs_change = match target_idx {
        Some(idx) => beat_slice[idx].takes.iter().any(|t| t.item == item && t.unseen == seen),
        None => beat_slice.iter().flat_map(|b| &b.takes).any(|t| t.item == item && t.unseen == seen),
    };
    if !needs_change {
        return Ok(json!({"item": item.0, "seen": seen, "changed": false}));
    }

    // Mutate without pushing an undo step for passive "seen" clicks (so Undo reverts real edits,
    // not opening a clip in Source Monitor).
    let pr = std::sync::Arc::make_mut(&mut s.project);
    let mut updated = 0usize;
    let beats_mut = if let Some(bid) = u64_p(p, "boardId")
        && let Some(board) = pr.storyboard.board_by_id_mut(BoardId(bid))
    {
        &mut board.beats
    } else if let Some(name) = str_p(p, "board").map(str::trim).filter(|s| !s.is_empty())
        && let Some(pos) = pr.storyboard.boards.iter().position(|b| b.name.eq_ignore_ascii_case(name))
    {
        &mut pr.storyboard.boards[pos].beats
    } else {
        pr.storyboard.active_beats_mut()
    };
    for (i, beat) in beats_mut.iter_mut().enumerate() {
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
    let item = ItemId(u64_p(p, "item").ok_or_else(|| bad("storyboard.starTake", "need `item`"))?);
    let explicit_starred = bool_p(p, "starred");
    let (_, _, beat_slice) = resolve_beats_for_read(&s.project, p, "storyboard.starTake")?;
    let pre_idx = resolve_beat_index_in(beat_slice, p, "storyboard.starTake")?;
    let current = beat_slice[pre_idx]
        .takes
        .iter()
        .find(|t| t.item == item)
        .map(|t| t.starred)
        .ok_or_else(|| bad("storyboard.starTake", format!("item {} is not on that beat", item.0)))?;
    let next_starred = explicit_starred.unwrap_or(!current);
    s.edit(if next_starred { "Pick Storyboard Take" } else { "Clear Storyboard Pick" }, |pr, _| {
        let board_idx = resolve_board_index_mut(pr, p, "storyboard.starTake")?;
        let idx = resolve_beat_index_in(&pr.storyboard.boards[board_idx].beats, p, "storyboard.starTake")?;
        let beat = &mut pr.storyboard.boards[board_idx].beats[idx];
        beat.set_star(item, next_starred);
        let starred_items: Vec<u64> = beat.starred_items().into_iter().map(|i| i.0).collect();
        Ok(json!({
            "beatId": beat.id.0,
            "number": beat.number,
            "item": item.0,
            "starred": next_starred,
            "starredItem": beat.starred_item().map(|i| i.0),
            "starredItems": starred_items,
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
            params: r#"{"boardId":id?,"board":str?}"#,
            enabled: always,
            run: |s, p| inspect(s, p),
            journal: false,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.createBoard",
            label: "Create Storyboard",
            menu: &[],
            shortcut: None,
            params: r#"{"name":str?}"#,
            enabled: always,
            run: create_board,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.selectBoard",
            label: "Select Storyboard",
            menu: &[],
            shortcut: None,
            params: r#"{"boardId":id?,"name":str?}"#,
            enabled: always,
            run: select_board,
            journal: false,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.renameBoard",
            label: "Rename Storyboard",
            menu: &[],
            shortcut: None,
            params: r#"{"boardId":id?,"name":str}"#,
            enabled: always,
            run: rename_board,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.duplicateBoard",
            label: "Duplicate Storyboard",
            menu: &[],
            shortcut: None,
            params: r#"{"boardId":id?,"name":str?}"#,
            enabled: always,
            run: duplicate_board,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.deleteBoard",
            label: "Delete Storyboard",
            menu: &[],
            shortcut: None,
            params: r#"{"boardId":id}"#,
            enabled: always,
            run: delete_board,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.moveBeat",
            label: "Move Storyboard Beat",
            menu: &[],
            shortcut: None,
            params: r#"{"beatId":id,"targetBoardId":id,"copy":bool?}"#,
            enabled: always,
            run: move_beat,
            journal: true,
            named: Default::default(),
        },
        CommandSpec {
            id: "storyboard.setBeat",
            label: "Set Storyboard Beat",
            menu: &[],
            shortcut: None,
            params: r#"{"boardId":id?,"board":str?,"beatId":id?,"beat":u32?,"number":u32?,"label":str,"insertAt":usize?}"#,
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
            params: r#"{"boardId":id?,"board":str?,"beatId":id?,"beat":u32?}"#,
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
            params: r#"{"boardId":id?,"board":str?,"beats":[beatId]}"#,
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
            params: r#"{"boardId":id?,"board":str?,"beat":u32?,"beatId":id?,"label":str?,"path":str?,"item":itemId?,"unseen":bool?,"starred":bool?}"#,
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
            params: r#"{"boardId":id?,"board":str?,"beat":u32?,"beatId":id?,"item":itemId}"#,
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
            params: r#"{"boardId":id?,"board":str?,"beat":u32?,"beatId":id?,"item":itemId,"seen":bool?}"#,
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
            params: r#"{"boardId":id?,"board":str?,"beat":u32?,"beatId":id?,"item":itemId,"starred":bool?}"#,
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
    fn add_take_imports_into_storyboard_images_subbin_and_allows_multiple_stars_per_beat() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let dir = crate::temp_dir().join(format!("fc-sb-engine-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img1 = dir.join("beat3_box_v1.png");
        let vid1 = dir.join("beat3_box_v2.mov");
        write_tiny_png(&img1);
        crate::media_test_util::make_movie(&vid1, filmcraft_media::DemoScene::Aurora, 64, 64, 12);

        // 1. Add still image to Beat 3 -> auto-creates board + Beat 3, imports into Storyboard / Images, unseen=true.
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
        assert_eq!(s.project.storyboard.active_beats()[0].takes.iter().map(|t| t.item).collect::<Vec<_>>(), vec![item1, item2]);

        // 3. Multiple keeper stars allowed per beat.
        s.execute("storyboard.starTake", json!({"beat": 3, "item": item1.0})).unwrap();
        assert_eq!(s.project.storyboard.active_beats()[0].starred_items(), vec![item1]);
        let sr = s.execute("storyboard.starTake", json!({"beat": 3, "item": item2.0})).unwrap();
        assert_eq!(sr["starredItems"], json!([item1.0, item2.0]));
        assert_eq!(s.project.storyboard.active_beats()[0].starred_items(), vec![item1, item2]);
        assert!(s.project.storyboard.active_beats()[0].takes[0].starred);
        assert!(s.project.storyboard.active_beats()[0].takes[1].starred);

        // Toggle item1 off leaves item2 picked.
        s.execute("storyboard.starTake", json!({"beat": 3, "item": item1.0})).unwrap();
        assert_eq!(s.project.storyboard.active_beats()[0].starred_items(), vec![item2]);

        // 4. Mark seen clears the "new" dot without polluting undo.
        let undo_pre_seen = s.history.undo.len();
        s.execute("storyboard.markSeen", json!({"beat": 3, "item": item2.0})).unwrap();
        assert!(!s.project.storyboard.active_beats()[0].takes[1].unseen);
        assert_eq!(s.history.undo.len(), undo_pre_seen);

        // 5. Removing a take or beat keeps project media items intact.
        s.execute("storyboard.removeTake", json!({"beat": 3, "item": item1.0})).unwrap();
        assert!(s.project.item(item1).is_some(), "removing take never deletes media");

        // 6. Deleting the media item in Project panel prunes it from the storyboard.
        s.execute("project.delete", json!({"items": [item2.0]})).unwrap();
        assert!(s.project.storyboard.active_beats()[0].takes.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_board_lifecycle_and_legacy_migration() {
        let mut s = Session::default();
        // Simulate legacy single-board project with 1 beat before creating a second board.
        let pr = std::sync::Arc::make_mut(&mut s.project);
        let bid = BeatId(pr.alloc_id());
        pr.storyboard.beats.push(StoryboardBeat { id: bid, number: 1, label: "Yule opening".into(), takes: vec![] });

        // Inspect shows virtual single board before migration.
        let pre = s.execute("storyboard.inspect", json!({})).unwrap();
        assert_eq!(pre["boards"].as_array().unwrap().len(), 1);
        assert_eq!(pre["beats"][0]["label"], "Yule opening");

        // Create second board -> migrates legacy beat into Storyboard 1 and switches active board.
        let c = s.execute("storyboard.createBoard", json!({"name": "Cat Video"})).unwrap();
        let cat_id = c["boardId"].as_u64().unwrap();
        assert_eq!(s.project.storyboard.boards.len(), 2);
        assert_eq!(s.project.storyboard.boards[0].beats[0].label, "Yule opening");
        assert_eq!(s.project.storyboard.active_board, Some(BoardId(cat_id)));

        // Rename first board.
        let yule_id = s.project.storyboard.boards[0].id.0;
        s.execute("storyboard.renameBoard", json!({"boardId": yule_id, "name": "Yule Reel"})).unwrap();
        assert_eq!(s.project.storyboard.boards[0].name, "Yule Reel");

        // Add beat on Cat Video, duplicate board, move beat between boards, delete duplicate.
        let b_cat = s.execute("storyboard.setBeat", json!({"label": "Cat knocks mug"})).unwrap();
        let b_cat_id = b_cat["beatId"].as_u64().unwrap();
        let dup = s.execute("storyboard.duplicateBoard", json!({"boardId": cat_id, "name": "Cat Alt"})).unwrap();
        let dup_id = dup["boardId"].as_u64().unwrap();
        assert_eq!(s.project.storyboard.board_by_id(BoardId(dup_id)).unwrap().beats.len(), 1);

        // Move beat from Cat Video to Yule Reel.
        s.execute("storyboard.moveBeat", json!({"beatId": b_cat_id, "targetBoardId": yule_id})).unwrap();
        assert!(s.project.storyboard.board_by_id(BoardId(cat_id)).unwrap().beats.is_empty());
        assert_eq!(s.project.storyboard.board_by_id(BoardId(yule_id)).unwrap().beats.len(), 2);

        // Select Yule Reel without adding undo step.
        let u = s.history.undo.len();
        s.execute("storyboard.selectBoard", json!({"boardId": yule_id})).unwrap();
        assert_eq!(s.history.undo.len(), u);
        assert_eq!(s.project.storyboard.active_board, Some(BoardId(yule_id)));

        // Delete Cat Alt board -> active remains Yule Reel.
        s.execute("storyboard.deleteBoard", json!({"boardId": dup_id})).unwrap();
        assert_eq!(s.project.storyboard.boards.len(), 2);
        assert_eq!(s.project.storyboard.active_board, Some(BoardId(yule_id)));
    }
}

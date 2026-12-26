//! AI Storyboard document model: one or more named storyboards, each holding an ordered list of
//! story beats with a horizontal strip of generated image/video takes (newest on the right), an
//! unseen "new" indicator, and multiple optional starred keeper picks per beat. Underlying takes
//! are ordinary [`ProjectItem`]s, so closing the panel never breaks timelines, relinking, proxies,
//! or export.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{BeatId, ItemId, ProjectItem};

/// Stable identifier for a storyboard board inside [`Storyboard::boards`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BoardId(pub u64);

/// One take (image or video clip) attached to a storyboard beat.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryboardTake {
    pub item: ItemId,
    /// True until the user opens the take in the Source Monitor (or marks it seen).
    #[serde(default)]
    pub unseen: bool,
    /// True when this take is picked/starred as a keeper (multiple picks allowed per beat).
    #[serde(default)]
    pub starred: bool,
}

/// One row of the AI Storyboard: a beat number, a short label, and its takes in order (newest right).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryboardBeat {
    pub id: BeatId,
    pub number: u32,
    pub label: String,
    #[serde(default)]
    pub takes: Vec<StoryboardTake>,
}

impl StoryboardBeat {
    /// Set or clear the starred/keeper state for a single take in this beat. Multiple takes may
    /// be starred in the same beat. Returns `true` if `item` was found in this beat.
    pub fn set_star(&mut self, item: ItemId, starred: bool) -> bool {
        if let Some(take) = self.takes.iter_mut().find(|t| t.item == item) {
            take.starred = starred;
            true
        } else {
            false
        }
    }

    /// Set or clear an exclusive starred pick (legacy helper). When `starred` is `true`, any
    /// previously starred take in this beat is unstarred.
    pub fn set_exclusive_star(&mut self, item: ItemId, starred: bool) -> bool {
        if !self.takes.iter().any(|t| t.item == item) {
            return false;
        }
        for take in &mut self.takes {
            if take.item == item {
                take.starred = starred;
            } else if starred {
                take.starred = false;
            }
        }
        true
    }

    /// Return the first starred pick for this beat, if any.
    pub fn starred_item(&self) -> Option<ItemId> {
        self.takes.iter().find(|t| t.starred).map(|t| t.item)
    }

    /// Return all starred keeper picks for this beat, in order.
    pub fn starred_items(&self) -> Vec<ItemId> {
        self.takes.iter().filter(|t| t.starred).map(|t| t.item).collect()
    }

    /// Number of starred keeper picks in this beat.
    pub fn starred_count(&self) -> usize {
        self.takes.iter().filter(|t| t.starred).count()
    }
}

/// A named storyboard holding its own ordered list of beats (e.g. one board per reel).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryboardBoard {
    pub id: BoardId,
    pub name: String,
    #[serde(default)]
    pub beats: Vec<StoryboardBeat>,
}

impl StoryboardBoard {
    /// Total unseen ("new") takes across this board's beats.
    pub fn unseen_count(&self) -> usize {
        self.beats.iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count()
    }

    /// Next unused beat number on this board.
    pub fn next_beat_number(&self) -> u32 {
        self.beats.iter().map(|b| b.number).max().unwrap_or(0).saturating_add(1)
    }
}

/// The project's AI Storyboard container persisted in `.fcproj` (format 19 compatible).
///
/// Legacy single-board files store beats directly in `beats`. Multi-board projects store named
/// boards in `boards` with `active_board` pointing to the selected board.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Storyboard {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beats: Vec<StoryboardBeat>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boards: Vec<StoryboardBoard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_board: Option<BoardId>,
}

impl Storyboard {
    pub fn is_empty(&self) -> bool {
        self.beats.is_empty() && self.boards.is_empty()
    }

    /// Migrate a legacy single-board project (or empty storyboard) into `self.boards` on first
    /// mutation, preserving all existing beats and their ids/order.
    pub fn ensure_boards(&mut self, mut alloc_id: impl FnMut() -> u64) {
        if self.boards.is_empty() {
            let id = BoardId(alloc_id());
            let beats = std::mem::take(&mut self.beats);
            self.boards.push(StoryboardBoard { id, name: "Storyboard 1".into(), beats });
            self.active_board = Some(id);
        } else if self.active_board.is_none_or(|id| !self.boards.iter().any(|b| b.id == id)) {
            self.active_board = self.boards.first().map(|b| b.id);
        }
    }

    /// Currently active board id when using multi-board storage.
    pub fn active_board_id(&self) -> Option<BoardId> {
        if let Some(id) = self.active_board
            && self.boards.iter().any(|b| b.id == id)
        {
            return Some(id);
        }
        self.boards.first().map(|b| b.id)
    }

    pub fn board_by_id(&self, id: BoardId) -> Option<&StoryboardBoard> {
        self.boards.iter().find(|b| b.id == id)
    }

    pub fn board_by_id_mut(&mut self, id: BoardId) -> Option<&mut StoryboardBoard> {
        self.boards.iter_mut().find(|b| b.id == id)
    }

    pub fn board_by_name(&self, name: &str) -> Option<&StoryboardBoard> {
        self.boards.iter().find(|b| b.name.eq_ignore_ascii_case(name))
    }

    /// Active board's beats (falls back to legacy `self.beats` before migration).
    pub fn active_beats(&self) -> &[StoryboardBeat] {
        if let Some(id) = self.active_board_id()
            && let Some(board) = self.board_by_id(id)
        {
            return &board.beats;
        }
        &self.beats
    }

    /// Mutable active board's beats (falls back to legacy `self.beats` before migration).
    pub fn active_beats_mut(&mut self) -> &mut Vec<StoryboardBeat> {
        if let Some(id) = self.active_board_id()
            && let Some(pos) = self.boards.iter().position(|b| b.id == id)
        {
            return &mut self.boards[pos].beats;
        }
        &mut self.beats
    }

    pub fn find_beat(&self, id: BeatId) -> Option<&StoryboardBeat> {
        self.active_beats().iter().find(|b| b.id == id)
    }

    pub fn find_beat_mut(&mut self, id: BeatId) -> Option<&mut StoryboardBeat> {
        self.active_beats_mut().iter_mut().find(|b| b.id == id)
    }

    pub fn find_by_number(&self, number: u32) -> Option<&StoryboardBeat> {
        self.active_beats().iter().find(|b| b.number == number)
    }

    pub fn find_by_number_mut(&mut self, number: u32) -> Option<&mut StoryboardBeat> {
        self.active_beats_mut().iter_mut().find(|b| b.number == number)
    }

    /// Next unused beat number (one past the highest existing beat number, or `1` when empty).
    pub fn next_beat_number(&self) -> u32 {
        self.active_beats().iter().map(|b| b.number).max().unwrap_or(0).saturating_add(1)
    }

    /// Total unseen ("new") takes across the active board.
    pub fn unseen_count(&self) -> usize {
        self.active_beats().iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count()
    }

    /// Total unseen ("new") takes across all boards (and legacy beats if unmigrated).
    pub fn total_unseen_count(&self) -> usize {
        let legacy = self.beats.iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count();
        let multi: usize = self.boards.iter().map(StoryboardBoard::unseen_count).sum();
        legacy + multi
    }

    /// Drop references to project items that have been deleted from `items` across all boards.
    pub fn prune_missing_items(&mut self, items: &BTreeMap<ItemId, ProjectItem>) {
        for beat in &mut self.beats {
            beat.takes.retain(|t| items.contains_key(&t.item));
        }
        for board in &mut self.boards {
            for beat in &mut board.beats {
                beat.takes.retain(|t| items.contains_key(&t.item));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_star_allows_multiple_picks_per_beat() {
        let mut beat = StoryboardBeat {
            id: BeatId(1),
            number: 1,
            label: "Opening".into(),
            takes: vec![
                StoryboardTake { item: ItemId(10), unseen: true, starred: false },
                StoryboardTake { item: ItemId(11), unseen: true, starred: false },
                StoryboardTake { item: ItemId(12), unseen: false, starred: false },
            ],
        };
        assert!(beat.set_star(ItemId(10), true));
        assert!(beat.set_star(ItemId(11), true));
        assert_eq!(beat.starred_items(), vec![ItemId(10), ItemId(11)]);
        assert_eq!(beat.starred_count(), 2);
        assert_eq!(beat.starred_item(), Some(ItemId(10)));
        assert!(beat.set_star(ItemId(10), false));
        assert_eq!(beat.starred_items(), vec![ItemId(11)]);
        assert_eq!(beat.starred_count(), 1);
        assert!(!beat.set_star(ItemId(999), true));
    }

    #[test]
    fn exclusive_star_keeps_at_most_one_pick_per_beat() {
        let mut beat = StoryboardBeat {
            id: BeatId(1),
            number: 1,
            label: "Opening".into(),
            takes: vec![StoryboardTake { item: ItemId(10), unseen: true, starred: false }, StoryboardTake { item: ItemId(11), unseen: true, starred: false }],
        };
        assert!(beat.set_exclusive_star(ItemId(10), true));
        assert_eq!(beat.starred_item(), Some(ItemId(10)));
        assert!(beat.set_exclusive_star(ItemId(11), true));
        assert_eq!(beat.starred_item(), Some(ItemId(11)));
        assert!(!beat.takes[0].starred);
        assert!(beat.takes[1].starred);
        assert!(beat.set_exclusive_star(ItemId(11), false));
        assert_eq!(beat.starred_item(), None);
        assert!(!beat.set_exclusive_star(ItemId(999), true));
    }

    #[test]
    fn ensure_boards_migrates_legacy_beats_and_prunes_across_boards() {
        let mut sb = Storyboard {
            beats: vec![StoryboardBeat {
                id: BeatId(5),
                number: 1,
                label: "Yule hook".into(),
                takes: vec![
                    StoryboardTake { item: ItemId(10), unseen: true, starred: true },
                    StoryboardTake { item: ItemId(11), unseen: false, starred: false },
                ],
            }],
            boards: Vec::new(),
            active_board: None,
        };
        let mut next = 100;
        sb.ensure_boards(|| {
            let id = next;
            next += 1;
            id
        });
        assert!(sb.beats.is_empty());
        assert_eq!(sb.boards.len(), 1);
        assert_eq!(sb.boards[0].name, "Storyboard 1");
        assert_eq!(sb.active_board, Some(BoardId(100)));
        assert_eq!(sb.active_beats().len(), 1);
        assert_eq!(sb.active_beats()[0].id, BeatId(5));

        sb.boards.push(StoryboardBoard {
            id: BoardId(101),
            name: "Cat Video".into(),
            beats: vec![StoryboardBeat {
                id: BeatId(6),
                number: 1,
                label: "Mug knock".into(),
                takes: vec![StoryboardTake { item: ItemId(11), unseen: true, starred: false }],
            }],
        });
        assert_eq!(sb.total_unseen_count(), 2);

        let keep: BTreeMap<ItemId, ProjectItem> = BTreeMap::new();
        sb.prune_missing_items(&keep);
        assert!(sb.boards[0].beats[0].takes.is_empty());
        assert!(sb.boards[1].beats[0].takes.is_empty());
    }
}

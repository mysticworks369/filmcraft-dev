//! AI Storyboard document model: an ordered list of story beats, each holding a horizontal strip
//! of generated image/video takes (newest on the right), an unseen "new" indicator, and a single
//! optional starred pick per beat. Underlying takes are ordinary [`ProjectItem`]s, so closing the
//! panel never breaks timelines, relinking, proxies, or export.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{BeatId, ItemId, ProjectItem};

/// One take (image or video clip) attached to a storyboard beat.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoryboardTake {
    pub item: ItemId,
    /// True until the user opens the take in the Source Monitor (or marks it seen).
    #[serde(default)]
    pub unseen: bool,
    /// True when this take is the beat's chosen pick (at most one per beat).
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
    /// Set or clear the beat's single starred pick. When `starred` is `true`, any previously
    /// starred take in this beat is unstarred so each beat has at most one pick. Returns `true`
    /// if `item` was found in this beat.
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

    /// Return the currently starred pick for this beat, if any.
    pub fn starred_item(&self) -> Option<ItemId> {
        self.takes.iter().find(|t| t.starred).map(|t| t.item)
    }
}

/// The project's AI Storyboard: ordered story beats persisted with the `.fcproj` file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Storyboard {
    #[serde(default)]
    pub beats: Vec<StoryboardBeat>,
}

impl Storyboard {
    pub fn is_empty(&self) -> bool {
        self.beats.is_empty()
    }

    pub fn find_beat(&self, id: BeatId) -> Option<&StoryboardBeat> {
        self.beats.iter().find(|b| b.id == id)
    }

    pub fn find_beat_mut(&mut self, id: BeatId) -> Option<&mut StoryboardBeat> {
        self.beats.iter_mut().find(|b| b.id == id)
    }

    pub fn find_by_number(&self, number: u32) -> Option<&StoryboardBeat> {
        self.beats.iter().find(|b| b.number == number)
    }

    pub fn find_by_number_mut(&mut self, number: u32) -> Option<&mut StoryboardBeat> {
        self.beats.iter_mut().find(|b| b.number == number)
    }

    /// Next unused beat number (one past the highest existing beat number, or `1` when empty).
    pub fn next_beat_number(&self) -> u32 {
        self.beats.iter().map(|b| b.number).max().unwrap_or(0).saturating_add(1)
    }

    /// Total unseen ("new") takes across all beats.
    pub fn unseen_count(&self) -> usize {
        self.beats.iter().flat_map(|b| &b.takes).filter(|t| t.unseen).count()
    }

    /// Drop references to project items that have been deleted from `items`.
    pub fn prune_missing_items(&mut self, items: &BTreeMap<ItemId, ProjectItem>) {
        for beat in &mut self.beats {
            beat.takes.retain(|t| items.contains_key(&t.item));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

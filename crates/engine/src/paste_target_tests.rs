//! Task 7 acceptance tests: paste at the playhead onto targeted tracks, preserving relative track
//! spacing, links, internal transitions, all-target/no-target policies, cross-sequence paste &
//! insert, lock/limit validation with zero mutation on refusal, and atomic undo of added tracks.

use filmcraft_project::{ClipId, ItemId};
use serde_json::json;

use crate::Session;

fn setup() -> (Session, ItemId, ItemId) {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    let media = s.project.items.values().find(|i| i.has_video() && i.has_audio() && i.as_media().is_some()).unwrap().id;
    s.execute("file.newSequence", json!({"name": "PasteTarget", "video": 3, "audio": 3})).unwrap();
    let seq = s.state.active_sequence.unwrap();
    (s, media, seq)
}

fn target_only(s: &mut Session, tracks: &[&str]) {
    let q = s.active_sequence().unwrap();
    let pairs: Vec<(u64, String)> = q
        .video_tracks
        .iter()
        .enumerate()
        .map(|(i, t)| (t.id.0, format!("V{}", i + 1)))
        .chain(q.audio_tracks.iter().enumerate().map(|(i, t)| (t.id.0, format!("A{}", i + 1))))
        .collect();
    for (tid, name) in pairs {
        let on = tracks.contains(&name.as_str());
        s.execute("timeline.setTargeting", json!({"track": tid, "targeted": on})).unwrap();
    }
}

#[test]
fn copy_paste_uses_the_lowest_targeted_track_and_respects_locks() {
    let (mut s, media, seq_a) = setup();
    let rate = s.sequence_rate();
    let f = |n: i64| rate.tick_of(n);

    // Place 2 adjacent linked clips on V1/A1 with an internal transition, plus 1 staggered clip on V2.
    s.execute("timeline.place", json!({"item": media.0, "frame": 0, "sourceIn": f(24).0, "duration": f(24).0})).unwrap();
    s.execute("timeline.place", json!({"item": media.0, "frame": 24, "sourceIn": f(48).0, "duration": f(24).0})).unwrap();
    s.execute("timeline.place", json!({"item": media.0, "track": "V2", "frame": 12, "sourceIn": f(10).0, "duration": f(20).0})).unwrap();
    let (v1_a, v1_b, v2_c) = {
        let q = s.active_sequence().unwrap();
        (q.video_tracks[0].items[0].id, q.video_tracks[0].items[1].id, q.video_tracks[1].items[0].id)
    };
    // Add a Cross Dissolve at the cut between v1_a and v1_b.
    s.execute("playhead.set", json!({"frame": 24})).unwrap();
    s.execute("sequence.applyVideoTransition", json!({"clip": v1_a.0, "effect": "cross_dissolve", "edge": "out", "frames": 12})).unwrap();
    assert_eq!(s.active_sequence().unwrap().video_tracks[0].transitions.len(), 1);

    // 1. Copy V1/A1 (two linked clips + transition) + V2 clip; target only V3/A2; paste at frame 90.
    //    V1 -> V3, V2 -> newly added V4 (preserving relative spacing!), A1 -> A2!
    s.execute("timeline.select", json!({"clips": [v1_a.0, v1_b.0, v2_c.0]})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    target_only(&mut s, &["V3", "A2"]);
    let before_paste = s.project.clone();
    s.execute("playhead.set", json!({"frame": 90})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    {
        let q = s.active_sequence().unwrap();
        q.check().unwrap();
        assert_eq!(q.video_tracks.len(), 4, "V4 added for V2's relative offset from V3");
        assert_eq!(q.video_tracks[2].items.len(), 2, "V1 clips land on V3");
        assert_eq!(q.video_tracks[2].items[0].start, f(90));
        assert_eq!(q.video_tracks[2].items[1].start, f(114));
        assert_eq!(q.video_tracks[2].transitions.len(), 1, "internal transition remaps onto V3");
        assert_eq!(q.video_tracks[3].items.len(), 1, "V2 clip lands on V4");
        assert_eq!(q.video_tracks[3].items[0].start, f(102), "relative time offset (+12f) preserved");
        assert_eq!(q.audio_tracks[1].items.len(), 2, "A1 linked audio lands on A2");
        assert_eq!(q.audio_tracks[1].items[0].start, f(90));
        assert_eq!(q.video_tracks[2].items[0].link, q.audio_tracks[1].items[0].link, "link preserved on pasted pair");
        assert_ne!(q.video_tracks[2].items[0].link, q.video_tracks[0].items[0].link, "fresh link id");
    }
    // One undo restores everything, including removing the newly added V4!
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(*s.project, *before_paste, "one undo restores sequence and removes added V4");

    // 2. All tracks targeted keeps source track indexes (copy V2 clip, paste at frame 90 -> lands on V2).
    target_only(&mut s, &["V1", "V2", "V3", "A1", "A2", "A3"]);
    s.execute("timeline.select", json!({"clips": [v2_c.0]})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("playhead.set", json!({"frame": 90})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(s.active_sequence().unwrap().video_tracks[1].items.len(), 2, "all-target keeps V2");
    s.execute("edit.undo", json!({})).unwrap();

    // 3. No tracks targeted falls back to prior placement policy (source index).
    target_only(&mut s, &[]);
    s.execute("playhead.set", json!({"frame": 90})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(s.active_sequence().unwrap().video_tracks[1].items.len(), 2, "no-target falls back to V2");
    s.execute("edit.undo", json!({})).unwrap();

    // 4. Locked destination refuses with ZERO project/history/playhead changes (even when another track would be added).
    s.execute("timeline.select", json!({"clips": [v1_a.0, v2_c.0]})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    target_only(&mut s, &["V3", "A2"]);
    s.execute("timeline.setTrack", json!({"track": "A2", "locked": true})).unwrap();
    s.execute("playhead.set", json!({"frame": 90})).unwrap();
    let proj_before = s.project.clone();
    let hist_before = s.history.undo.len();
    assert!(s.execute("edit.paste", json!({})).is_err(), "locked A2 must refuse paste");
    assert_eq!(*s.project, *proj_before, "zero project mutation on locked refusal");
    assert_eq!(s.history.undo.len(), hist_before, "zero history mutation on locked refusal");
    assert_eq!(s.playhead(), f(90), "playhead unchanged on refusal");
    s.execute("timeline.setTrack", json!({"track": "A2", "locked": false})).unwrap();

    // 5. Out-of-range track limit (> 256 tracks) refuses with ZERO project/history changes.
    {
        let mut p = (*s.project).clone();
        let mut next = p.next_id;
        let q = p.sequence_mut(seq_a).unwrap();
        while q.video_tracks.len() < 256 {
            let n = q.video_tracks.len() + 1;
            q.video_tracks.push(filmcraft_project::Track::new(filmcraft_project::TrackId(next), filmcraft_project::TrackKind::Video, format!("Video {n}")));
            next += 1;
        }
        p.next_id = next;
        s.project = std::sync::Arc::new(p);
    }
    let last_v = s.active_sequence().unwrap().video_tracks[255].id;
    s.state.targeting.entry(seq_a).or_default().targeted = vec![last_v];
    let proj_lim = s.project.clone();
    let hist_lim = s.history.undo.len();
    assert!(s.execute("edit.paste", json!({})).is_err(), "pasting V1+V2 onto V256 exceeds 256-track limit");
    assert_eq!(*s.project, *proj_lim);
    assert_eq!(s.history.undo.len(), hist_lim);

    // 6. Cross-sequence paste & Paste Insert into a fresh sequence B.
    s.execute("file.newSequence", json!({"name": "SeqB", "video": 3, "audio": 3})).unwrap();
    s.execute("timeline.place", json!({"item": media.0, "track": "V3", "frame": 60, "sourceIn": 0, "duration": f(24).0})).unwrap();
    let existing_v3: ClipId = s.active_sequence().unwrap().video_tracks[2].items[0].id;
    target_only(&mut s, &["V3", "A2"]);
    s.execute("playhead.set", json!({"frame": 60})).unwrap();
    s.execute("edit.pasteInsert", json!({})).unwrap();
    {
        let q = s.active_sequence().unwrap();
        q.check().unwrap();
        assert_eq!(q.video_tracks[2].items[0].start, f(60), "cross-seq pasted clip lands on V3 at 60");
        assert!(q.find_item(existing_v3).unwrap().1.start > f(60), "Paste Insert shifted later clip right");
        assert_eq!(q.audio_tracks[1].items[0].start, f(60), "cross-seq linked audio lands on A2");
    }
}

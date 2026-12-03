//! Concurrent vs. serial layer fetching for independent GPU preview layers (desktop only).
#[cfg(feature = "layer-probe")]
use super::ItemId;
use super::{Duration, Instant, PROFILING, SOURCE_TIME, thread_cpu_time};
use filmcraft_render::plan::{LayerPicture, LayerRequest};
#[cfg(feature = "layer-probe")]
use std::cell::Cell;

#[cfg(feature = "layer-probe")]
type Spans = [Option<(ItemId, Duration, Duration)>; 3];
#[cfg(feature = "layer-probe")]
thread_local! {
    pub(super) static BATCH_START: Cell<Option<Instant>> = const { Cell::new(None) };
    pub(super) static SPANS: Cell<Spans> = const { Cell::new([None; 3]) };
}

pub(super) fn fetch(requests: &[LayerRequest], interactive: bool) -> Option<Vec<LayerPicture>> {
    let parallel = match std::env::var("FILMCRAFT_LAYER_FETCH").as_deref() {
        Ok("serial") => false,
        Ok("parallel") => true,
        Ok("interactive") => interactive,
        _ => interactive,
    };
    let before = SOURCE_TIME.get();
    let profiling = PROFILING.get();
    let origin = Instant::now();
    let fetch_one = |r: &LayerRequest| {
        let cpu = || if profiling { thread_cpu_time().unwrap_or_default() } else { Duration::ZERO };
        let start = origin.elapsed();
        let cpu_start = cpu();
        let result = r.source.video_frame_unturned(r.request);
        let finish = origin.elapsed();
        (result, (r.item, start, finish), cpu().saturating_sub(cpu_start), filmcraft_media::pending::is_set())
    };
    let results: Vec<_> = if parallel {
        let ctx = filmcraft_media::cancel::Context::current();
        std::thread::scope(|scope| {
            let handles: Vec<_> = requests
                .iter()
                .map(|r| {
                    let ctx = ctx.clone();
                    scope.spawn(move || ctx.run(|| fetch_one(r)))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        })
    } else {
        requests.iter().map(fetch_one).collect()
    };
    // Account for the batch once on the caller, so overlapping fetches do not
    // inflate the source-time estimate used by the playback scheduler.
    let elapsed = origin.elapsed();
    let mut cpu = Duration::ZERO;
    #[cfg(feature = "layer-probe")]
    let mut spans = [None; 3];
    let mut frames = Vec::new();
    for (i, (frame, span, used, pending)) in results.into_iter().enumerate() {
        frames.push(frame);
        #[cfg(feature = "layer-probe")]
        if i < spans.len() {
            spans[i] = Some(span);
        }
        #[cfg(not(feature = "layer-probe"))]
        let _ = (i, span);
        cpu += used;
        if pending {
            filmcraft_media::pending::mark();
        }
    }
    SOURCE_TIME.set((before.0 + elapsed, before.1 + cpu));
    #[cfg(feature = "layer-probe")]
    {
        SPANS.set(spans);
        BATCH_START.set(Some(origin));
    }
    Some(frames)
}

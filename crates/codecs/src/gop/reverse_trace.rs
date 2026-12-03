//! Per-source observations for the opt-in HEVC reverse-drag experiment.
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use web_time::Instant;

#[derive(Default)]
pub struct Record {
    pub cache: usize,
    pub target_pts: i64,
    pub cached_pts: Vec<i64>,
    pub restart_pts: Option<i64>,
    pub fed_pts: Vec<i64>,
    pub output_pts: Vec<i64>,
    pub started: Option<Instant>,
    pub finished: Option<Instant>,
}

static REQUESTS: Mutex<Vec<Record>> = Mutex::new(Vec::new());
static NEXT_CACHE: AtomicUsize = AtomicUsize::new(0);

pub(super) fn next_cache() -> usize {
    NEXT_CACHE.fetch_add(1, Ordering::Relaxed)
}

static ACTIVE: AtomicBool = AtomicBool::new(false);

static PLAY_ON_PREVIOUS: AtomicBool = AtomicBool::new(false);

/// Route the playback benchmark's requests to the decoder warmed before release.
pub fn start_playback(use_previous: bool) {
    start();
    PLAY_ON_PREVIOUS.store(use_previous, Ordering::Release);
}

pub(crate) fn play_on_previous() -> bool {
    PLAY_ON_PREVIOUS.load(Ordering::Acquire)
}

static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn observe_bytes(bytes: usize) {
    if ACTIVE.load(Ordering::Relaxed) {
        PEAK_BYTES.fetch_max(bytes, Ordering::Relaxed);
    }
}

pub fn peak_bytes() -> usize {
    PEAK_BYTES.load(Ordering::Relaxed)
}

pub fn start() {
    PEAK_BYTES.store(super::cached_bytes(), Ordering::Relaxed);
    REQUESTS.lock().unwrap_or_else(PoisonError::into_inner).clear();
    ACTIVE.store(true, Ordering::Release);
}

pub fn finish() -> Vec<Record> {
    PLAY_ON_PREVIOUS.store(false, Ordering::Release);
    ACTIVE.store(false, Ordering::Release);
    std::mem::take(&mut *REQUESTS.lock().unwrap_or_else(PoisonError::into_inner))
}

pub(super) struct Request {
    pub(super) record: Record,
}

impl Request {
    pub(super) fn new(cache: usize, target_pts: i64, cached_pts: impl Iterator<Item = i64>) -> Option<Self> {
        ACTIVE
            .load(Ordering::Acquire)
            .then(|| Self { record: Record { cache, target_pts, cached_pts: cached_pts.collect(), started: Some(Instant::now()), ..Default::default() } })
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.record.finished = Some(Instant::now());
        REQUESTS.lock().unwrap_or_else(PoisonError::into_inner).push(std::mem::take(&mut self.record));
    }
}

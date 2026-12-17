//! AI Object Masking (`masks.addObject`, `masks.setObject`, `masks.objectPrompt`,
//! `masks.objectTrack`, `masks.objectCancel`, `masks.objectModels`, `masks.objectDownloadModel`).
//!
//! Uses Meta's SAM 2.1 Hiera checkpoints (`Tiny`, `Small`, `Base+`, `Large`) downloaded on demand
//! into `<data dir>/models/sam2.1-hiera-*`. Every single-frame segmentation and multi-frame
//! memory-bank tracking run executes on a background thread and streams computed
//! [`RasterMaskFrame`]s into the mask via [`poll`], keeping the UI responsive at all times.

pub mod repair;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use filmcraft_project::{ClipId, ItemId, Mask, MaskMode, ObjectMaskModel, ObjectPrompt, RasterMaskFrame};
use filmcraft_segment::models::{self, ModelVariant};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, has_seq, str_p, time_p, u64_p};
use crate::masks::{MaskSel, effect_index, target_clip};
use crate::{EngineError, Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

/// Longest side of decoded video frames fed into guided-filter matte storage (fast RLE + crisp edges).
#[cfg(feature = "sam2")]
const MATTE_MAX_SIDE: f64 = 512.0;

/// One active background segmentation or video tracking job writing [`RasterMaskFrame`]s.
pub struct PendingObjectJob {
    pub job: u64,
    pub target: MaskSel,
    pub seq: ItemId,
    pub is_tracking: bool,
    pub frames: Arc<Mutex<Vec<(Tick, RasterMaskFrame)>>>,
    applied: usize,
    epoch: u64,
}

/// One active SAM 2.1 model download job.
pub struct PendingModelDownload {
    pub job: u64,
    pub model: ObjectMaskModel,
}

/// Process-wide cached SAM 2.1 model and last-encoded frame so repeated clicks/lassos on the same
/// frame skip the Hiera vision encoder and run only the prompt encoder + mask decoder.
#[cfg(feature = "sam2")]
#[derive(Default)]
struct Sam2Cache {
    model: Option<Arc<filmcraft_segment::sam2::Sam2Model>>,
    encoded: Option<(ModelVariant, std::sync::Weak<dyn filmcraft_media::MediaSource>, Tick, Arc<filmcraft_segment::sam2::EncodedFrame>)>,
}

#[cfg(feature = "sam2")]
fn sam2_cache() -> &'static Mutex<Sam2Cache> {
    static CACHE: std::sync::OnceLock<Mutex<Sam2Cache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Sam2Cache::default()))
}

pub fn available() -> bool {
    filmcraft_segment::available()
}

pub fn download_available() -> bool {
    filmcraft_segment::download_available()
}

pub fn models_dir() -> Option<std::path::PathBuf> {
    crate::transcript::models_dir()
}

pub fn to_variant(m: ObjectMaskModel) -> ModelVariant {
    match m {
        ObjectMaskModel::Tiny => ModelVariant::Tiny,
        ObjectMaskModel::Small => ModelVariant::Small,
        ObjectMaskModel::BasePlus => ModelVariant::BasePlus,
        ObjectMaskModel::Large => ModelVariant::Large,
    }
}

/// Fast UI check: pinned files exist with exact expected byte sizes.
pub fn model_installed(model: ObjectMaskModel) -> bool {
    let Some(dir) = models_dir() else { return false };
    models::installed_quick(&dir, to_variant(model).info())
}

/// Active download job for `model`, if any: `(job_id, fraction 0..1, status)`.
pub fn active_download(s: &Session, model: ObjectMaskModel) -> Option<(u64, f32, String)> {
    let dl = s.object_downloads.iter().find(|d| d.model == model)?;
    let job = s.jobs.iter().find(|j| j.id == dl.job)?;
    if job.progress.finished.load(Ordering::Relaxed) {
        return None;
    }
    let done = job.progress.done.load(Ordering::Relaxed);
    let total = job.progress.total.load(Ordering::Relaxed).max(1);
    let frac = (done as f32 / total as f32).clamp(0.0, 1.0);
    let status = lock(&job.progress.status).clone();
    Some((job.id, frac, status))
}

/// Active segmentation or tracking job for `target`, if any: `(job_id, fraction 0..1, status, is_tracking)`.
pub fn active_mask_job(s: &Session, target: MaskSel) -> Option<(u64, f32, String, bool)> {
    let pj = s.object_mask_jobs.iter().find(|j| j.target == target)?;
    let job = s.jobs.iter().find(|j| j.id == pj.job)?;
    if job.progress.finished.load(Ordering::Relaxed) {
        return None;
    }
    let done = job.progress.done.load(Ordering::Relaxed);
    let total = job.progress.total.load(Ordering::Relaxed).max(1);
    let frac = (done as f32 / total as f32).clamp(0.0, 1.0);
    let status = lock(&job.progress.status).clone();
    Some((job.id, frac, status, pj.is_tracking))
}

fn spec(id: &'static str, label: &'static str, params: &'static str, enabled: Enabled, run: Run, journal: bool) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled, run, journal, named: crate::commands::NamedKeys::NONE }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "masks.correctObject",
            "Correct Object Mask",
            r#"{"clip":id?,"effect":index|id?,"mask":n?,"tick":i64?,"op":"add|erase|edit|hold|release","path":path?}"#,
            has_seq,
            repair::correct,
            true,
        ),
        spec("masks.objectOutline", "Read Object Outline", r#"{"clip":id?,"effect":index|id?,"mask":n?,"tick":i64?}"#, has_seq, repair::inspect, false),
        spec("masks.previewRange", "Preview Mask Refinement", repair::PARAMS, has_seq, repair::preview, false),
        spec("masks.discardPreview", "Discard Mask Refinement", "{}", always, repair::discard, false),
        spec("masks.refineRange", "Refine Mask Range", repair::PARAMS, has_seq, repair::refine, true),
        spec(
            "masks.addObject",
            "Create Object Mask",
            r#"{"clip":id?,"effect":index|id?="opacity","model":"tiny|small|base_plus|large"?,"combine":"include|exclude"?}"#,
            has_seq,
            add_object,
            true,
        ),
        spec(
            "masks.setObject",
            "Configure Object Mask",
            r#"{"clip":id?,"effect":index|id?,"mask":n?,"model":"tiny|small|base_plus|large"?,"edgeRefine":bool?}"#,
            has_seq,
            set_object,
            true,
        ),
        spec(
            "masks.objectPrompt",
            "Prompt Object Mask",
            r#"{"clip":id?,"effect":index|id?,"mask":n?,"time":ticks?,"action":"add|remove|clear|clearAll|resegment"?,"index":n?,"prompt":{"kind":"point|box|lasso",...}?,"wait":bool?}"#,
            has_seq,
            object_prompt,
            true,
        ),
        spec(
            "masks.objectTrack",
            "Track Object Mask",
            r#"{"clip":id?,"effect":index|id?,"mask":n?,"direction":"forward|backward|both"?,"frames":n?,"wait":bool?}"#,
            has_seq,
            object_track,
            true,
        ),
        spec("masks.objectCancel", "Cancel Object Mask Job", r#"{"clip":id?,"effect":index|id?,"mask":n?,"job":id?}"#, always, object_cancel, false),
        spec("masks.objectModels", "List Object Mask Models", "{}", always, object_models, false),
        spec(
            "masks.objectDownloadModel",
            "Download Object Mask Model",
            r#"{"model":"tiny|small|base_plus|large"?,"wait":bool?}"#,
            can_download,
            object_download_model,
            false,
        ),
    ]
}

fn can_download(_: &Session) -> std::result::Result<(), String> {
    if download_available() { Ok(()) } else { Err("model downloads are not available in this build (built without `sam2-download`)".into()) }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn parse_model(p: &Value, default: ObjectMaskModel) -> Result<ObjectMaskModel> {
    match str_p(p, "model") {
        Some(s) => {
            ObjectMaskModel::from_name(s).ok_or_else(|| bad("masks.object", format!("unknown SAM 2.1 model `{s}` (use tiny, small, base_plus, or large)")))
        }
        None => Ok(default),
    }
}

fn add_object(s: &mut Session, p: &Value) -> Result<Value> {
    let clip = target_clip(s, p)?;
    let model = parse_model(p, ObjectMaskModel::default())?;
    let combine = match p.get("combine") {
        None => None,
        Some(v) if v == "include" => Some(MaskMode::Add),
        Some(v) if v == "exclude" => Some(MaskMode::Subtract),
        _ => return Err(bad("masks.addObject", "combine must be include or exclude")),
    };
    let eff = p.get("effect").cloned();
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let (ei, mi, name) = s.edit("Create Object Mask", move |pr, st| {
        let q = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?;
        let (_, source) = q.find_item(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
        let rate = pr.item(source.item).map(|i| i.frame_rate()).unwrap_or(q.settings.frame_rate);
        let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let (_, it) = q.find_item_mut(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
        let ei = effect_index(&it.effects, eff.as_ref(), None, clip).ok_or_else(|| bad("masks.addObject", "no such effect on clip"))?;
        let e = &mut it.effects[ei];
        if e.def().is_none_or(|d| d.kind != filmcraft_project::EffectKind::Video) {
            return Err(bad("masks.addObject", "masks apply to video effects"));
        }
        if e.effect == "motion" {
            return Err(bad("masks.addObject", "Motion has no masks"));
        }
        let n = e.masks.iter().filter_map(|m| m.name.strip_prefix("Object Mask (")?.strip_suffix(')')?.parse::<usize>().ok()).max().unwrap_or(0) + 1;
        let name = format!("Object Mask ({n})");
        let mut layer = Mask::new_object(name.clone(), model);
        if let Some(mode) = combine {
            if !e.masks.iter().any(|m| m.mode != MaskMode::None && m.object.as_ref().is_some_and(|o| !o.frames.is_empty())) {
                return Err(bad("masks.addObject", "select a primary object on this effect first"));
            }
            layer.mode = mode;
            if let Some(obj) = layer.object.as_mut() {
                obj.sample_ticks = Some(rate.frame_duration().0.max(1));
            }
        }
        e.masks.push(layer);
        let mi = e.masks.len() - 1;
        st.selected_mask = Some(MaskSel { clip, effect: ei, mask: mi });
        st.selected_effect = None;
        Ok((ei, mi, name))
    })?;
    Ok(json!({"clip": clip.0, "effect": ei, "mask": mi, "name": name, "model": model.id()}))
}

fn resolve_target(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, ClipId, usize, usize, Tick)> {
    let clip = target_clip(s, p)?;
    let sel = s.state.selected_mask;
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let (_, it) = seq.find_item(clip).ok_or_else(|| bad(cmd, "no such clip"))?;
    let ei = effect_index(&it.effects, p.get("effect"), sel, clip).ok_or_else(|| bad(cmd, "no such effect on clip"))?;
    let mi =
        u64_p(p, "mask").map(|m| m as usize).or(sel.filter(|x| x.clip == clip && x.effect == ei).map(|x| x.mask)).ok_or_else(|| bad(cmd, "need `mask`"))?;
    let ph = time_p(s, p, "").unwrap_or(s.playhead());
    let mt = it.effect_time_at(ph.clamp(it.start, it.end() - Tick(1)));
    Ok((seq_id, clip, ei, mi, mt))
}

fn set_object(s: &mut Session, p: &Value) -> Result<Value> {
    let (seq_id, clip, ei, mi, _) = resolve_target(s, p, "masks.setObject")?;
    let new_model = match str_p(p, "model") {
        Some(m) => Some(ObjectMaskModel::from_name(m).ok_or_else(|| bad("masks.setObject", format!("unknown model `{m}`")))?),
        None => None,
    };
    let edge_refine = bool_p(p, "edgeRefine");
    s.edit("Configure Object Mask", move |pr, _| {
        let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let (_, it) = q.find_item_mut(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
        let m = it.effects.get_mut(ei).and_then(|e| e.masks.get_mut(mi)).ok_or_else(|| bad("masks.setObject", "no such mask"))?;
        let obj = m.object.as_mut().ok_or_else(|| bad("masks.setObject", "mask is not an Object Mask"))?;
        if let Some(model) = new_model {
            obj.model = model;
        }
        if let Some(er) = edge_refine {
            obj.edge_refine = er;
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

fn object_prompt(s: &mut Session, p: &Value) -> Result<Value> {
    let (seq_id, clip, ei, mi, mt) = resolve_target(s, p, "masks.objectPrompt")?;
    let action = str_p(p, "action").unwrap_or("add").to_string();
    let prompt_val = p.get("prompt").cloned();
    let remove_idx = u64_p(p, "index").map(|n| n as usize);

    let parsed_prompt: Option<ObjectPrompt> = if action == "add" {
        let v = prompt_val.ok_or_else(|| bad("masks.objectPrompt", "need `prompt`"))?;
        Some(serde_json::from_value(v).map_err(|e| bad("masks.objectPrompt", format!("bad `prompt`: {e}")))?)
    } else {
        None
    };

    // 1. Apply the prompt mutation immediately in an undoable edit so dots/lassos appear instantly.
    let (prompts_now, model, edge_refine) = s.edit("Edit Object Mask Prompt", move |pr, _| {
        let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let (_, it) = q.find_item_mut(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
        let m = it.effects.get_mut(ei).and_then(|e| e.masks.get_mut(mi)).ok_or_else(|| bad("masks.objectPrompt", "no such mask"))?;
        let obj = m.object.as_mut().ok_or_else(|| bad("masks.objectPrompt", "mask is not an Object Mask"))?;
        if !matches!(action.as_str(), "clear" | "clearAll") && repair::tick_within(obj, mt.0).is_some_and(|k| obj.pins.contains_key(&k)) {
            return Err(bad("masks.objectPrompt", "unpin the correction before changing prompts"));
        }
        match action.as_str() {
            "add" => {
                if let Some(pr) = parsed_prompt {
                    obj.prompts.entry(mt.0).or_default().push(pr);
                }
            }
            "remove" => {
                if let Some(list) = obj.prompts.get_mut(&mt.0) {
                    if let Some(idx) = remove_idx {
                        if idx < list.len() {
                            list.remove(idx);
                        }
                    } else {
                        list.pop();
                    }
                    if list.is_empty() {
                        obj.prompts.remove(&mt.0);
                        obj.pins.remove(&mt.0);
                        obj.frames.remove(&mt.0);
                    }
                }
            }
            "clear" => {
                obj.prompts.remove(&mt.0);
                obj.pins.remove(&mt.0);
                obj.frames.remove(&mt.0);
            }
            "clearAll" => {
                obj.prompts.clear();
                obj.frames.clear();
                obj.pins.clear();
            }
            "resegment" => {}
            other => return Err(bad("masks.objectPrompt", format!("unknown action `{other}`"))),
        }
        let list = obj.prompts.get(&mt.0).cloned().unwrap_or_default();
        Ok((list, obj.model, obj.edge_refine))
    })?;

    if prompts_now.is_empty() {
        return Ok(json!({"prompts": 0, "segmented": false}));
    }

    // 2. Kick off single-frame SAM 2.1 segmentation (cancelling any stale single-frame job for this mask).
    let wait = bool_p(p, "wait").unwrap_or(false);
    let target = MaskSel { clip, effect: ei, mask: mi };
    let job_id = start_single_frame_segment(s, SegmentRequest { seq_id, target, mt, prompts: prompts_now, model, edge_refine, wait })?;
    Ok(json!({"job": job_id, "time": mt.0, "model": model.id()}))
}

#[cfg(feature = "sam2")]
fn convert_prompts(src: &[ObjectPrompt]) -> Vec<filmcraft_segment::prompts::Prompt> {
    src.iter()
        .map(|p| match p {
            ObjectPrompt::Point { x, y, positive } => filmcraft_segment::prompts::Prompt::Point { x: *x, y: *y, positive: *positive },
            ObjectPrompt::Box { x0, y0, x1, y1 } => filmcraft_segment::prompts::Prompt::Box { x0: *x0, y0: *y0, x1: *x1, y1: *y1 },
            ObjectPrompt::Lasso { points, positive } => filmcraft_segment::prompts::Prompt::Lasso { points: points.clone(), positive: *positive },
        })
        .collect()
}

#[cfg(feature = "sam2")]
fn get_or_load_model(variant: ModelVariant) -> std::result::Result<Arc<filmcraft_segment::sam2::Sam2Model>, String> {
    {
        let cache = lock(sam2_cache());
        if let Some(m) = &cache.model
            && m.variant == variant
        {
            return Ok(m.clone());
        }
    }
    let dir = models_dir().ok_or_else(|| "no data directory for SAM 2.1 models".to_string())?;
    let loaded = Arc::new(filmcraft_segment::sam2::Sam2Model::load(&dir, variant).map_err(|e| e.to_string())?);
    let mut cache = lock(sam2_cache());
    cache.model = Some(loaded.clone());
    cache.encoded = None;
    Ok(loaded)
}

#[cfg(feature = "sam2")]
fn get_or_encode_frame(
    model: &filmcraft_segment::sam2::Sam2Model,
    source: &filmcraft_media::SharedSource,
    t: Tick,
    rgba: &[u8],
    w: u32,
    h: u32,
) -> std::result::Result<Arc<filmcraft_segment::sam2::EncodedFrame>, String> {
    {
        let cache = lock(sam2_cache());
        if let Some((v, ci, ct, enc)) = &cache.encoded
            && *v == model.variant
            && ci.ptr_eq(&Arc::downgrade(source))
            && *ct == t
        {
            return Ok(enc.clone());
        }
    }
    let enc = Arc::new(model.encode_rgba8(rgba, w, h).map_err(|e| e.to_string())?);
    let mut cache = lock(sam2_cache());
    cache.encoded = Some((model.variant, Arc::downgrade(source), t, enc.clone()));
    Ok(enc)
}

#[cfg(feature = "sam2")]
fn decode_frame(src: &dyn filmcraft_media::MediaSource, time: Tick, scale: f32) -> std::result::Result<(Vec<u8>, u32, u32), String> {
    let frame = src.video_frame(filmcraft_media::FrameRequest { time, scale }).map_err(|e| format!("can't decode frame at tick {}: {e}", time.0))?;
    let rgba = frame.to_rgba8();
    #[cfg(feature = "sam2-color-check")]
    {
        filmcraft_segment::color_check::proxy(rgba, frame.width, frame.height).map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "sam2-color-check"))]
    {
        Ok((rgba, frame.width, frame.height))
    }
}

#[cfg(feature = "sam2")]
fn use_color_check(variant: ModelVariant, edge_refine: bool) -> bool {
    cfg!(feature = "sam2-color-check") && variant == ModelVariant::BasePlus && edge_refine
}

// Keep SAM’s soft prediction available for tracking. Only the saved silhouette is thresholded.
#[cfg(feature = "sam2")]
fn pack_prediction(mask: &filmcraft_segment::FrameMask, crisp: bool) -> RasterMaskFrame {
    let silhouette;
    let alpha = if crisp {
        silhouette = mask.alpha.iter().map(|&a| if a > 127 { 255 } else { 0 }).collect::<Vec<_>>();
        &silhouette
    } else {
        &mask.alpha
    };
    RasterMaskFrame::encode(mask.width, mask.height, alpha, mask.iou_score, mask.object_score)
}

struct SegmentRequest {
    seq_id: ItemId,
    target: MaskSel,
    mt: Tick,
    prompts: Vec<ObjectPrompt>,
    model: ObjectMaskModel,
    edge_refine: bool,
    wait: bool,
}

fn start_single_frame_segment(s: &mut Session, req: SegmentRequest) -> Result<Option<u64>> {
    let SegmentRequest { seq_id, target, mt, prompts, model, edge_refine, wait } = req;
    #[cfg(not(feature = "sam2"))]
    {
        let _ = (s, seq_id, target, mt, prompts, model, edge_refine, wait);
        Err(EngineError::Other("AI Object Masking is not available in this build (built without the `sam2` feature)".into()))
    }
    #[cfg(feature = "sam2")]
    {
        if !model_installed(model) {
            return Err(EngineError::Other(format!("SAM 2.1 {} is not downloaded yet — click Download in Effect Controls first", model.short_label())));
        }
        // Cancel any previous single-frame job for this mask so rapid clicks only apply the latest.
        for pj in &s.object_mask_jobs {
            if pj.target == target
                && !pj.is_tracking
                && let Some(j) = s.jobs.iter().find(|j| j.id == pj.job)
            {
                j.progress.cancel.store(true, Ordering::Relaxed);
            }
        }

        let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
        let (_, it) = seq.find_item(target.clip).ok_or_else(|| bad("masks.objectPrompt", "no such clip"))?;
        let item_id = it.item;
        let rate = s.project.item(item_id).map(|i| i.frame_rate()).unwrap_or(seq.settings.frame_rate);
        let src = s.source(item_id).ok_or_else(|| EngineError::Other("the clip has no media to segment".into()))?;
        let size = filmcraft_render::source_size(&s.project, item_id).ok_or_else(|| bad("masks.objectPrompt", "the clip has no picture"))?;
        let scale = (MATTE_MAX_SIDE / size.0.max(size.1).max(1) as f64).min(1.0) as f32;

        let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let label = format!("Segment Object (SAM 2.1 {})", model.short_label());
        let job = crate::Job::new(id, label, crate::JobKind::Other);
        job.progress.total.store(1, Ordering::Relaxed);
        *lock(&job.progress.status) = format!("Segmenting with SAM 2.1 {}…", model.short_label());

        let frames_out: Arc<Mutex<Vec<(Tick, RasterMaskFrame)>>> = Arc::default();
        let (prog, res, out) = (job.progress.clone(), job.result.clone(), frames_out.clone());
        let variant = to_variant(model);
        let seg_prompts = convert_prompts(&prompts);

        let run = move || {
            let t0 = web_time::Instant::now();
            let outcome: std::result::Result<(), String> = (|| {
                if prog.cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                let (rgba, w, h) = decode_frame(src.as_ref(), mt, scale)?;
                *lock(&prog.status) = format!("Loading SAM 2.1 {}…", model.short_label());
                let sam = get_or_load_model(variant)?;
                if prog.cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                *lock(&prog.status) = format!("Encoding frame · {}", sam.encoder_name());
                let encoded = get_or_encode_frame(&sam, &src, mt, &rgba, w, h)?;
                if prog.cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                *lock(&prog.status) = "Predicting mask…".into();
                let (mask, _) =
                    sam.segment_prompted(&encoded, rate.frame_at(mt), &seg_prompts, None, Some((&rgba, w, h)), edge_refine).map_err(|e| e.to_string())?;
                let packed = pack_prediction(&mask, use_color_check(variant, edge_refine));
                lock(&out).push((mt, packed));
                prog.done.store(1, Ordering::Relaxed);
                Ok(())
            })();
            let secs = t0.elapsed().as_secs_f64();
            match outcome {
                Ok(()) => {
                    *lock(&prog.status) = format!("Segmented in {secs:.2}s");
                    *lock(&res) = Some(Ok(filmcraft_export::Report { frames: 1, seconds: secs, ..Default::default() }));
                }
                Err(e) => {
                    *lock(&prog.status) = e.clone();
                    *lock(&res) = Some(Err(e));
                }
            }
            prog.finished.store(true, Ordering::Relaxed);
        };

        let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
        s.jobs.push(job);
        s.object_mask_jobs.push(PendingObjectJob { job: id, target, seq: seq_id, is_tracking: false, frames: frames_out, applied: 0, epoch: s.document_epoch });

        if wait || cfg!(target_arch = "wasm32") {
            run();
            poll(s);
        } else {
            std::thread::Builder::new().name("filmcraft-sam2-segment".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
        }
        Ok(Some(id))
    }
}

#[cfg(feature = "sam2")]
struct TrackWorkerArgs {
    src: Arc<dyn filmcraft_media::MediaSource>,
    scale: f32,
    variant: ModelVariant,
    edge_refine: bool,
    mt0: Tick,
    rate: filmcraft_time::FrameRate,
    anchor_prompts: BTreeMap<i64, Vec<filmcraft_segment::prompts::Prompt>>,
    plan: Vec<Vec<Tick>>,
    total_frames: usize,
    prog: Arc<filmcraft_export::Progress>,
    out: Arc<Mutex<Vec<(Tick, RasterMaskFrame)>>>,
}

#[cfg(feature = "sam2")]
type Decoded = (Vec<u8>, u32, u32);
#[cfg(feature = "sam2")]
type ReadyFrames = std::collections::VecDeque<(Tick, std::result::Result<Decoded, String>)>;

#[cfg(feature = "sam2")]
impl TrackWorkerArgs {
    fn visit_pass(
        &self,
        pass: &[Tick],
        quality: bool,
        mut visit: impl FnMut(Tick, Decoded, &ReadyFrames) -> std::result::Result<(), String>,
    ) -> std::result::Result<(), String> {
        let decode = |t| {
            if self.prog.cancel.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            decode_frame(self.src.as_ref(), t, self.scale)
        };

        // Color-check bounds its RGBA proxies to 512 pixels on the long side.
        // Decode in pass order while SAM works, retaining at most 60 queued proxies.
        if quality && !cfg!(target_arch = "wasm32") && pass.len() > 1 {
            return std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::sync_channel(60);
                std::thread::Builder::new()
                    .name("filmcraft-mask-decode".into())
                    .spawn_scoped(scope, move || {
                        for &t in pass {
                            let result = decode(t);
                            let failed = result.is_err();
                            if tx.send((t, result)).is_err() || failed {
                                break;
                            }
                        }
                    })
                    .map_err(|e| e.to_string())?;
                let mut ready = ReadyFrames::new();
                while let Some((t, frame)) = ready.pop_front().or_else(|| rx.recv().ok()) {
                    if self.prog.cancel.load(Ordering::Relaxed) {
                        return Err("stopped".into());
                    }
                    // Never wait for a future image. Keep decode errors in order.
                    while ready.len() < 3 {
                        let Ok(item) = rx.try_recv() else { break };
                        ready.push_back(item);
                    }
                    visit(t, frame?, &ready)?;
                }
                Ok(())
            });
        }
        for &t in pass {
            visit(t, decode(t)?, &ReadyFrames::new())?;
        }
        Ok(())
    }
}

/// Only model predictions count. Interpolated frames carry no presence measurement.
#[cfg(any(feature = "sam2", test))]
#[derive(Default)]
struct Presence {
    hidden: bool,
    pending: bool,
}

#[cfg(any(feature = "sam2", test))]
impl Presence {
    fn observe(&mut self, score: f32, prompted: bool) -> bool {
        if prompted {
            *self = Self::default();
        } else if score.is_finite() {
            let absent = score <= 0.;
            if self.hidden == absent {
                self.pending = false;
            } else if self.pending {
                self.hidden = absent;
                self.pending = false;
            } else {
                self.pending = true;
            }
        }
        self.hidden
    }
}

#[cfg(feature = "sam2")]
fn run_sam2_track_worker(args: TrackWorkerArgs) -> (u64, Option<String>) {
    let t0 = web_time::Instant::now();
    let mut done = 0u64;
    let sam = match get_or_load_model(args.variant) {
        Ok(m) => m,
        Err(e) => return (0, Some(e)),
    };

    let mut anchors: Vec<i64> = args.anchor_prompts.keys().copied().collect();
    anchors.sort_by_key(|&t| (t - args.mt0.0).abs());
    anchors.truncate(4);

    let mut base_memory: Vec<filmcraft_segment::sam2::MemoryEntry> = Vec::new();
    let quality = use_color_check(args.variant, args.edge_refine);
    #[cfg(feature = "sam2-color-check")]
    let mut seed = None;
    for &at in &anchors {
        if args.prog.cancel.load(Ordering::Relaxed) {
            return (done, Some("stopped".into()));
        }
        let Some(pts) = args.anchor_prompts.get(&at) else { continue };
        let (rgba, w, h) = match decode_frame(args.src.as_ref(), Tick(at), args.scale) {
            Ok(frame) => frame,
            Err(e) => return (done, Some(e)),
        };
        let res = get_or_encode_frame(&sam, &args.src, Tick(at), &rgba, w, h).and_then(|enc| {
            sam.segment_prompted(&enc, args.rate.frame_at(Tick(at)), pts, None, Some((&rgba, w, h)), args.edge_refine).map_err(|e| e.to_string())
        });
        match res {
            Ok((fm, mem)) => {
                lock(&args.out).push((Tick(at), pack_prediction(&fm, quality)));
                base_memory.push(mem);
                #[cfg(feature = "sam2-color-check")]
                if quality && at == args.mt0.0 && w.min(h) >= 16 {
                    seed = Some((rgba, h, fm));
                }
            }
            Err(e) => return (done, Some(e)),
        }
    }

    let mut prepared_count = 0usize;
    let mut predictions = 0usize;
    for pass in &args.plan {
        let mut mem_bank = base_memory.clone();
        let mut presence = Presence::default();
        #[cfg(feature = "sam2-color-check")]
        let mut bridge = match &seed {
            Some((rgba, h, mask)) => match filmcraft_segment::color_check::ColorTrack::new(rgba, *h as i32, &mask.alpha) {
                Ok(track) => Some(track),
                Err(e) => return (done, Some(e.to_string())),
            },
            None => None,
        };
        #[cfg(feature = "sam2-color-check")]
        let mut buffered = Vec::new();
        #[cfg(feature = "sam2-color-check")]
        let mut uncertain = false;
        let mut pending: Option<(Tick, filmcraft_segment::sam2::PreparedImage)> = None;
        #[cfg(feature = "sam2-color-check")]
        let lookahead = std::env::var_os("FILMCRAFT_SAM2_SERIAL").is_none();
        let result = args.visit_pass(pass, quality, |t, (rgba, w, h), _ready| {
            #[cfg(feature = "sam2-color-check")]
            if let Some(tracker) = bridge.as_mut() {
                buffered.push(t);
                let refresh = match tracker.advance(&rgba) {
                    Ok(v) => v,
                    Err(e) => return Err(e.to_string()),
                };
                // Recheck uncertainty promptly, even when the projected mask has no motion.
                let verify = presence.pending || ((presence.hidden || uncertain) && buffered.len() >= 3);
                if !refresh && !verify && Some(&t) != pass.last() && !args.anchor_prompts.contains_key(&t.0) {
                    return Ok(());
                }
            }
            // A new prompt or a presence check can supersede a scheduled burst.
            // Consume only the reply for this exact source tick in this pass.
            let prepared = pending.take().filter(|(at, _)| *at == t).map(|(_, ticket)| ticket);
            prepared_count += usize::from(prepared.is_some());
            predictions += 1;
            let enc = if prepared.is_some() { sam.finish_image(prepared, &rgba, w, h) } else { sam.encode_rgba8(&rgba, w, h) }.map_err(|e| e.to_string())?;
            #[cfg(feature = "sam2-color-check")]
            if lookahead && let Some(tracker) = bridge.as_ref() {
                // While temporal attention and decoding run, the worker can
                // prepare the next known frame. Ordinary adaptive gaps stay serial.
                let burst = tracker.burst_continues();
                let next =
                    _ready.iter().enumerate().find(|(i, (at, _))| (*i == 2 && burst) || Some(at) == pass.last() || args.anchor_prompts.contains_key(&at.0));
                if let Some((_, (at, Ok((pixels, width, height))))) = next {
                    pending = sam.prepare_image(pixels, *width, *height).map(|ticket| (*at, ticket));
                }
            }
            let frame_index = args.rate.frame_at(t);
            let step_res = if let Some(pts) = args.anchor_prompts.get(&t.0) {
                sam.segment_prompted(&enc, frame_index, pts, None, Some((&rgba, w, h)), args.edge_refine)
            } else {
                sam.track_frame(&enc, frame_index, &mem_bank, Some((&rgba, w, h)), args.edge_refine)
            };
            let (mut fm, mem) = match step_res {
                Ok(pair) => pair,
                Err(e) => return Err(e.to_string()),
            };

            #[cfg(feature = "sam2-color-check")]
            let was_hidden = {
                uncertain = !mem.is_conditioned && fm.iou_score < 0.80;
                presence.hidden
            };
            let hidden = presence.observe(fm.object_score, args.anchor_prompts.contains_key(&t.0));
            if hidden {
                // Keep the original scores and SAM occlusion memory, but never expose the
                // decoder's best remaining background candidate as the visible subject.
                fm.alpha.fill(0);
            }
            if let Some(i) = mem_bank.iter().position(|m| m.frame_index == frame_index) {
                mem_bank.remove(i);
            }
            mem_bank.push(mem);
            let over_limit = mem_bank.len() > 24;
            #[cfg(feature = "sam2-color-check")]
            let over_limit = if quality { mem_bank.iter().filter(|m| !m.is_conditioned).count() > 2 } else { over_limit };
            if over_limit && let Some(i) = mem_bank.iter().position(|m| !m.is_conditioned) {
                mem_bank.remove(i);
            }
            let packed = |alpha: &[u8], inferred: bool| {
                RasterMaskFrame::encode(fm.width, fm.height, alpha, if inferred { fm.iou_score } else { 0. }, if inferred { fm.object_score } else { 0. })
            };
            let batch;
            #[cfg(feature = "sam2-color-check")]
            {
                batch = if let Some(tracker) = bridge.as_mut() {
                    let masks = match tracker.finish_interval(&fm.alpha) {
                        Ok(v) => v,
                        Err(e) => return Err(e.to_string()),
                    };
                    buffered
                        .drain(..)
                        .zip(masks)
                        .map(|(tick, alpha)| {
                            // Never interpolate an object through a confirmed absence.
                            let pixels = if was_hidden && tick != t { &[][..] } else { &alpha };
                            (tick, packed(pixels, tick == t))
                        })
                        .collect::<Vec<_>>()
                } else if quality && w.min(h) >= 16 {
                    let tracker = match filmcraft_segment::color_check::ColorTrack::new(&rgba, h as i32, &fm.alpha) {
                        Ok(v) => v,
                        Err(e) => return Err(e.to_string()),
                    };
                    bridge = Some(tracker);
                    vec![(t, pack_prediction(&fm, true))]
                } else {
                    vec![(t, pack_prediction(&fm, quality))]
                };
            }
            #[cfg(not(feature = "sam2-color-check"))]
            {
                batch = vec![(t, packed(&fm.alpha, true))];
            }
            if args.prog.cancel.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            done += batch.len() as u64;
            lock(&args.out).extend(batch);
            args.prog.done.store(done, Ordering::Relaxed);
            let fps = done as f64 / t0.elapsed().as_secs_f64().max(1e-3);
            *lock(&args.prog.status) = format!("Frame {done}/{} · {fps:.1} fps · {}", args.total_frames, sam.encoder_name());
            Ok(())
        });
        if let Err(e) = result {
            return (done, Some(e));
        }
    }
    *lock(&args.prog.status) = format!("{} · {predictions} predictions · {prepared_count} ahead", sam.encoder_name());
    (done, None)
}

fn object_track(s: &mut Session, p: &Value) -> Result<Value> {
    let (seq_id, clip, ei, mi, mt0) = resolve_target(s, p, "masks.objectTrack")?;
    let target = MaskSel { clip, effect: ei, mask: mi };
    if s.object_mask_jobs.iter().any(|j| j.target == target && j.is_tracking) {
        return Err(bad("masks.objectTrack", "this Object Mask is already being tracked"));
    }

    let direction = str_p(p, "direction").unwrap_or("forward");
    if !matches!(direction, "forward" | "backward" | "both") {
        return Err(bad("masks.objectTrack", format!("direction `{direction}`: forward, backward, or both")));
    }

    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let (_, it) = seq.find_item(clip).ok_or_else(|| bad("masks.objectTrack", "no such clip"))?;
    let it = it.clone();
    let mask = it.effects[ei].masks.get(mi).cloned().ok_or_else(|| bad("masks.objectTrack", "no such mask"))?;
    let obj = mask.object.ok_or_else(|| bad("masks.objectTrack", "mask is not an Object Mask"))?;
    if obj.prompts.is_empty() {
        return Err(bad("masks.objectTrack", "click, box, or lasso the subject on at least one frame before tracking"));
    }

    #[cfg(not(feature = "sam2"))]
    {
        let _ = (seq_id, mt0, direction, obj, p);
        Err(EngineError::Other("AI Object Mask tracking is not available in this build (built without `sam2`)".into()))
    }
    #[cfg(feature = "sam2")]
    {
        if !model_installed(obj.model) {
            return Err(EngineError::Other(format!("SAM 2.1 {} is not downloaded yet — click Download in Effect Controls first", obj.model.short_label())));
        }

        let rate = s.project.item(it.item).map(|i| i.frame_rate()).unwrap_or(seq.settings.frame_rate);
        let fd = rate.frame_duration().0.max(1);
        let (a, b) = (it.source_time_at(it.start).0, it.source_time_at(it.end() - Tick(1)).0);
        let (lo, hi) = (a.min(b), a.max(b));
        let max_steps = u64_p(p, "frames").map(|n| n as usize);

        let build_steps = |dir_fwd: bool| -> Vec<Tick> {
            let mut ticks = Vec::new();
            let mut step = 1i64;
            loop {
                if let Some(lim) = max_steps
                    && ticks.len() >= lim
                {
                    break;
                }
                let t = if dir_fwd { mt0.0 + fd * step } else { mt0.0 - fd * step };
                if t < lo || t > hi {
                    break;
                }
                ticks.push(Tick(t));
                step += 1;
            }
            ticks
        };

        let mut plan: Vec<Vec<Tick>> = Vec::new();
        if direction == "forward" || direction == "both" {
            let v = build_steps(true);
            if !v.is_empty() {
                plan.push(v);
            }
        }
        if direction == "backward" || direction == "both" {
            let v = build_steps(false);
            if !v.is_empty() {
                plan.push(v);
            }
        }
        let total_frames: usize = plan.iter().map(Vec::len).sum();
        if total_frames == 0 {
            return Err(bad("masks.objectTrack", "already at the clip boundary in that direction"));
        }

        let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media to track".into()))?;
        let size = filmcraft_render::source_size(&s.project, it.item).ok_or_else(|| bad("masks.objectTrack", "the clip has no picture"))?;
        let scale = (MATTE_MAX_SIDE / size.0.max(size.1).max(1) as f64).min(1.0) as f32;

        let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let label = format!("Track {} (SAM 2.1 {})", mask.name, obj.model.short_label());
        let job = crate::Job::new(id, label, crate::JobKind::Other);
        job.progress.total.store(total_frames as u64, Ordering::Relaxed);
        *lock(&job.progress.status) = format!("Preparing SAM 2.1 {}…", obj.model.short_label());

        let frames_out: Arc<Mutex<Vec<(Tick, RasterMaskFrame)>>> = Arc::default();
        let (prog, res, out) = (job.progress.clone(), job.result.clone(), frames_out.clone());
        let anchor_prompts: BTreeMap<i64, Vec<filmcraft_segment::prompts::Prompt>> = obj.prompts.iter().map(|(&t, list)| (t, convert_prompts(list))).collect();
        let worker_args = TrackWorkerArgs {
            src,
            scale,
            variant: to_variant(obj.model),
            edge_refine: obj.edge_refine,
            mt0,
            rate,
            anchor_prompts,
            plan,
            total_frames,
            prog: prog.clone(),
            out,
        };

        let run = move || {
            let t0 = web_time::Instant::now();
            let (done, err) = run_sam2_track_worker(worker_args);
            let secs = t0.elapsed().as_secs_f64();
            let r = match &err {
                Some(e) if e != "stopped" => Err(e.clone()),
                _ => Ok(filmcraft_export::Report { frames: done, seconds: secs, render_fps: done as f64 / secs.max(1e-6), ..Default::default() }),
            };
            let mut status = lock(&prog.status);
            *status = match &err {
                Some(e) => format!("{e} ({done} frame(s) tracked)"),
                None => format!("Tracked {done} frame(s) in {secs:.1}s · {}", *status),
            };
            drop(status);
            prog.finished.store(true, Ordering::Relaxed);
            *lock(&res) = Some(r);
        };

        let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
        s.jobs.push(job);
        s.object_mask_jobs.push(PendingObjectJob { job: id, target, seq: seq_id, is_tracking: true, frames: frames_out, applied: 0, epoch: s.document_epoch });

        let wait = bool_p(p, "wait").unwrap_or(false);
        if wait || cfg!(target_arch = "wasm32") {
            run();
            poll(s);
        } else {
            std::thread::Builder::new().name("filmcraft-sam2-track".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
        }
        let st = s.jobs.iter().find(|j| j.id == id).map(crate::Job::to_json).unwrap_or(Value::Null);
        Ok(json!({"job": id, "frames": total_frames, "status": st}))
    }
}

fn object_cancel(s: &mut Session, p: &Value) -> Result<Value> {
    let mut cancelled = 0usize;
    if let Some(jid) = u64_p(p, "job") {
        if let Some(j) = s.jobs.iter().find(|j| j.id == jid) {
            j.progress.cancel.store(true, Ordering::Relaxed);
            cancelled += 1;
        }
        return Ok(json!({"cancelled": cancelled}));
    }
    let only = s.state.selected_mask;
    for pj in &s.object_mask_jobs {
        if only.is_none_or(|sel| pj.target == sel)
            && let Some(j) = s.jobs.iter().find(|j| j.id == pj.job)
        {
            j.progress.cancel.store(true, Ordering::Relaxed);
            cancelled += 1;
        }
    }
    for dl in &s.object_downloads {
        if let Some(j) = s.jobs.iter().find(|j| j.id == dl.job) {
            j.progress.cancel.store(true, Ordering::Relaxed);
            cancelled += 1;
        }
    }
    Ok(json!({"cancelled": cancelled}))
}

fn object_models(s: &mut Session, _: &Value) -> Result<Value> {
    let dir = models_dir();
    let list: Vec<Value> = ObjectMaskModel::ALL
        .iter()
        .map(|&om| {
            let info = to_variant(om).info();
            let dl = active_download(s, om);
            json!({
                "id": info.id,
                "variant": om,
                "label": om.short_label(),
                "name": info.name,
                "paramsMillions": info.params_millions,
                "description": info.description,
                "license": info.license,
                "source": info.source,
                "size": info.size(),
                "installed": dir.as_ref().is_some_and(|d| models::installed_quick(d, info)),
                "downloading": dl.is_some(),
                "progress": dl.as_ref().map(|d| d.1).unwrap_or(0.0),
                "status": dl.map(|d| d.2),
            })
        })
        .collect();
    Ok(json!({
        "available": available(),
        "downloadAvailable": download_available(),
        "default": models::DEFAULT_MODEL,
        "dir": dir.as_ref().map(|d| d.to_string_lossy().to_string()),
        "models": list,
    }))
}

fn object_download_model(s: &mut Session, p: &Value) -> Result<Value> {
    let model = parse_model(p, ObjectMaskModel::default())?;
    if let Some((jid, _, _)) = active_download(s, model) {
        return Ok(json!({"job": jid, "model": model.id(), "alreadyDownloading": true}));
    }
    #[cfg(not(feature = "sam2-download"))]
    {
        let _ = (s, model);
        Err(EngineError::Other("model downloads are not available in this build (built without `sam2-download`)".into()))
    }
    #[cfg(feature = "sam2-download")]
    {
        let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for SAM 2.1 models".into()))?;
        let info = to_variant(model).info();
        if models::installed_quick(&dir, info) {
            return Ok(json!({"model": info.id, "installed": true}));
        }
        let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let label = format!("Download {}", info.name);
        let job = crate::Job::new(id, label, crate::JobKind::Other);
        job.progress.total.store(info.size(), Ordering::Relaxed);
        *lock(&job.progress.status) = format!("Downloading {} ({:.0} MB)…", info.name, info.size() as f64 / 1_048_576.0);
        let (prog, res) = (job.progress.clone(), job.result.clone());

        let run = move || {
            let t0 = web_time::Instant::now();
            let dl_res = models::download(&dir, info, &mut |done, total, file| {
                prog.done.store(done, Ordering::Relaxed);
                prog.total.store(total.max(1), Ordering::Relaxed);
                let mb_done = done as f64 / 1_048_576.0;
                let mb_tot = total as f64 / 1_048_576.0;
                *lock(&prog.status) = format!("{file}: {mb_done:.1} / {mb_tot:.1} MB");
                !prog.cancel.load(Ordering::Relaxed)
            });
            let secs = t0.elapsed().as_secs_f64();
            match dl_res {
                Ok(()) => {
                    *lock(&prog.status) = format!("Downloaded {} in {secs:.1}s", info.name);
                    *lock(&res) = Some(Ok(filmcraft_export::Report { bytes: info.size(), seconds: secs, ..Default::default() }));
                }
                Err(e) => {
                    *lock(&prog.status) = e.to_string();
                    *lock(&res) = Some(Err(e.to_string()));
                }
            }
            prog.finished.store(true, Ordering::Relaxed);
        };
        let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
        s.jobs.push(job);
        s.object_downloads.push(PendingModelDownload { job: id, model });

        let wait = bool_p(p, "wait").unwrap_or(false);
        if wait || cfg!(target_arch = "wasm32") {
            run();
            poll(s);
        } else {
            std::thread::Builder::new().name("filmcraft-sam2-download".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
        }
        Ok(json!({"job": id, "model": info.id, "size": info.size()}))
    }
}

/// Cancel and drop every pending object-mask segmentation/tracking job when the project is replaced.
pub fn discard_jobs(s: &mut Session) {
    s.mask_preview = None;
    for pj in std::mem::take(&mut s.object_mask_jobs) {
        if let Some(j) = s.jobs.iter().find(|j| j.id == pj.job) {
            j.progress.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Stream completed [`RasterMaskFrame`]s into their Object Masks and clean up finished jobs.
pub fn poll(s: &mut Session) {
    // Clean up completed model downloads.
    s.object_downloads.retain(|dl| s.jobs.iter().find(|j| j.id == dl.job).is_some_and(|j| !j.progress.finished.load(Ordering::Relaxed)));

    let mut i = 0;
    while i < s.object_mask_jobs.len() {
        if s.object_mask_jobs[i].epoch != s.document_epoch {
            if let Some(j) = s.jobs.iter().find(|j| j.id == s.object_mask_jobs[i].job) {
                j.progress.cancel.store(true, Ordering::Relaxed);
            }
            s.object_mask_jobs.remove(i);
            continue;
        }
        let finished = s.jobs.iter().find(|j| j.id == s.object_mask_jobs[i].job).is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let new: Vec<(Tick, RasterMaskFrame)> = {
            let pj = &s.object_mask_jobs[i];
            lock(&pj.frames)[pj.applied..].to_vec()
        };
        if !new.is_empty() {
            let n_new = new.len();
            let pj = &s.object_mask_jobs[i];
            let (target, seq_id, is_tracking, key) = (pj.target, pj.seq, pj.is_tracking, format!("object-mask-{}", pj.job));
            let label = if is_tracking { "Track Object Mask" } else { "Segment Object Mask" };
            let r = s.edit_merged(label, &key, move |pr, _| {
                let q = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
                let (_, it) = q.find_item_mut(target.clip).ok_or(filmcraft_edit::EditError::NoItem(target.clip))?;
                let m = it.effects.get_mut(target.effect).and_then(|e| e.masks.get_mut(target.mask)).ok_or_else(|| bad(label, "the mask is gone"))?;
                let obj = m.object.as_mut().ok_or_else(|| bad(label, "not an Object Mask"))?;
                for (t, frame) in new {
                    if !repair::tick_within(obj, t.0).is_some_and(|k| obj.pins.contains_key(&k)) {
                        obj.frames.insert(t.0, frame);
                    }
                }
                Ok(())
            });
            match r {
                Ok(()) => s.object_mask_jobs[i].applied += n_new,
                Err(e) => {
                    s.error_toast("masks.objectTrack", e.to_string());
                    if let Some(j) = s.jobs.iter().find(|j| j.id == s.object_mask_jobs[i].job) {
                        j.progress.cancel.store(true, Ordering::Relaxed);
                    }
                    s.object_mask_jobs.remove(i);
                    continue;
                }
            }
        }
        let total = lock(&s.object_mask_jobs[i].frames).len();
        if finished && s.object_mask_jobs[i].applied >= total {
            s.object_mask_jobs.remove(i);
        } else {
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presence_requires_confirmation_in_each_direction_and_honours_a_new_prompt() {
        let mut state = Presence::default();
        assert!(!state.observe(-1., false));
        assert!(!state.observe(3., false));
        assert!(!state.observe(-1., false));
        assert!(state.observe(-1., false));
        assert!(state.observe(2., false));
        assert!(state.observe(-2., false));
        assert!(state.observe(4., false));
        assert!(!state.observe(4., false));
        assert!(!state.observe(-1., false));
        assert!(state.observe(-1., false));
        assert!(!state.observe(-1., true));
    }

    #[test]
    fn separate_object_requires_primary_and_undo_preserves_primary() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let seq = s.state.active_sequence.unwrap();
        let clip = s.active_sequence().unwrap().video_tracks[0].items[0].id;
        s.state.selection = vec![clip];
        let exclude = json!({"combine":"exclude", "effect":"opacity"});
        assert!(s.execute("masks.addObject", exclude.clone()).is_err());
        s.execute("masks.addObject", json!({})).unwrap();
        assert!(s.execute("masks.addObject", exclude.clone()).is_err());
        let sel = s.state.selected_mask.unwrap();
        s.edit("Seed", |p, _| {
            let m = &mut p.sequence_mut(seq).unwrap().video_tracks[0].items[0].effects[sel.effect].masks[0];
            m.object.as_mut().unwrap().frames.insert(0, RasterMaskFrame::encode(2, 1, &[0, 255], 1., 1.));
            Ok(())
        })
        .unwrap();
        let before = s.active_sequence().unwrap().video_tracks[0].items[0].effects[sel.effect].masks.clone();
        assert!(s.execute("masks.addObject", json!({"combine":"unknown"})).is_err());
        s.execute("masks.addObject", exclude).unwrap();
        let masks = &s.active_sequence().unwrap().video_tracks[0].items[0].effects[sel.effect].masks;
        assert_eq!(masks[1].mode, MaskMode::Subtract);
        assert!(masks[1].object.as_ref().unwrap().sample_ticks.is_some());
        assert_eq!(s.state.selected_mask.unwrap().mask, 1);
        s.undo().unwrap();
        assert_eq!(s.active_sequence().unwrap().video_tracks[0].items[0].effects[sel.effect].masks, before);
        s.redo().unwrap();
        assert_eq!(s.active_sequence().unwrap().video_tracks[0].items[0].effects[sel.effect].masks[1].mode, MaskMode::Subtract);
    }

    #[test]
    fn add_configure_and_clear_object_mask_commands() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let clip_id = s.active_sequence().unwrap().video_tracks[0].items[0].id;
        s.state.selection = vec![clip_id];

        let added = s.execute("masks.addObject", json!({"model": "large"})).unwrap();
        assert_eq!(added["model"], "sam2.1-hiera-large");
        assert!(s.state.selected_mask.is_some());

        s.execute("masks.setObject", json!({"model": "base_plus", "edgeRefine": false})).unwrap();
        let seq = s.active_sequence().unwrap();
        let m = &seq.video_tracks[0].items[0].effect("opacity").unwrap().masks[0];
        let obj = m.object.as_ref().unwrap();
        assert_eq!(obj.model, ObjectMaskModel::BasePlus);
        assert!(!obj.edge_refine);

        let models = s.execute("masks.objectModels", json!({})).unwrap();
        assert_eq!(models["models"].as_array().unwrap().len(), 4);

        // Undo reverts the configure step cleanly.
        s.execute("edit.undo", json!({})).unwrap();
        let seq = s.active_sequence().unwrap();
        let obj = seq.video_tracks[0].items[0].effect("opacity").unwrap().masks[0].object.as_ref().unwrap();
        assert_eq!(obj.model, ObjectMaskModel::Large);
        assert!(obj.edge_refine);
    }
}

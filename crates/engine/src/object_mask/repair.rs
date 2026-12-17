//! Editable contour deltas and motion-compensated, bounded matte corrections.
use super::{
    Arc, BTreeMap, EngineError, ItemId, Mask, MaskMode, MaskSel, Mutex, RasterMaskFrame, Result, Session, Value, active_mask_job, bad, bool_p, json, lock,
    resolve_target, str_p, u64_p,
};
#[cfg(feature = "sam2-color-check")]
use super::{Tick, decode_frame};
use crate::masks::{path_from_json, path_to_json};
use filmcraft_geom::Vec2;
use filmcraft_project::{MaskPath, MaskVertex, ObjectMaskData, Project, mask::MaskCorrection};
type Frame = RasterMaskFrame;

pub const PARAMS: &str = r#"{"clip":id?,"effect":index|id?,"mask":n?,"fromTick":i64,"toTick":i64,"holes":bool?,"smooth":bool?,"temporal":bool?,"seam":0..6?,"motion":bool?,"background":bool?,"usePreview":bool?}"#;
fn invalid(reason: impl Into<String>) -> EngineError {
    bad("masks.correctObject", reason.into())
}
fn valid(f: &Frame) -> bool {
    f.width > 0 && f.height > 0 && f.width <= 4096 && f.height <= 4096 && f.bw <= f.width && f.bh <= f.height
}

/// Follow clockwise pixel boundaries. The fitted outline is a handle for edits only.
/// The original raster remains authoritative everywhere the curve hasn't moved.
pub fn outline(frame: &Frame) -> Option<MaskPath> {
    if !valid(frame) {
        return None;
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let a = frame.decode();
    let mut edges = BTreeMap::<usize, Vec<usize>>::new();
    for (i, &v) in a.iter().enumerate() {
        if v < 128 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let tl = y * (w + 1) + x;
        let bl = tl + w + 1;
        if y == 0 || a[i - w] < 128 {
            edges.entry(tl).or_default().push(tl + 1)
        }
        if x == w - 1 || a[i + 1] < 128 {
            edges.entry(tl + 1).or_default().push(bl + 1)
        }
        if y == h - 1 || a[i + w] < 128 {
            edges.entry(bl + 1).or_default().push(bl)
        }
        if x == 0 || a[i - 1] < 128 {
            edges.entry(bl).or_default().push(tl)
        }
    }
    let mut best = Vec::new();
    let mut largest = 0.;
    while let Some(&start) = edges.keys().next() {
        let mut points = Vec::new();
        let mut i = start;
        while let Some(next) = edges.get_mut(&i) {
            let Some(j) = next.pop() else {
                edges.remove(&i);
                break;
            };
            if next.is_empty() {
                edges.remove(&i);
            }
            points.push(Vec2::new((i % (w + 1)) as f64 / w as f64, (i / (w + 1)) as f64 / h as f64));
            i = j;
            if i == start {
                break;
            }
        }
        let area = points.iter().zip(points.iter().cycle().skip(1)).map(|(a, b)| a.x * b.y - b.x * a.y).sum::<f64>();
        if area > largest {
            best = points;
            largest = area;
        }
    }
    if best.len() < 3 {
        return None;
    }
    let n = best.len().div_ceil(10).clamp(6, 512).min(best.len());
    let point = |k: usize| best[(k % n) * best.len() / n];
    Some(MaskPath { closed: true, vertices: (0..n).map(|k| MaskVertex::smooth(point(k), (point(k + 1) - point(k + n - 1)) * (1. / 6.))).collect() })
}

fn fill(path: &MaskPath, w: usize, h: usize) -> Vec<bool> {
    let points = path.flatten(0.2 / w.max(h) as f64);
    let mut result = vec![false; w * h];
    let mut hits = Vec::new();
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        hits.clear();
        for (a, b) in points.iter().zip(points.iter().cycle().skip(1)) {
            if (a.y > v) != (b.y > v) {
                let u = a.x + (b.x - a.x) * (v - a.y) / (b.y - a.y);
                hits.push(((u * w as f64 - 0.5).ceil() as usize).min(w));
            }
        }
        hits.sort_unstable();
        for span in hits.as_chunks::<2>().0 {
            result[y * w + span[0]..y * w + span[1]].fill(true);
        }
    }
    result
}

#[derive(Clone, Copy, PartialEq)]
struct Target {
    seq: ItemId,
    sel: MaskSel,
}
impl Target {
    fn read(self, pr: &Project) -> Result<&[Mask]> {
        pr.sequence(self.seq)
            .and_then(|q| q.find_item(self.sel.clip))
            .and_then(|(_, it)| it.effects.get(self.sel.effect))
            .map(|e| e.masks.as_slice())
            .ok_or_else(|| invalid("missing clip or effect"))
    }
    fn data(self, pr: &Project) -> Result<&ObjectMaskData> {
        self.read(pr)?.get(self.sel.mask).and_then(|m| m.object.as_ref()).ok_or_else(|| invalid("select an object mask"))
    }
    fn accept(self, s: &mut Session, c: MaskCorrection) -> Result<Value> {
        let stats = summary(&c);
        let label = if c.from == c.to { "Correct Object Mask" } else { "Refine Mask Range" };
        s.edit(label, move |pr, _| {
            let obj = pr
                .sequence_mut(self.seq)
                .and_then(|q| q.find_item_mut(self.sel.clip))
                .and_then(|(_, it)| it.effects.get_mut(self.sel.effect))
                .and_then(|e| e.masks.get_mut(self.sel.mask))
                .and_then(|m| m.object.as_mut())
                .ok_or_else(|| invalid("mask removed"))?;
            if c.operation == "release" {
                obj.pins.remove(&c.from);
            } else if c.from == c.to {
                obj.pins.entry(c.from).or_insert(obj.corrections.len());
            }
            obj.frames.extend(c.after.clone());
            obj.corrections.push(c);
            Ok(())
        })?;
        s.mask_preview = None;
        Ok(stats)
    }
}
fn target(s: &Session, p: &Value) -> Result<(Target, i64)> {
    let (seq, clip, effect, mask, mt) = resolve_target(s, p, "masks.correctObject")?;
    let sel = MaskSel { clip, effect, mask };
    if active_mask_job(s, sel).is_some() {
        return Err(invalid("finish tracking before correcting this mask"));
    }
    let t = Target { seq, sel };
    let obj = t.data(&s.project)?;
    let tick = if let Some(value) = p.get("tick") { value.as_i64().ok_or_else(|| invalid("invalid source tick"))? } else { mt.0 };
    Ok((t, tick_within(obj, tick).ok_or_else(|| invalid("select a tracked frame"))?))
}
pub fn tick_within(obj: &ObjectMaskData, t: i64) -> Option<i64> {
    let (&k, _) = obj.frames.range(..=t).next_back().into_iter().chain(obj.frames.range(t..).next()).min_by_key(|(k, _)| k.abs_diff(t))?;
    let step = obj.sample_ticks.or_else(|| obj.frames.keys().take(2).copied().reduce(|a, b| b.saturating_sub(a))).unwrap_or(1);
    (k.abs_diff(t) <= (step.max(1) / 2) as u64).then_some(k)
}
fn record(obj: &ObjectMaskData, op: &str, from: i64, to: i64) -> MaskCorrection {
    MaskCorrection {
        at_ms: web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64),
        model: obj.model,
        edge_refine: obj.edge_refine,
        from,
        to,
        operation: op.into(),
        path: None,
        reference: None,
        options: json!({}),
        before: BTreeMap::new(),
        after: BTreeMap::new(),
    }
}
fn summary(c: &MaskCorrection) -> Value {
    json!({"operation":c.operation,"fromTick":c.from,"toTick":c.to,"frames":c.after.len(),"options":c.options})
}
pub(super) fn inspect(s: &mut Session, p: &Value) -> Result<Value> {
    let (t, k) = target(s, p)?;
    let obj = t.data(&s.project)?;
    let path = outline(&obj.frames[&k]).as_ref().map(path_to_json);
    Ok(json!({"tick":k,"path":path,"keys":obj.pins.keys().collect::<Vec<_>>(),"history":obj.corrections.iter().map(summary).collect::<Vec<_>>()}))
}
pub(super) fn correct(s: &mut Session, p: &Value) -> Result<Value> {
    let (t, k) = target(s, p)?;
    let obj = t.data(&s.project)?;
    let frame = &obj.frames[&k];
    if !valid(frame) {
        return Err(invalid("invalid mask dimensions"));
    }
    let op = str_p(p, "op").unwrap_or("");
    let mut c = record(obj, op, k, k);
    let mut after = frame.clone();
    match op {
        "hold" => {}
        "release" => {
            if !obj.pins.contains_key(&k) {
                return Err(invalid("no protected correction here"));
            }
        }
        "add" | "erase" | "edit" => {
            let path = p
                .get("path")
                .and_then(path_from_json)
                .filter(|path| path.closed && (3..=2048).contains(&path.len()) && path.components().iter().all(|v| v.abs() <= 4.))
                .ok_or_else(|| invalid("draw a closed path with at least three points"))?;
            let (w, h) = (frame.width as usize, frame.height as usize);
            let shape = fill(&path, w, h);
            let mut pixels = frame.decode();
            if op == "edit" {
                let reference = outline(frame).ok_or_else(|| invalid("no contour to edit"))?;
                let original = fill(&reference, w, h);
                for (i, x) in pixels.iter_mut().enumerate() {
                    if original[i] != shape[i] {
                        *x = if shape[i] { 255 } else { 0 }
                    }
                }
                c.reference = Some(reference);
            } else {
                for (x, inside) in pixels.iter_mut().zip(shape) {
                    if inside {
                        *x = if op == "add" { 255 } else { 0 }
                    }
                }
            }
            c.path = Some(path);
            after = Frame::encode(w as u32, h as u32, &pixels, frame.iou, frame.object_score);
            if &after == frame {
                return Err(invalid("the path did not change the mask"));
            }
        }
        _ => return Err(invalid("use add, erase, edit, hold or release")),
    }
    c.before.insert(k, frame.clone());
    c.after.insert(k, after);
    t.accept(s, c)
}

type Outcome = std::result::Result<MaskCorrection, String>;
pub struct Preview {
    base: Arc<Project>,
    target: Target,
    pub params: Value,
    result: Arc<Mutex<Option<Outcome>>>,
}
impl Preview {
    pub fn matches(&self, s: &Session, sel: MaskSel) -> bool {
        self.target.sel == sel && Some(self.target.seq) == s.state.active_sequence && Arc::ptr_eq(&self.base, &s.project)
    }
    pub fn status(&self) -> Option<std::result::Result<usize, String>> {
        lock(&self.result).as_ref().map(|r| r.as_ref().map(|c| c.after.len()).map_err(Clone::clone))
    }
    pub fn frame(&self, k: i64) -> Option<Frame> {
        lock(&self.result).as_ref()?.as_ref().ok()?.after.get(&k).cloned()
    }
}
pub(super) fn discard(s: &mut Session, _: &Value) -> Result<Value> {
    s.mask_preview = None;
    Ok(json!({"discarded":true}))
}
pub(super) fn preview(s: &mut Session, p: &Value) -> Result<Value> {
    let job = Job::new(s, p)?;
    let draft = Preview { base: s.project.clone(), target: job.t, params: p.clone(), result: Arc::default() };
    if bool_p(p, "background") == Some(true) {
        #[cfg(target_arch = "wasm32")]
        return Err(invalid("background refinement requires the desktop editor"));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let result = Arc::downgrade(&draft.result);
            std::thread::Builder::new()
                .name("mask-refinement".into())
                .spawn(move || {
                    let value = job.run(|| result.strong_count() == 0);
                    if let Some(r) = result.upgrade() {
                        *lock(&r) = Some(value);
                    }
                })
                .map_err(|e| invalid(e.to_string()))?;
            s.mask_preview = Some(draft);
            return Ok(json!({"pending":true}));
        }
    }
    let c = job.run(|| false).map_err(invalid)?;
    let stats = summary(&c);
    *lock(&draft.result) = Some(Ok(c));
    s.mask_preview = Some(draft);
    Ok(stats)
}
pub(super) fn refine(s: &mut Session, p: &Value) -> Result<Value> {
    if bool_p(p, "usePreview") == Some(true) {
        let draft = s.mask_preview.as_ref().ok_or_else(|| invalid("preview again"))?;
        let mut request = draft.params.clone();
        request["tick"] = request["fromTick"].clone();
        let (t, _) = target(s, &request)?;
        if !draft.matches(s, t.sel)
            || t != draft.target
            || ["clip", "effect", "mask", "fromTick", "toTick"].iter().any(|&k| p.get(k).is_some_and(|x| *x != draft.params[k]))
        {
            return Err(invalid("project changed, preview again"));
        }
        let change = lock(&draft.result).clone().ok_or_else(|| invalid("still refining"))?.map_err(invalid)?;
        return t.accept(s, change);
    }
    let job = Job::new(s, p)?;
    let t = job.t;
    t.accept(s, job.run(|| false).map_err(invalid)?)
}

struct Job {
    pr: Arc<Project>,
    t: Target,
    keys: Vec<i64>,
    w: usize,
    h: usize,
    holes: bool,
    smooth: bool,
    temporal: bool,
    seam: usize,
    step: u64,
    #[cfg(feature = "sam2-color-check")]
    source: Option<(filmcraft_media::SharedSource, f32)>,
}
#[derive(Default)]
struct Projection {
    image: Vec<u8>,
    labels: Vec<u8>,
    distance: usize,
    held: bool,
}
impl Projection {
    fn store(&self, w: usize, h: usize) -> (Frame, Frame, usize, bool) {
        let encode = |a: &[u8]| Frame::encode(w as u32, h as u32, a, 0., 0.);
        (encode(&self.image), encode(&self.labels), self.distance, self.held)
    }
}
impl Job {
    fn new(s: &Session, p: &Value) -> Result<Self> {
        let from = p["fromTick"].as_i64().ok_or_else(|| invalid("mark the first good frame"))?;
        let to = p["toTick"].as_i64().ok_or_else(|| invalid("mark the last good frame"))?;
        let mut at = p.clone();
        at["tick"] = json!(from);
        let (t, _) = target(s, &at)?;
        let masks = t.read(&s.project)?;
        let obj = t.data(&s.project)?;
        if from >= to || !obj.frames.contains_key(&from) || !obj.frames.contains_key(&to) {
            return Err(invalid("mark two tracked frames in order"));
        }
        let keys: Vec<_> = obj.frames.range(from..=to).map(|(&k, _)| k).collect();
        if keys.len() < 3 {
            return Err(invalid("leave at least one tracked frame between the marks"));
        }
        let f = &obj.frames[&from];
        let (w, h) = (f.width as usize, f.height as usize);
        if keys.iter().any(|k| {
            let x = &obj.frames[k];
            !valid(x) || x.width != f.width || x.height != f.height
        }) {
            return Err(invalid("inconsistent mask sizes"));
        }
        if w.saturating_mul(h).saturating_mul(keys.len()) > 120_000_000 {
            return Err(invalid("select a shorter range"));
        }
        let seam = u64_p(p, "seam").unwrap_or(0).min(6) as usize;
        if seam > 0 && (t.sel.mask == 0 || masks[..=t.sel.mask].iter().any(|m| m.mode != MaskMode::Add || m.inverted || m.object.is_none())) {
            return Err(invalid("seams require consecutive included object masks"));
        }
        let item = s.active_sequence().and_then(|q| q.find_item(t.sel.clip)).ok_or(EngineError::NoSequence)?.1.item;
        let step = s.project.item(item).map(|it| it.frame_rate().frame_duration().0.max(1) as u64).unwrap_or(1);
        let temporal = bool_p(p, "temporal").unwrap_or(true);
        let motion = bool_p(p, "motion").unwrap_or(cfg!(feature = "sam2-color-check")) && (temporal || obj.pins.range(from..=to).next().is_some());
        #[cfg(not(feature = "sam2-color-check"))]
        if motion {
            return Err(invalid("motion compensation requires a motion-enabled build"));
        }
        #[cfg(feature = "sam2-color-check")]
        let source = if motion {
            let src = s.source(item).ok_or_else(|| invalid("relink media for motion compensation"))?;
            let (sw, sh) = filmcraft_render::source_size(&s.project, item).ok_or_else(|| invalid("no video"))?;
            Some((src, (w.max(h) as f32 / sw.max(sh).max(1) as f32).min(1.)))
        } else {
            None
        };
        Ok(Self {
            pr: s.project.clone(),
            t,
            keys,
            w,
            h,
            holes: bool_p(p, "holes").unwrap_or(true),
            smooth: bool_p(p, "smooth").unwrap_or(true),
            temporal,
            seam,
            step,
            #[cfg(feature = "sam2-color-check")]
            source,
        })
    }
    fn motion(&self) -> bool {
        #[cfg(feature = "sam2-color-check")]
        return self.source.is_some();
        #[cfg(not(feature = "sam2-color-check"))]
        false
    }
    fn colors(&self, _k: i64) -> std::result::Result<Vec<u8>, String> {
        #[cfg(feature = "sam2-color-check")]
        if let Some((src, scale)) = &self.source {
            let (rgba, w, h) = decode_frame(src.as_ref(), Tick(_k), *scale)?;
            if w as usize != self.w || h as usize != self.h {
                return Err("video and mask sizes differ".into());
            }
            return Ok(rgba);
        }
        Ok(Vec::new())
    }
    fn run(&self, cancel: impl Fn() -> bool) -> Outcome {
        let obj = self.t.data(&self.pr).map_err(|e| e.to_string())?;
        let masks = self.t.read(&self.pr).map_err(|e| e.to_string())?;
        let end = self.keys.len() - 1;
        let mut c = record(obj, "range", self.keys[0], self.keys[end]);
        let mut forward = BTreeMap::new();
        let mut held = Vec::new();
        let mut propagated = 0;
        for reverse in [false, true] {
            let mut previous: Option<(i64, Vec<u8>, Vec<u8>, Vec<u8>, usize)> = None;
            for n in 0..=end {
                if cancel() {
                    return Err("cancelled".into());
                }
                let i = if reverse { end - n } else { n };
                let k = self.keys[i];
                let frame = &obj.frames[&k];
                if frame.bw == 0 {
                    previous = None;
                    continue;
                }
                let colors = self.colors(k)?;
                let pixels = frame.decode();
                let mut proj = Projection::default();
                if let Some((pk, old, _rgb, delta, dist)) = previous.take()
                    && pk.abs_diff(k) <= self.step + self.step / 2
                {
                    proj.distance = dist + 1;
                    proj.held = old == pixels;
                    #[cfg(feature = "sam2-color-check")]
                    if !colors.is_empty() {
                        let flow = filmcraft_segment::color_check::edit_motion(&_rgb, &colors, self.h as i32).map_err(|e| e.to_string())?;
                        proj.image = flow.iter().enumerate().map(|(j, &idx)| old.get(idx).copied().unwrap_or(pixels[j])).collect();
                        proj.labels = flow.iter().map(|&idx| delta.get(idx).copied().unwrap_or(0)).collect();
                        gate_edits(&mut proj.labels, &pixels, self.w, self.h);
                    } else {
                        proj.image = old;
                        proj.labels = delta;
                    }
                    #[cfg(not(feature = "sam2-color-check"))]
                    {
                        proj.image = old;
                        proj.labels = delta;
                    }
                }
                if let Some(&idx) = obj.pins.get(&k) {
                    let base = obj.corrections.get(idx).and_then(|v| v.before.get(&k)).ok_or("missing correction reference")?;
                    if !valid(base) || base.width != frame.width || base.height != frame.height {
                        return Err("invalid correction reference".into());
                    }
                    proj.labels = base
                        .decode()
                        .iter()
                        .zip(&pixels)
                        .map(|(&a, &b)| {
                            if a == b {
                                0
                            } else if b >= 128 {
                                1
                            } else {
                                2
                            }
                        })
                        .collect();
                    proj.distance = 0;
                } else if obj.prompts.contains_key(&k) {
                    proj.labels.clear();
                } else if i > 0 && i < end {
                    if !reverse {
                        if !proj.image.is_empty() {
                            forward.insert(k, proj.store(self.w, self.h));
                        }
                    } else {
                        let left = forward
                            .remove(&k)
                            .map(|(a, b, d, h)| Projection { image: a.decode(), labels: b.decode(), distance: d, held: h })
                            .unwrap_or_default();
                        let mut out = pixels.clone();
                        if self.temporal && left.image.len() == out.len() && proj.image.len() == out.len() {
                            if left.held || proj.held {
                                held.push(k);
                            }
                            // Do not treat a repeated mask as an independent vote.
                            // If motion supports a change on both sides it is safe
                            // to update it. A static hold should stay exactly still.
                            for (j, x) in out.iter_mut().enumerate() {
                                let v = left.image[j] >= 128;
                                if v == (proj.image[j] >= 128) && v != (*x >= 128) {
                                    *x = if v { 255 } else { 0 }
                                }
                            }
                        }

                        if self.seam > 0 {
                            for other in &masks[..self.t.sel.mask] {
                                if let Some(a) = other.object.as_ref().and_then(|o| o.frames.get(&k))
                                    && valid(a)
                                    && a.width == frame.width
                                    && a.height == frame.height
                                    && a.bw > 0
                                {
                                    join(&mut out, &a.decode(), self.w, self.h, self.seam);
                                }
                            }
                        }
                        let (near, far) = if left.distance <= proj.distance { (&left, &proj) } else { (&proj, &left) };
                        let mut applied = false;
                        for (j, x) in out.iter_mut().enumerate() {
                            let label = near.labels.get(j).copied().filter(|&v| v != 0).or_else(|| far.labels.get(j).copied()).unwrap_or(0);
                            if label != 0 {
                                *x = if label == 1 { 255 } else { 0 };
                                applied = true;
                            }
                        }
                        let static_hold = self.temporal && left.held && proj.held && out == pixels;
                        if self.holes && !static_hold {
                            holes(&mut out, self.w, self.h);
                        }
                        if self.smooth && !static_hold {
                            smooth(&mut out, self.w, self.h);
                        }
                        propagated += usize::from(applied);
                        if out != pixels {
                            c.before.insert(k, frame.clone());
                            c.after.insert(k, Frame::encode(self.w as u32, self.h as u32, &out, frame.iou, frame.object_score));
                        }
                    }
                }
                previous = Some((k, pixels, colors, proj.labels, proj.distance));
            }
        }
        c.options = json!({"holes":self.holes,"smooth":self.smooth,"temporal":self.temporal,"seam":self.seam,"motion":self.motion(),"repeated":held.len(),"repeatTicks":held,"propagated":propagated,"sourceFrameTicks":self.step,"version":1});
        Ok(c)
    }
}

// A correction must have coherent local support. Reject an isolated projected
// patch in clear background or a cut floating inside a solid foreground.
#[cfg(any(feature = "sam2-color-check", test))]
fn gate_edits(labels: &mut [u8], matte: &[u8], w: usize, h: usize) {
    let incoming = labels.to_vec();
    for (i, x) in labels.iter_mut().enumerate() {
        if *x == 0 {
            continue;
        }
        let (cx, cy) = (i % w, i / w);
        let mut agree = 0;
        let mut support = 0;
        for y in cy.saturating_sub(2)..=(cy + 2).min(h - 1) {
            for j in y * w + cx.saturating_sub(2)..=y * w + (cx + 2).min(w - 1) {
                agree += usize::from(incoming[j] == *x);
                support += usize::from((matte[j] >= 128) == (*x == 1));
            }
        }
        if agree < 9 || support < 5 {
            *x = 0;
        }
    }
}

// Only bounded holes qualify. Open background between an arm and the body stays open.
fn holes(a: &mut [u8], w: usize, h: usize) {
    let mut seen = vec![false; a.len()];
    let mut region = Vec::new();
    for start in 0..a.len() {
        if a[start] >= 128 || seen[start] {
            continue;
        }
        region.clear();
        region.push(start);
        seen[start] = true;
        let mut at = 0;
        let mut border = false;
        while at < region.len() {
            let i = region[at];
            at += 1;
            let x = i % w;
            border |= x == 0 || x + 1 == w || i < w || i >= w * (h - 1);
            for j in [i.wrapping_sub(1), i + 1, i.wrapping_sub(w), i + w] {
                if j < a.len() && (j % w).abs_diff(x) <= 1 && !seen[j] && a[j] < 128 {
                    seen[j] = true;
                    region.push(j);
                }
            }
        }
        if !border && region.len() <= 48 {
            for &i in &region {
                a[i] = 255;
            }
        }
    }
}
// A high majority threshold preserves narrow lines. Work on coverage, never feather.
fn smooth(a: &mut [u8], w: usize, h: usize) {
    let original = a.to_vec();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let count = [i - w, i, i + w].iter().flat_map(|&k| &original[k - 1..=k + 1]).filter(|&&v| v >= 128).count();
            if count >= 6 && a[i] < 128 {
                a[i] = 255
            }
            if count <= 2 && a[i] >= 128 {
                a[i] = 0
            }
        }
    }
}
// Bridge a short gap only along a ray from one inclusion to the other.
// Do not grow the exterior or use freshly filled pixels to extend the search.
fn join(a: &mut [u8], b: &[u8], w: usize, h: usize, r: usize) {
    let original = a.to_vec();
    for (i, &v) in original.iter().enumerate() {
        if v < 128 || b[i] >= 128 {
            continue;
        }
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let mut gap = [0usize; 6];
            for d in 1..=r + 1 {
                let x = (i % w) as i32 + dx * d as i32;
                let y = (i / w) as i32 + dy * d as i32;
                if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                    break;
                }
                let j = y as usize * w + x as usize;
                if b[j] >= 128 {
                    for &k in &gap[..d - 1] {
                        a[k] = 255;
                    }
                    break;
                }
                if original[j] >= 128 || d > r {
                    break;
                }
                gap[d - 1] = j;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Session, Target) {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let seq = s.state.active_sequence.unwrap();
        let clip = s.active_sequence().unwrap().video_tracks[0].items[0].id;
        s.state.selection = vec![clip];
        s.execute("masks.addObject", json!({})).unwrap();
        let sel = s.state.selected_mask.unwrap();
        s.edit("Seed", |pr, _| {
            let obj = pr.sequence_mut(seq).unwrap().video_tracks[0].items[0].effects[sel.effect].masks[0].object.as_mut().unwrap();
            for k in 0..10 {
                let mut pixels = vec![0; 24 * 18];
                if k != 6 {
                    for y in 4..14 {
                        pixels[y * 24 + 6..y * 24 + 17].fill(255);
                    }
                    pixels[10 * 24 + 10] = 0;
                }
                obj.frames.insert(k, Frame::encode(24, 18, &pixels, 0.7, 4.));
            }
            Ok(())
        })
        .unwrap();
        (s, Target { seq, sel })
    }
    #[test]
    fn correction_round_trip_range_boundaries_and_undo() {
        let (mut s, t) = fixture();
        let get = |s: &Session| t.data(&s.project).unwrap().clone();
        let original = get(&s);
        let p = json!({"op":"erase","tick":3,"path":[[0.2,0.2],[0.4,0.2],[0.4,0.5],[0.2,0.5]]});
        s.execute("masks.correctObject", p).unwrap();
        let before = get(&s);
        let range = json!({"fromTick":1,"toTick":8,"motion":false,"smooth":false,"holes":false,"temporal":false});
        s.execute("masks.previewRange", range.clone()).unwrap();
        assert_eq!(before, get(&s));
        s.execute("masks.discardPreview", json!({})).unwrap();
        assert!(s.execute("masks.refineRange", json!({"usePreview":true})).is_err());
        s.execute("masks.previewRange", range).unwrap();
        s.execute("masks.refineRange", json!({"usePreview":true})).unwrap();
        let after = get(&s);
        for k in [0, 1, 3, 6, 7, 8, 9] {
            assert_eq!(after.frames[&k], before.frames[&k]);
        }
        for k in [2, 4, 5] {
            assert_eq!(after.frames[&k], before.frames[&3]);
        }
        let saved = serde_json::to_string(&after).unwrap();
        let reloaded: ObjectMaskData = serde_json::from_str(&saved).unwrap();
        assert_eq!(reloaded, after);
        assert_eq!(reloaded.corrections[0].before[&3], original.frames[&3]);
        s.undo().unwrap();
        assert_eq!(before, get(&s));
        s.undo().unwrap();
        assert_eq!(original, get(&s));
        s.redo().unwrap();
        s.redo().unwrap();
        assert_eq!(after, get(&s));
    }
    #[test]
    fn moved_curve_preserves_unrelated_hole_and_invalidates_draft() {
        let (mut s, t) = fixture();
        s.execute("masks.previewRange", json!({"fromTick":0,"toTick":5,"motion":false})).unwrap();
        let mut path = outline(&t.data(&s.project).unwrap().frames[&2]).unwrap();
        path.vertices[0].p.x = 0.01;
        s.execute("masks.correctObject", json!({"op":"edit","tick":2,"path":path_to_json(&path)})).unwrap();
        let obj = t.data(&s.project).unwrap();
        assert_ne!(obj.frames[&2], obj.frames[&1]);
        assert_eq!(obj.frames[&2].decode()[10 * 24 + 10], 0);
        assert!(s.execute("masks.refineRange", json!({"usePreview":true})).is_err());
        s.execute("masks.refineRange", json!({"fromTick":0,"toTick":5,"motion":false})).unwrap();
        let obj = t.data(&s.project).unwrap();
        assert_eq!(obj.frames[&2].decode()[10 * 24 + 10], 0);
        assert!(obj.frames[&3].decode()[10 * 24 + 10] > 0);
    }
    #[test]
    fn static_hold_is_logged_without_changing_its_edge() {
        let (mut s, t) = fixture();
        let before = t.data(&s.project).unwrap().frames.clone();
        let result = s.execute("masks.refineRange", json!({"fromTick":0,"toTick":4,"motion":false})).unwrap();
        assert_eq!(t.data(&s.project).unwrap().frames, before);
        assert_eq!(result["options"]["repeatTicks"], json!([3, 2, 1]));
    }

    #[test]
    fn projected_changes_cannot_float_in_the_background_or_puncture_a_solid_region() {
        let mut a = vec![0; 20 * 12];
        for y in 0..12 {
            a[y * 20 + 10..y * 20 + 20].fill(255);
        }
        let mut labels = vec![1; a.len()];
        gate_edits(&mut labels, &a, 20, 12);
        assert_eq!(labels[5 * 20 + 4], 0);
        assert_eq!(labels[5 * 20 + 9], 1);
        labels.fill(2);
        gate_edits(&mut labels, &a, 20, 12);
        assert_eq!(labels[5 * 20 + 14], 0);
        assert_eq!(labels[5 * 20 + 10], 2);
    }

    #[test]
    fn bridge_is_bounded_and_never_grows_the_free_edge() {
        let mut a = vec![0, 255, 255, 0, 0, 0, 0, 0, 0];
        let b = [0, 0, 0, 0, 0, 255, 255, 0, 0];
        let before = a.clone();
        join(&mut a, &b, 9, 1, 1);
        assert_eq!(a, before);
        join(&mut a, &b, 9, 1, 2);
        assert_eq!(a, [0, 255, 255, 255, 255, 0, 0, 0, 0]);
    }
}

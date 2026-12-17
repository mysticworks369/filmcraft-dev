//! End-to-end real-weights SAM 2.1 smoke & benchmark test.
//!
//! Usage:
//!   cargo run --release -p filmcraft-segment --features sam2,download --example sam2_smoke -- <models_dir> [tiny|small|base_plus|large]

use std::path::PathBuf;
use std::time::Instant;

use filmcraft_segment::models::{self, ModelVariant};
use filmcraft_segment::prompts::Prompt;
use filmcraft_segment::sam2::Sam2Model;

fn synth_scene(w: u32, h: u32, cx: f32, cy: f32, r: f32) -> (Vec<u8>, Vec<bool>) {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let mut gt = vec![false; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let inside = dx * dx + dy * dy <= r * r;
            gt[idx] = inside;
            let px = idx * 4;
            if inside {
                // Solid warm orange subject with clean high-contrast boundary.
                rgba[px] = 240;
                rgba[px + 1] = 128;
                rgba[px + 2] = 32;
                rgba[px + 3] = 255;
            } else {
                // Dark cool slate background with soft horizontal gradient.
                rgba[px] = 22 + ((x * 18) / w) as u8;
                rgba[px + 1] = 34 + ((y * 20) / h) as u8;
                rgba[px + 2] = 56;
                rgba[px + 3] = 255;
            }
        }
    }
    (rgba, gt)
}

fn iou(alpha: &[u8], gt: &[bool]) -> f32 {
    let mut inter = 0usize;
    let mut uni = 0usize;
    for (&a, &g) in alpha.iter().zip(gt.iter()) {
        let p = a >= 128;
        if p && g {
            inter += 1;
        }
        if p || g {
            uni += 1;
        }
    }
    if uni == 0 { 0.0 } else { inter as f32 / uni as f32 }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let models_dir = PathBuf::from(args.next().unwrap_or_else(|| "/tmp/filmcraft-sam2-models".into()));
    let variant_name = args.next().unwrap_or_else(|| "tiny".into());
    let variant = ModelVariant::from_name(&variant_name).expect("valid variant: tiny|small|base_plus|large");
    let info = variant.info();

    println!("Model: {} ({:.1} MB)", info.name, info.size() as f64 / 1_048_576.0);
    if !models::installed(&models_dir, info) {
        println!("Downloading into {} ...", models_dir.display());
        let t0 = Instant::now();
        models::download(&models_dir, info, &mut |done, total, file| {
            if done == total || done.is_multiple_of(16 * 1024 * 1024) {
                eprintln!("  {file}: {:.1} / {:.1} MB", done as f64 / 1_048_576.0, total as f64 / 1_048_576.0);
            }
            true
        })
        .expect("download SAM 2.1 weights");
        println!("Downloaded + SHA-256 verified in {:.1}s", t0.elapsed().as_secs_f64());
    }

    let t_load = Instant::now();
    let model = Sam2Model::load(&models_dir, variant).expect("load SAM 2.1 model");
    println!("Loaded safetensors in {:.2}s", t_load.elapsed().as_secs_f64());

    let (w, h) = (320u32, 240u32);
    let (rgba0, gt0) = synth_scene(w, h, 140.0, 120.0, 48.0);
    let (rgba1, gt1) = synth_scene(w, h, 175.0, 125.0, 48.0);

    let t_enc0 = Instant::now();
    let enc0 = model.encode_rgba8(&rgba0, w, h).expect("encode frame 0");
    println!("Frame 0 Hiera+FPN encode: {:.3}s", t_enc0.elapsed().as_secs_f64());

    // 1. Single positive click at center of orange disc.
    let t_dec = Instant::now();
    let (m_click, _mem_click) = model
        .segment_prompted(&enc0, 0, &[Prompt::Point { x: 140.0 / w as f32, y: 120.0 / h as f32, positive: true }], None, Some((&rgba0, w, h)), true)
        .expect("segment click");
    let click_iou = iou(&m_click.alpha, &gt0);
    let click_pos = m_click.alpha.iter().filter(|&&v| v >= 128).count();
    let gt0_pos = gt0.iter().filter(|&&b| b).count();
    println!(
        "Single click: {:.3}s | pred_iou={:.3} | obj_score={:.2} | real_iou={:.3} | area={click_pos}/{gt0_pos}",
        t_dec.elapsed().as_secs_f64(),
        m_click.iou_score,
        m_click.object_score,
        click_iou
    );

    // 1b. Box-only (NO dense mask prompt!) around the orange disc.
    let t_box = Instant::now();
    let (m_box, mem_box) = model
        .segment_prompted(
            &enc0,
            0,
            &[Prompt::Box { x0: 88.0 / w as f32, y0: 68.0 / h as f32, x1: 192.0 / w as f32, y1: 172.0 / h as f32 }],
            None,
            Some((&rgba0, w, h)),
            true,
        )
        .expect("segment box");
    let box_iou = iou(&m_box.alpha, &gt0);
    println!(
        "Box only: {:.3}s | pred_iou={:.3} | obj_score={:.2} | real_iou={:.3}",
        t_box.elapsed().as_secs_f64(),
        m_box.iou_score,
        m_box.object_score,
        box_iou
    );

    // 2. Freehand Lasso around the orange disc.
    let lasso = vec![
        [80.0 / w as f32, 65.0 / h as f32],
        [200.0 / w as f32, 65.0 / h as f32],
        [205.0 / w as f32, 175.0 / h as f32],
        [80.0 / w as f32, 175.0 / h as f32],
    ];
    let t_lasso = Instant::now();
    let (m_lasso, mem_lasso) =
        model.segment_prompted(&enc0, 0, &[Prompt::Lasso { points: lasso, positive: true }], None, Some((&rgba0, w, h)), true).expect("segment lasso");
    let lasso_iou = iou(&m_lasso.alpha, &gt0);
    println!(
        "Lasso decode+guided: {:.3}s | pred_iou={:.3} | obj_score={:.2} | real_iou={:.3}",
        t_lasso.elapsed().as_secs_f64(),
        m_lasso.iou_score,
        m_lasso.object_score,
        lasso_iou
    );

    // 3. Temporal memory-bank tracking on shifted Frame 1 (NO prompts!) seeded from mem_box & mem_lasso.
    let t_enc1 = Instant::now();
    let enc1 = model.encode_rgba8(&rgba1, w, h).expect("encode frame 1");
    println!("Frame 1 Hiera+FPN encode: {:.3}s", t_enc1.elapsed().as_secs_f64());
    let t_box_track = Instant::now();
    let (m_track_box, _) = model.track_frame(&enc1, 1, &[mem_box], Some((&rgba1, w, h)), true).expect("track frame 1 (box)");
    let box_track_secs = t_box_track.elapsed().as_secs_f64();
    let t_lasso_track = Instant::now();
    let (m_track_lasso, _) = model.track_frame(&enc1, 1, &[mem_lasso], Some((&rgba1, w, h)), true).expect("track frame 1 (lasso)");
    let lasso_track_secs = t_lasso_track.elapsed().as_secs_f64();
    let track_box_iou = iou(&m_track_box.alpha, &gt1);
    let track_lasso_iou = iou(&m_track_lasso.alpha, &gt1);
    println!(
        "Frame 1 track (from box): {:.3}s | pred_iou={:.3} | obj_score={:.2} | real_iou={:.3}",
        box_track_secs, m_track_box.iou_score, m_track_box.object_score, track_box_iou
    );
    println!(
        "Frame 1 track (from lasso): {lasso_track_secs:.3}s | pred_iou={:.3} | obj_score={:.2} | real_iou={:.3}",
        m_track_lasso.iou_score, m_track_lasso.object_score, track_lasso_iou
    );

    assert!(click_iou > 0.85, "click IoU too low: {click_iou}");
    assert!(box_iou > 0.85, "box IoU too low: {box_iou}");
    assert!(lasso_iou > 0.85, "lasso IoU too low: {lasso_iou}");
    assert!(track_box_iou > 0.80, "tracked frame 1 IoU too low: {track_box_iou}");
    assert!(track_lasso_iou > 0.80, "lasso-seeded tracking IoU too low: {track_lasso_iou}");
    println!("ALL SAM 2.1 REAL-WEIGHTS CHECKS PASSED!");
}

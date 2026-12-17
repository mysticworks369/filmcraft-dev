//! High-level SAM 2.1 model loader, single-frame prompt segmentation, and streaming temporal
//! video tracker (forward & backward with memory bank and pinned correction frames).

pub mod config;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod coreml;

/// Single-use reply for an image prepared concurrently with a temporal decode.
pub struct PreparedImage {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    ticket: coreml::Ticket,
}
pub mod hiera;
pub mod mask_decoder;
pub mod memory;
pub mod prompt_encoder;

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Linear, VarBuilder};

use crate::guided::refine_matte_rgba8;
use crate::models::{self, ModelVariant};
use crate::prompts::{MASK_GRID, Prompt, prepare_prompts};
use crate::{FrameMask, SegmentError};

use config::Sam2Config;
use hiera::{VisionEncoder, VisionFeatures};
use mask_decoder::{MaskDecoder, ThreeLayerMlp};
use memory::{MemoryAttention, MemoryEncoder};
use prompt_encoder::{PromptEncoder, sine_position_embedding_1d, sine_position_embedding_2d};

const INPUT_SIZE: usize = 1024;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

fn merr(e: candle_core::Error) -> SegmentError {
    SegmentError::Model(e.to_string())
}

/// Cached VisionEncoder output for a single video frame so repeated clicks/edits on the same
/// frame only re-run the lightweight prompt encoder + mask decoder.
#[derive(Clone)]
pub struct EncodedFrame {
    pub features: VisionFeatures,
    pub src_width: u32,
    pub src_height: u32,
}

/// One frame's entry in the SAM 2.1 temporal memory bank.
#[derive(Clone)]
pub struct MemoryEntry {
    /// Source media tick (or monotonic frame index) where this memory came from.
    pub frame_index: i64,
    /// Spatial memory features `[1, 64, 64, 64]`.
    pub maskmem_features: Tensor,
    /// Projected object pointer `[1, 256]`.
    pub object_pointer: Tensor,
    /// True for user-prompted/corrected keyframes (always pinned in memory); false for auto-tracked frames.
    pub is_conditioned: bool,
}

/// Complete SAM 2.1 Video Model (supports Tiny, Small, Base+, and Large via [`Sam2Config`]).
pub struct Sam2Model {
    pub variant: ModelVariant,
    pub cfg: Sam2Config,
    device: Device,
    vision_encoder: VisionEncoder,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    coreml: Option<coreml::Encoder>,
    prompt_encoder: PromptEncoder,
    mask_decoder: MaskDecoder,
    memory_encoder: MemoryEncoder,
    memory_attention: MemoryAttention,
    object_pointer_proj: ThreeLayerMlp,
    no_memory_embedding: Tensor,
    no_object_pointer: Tensor,
    memory_temporal_pos_enc: Tensor,
    temporal_pos_proj: Linear,
    occlusion_spatial_emb: Tensor,
    /// Precomputed 2D sinusoidal PE `[1, 256, 64, 64]` for query_pos in MemoryAttention.
    sine_pe_256: Tensor,
    /// Precomputed 2D sinusoidal PE `[1, 64, 64, 64]` for memory_pos in MemoryAttention.
    sine_pe_64: Tensor,
    /// Precomputed dense PE `[1, 256, 64, 64]` for MaskDecoder.
    dense_pe: Tensor,
}

impl Sam2Model {
    /// Load a downloaded SAM 2.1 checkpoint from `<models_dir>/<variant_id>/` after verifying
    /// every pinned file's SHA-256.
    pub fn load(models_dir: &Path, variant: ModelVariant) -> Result<Self, SegmentError> {
        let info = variant.info();
        if !models::installed(models_dir, info) {
            return Err(SegmentError::NotInstalled(info.id.to_string()));
        }
        let dir = models::model_dir(models_dir, info);
        let cfg_bytes = std::fs::read(dir.join("config.json"))?;
        let cfg: Sam2Config = serde_json::from_slice(&cfg_bytes).map_err(|e| SegmentError::Model(format!("config.json: {e}")))?;
        let weights = std::fs::read(dir.join("model.safetensors"))?;
        let model = Self::from_weights(variant, cfg, weights)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if variant == ModelVariant::BasePlus && model.device.is_metal() && std::env::var_os("FILMCRAFT_SAM2_ENCODER").is_none_or(|v| v != "metal") {
            let path = dir.join("coreml-v1");
            if path.is_dir() {
                let mut model = model;
                match coreml::Encoder::open(&path) {
                    Ok(encoder) => model.coreml = Some(encoder),
                    Err(e) => eprintln!("Core ML unavailable ({e}). Using Metal."),
                }
                return Ok(model);
            }
        }
        Ok(model)
    }

    /// Construct from in-memory safetensors bytes (pure Rust, zero `unsafe`).
    pub fn from_weights(variant: ModelVariant, cfg: Sam2Config, weights: Vec<u8>) -> Result<Self, SegmentError> {
        let device = Device::metal_if_available(0).unwrap_or(Device::Cpu);
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, &device).map_err(merr)?;
        Self::build(variant, cfg, device, vb).map_err(merr)
    }

    /// Construct a zero-initialized model for unit testing shapes and forward passes without weights.
    #[cfg(test)]
    pub fn zeros(variant: ModelVariant) -> Result<Self, SegmentError> {
        let device = Device::Cpu;
        let cfg = Sam2Config::for_variant(variant);
        let vb = VarBuilder::zeros(DType::F32, &device);
        Self::build(variant, cfg, device, vb).map_err(merr)
    }

    fn build(variant: ModelVariant, cfg: Sam2Config, device: Device, vb: VarBuilder) -> candle_core::Result<Self> {
        let vision_encoder = VisionEncoder::new(&cfg.vision_config, vb.pp("vision_encoder"))?;
        let prompt_encoder = PromptEncoder::new(&cfg.prompt_encoder_config, vb.pp("prompt_encoder"))?;
        let mask_decoder = MaskDecoder::new(&cfg.mask_decoder_config, vb.pp("mask_decoder"))?;
        let memory_encoder = MemoryEncoder::new(&cfg, vb.pp("memory_encoder"))?;
        let memory_attention = MemoryAttention::new(&cfg, &device, vb.pp("memory_attention"))?;
        let d = cfg.memory_attention_hidden_size;
        let mem_ch = cfg.memory_encoder_output_channels;
        let object_pointer_proj = ThreeLayerMlp::new(d, d, d, vb.pp("object_pointer_proj"))?;
        let no_memory_embedding = vb.get((1, 1, d), "no_memory_embedding")?;
        let no_object_pointer = vb.get((1, d), "no_object_pointer")?;
        let memory_temporal_pos_enc = vb.get((cfg.num_maskmem, 1, 1, mem_ch), "memory_temporal_positional_encoding")?;
        let temporal_pos_proj = candle_nn::linear(d, mem_ch, vb.pp("temporal_positional_encoding_projection_layer"))?;
        let occlusion_spatial_emb = vb.get((1, mem_ch), "occlusion_spatial_embedding_parameter")?;

        let sine_pe_256 = sine_position_embedding_2d(64, 64, d / 2, &device)?;
        let sine_pe_64 = sine_position_embedding_2d(64, 64, mem_ch / 2, &device)?;
        let dense_pe = prompt_encoder.dense_pe()?;

        Ok(Self {
            variant,
            cfg,
            device,
            vision_encoder,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            coreml: None,
            prompt_encoder,
            mask_decoder,
            memory_encoder,
            memory_attention,
            object_pointer_proj,
            no_memory_embedding,
            no_object_pointer,
            memory_temporal_pos_enc,
            temporal_pos_proj,
            occlusion_spatial_emb,
            sine_pe_256,
            sine_pe_64,
            dense_pe,
        })
    }

    /// Preprocess an RGBA8 video frame to `1024 × 1024` ImageNet-normalized NCHW tensor and run
    /// the Hiera vision encoder + FPN neck.
    pub fn encode_rgba8(&self, rgba: &[u8], width: u32, height: u32) -> Result<EncodedFrame, SegmentError> {
        self.finish_image(self.prepare_image(rgba, width, height), rgba, width, height)
    }

    pub fn encoder_name(&self) -> &'static str {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.coreml.as_ref().is_some_and(coreml::Encoder::active) {
            return "Core ML CPU + GPU";
        }
        if self.device.is_metal() { "Metal" } else { "CPU" }
    }
    pub fn prepare_image(&self, rgba: &[u8], width: u32, height: u32) -> Option<PreparedImage> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(encoder) = &self.coreml {
            return encoder.submit(rgba, width, height).map(|ticket| PreparedImage { ticket });
        }
        let _ = (rgba, width, height);
        None
    }

    /// On a missing or failed prediction, retry the same unmodified input on the standard backend.
    pub fn finish_image(&self, prepared: Option<PreparedImage>, rgba: &[u8], width: u32, height: u32) -> Result<EncodedFrame, SegmentError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let (Some(encoder), Some(prepared)) = (&self.coreml, prepared)
            && let Some(features) = encoder.finish(prepared.ticket, &self.device)
        {
            return Ok(EncodedFrame { features, src_width: width, src_height: height });
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let _ = prepared;
        let tensor = preprocess_rgba8_to_1024(rgba, width as usize, height as usize, &self.device).map_err(merr)?;
        let features = self.vision_encoder.forward(&tensor).map_err(merr)?;
        Ok(EncodedFrame { features, src_width: width, src_height: height })
    }

    /// Segment a user-prompted frame (clicks / box / freehand lasso) and produce both the alpha
    /// matte and a conditioned [`MemoryEntry`] ready to seed temporal tracking.
    pub fn segment_prompted(
        &self,
        frame: &EncodedFrame,
        frame_index: i64,
        prompts: &[Prompt],
        prev_logits: Option<&[f32]>,
        guide_rgba: Option<(&[u8], u32, u32)>,
        edge_refine: bool,
    ) -> Result<(FrameMask, MemoryEntry), SegmentError> {
        let ep = prepare_prompts(prompts, prev_logits);
        // Single ambiguous click without box/mask uses multimask; multiple prompts or box/lasso use single best mask.
        let non_pad_pts = ep.labels.iter().filter(|&&l| l >= 0).count();
        let multimask = !ep.has_box && ep.mask_logits.is_none() && non_pad_pts <= 1;

        // Add no_memory_embedding to conditioned frame features (exact SAM 2.1 conditioning path).
        let no_mem = self.no_memory_embedding.reshape((1, 256, 1, 1)).map_err(merr)?;
        let pix_feat = frame.features.feat_s2.broadcast_add(&no_mem).map_err(merr)?;

        let (sparse, dense) = self.prompt_encoder.forward(Some(&ep), &self.device).map_err(merr)?;
        let decoded = self
            .mask_decoder
            .forward(&pix_feat, (&frame.features.feat_s0, &frame.features.feat_s1), &self.dense_pe, (&sparse, &dense), multimask)
            .map_err(merr)?;

        let mem = self.encode_memory(frame, frame_index, &decoded, true).map_err(merr)?;
        let mask = build_frame_mask(&decoded, guide_rgba, edge_refine).map_err(merr)?;
        Ok((mask, mem))
    }

    /// Track the object into an unprompted frame using the SAM 2.1 temporal memory bank
    /// (conditioned frames + up to 6 most-recent tracked frames + up to 16 object pointers).
    pub fn track_frame(
        &self,
        frame: &EncodedFrame,
        frame_index: i64,
        memory_bank: &[MemoryEntry],
        guide_rgba: Option<(&[u8], u32, u32)>,
        edge_refine: bool,
    ) -> Result<(FrameMask, MemoryEntry), SegmentError> {
        let pix_feat = self.attend_memory(&frame.features.feat_s2, frame_index, memory_bank).map_err(merr)?;
        let (sparse, dense) = self.prompt_encoder.forward(None, &self.device).map_err(merr)?;
        let decoded =
            self.mask_decoder.forward(&pix_feat, (&frame.features.feat_s0, &frame.features.feat_s1), &self.dense_pe, (&sparse, &dense), true).map_err(merr)?;

        let mem = self.encode_memory(frame, frame_index, &decoded, false).map_err(merr)?;
        let mask = build_frame_mask(&decoded, guide_rgba, edge_refine).map_err(merr)?;
        Ok((mask, mem))
    }

    fn encode_memory(
        &self,
        frame: &EncodedFrame,
        frame_index: i64,
        decoded: &mask_decoder::DecodedMask,
        is_conditioned: bool,
    ) -> candle_core::Result<MemoryEntry> {
        let mut maskmem_features = self.memory_encoder.forward(&frame.features.feat_s2, &decoded.best_mask_logits)?;
        let occluded = decoded.object_score <= 0.0;
        let object_pointer = if occluded {
            if self.cfg.enable_occlusion_spatial_embedding {
                let occ = self.occlusion_spatial_emb.reshape((1, 64, 1, 1))?;
                maskmem_features = maskmem_features.broadcast_add(&occ)?;
            }
            self.no_object_pointer.clone()
        } else {
            self.object_pointer_proj.forward(&decoded.mask_token_out)?
        };
        Ok(MemoryEntry { frame_index, maskmem_features, object_pointer, is_conditioned })
    }

    fn attend_memory(&self, feat_s2: &Tensor, frame_index: i64, memory_bank: &[MemoryEntry]) -> candle_core::Result<Tensor> {
        if memory_bank.is_empty() {
            let no_mem = self.no_memory_embedding.reshape((1, 256, 1, 1))?;
            return feat_s2.broadcast_add(&no_mem);
        }

        let num_maskmem = self.cfg.num_maskmem;
        let max_recent = num_maskmem.saturating_sub(1);

        // Select conditioned frames (all) + up to `max_recent` closest non-conditioned frames.
        let mut cond: Vec<&MemoryEntry> = memory_bank.iter().filter(|m| m.is_conditioned).collect();
        cond.sort_by_key(|m| (m.frame_index - frame_index).abs());
        cond.truncate(4);

        let mut recent: Vec<&MemoryEntry> = memory_bank.iter().filter(|m| !m.is_conditioned).collect();
        recent.sort_by_key(|m| (m.frame_index - frame_index).abs());
        recent.truncate(max_recent);

        let sin_flat = self.sine_pe_64.reshape((1, 64, 4096))?.transpose(1, 2)?.contiguous()?; // [1, 4096, 64]
        let mut mem_tokens: Vec<Tensor> = Vec::new();
        let mut mem_pos: Vec<Tensor> = Vec::new();

        // Conditioned memories use temporal slot `num_maskmem - 1` (t_pos = 0).
        let cond_tpos = self.memory_temporal_pos_enc.i((num_maskmem - 1, .., .., ..))?.reshape((1, 1, 64))?;
        for entry in &cond {
            let flat = entry.maskmem_features.reshape((1, 64, 4096))?.transpose(1, 2)?.contiguous()?;
            mem_tokens.push(flat);
            mem_pos.push(sin_flat.broadcast_add(&cond_tpos)?);
        }

        // Recent non-conditioned memories use temporal slots `num_maskmem - 1 - t_pos` (`t_pos = 1..=max_recent`).
        for (idx, entry) in recent.iter().enumerate() {
            let slot = (num_maskmem - 1).saturating_sub(idx + 1);
            let tpos = self.memory_temporal_pos_enc.i((slot, .., .., ..))?.reshape((1, 1, 64))?;
            let flat = entry.maskmem_features.reshape((1, 64, 4096))?.transpose(1, 2)?.contiguous()?;
            mem_tokens.push(flat);
            mem_pos.push(sin_flat.broadcast_add(&tpos)?);
        }

        // Object pointers (each [1, 256] split into 4 tokens of 64 dims) + temporal sin PE.
        let mut ptr_entries: Vec<&MemoryEntry> = memory_bank.iter().collect();
        ptr_entries.sort_by_key(|m| (m.frame_index - frame_index).abs());
        ptr_entries.truncate(self.cfg.max_object_pointers_in_encoder);

        let num_ptr_tokens = ptr_entries.len() * 4;
        if !ptr_entries.is_empty() {
            let max_diff = (self.cfg.max_object_pointers_in_encoder.saturating_sub(1)).max(1) as f32;
            let diffs: Vec<f32> = ptr_entries.iter().map(|e| (frame_index - e.frame_index).abs() as f32 / max_diff).collect();
            let pos_1d = sine_position_embedding_1d(&diffs, 256, &self.device)?;
            let pos_proj = self.temporal_pos_proj.forward(&pos_1d)?; // [N_ptr, 64]
            for (i, entry) in ptr_entries.iter().enumerate() {
                let split_ptr = entry.object_pointer.reshape((1, 4, 64))?;
                mem_tokens.push(split_ptr);
                let p = if self.cfg.enable_temporal_pos_encoding_for_object_pointers {
                    pos_proj.narrow(0, i, 1)?.unsqueeze(1)?.repeat((1, 4, 1))?
                } else {
                    Tensor::zeros((1, 4, 64), DType::F32, &self.device)?
                };
                mem_pos.push(p);
            }
        }

        let memory = Tensor::cat(&mem_tokens, 1)?;
        let memory_pos = Tensor::cat(&mem_pos, 1)?;
        let curr = feat_s2.reshape((1, 256, 4096))?.transpose(1, 2)?.contiguous()?;
        let query_pos = self.sine_pe_256.reshape((1, 256, 4096))?.transpose(1, 2)?.contiguous()?;
        let out = self.memory_attention.forward(&curr, &memory, &query_pos, &memory_pos, num_ptr_tokens)?;
        out.transpose(1, 2)?.contiguous()?.reshape((1, 256, 64, 64))
    }
}

/// Bilinearly resize RGBA8 frame `(w × h)` to `1024 × 1024` and apply ImageNet mean/std normalization.
pub fn preprocess_rgba8_to_1024(rgba: &[u8], w: usize, h: usize, device: &Device) -> candle_core::Result<Tensor> {
    Tensor::from_vec(normalized_chw(rgba, w, h)?, (1, 3, INPUT_SIZE, INPUT_SIZE), device)
}
fn normalized_chw(rgba: &[u8], w: usize, h: usize) -> candle_core::Result<Vec<f32>> {
    if w == 0 || h == 0 || rgba.len() < w.saturating_mul(h).saturating_mul(4) {
        candle_core::bail!("invalid RGBA8 frame ({w}×{h}, {} bytes)", rgba.len());
    }
    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut chw = vec![0.0f32; 3 * plane];
    let sx = w as f32 / INPUT_SIZE as f32;
    let sy = h as f32 / INPUT_SIZE as f32;
    let inv255 = 1.0 / 255.0;

    for dy in 0..INPUT_SIZE {
        let fy = ((dy as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        let row0 = y0 * w;
        let row1 = y1 * w;
        let dst_row = dy * INPUT_SIZE;
        for dx in 0..INPUT_SIZE {
            let fx = ((dx as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;

            let i00 = (row0 + x0) * 4;
            let i10 = (row0 + x1) * 4;
            let i01 = (row1 + x0) * 4;
            let i11 = (row1 + x1) * 4;

            for c in 0..3 {
                let top = rgba[i00 + c] as f32 + (rgba[i10 + c] as f32 - rgba[i00 + c] as f32) * wx;
                let bot = rgba[i01 + c] as f32 + (rgba[i11 + c] as f32 - rgba[i01 + c] as f32) * wx;
                let v = (top + (bot - top) * wy) * inv255;
                chw[c * plane + dst_row + dx] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    Ok(chw)
}

fn build_frame_mask(decoded: &mask_decoder::DecodedMask, guide_rgba: Option<(&[u8], u32, u32)>, edge_refine: bool) -> candle_core::Result<FrameMask> {
    let low_res_logits = decoded.best_mask_logits.reshape(MASK_GRID * MASK_GRID)?.to_vec1::<f32>()?;
    // Convert logits to crisp [0, 1] alpha via temperature-scaled sigmoid around 0.
    let probs: Vec<f32> = low_res_logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();

    let (width, height, alpha_f) = match guide_rgba {
        Some((rgba, gw, gh)) if gw > 0 && gh > 0 => {
            let radius = if edge_refine { ((gw.max(gh) as f32 / 240.0).round() as usize).clamp(3, 8) } else { 0 };
            let refined = refine_matte_rgba8(&probs, (MASK_GRID, MASK_GRID), rgba, (gw as usize, gh as usize), radius, 1e-3);
            (gw, gh, refined)
        }
        _ => (MASK_GRID as u32, MASK_GRID as u32, probs),
    };

    let alpha: Vec<u8> = alpha_f.into_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    Ok(FrameMask { width, height, alpha, low_res_logits, iou_score: decoded.iou_score, object_score: decoded.object_score })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_weight_tiny_forward_and_memory_tracking_shapes_match() {
        let model = Sam2Model::zeros(ModelVariant::Tiny).expect("construct zero SAM 2.1 Tiny");
        let rgba = vec![128u8; 64 * 48 * 4];
        let encoded = model.encode_rgba8(&rgba, 64, 48).expect("encode frame");
        assert_eq!(encoded.features.feat_s0.dims(), &[1, 256, 256, 256]);
        assert_eq!(encoded.features.feat_s1.dims(), &[1, 256, 128, 128]);
        assert_eq!(encoded.features.feat_s2.dims(), &[1, 256, 64, 64]);

        let (m0, mem0) = model
            .segment_prompted(&encoded, 0, &[Prompt::Point { x: 0.5, y: 0.5, positive: true }], None, Some((&rgba, 64, 48)), true)
            .expect("segment frame 0");
        assert_eq!((m0.width, m0.height), (64, 48));
        assert_eq!(m0.alpha.len(), 64 * 48);
        assert_eq!(m0.low_res_logits.len(), MASK_GRID * MASK_GRID);
        assert_eq!(mem0.maskmem_features.dims(), &[1, 64, 64, 64]);
        assert_eq!(mem0.object_pointer.dims(), &[1, 256]);

        let (m1, mem1) = model.track_frame(&encoded, 1, &[mem0], Some((&rgba, 64, 48)), true).expect("track frame 1");
        assert_eq!((m1.width, m1.height), (64, 48));
        assert_eq!(m1.alpha.len(), 64 * 48);
        assert_eq!(mem1.maskmem_features.dims(), &[1, 64, 64, 64]);
    }
}

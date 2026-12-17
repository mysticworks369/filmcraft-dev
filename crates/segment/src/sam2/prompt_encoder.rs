//! SAM 2.1 Prompt Encoder and positional embeddings (`PositionEmbeddingRandom` and
//! `SinePositionEmbedding`).

use std::f64::consts::PI;

use candle_core::{Device, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Embedding, VarBuilder};

use super::config::PromptEncoderConfig;
use super::hiera::layer_norm_2d;
use crate::prompts::EncodedPrompts;

/// Random Fourier features positional encoding (`shared_image_embedding.positional_embedding`).
pub struct PositionEmbeddingRandom {
    matrix: Tensor,
}

impl PositionEmbeddingRandom {
    pub fn new(half_dim: usize, vb: VarBuilder) -> Result<Self> {
        let matrix = vb.get((2, half_dim), "positional_embedding")?;
        Ok(Self { matrix })
    }

    /// Encode normalized `(x, y)` coordinates in `[0, 1]` of shape `[..., 2]` -> `[..., 2 * half_dim]`.
    pub fn encode_normalized(&self, coords: &Tensor) -> Result<Tensor> {
        let scaled = ((coords * 2.0)? - 1.0)?;
        let projected = (scaled.broadcast_matmul(&self.matrix)? * (2.0 * PI))?;
        Tensor::cat(&[projected.sin()?, projected.cos()?], projected.rank() - 1)
    }

    /// Encode `(H, W)` grid into `[1, C, H, W]` dense positional encoding for `MaskDecoder`.
    pub fn dense_pe(&self, h: usize, w: usize) -> Result<Tensor> {
        let dev = self.matrix.device();
        let mut grid = Vec::with_capacity(h * w * 2);
        for y in 0..h {
            let yn = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let xn = (x as f32 + 0.5) / w as f32;
                grid.push(xn);
                grid.push(yn);
            }
        }
        let coords = Tensor::from_vec(grid, (1, h, w, 2), dev)?;
        self.encode_normalized(&coords)?.permute((0, 3, 1, 2))?.contiguous()
    }
}

/// Deterministic 2D sinusoidal positional encoding used by SAM 2.1's `MemoryAttention` and
/// `MemoryEncoder` (`normalize = true`, `temperature = 10000`, `scale = 2*PI`).
pub fn sine_position_embedding_2d(h: usize, w: usize, num_pos_feats: usize, device: &Device) -> Result<Tensor> {
    let eps = 1e-6f64;
    let scale = 2.0 * PI;
    let inv_freq: Vec<f64> = (0..num_pos_feats)
        .map(|i| {
            let dim_t = (2 * (i / 2)) as f64 / num_pos_feats as f64;
            1.0 / 10000.0f64.powf(dim_t)
        })
        .collect();

    let mut out = vec![0.0f32; num_pos_feats * 2 * h * w];
    for y in 0..h {
        let y_norm = ((y + 1) as f64 / (h as f64 + eps)) * scale;
        for x in 0..w {
            let x_norm = ((x + 1) as f64 / (w as f64 + eps)) * scale;
            let pix = y * w + x;
            for i in 0..num_pos_feats {
                let ay = y_norm * inv_freq[i];
                let ax = x_norm * inv_freq[i];
                let vy = if i % 2 == 0 { ay.sin() } else { ay.cos() };
                let vx = if i % 2 == 0 { ax.sin() } else { ax.cos() };
                // SAM 2 orders `[pos_y, pos_x]` along channel axis.
                out[i * h * w + pix] = vy as f32;
                out[(num_pos_feats + i) * h * w + pix] = vx as f32;
            }
        }
    }
    Tensor::from_vec(out, (1, num_pos_feats * 2, h, w), device)
}

/// Deterministic 1D sinusoidal encoding for temporal object pointer positions (`[N, 256]`),
/// matching `get_1d_sine_pe` in SAM 2.1.
pub fn sine_position_embedding_1d(positions: &[f32], dim: usize, device: &Device) -> Result<Tensor> {
    let half = dim / 2;
    let mut out = vec![0.0f32; positions.len() * dim];
    for (row, &pos) in positions.iter().enumerate() {
        for i in 0..half {
            let dim_t = 10000.0f64.powf((2 * (i / 2)) as f64 / half as f64);
            let angle = pos as f64 / dim_t;
            out[row * dim + i] = angle.sin() as f32;
            out[row * dim + half + i] = angle.cos() as f32;
        }
    }
    Tensor::from_vec(out, (positions.len(), dim), device)
}

struct MaskDownsampler {
    conv1: Conv2d,
    ln1_w: Tensor,
    ln1_b: Tensor,
    conv2: Conv2d,
    ln2_w: Tensor,
    ln2_b: Tensor,
    conv3: Conv2d,
    eps: f64,
}

impl MaskDownsampler {
    fn new(mask_ch: usize, hidden: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let c1 = mask_ch / 4;
        let stride2 = Conv2dConfig { stride: 2, ..Default::default() };
        Ok(Self {
            conv1: candle_nn::conv2d(1, c1, 2, stride2, vb.pp("conv1"))?,
            ln1_w: vb.get(c1, "layer_norm1.weight")?,
            ln1_b: vb.get(c1, "layer_norm1.bias")?,
            conv2: candle_nn::conv2d(c1, mask_ch, 2, stride2, vb.pp("conv2"))?,
            ln2_w: vb.get(mask_ch, "layer_norm2.weight")?,
            ln2_b: vb.get(mask_ch, "layer_norm2.bias")?,
            conv3: candle_nn::conv2d(mask_ch, hidden, 1, Conv2dConfig::default(), vb.pp("conv3"))?,
            eps,
        })
    }

    fn forward(&self, mask: &Tensor) -> Result<Tensor> {
        let x = layer_norm_2d(&self.conv1.forward(mask)?, &self.ln1_w, &self.ln1_b, self.eps)?.gelu_erf()?;
        let x = layer_norm_2d(&self.conv2.forward(&x)?, &self.ln2_w, &self.ln2_b, self.eps)?.gelu_erf()?;
        self.conv3.forward(&x)
    }
}

pub struct PromptEncoder {
    pe: PositionEmbeddingRandom,
    point_embed: Embedding,
    not_a_point_embed: Tensor,
    no_mask_embed: Tensor,
    mask_embed: MaskDownsampler,
    image_size: usize,
    embed_size: usize,
}

impl PromptEncoder {
    pub fn new(cfg: &PromptEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let embed_size = cfg.image_size / cfg.patch_size;
        Ok(Self {
            pe: PositionEmbeddingRandom::new(cfg.hidden_size / 2, vb.pp("shared_embedding"))?,
            point_embed: candle_nn::embedding(cfg.num_point_embeddings, cfg.hidden_size, vb.pp("point_embed"))?,
            not_a_point_embed: vb.get((1, cfg.hidden_size), "not_a_point_embed.weight")?,
            no_mask_embed: vb.get((1, cfg.hidden_size), "no_mask_embed.weight")?,
            mask_embed: MaskDownsampler::new(cfg.mask_input_channels, cfg.hidden_size, cfg.layer_norm_eps, vb.pp("mask_embed"))?,
            image_size: cfg.image_size,
            embed_size,
        })
    }

    pub fn dense_pe(&self) -> Result<Tensor> {
        self.pe.dense_pe(self.embed_size, self.embed_size)
    }

    /// Encode sparse prompts (points / box / lasso seeds) and optional dense `256 × 256` mask
    /// logits into `(sparse_embeddings [1, N, 256], dense_embeddings [1, 256, 64, 64])`.
    pub fn forward(&self, prompts: Option<&EncodedPrompts>, device: &Device) -> Result<(Tensor, Tensor)> {
        let sparse = match prompts {
            Some(ep) if !ep.coords.is_empty() => self.encode_points(&ep.coords, &ep.labels, device)?,
            // When tracking with no user points, SAM 2.1 passes a dummy (-1) point plus the (-1) pad token.
            _ => Tensor::stack(&[&self.not_a_point_embed, &self.not_a_point_embed], 1)?,
        };
        let dense = match prompts.and_then(|ep| ep.mask_logits.as_ref()) {
            Some(logits) => {
                let m = Tensor::from_slice(logits, (1, 1, 256, 256), device)?;
                self.mask_embed.forward(&m)?
            }
            None => self
                .no_mask_embed
                .reshape((1, self.no_mask_embed.dim(1)?, 1, 1))?
                .broadcast_as((1, self.no_mask_embed.dim(1)?, self.embed_size, self.embed_size))?
                .contiguous()?,
        };
        Ok((sparse, dense))
    }

    fn encode_points(&self, coords: &[[f32; 2]], labels: &[i32], device: &Device) -> Result<Tensor> {
        let n = coords.len();
        let inv = 1.0 / self.image_size as f32;
        let mut flat = Vec::with_capacity(n * 2);
        for &[x, y] in coords {
            flat.push((x + 0.5) * inv);
            flat.push((y + 0.5) * inv);
        }
        let coord_t = Tensor::from_vec(flat, (1, n, 2), device)?;
        let pe = self.pe.encode_normalized(&coord_t)?; // [1, N, 256]

        let mut rows = Vec::with_capacity(n);
        for (i, &label) in labels.iter().enumerate() {
            let row = if label < 0 {
                self.not_a_point_embed.clone()
            } else {
                let idx = Tensor::new(&[label as u32], device)?;
                let emb = self.point_embed.forward(&idx)?;
                (pe.narrow(1, i, 1)?.squeeze(1)? + emb)?
            };
            rows.push(row);
        }
        Tensor::stack(&rows, 1)
    }
}

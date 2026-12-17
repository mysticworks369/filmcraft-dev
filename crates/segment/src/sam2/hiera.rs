//! SAM 2.1 Vision Encoder: Hiera multi-scale hierarchical ViT backbone + FPN neck.
//!
//! Tensor paths match Hugging Face `facebook/sam2.1-hiera-{tiny,small,base-plus,large}`
//! `model.safetensors` (`vision_encoder.backbone.*` and `vision_encoder.neck.*`).

use candle_core::{IndexOp, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, LayerNorm, LayerNormConfig, Linear, VarBuilder};

use super::config::{BackboneConfig, VisionConfig};

struct Mlp {
    proj_in: Linear,
    proj_out: Linear,
}

impl Mlp {
    fn new(dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { proj_in: candle_nn::linear(dim, hidden, vb.pp("proj_in"))?, proj_out: candle_nn::linear(hidden, dim, vb.pp("proj_out"))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.proj_out.forward(&self.proj_in.forward(x)?.gelu_erf()?)
    }
}

struct MultiScaleAttention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
    q_pool: bool,
}

impl MultiScaleAttention {
    fn new(dim_in: usize, dim_out: usize, num_heads: usize, q_pool: bool, vb: VarBuilder) -> Result<Self> {
        let head_dim = dim_out / num_heads;
        Ok(Self {
            qkv: candle_nn::linear(dim_in, dim_out * 3, vb.pp("qkv"))?,
            proj: candle_nn::linear(dim_out, dim_out, vb.pp("proj"))?,
            num_heads,
            head_dim,
            q_pool,
        })
    }

    /// `x`: `[B, H, W, C_in]`. Returns `[B, H', W', C_out]` where `H' = H/2, W' = W/2` if `q_pool`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, w, _) = x.dims4()?;
        let c_out = self.num_heads * self.head_dim;
        let qkv = self.qkv.forward(x)?.reshape((b, h * w, 3, self.num_heads, self.head_dim))?;
        let q = qkv.i((.., .., 0, .., ..))?;
        let k = qkv.i((.., .., 1, .., ..))?.transpose(1, 2)?.contiguous()?;
        let v = qkv.i((.., .., 2, .., ..))?.transpose(1, 2)?.contiguous()?;

        let (qh, qw, q) = if self.q_pool {
            // Pool Q spatially with 2×2 max pool: [B, H, W, C_out] -> [B, H/2, W/2, C_out].
            let q_hw = q.contiguous()?.reshape((b, h, w, c_out))?;
            let q_pooled = max_pool_2x2_nhwc(&q_hw)?;
            let (_, nh, nw, _) = q_pooled.dims4()?;
            let q_heads = q_pooled.reshape((b, nh * nw, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
            (nh, nw, q_heads)
        } else {
            (h, w, q.transpose(1, 2)?.contiguous()?)
        };

        let scale = (self.head_dim as f64).powf(-0.5);
        let attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, qh, qw, c_out))?;
        self.proj.forward(&out)
    }
}

struct MultiScaleBlock {
    layer_norm1: LayerNorm,
    proj: Option<Linear>,
    attn: MultiScaleAttention,
    layer_norm2: LayerNorm,
    mlp: Mlp,
    window_size: usize,
    q_pool: bool,
}

struct BlockSpec {
    dim_in: usize,
    dim_out: usize,
    num_heads: usize,
    mlp_ratio: f64,
    window_size: usize,
    q_pool: bool,
    eps: f64,
}

impl MultiScaleBlock {
    fn new(spec: BlockSpec, vb: VarBuilder) -> Result<Self> {
        let ln_cfg = LayerNormConfig { eps: spec.eps, ..Default::default() };
        let proj = if spec.dim_in != spec.dim_out { Some(candle_nn::linear(spec.dim_in, spec.dim_out, vb.pp("proj"))?) } else { None };
        let hidden = (spec.dim_out as f64 * spec.mlp_ratio).round() as usize;
        Ok(Self {
            layer_norm1: candle_nn::layer_norm(spec.dim_in, ln_cfg, vb.pp("layer_norm1"))?,
            proj,
            attn: MultiScaleAttention::new(spec.dim_in, spec.dim_out, spec.num_heads, spec.q_pool, vb.pp("attn"))?,
            layer_norm2: candle_nn::layer_norm(spec.dim_out, ln_cfg, vb.pp("layer_norm2"))?,
            mlp: Mlp::new(spec.dim_out, hidden, vb.pp("mlp"))?,
            window_size: spec.window_size,
            q_pool: spec.q_pool,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let shortcut = x.clone();
        let x_norm = self.layer_norm1.forward(x)?;
        let shortcut = match &self.proj {
            Some(proj) => {
                let p = proj.forward(&x_norm)?;
                if self.q_pool { max_pool_2x2_nhwc(&p)? } else { p }
            }
            None => {
                if self.q_pool {
                    max_pool_2x2_nhwc(&shortcut)?
                } else {
                    shortcut
                }
            }
        };

        let (_, h, w, _) = x_norm.dims4()?;
        let attn_out = if self.window_size > 0 {
            let (win_x, pad_h, pad_w) = window_partition(&x_norm, self.window_size)?;
            let win_out = self.attn.forward(&win_x)?;
            let (out_h, out_w, out_win) = if self.q_pool { (h / 2, w / 2, self.window_size / 2) } else { (h, w, self.window_size) };
            let (out_pad_h, out_pad_w) = if self.q_pool { (pad_h / 2, pad_w / 2) } else { (pad_h, pad_w) };
            window_unpartition(&win_out, out_win, out_pad_h, out_pad_w, out_h, out_w)?
        } else {
            self.attn.forward(&x_norm)?
        };

        let x = (shortcut + attn_out)?;
        let mlp_out = self.mlp.forward(&self.layer_norm2.forward(&x)?)?;
        x + mlp_out
    }
}

/// 2×2 max pool on NHWC tensor `[B, H, W, C]` -> `[B, H/2, W/2, C]`.
fn max_pool_2x2_nhwc(x: &Tensor) -> Result<Tensor> {
    let nchw = x.permute((0, 3, 1, 2))?.contiguous()?;
    let pooled = nchw.max_pool2d(2)?;
    pooled.permute((0, 2, 3, 1))?.contiguous()
}

/// Partition `[B, H, W, C]` into non-overlapping `[B * nH * nW, win, win, C]` windows, padding
/// bottom/right with zeros when `H` or `W` is not divisible by `win`.
fn window_partition(x: &Tensor, win: usize) -> Result<(Tensor, usize, usize)> {
    let (b, h, w, c) = x.dims4()?;
    let pad_h = (win - h % win) % win;
    let pad_w = (win - w % win) % win;
    let x = if pad_h > 0 || pad_w > 0 {
        let x = if pad_h > 0 { x.pad_with_zeros(1, 0, pad_h)? } else { x.clone() };
        if pad_w > 0 { x.pad_with_zeros(2, 0, pad_w)? } else { x }
    } else {
        x.clone()
    };
    let hp = h + pad_h;
    let wp = w + pad_w;
    let windows =
        x.reshape((b, hp / win, win, wp / win, win, c))?.permute((0, 1, 3, 2, 4, 5))?.contiguous()?.reshape((b * (hp / win) * (wp / win), win, win, c))?;
    Ok((windows, hp, wp))
}

fn window_unpartition(windows: &Tensor, win: usize, pad_h: usize, pad_w: usize, h: usize, w: usize) -> Result<Tensor> {
    let (nw_total, _, _, c) = windows.dims4()?;
    let nh = pad_h / win;
    let nw = pad_w / win;
    let b = nw_total / (nh * nw);
    let x = windows.reshape((b, nh, nw, win, win, c))?.permute((0, 1, 3, 2, 4, 5))?.contiguous()?.reshape((b, pad_h, pad_w, c))?;
    if pad_h > h || pad_w > w { x.narrow(1, 0, h)?.narrow(2, 0, w)?.contiguous() } else { Ok(x) }
}

/// Multi-scale FPN features produced by the SAM 2.1 Vision Encoder for one 1024×1024 frame.
#[derive(Clone)]
pub struct VisionFeatures {
    /// High-res stride-4 feature map `[1, 256, 256, 256]` (stage 0).
    pub feat_s0: Tensor,
    /// High-res stride-8 feature map `[1, 256, 128, 128]` (stage 1).
    pub feat_s1: Tensor,
    /// Main stride-16 feature map `[1, 256, 64, 64]` (stage 2, fused with stage 3).
    pub feat_s2: Tensor,
}

pub struct VisionEncoder {
    patch_embed: Conv2d,
    pos_embed: Tensor,
    pos_embed_window: Tensor,
    blocks: Vec<MultiScaleBlock>,
    stage_ends: Vec<usize>,
    neck_convs: Vec<Conv2d>,
    fpn_top_down_levels: Vec<usize>,
}

impl VisionEncoder {
    pub fn new(cfg: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        let bb = &cfg.backbone_config;
        let vb_bb = vb.pp("backbone");
        let dim0 = bb.embed_dim_per_stage[0];
        let patch_embed = candle_nn::conv2d(3, dim0, 7, Conv2dConfig { stride: 4, padding: 3, ..Default::default() }, vb_bb.pp("patch_embed.projection"))?;
        let [bg_h, bg_w] = bb.window_positional_embedding_background_size;
        let win0 = bb.window_size_per_stage[0];
        let pos_embed = vb_bb.get((1, dim0, bg_h, bg_w), "pos_embed")?;
        let pos_embed_window = vb_bb.get((1, dim0, win0, win0), "pos_embed_window")?;

        let (blocks, stage_ends) = build_hiera_blocks(bb, vb_bb.pp("blocks"))?;

        let vb_neck = vb.pp("neck.convs");
        let mut neck_convs = Vec::with_capacity(cfg.backbone_channel_list.len());
        for (i, &in_ch) in cfg.backbone_channel_list.iter().enumerate() {
            neck_convs.push(candle_nn::conv2d(in_ch, cfg.fpn_hidden_size, 1, Conv2dConfig::default(), vb_neck.pp(i))?);
        }

        Ok(Self { patch_embed, pos_embed, pos_embed_window, blocks, stage_ends, neck_convs, fpn_top_down_levels: cfg.fpn_top_down_levels.clone() })
    }

    /// Run Hiera backbone + FPN neck on `[1, 3, 1024, 1024]` normalized RGB input.
    pub fn forward(&self, pixel_values: &Tensor) -> Result<VisionFeatures> {
        let x = self.patch_embed.forward(pixel_values)?;
        let (_, _, h, w) = x.dims4()?;
        let pos = self.interpolated_pos_embed(h, w)?;
        let mut x = (x + pos)?.permute((0, 2, 3, 1))?.contiguous()?;

        let mut stages = Vec::with_capacity(self.stage_ends.len());
        for (idx, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x)?;
            if self.stage_ends.contains(&idx) {
                stages.push(x.permute((0, 3, 1, 2))?.contiguous()?);
            }
        }

        // Top-down FPN fusion: `neck_convs[0]` corresponds to deepest stage (`stages.len() - 1`).
        let n = stages.len();
        let mut fpn: Vec<Option<Tensor>> = vec![None; n];
        let mut prev: Option<Tensor> = None;
        for rev_i in 0..n {
            let stage_i = n - 1 - rev_i;
            let lateral = self.neck_convs[rev_i].forward(&stages[stage_i])?;
            let fused = if self.fpn_top_down_levels.contains(&stage_i) {
                if let Some(p) = &prev {
                    let (_, _, lh, lw) = lateral.dims4()?;
                    let up = p.upsample_nearest2d(lh, lw)?;
                    (lateral + up)?
                } else {
                    lateral
                }
            } else {
                lateral
            };
            prev = Some(fused.clone());
            fpn[stage_i] = Some(fused);
        }

        Ok(VisionFeatures { feat_s0: fpn[0].take().expect("stage 0"), feat_s1: fpn[1].take().expect("stage 1"), feat_s2: fpn[2].take().expect("stage 2") })
    }

    fn interpolated_pos_embed(&self, h: usize, w: usize) -> Result<Tensor> {
        let global = self.pos_embed.upsample_bilinear2d(h, w, false)?;
        let (_, _, wh, ww) = self.pos_embed_window.dims4()?;
        let rep_h = h.div_ceil(wh);
        let rep_w = w.div_ceil(ww);
        let tiled = self.pos_embed_window.repeat((1, 1, rep_h, rep_w))?.narrow(2, 0, h)?.narrow(3, 0, w)?;
        global + tiled
    }
}

fn build_hiera_blocks(bb: &BackboneConfig, vb: VarBuilder) -> Result<(Vec<MultiScaleBlock>, Vec<usize>)> {
    let mut stage_ends = Vec::with_capacity(bb.blocks_per_stage.len());
    let mut acc = 0usize;
    for &count in &bb.blocks_per_stage {
        acc += count;
        stage_ends.push(acc - 1);
    }
    let total_blocks = acc;
    let mut blocks = Vec::with_capacity(total_blocks);
    let mut cur_stage = 0usize;
    for i in 0..total_blocks {
        let mut dim_in = bb.embed_dim_per_stage[cur_stage];
        let mut dim_out = dim_in;
        let mut num_heads = bb.num_attention_heads_per_stage[cur_stage];
        let window_size = if bb.global_attention_blocks.contains(&i) { 0 } else { bb.window_size_per_stage[cur_stage] };
        let mut q_pool = false;
        if i > 0 && stage_ends.contains(&(i - 1)) {
            cur_stage += 1;
            dim_in = bb.embed_dim_per_stage[cur_stage - 1];
            dim_out = bb.embed_dim_per_stage[cur_stage];
            num_heads = bb.num_attention_heads_per_stage[cur_stage];
            q_pool = cur_stage <= bb.num_query_pool_stages;
        }
        blocks.push(MultiScaleBlock::new(
            BlockSpec { dim_in, dim_out, num_heads, mlp_ratio: bb.mlp_ratio, window_size, q_pool, eps: bb.layer_norm_eps },
            vb.pp(i),
        )?);
    }
    Ok((blocks, stage_ends))
}

/// 2D channel-first LayerNorm (`[B, C, H, W]`, normalizing across `C` per pixel).
pub fn layer_norm_2d(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let c = x.dim(1)?;
    let mean = x.mean_keepdim(1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(1)?;
    let norm = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    let w = weight.reshape((1, c, 1, 1))?;
    let b = bias.reshape((1, c, 1, 1))?;
    norm.broadcast_mul(&w)?.broadcast_add(&b)
}

//! SAM 2.1 Memory Encoder (mask downsampler + ConvNeXt fuser) and Memory Attention
//! (4-layer 2D axial RoPE self-attention & cross-attention over temporal memory bank).

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, LayerNorm, LayerNormConfig, Linear, VarBuilder};

use super::config::Sam2Config;
use super::hiera::layer_norm_2d;

struct DownsampleLayer {
    conv: Conv2d,
    ln_w: Tensor,
    ln_b: Tensor,
}

impl DownsampleLayer {
    fn new(in_ch: usize, out_ch: usize, vb: VarBuilder) -> Result<Self> {
        let conv = candle_nn::conv2d(in_ch, out_ch, 3, Conv2dConfig { stride: 2, padding: 1, ..Default::default() }, vb.pp("conv"))?;
        Ok(Self { conv, ln_w: vb.get(out_ch, "layer_norm.weight")?, ln_b: vb.get(out_ch, "layer_norm.bias")? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm_2d(&self.conv.forward(x)?, &self.ln_w, &self.ln_b, 1e-6)?.gelu_erf()
    }
}

struct ConvNeXtFuserBlock {
    depthwise_conv: Conv2d,
    layer_norm: LayerNorm,
    pointwise_conv1: Linear,
    pointwise_conv2: Linear,
    scale: Tensor,
}

impl ConvNeXtFuserBlock {
    fn new(dim: usize, inter: usize, vb: VarBuilder) -> Result<Self> {
        let dw_cfg = Conv2dConfig { padding: 3, groups: dim, ..Default::default() };
        let ln_cfg = LayerNormConfig { eps: 1e-6, ..Default::default() };
        Ok(Self {
            depthwise_conv: candle_nn::conv2d(dim, dim, 7, dw_cfg, vb.pp("depthwise_conv"))?,
            layer_norm: candle_nn::layer_norm(dim, ln_cfg, vb.pp("layer_norm"))?,
            pointwise_conv1: candle_nn::linear(dim, inter, vb.pp("pointwise_conv1"))?,
            pointwise_conv2: candle_nn::linear(inter, dim, vb.pp("pointwise_conv2"))?,
            scale: vb.get(dim, "scale")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let shortcut = x;
        let h = self.depthwise_conv.forward(x)?;
        let h = h.permute((0, 2, 3, 1))?.contiguous()?;
        let h = self.layer_norm.forward(&h)?;
        let h = self.pointwise_conv1.forward(&h)?.gelu_erf()?;
        let h = self.pointwise_conv2.forward(&h)?;
        let h = h.broadcast_mul(&self.scale)?;
        let h = h.permute((0, 3, 1, 2))?.contiguous()?;
        shortcut + h
    }
}

pub struct MemoryEncoder {
    mask_layers: Vec<DownsampleLayer>,
    mask_final_conv: Conv2d,
    feature_projection: Conv2d,
    fuser_layers: Vec<ConvNeXtFuserBlock>,
    projection: Conv2d,
    sigmoid_scale: f64,
    sigmoid_bias: f64,
}

impl MemoryEncoder {
    pub fn new(cfg: &Sam2Config, vb: VarBuilder) -> Result<Self> {
        let vb_md = vb.pp("mask_downsampler");
        let channels = [(1, 4), (4, 16), (16, 64), (64, 256)];
        let mut mask_layers = Vec::with_capacity(channels.len());
        for (i, &(cin, cout)) in channels.iter().enumerate() {
            mask_layers.push(DownsampleLayer::new(cin, cout, vb_md.pp("layers").pp(i))?);
        }
        let mask_final_conv = candle_nn::conv2d(256, 256, 1, Conv2dConfig::default(), vb_md.pp("final_conv"))?;
        let feature_projection = candle_nn::conv2d(256, 256, 1, Conv2dConfig::default(), vb.pp("feature_projection"))?;

        let mut fuser_layers = Vec::with_capacity(cfg.memory_fuser_num_layers);
        for i in 0..cfg.memory_fuser_num_layers {
            fuser_layers.push(ConvNeXtFuserBlock::new(cfg.memory_fuser_embed_dim, cfg.memory_fuser_intermediate_dim, vb.pp("memory_fuser.layers").pp(i))?);
        }
        let projection = candle_nn::conv2d(256, cfg.memory_encoder_output_channels, 1, Conv2dConfig::default(), vb.pp("projection"))?;

        Ok(Self {
            mask_layers,
            mask_final_conv,
            feature_projection,
            fuser_layers,
            projection,
            sigmoid_scale: cfg.sigmoid_scale_for_mem_enc,
            sigmoid_bias: cfg.sigmoid_bias_for_mem_enc,
        })
    }

    /// Encode current frame's `feat_s2 [1, 256, 64, 64]` and `mask_logits [1, 1, 256, 256]` into
    /// memory spatial features `[1, 64, 64, 64]`.
    pub fn forward(&self, feat_s2: &Tensor, mask_logits: &Tensor) -> Result<Tensor> {
        // Upsample 256×256 mask logits to 1024×1024, apply sigmoid + scale/bias, then stride-16 downsample.
        let high_res = mask_logits.upsample_bilinear2d(1024, 1024, false)?;
        let mut m = ((candle_nn::ops::sigmoid(&high_res)? * self.sigmoid_scale)? + self.sigmoid_bias)?;
        for layer in &self.mask_layers {
            m = layer.forward(&m)?;
        }
        let m = self.mask_final_conv.forward(&m)?;
        let mut x = (self.feature_projection.forward(feat_s2)? + m)?;
        for fuser in &self.fuser_layers {
            x = fuser.forward(&x)?;
        }
        self.projection.forward(&x)
    }
}

/// Precomputed 2D axial RoPE `(cos, sin)` tables for a `feat_h × feat_w` spatial grid (`[H*W, head_dim/2]`).
struct AxialRope {
    cos: Tensor,
    sin: Tensor,
    spatial_len: usize,
}

impl AxialRope {
    fn new(h: usize, w: usize, head_dim: usize, theta: f64, device: &Device) -> Result<Self> {
        let quarter = head_dim / 4;
        let half = head_dim / 2;
        let inv_freq: Vec<f64> = (0..quarter).map(|i| 1.0 / theta.powf((4 * i) as f64 / head_dim as f64)).collect();
        let n = h * w;
        let mut cos = vec![0.0f32; n * half];
        let mut sin = vec![0.0f32; n * half];
        for y in 0..h {
            for x in 0..w {
                let row = (y * w + x) * half;
                for i in 0..quarter {
                    let ax = x as f64 * inv_freq[i];
                    let ay = y as f64 * inv_freq[i];
                    cos[row + i] = ax.cos() as f32;
                    sin[row + i] = ax.sin() as f32;
                    cos[row + quarter + i] = ay.cos() as f32;
                    sin[row + quarter + i] = ay.sin() as f32;
                }
            }
        }
        Ok(Self { cos: Tensor::from_vec(cos, (1, 1, n, half), device)?, sin: Tensor::from_vec(sin, (1, 1, n, half), device)?, spatial_len: n })
    }

    /// Apply 2D axial rotary embedding to `x: [B, H, N, D]`. If `repeat_spatial` is true, `N` may
    /// consist of `k * spatial_len` spatial tokens followed by `exclude_tail` non-spatial tokens
    /// (object pointers) which are left unrotated.
    fn apply(&self, x: &Tensor, exclude_tail: usize) -> Result<Tensor> {
        let (b, heads, n, d) = x.dims4()?;
        let rot_n = n.saturating_sub(exclude_tail);
        if rot_n == 0 {
            return Ok(x.clone());
        }
        let x_rot = if exclude_tail > 0 { x.narrow(2, 0, rot_n)? } else { x.clone() };
        let repeats = rot_n / self.spatial_len;
        let cos = if repeats > 1 { self.cos.repeat((1, 1, repeats, 1))? } else { self.cos.clone() };
        let sin = if repeats > 1 { self.sin.repeat((1, 1, repeats, 1))? } else { self.sin.clone() };

        // View adjacent pairs `[B, H, rot_n, D/2, 2]`.
        let pairs = x_rot.reshape((b, heads, rot_n, d / 2, 2))?;
        let r0 = pairs.narrow(4, 0, 1)?.squeeze(4)?;
        let r1 = pairs.narrow(4, 1, 1)?.squeeze(4)?;
        let out0 = (r0.broadcast_mul(&cos)? - r1.broadcast_mul(&sin)?)?;
        let out1 = (r0.broadcast_mul(&sin)? + r1.broadcast_mul(&cos)?)?;
        let rotated = Tensor::stack(&[out0, out1], 4)?.reshape((b, heads, rot_n, d))?;
        if exclude_tail > 0 {
            let tail = x.narrow(2, rot_n, exclude_tail)?;
            Tensor::cat(&[rotated, tail], 2)
        } else {
            Ok(rotated)
        }
    }
}

struct RopeAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl RopeAttention {
    fn new(q_dim: usize, kv_dim: usize, internal_dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q_proj: candle_nn::linear(q_dim, internal_dim, vb.pp("q_proj"))?,
            k_proj: candle_nn::linear(kv_dim, internal_dim, vb.pp("k_proj"))?,
            v_proj: candle_nn::linear(kv_dim, internal_dim, vb.pp("v_proj"))?,
            o_proj: candle_nn::linear(internal_dim, q_dim, vb.pp("o_proj"))?,
            num_heads,
            head_dim: internal_dim / num_heads,
        })
    }

    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        x.reshape((b, n, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()
    }

    fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor, rope: &AxialRope, num_k_exclude_rope: usize) -> Result<Tensor> {
        let (b, nq, _) = q.dims3()?;
        let q = self.split_heads(&self.q_proj.forward(q)?)?;
        let k = self.split_heads(&self.k_proj.forward(k)?)?;
        let v = self.split_heads(&self.v_proj.forward(v)?)?;
        let q = rope.apply(&q, 0)?;
        let k = rope.apply(&k, num_k_exclude_rope)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, nq, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

struct MemoryAttentionLayer {
    layer_norm1: LayerNorm,
    self_attn: RopeAttention,
    layer_norm2: LayerNorm,
    cross_attn_image: RopeAttention,
    layer_norm3: LayerNorm,
    linear1: Linear,
    linear2: Linear,
}

impl MemoryAttentionLayer {
    fn new(cfg: &Sam2Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.memory_attention_hidden_size;
        let kv_d = cfg.memory_encoder_output_channels;
        let heads = cfg.memory_attention_num_attention_heads;
        let ff = cfg.memory_attention_feed_forward_hidden_size;
        Ok(Self {
            layer_norm1: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm1"))?,
            self_attn: RopeAttention::new(d, d, d, heads, vb.pp("self_attn"))?,
            layer_norm2: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm2"))?,
            cross_attn_image: RopeAttention::new(d, kv_d, d, heads, vb.pp("cross_attn_image"))?,
            layer_norm3: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm3"))?,
            linear1: candle_nn::linear(d, ff, vb.pp("linear1"))?,
            linear2: candle_nn::linear(ff, d, vb.pp("linear2"))?,
        })
    }

    fn forward(&self, tgt: &Tensor, memory: &Tensor, memory_pos: &Tensor, rope: &AxialRope, num_k_exclude_rope: usize) -> Result<Tensor> {
        let q1 = self.layer_norm1.forward(tgt)?;
        let sa = self.self_attn.forward(&q1, &q1, &q1, rope, 0)?;
        let tgt = (tgt + sa)?;

        let q2 = self.layer_norm2.forward(&tgt)?;
        let k2 = (memory + memory_pos)?;
        let ca = self.cross_attn_image.forward(&q2, &k2, memory, rope, num_k_exclude_rope)?;
        let tgt = (tgt + ca)?;

        let ffn = self.linear2.forward(&self.linear1.forward(&self.layer_norm3.forward(&tgt)?)?.relu()?)?;
        tgt + ffn
    }
}

pub struct MemoryAttention {
    layers: Vec<MemoryAttentionLayer>,
    layer_norm: LayerNorm,
    rope: AxialRope,
}

impl MemoryAttention {
    pub fn new(cfg: &Sam2Config, device: &Device, vb: VarBuilder) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.memory_attention_num_layers);
        for i in 0..cfg.memory_attention_num_layers {
            layers.push(MemoryAttentionLayer::new(cfg, vb.pp("layers").pp(i))?);
        }
        let layer_norm = candle_nn::layer_norm(cfg.memory_attention_hidden_size, 1e-5, vb.pp("layer_norm"))?;
        let head_dim = cfg.memory_attention_hidden_size / cfg.memory_attention_num_attention_heads;
        let rope = AxialRope::new(64, 64, head_dim, cfg.memory_attention_rope_theta, device)?;
        Ok(Self { layers, layer_norm, rope })
    }

    /// Cross-attend current frame features `[1, 4096, 256]` against temporal memory bank
    /// `memory [1, N_mem, 64]` with positional embeddings `query_pos [1, 4096, 256]` and
    /// `memory_pos [1, N_mem, 64]`.
    pub fn forward(&self, curr: &Tensor, memory: &Tensor, query_pos: &Tensor, memory_pos: &Tensor, num_k_exclude_rope: usize) -> Result<Tensor> {
        let mut x = (curr.to_dtype(DType::F32)? + (query_pos * 0.1)?)?;
        for layer in &self.layers {
            x = layer.forward(&x, memory, memory_pos, &self.rope, num_k_exclude_rope)?;
        }
        self.layer_norm.forward(&x)
    }
}

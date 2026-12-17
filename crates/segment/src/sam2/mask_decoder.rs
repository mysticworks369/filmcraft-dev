//! SAM 2.1 Two-Way Transformer Mask Decoder, hypernetworks, IoU & occlusion heads, and
//! object pointer projection.

use candle_core::{IndexOp, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig, LayerNorm, Linear, VarBuilder};

use super::config::MaskDecoderConfig;
use super::hiera::layer_norm_2d;

/// 3-layer MLP (`proj_in -> ReLU -> layers.0 -> ReLU -> proj_out`) used for SAM 2.1 hypernetworks,
/// IoU head, object score head, and object pointer projection.
pub struct ThreeLayerMlp {
    proj_in: Linear,
    hidden: Linear,
    proj_out: Linear,
}

impl ThreeLayerMlp {
    pub fn new(in_dim: usize, hidden_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            proj_in: candle_nn::linear(in_dim, hidden_dim, vb.pp("proj_in"))?,
            hidden: candle_nn::linear(hidden_dim, hidden_dim, vb.pp("layers.0"))?,
            proj_out: candle_nn::linear(hidden_dim, out_dim, vb.pp("proj_out"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.proj_in.forward(x)?.relu()?;
        let h = self.hidden.forward(&h)?.relu()?;
        self.proj_out.forward(&h)
    }
}

struct TwoWayAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl TwoWayAttention {
    fn new(embed_dim: usize, num_heads: usize, downsample_rate: usize, vb: VarBuilder) -> Result<Self> {
        let internal_dim = embed_dim / downsample_rate;
        let head_dim = internal_dim / num_heads;
        Ok(Self {
            q_proj: candle_nn::linear(embed_dim, internal_dim, vb.pp("q_proj"))?,
            k_proj: candle_nn::linear(embed_dim, internal_dim, vb.pp("k_proj"))?,
            v_proj: candle_nn::linear(embed_dim, internal_dim, vb.pp("v_proj"))?,
            o_proj: candle_nn::linear(internal_dim, embed_dim, vb.pp("o_proj"))?,
            num_heads,
            head_dim,
        })
    }

    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        x.reshape((b, n, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()
    }

    fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let (b, nq, _) = q.dims3()?;
        let q = self.split_heads(&self.q_proj.forward(q)?)?;
        let k = self.split_heads(&self.k_proj.forward(k)?)?;
        let v = self.split_heads(&self.v_proj.forward(v)?)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, nq, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

struct TwoWayBlock {
    self_attn: TwoWayAttention,
    layer_norm1: LayerNorm,
    cross_attn_token_to_image: TwoWayAttention,
    layer_norm2: LayerNorm,
    mlp_in: Linear,
    mlp_out: Linear,
    layer_norm3: LayerNorm,
    cross_attn_image_to_token: TwoWayAttention,
    layer_norm4: LayerNorm,
    skip_first_layer_pe: bool,
}

impl TwoWayBlock {
    fn new(cfg: &MaskDecoderConfig, skip_first_layer_pe: bool, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let h = cfg.num_attention_heads;
        let ds = cfg.attention_downsample_rate;
        Ok(Self {
            self_attn: TwoWayAttention::new(d, h, 1, vb.pp("self_attn"))?,
            layer_norm1: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm1"))?,
            cross_attn_token_to_image: TwoWayAttention::new(d, h, ds, vb.pp("cross_attn_token_to_image"))?,
            layer_norm2: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm2"))?,
            mlp_in: candle_nn::linear(d, cfg.mlp_dim, vb.pp("mlp.proj_in"))?,
            mlp_out: candle_nn::linear(cfg.mlp_dim, d, vb.pp("mlp.proj_out"))?,
            layer_norm3: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm3"))?,
            cross_attn_image_to_token: TwoWayAttention::new(d, h, ds, vb.pp("cross_attn_image_to_token"))?,
            layer_norm4: candle_nn::layer_norm(d, 1e-5, vb.pp("layer_norm4"))?,
            skip_first_layer_pe,
        })
    }

    fn forward(&self, queries: &Tensor, keys: &Tensor, query_pe: &Tensor, key_pe: &Tensor) -> Result<(Tensor, Tensor)> {
        let queries = if self.skip_first_layer_pe {
            let attn = self.self_attn.forward(queries, queries, queries)?;
            self.layer_norm1.forward(&attn)?
        } else {
            let q = (queries + query_pe)?;
            let attn = self.self_attn.forward(&q, &q, queries)?;
            self.layer_norm1.forward(&(queries + attn)?)?
        };

        let q = (&queries + query_pe)?;
        let k = (keys + key_pe)?;
        let attn = self.cross_attn_token_to_image.forward(&q, &k, keys)?;
        let queries = self.layer_norm2.forward(&(&queries + attn)?)?;

        let mlp = self.mlp_out.forward(&self.mlp_in.forward(&queries)?.relu()?)?;
        let queries = self.layer_norm3.forward(&(&queries + mlp)?)?;

        let q = (&queries + query_pe)?;
        let k = (keys + key_pe)?;
        let attn = self.cross_attn_image_to_token.forward(&k, &q, &queries)?;
        let keys = self.layer_norm4.forward(&(keys + attn)?)?;

        Ok((queries, keys))
    }
}

struct TwoWayTransformer {
    layers: Vec<TwoWayBlock>,
    final_attn_token_to_image: TwoWayAttention,
    layer_norm_final_attn: LayerNorm,
}

impl TwoWayTransformer {
    fn new(cfg: &MaskDecoderConfig, vb: VarBuilder) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(TwoWayBlock::new(cfg, i == 0, vb.pp("layers").pp(i))?);
        }
        let final_attn_token_to_image =
            TwoWayAttention::new(cfg.hidden_size, cfg.num_attention_heads, cfg.attention_downsample_rate, vb.pp("final_attn_token_to_image"))?;
        let layer_norm_final_attn = candle_nn::layer_norm(cfg.hidden_size, 1e-5, vb.pp("layer_norm_final_attn"))?;
        Ok(Self { layers, final_attn_token_to_image, layer_norm_final_attn })
    }

    fn forward(&self, image_emb: &Tensor, image_pe: &Tensor, point_emb: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, c, h, w) = image_emb.dims4()?;
        let mut keys = image_emb.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?;
        let key_pe = image_pe.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?;
        let mut queries = point_emb.clone();
        for layer in &self.layers {
            let (q, k) = layer.forward(&queries, &keys, point_emb, &key_pe)?;
            queries = q;
            keys = k;
        }
        let q = (&queries + point_emb)?;
        let k = (&keys + &key_pe)?;
        let attn = self.final_attn_token_to_image.forward(&q, &k, &keys)?;
        let queries = self.layer_norm_final_attn.forward(&(&queries + attn)?)?;
        Ok((queries, keys))
    }
}

/// Decoded masks and metadata from SAM 2.1 MaskDecoder.
pub struct DecodedMask {
    /// Best selected `256 × 256` mask logits `[1, 1, 256, 256]`.
    pub best_mask_logits: Tensor,
    /// Predicted IoU score of the selected mask in `[0, 1]`.
    pub iou_score: f32,
    /// Object presence score logit (`> 0` present, `<= 0` occluded).
    pub object_score: f32,
    /// Selected mask token output `[1, 256]` (before `object_pointer_proj`).
    pub mask_token_out: Tensor,
}

pub struct MaskDecoder {
    transformer: TwoWayTransformer,
    obj_score_token: Tensor,
    iou_token: Tensor,
    mask_tokens: Tensor,
    upscale_conv1: ConvTranspose2d,
    upscale_ln_w: Tensor,
    upscale_ln_b: Tensor,
    upscale_conv2: ConvTranspose2d,
    conv_s0: Conv2d,
    conv_s1: Conv2d,
    hypernetworks: Vec<ThreeLayerMlp>,
    iou_head: ThreeLayerMlp,
    obj_score_head: ThreeLayerMlp,
    num_mask_tokens: usize,
}

impl MaskDecoder {
    pub fn new(cfg: &MaskDecoderConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.hidden_size;
        let num_mask_tokens = cfg.num_multimask_outputs + 1;
        let stride2 = ConvTranspose2dConfig { stride: 2, ..Default::default() };

        let mut hypernetworks = Vec::with_capacity(num_mask_tokens);
        for i in 0..num_mask_tokens {
            hypernetworks.push(ThreeLayerMlp::new(d, d, d / 8, vb.pp("output_hypernetworks_mlps").pp(i))?);
        }

        Ok(Self {
            transformer: TwoWayTransformer::new(cfg, vb.pp("transformer"))?,
            obj_score_token: vb.get((1, d), "obj_score_token.weight")?,
            iou_token: vb.get((1, d), "iou_token.weight")?,
            mask_tokens: vb.get((num_mask_tokens, d), "mask_tokens.weight")?,
            upscale_conv1: candle_nn::conv_transpose2d(d, d / 4, 2, stride2, vb.pp("upscale_conv1"))?,
            upscale_ln_w: vb.get(d / 4, "upscale_layer_norm.weight")?,
            upscale_ln_b: vb.get(d / 4, "upscale_layer_norm.bias")?,
            upscale_conv2: candle_nn::conv_transpose2d(d / 4, d / 8, 2, stride2, vb.pp("upscale_conv2"))?,
            conv_s0: candle_nn::conv2d(d, d / 8, 1, Conv2dConfig::default(), vb.pp("conv_s0"))?,
            conv_s1: candle_nn::conv2d(d, d / 4, 1, Conv2dConfig::default(), vb.pp("conv_s1"))?,
            hypernetworks,
            iou_head: ThreeLayerMlp::new(d, cfg.iou_head_hidden_dim, num_mask_tokens, vb.pp("iou_prediction_head"))?,
            obj_score_head: ThreeLayerMlp::new(d, d, 1, vb.pp("pred_obj_score_head"))?,
            num_mask_tokens,
        })
    }

    /// Decode mask logits (`256 × 256`) from conditioned `image_emb [1, 256, 64, 64]`,
    /// high-res FPN features `high_res = (feat_s0, feat_s1)`, dense positional encoding
    /// `image_pe [1, 256, 64, 64]`, and `(sparse_prompts, dense_prompts)`.
    pub fn forward(
        &self,
        image_emb: &Tensor,
        high_res: (&Tensor, &Tensor),
        image_pe: &Tensor,
        prompts: (&Tensor, &Tensor),
        multimask_output: bool,
    ) -> Result<DecodedMask> {
        let (feat_s0, feat_s1) = high_res;
        let (sparse_prompts, dense_prompts) = prompts;
        let output_tokens = Tensor::cat(&[&self.obj_score_token, &self.iou_token, &self.mask_tokens], 0)?.unsqueeze(0)?;
        let tokens = if sparse_prompts.dim(1)? > 0 { Tensor::cat(&[&output_tokens, sparse_prompts], 1)? } else { output_tokens };

        let src = (image_emb + dense_prompts)?;
        let (b, c, h, w) = src.dims4()?;
        let (hs, src_out) = self.transformer.forward(&src, image_pe, &tokens)?;

        let obj_token_out = hs.i((.., 0, ..))?;
        let iou_token_out = hs.i((.., 1, ..))?;
        let mask_tokens_out = hs.narrow(1, 2, self.num_mask_tokens)?;

        // Upsample 64×64 -> 128×128 (fuse feat_s1) -> 256×256 (fuse feat_s0).
        let src_2d = src_out.transpose(1, 2)?.contiguous()?.reshape((b, c, h, w))?;
        let s1 = self.conv_s1.forward(feat_s1)?;
        let s0 = self.conv_s0.forward(feat_s0)?;
        let up1 = (self.upscale_conv1.forward(&src_2d)? + s1)?;
        let up1 = layer_norm_2d(&up1, &self.upscale_ln_w, &self.upscale_ln_b, 1e-6)?.gelu_erf()?;
        let up2 = (self.upscale_conv2.forward(&up1)? + s0)?.gelu_erf()?;
        let (_, c_up, mh, mw) = up2.dims4()?;

        let mut hyper_rows = Vec::with_capacity(self.num_mask_tokens);
        for (i, mlp) in self.hypernetworks.iter().enumerate() {
            hyper_rows.push(mlp.forward(&mask_tokens_out.i((.., i, ..))?)?);
        }
        let hyper_in = Tensor::stack(&hyper_rows, 1)?; // [1, 4, 32]
        let masks_all = hyper_in.matmul(&up2.reshape((b, c_up, mh * mw))?)?.reshape((b, self.num_mask_tokens, mh, mw))?;

        let iou_logits = self.iou_head.forward(&iou_token_out)?;
        let iou_all = candle_nn::ops::sigmoid(&iou_logits)?.squeeze(0)?.to_vec1::<f32>()?;
        let object_score = self.obj_score_head.forward(&obj_token_out)?.squeeze(0)?.squeeze(0)?.to_scalar::<f32>()?;

        // Choose best mask index: single-mask uses slot 0; multimask chooses highest-IoU among 1..4.
        let chosen = if multimask_output && self.num_mask_tokens > 1 {
            (1..self.num_mask_tokens).max_by(|&a, &b| iou_all[a].total_cmp(&iou_all[b])).unwrap_or(1)
        } else {
            0
        };

        let best_mask_logits = masks_all.narrow(1, chosen, 1)?.contiguous()?;
        let mask_token_out = mask_tokens_out.i((.., chosen, ..))?.contiguous()?;
        let iou_score = iou_all[chosen];
        Ok(DecodedMask { best_mask_logits, iou_score, object_score, mask_token_out })
    }
}

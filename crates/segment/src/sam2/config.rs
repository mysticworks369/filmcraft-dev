//! SAM 2.1 architecture configuration shared across Tiny, Small, Base+, and Large variants.

use serde::Deserialize;

use crate::models::ModelVariant;

#[derive(Clone, Debug, Deserialize)]
pub struct Sam2Config {
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    pub vision_config: VisionConfig,
    pub prompt_encoder_config: PromptEncoderConfig,
    pub mask_decoder_config: MaskDecoderConfig,
    #[serde(default = "default_num_maskmem")]
    pub num_maskmem: usize,
    #[serde(default = "default_max_obj_ptrs")]
    pub max_object_pointers_in_encoder: usize,
    #[serde(default = "default_256")]
    pub memory_attention_hidden_size: usize,
    #[serde(default = "default_4")]
    pub memory_attention_num_layers: usize,
    #[serde(default = "default_1")]
    pub memory_attention_num_attention_heads: usize,
    #[serde(default = "default_2048")]
    pub memory_attention_feed_forward_hidden_size: usize,
    #[serde(default = "default_rope_theta")]
    pub memory_attention_rope_theta: f64,
    #[serde(default = "default_64")]
    pub memory_encoder_output_channels: usize,
    #[serde(default = "default_256")]
    pub memory_fuser_embed_dim: usize,
    #[serde(default = "default_1024")]
    pub memory_fuser_intermediate_dim: usize,
    #[serde(default = "default_2")]
    pub memory_fuser_num_layers: usize,
    #[serde(default = "default_sigmoid_scale")]
    pub sigmoid_scale_for_mem_enc: f64,
    #[serde(default = "default_sigmoid_bias")]
    pub sigmoid_bias_for_mem_enc: f64,
    #[serde(default = "default_true")]
    pub enable_occlusion_spatial_embedding: bool,
    #[serde(default = "default_true")]
    pub enable_temporal_pos_encoding_for_object_pointers: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct VisionConfig {
    pub backbone_channel_list: Vec<usize>,
    pub backbone_config: BackboneConfig,
    #[serde(default = "default_256")]
    pub fpn_hidden_size: usize,
    #[serde(default = "default_fpn_top_down")]
    pub fpn_top_down_levels: Vec<usize>,
    #[serde(default = "default_3")]
    pub num_feature_levels: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BackboneConfig {
    pub blocks_per_stage: Vec<usize>,
    pub embed_dim_per_stage: Vec<usize>,
    pub num_attention_heads_per_stage: Vec<usize>,
    pub global_attention_blocks: Vec<usize>,
    pub window_size_per_stage: Vec<usize>,
    pub window_positional_embedding_background_size: [usize; 2],
    #[serde(default = "default_3")]
    pub num_query_pool_stages: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PromptEncoderConfig {
    #[serde(default = "default_256")]
    pub hidden_size: usize,
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    #[serde(default = "default_16")]
    pub patch_size: usize,
    #[serde(default = "default_16")]
    pub mask_input_channels: usize,
    #[serde(default = "default_4")]
    pub num_point_embeddings: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MaskDecoderConfig {
    #[serde(default = "default_256")]
    pub hidden_size: usize,
    #[serde(default = "default_2")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_8")]
    pub num_attention_heads: usize,
    #[serde(default = "default_2048")]
    pub mlp_dim: usize,
    #[serde(default = "default_2")]
    pub attention_downsample_rate: usize,
    #[serde(default = "default_3")]
    pub num_multimask_outputs: usize,
    #[serde(default = "default_3")]
    pub iou_head_depth: usize,
    #[serde(default = "default_256")]
    pub iou_head_hidden_dim: usize,
}

impl Sam2Config {
    /// Built-in config matching Meta's published `config.json` for each SAM 2.1 Hiera variant.
    pub fn for_variant(variant: ModelVariant) -> Self {
        let (channels, blocks, dims, heads, global, win, bg) = match variant {
            ModelVariant::Tiny => {
                (vec![768, 384, 192, 96], vec![1, 2, 7, 2], vec![96, 192, 384, 768], vec![1, 2, 4, 8], vec![5, 7, 9], vec![8, 4, 14, 7], [7, 7])
            }
            ModelVariant::Small => {
                (vec![768, 384, 192, 96], vec![1, 2, 11, 2], vec![96, 192, 384, 768], vec![1, 2, 4, 8], vec![7, 10, 13], vec![8, 4, 14, 7], [7, 7])
            }
            ModelVariant::BasePlus => {
                (vec![896, 448, 224, 112], vec![2, 3, 16, 3], vec![112, 224, 448, 896], vec![2, 4, 8, 16], vec![12, 16, 20], vec![8, 4, 14, 7], [14, 14])
            }
            ModelVariant::Large => {
                (vec![1152, 576, 288, 144], vec![2, 6, 36, 4], vec![144, 288, 576, 1152], vec![2, 4, 8, 16], vec![23, 33, 43], vec![8, 4, 16, 8], [7, 7])
            }
        };
        Self {
            image_size: 1024,
            vision_config: VisionConfig {
                backbone_channel_list: channels,
                backbone_config: BackboneConfig {
                    blocks_per_stage: blocks,
                    embed_dim_per_stage: dims,
                    num_attention_heads_per_stage: heads,
                    global_attention_blocks: global,
                    window_size_per_stage: win,
                    window_positional_embedding_background_size: bg,
                    num_query_pool_stages: 3,
                    mlp_ratio: 4.0,
                    layer_norm_eps: 1e-6,
                },
                fpn_hidden_size: 256,
                fpn_top_down_levels: vec![2, 3],
                num_feature_levels: 3,
            },
            prompt_encoder_config: PromptEncoderConfig {
                hidden_size: 256,
                image_size: 1024,
                patch_size: 16,
                mask_input_channels: 16,
                num_point_embeddings: 4,
                layer_norm_eps: 1e-6,
            },
            mask_decoder_config: MaskDecoderConfig {
                hidden_size: 256,
                num_hidden_layers: 2,
                num_attention_heads: 8,
                mlp_dim: 2048,
                attention_downsample_rate: 2,
                num_multimask_outputs: 3,
                iou_head_depth: 3,
                iou_head_hidden_dim: 256,
            },
            num_maskmem: 7,
            max_object_pointers_in_encoder: 16,
            memory_attention_hidden_size: 256,
            memory_attention_num_layers: 4,
            memory_attention_num_attention_heads: 1,
            memory_attention_feed_forward_hidden_size: 2048,
            memory_attention_rope_theta: 10000.0,
            memory_encoder_output_channels: 64,
            memory_fuser_embed_dim: 256,
            memory_fuser_intermediate_dim: 1024,
            memory_fuser_num_layers: 2,
            sigmoid_scale_for_mem_enc: 20.0,
            sigmoid_bias_for_mem_enc: -10.0,
            enable_occlusion_spatial_embedding: true,
            enable_temporal_pos_encoding_for_object_pointers: true,
        }
    }
}

fn default_image_size() -> usize {
    1024
}
fn default_num_maskmem() -> usize {
    7
}
fn default_max_obj_ptrs() -> usize {
    16
}
fn default_256() -> usize {
    256
}
fn default_1024() -> usize {
    1024
}
fn default_2048() -> usize {
    2048
}
fn default_64() -> usize {
    64
}
fn default_16() -> usize {
    16
}
fn default_8() -> usize {
    8
}
fn default_4() -> usize {
    4
}
fn default_3() -> usize {
    3
}
fn default_2() -> usize {
    2
}
fn default_1() -> usize {
    1
}
fn default_rope_theta() -> f64 {
    10000.0
}
fn default_sigmoid_scale() -> f64 {
    20.0
}
fn default_sigmoid_bias() -> f64 {
    -10.0
}
fn default_true() -> bool {
    true
}
fn default_mlp_ratio() -> f64 {
    4.0
}
fn default_ln_eps() -> f64 {
    1e-6
}
fn default_fpn_top_down() -> Vec<usize> {
    vec![2, 3]
}

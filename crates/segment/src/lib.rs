//! FilmCraft object masking: SAM 2.1 Hiera model catalogue, downloader, pure-Rust SAM 2.1
//! inference and memory-bank video tracker (`feature = "sam2"`), prompt encoding (points,
//! bounding box, freehand lasso), and edge-aware guided filtering.

#[cfg(feature = "color-check")]
pub mod color_check;
pub mod guided;
pub mod models;
pub mod prompts;

#[cfg(feature = "sam2")]
pub mod sam2;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SegmentError {
    #[error("unknown segmentation model `{0}`")]
    UnknownModel(String),
    #[error("model `{0}` is not downloaded yet")]
    NotInstalled(String),
    #[error("object masking is not available in this build (built without the `sam2` feature)")]
    Unavailable,
    #[error("download failed: {0}")]
    Download(String),
    #[error("cancelled")]
    Cancelled,
    #[error("model error: {0}")]
    Model(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Whether this build includes the pure-Rust SAM 2.1 inference engine.
pub const fn available() -> bool {
    cfg!(feature = "sam2")
}

/// Whether this build can download SAM 2.1 model checkpoints over HTTPS.
pub const fn download_available() -> bool {
    cfg!(feature = "download")
}

/// Result of segmenting one frame.
#[derive(Clone, Debug)]
pub struct FrameMask {
    /// Width of the returned matte (`256` raw logits or full-frame refined matte).
    pub width: u32,
    /// Height of the returned matte.
    pub height: u32,
    /// Soft alpha matte in `[0, 255]` (`width * height` bytes, row-major).
    pub alpha: Vec<u8>,
    /// Raw `256 × 256` logits from the SAM 2.1 mask decoder (kept for iterative prompt refinement).
    pub low_res_logits: Vec<f32>,
    /// Predicted IoU confidence in `[0, 1]`.
    pub iou_score: f32,
    /// Object presence score logit (`> 0` present, `<= 0` occluded/absent).
    pub object_score: f32,
}

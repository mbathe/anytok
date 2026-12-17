//! `anytok-core` — Ultra-fast local pre-flight LLM token counter, multimodal X-Ray,
//! multi-model cost comparator, and AST-safe context budget fitter.

pub mod audit;
pub mod bpe;
pub mod engine;
pub mod fast_xray;
pub mod multimodal;
pub mod payload;
pub mod simd;
pub mod specs;

pub use audit::{AuditFileEntry, AuditReport, audit_directory};
pub use bpe::{
    FlatRankTable, TokenizerFamily, count_model_tokens_with_special, count_raw_bytes_lossy,
    count_text_tokens, count_text_tokens_known_ascii, count_text_tokens_with_special,
    global_bpe_table,
};
pub use engine::{
    AttachmentXrayEntry, CategoryShares, CompatibilityStatus, CountResult, FitOptions, FitReport,
    ModelComparisonRow, TokenBreakdown, ToolXrayEntry, WarningSeverity, XrayReport, XrayWarning,
    compare, count, fit_json_payload, xray, xray_with_registry,
};
pub use fast_xray::{
    XrayFastReport, XrayPartKind, XrayPartSlice, XraySession, xray_fast_json_bytes,
    xray_fast_parts,
};
pub use multimodal::{
    ImageDetail, ImageFormat, ImageMeta, MediaDurationMeta, PdfMeta, VisionSpec,
    inspect_image_base64_or_data_uri, inspect_image_bytes, inspect_media_duration_bytes,
    inspect_pdf_bytes,
};
pub use payload::{
    MessageRole, NormalizedMessage, NormalizedPart, NormalizedPayload, NormalizedTool,
};
pub use specs::{
    CostEstimate, CostOptions, ModelRegistry, ModelSpec, PricingSpec, global_registry,
    is_exact_model, resolve_model_fast,
};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

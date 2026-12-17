//! High-level Pre-Flight Engines: `count()`, `xray()`, `compare()`, and AST-Safe `fit()`.

use std::borrow::Cow;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::bpe::{TokenizerFamily, count_text_tokens};
use crate::multimodal::{ImageDetail, VisionSpec};
use crate::payload::{
    MessageRole, NormalizedMessage, NormalizedPart, NormalizedPayload, NormalizedTool, SchemaStats,
};
use crate::simd::{CacheBusterKind, detect_cache_busters};
use crate::specs::{CostEstimate, CostOptions, ModelRegistry, ModelSpec, global_registry};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountResult {
    pub model_id: String,
    pub provider: String,
    pub input_tokens: usize,
    pub context_window: usize,
    pub context_usage_ratio: f64,
    pub cacheable_prefix_tokens: usize,
    pub cost: CostEstimate,
    pub verified_accuracy: f64,
    pub exact_tokenizer: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenBreakdown {
    pub instructions_tokens: usize,
    pub system_tokens: usize,
    pub tools_tokens: usize,
    pub messages_total_tokens: usize,
    pub user_messages_tokens: usize,
    pub last_user_tokens: usize,
    pub assistant_messages_tokens: usize,
    pub reasoning_tokens: usize,
    pub tool_calls_tokens: usize,
    pub tool_results_tokens: usize,
    pub history_tokens: usize,
    pub media_total_tokens: usize,
    pub image_tokens: usize,
    pub pdf_tokens: usize,
    pub audio_video_tokens: usize,
    pub structured_output_tokens: usize,
    pub framing_overhead_tokens: usize,
    pub message_count: usize,
    pub tool_count: usize,
    pub tool_call_count: usize,
    pub tool_result_count: usize,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CategoryShares {
    pub instructions_pct: f64,
    pub tools_pct: f64,
    pub messages_total_pct: f64,
    pub user_messages_pct: f64,
    pub last_user_pct: f64,
    pub assistant_messages_pct: f64,
    pub reasoning_pct: f64,
    pub tool_calls_pct: f64,
    pub tool_results_pct: f64,
    pub media_pct: f64,
    pub structured_output_pct: f64,
    pub framing_overhead_pct: f64,
}

impl TokenBreakdown {
    #[inline]
    pub fn compute_shares(&self, total_input_tokens: usize) -> CategoryShares {
        if total_input_tokens == 0 {
            return CategoryShares::default();
        }
        let inv = 100.0 / (total_input_tokens as f64);
        CategoryShares {
            instructions_pct: (self.instructions_tokens as f64) * inv,
            tools_pct: (self.tools_tokens as f64) * inv,
            messages_total_pct: (self.messages_total_tokens as f64) * inv,
            user_messages_pct: (self.user_messages_tokens as f64) * inv,
            last_user_pct: (self.last_user_tokens as f64) * inv,
            assistant_messages_pct: (self.assistant_messages_tokens as f64) * inv,
            reasoning_pct: (self.reasoning_tokens as f64) * inv,
            tool_calls_pct: (self.tool_calls_tokens as f64) * inv,
            tool_results_pct: (self.tool_results_tokens as f64) * inv,
            media_pct: (self.media_total_tokens as f64) * inv,
            structured_output_pct: (self.structured_output_tokens as f64) * inv,
            framing_overhead_pct: (self.framing_overhead_tokens as f64) * inv,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolXrayEntry {
    pub name: String,
    pub tokens: usize,
    pub property_count: usize,
    pub share_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentXrayEntry {
    pub kind: Cow<'static, str>,
    pub label: String,
    pub dimensions_or_info: String,
    pub effective_info: String,
    pub tokens: usize,
    pub potential_low_detail_savings: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WarningSeverity {
    Info,
    Warn,
    Critical,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XrayWarning {
    pub severity: WarningSeverity,
    pub code: Cow<'static, str>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XrayReport {
    pub summary: CountResult,
    pub breakdown: TokenBreakdown,
    pub shares: CategoryShares,
    pub tool_ranking: Vec<ToolXrayEntry>,
    pub attachments: Vec<AttachmentXrayEntry>,
    pub warnings: Vec<XrayWarning>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CompatibilityStatus {
    Ok,
    Tier2Pricing,
    UnsupportedModality,
    ContextExceeded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelComparisonRow {
    pub model_id: String,
    pub provider: String,
    pub input_tokens: usize,
    pub context_window: usize,
    pub context_pct: f64,
    pub uncached_cost_usd: f64,
    pub cached_cost_usd: f64,
    pub status: CompatibilityStatus,
    pub verified_accuracy: f64,
    pub exact_tokenizer: bool,
}

// ============================================================================
// Core Counting & X-Ray Implementation
// ============================================================================

pub fn count(
    payload: &NormalizedPayload,
    model_name: Option<&str>,
    cost_opts: CostOptions,
) -> Result<CountResult, String> {
    let report = xray_with_registry(payload, model_name, cost_opts, global_registry())?;
    Ok(report.summary)
}

pub fn xray(
    payload: &NormalizedPayload,
    model_name: Option<&str>,
    cost_opts: CostOptions,
) -> Result<XrayReport, String> {
    xray_with_registry(payload, model_name, cost_opts, global_registry())
}

pub fn xray_with_registry(
    payload: &NormalizedPayload,
    model_name: Option<&str>,
    mut cost_opts: CostOptions,
    registry: &ModelRegistry,
) -> Result<XrayReport, String> {
    let target = model_name
        .or(payload.detected_model.as_deref())
        .unwrap_or("openai/gpt-4o");
    let spec = registry
        .resolve(target)
        .ok_or_else(|| format!("Unknown model '{target}'. Check `anytok models` or add a TOML spec."))?;

    let fam = spec.tokenizer;
    let mut breakdown = TokenBreakdown::default();
    let mut attachments = Vec::new();
    let mut warnings = Vec::new();
    let mut unsupported_modality = false;
    let mut explicit_cached_tokens = 0usize;

    // 1. Base conversation framing overhead
    breakdown.framing_overhead_tokens += spec.chat_overhead.base_tokens;

    // 2. System prompt / instructions parts + Cache-buster SIMD lint
    if !payload.system_parts.is_empty() {
        breakdown.framing_overhead_tokens += spec.chat_overhead.per_message_tokens;
        for part in &payload.system_parts {
            if let NormalizedPart::Text {
                text,
                cache_control,
            }
            | NormalizedPart::Reasoning {
                text,
                cache_control,
            } = part
            {
                let t = count_text_tokens(text, fam);
                breakdown.system_tokens += t;
                if *cache_control {
                    explicit_cached_tokens += t;
                }
                for cb in detect_cache_busters(text) {
                    let msg = match cb {
                        CacheBusterKind::IsoTimestamp(offset) => format!(
                            "Dynamic ISO timestamp in system prompt (byte {offset}) breaks prompt caching!"
                        ),
                        CacheBusterKind::Uuid(offset) => format!(
                            "Dynamic UUID in system prompt (byte {offset}) breaks prompt caching!"
                        ),
                    };
                    warnings.push(XrayWarning {
                        severity: WarningSeverity::Warn,
                        code: Cow::Borrowed("CACHE_BUSTER_IN_SYSTEM"),
                        message: msg,
                    });
                }
            }
        }
        breakdown.instructions_tokens = breakdown.system_tokens;
    }

    // 3. Tools & MCP Schema Overhead (parallelized with Rayon when >= 8 tools)
    breakdown.tool_count = payload.tools.len();
    let mut tool_ranking = Vec::with_capacity(payload.tools.len());
    if !payload.tools.is_empty() {
        breakdown.tools_tokens += spec.tools_overhead.activation_tokens;

        let tool_counts: Vec<(String, usize, usize, bool)> = if payload.tools.len() >= 8 {
            payload
                .tools
                .par_iter()
                .map(|t| compute_single_tool_tokens(t, spec, fam))
                .collect()
        } else {
            payload
                .tools
                .iter()
                .map(|t| compute_single_tool_tokens(t, spec, fam))
                .collect()
        };

        for (name, tok, prop_count, cached) in tool_counts {
            breakdown.tools_tokens += tok;
            if cached {
                explicit_cached_tokens += tok;
            }
            tool_ranking.push(ToolXrayEntry {
                name,
                tokens: tok,
                property_count: prop_count,
                share_pct: 0.0, // Filled once total_input_tokens is known
            });
        }
        tool_ranking.sort_unstable_by(|a, b| b.tokens.cmp(&a.tokens));
    }

    // 4. Structured Outputs (`response_format` JSON Schema)
    if let Some(so) = &payload.structured_output_schema {
        breakdown.structured_output_tokens +=
            spec.tools_overhead.structured_output_base_tokens + score_schema_stats(so, spec, fam);
    }

    // 5. Messages (User / Assistant / Reasoning / ToolCalls / ToolResults + Multimodal Attachments)
    breakdown.message_count = payload.messages.len();
    let last_user_idx = payload
        .messages
        .iter()
        .rposition(|m| m.role == MessageRole::User);

    for (idx, msg) in payload.messages.iter().enumerate() {
        let is_last_user = Some(idx) == last_user_idx;
        breakdown.framing_overhead_tokens += spec.chat_overhead.per_message_tokens;
        if msg.name.is_some() {
            breakdown.framing_overhead_tokens += spec.chat_overhead.per_name_tokens;
        }

        for part in &msg.parts {
            match part {
                NormalizedPart::Text {
                    text,
                    cache_control,
                } => {
                    let t = count_text_tokens(text, fam);
                    match msg.role {
                        MessageRole::User => {
                            breakdown.user_messages_tokens += t;
                            if is_last_user {
                                breakdown.last_user_tokens += t;
                            } else {
                                breakdown.history_tokens += t;
                            }
                        }
                        MessageRole::Assistant => {
                            breakdown.assistant_messages_tokens += t;
                            breakdown.history_tokens += t;
                        }
                        MessageRole::Tool => {
                            breakdown.tool_results_tokens += t;
                            breakdown.tool_result_count += 1;
                            breakdown.history_tokens += t;
                        }
                        MessageRole::System => {
                            breakdown.system_tokens += t;
                            breakdown.instructions_tokens = breakdown.system_tokens;
                        }
                    }
                    if *cache_control {
                        explicit_cached_tokens += t;
                    }
                }
                NormalizedPart::Reasoning {
                    text,
                    cache_control,
                } => {
                    let t = count_text_tokens(text, fam);
                    breakdown.reasoning_tokens += t;
                    breakdown.history_tokens += t;
                    if *cache_control {
                        explicit_cached_tokens += t;
                    }
                }
                NormalizedPart::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => {
                    breakdown.framing_overhead_tokens += spec.chat_overhead.tool_call_tokens;
                    let t = count_text_tokens(id, fam)
                        + count_text_tokens(name, fam)
                        + count_text_tokens(arguments_json, fam);
                    breakdown.tool_calls_tokens += t;
                    breakdown.tool_call_count += 1;
                    breakdown.history_tokens += t;
                }
                NormalizedPart::ToolResult {
                    tool_call_id,
                    content_text,
                } => {
                    breakdown.framing_overhead_tokens += spec.chat_overhead.tool_result_tokens;
                    let t =
                        count_text_tokens(tool_call_id, fam) + count_text_tokens(content_text, fam);
                    breakdown.tool_results_tokens += t;
                    breakdown.tool_result_count += 1;
                    breakdown.history_tokens += t;
                }
                NormalizedPart::Image {
                    label,
                    meta,
                    detail,
                    cache_control,
                } => {
                    if matches!(spec.vision, VisionSpec::Unsupported) {
                        unsupported_modality = true;
                        warnings.push(XrayWarning {
                            severity: WarningSeverity::Critical,
                            code: Cow::Borrowed("UNSUPPORTED_IMAGE_MODALITY"),
                            message: format!("Model '{}' does not support image inputs.", spec.id),
                        });
                    } else {
                        let (img_tok, (eff_w, eff_h)) =
                            spec.vision
                                .count_image_tokens(meta.width, meta.height, *detail);
                        let (low_tok, _) = spec.vision.count_image_tokens(
                            meta.width,
                            meta.height,
                            ImageDetail::Low,
                        );
                        let savings = img_tok.saturating_sub(low_tok);
                        breakdown.image_tokens += img_tok;
                        if *cache_control {
                            explicit_cached_tokens += img_tok;
                        }

                        if meta.width > eff_w.saturating_mul(2)
                            || meta.height > eff_h.saturating_mul(2)
                        {
                            warnings.push(XrayWarning {
                                severity: WarningSeverity::Info,
                                code: Cow::Borrowed("OVERSIZED_IMAGE"),
                                message: format!(
                                    "Image '{}' ({}x{}) is downscaled to {}x{} by {}; pre-resizing saves upload latency.",
                                    label, meta.width, meta.height, eff_w, eff_h, spec.provider
                                ),
                            });
                        }

                        attachments.push(AttachmentXrayEntry {
                            kind: Cow::Borrowed("image"),
                            label: label.clone(),
                            dimensions_or_info: format!("{}x{}", meta.width, meta.height),
                            effective_info: format!("{}x{} ({:?})", eff_w, eff_h, detail),
                            tokens: img_tok,
                            potential_low_detail_savings: savings,
                        });
                    }
                }
                NormalizedPart::Pdf {
                    label,
                    meta,
                    extracted_text,
                    cache_control,
                } => {
                    let pdf_tok = if let Some(txt) = extracted_text {
                        count_text_tokens(txt, fam)
                            + (meta.page_count as usize)
                                * (spec.media.pdf_tokens_per_page.saturating_sub(450))
                    } else {
                        (meta.page_count as usize) * spec.media.pdf_tokens_per_page
                    };
                    breakdown.pdf_tokens += pdf_tok;
                    if *cache_control {
                        explicit_cached_tokens += pdf_tok;
                    }
                    attachments.push(AttachmentXrayEntry {
                        kind: Cow::Borrowed("pdf"),
                        label: label.clone(),
                        dimensions_or_info: format!("{} pages", meta.page_count),
                        effective_info: format!("{} tok/page policy", spec.media.pdf_tokens_per_page),
                        tokens: pdf_tok,
                        potential_low_detail_savings: 0,
                    });
                }
                NormalizedPart::AudioVideo {
                    label,
                    duration_secs,
                    is_video,
                } => {
                    let rate = if *is_video {
                        spec.media.video_tokens_per_sec
                    } else {
                        spec.media.audio_tokens_per_sec
                    };
                    if rate <= 0.0 {
                        unsupported_modality = true;
                        warnings.push(XrayWarning {
                            severity: WarningSeverity::Critical,
                            code: Cow::Borrowed("UNSUPPORTED_AUDIO_VIDEO"),
                            message: format!(
                                "Model '{}' does not natively accept {} streams.",
                                spec.id,
                                if *is_video { "video" } else { "audio" }
                            ),
                        });
                    } else {
                        let av_tok = (duration_secs * rate).ceil() as usize;
                        breakdown.audio_video_tokens += av_tok;
                        attachments.push(AttachmentXrayEntry {
                            kind: Cow::Borrowed(if *is_video { "video" } else { "audio" }),
                            label: label.clone(),
                            dimensions_or_info: format!("{duration_secs:.1}s"),
                            effective_info: format!("{rate:.0} tok/s"),
                            tokens: av_tok,
                            potential_low_detail_savings: 0,
                        });
                    }
                }
            }
        }
    }

    breakdown.instructions_tokens = breakdown.system_tokens;
    breakdown.messages_total_tokens = breakdown.user_messages_tokens
        + breakdown.assistant_messages_tokens
        + breakdown.reasoning_tokens
        + breakdown.tool_calls_tokens
        + breakdown.tool_results_tokens;
    breakdown.media_total_tokens =
        breakdown.image_tokens + breakdown.pdf_tokens + breakdown.audio_video_tokens;

    let total_input_tokens = breakdown.system_tokens
        + breakdown.tools_tokens
        + breakdown.media_total_tokens
        + breakdown.messages_total_tokens
        + breakdown.structured_output_tokens
        + breakdown.framing_overhead_tokens;

    let shares = breakdown.compute_shares(total_input_tokens);

    // Update tool percentage shares
    if total_input_tokens > 0 {
        for entry in &mut tool_ranking {
            entry.share_pct = (entry.tokens as f64 / total_input_tokens as f64) * 100.0;
        }
    }

    // Automatic cacheable prefix calculation (System + Tools >= 1024 tokens are auto-cacheable on OpenAI/Gemini/DeepSeek)
    let static_prefix = breakdown.system_tokens + breakdown.tools_tokens;
    let cacheable_prefix_tokens = if explicit_cached_tokens > 0 {
        explicit_cached_tokens
    } else if static_prefix >= 1024 && spec.provider != "anthropic" {
        static_prefix
    } else {
        0
    };

    if cost_opts.cached_input_tokens == 0 && explicit_cached_tokens > 0 {
        cost_opts.cached_input_tokens = explicit_cached_tokens;
    }

    // Diagnostic Linting Rules
    if total_input_tokens > 0 {
        let tool_ratio = breakdown.tools_tokens as f64 / total_input_tokens as f64;
        if breakdown.tools_tokens >= 3000 || (breakdown.tools_tokens >= 600 && tool_ratio > 0.35) {
            let heaviest = tool_ranking
                .first()
                .map_or("unknown", |t| t.name.as_str());
            warnings.push(XrayWarning {
                severity: WarningSeverity::Warn,
                code: Cow::Borrowed("MCP_TOOL_BLOAT"),
                message: format!(
                    "{} tools consume {} tokens ({:.1}% of total input). Heaviest tool: '{}'.",
                    payload.tools.len(),
                    breakdown.tools_tokens,
                    tool_ratio * 100.0,
                    heaviest
                ),
            });
        }
    }

    let cost = spec.estimate_cost(total_input_tokens, cost_opts);
    if cost.tier2_triggered {
        warnings.push(XrayWarning {
            severity: WarningSeverity::Warn,
            code: Cow::Borrowed("TIER2_PRICING_TRIGGERED"),
            message: format!(
                "Input ({} tokens) crosses {} long-context pricing tier threshold!",
                total_input_tokens, spec.id
            ),
        });
    }

    let total_required =
        total_input_tokens + cost_opts.expected_output_tokens + cost_opts.reasoning_budget_tokens;
    if total_required > spec.context_window {
        warnings.push(XrayWarning {
            severity: WarningSeverity::Critical,
            code: Cow::Borrowed("CONTEXT_WINDOW_EXCEEDED"),
            message: format!(
                "Payload requires {} tokens, exceeding {} limit of {} tokens! Use `anytok fit`.",
                total_required, spec.id, spec.context_window
            ),
        });
    }

    if unsupported_modality && warnings.is_empty() {
        warnings.push(XrayWarning {
            severity: WarningSeverity::Critical,
            code: Cow::Borrowed("UNSUPPORTED_MODALITY"),
            message: "Payload contains unsupported multimodal blocks for target model.".to_string(),
        });
    }

    let summary = CountResult {
        model_id: spec.id.clone(),
        provider: spec.provider.clone(),
        input_tokens: total_input_tokens,
        context_window: spec.context_window,
        context_usage_ratio: (total_input_tokens as f64) / (spec.context_window.max(1) as f64),
        cacheable_prefix_tokens,
        cost,
        verified_accuracy: spec.verified_accuracy,
        exact_tokenizer: spec.is_exact_tokenizer(),
    };

    Ok(XrayReport {
        summary,
        breakdown,
        shares,
        tool_ranking,
        attachments,
        warnings,
    })
}

fn compute_single_tool_tokens(
    tool: &NormalizedTool,
    spec: &ModelSpec,
    fam: TokenizerFamily,
) -> (String, usize, usize, bool) {
    let mut tok = spec.tools_overhead.per_tool_tokens;
    tok += count_text_tokens(&tool.name, fam);
    if !tool.description.is_empty() {
        tok += count_text_tokens(&tool.description, fam);
    }
    tok += score_schema_stats(&tool.schema_stats, spec, fam);
    (
        tool.name.clone(),
        tok,
        tool.schema_stats.property_count,
        tool.cache_control,
    )
}

fn score_schema_stats(stats: &SchemaStats, spec: &ModelSpec, fam: TokenizerFamily) -> usize {
    let mut tok = stats.property_count * spec.tools_overhead.per_property_tokens
        + stats.enum_items * spec.tools_overhead.enum_item_tokens;
    for frag in &stats.string_fragments {
        tok += count_text_tokens(frag, fam);
    }
    tok
}

// ============================================================================
// Parallel Multi-Model Comparison (`compare`)
// ============================================================================

pub fn compare(
    payload: &NormalizedPayload,
    models: Option<&[String]>,
    cost_opts: CostOptions,
) -> Vec<ModelComparisonRow> {
    let reg = global_registry();
    let target_specs: Vec<&ModelSpec> = match models {
        Some(names) if names.len() == 1 && names[0] == "*" => reg.all_models().iter().collect(),
        Some(names) if !names.is_empty() => {
            names.iter().filter_map(|n| reg.resolve(n)).collect()
        }
        _ => reg.all_models().iter().take(20).collect(),
    };

    let mut rows: Vec<ModelComparisonRow> = target_specs
        .into_par_iter()
        .filter_map(|spec| {
            let report = xray_with_registry(payload, Some(&spec.id), cost_opts, reg).ok()?;
            let has_unsupported = report.warnings.iter().any(|w| {
                matches!(
                    w.code.as_ref(),
                    "UNSUPPORTED_IMAGE_MODALITY"
                        | "UNSUPPORTED_AUDIO_VIDEO"
                        | "UNSUPPORTED_MODALITY"
                )
            });
            let status = if has_unsupported {
                CompatibilityStatus::UnsupportedModality
            } else if report
                .warnings
                .iter()
                .any(|w| w.code == "CONTEXT_WINDOW_EXCEEDED")
            {
                CompatibilityStatus::ContextExceeded
            } else if report.summary.cost.tier2_triggered {
                CompatibilityStatus::Tier2Pricing
            } else {
                CompatibilityStatus::Ok
            };

            // Simulate cost assuming static prefix (`system + tools` >= 1024) hits prompt cache!
            let simulated_cache_tokens = (report.breakdown.system_tokens
                + report.breakdown.tools_tokens)
                .max(report.summary.cacheable_prefix_tokens);
            let cached_est = spec.estimate_cost(
                report.summary.input_tokens,
                CostOptions {
                    cached_input_tokens: if simulated_cache_tokens >= 1024 {
                        simulated_cache_tokens
                    } else {
                        0
                    },
                    ..cost_opts
                },
            );

            Some(ModelComparisonRow {
                model_id: spec.id.clone(),
                provider: spec.provider.clone(),
                input_tokens: report.summary.input_tokens,
                context_window: spec.context_window,
                context_pct: report.summary.context_usage_ratio * 100.0,
                uncached_cost_usd: report.summary.cost.uncached_baseline_usd,
                cached_cost_usd: cached_est.total_cost_usd,
                status,
                verified_accuracy: spec.verified_accuracy,
                exact_tokenizer: spec.is_exact_tokenizer(),
            })
        })
        .collect();

    // Sort valid models first, then by lowest uncached cost
    rows.sort_by(|a, b| {
        let rank_a = matches!(a.status, CompatibilityStatus::Ok | CompatibilityStatus::Tier2Pricing);
        let rank_b = matches!(b.status, CompatibilityStatus::Ok | CompatibilityStatus::Tier2Pricing);
        rank_b.cmp(&rank_a).then_with(|| {
            a.uncached_cost_usd
                .partial_cmp(&b.uncached_cost_usd)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    rows
}

// ============================================================================
// AST-Safe Budget & Context Guard (`fit`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitOptions {
    pub model: String,
    pub max_input_tokens: Option<usize>,
    pub max_cost_usd: Option<f64>,
    #[serde(default)]
    pub reserve_output_tokens: usize,
    #[serde(default = "default_tool_trunc_chars")]
    pub max_old_tool_result_chars: usize,
}

fn default_tool_trunc_chars() -> usize {
    1200
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitReport {
    pub payload: Value,
    pub original_tokens: usize,
    pub final_tokens: usize,
    pub saved_tokens: usize,
    pub original_cost_usd: f64,
    pub final_cost_usd: f64,
    pub truncated_tool_outputs: usize,
    pub downgraded_images: usize,
    pub dropped_messages: usize,
    pub fits_budget: bool,
}

/// Automatically trims an OpenAI/Anthropic JSON request payload to satisfy `max_input_tokens`
/// and `max_cost_usd` WITHOUT ever breaking `tool_calls` <-> `tool_result` pairing!
pub fn fit_json_payload(mut payload: Value, opts: &FitOptions) -> Result<FitReport, String> {
    let reg = global_registry();
    let spec = reg
        .resolve(&opts.model)
        .ok_or_else(|| format!("Unknown model '{}'", opts.model))?;

    let effective_max_tokens = opts
        .max_input_tokens
        .unwrap_or_else(|| spec.context_window.saturating_sub(opts.reserve_output_tokens))
        .min(spec.context_window.saturating_sub(opts.reserve_output_tokens));

    let measure = |val: &Value| -> Result<(usize, f64), String> {
        let norm = NormalizedPayload::from_json_value(val);
        let res = count(
            &norm,
            Some(&spec.id),
            CostOptions {
                expected_output_tokens: opts.reserve_output_tokens,
                ..CostOptions::default()
            },
        )?;
        Ok((res.input_tokens, res.cost.total_cost_usd))
    };

    let within_budget = |tok: usize, cost: f64| -> bool {
        tok <= effective_max_tokens && opts.max_cost_usd.is_none_or(|max_c| cost <= max_c)
    };

    let (orig_tok, orig_cost) = measure(&payload)?;
    if within_budget(orig_tok, orig_cost) {
        return Ok(FitReport {
            payload,
            original_tokens: orig_tok,
            final_tokens: orig_tok,
            saved_tokens: 0,
            original_cost_usd: orig_cost,
            final_cost_usd: orig_cost,
            truncated_tool_outputs: 0,
            downgraded_images: 0,
            dropped_messages: 0,
            fits_budget: true,
        });
    }

    let mut truncated_tool_outputs = 0usize;
    let mut downgraded_images = 0usize;
    let mut dropped_messages = 0usize;

    // Strategy 1: Truncate bloated historical `tool` / `tool_result` outputs first!
    if let Some(msgs) = payload.get_mut("messages").and_then(Value::as_array_mut) {
        let keep_tail = 2usize; // Keep most recent interaction intact
        let limit = msgs.len().saturating_sub(keep_tail);
        for m in msgs.iter_mut().take(limit) {
            if truncate_message_tool_output(m, opts.max_old_tool_result_chars) {
                truncated_tool_outputs += 1;
            }
        }
    }

    let (mut cur_tok, mut cur_cost) = measure(&payload)?;
    if within_budget(cur_tok, cur_cost) {
        return Ok(FitReport {
            payload,
            original_tokens: orig_tok,
            final_tokens: cur_tok,
            saved_tokens: orig_tok.saturating_sub(cur_tok),
            original_cost_usd: orig_cost,
            final_cost_usd: cur_cost,
            truncated_tool_outputs,
            downgraded_images,
            dropped_messages,
            fits_budget: true,
        });
    }

    // Strategy 2: Downgrade historical high-res `image_url` blocks to `"detail": "low"`
    if let Some(msgs) = payload.get_mut("messages").and_then(Value::as_array_mut) {
        let limit = msgs.len().saturating_sub(1);
        for m in msgs.iter_mut().take(limit) {
            downgraded_images += downgrade_message_images_to_low(m);
        }
    }

    if downgraded_images > 0 {
        (cur_tok, cur_cost) = measure(&payload)?;
        if within_budget(cur_tok, cur_cost) {
            return Ok(FitReport {
                payload,
                original_tokens: orig_tok,
                final_tokens: cur_tok,
                saved_tokens: orig_tok.saturating_sub(cur_tok),
                original_cost_usd: orig_cost,
                final_cost_usd: cur_cost,
                truncated_tool_outputs,
                downgraded_images,
                dropped_messages,
                fits_budget: true,
            });
        }
    }

    // Strategy 3: Drop oldest indivisible conversational groups (preserving system messages & tool_call <-> tool_result pairs!)
    loop {
        let removed = if let Some(msgs) = payload.get_mut("messages").and_then(Value::as_array_mut)
        {
            drop_oldest_atomic_turn_group(msgs)
        } else {
            0
        };

        if removed == 0 {
            break;
        }
        dropped_messages += removed;
        (cur_tok, cur_cost) = measure(&payload)?;
        if within_budget(cur_tok, cur_cost) {
            break;
        }
    }

    Ok(FitReport {
        payload,
        original_tokens: orig_tok,
        final_tokens: cur_tok,
        saved_tokens: orig_tok.saturating_sub(cur_tok),
        original_cost_usd: orig_cost,
        final_cost_usd: cur_cost,
        truncated_tool_outputs,
        downgraded_images,
        dropped_messages,
        fits_budget: within_budget(cur_tok, cur_cost),
    })
}

fn truncate_message_tool_output(msg: &mut Value, max_chars: usize) -> bool {
    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    let mut changed = false;

    // OpenAI `role: "tool"`
    if role == "tool" || role == "function" {
        if let Some(s) = msg.get("content").and_then(Value::as_str)
            && s.chars().count() > max_chars
        {
            let kept: String = s.chars().take(max_chars).collect();
            msg["content"] = json!(format!("{kept}\n...[truncated by anytok]..."));
            return true;
        }
    }

    // Anthropic `content: [{ "type": "tool_result", "content": "..." }]`
    if let Some(arr) = msg.get_mut("content").and_then(Value::as_array_mut) {
        for block in arr {
            if block.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(s) = block.get("content").and_then(Value::as_str)
                && s.chars().count() > max_chars
            {
                let kept: String = s.chars().take(max_chars).collect();
                block["content"] = json!(format!("{kept}\n...[truncated by anytok]..."));
                changed = true;
            }
        }
    }
    changed
}

fn downgrade_message_images_to_low(msg: &mut Value) -> usize {
    let mut count = 0usize;
    if let Some(arr) = msg.get_mut("content").and_then(Value::as_array_mut) {
        for block in arr {
            if block.get("type").and_then(Value::as_str) == Some("image_url")
                && let Some(img_obj) = block.get_mut("image_url").and_then(Value::as_object_mut)
            {
                let cur = img_obj.get("detail").and_then(Value::as_str).unwrap_or("auto");
                if cur != "low" {
                    img_obj.insert("detail".to_string(), json!("low"));
                    count += 1;
                }
            }
        }
    }
    count
}

/// Drops the oldest non-system turn group while keeping `tool_calls` and their matching
/// `tool` / `tool_result` responses strictly atomic (never leaves an orphaned tool message!),
/// and always preserves at least the final user message.
fn drop_oldest_atomic_turn_group(msgs: &mut Vec<Value>) -> usize {
    // Find first non-system message
    let Some(first_idx) = msgs.iter().position(|m| {
        !matches!(
            m.get("role").and_then(Value::as_str),
            Some("system" | "developer")
        )
    }) else {
        return 0;
    };

    // Never drop the last remaining non-system message!
    if first_idx + 1 >= msgs.len() {
        return 0;
    }

    let mut end_idx = first_idx + 1;
    let mut pending_tool_ids: FxHashSet<String> = collect_tool_call_ids(&msgs[first_idx]);

    // If this message initiated tool calls (or if the immediately following message is an assistant tool_call
    // replying to a dropped user turn), absorb the entire tool chain so no orphaned tool_result remains!
    if pending_tool_ids.is_empty()
        && end_idx < msgs.len()
        && msgs[first_idx].get("role").and_then(Value::as_str) == Some("user")
        && msgs[end_idx].get("role").and_then(Value::as_str) == Some("assistant")
    {
        let next_ids = collect_tool_call_ids(&msgs[end_idx]);
        if !next_ids.is_empty() && end_idx + 1 < msgs.len() {
            pending_tool_ids = next_ids;
            end_idx += 1;
        }
    }

    while !pending_tool_ids.is_empty() && end_idx < msgs.len() {
        let answered = collect_tool_result_ids(&msgs[end_idx]);
        let is_tool_role = matches!(
            msgs[end_idx].get("role").and_then(Value::as_str),
            Some("tool" | "function")
        );
        if answered.is_empty() && !is_tool_role {
            break;
        }
        for id in answered {
            pending_tool_ids.remove(&id);
        }
        end_idx += 1;
    }

    // Never remove *everything* including the final message
    if end_idx >= msgs.len() {
        return 0;
    }

    let count = end_idx - first_idx;
    msgs.drain(first_idx..end_idx);
    count
}

fn collect_tool_call_ids(msg: &Value) -> FxHashSet<String> {
    let mut ids = FxHashSet::default();
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            if let Some(id) = tc.get("id").and_then(Value::as_str) {
                ids.insert(id.to_string());
            }
        }
    }
    if let Some(arr) = msg.get("content").and_then(Value::as_array) {
        for b in arr {
            if b.get("type").and_then(Value::as_str) == Some("tool_use")
                && let Some(id) = b.get("id").and_then(Value::as_str)
            {
                ids.insert(id.to_string());
            }
        }
    }
    ids
}

fn collect_tool_result_ids(msg: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(id) = msg.get("tool_call_id").and_then(Value::as_str) {
        out.push(id.to_string());
    }
    if let Some(arr) = msg.get("content").and_then(Value::as_array) {
        for b in arr {
            if b.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(id) = b.get("tool_use_id").and_then(Value::as_str)
            {
                out.push(id.to_string());
            }
        }
    }
    out
}

/// Convenience helper for `NormalizedMessage` construction in tests and SDK consumers.
pub fn count_raw_messages(messages: Vec<NormalizedMessage>, model: &str) -> Result<CountResult, String> {
    let payload = NormalizedPayload {
        detected_model: Some(model.to_string()),
        messages,
        ..NormalizedPayload::default()
    };
    count(&payload, Some(model), CostOptions::default())
}

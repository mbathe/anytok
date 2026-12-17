//! Native N-API (`napi8`) bindings for Node.js, Bun, Deno, and TypeScript.

use std::path::Path;

use anytok_core::{
    CostOptions, FitOptions, ImageDetail, NormalizedPayload, XraySession as CoreXraySession,
    audit_directory,
    bpe::{count_model_tokens_with_special, count_text_tokens, preload_all_exact_tables},
    compare as core_compare, count as core_count, fit_json_payload, global_registry,
    is_exact_model as core_is_exact_model, resolve_model_fast, version as core_version,
    xray as core_xray, xray_fast_json_bytes,
};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use rayon::prelude::*;
use serde_json::Value;

#[napi(object)]
#[derive(Default)]
pub struct CountJsOptions {
    pub model: Option<String>,
    pub output_tokens: Option<u32>,
    pub batch_mode: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct CompareJsOptions {
    pub models: Option<Vec<String>>,
    pub all_models: Option<bool>,
    pub output_tokens: Option<u32>,
}

#[napi(object)]
#[derive(Default)]
pub struct FitJsOptions {
    pub model: Option<String>,
    pub max_input_tokens: Option<u32>,
    pub max_cost_usd: Option<f64>,
    pub reserve_output_tokens: Option<u32>,
}

fn parse_js_payload(payload: Value) -> (NormalizedPayload, Option<Value>) {
    match payload {
        Value::String(s) => {
            if let Ok(v) = serde_json::from_str::<Value>(&s)
                && v.is_object()
            {
                let norm = NormalizedPayload::from_json_value(&v);
                return (norm, Some(v));
            }
            (NormalizedPayload::from_plain_text(s), None)
        }
        other => {
            let norm = NormalizedPayload::from_json_value(&other);
            (norm, Some(other))
        }
    }
}

#[napi]
pub fn version() -> String {
    core_version().to_string()
}

/// Exact SIMD + zero-copy `mmap` raw text token count across 810 models & 49 embedded official vocabularies.
/// Defaults to ordinary-text semantics (`special_tokens = false`, `0.00 ns` overhead, matching `tiktoken.encode_ordinary`);
/// pass `special_tokens = true` to recognize `<|im_end|>`, `<|endoftext|>`, `<s>`, `[CLS]`, etc. as 1 token.
#[napi]
pub fn count_raw(text: String, model: Option<String>, special_tokens: Option<bool>) -> Result<u32> {
    let mid = model.as_deref().unwrap_or("openai/gpt-4o");
    let spec = resolve_model_fast(mid)
        .ok_or_else(|| Error::from_reason(format!("Unknown model '{mid}'")))?;
    let n = if special_tokens.unwrap_or(false) {
        count_model_tokens_with_special(&text, mid, &spec.id, spec.tokenizer)
    } else {
        count_text_tokens(&text, spec.tokenizer)
    };
    Ok(n as u32)
}

/// Multi-core `rayon` parallel batch token counting (`string[] -> number[]`).
#[napi]
pub fn count_batch(
    texts: Vec<String>,
    model: Option<String>,
    special_tokens: Option<bool>,
) -> Result<Vec<u32>> {
    let mid = model.as_deref().unwrap_or("openai/gpt-4o");
    let spec = resolve_model_fast(mid)
        .ok_or_else(|| Error::from_reason(format!("Unknown model '{mid}'")))?;
    let fam = spec.tokenizer;
    let can_id = spec.id.as_str();
    if special_tokens.unwrap_or(false) {
        Ok(texts
            .par_iter()
            .map(|t| count_model_tokens_with_special(t, mid, can_id, fam) as u32)
            .collect())
    } else {
        Ok(texts
            .par_iter()
            .map(|t| count_text_tokens(t, fam) as u32)
            .collect())
    }
}

/// Returns `true` if `model` uses an embedded official open vocabulary (`100%` exact),
/// or `false` for closed proprietary server-only tokenizers (`Claude`, `Gemini`, `Nova`, `Grok-3/4`).
#[napi]
pub fn is_exact_model(model: Option<String>) -> Result<bool> {
    let mid = model.as_deref().unwrap_or("openai/gpt-4o");
    core_is_exact_model(mid).ok_or_else(|| Error::from_reason(format!("Unknown model '{mid}'")))
}

/// Pre-flight multimodal & chat token count + USD cost estimation (accepts JS Object or JSON/plain string).
#[napi]
pub fn count(payload: Value, options: Option<CountJsOptions>) -> Result<Value> {
    let opts = options.unwrap_or_default();
    let (norm, _) = parse_js_payload(payload);
    let cost_opts = CostOptions {
        expected_output_tokens: opts.output_tokens.unwrap_or(0) as usize,
        batch_mode: opts.batch_mode.unwrap_or(false),
        ..CostOptions::default()
    };
    let res =
        core_count(&norm, opts.model.as_deref(), cost_opts).map_err(Error::from_reason)?;
    serde_json::to_value(res).map_err(|e| Error::from_reason(e.to_string()))
}

/// Full multimodal + MCP Prompt X-Ray (`System`, `Tools`, `Images`, `PDFs`, `Audio/Video`, `History`, cache-buster lints).
#[napi]
pub fn xray(payload: Value, options: Option<CountJsOptions>) -> Result<Value> {
    let opts = options.unwrap_or_default();
    let (norm, _) = parse_js_payload(payload);
    let cost_opts = CostOptions {
        expected_output_tokens: opts.output_tokens.unwrap_or(0) as usize,
        ..CostOptions::default()
    };
    let rep = core_xray(&norm, opts.model.as_deref(), cost_opts).map_err(Error::from_reason)?;
    serde_json::to_value(rep).map_err(|e| Error::from_reason(e.to_string()))
}

/// Multi-provider comparison matrix across flagship or all 809 models.
#[napi]
pub fn compare(payload: Value, options: Option<CompareJsOptions>) -> Result<Value> {
    let opts = options.unwrap_or_default();
    let (norm, _) = parse_js_payload(payload);
    let explicit: Option<Vec<String>> = if opts.models.is_some() {
        opts.models
    } else if opts.all_models.unwrap_or(false) {
        Some(
            global_registry()
                .all_models()
                .iter()
                .map(|m| m.id.clone())
                .collect(),
        )
    } else {
        None
    };
    let cost_opts = CostOptions {
        expected_output_tokens: opts.output_tokens.unwrap_or(0) as usize,
        ..CostOptions::default()
    };
    let rows = core_compare(&norm, explicit.as_deref(), cost_opts);
    serde_json::to_value(rows).map_err(|e| Error::from_reason(e.to_string()))
}

/// Audit a repository directory for `CLAUDE.md`, `AGENTS.md`, `SKILL.md`, `.cursorrules`, and `mcp.json` idle bloat.
#[napi]
pub fn audit(directory: Option<String>, model: Option<String>) -> Result<Value> {
    let dir = directory.as_deref().unwrap_or(".");
    let rep =
        audit_directory(Path::new(dir), model.as_deref()).map_err(Error::from_reason)?;
    serde_json::to_value(rep).map_err(|e| Error::from_reason(e.to_string()))
}

/// AST-safe context budget trimmer: shrinks payloads to satisfy `maxInputTokens` or `maxCostUsd` without breaking tool calls.
#[napi]
pub fn fit(payload: Value, options: Option<FitJsOptions>) -> Result<Value> {
    let opts = options.unwrap_or_default();
    let (_, val_opt) = parse_js_payload(payload);
    let val = val_opt.ok_or_else(|| {
        Error::from_reason("`fit` expects a chat JSON object or serialized JSON object string")
    })?;
    let fit_opts = FitOptions {
        model: opts.model.unwrap_or_else(|| "openai/gpt-4o".to_string()),
        max_input_tokens: opts.max_input_tokens.map(|n| n as usize),
        max_cost_usd: opts.max_cost_usd,
        reserve_output_tokens: opts.reserve_output_tokens.unwrap_or(0) as usize,
        max_old_tool_result_chars: 1200,
    };
    let rep = fit_json_payload(val, &fit_opts).map_err(Error::from_reason)?;
    serde_json::to_value(rep).map_err(|e| Error::from_reason(e.to_string()))
}

/// Pre-warm all 49 embedded official vocabularies into zero-copy POSIX `mmap` tables (`0` network calls).
#[napi]
pub fn sync() {
    preload_all_exact_tables();
}

/// List all 809 canonical model specifications embedded in `anytok`.
#[napi]
pub fn list_models() -> Result<Value> {
    let models = global_registry().all_models();
    serde_json::to_value(models).map_err(|e| Error::from_reason(e.to_string()))
}

/// Zero-DOM streaming JSON X-Ray returning granular token counts and `%` shares (`instructions`, `tools`,
/// `user_messages`, `last_user`, `assistant_messages`, `reasoning`, `tool_calls`, `tool_results`, `media`, `framing_overhead`).
#[napi]
pub fn xray_fast(payload_json: String, options: Option<CountJsOptions>) -> Result<Value> {
    let opts = options.unwrap_or_default();
    let cost_opts = CostOptions {
        expected_output_tokens: opts.output_tokens.unwrap_or(0) as usize,
        batch_mode: opts.batch_mode.unwrap_or(false),
        ..CostOptions::default()
    };
    let rep = xray_fast_json_bytes(payload_json.as_bytes(), opts.model.as_deref(), cost_opts)
        .map_err(Error::from_reason)?;
    serde_json::to_value(rep).map_err(|e| Error::from_reason(e.to_string()))
}

/// Incremental nanosecond 1,000,000+ token context X-Ray session (`100%` exact, `0%` collision risk).
#[napi]
pub struct XraySession {
    inner: CoreXraySession,
}

#[napi]
impl XraySession {
    #[napi(constructor)]
    pub fn new(model: Option<String>) -> Result<Self> {
        let mid = model.as_deref().unwrap_or("openai/gpt-4o");
        let inner = CoreXraySession::new(mid).map_err(Error::from_reason)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn model_id(&self) -> String {
        self.inner.model_id().to_string()
    }

    #[napi(getter)]
    pub fn is_exact_tokenizer(&self) -> bool {
        self.inner.is_exact_tokenizer()
    }

    #[napi]
    pub fn set_instructions(&mut self, instructions: String) {
        self.inner.set_instructions(&instructions);
    }

    #[napi]
    pub fn add_instructions(&mut self, instructions: String) {
        self.inner.add_instructions(&instructions);
    }

    #[napi]
    pub fn clear_tools(&mut self) {
        self.inner.clear_tools();
    }

    #[napi]
    pub fn add_tool(
        &mut self,
        name: String,
        description: Option<String>,
        property_count: Option<u32>,
        enum_items: Option<u32>,
        schema_fragments: Option<Vec<String>>,
    ) -> u32 {
        let frags = schema_fragments.unwrap_or_default();
        let refs: Vec<&str> = frags.iter().map(String::as_str).collect();
        self.inner.add_tool(
            &name,
            description.as_deref().unwrap_or(""),
            property_count.unwrap_or(0) as usize,
            enum_items.unwrap_or(0) as usize,
            &refs,
        ) as u32
    }

    #[napi]
    pub fn add_tools_json(&mut self, tools_json: String) -> Result<u32> {
        self.inner
            .add_tools_json(&tools_json)
            .map(|n| n as u32)
            .map_err(Error::from_reason)
    }

    #[napi]
    pub fn append_user(&mut self, text: String) -> u32 {
        self.inner.append_user(&text) as u32
    }

    #[napi]
    pub fn append_assistant(&mut self, text: String) -> u32 {
        self.inner.append_assistant(&text) as u32
    }

    #[napi]
    pub fn append_reasoning(&mut self, thinking_text: String) -> u32 {
        self.inner.append_reasoning(&thinking_text) as u32
    }

    #[napi]
    pub fn append_tool_call(
        &mut self,
        id: String,
        name: String,
        arguments_json: Option<String>,
    ) -> u32 {
        self.inner
            .append_tool_call(&id, &name, arguments_json.as_deref().unwrap_or("{}")) as u32
    }

    #[napi]
    pub fn append_tool_result(&mut self, tool_call_id: String, content_text: String) -> u32 {
        self.inner.append_tool_result(&tool_call_id, &content_text) as u32
    }

    #[napi]
    pub fn append_image(&mut self, width: u32, height: u32, detail: Option<String>) -> u32 {
        let det = match detail.as_deref() {
            Some("low") => ImageDetail::Low,
            Some("high") => ImageDetail::High,
            _ => ImageDetail::Auto,
        };
        self.inner.append_image(width, height, det) as u32
    }

    #[napi]
    pub fn append_pdf_pages(&mut self, pages: u32) -> u32 {
        self.inner.append_pdf_pages(pages) as u32
    }

    #[napi]
    pub fn pop_last(&mut self) -> bool {
        self.inner.pop_last()
    }

    #[napi]
    pub fn trim_oldest_to_fit(&mut self, max_input_tokens: u32) -> u32 {
        self.inner.trim_oldest_to_fit(max_input_tokens as usize) as u32
    }

    #[napi]
    pub fn total_input_tokens(&self) -> u32 {
        self.inner.total_input_tokens() as u32
    }

    #[napi]
    pub fn report(&self, options: Option<CountJsOptions>) -> Result<Value> {
        let opts = options.unwrap_or_default();
        let rep = self.inner.report(CostOptions {
            expected_output_tokens: opts.output_tokens.unwrap_or(0) as usize,
            batch_mode: opts.batch_mode.unwrap_or(false),
            ..CostOptions::default()
        });
        serde_json::to_value(rep).map_err(|e| Error::from_reason(e.to_string()))
    }

    #[napi]
    pub fn top_tools(&self) -> Result<Value> {
        serde_json::to_value(self.inner.top_tools()).map_err(|e| Error::from_reason(e.to_string()))
    }
}

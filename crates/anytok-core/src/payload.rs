//! Universal LLM Request AST Normalizer & Zero-Stringify JSON-Schema Analyzer.
//!
//! Normalizes OpenAI (Chat & Responses), Anthropic Messages, Google Gemini `contents`,
//! Vercel AI SDK payloads, or plain text into a single zero-overhead intermediate representation.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::multimodal::{
    ImageDetail, ImageFormat, ImageMeta, PdfMeta, inspect_image_base64_or_data_uri,
    inspect_media_duration_bytes, inspect_pdf_bytes,
};
use crate::bpe::base64_decode_into;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum NormalizedPart {
    Text {
        text: String,
        cache_control: bool,
    },
    Reasoning {
        text: String,
        cache_control: bool,
    },
    Image {
        label: String,
        meta: ImageMeta,
        detail: ImageDetail,
        cache_control: bool,
    },
    Pdf {
        label: String,
        meta: PdfMeta,
        extracted_text: Option<String>,
        cache_control: bool,
    },
    AudioVideo {
        label: String,
        duration_secs: f64,
        is_video: bool,
    },
    ToolCall {
        id: String,
        name: String,
        arguments_json: String,
    },
    ToolResult {
        tool_call_id: String,
        content_text: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizedMessage {
    pub index: usize,
    pub role: MessageRole,
    pub name: Option<String>,
    pub parts: Vec<NormalizedPart>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchemaStats {
    pub property_count: usize,
    pub enum_items: usize,
    pub string_fragments: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizedTool {
    pub name: String,
    pub description: String,
    pub schema_stats: SchemaStats,
    pub cache_control: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NormalizedPayload {
    pub detected_model: Option<String>,
    pub system_parts: Vec<NormalizedPart>,
    pub messages: Vec<NormalizedMessage>,
    pub tools: Vec<NormalizedTool>,
    pub structured_output_schema: Option<SchemaStats>,
}

impl NormalizedPayload {
    pub fn from_plain_text(text: impl Into<String>) -> Self {
        Self {
            detected_model: None,
            system_parts: Vec::new(),
            messages: vec![NormalizedMessage {
                index: 0,
                role: MessageRole::User,
                name: None,
                parts: vec![NormalizedPart::Text {
                    text: text.into(),
                    cache_control: false,
                }],
            }],
            tools: Vec::new(),
            structured_output_schema: None,
        }
    }

    pub fn from_json_str(raw_json: &str) -> Result<Self, String> {
        let val: Value =
            serde_json::from_str(raw_json).map_err(|e| format!("Invalid JSON payload: {e}"))?;
        Ok(Self::from_json_value(&val))
    }

    pub fn from_json_value(val: &Value) -> Self {
        match val {
            Value::String(s) => return Self::from_plain_text(s.clone()),
            Value::Array(arr) => {
                // Direct messages array
                let mut out = Self::default();
                for (idx, item) in arr.iter().enumerate() {
                    out.push_message_value(idx, item);
                }
                return out;
            }
            Value::Object(map) => {
                // Only parse `{...}` as an LLM API request envelope if it actually contains
                // at least one LLM request field; otherwise treat arbitrary JSON documents
                // (e.g. package.json, JSON schemas, database rows) as raw text!
                let is_llm_envelope = [
                    "messages",
                    "contents",
                    "input",
                    "prompt",
                    "system",
                    "instructions",
                    "systemInstruction",
                    "system_instruction",
                    "tools",
                    "functions",
                ]
                .iter()
                .any(|k| map.contains_key(*k));
                if !is_llm_envelope {
                    return Self::from_plain_text(val.to_string());
                }
            }
            _ => return Self::from_plain_text(val.to_string()),
        }

        let mut out = Self {
            detected_model: val.get("model").and_then(Value::as_str).map(String::from),
            ..Self::default()
        };

        // 1. Top-level System Prompt (Anthropic `system`, OpenAI Responses `instructions`, Gemini `systemInstruction`)
        for sys_key in ["system", "instructions", "systemInstruction", "system_instruction"] {
            if let Some(sys_val) = val.get(sys_key) {
                parse_content_into_parts(sys_val, &mut out.system_parts);
            }
        }

        // 2. Messages / Contents / Input
        if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
            for (idx, m) in msgs.iter().enumerate() {
                out.push_message_value(idx, m);
            }
        } else if let Some(contents) = val.get("contents").and_then(Value::as_array) {
            // Google Gemini `contents`
            for (idx, c) in contents.iter().enumerate() {
                out.push_gemini_content(idx, c);
            }
        } else if let Some(input) = val.get("input") {
            // OpenAI Responses API `input`
            match input {
                Value::String(s) => out.messages.push(NormalizedMessage {
                    index: 0,
                    role: MessageRole::User,
                    name: None,
                    parts: vec![NormalizedPart::Text {
                        text: s.clone(),
                        cache_control: false,
                    }],
                }),
                Value::Array(arr) => {
                    for (idx, item) in arr.iter().enumerate() {
                        out.push_message_value(idx, item);
                    }
                }
                _ => {}
            }
        } else if let Some(prompt) = val.get("prompt").and_then(Value::as_str) {
            out.messages.push(NormalizedMessage {
                index: 0,
                role: MessageRole::User,
                name: None,
                parts: vec![NormalizedPart::Text {
                    text: prompt.to_string(),
                    cache_control: false,
                }],
            });
        }

        // 3. Tools (OpenAI `tools`, legacy `functions`, Anthropic `tools`, Gemini `functionDeclarations`)
        if let Some(tools_arr) = val.get("tools").and_then(Value::as_array) {
            for t in tools_arr {
                // Gemini wraps inside `{ "functionDeclarations": [...] }`
                if let Some(decls) = t.get("functionDeclarations").and_then(Value::as_array) {
                    for d in decls {
                        if let Some(nt) = parse_single_tool(d) {
                            out.tools.push(nt);
                        }
                    }
                } else if let Some(nt) = parse_single_tool(t) {
                    out.tools.push(nt);
                }
            }
        } else if let Some(funcs_arr) = val.get("functions").and_then(Value::as_array) {
            for f in funcs_arr {
                if let Some(nt) = parse_single_tool(f) {
                    out.tools.push(nt);
                }
            }
        }

        // 4. Structured Outputs (`response_format.json_schema.schema` or Gemini `generationConfig.responseSchema`)
        if let Some(schema) = val
            .pointer("/response_format/json_schema/schema")
            .or_else(|| val.pointer("/generationConfig/responseSchema"))
            .or_else(|| val.pointer("/text/format/schema"))
        {
            let mut stats = SchemaStats::default();
            collect_schema_stats(schema, &mut stats);
            out.structured_output_schema = Some(stats);
        }

        out
    }

    fn push_message_value(&mut self, idx: usize, m: &Value) {
        let role_str = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let role = match role_str {
            "system" | "developer" => MessageRole::System,
            "assistant" | "model" => MessageRole::Assistant,
            "tool" | "function" => MessageRole::Tool,
            _ => MessageRole::User,
        };

        let name = m.get("name").and_then(Value::as_str).map(String::from);
        let mut parts = Vec::new();

        if role == MessageRole::Tool {
            let tool_call_id = m
                .get("tool_call_id")
                .or_else(|| m.get("call_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let content_text = match m.get("content").or_else(|| m.get("output")) {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            parts.push(NormalizedPart::ToolResult {
                tool_call_id,
                content_text,
            });
        } else if let Some(content) = m.get("content") {
            parse_content_into_parts(content, &mut parts);
        }

        // OpenAI / DeepSeek / Qwen / MiMo / vLLM `reasoning_content` or `reasoning` string on assistant turns
        for rkey in ["reasoning_content", "reasoning"] {
            if let Some(r_str) = m.get(rkey).and_then(Value::as_str)
                && !r_str.is_empty()
            {
                parts.push(NormalizedPart::Reasoning {
                    text: r_str.to_string(),
                    cache_control: false,
                });
            }
        }

        // OpenAI `tool_calls` array on assistant message
        if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let func = tc.get("function").unwrap_or(tc);
                let fn_name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_string();
                let args = match func.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                };
                parts.push(NormalizedPart::ToolCall {
                    id,
                    name: fn_name,
                    arguments_json: args,
                });
            }
        }

        if role == MessageRole::System {
            self.system_parts.extend(parts);
        } else {
            self.messages.push(NormalizedMessage {
                index: idx,
                role,
                name,
                parts,
            });
        }
    }

    fn push_gemini_content(&mut self, idx: usize, c: &Value) {
        let role = match c.get("role").and_then(Value::as_str).unwrap_or("user") {
            "model" | "assistant" => MessageRole::Assistant,
            _ => MessageRole::User,
        };
        let mut parts = Vec::new();
        if let Some(arr) = c.get("parts").and_then(Value::as_array) {
            for p in arr {
                parse_single_part_block(p, &mut parts);
            }
        }
        self.messages.push(NormalizedMessage {
            index: idx,
            role,
            name: None,
            parts,
        });
    }
}

fn parse_content_into_parts(content: &Value, out: &mut Vec<NormalizedPart>) {
    match content {
        Value::String(s) => {
            if !s.is_empty() {
                out.push(NormalizedPart::Text {
                    text: s.clone(),
                    cache_control: false,
                });
            }
        }
        Value::Array(arr) => {
            for block in arr {
                parse_single_part_block(block, out);
            }
        }
        Value::Object(_) => parse_single_part_block(content, out),
        _ => {}
    }
}

fn parse_single_part_block(block: &Value, out: &mut Vec<NormalizedPart>) {
    if let Value::String(s) = block {
        out.push(NormalizedPart::Text {
            text: s.clone(),
            cache_control: false,
        });
        return;
    }

    let has_cache = block.get("cache_control").is_some();
    let kind = block.get("type").and_then(Value::as_str).unwrap_or("");

    match kind {
        "text" | "input_text" | "output_text" => {
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                if block.get("thought").and_then(Value::as_bool) == Some(true) {
                    out.push(NormalizedPart::Reasoning {
                        text: t.to_string(),
                        cache_control: has_cache,
                    });
                } else {
                    out.push(NormalizedPart::Text {
                        text: t.to_string(),
                        cache_control: has_cache,
                    });
                }
            }
        }
        "thinking" | "redacted_thinking" | "reasoning" => {
            if let Some(t) = block
                .get("thinking")
                .or_else(|| block.get("text"))
                .and_then(Value::as_str)
                && !t.is_empty()
            {
                out.push(NormalizedPart::Reasoning {
                    text: t.to_string(),
                    cache_control: has_cache,
                });
            } else if let Some(summary) = block.get("summary").and_then(Value::as_array) {
                for item in summary {
                    if let Some(t) = item.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        out.push(NormalizedPart::Reasoning {
                            text: t.to_string(),
                            cache_control: has_cache,
                        });
                    }
                }
            }
        }
        "image_url" | "input_image" => {
            // OpenAI format: `{ "type": "image_url", "image_url": { "url": "...", "detail": "high", "width": 1920, "height": 1080 } }`
            let img_obj = block.get("image_url").unwrap_or(block);
            let url = img_obj
                .get("url")
                .or_else(|| img_obj.as_str().map(|_| img_obj))
                .and_then(Value::as_str)
                .unwrap_or("");
            let detail = match img_obj
                .get("detail")
                .or_else(|| block.get("detail"))
                .and_then(Value::as_str)
            {
                Some("low") => ImageDetail::Low,
                Some("high") => ImageDetail::High,
                _ => ImageDetail::Auto,
            };
            let meta = resolve_image_meta(img_obj, block, url);
            out.push(NormalizedPart::Image {
                label: summarize_uri_label(url, "image"),
                meta,
                detail,
                cache_control: has_cache,
            });
        }
        "image" => {
            // Anthropic / Vercel AI SDK image block
            let src = block.get("source").unwrap_or(block);
            let data = src
                .get("data")
                .or_else(|| src.get("url"))
                .or_else(|| block.get("image"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let meta = resolve_image_meta(src, block, data);
            out.push(NormalizedPart::Image {
                label: summarize_uri_label(data, "image"),
                meta,
                detail: ImageDetail::Auto,
                cache_control: has_cache,
            });
        }
        "document" | "file" | "input_file" => {
            // Anthropic PDF `document` or OpenAI `file`
            let src = block
                .get("source")
                .or_else(|| block.get("file"))
                .unwrap_or(block);
            let data = src
                .get("data")
                .or_else(|| src.get("file_data"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let pages_hint = block
                .get("pages")
                .or_else(|| src.get("pages"))
                .and_then(Value::as_u64)
                .map(|p| p as u32);
            let meta = resolve_pdf_meta(data, pages_hint);
            let extracted_text = block
                .get("extracted_text")
                .and_then(Value::as_str)
                .map(String::from);
            let label = block
                .get("title")
                .or_else(|| src.get("filename"))
                .and_then(Value::as_str)
                .unwrap_or("document.pdf")
                .to_string();
            out.push(NormalizedPart::Pdf {
                label,
                meta,
                extracted_text,
                cache_control: has_cache,
            });
        }
        "input_audio" | "audio" | "video" => {
            let audio_obj = block.get("input_audio").unwrap_or(block);
            let data = audio_obj
                .get("data")
                .and_then(Value::as_str)
                .unwrap_or("");
            let explicit_dur = audio_obj
                .get("duration_secs")
                .or_else(|| block.get("duration_secs"))
                .or_else(|| block.get("duration"))
                .and_then(Value::as_f64);
            let is_video = kind == "video";
            let dur = explicit_dur.unwrap_or_else(|| resolve_media_duration(data, 10.0));
            out.push(NormalizedPart::AudioVideo {
                label: kind.to_string(),
                duration_secs: dur,
                is_video,
            });
        }
        "tool_use" => {
            // Anthropic assistant tool_use
            let id = block
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let name = block
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_string();
            let args = block
                .get("input")
                .map(Value::to_string)
                .unwrap_or_default();
            out.push(NormalizedPart::ToolCall {
                id,
                name,
                arguments_json: args,
            });
        }
        "tool_result" => {
            // Anthropic user tool_result
            let tool_call_id = block
                .get("tool_use_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let content_text = match block.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            out.push(NormalizedPart::ToolResult {
                tool_call_id,
                content_text,
            });
        }
        _ => {
            // Gemini untyped parts: `{ "text": "..." }`, `{ "thought": true, "text": "..." }`, `{ "inlineData": ... }`, `{ "functionCall": ... }`
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                if block.get("thought").and_then(Value::as_bool) == Some(true) {
                    out.push(NormalizedPart::Reasoning {
                        text: t.to_string(),
                        cache_control: has_cache,
                    });
                } else {
                    out.push(NormalizedPart::Text {
                        text: t.to_string(),
                        cache_control: has_cache,
                    });
                }
            } else if let Some(inline) = block.get("inlineData").or_else(|| block.get("inline_data"))
            {
                let mime = inline
                    .get("mimeType")
                    .or_else(|| inline.get("mime_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let data = inline.get("data").and_then(Value::as_str).unwrap_or("");
                if mime.starts_with("image/") {
                    let meta = resolve_image_meta(inline, block, data);
                    out.push(NormalizedPart::Image {
                        label: mime.to_string(),
                        meta,
                        detail: ImageDetail::Auto,
                        cache_control: has_cache,
                    });
                } else if mime == "application/pdf" {
                    let meta = resolve_pdf_meta(data, None);
                    out.push(NormalizedPart::Pdf {
                        label: "inline.pdf".to_string(),
                        meta,
                        extracted_text: None,
                        cache_control: has_cache,
                    });
                } else if mime.starts_with("audio/") || mime.starts_with("video/") {
                    let dur = block
                        .get("duration_secs")
                        .and_then(Value::as_f64)
                        .unwrap_or_else(|| resolve_media_duration(data, 15.0));
                    out.push(NormalizedPart::AudioVideo {
                        label: mime.to_string(),
                        duration_secs: dur,
                        is_video: mime.starts_with("video/"),
                    });
                }
            } else if let Some(fc) = block.get("functionCall") {
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("fn")
                    .to_string();
                let args = fc.get("args").map(Value::to_string).unwrap_or_default();
                out.push(NormalizedPart::ToolCall {
                    id: name.clone(),
                    name,
                    arguments_json: args,
                });
            } else if let Some(fr) = block.get("functionResponse") {
                let name = fr
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("fn")
                    .to_string();
                let resp = fr.get("response").map(Value::to_string).unwrap_or_default();
                out.push(NormalizedPart::ToolResult {
                    tool_call_id: name,
                    content_text: resp,
                });
            }
        }
    }
}

fn resolve_image_meta(primary: &Value, parent: &Value, data_or_url: &str) -> ImageMeta {
    // 1. Explicit width/height hints if provided
    let w_hint = primary
        .get("width")
        .or_else(|| parent.get("width"))
        .and_then(Value::as_u64);
    let h_hint = primary
        .get("height")
        .or_else(|| parent.get("height"))
        .and_then(Value::as_u64);
    if let (Some(w), Some(h)) = (w_hint, h_hint)
        && w > 0
        && h > 0
    {
        return ImageMeta {
            width: w as u32,
            height: h as u32,
            format: ImageFormat::Unknown,
        };
    }

    // 2. Zero-copy Base64 / Data-URI stack header extraction (< 100 ns!)
    if !data_or_url.starts_with("http://") && !data_or_url.starts_with("https://") {
        // Local file path support if it exists on disk (reads only first 4 KB!)
        if let Some(file_path) = data_or_url.strip_prefix("file://")
            && let Some(meta) = inspect_local_image_header(file_path)
        {
            return meta;
        }
        if let Some(meta) = inspect_image_base64_or_data_uri(data_or_url) {
            return meta;
        }
    }

    // 3. Parse dimension hints in URL query/filename if present (e.g. `1920x1080`) or fallback 1024x1024
    parse_dims_from_url(data_or_url).unwrap_or(ImageMeta {
        width: 1024,
        height: 1024,
        format: ImageFormat::Unknown,
    })
}

fn inspect_local_image_header(path: &str) -> Option<ImageMeta> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 4096];
    let n = f.read(&mut buf).ok()?;
    crate::multimodal::inspect_image_bytes(&buf[..n])
}

fn parse_dims_from_url(url: &str) -> Option<ImageMeta> {
    // Fast scan for `WxH` pattern like `1920x1080` in URLs
    let bytes = url.as_bytes();
    for pos in memchr::memchr_iter(b'x', bytes) {
        if pos == 0 || pos + 1 >= bytes.len() {
            continue;
        }
        let mut l = pos;
        while l > 0 && bytes[l - 1].is_ascii_digit() {
            l -= 1;
        }
        let mut r = pos + 1;
        while r < bytes.len() && bytes[r].is_ascii_digit() {
            r += 1;
        }
        if pos - l >= 2 && pos - l <= 5 && r - (pos + 1) >= 2 && r - (pos + 1) <= 5 {
            if let (Ok(w), Ok(h)) = (url[l..pos].parse::<u32>(), url[pos + 1..r].parse::<u32>())
                && (32..=16384).contains(&w)
                && (32..=16384).contains(&h)
            {
                return Some(ImageMeta {
                    width: w,
                    height: h,
                    format: ImageFormat::Unknown,
                });
            }
        }
    }
    None
}

fn resolve_pdf_meta(b64_or_data: &str, pages_hint: Option<u32>) -> PdfMeta {
    if let Some(pages) = pages_hint {
        return PdfMeta {
            page_count: pages.max(1),
            embedded_images: 0,
            approx_text_bytes: (pages.max(1) as usize) * 1800,
        };
    }
    let payload = b64_or_data
        .strip_prefix("data:")
        .and_then(|s| s.split_once(',').map(|(_, p)| p))
        .unwrap_or(b64_or_data);
    if !payload.is_empty() {
        let mut decoded = vec![0u8; (payload.len() * 3 / 4) + 16];
        if let Some(n) = base64_decode_into(payload.as_bytes(), &mut decoded)
            && let Some(meta) = inspect_pdf_bytes(&decoded[..n])
        {
            return meta;
        }
    }
    PdfMeta {
        page_count: 1,
        embedded_images: 0,
        approx_text_bytes: 1800,
    }
}

fn resolve_media_duration(b64_or_data: &str, fallback_secs: f64) -> f64 {
    let payload = b64_or_data
        .strip_prefix("data:")
        .and_then(|s| s.split_once(',').map(|(_, p)| p))
        .unwrap_or(b64_or_data);
    if payload.len() >= 60 {
        let cap = payload.len().min(65_536);
        let mut buf = vec![0u8; 49_152];
        if let Some(n) = base64_decode_into(&payload.as_bytes()[..cap], &mut buf)
            && let Some(meta) = inspect_media_duration_bytes(&buf[..n])
        {
            return meta.duration_secs;
        }
    }
    fallback_secs
}

fn summarize_uri_label(s: &str, fallback: &str) -> String {
    if s.starts_with("data:") {
        s.split_once(';')
            .map_or_else(|| fallback.to_string(), |(mime, _)| mime.to_string())
    } else if s.starts_with("http://") || s.starts_with("https://") {
        s.rsplit('/')
            .next()
            .filter(|seg| !seg.is_empty())
            .unwrap_or(fallback)
            .chars()
            .take(40)
            .collect()
    } else {
        fallback.to_string()
    }
}

fn parse_single_tool(t: &Value) -> Option<NormalizedTool> {
    let cache_control = t.get("cache_control").is_some();
    let inner = t.get("function").unwrap_or(t);
    let name = inner.get("name")?.as_str()?.to_string();
    let description = inner
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let mut schema_stats = SchemaStats::default();
    if let Some(schema) = inner
        .get("parameters")
        .or_else(|| inner.get("input_schema"))
        .or_else(|| inner.get("inputSchema"))
    {
        collect_schema_stats(schema, &mut schema_stats);
    }

    Some(NormalizedTool {
        name,
        description,
        schema_stats,
        cache_control,
    })
}

/// Walks a JSON Schema tree directly without stringifying it, collecting exact property names,
/// descriptions, type tokens, and enum literals.
pub(crate) fn collect_schema_stats(schema: &Value, stats: &mut SchemaStats) {
    let Some(obj) = schema.as_object() else {
        return;
    };

    if let Some(desc) = obj.get("description").and_then(Value::as_str)
        && !desc.is_empty()
    {
        stats.string_fragments.push(desc.to_string());
    }
    if let Some(ty) = obj.get("type") {
        match ty {
            Value::String(s) => stats.string_fragments.push(s.clone()),
            Value::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        stats.string_fragments.push(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(enums) = obj.get("enum").and_then(Value::as_array) {
        stats.enum_items += enums.len();
        for e in enums {
            if let Some(s) = e.as_str() {
                stats.string_fragments.push(s.to_string());
            } else {
                stats.string_fragments.push(e.to_string());
            }
        }
    }
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        stats.property_count += props.len();
        for (prop_name, prop_schema) in props {
            stats.string_fragments.push(prop_name.clone());
            collect_schema_stats(prop_schema, stats);
        }
    }
    if let Some(items) = obj.get("items") {
        collect_schema_stats(items, stats);
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(comb).and_then(Value::as_array) {
            for sub in arr {
                collect_schema_stats(sub, stats);
            }
        }
    }
}

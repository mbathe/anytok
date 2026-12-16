//! Built-in Model Context Protocol (MCP) JSON-RPC 2.0 `stdio` Server (`anytok mcp`).
//! Compatible out of the box with Claude Code, Claude Desktop, Cursor, Windsurf, Zed, Cline, and Antigravity.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

use anytok_core::{
    CostOptions, FitOptions, NormalizedPayload, audit_directory, compare, count, count_text_tokens,
    fit_json_payload, global_registry, version, xray,
};
use serde_json::{Value, json};

enum TransportFrame {
    Line(String),
    ContentLength(String),
}

fn read_next_frame<R: BufRead>(reader: &mut R) -> io::Result<Option<TransportFrame>> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let len: usize = rest
                .trim()
                .parse()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            // Consume remaining headers until empty line
            loop {
                let mut hdr = String::new();
                let hn = reader.read_line(&mut hdr)?;
                if hn == 0 || hdr.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body)?;
            let s = String::from_utf8(body)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return Ok(Some(TransportFrame::ContentLength(s)));
        }
        return Ok(Some(TransportFrame::Line(trimmed.to_string())));
    }
}

fn write_response<W: Write>(writer: &mut W, use_content_length: bool, resp: &Value) -> io::Result<()> {
    let serialized = serde_json::to_string(resp)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if use_content_length {
        write!(
            writer,
            "Content-Length: {}\r\n\r\n{}",
            serialized.len(),
            serialized
        )?;
    } else {
        writeln!(writer, "{serialized}")?;
    }
    writer.flush()
}

pub fn run_mcp_stdio_server() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = io::BufWriter::new(stdout.lock());

    while let Some(frame) = read_next_frame(&mut reader).map_err(|e| format!("MCP stdin error: {e}"))? {
        let (raw, use_cl) = match frame {
            TransportFrame::Line(s) => (s, false),
            TransportFrame::ContentLength(s) => (s, true),
        };

        let msg: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                write_response(&mut writer, use_cl, &err_resp)
                    .map_err(|e| format!("MCP stdout error: {e}"))?;
                continue;
            }
        };

        // JSON-RPC notifications omit `id` and must not receive a response
        let Some(id) = msg.get("id").cloned() else {
            continue;
        };

        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

        let resp = match handle_rpc_method(method, &params) {
            Ok(result) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }),
            Err((code, message)) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": message }
            }),
        };

        write_response(&mut writer, use_cl, &resp)
            .map_err(|e| format!("MCP stdout error: {e}"))?;
    }

    Ok(())
}

fn handle_rpc_method(method: &str, params: &Value) -> Result<Value, (i32, String)> {
    match method {
        "initialize" => {
            let client_ver = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2024-11-05");
            let negotiated = match client_ver {
                "2025-06-18" | "2025-03-26" | "2024-11-05" => client_ver,
                _ => "2024-11-05",
            };
            Ok(json!({
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "anytok",
                    "version": version()
                },
                "instructions": "Local zero-download pre-flight LLM & RAG token counter, multimodal X-Ray, 809-model cost matrix, repo context auditor, and AST-safe budget fitter."
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_definitions() })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| (-32602, "Missing tool `name`".to_string()))?;
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match execute_mcp_tool(name, &args) {
                Ok(val) => {
                    let pretty = serde_json::to_string_pretty(&val).unwrap_or_default();
                    Ok(json!({
                        "content": [{ "type": "text", "text": pretty }],
                        "structuredContent": val,
                        "isError": false
                    }))
                }
                Err(err_msg) => Ok(json!({
                    "content": [{ "type": "text", "text": err_msg }],
                    "isError": true
                })),
            }
        }
        _ => Err((-32601, format!("Method not found: '{method}'"))),
    }
}

fn load_payload_arg(args: &Value) -> Result<NormalizedPayload, String> {
    if let Some(p) = args.get("payload").filter(|v| v.is_object()) {
        return Ok(NormalizedPayload::from_json_value(p));
    }
    if let Some(s) = args.get("payload_json").and_then(Value::as_str) {
        let v: Value =
            serde_json::from_str(s).map_err(|e| format!("Invalid `payload_json`: {e}"))?;
        return Ok(NormalizedPayload::from_json_value(&v));
    }
    if let Some(fp) = args.get("file_path").and_then(Value::as_str) {
        let content =
            fs::read_to_string(fp).map_err(|e| format!("Failed reading '{fp}': {e}"))?;
        if let Ok(v) = serde_json::from_str::<Value>(&content)
            && v.is_object()
        {
            return Ok(NormalizedPayload::from_json_value(&v));
        }
        return Ok(NormalizedPayload::from_plain_text(content));
    }
    if let Some(raw) = args.get("raw_text").and_then(Value::as_str) {
        return Ok(NormalizedPayload::from_plain_text(raw.to_string()));
    }
    Err("Provide one of `raw_text`, `payload`, `payload_json`, or `file_path`.".to_string())
}

fn execute_mcp_tool(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "anytok_count" => {
            let model = args.get("model").and_then(Value::as_str);
            if let Some(raw) = args.get("raw_text").and_then(Value::as_str)
                && args.get("payload").is_none()
                && args.get("payload_json").is_none()
            {
                let mid = model.unwrap_or("openai/gpt-4o");
                let spec = global_registry()
                    .resolve(mid)
                    .ok_or_else(|| format!("Unknown model '{mid}'"))?;
                let raw_tokens = count_text_tokens(raw, spec.tokenizer);
                let cost = spec.estimate_cost(raw_tokens, CostOptions::default());
                return Ok(json!({
                    "model_id": spec.id,
                    "tokenizer": format!("{:?}", spec.tokenizer),
                    "raw_tokens": raw_tokens,
                    "context_window": spec.context_window,
                    "estimated_input_cost_usd": cost.total_cost_usd
                }));
            }
            let norm = load_payload_arg(args)?;
            let output_tokens = args
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let res = count(
                &norm,
                model,
                CostOptions {
                    expected_output_tokens: output_tokens,
                    ..CostOptions::default()
                },
            )?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        "anytok_xray" => {
            let model = args.get("model").and_then(Value::as_str);
            let norm = load_payload_arg(args)?;
            let rep = xray(&norm, model, CostOptions::default())?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "anytok_compare" => {
            let norm = load_payload_arg(args)?;
            let output_tokens = args
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let all_models = args
                .get("all_models")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let explicit_models: Option<Vec<String>> = if let Some(arr) =
                args.get("models").and_then(Value::as_array)
            {
                Some(
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToString::to_string)
                        .collect(),
                )
            } else if all_models {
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
            let rows = compare(
                &norm,
                explicit_models.as_deref(),
                CostOptions {
                    expected_output_tokens: output_tokens,
                    ..CostOptions::default()
                },
            );
            Ok(json!({ "rows": rows, "count": rows.len() }))
        }
        "anytok_audit" => {
            let dir = args.get("directory").and_then(Value::as_str).unwrap_or(".");
            let model = args.get("model").and_then(Value::as_str);
            let rep = audit_directory(Path::new(dir), model)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "anytok_fit" => {
            let val: Value = if let Some(p) = args.get("payload").filter(|v| v.is_object()) {
                p.clone()
            } else if let Some(s) = args.get("payload_json").and_then(Value::as_str) {
                serde_json::from_str(s).map_err(|e| format!("Invalid `payload_json`: {e}"))?
            } else if let Some(fp) = args.get("file_path").and_then(Value::as_str) {
                let s = fs::read_to_string(fp).map_err(|e| format!("Failed reading '{fp}': {e}"))?;
                serde_json::from_str(&s).map_err(|e| format!("Invalid JSON in '{fp}': {e}"))?
            } else {
                return Err("Provide `payload`, `payload_json`, or `file_path`.".to_string());
            };
            let model = args
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("openai/gpt-4o")
                .to_string();
            let max_input_tokens = args
                .get("max_input_tokens")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let max_cost_usd = args.get("max_cost_usd").and_then(Value::as_f64);
            let rep = fit_json_payload(
                val,
                &FitOptions {
                    model,
                    max_input_tokens,
                    max_cost_usd,
                    reserve_output_tokens: 0,
                    max_old_tool_result_chars: 1200,
                },
            )?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        _ => Err(format!("Unknown tool '{name}'")),
    }
}

fn mcp_tool_definitions() -> Value {
    json!([
        {
            "name": "anytok_count",
            "description": "Exact offline pre-flight token count and cost estimate across 809 models (OpenRouter, Ollama, Bedrock, Vertex, Azure, RAG Embeddings) using 49 embedded official vocabularies.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raw_text": { "type": "string", "description": "Raw text or source code to tokenize directly." },
                    "payload": { "type": "object", "description": "OpenAI, Anthropic, or Gemini chat/multimodal JSON request object." },
                    "payload_json": { "type": "string", "description": "Serialized JSON request payload string." },
                    "file_path": { "type": "string", "description": "Path to a local text or JSON payload file." },
                    "model": { "type": "string", "description": "Target model slug (e.g. 'openai/gpt-5.4', 'deepseek/deepseek-v4-pro', 'qwen/qwen4-max', 'BAAI/bge-m3')." },
                    "output_tokens": { "type": "integer", "description": "Expected completion tokens for total cost estimation." }
                }
            }
        },
        {
            "name": "anytok_xray",
            "description": "Decompose an LLM request into System, MCP/Tools (ranked heaviest-first), Images, PDFs, Audio/Video, History, and Framing Overhead, with automatic Prompt-Cache Buster detection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "payload": { "type": "object", "description": "Chat/multimodal JSON request object." },
                    "payload_json": { "type": "string", "description": "Serialized JSON request payload string." },
                    "file_path": { "type": "string", "description": "Path to a local JSON request file." },
                    "model": { "type": "string", "description": "Optional model override." }
                }
            }
        },
        {
            "name": "anytok_compare",
            "description": "Compare 1 prompt or multimodal payload across flagship or all 809 LLM models (exact token counts, context window %, and cached/uncached USD cost).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raw_text": { "type": "string" },
                    "payload": { "type": "object" },
                    "payload_json": { "type": "string" },
                    "file_path": { "type": "string" },
                    "models": { "type": "array", "items": { "type": "string" }, "description": "Optional list of model IDs to compare." },
                    "all_models": { "type": "boolean", "description": "Compare across all 809 registered models." },
                    "output_tokens": { "type": "integer" }
                }
            }
        },
        {
            "name": "anytok_audit",
            "description": "Audit a repository directory for CLAUDE.md, AGENTS.md, GEMINI.md, .cursorrules, .mdc, SKILL.md, and mcp.json to measure Turn-0 idle context burn.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": { "type": "string", "description": "Root repository directory to scan (default '.')." },
                    "model": { "type": "string", "description": "Target coding model (default 'anthropic/claude-sonnet-4-5')." }
                }
            }
        },
        {
            "name": "anytok_fit",
            "description": "AST-safe context budget trimmer: shrinks oversized agent conversations to satisfy max_input_tokens or max_cost_usd without ever orphaning tool_call / tool_result pairs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "payload": { "type": "object" },
                    "payload_json": { "type": "string" },
                    "file_path": { "type": "string" },
                    "model": { "type": "string", "description": "Target model ID." },
                    "max_input_tokens": { "type": "integer", "description": "Maximum allowed input token budget." },
                    "max_cost_usd": { "type": "number", "description": "Maximum allowed USD cost budget." }
                }
            }
        }
    ])
}

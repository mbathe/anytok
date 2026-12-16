//! Ultra-low-latency zero-dependency HTTP/1.1 Keep-Alive & Unix-Domain-Socket Microservice (`anytok serve`).
//! Designed for Go (`CGO_ENABLED=0`), Kubernetes sidecars, Envoy/Nginx AI Gateways, and polyglot backends.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::thread;

use anytok_core::{
    CostOptions, FitOptions, NormalizedPayload, audit_directory,
    bpe::{count_text_tokens, preload_all_exact_tables},
    compare, count, fit_json_payload, global_registry, version, xray,
};
use rayon::prelude::*;
use serde_json::{Value, json};

pub fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut listen_addr = "127.0.0.1:8787".to_string();
    let mut unix_path: Option<String> = None;
    let mut preload = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" | "-l" => {
                i += 1;
                listen_addr = args.get(i).cloned().ok_or("Missing value for --listen")?;
            }
            "--port" | "-p" => {
                i += 1;
                let port = args.get(i).ok_or("Missing value for --port")?;
                listen_addr = format!("127.0.0.1:{port}");
            }
            "--unix" | "-u" => {
                i += 1;
                unix_path = Some(args.get(i).cloned().ok_or("Missing value for --unix")?);
            }
            "--preload" => {
                preload = true;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: anytok serve [--listen 127.0.0.1:8787] [--port 8787] [--unix /tmp/anytok.sock] [--preload]"
                );
                return Ok(());
            }
            other => return Err(format!("Unknown `serve` flag '{other}'")),
        }
        i += 1;
    }

    if preload {
        preload_all_exact_tables();
    }

    #[cfg(unix)]
    if let Some(sock_path) = unix_path {
        use std::os::unix::net::UnixListener;
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path)
            .map_err(|e| format!("Failed binding Unix socket '{sock_path}': {e}"))?;
        eprintln!(
            "anytok v{} HTTP/1.1 Keep-Alive daemon listening on unix://{sock_path}",
            version()
        );
        for stream in listener.incoming().flatten() {
            thread::spawn(move || {
                if let Ok(writer) = stream.try_clone() {
                    handle_keepalive_conn(stream, writer);
                }
            });
        }
        return Ok(());
    }

    let listener = TcpListener::bind(&listen_addr)
        .map_err(|e| format!("Failed binding TCP '{listen_addr}': {e}"))?;
    eprintln!(
        "anytok v{} HTTP/1.1 Keep-Alive daemon listening on http://{listen_addr}",
        version()
    );
    for stream in listener.incoming().flatten() {
        let _ = stream.set_nodelay(true);
        thread::spawn(move || {
            if let Ok(writer) = stream.try_clone() {
                handle_keepalive_conn(stream, writer);
            }
        });
    }
    Ok(())
}

fn handle_keepalive_conn<R: Read, W: Write>(reader_raw: R, mut writer: W) {
    let mut reader = BufReader::with_capacity(16 * 1024, reader_raw);
    loop {
        let mut req_line = String::new();
        match reader.read_line(&mut req_line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed_req = req_line.trim();
        if trimmed_req.is_empty() {
            continue;
        }
        let mut parts = trimmed_req.split_whitespace();
        let method = parts.next().unwrap_or("GET").to_string();
        let full_path = parts.next().unwrap_or("/").to_string();
        let path = full_path.split('?').next().unwrap_or("/");

        let mut content_len: usize = 0;
        let mut close_conn = false;

        loop {
            let mut hdr = String::new();
            match reader.read_line(&mut hdr) {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
            let h = hdr.trim();
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vt = v.trim();
                if kl == "content-length" {
                    content_len = vt.parse().unwrap_or(0);
                } else if kl == "connection" && vt.eq_ignore_ascii_case("close") {
                    close_conn = true;
                }
            }
        }

        if content_len > 64 * 1024 * 1024 {
            let _ = write_json_resp(
                &mut writer,
                413,
                true,
                &json!({"ok": false, "error": "Payload exceeds 64 MB limit"}),
            );
            break;
        }

        let mut body = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body).is_err() {
            break;
        }

        let (status, resp_val) = route_http_request(&method, path, &body);
        if write_json_resp(&mut writer, status, close_conn, &resp_val).is_err() || close_conn {
            break;
        }
    }
}

fn write_json_resp<W: Write>(
    writer: &mut W,
    status: u16,
    close_conn: bool,
    val: &Value,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{\"ok\":false}".to_vec());
    let conn_hdr = if close_conn { "close" } else { "keep-alive" };
    write!(
        writer,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn_hdr}\r\n\r\n",
        body.len()
    )?;
    writer.write_all(&body)?;
    writer.flush()
}

fn parse_http_payload(args: &Value) -> Result<NormalizedPayload, String> {
    if let Some(p) = args.get("payload").filter(|v| v.is_object()) {
        return Ok(NormalizedPayload::from_json_value(p));
    }
    if let Some(s) = args.get("payload_json").and_then(Value::as_str) {
        let v: Value =
            serde_json::from_str(s).map_err(|e| format!("Invalid `payload_json`: {e}"))?;
        return Ok(NormalizedPayload::from_json_value(&v));
    }
    if let Some(raw) = args.get("raw_text").and_then(Value::as_str) {
        return Ok(NormalizedPayload::from_plain_text(raw.to_owned()));
    }
    if args.get("messages").is_some() || args.get("contents").is_some() {
        return Ok(NormalizedPayload::from_json_value(args));
    }
    Err("Provide `raw_text`, `texts`, `payload`, `payload_json`, or a chat request object.".to_string())
}

fn route_http_request(method: &str, path: &str, body: &[u8]) -> (u16, Value) {
    match (method, path) {
        ("GET", "/health" | "/") => (
            200,
            json!({
                "ok": true,
                "name": "anytok",
                "version": version(),
                "models": global_registry().all_models().len(),
                "vocabularies": 49
            }),
        ),
        ("GET", "/v1/models") => (
            200,
            json!({
                "ok": true,
                "data": global_registry().all_models()
            }),
        ),
        ("POST", "/v1/count") => {
            let args: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return (400, json!({ "ok": false, "error": format!("Invalid JSON: {e}") })),
            };
            let model = args.get("model").and_then(Value::as_str);

            // Fast-path 1: Parallel batch `texts: [...]`
            if let Some(arr) = args.get("texts").and_then(Value::as_array) {
                let mid = model.unwrap_or("openai/gpt-4o");
                let Some(spec) = global_registry().resolve(mid) else {
                    return (400, json!({ "ok": false, "error": format!("Unknown model '{mid}'") }));
                };
                let fam = spec.tokenizer;
                let strs: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
                let counts: Vec<usize> = strs
                    .par_iter()
                    .map(|s| count_text_tokens(s, fam))
                    .collect();
                return (
                    200,
                    json!({
                        "ok": true,
                        "data": {
                            "model_id": spec.id,
                            "counts": counts
                        }
                    }),
                );
            }

            // Fast-path 2: Raw text `raw_text: "..."`
            if let Some(raw) = args.get("raw_text").and_then(Value::as_str)
                && args.get("payload").is_none()
            {
                let mid = model.unwrap_or("openai/gpt-4o");
                let Some(spec) = global_registry().resolve(mid) else {
                    return (400, json!({ "ok": false, "error": format!("Unknown model '{mid}'") }));
                };
                let raw_tokens = count_text_tokens(raw, spec.tokenizer);
                let cost = spec.estimate_cost(raw_tokens, CostOptions::default());
                return (
                    200,
                    json!({
                        "ok": true,
                        "data": {
                            "model_id": spec.id,
                            "raw_tokens": raw_tokens,
                            "context_window": spec.context_window,
                            "estimated_input_cost_usd": cost.total_cost_usd
                        }
                    }),
                );
            }

            let norm = match parse_http_payload(&args) {
                Ok(n) => n,
                Err(e) => return (400, json!({ "ok": false, "error": e })),
            };
            let output_tokens = args
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let batch_mode = args
                .get("batch_mode")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            match count(
                &norm,
                model,
                CostOptions {
                    expected_output_tokens: output_tokens,
                    batch_mode,
                    ..CostOptions::default()
                },
            ) {
                Ok(res) => (200, json!({ "ok": true, "data": res })),
                Err(e) => (400, json!({ "ok": false, "error": e })),
            }
        }
        ("POST", "/v1/xray") => {
            let args: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return (400, json!({ "ok": false, "error": format!("Invalid JSON: {e}") })),
            };
            let model = args.get("model").and_then(Value::as_str);
            let norm = match parse_http_payload(&args) {
                Ok(n) => n,
                Err(e) => return (400, json!({ "ok": false, "error": e })),
            };
            match xray(&norm, model, CostOptions::default()) {
                Ok(rep) => (200, json!({ "ok": true, "data": rep })),
                Err(e) => (400, json!({ "ok": false, "error": e })),
            }
        }
        ("POST", "/v1/compare") => {
            let args: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return (400, json!({ "ok": false, "error": format!("Invalid JSON: {e}") })),
            };
            let norm = match parse_http_payload(&args) {
                Ok(n) => n,
                Err(e) => return (400, json!({ "ok": false, "error": e })),
            };
            let all_models = args
                .get("all_models")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let output_tokens = args
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let explicit: Option<Vec<String>> = if let Some(arr) =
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
                explicit.as_deref(),
                CostOptions {
                    expected_output_tokens: output_tokens,
                    ..CostOptions::default()
                },
            );
            (200, json!({ "ok": true, "data": rows }))
        }
        ("POST", "/v1/audit") => {
            let args: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return (400, json!({ "ok": false, "error": format!("Invalid JSON: {e}") })),
            };
            let dir = args.get("directory").and_then(Value::as_str).unwrap_or(".");
            let model = args.get("model").and_then(Value::as_str);
            match audit_directory(Path::new(dir), model) {
                Ok(rep) => (200, json!({ "ok": true, "data": rep })),
                Err(e) => (400, json!({ "ok": false, "error": e })),
            }
        }
        ("POST", "/v1/fit") => {
            let args: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return (400, json!({ "ok": false, "error": format!("Invalid JSON: {e}") })),
            };
            let payload = args
                .get("payload")
                .cloned()
                .unwrap_or_else(|| args.clone());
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
            match fit_json_payload(
                payload,
                &FitOptions {
                    model,
                    max_input_tokens,
                    max_cost_usd,
                    reserve_output_tokens: 0,
                    max_old_tool_result_chars: 1200,
                },
            ) {
                Ok(rep) => (200, json!({ "ok": true, "data": rep })),
                Err(e) => (400, json!({ "ok": false, "error": e })),
            }
        }
        _ => (
            404,
            json!({ "ok": false, "error": format!("Route not found: {method} {path}") }),
        ),
    }
}

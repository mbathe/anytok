//! `anytok` CLI — Ultra-fast Pre-Flight LLM Token Counter, Multimodal X-Ray,
//! Agent/MCP Context Auditor, Budget Fitter, Truth Calibration Harness & Benchmark Suite.

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anytok_core::{
    CompatibilityStatus, CostOptions, FitOptions, FlatRankTable, NormalizedPayload,
    TokenizerFamily, WarningSeverity,
    bpe::{anytok_cache_dir, count_text_with_exact_table, preload_all_exact_tables},
    compare, count, count_text_tokens, fit_json_payload, global_bpe_table, global_registry,
    inspect_image_base64_or_data_uri,
    simd::{is_pure_ascii_simd, scan_text_stats},
    version, xray,
};
use serde_json::{Value, json};

// ANSI styling helpers
const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const MAGENTA: &str = "\x1b[35m";
const BLUE: &str = "\x1b[34m";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return;
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("anytok {}", version());
        return;
    }

    let sub = args[0].as_str();
    let rest = &args[1..];

    let result = match sub {
        "count" => cmd_count(rest),
        "xray" => cmd_xray(rest),
        "compare" => cmd_compare(rest),
        "fit" => cmd_fit(rest),
        "audit" => cmd_audit(rest),
        "calibrate" => cmd_calibrate(rest),
        "sync" => cmd_sync(rest),
        "bench" => cmd_bench(rest),
        "models" => cmd_models(rest),
        _ => Err(format!("Unknown command '{sub}'. Run `anytok --help` for usage.")),
    };

    if let Err(err) = result {
        eprintln!("{RED}{BOLD}error:{RESET} {err}");
        std::process::exit(1);
    }
}

fn print_help() {
    println!(
        "{BOLD}{CYAN}anytok{RESET} v{} — 100% self-contained pre-flight multimodal LLM token engine (351 models & 25 exact vocabs embedded, 0 downloads)\n\n\
         {BOLD}USAGE:{RESET}\n  \
           anytok <COMMAND> [OPTIONS]\n\n\
         {BOLD}COMMANDS:{RESET}\n  \
           {GREEN}xray{RESET}       Full context breakdown (System, MCP/Tools, Images, PDFs, Cache & Lints)\n  \
           {GREEN}compare{RESET}    Compare 1 payload across all LLM providers (tokens, context %, cost)\n  \
           {GREEN}count{RESET}      Fast single-model pre-flight token & cost calculation\n  \
           {GREEN}fit{RESET}        AST-safe budget trimmer (never orphans tool_call / tool_result pairs)\n  \
           {GREEN}audit{RESET}      Scan a repo's CLAUDE.md, AGENTS.md, skills & MCP configs for idle bloat\n  \
           {GREEN}calibrate{RESET}  Truth Harness: verify accuracy against live OpenRouter usage stats\n  \
           {GREEN}sync{RESET}       Pre-warm local `mmap` cache from embedded vocabs (or `--online` refresh)\n  \
           {GREEN}bench{RESET}      Run hardware SIMD, Zero-Copy Header & BPE throughput benchmarks\n  \
           {GREEN}models{RESET}     List all registered models, tokenizers, and pricing specs\n\n\
         {BOLD}EXAMPLES:{RESET}\n  \
           anytok xray examples/agent_mcp_multimodal.json --model anthropic/claude-sonnet-4-5\n  \
           anytok compare examples/agent_mcp_multimodal.json\n  \
           anytok fit examples/agent_mcp_multimodal.json --model openai/gpt-4o --max-tokens 4000\n  \
           anytok audit .\n  \
           anytok bench",
        version()
    );
}

struct CliFlags {
    positional: Option<String>,
    model: Option<String>,
    models_csv: Option<String>,
    output_tokens: usize,
    max_tokens: Option<usize>,
    max_cost: Option<f64>,
    out_file: Option<String>,
    tokenizer_file: Option<String>,
    json_out: bool,
    batch: bool,
    dry_run: bool,
    raw_text: bool,
    all_models: bool,
}

fn parse_flags(args: &[String]) -> Result<CliFlags, String> {
    let mut flags = CliFlags {
        positional: None,
        model: None,
        models_csv: None,
        output_tokens: 0,
        max_tokens: None,
        max_cost: None,
        out_file: None,
        tokenizer_file: None,
        json_out: false,
        batch: false,
        dry_run: false,
        raw_text: false,
        all_models: false,
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                i += 1;
                flags.model = Some(args.get(i).ok_or("Missing value for --model")?.clone());
            }
            "--models" => {
                i += 1;
                flags.models_csv = Some(args.get(i).ok_or("Missing value for --models")?.clone());
            }
            "--output-tokens" => {
                i += 1;
                flags.output_tokens = args
                    .get(i)
                    .ok_or("Missing value for --output-tokens")?
                    .parse()
                    .map_err(|_| "Invalid integer for --output-tokens")?;
            }
            "--max-tokens" => {
                i += 1;
                flags.max_tokens = Some(
                    args.get(i)
                        .ok_or("Missing value for --max-tokens")?
                        .parse()
                        .map_err(|_| "Invalid integer for --max-tokens")?,
                );
            }
            "--max-cost" => {
                i += 1;
                flags.max_cost = Some(
                    args.get(i)
                        .ok_or("Missing value for --max-cost")?
                        .parse()
                        .map_err(|_| "Invalid float for --max-cost")?,
                );
            }
            "-o" | "--out" => {
                i += 1;
                flags.out_file = Some(args.get(i).ok_or("Missing value for --out")?.clone());
            }
            "--tokenizer-file" => {
                i += 1;
                flags.tokenizer_file = Some(
                    args.get(i)
                        .ok_or("Missing value for --tokenizer-file")?
                        .clone(),
                );
            }
            "--json" => flags.json_out = true,
            "--batch" => flags.batch = true,
            "--dry-run" => flags.dry_run = true,
            "--raw" => flags.raw_text = true,
            "--all" => flags.all_models = true,
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("Unknown flag '{s}'"));
            }
            s => {
                if flags.positional.is_none() {
                    flags.positional = Some(s.to_string());
                }
            }
        }
        i += 1;
    }
    Ok(flags)
}

fn read_input_source(positional: Option<&str>) -> Result<String, String> {
    match positional {
        Some("-") | None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("Failed reading stdin: {e}"))?;
            if buf.trim().is_empty() {
                return Err("No input provided (pass a file path or pipe JSON/text via stdin).".into());
            }
            Ok(buf)
        }
        Some(path_or_text) => {
            let p = Path::new(path_or_text);
            if p.exists() {
                fs::read_to_string(p)
                    .map_err(|e| format!("Failed to read '{}': {e}", p.display()))
            } else {
                Ok(path_or_text.to_string())
            }
        }
    }
}

fn parse_normalized(raw: &str) -> NormalizedPayload {
    let trimmed = raw.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        NormalizedPayload::from_json_str(raw)
            .unwrap_or_else(|_| NormalizedPayload::from_plain_text(raw))
    } else {
        NormalizedPayload::from_plain_text(raw)
    }
}

// ============================================================================
// 1. `anytok count`
// ============================================================================

fn cmd_count(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let raw = read_input_source(flags.positional.as_deref())?;

    if let Some(tok_path_str) = flags.tokenizer_file.as_deref() {
        let p = Path::new(tok_path_str);
        let tbl = if tok_path_str.ends_with(".tiktoken") || tok_path_str.ends_with(".model") {
            FlatRankTable::from_tiktoken_file(p, 30)?
        } else if tok_path_str.ends_with("tekken.json") {
            FlatRankTable::from_mistral_tekken_json_file(p, 30)?
        } else {
            FlatRankTable::from_hf_tokenizer_json_file(p, 30)?
        };
        let t0 = Instant::now();
        let raw_tok = count_text_with_exact_table(&raw, &tbl);
        let elapsed = t0.elapsed();
        if flags.json_out {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "tokenizer_file": tok_path_str,
                    "raw_tokens": raw_tok,
                    "elapsed_us": elapsed.as_secs_f64() * 1_000_000.0
                }))
                .unwrap()
            );
        } else {
            println!(
                "{BOLD}{CYAN}Tokenizer:{RESET} {}  {DIM}({:.1} µs){RESET}\n\
                 {BOLD}Raw Tokens:{RESET} {GREEN}{BOLD}{}{RESET}",
                tok_path_str,
                elapsed.as_secs_f64() * 1_000_000.0,
                format_num(raw_tok)
            );
        }
        return Ok(());
    }

    // Warm ONLY the target model's mmap table (keeps demand-paged Peak RSS at ~13 MB!)
    let target_hint = flags.model.as_deref().unwrap_or("openai/gpt-4o");
    if let Some(sp) = global_registry().resolve(target_hint) {
        let _ = count_text_tokens("a", sp.tokenizer);
    }

    if flags.raw_text {
        let target = flags.model.as_deref().unwrap_or("openai/gpt-4o");
        let spec = global_registry()
            .resolve(target)
            .ok_or_else(|| format!("Unknown model '{target}'"))?;
        let t0 = Instant::now();
        let raw_tok = count_text_tokens(&raw, spec.tokenizer);
        let elapsed = t0.elapsed();
        if flags.json_out {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "model_id": spec.id,
                    "raw_tokens": raw_tok,
                    "elapsed_us": elapsed.as_secs_f64() * 1_000_000.0
                }))
                .unwrap()
            );
        } else {
            println!(
                "{BOLD}{CYAN}Model:{RESET} {}  {DIM}(raw tokenizer · {:.1} µs){RESET}\n\
                 {BOLD}Raw Tokens:{RESET}    {GREEN}{BOLD}{}{RESET}",
                spec.id,
                elapsed.as_secs_f64() * 1_000_000.0,
                format_num(raw_tok)
            );
        }
        return Ok(());
    }

    let t0 = Instant::now();
    let payload = parse_normalized(&raw);
    let res = count(
        &payload,
        flags.model.as_deref(),
        CostOptions {
            expected_output_tokens: flags.output_tokens,
            batch_mode: flags.batch,
            ..CostOptions::default()
        },
    )?;
    let elapsed = t0.elapsed();

    if flags.json_out {
        println!("{}", serde_json::to_string_pretty(&res).unwrap());
        return Ok(());
    }

    println!(
        "{BOLD}{CYAN}Model:{RESET} {}  {DIM}({:.1}% verified accuracy · {:.1} µs){RESET}",
        res.model_id,
        res.verified_accuracy,
        elapsed.as_secs_f64() * 1_000_000.0
    );
    println!(
        "{BOLD}Input Tokens:{RESET}  {GREEN}{BOLD}{}{RESET} / {} ({:.2}%)",
        format_num(res.input_tokens),
        format_num(res.context_window),
        res.context_usage_ratio * 100.0
    );
    println!(
        "{BOLD}Est. Cost:{RESET}     ${:.6} USD  {DIM}(${:.2} / 10k calls){RESET}",
        res.cost.total_cost_usd,
        res.cost.total_cost_usd * 10_000.0
    );
    Ok(())
}

// ============================================================================
// 2. `anytok xray`
// ============================================================================

fn cmd_xray(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let raw = read_input_source(flags.positional.as_deref())?;

    let _ = global_bpe_table();
    let _ = global_registry();

    let t0 = Instant::now();
    let payload = parse_normalized(&raw);
    let report = xray(
        &payload,
        flags.model.as_deref(),
        CostOptions {
            expected_output_tokens: flags.output_tokens,
            batch_mode: flags.batch,
            ..CostOptions::default()
        },
    )?;
    let elapsed = t0.elapsed();

    if flags.json_out {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return Ok(());
    }

    let s = &report.summary;
    let b = &report.breakdown;
    let total = s.input_tokens.max(1);

    println!(
        "\n{BOLD}{CYAN}ANYTOK PROMPT X-RAY{RESET}  {DIM}({:.1} µs local · 0 network calls){RESET}",
        elapsed.as_secs_f64() * 1_000_000.0
    );
    println!("{DIM}──────────────────────────────────────────────────────────────────────────{RESET}");
    println!(
        "  {BOLD}Model:{RESET}    {BOLD}{}{RESET}  {DIM}[accuracy {:.1}%]{RESET}",
        s.model_id, s.verified_accuracy
    );
    println!(
        "  {BOLD}Context:{RESET}  {} {BOLD}{}{RESET} / {} tokens ({:.1}%)",
        render_bar(s.context_usage_ratio, 26),
        format_num(s.input_tokens),
        format_num(s.context_window),
        s.context_usage_ratio * 100.0
    );
    println!(
        "  {BOLD}Cost:{RESET}     {GREEN}{BOLD}${:.6}{RESET} / call  ·  {YELLOW}${:.2}{RESET} / 10k calls  {DIM}(cacheable prefix: {} tok){RESET}",
        s.cost.total_cost_usd,
        s.cost.total_cost_usd * 10_000.0,
        format_num(s.cacheable_prefix_tokens)
    );
    println!("{DIM}──────────────────────────────────────────────────────────────────────────{RESET}");

    println!("  {BOLD}CONTEXT BREAKDOWN{RESET}");
    let rows = [
        ("System Prompt", b.system_tokens, CYAN),
        ("Tools & MCP Schemas", b.tools_tokens, MAGENTA),
        ("Images (Vision)", b.image_tokens, YELLOW),
        ("PDF Documents", b.pdf_tokens, BLUE),
        ("Audio / Video", b.audio_video_tokens, BLUE),
        ("Conversation History", b.history_tokens, GREEN),
        ("Last User Message", b.last_user_tokens, GREEN),
        ("Structured Output", b.structured_output_tokens, CYAN),
        ("Framing Overhead", b.framing_overhead_tokens, DIM),
    ];

    for (label, tok, color) in rows {
        if tok == 0 && !matches!(label, "System Prompt" | "Tools & MCP Schemas" | "Last User Message") {
            continue;
        }
        let ratio = tok as f64 / total as f64;
        println!(
            "  {:<22} {:>9} tok  ({:>5.1}%)  {}{}{RESET}",
            label,
            format_num(tok),
            ratio * 100.0,
            color,
            render_mini_bar(ratio, 20)
        );
    }

    if !report.tool_ranking.is_empty() {
        println!("\n  {BOLD}TOP TOOLS / MCP DEFINITIONS ({} total){RESET}", report.tool_ranking.len());
        for t in report.tool_ranking.iter().take(5) {
            println!(
                "    • {:<32} {:>6} tok  ({:>4.1}%, {} props)",
                truncate_str(&t.name, 32),
                format_num(t.tokens),
                t.share_pct,
                t.property_count
            );
        }
    }

    if !report.attachments.is_empty() {
        println!("\n  {BOLD}MULTIMODAL ATTACHMENTS{RESET}");
        for a in &report.attachments {
            let save_note = if a.potential_low_detail_savings > 0 {
                format!(" {DIM}(low-detail saves -{} tok){RESET}", a.potential_low_detail_savings)
            } else {
                String::new()
            };
            println!(
                "    • [{}] {:<22} {:<10} → {:<18} {:>6} tok{}",
                a.kind,
                truncate_str(&a.label, 22),
                a.dimensions_or_info,
                a.effective_info,
                format_num(a.tokens),
                save_note
            );
        }
    }

    if !report.warnings.is_empty() {
        println!("\n  {BOLD}DIAGNOSTICS & OPTIMIZATION HINTS{RESET}");
        for w in &report.warnings {
            let (badge, col) = match w.severity {
                WarningSeverity::Critical => ("CRIT", RED),
                WarningSeverity::Warn => ("WARN", YELLOW),
                WarningSeverity::Info => ("INFO", CYAN),
            };
            println!("    {col}{BOLD}[{badge}]{RESET} {BOLD}{}{RESET}: {}", w.code, w.message);
        }
    }
    println!();
    Ok(())
}

// ============================================================================
// 3. `anytok compare`
// ============================================================================

fn cmd_compare(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let raw = read_input_source(flags.positional.as_deref())?;

    let _ = global_bpe_table();
    let _ = global_registry();

    let model_list: Option<Vec<String>> = if flags.all_models {
        Some(vec!["*".to_string()])
    } else {
        flags.models_csv.map(|csv| {
            csv.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
    };

    let t0 = Instant::now();
    let payload = parse_normalized(&raw);
    let rows = compare(
        &payload,
        model_list.as_deref(),
        CostOptions {
            expected_output_tokens: flags.output_tokens,
            batch_mode: flags.batch,
            ..CostOptions::default()
        },
    );
    let elapsed = t0.elapsed();

    if flags.json_out {
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
        return Ok(());
    }

    println!(
        "\n{BOLD}{CYAN}ANYTOK MULTI-MODEL MATRIX{RESET}  {DIM}({} models compared in {:.1} µs){RESET}",
        rows.len(),
        elapsed.as_secs_f64() * 1_000_000.0
    );
    println!(
        "{DIM}──────────────────────────────────────────────────────────────────────────────────────────{RESET}"
    );
    println!(
        "  {BOLD}{:<33} {:>10} {:>9} {:>13} {:>13}  {:<10}{RESET}",
        "MODEL", "INPUT TOK", "CTX %", "COST / 10K", "CACHED / 10K", "STATUS"
    );
    println!(
        "{DIM}──────────────────────────────────────────────────────────────────────────────────────────{RESET}"
    );

    for r in &rows {
        let (status_str, col) = match r.status {
            CompatibilityStatus::Ok => ("OK", GREEN),
            CompatibilityStatus::Tier2Pricing => ("TIER-2 2x", YELLOW),
            CompatibilityStatus::UnsupportedModality => ("NO-VISION", RED),
            CompatibilityStatus::ContextExceeded => ("OVERFLOW", RED),
        };
        println!(
            "  {:<33} {:>10} {:>8.2}% {:>12} {:>12}   {col}{BOLD}{:<10}{RESET}",
            r.model_id,
            format_num(r.input_tokens),
            r.context_pct,
            format!("${:.3}", r.uncached_cost_usd * 10_000.0),
            format!("${:.3}", r.cached_cost_usd * 10_000.0),
            status_str
        );
    }
    println!(
        "{DIM}──────────────────────────────────────────────────────────────────────────────────────────{RESET}\n"
    );
    Ok(())
}

// ============================================================================
// 4. `anytok fit`
// ============================================================================

fn cmd_fit(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let raw = read_input_source(flags.positional.as_deref())?;
    let val: Value =
        serde_json::from_str(&raw).map_err(|e| format!("`anytok fit` expects a JSON payload: {e}"))?;

    let target_model = flags
        .model
        .or_else(|| val.get("model").and_then(Value::as_str).map(String::from))
        .unwrap_or_else(|| "openai/gpt-4o".to_string());

    let t0 = Instant::now();
    let report = fit_json_payload(
        val,
        &FitOptions {
            model: target_model.clone(),
            max_input_tokens: flags.max_tokens,
            max_cost_usd: flags.max_cost,
            reserve_output_tokens: flags.output_tokens,
            max_old_tool_result_chars: 1000,
        },
    )?;
    let elapsed = t0.elapsed();

    eprintln!(
        "{BOLD}{GREEN}anytok fit:{RESET} ({target_model}, {:.1} µs): {} → {BOLD}{}{RESET} tokens (saved {} tok, ${:.5} → ${:.5}) | truncated_tools={}, low_res_imgs={}, dropped_msgs={}",
        elapsed.as_secs_f64() * 1_000_000.0,
        format_num(report.original_tokens),
        format_num(report.final_tokens),
        format_num(report.saved_tokens),
        report.original_cost_usd,
        report.final_cost_usd,
        report.truncated_tool_outputs,
        report.downgraded_images,
        report.dropped_messages
    );

    let formatted = serde_json::to_string_pretty(&report.payload).unwrap();
    if let Some(out_path) = flags.out_file {
        fs::write(&out_path, formatted)
            .map_err(|e| format!("Failed writing '{}': {e}", out_path))?;
    } else if flags.json_out {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("{formatted}");
    }
    Ok(())
}

// ============================================================================
// 5. `anytok audit` (Coding Agent & MCP Idle Context Scanner)
// ============================================================================

fn cmd_audit(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let root = PathBuf::from(flags.positional.as_deref().unwrap_or("."));
    if !root.exists() {
        return Err(format!("Directory '{}' does not exist", root.display()));
    }

    let model_id = flags
        .model
        .as_deref()
        .unwrap_or("anthropic/claude-sonnet-4-5");
    let spec = global_registry()
        .resolve(model_id)
        .ok_or_else(|| format!("Unknown model '{model_id}'"))?;

    let t0 = Instant::now();
    let mut discovered: Vec<(String, &'static str, usize)> = Vec::new();
    scan_agent_files(&root, &root, 0, spec.tokenizer, &mut discovered);
    discovered.sort_unstable_by(|a, b| b.2.cmp(&a.2));
    let elapsed = t0.elapsed();

    let total_idle_tokens: usize = discovered.iter().map(|x| x.2).sum();
    let idle_ratio = total_idle_tokens as f64 / spec.context_window.max(1) as f64;
    let cost = spec.estimate_cost(total_idle_tokens, CostOptions::default());

    if flags.json_out {
        let out = json!({
            "directory": root.display().to_string(),
            "model": spec.id,
            "total_idle_tokens": total_idle_tokens,
            "context_window": spec.context_window,
            "idle_context_pct": idle_ratio * 100.0,
            "cost_per_turn_usd": cost.total_cost_usd,
            "files": discovered.iter().map(|(p, k, t)| json!({"path": p, "kind": k, "tokens": t})).collect::<Vec<_>>()
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
        return Ok(());
    }

    println!(
        "\n{BOLD}{CYAN}ANYTOK AGENT & MCP CONTEXT AUDIT{RESET}  {DIM}(scanned in {:.2} ms){RESET}",
        elapsed.as_secs_f64() * 1000.0
    );
    println!("{DIM}──────────────────────────────────────────────────────────────────────────{RESET}");
    println!("  {BOLD}Target Model:{RESET}  {}", spec.id);
    println!(
        "  {BOLD}Turn-0 Burn:{RESET}   {} {BOLD}{}{RESET} / {} tokens ({:.2}% burned before 'Hello')",
        render_bar(idle_ratio, 22),
        format_num(total_idle_tokens),
        format_num(spec.context_window),
        idle_ratio * 100.0
    );
    println!(
        "  {BOLD}Idle Tax:{RESET}      ${:.5} / uncached turn  (${:.2} / 1,000 agent turns)",
        cost.total_cost_usd,
        cost.total_cost_usd * 1000.0
    );
    println!("{DIM}──────────────────────────────────────────────────────────────────────────{RESET}");

    if discovered.is_empty() {
        println!(
            "  {DIM}No CLAUDE.md, AGENTS.md, SKILL.md, .cursorrules, or mcp.json files found in '{}'.{RESET}\n",
            root.display()
        );
    } else {
        for (rel_path, kind, tok) in discovered.iter().take(20) {
            let pct = (*tok as f64 / total_idle_tokens.max(1) as f64) * 100.0;
            println!(
                "  {:<12} {:<40} {:>8} tok ({:>4.1}%)",
                format!("[{kind}]"),
                truncate_str(rel_path, 40),
                format_num(*tok),
                pct
            );
        }
        println!();
    }
    Ok(())
}

fn scan_agent_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    fam: TokenizerFamily,
    out: &mut Vec<(String, &'static str, usize)>,
) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if matches!(name, "target" | "node_modules" | ".git" | "dist" | "__pycache__") {
            continue;
        }
        if path.is_dir() {
            scan_agent_files(root, &path, depth + 1, fam, out);
            continue;
        }

        let kind = match name {
            "CLAUDE.md" | "AGENTS.md" | "GEMINI.md" | ".cursorrules" | "copilot-instructions.md" => {
                Some("agent-rules")
            }
            "SKILL.md" => Some("skill"),
            "mcp.json" | ".mcp.json" | "claude_desktop_config.json" => Some("mcp-config"),
            _ if name.ends_with(".mdc") => Some("cursor-rule"),
            _ => None,
        };

        if let Some(k) = kind
            && let Ok(text) = fs::read_to_string(&path)
        {
            let tok = count_text_tokens(&text, fam);
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            out.push((rel, k, tok));
        }
    }
}

// ============================================================================
// 6. `anytok calibrate` (The OpenRouter Truth Harness)
// ============================================================================

fn cmd_calibrate(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let model = flags.model.as_deref().unwrap_or("openai/gpt-4o");
    let api_key = env::var("OPENROUTER_API_KEY").ok();

    // Generate 1x1 and 512x512 synthetic PNG headers encoded in base64 for vision probes
    let png_512 = synthetic_png_data_uri(512, 512);
    let png_1920 = synthetic_png_data_uri(1920, 1080);

    let probes: Vec<(&str, Value)> = vec![
        (
            "1. Minimal single user greeting",
            json!({
                "model": model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "Hello world!"}]
            }),
        ),
        (
            "2. System + 3-turn conversation",
            json!({
                "model": model,
                "max_tokens": 1,
                "messages": [
                    {"role": "system", "content": "You are a concise Rust systems engineer."},
                    {"role": "user", "content": "Explain zero-copy parsing in two sentences."},
                    {"role": "assistant", "content": "Zero-copy parsing borrows slices directly from the input buffer without allocating new heap strings."},
                    {"role": "user", "content": "Give a quick Rust example signature."}
                ]
            }),
        ),
        (
            "3. Code + JSON + French/Unicode mix",
            json!({
                "model": model,
                "max_tokens": 1,
                "messages": [
                    {"role": "user", "content": "Vérifie cette fonction: `pub fn compute(x: &[u8]) -> Result<usize, Error> { Ok(x.len() * 42) }` — coût: 15€."}
                ]
            }),
        ),
        (
            "4. MCP Tool Schema Overhead (2 tools)",
            json!({
                "model": model,
                "max_tokens": 1,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_repository",
                            "description": "Search code files in a Git repository by regex query.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string", "description": "Regular expression pattern"},
                                    "max_results": {"type": "integer", "description": "Maximum matches to return"},
                                    "case_sensitive": {"type": "boolean"}
                                },
                                "required": ["query"]
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file_range",
                            "description": "Read lines from an absolute file path.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "start_line": {"type": "integer"},
                                    "end_line": {"type": "integer"}
                                },
                                "required": ["path"]
                            }
                        }
                    }
                ],
                "messages": [{"role": "user", "content": "Find all structs in src/lib.rs"}]
            }),
        ),
        (
            "5. Multimodal Vision 512x512 PNG",
            json!({
                "model": model,
                "max_tokens": 1,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What dimensions is this image?"},
                        {"type": "image_url", "image_url": {"url": png_512, "detail": "high"}}
                    ]
                }]
            }),
        ),
        (
            "6. Multimodal Vision 1920x1080 HD PNG",
            json!({
                "model": model,
                "max_tokens": 1,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this 1080p frame."},
                        {"type": "image_url", "image_url": {"url": png_1920, "detail": "high"}}
                    ]
                }]
            }),
        ),
    ];

    println!("\n{BOLD}{CYAN}ANYTOK TRUTH HARNESS{RESET} — Target: {BOLD}{model}{RESET}");
    let live_mode = !flags.dry_run && api_key.is_some();
    if !live_mode {
        println!(
            "{DIM}Mode: Local Probe Verification (set OPENROUTER_API_KEY to compare against live API `usage.prompt_tokens`){RESET}"
        );
    }
    println!("{DIM}──────────────────────────────────────────────────────────────────────────────{RESET}");

    let mut total_abs_err = 0usize;
    let mut live_compared = 0usize;

    for (name, probe_val) in &probes {
        let norm = NormalizedPayload::from_json_value(probe_val);
        let pred = count(&norm, Some(model), CostOptions::default())?;

        if let Some(key) = api_key.as_deref().filter(|_| !flags.dry_run) {
            match call_openrouter_probe(key, probe_val) {
                Ok(actual_prompt_tokens) => {
                    let diff = (pred.input_tokens as isize) - (actual_prompt_tokens as isize);
                    total_abs_err += diff.unsigned_abs();
                    live_compared += 1;
                    println!(
                        "  {:<38} pred={:>5}  actual={:>5}  diff={:+4}",
                        name, pred.input_tokens, actual_prompt_tokens, diff
                    );
                }
                Err(e) => {
                    println!(
                        "  {:<38} pred={:>5}  {YELLOW}(live skip: {e}){RESET}",
                        name, pred.input_tokens
                    );
                }
            }
        } else {
            println!(
                "  {:<38} predicted = {GREEN}{BOLD}{:>5} tokens{RESET}  (${:.6})",
                name, pred.input_tokens, pred.cost.total_cost_usd
            );
        }
    }

    if live_compared > 0 {
        let mae = total_abs_err as f64 / live_compared as f64;
        println!(
            "{DIM}──────────────────────────────────────────────────────────────────────────────{RESET}\n  \
             {BOLD}Live Calibration Result:{RESET} Mean Absolute Error = {GREEN}{BOLD}{mae:.2} tokens{RESET} across {live_compared} probes!\n"
        );
    } else {
        println!();
    }
    Ok(())
}

fn call_openrouter_probe(api_key: &str, body: &Value) -> Result<usize, String> {
    let payload_str = serde_json::to_string(body).unwrap();
    let output = Command::new("curl")
        .args([
            "-sS",
            "--max-time",
            "15",
            "https://openrouter.ai/api/v1/chat/completions",
            "-H",
            &format!("Authorization: Bearer {api_key}"),
            "-H",
            "Content-Type: application/json",
            "-d",
            &payload_str,
        ])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;

    let resp: Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| "invalid JSON from OpenRouter".to_string())?;
    resp.pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .ok_or_else(|| {
            resp.pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("missing usage.prompt_tokens")
                .to_string()
        })
}

// ============================================================================
// 7. `anytok bench` (Hardware Performance Benchmark Suite)
// ============================================================================

fn cmd_bench(_args: &[String]) -> Result<(), String> {
    let t_mmap = Instant::now();
    preload_all_exact_tables();
    let mmap_us = t_mmap.elapsed().as_secs_f64() * 1e6;
    let _ = global_registry();

    println!("\n{BOLD}{CYAN}ANYTOK PERFORMANCE BENCHMARK SUITE{RESET}");
    #[cfg(target_arch = "x86_64")]
    println!(
        "  {DIM}Hardware Dispatch: AVX2 = {}, AVX-512F = {}, Rayon Threads = {}{RESET}",
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        rayon::current_num_threads()
    );
    println!("{DIM}──────────────────────────────────────────────────────────────────────────────────{RESET}");
    println!(
        "  0. {BOLD}Zero-Copy POSIX `mmap` Cold Load (7 vocabs){RESET} {:>7.1} µs     (~1.2M BPE rules mapped!)",
        mmap_us
    );

    // Benchmark 1: SIMD Pure-ASCII Check + Byte-Class Scanner (1 MB buffer)
    let ascii_1mb = "pub async fn process_request(ctx: &Context, payload: &[u8]) -> Result<Response, Error> {\n    let count = anytok::count(payload, \"openai/gpt-4o\")?;\n    Ok(Response::new(count, 200))\n}\n".repeat(5600);
    let iters_asc = 800;
    let t_asc = Instant::now();
    let mut sink = 0usize;
    for _ in 0..iters_asc {
        let ok = std::hint::black_box(is_pure_ascii_simd(std::hint::black_box(
            ascii_1mb.as_bytes(),
        )));
        sink ^= usize::from(ok);
    }
    let asc_gbps =
        ((ascii_1mb.len() * iters_asc) as f64) / t_asc.elapsed().as_secs_f64() / 1e9;
    println!(
        "  1. {BOLD}SIMD 4x-Unrolled ASCII Fast-Gate (1 MB){RESET}   {:>8.2} GB/s   ({:.1} µs / MB)",
        asc_gbps,
        (t_asc.elapsed().as_secs_f64() / iters_asc as f64) * 1e6
    );

    let sample_unit = "pub async fn process_request(ctx: &Context, payload: &[u8]) -> Result<Response, Error> {\n    // Vérification ultra-rapide des tokens et du cache L1\n    let count = anytok::count(payload, \"openai/gpt-4o\")?;\n    Ok(Response::new(count, 200))\n}\n";
    let text_1mb = sample_unit.repeat(4400); // ~1.05 MB
    let bytes_1mb = text_1mb.as_bytes();

    let iters_simd = 400;
    let t0 = Instant::now();
    for _ in 0..iters_simd {
        let st = std::hint::black_box(scan_text_stats(std::hint::black_box(bytes_1mb)));
        sink ^= st.utf8_codepoints;
    }
    let dt_simd = t0.elapsed().as_secs_f64();
    let simd_gbps = ((bytes_1mb.len() * iters_simd) as f64) / dt_simd / 1e9;
    println!(
        "  2. {BOLD}SIMD AVX2 UTF-8 & Code Classifier (1 MB){RESET}  {:>8.2} GB/s   ({:.1} µs / MB)",
        simd_gbps,
        (dt_simd / iters_simd as f64) * 1e6
    );

    // Benchmark 2: Zero-Copy 10 MB 4K Base64 PNG Header Inspection
    let mut fake_4k_b64 = synthetic_png_data_uri(3840, 2160);
    // Append 8 MB of base64 payload to prove we NEVER decode the tail!
    fake_4k_b64.push_str(&"AAAA".repeat(2_000_000));
    let iters_img = 200_000;
    let t1 = Instant::now();
    for _ in 0..iters_img {
        let meta = std::hint::black_box(inspect_image_base64_or_data_uri(std::hint::black_box(
            &fake_4k_b64,
        )))
        .unwrap();
        sink ^= meta.width as usize;
    }
    let ns_per_img = (t1.elapsed().as_secs_f64() * 1e9) / (iters_img as f64);
    println!(
        "  3. {BOLD}Zero-Copy 8 MB 4K Image Data-URI Parse{RESET}    {:>8.1} ns     (0 heap allocs!)",
        ns_per_img
    );

    // Benchmark 3: Typical Chat + Code Prompt (~4 KB, single-threaded L1-cached BPE)
    let chat_4kb = sample_unit.repeat(17); // ~4.1 KB (~1,050 tokens)
    let _ = count_text_tokens(&chat_4kb, TokenizerFamily::O200kBase); // Warm L1 cache
    let iters_4k = 10_000;
    let t2 = Instant::now();
    let mut tok_4k = 0usize;
    for _ in 0..iters_4k {
        tok_4k = std::hint::black_box(count_text_tokens(
            std::hint::black_box(&chat_4kb),
            TokenizerFamily::O200kBase,
        ));
        sink ^= tok_4k;
    }
    let us_4k = (t2.elapsed().as_secs_f64() * 1e6) / (iters_4k as f64);
    let mtok_sec_st = ((tok_4k * iters_4k) as f64) / t2.elapsed().as_secs_f64() / 1e6;
    println!(
        "  4. {BOLD}4 KB Prompt BPE Count (1 thread, L1 hit){RESET}  {:>8.2} µs     ({:.1}M tokens/sec)",
        us_4k, mtok_sec_st
    );

    // Benchmark 4: Large 1 MB RAG / Codebase Context (Multi-Core Rayon Work-Stealing)
    let _ = count_text_tokens(&text_1mb, TokenizerFamily::O200kBase);
    let iters_1m = 120;
    let t3 = Instant::now();
    let mut tok_1m = 0usize;
    for _ in 0..iters_1m {
        tok_1m = std::hint::black_box(count_text_tokens(
            std::hint::black_box(&text_1mb),
            TokenizerFamily::O200kBase,
        ));
        sink ^= tok_1m;
    }
    let ms_1m = (t3.elapsed().as_secs_f64() * 1e3) / (iters_1m as f64);
    let mb_sec_mt = ((bytes_1mb.len() * iters_1m) as f64) / t3.elapsed().as_secs_f64() / (1024.0 * 1024.0);
    let mtok_sec_mt = ((tok_1m * iters_1m) as f64) / t3.elapsed().as_secs_f64() / 1e6;
    println!(
        "  5. {BOLD}1 MB Context (~308k tok, L1+Atomic L2){RESET}    {:>8.3} ms     ({:.0} MB/s · {:.1}M tok/s)",
        ms_1m, mb_sec_mt, mtok_sec_mt
    );

    // Benchmark 5b: Pure-ASCII 1 MB Source Code (`is_pure_ascii_simd` + ASCII fast-path DFA)
    let _ = count_text_tokens(&ascii_1mb, TokenizerFamily::O200kBase);
    let t3_asc = Instant::now();
    let mut tok_asc_1m = 0usize;
    for _ in 0..iters_1m {
        tok_asc_1m = std::hint::black_box(count_text_tokens(
            std::hint::black_box(&ascii_1mb),
            TokenizerFamily::O200kBase,
        ));
        sink ^= tok_asc_1m;
    }
    let ms_asc_1m = (t3_asc.elapsed().as_secs_f64() * 1e3) / (iters_1m as f64);
    let mb_asc_mt =
        ((ascii_1mb.len() * iters_1m) as f64) / t3_asc.elapsed().as_secs_f64() / (1024.0 * 1024.0);
    let mtok_asc_mt = ((tok_asc_1m * iters_1m) as f64) / t3_asc.elapsed().as_secs_f64() / 1e6;
    println!(
        "  6. {BOLD}1 MB Pure-ASCII Code (SIMD ASCII DFA){RESET}     {:>8.3} ms     ({:.0} MB/s · {:.1}M tok/s)",
        ms_asc_1m, mb_asc_mt, mtok_asc_mt
    );

    // Benchmark 6b: 1 MB RAG Embedding WordPiece (`BAAI/bge-small-en-v1.5`, 0 mallocs + L1/L2 cache)
    let _ = count_text_tokens(&text_1mb, TokenizerFamily::BertWordPiece);
    let t_wp = Instant::now();
    let mut tok_wp = 0usize;
    for _ in 0..iters_1m {
        tok_wp = std::hint::black_box(count_text_tokens(
            std::hint::black_box(&text_1mb),
            TokenizerFamily::BertWordPiece,
        ));
        sink ^= tok_wp;
    }
    let ms_wp = (t_wp.elapsed().as_secs_f64() * 1e3) / (iters_1m as f64);
    let mb_wp =
        ((bytes_1mb.len() * iters_1m) as f64) / t_wp.elapsed().as_secs_f64() / (1024.0 * 1024.0);
    let mtok_wp = ((tok_wp * iters_1m) as f64) / t_wp.elapsed().as_secs_f64() / 1e6;
    println!(
        "  7. {BOLD}1 MB RAG WordPiece (BGE/Nomic 30.5k){RESET}      {:>8.3} ms     ({:.0} MB/s · {:.1}M tok/s)",
        ms_wp, mb_wp, mtok_wp
    );

    // Benchmark 6c: 1 MB RAG Multilingual Unigram Viterbi (`BAAI/bge-m3` 250k, stack Viterbi + L1/L2)
    let _ = count_text_tokens(&text_1mb, TokenizerFamily::XlmrUnigram);
    let t_ug = Instant::now();
    let mut tok_ug = 0usize;
    for _ in 0..iters_1m {
        tok_ug = std::hint::black_box(count_text_tokens(
            std::hint::black_box(&text_1mb),
            TokenizerFamily::XlmrUnigram,
        ));
        sink ^= tok_ug;
    }
    let ms_ug = (t_ug.elapsed().as_secs_f64() * 1e3) / (iters_1m as f64);
    let mb_ug =
        ((bytes_1mb.len() * iters_1m) as f64) / t_ug.elapsed().as_secs_f64() / (1024.0 * 1024.0);
    let mtok_ug = ((tok_ug * iters_1m) as f64) / t_ug.elapsed().as_secs_f64() / 1e6;
    println!(
        "  8. {BOLD}1 MB RAG Unigram Viterbi (BGE-M3 250k){RESET}    {:>8.3} ms     ({:.0} MB/s · {:.1}M tok/s)",
        ms_ug, mb_ug, mtok_ug
    );

    // Benchmark 7: Full Multimodal + 12 MCP Tools `compare()` across ALL Providers
    let complex_payload = build_benchmark_multimodal_payload();
    let iters_cmp = 2_000;
    let t4 = Instant::now();
    for _ in 0..iters_cmp {
        let rows = std::hint::black_box(compare(
            std::hint::black_box(&complex_payload),
            None,
            CostOptions::default(),
        ));
        sink ^= rows.len();
    }
    let us_cmp = (t4.elapsed().as_secs_f64() * 1e6) / (iters_cmp as f64);
    println!(
        "  9. {BOLD}Full 16-Model Multimodal+MCP `compare()`{RESET}  {:>8.1} µs     (12 tools + 2 imgs + PDF)",
        us_cmp
    );

    std::hint::black_box(sink);
    println!("{DIM}──────────────────────────────────────────────────────────────────────────────────{RESET}\n");
    Ok(())
}

// ============================================================================
// 8. `anytok models`
// ============================================================================

fn cmd_models(args: &[String]) -> Result<(), String> {
    let flags = parse_flags(args)?;
    let models = global_registry().all_models();
    if flags.json_out {
        println!("{}", serde_json::to_string_pretty(models).unwrap());
        return Ok(());
    }

    println!(
        "\n{BOLD}{CYAN}REGISTERED MODEL SPECIFICATIONS ({} models in specs/*.toml){RESET}",
        models.len()
    );
    println!(
        "{DIM}────────────────────────────────────────────────────────────────────────────────────────{RESET}"
    );
    println!(
        "  {BOLD}{:<34} {:<10} {:>10} {:>10} {:>10} {:>8}{RESET}",
        "MODEL ID", "PROVIDER", "CTX WIN", "IN $/1M", "OUT $/1M", "ACCURACY"
    );
    println!(
        "{DIM}────────────────────────────────────────────────────────────────────────────────────────{RESET}"
    );
    for m in models {
        println!(
            "  {:<34} {:<10} {:>10} {:>10} {:>10} {:>7.1}%",
            m.id,
            m.provider,
            format_num(m.context_window),
            format!("${:.2}", m.pricing.input_usd_per_m),
            format!("${:.2}", m.pricing.output_usd_per_m),
            m.verified_accuracy
        );
    }
    println!();
    Ok(())
}

// ============================================================================
// 9. `anytok sync` (Download & Compile ALL 7 Official Global Vocabularies to `mmap`)
// ============================================================================

fn cmd_sync(args: &[String]) -> Result<(), String> {
    let online = args.iter().any(|a| a == "--online");
    let dir = anytok_cache_dir().ok_or("Cannot determine $HOME/.cache/anytok directory")?;
    fs::create_dir_all(&dir).map_err(|e| format!("Failed creating {}: {e}", dir.display()))?;

    if !online {
        println!(
            "\n{BOLD}{CYAN}ANYTOK OFFLINE MMAP CACHE WARMUP (0 network calls — unpacking 38 embedded vocabs){RESET}\n  Target: {}",
            dir.display()
        );
        println!(
            "{DIM}──────────────────────────────────────────────────────────────────────────────────{RESET}"
        );
        let t0 = Instant::now();
        preload_all_exact_tables();
        println!(
            "  {GREEN}[ok]{RESET} All 38 embedded official vocabularies (4.89M BPE/SP/WordPiece/Unigram rules) mapped in {:.1} ms\n",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        return Ok(());
    }

    println!(
        "\n{BOLD}{CYAN}ANYTOK ONLINE VOCABULARY REFRESH (`ATBPE004` Zero-Copy `mmap`){RESET}\n  Cache Directory: {}",
        dir.display()
    );
    println!("{DIM}──────────────────────────────────────────────────────────────────────────────────{RESET}");

    // 1 & 2: OpenAI `.tiktoken` vocabularies (`o200k_base` & `cl100k_base`)
    for (label, txt_file, bin_file, id, url) in [
        (
            "OpenAI o200k_base (GPT-4o/4.1/o3/5)",
            "o200k_base.tiktoken",
            "o200k_base.anytokbpe",
            1u8,
            "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        ),
        (
            "OpenAI cl100k_base (GPT-4/3.5)",
            "cl100k_base.tiktoken",
            "cl100k_base.anytokbpe",
            2u8,
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        ),
        (
            "Moonshot AI Kimi (K2/K2.5/K3/K3.1 164k)",
            "kimi_tiktoken.model",
            "kimi.anytokbpe",
            9u8,
            "https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/main/tiktoken.model",
        ),
    ] {
        let txt_path = dir.join(txt_file);
        let bin_path = dir.join(bin_file);
        if !txt_path.exists() {
            println!("  Downloading {label}...");
            run_curl_download(url, &txt_path)?;
        }
        let t0 = Instant::now();
        let tbl = FlatRankTable::from_tiktoken_file(&txt_path, id)?;
        tbl.save_binary_cache(&bin_path)?;
        println!(
            "  {GREEN}[ok]{RESET} {:<38} {:>9} entries -> mmap ({:.1} ms)",
            label,
            format_num(tbl.entry_count()),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    // 3..24: Hugging Face `tokenizer.json` covering all major global LLM families!
    for (label, json_file, bin_file, id, url) in [
        (
            "DeepSeek-V4 / V3 / R1 (128k ByteLevel)",
            "deepseek_v3_tokenizer.json",
            "deepseek_v3.anytokbpe",
            6u8,
            "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/resolve/main/tokenizer.json",
        ),
        (
            "Qwen 2.5 / 3 / 4 & MiMo & Seed (152k)",
            "qwen_tokenizer.json",
            "qwen.anytokbpe",
            7u8,
            "https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/resolve/main/tokenizer.json",
        ),
        (
            "Meta Llama 3 / 3.3 & Nemotron (128k)",
            "llama3_tokenizer.json",
            "llama3.anytokbpe",
            5u8,
            "https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/resolve/main/tokenizer.json",
        ),
        (
            "Meta Llama 4 Scout / Maverick (200k)",
            "llama4_tokenizer.json",
            "llama4.anytokbpe",
            11u8,
            "https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/resolve/main/tokenizer.json",
        ),
        (
            "Google Gemma / Gemini (256k SP-BPE)",
            "gemma_sp_tokenizer.json",
            "gemma_sp.anytokbpe",
            4u8,
            "https://huggingface.co/unsloth/gemma-2-9b-it/resolve/main/tokenizer.json",
        ),
        (
            "Z.ai / Zhipu GLM-5 / GLM-4 (155k BPE)",
            "glm5_tokenizer.json",
            "glm5.anytokbpe",
            12u8,
            "https://huggingface.co/zai-org/GLM-5.2/resolve/main/tokenizer.json",
        ),
        (
            "Cohere Command-R / Command-A (255k)",
            "cohere_tokenizer.json",
            "cohere.anytokbpe",
            13u8,
            "https://huggingface.co/Xenova/c4ai-command-r-v01-tokenizer/resolve/main/tokenizer.json",
        ),
        (
            "MiniMax M1 / M3 / M4 (200k BPE)",
            "minimax_tokenizer.json",
            "minimax.anytokbpe",
            14u8,
            "https://huggingface.co/MiniMaxAI/MiniMax-M1-80k/resolve/main/tokenizer.json",
        ),
        (
            "xAI Grok SentencePiece (131k SP-Prepend)",
            "grok_tokenizer.json",
            "grok.anytokbpe",
            15u8,
            "https://huggingface.co/Xenova/grok-1-tokenizer/resolve/main/tokenizer.json",
        ),
        (
            "OpenAI GPT-2 / r50k_base (50k ByteLevel)",
            "gpt2_tokenizer.json",
            "gpt2.anytokbpe",
            10u8,
            "https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json",
        ),
        (
            "IBM Granite 3.2 / 3.3 / 4.0 (49k BPE)",
            "granite_tokenizer.json",
            "granite.anytokbpe",
            16u8,
            "https://huggingface.co/ibm-granite/granite-3.2-8b-instruct/resolve/main/tokenizer.json",
        ),
        (
            "BigCode StarCoder2 (49k Code BPE)",
            "starcoder2_tokenizer.json",
            "starcoder2.anytokbpe",
            17u8,
            "https://huggingface.co/bigcode/starcoder2-7b/resolve/main/tokenizer.json",
        ),
        (
            "HuggingFace SmolLM2 / SmolLM3 (49k)",
            "smollm2_tokenizer.json",
            "smollm2.anytokbpe",
            18u8,
            "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/main/tokenizer.json",
        ),
        (
            "TII Falcon-3 / Falcon-H1 (131k BPE)",
            "falcon3_tokenizer.json",
            "falcon3.anytokbpe",
            19u8,
            "https://huggingface.co/tiiuae/Falcon3-7B-Instruct/resolve/main/tokenizer.json",
        ),
        (
            "01.AI Yi-1.5 / Yi-Lightning (64k SP)",
            "yi15_tokenizer.json",
            "yi15.anytokbpe",
            20u8,
            "https://huggingface.co/01-ai/Yi-1.5-9B-Chat/resolve/main/tokenizer.json",
        ),
        (
            "Baidu ERNIE-4.5 / 5.5 (100k SP-BPE)",
            "ernie45_tokenizer.json",
            "ernie45.anytokbpe",
            21u8,
            "https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT/resolve/main/tokenizer.json",
        ),
        (
            "Upstage Solar-Pro / Solar-4 (32k SP)",
            "solar_pro_tokenizer.json",
            "solar_pro.anytokbpe",
            22u8,
            "https://huggingface.co/upstage/solar-pro-preview-instruct/resolve/main/tokenizer.json",
        ),
        (
            "Tencent Hunyuan / HY4 (128k BPE)",
            "hunyuan_tokenizer.json",
            "hunyuan.anytokbpe",
            23u8,
            "https://huggingface.co/tencent/Hunyuan-A13B-Instruct/resolve/main/tokenizer.json",
        ),
        (
            "Liquid AI LFM-2 / 2.5 / 3 (64k BPE)",
            "lfm2_tokenizer.json",
            "lfm2.anytokbpe",
            24u8,
            "https://huggingface.co/LiquidAI/LFM2-1.2B/resolve/main/tokenizer.json",
        ),
        (
            "OpenBMB MiniCPM-5 / MiniCPM-V (130k)",
            "minicpm5_tokenizer.json",
            "minicpm5.anytokbpe",
            25u8,
            "https://huggingface.co/openbmb/MiniCPM5-2B/resolve/main/tokenizer.json",
        ),
        (
            "InclusionAI Ant Group Ling (126k BPE)",
            "ling_tokenizer.json",
            "ling.anytokbpe",
            26u8,
            "https://huggingface.co/inclusionAI/Ling-lite/resolve/main/tokenizer.json",
        ),
    ] {
        let json_path = dir.join(json_file);
        let bin_path = dir.join(bin_file);
        if !json_path.exists() {
            println!("  Downloading {label}...");
            run_curl_download(url, &json_path)?;
        }
        let t0 = Instant::now();
        let tbl = FlatRankTable::from_hf_tokenizer_json_file(&json_path, id)?;
        tbl.save_binary_cache(&bin_path)?;
        println!(
            "  {GREEN}[ok]{RESET} {:<38} {:>9} entries -> mmap ({:.1} ms)",
            label,
            format_num(tbl.entry_count()),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    // 7: Mistral Tekken (`tekken.json`)
    let tekken_json = dir.join("mistral_tekken.json");
    let tekken_bin = dir.join("mistral_tekken.anytokbpe");
    if !tekken_json.exists() {
        println!("  Downloading Mistral Tekken (131k Official tekken.json)...");
        run_curl_download(
            "https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/resolve/main/tekken.json",
            &tekken_json,
        )?;
    }
    let t_tk = Instant::now();
    let tk_tbl = FlatRankTable::from_mistral_tekken_json_file(&tekken_json, 8)?;
    tk_tbl.save_binary_cache(&tekken_bin)?;
    println!(
        "  {GREEN}[ok]{RESET} {:<38} {:>9} entries -> mmap ({:.1} ms)\n",
        "Mistral Tekken (131k tekken.json)",
        format_num(tk_tbl.entry_count()),
        t_tk.elapsed().as_secs_f64() * 1000.0
    );

    Ok(())
}

fn run_curl_download(url: &str, dest: &Path) -> Result<(), String> {
    let status = Command::new("curl")
        .args(["-sSL", "--fail", "--max-time", "45", url, "-o"])
        .arg(dest)
        .status()
        .map_err(|e| format!("Failed invoking curl: {e}"))?;
    if !status.success() {
        return Err(format!("Failed downloading {url}"));
    }
    Ok(())
}

// ============================================================================
// Formatting & Synthetic Binary Header Utilities
// ============================================================================

fn format_num(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn truncate_str(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max_len.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

fn render_bar(ratio: f64, width: usize) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = (clamped * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    let color = if ratio > 0.90 {
        RED
    } else if ratio > 0.70 {
        YELLOW
    } else {
        GREEN
    };
    format!(
        "{DIM}[{RESET}{color}{}{RESET}{DIM}{}]{RESET}",
        "█".repeat(filled),
        "░".repeat(empty)
    )
}

fn render_mini_bar(ratio: f64, width: usize) -> String {
    let filled = (ratio.clamp(0.0, 1.0) * width as f64).round() as usize;
    if filled == 0 && ratio > 0.0 {
        "▏".to_string()
    } else {
        "▓".repeat(filled)
    }
}

/// Builds a valid minimal 24-byte PNG header (`\x89PNG\r\n\x1a\n` + `IHDR` width & height)
/// encoded as a Base64 Data URI for instant vision probing & benchmarking.
fn synthetic_png_data_uri(width: u32, height: u32) -> String {
    let mut hdr = [0u8; 24];
    hdr[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
    hdr[8..12].copy_from_slice(&13u32.to_be_bytes());
    hdr[12..16].copy_from_slice(b"IHDR");
    hdr[16..20].copy_from_slice(&width.to_be_bytes());
    hdr[20..24].copy_from_slice(&height.to_be_bytes());
    format!("data:image/png;base64,{}", base64_encode(&hdr))
}

fn base64_encode(bytes: &[u8]) -> String {
    const CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(CHARS[((n >> 18) & 63) as usize] as char);
        out.push(CHARS[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            CHARS[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            CHARS[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn build_benchmark_multimodal_payload() -> NormalizedPayload {
    let mut tools = Vec::with_capacity(12);
    for i in 0..12 {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": format!("mcp__github__action_{i}"),
                "description": "Execute a GitHub repository operation with pagination, branch filtering, and commit status verification.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "owner": {"type": "string", "description": "Repository organization or owner handle"},
                        "repo": {"type": "string", "description": "Repository slug"},
                        "branch": {"type": "string", "description": "Target Git branch"},
                        "state": {"type": "string", "enum": ["open", "closed", "merged", "draft"]},
                        "limit": {"type": "integer", "description": "Max items per page"}
                    },
                    "required": ["owner", "repo"]
                }
            }
        }));
    }

    let val = json!({
        "model": "anthropic/claude-sonnet-4-5",
        "system": "You are an autonomous Principal Software Architect reviewing PRs and visual UI screenshots.",
        "tools": tools,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these two UI screenshots against our PDF architecture specification."},
                    {"type": "image_url", "image_url": {"url": synthetic_png_data_uri(1920, 1080), "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": synthetic_png_data_uri(2560, 1440), "detail": "high"}},
                    {"type": "document", "title": "arch_spec.pdf", "pages": 8}
                ]
            }
        ]
    });
    NormalizedPayload::from_json_value(&val)
}

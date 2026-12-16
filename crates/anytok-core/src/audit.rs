//! Repository Coding-Agent & MCP Turn-0 Context Auditor (`CLAUDE.md`, `AGENTS.md`, `SKILL.md`, `mcp.json`).

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::bpe::{TokenizerFamily, count_text_tokens};
use crate::specs::{CostOptions, global_registry};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditFileEntry {
    pub path: String,
    pub kind: String,
    pub tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub directory: String,
    pub model: String,
    pub total_idle_tokens: usize,
    pub context_window: usize,
    pub idle_context_pct: f64,
    pub cost_per_turn_usd: f64,
    pub files: Vec<AuditFileEntry>,
}

pub fn audit_directory(root: &Path, model: Option<&str>) -> Result<AuditReport, String> {
    if !root.exists() {
        return Err(format!("Directory '{}' does not exist", root.display()));
    }
    let model_id = model.unwrap_or("anthropic/claude-sonnet-4-5");
    let spec = global_registry()
        .resolve(model_id)
        .ok_or_else(|| format!("Unknown model '{model_id}'"))?;

    let mut discovered: Vec<AuditFileEntry> = Vec::new();
    scan_agent_files(root, root, 0, spec.tokenizer, &mut discovered);
    discovered.sort_unstable_by(|a, b| b.tokens.cmp(&a.tokens));

    let total_idle_tokens: usize = discovered.iter().map(|x| x.tokens).sum();
    let idle_ratio = total_idle_tokens as f64 / spec.context_window.max(1) as f64;
    let cost = spec.estimate_cost(total_idle_tokens, CostOptions::default());

    Ok(AuditReport {
        directory: root.display().to_string(),
        model: spec.id.clone(),
        total_idle_tokens,
        context_window: spec.context_window,
        idle_context_pct: idle_ratio * 100.0,
        cost_per_turn_usd: cost.total_cost_usd,
        files: discovered,
    })
}

fn scan_agent_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    fam: TokenizerFamily,
    out: &mut Vec<AuditFileEntry>,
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
        if matches!(
            name,
            "target" | "node_modules" | ".git" | "dist" | "__pycache__" | ".venv" | "venv"
        ) {
            continue;
        }
        if path.is_dir() {
            scan_agent_files(root, &path, depth + 1, fam, out);
            continue;
        }

        let kind = match name {
            "CLAUDE.md" | "AGENTS.md" | "GEMINI.md" | ".cursorrules"
            | "copilot-instructions.md" => Some("agent-rules"),
            "SKILL.md" => Some("skill"),
            "mcp.json" | ".mcp.json" | "claude_desktop_config.json" => Some("mcp-config"),
            _ if name.ends_with(".mdc") => Some("cursor-rule"),
            _ => None,
        };

        if let Some(k) = kind
            && let Ok(text) = fs::read_to_string(&path)
        {
            let tokens = count_text_tokens(&text, fam);
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            out.push(AuditFileEntry {
                path: rel,
                kind: k.to_string(),
                tokens,
            });
        }
    }
}

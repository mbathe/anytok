//! Declarative Model Registry (`specs/*.toml`) & Multi-Tier Cost Calculator.

use std::path::Path;
use std::sync::OnceLock;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::bpe::TokenizerFamily;
use crate::multimodal::VisionSpec;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatOverheadSpec {
    pub base_tokens: usize,
    pub per_message_tokens: usize,
    pub per_name_tokens: usize,
    pub tool_call_tokens: usize,
    pub tool_result_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolsOverheadSpec {
    pub activation_tokens: usize,
    pub per_tool_tokens: usize,
    pub per_property_tokens: usize,
    pub enum_item_tokens: usize,
    pub structured_output_base_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaOverheadSpec {
    pub pdf_tokens_per_page: usize,
    pub audio_tokens_per_sec: f64,
    pub video_tokens_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PricingSpec {
    pub input_usd_per_m: f64,
    pub output_usd_per_m: f64,
    pub cache_read_usd_per_m: f64,
    pub cache_write_usd_per_m: f64,
    #[serde(default)]
    pub batch_discount: f64,
    #[serde(default)]
    pub tier2_threshold_tokens: Option<usize>,
    #[serde(default)]
    pub tier2_input_usd_per_m: Option<f64>,
    #[serde(default)]
    pub tier2_output_usd_per_m: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub provider: String,
    pub tokenizer: TokenizerFamily,
    pub context_window: usize,
    pub max_output_tokens: usize,
    #[serde(default = "default_accuracy")]
    pub verified_accuracy: f64,
    pub chat_overhead: ChatOverheadSpec,
    pub tools_overhead: ToolsOverheadSpec,
    pub vision: VisionSpec,
    pub media: MediaOverheadSpec,
    pub pricing: PricingSpec,
}

fn default_accuracy() -> f64 {
    99.0
}

#[derive(Debug, Deserialize)]
struct SpecFile {
    models: Vec<ModelSpec>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CostOptions {
    pub cached_input_tokens: usize,
    pub cache_write_tokens: usize,
    pub expected_output_tokens: usize,
    pub reasoning_budget_tokens: usize,
    pub batch_mode: bool,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CostEstimate {
    pub input_cost_usd: f64,
    pub cached_read_cost_usd: f64,
    pub cache_write_cost_usd: f64,
    pub output_cost_usd: f64,
    pub total_cost_usd: f64,
    pub uncached_baseline_usd: f64,
    pub cache_savings_usd: f64,
    pub tier2_triggered: bool,
}

impl ModelSpec {
    pub fn estimate_cost(&self, total_input_tokens: usize, opts: CostOptions) -> CostEstimate {
        let p = &self.pricing;
        let tier2_triggered = p
            .tier2_threshold_tokens
            .is_some_and(|thresh| total_input_tokens > thresh);

        let eff_in_rate = if tier2_triggered {
            p.tier2_input_usd_per_m.unwrap_or(p.input_usd_per_m)
        } else {
            p.input_usd_per_m
        };
        let eff_out_rate = if tier2_triggered {
            p.tier2_output_usd_per_m.unwrap_or(p.output_usd_per_m)
        } else {
            p.output_usd_per_m
        };

        let batch_mult = if opts.batch_mode {
            (1.0 - p.batch_discount).clamp(0.1, 1.0)
        } else {
            1.0
        };

        let cached_read = opts.cached_input_tokens.min(total_input_tokens);
        let cache_write = opts
            .cache_write_tokens
            .min(total_input_tokens.saturating_sub(cached_read));
        let fresh_input = total_input_tokens.saturating_sub(cached_read + cache_write);

        let input_cost_usd = (fresh_input as f64 / 1_000_000.0) * eff_in_rate * batch_mult;
        let cached_read_cost_usd = (cached_read as f64 / 1_000_000.0) * p.cache_read_usd_per_m;
        let cache_write_cost_usd = (cache_write as f64 / 1_000_000.0) * p.cache_write_usd_per_m;

        let total_out = opts.expected_output_tokens + opts.reasoning_budget_tokens;
        let output_cost_usd = (total_out as f64 / 1_000_000.0) * eff_out_rate * batch_mult;

        let total_cost_usd =
            input_cost_usd + cached_read_cost_usd + cache_write_cost_usd + output_cost_usd;
        let uncached_baseline_usd =
            ((total_input_tokens as f64 / 1_000_000.0) * eff_in_rate * batch_mult)
                + output_cost_usd;
        let cache_savings_usd = (uncached_baseline_usd - total_cost_usd).max(0.0);

        CostEstimate {
            input_cost_usd,
            cached_read_cost_usd,
            cache_write_cost_usd,
            output_cost_usd,
            total_cost_usd,
            uncached_baseline_usd,
            cache_savings_usd,
            tier2_triggered,
        }
    }
}

pub struct ModelRegistry {
    models: Vec<ModelSpec>,
    lookup: FxHashMap<String, usize>,
}

impl ModelRegistry {
    pub fn embedded() -> Self {
        let mut reg = Self {
            models: Vec::with_capacity(512),
            lookup: FxHashMap::default(),
        };

        for raw_toml in [
            include_str!("../../../specs/openai.toml"),
            include_str!("../../../specs/anthropic.toml"),
            include_str!("../../../specs/google.toml"),
            include_str!("../../../specs/open_weights.toml"),
            include_str!("../../../specs/catalog_50_families.toml"),
        ] {
            reg.load_toml_str(raw_toml)
                .expect("Embedded model TOML specification must be valid");
        }
        reg
    }

    pub fn load_toml_str(&mut self, raw_toml: &str) -> Result<usize, String> {
        let parsed: SpecFile =
            toml::from_str(raw_toml).map_err(|e| format!("TOML spec parse error: {e}"))?;
        let count = parsed.models.len();
        for spec in parsed.models {
            self.register(spec);
        }
        Ok(count)
    }

    pub fn load_toml_file(&mut self, path: &Path) -> Result<usize, String> {
        let s = std::fs::read_to_string(path)
            .map_err(|e| format!("Cannot read spec file {}: {e}", path.display()))?;
        self.load_toml_str(&s)
    }

    pub fn register(&mut self, spec: ModelSpec) {
        let key = spec.id.to_ascii_lowercase();
        let idx = if let Some(&existing) = self.lookup.get(&key)
            && self.models[existing].id.eq_ignore_ascii_case(&spec.id)
        {
            self.models[existing] = spec.clone();
            existing
        } else {
            let i = self.models.len();
            self.models.push(spec.clone());
            i
        };

        // Primary ID always wins in `lookup`
        self.lookup.insert(key, idx);
        if let Some((_, short)) = spec.id.split_once('/') {
            self.lookup
                .entry(short.to_ascii_lowercase())
                .or_insert(idx);
        }
        for alias in &spec.aliases {
            self.lookup
                .entry(alias.to_ascii_lowercase())
                .or_insert(idx);
        }
    }

    /// O(1) lookup with exact tag support (`:batch`, `:free`, `:tee`), multi-gateway prefix
    /// normalization (`openrouter/`, `ollama/`, `groq/`, `bedrock/`, `vertex_ai/`, `together_ai/`),
    /// and smart prefix fallback for dated slugs (e.g. `openai/gpt-4o-2026-01-01`).
    pub fn resolve(&self, model_name: &str) -> Option<&ModelSpec> {
        let norm = model_name.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return None;
        }

        // 1. Exact primary ID or alias hit (preserves `:batch`, `:free`, `:tee`, and `openrouter/*`)
        if let Some(&idx) = self.lookup.get(&norm) {
            return Some(&self.models[idx]);
        }

        // 2. Strip common multi-gateway routing prefixes if present
        let stripped_gw = [
            "openrouter/",
            "ollama_chat/",
            "ollama/",
            "groq/",
            "together_ai/",
            "fireworks_ai/accounts/fireworks/models/",
            "fireworks_ai/",
            "bedrock/",
            "vertex_ai/",
            "azure/",
        ]
        .into_iter()
        .find_map(|pfx| norm.strip_prefix(pfx))
        .unwrap_or(norm.as_str());

        if let Some(&idx) = self.lookup.get(stripped_gw) {
            return Some(&self.models[idx]);
        }

        // 3. Strip OpenRouter routing suffixes (`:free`, `:extended`, `:online`, `:nitro`, `:floor`, `:batch`, `:tee`)
        let clean = stripped_gw
            .split_once(':')
            .map_or(stripped_gw, |(base, _)| base);

        if let Some(&idx) = self.lookup.get(clean) {
            return Some(&self.models[idx]);
        }

        // 4. Strip leading `~` dynamic OpenRouter alias prefix if present
        let no_tilde = clean.trim_start_matches('~');
        if no_tilde != clean
            && let Some(&idx) = self.lookup.get(no_tilde)
        {
            return Some(&self.models[idx]);
        }

        // 5. Prefix match fallback (longest matching registered ID or alias)
        self.lookup
            .iter()
            .filter(|(k, _)| no_tilde.starts_with(k.as_str()))
            .max_by_key(|(k, _)| k.len())
            .map(|(_, &idx)| &self.models[idx])
    }

    pub fn all_models(&self) -> &[ModelSpec] {
        &self.models
    }
}

static GLOBAL_REGISTRY: OnceLock<ModelRegistry> = OnceLock::new();

pub fn global_registry() -> &'static ModelRegistry {
    GLOBAL_REGISTRY.get_or_init(ModelRegistry::embedded)
}

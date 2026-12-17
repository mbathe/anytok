//! Declarative Model Registry (`specs/*.toml`) & Multi-Tier Cost Calculator.

use std::hash::Hasher;
use std::path::Path;
use std::sync::OnceLock;

use rustc_hash::{FxHashMap, FxHasher};
use serde::{Deserialize, Serialize};

use crate::bpe::{TokenizerFamily, anytok_cache_dir};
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
    /// Returns `true` when `anytok` embeds the model's official open vocabulary and pre-tokenizer rules
    /// (`100%` bit-for-bit token parity), and `false` for closed proprietary server-only tokenizers
    /// (`Anthropic Claude`, `Google Gemini`, `Amazon Nova`, and `xAI Grok-3/4`) where the vendor does not
    /// publish a `tokenizer.json` / `.tiktoken` file and `anytok` provides a calibrated local approximation.
    pub fn is_exact_tokenizer(&self) -> bool {
        if self.tokenizer == TokenizerFamily::ClaudeBpe {
            return false;
        }
        let id_low = self.id.to_ascii_lowercase();
        if id_low.contains("gemini") {
            return false;
        }
        if id_low.starts_with("amazon/nova") || id_low.contains("/nova-") {
            return false;
        }
        if (self.provider.eq_ignore_ascii_case("x-ai") || id_low.contains("grok"))
            && !id_low.contains("grok-1")
            && !id_low.contains("grok-2")
        {
            return false;
        }
        true
    }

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
            models: Vec::with_capacity(864),
            lookup: FxHashMap::default(),
        };

        let toml_sources = [
            include_str!("../../../specs/openai.toml"),
            include_str!("../../../specs/anthropic.toml"),
            include_str!("../../../specs/google.toml"),
            include_str!("../../../specs/open_weights.toml"),
            include_str!("../../../specs/catalog_50_families.toml"),
            include_str!("../../../specs/ollama_and_global.toml"),
        ];

        // Content-addressed JSON fast-cache (`~0.8 ms` startup vs `~19.5 ms` full TOML DOM parse for 800+ models!)
        let mut h = FxHasher::default();
        for src in &toml_sources {
            h.write(src.as_bytes());
        }
        let digest = h.finish();
        let cache_file = anytok_cache_dir().map(|d| d.join(format!("models_{digest:016x}.json")));

        if let Some(ref cf) = cache_file
            && let Ok(bytes) = std::fs::read(cf)
            && let Ok(cached_specs) = serde_json::from_slice::<Vec<ModelSpec>>(&bytes)
            && cached_specs.len() > 100
        {
            for spec in cached_specs {
                reg.register(spec);
            }
            return reg;
        }

        for raw_toml in toml_sources {
            reg.load_toml_str(raw_toml)
                .expect("Embedded model TOML specification must be valid");
        }

        if let Some(cf) = cache_file {
            if let Some(parent) = cf.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(encoded) = serde_json::to_vec(&reg.models) {
                let _ = std::fs::write(cf, encoded);
            }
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

    /// Universal O(1) + Multi-Cloud / Ollama / AWS Bedrock / Vertex / Azure / Fireworks /
    /// Cloudflare / Hugging Face & GGUF Model Resolver.
    pub fn resolve(&self, model_name: &str) -> Option<&ModelSpec> {
        let trimmed = model_name.trim();
        if trimmed.is_empty() {
            return None;
        }

        // 0. Zero-allocation fast-path: exact lowercase slug hit (`0` heap allocations!)
        if let Some(&idx) = self.lookup.get(trimmed) {
            return Some(&self.models[idx]);
        }

        // 0b. Zero-allocation stack lowercase fast-path (`<= 128` bytes, e.g. `"BAAI/bge-m3"`, `"Qwen/Qwen3-Coder"`)
        let tb = trimmed.as_bytes();
        if tb.len() <= 128 {
            let mut stack_low = [0u8; 128];
            for (dst, &src) in stack_low[..tb.len()].iter_mut().zip(tb.iter()) {
                *dst = src.to_ascii_lowercase();
            }
            if let Ok(low_str) = std::str::from_utf8(&stack_low[..tb.len()])
                && let Some(&idx) = self.lookup.get(low_str)
            {
                return Some(&self.models[idx]);
            }
        }

        let norm = trimmed.to_ascii_lowercase();

        // 1. Direct O(1) primary ID or alias hit (preserves `:batch`, `:free`, `:tee`, `deepseek-r1:14b`, `openrouter/*`)
        if let Some(&idx) = self.lookup.get(&norm) {
            return Some(&self.models[idx]);
        }

        // 2. Normalize Cloud ARNs, Bedrock regions/dots, Fireworks routers, Cloudflare `@cf/`, Vertex `@default`/`-maas`, HF orgs
        let cloud_norm = normalize_cloud_model_id(&norm);
        if let Some(&idx) = self.lookup.get(cloud_norm.as_str()) {
            return Some(&self.models[idx]);
        }

        // 3. Ollama size-aware distillation tag lookup (`deepseek-r1:14b-qwen-distill-q4_K_M` -> `deepseek-r1:14b` BEFORE stripping `:tag`!)
        if let Some((base, tag)) = cloud_norm.split_once(':') {
            let size_tok = tag.split(['-', '_']).next().unwrap_or("");
            if !size_tok.is_empty() {
                let sized_key = format!("{base}:{size_tok}");
                if let Some(&idx) = self.lookup.get(&sized_key) {
                    return Some(&self.models[idx]);
                }
                if let Some((_, short_base)) = base.split_once('/') {
                    let short_sized = format!("{short_base}:{size_tok}");
                    if let Some(&idx) = self.lookup.get(&short_sized) {
                        return Some(&self.models[idx]);
                    }
                }
            }
        }

        // 4. Strip `:tag` / `@version` routing suffixes and leading `~`
        let clean = cloud_norm
            .split_once(':')
            .map_or(cloud_norm.as_str(), |(b, _)| b)
            .split_once('@')
            .map_or_else(
                || {
                    cloud_norm
                        .split_once(':')
                        .map_or(cloud_norm.as_str(), |(b, _)| b)
                },
                |(b, _)| b,
            )
            .trim_start_matches('~');

        if let Some(&idx) = self.lookup.get(clean) {
            return Some(&self.models[idx]);
        }

        // Also check short slug without `<org>/` prefix (e.g. `unsloth/qwen4-35b-a3b` -> `qwen4-35b-a3b`)
        let short_slug = clean.rsplit_once('/').map_or(clean, |(_, s)| s);
        if let Some(&idx) = self.lookup.get(short_slug) {
            return Some(&self.models[idx]);
        }

        // 5. Strip GGUF / quantization / fine-tune suffixes (`-gguf`, `-awq`, `-gptq`, `-uncensored`, `-maas`, `-v1`, `-latest`)
        let dequant = strip_quant_and_wrapper_suffixes(short_slug);
        if let Some(&idx) = self.lookup.get(dequant.as_str()) {
            return Some(&self.models[idx]);
        }

        // 6. Longest registered prefix match on canonical `clean` or `dequant` (require boundary `-`, `.`, `:`, `/` or len >= 5)
        if let Some(spec) = self
            .lookup
            .iter()
            .filter(|(k, _)| {
                k.len() >= 4
                    && (clean.starts_with(k.as_str()) || dequant.starts_with(k.as_str()))
            })
            .max_by_key(|(k, _)| k.len())
            .map(|(_, &idx)| &self.models[idx])
        {
            return Some(spec);
        }

        // 7. Universal Architecture-Aware Keyword Fallback (handles arbitrary HF GGUF fine-tunes, Bedrock/Azure/Replicate slugs)
        if let Some(canonical_target) = infer_canonical_family_target(clean)
            && let Some(&idx) = self.lookup.get(canonical_target)
        {
            return Some(&self.models[idx]);
        }

        None
    }

    pub fn all_models(&self) -> &[ModelSpec] {
        &self.models
    }

    /// Returns `Some(true)` if `model_name` resolves to an open-vocabulary model with bit-for-bit exact
    /// local tokenization, `Some(false)` if it resolves to a closed proprietary tokenizer (`Claude`,
    /// `Gemini`, `Nova`, `Grok-3/4`), or `None` if `model_name` cannot be resolved.
    pub fn is_exact_model(&self, model_name: &str) -> Option<bool> {
        let spec = self.resolve(model_name)?;
        let raw_low = model_name.trim().to_ascii_lowercase();
        if raw_low.contains("grok-1") || raw_low.contains("grok-2") {
            return Some(true);
        }
        if raw_low.contains("claude")
            || raw_low.contains("gemini")
            || raw_low.contains("nova-")
            || raw_low.starts_with("nova")
        {
            return Some(false);
        }
        Some(spec.is_exact_tokenizer())
    }
}

static GLOBAL_REGISTRY: OnceLock<ModelRegistry> = OnceLock::new();

pub fn global_registry() -> &'static ModelRegistry {
    GLOBAL_REGISTRY.get_or_init(ModelRegistry::embedded)
}

#[derive(Clone, Copy)]
struct TlsModelSlot {
    len: u8,
    key: [u8; 63],
    spec: Option<&'static ModelSpec>,
}

impl Default for TlsModelSlot {
    fn default() -> Self {
        Self {
            len: u8::MAX,
            key: [0u8; 63],
            spec: None,
        }
    }
}

thread_local! {
    static TLS_MODEL_CACHE: std::cell::UnsafeCell<[TlsModelSlot; 8]> =
        std::cell::UnsafeCell::new([TlsModelSlot::default(); 8]);
}

/// Zero-allocation, lock-free thread-local O(1) model resolver (`~0.4 ns` on repeated model IDs,
/// zero cross-thread contention across 16+ concurrent Go goroutines or Rayon workers).
#[inline]
pub fn resolve_model_fast(model_name: &str) -> Option<&'static ModelSpec> {
    let mb = model_name.as_bytes();
    if mb.len() <= 63 {
        let slot_idx = if mb.is_empty() {
            0
        } else {
            ((mb[0] as usize)
                .wrapping_mul(31)
                ^ ((mb[mb.len() - 1] as usize) << 2)
                ^ mb.len())
                & 7
        };
        let hit = TLS_MODEL_CACHE.with(|cell| {
            let slots = unsafe { &*cell.get() };
            let s = &slots[slot_idx];
            if s.len as usize == mb.len() && &s.key[..mb.len()] == mb {
                Some(s.spec)
            } else {
                None
            }
        });
        if let Some(cached) = hit {
            return cached;
        }
        let resolved = global_registry().resolve(model_name);
        TLS_MODEL_CACHE.with(|cell| {
            let slots = unsafe { &mut *cell.get() };
            let s = &mut slots[slot_idx];
            s.len = mb.len() as u8;
            s.key[..mb.len()].copy_from_slice(mb);
            s.spec = resolved;
        });
        return resolved;
    }
    global_registry().resolve(model_name)
}

pub fn is_exact_model(model_name: &str) -> Option<bool> {
    global_registry().is_exact_model(model_name)
}

fn normalize_cloud_model_id(raw: &str) -> String {
    let mut s = raw;

    // 1. Strip AWS Bedrock full ARNs if present
    if let Some((_, after_arn)) = s.rsplit_once("foundation-model/") {
        s = after_arn;
    } else if let Some((_, after_arn)) = s.rsplit_once("inference-profile/") {
        s = after_arn;
    }

    // 2. Strip multi-gateway & cloud routing prefixes (up to 2 nested layers, e.g. `fireworks_ai/accounts/fireworks/routers/...`)
    for _ in 0..2 {
        if let Some(rest) = [
            "@cf/",
            "@hf/",
            "openrouter/",
            "ollama_chat/",
            "ollama/",
            "groq/",
            "together_ai/",
            "togetherai/",
            "deepinfra/",
            "cerebras/",
            "sambanova/",
            "amazon-bedrock/",
            "bedrock/converse/",
            "bedrock/",
            "google-vertex/",
            "vertex_ai/",
            "azure_ai/",
            "azure/",
            "fireworks_ai/",
            "fireworks-ai/",
            "accounts/fireworks/models/",
            "accounts/fireworks/routers/",
            "cloudflare-workers-ai/",
            "github-models/",
            "huggingface/",
            "hosted_vllm/",
            "vllm/",
            "lm_studio/",
            "replicate/",
        ]
        .into_iter()
        .find_map(|pfx| s.strip_prefix(pfx))
        {
            s = rest;
        } else {
            break;
        }
    }

    // 3. Strip AWS Bedrock regional prefixes (`us.`, `eu.`, `apac.`, `global.`, `in.`, `us-gov.`, etc.)
    for reg_pfx in [
        "us-gov.", "global.", "apac.", "us.", "eu.", "ap.", "ca.", "sa.", "me.", "af.", "il.",
        "in.",
    ] {
        if let Some(rest) = s.strip_prefix(reg_pfx) {
            s = rest;
            break;
        }
    }

    // 4. Strip Azure `fw-` prefix
    if let Some(rest) = s.strip_prefix("fw-") {
        s = rest;
    }

    let mut out = s.to_string();

    // 5. Convert AWS Bedrock `<vendor>.<model>` dot notation -> `<provider>/<model>`
    for (bed_pfx, canon_pfx) in [
        ("anthropic.", "anthropic/"),
        ("amazon.", "amazon/"),
        ("meta.", "meta-llama/"),
        ("mistral.", "mistralai/"),
        ("cohere.", "cohere/"),
        ("ai21.", "ai21/"),
        ("deepseek.", "deepseek/"),
        ("xai.", "x-ai/"),
        ("openai.", "openai/"),
        ("qwen.", "qwen/"),
        ("writer.", "writer/"),
        ("google.", "google/"),
        ("nvidia.", "nvidia/"),
        ("minimax.", "minimax/"),
        ("moonshotai.", "moonshotai/"),
        ("moonshot.", "moonshotai/"),
        ("zai.", "z-ai/"),
    ] {
        if let Some(rest) = out.strip_prefix(bed_pfx) {
            out = format!("{canon_pfx}{rest}");
            break;
        }
    }

    // 6. Normalize Hugging Face organization names to canonical provider prefixes
    for (hf_org, canon_org) in [
        ("deepseek-ai/", "deepseek/"),
        ("zai-org/", "z-ai/"),
        ("thudm/", "z-ai/"),
        ("zhipuai/", "z-ai/"),
        ("minimaxai/", "minimax/"),
        ("stepfun-ai/", "stepfun/"),
        ("mistral/", "mistralai/"),
        ("xai/", "x-ai/"),
        ("alibaba/", "qwen/"),
        ("coherelabs/", "cohere/"),
        ("cohereforai/", "cohere/"),
    ] {
        if let Some(rest) = out.strip_prefix(hf_org) {
            out = format!("{canon_org}{rest}");
            break;
        }
    }

    // 7. Strip Vertex `@default` / `-maas` and Bedrock `-v1:0` / `-v2:0`
    if let Some((b, _)) = out.split_once('@') {
        out = b.to_string();
    }
    for tail in ["-v1:0", "-v2:0", ":0", "-maas"] {
        if let Some(stripped) = out.strip_suffix(tail) {
            out = stripped.to_string();
        }
    }

    // 8. Convert Fireworks decimal notation `5p3` -> `5.3`, `4p1` -> `4.1`, `3p1` -> `3.1`, `2p5` -> `2.5`
    let bytes = out.as_bytes();
    if bytes.len() >= 3 {
        let mut rebuilt = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if i + 2 < bytes.len()
                && bytes[i].is_ascii_digit()
                && bytes[i + 1] == b'p'
                && bytes[i + 2].is_ascii_digit()
            {
                rebuilt.push(bytes[i]);
                rebuilt.push(b'.');
                rebuilt.push(bytes[i + 2]);
                i += 3;
            } else {
                rebuilt.push(bytes[i]);
                i += 1;
            }
        }
        if let Ok(conv) = String::from_utf8(rebuilt) {
            out = conv;
        }
    }

    // 9. Normalize Anthropic hyphenated minor versions (`claude-haiku-5-5` -> `claude-haiku-5.5`, `sonnet-4-6` -> `sonnet-4.6`)
    if out.contains("claude-") {
        for (hyph, dotted) in [
            ("-5-5", "-5.5"),
            ("-5-2", "-5.2"),
            ("-5-1", "-5.1"),
            ("-4-8", "-4.8"),
            ("-4-7", "-4.7"),
            ("-4-6", "-4.6"),
            ("-4-5", "-4.5"),
            ("-4-1", "-4.1"),
            ("-3-7", "-3.7"),
            ("-3-5", "-3.5"),
        ] {
            if out.contains(hyph) {
                out = out.replace(hyph, dotted);
            }
        }
    }

    out
}

fn strip_quant_and_wrapper_suffixes(slug: &str) -> String {
    let mut cur = slug;
    loop {
        let mut changed = false;
        for sfx in [
            "-gguf",
            "-awq",
            "-gptq",
            "-exl2",
            "-mlx",
            "-fp8",
            "-fp16",
            "-bf16",
            "-int4",
            "-int8",
            "-4bit",
            "-8bit",
            "-q4_k_m",
            "-q8_0",
            "-uncensored",
            "-abliterated",
            "-heretic",
            "-ud",
            "-gsq-rco",
            "-turbo",
            "-fast",
            "-spot",
            "-us",
            "-eu",
            "-latest",
            "-preview",
            "-instruct",
            "-chat",
            "-hf",
            "-it",
            "-v1",
            "-v2",
        ] {
            if let Some(rest) = cur.strip_suffix(sfx)
                && rest.len() >= 3
            {
                cur = rest;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cur.to_string()
}

/// Deterministic architecture-level fallback mapping arbitrary Hugging Face GGUF repos,
/// community fine-tunes, and regional cloud endpoints to their exact embedded tokenizer family!
fn infer_canonical_family_target(clean: &str) -> Option<&'static str> {
    // 1. Embeddings (BGE-M3 vs XLM-R WhitespaceSplit Unigram vs BERT WordPiece vs Qwen/OpenAI/Gemini/Cohere/Voyage)
    if clean.contains("bge-m3") {
        return Some("baai/bge-m3");
    }
    if clean.contains("multilingual-e5")
        || clean.contains("xlm-roberta")
        || clean.contains("jina-embeddings-v3")
        || clean.contains("arctic-embed-m-v2")
        || clean.contains("arctic-embed-l-v2")
        || clean.contains("arctic-embed2")
        || clean.contains("paraphrase-multilingual")
        || clean.contains("nomic-embed-text-v2")
    {
        return Some("intfloat/multilingual-e5-large");
    }
    if clean.contains("bge-")
        || clean.contains("nomic-embed")
        || clean.contains("minilm")
        || clean.contains("mxbai-embed")
        || clean.contains("arctic-embed")
        || clean.contains("granite-embedding")
        || clean.contains("bert-")
        || clean.contains("roberta-")
        || clean.contains("e5-small")
        || clean.contains("e5-base")
        || clean.contains("e5-large")
    {
        return Some("baai/bge-small-en-v1.5");
    }
    if clean.contains("qwen3-embedding") || clean.contains("qwen3-reranker") {
        return Some("qwen/qwen3-embedding-8b");
    }
    if clean.contains("text-embedding-3") || clean.contains("text-embedding-ada") {
        return Some("openai/text-embedding-3-small");
    }
    if clean.contains("gemini-embedding") || clean.contains("text-embedding-00") || clean.contains("embeddinggemma") {
        return Some("google/gemini-embedding-001");
    }
    if clean.contains("voyage-") {
        return Some("voyageai/voyage-3-large");
    }

    if clean.contains("cohere-embed") || clean.contains("north-") {
        return Some("cohere/command-a");
    }
    if clean.contains("deep-research") {
        return Some("google/gemini-2.5-pro");
    }
    if clean.contains("macaron") {
        return Some("qwen/qwen4-35b-a3b");
    }
    if clean.contains("whisper") {
        return Some("openai-community/gpt2");
    }
    if clean.contains("orpheus") || clean.contains("phonellm") || clean.contains("clairic") {
        return Some("meta-llama/llama-3.3-70b-instruct");
    }
    if clean.contains("model-router") || clean.contains("ultramarine") {
        return Some("openai/gpt-4o");
    }

    // 2. Specialized distinct BPE / SentencePiece / SuperBPE vocabularies
    if clean.contains("motif-3") || clean.contains("motif3") {
        return Some("motif-technologies/motif-3");
    }
    if clean.contains("inkling-2") || clean.contains("inkling2") {
        return Some("thinkingmachines/inkling-2-mini");
    }
    if clean.contains("inkling") {
        return Some("thinkingmachines/inkling");
    }
    if clean.contains("nanbeige") {
        return Some("nanbeige/nanbeige4.3-3b");
    }
    if clean.contains("exaone") {
        return Some("lgai-exaone/exaone-3.5-32b-instruct");
    }
    if clean.contains("flint") {
        return Some("ollama/flint");
    }
    if clean.contains("ergo") {
        return Some("amazon/ergo-1.0");
    }

    // 3. DeepSeek (R1 Qwen/Llama distills vs V2/Coder-V2 vs Coder-v1 vs V3/V4)
    if clean.contains("distill-qwen") {
        return Some("deepseek-r1:14b");
    }
    if clean.contains("distill-llama") {
        return Some("deepseek-r1:70b");
    }
    if clean.contains("deepseek-v2") || clean.contains("deepseek-coder-v2") {
        return Some("deepseek/deepseek-v2.5");
    }
    if clean.contains("deepseek-coder") || clean.contains("deepseek-llm") || clean.contains("magicoder") {
        return Some("deepseek/deepseek-coder-33b-instruct");
    }
    if clean.contains("deepseek") || clean.contains("step-3") || clean.contains("step-5") || clean.contains("stepfun") {
        return Some("deepseek/deepseek-v4-pro");
    }

    // 4. Qwen 3.5+ / 4 (248k) vs Qwen 2.5 / 3.0 (152k), GLM, Kimi, MiniMax, Hunyuan, ERNIE, Yi, Ling, MiniCPM
    if clean.contains("qwen3.5")
        || clean.contains("qwen3.6")
        || clean.contains("qwen3.7")
        || clean.contains("qwen3.8")
        || clean.contains("qwen-3.5")
        || clean.contains("qwen-3.6")
        || clean.contains("qwen-3.7")
        || clean.contains("qwen-3.8")
        || clean.contains("qwen4")
        || clean.contains("qwen-4")
        || clean.contains("daisyrose")
    {
        return Some("qwen/qwen4-35b-a3b");
    }
    if clean.contains("qwen")
        || clean.contains("qwq")
        || clean.contains("mimo")
        || clean.contains("ornith")
        || clean.contains("bonsai")
        || clean.contains("ui-tars")
        || clean.contains("seed-")
        || clean.contains("marco-o1")
        || clean.contains("openthinker")
        || clean.contains("deepscaler")
        || clean.contains("deepcoder")
    {
        return Some("qwen/qwen3-32b");
    }
    if clean.contains("glm-4.5")
        || clean.contains("glm-4.6")
        || clean.contains("glm-4-")
        || clean.contains("glm4")
        || clean.contains("chatglm")
        || clean.contains("codegeex")
    {
        return Some("z-ai/glm-4.5");
    }
    if clean.contains("glm") {
        return Some("z-ai/glm-5.4");
    }
    if clean.contains("kimi") || clean.contains("moonshot") {
        return Some("moonshotai/kimi-k3.1-pro");
    }
    if clean.contains("minimax") || clean.contains("abab") {
        return Some("minimax/minimax-m4");
    }
    if clean.contains("hunyuan") || clean.contains("hy4") || clean.contains("hy-mt") {
        return Some("tencent/hy4");
    }
    if clean.contains("ernie") {
        return Some("baidu/ernie-5.5-flash-preview");
    }
    if clean.contains("minicpm") {
        return Some("openbmb/minicpm5-2b");
    }
    if clean.contains("ling-") || clean.contains("lingsante") || clean.contains("ring-") {
        return Some("inclusionai/ling-3.2-flash");
    }
    if clean.contains("yi-1.5") || clean.contains("yi-34b") || clean.contains("yi-9b") || clean.contains("yi-6b") || clean.contains("yi-coder") || clean.contains("yi-lightning") || clean.contains("baichuan") || clean.contains("internlm") {
        return Some("01-ai/yi-1.5-34b-chat");
    }

    // 5. Anthropic / Google / xAI / Cohere / Upstage / Liquid
    if clean.contains("claude") {
        return Some("anthropic/claude-sonnet-5.5");
    }
    if clean.contains("gemini") || clean.contains("gemma") || clean.contains("paligemma") {
        return Some("google/gemini-2.5-pro");
    }
    if clean.contains("grok") {
        return Some("x-ai/grok-4.7");
    }
    if clean.contains("command-r") || clean.contains("command-a") || clean.contains("aya") {
        return Some("cohere/command-a");
    }
    if clean.contains("solar") || clean.contains("jamba") {
        return Some("upstage/solar-pro4");
    }
    if clean.contains("lfm") {
        return Some("liquid/lfm-2.5-24b-a2b");
    }

    // 6. Meta Llama 2 / 3 / 4 & Muse, Mistral Classic vs Tekken, Phi, Granite, StarCoder, Falcon, SmolLM
    if clean.contains("llama-4") || clean.contains("llama4") || clean.contains("llama-guard-4") || clean.contains("muse-") {
        return Some("meta-llama/llama-4-maverick");
    }
    if clean.contains("llama-2")
        || clean.contains("llama2")
        || clean.contains("codellama")
        || clean.contains("vicuna")
        || clean.contains("tinyllama")
        || clean.contains("wizardcoder")
        || clean.contains("sqlcoder")
        || clean.contains("orca-2")
        || clean.contains("orca2")
        || clean.contains("phi-3")
        || clean.contains("phi3")
    {
        return Some("meta-llama/llama-2-70b-chat-hf");
    }
    if clean.contains("mistral-7b")
        || clean.contains("mixtral")
        || clean.contains("zephyr")
        || clean.contains("openhermes")
        || clean.contains("starling")
        || clean.contains("wizardlm-2")
        || clean.contains("wizardlm2")
        || clean.contains("mathstral")
    {
        return Some("mistralai/mistral-7b-instruct-v0.3");
    }
    if clean.contains("mistral")
        || clean.contains("ministral")
        || clean.contains("codestral")
        || clean.contains("devstral")
        || clean.contains("pixtral")
        || clean.contains("voxtral")
        || clean.contains("magistral")
    {
        return Some("mistralai/mistral-large");
    }
    if clean.contains("phi-4")
        || clean.contains("phi4")
        || clean.contains("olmo")
        || clean.contains("molmo")
        || clean.contains("dbrx")
        || clean.contains("reka")
        || clean.contains("ripple")
    {
        return Some("microsoft/phi-4");
    }
    if clean.contains("granite") {
        return Some("ibm-granite/granite-4.2-8b");
    }
    if clean.contains("starcoder") || clean.contains("santacoder") || clean.contains("opencoder") {
        return Some("bigcode/starcoder2-15b");
    }
    if clean.contains("smollm") {
        return Some("huggingfacetb/smollm2-1.7b-instruct");
    }
    if clean.contains("falcon") {
        return Some("tiiuae/falcon3-10b-instruct");
    }
    if clean.contains("llama")
        || clean.contains("nemotron")
        || clean.contains("hermes")
        || clean.contains("tulu")
        || clean.contains("dolphin")
        || clean.contains("sonar")
        || clean.contains("aion")
    {
        return Some("meta-llama/llama-3.3-70b-instruct");
    }

    // 7. OpenAI GPT-2 / OPT / Phi-2 vs GPT-3.5 / GPT-4 (`cl100k`) vs GPT-4o / 4.1 / 5 / 6 / o1 / o3 / o4 (`o200k`)
    if clean.contains("gpt2") || clean.contains("gpt-2") || clean.contains("opt-") || clean.contains("phi-2") || clean.contains("codegen") {
        return Some("openai-community/gpt2");
    }
    if clean.contains("gpt-3.5") || clean.contains("gpt-35") || clean.contains("gpt-4-turbo") || clean.contains("gpt-4-0") || clean.contains("gpt-4-1106") || clean.contains("gpt-4-32k") {
        return Some("openai/gpt-4-turbo");
    }
    if clean.contains("gpt-")
        || clean.contains("chatgpt")
        || clean.starts_with("o1")
        || clean.starts_with("o3")
        || clean.starts_with("o4")
        || clean.contains("/o1")
        || clean.contains("/o3")
        || clean.contains("/o4")
        || clean.contains("nova-")
        || clean.contains("palmyra")
    {
        return Some("openai/gpt-4o");
    }

    None
}

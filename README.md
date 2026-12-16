# anytok

[![Rust](https://img.shields.io/badge/Rust-SIMD_%2B_Zero--Copy-orange.svg)](./Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](./CONTRIBUTING.md)

**Ultra-fast, 100% local, zero-latency pre-flight LLM token counter, multimodal context X-Ray, multi-provider cost matrix, and AST-safe budget fitter.**

> OpenRouter, `genai-prices`, and `models.dev` tell you what a request cost **after** you send it.  
> **`anytok` tells you in microseconds BEFORE you send it**—across text, 4K images, PDFs, audio/video, and MCP tool schemas—and trims oversized requests without breaking `tool_call` pairs.

---

## Features

1. **Prompt X-Ray (`anytok xray`)** — Instantly see what is *actually* eating your context window (`System` vs `MCP Tools` vs `Images` vs `PDFs` vs `History`), plus automatic lints for **Prompt-Cache Busters** (dynamic timestamps/UUIDs in system prompts) and oversized images.
2. **1 Payload → 15+ Models Matrix (`anytok compare`)** — Compare exact model-specific multimodal token counts and costs across OpenAI, Anthropic, Google Gemini, DeepSeek, Meta Llama, Qwen, and Mistral in **~64 µs**. *(Spoiler: the exact same 4K image + 12-page PDF costs **52,695 tokens** on `gpt-4o-mini`, **26,252 tokens** on `claude-sonnet-4-5`, and **11,672 tokens** on `gemini-2.5-flash`!)*
3. **Coding Agent & MCP Auditor (`anytok audit`)** — Scan any repository (`CLAUDE.md`, `AGENTS.md`, `.cursor/rules`, `SKILL.md`, `mcp.json`) to measure how much of your context window is burned on **Turn 0 before you even type "Hello"**.
4. **AST-Safe Budget Guard (`anytok fit`)** — Fit a bloated payload into `max_input_tokens` or `max_cost_usd` by truncating old tool outputs, switching historical images to `detail: "low"`, and dropping old turns **without ever orphaning a `tool_call` / `tool_result` pair** (zero HTTP 400 errors).
5. **Truth Harness (`anytok calibrate`)** — Declarative [`specs/*.toml`](./specs/) model catalog calibrated directly against live OpenRouter `usage.prompt_tokens`.

---

## Performance Architecture

Measured on an AMD Ryzen 9 8945H (`cargo run --release -- bench`, `1.2 MB` standalone Fat-LTO binary):

| Benchmark | Latency | Throughput | Technique |
| :--- | :--- | :--- | :--- |
| **SIMD Byte-Class & UTF-8 Scanner (1 MB)** | `135.8 µs` | **7.87 GB/s** | 256-bit **AVX2** intrinsics + portable scalar fallback |
| **Zero-Copy 8 MB 4K Image Data-URI Parse** | **`87.3 ns`** | Instant | Decodes only the first 48 stack bytes (`IHDR`/`SOF0`/`VP8X`), **0 heap allocs** |
| **4 KB Prompt BPE Count (1 thread)** | **`8.29 µs`** | **143.6M tok/s** | Open-addressed `FlatRankTable` + stack BPE arena (`0 mallocs`) + **64 KB L1 cache** |
| **1 MB RAG Context (~308k tokens, 16 threads)** | **`0.402 ms`** *(warm) / `1.41 ms` (cold)* | **2.53 GB/s · 766M tok/s** | Lock-free word-boundary chunking + `rayon` work-stealing |
| **15-Model Multimodal + 12-MCP `compare()`** | **`59.9 µs`** | ~16,600 matrices/s | Single-pass AST normalization + parallel provider math |

### Verified Ground-Truth Parity vs Official `tiktoken` & `DeepSeek-V3` (`anytok sync`)

After running `anytok sync` (which precompiles OpenAI's official `o200k_base.tiktoken` and DeepSeek's official Hugging Face `tokenizer.json` into flat `.anytokbpe` tables):

| Corpus Sample | Official `tiktoken` (`o200k`) | `anytok` (`gpt-4o`) | Official HF `DeepSeek-V3` | `anytok` (`deepseek`) |
| :--- | ---: | ---: | ---: | ---: |
| Short English | `9` | **`9`** (`0.0%`) | `9` | **`9`** (`0.0%`) |
| French prose (accents) | `31` | **`31`** (`0.0%`) | `40` | **`40`** (`0.0%`) |
| Rust systems code | `51` | **`51`** (`0.0%`) | `55` | **`55`** (`0.0%`) |
| JSON MCP tool schema | `73` | **`73`** (`0.0%`) | `74` | **`74`** (`0.0%`) |
| 12 KB bilingual RAG | `2,200` | **`2,200`** (`0.0%`) | `2,365` | **`2,365`** (`0.0%`) |
| Chinese / CJK + Emoji | `36` | **`36`** (`0.0%`) | `28` | **`28`** (`0.0%`) |
| **1 MB Rust+FR bench** | `308,000` *(44.05 ms)* | **`308,000`** *(**1.41 ms** cold / **0.40 ms** warm)* | `334,400` *(7.11 ms)* | **`334,400`** *(**1.45 ms** cold)* |

---

## Quick Start (CLI)

```bash
git clone https://github.com/mbathe/anytok.git
cd anytok
cargo build --release

# 0. Optional (Recommended): Pull & precompile official OpenAI o200k + DeepSeek-V3 BPE tables (~1 ms load)
./target/release/anytok sync

# 1. X-Ray a multimodal + MCP agent request
./target/release/anytok xray examples/agent_mcp_multimodal.json

# 2. Compare 1 payload across all models (OpenAI, Anthropic, Gemini, DeepSeek, Llama, Qwen, Mistral)
./target/release/anytok compare examples/agent_mcp_multimodal.json

# 3. Audit a project's CLAUDE.md, AGENTS.md, skills & MCP servers
./target/release/anytok audit .

# 4. Safely trim an oversized conversation to 4,000 tokens
./target/release/anytok fit examples/agent_mcp_multimodal.json --model openai/gpt-4o --max-tokens 4000

# 5. Run hardware benchmarks on your CPU
./target/release/anytok bench
```

### Example Output: `anytok xray`

```text
ANYTOK PROMPT X-RAY  (85.5 µs local · 0 network calls)
──────────────────────────────────────────────────────────────────────────
  Model:    anthropic/claude-sonnet-4-5  [accuracy 99.4%]
  Context:  [███░░░░░░░░░░░░░░░░░░░░░░░] 26,252 / 200,000 tokens (13.1%)
  Cost:     $0.078756 / call  ·  $787.56 / 10k calls  (cacheable prefix: 0 tok)
──────────────────────────────────────────────────────────────────────────
  CONTEXT BREAKDOWN
  System Prompt                 80 tok  (  0.3%)  ▏
  Tools & MCP Schemas          819 tok  (  3.1%)  ▓
  Images (Vision)            1,533 tok  (  5.8%)  ▓
  PDF Documents             23,400 tok  ( 89.1%)  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
  Conversation History         314 tok  (  1.2%)  ▏
  Last User Message             53 tok  (  0.2%)  ▏
  Framing Overhead              53 tok  (  0.2%)  ▏

  DIAGNOSTICS & OPTIMIZATION HINTS
    [WARN] CACHE_BUSTER_IN_SYSTEM: Dynamic ISO timestamp in system prompt (byte 70) breaks prompt caching!
    [INFO] OVERSIZED_IMAGE: Image 'data:image/png' (3840x2160) is downscaled to 1430x804 by anthropic.
```

---

## Rust SDK (`anytok-core`)

```rust
use anytok_core::{CostOptions, NormalizedPayload, compare, xray};

let payload = NormalizedPayload::from_json_str(raw_openai_or_anthropic_json)?;
let report = xray(&payload, Some("anthropic/claude-sonnet-4-5"), CostOptions::default())?;
println!("Input tokens: {}, Cost: ${:.6}", report.summary.input_tokens, report.summary.cost.total_cost_usd);

let matrix = compare(&payload, None, CostOptions::default());
```

---

## Contributing (Add a Model in 5 Minutes)

`anytok` separates its Rust engine from declarative model recipes in [`specs/*.toml`](./specs/).  
Want to add a newly released model or help build our **WebAssembly (npm)** and **Python (`PyO3`)** bindings?

Read [**CONTRIBUTING.md**](./CONTRIBUTING.md) or grab a [`good first issue`](https://github.com/mbathe/anytok/issues).

## License

[MIT](./LICENSE)

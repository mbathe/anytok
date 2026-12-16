# Contributing to `anytok` ⚡

Thank you for helping make `anytok` the fastest and most accurate open-source pre-flight token & context engine for AI developers!

You **do not** need to be a Rust SIMD expert to contribute. One of the highest-impact contributions takes **5 minutes** in a declarative TOML file.

---

## 1. Fastest Way to Contribute: Add or Calibrate a Model (`specs/*.toml`)

Every model's tokenizer family, chat framing overhead, MCP/tool JSON-schema overhead, vision tiling formula, and tiered pricing live in human-readable TOML files under [`specs/`](./specs/):

- `specs/openai.toml`
- `specs/anthropic.toml`
- `specs/google.toml`
- `specs/open_weights.toml` *(or add a new provider file like `specs/xai.toml` and register it in `crates/anytok-core/src/specs.rs`)*

### Step-by-step (5 minutes):
1. Add or edit a `[[models]]` block in the appropriate `specs/*.toml` file:
   ```toml
   [[models]]
   id = "x-ai/grok-4"
   aliases = ["grok-4"]
   provider = "xai"
   tokenizer = "o200k_base"
   context_window = 256000
   max_output_tokens = 32768
   verified_accuracy = 99.5
   ```
2. Run the **Truth Harness** (`anytok calibrate`) to test your model spec against live OpenRouter `usage.prompt_tokens` (uses `max_tokens: 1`, costing less than `$0.005` total across all 6 probes):
   ```bash
   cargo build --release
   # Local dry-run check (no API key needed):
   ./target/release/anytok calibrate --dry-run --model x-ai/grok-4

   # Live Truth Harness calibration against OpenRouter:
   OPENROUTER_API_KEY=sk-or-... ./target/release/anytok calibrate --model x-ai/grok-4
   ```
3. Paste the calibration table in your Pull Request!

---

## 2. High-Impact Code Contributions (Roadmap & Help Wanted)

We actively welcome PRs in these areas:
- **WebAssembly / TypeScript Package (`crates/anytok-wasm`)**: `wasm-bindgen` bindings so React/Next.js/Cloudflare Worker apps can run `count()`, `xray()`, `compare()`, and `fit()` in the browser.
- **Python Native Bindings (`crates/anytok-py`)**: `PyO3` + `maturin` wheel for `pip install anytok` / `uv add anytok`.
- **Live OpenRouter & `.tiktoken` Sync (`anytok sync`)**: CLI command to pull live pricing from `https://openrouter.ai/api/v1/models` and compile official `.tiktoken` BPE ranks into `~/.cache/anytok/`.
- **Additional Media Headers**: MP3 frame bitrate/Xing VBR duration scanner, WebM/MKV `Duration` EBML parser, and Flate-compressed PDF text stream estimator.
- **Framework Middlewares**: Drop-in pre-flight guards for Vercel AI SDK, OpenAI SDK, Anthropic SDK, and LangChain.

---

## 3. Performance Guidelines for Core Engine PRs

`anytok-core` is designed for **extreme low latency**:
- **Zero heap allocations (`0 mallocs`)** on the hot BPE counting path and image header inspection path.
- Runtime CPU feature dispatch (`is_x86_feature_detected!("avx2")`) must always keep a 100% portable scalar/SWAR fallback so `wasm32` and `aarch64` compile cleanly.
- Before opening a core engine PR, run:
  ```bash
  cargo test --workspace
  cargo run --release -- bench
  ```

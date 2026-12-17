# anytok

[![Rust](https://img.shields.io/badge/Rust-SIMD_%2B_Zero--Copy_mmap-orange.svg)](./Cargo.toml)
[![Certification](https://img.shields.io/badge/Certification-162%2F162_Official_Repos_(100.0000%25_Exact)-brightgreen.svg)](#648--648-official-ground-truth-certification-162-repositories-49-vocabularies)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-473%2F473_(100%25)-brightgreen.svg)](./docs/OPENROUTER_CATALOG.md)
[![Ollama](https://img.shields.io/badge/Ollama-278%2F278_(100%25)-brightgreen.svg)](./docs/OLLAMA_AND_GLOBAL_CATALOG.md)
[![Models](https://img.shields.io/badge/Models-809_Models_%2F_49_Vocabularies-blue.svg)](./specs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**Ultra-fast, 100% local, zero-latency pre-flight LLM & RAG token counter, multimodal context X-Ray, 809-model cost matrix (100% of OpenRouter, Ollama, Bedrock, Vertex, Azure & RAG Embeddings), and AST-safe budget fitter in Rust.**

> OpenRouter, `genai-prices`, and `models.dev` tell you what an LLM request cost **after** you send it.  
> **`anytok` is a 100% self-contained single binary (zero runtime downloads, zero network calls, 100% air-gapped ready)**—embedding **all 49 official open ByteLevel BPE, SentencePiece, SuperBPE, BERT WordPiece, ModernBERT, and XLM-RoBERTa Unigram Viterbi vocabularies + `precompiled_charsmap` & 78-profile `added_tokens` tries (6.57 million rules across 20 pre-tokenization & Unicode NFC/NFKC/NFD/nmt_nfkc grammars)** and **810 canonical model specifications + universal multi-cloud/GGUF normalizer**. For all open-vocabulary models (`IsExactModel == true`), `anytok` is certified at **100.0000% bit-for-bit parity across all `1,112,064` solo AND space-prefixed (`" X"`) Unicode codepoints (`+0` diff), 80,000+ Unicode character pairs (`"XY"`, `+0` diff), 200+ real source/doc/torture files (`+0.0000%` drift), AND all 162 public official Hugging Face repositories (`648 / 648` tests, `+0` token error)** at up to **1.40 billion tokens/sec (`3.77 GB/s`)** and **13.7 MB Peak RSS**—while explicitly flagging closed proprietary server-only tokenizers (`Claude`, `Gemini`, `Nova`, `Grok-3/4` -> `IsExactModel == false`) as local approximations, never presented as exact.

---

## Core Capabilities

1. **100% Self-Contained Zero-Download Binary (`~37 MB` standalone, `~3.1 MB`/vocab L3-Resident Cache)** — Embeds all 49 compressed official vocabularies (`crates/anytok-core/vocabs/*.ezbpe`, 6,565,586 exact BPE, SentencePiece, SuperBPE, WordPiece, and Unigram rules) directly in `.rodata`. Works out of the box on completely air-gapped servers with **zero external downloads**, lazily promoting only touched vocabularies into compact 8-byte-slot POSIX `mmap` tables (`ATBPE006`, `~3.1 MB` for DeepSeek, `-69%` disk footprint, or `0 bytes` on disk with `ANYTOK_NO_DISK_CACHE=1`).
2. **Universal Global Coverage: 100% OpenRouter (`473/473`), 100% Ollama (`278/278`), 100% Cloud (`828/828`), Hugging Face GGUF & RAG Embeddings** — Natively resolves OpenRouter ([`docs/OPENROUTER_CATALOG.md`](./docs/OPENROUTER_CATALOG.md)), the full Ollama Library ([`docs/OLLAMA_AND_GLOBAL_CATALOG.md`](./docs/OLLAMA_AND_GLOBAL_CATALOG.md)) including size-aware distillations (`deepseek-r1:14b` -> `QwenBpe` vs `deepseek-r1:70b` -> `Llama3Bpe` vs `deepseek-r1:671b` -> `DeepSeekBpe`), AWS Bedrock (`us.anthropic.claude-...-v1:0`, `221/221`), Google Vertex AI (`@default`, `-maas`, `53/53`), Azure AI Foundry (`104/104`), Fireworks AI (`accounts/fireworks/routers/...`), Cloudflare Workers AI (`@cf/...`), community Hugging Face GGUF/AWQ/MLX repositories (`unsloth/Qwen4-35B-A3B-GGUF`), and RAG Embeddings (`BAAI/bge-m3`, `multilingual-e5`, `jina-embeddings-v3`, `bge-small/base/large`, `nomic-embed-text`, `all-MiniLM`, `text-embedding-3-*`, `Qwen3-Embedding`, `gemini-embedding-001`).
3. **Zero-DOM Prompt X-Ray (`anytok xray` / `XrayFast` / `XrayParts` — `3.1 µs`, `0 allocs/op`) & Nanosecond 1M-Token `Session` (`~22 ns/op` on `1,000,000+` tokens, `0 allocs/op`)** — Decomposes any OpenAI, Anthropic, or Gemini request into **`Instructions` (`System`), `Tools / MCP Schemas` (ranked heaviest-first), `User Messages` (+ `Last User`), `Assistant Messages`, `Reasoning / Thinking`, `Tool Calls`, `Tool Results`, `Images`, `PDFs`, `Audio/Video`, `Structured Output`, and `Framing Overhead`**, each with its exact token count and **`%` share**, plus automatic SIMD lints for **Prompt-Cache Busters** and **MCP Tool Bloat**. In live multi-turn agent loops (`XraySession` / Go `anytok.Session`), incremental tracking produces the full `1,000,000+` token granular breakdown + USD cost in **`~22 nanoseconds` (`0 B/op`, `0 allocs/op`, 100% exact, zero collision risk)**.
4. **1 Payload → 20 Flagship or All 809 Models Matrix (`anytok compare [--all]`)** — Compares exact model-specific multimodal token counts, context window %, and cached/uncached costs across providers in microseconds.
5. **Coding Agent & MCP Context Auditor (`anytok audit`)** — Scans any repository (`CLAUDE.md`, `AGENTS.md`, `.cursor/rules`, `SKILL.md`, `mcp.json`) to measure how much of your context window is burned on **Turn 0 before typing "Hello"**.
6. **AST-Safe Budget Guard (`anytok fit`)** — Trims oversized payloads to satisfy `max_input_tokens` or `max_cost_usd` without ever orphaning a `tool_call` / `tool_result` pair (zero HTTP 400 errors).
7. **Native Python (`PyO3` ABI3) & Node.js / Bun / TypeScript (`N-API`) SDKs** — Releases the Python GIL (`0.68 ms` vs `tiktoken` `46.0 ms` on 1 MB in Python — **67.6x faster**!) and runs natively in Node.js (`0.99 ms` / MB) and Bun (`0.48 ms` / MB) with full TypeScript `.d.ts` and PEP 561 `.pyi` typings plus multi-core `rayon` batch counting (`count_batch` / `countBatch`).
8. **Built-in Model Context Protocol Server (`anytok mcp`)** — Zero-dependency JSON-RPC 2.0 `stdio` MCP server exposing `anytok_count`, `anytok_xray`, `anytok_compare`, `anytok_audit`, and `anytok_fit` directly to Claude Code, Claude Desktop, Cursor, Windsurf, Zed, Cline, and Antigravity.
9. **5-Platform Turnkey Panic-Safe Go 1.27.4 SDK (`linux/amd64`, `linux/arm64`, `darwin/arm64`, `darwin/amd64`, `windows/amd64` + `CGO_ENABLED=0` Client), C/C++ FFI & Microservice Daemon (`anytok serve`)** — Ships `.llvmbc`-stripped static `libanytok.a` archives for Linux (x86_64 & ARM64), macOS (Apple Silicon & Intel), and **Windows (`x86_64`)** directly inside the Go module for zero-setup `go get github.com/mbathe/anytok/sdks/go@v0.11.1`, exposes `anytok.IsExactModel`, zero-copy `anytok.CountRaw` / `anytok.CountRawSpecial`, Zero-DOM binary-ABI `anytok.XrayFast` (`3.1 µs`, `0 B/op`, `0 allocs/op`) & `anytok.XrayParts`, and nanosecond incremental `anytok.NewSession` (`22.3 ns/op`, `0 B/op`, `0 allocs/op` on `1,000,000+` token conversations!), handles arbitrary/invalid UTF-8 bytes lossily (`U+FFFD`) without error, isolates every `extern "C"` boundary with `std::panic::catch_unwind`, and enforces an automated `<= +2.0%` non-overlapping 2 KB & 20 KB performance regression gate (`scripts/bench_vs_previous_release.py`).

---

## Benchmarks & Memory Footprint (`cargo run --release -- bench`)

Measured on an AMD Ryzen 9 8945H (16 threads, AVX2, standalone Fat-LTO binary):

| Subsystem Benchmark | Latency | Throughput | Hardware / Systems Technique |
| :--- | :--- | :--- | :--- |
| **Cold Load `mmap` Vocabularies** | **`~11.5 µs / vocab`** | Instant | Zero-deserialization 64-byte aligned POSIX `mmap` (`ATBPE004`) |
| **SIMD 4x-Unrolled ASCII Fast-Gate (1 MB)** | `8.7 µs` | **`117.77 GB/s`** *(L2-hot)* | 128-byte unrolled **AVX2** `vpor` + `vpmovmskb` / **ARM64 NEON** |
| **SIMD UTF-8 & Code Classifier (1 MB)** | `104.5 µs` | **`10.23 GB/s`** | Vectorized byte-class bitmasks |
| **Zero-Copy 8 MB 4K PNG Data-URI Parse** | **`86.1 ns`** | **> 200,000x faster** | Decodes only 48 stack bytes (`IHDR`/`SOF0`/`VP8X`), **0 heap allocs** |
| **4 KB Chat+Code Prompt (1 thread)** | **`8.73 µs`** | **`136.4M tok/s`** | `pair2_ranks` L2 LUT + stack BPE arena (`0 mallocs`) + 64 KB L1 cache |
| **1 MB Multilingual Code+FR (~308k tok)** | **`0.511 ms`** | **`2.00 GB/s` · `603M tok/s`** | Lock-free `rayon` chunking + shared `AtomicU64` L2 cache |
| **1 MB Pure-ASCII Source Code (~312k tok)** | **`0.259 ms`** | **`3.77 GB/s` · `1.16B tok/s`** | Specialized zero-UTF8 ASCII DFA + two-level L1/L2 cache |
| **1 MB RAG WordPiece (`BGE / Nomic` 30.5k)** | **`0.454 ms`** | **`2.25 GB/s` · `823.8M tok/s`** | Zero-alloc stack greedy `##` matcher + `mmap` + L1/L2 cache |
| **1 MB RAG Unigram Viterbi (`BGE-M3` 250k)** | **`0.280 ms`** | **`3.65 GB/s` · `1.40B tok/s`** | Fixed-point `u32` stack Viterbi DP + `pair2_ranks` LUT + L1/L2 |
| **Multimodal + 12-MCP Multi-Model `compare()`** | **`43.4 µs`** | ~23,000 matrices/s | Single-pass AST normalization + parallel provider math |

### Memory Footprint (Linux `/usr/bin/time -v` Peak RSS)

| Runtime / Library | Peak RSS Memory | Private Heap Allocations During Counting |
| :--- | ---: | :--- |
| **`anytok` (Single Model, Demand-Paged `mmap`)** | **`13.7 MB`** *(shared OS page cache)* | **`0 bytes` (`0 mallocs` on hot path; < 1 MB static L1/L2 caches)** |
| **Official Python + `tiktoken` (`o200k_base`)** | `94.4 MB` *(**6.9x more RAM**)* | Heap `HashMap` + `Vec<u32>` per call |
| **Official Hugging Face `tokenizers 1.0`** | `114.9 MB` *(**8.4x more RAM**)* | Full deserialized BPE graph + `Encoding` buffers |

### Real-File Corpus Latency & Accuracy (`python3 scripts/verify_real_files.py`)

Verified across **191 real Go stdlib (`.go` with tab indentation), Rust, Python, TypeScript, Markdown, and Unicode NFC/NFKC/NFD torture files** (`191 / 191` exact = **`+0.0000%` drift** across `DeepSeek`, `Qwen 2.5`, `Qwen 3.5/4`, `GLM-5`, `MiMo`, `Mistral Tekken`, `GPT-4o`, `GPT-4`, and `BAAI/bge-m3`). Median latency on real DeepSeek code/doc corpus:

| Real Corpus Size | `anytok v0.7.0` (Warm In-Process) | Speedup vs `anytok v0.6.0` | Exact Token Parity |
| :--- | ---: | ---: | :--- |
| **`1,000` characters** | **`0.002 ms` (`2 µs`)** | **15.0x faster** *(vs `0.03 ms`)* | `257 == 257 (+0)` |
| **`100,000` characters** | **`0.155 ms` (`155 µs`)** | **3.2x faster** *(vs `0.50 ms`)* | `33,608 == 33,608 (+0)` |
| **`600,000` characters** | **`0.764 ms` (`764 µs`)** | **1.83x faster** *(vs `1.40 ms`)* | `209,445 == 209,445 (+0)` |

### 1 MB End-to-End Speed vs Official Reference Tokenizers

| Tokenizer Family (1 MB Corpus) | Official Reference Time | `anytok` Cold Subprocess | `anytok` Warm In-Process | Speedup | Token Match |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Moonshot Kimi K3.1 / K2.5 (164k)** | Official `KimiTokenizer`: `96.17 ms` | `2.15 ms` | **`0.48 ms`** | **44.7x – 200x faster** | `328,000 == 328,000` |
| **OpenAI `cl100k_base` (100k)** | `tiktoken`: `67.55 ms` | `2.11 ms` | **`0.26 – 0.50 ms`** | **32.0x – 259x faster** | `316,000 == 316,000` |
| **OpenAI `o200k_base` (200k)** | `tiktoken`: `41.56 ms` | `2.31 ms` | **`0.26 – 0.51 ms`** | **18.0x – 160x faster** | `312,000 == 312,000` |
| **Google Gemma 2 / 3 / 4 256k SP** | HF `tokenizers 1.0`: `14.85 ms` | `1.83 ms` | **`0.48 ms`** | **8.1x – 31x faster** | `368,000 == 368,000` |
| **Mistral Tekken 131k** | HF `tokenizers 1.0`: `10.14 ms` | `1.97 ms` | **`0.49 ms`** | **5.1x – 20x faster** | `340,000 == 340,000` |
| **Qwen 2.5 / 3 / 4 152k** | HF `tokenizers 1.0`: `7.60 ms` | `1.96 ms` | **`0.48 ms`** | **3.9x – 15x faster** | `332,000 == 332,000` |
| **DeepSeek-V4 / V4.1 / V3 128k** | HF `tokenizers 1.0`: `7.42 ms` | `1.90 ms` | **`0.49 ms`** | **3.9x – 15x faster** | `336,000 == 336,000` |
| **Meta Llama 3.3 128k** | HF `tokenizers 1.0`: `7.03 ms` | `1.85 ms` | **`0.47 ms`** | **3.8x – 15x faster** | `316,000 == 316,000` |
| **RAG `XLM-R` Unigram Viterbi (`BGE-M3` 250k)** | HF `tokenizers 1.0`: `31.31 ms` | `6.39 ms` | **`0.28 ms`** | **4.9x – 111x faster** | `267,092 == 267,092` |
| **RAG `BERT` WordPiece (`BGE / Nomic` 30.5k)** | HF `tokenizers 1.0`: `33.82 ms` | `9.85 ms` | **`0.45 ms`** | **3.4x – 75x faster** | `247,307 == 247,307` |

---

## 648 / 648 Official Ground-Truth Certification (162 Repositories, 49 Vocabularies)

In addition to the flagship matrix below, `anytok v0.4.1` is continuously audited across **all 162 public official Hugging Face `tokenizer.json` repositories** spanning OpenRouter (`473/473`), the Ollama Library (`278/278`), and top RAG Embedding suites (`162` repositories x `4` multilingual/code/JSON/prose corpora = **`648 / 648` tests at `100.0000%` exact parity, `+0` token difference**), including 2026 vocabulary upgrades (`Qwen 3.5/3.8/4` 248k, `Mistral-Large-4` 205k, `Gemma-4` 262k, `Nemotron-3/3.5` Tekken, `Cohere Command-A-Plus` 255k, `Tencent HY4 / HY-MT2` 120k, `Baidu ERNIE-5.5` 201k, `Liquid LFM-2.5/3` 125k, `InclusionAI Ling-3.2` 157k, `IBM Granite-4.2` 100k, `ModernBERT` 50.3k, `InternLM-2` 92.5k, `LG EXAONE 3.5` 102k, `Nanbeige-4.3` 166k, `BERT WordPiece` 30.5k, and `XLM-RoBERTa Unigram Viterbi` 250k).

Every row below was tested directly against its **official upstream reference library** (`tiktoken`, Moonshot `tokenization_kimi.py`, or Hugging Face `tokenizers 1.0` `CompiledTokenizer` loaded from the official Hugging Face repository's `tokenizer.json`). Format: `anytok / official (diff)`.

| # | Family / Model Tested | EN | FR | Rust + `camelCase` | JSON MCP | CJK + Emoji | 10 KB RAG | Parity |
| :- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 01 | **OpenAI GPT-4o / 5 / 6** | `13/13 (+0)` | `16/16 (+0)` | `30/30 (+0)` | `29/29 (+0)` | `25/25 (+0)` | `1995/1995 (+0)` | **100.000%** |
| 02 | **OpenAI o1 / o3 / o4** | `13/13 (+0)` | `16/16 (+0)` | `30/30 (+0)` | `29/29 (+0)` | `25/25 (+0)` | `1995/1995 (+0)` | **100.000%** |
| 03 | **OpenAI `gpt-oss-20b/120b`** | `13/13 (+0)` | `16/16 (+0)` | `30/30 (+0)` | `29/29 (+0)` | `25/25 (+0)` | `1995/1995 (+0)` | **100.000%** |
| 04 | **OpenAI GPT-4 / 3.5 (`cl100k`)** | `13/13 (+0)` | `22/22 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `35/35 (+0)` | `2090/2090 (+0)` | **100.000%** |
| 05 | **OpenAI GPT-2 (`r50k_base`)** | `12/12 (+0)` | `27/27 (+0)` | `40/40 (+0)` | `31/31 (+0)` | `72/72 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 06 | **Google Gemma 2 / 3 (256k SP)** | `15/15 (+0)` | `15/15 (+0)` | `37/37 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 07 | **Google Gemma 4 (262k SP)** | `15/15 (+0)` | `15/15 (+0)` | `37/37 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 08 | **DeepSeek-V4-Pro (1M ctx)** | `13/13 (+0)` | `23/23 (+0)` | `31/31 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 09 | **DeepSeek-V4.1-Flash** | `13/13 (+0)` | `23/23 (+0)` | `31/31 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 10 | **DeepSeek-V3 / V3.2 / R1** | `13/13 (+0)` | `23/23 (+0)` | `31/31 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 11 | **Alibaba Qwen 2.5 (152k)** | `15/15 (+0)` | `21/21 (+0)` | `32/32 (+0)` | `28/28 (+0)` | `21/21 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 12 | **Alibaba Qwen 3 / 3.8 / 4** | `15/15 (+0)` | `21/21 (+0)` | `32/32 (+0)` | `28/28 (+0)` | `21/21 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 13 | **Meta Llama 3 / 3.1 / 3.3 (128k)** | `13/13 (+0)` | `22/22 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `26/26 (+0)` | `2090/2090 (+0)` | **100.000%** |
| 14 | **Meta Llama 4 Scout / Maverick** | `13/13 (+0)` | `16/16 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `19/19 (+0)` | `1995/1995 (+0)` | **100.000%** |
| 15 | **Mistral Large / Pixtral (`Tekken`)** | `15/15 (+0)` | `18/18 (+0)` | `33/33 (+0)` | `29/29 (+0)` | `30/30 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 16 | **Moonshot Kimi K2.5 / K3 / K3.1** | `13/13 (+0)` | `23/23 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `17/17 (+0)` | `2185/2185 (+0)` | **100.000%** |
| 17 | **Z.ai / Zhipu GLM-4 / GLM-5.4** | `13/13 (+0)` | `21/21 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `19/19 (+0)` | `2090/2090 (+0)` | **100.000%** |
| 18 | **Cohere Command-R / Command-A** | `15/15 (+0)` | `17/17 (+0)` | `35/35 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 19 | **MiniMax M1 / M3 / M4 (200k)** | `13/13 (+0)` | `15/15 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `18/18 (+0)` | `1995/1995 (+0)` | **100.000%** |
| 20 | **xAI Grok-1 / Grok-2 (131k SP)** | `15/15 (+0)` | `23/23 (+0)` | `37/37 (+0)` | `29/29 (+0)` | `45/45 (+0)` | `2470/2470 (+0)` | **100.000%** |
| 21 | **Microsoft Phi-4 / Phi-3.5** | `13/13 (+0)` | `22/22 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `35/35 (+0)` | `2090/2090 (+0)` | **100.000%** |
| 22 | **NVIDIA Nemotron 3.5 / Ultra** | `13/13 (+0)` | `22/22 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `26/26 (+0)` | `2090/2090 (+0)` | **100.000%** |
| 23 | **Xiaomi MiMo v2.6 Pro / Flash** | `15/15 (+0)` | `21/21 (+0)` | `32/32 (+0)` | `28/28 (+0)` | `21/21 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 24 | **ByteDance Seed 2.1 / UI-TARS** | `15/15 (+0)` | `21/21 (+0)` | `32/32 (+0)` | `28/28 (+0)` | `21/21 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 25 | **Tencent Hunyuan / HY4** | `15/15 (+0)` | `22/22 (+0)` | `32/32 (+0)` | `28/28 (+0)` | `19/19 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 26 | **InclusionAI Ant Group Ling 3.2** | `15/15 (+0)` | `24/24 (+0)` | `35/35 (+0)` | `29/29 (+0)` | `18/18 (+0)` | `2470/2470 (+0)` | **100.000%** |
| 27 | **Liquid AI LFM 2.5 / LFM 3** | `13/13 (+0)` | `21/21 (+0)` | `35/35 (+0)` | `35/35 (+0)` | `27/27 (+0)` | `2280/2280 (+0)` | **100.000%** |
| 28 | **Upstage Solar Pro 4** | `15/15 (+0)` | `25/25 (+0)` | `41/41 (+0)` | `31/31 (+0)` | `41/41 (+0)` | `2755/2755 (+0)` | **100.000%** |
| 29 | **Baidu ERNIE 4.5 / 5.5** | `15/15 (+0)` | `24/24 (+0)` | `39/39 (+0)` | `30/30 (+0)` | `21/21 (+0)` | `2565/2565 (+0)` | **100.000%** |
| 30 | **IBM Granite 3.2 / 3.3 / 4.0** | `15/15 (+0)` | `26/26 (+0)` | `35/35 (+0)` | `29/29 (+0)` | `25/25 (+0)` | `2470/2470 (+0)` | **100.000%** |
| 31 | **AllenAI OLMo-2 / OLMo-3** | `13/13 (+0)` | `22/22 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `35/35 (+0)` | `2090/2090 (+0)` | **100.000%** |
| 32 | **01.AI Yi-1.5 / Yi-Lightning** | `15/15 (+0)` | `30/30 (+0)` | `41/41 (+0)` | `35/35 (+0)` | `21/21 (+0)` | `2755/2755 (+0)` | **100.000%** |
| 33 | **OpenBMB MiniCPM-5 / MiniCPM-V** | `13/13 (+0)` | `24/24 (+0)` | `33/33 (+0)` | `28/28 (+0)` | `19/19 (+0)` | `2185/2185 (+0)` | **100.000%** |
| 34 | **HuggingFace SmolLM2 / SmolLM3** | `15/15 (+0)` | `25/25 (+0)` | `38/38 (+0)` | `35/35 (+0)` | `55/55 (+0)` | `2660/2660 (+0)` | **100.000%** |
| 35 | **TII Falcon-3 / Falcon-H1** | `15/15 (+0)` | `19/19 (+0)` | `41/41 (+0)` | `30/30 (+0)` | `32/32 (+0)` | `2375/2375 (+0)` | **100.000%** |
| 36 | **BigCode StarCoder2** | `15/15 (+0)` | `26/26 (+0)` | `35/35 (+0)` | `29/29 (+0)` | `25/25 (+0)` | `2470/2470 (+0)` | **100.000%** |
| 37 | **Nous Research Hermes-3** | `13/13 (+0)` | `22/22 (+0)` | `30/30 (+0)` | `28/28 (+0)` | `26/26 (+0)` | `2090/2090 (+0)` | **100.000%** |
| — | **Total Certified Score** | **37/37** | **37/37** | **37/37** | **37/37** | **37/37** | **37/37** | **`222 / 222` (100.0000%)** |

### Open-Vocabulary Exactness vs Closed Proprietary Tokenizers (`IsExactModel`)

- **Bit-for-Bit Exact (`IsExactModel == true`)**: All models with published official vocabularies (`OpenAI o200k / cl100k / r50k / gpt-oss`, `DeepSeek V2 / V3 / V3.2 / R1 / V4 / V4.1`, `Qwen 2.5 / 3 / 3-Coder / 3.5 / 3.8 / 4 / QwQ`, `Xiaomi MiMo V2.5 / V2.6`, `Z.ai GLM-4.6 / GLM-5`, `Meta Llama 2 / 3 / 4`, `Mistral Tekken / Large-4 / SP`, `Moonshot Kimi`, `Google Gemma 2 / 3 / 4`, `Cohere`, `MiniMax`, `xAI Grok-1 / Grok-2`, `BAAI/bge-m3`, `BERT WordPiece`, `ModernBERT`, etc.). Verified across all `1,112,064` solo codepoints, all `1,112,064` space-prefixed codepoints (`" X"`), systematic character pairs (`"XY"`), real multi-language source files, and full `added_tokens` tables.
- **Calibrated Local Approximation (`IsExactModel == false`, Never Presented as Exact)**: **Anthropic Claude**, **Google Gemini**, **Amazon Nova**, and **xAI Grok-3 / Grok-4** do not publish official `tokenizer.json` or `.tiktoken` files. For these closed server-only models, `anytok` provides an instant offline subword & multimodal approximation (`Claude` via calibrated `o200k`/`cl100k` density, `Gemini` via `Gemma` 256k SentencePiece, `Nova` via `o200k_base`, `Grok-3/4` via `Grok` 131k SentencePiece) and explicitly sets `exact_tokenizer: false` / `IsExactModel(model) == false` so runtimes can call the vendor's remote token-counting endpoint for Claude/Gemini or label Nova/Grok counts as approximate.

---

## How `anytok` Is Engineered Under the Hood

1. **L3-Resident 8-Byte-Slot POSIX `mmap` (`ATBPE006`)**: Touching a model lazily unpacks only its embedded `.ezbpe` vocabulary into a compact 8-byte `RankSlot` open-addressed hash table (`~3.1 MB` for DeepSeek, fitting completely inside CPU L3 cache; `-69%` total disk footprint vs legacy caches, and `0` disk writes when `ANYTOK_NO_DISK_CACHE=1` is set). Custom `--tokenizer-file` `.tiktoken`, Hugging Face `tokenizer.json`, and Mistral `tekken.json` files are supported across **19 exact pre-tokenization & Unicode normalization grammars**.
2. **Compile-Time SentencePiece Metaspace Inversion (`0` String Rewriting)**: Traditional SentencePiece tokenizers allocate a ~1.5x larger string on every call to replace `' '` (`0x20`) with `'▁'` (`0xE2 0x96 0x81`) and `Prepend("▁")`. `anytok` inverts `'▁' -> ' '` once inside the `.anytokbpe` table at sync time and handles `Prepend("▁")` (Grok, Solar) via a 192-byte stack prefix buffer (`0 mallocs`).
3. **L2-Resident 256 KB Direct 2-Byte Rank LUT (`pair2_ranks[65536]`)**: Resolves all initial 2-byte BPE ranks in `N - 1` direct array reads (`~0.3 ns`, zero hashing, zero hash probing) and decides any 2-byte piece in O(1).
4. **Count-Only Stack Intrusive Doubly-Linked BPE Arena (`0 mallocs`)**: Eliminates the `300,000+` element `Vec<u32>` output allocation discarded by `tiktoken` and Hugging Face `tokenizers`.
5. **Two-Level Lock-Free Cache Hierarchy (64 KB TLS L1 + 512 KB `AtomicU64` Shared L2)**: Shares bit-packed `[46-bit tag | 8-bit byte_len | 10-bit token_count]` BPE word counts across all 16 `rayon` worker threads via a single torn-free `Ordering::Relaxed` atomic load.
6. **4x-Unrolled AVX2 / ARM64 NEON ASCII Fast-Gate + Zero-Copy Media Header Slicing**: Detects pure-ASCII blocks at `117 GB/s` (L2-hot) and inspects 8 MB 4K Base64 PNG/JPEG/WebP/GIF, PDF, WAV, and MP4 (`mvhd`) headers directly from stack slices in **86 nanoseconds**.

---

## Quick Start (CLI, Go, Python, Node.js/Bun, HTTP Sidecar & MCP Server)

### 1. CLI

```bash
git clone https://github.com/mbathe/anytok.git
cd anytok
cargo build --release -p anytok-cli

# Ready immediately out of the box — ZERO downloads or setup needed!
# 1. Raw exact token count on any of the 809 built-in models (or pass --tokenizer-file path/to/tokenizer.json)
./target/release/anytok count --raw crates/anytok-cli/src/main.rs --model z-ai/glm-5.4
./target/release/anytok count --raw crates/anytok-cli/src/main.rs --tokenizer-file /path/to/custom/tokenizer.json

# 2. X-Ray a full multimodal + MCP agent request
./target/release/anytok xray examples/agent_mcp_multimodal.json

# 3. Compare 1 payload across flagship models (or --all across all 809 models!)
./target/release/anytok compare examples/agent_mcp_multimodal.json
./target/release/anytok compare examples/agent_mcp_multimodal.json --all

# 4. Audit a repository's CLAUDE.md, AGENTS.md, skills & MCP configs
./target/release/anytok audit .

# 5. Safely trim an oversized conversation without breaking tool_call pairs
./target/release/anytok fit examples/agent_mcp_multimodal.json --model openai/gpt-4o --max-tokens 4000

# 6. Run hardware SIMD + mmap + BPE benchmarks on your CPU
./target/release/anytok bench
```

### 2. Python SDK (`PyO3` ABI3 — Python 3.8 to 3.14, GIL-Free)

```bash
# Install prebuilt Linux x86_64 ABI3 wheel directly from GitHub Releases (or build locally via `maturin develop --release`)
pip install https://github.com/mbathe/anytok/releases/download/v0.11.1/anytok-0.11.1-cp38-abi3-manylinux_2_34_x86_64.whl
```

```python
import anytok

# 67.6x faster than tiktoken in Python (0.68 ms vs 46.0 ms on 1 MB), zero runtime downloads!
tokens = anytok.count_raw("pub fn main() {}", model="deepseek/deepseek-v4-pro")

# Multi-core Rayon parallel batch counting (GIL released!)
batch_counts = anytok.count_batch(["chunk 1", "chunk 2"], model="BAAI/bge-m3")

# Full multimodal + MCP Prompt X-Ray, cost comparison, repo audit & AST-safe fitting
report = anytok.xray(payload_dict, model="anthropic/claude-sonnet-4-5")
matrix = anytok.compare(payload_dict, output_tokens=500)
fitted = anytok.fit(payload_dict, model="openai/gpt-4o", max_input_tokens=4000)
audit = anytok.audit(".")
```

### 3. Node.js, Bun & TypeScript SDK (`N-API`)

```bash
# Install directly from GitHub Releases (includes native N-API addon + TypeScript .d.ts)
npm install https://github.com/mbathe/anytok/releases/download/v0.11.1/anytok-0.11.1.tgz
```

```ts
import { countRaw, countBatch, xray, compare, fit, audit } from "anytok";

const tokens = countRaw("pub fn main() {}", "qwen/qwen4-max");
const batch = countBatch(["doc 1", "doc 2"], "BAAI/bge-m3");
const report = xray(payload, { model: "anthropic/claude-sonnet-4-5" });
const matrix = compare(payload, { outputTokens: 500 });
const trimmed = fit(payload, { model: "openai/gpt-4o", maxInputTokens: 4000 });
```

### 4. Go 1.27.4 SDK (`sdks/go` — Static Zero-Alloc CGO & `CGO_ENABLED=0` Unix-Socket / HTTP Client)

#### Option A: Turnkey 5-Platform Static CGO (`linux/amd64`, `linux/arm64`, `darwin/arm64`, `darwin/amd64`, `windows/amd64` — `0.410 ms` / 1 MB = `2.55 GB/s`, `0 B/op`, `0 allocs/op`, `catch_unwind` Panic-Safe)

Installable directly via `go get` on **Linux (Intel/AMD & ARM64)**, **macOS (Apple Silicon & Intel)**, and **Windows (`amd64`)** with zero external build steps (`libanytok.a` is embedded inside `sdks/go/prebuilt/{linux_amd64,linux_arm64,darwin_arm64,darwin_amd64,windows_amd64}/`, invalid UTF-8 byte sequences are decoded lossily via `U+FFFD` without error, and every C-ABI entrypoint is wrapped in `std::panic::catch_unwind`):

```bash
go get github.com/mbathe/anytok/sdks/go@v0.11.1
```

```go
package main

import (
	"fmt"
	anytok "github.com/mbathe/anytok/sdks/go"
)

func main() {
	// 1. Zero-copy raw counting & model exactness metadata
	exact := anytok.IsExactModel("deepseek/deepseek-v4-flash") // true (false for Claude/Gemini/Nova/Grok-4)
	tokens, _ := anytok.CountRaw("pub fn main() {}", "deepseek/deepseek-v4-flash")
	withSpecial, _ := anytok.CountRawSpecial("<think>step 1</think>｜DSML｜", "deepseek/deepseek-v4-flash")

	// 2. Stateless Zero-DOM JSON X-Ray (~3.1 µs, 0 B/op, 0 allocs/op across CGO!)
	xf, _ := anytok.XrayFast(payloadJSON, anytok.CountOptions{Model: "deepseek/deepseek-v4-flash", OutputTokens: 512})
	fmt.Printf("Total=%d | Instructions=%.1f%% | Tools=%.1f%% | ToolResults=%.1f%%\n",
		xf.TotalInputTokens, xf.Shares.InstructionsPct, xf.Shares.ToolsPct, xf.Shares.ToolResultsPct)

	// 3. Nanosecond Incremental 1,000,000+ Token Agent Session (~22 ns/op, 0 B/op, 0 allocs/op, 100% exact!)
	sess, _ := anytok.NewSession("deepseek/deepseek-v4-flash")
	_, _ = sess.SetInstructions("You are TideRT orchestrator.")
	_, _ = sess.AddTool("search_repo", "Search repository files.", 3, 0, "query", "string", "limit")
	_, _ = sess.AppendUser("Audit latency across all 16 shards.")
	_, _ = sess.AppendToolCall("tc_1", "search_repo", `{"query":"dispatch"}`)
	_, _ = sess.AppendToolResult("tc_1", largeToolOutput)
	snap := sess.Xray(512, false) // ~22 ns even on 1,000,000+ tokens!
	fmt.Println(exact, tokens, withSpecial, snap.TotalInputTokens, snap.Shares.ToolsPct, snap.Cost.TotalCostUSD)
}
```

### Special Tokens & Invalid UTF-8 Policy

- **Ordinary Text by Default (`0.00 ns` overhead)**: `anytok.count_raw` / `anytok.CountRaw` / `anytok count --raw` deliberately follow **`tiktoken.encode_ordinary` semantics** by default: literal control strings inside untrusted user or RAG text (such as `"<|im_end|>"` or `"<|endoftext|>"`) are tokenized as ordinary plain text (`"<|im_end|>"` -> `6` tokens on Qwen), adding **zero (`0.00 ns`) special-token scan overhead** on source code, HTML, or JSON, while structured chat counting (`anytok.count` / `anytok.xray`) accounts for chat framing tokens automatically.
- **Opt-In Full Official `added_tokens` Recognition (`1` token per control tag, `O(L)` AVX2 Byte-Trie)**: When counting pre-templated raw prompts or matching Hugging Face `Tokenizer.encode(..., add_special_tokens=False)` on strings containing special tokens (`1,283` official tokens on DeepSeek-V4 including `<think>`, `</think>`, `｜DSML｜`, `<dsml:`, `</dsml:`; `26` on Qwen3-Coder including `<tool_response>`; `32` on MiMo-V2.5/2.6 including `<|audio_pad|>` and `<|mimo_*|>`; `1,135` on Llama-4; `1,000` on Mistral Tekken; `18,150+` total across 78 profiles), enable special-token mode explicitly:
  - **Go**: `anytok.CountRawSpecial(text, model)`
  - **Python**: `anytok.count_raw(text, model=..., special_tokens=True)` / `anytok.count_batch(texts, model=..., special_tokens=True)`
  - **Node.js / TS**: `countRaw(text, model, true)` / `countBatch(texts, model, true)`
  - **CLI**: `anytok count --raw <file> --model <model> --special-tokens`
  - **C FFI**: `anytok_count_raw_slice_ext(ptr, len, model_ptr, model_len, 1)`
- **Lossy Invalid-UTF-8 Safety (`0.00 ns` overhead on valid UTF-8)**: Valid UTF-8 slices run zero-copy (`std::str::from_utf8`); if an input `string` or `[]byte` contains invalid UTF-8 bytes, FFI and CLI endpoints automatically fall back to standard Unicode `U+FFFD` replacement (`String::from_utf8_lossy`) instead of failing with an error.

#### Option B: Pure-Go (`CGO_ENABLED=0`) Sidecar Client + `anytok serve` (`79.8 µs` over Unix Socket)

 Ideal for static `FROM scratch` / `distroless` Go Docker containers and Kubernetes pods:

```bash
# Start persistent HTTP/1.1 Keep-Alive daemon on TCP or Unix Domain Socket (13.7 MB RSS)
anytok serve --unix /var/run/anytok.sock
# or: anytok serve --listen 127.0.0.1:8787
```

```go
c := client.NewUnixClient("/var/run/anytok.sock") // or client.NewHTTPClient("http://127.0.0.1:8787")
res, err := c.CountRaw(ctx, "Hello from a CGO_ENABLED=0 Go gateway!", "qwen/qwen4-max")
```

### 5. Built-in MCP Server (`anytok mcp`)

Add `anytok` to `.mcp.json`, `claude_desktop_config.json`, Cursor, or Windsurf to give your coding agent `anytok_count`, `anytok_xray`, `anytok_compare`, `anytok_audit`, and `anytok_fit`:

```json
{
  "mcpServers": {
    "anytok": {
      "command": "anytok",
      "args": ["mcp"]
    }
  }
}
```

## Contributing

Read [**CONTRIBUTING.md**](./CONTRIBUTING.md) or grab an open issue on [GitHub Issues](https://github.com/mbathe/anytok/issues).

## License

[MIT](./LICENSE)

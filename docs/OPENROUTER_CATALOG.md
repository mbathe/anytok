# OpenRouter Complete Live Model Catalog (473 / 473 Certified in `anytok v0.4.1`)

Every active model on OpenRouter (`473 / 473` across 65 providers), including `:batch`, `:free`, `:tee`, dynamic `~provider/...` aliases, and routing modifiers (`:online`, `:nitro`, `:floor`, `:extended`), is embedded and verified out of the box in the standalone `anytok` binary with zero runtime downloads.

## Summary by Provider (65 Providers)

| Provider | Count | Embedded `anytok` Tokenizers |
| :--- | ---: | :--- |
| `openai` | **92** | `o200k_base` |
| `google` | **53** | `gemini_sentence_piece`, `gemma4_sentence_piece` |
| `qwen` | **48** | `qwen35_bpe`, `qwen_bpe` |
| `anthropic` | **34** | `claude_bpe` |
| `z-ai` | **23** | `glm4_bpe`, `glm_bpe` |
| `deepseek` | **20** | `deep_seek_bpe` |
| `mistralai` | **19** | `mistral_large4_bpe`, `mistral_tekken` |
| `meta` | **11** | `llama4_bpe` |
| `nvidia` | **10** | `llama3_bpe`, `mistral_tekken` |
| `x-ai` | **9** | `grok_sentence_piece` |
| `meta-llama` | **7** | `llama3_bpe`, `llama4_bpe` |
| `moonshotai` | **7** | `kimi_tiktoken` |
| `openrouter` | **7** | `o200k_base` |
| `aion-labs` | **6** | `llama3_bpe` |
| `amazon` | **6** | `ergo_sentence_piece`, `o200k_base` |
| `minimax` | **6** | `mini_max_bpe` |
| `thinkingmachines` | **6** | `inkling2_bpe`, `o200k_base` |
| `cohere` | **5** | `cohere_bpe`, `cohere_plus_bpe` |
| `inclusionai` | **5** | `ling_bpe` |
| `perplexity` | **5** | `deep_seek_bpe`, `llama3_bpe` |
| `tencent` | **5** | `hunyuan_bpe`, `hy4_bpe`, `hy_mt2_bpe` |
| `~google` | **5** | `gemini_sentence_piece` |
| `~openai` | **5** | `o200k_base` |
| `morph` | **4** | `o200k_base` |
| `sakana` | **4** | `qwen_bpe` |
| `scaledown` | **4** | `llama3_bpe` |
| `xiaomi` | **4** | `qwen_bpe` |
| `~anthropic` | **4** | `claude_bpe` |
| `~deepseek` | **4** | `deep_seek_bpe` |
| `~z-ai` | **4** | `glm_bpe` |
| `bytedance-seed` | **3** | `qwen_bpe` |
| `liquid` | **3** | `lfm3_bpe` |
| `thedrummer` | **3** | `mistral_tekken` |
| `upstage` | **3** | `solar_sentence_piece` |
| `baidu` | **2** | `ernie55_bpe` |
| `inference-net` | **2** | `granite_bpe`, `llama3_bpe` |
| `perceptron` | **2** | `o200k_base` |
| `prism-ml` | **2** | `qwen_bpe` |
| `rekaai` | **2** | `cl100k_base` |
| `relace` | **2** | `o200k_base` |
| `stepfun` | **2** | `deep_seek_bpe` |
| `~moonshotai` | **2** | `kimi_tiktoken` |
| `bytedance` | **1** | `qwen_bpe` |
| `cognitivecomputations` | **1** | `mistral_tekken` |
| `elorian` | **1** | `o200k_base` |
| `fireworks` | **1** | `o200k_base` |
| `gryphe` | **1** | `llama2_sentence_piece` |
| `ibm-granite` | **1** | `granite4_bpe` |
| `juice` | **1** | `o200k_base` |
| `kt` | **1** | `o200k_base` |
| `microsoft` | **1** | `cl100k_base` |
| `motif-technologies` | **1** | `motif_bpe` |
| `nousresearch` | **1** | `llama3_bpe` |
| `particle-ai` | **1** | `o200k_base` |
| `radixark` | **1** | `qwen35_bpe` |
| `recursive` | **1** | `flint_bpe` |
| `reflection` | **1** | `qwen_bpe` |
| `ricursiveai` | **1** | `cl100k_base` |
| `sao10k` | **1** | `llama3_bpe` |
| `tngtech` | **1** | `deep_seek_bpe` |
| `typesafe` | **1** | `o200k_base` |
| `writer` | **1** | `o200k_base` |
| `~recursive` | **1** | `flint_bpe` |
| `~unbiased` | **1** | `o200k_base` |
| `~x-ai` | **1** | `grok_sentence_piece` |

---

## Complete List of All 473 OpenRouter Models

### `openai` (92)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 1 | `openai/gpt-6.3-astra` | `o200k_base` | `1,050,000` | Yes | $8.000 / $40.000 |
| 2 | `openai/gpt-6.3-astra:batch` | `o200k_base` | `1,050,000` | Yes | $4.000 / $20.000 |
| 3 | `openai/gpt-6.2-astra-pro` | `o200k_base` | `1,050,000` | Yes | $8.000 / $40.000 |
| 4 | `openai/gpt-6.2-astra-pro:batch` | `o200k_base` | `1,050,000` | Yes | $4.000 / $20.000 |
| 5 | `openai/gpt-6.2-astra` | `o200k_base` | `1,050,000` | Yes | $8.000 / $40.000 |
| 6 | `openai/gpt-6.2-astra:batch` | `o200k_base` | `1,050,000` | Yes | $4.000 / $20.000 |
| 7 | `openai/gpt-6.2-sol-pro` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 8 | `openai/gpt-6.2-sol-pro:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 9 | `openai/gpt-6.2-sol` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 10 | `openai/gpt-6.2-sol:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 11 | `openai/gpt-5.6-cyber` | `o200k_base` | `400,000` | Yes | $12.500 / $75.000 |
| 12 | `openai/gpt-6.1-terra-pro` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 13 | `openai/gpt-6.1-terra-pro:batch` | `o200k_base` | `1,050,000` | Yes | $0.500 / $2.500 |
| 14 | `openai/gpt-6.1-terra` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 15 | `openai/gpt-6.1-terra:batch` | `o200k_base` | `1,050,000` | Yes | $0.500 / $2.500 |
| 16 | `openai/gpt-6.1-sol-pro` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 17 | `openai/gpt-6.1-sol-pro:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 18 | `openai/gpt-6.1-sol` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 19 | `openai/gpt-6.1-sol:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 20 | `openai/gpt-6-luna-pro` | `o200k_base` | `1,050,000` | Yes | $0.100 / $0.500 |
| 21 | `openai/gpt-6-luna-pro:batch` | `o200k_base` | `1,050,000` | Yes | $0.050 / $0.250 |
| 22 | `openai/gpt-6-luna` | `o200k_base` | `1,050,000` | Yes | $0.100 / $0.500 |
| 23 | `openai/gpt-6-luna:batch` | `o200k_base` | `1,050,000` | Yes | $0.050 / $0.250 |
| 24 | `openai/gpt-6-sol-pro` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 25 | `openai/gpt-6-sol-pro:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 26 | `openai/gpt-6-sol` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 27 | `openai/gpt-6-sol:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 28 | `openai/gpt-6-astra` | `o200k_base` | `1,050,000` | Yes | $10.000 / $50.000 |
| 29 | `openai/gpt-6-astra:batch` | `o200k_base` | `1,050,000` | Yes | $5.000 / $25.000 |
| 30 | `openai/gpt-6-astra-pro` | `o200k_base` | `1,050,000` | Yes | $10.000 / $50.000 |
| 31 | `openai/gpt-6-astra-pro:batch` | `o200k_base` | `1,050,000` | Yes | $5.000 / $25.000 |
| 32 | `openai/gpt-5.6-luna-pro` | `o200k_base` | `1,050,000` | Yes | $0.200 / $1.200 |
| 33 | `openai/gpt-5.6-luna-pro:batch` | `o200k_base` | `1,050,000` | Yes | $0.100 / $0.600 |
| 34 | `openai/gpt-5.6-luna` | `o200k_base` | `1,050,000` | Yes | $0.200 / $1.200 |
| 35 | `openai/gpt-5.6-luna:batch` | `o200k_base` | `1,050,000` | Yes | $0.100 / $0.600 |
| 36 | `openai/gpt-5.6-terra-pro` | `o200k_base` | `1,050,000` | Yes | $2.000 / $12.000 |
| 37 | `openai/gpt-5.6-terra-pro:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $6.000 |
| 38 | `openai/gpt-5.6-terra` | `o200k_base` | `1,050,000` | Yes | $2.000 / $12.000 |
| 39 | `openai/gpt-5.6-terra:batch` | `o200k_base` | `1,050,000` | Yes | $1.000 / $6.000 |
| 40 | `openai/gpt-5.6-sol-pro` | `o200k_base` | `1,050,000` | Yes | $5.000 / $30.000 |
| 41 | `openai/gpt-5.6-sol-pro:batch` | `o200k_base` | `1,050,000` | Yes | $2.500 / $15.000 |
| 42 | `openai/gpt-5.6-sol` | `o200k_base` | `1,050,000` | Yes | $5.000 / $30.000 |
| 43 | `openai/gpt-5.6-sol:batch` | `o200k_base` | `1,050,000` | Yes | $2.500 / $15.000 |
| 44 | `openai/gpt-chat-latest` | `o200k_base` | `400,000` | Yes | $5.000 / $30.000 |
| 45 | `openai/gpt-5.5-pro` | `o200k_base` | `1,050,000` | Yes | $30.000 / $180.000 |
| 46 | `openai/gpt-5.5-pro:batch` | `o200k_base` | `1,050,000` | Yes | $15.000 / $90.000 |
| 47 | `openai/gpt-5.5` | `o200k_base` | `1,050,000` | Yes | $5.000 / $30.000 |
| 48 | `openai/gpt-5.5:batch` | `o200k_base` | `1,050,000` | Yes | $2.500 / $15.000 |
| 49 | `openai/gpt-5.4-image-2` | `o200k_base` | `272,000` | Yes | $8.000 / $15.000 |
| 50 | `openai/gpt-5.4-nano` | `o200k_base` | `400,000` | Yes | $0.200 / $1.250 |
| 51 | `openai/gpt-5.4-nano:batch` | `o200k_base` | `400,000` | Yes | $0.100 / $0.625 |
| 52 | `openai/gpt-5.4-mini` | `o200k_base` | `400,000` | Yes | $0.750 / $4.500 |
| 53 | `openai/gpt-5.4-mini:batch` | `o200k_base` | `400,000` | Yes | $0.375 / $2.250 |
| 54 | `openai/gpt-5.4-pro` | `o200k_base` | `1,050,000` | Yes | $30.000 / $180.000 |
| 55 | `openai/gpt-5.4-pro:batch` | `o200k_base` | `1,050,000` | Yes | $15.000 / $90.000 |
| 56 | `openai/gpt-5.4` | `o200k_base` | `1,050,000` | Yes | $2.500 / $15.000 |
| 57 | `openai/gpt-5.4:batch` | `o200k_base` | `1,050,000` | Yes | $1.250 / $7.500 |
| 58 | `openai/gpt-5.3-codex` | `o200k_base` | `400,000` | Yes | $1.750 / $14.000 |
| 59 | `openai/gpt-audio` | `o200k_base` | `128,000` | No | $2.500 / $10.000 |
| 60 | `openai/gpt-audio-mini` | `o200k_base` | `128,000` | No | $0.600 / $2.400 |
| 61 | `openai/gpt-5.2-codex` | `o200k_base` | `400,000` | Yes | $1.750 / $14.000 |
| 62 | `openai/gpt-5.2-chat` | `o200k_base` | `128,000` | Yes | $1.750 / $14.000 |
| 63 | `openai/gpt-5.2-pro` | `o200k_base` | `400,000` | Yes | $21.000 / $168.000 |
| 64 | `openai/gpt-5.2-pro:batch` | `o200k_base` | `400,000` | Yes | $10.500 / $84.000 |
| 65 | `openai/gpt-5.2` | `o200k_base` | `400,000` | Yes | $1.750 / $14.000 |
| 66 | `openai/gpt-5.2:batch` | `o200k_base` | `400,000` | Yes | $0.875 / $7.000 |
| 67 | `openai/gpt-5.1-codex-max` | `o200k_base` | `400,000` | Yes | $1.250 / $10.000 |
| 68 | `openai/gpt-5.1` | `o200k_base` | `400,000` | Yes | $1.250 / $10.000 |
| 69 | `openai/gpt-5.1:batch` | `o200k_base` | `400,000` | Yes | $0.625 / $5.000 |
| 70 | `openai/gpt-5.1-codex` | `o200k_base` | `400,000` | Yes | $1.250 / $10.000 |
| 71 | `openai/gpt-5.1-codex-mini` | `o200k_base` | `400,000` | Yes | $0.250 / $2.000 |
| 72 | `openai/gpt-oss-safeguard-20b` | `o200k_base` | `131,072` | No | $0.170 / $0.360 |
| 73 | `openai/gpt-5` | `o200k_base` | `400,000` | Yes | $1.250 / $10.000 |
| 74 | `openai/gpt-5-mini` | `o200k_base` | `400,000` | Yes | $0.250 / $2.000 |
| 75 | `openai/gpt-5-nano` | `o200k_base` | `400,000` | Yes | $0.050 / $0.400 |
| 76 | `openai/gpt-oss-120b` | `o200k_base` | `131,072` | No | $0.090 / $0.360 |
| 77 | `openai/gpt-oss-120b:batch` | `o200k_base` | `131,072` | No | $0.030 / $0.136 |
| 78 | `openai/gpt-oss-20b` | `o200k_base` | `131,072` | No | $0.030 / $0.130 |
| 79 | `openai/gpt-oss-20b:batch` | `o200k_base` | `131,072` | No | $0.024 / $0.112 |
| 80 | `openai/gpt-4.1` | `o200k_base` | `1,047,576` | Yes | $2.000 / $8.000 |
| 81 | `openai/gpt-4.1:batch` | `o200k_base` | `1,047,576` | Yes | $1.000 / $4.000 |
| 82 | `openai/gpt-4.1-mini` | `o200k_base` | `1,047,576` | Yes | $0.400 / $1.600 |
| 83 | `openai/gpt-4.1-mini:batch` | `o200k_base` | `1,047,576` | Yes | $0.200 / $0.800 |
| 84 | `openai/gpt-4.1-nano` | `o200k_base` | `1,047,576` | Yes | $0.100 / $0.400 |
| 85 | `openai/gpt-4o-2024-11-20` | `o200k_base` | `128,000` | Yes | $2.500 / $10.000 |
| 86 | `openai/gpt-4o-2024-08-06` | `o200k_base` | `128,000` | Yes | $2.500 / $10.000 |
| 87 | `openai/gpt-4o-mini` | `o200k_base` | `128,000` | Yes | $0.150 / $0.600 |
| 88 | `openai/gpt-4o-mini-2024-07-18` | `o200k_base` | `128,000` | Yes | $0.150 / $0.600 |
| 89 | `openai/gpt-4o-mini:batch` | `o200k_base` | `128,000` | Yes | $0.075 / $0.300 |
| 90 | `openai/gpt-4o` | `o200k_base` | `128,000` | Yes | $2.500 / $10.000 |
| 91 | `openai/gpt-4o-2024-05-13` | `o200k_base` | `128,000` | Yes | $5.000 / $15.000 |
| 92 | `openai/gpt-4o:batch` | `o200k_base` | `128,000` | Yes | $1.250 / $5.000 |

### `google` (53)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 93 | `google/lyria-4` | `gemini_sentence_piece` | `1,048,576` | No | $0.000 / $0.000 |
| 94 | `google/gemini-nano-banana-3` | `gemini_sentence_piece` | `131,072` | Yes | $1.500 / $7.500 |
| 95 | `google/gemini-4-neon` | `gemini_sentence_piece` | `1,048,576` | Yes | $3.000 / $15.000 |
| 96 | `google/gemini-4-neon:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.500 / $7.500 |
| 97 | `google/gemini-4-hydrogen` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.500 / $7.500 |
| 98 | `google/gemini-4-hydrogen:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.750 / $3.750 |
| 99 | `google/gemini-4-carbon` | `gemini_sentence_piece` | `1,048,576` | Yes | $4.000 / $20.000 |
| 100 | `google/gemini-4-carbon:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $2.000 / $10.000 |
| 101 | `google/gemini-omni-1.2-flash` | `gemini_sentence_piece` | `131,072` | Yes | $1.500 / $9.000 |
| 102 | `google/gemini-omni-1.1-flash` | `gemini_sentence_piece` | `131,072` | Yes | $1.500 / $9.000 |
| 103 | `google/gemini-4-argon` | `gemini_sentence_piece` | `1,048,576` | Yes | $4.000 / $20.000 |
| 104 | `google/gemini-4-argon:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $2.000 / $10.000 |
| 105 | `google/gemini-nano-banana-2.1` | `gemini_sentence_piece` | `65,536` | Yes | $1.500 / $7.500 |
| 106 | `google/gemini-nano-banana-2.1:batch` | `gemini_sentence_piece` | `65,536` | Yes | $0.750 / $3.750 |
| 107 | `google/gemini-3.8-flash` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.825 / $4.125 |
| 108 | `google/gemini-3.8-flash:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.375 / $1.875 |
| 109 | `google/gemini-3.7-flash` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.750 / $3.750 |
| 110 | `google/gemini-3.7-flash:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.375 / $1.875 |
| 111 | `google/gemini-3.6-flash` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.750 / $3.750 |
| 112 | `google/gemini-3.6-flash:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.375 / $1.875 |
| 113 | `google/gemini-3.5-flash-lite` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.300 / $2.500 |
| 114 | `google/gemini-3.5-flash-lite:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.150 / $1.250 |
| 115 | `google/gemini-3.1-flash-lite-image` | `gemini_sentence_piece` | `65,536` | Yes | $0.250 / $1.500 |
| 116 | `google/gemini-3.1-flash-lite-image:batch` | `gemini_sentence_piece` | `65,536` | Yes | $0.125 / $0.750 |
| 117 | `google/gemini-3.1-flash-image` | `gemini_sentence_piece` | `131,072` | Yes | $0.500 / $3.000 |
| 118 | `google/gemini-3-pro-image` | `gemini_sentence_piece` | `131,072` | Yes | $2.000 / $12.000 |
| 119 | `google/gemini-3.5-flash` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.500 / $9.000 |
| 120 | `google/gemini-3.5-flash:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.750 / $4.500 |
| 121 | `google/gemini-3.1-flash-lite` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.250 / $1.500 |
| 122 | `google/gemini-3.1-flash-lite:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.125 / $0.750 |
| 123 | `google/gemma-4-26b-a4b-it` | `gemma4_sentence_piece` | `262,144` | Yes | $0.090 / $0.270 |
| 124 | `google/gemma-4-26b-a4b-it:free` | `gemma4_sentence_piece` | `262,144` | Yes | $0.000 / $0.000 |
| 125 | `google/gemma-4-26b-a4b-it:tee` | `gemma4_sentence_piece` | `262,144` | Yes | $0.032 / $0.117 |
| 126 | `google/gemma-4-31b-it` | `gemma4_sentence_piece` | `262,144` | Yes | $0.200 / $0.400 |
| 127 | `google/gemma-4-31b-it:free` | `gemma4_sentence_piece` | `262,144` | Yes | $0.000 / $0.000 |
| 128 | `google/gemma-4-31b-it:tee` | `gemma4_sentence_piece` | `131,072` | Yes | $0.096 / $0.296 |
| 129 | `google/lyria-3-pro-preview` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.000 / $0.000 |
| 130 | `google/lyria-3-clip-preview` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.000 / $0.000 |
| 131 | `google/gemini-3.1-flash-lite-preview` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.250 / $1.500 |
| 132 | `google/gemini-3.1-flash-image-preview` | `gemini_sentence_piece` | `65,536` | Yes | $0.500 / $3.000 |
| 133 | `google/gemini-3.1-pro-preview-customtools` | `gemini_sentence_piece` | `1,048,576` | Yes | $2.000 / $12.000 |
| 134 | `google/gemini-3.1-pro-preview` | `gemini_sentence_piece` | `1,048,576` | Yes | $2.000 / $12.000 |
| 135 | `google/gemini-3.1-pro-preview:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.000 / $6.000 |
| 136 | `google/gemini-3-flash-preview` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.500 / $3.000 |
| 137 | `google/gemini-3-flash-preview:batch` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.250 / $1.500 |
| 138 | `google/gemini-3-pro-image-preview` | `gemini_sentence_piece` | `65,536` | Yes | $2.000 / $12.000 |
| 139 | `google/gemini-2.5-flash-image` | `gemini_sentence_piece` | `32,768` | Yes | $0.300 / $2.500 |
| 140 | `google/gemini-2.5-flash-lite` | `gemini_sentence_piece` | `1,048,576` | Yes | $0.100 / $0.400 |
| 141 | `google/gemini-2.5-pro-preview` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.250 / $10.000 |
| 142 | `google/gemma-3-4b-it` | `gemini_sentence_piece` | `131,072` | Yes | $0.050 / $0.100 |
| 143 | `google/gemma-3-12b-it` | `gemini_sentence_piece` | `131,072` | Yes | $0.050 / $0.150 |
| 144 | `google/gemma-3-27b-it` | `gemini_sentence_piece` | `131,072` | Yes | $0.080 / $0.160 |
| 145 | `google/gemma-2-27b-it` | `gemini_sentence_piece` | `8,192` | No | $0.650 / $0.650 |

### `qwen` (48)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 146 | `qwen/qwen3.8-flash-next` | `qwen35_bpe` | `262,144` | Yes | $0.150 / $0.500 |
| 147 | `qwen/qwen4-35b-a3b` | `qwen35_bpe` | `1,048,576` | Yes | $0.024 / $0.144 |
| 148 | `qwen/qwen4-35b-a3b:tee` | `qwen35_bpe` | `1,048,576` | Yes | $0.029 / $0.175 |
| 149 | `qwen/qwen4-max` | `qwen35_bpe` | `1,000,000` | Yes | $1.425 / $4.275 |
| 150 | `qwen/qwen3.8-max-prime` | `qwen35_bpe` | `1,000,000` | Yes | $4.000 / $12.000 |
| 151 | `qwen/qwen3.8-omni-flash` | `qwen35_bpe` | `1,000,000` | Yes | $0.150 / $0.470 |
| 152 | `qwen/qwen3.8-max-0902` | `qwen35_bpe` | `1,000,000` | Yes | $2.000 / $6.000 |
| 153 | `qwen/qwen3.8-max-0902:batch` | `qwen35_bpe` | `262,144` | Yes | $1.150 / $3.450 |
| 154 | `qwen/qwen3.8-flash` | `qwen35_bpe` | `1,000,000` | Yes | $0.150 / $0.470 |
| 155 | `qwen/qwen3.8-27b` | `qwen35_bpe` | `1,024,000` | Yes | $0.035 / $1.500 |
| 156 | `qwen/qwen3.8-27b:batch` | `qwen35_bpe` | `262,144` | Yes | $0.160 / $2.000 |
| 157 | `qwen/qwen3.8-27b:tee` | `qwen35_bpe` | `262,144` | Yes | $0.060 / $1.250 |
| 158 | `qwen/qwen3.8-2.4t-a95b` | `qwen35_bpe` | `1,000,000` | No | $2.000 / $6.000 |
| 159 | `qwen/qwen3.7-flash` | `qwen35_bpe` | `1,000,000` | Yes | $0.030 / $0.130 |
| 160 | `qwen/qwen3.7-plus` | `qwen35_bpe` | `1,000,000` | Yes | $0.320 / $1.280 |
| 161 | `qwen/qwen3.7-plus:batch` | `qwen35_bpe` | `262,144` | Yes | $0.230 / $0.920 |
| 162 | `qwen/qwen3.7-max` | `qwen35_bpe` | `1,000,000` | No | $1.475 / $4.425 |
| 163 | `qwen/qwen3.5-plus-20260420` | `qwen35_bpe` | `1,000,000` | Yes | $0.300 / $1.800 |
| 164 | `qwen/qwen3.6-flash` | `qwen35_bpe` | `1,000,000` | Yes | $0.188 / $1.125 |
| 165 | `qwen/qwen3.6-35b-a3b` | `qwen35_bpe` | `262,144` | Yes | $0.120 / $0.900 |
| 166 | `qwen/qwen3.6-27b` | `qwen35_bpe` | `262,144` | Yes | $0.320 / $3.200 |
| 167 | `qwen/qwen3.6-27b:tee` | `qwen35_bpe` | `262,144` | Yes | $0.249 / $2.430 |
| 168 | `qwen/qwen3.6-plus` | `qwen35_bpe` | `1,000,000` | Yes | $0.325 / $1.950 |
| 169 | `qwen/qwen3.5-9b` | `qwen35_bpe` | `262,144` | Yes | $0.085 / $0.125 |
| 170 | `qwen/qwen3.5-35b-a3b` | `qwen35_bpe` | `262,144` | Yes | $0.065 / $0.750 |
| 171 | `qwen/qwen3.5-27b` | `qwen35_bpe` | `262,144` | Yes | $0.260 / $2.600 |
| 172 | `qwen/qwen3.5-27b:tee` | `qwen35_bpe` | `262,144` | Yes | $0.180 / $1.500 |
| 173 | `qwen/qwen3.5-122b-a10b` | `qwen35_bpe` | `262,144` | Yes | $0.260 / $2.080 |
| 174 | `qwen/qwen3.5-flash-02-23` | `qwen35_bpe` | `1,000,000` | Yes | $0.065 / $0.260 |
| 175 | `qwen/qwen3.5-plus-02-15` | `qwen35_bpe` | `1,000,000` | Yes | $0.260 / $1.560 |
| 176 | `qwen/qwen3.5-397b-a17b` | `qwen35_bpe` | `262,144` | Yes | $0.600 / $3.600 |
| 177 | `qwen/qwen3-coder-next` | `qwen_bpe` | `262,144` | No | $0.120 / $0.800 |
| 178 | `qwen/qwen3-vl-8b-instruct` | `qwen_bpe` | `262,144` | Yes | $0.250 / $0.750 |
| 179 | `qwen/qwen3-vl-30b-a3b-instruct` | `qwen_bpe` | `262,144` | Yes | $0.150 / $0.600 |
| 180 | `qwen/qwen3-vl-235b-a22b-instruct` | `qwen_bpe` | `262,144` | Yes | $0.200 / $0.880 |
| 181 | `qwen/qwen3-coder-flash` | `qwen_bpe` | `1,000,000` | No | $0.195 / $0.975 |
| 182 | `qwen/qwen3-next-80b-a3b-instruct` | `qwen_bpe` | `262,144` | No | $0.090 / $1.100 |
| 183 | `qwen/qwen3-coder-30b-a3b-instruct` | `qwen_bpe` | `262,144` | No | $0.150 / $0.600 |
| 184 | `qwen/qwen3-30b-a3b-instruct-2507` | `qwen_bpe` | `262,144` | No | $0.100 / $0.300 |
| 185 | `qwen/qwen3-coder` | `qwen_bpe` | `262,144` | No | $0.300 / $1.000 |
| 186 | `qwen/qwen3-235b-a22b-2507` | `qwen_bpe` | `262,144` | No | $0.090 / $0.550 |
| 187 | `qwen/qwen3-30b-a3b` | `qwen_bpe` | `40,960` | No | $0.120 / $0.500 |
| 188 | `qwen/qwen3-14b` | `qwen_bpe` | `40,960` | No | $0.120 / $0.240 |
| 189 | `qwen/qwen3-32b` | `qwen_bpe` | `131,072` | No | $0.080 / $0.280 |
| 190 | `qwen/qwen2.5-vl-72b-instruct` | `qwen_bpe` | `128,000` | Yes | $0.800 / $1.000 |
| 191 | `qwen/qwen-plus` | `qwen_bpe` | `1,000,000` | No | $0.260 / $0.780 |
| 192 | `qwen/qwen-2.5-coder-32b-instruct` | `qwen_bpe` | `32,768` | No | $0.660 / $1.000 |
| 193 | `qwen/qwen-2.5-72b-instruct` | `qwen_bpe` | `32,768` | No | $0.360 / $0.400 |

### `anthropic` (34)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 194 | `anthropic/claude-fable-5.2` | `claude_bpe` | `1,000,000` | Yes | $8.000 / $40.000 |
| 195 | `anthropic/claude-fable-5.2:batch` | `claude_bpe` | `1,000,000` | Yes | $4.000 / $20.000 |
| 196 | `anthropic/claude-mythos-5.2` | `claude_bpe` | `1,000,000` | Yes | $8.000 / $40.000 |
| 197 | `anthropic/claude-mythos-5` | `claude_bpe` | `1,000,000` | Yes | $10.000 / $50.000 |
| 198 | `anthropic/claude-mythos-5.1` | `claude_bpe` | `1,000,000` | Yes | $10.000 / $50.000 |
| 199 | `anthropic/claude-haiku-5.5` | `claude_bpe` | `1,000,000` | Yes | $0.100 / $0.500 |
| 200 | `anthropic/claude-haiku-5.5:batch` | `claude_bpe` | `1,000,000` | Yes | $0.050 / $0.250 |
| 201 | `anthropic/claude-sonnet-5.5` | `claude_bpe` | `1,000,000` | Yes | $2.000 / $10.000 |
| 202 | `anthropic/claude-sonnet-5.5:batch` | `claude_bpe` | `1,000,000` | Yes | $1.000 / $5.000 |
| 203 | `anthropic/claude-opus-5.5` | `claude_bpe` | `1,000,000` | Yes | $4.000 / $20.000 |
| 204 | `anthropic/claude-opus-5.5:batch` | `claude_bpe` | `1,000,000` | Yes | $2.000 / $10.000 |
| 205 | `anthropic/claude-fable-5.1` | `claude_bpe` | `1,000,000` | Yes | $10.000 / $50.000 |
| 206 | `anthropic/claude-fable-5.1:batch` | `claude_bpe` | `1,000,000` | Yes | $5.000 / $25.000 |
| 207 | `anthropic/claude-opus-5` | `claude_bpe` | `1,000,000` | Yes | $5.000 / $25.000 |
| 208 | `anthropic/claude-opus-5:batch` | `claude_bpe` | `1,000,000` | Yes | $2.500 / $12.500 |
| 209 | `anthropic/claude-sonnet-5` | `claude_bpe` | `1,000,000` | Yes | $2.000 / $10.000 |
| 210 | `anthropic/claude-sonnet-5:batch` | `claude_bpe` | `1,000,000` | Yes | $1.000 / $5.000 |
| 211 | `anthropic/claude-fable-5` | `claude_bpe` | `1,000,000` | Yes | $10.000 / $50.000 |
| 212 | `anthropic/claude-fable-5:batch` | `claude_bpe` | `1,000,000` | Yes | $5.000 / $25.000 |
| 213 | `anthropic/claude-opus-4.8` | `claude_bpe` | `1,000,000` | Yes | $5.000 / $25.000 |
| 214 | `anthropic/claude-opus-4.8:batch` | `claude_bpe` | `1,000,000` | Yes | $2.500 / $12.500 |
| 215 | `anthropic/claude-opus-4.7` | `claude_bpe` | `1,000,000` | Yes | $5.000 / $25.000 |
| 216 | `anthropic/claude-opus-4.7:batch` | `claude_bpe` | `1,000,000` | Yes | $2.500 / $12.500 |
| 217 | `anthropic/claude-sonnet-4.6` | `claude_bpe` | `1,000,000` | Yes | $3.000 / $15.000 |
| 218 | `anthropic/claude-sonnet-4.6:batch` | `claude_bpe` | `1,000,000` | Yes | $1.500 / $7.500 |
| 219 | `anthropic/claude-opus-4.6` | `claude_bpe` | `1,000,000` | Yes | $5.000 / $25.000 |
| 220 | `anthropic/claude-opus-4.6:batch` | `claude_bpe` | `1,000,000` | Yes | $2.500 / $12.500 |
| 221 | `anthropic/claude-opus-4.5` | `claude_bpe` | `200,000` | Yes | $5.000 / $25.000 |
| 222 | `anthropic/claude-opus-4.5:batch` | `claude_bpe` | `200,000` | Yes | $2.500 / $12.500 |
| 223 | `anthropic/claude-haiku-4.5` | `claude_bpe` | `200,000` | Yes | $1.000 / $5.000 |
| 224 | `anthropic/claude-haiku-4.5:batch` | `claude_bpe` | `200,000` | Yes | $0.500 / $2.500 |
| 225 | `anthropic/claude-sonnet-4.5` | `claude_bpe` | `1,000,000` | Yes | $3.000 / $15.000 |
| 226 | `anthropic/claude-opus-4.1` | `claude_bpe` | `200,000` | Yes | $15.000 / $75.000 |
| 227 | `anthropic/claude-opus-4.1:batch` | `claude_bpe` | `200,000` | Yes | $7.500 / $37.500 |

### `z-ai` (23)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 228 | `z-ai/glm-5.4` | `glm_bpe` | `1,048,576` | Yes | $1.400 / $4.400 |
| 229 | `z-ai/glm-5.3-flashx-legal` | `glm_bpe` | `1,048,576` | Yes | $0.370 / $1.250 |
| 230 | `z-ai/glm-5.3-prime` | `glm_bpe` | `1,000,000` | No | $1.680 / $5.280 |
| 231 | `z-ai/glm-5.3-flashx` | `glm_bpe` | `1,048,576` | Yes | $0.370 / $1.250 |
| 232 | `z-ai/glm-5.3-flash` | `glm_bpe` | `1,048,576` | Yes | $0.074 / $0.240 |
| 233 | `z-ai/glm-5.3-flash:batch` | `glm_bpe` | `1,048,576` | Yes | $0.023 / $0.068 |
| 234 | `z-ai/glm-5.3-flash:tee` | `glm_bpe` | `1,048,576` | Yes | $0.080 / $0.500 |
| 235 | `z-ai/glm-5.3` | `glm_bpe` | `1,048,576` | No | $0.070 / $1.400 |
| 236 | `z-ai/glm-5.3:batch` | `glm_bpe` | `1,048,576` | No | $0.280 / $1.249 |
| 237 | `z-ai/glm-5.3:free` | `glm_bpe` | `1,048,576` | No | $0.000 / $0.000 |
| 238 | `z-ai/glm-5.2` | `glm_bpe` | `1,048,576` | No | $0.620 / $2.420 |
| 239 | `z-ai/glm-5.1` | `glm_bpe` | `204,800` | No | $1.400 / $4.400 |
| 240 | `z-ai/glm-5.1:tee` | `glm_bpe` | `202,752` | No | $0.940 / $2.950 |
| 241 | `z-ai/glm-5v-turbo` | `glm_bpe` | `202,752` | Yes | $1.200 / $4.000 |
| 242 | `z-ai/glm-5-turbo` | `glm_bpe` | `202,752` | No | $1.200 / $4.000 |
| 243 | `z-ai/glm-5` | `glm_bpe` | `204,800` | No | $1.000 / $3.200 |
| 244 | `z-ai/glm-4.7-flash` | `glm_bpe` | `131,072` | No | $0.060 / $0.400 |
| 245 | `z-ai/glm-4.7` | `glm_bpe` | `202,752` | No | $0.400 / $1.750 |
| 246 | `z-ai/glm-4.6v` | `glm4_bpe` | `131,072` | Yes | $0.300 / $0.900 |
| 247 | `z-ai/glm-4.6` | `glm4_bpe` | `202,752` | No | $0.500 / $2.000 |
| 248 | `z-ai/glm-4.5v` | `glm4_bpe` | `65,536` | Yes | $0.600 / $1.800 |
| 249 | `z-ai/glm-4.5` | `glm4_bpe` | `131,072` | No | $0.600 / $2.200 |
| 250 | `z-ai/glm-4.5-air` | `glm4_bpe` | `131,072` | No | $0.200 / $1.100 |

### `deepseek` (20)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 251 | `deepseek/deepseek-v4.1-flash-1214` | `deep_seek_bpe` | `1,048,576` | Yes | $0.150 / $0.600 |
| 252 | `deepseek/deepseek-v4.1-flash-1214:batch` | `deep_seek_bpe` | `1,048,576` | Yes | $0.050 / $0.200 |
| 253 | `deepseek/deepseek-v4.1-flash-1017` | `deep_seek_bpe` | `1,048,576` | Yes | $0.045 / $0.250 |
| 254 | `deepseek/deepseek-v4.1-flash-1017:batch` | `deep_seek_bpe` | `1,048,576` | Yes | $0.035 / $0.149 |
| 255 | `deepseek/deepseek-v4.1-flash-1017:tee` | `deep_seek_bpe` | `1,048,576` | Yes | $0.300 / $1.200 |
| 256 | `deepseek/deepseek-v4.1-flash` | `deep_seek_bpe` | `1,048,576` | Yes | $0.050 / $0.480 |
| 257 | `deepseek/deepseek-v4.1-flash:batch` | `deep_seek_bpe` | `1,048,576` | Yes | $0.050 / $0.150 |
| 258 | `deepseek/deepseek-v4-flash-vision-exp` | `deep_seek_bpe` | `1,048,576` | Yes | $0.216 / $0.647 |
| 259 | `deepseek/deepseek-v4-pro-0813` | `deep_seek_bpe` | `1,048,576` | No | $0.660 / $1.980 |
| 260 | `deepseek/deepseek-v4-flash-0731` | `deep_seek_bpe` | `1,048,576` | No | $0.060 / $0.180 |
| 261 | `deepseek/deepseek-v4-flash-0731:batch` | `deep_seek_bpe` | `1,048,576` | No | $0.048 / $0.144 |
| 262 | `deepseek/deepseek-v4-pro` | `deep_seek_bpe` | `1,048,576` | No | $0.560 / $1.500 |
| 263 | `deepseek/deepseek-v4-flash` | `deep_seek_bpe` | `1,048,576` | No | $0.090 / $0.180 |
| 264 | `deepseek/deepseek-v3.2` | `deep_seek_bpe` | `163,840` | No | $0.280 / $0.420 |
| 265 | `deepseek/deepseek-v3.2-exp` | `deep_seek_bpe` | `163,840` | No | $0.270 / $0.410 |
| 266 | `deepseek/deepseek-v3.1-terminus` | `deep_seek_bpe` | `163,840` | No | $0.270 / $1.000 |
| 267 | `deepseek/deepseek-chat-v3.1` | `deep_seek_bpe` | `163,840` | No | $0.250 / $0.950 |
| 268 | `deepseek/deepseek-r1-0528` | `deep_seek_bpe` | `163,840` | No | $0.500 / $2.150 |
| 269 | `deepseek/deepseek-chat-v3-0324` | `deep_seek_bpe` | `163,840` | No | $0.250 / $1.000 |
| 270 | `deepseek/deepseek-chat` | `deep_seek_bpe` | `128,000` | No | $0.270 / $1.100 |

### `mistralai` (19)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 271 | `mistralai/pixtral-large-2502` | `mistral_tekken` | `128,000` | Yes | $2.000 / $6.000 |
| 272 | `mistralai/mistral-large-4-0` | `mistral_large4_bpe` | `1,048,576` | Yes | $0.700 / $2.100 |
| 273 | `mistralai/mistral-medium-3-5` | `mistral_tekken` | `262,144` | Yes | $1.500 / $7.500 |
| 274 | `mistralai/mistral-medium-3-5:batch` | `mistral_tekken` | `262,144` | Yes | $0.750 / $3.750 |
| 275 | `mistralai/mistral-small-2603` | `mistral_tekken` | `262,144` | Yes | $0.150 / $0.600 |
| 276 | `mistralai/mistral-small-2603:batch` | `mistral_tekken` | `262,144` | Yes | $0.075 / $0.300 |
| 277 | `mistralai/ministral-14b-2512` | `mistral_tekken` | `262,144` | Yes | $0.200 / $0.200 |
| 278 | `mistralai/ministral-8b-2512` | `mistral_tekken` | `262,144` | Yes | $0.150 / $0.150 |
| 279 | `mistralai/ministral-8b-2512:batch` | `mistral_tekken` | `262,144` | Yes | $0.075 / $0.075 |
| 280 | `mistralai/ministral-3b-2512` | `mistral_tekken` | `131,072` | Yes | $0.100 / $0.100 |
| 281 | `mistralai/mistral-large-2512` | `mistral_tekken` | `262,144` | Yes | $0.500 / $1.500 |
| 282 | `mistralai/mistral-large-2512:batch` | `mistral_tekken` | `262,144` | Yes | $0.250 / $0.750 |
| 283 | `mistralai/voxtral-small-24b-2507` | `mistral_tekken` | `32,768` | No | $0.100 / $0.300 |
| 284 | `mistralai/codestral-2508` | `mistral_tekken` | `256,000` | No | $0.300 / $0.900 |
| 285 | `mistralai/codestral-2508:batch` | `mistral_tekken` | `256,000` | No | $0.150 / $0.450 |
| 286 | `mistralai/mistral-small-3.2-24b-instruct` | `mistral_tekken` | `131,072` | Yes | $0.075 / $0.200 |
| 287 | `mistralai/mistral-small-3.1-24b-instruct` | `mistral_tekken` | `128,000` | Yes | $0.351 / $0.555 |
| 288 | `mistralai/mistral-small-24b-instruct-2501` | `mistral_tekken` | `32,768` | No | $0.050 / $0.080 |
| 289 | `mistralai/mistral-nemo` | `mistral_tekken` | `131,072` | No | $0.029 / $0.030 |

### `meta` (11)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 290 | `meta/muse-ember-1.1` | `llama4_bpe` | `1,048,576` | Yes | $0.070 / $0.350 |
| 291 | `meta/muse-ember` | `llama4_bpe` | `1,048,576` | Yes | $0.100 / $0.500 |
| 292 | `meta/muse-spark-open` | `llama4_bpe` | `1,048,576` | Yes | $1.250 / $4.250 |
| 293 | `meta/muse-wonder` | `llama4_bpe` | `1,048,576` | Yes | $4.000 / $20.000 |
| 294 | `meta/muse-spark-1.3-contributor` | `llama4_bpe` | `1,048,576` | Yes | $0.100 / $0.200 |
| 295 | `meta/muse-spark-1.3` | `llama4_bpe` | `1,048,576` | Yes | $1.250 / $4.250 |
| 296 | `meta/muse-spark-1.2-contributor` | `llama4_bpe` | `1,048,576` | Yes | $0.100 / $0.200 |
| 297 | `meta/muse-glimmer-30b` | `llama4_bpe` | `131,072` | Yes | $0.130 / $0.900 |
| 298 | `meta/muse-glimmer-30b:batch` | `llama4_bpe` | `131,072` | Yes | $0.240 / $0.960 |
| 299 | `meta/muse-spark-1.2` | `llama4_bpe` | `1,048,576` | Yes | $1.250 / $4.250 |
| 300 | `meta/muse-spark-1.1` | `llama4_bpe` | `1,048,576` | Yes | $1.250 / $4.250 |

### `nvidia` (10)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 301 | `nvidia/nemotron-3.5-super-vl` | `mistral_tekken` | `1,048,576` | Yes | $0.150 / $0.470 |
| 302 | `nvidia/nemotron-3.5-super-vl:free` | `mistral_tekken` | `1,000,000` | Yes | $0.000 / $0.000 |
| 303 | `nvidia/nemotron-3.5-lightning` | `mistral_tekken` | `1,048,576` | No | $0.030 / $0.150 |
| 304 | `nvidia/nemotron-3.5-lightning:free` | `mistral_tekken` | `1,000,000` | No | $0.000 / $0.000 |
| 305 | `nvidia/nemotron-3-ultra-550b-a55b` | `mistral_tekken` | `262,144` | No | $0.500 / $2.200 |
| 306 | `nvidia/nemotron-3-ultra-550b-a55b:free` | `mistral_tekken` | `1,000,000` | No | $0.000 / $0.000 |
| 307 | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | `mistral_tekken` | `256,000` | Yes | $0.000 / $0.000 |
| 308 | `nvidia/nemotron-3-super-120b-a12b` | `mistral_tekken` | `262,144` | No | $0.075 / $0.400 |
| 309 | `nvidia/nemotron-3-nano-30b-a3b` | `mistral_tekken` | `262,144` | No | $0.060 / $0.240 |
| 310 | `nvidia/switchyard` | `llama3_bpe` | `1,000,000` | No | $0.000 / $0.000 |

### `x-ai` (9)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 311 | `x-ai/grok-4.7` | `grok_sentence_piece` | `500,000` | Yes | $2.000 / $6.000 |
| 312 | `x-ai/grok-4.7:batch` | `grok_sentence_piece` | `500,000` | Yes | $1.600 / $4.800 |
| 313 | `x-ai/grok-4.6` | `grok_sentence_piece` | `500,000` | Yes | $2.000 / $6.000 |
| 314 | `x-ai/grok-4.6:batch` | `grok_sentence_piece` | `500,000` | Yes | $1.600 / $4.800 |
| 315 | `x-ai/grok-4.5` | `grok_sentence_piece` | `500,000` | Yes | $2.000 / $6.000 |
| 316 | `x-ai/grok-4.3` | `grok_sentence_piece` | `1,000,000` | Yes | $1.250 / $2.500 |
| 317 | `x-ai/grok-4.3:batch` | `grok_sentence_piece` | `1,000,000` | Yes | $1.000 / $2.000 |
| 318 | `x-ai/grok-4.20-multi-agent` | `grok_sentence_piece` | `2,000,000` | Yes | $1.250 / $2.500 |
| 319 | `x-ai/grok-4.20` | `grok_sentence_piece` | `2,000,000` | Yes | $1.250 / $2.500 |

### `meta-llama` (7)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 320 | `meta-llama/llama-guard-4-12b` | `llama4_bpe` | `163,840` | Yes | $0.180 / $0.180 |
| 321 | `meta-llama/llama-4-maverick` | `llama4_bpe` | `524,288` | Yes | $0.350 / $1.000 |
| 322 | `meta-llama/llama-4-scout` | `llama4_bpe` | `1,310,720` | Yes | $0.100 / $0.300 |
| 323 | `meta-llama/llama-3.3-70b-instruct` | `llama3_bpe` | `131,072` | Yes | $0.120 / $0.300 |
| 324 | `meta-llama/llama-3.2-3b-instruct` | `llama3_bpe` | `131,072` | No | $0.050 / $0.330 |
| 325 | `meta-llama/llama-3.1-70b-instruct` | `llama3_bpe` | `131,072` | No | $0.720 / $0.720 |
| 326 | `meta-llama/llama-3.1-8b-instruct` | `llama3_bpe` | `131,072` | No | $0.050 / $0.080 |

### `moonshotai` (7)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 327 | `moonshotai/kimi-k3.1-pro` | `kimi_tiktoken` | `1,048,576` | Yes | $0.210 / $8.100 |
| 328 | `moonshotai/kimi-k3.1-pro:batch` | `kimi_tiktoken` | `1,048,576` | Yes | $0.372 / $5.583 |
| 329 | `moonshotai/kimi-k3` | `kimi_tiktoken` | `1,048,576` | Yes | $0.192 / $15.900 |
| 330 | `moonshotai/kimi-k3:batch` | `kimi_tiktoken` | `1,048,576` | Yes | $2.280 / $11.400 |
| 331 | `moonshotai/kimi-k2.7-code` | `kimi_tiktoken` | `262,144` | Yes | $0.630 / $3.500 |
| 332 | `moonshotai/kimi-k2.6` | `kimi_tiktoken` | `262,144` | Yes | $0.650 / $3.410 |
| 333 | `moonshotai/kimi-k2.5` | `kimi_tiktoken` | `262,144` | No | $0.500 / $2.500 |

### `openrouter` (7)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 334 | `openrouter/auto` | `o200k_base` | `2,000,000` | Yes | $0.000 / $0.000 |
| 335 | `openrouter/auto-code` | `o200k_base` | `2,000,000` | Yes | $0.000 / $0.000 |
| 336 | `openrouter/auto-beta` | `o200k_base` | `2,000,000` | Yes | $0.000 / $0.000 |
| 337 | `openrouter/fusion` | `o200k_base` | `1,000,000` | No | $0.000 / $0.000 |
| 338 | `openrouter/pareto-code` | `o200k_base` | `2,000,000` | No | $0.000 / $0.000 |
| 339 | `openrouter/free` | `o200k_base` | `200,000` | Yes | $0.000 / $0.000 |
| 340 | `openrouter/bodybuilder` | `o200k_base` | `128,000` | No | $0.000 / $0.000 |

### `aion-labs` (6)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 341 | `aion-labs/aion-3.5-mini` | `llama3_bpe` | `262,144` | No | $0.700 / $1.400 |
| 342 | `aion-labs/aion-3.5` | `llama3_bpe` | `262,144` | No | $3.000 / $6.000 |
| 343 | `aion-labs/aion-3.0-mini` | `llama3_bpe` | `131,072` | No | $0.700 / $1.400 |
| 344 | `aion-labs/aion-3.0` | `llama3_bpe` | `131,072` | No | $3.000 / $6.000 |
| 345 | `aion-labs/aion-2.0` | `llama3_bpe` | `131,072` | No | $0.800 / $1.600 |
| 346 | `aion-labs/aion-rp-llama-3.1-8b` | `llama3_bpe` | `32,768` | No | $0.800 / $1.600 |

### `amazon` (6)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 347 | `amazon/ergo-1.0` | `ergo_sentence_piece` | `1,048,576` | No | $1.000 / $3.000 |
| 348 | `amazon/ergo-1.0:tee` | `ergo_sentence_piece` | `1,048,576` | No | $0.637 / $1.988 |
| 349 | `amazon/nova-2-lite-v1` | `o200k_base` | `1,000,000` | Yes | $0.330 / $2.750 |
| 350 | `amazon/nova-lite-v1` | `o200k_base` | `300,000` | Yes | $0.060 / $0.240 |
| 351 | `amazon/nova-micro-v1` | `o200k_base` | `128,000` | No | $0.035 / $0.140 |
| 352 | `amazon/nova-pro-v1` | `o200k_base` | `300,000` | Yes | $0.800 / $3.200 |

### `minimax` (6)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 353 | `minimax/minimax-m4` | `mini_max_bpe` | `1,000,000` | Yes | $0.800 / $3.100 |
| 354 | `minimax/minimax-m3.1-flash` | `mini_max_bpe` | `1,048,576` | Yes | $0.075 / $0.300 |
| 355 | `minimax/minimax-m3` | `mini_max_bpe` | `1,048,576` | Yes | $0.300 / $1.200 |
| 356 | `minimax/minimax-m3:batch` | `mini_max_bpe` | `524,288` | Yes | $0.224 / $0.880 |
| 357 | `minimax/minimax-m2.7` | `mini_max_bpe` | `196,608` | No | $0.600 / $1.800 |
| 358 | `minimax/minimax-m2.5` | `mini_max_bpe` | `65,536` | No | $0.300 / $1.200 |

### `thinkingmachines` (6)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 359 | `thinkingmachines/inkling-2-mini` | `inkling2_bpe` | `1,048,576` | Yes | $0.075 / $0.300 |
| 360 | `thinkingmachines/inkling-2-mini:tee` | `inkling2_bpe` | `262,144` | Yes | $0.024 / $0.097 |
| 361 | `thinkingmachines/inkling-2-small` | `inkling2_bpe` | `1,048,576` | Yes | $0.150 / $0.500 |
| 362 | `thinkingmachines/inkling-small` | `o200k_base` | `524,288` | Yes | $0.450 / $1.200 |
| 363 | `thinkingmachines/inkling-small:batch` | `o200k_base` | `524,288` | Yes | $0.360 / $0.960 |
| 364 | `thinkingmachines/inkling` | `o200k_base` | `1,048,576` | Yes | $1.200 / $5.000 |

### `cohere` (5)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 365 | `cohere/command-a-plus` | `cohere_plus_bpe` | `192,000` | Yes | $0.300 / $1.500 |
| 366 | `cohere/command-a` | `cohere_bpe` | `256,000` | No | $2.500 / $10.000 |
| 367 | `cohere/command-r7b-12-2024` | `cohere_bpe` | `128,000` | No | $0.037 / $0.150 |
| 368 | `cohere/command-r-08-2024` | `cohere_bpe` | `128,000` | No | $0.150 / $0.600 |
| 369 | `cohere/command-r-plus-08-2024` | `cohere_bpe` | `128,000` | No | $2.500 / $10.000 |

### `inclusionai` (5)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 370 | `inclusionai/lingsante-3.1-air-vl` | `ling_bpe` | `131,072` | Yes | $0.120 / $0.360 |
| 371 | `inclusionai/ling-3.2-air` | `ling_bpe` | `262,144` | Yes | $0.500 / $1.000 |
| 372 | `inclusionai/ling-3.2-flash` | `ling_bpe` | `262,144` | Yes | $0.300 / $0.900 |
| 373 | `inclusionai/ling-3.1-flash` | `ling_bpe` | `1,048,576` | No | $0.075 / $0.225 |
| 374 | `inclusionai/ling-3.0-flash` | `ling_bpe` | `262,144` | No | $0.021 / $0.063 |

### `perplexity` (5)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 375 | `perplexity/sonar-pro-search` | `llama3_bpe` | `200,000` | Yes | $3.000 / $15.000 |
| 376 | `perplexity/sonar-reasoning-pro` | `deep_seek_bpe` | `128,000` | Yes | $2.000 / $8.000 |
| 377 | `perplexity/sonar-pro` | `llama3_bpe` | `200,000` | Yes | $3.000 / $15.000 |
| 378 | `perplexity/sonar-deep-research` | `llama3_bpe` | `128,000` | No | $2.000 / $8.000 |
| 379 | `perplexity/sonar` | `llama3_bpe` | `127,072` | Yes | $1.000 / $1.000 |

### `tencent` (5)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 380 | `tencent/hy4-flash` | `hy4_bpe` | `1,048,576` | Yes | $0.070 / $0.281 |
| 381 | `tencent/hy4` | `hy4_bpe` | `1,048,576` | Yes | $0.417 / $1.250 |
| 382 | `tencent/hy-mt2-1.8b` | `hy_mt2_bpe` | `8,192` | No | $0.044 / $0.177 |
| 383 | `tencent/hy-mt2-30b-a3b` | `hy_mt2_bpe` | `8,192` | No | $0.074 / $0.295 |
| 384 | `tencent/hy-mt2-7b` | `hunyuan_bpe` | `8,192` | No | $0.074 / $0.295 |

### `~google` (5)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 385 | `~google/gemini-hydrogen-latest` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.500 / $7.500 |
| 386 | `~google/gemini-carbon-latest` | `gemini_sentence_piece` | `1,048,576` | Yes | $4.000 / $20.000 |
| 387 | `~google/gemini-neon-latest` | `gemini_sentence_piece` | `1,048,576` | Yes | $3.000 / $15.000 |
| 388 | `~google/gemini-pro-latest` | `gemini_sentence_piece` | `1,048,576` | Yes | $4.000 / $20.000 |
| 389 | `~google/gemini-flash-latest` | `gemini_sentence_piece` | `1,048,576` | Yes | $1.500 / $7.500 |

### `~openai` (5)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 390 | `~openai/gpt-astra-latest` | `o200k_base` | `1,050,000` | Yes | $8.000 / $40.000 |
| 391 | `~openai/gpt-sol-latest` | `o200k_base` | `1,050,000` | Yes | $2.000 / $10.000 |
| 392 | `~openai/gpt-terra-latest` | `o200k_base` | `1,050,000` | Yes | $1.000 / $5.000 |
| 393 | `~openai/gpt-luna-latest` | `o200k_base` | `1,050,000` | Yes | $0.100 / $0.500 |
| 394 | `~openai/gpt-mini-latest` | `o200k_base` | `400,000` | Yes | $0.750 / $4.500 |

### `morph` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 395 | `morph/morph-v3-large` | `o200k_base` | `262,144` | No | $0.900 / $1.900 |
| 396 | `morph/morph-v3-large:batch` | `o200k_base` | `262,144` | No | $0.450 / $0.950 |
| 397 | `morph/morph-v3-fast` | `o200k_base` | `262,144` | No | $0.800 / $1.200 |
| 398 | `morph/morph-v3-fast:batch` | `o200k_base` | `81,920` | No | $0.400 / $0.600 |

### `sakana` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 399 | `sakana/fugu-ultra-v2` | `qwen_bpe` | `1,000,000` | Yes | $5.000 / $30.000 |
| 400 | `sakana/fugu-max` | `qwen_bpe` | `1,000,000` | Yes | $2.000 / $6.000 |
| 401 | `sakana/sakana-namazu` | `qwen_bpe` | `262,144` | Yes | $1.900 / $6.000 |
| 402 | `sakana/fugu-ultra` | `qwen_bpe` | `1,000,000` | Yes | $5.000 / $30.000 |

### `scaledown` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 403 | `scaledown/toolcall-fast:free` | `llama3_bpe` | `100,000` | No | $0.000 / $0.000 |
| 404 | `scaledown/toolcall:free` | `llama3_bpe` | `1,000,000` | No | $0.000 / $0.000 |
| 405 | `scaledown/summarize` | `llama3_bpe` | `1,000,000` | Yes | $0.040 / $0.000 |
| 406 | `scaledown/extract` | `llama3_bpe` | `1,000,000` | Yes | $0.040 / $0.000 |

### `xiaomi` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 407 | `xiaomi/mimo-v2.6-flash-mopd` | `qwen_bpe` | `1,048,576` | Yes | $0.500 / $1.000 |
| 408 | `xiaomi/mimo-v2.6-pro-ultraspeed` | `qwen_bpe` | `1,048,576` | Yes | $4.350 / $8.700 |
| 409 | `xiaomi/mimo-v2.6-flash` | `qwen_bpe` | `1,048,576` | Yes | $0.140 / $0.280 |
| 410 | `xiaomi/mimo-v2.6-pro` | `qwen_bpe` | `1,048,576` | Yes | $0.435 / $0.870 |

### `~anthropic` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 411 | `~anthropic/claude-fable-latest` | `claude_bpe` | `1,000,000` | Yes | $8.000 / $40.000 |
| 412 | `~anthropic/claude-haiku-latest` | `claude_bpe` | `1,000,000` | Yes | $0.100 / $0.500 |
| 413 | `~anthropic/claude-sonnet-latest` | `claude_bpe` | `1,000,000` | Yes | $2.000 / $10.000 |
| 414 | `~anthropic/claude-opus-latest` | `claude_bpe` | `1,000,000` | Yes | $4.000 / $20.000 |

### `~deepseek` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 415 | `~deepseek/deepseek-pro-latest` | `deep_seek_bpe` | `1,048,576` | No | $0.660 / $1.980 |
| 416 | `~deepseek/deepseek-flash-latest` | `deep_seek_bpe` | `1,048,576` | Yes | $0.150 / $0.600 |
| 417 | `~deepseek/deepseek-flash-latest:tee` | `deep_seek_bpe` | `1,048,576` | Yes | $0.300 / $1.200 |
| 418 | `~deepseek/deepseek-v4-flash-latest` | `deep_seek_bpe` | `1,048,576` | No | $0.060 / $0.180 |

### `~z-ai` (4)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 419 | `~z-ai/glm-flash-latest` | `glm_bpe` | `1,048,576` | Yes | $0.074 / $0.240 |
| 420 | `~z-ai/glm-flash-latest:tee` | `glm_bpe` | `1,048,576` | Yes | $0.080 / $0.500 |
| 421 | `~z-ai/glm-latest` | `glm_bpe` | `1,048,576` | Yes | $1.400 / $4.400 |
| 422 | `~z-ai/glm-latest:free` | `glm_bpe` | `1,048,576` | No | $0.000 / $0.000 |

### `bytedance-seed` (3)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 423 | `bytedance-seed/seed-2-1-turbo` | `qwen_bpe` | `262,144` | Yes | $0.500 / $2.500 |
| 424 | `bytedance-seed/seed-2.0-lite` | `qwen_bpe` | `262,144` | Yes | $0.250 / $2.000 |
| 425 | `bytedance-seed/seed-2.0-mini` | `qwen_bpe` | `262,144` | Yes | $0.100 / $0.400 |

### `liquid` (3)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 426 | `liquid/lfm-3-1.7b` | `lfm3_bpe` | `262,144` | No | $0.080 / $0.200 |
| 427 | `liquid/lfm-3-1.7b:free` | `lfm3_bpe` | `262,144` | No | $0.000 / $0.000 |
| 428 | `liquid/lfm-2.5-24b-a2b` | `lfm3_bpe` | `128,000` | No | $0.050 / $0.700 |

### `thedrummer` (3)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 429 | `thedrummer/cydonia-24b-v4.1` | `mistral_tekken` | `131,072` | No | $0.300 / $0.500 |
| 430 | `thedrummer/skyfall-36b-v2` | `mistral_tekken` | `32,768` | No | $0.550 / $0.800 |
| 431 | `thedrummer/unslopnemo-12b` | `mistral_tekken` | `1,024,000` | No | $0.400 / $0.400 |

### `upstage` (3)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 432 | `upstage/solar-mini-4-5` | `solar_sentence_piece` | `524,288` | No | $0.030 / $0.120 |
| 433 | `upstage/solar-pro-4-contributor` | `solar_sentence_piece` | `524,288` | No | $0.090 / $0.360 |
| 434 | `upstage/solar-pro4` | `solar_sentence_piece` | `524,288` | No | $0.150 / $0.600 |

### `baidu` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 435 | `baidu/ernie-5.5-flash-preview` | `ernie55_bpe` | `1,024,000` | No | $0.280 / $1.130 |
| 436 | `baidu/ernie-light-dt-1.0-intl` | `ernie55_bpe` | `1,024,000` | No | $1.130 / $3.940 |

### `inference-net` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 437 | `inference-net/schematron-v2-turbo` | `granite_bpe` | `128,000` | No | $0.030 / $0.150 |
| 438 | `inference-net/schematron-v2-small` | `llama3_bpe` | `128,000` | No | $0.050 / $0.230 |

### `perceptron` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 439 | `perceptron/perceptron-mk1.5` | `o200k_base` | `36,864` | Yes | $0.150 / $1.500 |
| 440 | `perceptron/perceptron-mk1` | `o200k_base` | `32,768` | Yes | $0.150 / $1.500 |

### `prism-ml` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 441 | `prism-ml/ternary-bonsai-2-9b` | `qwen_bpe` | `262,144` | Yes | $0.080 / $0.130 |
| 442 | `prism-ml/ternary-bonsai-2-27b` | `qwen_bpe` | `262,144` | Yes | $0.075 / $0.500 |

### `rekaai` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 443 | `rekaai/reka-edge` | `cl100k_base` | `16,384` | Yes | $0.100 / $0.100 |
| 444 | `rekaai/reka-flash-3` | `cl100k_base` | `65,536` | No | $0.100 / $0.200 |

### `relace` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 445 | `relace/relace-search` | `o200k_base` | `256,000` | No | $1.000 / $3.000 |
| 446 | `relace/relace-apply-3` | `o200k_base` | `256,000` | No | $0.850 / $1.250 |

### `stepfun` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 447 | `stepfun/step-5` | `deep_seek_bpe` | `1,048,576` | Yes | $1.000 / $2.700 |
| 448 | `stepfun/step-3.7-flash` | `deep_seek_bpe` | `256,000` | Yes | $0.200 / $1.150 |

### `~moonshotai` (2)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 449 | `~moonshotai/kimi-pro-latest` | `kimi_tiktoken` | `1,048,576` | Yes | $0.210 / $8.100 |
| 450 | `~moonshotai/kimi-latest` | `kimi_tiktoken` | `1,048,576` | Yes | $0.192 / $15.900 |

### `bytedance` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 451 | `bytedance/ui-tars-1.5-7b` | `qwen_bpe` | `128,000` | Yes | $0.100 / $0.200 |

### `cognitivecomputations` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 452 | `cognitivecomputations/dolphin-mistral-24b-venice-edition` | `mistral_tekken` | `128,000` | No | $0.200 / $0.900 |

### `elorian` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 453 | `elorian/glimpse` | `o200k_base` | `262,144` | Yes | $0.600 / $3.000 |

### `fireworks` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 454 | `fireworks/ember-1` | `o200k_base` | `1,048,576` | Yes | $3.000 / $15.000 |

### `gryphe` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 455 | `gryphe/mythomax-l2-13b` | `llama2_sentence_piece` | `4,096` | No | $0.080 / $0.110 |

### `ibm-granite` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 456 | `ibm-granite/granite-4.2-8b` | `granite4_bpe` | `131,072` | No | $0.060 / $0.150 |

### `juice` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 457 | `juice/juice-1` | `o200k_base` | `32,000` | Yes | $4.000 / $22.000 |

### `kt` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 458 | `kt/midm-k-3.0-pro` | `o200k_base` | `261,795` | No | $0.200 / $0.800 |

### `microsoft` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 459 | `microsoft/phi-4` | `cl100k_base` | `16,384` | No | $0.070 / $0.140 |

### `motif-technologies` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 460 | `motif-technologies/motif-3` | `motif_bpe` | `262,144` | No | $0.300 / $1.200 |

### `nousresearch` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 461 | `nousresearch/hermes-4-405b` | `llama3_bpe` | `131,072` | No | $1.000 / $3.000 |

### `particle-ai` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 462 | `particle-ai/particle-1` | `o200k_base` | `1,048,576` | Yes | $0.070 / $0.500 |

### `radixark` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 463 | `radixark/daisyrose-27b` | `qwen35_bpe` | `262,144` | Yes | $0.150 / $1.875 |

### `recursive` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 464 | `recursive/flint-v1.1:free` | `flint_bpe` | `262,144` | No | $0.000 / $0.000 |

### `reflection` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 465 | `reflection/beam-1.0-501b-a23b` | `qwen_bpe` | `1,048,576` | No | $0.300 / $1.000 |

### `ricursiveai` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 466 | `ricursiveai/ripple-65b-preview` | `cl100k_base` | `131,072` | No | $0.200 / $0.600 |

### `sao10k` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 467 | `sao10k/l3-lunaris-8b` | `llama3_bpe` | `8,192` | No | $0.040 / $0.050 |

### `tngtech` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 468 | `tngtech/deepseek-r1t2-chimera` | `deep_seek_bpe` | `131,072` | No | $1.000 / $2.625 |

### `typesafe` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 469 | `typesafe/jev-router` | `o200k_base` | `1,000,000` | Yes | $0.000 / $0.000 |

### `writer` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 470 | `writer/palmyra-x5` | `o200k_base` | `1,040,000` | No | $0.600 / $6.000 |

### `~recursive` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 471 | `~recursive/flint-latest:free` | `flint_bpe` | `262,144` | No | $0.000 / $0.000 |

### `~unbiased` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 472 | `~unbiased/pareto-latest` | `o200k_base` | `262,144` | Yes | $0.000 / $0.000 |

### `~x-ai` (1)

| # | OpenRouter Model ID (`--model`) | Tokenizer Family | Context Window | Vision | Input / Output (per 1M) |
| ---: | :--- | :--- | ---: | :---: | ---: |
| 473 | `~x-ai/grok-latest` | `grok_sentence_piece` | `500,000` | Yes | $2.000 / $6.000 |

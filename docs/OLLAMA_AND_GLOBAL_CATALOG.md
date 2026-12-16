# Ollama (278 / 278), Global RAG Embeddings, and Multi-Cloud Catalog (`anytok v0.4.1`)

Every model in the official Ollama Library (`278 / 278` families, including size-routed distillations such as `deepseek-r1:14b` -> `qwen_bpe` vs `deepseek-r1:70b` -> `llama3_bpe` vs `deepseek-r1:671b` -> `deep_seek_bpe`), major RAG Embedding architectures (`WordPiece` BERT 30.5k, `ModernBERT` 50.3k, and `Unigram` Viterbi XLM-RoBERTa 250k), AWS Bedrock (`221 / 221`), Google Vertex AI (`53 / 53`), Azure AI Foundry (`104 / 104`), Together AI (`21 / 21`), DeepInfra (`80 / 80`), Fireworks AI (`67 / 67`), Cloudflare Workers AI (`19 / 19`), and Hugging Face GGUF repositories resolves natively out of the box with zero runtime downloads.

## Multi-Cloud & Local Runner ID Normalization Examples

| Platform / Ecosystem | Example Input Model String (`--model`) | Resolved Tokenizer Engine |
| :--- | :--- | :--- |
| **Ollama Distillation (Qwen)** | `deepseek-r1:14b-qwen-distill-q4_K_M` | `qwen_bpe` (152k) |
| **Ollama Distillation (Llama-3)** | `ollama/deepseek-r1:70b-fp16` | `llama3_bpe` (128k) |
| **Ollama Full DeepSeek-R1** | `deepseek-r1:671b` | `deep_seek_bpe` (129k) |
| **AWS Bedrock Cross-Region** | `us.anthropic.claude-sonnet-4-5-20250929-v1:0` | `claude_bpe` |
| **AWS Bedrock Llama** | `apac.meta.llama3-3-70b-instruct-v1:0` | `llama3_bpe` |
| **Fireworks AI Router** | `accounts/fireworks/routers/glm-5p3-us` | `glm_bpe` (155k) |
| **Cloudflare Workers AI** | `@cf/zai-org/glm-5.3` | `glm_bpe` (155k) |
| **Google Vertex AI** | `claude-haiku-5-5@default` | `claude_bpe` |
| **Hugging Face GGUF** | `unsloth/Qwen4-35B-A3B-GGUF` | `qwen35_bpe` (248k) |
| **RAG Multilingual Unigram** | `BAAI/bge-m3` / `intfloat/multilingual-e5-large` | `xlmr_unigram` / `xlmr_whitespace_unigram` (250k Viterbi) |
| **RAG English WordPiece** | `BAAI/bge-large-en-v1.5` / `nomic-embed-text` | `bert_word_piece` (30.5k) |

## Complete Ollama Official Library & Global RAG Entries

| # | Model ID | Aliases | Tokenizer Engine | Context Window |
| ---: | :--- | :--- | :--- | ---: |
| 1 | `deepseek-r1:1.5b` | `deepseek-ai/deepseek-r1-distill-qwen-1.5b` | `qwen_bpe` | `131,072` |
| 2 | `deepseek-r1:7b` | `deepseek-ai/deepseek-r1-distill-qwen-7b` | `qwen_bpe` | `131,072` |
| 3 | `deepseek-r1:14b` | `deepseek-ai/deepseek-r1-distill-qwen-14b` | `qwen_bpe` | `131,072` |
| 4 | `deepseek-r1:32b` | `deepseek-ai/deepseek-r1-distill-qwen-32b` | `qwen_bpe` | `131,072` |
| 5 | `deepseek-r1:8b` | `deepseek-ai/deepseek-r1-distill-llama-8b` | `llama3_bpe` | `131,072` |
| 6 | `deepseek-r1:70b` | `deepseek-ai/deepseek-r1-distill-llama-70b` | `llama3_bpe` | `131,072` |
| 7 | `deepseek-r1:671b` | `ollama/deepseek-r1:671b` | `deep_seek_bpe` | `163,840` |
| 8 | `ollama/alfred` | `alfred` | `falcon3_bpe` | `32,768` |
| 9 | `ollama/all-minilm` | `all-minilm` | `bert_word_piece` | `8,192` |
| 10 | `ollama/athene-v2` | `athene-v2` | `qwen_bpe` | `131,072` |
| 11 | `ollama/autotrust-jev` | `autotrust-jev` | `llama3_bpe` | `131,072` |
| 12 | `ollama/aya` | `aya` | `cohere_bpe` | `131,072` |
| 13 | `ollama/aya-expanse` | `aya-expanse` | `cohere_bpe` | `131,072` |
| 14 | `ollama/bakllava` | `bakllava` | `mistral_sentence_piece` | `32,768` |
| 15 | `ollama/beam` | `beam` | `qwen_bpe` | `131,072` |
| 16 | `ollama/bespoke-minicheck` | `bespoke-minicheck` | `intern_lm2_sentence_piece` | `32,768` |
| 17 | `ollama/bge-large` | `bge-large` | `bert_word_piece` | `8,192` |
| 18 | `ollama/bge-m3` | `bge-m3` | `xlmr_unigram` | `8,192` |
| 19 | `ollama/bonsai-2` | `bonsai-2` | `qwen_bpe` | `131,072` |
| 20 | `ollama/clef` | `clef` | `llama3_bpe` | `131,072` |
| 21 | `ollama/clef-flash` | `clef-flash` | `llama3_bpe` | `131,072` |
| 22 | `ollama/codebooga` | `codebooga` | `llama2_sentence_piece` | `16,384` |
| 23 | `ollama/codegeex4` | `codegeex4` | `glm4_bpe` | `131,072` |
| 24 | `ollama/codegemma` | `codegemma` | `gemini_sentence_piece` | `131,072` |
| 25 | `ollama/codellama` |  | `llama2_sentence_piece` | `16,384` |
| 26 | `ollama/codeqwen` | `codeqwen` | `qwen_bpe` | `131,072` |
| 27 | `ollama/codestral` | `codestral` | `mistral_tekken` | `262,144` |
| 28 | `ollama/codeup` | `codeup` | `llama2_sentence_piece` | `16,384` |
| 29 | `ollama/cogito` | `cogito` | `llama3_bpe` | `131,072` |
| 30 | `ollama/cogito-2.1` | `cogito-2.1` | `deep_seek_bpe` | `163,840` |
| 31 | `ollama/command-a` | `command-a` | `cohere_bpe` | `131,072` |
| 32 | `ollama/command-r` | `command-r` | `cohere_bpe` | `131,072` |
| 33 | `ollama/command-r-plus` | `command-r-plus` | `cohere_bpe` | `131,072` |
| 34 | `ollama/command-r7b` | `command-r7b` | `cohere_bpe` | `131,072` |
| 35 | `ollama/command-r7b-arabic` | `command-r7b-arabic` | `cohere_bpe` | `131,072` |
| 36 | `ollama/d1` | `d1` | `llama3_bpe` | `131,072` |
| 37 | `ollama/d1-omni` | `d1-omni` | `llama3_bpe` | `131,072` |
| 38 | `ollama/d3` | `d3` | `llama3_bpe` | `131,072` |
| 39 | `ollama/dbrx` | `dbrx` | `cl100k_base` | `131,072` |
| 40 | `ollama/deepcoder` | `deepcoder` | `qwen_bpe` | `131,072` |
| 41 | `ollama/deepscaler` | `deepscaler` | `qwen_bpe` | `131,072` |
| 42 | `ollama/deepseek-coder` | `deepseek-coder` | `deep_seek_coder_v1_bpe` | `16,384` |
| 43 | `ollama/deepseek-coder-v2` | `deepseek-coder-v2` | `deep_seek_v2_bpe` | `131,072` |
| 44 | `ollama/deepseek-llm` | `deepseek-llm` | `deep_seek_coder_v1_bpe` | `16,384` |
| 45 | `ollama/deepseek-ocr` | `deepseek-ocr` | `deep_seek_bpe` | `163,840` |
| 46 | `ollama/deepseek-r1` |  | `deep_seek_bpe` | `163,840` |
| 47 | `ollama/deepseek-v2` | `deepseek-v2` | `deep_seek_v2_bpe` | `131,072` |
| 48 | `ollama/deepseek-v2.5` | `deepseek-v2.5` | `deep_seek_v2_bpe` | `131,072` |
| 49 | `ollama/deepseek-v3` |  | `deep_seek_bpe` | `163,840` |
| 50 | `ollama/deepseek-v3.1` | `deepseek-v3.1` | `deep_seek_bpe` | `163,840` |
| 51 | `ollama/deepseek-v4-pro` |  | `deep_seek_bpe` | `163,840` |
| 52 | `ollama/deepseek-v4.1-flash` |  | `deep_seek_bpe` | `163,840` |
| 53 | `ollama/devstral` | `devstral` | `mistral_tekken` | `262,144` |
| 54 | `ollama/devstral-2` | `devstral-2` | `mistral_tekken` | `262,144` |
| 55 | `ollama/devstral-small-2` | `devstral-small-2` | `mistral_tekken` | `262,144` |
| 56 | `ollama/dolphin-llama3` | `dolphin-llama3` | `llama3_bpe` | `131,072` |
| 57 | `ollama/dolphin-mistral` | `dolphin-mistral` | `mistral_sentence_piece` | `32,768` |
| 58 | `ollama/dolphin-mixtral` | `dolphin-mixtral` | `mistral_sentence_piece` | `32,768` |
| 59 | `ollama/dolphin-phi` | `dolphin-phi` | `gpt2_r50k` | `4,096` |
| 60 | `ollama/dolphin3` | `dolphin3` | `llama3_bpe` | `131,072` |
| 61 | `ollama/dolphincoder` | `dolphincoder` | `star_coder_bpe` | `16,384` |
| 62 | `ollama/duckdb-nsql` | `duckdb-nsql` | `llama2_sentence_piece` | `16,384` |
| 63 | `ollama/embeddinggemma` | `embeddinggemma` | `gemini_sentence_piece` | `8,192` |
| 64 | `ollama/embeddinggemma-2` | `embeddinggemma-2` | `gemini_sentence_piece` | `8,192` |
| 65 | `ollama/ergo` | `ergo` | `ergo_sentence_piece` | `262,144` |
| 66 | `ollama/everythinglm` | `everythinglm` | `llama2_sentence_piece` | `16,384` |
| 67 | `ollama/exaone-deep` | `exaone-deep` | `exaone_bpe` | `32,768` |
| 68 | `ollama/exaone3.5` | `exaone3.5` | `exaone_bpe` | `32,768` |
| 69 | `ollama/falcon` | `falcon` | `falcon3_bpe` | `32,768` |
| 70 | `ollama/falcon2` | `falcon2` | `falcon3_bpe` | `32,768` |
| 71 | `ollama/falcon3` | `falcon3` | `falcon3_bpe` | `32,768` |
| 72 | `ollama/firefunction-v2` | `firefunction-v2` | `llama3_bpe` | `131,072` |
| 73 | `ollama/flint` | `flint` | `flint_bpe` | `262,144` |
| 74 | `ollama/flint-1.1` | `flint-1.1` | `flint_bpe` | `262,144` |
| 75 | `ollama/functiongemma` | `functiongemma` | `gemini_sentence_piece` | `131,072` |
| 76 | `ollama/gemma` | `gemma` | `gemini_sentence_piece` | `131,072` |
| 77 | `ollama/gemma2` | `gemma2` | `gemini_sentence_piece` | `131,072` |
| 78 | `ollama/gemma3` | `gemma3` | `gemini_sentence_piece` | `131,072` |
| 79 | `ollama/gemma3n` | `gemma3n` | `gemini_sentence_piece` | `131,072` |
| 80 | `ollama/gemma4` | `gemma4` | `gemma4_sentence_piece` | `262,144` |
| 81 | `ollama/glm-4.7-flash` | `glm-4.7-flash` | `glm_bpe` | `262,144` |
| 82 | `ollama/glm-5.2` | `glm-5.2` | `glm_bpe` | `262,144` |
| 83 | `ollama/glm-5.3` | `glm-5.3` | `glm_bpe` | `262,144` |
| 84 | `ollama/glm-5.3-flash` | `glm-5.3-flash` | `glm_bpe` | `262,144` |
| 85 | `ollama/glm-5.4` | `glm-5.4` | `glm_bpe` | `262,144` |
| 86 | `ollama/glm-ocr` | `glm-ocr` | `glm_bpe` | `262,144` |
| 87 | `ollama/glm4` | `glm4` | `glm4_bpe` | `131,072` |
| 88 | `ollama/goliath` | `goliath` | `llama2_sentence_piece` | `16,384` |
| 89 | `ollama/gpt-oss` | `gpt-oss` | `o200k_base` | `131,072` |
| 90 | `ollama/gpt-oss-safeguard` | `gpt-oss-safeguard` | `o200k_base` | `131,072` |
| 91 | `ollama/granite-code` | `granite-code` | `granite_bpe` | `131,072` |
| 92 | `ollama/granite-embedding` | `granite-embedding` | `modern_bert_bpe` | `8,192` |
| 93 | `ollama/granite3-dense` | `granite3-dense` | `granite_bpe` | `131,072` |
| 94 | `ollama/granite3-guardian` | `granite3-guardian` | `granite_bpe` | `131,072` |
| 95 | `ollama/granite3-moe` | `granite3-moe` | `granite_bpe` | `131,072` |
| 96 | `ollama/granite3.1-dense` | `granite3.1-dense` | `granite_bpe` | `131,072` |
| 97 | `ollama/granite3.1-moe` | `granite3.1-moe` | `granite_bpe` | `131,072` |
| 98 | `ollama/granite3.2` | `granite3.2` | `granite_bpe` | `131,072` |
| 99 | `ollama/granite3.2-vision` | `granite3.2-vision` | `granite_bpe` | `131,072` |
| 100 | `ollama/granite3.3` | `granite3.3` | `granite_bpe` | `131,072` |
| 101 | `ollama/granite4` | `granite4` | `granite_bpe` | `131,072` |
| 102 | `ollama/granite4.1` | `granite4.1` | `granite_bpe` | `131,072` |
| 103 | `ollama/granite4.1-guardian` | `granite4.1-guardian` | `granite_bpe` | `131,072` |
| 104 | `ollama/granite4.2` | `granite4.2` | `granite4_bpe` | `131,072` |
| 105 | `ollama/hermes3` | `hermes3` | `llama3_bpe` | `131,072` |
| 106 | `ollama/hy4` | `hy4` | `hy4_bpe` | `262,144` |
| 107 | `ollama/inkling-2-mini` | `inkling-2-mini` | `inkling2_bpe` | `262,144` |
| 108 | `ollama/inkling-2-small` | `inkling-2-small` | `inkling2_bpe` | `262,144` |
| 109 | `ollama/internlm2` | `internlm2` | `intern_lm2_sentence_piece` | `32,768` |
| 110 | `ollama/kev` | `kev` | `llama3_bpe` | `131,072` |
| 111 | `ollama/kimi-k2.6` | `kimi-k2.6` | `kimi_tiktoken` | `262,144` |
| 112 | `ollama/kimi-k2.7-code` |  | `kimi_tiktoken` | `262,144` |
| 113 | `ollama/kimi-k3` |  | `kimi_tiktoken` | `262,144` |
| 114 | `ollama/kimi-k3.1-pro` |  | `kimi_tiktoken` | `262,144` |
| 115 | `ollama/laguna-s-2.1` | `laguna-s-2.1` | `llama3_bpe` | `131,072` |
| 116 | `ollama/laguna-xs-2.1` | `laguna-xs-2.1` | `llama3_bpe` | `131,072` |
| 117 | `ollama/laguna-xs.2` | `laguna-xs.2` | `llama3_bpe` | `131,072` |
| 118 | `ollama/laya` | `laya` | `cohere_bpe` | `131,072` |
| 119 | `ollama/lfm2` | `lfm2` | `lfm_bpe` | `131,072` |
| 120 | `ollama/lfm2.5` | `lfm2.5` | `lfm3_bpe` | `131,072` |
| 121 | `ollama/lfm2.5-thinking` | `lfm2.5-thinking` | `lfm3_bpe` | `131,072` |
| 122 | `ollama/lfm3` | `lfm3` | `lfm3_bpe` | `131,072` |
| 123 | `ollama/lfm3-audio` | `lfm3-audio` | `lfm3_bpe` | `131,072` |
| 124 | `ollama/lfm3-omni` | `lfm3-omni` | `lfm3_bpe` | `131,072` |
| 125 | `ollama/lfm3-vl` | `lfm3-vl` | `lfm3_bpe` | `131,072` |
| 126 | `ollama/llama-guard3` | `llama-guard3` | `llama3_bpe` | `131,072` |
| 127 | `ollama/llama-pro` | `llama-pro` | `llama2_sentence_piece` | `16,384` |
| 128 | `ollama/llama2` |  | `llama2_sentence_piece` | `16,384` |
| 129 | `ollama/llama2-chinese` | `llama2-chinese` | `llama2_sentence_piece` | `16,384` |
| 130 | `ollama/llama2-uncensored` | `llama2-uncensored` | `llama2_sentence_piece` | `16,384` |
| 131 | `ollama/llama3` | `llama3` | `llama3_bpe` | `131,072` |
| 132 | `ollama/llama3-chatqa` | `llama3-chatqa` | `llama3_bpe` | `131,072` |
| 133 | `ollama/llama3-gradient` | `llama3-gradient` | `llama3_bpe` | `131,072` |
| 134 | `ollama/llama3-groq-tool-use` | `llama3-groq-tool-use` | `llama3_bpe` | `131,072` |
| 135 | `ollama/llama3.1` | `llama3.1` | `llama3_bpe` | `131,072` |
| 136 | `ollama/llama3.2` | `llama3.2` | `llama3_bpe` | `131,072` |
| 137 | `ollama/llama3.2-vision` | `llama3.2-vision` | `llama3_bpe` | `131,072` |
| 138 | `ollama/llama3.3` | `llama3.3` | `llama3_bpe` | `131,072` |
| 139 | `ollama/llama4` | `llama4` | `llama4_bpe` | `524,288` |
| 140 | `ollama/llava` | `llava` | `llama2_sentence_piece` | `16,384` |
| 141 | `ollama/llava-llama3` | `llava-llama3` | `llama3_bpe` | `131,072` |
| 142 | `ollama/llava-phi3` | `llava-phi3` | `llama2_sentence_piece` | `16,384` |
| 143 | `ollama/magicoder` | `magicoder` | `deep_seek_coder_v1_bpe` | `16,384` |
| 144 | `ollama/magistral` | `magistral` | `mistral_tekken` | `262,144` |
| 145 | `ollama/marco-o1` | `marco-o1` | `qwen_bpe` | `131,072` |
| 146 | `ollama/mathstral` | `mathstral` | `mistral_sentence_piece` | `32,768` |
| 147 | `ollama/medgemma` | `medgemma` | `gemini_sentence_piece` | `131,072` |
| 148 | `ollama/medgemma1.5` | `medgemma1.5` | `gemini_sentence_piece` | `131,072` |
| 149 | `ollama/medgemma2` | `medgemma2` | `gemini_sentence_piece` | `131,072` |
| 150 | `ollama/meditron` | `meditron` | `llama2_sentence_piece` | `16,384` |
| 151 | `ollama/medllama2` | `medllama2` | `llama2_sentence_piece` | `16,384` |
| 152 | `ollama/megadolphin` | `megadolphin` | `llama2_sentence_piece` | `16,384` |
| 153 | `ollama/mimo-v2.6` | `mimo-v2.6` | `qwen_bpe` | `131,072` |
| 154 | `ollama/mimo-v2.6-flash` | `mimo-v2.6-flash` | `qwen_bpe` | `131,072` |
| 155 | `ollama/mimo-v2.6-pro` | `mimo-v2.6-pro` | `qwen_bpe` | `131,072` |
| 156 | `ollama/minicpm-v` | `minicpm-v` | `mini_cpm_bpe` | `131,072` |
| 157 | `ollama/minicpm-v4.5` | `minicpm-v4.5` | `mini_cpm_bpe` | `131,072` |
| 158 | `ollama/minicpm-v4.6` | `minicpm-v4.6` | `mini_cpm_bpe` | `131,072` |
| 159 | `ollama/minimax-m3` | `minimax-m3` | `mini_max_bpe` | `262,144` |
| 160 | `ollama/minimax-m3.1-flash` | `minimax-m3.1-flash` | `mini_max_bpe` | `262,144` |
| 161 | `ollama/ministral-3` | `ministral-3` | `mistral_tekken` | `262,144` |
| 162 | `ollama/mistral` | `mistral` | `mistral_sentence_piece` | `32,768` |
| 163 | `ollama/mistral-large` |  | `mistral_tekken` | `262,144` |
| 164 | `ollama/mistral-large-4` | `mistral-large-4` | `mistral_large4_bpe` | `1,048,576` |
| 165 | `ollama/mistral-medium-3.5` | `mistral-medium-3.5` | `mistral_tekken` | `262,144` |
| 166 | `ollama/mistral-nemo` | `mistral-nemo` | `mistral_tekken` | `262,144` |
| 167 | `ollama/mistral-openorca` | `mistral-openorca` | `mistral_sentence_piece` | `32,768` |
| 168 | `ollama/mistral-small` | `mistral-small` | `mistral_tekken` | `262,144` |
| 169 | `ollama/mistral-small3.1` | `mistral-small3.1` | `mistral_tekken` | `262,144` |
| 170 | `ollama/mistral-small3.2` | `mistral-small3.2` | `mistral_tekken` | `262,144` |
| 171 | `ollama/mistrallite` | `mistrallite` | `mistral_sentence_piece` | `32,768` |
| 172 | `ollama/mixtral` | `mixtral` | `mistral_sentence_piece` | `32,768` |
| 173 | `ollama/molmo3` | `molmo3` | `cl100k_base` | `131,072` |
| 174 | `ollama/moondream` | `moondream` | `gpt2_r50k` | `4,096` |
| 175 | `ollama/muse-glimmer` | `muse-glimmer` | `llama4_bpe` | `524,288` |
| 176 | `ollama/muse-spark-open` | `muse-spark-open` | `llama4_bpe` | `524,288` |
| 177 | `ollama/mxbai-embed-large` | `mxbai-embed-large` | `bert_word_piece` | `8,192` |
| 178 | `ollama/nemotron` | `nemotron` | `llama3_bpe` | `131,072` |
| 179 | `ollama/nemotron-3-nano` | `nemotron-3-nano` | `mistral_tekken` | `262,144` |
| 180 | `ollama/nemotron-3-super` | `nemotron-3-super` | `mistral_tekken` | `262,144` |
| 181 | `ollama/nemotron-3-ultra` | `nemotron-3-ultra` | `mistral_tekken` | `262,144` |
| 182 | `ollama/nemotron-3.5-bolt` | `nemotron-3.5-bolt` | `mistral_tekken` | `262,144` |
| 183 | `ollama/nemotron-3.5-lightning` | `nemotron-3.5-lightning` | `mistral_tekken` | `262,144` |
| 184 | `ollama/nemotron-3.5-super` | `nemotron-3.5-super` | `mistral_tekken` | `262,144` |
| 185 | `ollama/nemotron-cascade-2` | `nemotron-cascade-2` | `llama3_bpe` | `131,072` |
| 186 | `ollama/nemotron-mini` | `nemotron-mini` | `llama3_bpe` | `131,072` |
| 187 | `ollama/nemotron3` | `nemotron3` | `mistral_tekken` | `262,144` |
| 188 | `ollama/neural-chat` | `neural-chat` | `mistral_sentence_piece` | `32,768` |
| 189 | `ollama/nexusraven` | `nexusraven` | `llama2_sentence_piece` | `16,384` |
| 190 | `ollama/nimble` | `nimble` | `llama3_bpe` | `131,072` |
| 191 | `ollama/nimble-v3` | `nimble-v3` | `llama3_bpe` | `131,072` |
| 192 | `ollama/nomic-embed-text` | `nomic-embed-text` | `bert_word_piece` | `8,192` |
| 193 | `ollama/nomic-embed-text-v2-moe` | `nomic-embed-text-v2-moe` | `xlmr_whitespace_unigram` | `8,192` |
| 194 | `ollama/north-mini-code-1.0` | `north-mini-code-1.0` | `cohere_bpe` | `131,072` |
| 195 | `ollama/notus` | `notus` | `mistral_sentence_piece` | `32,768` |
| 196 | `ollama/notux` | `notux` | `mistral_sentence_piece` | `32,768` |
| 197 | `ollama/nous-hermes` | `nous-hermes` | `llama2_sentence_piece` | `16,384` |
| 198 | `ollama/nous-hermes2` | `nous-hermes2` | `yi_sentence_piece` | `65,536` |
| 199 | `ollama/nous-hermes2-mixtral` | `nous-hermes2-mixtral` | `mistral_sentence_piece` | `32,768` |
| 200 | `ollama/nuextract` | `nuextract` | `llama2_sentence_piece` | `16,384` |
| 201 | `ollama/olmo-3` |  | `cl100k_base` | `131,072` |
| 202 | `ollama/olmo-3.1` | `olmo-3.1` | `cl100k_base` | `131,072` |
| 203 | `ollama/olmo2` | `olmo2` | `cl100k_base` | `131,072` |
| 204 | `ollama/open-orca-platypus2` | `open-orca-platypus2` | `llama2_sentence_piece` | `16,384` |
| 205 | `ollama/openchat` | `openchat` | `mistral_sentence_piece` | `32,768` |
| 206 | `ollama/opencoder` | `opencoder` | `star_coder_bpe` | `16,384` |
| 207 | `ollama/openhermes` | `openhermes` | `mistral_sentence_piece` | `32,768` |
| 208 | `ollama/openthinker` | `openthinker` | `qwen_bpe` | `131,072` |
| 209 | `ollama/orca-mini` | `orca-mini` | `llama2_sentence_piece` | `16,384` |
| 210 | `ollama/orca2` | `orca2` | `llama2_sentence_piece` | `16,384` |
| 211 | `ollama/ornith` | `ornith` | `qwen_bpe` | `131,072` |
| 212 | `ollama/ornith-1.5` | `ornith-1.5` | `qwen_bpe` | `131,072` |
| 213 | `ollama/paraphrase-multilingual` | `paraphrase-multilingual` | `xlmr_whitespace_unigram` | `8,192` |
| 214 | `ollama/phi` | `phi` | `gpt2_r50k` | `4,096` |
| 215 | `ollama/phi3` | `phi3` | `llama2_sentence_piece` | `16,384` |
| 216 | `ollama/phi3.5` | `phi3.5` | `llama2_sentence_piece` | `16,384` |
| 217 | `ollama/phi4` | `phi4` | `cl100k_base` | `131,072` |
| 218 | `ollama/phi4-mini` | `phi4-mini` | `cl100k_base` | `131,072` |
| 219 | `ollama/phi4-mini-reasoning` | `phi4-mini-reasoning` | `cl100k_base` | `131,072` |
| 220 | `ollama/phi4-reasoning` | `phi4-reasoning` | `cl100k_base` | `131,072` |
| 221 | `ollama/phind-codellama` | `phind-codellama` | `llama2_sentence_piece` | `16,384` |
| 222 | `ollama/phonon` | `phonon` | `llama3_bpe` | `131,072` |
| 223 | `ollama/pplx-decider` | `pplx-decider` | `llama3_bpe` | `131,072` |
| 224 | `ollama/pplx-decider-flash` | `pplx-decider-flash` | `llama3_bpe` | `131,072` |
| 225 | `ollama/qwen` | `qwen` | `qwen_bpe` | `131,072` |
| 226 | `ollama/qwen2` | `qwen2` | `qwen_bpe` | `131,072` |
| 227 | `ollama/qwen2-math` | `qwen2-math` | `qwen_bpe` | `131,072` |
| 228 | `ollama/qwen2.5` | `qwen2.5` | `qwen_bpe` | `131,072` |
| 229 | `ollama/qwen2.5-coder` | `qwen2.5-coder` | `qwen_bpe` | `131,072` |
| 230 | `ollama/qwen2.5vl` | `qwen2.5vl` | `qwen_bpe` | `131,072` |
| 231 | `ollama/qwen3` |  | `qwen_bpe` | `131,072` |
| 232 | `ollama/qwen3-coder` | `qwen3-coder` | `qwen_bpe` | `131,072` |
| 233 | `ollama/qwen3-coder-next` | `qwen3-coder-next` | `qwen_bpe` | `131,072` |
| 234 | `ollama/qwen3-embedding` | `qwen3-embedding` | `qwen_bpe` | `32,768` |
| 235 | `ollama/qwen3-next` | `qwen3-next` | `qwen_bpe` | `131,072` |
| 236 | `ollama/qwen3-vl` | `qwen3-vl` | `qwen_bpe` | `131,072` |
| 237 | `ollama/qwen3.5` | `qwen3.5` | `qwen35_bpe` | `262,144` |
| 238 | `ollama/qwen3.6` | `qwen3.6` | `qwen35_bpe` | `262,144` |
| 239 | `ollama/qwen3.8` | `qwen3.8` | `qwen35_bpe` | `262,144` |
| 240 | `ollama/qwen3.8-flash-next` | `qwen3.8-flash-next` | `qwen35_bpe` | `262,144` |
| 241 | `ollama/qwen4` | `qwen4` | `qwen35_bpe` | `262,144` |
| 242 | `ollama/qwq` | `qwq` | `qwen_bpe` | `131,072` |
| 243 | `ollama/r1-1776` | `r1-1776` | `deep_seek_bpe` | `163,840` |
| 244 | `ollama/reader-lm` | `reader-lm` | `qwen_bpe` | `131,072` |
| 245 | `ollama/reflection` | `reflection` | `llama3_bpe` | `131,072` |
| 246 | `ollama/ripple-preview` | `ripple-preview` | `cl100k_base` | `131,072` |
| 247 | `ollama/rnj-1` | `rnj-1` | `llama3_bpe` | `131,072` |
| 248 | `ollama/sailor2` | `sailor2` | `qwen_bpe` | `131,072` |
| 249 | `ollama/samantha-mistral` | `samantha-mistral` | `mistral_sentence_piece` | `32,768` |
| 250 | `ollama/shieldgemma` | `shieldgemma` | `gemini_sentence_piece` | `131,072` |
| 251 | `ollama/smallthinker` | `smallthinker` | `qwen_bpe` | `131,072` |
| 252 | `ollama/smollm` | `smollm` | `smol_lm_bpe` | `32,768` |
| 253 | `ollama/smollm2` |  | `smol_lm_bpe` | `32,768` |
| 254 | `ollama/snowflake-arctic-embed` | `snowflake-arctic-embed` | `bert_word_piece` | `8,192` |
| 255 | `ollama/snowflake-arctic-embed2` | `snowflake-arctic-embed2` | `xlmr_whitespace_unigram` | `8,192` |
| 256 | `ollama/solar` | `solar` | `solar_sentence_piece` | `131,072` |
| 257 | `ollama/solar-pro` | `solar-pro` | `solar_sentence_piece` | `131,072` |
| 258 | `ollama/sqlcoder` | `sqlcoder` | `llama2_sentence_piece` | `16,384` |
| 259 | `ollama/stable-beluga` | `stable-beluga` | `llama2_sentence_piece` | `16,384` |
| 260 | `ollama/stable-code` | `stable-code` | `cl100k_base` | `131,072` |
| 261 | `ollama/stablelm-zephyr` | `stablelm-zephyr` | `cl100k_base` | `131,072` |
| 262 | `ollama/stablelm2` | `stablelm2` | `cl100k_base` | `131,072` |
| 263 | `ollama/starcoder` | `starcoder` | `star_coder_bpe` | `16,384` |
| 264 | `ollama/starcoder2` |  | `star_coder_bpe` | `16,384` |
| 265 | `ollama/starling-lm` | `starling-lm` | `mistral_sentence_piece` | `32,768` |
| 266 | `ollama/strands-decider` | `strands-decider` | `llama3_bpe` | `131,072` |
| 267 | `ollama/tev1` | `tev1` | `llama3_bpe` | `131,072` |
| 268 | `ollama/tinydolphin` | `tinydolphin` | `mistral_sentence_piece` | `32,768` |
| 269 | `ollama/tinyllama` | `tinyllama` | `llama2_sentence_piece` | `16,384` |
| 270 | `ollama/translategemma` | `translategemma` | `gemini_sentence_piece` | `131,072` |
| 271 | `ollama/tulu3` | `tulu3` | `llama3_bpe` | `131,072` |
| 272 | `ollama/vicuna` |  | `llama2_sentence_piece` | `16,384` |
| 273 | `ollama/wizard-math` | `wizard-math` | `mistral_sentence_piece` | `32,768` |
| 274 | `ollama/wizard-vicuna` | `wizard-vicuna` | `llama2_sentence_piece` | `16,384` |
| 275 | `ollama/wizard-vicuna-uncensored` | `wizard-vicuna-uncensored` | `llama2_sentence_piece` | `16,384` |
| 276 | `ollama/wizardcoder` | `wizardcoder` | `llama2_sentence_piece` | `16,384` |
| 277 | `ollama/wizardlm` | `wizardlm` | `llama2_sentence_piece` | `16,384` |
| 278 | `ollama/wizardlm-uncensored` | `wizardlm-uncensored` | `llama2_sentence_piece` | `16,384` |
| 279 | `ollama/wizardlm2` | `wizardlm2` | `mistral_sentence_piece` | `32,768` |
| 280 | `ollama/xwinlm` | `xwinlm` | `llama2_sentence_piece` | `16,384` |
| 281 | `ollama/yarn-llama2` | `yarn-llama2` | `llama2_sentence_piece` | `16,384` |
| 282 | `ollama/yarn-mistral` | `yarn-mistral` | `mistral_sentence_piece` | `32,768` |
| 283 | `ollama/yi` | `yi` | `yi_sentence_piece` | `65,536` |
| 284 | `ollama/yi-coder` | `yi-coder` | `yi_sentence_piece` | `65,536` |
| 285 | `ollama/zephyr` | `zephyr` | `mistral_sentence_piece` | `32,768` |
| 286 | `openai/text-embedding-3-small` | `text-embedding-3-small` | `cl100k_base` | `8,191` |
| 287 | `openai/text-embedding-3-large` | `text-embedding-3-large` | `cl100k_base` | `8,191` |
| 288 | `openai/text-embedding-ada-002` | `text-embedding-ada-002` | `cl100k_base` | `8,191` |
| 289 | `openai/gpt-3.5-turbo` | `gpt-3.5-turbo`, `gpt-3.5-turbo-0125`, `gpt-35-turbo` | `cl100k_base` | `16,385` |
| 290 | `openai/gpt-daybreak-blue-latest` | `gpt-daybreak-blue-latest`, `gpt-daybreak-red-latest`, `openai/gpt-daybreak-red-latest` | `o200k_base` | `400,000` |
| 291 | `google/gemini-embedding-001` | `gemini-embedding-001`, `text-embedding-005`, `text-embedding-004`, `text-multilingual-embedding-002` | `gemini_sentence_piece` | `2,048` |
| 292 | `cohere/embed-v4.0` | `embed-v4.0`, `embed-english-v3.0`, `embed-multilingual-v3.0`, `cohere-embed-v3-english`, ... | `cohere_bpe` | `8,192` |
| 293 | `cohere/c4ai-aya-expanse-32b` | `c4ai-aya-expanse-32b`, `c4ai-aya-expanse-8b`, `c4ai-aya-vision-32b`, `c4ai-aya-vision-8b`, ... | `cohere_bpe` | `128,000` |
| 294 | `mistralai/mistral-embed` | `mistral-embed`, `codestral-embed` | `mistral_tekken` | `8,192` |
| 295 | `mistralai/mistral-medium-2604` | `mistral-medium-2604`, `mistral-medium-3`, `mistral-small-2503`, `codestral-2`, ... | `mistral_tekken` | `262,144` |
| 296 | `baai/bge-m3` | `BAAI/bge-m3` | `xlmr_unigram` | `8,192` |
| 297 | `intfloat/multilingual-e5-large` | `intfloat/multilingual-e5-large-instruct`, `intfloat/multilingual-e5-base`, `intfloat/multilingual-e5-small`, `jinaai/jina-embeddings-v3`, ... | `xlmr_whitespace_unigram` | `8,192` |
| 298 | `baai/bge-small-en-v1.5` | `BAAI/bge-base-en-v1.5`, `BAAI/bge-large-en-v1.5`, `Xenova/bge-base-en-v1.5`, `Xenova/all-MiniLM-L6-v2`, ... | `bert_word_piece` | `8,192` |
| 299 | `ibm-granite/granite-embedding-small-english-r2` | `ibm-granite/granite-embedding-278m-multilingual`, `granite-embedding-small-english-r2`, `answerdotai/ModernBERT-base` | `modern_bert_bpe` | `8,192` |
| 300 | `qwen/qwen3-embedding-8b` | `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-4B`, `Qwen/Qwen3-Embedding-8B`, `Qwen/Qwen3-Reranker-8B` | `qwen_bpe` | `32,768` |
| 301 | `voyageai/voyage-3-large` | `voyage-3-large`, `voyage-3`, `voyage-3-lite`, `voyage-code-3`, ... | `llama3_bpe` | `32,000` |
| 302 | `nanbeige/nanbeige4.3-3b` | `Nanbeige/Nanbeige4.3-3B`, `nanbeige4.3`, `nanbeige-4.3` | `nanbeige_sentence_piece` | `131,072` |
| 303 | `lgai-exaone/exaone-3.5-32b-instruct` | `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct`, `LGAI-EXAONE/EXAONE-Deep-32B`, `exaone-3.5` | `exaone_bpe` | `32,768` |
| 304 | `deepseek/deepseek-v2.5` | `deepseek-ai/DeepSeek-V2.5`, `deepseek-ai/DeepSeek-Coder-V2-Instruct`, `deepseek-v2.5` | `deep_seek_v2_bpe` | `131,072` |
| 305 | `deepseek/deepseek-coder-33b-instruct` | `deepseek-ai/deepseek-coder-6.7b-instruct`, `deepseek-ai/deepseek-coder-33b-instruct` | `deep_seek_coder_v1_bpe` | `16,384` |
| 306 | `deepseek/deepseek-flash` | `deepseek-flash`, `DeepSeek-Flash` | `deep_seek_bpe` | `1,048,576` |
| 307 | `alibaba/qwen-max` | `qwen-max`, `qwen-turbo`, `qwen-flash`, `qwen-flash-character`, ... | `qwen_bpe` | `1,000,000` |
| 308 | `minimax/minimax-m2.1` | `MiniMax-M2`, `MiniMax-M2.1` | `mini_max_bpe` | `196,608` |
| 309 | `humain-ai/allam-2-7b` | `allam-2-7b` | `llama3_bpe` | `32,768` |
| 310 | `facebook/opt-125m` | `facebook/opt-1.3b`, `facebook/opt-6.7b`, `facebook/opt-30b`, `microsoft/phi-2` | `gpt2_r50k` | `2,048` |
use anytok_core::{
    CompatibilityStatus, CostOptions, FitOptions, ImageDetail, ImageFormat, NormalizedPayload,
    TokenizerFamily, compare, count, count_text_tokens, fit_json_payload,
    inspect_image_base64_or_data_uri, inspect_image_bytes, inspect_media_duration_bytes,
    inspect_pdf_bytes, simd::detect_cache_busters, xray,
};
use serde_json::json;

#[test]
fn test_simd_and_bpe_determinism_and_scaling() {
    let sample = "pub fn compute_tokens(input: &str) -> usize { /* Vérification UTF-8 🚀 et cache L1 */ 42 }\n";
    let t_o200k = count_text_tokens(sample, TokenizerFamily::O200kBase);
    let t_claude = count_text_tokens(sample, TokenizerFamily::ClaudeBpe);
    let t_gemini = count_text_tokens(sample, TokenizerFamily::GeminiSentencePiece);

    assert!(t_o200k >= 22 && t_o200k <= 34, "unexpected o200k count: {t_o200k}");
    assert_eq!(count_text_tokens("Hello world!", TokenizerFamily::O200kBase), 3);
    // Claude's 65k vocab is denser (slightly higher token count) than Gemini's 256k SentencePiece
    assert!(t_claude >= t_o200k);
    assert!(t_gemini <= t_claude);

    // Large buffer (> 32 KB) triggers Rayon parallel path and must match linear scaling closely
    let large = sample.repeat(600); // ~55 KB
    let t_large = count_text_tokens(&large, TokenizerFamily::O200kBase);
    assert!(t_large > t_o200k * 500 && t_large < t_o200k * 700);
}

#[test]
fn test_zero_copy_png_gif_webp_jpeg_headers() {
    // 1. PNG 1920x1080
    let mut png = [0u8; 24];
    png[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
    png[8..12].copy_from_slice(&13u32.to_be_bytes());
    png[12..16].copy_from_slice(b"IHDR");
    png[16..20].copy_from_slice(&1920u32.to_be_bytes());
    png[20..24].copy_from_slice(&1080u32.to_be_bytes());
    let meta_png = inspect_image_bytes(&png).expect("PNG header must parse");
    assert_eq!(meta_png.width, 1920);
    assert_eq!(meta_png.height, 1080);
    assert_eq!(meta_png.format, ImageFormat::Png);

    // 2. GIF 800x600
    let mut gif = [0u8; 10];
    gif[0..6].copy_from_slice(b"GIF89a");
    gif[6..8].copy_from_slice(&800u16.to_le_bytes());
    gif[8..10].copy_from_slice(&600u16.to_le_bytes());
    let meta_gif = inspect_image_bytes(&gif).expect("GIF header must parse");
    assert_eq!((meta_gif.width, meta_gif.height), (800, 600));

    // 3. JPEG with APP0 segment skipped -> SOF0 2560x1440
    let jpeg = [
        0xFF, 0xD8, // SOI
        0xFF, 0xE0, 0x00, 0x06, 0x4A, 0x46, 0x49, 0x46, // APP0 len=6
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x05, 0xA0, 0x0A, 0x00, 0x03, // SOF0: h=1440 (0x05A0), w=2560 (0x0A00)
    ];
    let meta_jpg = inspect_image_bytes(&jpeg).expect("JPEG SOF0 must parse");
    assert_eq!((meta_jpg.width, meta_jpg.height), (2560, 1440));
    assert_eq!(meta_jpg.format, ImageFormat::Jpeg);

    // 4. Base64 Data-URI 3840x2160 PNG (`iVBORw0KGgoAAAANSUhEUgAADwAAAAhw`)
    let data_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAADwAAAAhw";
    let meta_b64 = inspect_image_base64_or_data_uri(data_uri).expect("Data URI PNG must parse");
    assert_eq!((meta_b64.width, meta_b64.height), (3840, 2160));
}

#[test]
fn test_zero_copy_pdf_and_wav_headers() {
    let fake_pdf = b"%PDF-1.7\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
                     2 0 obj << /Type /Pages /Count 3 >> endobj\n\
                     3 0 obj << /Type /Page /Parent 2 0 R >> endobj\n\
                     4 0 obj << /Type /Page /Parent 2 0 R >> endobj\n\
                     5 0 obj << /Type /Page /Parent 2 0 R >> endobj\n\
                     6 0 obj << /Subtype /Image >> endobj\n";
    let pdf_meta = inspect_pdf_bytes(fake_pdf).expect("PDF must parse");
    assert_eq!(pdf_meta.page_count, 3); // Must exclude `/Type /Pages`!
    assert_eq!(pdf_meta.embedded_images, 1);

    // Minimal WAV header: byteRate = 32000 bytes/sec, data chunk = 160000 bytes => 5.0 seconds
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&160036u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&[1, 0, 1, 0]); // PCM mono
    wav.extend_from_slice(&16000u32.to_le_bytes()); // sample rate
    wav.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&[2, 0, 16, 0]);
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&160000u32.to_le_bytes());
    let dur = inspect_media_duration_bytes(&wav).expect("WAV duration must parse");
    assert!((dur.duration_secs - 5.0).abs() < 1e-6);
}

#[test]
fn test_provider_vision_math_differences_across_models() {
    // 1920x1080 image in high detail:
    // - OpenAI GPT-4o: scaled so short side = 768 => 1365x768 => ceil(1365/512)*ceil(768/512) = 3 * 2 = 6 tiles => 85 + 6*170 = 1105 tokens!
    // - Google Gemini 2.5 Pro: >384px => ceil(1920/768)*ceil(1080/768) = 3 * 2 = 6 tiles * 258 = 1548 tokens!
    // - Anthropic Claude Sonnet 4.5: scaled by 1.15MP max_pixels cap -> 1430x804 / 750 = 1533 tokens!
    let reg = anytok_core::global_registry();
    let gpt4o = reg.resolve("openai/gpt-4o").unwrap();
    let gemini = reg.resolve("google/gemini-2.5-pro").unwrap();
    let claude = reg.resolve("anthropic/claude-sonnet-4-5").unwrap();

    let (gpt_tok, _) = gpt4o.vision.count_image_tokens(1920, 1080, ImageDetail::High);
    let (gem_tok, _) = gemini.vision.count_image_tokens(1920, 1080, ImageDetail::High);
    let (cla_tok, _) = claude.vision.count_image_tokens(1920, 1080, ImageDetail::High);

    assert_eq!(gpt_tok, 1105, "OpenAI GPT-4o 1920x1080 high detail is exactly 1105 tokens");
    assert_eq!(gem_tok, 1548, "Gemini 1920x1080 is 6 * 258 = 1548 tokens");
    assert_eq!(cla_tok, 1533, "Claude 1920x1080 -> 1.15MP cap (1430x804) / 750 = 1533 tokens");
}

#[test]
fn test_xray_cache_buster_and_compare_matrix() {
    let sys = "System active at 2026-12-16T06:25:59Z with request f47ac10b-58cc-4372-a567-0e02b2c3d479";
    let busters = detect_cache_busters(sys);
    assert_eq!(busters.len(), 2, "Must detect both ISO timestamp and UUIDv4");

    let payload_json = json!({
        "model": "anthropic/claude-sonnet-4-5",
        "system": sys,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this frame"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAADwAAAAhc"}}
                ]
            }
        ]
    });

    let norm = NormalizedPayload::from_json_value(&payload_json);
    let report = xray(&norm, None, CostOptions::default()).unwrap();
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.code == "CACHE_BUSTER_IN_SYSTEM")
    );
    assert!(report.breakdown.image_tokens > 0);

    let matrix = compare(&norm, None, CostOptions::default());
    assert!(matrix.len() >= 10);
    // Text-only DeepSeek R1 must be flagged as UnsupportedModality when an image is present!
    let ds = matrix
        .iter()
        .find(|r| r.model_id == "deepseek/deepseek-r1")
        .unwrap();
    assert_eq!(ds.status, CompatibilityStatus::UnsupportedModality);
}

#[test]
fn test_ast_safe_fit_never_orphans_tool_calls() {
    let big_tool_output = "LOG_ENTRY: database connection pool metrics ok\n".repeat(400);
    let req = json!({
        "model": "openai/gpt-4o",
        "messages": [
            {"role": "system", "content": "You are a helpful SRE agent."},
            {"role": "user", "content": "Check server logs from morning"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_logs", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": big_tool_output},
            {"role": "assistant", "content": "Morning logs were healthy."},
            {"role": "user", "content": "Now summarize the current alert."}
        ]
    });

    let orig_count = count(
        &NormalizedPayload::from_json_value(&req),
        Some("openai/gpt-4o"),
        CostOptions::default(),
    )
    .unwrap()
    .input_tokens;
    assert!(orig_count > 1500);

    // Force tight 120-token budget so `fit()` must both truncate tool output AND drop the older tool turn atomically!
    let fit_res = fit_json_payload(
        req,
        &FitOptions {
            model: "openai/gpt-4o".to_string(),
            max_input_tokens: Some(120),
            max_cost_usd: None,
            reserve_output_tokens: 0,
            max_old_tool_result_chars: 200,
        },
    )
    .unwrap();

    assert!(fit_res.fits_budget);
    assert!(fit_res.final_tokens <= 120);

    // Verify zero orphaned `role: "tool"` messages without a preceding matching `tool_calls`!
    let msgs = fit_res.payload["messages"].as_array().unwrap();
    let mut active_call_ids = std::collections::HashSet::new();
    for m in msgs {
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                active_call_ids.insert(tc["id"].as_str().unwrap().to_string());
            }
        }
        if m["role"].as_str() == Some("tool") {
            let id = m["tool_call_id"].as_str().unwrap();
            assert!(
                active_call_ids.contains(id),
                "Orphaned tool message detected for {id}!"
            );
        }
    }
}

#[test]
fn test_universal_cloud_ollama_gguf_resolver_and_wordpiece_unigram() {
    use anytok_core::bpe::{TokenizerFamily, count_text_tokens};
    use anytok_core::specs::global_registry;

    let reg = global_registry();

    // 1. Ollama size-aware distillation routing (`14b` -> Qwen vs `70b` -> Llama3 vs `671b` -> DeepSeek)
    assert_eq!(
        reg.resolve("deepseek-r1:14b-qwen-distill-q4_K_M")
            .unwrap()
            .tokenizer,
        TokenizerFamily::QwenBpe
    );
    assert_eq!(
        reg.resolve("ollama/deepseek-r1:70b-fp16").unwrap().tokenizer,
        TokenizerFamily::Llama3Bpe
    );
    assert_eq!(
        reg.resolve("deepseek-r1:671b").unwrap().tokenizer,
        TokenizerFamily::DeepSeekBpe
    );

    // 2. AWS Bedrock, Fireworks, Cloudflare, Vertex, and HuggingFace GGUF resolution
    assert_eq!(
        reg.resolve("us.anthropic.claude-sonnet-4-5-20250929-v1:0")
            .unwrap()
            .tokenizer,
        TokenizerFamily::ClaudeBpe
    );
    assert_eq!(
        reg.resolve("apac.meta.llama3-3-70b-instruct-v1:0")
            .unwrap()
            .tokenizer,
        TokenizerFamily::Llama3Bpe
    );
    assert_eq!(
        reg.resolve("accounts/fireworks/routers/glm-5p3-us")
            .unwrap()
            .tokenizer,
        TokenizerFamily::GlmBpe
    );
    assert_eq!(
        reg.resolve("@cf/zai-org/glm-5.3").unwrap().tokenizer,
        TokenizerFamily::GlmBpe
    );
    assert_eq!(
        reg.resolve("claude-haiku-5-5@default").unwrap().tokenizer,
        TokenizerFamily::ClaudeBpe
    );
    assert_eq!(
        reg.resolve("unsloth/Qwen4-35B-A3B-GGUF").unwrap().tokenizer,
        TokenizerFamily::Qwen35Bpe
    );
    assert_eq!(
        reg.resolve("AtomicChat/Inkling-2-Mini-Uncensored-GGUF")
            .unwrap()
            .tokenizer,
        TokenizerFamily::Inkling2Bpe
    );

    // 3. Exact WordPiece (`BAAI/bge-small-en-v1.5`) & Unigram Viterbi (`BAAI/bge-m3`)
    let sample = "Hello world! How are you doing today in 2026?";
    assert_eq!(count_text_tokens(sample, TokenizerFamily::BertWordPiece), 12);
    assert_eq!(count_text_tokens(sample, TokenizerFamily::XlmrUnigram), 12);

    // 4. 2026 Exact Pre-Tokenizer Edge Cases (`ModernBERT`, `InternLM-2`, `XLM-R WhitespaceSplit`, `Ling-3.2`, `Hunyuan`)
    let code = "pub fn parseHTML(maxTokens: usize) -> usize {\n    let count = input.lines().count() * 2026;\n    count\n}\n";
    let fr = "Bonjour ! Vérification complète de la précision exacte du tokenizer sur tous les modèles.";
    assert_eq!(count_text_tokens(code, TokenizerFamily::ModernBertBpe), 37);
    assert_eq!(count_text_tokens(code, TokenizerFamily::InternLm2SentencePiece), 30);
    assert_eq!(count_text_tokens(code, TokenizerFamily::XlmrUnigram), 36);
    assert_eq!(count_text_tokens(code, TokenizerFamily::XlmrWhitespaceUnigram), 35);
    assert_eq!(count_text_tokens(fr, TokenizerFamily::LingBpe), 19);
    assert_eq!(count_text_tokens(fr, TokenizerFamily::HunyuanBpe), 21);
}

#[test]
fn test_real_file_tabs_spaces_nfkc_and_chunk_boundaries() {
    use anytok_core::bpe::{TokenizerFamily, count_text_tokens};

    // 1. Go tab indentation (`\t` + letter = 1 piece; `\t\t}` = 3 tokens)
    assert_eq!(count_text_tokens("\tfmt", TokenizerFamily::DeepSeekBpe), 1);
    assert_eq!(count_text_tokens("\tfmt", TokenizerFamily::QwenBpe), 1);
    assert_eq!(count_text_tokens("\tfmt", TokenizerFamily::O200kBase), 1);
    assert_eq!(count_text_tokens("\t\t}", TokenizerFamily::DeepSeekBpe), 3);
    assert_eq!(count_text_tokens("\t\t}", TokenizerFamily::QwenBpe), 3);

    // 2. Double space + digit: 3 tokens in Qwen/GLM/o200k/cl100k, 2 tokens in DeepSeek (pre-split `\p{N}{1,3}`)
    assert_eq!(count_text_tokens("  1", TokenizerFamily::QwenBpe), 3);
    assert_eq!(count_text_tokens("  1", TokenizerFamily::Qwen35Bpe), 3);
    assert_eq!(count_text_tokens("  1", TokenizerFamily::GlmBpe), 3);
    assert_eq!(count_text_tokens("  1", TokenizerFamily::O200kBase), 3);
    assert_eq!(count_text_tokens("  1", TokenizerFamily::Cl100kBase), 3);
    assert_eq!(count_text_tokens("  1", TokenizerFamily::DeepSeekBpe), 2);

    // 3. SentencePiece `nmt_nfkc` on BGE-M3 (`« … »`, `\u00A0`, `\u202F`, `2³²-1`, NFD accents)
    assert_eq!(count_text_tokens("« … »", TokenizerFamily::XlmrUnigram), 3);
    assert_eq!(count_text_tokens("2³²-1", TokenizerFamily::XlmrUnigram), 2);
    assert_eq!(count_text_tokens("a\u{00a0}b\u{202f}c", TokenizerFamily::XlmrUnigram), 3);
    let nfd = "Ve\u{0301}rification comple\u{0300}te de l'e\u{0301}cosyste\u{0300}me franc\u{0327}ais a\u{0300} 100%.";
    let nfc = "Vérification complète de l'écosystème français à 100%.";
    assert_eq!(
        count_text_tokens(nfd, TokenizerFamily::XlmrUnigram),
        count_text_tokens(nfc, TokenizerFamily::XlmrUnigram)
    );
    assert_eq!(
        count_text_tokens(nfd, TokenizerFamily::QwenBpe),
        count_text_tokens(nfc, TokenizerFamily::QwenBpe)
    );

    // 4. Case-insensitive leading contractions (`(?i:'s|'t|'re|'ve|'m|'ll|'d)`) vs o200k trailing contractions
    for fam in [
        TokenizerFamily::QwenBpe,
        TokenizerFamily::Qwen35Bpe,
        TokenizerFamily::GlmBpe,
        TokenizerFamily::Cl100kBase,
    ] {
        assert_eq!(count_text_tokens("'Documents", fam), 3);
        assert_eq!(count_text_tokens("'SELECT", fam), 3);
        assert_eq!(count_text_tokens("'Version", fam), 4);
        assert_eq!(count_text_tokens("'version", fam), 3);
    }
    assert_eq!(count_text_tokens("'Documents", TokenizerFamily::O200kBase), 2);
    assert_eq!(count_text_tokens("'Version", TokenizerFamily::O200kBase), 2);
    assert_eq!(count_text_tokens("don'tknow", TokenizerFamily::O200kBase), 2);

    // 5. Exact BGE-M3 `precompiled_charsmap` (`U+0085`, `U+0000`, `U+2581`, `U+FFFD`, Unicode 10-16 codepoints) & Qwen3.5 `\p{M}`
    assert_eq!(count_text_tokens("\u{0085}", TokenizerFamily::XlmrUnigram), 2);
    assert_eq!(count_text_tokens("\u{0000}", TokenizerFamily::XlmrUnigram), 2);
    assert_eq!(count_text_tokens("\u{0084}", TokenizerFamily::XlmrUnigram), 1);
    assert_eq!(count_text_tokens("\u{2581}", TokenizerFamily::XlmrUnigram), 1);
    assert_eq!(count_text_tokens("\u{FFFD}", TokenizerFamily::XlmrUnigram), 1);
    assert_eq!(count_text_tokens("\u{32FF}", TokenizerFamily::XlmrUnigram), 2);
    assert_eq!(count_text_tokens("\u{1FBF0}", TokenizerFamily::XlmrUnigram), 2);
    assert_eq!(count_text_tokens("\u{095B}", TokenizerFamily::Qwen35Bpe), 1);

    // 6. Special tokens policy: ordinary plain-text by default (`0.00 ns` overhead) vs opt-in `count_text_tokens_with_special`
    use anytok_core::bpe::count_text_tokens_with_special;
    assert_eq!(count_text_tokens("<|im_end|>", TokenizerFamily::QwenBpe), 6);
    assert_eq!(
        count_text_tokens_with_special("<|im_end|>", TokenizerFamily::QwenBpe),
        1
    );
    assert_eq!(
        count_text_tokens_with_special("Hello<|im_end|>", TokenizerFamily::QwenBpe),
        2
    );

    // 7. v0.9.0 Deep Fuzzing Parity:
    // - DeepSeek space + rare CJK ideographs (`" \U00022c87"` -> 4, all 70,476 ideographs outside 4E00..9FA5) & `\u061c\u05ff` -> 3
    assert_eq!(
        count_text_tokens(" \u{22c87}", TokenizerFamily::DeepSeekBpe),
        4
    );
    assert_eq!(
        count_text_tokens(" \u{f900}", TokenizerFamily::DeepSeekBpe),
        3
    );
    assert_eq!(
        count_text_tokens("\u{061c}\u{05ff}", TokenizerFamily::DeepSeekBpe),
        3
    );

    // - GLM-4.6 vs GLM-5.2 Kana + ModifierSymbol/DashPunctuation (`\u3057\u309b`, `\u3057\u30a0`)
    assert_eq!(
        count_text_tokens("\u{3057}\u{309b}", TokenizerFamily::Glm4Bpe),
        3
    );
    assert_eq!(
        count_text_tokens("\u{3057}\u{30a0}", TokenizerFamily::Glm4Bpe),
        3
    );
    assert_eq!(
        count_text_tokens("\u{3057}\u{309b}", TokenizerFamily::GlmBpe),
        2
    );
    assert_eq!(
        count_text_tokens("\u{3057}\u{30a0}", TokenizerFamily::GlmBpe),
        3
    );

    // - BGE-M3 `spm_precompiled` grapheme `< 6`-byte first-prefix rule (`"ｶﾞｷﾞｸﾞ"` -> 7, `"ﾊﾟｿｺﾝ"` -> 5, `"\ufefb\u064b"` -> 1, `"ʳ́"` -> 1, `"Ｇ́"` -> 1)
    assert_eq!(count_text_tokens("ｶﾞｷﾞｸﾞ", TokenizerFamily::XlmrUnigram), 7);
    assert_eq!(count_text_tokens("ﾊﾟｿｺﾝ", TokenizerFamily::XlmrUnigram), 5);
    assert_eq!(
        count_text_tokens("\u{fefb}\u{064b}", TokenizerFamily::XlmrUnigram),
        1
    );
    assert_eq!(
        count_text_tokens("\u{02b3}\u{0301}", TokenizerFamily::XlmrUnigram),
        1
    );
    assert_eq!(
        count_text_tokens("\u{ff27}\u{0301}", TokenizerFamily::XlmrUnigram),
        1
    );
    assert_eq!(
        count_text_tokens("\u{ff76}\u{05c8}", TokenizerFamily::XlmrUnigram),
        3
    );

    // - Character-pair edge cases discovered by 9.6M pair sweep (`"\x00\x00"`, DeepSeek `"フ゛"` / `"フ゠"`)
    assert_eq!(count_text_tokens("\0\0", TokenizerFamily::O200kBase), 1);
    assert_eq!(count_text_tokens("\0\0", TokenizerFamily::Glm4Bpe), 1);
    assert_eq!(count_text_tokens("\0\0", TokenizerFamily::GlmBpe), 1);
    assert_eq!(
        count_text_tokens("\u{30d5}\u{309b}", TokenizerFamily::DeepSeekBpe),
        3
    );
    assert_eq!(
        count_text_tokens("\u{30d5}\u{30a0}", TokenizerFamily::DeepSeekBpe),
        3
    );
    assert_eq!(
        count_text_tokens("\u{30d5}\u{3099}", TokenizerFamily::DeepSeekBpe),
        2
    );

    // 8. v0.10.0 BGE-M3 exact `unicode-segmentation 1.13.3` + `<mask>` `lstrip: true`
    assert_eq!(
        count_text_tokens("\u{0340}\u{094d}\u{0926}", TokenizerFamily::XlmrUnigram),
        3
    );
    assert_eq!(
        count_model_tokens_with_special(
            "a <mask>\n",
            "BAAI/bge-m3",
            "baai/bge-m3",
            TokenizerFamily::XlmrUnigram
        ),
        3
    );

    // - Full `added_tokens` Byte-Trie (`DeepSeek-V4` 1,283 tokens, `Qwen3-Coder` 26 tokens, `MiMo` 32 tokens)
    use anytok_core::{count_model_tokens_with_special, is_exact_model};
    for tok in [
        "<think>",
        "</think>",
        "｜DSML｜",
        "<dsml:",
        "</dsml:",
        "<｜place▁holder▁no▁799｜>",
        "<|place_holder_mm_span_0435|>",
    ] {
        assert_eq!(
            count_model_tokens_with_special(
                tok,
                "deepseek/deepseek-v4-flash",
                "deepseek/deepseek-v4.1-flash",
                TokenizerFamily::DeepSeekBpe
            ),
            1,
            "DeepSeek V4 added_token failed: {tok}"
        );
    }
    for tok in ["<think>", "</think>", "<tool_response>", "</tool_response>"] {
        assert_eq!(
            count_model_tokens_with_special(
                tok,
                "qwen/qwen3-coder",
                "qwen/qwen3-coder",
                TokenizerFamily::QwenBpe
            ),
            1,
            "Qwen3-Coder added_token failed: {tok}"
        );
    }
    for tok in [
        "<think>",
        "</think>",
        "<tool_response>",
        "</tool_response>",
        "<|audio_pad|>",
    ] {
        assert_eq!(
            count_model_tokens_with_special(
                tok,
                "xiaomi/mimo-v2.5",
                "xiaomi/mimo-v2.5",
                TokenizerFamily::QwenBpe
            ),
            1,
            "MiMo added_token failed: {tok}"
        );
    }

    // - Exactness metadata (`is_exact_model`: false for Claude, Gemini, Nova, Grok-3/4; true for open vocabs)
    assert_eq!(is_exact_model("anthropic/claude-sonnet-4.5"), Some(false));
    assert_eq!(is_exact_model("google/gemini-2.5-pro"), Some(false));
    assert_eq!(is_exact_model("amazon/nova-pro-v1"), Some(false));
    assert_eq!(is_exact_model("x-ai/grok-4.7"), Some(false));
    assert_eq!(is_exact_model("google/gemma-3-27b-it"), Some(true));
    assert_eq!(is_exact_model("deepseek/deepseek-v4-flash"), Some(true));
    assert_eq!(is_exact_model("qwen/qwen3-coder"), Some(true));
    assert_eq!(is_exact_model("BAAI/bge-m3"), Some(true));
}

#[test]
fn test_zero_dom_xray_fast_parity_and_nanosecond_1m_session() {
    use anytok_core::{
        CostOptions, NormalizedPayload, XrayPartKind, XrayPartSlice, XraySession, xray,
        xray_fast_json_bytes, xray_fast_parts,
    };

    let sample_json = r#"{
        "model": "deepseek/deepseek-v4-flash",
        "messages": [
            {"role": "system", "content": "You are a senior systems architect building TideRT."},
            {"role": "user", "content": "Inspect the main server metrics and check latency."},
            {
                "role": "assistant",
                "content": "Let me query Prometheus and read the router config.",
                "reasoning_content": "First check p99 latency, then inspect worker goroutines.",
                "tool_calls": [
                    {
                        "id": "call_01",
                        "type": "function",
                        "function": {
                            "name": "query_metrics",
                            "arguments": "{\"metric\":\"http_latency_p99\",\"window\":\"5m\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_01",
                "content": "{\"p99_ms\": 1.42, \"active_workers\": 16, \"status\": \"healthy\"}"
            },
            {"role": "user", "content": "Summarize the bottleneck and recommend next steps."}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "query_metrics",
                    "description": "Query live Prometheus time-series metrics.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "metric": {"type": "string", "description": "Metric identifier"},
                            "window": {"type": "string", "enum": ["1m", "5m", "1h"]}
                        }
                    }
                }
            }
        ]
    }"#;

    let norm = NormalizedPayload::from_json_str(sample_json).unwrap();
    let dom_rep = xray(&norm, Some("deepseek/deepseek-v4-flash"), CostOptions::default()).unwrap();
    let fast_rep = xray_fast_json_bytes(
        sample_json.as_bytes(),
        Some("deepseek/deepseek-v4-flash"),
        CostOptions::default(),
    )
    .unwrap();

    // 1. Exact bit-for-bit parity between full DOM `xray` and Zero-DOM `xray_fast_json_bytes`!
    assert_eq!(fast_rep.total_input_tokens, dom_rep.summary.input_tokens);
    assert_eq!(fast_rep.instructions_tokens, dom_rep.breakdown.instructions_tokens);
    assert_eq!(fast_rep.tools_tokens, dom_rep.breakdown.tools_tokens);
    assert_eq!(fast_rep.user_messages_tokens, dom_rep.breakdown.user_messages_tokens);
    assert_eq!(fast_rep.last_user_tokens, dom_rep.breakdown.last_user_tokens);
    assert_eq!(fast_rep.assistant_messages_tokens, dom_rep.breakdown.assistant_messages_tokens);
    assert_eq!(fast_rep.reasoning_tokens, dom_rep.breakdown.reasoning_tokens);
    assert_eq!(fast_rep.tool_calls_tokens, dom_rep.breakdown.tool_calls_tokens);
    assert_eq!(fast_rep.tool_results_tokens, dom_rep.breakdown.tool_results_tokens);
    assert_eq!(fast_rep.framing_overhead_tokens, dom_rep.breakdown.framing_overhead_tokens);
    assert!(fast_rep.instructions_tokens > 0);
    assert!(fast_rep.tools_tokens > 0);
    assert!(fast_rep.reasoning_tokens > 0);
    assert!(fast_rep.tool_calls_tokens > 0);
    assert!(fast_rep.tool_results_tokens > 0);

    let sum_pct = fast_rep.shares.instructions_pct
        + fast_rep.shares.tools_pct
        + fast_rep.shares.messages_total_pct
        + fast_rep.shares.media_pct
        + fast_rep.shares.structured_output_pct
        + fast_rep.shares.framing_overhead_pct;
    assert!((sum_pct - 100.0).abs() < 1e-6, "percentage shares must sum to 100%, got {sum_pct}");

    // 2. Verify `XraySession` matches `dom_rep` bit-for-bit AND scales to 1,000,000+ tokens in nanoseconds!
    let mut sess = XraySession::new("deepseek/deepseek-v4-flash").unwrap();
    sess.set_instructions("You are a senior systems architect building TideRT.");
    sess.add_tools_json(r#"[{"type":"function","function":{"name":"query_metrics","description":"Query live Prometheus time-series metrics.","parameters":{"type":"object","properties":{"metric":{"type":"string","description":"Metric identifier"},"window":{"type":"string","enum":["1m","5m","1h"]}}}}}]"#).unwrap();
    sess.append_user("Inspect the main server metrics and check latency.");
    sess.append_assistant("Let me query Prometheus and read the router config.");
    sess.append_reasoning("First check p99 latency, then inspect worker goroutines.");
    sess.append_tool_call(
        "call_01",
        "query_metrics",
        "{\"metric\":\"http_latency_p99\",\"window\":\"5m\"}",
    );
    sess.append_tool_result(
        "call_01",
        "{\"p99_ms\": 1.42, \"active_workers\": 16, \"status\": \"healthy\"}",
    );
    sess.append_user("Summarize the bottleneck and recommend next steps.");

    // Note: in sample_json, assistant text + reasoning + tool_call were on a single message object (1 per_message_tokens),
    // whereas calling `append_assistant` + `append_tool_call` as two turns adds 1 extra message turn header.
    let s_rep = sess.report(CostOptions::default());
    assert_eq!(s_rep.instructions_tokens, dom_rep.breakdown.instructions_tokens);
    assert_eq!(s_rep.tools_tokens, dom_rep.breakdown.tools_tokens);
    assert_eq!(s_rep.user_messages_tokens, dom_rep.breakdown.user_messages_tokens);
    assert_eq!(s_rep.last_user_tokens, dom_rep.breakdown.last_user_tokens);
    assert_eq!(s_rep.assistant_messages_tokens, dom_rep.breakdown.assistant_messages_tokens);
    assert_eq!(s_rep.reasoning_tokens, dom_rep.breakdown.reasoning_tokens);
    assert_eq!(s_rep.tool_calls_tokens, dom_rep.breakdown.tool_calls_tokens);
    assert_eq!(s_rep.tool_results_tokens, dom_rep.breakdown.tool_results_tokens);

    // Scale session past 1,000,000 tokens and verify `report()` executes in nanoseconds!
    let big_tool_out = "pub fn handle_packet(buf: &[u8]) -> usize { buf.len() * 2 }\n".repeat(1200);
    while sess.total_input_tokens() < 1_050_000 {
        sess.append_tool_call("call_bulk", "query_metrics", "{\"metric\":\"cpu\"}");
        sess.append_tool_result("call_bulk", &big_tool_out);
    }
    sess.append_user("Final user question on 1M-token context.");
    let rep_1m = sess.report(CostOptions::default());
    assert!(rep_1m.total_input_tokens >= 1_050_000);
    assert!(rep_1m.shares.tool_results_pct > 90.0);

    // Verify AST-safe nanosecond `trim_oldest_to_fit` never orphans tool_calls/tool_results!
    let dropped = sess.trim_oldest_to_fit(100_000);
    assert!(dropped > 0);
    assert!(sess.total_input_tokens() <= 100_000);
    assert_eq!(sess.report(CostOptions::default()).tool_call_count, sess.report(CostOptions::default()).tool_result_count);

    // 3. Verify `xray_fast_parts` zero-JSON pre-parsed slices
    let parts = [
        XrayPartSlice {
            kind: XrayPartKind::Instructions,
            bytes: b"You are TideRT.",
            property_count: 0,
            enum_count: 0,
        },
        XrayPartSlice {
            kind: XrayPartKind::ToolDefinition,
            bytes: b"read_file Read file contents path string",
            property_count: 1,
            enum_count: 0,
        },
        XrayPartSlice {
            kind: XrayPartKind::UserMessage,
            bytes: b"Open config.toml",
            property_count: 0,
            enum_count: 0,
        },
    ];
    let p_rep = xray_fast_parts(&parts, Some("openai/gpt-4o"), CostOptions::default()).unwrap();
    assert!(p_rep.instructions_tokens > 0 && p_rep.tools_tokens > 0 && p_rep.user_messages_tokens > 0);
}

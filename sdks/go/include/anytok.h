#ifndef ANYTOK_H
#define ANYTOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns the static null-terminated version string (do NOT free). */
const char* anytok_version(void);

/* Pre-warms all 49 embedded official vocabularies into zero-copy POSIX mmap tables. */
void anytok_sync(void);

/*
 * Zero-copy raw text token count (ordinary plain-text mode by default, 0.00 ns special-token scan overhead).
 * Accepts non-null-terminated `(ptr, len)` byte slices directly from Go `unsafe.StringData` / `unsafe.SliceData`
 * with ZERO heap allocations on valid UTF-8 and automatic Unicode U+FFFD lossy fallback on invalid UTF-8 bytes.
 * Returns exact token count (>= 0), -1 if `model` is unknown, or -2 if a Rust panic was safely caught.
 */
int64_t anytok_count_raw_slice(
    const uint8_t* text_ptr,
    size_t text_len,
    const uint8_t* model_ptr,
    size_t model_len
);

/*
 * Extended zero-copy raw text token count with explicit `allow_special` flag:
 * - allow_special == 0: ordinary plain-text mode (like tiktoken.encode_ordinary, 0.00 ns overhead).
 * - allow_special != 0: recognizes official special tokens (<|im_end|>, <|endoftext|>, <s>, [CLS], etc.) as 1 token.
 */
int64_t anytok_count_raw_slice_ext(
    const uint8_t* text_ptr,
    size_t text_len,
    const uint8_t* model_ptr,
    size_t model_len,
    int32_t allow_special
);

/*
 * Multi-core Rayon parallel batch raw token count!
 * Counts `num_items` UTF-8 slices in parallel across CPU cores in a single CGO/FFI crossing,
 * writing exact token counts into `out_counts[0..num_items]`.
 * Returns 0 on success, or -1 on unknown model / invalid UTF-8.
 */
int32_t anytok_count_batch_slices(
    const uint8_t* const* text_ptrs,
    const size_t* text_lens,
    size_t num_items,
    const uint8_t* model_ptr,
    size_t model_len,
    uint64_t* out_counts
);

/*
 * Go CGO `cgocheck`-safe packed multi-core Rayon batch counter!
 * `offsets` has `num_items + 1` elements; item `i` is `blob_ptr[offsets[i]..offsets[i+1]]`.
 * Zero nested pointers — 100% compliant with Go's strictest `GODEBUG=cgocheck=2`.
 */
int32_t anytok_count_batch_packed(
    const uint8_t* blob_ptr,
    const size_t* offsets_ptr,
    size_t num_items,
    const uint8_t* model_ptr,
    size_t model_len,
    uint64_t* out_counts
);

/*
 * Full JSON engine endpoints (Count, X-Ray, Compare, Audit, Fit, ListModels).
 * Returns a heap-allocated UTF-8 JSON string (must be freed with `anytok_free_string`),
 * writing its byte length (excluding trailing NUL) into `*out_len` if non-NULL.
 */
char* anytok_count_json(
    const uint8_t* payload_ptr,
    size_t payload_len,
    const uint8_t* model_ptr,
    size_t model_len,
    size_t output_tokens,
    int32_t batch_mode,
    size_t* out_len
);

char* anytok_xray_json(
    const uint8_t* payload_ptr,
    size_t payload_len,
    const uint8_t* model_ptr,
    size_t model_len,
    size_t output_tokens,
    size_t* out_len
);

char* anytok_compare_json(
    const uint8_t* payload_ptr,
    size_t payload_len,
    int32_t all_models,
    size_t output_tokens,
    size_t* out_len
);

char* anytok_audit_json(
    const uint8_t* dir_ptr,
    size_t dir_len,
    const uint8_t* model_ptr,
    size_t model_len,
    size_t* out_len
);

char* anytok_fit_json(
    const uint8_t* payload_ptr,
    size_t payload_len,
    const uint8_t* model_ptr,
    size_t model_len,
    int64_t max_input_tokens,
    double max_cost_usd,
    size_t* out_len
);

char* anytok_list_models_json(size_t* out_len);

/* Frees a string returned by `anytok_*_json`. Safe to call with NULL. */
void anytok_free_string(char* ptr);

/*
 * Returns 1 if `model` uses an embedded official open vocabulary (100% bit-for-bit exact),
 * 0 if `model` uses a closed proprietary server-only tokenizer (Claude, Gemini, Nova, Grok-3/4),
 * -1 if `model` is unknown, or -2 if a Rust panic was safely caught.
 */
int32_t anytok_is_exact_model(
    const uint8_t* model_ptr,
    size_t model_len
);

/* Test entrypoint: triggers a simulated Rust panic inside `catch_unwind` and returns -2 when caught safely. */
int32_t anytok_test_simulate_panic(void);

/* Zero-allocation binary C-ABI X-Ray breakdown struct (0 mallocs, 0 JSON serialization across CGO!). */
typedef struct {
    uint64_t total_input_tokens;
    uint64_t context_window;
    uint64_t cacheable_prefix_tokens;

    uint64_t instructions_tokens;
    uint64_t tools_tokens;
    uint64_t messages_total_tokens;
    uint64_t user_messages_tokens;
    uint64_t last_user_tokens;
    uint64_t assistant_messages_tokens;
    uint64_t reasoning_tokens;
    uint64_t tool_calls_tokens;
    uint64_t tool_results_tokens;
    uint64_t media_total_tokens;
    uint64_t image_tokens;
    uint64_t pdf_tokens;
    uint64_t audio_video_tokens;
    uint64_t structured_output_tokens;
    uint64_t framing_overhead_tokens;

    double context_used_pct;
    double instructions_pct;
    double tools_pct;
    double messages_total_pct;
    double user_messages_pct;
    double last_user_pct;
    double assistant_messages_pct;
    double reasoning_pct;
    double tool_calls_pct;
    double tool_results_pct;
    double media_pct;
    double structured_output_pct;
    double framing_overhead_pct;

    double input_cost_usd;
    double cached_read_cost_usd;
    double cache_write_cost_usd;
    double output_cost_usd;
    double total_cost_usd;
    double uncached_baseline_usd;
    double cache_savings_usd;

    uint32_t message_count;
    uint32_t tool_count;
    uint32_t tool_call_count;
    uint32_t tool_result_count;
    uint32_t flags;
    uint32_t _reserved;
} AnytokXrayFastC;

int32_t anytok_xray_fast_json(
    const uint8_t* payload_ptr,
    size_t payload_len,
    const uint8_t* model_ptr,
    size_t model_len,
    size_t output_tokens,
    int32_t batch_mode,
    AnytokXrayFastC* out_report
);

int32_t anytok_xray_fast_parts_packed(
    const uint8_t* blob_ptr,
    const size_t* offsets_ptr,
    const uint8_t* kinds_ptr,
    const uint32_t* prop_counts_ptr,
    const uint32_t* enum_counts_ptr,
    size_t num_parts,
    const uint8_t* model_ptr,
    size_t model_len,
    size_t output_tokens,
    int32_t batch_mode,
    AnytokXrayFastC* out_report
);

typedef struct {
    uint64_t context_window;
    uint64_t base_tokens;
    uint64_t per_message_tokens;
    uint64_t per_name_tokens;
    uint64_t tool_call_tokens;
    uint64_t tool_result_tokens;
    uint64_t tool_activation_tokens;
    uint64_t per_tool_tokens;
    uint64_t per_property_tokens;
    uint64_t enum_item_tokens;
    uint64_t structured_output_base_tokens;
    uint64_t pdf_tokens_per_page;
    double audio_tokens_per_sec;
    double video_tokens_per_sec;
    double input_usd_per_m;
    double output_usd_per_m;
    double cache_read_usd_per_m;
    double cache_write_usd_per_m;
    double batch_discount;
    uint64_t tier2_threshold_tokens;
    double tier2_input_usd_per_m;
    double tier2_output_usd_per_m;
    uint32_t flags;
    uint32_t id_len;
    uint8_t id_bytes[96];
} AnytokModelMetaC;

int32_t anytok_get_model_meta(
    const uint8_t* model_ptr,
    size_t model_len,
    AnytokModelMetaC* out_meta
);

int64_t anytok_count_image_tokens(
    const uint8_t* model_ptr,
    size_t model_len,
    uint32_t width,
    uint32_t height,
    int32_t detail_code
);

#ifdef __cplusplus
}
#endif

#endif /* ANYTOK_H */

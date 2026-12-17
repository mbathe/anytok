//! Zero-copy, panic-proof C-ABI FFI (`libanytok.so` / `libanytok.a`) for Go (CGO), C/C++, Zig, .NET, Java, and PHP.
//! Every `extern "C"` boundary is wrapped in `std::panic::catch_unwind` so no Rust panic can ever crash a Go host runtime.

use std::borrow::Cow;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::slice;
use std::str;

use anytok_core::{
    CostOptions, FitOptions, ImageDetail, NormalizedPayload, VisionSpec, XrayFastReport,
    XrayPartKind, XrayPartSlice, audit_directory,
    bpe::{
        count_model_tokens_with_special, count_raw_bytes_lossy, preload_all_exact_tables,
    },
    compare, count, fit_json_payload, global_registry, is_exact_model, resolve_model_fast,
    simd::is_pure_ascii_simd,
    xray, xray_fast_json_bytes, xray_fast_parts,
};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Error code returned by integer FFI functions when a Rust panic is safely caught at the FFI boundary.
pub const ANYTOK_ERR_PANIC: i64 = -2;

/// Zero-copy fast-path on valid UTF-8 (`0` allocations); seamlessly falls back to Unicode `U+FFFD`
/// replacement (`String::from_utf8_lossy`) if caller bytes contain invalid UTF-8 sequences!
#[inline]
unsafe fn slice_to_lossy_str<'a>(ptr: *const u8, len: usize) -> Result<Cow<'a, str>, String> {
    if len == 0 {
        return Ok(Cow::Borrowed(""));
    }
    if ptr.is_null() {
        return Err("Null pointer with non-zero length".to_string());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    match str::from_utf8(bytes) {
        Ok(s) => Ok(Cow::Borrowed(s)),
        Err(_) => Ok(String::from_utf8_lossy(bytes)),
    }
}

#[inline]
unsafe fn slice_to_str<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 {
        return Ok("");
    }
    if ptr.is_null() {
        return Err("Null pointer with non-zero length".to_string());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    str::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 input: {e}"))
}

#[inline]
unsafe fn opt_slice_to_str<'a>(ptr: *const u8, len: usize) -> Result<Option<&'a str>, String> {
    if ptr.is_null() || len == 0 {
        return Ok(None);
    }
    let s = unsafe { slice_to_str(ptr, len) }?;
    Ok(Some(s))
}

fn into_c_json<T: Serialize>(res: Result<T, String>, out_len: *mut usize) -> *mut c_char {
    let json_str = match res {
        Ok(val) => serde_json::to_string(&json!({ "ok": true, "data": val }))
            .unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{e}\"}}")),
        Err(err) => serde_json::to_string(&json!({ "ok": false, "error": err }))
            .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"serialization failed\"}".to_string()),
    };
    let clean = json_str.replace('\0', "");
    if !out_len.is_null() {
        unsafe {
            *out_len = clean.len();
        }
    }
    match CString::new(clean) {
        Ok(cs) => cs.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

fn guarded_c_json<T, F>(out_len: *mut usize, f: F) -> *mut c_char
where
    T: Serialize,
    F: FnOnce() -> Result<T, String>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => into_c_json(res, out_len),
        Err(_) => into_c_json::<Value>(
            Err("internal rust panic safely caught at FFI boundary".to_string()),
            out_len,
        ),
    }
}

fn parse_payload_str(raw: &str) -> NormalizedPayload {
    if let Ok(v) = serde_json::from_str::<Value>(raw)
        && v.is_object()
    {
        return NormalizedPayload::from_json_value(&v);
    }
    NormalizedPayload::from_plain_text(raw.to_owned())
}

#[unsafe(no_mangle)]
pub extern "C" fn anytok_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub extern "C" fn anytok_sync() {
    let _ = catch_unwind(preload_all_exact_tables);
}

/// Zero-copy raw text token count directly on caller memory (`0` `C.CString` allocations in Go!).
/// Invalid UTF-8 bytes are automatically decoded lossily (`U+FFFD`) with zero overhead on valid UTF-8.
/// Returns `>= 0` on success, `-1` on unknown model / null pointer, or `-2` if an internal panic was caught.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_count_raw_slice(
    text_ptr: *const u8,
    text_len: usize,
    model_ptr: *const u8,
    model_len: usize,
) -> i64 {
    unsafe { anytok_count_raw_slice_ext(text_ptr, text_len, model_ptr, model_len, 0) }
}

/// Extended zero-copy raw text token count with explicit `allow_special` flag:
/// - `allow_special == 0` (default): ordinary plain-text tokenization (`0.00 ns` overhead, like `tiktoken.encode_ordinary`).
/// - `allow_special != 0`: recognizes official special tokens (`<|im_end|>`, `<|endoftext|>`, `<｜User｜>`, `<s>`, `[CLS]`) as 1 token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_count_raw_slice_ext(
    text_ptr: *const u8,
    text_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    allow_special: i32,
) -> i64 {
    match catch_unwind(AssertUnwindSafe(|| {
        if text_len > 0 && text_ptr.is_null() {
            return -1;
        }
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let model_id = model_opt.unwrap_or("openai/gpt-4o");
        let Some(spec) = resolve_model_fast(model_id) else {
            return -1;
        };
        if text_len == 0 {
            return 0;
        }
        let bytes = unsafe { slice::from_raw_parts(text_ptr, text_len) };

        if allow_special == 0 {
            return count_raw_bytes_lossy(bytes, spec.tokenizer) as i64;
        }

        let text: Cow<'_, str> = if is_pure_ascii_simd(bytes) {
            Cow::Borrowed(unsafe { str::from_utf8_unchecked(bytes) })
        } else {
            match str::from_utf8(bytes) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => String::from_utf8_lossy(bytes),
            }
        };
        count_model_tokens_with_special(&text, model_id, &spec.id, spec.tokenizer) as i64
    })) {
        Ok(v) => v,
        Err(_) => ANYTOK_ERR_PANIC,
    }
}

/// Multi-core `rayon` parallel batch count across `num_items` caller slices in a single FFI crossing!
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_count_batch_slices(
    text_ptrs: *const *const u8,
    text_lens: *const usize,
    num_items: usize,
    model_ptr: *const u8,
    model_len: usize,
    out_counts: *mut u64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if num_items == 0 {
            return 0;
        }
        if text_ptrs.is_null() || text_lens.is_null() || out_counts.is_null() {
            return -1;
        }
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let model_id = model_opt.unwrap_or("openai/gpt-4o");
        let Some(spec) = resolve_model_fast(model_id) else {
            return -1;
        };
        let fam = spec.tokenizer;

        let ptrs = unsafe { slice::from_raw_parts(text_ptrs, num_items) };
        let lens = unsafe { slice::from_raw_parts(text_lens, num_items) };
        let mut raw_slices = Vec::with_capacity(num_items);
        for i in 0..num_items {
            if lens[i] > 0 && ptrs[i].is_null() {
                return -1;
            }
            let b = if lens[i] == 0 {
                &[][..]
            } else {
                unsafe { slice::from_raw_parts(ptrs[i], lens[i]) }
            };
            raw_slices.push(b);
        }

        let out = unsafe { slice::from_raw_parts_mut(out_counts, num_items) };
        out.par_iter_mut()
            .zip(raw_slices.par_iter())
            .for_each(|(dst, &b)| {
                *dst = count_raw_bytes_lossy(b, fam) as u64;
            });
        0
    })) {
        Ok(rc) => rc,
        Err(_) => -2,
    }
}

/// Go CGO `cgocheck`-safe packed multi-core `rayon` batch counter (`0` nested pointers!).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_count_batch_packed(
    blob_ptr: *const u8,
    offsets_ptr: *const usize,
    num_items: usize,
    model_ptr: *const u8,
    model_len: usize,
    out_counts: *mut u64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if num_items == 0 {
            return 0;
        }
        if offsets_ptr.is_null() || out_counts.is_null() {
            return -1;
        }
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let model_id = model_opt.unwrap_or("openai/gpt-4o");
        let Some(spec) = resolve_model_fast(model_id) else {
            return -1;
        };
        let fam = spec.tokenizer;

        let offsets = unsafe { slice::from_raw_parts(offsets_ptr, num_items + 1) };
        let total_bytes = offsets[num_items];
        if total_bytes > 0 && blob_ptr.is_null() {
            return -1;
        }
        let blob = if total_bytes == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(blob_ptr, total_bytes) }
        };

        let mut raw_slices = Vec::with_capacity(num_items);
        for i in 0..num_items {
            let s_off = offsets[i];
            let e_off = offsets[i + 1];
            if e_off < s_off || e_off > blob.len() {
                return -1;
            }
            raw_slices.push(&blob[s_off..e_off]);
        }

        let out = unsafe { slice::from_raw_parts_mut(out_counts, num_items) };
        out.par_iter_mut()
            .zip(raw_slices.par_iter())
            .for_each(|(dst, &b)| {
                *dst = count_raw_bytes_lossy(b, fam) as u64;
            });
        0
    })) {
        Ok(rc) => rc,
        Err(_) => -2,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_count_json(
    payload_ptr: *const u8,
    payload_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    output_tokens: usize,
    batch_mode: i32,
    out_len: *mut usize,
) -> *mut c_char {
    guarded_c_json(out_len, || {
        let raw = unsafe { slice_to_lossy_str(payload_ptr, payload_len) }?;
        let model = unsafe { opt_slice_to_str(model_ptr, model_len) }?;
        let norm = parse_payload_str(&raw);
        count(
            &norm,
            model,
            CostOptions {
                expected_output_tokens: output_tokens,
                batch_mode: batch_mode != 0,
                ..CostOptions::default()
            },
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_xray_json(
    payload_ptr: *const u8,
    payload_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    output_tokens: usize,
    out_len: *mut usize,
) -> *mut c_char {
    guarded_c_json(out_len, || {
        let raw = unsafe { slice_to_lossy_str(payload_ptr, payload_len) }?;
        let model = unsafe { opt_slice_to_str(model_ptr, model_len) }?;
        let norm = parse_payload_str(&raw);
        xray(
            &norm,
            model,
            CostOptions {
                expected_output_tokens: output_tokens,
                ..CostOptions::default()
            },
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_compare_json(
    payload_ptr: *const u8,
    payload_len: usize,
    all_models: i32,
    output_tokens: usize,
    out_len: *mut usize,
) -> *mut c_char {
    guarded_c_json(out_len, || -> Result<_, String> {
        let raw = unsafe { slice_to_lossy_str(payload_ptr, payload_len) }?;
        let norm = parse_payload_str(&raw);
        let explicit: Option<Vec<String>> = if all_models != 0 {
            Some(
                global_registry()
                    .all_models()
                    .iter()
                    .map(|m| m.id.clone())
                    .collect(),
            )
        } else {
            None
        };
        Ok(compare(
            &norm,
            explicit.as_deref(),
            CostOptions {
                expected_output_tokens: output_tokens,
                ..CostOptions::default()
            },
        ))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_audit_json(
    dir_ptr: *const u8,
    dir_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    out_len: *mut usize,
) -> *mut c_char {
    guarded_c_json(out_len, || {
        let dir = unsafe { opt_slice_to_str(dir_ptr, dir_len) }?.unwrap_or(".");
        let model = unsafe { opt_slice_to_str(model_ptr, model_len) }?;
        audit_directory(Path::new(dir), model)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_fit_json(
    payload_ptr: *const u8,
    payload_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    max_input_tokens: i64,
    max_cost_usd: f64,
    out_len: *mut usize,
) -> *mut c_char {
    guarded_c_json(out_len, || {
        let raw = unsafe { slice_to_str(payload_ptr, payload_len) }?;
        let model = unsafe { opt_slice_to_str(model_ptr, model_len) }?.unwrap_or("openai/gpt-4o");
        let val: Value =
            serde_json::from_str(raw).map_err(|e| format!("Invalid JSON payload: {e}"))?;
        fit_json_payload(
            val,
            &FitOptions {
                model: model.to_string(),
                max_input_tokens: if max_input_tokens > 0 {
                    Some(max_input_tokens as usize)
                } else {
                    None
                },
                max_cost_usd: if max_cost_usd > 0.0 {
                    Some(max_cost_usd)
                } else {
                    None
                },
                reserve_output_tokens: 0,
                max_old_tool_result_chars: 1200,
            },
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn anytok_list_models_json(out_len: *mut usize) -> *mut c_char {
    guarded_c_json(out_len, || Ok(global_registry().all_models()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_free_string(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            unsafe {
                let _ = CString::from_raw(ptr);
            }
        }
    }));
}

/// Returns `1` if `model` uses an embedded official open vocabulary (`100%` bit-for-bit exact),
/// `0` if `model` uses a closed proprietary server-only tokenizer (`Claude`, `Gemini`, `Nova`, `Grok-3/4`)
/// where `anytok` provides a local calibrated approximation, `-1` if `model` is unknown, or `-2` on caught panic.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_is_exact_model(
    model_ptr: *const u8,
    model_len: usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let model_id = model_opt.unwrap_or("openai/gpt-4o");
        match is_exact_model(model_id) {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        }
    })) {
        Ok(rc) => rc,
        Err(_) => -2,
    }
}

/// Test-only FFI entrypoint that intentionally triggers a Rust `panic!()` inside `catch_unwind`
/// to verify empirically from Go (`go test`) that a Rust panic NEVER crashes the Go process!
#[unsafe(no_mangle)]
pub extern "C" fn anytok_test_simulate_panic() -> i32 {
    match catch_unwind(|| {
        panic!("simulated rust panic across CGO boundary");
    }) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

/// Zero-allocation stack-friendly binary C-ABI X-Ray report (`0` `CString` mallocs, `0` JSON serialize/unmarshal!).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AnytokXrayFastC {
    pub total_input_tokens: u64,
    pub context_window: u64,
    pub cacheable_prefix_tokens: u64,

    pub instructions_tokens: u64,
    pub tools_tokens: u64,
    pub messages_total_tokens: u64,
    pub user_messages_tokens: u64,
    pub last_user_tokens: u64,
    pub assistant_messages_tokens: u64,
    pub reasoning_tokens: u64,
    pub tool_calls_tokens: u64,
    pub tool_results_tokens: u64,
    pub media_total_tokens: u64,
    pub image_tokens: u64,
    pub pdf_tokens: u64,
    pub audio_video_tokens: u64,
    pub structured_output_tokens: u64,
    pub framing_overhead_tokens: u64,

    pub context_used_pct: f64,
    pub instructions_pct: f64,
    pub tools_pct: f64,
    pub messages_total_pct: f64,
    pub user_messages_pct: f64,
    pub last_user_pct: f64,
    pub assistant_messages_pct: f64,
    pub reasoning_pct: f64,
    pub tool_calls_pct: f64,
    pub tool_results_pct: f64,
    pub media_pct: f64,
    pub structured_output_pct: f64,
    pub framing_overhead_pct: f64,

    pub input_cost_usd: f64,
    pub cached_read_cost_usd: f64,
    pub cache_write_cost_usd: f64,
    pub output_cost_usd: f64,
    pub total_cost_usd: f64,
    pub uncached_baseline_usd: f64,
    pub cache_savings_usd: f64,

    pub message_count: u32,
    pub tool_count: u32,
    pub tool_call_count: u32,
    pub tool_result_count: u32,
    /// Bit 0: exact_tokenizer, Bit 1: tier2_triggered, Bit 2: has_cache_buster,
    /// Bit 3: has_tool_bloat, Bit 4: context_exceeded, Bit 5: unsupported_modality.
    pub flags: u32,
    pub _reserved: u32,
}

#[inline]
fn fill_c_xray_fast(r: &XrayFastReport, dst: &mut AnytokXrayFastC) {
    let mut flags = 0u32;
    if r.exact_tokenizer {
        flags |= 1 << 0;
    }
    if r.cost.tier2_triggered {
        flags |= 1 << 1;
    }
    if r.has_cache_buster {
        flags |= 1 << 2;
    }
    if r.has_tool_bloat {
        flags |= 1 << 3;
    }
    if r.context_exceeded {
        flags |= 1 << 4;
    }
    if r.unsupported_modality {
        flags |= 1 << 5;
    }
    *dst = AnytokXrayFastC {
        total_input_tokens: r.total_input_tokens as u64,
        context_window: r.context_window as u64,
        cacheable_prefix_tokens: r.cacheable_prefix_tokens as u64,
        instructions_tokens: r.instructions_tokens as u64,
        tools_tokens: r.tools_tokens as u64,
        messages_total_tokens: r.messages_total_tokens as u64,
        user_messages_tokens: r.user_messages_tokens as u64,
        last_user_tokens: r.last_user_tokens as u64,
        assistant_messages_tokens: r.assistant_messages_tokens as u64,
        reasoning_tokens: r.reasoning_tokens as u64,
        tool_calls_tokens: r.tool_calls_tokens as u64,
        tool_results_tokens: r.tool_results_tokens as u64,
        media_total_tokens: r.media_total_tokens as u64,
        image_tokens: r.image_tokens as u64,
        pdf_tokens: r.pdf_tokens as u64,
        audio_video_tokens: r.audio_video_tokens as u64,
        structured_output_tokens: r.structured_output_tokens as u64,
        framing_overhead_tokens: r.framing_overhead_tokens as u64,
        context_used_pct: r.context_used_pct,
        instructions_pct: r.shares.instructions_pct,
        tools_pct: r.shares.tools_pct,
        messages_total_pct: r.shares.messages_total_pct,
        user_messages_pct: r.shares.user_messages_pct,
        last_user_pct: r.shares.last_user_pct,
        assistant_messages_pct: r.shares.assistant_messages_pct,
        reasoning_pct: r.shares.reasoning_pct,
        tool_calls_pct: r.shares.tool_calls_pct,
        tool_results_pct: r.shares.tool_results_pct,
        media_pct: r.shares.media_pct,
        structured_output_pct: r.shares.structured_output_pct,
        framing_overhead_pct: r.shares.framing_overhead_pct,
        input_cost_usd: r.cost.input_cost_usd,
        cached_read_cost_usd: r.cost.cached_read_cost_usd,
        cache_write_cost_usd: r.cost.cache_write_cost_usd,
        output_cost_usd: r.cost.output_cost_usd,
        total_cost_usd: r.cost.total_cost_usd,
        uncached_baseline_usd: r.cost.uncached_baseline_usd,
        cache_savings_usd: r.cost.cache_savings_usd,
        message_count: r.message_count as u32,
        tool_count: r.tool_count as u32,
        tool_call_count: r.tool_call_count as u32,
        tool_result_count: r.tool_result_count as u32,
        flags,
        _reserved: 0,
    };
}

/// Zero-DOM streaming JSON X-Ray writing directly into caller stack struct `out_report` (`0` heap allocations across FFI!).
/// Returns `0` on success, `-1` on invalid arguments / unknown model, or `-2` on caught panic.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_xray_fast_json(
    payload_ptr: *const u8,
    payload_len: usize,
    model_ptr: *const u8,
    model_len: usize,
    output_tokens: usize,
    batch_mode: i32,
    out_report: *mut AnytokXrayFastC,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if out_report.is_null() || (payload_len > 0 && payload_ptr.is_null()) {
            return -1;
        }
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let raw = if payload_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(payload_ptr, payload_len) }
        };
        let opts = CostOptions {
            expected_output_tokens: output_tokens,
            batch_mode: batch_mode != 0,
            ..CostOptions::default()
        };
        let Ok(rep) = xray_fast_json_bytes(raw, model_opt, opts) else {
            return -1;
        };
        fill_c_xray_fast(&rep, unsafe { &mut *out_report });
        0
    })) {
        Ok(rc) => rc,
        Err(_) => -2,
    }
}

/// Go `cgocheck=2`-safe packed pre-parsed parts X-Ray (`0` JSON serialize/parse, `0` nested pointers!).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_xray_fast_parts_packed(
    blob_ptr: *const u8,
    offsets_ptr: *const usize,
    kinds_ptr: *const u8,
    prop_counts_ptr: *const u32,
    enum_counts_ptr: *const u32,
    num_parts: usize,
    model_ptr: *const u8,
    model_len: usize,
    output_tokens: usize,
    batch_mode: i32,
    out_report: *mut AnytokXrayFastC,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if out_report.is_null() {
            return -1;
        }
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let mut parts = Vec::with_capacity(num_parts);
        if num_parts > 0 {
            if offsets_ptr.is_null()
                || kinds_ptr.is_null()
                || prop_counts_ptr.is_null()
                || enum_counts_ptr.is_null()
            {
                return -1;
            }
            let offsets = unsafe { slice::from_raw_parts(offsets_ptr, num_parts + 1) };
            let total_bytes = offsets[num_parts];
            if total_bytes > 0 && blob_ptr.is_null() {
                return -1;
            }
            let blob = if total_bytes == 0 {
                &[][..]
            } else {
                unsafe { slice::from_raw_parts(blob_ptr, total_bytes) }
            };
            let kinds = unsafe { slice::from_raw_parts(kinds_ptr, num_parts) };
            let props = unsafe { slice::from_raw_parts(prop_counts_ptr, num_parts) };
            let enums = unsafe { slice::from_raw_parts(enum_counts_ptr, num_parts) };

            for i in 0..num_parts {
                let s = offsets[i];
                let e = offsets[i + 1];
                if e < s || e > blob.len() {
                    return -1;
                }
                let Some(kind) = XrayPartKind::from_u8(kinds[i]) else {
                    return -1;
                };
                parts.push(XrayPartSlice {
                    kind,
                    bytes: &blob[s..e],
                    property_count: props[i],
                    enum_count: enums[i],
                });
            }
        }
        let opts = CostOptions {
            expected_output_tokens: output_tokens,
            batch_mode: batch_mode != 0,
            ..CostOptions::default()
        };
        let Ok(rep) = xray_fast_parts(&parts, model_opt, opts) else {
            return -1;
        };
        fill_c_xray_fast(&rep, unsafe { &mut *out_report });
        0
    })) {
        Ok(rc) => rc,
        Err(_) => -2,
    }
}

/// Static model specification metadata for pure-Go nanosecond `anytok.Session` (`~5-8 ns` 1M-token X-Ray in Go!).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AnytokModelMetaC {
    pub context_window: u64,
    pub base_tokens: u64,
    pub per_message_tokens: u64,
    pub per_name_tokens: u64,
    pub tool_call_tokens: u64,
    pub tool_result_tokens: u64,
    pub tool_activation_tokens: u64,
    pub per_tool_tokens: u64,
    pub per_property_tokens: u64,
    pub enum_item_tokens: u64,
    pub structured_output_base_tokens: u64,
    pub pdf_tokens_per_page: u64,
    pub audio_tokens_per_sec: f64,
    pub video_tokens_per_sec: f64,
    pub input_usd_per_m: f64,
    pub output_usd_per_m: f64,
    pub cache_read_usd_per_m: f64,
    pub cache_write_usd_per_m: f64,
    pub batch_discount: f64,
    pub tier2_threshold_tokens: u64, // 0 if none
    pub tier2_input_usd_per_m: f64,
    pub tier2_output_usd_per_m: f64,
    /// Bit 0: exact_tokenizer, Bit 1: is_anthropic, Bit 2: supports_vision
    pub flags: u32,
    pub id_len: u32,
    pub id_bytes: [u8; 96],
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_get_model_meta(
    model_ptr: *const u8,
    model_len: usize,
    out_meta: *mut AnytokModelMetaC,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if out_meta.is_null() {
            return -1;
        }
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let mid = model_opt.unwrap_or("openai/gpt-4o");
        let Some(spec) = resolve_model_fast(mid) else {
            return -1;
        };
        let mut flags = 0u32;
        if is_exact_model(mid).unwrap_or(false) {
            flags |= 1 << 0;
        }
        if spec.provider.eq_ignore_ascii_case("anthropic") {
            flags |= 1 << 1;
        }
        if !matches!(spec.vision, VisionSpec::Unsupported) {
            flags |= 1 << 2;
        }
        let mut id_bytes = [0u8; 96];
        let copy_len = spec.id.len().min(96);
        id_bytes[..copy_len].copy_from_slice(&spec.id.as_bytes()[..copy_len]);

        let dst = unsafe { &mut *out_meta };
        *dst = AnytokModelMetaC {
            context_window: spec.context_window as u64,
            base_tokens: spec.chat_overhead.base_tokens as u64,
            per_message_tokens: spec.chat_overhead.per_message_tokens as u64,
            per_name_tokens: spec.chat_overhead.per_name_tokens as u64,
            tool_call_tokens: spec.chat_overhead.tool_call_tokens as u64,
            tool_result_tokens: spec.chat_overhead.tool_result_tokens as u64,
            tool_activation_tokens: spec.tools_overhead.activation_tokens as u64,
            per_tool_tokens: spec.tools_overhead.per_tool_tokens as u64,
            per_property_tokens: spec.tools_overhead.per_property_tokens as u64,
            enum_item_tokens: spec.tools_overhead.enum_item_tokens as u64,
            structured_output_base_tokens: spec.tools_overhead.structured_output_base_tokens as u64,
            pdf_tokens_per_page: spec.media.pdf_tokens_per_page as u64,
            audio_tokens_per_sec: spec.media.audio_tokens_per_sec,
            video_tokens_per_sec: spec.media.video_tokens_per_sec,
            input_usd_per_m: spec.pricing.input_usd_per_m,
            output_usd_per_m: spec.pricing.output_usd_per_m,
            cache_read_usd_per_m: spec.pricing.cache_read_usd_per_m,
            cache_write_usd_per_m: spec.pricing.cache_write_usd_per_m,
            batch_discount: spec.pricing.batch_discount,
            tier2_threshold_tokens: spec.pricing.tier2_threshold_tokens.unwrap_or(0) as u64,
            tier2_input_usd_per_m: spec
                .pricing
                .tier2_input_usd_per_m
                .unwrap_or(spec.pricing.input_usd_per_m),
            tier2_output_usd_per_m: spec
                .pricing
                .tier2_output_usd_per_m
                .unwrap_or(spec.pricing.output_usd_per_m),
            flags,
            id_len: copy_len as u32,
            id_bytes,
        };
        0
    })) {
        Ok(rc) => rc,
        Err(_) => -2,
    }
}

/// Computes exact model-specific vision image tokens from `(width, height, detail)` (`0=auto`, `1=low`, `2=high`).
/// Returns `>= 0` on success, `0` if vision unsupported, `-1` if unknown model, `-2` on caught panic.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anytok_count_image_tokens(
    model_ptr: *const u8,
    model_len: usize,
    width: u32,
    height: u32,
    detail_code: i32,
) -> i64 {
    match catch_unwind(AssertUnwindSafe(|| {
        let Ok(model_opt) = (unsafe { opt_slice_to_str(model_ptr, model_len) }) else {
            return -1;
        };
        let mid = model_opt.unwrap_or("openai/gpt-4o");
        let Some(spec) = resolve_model_fast(mid) else {
            return -1;
        };
        if matches!(spec.vision, VisionSpec::Unsupported) {
            return 0;
        }
        let detail = match detail_code {
            1 => ImageDetail::Low,
            2 => ImageDetail::High,
            _ => ImageDetail::Auto,
        };
        let (tok, _) = spec.vision.count_image_tokens(width, height, detail);
        tok as i64
    })) {
        Ok(v) => v,
        Err(_) => ANYTOK_ERR_PANIC,
    }
}

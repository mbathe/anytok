//! Zero-copy, panic-proof C-ABI FFI (`libanytok.so` / `libanytok.a`) for Go (CGO), C/C++, Zig, .NET, Java, and PHP.
//! Every `extern "C"` boundary is wrapped in `std::panic::catch_unwind` so no Rust panic can ever crash a Go host runtime.

use std::borrow::Cow;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::slice;
use std::str;

use anytok_core::{
    CostOptions, FitOptions, NormalizedPayload, audit_directory,
    bpe::{
        count_model_tokens_with_special, count_raw_bytes_lossy, preload_all_exact_tables,
    },
    compare, count, fit_json_payload, global_registry, is_exact_model, resolve_model_fast,
    simd::is_pure_ascii_simd,
    xray,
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

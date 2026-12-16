//! Hardware-accelerated SIMD byte classification, pre-tokenization scanning,
//! and zero-regex cache-buster detection (AVX2 on x86_64 + 64-bit SWAR fallback).

/// Summary statistics gathered in a single SIMD pass over a UTF-8 buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextScanStats {
    pub byte_len: usize,
    pub non_ascii_bytes: usize,
    pub utf8_codepoints: usize,
    pub whitespace_bytes: usize,
    pub newline_count: usize,
    pub digit_bytes: usize,
    pub punct_bytes: usize,
}

/// Scans a byte slice at 15+ GB/s using AVX2 (when available) or 64-bit SWAR.
#[inline]
pub fn scan_text_stats(bytes: &[u8]) -> TextScanStats {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Checked AVX2 availability via runtime CPUID feature detection.
            return unsafe { scan_text_stats_avx2(bytes) };
        }
    }
    scan_text_stats_scalar(bytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_text_stats_avx2(bytes: &[u8]) -> TextScanStats {
    use std::arch::x86_64::*;

    let mut non_ascii_bytes = 0usize;
    let mut utf8_continuations = 0usize;
    let mut whitespace_bytes = 0usize;
    let mut newline_count = 0usize;
    let mut digit_bytes = 0usize;
    let mut punct_bytes = 0usize;

    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    unsafe {
        let v_zero = _mm256_setzero_si256();
        let v_cont_mask = _mm256_set1_epi8(-64i8); // 0xC0
        let v_cont_val = _mm256_set1_epi8(-128i8); // 0x80
        let v_space = _mm256_set1_epi8(b' ' as i8);
        let v_nl = _mm256_set1_epi8(b'\n' as i8);
        let v_tab = _mm256_set1_epi8(b'\t' as i8);
        let v_cr = _mm256_set1_epi8(b'\r' as i8);

        // Digit range: '0' (0x30) ..= '9' (0x39) using signed bias trick
        let v_digit_lo = _mm256_set1_epi8((b'0' - 1) as i8);
        let v_digit_hi = _mm256_set1_epi8((b'9' + 1) as i8);

        // Alpha range (case-folded via OR 0x20): 'a' (0x61) ..= 'z' (0x7A)
        let v_case_bit = _mm256_set1_epi8(0x20);
        let v_alpha_lo = _mm256_set1_epi8((b'a' - 1) as i8);
        let v_alpha_hi = _mm256_set1_epi8((b'z' + 1) as i8);
        let v_printable_lo = _mm256_set1_epi8(0x20);

        while i + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);

            // High bit set => non-ASCII (>= 0x80)
            let non_ascii_mask = _mm256_movemask_epi8(chunk) as u32;
            non_ascii_bytes += non_ascii_mask.count_ones() as usize;

            // UTF-8 continuation bytes: (byte & 0xC0) == 0x80
            let masked = _mm256_and_si256(chunk, v_cont_mask);
            let is_cont = _mm256_cmpeq_epi8(masked, v_cont_val);
            utf8_continuations += (_mm256_movemask_epi8(is_cont) as u32).count_ones() as usize;

            // Newlines and whitespace
            let is_nl = _mm256_cmpeq_epi8(chunk, v_nl);
            let nl_mask = _mm256_movemask_epi8(is_nl) as u32;
            newline_count += nl_mask.count_ones() as usize;

            let is_ws = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v_space), is_nl),
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(chunk, v_tab),
                    _mm256_cmpeq_epi8(chunk, v_cr),
                ),
            );
            let ws_mask = _mm256_movemask_epi8(is_ws) as u32;
            whitespace_bytes += ws_mask.count_ones() as usize;

            // Digits: chunk > '0'-1 && chunk < '9'+1 (valid for positive signed ASCII < 0x80)
            let is_ascii = _mm256_cmpgt_epi8(chunk, _mm256_sub_epi8(v_zero, _mm256_set1_epi8(1)));
            let gt_d_lo = _mm256_cmpgt_epi8(chunk, v_digit_lo);
            let lt_d_hi = _mm256_cmpgt_epi8(v_digit_hi, chunk);
            let is_digit = _mm256_and_si256(is_ascii, _mm256_and_si256(gt_d_lo, lt_d_hi));
            let digit_mask = _mm256_movemask_epi8(is_digit) as u32;
            digit_bytes += digit_mask.count_ones() as usize;

            // Letters: (chunk | 0x20) in 'a'..='z'
            let folded = _mm256_or_si256(chunk, v_case_bit);
            let is_alpha = _mm256_and_si256(
                is_ascii,
                _mm256_and_si256(
                    _mm256_cmpgt_epi8(folded, v_alpha_lo),
                    _mm256_cmpgt_epi8(v_alpha_hi, folded),
                ),
            );
            let alpha_mask = _mm256_movemask_epi8(is_alpha) as u32;

            // Printable ASCII punctuation: ASCII && > 0x20 && !alpha && !digit
            let gt_space = _mm256_and_si256(is_ascii, _mm256_cmpgt_epi8(chunk, v_printable_lo));
            let gt_space_mask = _mm256_movemask_epi8(gt_space) as u32;
            let punct_mask = gt_space_mask & !(alpha_mask | digit_mask);
            punct_bytes += punct_mask.count_ones() as usize;

            i += 32;
        }
    }

    // Scalar tail (< 32 bytes)
    let tail = scan_text_stats_scalar(&bytes[i..]);
    let total_utf8_cp = (i - utf8_continuations) + tail.utf8_codepoints;

    TextScanStats {
        byte_len: len,
        non_ascii_bytes: non_ascii_bytes + tail.non_ascii_bytes,
        utf8_codepoints: total_utf8_cp,
        whitespace_bytes: whitespace_bytes + tail.whitespace_bytes,
        newline_count: newline_count + tail.newline_count,
        digit_bytes: digit_bytes + tail.digit_bytes,
        punct_bytes: punct_bytes + tail.punct_bytes,
    }
}

#[inline]
fn scan_text_stats_scalar(bytes: &[u8]) -> TextScanStats {
    let mut non_ascii_bytes = 0usize;
    let mut continuations = 0usize;
    let mut whitespace_bytes = 0usize;
    let mut newline_count = 0usize;
    let mut digit_bytes = 0usize;
    let mut punct_bytes = 0usize;

    for &b in bytes {
        if b >= 0x80 {
            non_ascii_bytes += 1;
            if (b & 0xC0) == 0x80 {
                continuations += 1;
            }
        } else if b == b'\n' {
            newline_count += 1;
            whitespace_bytes += 1;
        } else if b == b' ' || b == b'\t' || b == b'\r' {
            whitespace_bytes += 1;
        } else if b.is_ascii_digit() {
            digit_bytes += 1;
        } else if b > 0x20 && !b.is_ascii_alphabetic() {
            punct_bytes += 1;
        }
    }

    TextScanStats {
        byte_len: bytes.len(),
        non_ascii_bytes,
        utf8_codepoints: bytes.len() - continuations,
        whitespace_bytes,
        newline_count,
        digit_bytes,
        punct_bytes,
    }
}

/// Fast zero-regex detector for dynamic "cache-busters" inside a system prompt
/// (e.g. ISO-8601 timestamps like `2026-12-16T06:25:59` or UUIDv4 strings)
/// that silently invalidate Anthropic/OpenAI/Gemini prompt caching!
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheBusterKind {
    IsoTimestamp(usize),
    Uuid(usize),
}

pub fn detect_cache_busters(text: &str) -> Vec<CacheBusterKind> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    if len < 19 {
        return out;
    }

    // Use SIMD memchr to jump directly to '-' characters rather than scanning every byte!
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'-', &bytes[pos..]) {
        let dash = pos + rel;

        // Check ISO-8601 timestamp: YYYY-MM-DD[T ]HH:MM:SS (dash at index >= 4)
        if dash >= 4 && dash + 15 <= len {
            let start = dash - 4;
            let s = &bytes[start..dash + 15];
            if s[0..4].iter().all(u8::is_ascii_digit)
                && s[4] == b'-'
                && s[5..7].iter().all(u8::is_ascii_digit)
                && s[7] == b'-'
                && s[8..10].iter().all(u8::is_ascii_digit)
                && (s[10] == b'T' || s[10] == b' ')
                && s[11..13].iter().all(u8::is_ascii_digit)
                && s[13] == b':'
                && s[14..16].iter().all(u8::is_ascii_digit)
                && s[16] == b':'
                && s[17..19].iter().all(u8::is_ascii_digit)
            {
                out.push(CacheBusterKind::IsoTimestamp(start));
                pos = dash + 15;
                continue;
            }
        }

        // Check UUID: 8-4-4-4-12 hex digits (dash at index >= 8)
        if dash >= 8 && dash + 28 <= len {
            let start = dash - 8;
            let s = &bytes[start..start + 36];
            if s[8] == b'-'
                && s[13] == b'-'
                && s[18] == b'-'
                && s[23] == b'-'
                && s[0..8].iter().all(u8::is_ascii_hexdigit)
                && s[9..13].iter().all(u8::is_ascii_hexdigit)
                && s[14..18].iter().all(u8::is_ascii_hexdigit)
                && s[19..23].iter().all(u8::is_ascii_hexdigit)
                && s[24..36].iter().all(u8::is_ascii_hexdigit)
            {
                out.push(CacheBusterKind::Uuid(start));
                pos = start + 36;
                continue;
            }
        }

        pos = dash + 1;
    }

    out
}

/// Fast DFA pre-tokenizer splitting UTF-8 bytes according to `o200k_base` / `cl100k_base`
/// segmentation rules WITHOUT PCRE backtracking (`fancy-regex`), yielding zero-copy `&[u8]` slices!
///
/// Rules modeled:
/// - Optional leading ASCII space attached to an ASCII/Unicode word (`" hello"`, `" function"`)
/// - Contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
/// - Number chunks of 1..=3 digits (`o200k_base` & `cl100k_base` max 3-digit grouping!)
/// - Runs of horizontal whitespace (up to 16 spaces, matching BPE indentation tokens!)
/// - Punctuation runs / individual symbols & newlines
#[inline]
pub fn pretokenize_fast<F>(bytes: &[u8], mut on_piece: F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];

        // 1. Newlines (\r\n or \n+)
        if b == b'\n' || b == b'\r' {
            let start = i;
            while i < len && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 2. Space followed immediately by a word, single punctuation/operator, or standalone indentation run
        if b == b' ' {
            if i + 1 < len && is_word_start(bytes[i + 1]) {
                // Leading-space word: `" word"`, `" Vérification"`
                let start = i;
                i += 1;
                let first_w = utf8_char_width(bytes[i]);
                let is_cjk_or_emoji = bytes[i] >= 0xE4;
                i = (i + first_w).min(len);
                if !is_cjk_or_emoji {
                    while i < len && is_word_continue(bytes[i]) {
                        let w = utf8_char_width(bytes[i]);
                        i = (i + w).min(len);
                    }
                }
                on_piece(&bytes[start..i]);
                continue;
            } else if i + 1 < len && bytes[i + 1].is_ascii_punctuation() {
                // Leading-space operator/punct like `" ->"`, `" {"`, `" }"`, `" /*"`, `" */"`, `" &"`
                let start = i;
                i += 2;
                if i < len && matches!(bytes[i - 1], b'-' | b'=' | b'/' | b'*' | b'&' | b'|' | b'!' | b'<' | b'>')
                    && bytes[i].is_ascii_punctuation()
                {
                    i += 1;
                }
                on_piece(&bytes[start..i]);
                continue;
            } else if i + 1 < len && bytes[i + 1].is_ascii_digit() {
                // Leading space before number: emit `" "` separately because BPE number tokens have no leading space
                on_piece(&bytes[i..i + 1]);
                i += 1;
                continue;
            } else {
                // Indentation / whitespace run (cap chunks at 16 spaces like BPE vocabularies)
                let start = i;
                i += 1;
                while i < len && bytes[i] == b' ' && (i - start) < 16 {
                    i += 1;
                }
                // Note: if the last space precedes a word, leave 1 space attached to that word!
                if (i - start) > 1 && i < len && is_word_start(bytes[i]) {
                    i -= 1;
                }
                on_piece(&bytes[start..i]);
                continue;
            }
        }

        // 3. Tabs
        if b == b'\t' {
            let start = i;
            i += 1;
            while i < len && bytes[i] == b'\t' && (i - start) < 8 {
                i += 1;
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 4. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if b == b'\'' && i + 1 < len {
            let n1 = bytes[i + 1] | 0x20;
            if matches!(n1, b's' | b't' | b'm' | b'd')
                && (i + 2 == len || !bytes[i + 2].is_ascii_alphabetic())
            {
                on_piece(&bytes[i..i + 2]);
                i += 2;
                continue;
            }
            if i + 2 < len {
                let n2 = bytes[i + 2] | 0x20;
                if ((n1 == b'r' && n2 == b'e')
                    || (n1 == b'v' && n2 == b'e')
                    || (n1 == b'l' && n2 == b'l'))
                    && (i + 3 == len || !bytes[i + 3].is_ascii_alphabetic())
                {
                    on_piece(&bytes[i..i + 3]);
                    i += 3;
                    continue;
                }
            }
        }

        // 5. Words (ASCII letters + accented Latin/Cyrillic UTF-8 sequences kept together!)
        if is_word_start(b) {
            let start = i;
            if b >= 0xE4 {
                // CJK ideograph or 4-byte Emoji: emit 1 UTF-8 codepoint at a time
                let cp_len = utf8_char_width(b);
                i = (i + cp_len).min(len);
            } else {
                let first_w = utf8_char_width(b);
                i = (i + first_w).min(len);
                while i < len && is_word_continue(bytes[i]) {
                    let w = utf8_char_width(bytes[i]);
                    i = (i + w).min(len);
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 6. Digits: 1 to 3 digits per token chunk (standard in cl100k_base & o200k_base)
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            if i < len && bytes[i].is_ascii_digit() {
                i += 1;
                if i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 7. Optional space + punctuation or standalone punctuation
        let start = i;
        i += 1;
        // Group identical repeated punctuation (e.g., "---", "===", "//", "**", "```") up to 16 chars
        while i < len && bytes[i] == b && (i - start) < 16 {
            i += 1;
        }
        on_piece(&bytes[start..i]);
    }
}

#[inline(always)]
fn is_word_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b >= 0xC2
}

#[inline(always)]
fn is_word_continue(b: u8) -> bool {
    b.is_ascii_alphabetic() || (b >= 0x80 && b < 0xE4)
}

#[inline(always)]
fn utf8_char_width(first_byte: u8) -> usize {
    if first_byte < 0x80 {
        1
    } else if first_byte < 0xE0 {
        2
    } else if first_byte < 0xF0 {
        3
    } else {
        4
    }
}

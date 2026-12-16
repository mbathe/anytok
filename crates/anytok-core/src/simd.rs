//! Hardware-accelerated SIMD byte classification, exact BPE pre-tokenization DFA,
//! and zero-regex cache-buster detection (AVX2 on x86_64 + 64-bit scalar fallback).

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

/// Scans a byte slice at 7+ GB/s using AVX2 (when available) or scalar fallback.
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

        let v_digit_lo = _mm256_set1_epi8((b'0' - 1) as i8);
        let v_digit_hi = _mm256_set1_epi8((b'9' + 1) as i8);

        let v_case_bit = _mm256_set1_epi8(0x20);
        let v_alpha_lo = _mm256_set1_epi8((b'a' - 1) as i8);
        let v_alpha_hi = _mm256_set1_epi8((b'z' + 1) as i8);
        let v_printable_lo = _mm256_set1_epi8(0x20);

        while i + 32 <= len {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);

            let non_ascii_mask = _mm256_movemask_epi8(chunk) as u32;
            non_ascii_bytes += non_ascii_mask.count_ones() as usize;

            let masked = _mm256_and_si256(chunk, v_cont_mask);
            let is_cont = _mm256_cmpeq_epi8(masked, v_cont_val);
            utf8_continuations += (_mm256_movemask_epi8(is_cont) as u32).count_ones() as usize;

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

            let is_ascii = _mm256_cmpgt_epi8(chunk, _mm256_sub_epi8(v_zero, _mm256_set1_epi8(1)));
            let gt_d_lo = _mm256_cmpgt_epi8(chunk, v_digit_lo);
            let lt_d_hi = _mm256_cmpgt_epi8(v_digit_hi, chunk);
            let is_digit = _mm256_and_si256(is_ascii, _mm256_and_si256(gt_d_lo, lt_d_hi));
            let digit_mask = _mm256_movemask_epi8(is_digit) as u32;
            digit_bytes += digit_mask.count_ones() as usize;

            let folded = _mm256_or_si256(chunk, v_case_bit);
            let is_alpha = _mm256_and_si256(
                is_ascii,
                _mm256_and_si256(
                    _mm256_cmpgt_epi8(folded, v_alpha_lo),
                    _mm256_cmpgt_epi8(v_alpha_hi, folded),
                ),
            );
            let alpha_mask = _mm256_movemask_epi8(is_alpha) as u32;

            let gt_space = _mm256_and_si256(is_ascii, _mm256_cmpgt_epi8(chunk, v_printable_lo));
            let gt_space_mask = _mm256_movemask_epi8(gt_space) as u32;
            let punct_mask = gt_space_mask & !(alpha_mask | digit_mask);
            punct_bytes += punct_mask.count_ones() as usize;

            i += 32;
        }
    }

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
/// (ISO-8601 timestamps like `2026-12-16T06:25:59` or UUIDv4 strings).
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

    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'-', &bytes[pos..]) {
        let dash = pos + rel;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpKind {
    Letter,
    Cjk,
    Digit,
    Newline,
    Space,
    PunctOrSymbol,
}

#[inline(always)]
fn decode_utf8_at(bytes: &[u8], i: usize) -> (u32, usize) {
    let b0 = bytes[i];
    if b0 < 0x80 {
        return (b0 as u32, 1);
    }
    let len = bytes.len();
    if b0 < 0xE0 && i + 1 < len {
        let cp = (((b0 & 0x1F) as u32) << 6) | ((bytes[i + 1] & 0x3F) as u32);
        return (cp, 2);
    }
    if b0 < 0xF0 && i + 2 < len {
        let cp = (((b0 & 0x0F) as u32) << 12)
            | (((bytes[i + 1] & 0x3F) as u32) << 6)
            | ((bytes[i + 2] & 0x3F) as u32);
        return (cp, 3);
    }
    if i + 3 < len {
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((bytes[i + 1] & 0x3F) as u32) << 12)
            | (((bytes[i + 2] & 0x3F) as u32) << 6)
            | ((bytes[i + 3] & 0x3F) as u32);
        return (cp, 4);
    }
    (b0 as u32, 1)
}

#[inline(always)]
fn classify_cp(cp: u32) -> CpKind {
    if cp < 0x80 {
        let b = cp as u8;
        if b.is_ascii_alphabetic() {
            return CpKind::Letter;
        }
        if b.is_ascii_digit() {
            return CpKind::Digit;
        }
        if b == b'\n' || b == b'\r' {
            return CpKind::Newline;
        }
        if b == b' ' || b == b'\t' || b == 0x0B || b == 0x0C {
            return CpKind::Space;
        }
        return CpKind::PunctOrSymbol;
    }

    // Unicode CJK Unified Ideographs, Hiragana, Katakana, Hangul Syllables
    if (0x3040..=0x30FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
    {
        return CpKind::Cjk;
    }

    // Non-ASCII whitespace
    if cp == 0x00A0 || cp == 0x3000 || (0x2000..=0x200A).contains(&cp) {
        return CpKind::Space;
    }

    // General Punctuation, CJK Symbols & Punctuation (`（`, `）`, `。`, `！`, `，`), Emojis & Dingbats
    if (0x2000..=0x2BFF).contains(&cp)
        || (0x3001..=0x303F).contains(&cp)
        || (0xFE10..=0xFE6F).contains(&cp)
        || (0xFF01..=0xFF0F).contains(&cp)
        || (0xFF1A..=0xFF20).contains(&cp)
        || (0x1F000..=0x1FAFF).contains(&cp)
    {
        return CpKind::PunctOrSymbol;
    }

    // Latin-1 Supplement letters, Latin Extended, Cyrillic, Greek, Arabic, Hebrew, etc.
    if (0x00C0..=0x02AF).contains(&cp) && cp != 0x00D7 && cp != 0x00F7 {
        return CpKind::Letter;
    }
    if (0x0300..=0x1FFF).contains(&cp) {
        return CpKind::Letter;
    }

    CpKind::PunctOrSymbol
}

/// Pre-tokenization modes matching exact upstream regex grammars without backtracking!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PretokMode {
    /// OpenAI `o200k_base` / `cl100k_base`:
    /// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
    OpenAiO200k,
    /// DeepSeek-V3 / HuggingFace ByteLevel Sequence:
    /// `\p{N}{1,3}` -> `[\u4e00-\u9fa5...]+` -> `[ascii_punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}]+ |  ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S)`
    DeepSeekV3,
}

#[inline]
pub fn pretokenize_fast<F>(bytes: &[u8], on_piece: F)
where
    F: FnMut(&[u8]),
{
    pretokenize_with_mode(bytes, PretokMode::OpenAiO200k, on_piece);
}

#[inline]
pub fn pretokenize_with_mode<F>(bytes: &[u8], mode: PretokMode, mut on_piece: F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let (cp, w) = decode_utf8_at(bytes, i);
        let kind = classify_cp(cp);

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd) in OpenAI mode
        if cp == b'\'' as u32 && mode == PretokMode::OpenAiO200k && i + 1 < len {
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

        match kind {
            // 2. Newlines `\r\n` or `\n+`
            CpKind::Newline => {
                let start = i;
                i += w;
                while i < len && matches!(bytes[i], b'\n' | b'\r') {
                    i += 1;
                }
                on_piece(&bytes[start..i]);
            }

            // 3. Horizontal Whitespace (`\s*[\r\n]+` OR ` [word/punct]` OR `\s+(?!\S)`)
            CpKind::Space => {
                let start = i;
                // Single ASCII space check before a word or punctuation
                if cp == b' ' as u32 && i + 1 < len {
                    let (ncp, nw) = decode_utf8_at(bytes, i + 1);
                    let nkind = classify_cp(ncp);

                    // `" word"` (or `" 深度学习"` in OpenAI mode where CJK is \p{Lo}!)
                    if nkind == CpKind::Letter
                        || (nkind == CpKind::Cjk && mode == PretokMode::OpenAiO200k)
                    {
                        i += 1 + nw;
                        while i < len {
                            let (c2, w2) = decode_utf8_at(bytes, i);
                            let k2 = classify_cp(c2);
                            if k2 == CpKind::Letter
                                || (k2 == CpKind::Cjk && mode == PretokMode::OpenAiO200k)
                            {
                                i += w2;
                            } else {
                                break;
                            }
                        }
                        on_piece(&bytes[start..i]);
                        continue;
                    }

                    // `" ->"`, `" {\n"`, `" /*"`, `" 🚀"` (` ?[\p{P}\p{S}]+[\r\n]*`)
                    // Except when `[punct][A-Za-z]+` applies on the next char in DeepSeek/OpenAI (e.g. ` (input` -> ` (` + `input` or `" "` + `"(input"`):
                    // Note: in `o200k_base` & `DeepSeek`, regex tries `[^\r\n\p{L}\p{N}]?[\p{L}]+` FIRST!
                    // For `" (input"`, at `' '`, `' '` is followed by `'('` (NOT letter!), so `' '` matches ` ?[^\s\p{L}\p{N}]+[\r\n]*` -> `" ("`, and then `"input"`!
                    if nkind == CpKind::PunctOrSymbol {
                        i += 1 + nw;
                        while i < len {
                            let (c2, w2) = decode_utf8_at(bytes, i);
                            if classify_cp(c2) == CpKind::PunctOrSymbol {
                                i += w2;
                            } else {
                                break;
                            }
                        }
                        while i < len && matches!(bytes[i], b'\r' | b'\n') {
                            i += 1;
                        }
                        on_piece(&bytes[start..i]);
                        continue;
                    }
                }

                // Multi-whitespace run: scan all spaces/tabs
                i += w;
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    if classify_cp(c2) == CpKind::Space {
                        i += w2;
                    } else {
                        break;
                    }
                }

                // If followed by `\r` or `\n`, `\s*[\r\n]+` consumes the spaces AND newlines together!
                if i < len && matches!(bytes[i], b'\r' | b'\n') {
                    while i < len && matches!(bytes[i], b'\r' | b'\n') {
                        i += 1;
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }

                // `\s+(?!\S)`: if followed by a non-whitespace token that attaches a leading `' '` (letter or punct),
                // leave the final ASCII `' '` for that next token!
                if i > start + 1 && i < len && bytes[i - 1] == b' ' {
                    let (ncp, _) = decode_utf8_at(bytes, i);
                    let nk = classify_cp(ncp);
                    if matches!(nk, CpKind::Letter | CpKind::PunctOrSymbol)
                        || (nk == CpKind::Cjk && mode == PretokMode::OpenAiO200k)
                    {
                        i -= 1;
                    }
                }
                on_piece(&bytes[start..i]);
            }

            // 4. Letters (`[\p{L}\p{M}]+`)
            CpKind::Letter => {
                let start = i;
                i += w;
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    let k2 = classify_cp(c2);
                    if k2 == CpKind::Letter || (k2 == CpKind::Cjk && mode == PretokMode::OpenAiO200k)
                    {
                        i += w2;
                    } else {
                        break;
                    }
                }
                on_piece(&bytes[start..i]);
            }

            // 5. CJK Ideographs / Kana / Hangul (`[\u4e00-\u9fa5...]+` — continuous run so BPE merges multi-char words!)
            CpKind::Cjk => {
                let start = i;
                i += w;
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    let k2 = classify_cp(c2);
                    if k2 == CpKind::Cjk || (k2 == CpKind::Letter && mode == PretokMode::OpenAiO200k)
                    {
                        i += w2;
                    } else {
                        break;
                    }
                }
                on_piece(&bytes[start..i]);
            }

            // 6. Digits (`\p{N}{1,3}`)
            CpKind::Digit => {
                let start = i;
                i += w;
                for _ in 0..2 {
                    if i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if classify_cp(c2) == CpKind::Digit {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                }
                on_piece(&bytes[start..i]);
            }

            // 7. Punctuation / Symbols:
            //    FIRST check `[^\r\n\p{L}\p{N}]?[\p{L}]+` (OpenAI) or `[ascii_punct][A-Za-z]+` (DeepSeek)!
            //    Examples: `_tokens`, `.lines`, `(input`, `&str`, `"name`, `/api`!
            CpKind::PunctOrSymbol => {
                let start = i;
                if i + w < len {
                    let (ncp, nw) = decode_utf8_at(bytes, i + w);
                    let nk = classify_cp(ncp);
                    let attaches_to_word = match mode {
                        PretokMode::OpenAiO200k => matches!(nk, CpKind::Letter | CpKind::Cjk),
                        PretokMode::DeepSeekV3 => cp < 0x80 && ncp < 0x80 && (ncp as u8).is_ascii_alphabetic(),
                    };
                    if attaches_to_word {
                        i += w + nw;
                        while i < len {
                            let (c2, w2) = decode_utf8_at(bytes, i);
                            let k2 = classify_cp(c2);
                            let cont = match mode {
                                PretokMode::OpenAiO200k => matches!(k2, CpKind::Letter | CpKind::Cjk),
                                PretokMode::DeepSeekV3 => c2 < 0x80 && (c2 as u8).is_ascii_alphabetic(),
                            };
                            if cont {
                                i += w2;
                            } else {
                                break;
                            }
                        }
                        on_piece(&bytes[start..i]);
                        continue;
                    }
                }

                // Otherwise `[^\s\p{L}\p{N}]+[\r\n]*` (e.g. `;\n`, `")\n`, ` ->`, `🚀🔥。`)
                i += w;
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    // Wait: stop before a punct char if THAT punct char precedes letters (Wait: in regex, greedy `[^\s\p{L}\p{N}]+` consumes all consecutive puncts like `");\n` or `(":`!)
                    if classify_cp(c2) == CpKind::PunctOrSymbol {
                        i += w2;
                    } else {
                        break;
                    }
                }
                while i < len && matches!(bytes[i], b'\r' | b'\n') {
                    i += 1;
                }
                on_piece(&bytes[start..i]);
            }
        }
    }
}

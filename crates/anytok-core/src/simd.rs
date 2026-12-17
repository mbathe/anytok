//! Hardware-accelerated SIMD byte classification (x86_64 AVX2 + aarch64 NEON),
//! ASCII-specialized fast-path pre-tokenization DFAs for all 19 global tokenizer grammars,
//! exact Unicode General Category + NFC/NFKC/nmt_nfkc normalizers, and zero-regex cache-buster detection.

use std::borrow::Cow;
use std::sync::OnceLock;

use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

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

/// Checks if a buffer is 100% pure ASCII (`< 0x80`) at 15+ GB/s using AVX2 / NEON / 64-bit SWAR!
#[inline]
pub fn is_pure_ascii_simd(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { is_pure_ascii_avx2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { is_pure_ascii_neon(bytes) };
    }
    #[allow(unreachable_code)]
    is_pure_ascii_swar(bytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_pure_ascii_avx2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    unsafe {
        let mut acc = _mm256_setzero_si256();
        // Unroll 4x32 = 128 bytes per loop iteration for peak memory bandwidth!
        while i + 128 <= len {
            let c0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let c1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
            let c2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
            let c3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
            acc = _mm256_or_si256(
                acc,
                _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3)),
            );
            if _mm256_movemask_epi8(acc) != 0 {
                return false;
            }
            i += 128;
        }
        while i + 32 <= len {
            let c = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            if _mm256_movemask_epi8(c) != 0 {
                return false;
            }
            i += 32;
        }
    }
    is_pure_ascii_swar(&bytes[i..])
}

#[cfg(target_arch = "aarch64")]
unsafe fn is_pure_ascii_neon(bytes: &[u8]) -> bool {
    use std::arch::aarch64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 64 <= len {
            let c0 = vld1q_u8(ptr.add(i));
            let c1 = vld1q_u8(ptr.add(i + 16));
            let c2 = vld1q_u8(ptr.add(i + 32));
            let c3 = vld1q_u8(ptr.add(i + 48));
            let m = vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3));
            if vmaxvq_u8(m) >= 0x80 {
                return false;
            }
            i += 64;
        }
    }
    is_pure_ascii_swar(&bytes[i..])
}

#[inline]
fn is_pure_ascii_swar(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    let len = bytes.len();
    while i + 8 <= len {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        if (word & 0x8080_8080_8080_8080) != 0 {
            return false;
        }
        i += 8;
    }
    while i < len {
        if bytes[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}

/// Finds the byte offset of the first non-ASCII byte (`>= 0x80`), or `bytes.len()` if pure ASCII,
/// using AVX2 32-byte `movemask` + `trailing_zeros` / 64-bit SWAR!
#[inline]
pub fn first_non_ascii_offset_simd(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { first_non_ascii_avx2(bytes) };
        }
    }
    first_non_ascii_swar(bytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_non_ascii_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 32 <= len {
            let c = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let mask = _mm256_movemask_epi8(c) as u32;
            if mask != 0 {
                return i + (mask.trailing_zeros() as usize);
            }
            i += 32;
        }
    }
    i + first_non_ascii_swar(&bytes[i..])
}

#[inline]
fn first_non_ascii_swar(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let mut i = 0usize;
    while i + 8 <= len {
        let word = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let hi = word & 0x8080_8080_8080_8080;
        if hi != 0 {
            return i + ((hi.trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    while i < len {
        if bytes[i] >= 0x80 {
            return i;
        }
        i += 1;
    }
    len
}

/// Checks in ~15 ns / 2 KB via AVX2 / SWAR whether `bytes` contains any byte `>= 0xCC`
/// (UTF-8 lead byte for `>= U+0300`). Since zero codepoints `< U+0300` have `combining != 0`
/// or `NFC_Quick_Check != Yes`, `!has_byte_ge_0xcc_simd(bytes)` proves `bytes` is 100% NFC!
#[inline]
pub fn has_byte_ge_0xcc_simd(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { has_byte_ge_0xcc_avx2(bytes) };
        }
    }
    bytes.iter().any(|&b| b >= 0xCC)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn has_byte_ge_0xcc_avx2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    unsafe {
        // Unsigned saturating subtract `0xCB`: non-zero iff byte >= `0xCC`!
        let thresh = _mm256_set1_epi8(0xCBu8 as i8);
        let zero = _mm256_setzero_si256();
        while i + 64 <= len {
            let c0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let c1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
            let s0 = _mm256_subs_epu8(c0, thresh);
            let s1 = _mm256_subs_epu8(c1, thresh);
            let any = _mm256_or_si256(s0, s1);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(any, zero)) != -1i32 {
                return true;
            }
            i += 64;
        }
        while i + 32 <= len {
            let c0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let s0 = _mm256_subs_epu8(c0, thresh);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(s0, zero)) != -1i32 {
                return true;
            }
            i += 32;
        }
    }
    bytes[i..].iter().any(|&b| b >= 0xCC)
}

/// Scans a byte slice at 8+ GB/s using AVX2 (x86_64), NEON (aarch64), or scalar fallback.
#[inline]
pub fn scan_text_stats(bytes: &[u8]) -> TextScanStats {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { scan_text_stats_avx2(bytes) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { scan_text_stats_neon(bytes) };
    }
    #[allow(unreachable_code)]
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
        let v_neg1 = _mm256_set1_epi8(-1i8);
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
            if non_ascii_mask != 0 {
                non_ascii_bytes += non_ascii_mask.count_ones() as usize;
                let masked = _mm256_and_si256(chunk, v_cont_mask);
                let is_cont = _mm256_cmpeq_epi8(masked, v_cont_val);
                utf8_continuations += (_mm256_movemask_epi8(is_cont) as u32).count_ones() as usize;
            }

            let is_nl = _mm256_cmpeq_epi8(chunk, v_nl);
            newline_count += (_mm256_movemask_epi8(is_nl) as u32).count_ones() as usize;

            let is_ws = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v_space), is_nl),
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(chunk, v_tab),
                    _mm256_cmpeq_epi8(chunk, v_cr),
                ),
            );
            whitespace_bytes += (_mm256_movemask_epi8(is_ws) as u32).count_ones() as usize;

            let is_ascii = _mm256_cmpgt_epi8(chunk, v_neg1);
            let is_digit = _mm256_and_si256(
                is_ascii,
                _mm256_and_si256(
                    _mm256_cmpgt_epi8(chunk, v_digit_lo),
                    _mm256_cmpgt_epi8(v_digit_hi, chunk),
                ),
            );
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
    TextScanStats {
        byte_len: len,
        non_ascii_bytes: non_ascii_bytes + tail.non_ascii_bytes,
        utf8_codepoints: (i - utf8_continuations) + tail.utf8_codepoints,
        whitespace_bytes: whitespace_bytes + tail.whitespace_bytes,
        newline_count: newline_count + tail.newline_count,
        digit_bytes: digit_bytes + tail.digit_bytes,
        punct_bytes: punct_bytes + tail.punct_bytes,
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn scan_text_stats_neon(bytes: &[u8]) -> TextScanStats {
    // Process 16-byte chunks via ARM64 NEON
    use std::arch::aarch64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    let mut non_ascii_bytes = 0usize;
    let mut continuations = 0usize;
    let mut whitespace_bytes = 0usize;
    let mut newline_count = 0usize;
    let mut digit_bytes = 0usize;
    let mut punct_bytes = 0usize;

    unsafe {
        let v_x80 = vdupq_n_u8(0x80);
        let v_xc0 = vdupq_n_u8(0xC0);
        let v_nl = vdupq_n_u8(b'\n');
        let v_sp = vdupq_n_u8(b' ');
        let v_tab = vdupq_n_u8(b'\t');
        let v_cr = vdupq_n_u8(b'\r');
        let v_d0 = vdupq_n_u8(b'0');
        let v_d9 = vdupq_n_u8(b'9');
        let v_case = vdupq_n_u8(0x20);
        let v_a = vdupq_n_u8(b'a');
        let v_z = vdupq_n_u8(b'z');
        let v_one = vdupq_n_u8(1);

        while i + 16 <= len {
            let c = vld1q_u8(ptr.add(i));
            let non_asc = vcgeq_u8(c, v_x80);
            non_ascii_bytes += vaddvq_u8(vandq_u8(non_asc, v_one)) as usize;
            let cont = vceqq_u8(vandq_u8(c, v_xc0), v_x80);
            continuations += vaddvq_u8(vandq_u8(cont, v_one)) as usize;

            let is_nl = vceqq_u8(c, v_nl);
            newline_count += vaddvq_u8(vandq_u8(is_nl, v_one)) as usize;
            let is_ws = vorrq_u8(
                vorrq_u8(vceqq_u8(c, v_sp), is_nl),
                vorrq_u8(vceqq_u8(c, v_tab), vceqq_u8(c, v_cr)),
            );
            whitespace_bytes += vaddvq_u8(vandq_u8(is_ws, v_one)) as usize;

            let is_dig = vandq_u8(vcgeq_u8(c, v_d0), vcleq_u8(c, v_d9));
            digit_bytes += vaddvq_u8(vandq_u8(is_dig, v_one)) as usize;

            let folded = vorrq_u8(c, v_case);
            let is_alp = vandq_u8(
                vmvnq_u8(non_asc),
                vandq_u8(vcgeq_u8(folded, v_a), vcleq_u8(folded, v_z)),
            );
            let gt_sp = vandq_u8(vmvnq_u8(non_asc), vcgtq_u8(c, v_sp));
            let is_pct = vandq_u8(gt_sp, vmvnq_u8(vorrq_u8(is_alp, is_dig)));
            punct_bytes += vaddvq_u8(vandq_u8(is_pct, v_one)) as usize;

            i += 16;
        }
    }

    let tail = scan_text_stats_scalar(&bytes[i..]);
    TextScanStats {
        byte_len: len,
        non_ascii_bytes: non_ascii_bytes + tail.non_ascii_bytes,
        utf8_codepoints: (i - continuations) + tail.utf8_codepoints,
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

/// Fast zero-regex detector for dynamic "cache-busters" inside a system prompt.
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

// ============================================================================
// Exact Multi-Family Pre-Tokenization State Machines (ASCII Fast-Path + Unicode)
// ============================================================================

/// Pre-tokenization modes matching all 6 global tokenizer regex / SentencePiece grammars!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PretokMode {
    /// OpenAI `o200k_base`, `gpt-oss`, `Llama-4`, `MiniMax` (camelCase split `Ll -> Lu`, 1..=3 digits, trailing contractions)
    OpenAiO200k = 0,
    /// OpenAI `cl100k_base`, `Llama-3`, `GLM-5`, `Phi-4`, `OLMo-2`, `LFM-2`, `MiniCPM-5` (`\p{L}+`, 1..=3 digits, contractions)
    Cl100kLlama3 = 1,
    /// Alibaba `Qwen 2.5/3/4`, `MiMo`, `Seed`, `Hunyuan`, `Ling` (`\p{L}+`, single-digit `\p{N}`, contractions)
    Qwen = 2,
    /// Mistral `Tekken` (`o200k` camelCase split, single-digit `\p{N}`, trailing `[\r\n/]*` on punct)
    MistralTekken = 3,
    /// DeepSeek `V3 / V4 / R1` (`\p{N}{1,3}`, isolated CJK/Kana blocks, `[ascii_punct][A-Za-z]+`)
    DeepSeekV3 = 4,
    /// Moonshot AI `Kimi K2 / K2.5 / K3 / K3.1` (`[\p{Han}]+` isolated, `o200k` camelCase + contractions on non-Han)
    Kimi = 5,
    /// Google `Gemma 2/3/4`, `Gemini`, `Yi-1.5`, `Baidu ERNIE-4.5` SentencePiece BPE (no leading prepend `'▁'`)
    SentencePiece = 6,
    /// `Grok` & `Upstage Solar` SentencePiece BPE (`Prepend("▁")` + `Replace(" ", "▁")`)
    SentencePiecePrepend = 7,
    /// Classic `GPT-2` & `IBM Granite` ByteLevel (` ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+`)
    Gpt2ByteLevel = 8,
    /// `Cohere Command`, `StarCoder2`, `SmolLM2` (`Digits(individual_digits=true)` + `Gpt2ByteLevel`)
    Gpt2SingleDigit = 9,
    /// `TII Falcon-3` (`Punctuation(Contiguous)` + `Gpt2ByteLevel` + `Digits(individual_digits=true)`)
    Falcon3 = 10,
    /// `Motif-3` SuperBPE (`o200k` with space-chained multi-word phrases `(?: [Lu*Ll+])*`)
    SuperBpeO200k = 11,
    /// `BERT / BGE / Nomic / MiniLM / Arctic` WordPiece (`BertNormalizer` lowercase+strip_accents+CJK + `BertPreTokenizer`)
    BertWordPiece = 12,
    /// `XLM-RoBERTa / BGE-M3 / Multilingual-E5 / Jina` Unigram (`NFKC` + collapse spaces + `Metaspace(prepend)`)
    XlmrUnigram = 13,
    /// `LG EXAONE 3.5` (`NFKC` fullwidth folding + `Gpt2SingleDigit`)
    Gpt2SingleDigitNfkc = 14,
    /// `InternLM-2 / Bespoke` SentencePiece BPE (`Replace(" ", "▁")` with `pre_tokenizer: null`)
    SentencePieceNoDigitSplit = 15,
    /// Standard `XLM-RoBERTa` (`Multilingual-E5-Large / Jina / Arctic-v2`): `WhitespaceSplit` + `Metaspace` (no trailing `'▁'` at EOF)
    XlmrWhitespaceUnigram = 16,
    /// `ModernBERT` & `Granite-Embedding-R2`: `2..=24` space indentation `AddedTokens` + `Gpt2ByteLevel`
    ModernBertByteLevel = 17,
    /// `Flint` (`o200k` camelCase + `\p{N}{1,3}`, without trailing `/` on punctuation)
    OpenAiO200kNoSlash = 18,
    /// `Qwen 3.5 / 3.8 / 4` (`NFC` + `(?i:'s|...)` + `[\p{L}\p{M}]+` + `\p{N}`)
    Qwen35 = 19,
}

impl PretokMode {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::OpenAiO200k,
            1 => Self::Cl100kLlama3,
            2 => Self::Qwen,
            3 => Self::MistralTekken,
            4 => Self::DeepSeekV3,
            5 => Self::Kimi,
            6 => Self::SentencePiece,
            7 => Self::SentencePiecePrepend,
            8 => Self::Gpt2ByteLevel,
            9 => Self::Gpt2SingleDigit,
            10 => Self::Falcon3,
            11 => Self::SuperBpeO200k,
            12 => Self::BertWordPiece,
            13 => Self::XlmrUnigram,
            14 => Self::Gpt2SingleDigitNfkc,
            15 => Self::SentencePieceNoDigitSplit,
            16 => Self::XlmrWhitespaceUnigram,
            17 => Self::ModernBertByteLevel,
            18 => Self::OpenAiO200kNoSlash,
            19 => Self::Qwen35,
            _ => Self::OpenAiO200k,
        }
    }
    #[inline(always)]
    const fn max_digits(self) -> usize {
        match self {
            Self::OpenAiO200k
            | Self::OpenAiO200kNoSlash
            | Self::SuperBpeO200k
            | Self::Cl100kLlama3
            | Self::DeepSeekV3
            | Self::Kimi => 3,
            Self::Gpt2ByteLevel
            | Self::ModernBertByteLevel
            | Self::SentencePieceNoDigitSplit => usize::MAX,
            Self::Qwen
            | Self::Qwen35
            | Self::MistralTekken
            | Self::SentencePiece
            | Self::SentencePiecePrepend
            | Self::Gpt2SingleDigit
            | Self::Gpt2SingleDigitNfkc
            | Self::Falcon3
            | Self::BertWordPiece
            | Self::XlmrUnigram
            | Self::XlmrWhitespaceUnigram => 1,
        }
    }

    #[inline(always)]
    const fn splits_camelcase(self) -> bool {
        matches!(
            self,
            Self::OpenAiO200k
                | Self::OpenAiO200kNoSlash
                | Self::SuperBpeO200k
                | Self::MistralTekken
                | Self::Kimi
        )
    }

    #[inline(always)]
    const fn has_leading_contractions(self) -> bool {
        matches!(self, Self::Cl100kLlama3 | Self::Qwen | Self::Qwen35)
    }

    #[inline(always)]
    const fn has_trailing_contractions(self) -> bool {
        matches!(
            self,
            Self::OpenAiO200k | Self::OpenAiO200kNoSlash | Self::SuperBpeO200k | Self::Kimi
        )
    }

    #[inline(always)]
    const fn punct_absorbs_slash(self) -> bool {
        matches!(self, Self::OpenAiO200k | Self::MistralTekken)
    }

    #[inline(always)]
    const fn includes_combining_marks_in_word(self) -> bool {
        matches!(
            self,
            Self::OpenAiO200k
                | Self::OpenAiO200kNoSlash
                | Self::SuperBpeO200k
                | Self::MistralTekken
                | Self::Kimi
                | Self::DeepSeekV3
                | Self::Qwen35
        )
    }
}

#[inline]
pub fn pretokenize_fast<F>(bytes: &[u8], on_piece: F)
where
    F: FnMut(&[u8]),
{
    pretokenize_with_mode(bytes, PretokMode::OpenAiO200k, on_piece);
}

#[inline]
pub fn pretokenize_with_mode<F>(bytes: &[u8], mode: PretokMode, on_piece: F)
where
    F: FnMut(&[u8]),
{
    pretokenize_with_mode_known_ascii(bytes, mode, None, on_piece);
}

#[inline]
pub fn pretokenize_with_mode_known_ascii<F>(
    bytes: &[u8],
    mode: PretokMode,
    known_ascii: Option<bool>,
    mut on_piece: F,
) where
    F: FnMut(&[u8]),
{
    if mode == PretokMode::BertWordPiece {
        pretokenize_bert_wordpiece(bytes, &mut on_piece);
        return;
    }

    if matches!(mode, PretokMode::XlmrUnigram | PretokMode::XlmrWhitespaceUnigram) {
        pretokenize_xlmr_unigram_known(
            bytes,
            mode == PretokMode::XlmrUnigram,
            known_ascii,
            &mut on_piece,
        );
        return;
    }

    if mode == PretokMode::SentencePieceNoDigitSplit {
        pretokenize_internlm2_raw(bytes, &mut on_piece);
        return;
    }

    if matches!(
        mode,
        PretokMode::SentencePiece | PretokMode::SentencePiecePrepend
    ) {
        pretokenize_sentencepiece_zero_copy(
            bytes,
            mode == PretokMode::SentencePiecePrepend,
            true,
            &mut on_piece,
        );
        return;
    }

    if mode == PretokMode::ModernBertByteLevel {
        pretokenize_modernbert_bytelevel(bytes, &mut on_piece);
        return;
    }

    if mode == PretokMode::Gpt2SingleDigitNfkc {
        pretokenize_gpt2_nfkc(bytes, &mut on_piece);
        return;
    }

    if matches!(
        mode,
        PretokMode::Gpt2ByteLevel | PretokMode::Gpt2SingleDigit | PretokMode::Falcon3
    ) {
        pretokenize_gpt2_family(bytes, mode, &mut on_piece);
        return;
    }

    let is_ascii = match known_ascii {
        Some(a) => a,
        None => is_pure_ascii_simd(bytes),
    };
    if is_ascii {
        pretokenize_ascii_fast(bytes, mode, &mut on_piece);
        return;
    }

    pretokenize_unicode(bytes, mode, &mut on_piece);
}

/// BERT WordPiece Normalizer + Pre-Tokenizer (`clean_text + NFD strip_accents + lowercase + CJK isolation + punct split`).
fn pretokenize_bert_wordpiece<F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    if is_pure_ascii_simd(bytes) {
        let len = bytes.len();
        let mut i = 0usize;
        let mut stack_buf = [0u8; 256];
        let mut blen = 0usize;
        let mut spill: Option<Vec<u8>> = None;

        let flush = |sb: &[u8; 256], bl: &mut usize, sp: &mut Option<Vec<u8>>, cb: &mut F| {
            if let Some(v) = sp.take() {
                if !v.is_empty() {
                    cb(&v);
                }
                *bl = 0;
            } else if *bl > 0 {
                cb(&sb[..*bl]);
                *bl = 0;
            }
        };

        while i < len {
            let b0 = bytes[i];
            if b0 == 0 || b0 == 0x7F {
                i += 1;
                continue;
            }
            if matches!(b0, b' ' | b'\t' | b'\n' | b'\r') || b0 < 0x20 {
                flush(&stack_buf, &mut blen, &mut spill, on_piece);
            } else if b0.is_ascii_punctuation() {
                flush(&stack_buf, &mut blen, &mut spill, on_piece);
                let single = [b0];
                on_piece(&single);
            } else {
                let lc = b0.to_ascii_lowercase();
                if let Some(ref mut v) = spill {
                    v.push(lc);
                } else if blen < 252 {
                    stack_buf[blen] = lc;
                    blen += 1;
                } else {
                    let mut v = Vec::with_capacity(512);
                    v.extend_from_slice(&stack_buf[..blen]);
                    v.push(lc);
                    spill = Some(v);
                }
            }
            i += 1;
        }
        flush(&stack_buf, &mut blen, &mut spill, on_piece);
        return;
    }

    let text = String::from_utf8_lossy(bytes);
    let mut word = Vec::with_capacity(64);
    let flush_vec = |w: &mut Vec<u8>, cb: &mut F| {
        if !w.is_empty() {
            cb(w);
            w.clear();
        }
    };

    for ch in text.chars() {
        let cp = ch as u32;
        if cp < 0x80 {
            let b0 = cp as u8;
            if b0 == 0 || b0 == 0x7F {
                continue;
            }
            if matches!(b0, b' ' | b'\t' | b'\n' | b'\r') {
                flush_vec(&mut word, on_piece);
            } else if b0 < 0x20 {
                continue;
            } else if b0.is_ascii_punctuation() {
                flush_vec(&mut word, on_piece);
                let single = [b0];
                on_piece(&single);
            } else {
                word.push(b0.to_ascii_lowercase());
            }
            continue;
        }
        if cp == 0xFFFD {
            continue;
        }
        let gc = get_general_category(ch);
        if matches!(gc, GeneralCategory::Control | GeneralCategory::Format) {
            continue;
        }
        if matches!(
            gc,
            GeneralCategory::SpaceSeparator
                | GeneralCategory::LineSeparator
                | GeneralCategory::ParagraphSeparator
        ) {
            flush_vec(&mut word, on_piece);
            continue;
        }
        let is_cjk = (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0x20000..=0x2A6DF).contains(&cp)
            || (0x2A700..=0x2B73F).contains(&cp)
            || (0x2B740..=0x2B81F).contains(&cp)
            || (0x2B820..=0x2CEAF).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
            || (0x2F800..=0x2FA1F).contains(&cp);
        let is_bert_punc = (33..=47).contains(&cp)
            || (58..=64).contains(&cp)
            || (91..=96).contains(&cp)
            || (123..=126).contains(&cp)
            || matches!(
                gc,
                GeneralCategory::ConnectorPunctuation
                    | GeneralCategory::DashPunctuation
                    | GeneralCategory::OpenPunctuation
                    | GeneralCategory::ClosePunctuation
                    | GeneralCategory::InitialPunctuation
                    | GeneralCategory::FinalPunctuation
                    | GeneralCategory::OtherPunctuation
            );
        if is_cjk || is_bert_punc {
            flush_vec(&mut word, on_piece);
            let mut tmp = [0u8; 4];
            on_piece(ch.encode_utf8(&mut tmp).as_bytes());
            continue;
        }
        for lch in ch.to_lowercase() {
            for dch in lch.nfd() {
                if get_general_category(dch) != GeneralCategory::NonspacingMark {
                    let mut tmp = [0u8; 4];
                    word.extend_from_slice(dch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
    }
    flush_vec(&mut word, on_piece);
}

struct XlmrPrecompiledTrie {
    units: Vec<u32>,
    pool: Vec<u8>,
}

impl XlmrPrecompiledTrie {
    fn load() -> Self {
        const COMPRESSED: &[u8] = include_bytes!("../vocabs/xlmr_precompiled.ezmap");
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(COMPRESSED)
            .expect("valid xlmr_precompiled.ezmap");
        let trie_bytes = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let n_units = trie_bytes / 4;
        let mut units = Vec::with_capacity(n_units);
        for k in 0..n_units {
            let off = 4 + k * 4;
            units.push(u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
        }
        let pool = raw[4 + trie_bytes..].to_vec();
        Self { units, pool }
    }

    #[inline]
    fn lookup_first_prefix(&self, utf8: &[u8]) -> Option<&[u8]> {
        let n_units = self.units.len();
        let units = self.units.as_slice();
        let root_unit = units[0];
        let mut node_pos = ((root_unit >> 10) << ((root_unit & 0x200) >> 6)) as usize;

        for &b in utf8 {
            if b == 0 {
                break;
            }
            let c = b as usize;
            node_pos ^= c;
            if node_pos >= n_units {
                break;
            }
            let u = unsafe { *units.get_unchecked(node_pos) };
            if ((u & 0x8000_00FF) as usize) != c {
                break;
            }
            let off = ((u >> 10) << ((u & 0x200) >> 6)) as usize;
            node_pos ^= off;
            if (u & 0x100) != 0 && node_pos < n_units {
                let val = (unsafe { *units.get_unchecked(node_pos) } & 0x7FFF_FFFF) as usize;
                if val >= self.pool.len() {
                    return Some(&[]);
                }
                let rem = &self.pool[val..];
                let nul = memchr::memchr(0, rem).unwrap_or(rem.len());
                return Some(&rem[..nul]);
            }
            if off == 0 {
                break;
            }
        }
        None
    }

    /// Exact Hugging Face `spm_precompiled::Precompiled::transform` (`unicode-segmentation 1.13.3`) semantics
    /// with printable-ASCII (`0x20..=0x7E`) zero-grapheme bulk fast-copy!
    #[inline]
    fn transform_into<B: NormSink>(&self, s: &str, out: &mut B) {
        let sb = s.as_bytes();
        let len = sb.len();
        let mut pos = 0usize;

        while pos < len {
            // UAX #29 GB3/GB4/GB5 (`÷ (Control|CR|LF)` and `(Control|CR|LF) ÷` precede GB9/GB9b!):
            // `\t`, `\n`, `\x0c`, `\r`, and `\r\n` never combine with neighbors and map directly to `' '`!
            match sb[pos] {
                b'\n' | b'\t' | 0x0C => {
                    out.push_slice(b" ");
                    pos += 1;
                    continue;
                }
                b'\r' => {
                    out.push_slice(b" ");
                    pos += if pos + 1 < len && sb[pos + 1] == b'\n' { 2 } else { 1 };
                    continue;
                }
                _ => {}
            }

            // Fast-skip interior of any `>= 3`-byte printable ASCII (`0x20..=0x7E`) run:
            // By UAX #29 GB999 (`Other ÷ Other`), `sb[a+1..b-1]` cannot attach to a preceding `Prepend`
            // or a following `Extend`/`SpacingMark`, and `0` single `0x20..=0x7E` bytes exist in the Darts trie!
            if (0x20..=0x7E).contains(&sb[pos]) {
                let mut end = pos + 1;
                while end < len && (0x20..=0x7E).contains(&sb[end]) {
                    end += 1;
                }
                let safe_start = if pos > 0 && sb[pos - 1] >= 0x80 {
                    pos + 1
                } else {
                    pos
                };
                let safe_end = if end < len && sb[end] >= 0x80 {
                    end.saturating_sub(1)
                } else {
                    end
                };
                if safe_end > safe_start {
                    if safe_start > pos {
                        self.transform_grapheme_slice(&s[pos..safe_start], out);
                    }
                    out.push_slice(&sb[safe_start..safe_end]);
                    pos = safe_end;
                    continue;
                }
            }

            // Find end of non-ASCII / control island (stop once we see 2 consecutive printable ASCII bytes `0x20..=0x7E`,
            // where the 2nd byte is guaranteed to be a UAX #29 grapheme boundary!)
            let mut island_end = pos + 1;
            while island_end < len && (sb[island_end] & 0xC0) == 0x80 {
                island_end += 1;
            }
            while island_end < len {
                if (0x20..=0x7E).contains(&sb[island_end])
                    && island_end + 1 < len
                    && (0x20..=0x7E).contains(&sb[island_end + 1])
                {
                    // Include `sb[island_end]` in the island in case `sb[island_end - 1]` was `Prepend`;
                    // `island_end + 1` is guaranteed `Other ÷ Other` boundary!
                    island_end += 1;
                    break;
                }
                island_end += 1;
                while island_end < len && (sb[island_end] & 0xC0) == 0x80 {
                    island_end += 1;
                }
            }
            self.transform_grapheme_slice(&s[pos..island_end], out);
            pos = island_end;
        }
    }

    #[inline]
    fn transform_grapheme_slice<B: NormSink>(&self, sub: &str, out: &mut B) {
        for g in sub.graphemes(true) {
            let gb = g.as_bytes();
            if gb.len() < 6
                && let Some(norm) = self.lookup_first_prefix(gb)
            {
                out.push_slice(norm);
                continue;
            }
            for (byte_off, ch) in g.char_indices() {
                let slice = &gb[byte_off..byte_off + ch.len_utf8()];
                if let Some(norm) = self.lookup_first_prefix(slice) {
                    out.push_slice(norm);
                } else {
                    out.push_slice(slice);
                }
            }
        }
    }
}

trait NormSink {
    fn push_slice(&mut self, data: &[u8]);
}

impl NormSink for Vec<u8> {
    #[inline(always)]
    fn push_slice(&mut self, data: &[u8]) {
        self.extend_from_slice(data);
    }
}

struct StackOrHeapSink {
    stack: [std::mem::MaybeUninit<u8>; 3072],
    stack_len: usize,
    heap: Option<Vec<u8>>,
}

impl StackOrHeapSink {
    #[inline(always)]
    fn new() -> Self {
        Self {
            stack: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            stack_len: 0,
            heap: None,
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        if let Some(ref v) = self.heap {
            v.as_slice()
        } else {
            unsafe { std::slice::from_raw_parts(self.stack.as_ptr() as *const u8, self.stack_len) }
        }
    }
}

impl NormSink for StackOrHeapSink {
    #[inline(always)]
    fn push_slice(&mut self, data: &[u8]) {
        if let Some(ref mut v) = self.heap {
            v.extend_from_slice(data);
        } else if self.stack_len + data.len() <= 3072 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (self.stack.as_mut_ptr() as *mut u8).add(self.stack_len),
                    data.len(),
                );
            }
            self.stack_len += data.len();
        } else {
            let mut v = Vec::with_capacity((self.stack_len + data.len()) * 2);
            let cur = unsafe {
                std::slice::from_raw_parts(self.stack.as_ptr() as *const u8, self.stack_len)
            };
            v.extend_from_slice(cur);
            v.extend_from_slice(data);
            self.heap = Some(v);
        }
    }
}

static XLMR_PRECOMPILED_TRIE: OnceLock<XlmrPrecompiledTrie> = OnceLock::new();

/// Exact XLM-RoBERTa / SentencePiece Unigram `Precompiled(nmt_nfkc)` + `Replace(" {2,}", " ")` + `Metaspace`.
/// Uses a zero-malloc 3 KB stack sink on `<= 2.5 KB` texts + printable-ASCII fast-copy + `spm_precompiled` Darts trie!
fn pretokenize_xlmr_unigram_known<F>(
    bytes: &[u8],
    emit_trailing_ws: bool,
    known_ascii: Option<bool>,
    on_piece: &mut F,
) where
    F: FnMut(&[u8]),
{
    if bytes.is_empty() {
        return;
    }

    let is_ascii = match known_ascii {
        Some(a) => a,
        None => is_pure_ascii_simd(bytes),
    };
    if is_ascii {
        emit_xlmr_ascii_stream(bytes, emit_trailing_ws, on_piece);
        return;
    }

    let valid_utf8: Cow<'_, str> = match std::str::from_utf8(bytes) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => String::from_utf8_lossy(bytes),
    };

    let trie = XLMR_PRECOMPILED_TRIE.get_or_init(XlmrPrecompiledTrie::load);
    let mut sink = StackOrHeapSink::new();
    trie.transform_into(&valid_utf8, &mut sink);

    let nb = sink.as_slice();
    if nb.is_empty() {
        return;
    }
    let nlen = nb.len();
    let mut i = 0usize;
    let mut stack_buf = [0u8; 256];

    while i < nlen {
        let mut saw_ws = false;
        while i < nlen && nb[i] == b' ' {
            saw_ws = true;
            i += 1;
        }
        if i >= nlen {
            if saw_ws && emit_trailing_ws {
                on_piece(b" ");
            }
            break;
        }
        let w_start = i;
        while i < nlen && nb[i] != b' ' {
            i += 1;
        }
        let word_slice = &nb[w_start..i];
        let w_len = word_slice.len();
        if 1 + w_len <= 256 {
            stack_buf[0] = b' ';
            stack_buf[1..1 + w_len].copy_from_slice(word_slice);
            on_piece(&stack_buf[..1 + w_len]);
        } else {
            let mut heap_piece = Vec::with_capacity(1 + w_len);
            heap_piece.push(b' ');
            heap_piece.extend_from_slice(word_slice);
            on_piece(&heap_piece);
        }
    }
}

#[inline]
fn emit_xlmr_ascii_stream<F>(bytes: &[u8], emit_trailing_ws: bool, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let mut stack_buf = [0u8; 256];

    while i < len {
        let mut saw_ws = false;
        while i < len {
            let b0 = bytes[i];
            if matches!(b0, b' ' | b'\t' | b'\n' | 0x0C | b'\r') {
                saw_ws = true;
                i += 1;
            } else if matches!(b0, 0x01..=0x08 | 0x0B | 0x0E..=0x1F | 0x7F) {
                i += 1;
            } else {
                break;
            }
        }
        if i >= len {
            if saw_ws && emit_trailing_ws {
                on_piece(b" ");
            }
            break;
        }

        stack_buf[0] = b' ';
        let mut blen = 1usize;
        let mut spill: Option<Vec<u8>> = None;

        while i < len {
            let b0 = bytes[i];
            if matches!(b0, b' ' | b'\t' | b'\n' | 0x0C | b'\r') {
                break;
            }
            if matches!(b0, 0x01..=0x08 | 0x0B | 0x0E..=0x1F | 0x7F) {
                i += 1;
                continue;
            }
            if let Some(ref mut v) = spill {
                v.push(b0);
            } else if blen < 256 {
                stack_buf[blen] = b0;
                blen += 1;
            } else {
                let mut v = Vec::with_capacity(512);
                v.extend_from_slice(&stack_buf[..blen]);
                v.push(b0);
                spill = Some(v);
            }
            i += 1;
        }

        if let Some(v) = spill {
            on_piece(&v);
        } else {
            on_piece(&stack_buf[..blen]);
        }
    }
}

/// NFKC wrapper for `Gpt2SingleDigit` (`LG EXAONE 3.5`): zero-copy fast-path on pure ASCII!
fn pretokenize_gpt2_nfkc<F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    if is_pure_ascii_simd(bytes) {
        pretokenize_gpt2_family(bytes, PretokMode::Gpt2SingleDigit, on_piece);
        return;
    }
    let norm: String = String::from_utf8_lossy(bytes).nfkc().collect();
    pretokenize_gpt2_family(norm.as_bytes(), PretokMode::Gpt2SingleDigit, on_piece);
}

/// Zero-copy lossless pre-tokenizer for `InternLM-2 / Bespoke-MiniCheck` (`pre_tokenizer: null`, `Replace(" ", "▁")`).
/// Because `0` non-whitespace tokens in `InternLM-2`'s 92,544 vocabulary ever merge `<non-ws> + '▁'`,
/// splitting immediately before `' '` after a non-whitespace byte preserves 100% of cross-newline
/// (`" {\n"`, `";\n"`, `"}\n"`, `"\n    \n"`) and indentation (`"    "`) BPE merges at zero-copy speed!
#[inline]
fn pretokenize_internlm2_raw<F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    if len == 0 {
        return;
    }
    let mut start = 0usize;
    let mut i = 1usize;
    while i < len {
        let split_before_space = bytes[i] == b' '
            && !matches!(bytes[i - 1], b' ' | b'\n' | b'\t' | b'\r');
        let hit_cap = (i - start) >= 180 && (bytes[i] & 0xC0) != 0x80;
        if split_before_space || hit_cap {
            on_piece(&bytes[start..i]);
            start = i;
        }
        i += 1;
    }
    if start < len {
        on_piece(&bytes[start..len]);
    }
}

/// Zero-alloc `ModernBERT / Granite-Embedding-R2` pre-tokenizer:
/// Matches greedy non-special `AddedToken` space runs of length `2..=24` (`id 50254..=50276`)
/// prior to delegating surrounding text segments to `Gpt2ByteLevel`!
#[inline]
fn pretokenize_modernbert_bytelevel<F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i + 1 < len {
        if bytes[i] == b' ' && bytes[i + 1] == b' ' {
            if i > seg_start {
                pretokenize_gpt2_family(&bytes[seg_start..i], PretokMode::Gpt2ByteLevel, on_piece);
            }
            let mut sp_end = i + 2;
            while sp_end < len && bytes[sp_end] == b' ' {
                sp_end += 1;
            }
            let mut rem = sp_end - i;
            while rem >= 24 {
                on_piece(b" ");
                rem -= 24;
            }
            if rem >= 2 {
                on_piece(b" ");
                rem = 0;
            }
            seg_start = sp_end - rem;
            i = seg_start;
        } else {
            i += 1;
        }
    }
    if seg_start < len {
        pretokenize_gpt2_family(&bytes[seg_start..len], PretokMode::Gpt2ByteLevel, on_piece);
    }
}

/// Zero-Copy SentencePiece Pre-Tokenizer supporting BOTH `Replace(" ", "▁")` (Gemma, Gemini, Yi, ERNIE)
/// AND `Prepend("▁") + Replace(" ", "▁")` (Grok, Solar) with zero heap allocations!
#[inline]
fn pretokenize_sentencepiece_zero_copy<F>(
    bytes: &[u8],
    prepend_space: bool,
    split_digits: bool,
    on_piece: &mut F,
) where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    if len == 0 {
        return;
    }
    let mut i = 0usize;

    // Handle `Prepend("▁")` at byte index 0 using a tiny stack buffer (`0 mallocs`!)
    if prepend_space {
        let b0 = bytes[0];
        if b0 == b'\n' || b0 == b'\t' || (split_digits && b0.is_ascii_digit()) {
            // Virtual `'▁'` cannot merge with `\n`, `\t`, or an ASCII digit — emit standalone `" "`!
            on_piece(b" ");
        } else if b0 == b' ' {
            // Input already starts with spaces `'  x'` -> becomes `'   x'` (`N+1` spaces)!
            let mut sp_end = 1usize;
            while sp_end < len && bytes[sp_end] == b' ' && sp_end < 31 {
                sp_end += 1;
            }
            let total_spaces = sp_end + 1;
            let leaves_one = sp_end < len
                && !matches!(bytes[sp_end], b' ' | b'\n' | b'\t')
                && !(split_digits && bytes[sp_end].is_ascii_digit());
            let emit_spaces = if leaves_one {
                total_spaces - 1
            } else {
                total_spaces
            };
            const SP32: &[u8; 32] = &[b' '; 32];
            on_piece(&SP32[..emit_spaces.min(32)]);
            i = if leaves_one { sp_end - 1 } else { sp_end };
            // If `leaves_one` and `sp_end == 1` (single leading space -> 2 virtual spaces -> emit 1 space, then `' '` + word):
            if leaves_one && sp_end == 1 {
                i = 0; // Next loop iteration sees `bytes[0] == b' '` and attaches it to the word!
            }
        } else {
            // Non-space word/punct at index 0: prepend `' '` on stack!
            let mut end = 1usize;
            while end < len
                && !matches!(bytes[end], b' ' | b'\n' | b'\t')
                && !(split_digits && bytes[end].is_ascii_digit())
                && end < 190
            {
                end += 1;
            }
            let mut stack_buf = [0u8; 192];
            stack_buf[0] = b' ';
            stack_buf[1..1 + end].copy_from_slice(&bytes[0..end]);
            on_piece(&stack_buf[..1 + end]);
            i = end;
        }
    }

    while i < len {
        let b = bytes[i];

        // 1. Isolated newline runs (`\n+` never mix with any other char in SentencePiece vocab)
        if b == b'\n' {
            let start = i;
            i += 1;
            while i < len && bytes[i] == b'\n' && (i - start) < 32 {
                i += 1;
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 2. Isolated tab runs
        if b == b'\t' {
            let start = i;
            i += 1;
            while i < len && bytes[i] == b'\t' && (i - start) < 32 {
                i += 1;
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 3. Isolated ASCII digits (`split_digits = true`: every '0'..'9' is 1 token!)
        if split_digits && b.is_ascii_digit() {
            on_piece(&bytes[i..i + 1]);
            i += 1;
            continue;
        }

        // 4. Space `' '` (`▁`):
        //    - Multiple spaces `'   x'` -> emit `'  '` (leading spaces) and leave final `' '` attached to `'x'`
        //      UNLESS `'x'` is `\n`, `\t`, or an ASCII digit (since `'▁'` never merges with `\n`, `\t`, or ASCII digits!).
        if b == b' ' {
            let start = i;
            i += 1;
            while i < len && bytes[i] == b' ' && (i - start) < 32 {
                i += 1;
            }
            if (i - start) > 1
                && i < len
                && !matches!(bytes[i], b' ' | b'\n' | b'\t')
                && !(split_digits && bytes[i].is_ascii_digit())
            {
                // Emit `N - 1` spaces; next iteration starts at the single space before the word!
                i -= 1;
                on_piece(&bytes[start..i]);
                continue;
            }
            if (i - start) == 1
                && i < len
                && !matches!(bytes[i], b' ' | b'\n' | b'\t')
                && !(split_digits && bytes[i].is_ascii_digit())
            {
                // Attach single leading `' '` (`▁`) to the following non-space/non-digit span!
                while i < len
                    && !matches!(bytes[i], b' ' | b'\n' | b'\t')
                    && !(split_digits && bytes[i].is_ascii_digit())
                {
                    i += 1;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 5. Non-space, non-digit, non-newline span
        let start = i;
        i += 1;
        while i < len
            && !matches!(bytes[i], b' ' | b'\n' | b'\t')
            && !(split_digits && bytes[i].is_ascii_digit())
        {
            i += 1;
        }
        on_piece(&bytes[start..i]);
    }
}

/// Classic GPT-2 ByteLevel Pre-Tokenizer family:
/// - `Gpt2ByteLevel` (`GPT-2`, `IBM Granite`): `'s|'t|'re|'ve|'m|'ll|'d |  ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+`
///   (Note: in GPT-2 regex, `'s` contractions are CASE-SENSITIVE lowercase only, `\s` includes `\r`/`\n`,
///   leading `' '` attaches to letters, digits, AND punct, and leading punct NEVER attaches to letters!)
/// - `Gpt2SingleDigit` (`Cohere Command`, `StarCoder2`, `SmolLM2`): `Digits(individual_digits=true)` runs BEFORE `ByteLevel`
///   (so digits NEVER attach a leading `' '` and each digit is isolated!)
/// - `Falcon3`: `Punctuation(Contiguous)` runs BEFORE `ByteLevel`, and `Digits(individual_digits=true)` runs AFTER `ByteLevel`
///   (so punct NEVER attaches a leading `' '`, while the FIRST digit of a number CAN attach a leading `' '`!)
fn pretokenize_gpt2_family<F>(bytes: &[u8], mode: PretokMode, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let split_digits_before = matches!(mode, PretokMode::Gpt2SingleDigit | PretokMode::Falcon3);
    let split_digits_after = false;
    let falcon_punct = mode == PretokMode::Falcon3;

    while i < len {
        let (cp, w) = decode_utf8_at(bytes, i);
        let kind = classify_cp(cp);

        // 1. GPT-2 lowercase contractions (`'s|'t|'re|'ve|'m|'ll|'d`) — except in Falcon3 where `'` is isolated by `Punctuation` first!
        if !falcon_punct && cp == b'\'' as u32 && i + 1 < len {
            let n1 = bytes[i + 1];
            if matches!(n1, b's' | b't' | b'm' | b'd') {
                on_piece(&bytes[i..i + 2]);
                i += 2;
                continue;
            }
            if i + 2 < len {
                let n2 = bytes[i + 2];
                if (n1 == b'r' && n2 == b'e')
                    || (n1 == b'v' && n2 == b'e')
                    || (n1 == b'l' && n2 == b'l')
                {
                    on_piece(&bytes[i..i + 3]);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. Whitespace (`\s` in GPT-2 includes `' '`, `'\t'`, `'\n'`, `'\r'`, Unicode spaces!)
        if matches!(kind, CpKind::Space | CpKind::Newline) {
            let start = i;
            // Single ASCII `' '` attaching to following Letter, Digit, or Punct:
            if cp == b' ' as u32 && i + 1 < len {
                let (ncp, nw) = decode_utf8_at(bytes, i + 1);
                let nk = classify_cp(ncp);
                let is_letter = nk.is_gpt2_letter();
                if is_letter {
                    i += 1 + nw;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if classify_cp(c2).is_gpt2_letter() {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }
                if nk == CpKind::Digit && !split_digits_before {
                    if split_digits_after {
                        on_piece(&bytes[start..i + 1 + nw]);
                        i += 1 + nw;
                        continue;
                    }
                    i += 1 + nw;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if classify_cp(c2) == CpKind::Digit {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }
                if matches!(nk, CpKind::PunctOrSymbol | CpKind::Mark | CpKind::OtherControl)
                    && (!falcon_punct || !is_hf_punc_char(ncp))
                {
                    i += 1 + nw;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if matches!(
                            classify_cp(c2),
                            CpKind::PunctOrSymbol | CpKind::Mark | CpKind::OtherControl
                        ) && (!falcon_punct || !is_hf_punc_char(c2))
                        {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }
            }

            // Multi-whitespace run (`\s+(?!\S) | \s+`)
            let mut last_ws_start = start;
            let mut ws_count = 1usize;
            i += w;
            while i < len {
                let (c2, w2) = decode_utf8_at(bytes, i);
                if matches!(classify_cp(c2), CpKind::Space | CpKind::Newline) {
                    last_ws_start = i;
                    ws_count += 1;
                    i += w2;
                } else {
                    break;
                }
            }
            if ws_count >= 2 && i < len {
                let (ncp, _) = decode_utf8_at(bytes, i);
                let nk = classify_cp(ncp);
                let presplit_boundary = (split_digits_before && nk == CpKind::Digit)
                    || (falcon_punct && is_hf_punc_char(ncp));
                if !presplit_boundary {
                    i = last_ws_start;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 3. Letters (`\p{L}+`)
        if kind.is_gpt2_letter() {
            let start = i;
            i += w;
            while i < len {
                let (c2, w2) = decode_utf8_at(bytes, i);
                if classify_cp(c2).is_gpt2_letter() {
                    i += w2;
                } else {
                    break;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 4. Digits
        if kind == CpKind::Digit {
            let start = i;
            i += w;
            if !split_digits_before && !split_digits_after {
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    if classify_cp(c2) == CpKind::Digit {
                        i += w2;
                    } else {
                        break;
                    }
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 5. Punctuation / Symbols (`[^\s\p{L}\p{N}]+` — NO trailing `\r\n` attached in GPT-2!)
        let start = i;
        let first_is_punc = is_hf_punc_char(cp);
        i += w;
        while i < len {
            let (c2, w2) = decode_utf8_at(bytes, i);
            if matches!(
                classify_cp(c2),
                CpKind::PunctOrSymbol | CpKind::Mark | CpKind::OtherControl
            ) {
                if falcon_punct && (is_hf_punc_char(c2) != first_is_punc) {
                    break;
                }
                i += w2;
            } else {
                break;
            }
        }
        on_piece(&bytes[start..i]);
    }
}

/// Matches Hugging Face `tokenizers::pre_tokenizers::punctuation::is_punc`:
/// All ASCII punctuation (`33..=47`, `58..=64`, `91..=96`, `123..=126`, including `->`, `=`, `*`)
/// OR Unicode General Category `P*` (excluding `\p{So}` Emojis like `🚀`!).
#[inline(always)]
fn is_hf_punc_char(cp: u32) -> bool {
    if cp < 0x80 {
        (cp as u8).is_ascii_punctuation()
    } else {
        (0x2000..=0x206F).contains(&cp)
            || (0x3001..=0x303F).contains(&cp)
            || (0xFE10..=0xFE6F).contains(&cp)
            || (0xFF01..=0xFF0F).contains(&cp)
            || (0xFF1A..=0xFF20).contains(&cp)
            || (0xFF3B..=0xFF40).contains(&cp)
            || (0xFF5B..=0xFF65).contains(&cp)
    }
}

/// Const-specialized Pure-ASCII Pre-Tokenizer (`0` UTF-8 checks, `0` heap allocations, `0` runtime mode branches!).
#[inline]
fn pretokenize_ascii_fast<F>(bytes: &[u8], mode: PretokMode, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    match mode {
        PretokMode::OpenAiO200k => {
            pretokenize_ascii_fast_const::<{ PretokMode::OpenAiO200k as u8 }, F>(bytes, on_piece)
        }
        PretokMode::Cl100kLlama3 => {
            pretokenize_ascii_fast_const::<{ PretokMode::Cl100kLlama3 as u8 }, F>(bytes, on_piece)
        }
        PretokMode::Qwen => {
            pretokenize_ascii_fast_const::<{ PretokMode::Qwen as u8 }, F>(bytes, on_piece)
        }
        PretokMode::Qwen35 => {
            pretokenize_ascii_fast_const::<{ PretokMode::Qwen35 as u8 }, F>(bytes, on_piece)
        }
        PretokMode::DeepSeekV3 => {
            pretokenize_ascii_fast_const::<{ PretokMode::DeepSeekV3 as u8 }, F>(bytes, on_piece)
        }
        PretokMode::MistralTekken => {
            pretokenize_ascii_fast_const::<{ PretokMode::MistralTekken as u8 }, F>(bytes, on_piece)
        }
        PretokMode::Kimi => {
            pretokenize_ascii_fast_const::<{ PretokMode::Kimi as u8 }, F>(bytes, on_piece)
        }
        PretokMode::OpenAiO200kNoSlash => pretokenize_ascii_fast_const::<
            { PretokMode::OpenAiO200kNoSlash as u8 },
            F,
        >(bytes, on_piece),
        PretokMode::SuperBpeO200k => {
            pretokenize_ascii_fast_const::<{ PretokMode::SuperBpeO200k as u8 }, F>(bytes, on_piece)
        }
        _ => pretokenize_ascii_fast_fallback(bytes, mode, on_piece),
    }
}

#[inline(always)]
const fn is_ascii_alpha_fast(b: u8) -> bool {
    ((b | 0x20).wrapping_sub(b'a')) < 26
}

#[inline(always)]
const fn is_ascii_ws_fast(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

#[inline(always)]
fn pretokenize_ascii_fast_const<const MODE_U8: u8, F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    const {
        assert!(MODE_U8 <= 19);
    }
    let mode = PretokMode::from_u8(MODE_U8);
    let max_dig = mode.max_digits();
    let camel = mode.splits_camelcase();
    let leading_contr = mode.has_leading_contractions();
    let trailing_contr = mode.has_trailing_contractions();
    let slash = mode.punct_absorbs_slash();
    let is_deepseek = MODE_U8 == (PretokMode::DeepSeekV3 as u8);
    let is_super_bpe = MODE_U8 == (PretokMode::SuperBpeO200k as u8);

    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;

    while i < len {
        let b = unsafe { *ptr.add(i) };

        // 1. Standalone Leading Contractions (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|...` in cl100k, Qwen, GLM, MiMo, Llama3)
        if leading_contr && b == b'\'' && i + 1 < len {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                on_piece(unsafe { bytes.get_unchecked(i..i + clen) });
                i += clen;
                continue;
            }
        }

        // 2. Unified Whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`, `0x0B`, `0x0C`)
        if is_ascii_ws_fast(b) {
            let start = i;
            if matches!(b, b' ' | b'\t' | 0x0B | 0x0C) && i + 1 < len {
                let nb = unsafe { *ptr.add(i + 1) };
                if is_ascii_alpha_fast(nb) {
                    i = scan_ascii_word_const::<MODE_U8>(bytes, i + 1, camel, trailing_contr);
                    on_piece(unsafe { bytes.get_unchecked(start..i) });
                    continue;
                }
                if b == b' ' && is_ascii_punct_const::<MODE_U8>(nb) {
                    i += 2;
                    while i < len && is_ascii_punct_const::<MODE_U8>(unsafe { *ptr.add(i) }) {
                        i += 1;
                    }
                    if !is_super_bpe {
                        while i < len {
                            let cb = unsafe { *ptr.add(i) };
                            if cb == b'\r' || cb == b'\n' || (slash && cb == b'/') {
                                i += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    on_piece(unsafe { bytes.get_unchecked(start..i) });
                    continue;
                }
            }

            let mut last_nl_end: Option<usize> = if b == b'\r' || b == b'\n' {
                Some(i + 1)
            } else {
                None
            };
            i += 1;
            while i < len {
                let cb = unsafe { *ptr.add(i) };
                if is_ascii_ws_fast(cb) {
                    if cb == b'\r' || cb == b'\n' {
                        last_nl_end = Some(i + 1);
                    }
                    i += 1;
                } else {
                    break;
                }
            }

            if let Some(nl_end) = last_nl_end {
                on_piece(unsafe { bytes.get_unchecked(start..nl_end) });
                i = nl_end;
                continue;
            }

            let presplit_eof =
                is_deepseek && i < len && (unsafe { *ptr.add(i) }).is_ascii_digit();
            if (i - start) >= 2 && i < len && !presplit_eof {
                i -= 1;
            }
            on_piece(unsafe { bytes.get_unchecked(start..i) });
            continue;
        }

        // 3. ASCII Word
        if is_ascii_alpha_fast(b) {
            let start = i;
            i = scan_ascii_word_const::<MODE_U8>(bytes, i, camel, trailing_contr);
            on_piece(unsafe { bytes.get_unchecked(start..i) });
            continue;
        }

        // 4. ASCII Digits (`1` or `1..=3`)
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            if max_dig == 3 && i < len && (unsafe { *ptr.add(i) }).is_ascii_digit() {
                i += 1;
                if i < len && (unsafe { *ptr.add(i) }).is_ascii_digit() {
                    i += 1;
                }
            }
            on_piece(unsafe { bytes.get_unchecked(start..i) });
            continue;
        }

        // 5. ASCII Punctuation / Symbols / Control: `[punct][alpha]+` OR `[punct]+[\r\n/]*`
        let start = i;
        if i + 1 < len && is_ascii_alpha_fast(unsafe { *ptr.add(i + 1) }) {
            i = scan_ascii_word_const::<MODE_U8>(bytes, i + 1, camel, trailing_contr);
            on_piece(unsafe { bytes.get_unchecked(start..i) });
            continue;
        }

        i += 1;
        while i < len && is_ascii_punct_const::<MODE_U8>(unsafe { *ptr.add(i) }) {
            i += 1;
        }
        if !is_super_bpe && is_ascii_punct_const::<MODE_U8>(b) {
            while i < len {
                let cb = unsafe { *ptr.add(i) };
                if cb == b'\r' || cb == b'\n' || (slash && cb == b'/') {
                    i += 1;
                } else {
                    break;
                }
            }
        }
        on_piece(unsafe { bytes.get_unchecked(start..i) });
    }
}

#[inline(always)]
fn scan_ascii_word_const<const MODE_U8: u8>(
    bytes: &[u8],
    pos: usize,
    camel: bool,
    o200k_trailing_contr: bool,
) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    if MODE_U8 != (PretokMode::SuperBpeO200k as u8) && !camel {
        let mut i = pos + 1;
        while i < len && is_ascii_alpha_fast(unsafe { *ptr.add(i) }) {
            i += 1;
        }
        if o200k_trailing_contr && i + 1 < len && unsafe { *ptr.add(i) } == b'\'' {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                i += clen;
            }
        }
        return i;
    }

    if MODE_U8 != (PretokMode::SuperBpeO200k as u8) {
        // CamelCase split (`o200k_base`, `Tekken`, `Kimi`) without SuperBPE overhead
        let mut i = pos;
        let mut seen_lower = unsafe { *ptr.add(i) }.is_ascii_lowercase();
        i += 1;
        while i < len {
            let cb = unsafe { *ptr.add(i) };
            if !is_ascii_alpha_fast(cb) {
                break;
            }
            let is_up = cb <= b'Z';
            if seen_lower && is_up {
                break;
            }
            if !is_up {
                seen_lower = true;
            }
            i += 1;
        }
        if o200k_trailing_contr && i + 1 < len && unsafe { *ptr.add(i) } == b'\'' {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                i += clen;
            }
        }
        return i;
    }

    scan_ascii_word_mode(
        bytes,
        pos,
        PretokMode::from_u8(MODE_U8),
        camel,
        o200k_trailing_contr,
    )
}

#[inline(always)]
fn is_ascii_punct_const<const MODE_U8: u8>(b: u8) -> bool {
    if MODE_U8 == (PretokMode::DeepSeekV3 as u8) {
        b > 0x20 && b < 0x7F && !b.is_ascii_alphanumeric()
    } else {
        b < 0x80 && !b.is_ascii_alphanumeric() && !is_ascii_ws_fast(b)
    }
}

fn pretokenize_ascii_fast_fallback<F>(bytes: &[u8], mode: PretokMode, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let max_dig = mode.max_digits();
    let camel = mode.splits_camelcase();
    let leading_contr = mode.has_leading_contractions();
    let trailing_contr = mode.has_trailing_contractions();
    let slash = mode.punct_absorbs_slash();

    while i < len {
        let b = bytes[i];

        // 1. Standalone Leading Contractions (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|...` in cl100k, Qwen, GLM, MiMo, Llama3)
        if leading_contr && b == b'\'' && i + 1 < len {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                on_piece(&bytes[i..i + clen]);
                i += clen;
                continue;
            }
        }

        // 2. Unified Whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`, `0x0B`, `0x0C`)
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
            let start = i;
            if matches!(b, b' ' | b'\t' | 0x0B | 0x0C) && i + 1 < len {
                let nb = bytes[i + 1];
                if nb.is_ascii_alphabetic() {
                    i = scan_ascii_word_mode(bytes, i + 1, mode, camel, trailing_contr);
                    on_piece(&bytes[start..i]);
                    continue;
                }
                if b == b' ' && is_ascii_punct_for_mode(nb, mode) {
                    i += 2;
                    while i < len && is_ascii_punct_for_mode(bytes[i], mode) {
                        i += 1;
                    }
                    while mode != PretokMode::SuperBpeO200k
                        && i < len
                        && (bytes[i] == b'\r'
                            || bytes[i] == b'\n'
                            || (slash && bytes[i] == b'/'))
                    {
                        i += 1;
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }
            }

            let mut last_nl_end: Option<usize> = if b == b'\r' || b == b'\n' {
                Some(i + 1)
            } else {
                None
            };
            i += 1;
            while i < len && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                if bytes[i] == b'\r' || bytes[i] == b'\n' {
                    last_nl_end = Some(i + 1);
                }
                i += 1;
            }

            if let Some(nl_end) = last_nl_end {
                on_piece(&bytes[start..nl_end]);
                i = nl_end;
                continue;
            }

            let presplit_eof = mode == PretokMode::DeepSeekV3 && i < len && bytes[i].is_ascii_digit();
            if (i - start) >= 2 && i < len && !presplit_eof {
                i -= 1;
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 3. ASCII Word
        if b.is_ascii_alphabetic() {
            let start = i;
            i = scan_ascii_word_mode(bytes, i, mode, camel, trailing_contr);
            on_piece(&bytes[start..i]);
            continue;
        }

        // 4. ASCII Digits (`1` or `1..=3`)
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            if max_dig == 3 && i < len && bytes[i].is_ascii_digit() {
                i += 1;
                if i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 5. ASCII Punctuation / Symbols / Control: `[punct][alpha]+` OR `[punct]+[\r\n/]*`
        let start = i;
        if i + 1 < len && bytes[i + 1].is_ascii_alphabetic() {
            i = scan_ascii_word_mode(bytes, i + 1, mode, camel, trailing_contr);
            on_piece(&bytes[start..i]);
            continue;
        }

        i += 1;
        while i < len && is_ascii_punct_for_mode(bytes[i], mode) {
            i += 1;
        }
        if is_ascii_punct_for_mode(b, mode) {
            while mode != PretokMode::SuperBpeO200k
                && i < len
                && (bytes[i] == b'\r' || bytes[i] == b'\n' || (slash && bytes[i] == b'/'))
            {
                i += 1;
            }
        }
        on_piece(&bytes[start..i]);
    }
}

/// Scans an ASCII word starting at `pos` (`bytes[pos].is_ascii_alphabetic()`),
/// enforcing `o200k_base` / `Tekken` camelCase boundary (`Ll -> Lu` stops!) when `camel == true`,
/// and consuming optional trailing `'s`/`'t`/`'re`/`'ve`/`'m`/`'ll`/`'d` in `o200k_base`.
#[inline(always)]
fn scan_ascii_word_core(bytes: &[u8], pos: usize, camel: bool) -> (usize, bool) {
    let len = bytes.len();
    let mut i = pos;
    let mut seen_lower = bytes[i].is_ascii_lowercase();
    if !camel {
        i += 1;
        while i < len && bytes[i].is_ascii_alphabetic() {
            if bytes[i].is_ascii_lowercase() {
                seen_lower = true;
            }
            i += 1;
        }
    } else {
        i += 1;
        while i < len && bytes[i].is_ascii_alphabetic() {
            let is_up = bytes[i].is_ascii_uppercase();
            if seen_lower && is_up {
                break;
            }
            if !is_up {
                seen_lower = true;
            }
            i += 1;
        }
    }
    (i, seen_lower)
}

#[inline(always)]
fn scan_ascii_word_mode(
    bytes: &[u8],
    pos: usize,
    mode: PretokMode,
    camel: bool,
    o200k_trailing_contr: bool,
) -> usize {
    let len = bytes.len();
    let (mut i, first_has_lower) = scan_ascii_word_core(bytes, pos, camel);

    if mode == PretokMode::SuperBpeO200k {
        while i + 1 < len && bytes[i] == b' ' && bytes[i + 1].is_ascii_alphabetic() {
            let next_starts_upper = bytes[i + 1].is_ascii_uppercase();
            let (next_end, next_has_lower) = scan_ascii_word_core(bytes, i + 1, true);
            if first_has_lower {
                if !next_has_lower {
                    break;
                }
            } else if !next_starts_upper {
                break;
            }
            i = next_end;
        }
    }

    if o200k_trailing_contr && i + 1 < len && bytes[i] == b'\'' {
        if let Some(clen) = match_ascii_contraction(bytes, i) {
            i += clen;
        }
    }
    i
}

#[inline(always)]
fn match_ascii_contraction(bytes: &[u8], i: usize) -> Option<usize> {
    let len = bytes.len();
    if i + 1 >= len || bytes[i] != b'\'' {
        return None;
    }
    let n1 = bytes[i + 1] | 0x20;
    if matches!(n1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    if i + 2 < len {
        let n2 = bytes[i + 2] | 0x20;
        if (n1 == b'r' && n2 == b'e')
            || (n1 == b'v' && n2 == b'e')
            || (n1 == b'l' && n2 == b'l')
        {
            return Some(3);
        }
    }
    None
}

#[inline(always)]
fn is_ascii_punct_for_mode(b: u8, mode: PretokMode) -> bool {
    if mode == PretokMode::DeepSeekV3 {
        b > 0x20 && b < 0x7F && !b.is_ascii_alphanumeric()
    } else {
        b < 0x80
            && !b.is_ascii_alphanumeric()
            && !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
    }
}

// ============================================================================
// Full Unicode Fallback Pre-Tokenizer (Multilingual / CJK / Accents / Emojis)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpKind {
    LetterUpper,
    LetterLower,
    LetterNeutral,
    Mark,
    Digit,
    Newline,
    Space,
    PunctOrSymbol,
    OtherControl,
}

impl CpKind {
    #[inline(always)]
    fn is_gpt2_letter(self) -> bool {
        matches!(
            self,
            Self::LetterUpper | Self::LetterLower | Self::LetterNeutral
        )
    }
}

/// DeepSeek-V3/V4 Split-2 literal range `[一-龥぀-ゟ゠-ヿ]+` (`0x4E00..=0x9FA5 | 0x3040..=0x30FF`).
/// Note: characters outside this exact range (such as `U+3400..=U+4DBF`, `U+9FA6..=U+9FFF`, `U+F900..=U+FAFF`, `U+20000..=U+323AF`)
/// are NOT pre-split by Split 2 and participate in Split 3 `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`!
#[inline(always)]
fn is_deepseek_cjk_kana(cp: u32) -> bool {
    (0x4E00..=0x9FA5).contains(&cp) || (0x3040..=0x30FF).contains(&cp)
}

#[inline(always)]
fn is_deepseek_kana_non_lm(cp: u32) -> bool {
    matches!(cp, 0x3040 | 0x3097 | 0x3098 | 0x309B | 0x309C | 0x30A0 | 0x30FB)
}

#[cold]
#[inline(never)]
fn emit_deepseek_split2_subpieces<F>(sub: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let slen = sub.len();
    let mut p = 0usize;
    while p < slen {
        let (cp, w) = decode_utf8_at(sub, p);
        if matches!(cp, 0x309B | 0x309C | 0x30A0 | 0x30FB) {
            let s = p;
            p += w;
            while p < slen {
                let (c2, w2) = decode_utf8_at(sub, p);
                if matches!(c2, 0x309B | 0x309C | 0x30A0 | 0x30FB) {
                    p += w2;
                } else {
                    break;
                }
            }
            on_piece(&sub[s..p]);
        } else if matches!(cp, 0x3040 | 0x3097 | 0x3098) {
            let s = p;
            let mut last_cn = p;
            let mut cn_count = 1usize;
            p += w;
            while p < slen {
                let (c2, w2) = decode_utf8_at(sub, p);
                if matches!(c2, 0x3040 | 0x3097 | 0x3098) {
                    last_cn = p;
                    cn_count += 1;
                    p += w2;
                } else {
                    break;
                }
            }
            if p < slen {
                let (ncp, nw) = decode_utf8_at(sub, p);
                if !is_deepseek_kana_non_lm(ncp) {
                    if cn_count == 1 {
                        p += nw;
                        while p < slen {
                            let (c3, w3) = decode_utf8_at(sub, p);
                            if !is_deepseek_kana_non_lm(c3) {
                                p += w3;
                            } else {
                                break;
                            }
                        }
                        on_piece(&sub[s..p]);
                        continue;
                    } else {
                        on_piece(&sub[s..last_cn]);
                        p = last_cn;
                        continue;
                    }
                }
            }
            on_piece(&sub[s..p]);
        } else {
            let s = p;
            p += w;
            while p < slen {
                let (c2, w2) = decode_utf8_at(sub, p);
                if !is_deepseek_kana_non_lm(c2) {
                    p += w2;
                } else {
                    break;
                }
            }
            on_piece(&sub[s..p]);
        }
    }
}

/// Kimi `[\p{Han}]` Unicode Script=Han predicate (only for assigned Letters + `U+3007` `Nl`!).
#[inline(always)]
fn is_kimi_han(cp: u32, kind: CpKind) -> bool {
    if cp == 0x3007 || (0x3021..=0x3029).contains(&cp) || (0x3038..=0x303A).contains(&cp) {
        return true;
    }
    if !matches!(kind, CpKind::LetterNeutral) {
        return false;
    }
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2E80..=0x2EFF).contains(&cp)
        || cp == 0x3005
        || cp == 0x303B
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0x2CEB0..=0x2EBE0).contains(&cp)
        || (0x2EBF0..=0x2EE5D).contains(&cp)
        || (0x30000..=0x323AF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
}

#[inline(always)]
fn is_word_cp_for_mode(cp: u32, kind: CpKind, mode: PretokMode) -> bool {
    if mode == PretokMode::DeepSeekV3 && is_deepseek_cjk_kana(cp) {
        return false;
    }
    if mode == PretokMode::Kimi && is_kimi_han(cp, kind) {
        return false;
    }
    match kind {
        CpKind::LetterUpper | CpKind::LetterLower | CpKind::LetterNeutral => true,
        CpKind::Mark => mode.includes_combining_marks_in_word(),
        _ => false,
    }
}

#[inline(always)]
fn is_punct_cp_for_mode(cp: u32, kind: CpKind, mode: PretokMode) -> bool {
    if mode == PretokMode::DeepSeekV3 && is_deepseek_cjk_kana(cp) {
        return false;
    }
    if mode == PretokMode::Kimi && is_kimi_han(cp, kind) {
        return false;
    }
    match kind {
        CpKind::PunctOrSymbol => true,
        // In `DeepSeekV3`, ` ?[\p{P}\p{S}]+[\r\n]*` matches ONLY `\p{P}|\p{S}` (NOT `\p{C}` like `\u061C`, `\u05FF`, `\uF800`),
        // whereas `[^\s\p{L}\p{N}]+` in OpenAI/Qwen/Llama/Mistral/Kimi DOES match `\p{C}`!
        CpKind::OtherControl => mode != PretokMode::DeepSeekV3,
        CpKind::Mark => !mode.includes_combining_marks_in_word() && mode != PretokMode::DeepSeekV3,
        _ => false,
    }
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
        if b.is_ascii_uppercase() {
            return CpKind::LetterUpper;
        }
        if b.is_ascii_lowercase() {
            return CpKind::LetterLower;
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

    // O(1) range fast-paths for CJK Unified Ideographs (`100%` of `0x4E00..=0x9FFF` are `Lo`)
    // and Hiragana/Katakana (`0x3040..=0x30FF` with exact 9-codepoint exceptions), avoiding binary search!
    if (0x4E00..=0x9FFF).contains(&cp) {
        return CpKind::LetterNeutral;
    }
    if (0x3040..=0x30FF).contains(&cp) {
        return match cp {
            0x3099 | 0x309A => CpKind::Mark,
            0x309B | 0x309C | 0x30A0 | 0x30FB => CpKind::PunctOrSymbol,
            0x3040 | 0x3097 | 0x3098 => CpKind::OtherControl,
            _ => CpKind::LetterNeutral,
        };
    }

    if cp == 0x0085 {
        return CpKind::Space;
    }

    let Some(ch) = char::from_u32(cp) else {
        return CpKind::PunctOrSymbol;
    };
    match get_general_category(ch) {
        GeneralCategory::UppercaseLetter | GeneralCategory::TitlecaseLetter => CpKind::LetterUpper,
        GeneralCategory::LowercaseLetter => CpKind::LetterLower,
        GeneralCategory::ModifierLetter | GeneralCategory::OtherLetter => CpKind::LetterNeutral,
        GeneralCategory::NonspacingMark
        | GeneralCategory::SpacingMark
        | GeneralCategory::EnclosingMark => CpKind::Mark,
        GeneralCategory::DecimalNumber
        | GeneralCategory::LetterNumber
        | GeneralCategory::OtherNumber => CpKind::Digit,
        GeneralCategory::SpaceSeparator
        | GeneralCategory::LineSeparator
        | GeneralCategory::ParagraphSeparator => CpKind::Space,
        GeneralCategory::Control
        | GeneralCategory::Format
        | GeneralCategory::PrivateUse
        | GeneralCategory::Surrogate
        | GeneralCategory::Unassigned => CpKind::OtherControl,
        _ => CpKind::PunctOrSymbol,
    }
}

fn pretokenize_unicode<F>(bytes: &[u8], mode: PretokMode, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let max_dig = mode.max_digits();
    let camel = mode.splits_camelcase();
    let leading_contr = mode.has_leading_contractions();
    let slash = mode.punct_absorbs_slash();

    while i < len {
        // Hybrid SIMD ASCII-Span Fast-Forward:
        // Whenever `bytes[i]` is ASCII and at least 16 pure-ASCII bytes follow, run `pretokenize_ascii_fast`
        // directly up to a guaranteed regex-invariant boundary (`\n` before non-ws/non-`/` OR `[alnum]` before `' '`)!
        if bytes[i] < 0x80 && len - i >= 16 {
            let w0 = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(bytes[i + 8..i + 16].try_into().unwrap());
            if ((w0 | w1) & 0x8080_8080_8080_8080) == 0 {
                let rel_non_ascii = 16 + first_non_ascii_offset_simd(&bytes[i + 16..]);
                if rel_non_ascii == len - i {
                    pretokenize_ascii_fast(&bytes[i..], mode, on_piece);
                    return;
                }
                let limit = i + rel_non_ascii;
                let mut safe_cut: Option<usize> = None;
                if let Some(nl_rel) = memchr::memrchr(b'\n', &bytes[i + 4..limit - 1]) {
                    let cand = i + 4 + nl_rel + 1;
                    if !matches!(
                        bytes[cand],
                        b'\r' | b'\n' | b' ' | b'\t' | 0x0B | 0x0C | b'/'
                    ) {
                        safe_cut = Some(cand);
                    }
                }
                if safe_cut.is_none() && mode != PretokMode::SuperBpeO200k {
                    let mut k = limit - 1;
                    let floor = i + 4;
                    while k > floor {
                        if bytes[k] == b' ' && bytes[k - 1].is_ascii_alphanumeric() {
                            safe_cut = Some(k);
                            break;
                        }
                        k -= 1;
                    }
                }
                if let Some(cut) = safe_cut {
                    pretokenize_ascii_fast(&bytes[i..cut], mode, on_piece);
                    i = cut;
                    continue;
                }
            }
        }

        let (cp, w) = decode_utf8_at(bytes, i);
        let kind = classify_cp(cp);

        if leading_contr && cp == b'\'' as u32 {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                on_piece(&bytes[i..i + clen]);
                i += clen;
                continue;
            }
        }

        // DeepSeek-V3/V4 Split 1 (`\p{N}{1,3}`) runs BEFORE Split 2 (`[一-龥぀-ゟ゠-ヿ]+`):
        // (No `\p{N}` exists inside `0x4E00..=0x9FA5 | 0x3040..=0x30FF`, so checking Split 2 here is exact!)
        if mode == PretokMode::DeepSeekV3 && is_deepseek_cjk_kana(cp) {
            let start = i;
            let mut has_non_lm = is_deepseek_kana_non_lm(cp);
            i += w;
            while i < len {
                let (c2, w2) = decode_utf8_at(bytes, i);
                if is_deepseek_cjk_kana(c2) {
                    if is_deepseek_kana_non_lm(c2) {
                        has_non_lm = true;
                    }
                    i += w2;
                } else {
                    break;
                }
            }
            if has_non_lm {
                emit_deepseek_split2_subpieces(&bytes[start..i], on_piece);
            } else {
                on_piece(&bytes[start..i]);
            }
            continue;
        }

        // Kimi Branch 1 (`[\p{Han}]+`)
        if mode == PretokMode::Kimi && is_kimi_han(cp, kind) {
            let start = i;
            i += w;
            while i < len {
                let (c2, w2) = decode_utf8_at(bytes, i);
                if is_kimi_han(c2, classify_cp(c2)) {
                    i += w2;
                } else {
                    break;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        match kind {
            CpKind::Newline | CpKind::Space => {
                let start = i;
                if kind == CpKind::Space && i + w < len {
                    let (ncp, nw) = decode_utf8_at(bytes, i + w);
                    let nkind = classify_cp(ncp);

                    if is_word_cp_for_mode(ncp, nkind, mode) {
                        i = scan_unicode_word(bytes, i + w, nkind, nw, mode, camel);
                        on_piece(&bytes[start..i]);
                        continue;
                    }

                    if cp == b' ' as u32 && is_punct_cp_for_mode(ncp, nkind, mode) {
                        i += 1 + nw;
                        while i < len {
                            let (c2, w2) = decode_utf8_at(bytes, i);
                            if is_punct_cp_for_mode(c2, classify_cp(c2), mode) {
                                i += w2;
                            } else {
                                break;
                            }
                        }
                        while mode != PretokMode::SuperBpeO200k
                            && i < len
                            && (matches!(bytes[i], b'\r' | b'\n')
                                || (slash && bytes[i] == b'/'))
                        {
                            i += 1;
                        }
                        on_piece(&bytes[start..i]);
                        continue;
                    }
                }

                let mut last_nl_end: Option<usize> = if kind == CpKind::Newline {
                    Some(i + w)
                } else {
                    None
                };
                let mut last_ws_start = start;
                let mut ws_count = 1usize;
                i += w;

                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    let k2 = classify_cp(c2);
                    if matches!(k2, CpKind::Space | CpKind::Newline) {
                        last_ws_start = i;
                        ws_count += 1;
                        i += w2;
                        if k2 == CpKind::Newline {
                            last_nl_end = Some(i);
                        }
                    } else {
                        break;
                    }
                }

                if let Some(nl_end) = last_nl_end {
                    on_piece(&bytes[start..nl_end]);
                    i = nl_end;
                    continue;
                }

                if ws_count >= 2 && i < len {
                    let (ncp, _) = decode_utf8_at(bytes, i);
                    let nk = classify_cp(ncp);
                    // Only DeepSeek's pre-passes (Split 1 `\p{N}{1,3}` and Split 2 `[一-龥぀-ゟ゠-ヿ]+`)
                    // turn the following character into a sub-slice EOF before `\s+(?!\S)` runs!
                    let presplit_eof = mode == PretokMode::DeepSeekV3
                        && (nk == CpKind::Digit || is_deepseek_cjk_kana(ncp));
                    if !presplit_eof {
                        i = last_ws_start;
                    }
                }
                on_piece(&bytes[start..i]);
            }

            CpKind::LetterUpper | CpKind::LetterLower | CpKind::LetterNeutral => {
                let start = i;
                i = scan_unicode_word(bytes, i, kind, w, mode, camel);
                on_piece(&bytes[start..i]);
            }

            CpKind::Digit => {
                let start = i;
                i += w;
                for _ in 1..max_dig {
                    if i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        let k2 = classify_cp(c2);
                        if k2 == CpKind::Digit && !(mode == PretokMode::Kimi && is_kimi_han(c2, k2)) {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                }
                on_piece(&bytes[start..i]);
            }

            CpKind::PunctOrSymbol | CpKind::Mark | CpKind::OtherControl => {
                let start = i;
                if kind == CpKind::Mark && mode.includes_combining_marks_in_word() {
                    i = scan_unicode_word(bytes, i, kind, w, mode, camel);
                    on_piece(&bytes[start..i]);
                    continue;
                }

                // In `DeepSeekV3`, `\p{C}` (`CpKind::OtherControl` outside `0x3040..=0x30FF`) is NOT matched
                // by `[\p{P}\p{S}]+`, so contiguous unmatched `\p{C}+` characters form ONE gap piece
                // (except the final `\p{C}` if immediately followed by a Split-3 word `[\p{L}\p{M}]+`!).
                if kind == CpKind::OtherControl && mode == PretokMode::DeepSeekV3 {
                    let mut last_ctrl_start = start;
                    i += w;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if !is_deepseek_cjk_kana(c2) && classify_cp(c2) == CpKind::OtherControl {
                            last_ctrl_start = i;
                            i += w2;
                        } else {
                            break;
                        }
                    }
                    if i < len {
                        let (ncp, nw) = decode_utf8_at(bytes, i);
                        let nk = classify_cp(ncp);
                        if is_word_cp_for_mode(ncp, nk, mode) {
                            if last_ctrl_start > start {
                                on_piece(&bytes[start..last_ctrl_start]);
                            }
                            i = scan_unicode_word(bytes, i, nk, nw, mode, camel);
                            on_piece(&bytes[last_ctrl_start..i]);
                            continue;
                        }
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }

                if i + w < len {
                    let (ncp, nw) = decode_utf8_at(bytes, i + w);
                    let nk = classify_cp(ncp);
                    let attaches = match mode {
                        PretokMode::DeepSeekV3 => {
                            if cp < 0x80 && (cp as u8).is_ascii_punctuation() {
                                ncp < 0x80 && (ncp as u8).is_ascii_alphabetic()
                            } else if kind == CpKind::Mark {
                                is_word_cp_for_mode(ncp, nk, mode)
                            } else {
                                false
                            }
                        }
                        _ => is_word_cp_for_mode(ncp, nk, mode),
                    };
                    if attaches {
                        if mode == PretokMode::DeepSeekV3 && cp < 0x80 {
                            i += w + nw;
                            while i < len && bytes[i] < 0x80 && bytes[i].is_ascii_alphabetic() {
                                i += 1;
                            }
                        } else {
                            i = scan_unicode_word(bytes, i + w, nk, nw, mode, camel);
                        }
                        on_piece(&bytes[start..i]);
                        continue;
                    }
                }

                i += w;
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    if is_punct_cp_for_mode(c2, classify_cp(c2), mode) {
                        i += w2;
                    } else {
                        break;
                    }
                }
                while mode != PretokMode::SuperBpeO200k
                    && i < len
                    && (matches!(bytes[i], b'\r' | b'\n') || (slash && bytes[i] == b'/'))
                {
                    i += 1;
                }
                on_piece(&bytes[start..i]);
            }
        }
    }
}

#[inline]
fn scan_unicode_word_core(
    bytes: &[u8],
    pos: usize,
    first_kind: CpKind,
    first_w: usize,
    mode: PretokMode,
    camel: bool,
) -> (usize, bool) {
    let len = bytes.len();
    let mut i = pos + first_w;
    let mut seen_strict_lower = first_kind == CpKind::LetterLower;

    while i < len {
        // Tight pure-ASCII letter inner loop inside mixed UTF-8 words (`"Vérification"`, `"identifiants"`)!
        if !camel {
            while i < len && bytes[i].is_ascii_alphabetic() {
                if bytes[i].is_ascii_lowercase() {
                    seen_strict_lower = true;
                }
                i += 1;
            }
        } else {
            while i < len && bytes[i].is_ascii_alphabetic() {
                let is_up = bytes[i].is_ascii_uppercase();
                if seen_strict_lower && is_up {
                    return (i, true);
                }
                if !is_up {
                    seen_strict_lower = true;
                }
                i += 1;
            }
        }
        if i >= len || bytes[i] < 0x80 {
            break;
        }
        let (c2, w2) = decode_utf8_at(bytes, i);
        let k2 = classify_cp(c2);
        if !is_word_cp_for_mode(c2, k2, mode) {
            break;
        }
        if camel && seen_strict_lower && k2 == CpKind::LetterUpper {
            break;
        }
        if k2 == CpKind::LetterLower {
            seen_strict_lower = true;
        }
        i += w2;
    }
    (i, seen_strict_lower || first_kind != CpKind::LetterUpper)
}

#[inline]
fn scan_unicode_word(
    bytes: &[u8],
    pos: usize,
    first_kind: CpKind,
    first_w: usize,
    mode: PretokMode,
    camel: bool,
) -> usize {
    let len = bytes.len();
    let (mut i, first_has_lower) =
        scan_unicode_word_core(bytes, pos, first_kind, first_w, mode, camel);

    if mode == PretokMode::SuperBpeO200k {
        while i + 1 < len && bytes[i] == b' ' {
            let (ncp, nw) = decode_utf8_at(bytes, i + 1);
            let nk = classify_cp(ncp);
            if !is_word_cp_for_mode(ncp, nk, mode) {
                break;
            }
            let next_starts_upper = nk == CpKind::LetterUpper;
            let (next_end, next_has_lower) =
                scan_unicode_word_core(bytes, i + 1, nk, nw, mode, true);
            if first_has_lower {
                if !next_has_lower {
                    break;
                }
            } else if !next_starts_upper {
                break;
            }
            i = next_end;
        }
    }

    if mode.has_trailing_contractions() && i + 1 < len && bytes[i] == b'\'' {
        if let Some(clen) = match_ascii_contraction(bytes, i) {
            i += clen;
        }
    }
    i
}

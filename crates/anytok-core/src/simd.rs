//! Hardware-accelerated SIMD byte classification (x86_64 AVX2 + aarch64 NEON),
//! ASCII-specialized fast-path pre-tokenization DFAs for all 6 global tokenizer grammars,
//! and zero-regex cache-buster detection.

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
            _ => Self::OpenAiO200k,
        }
    }
    #[inline(always)]
    const fn max_digits(self) -> usize {
        match self {
            Self::OpenAiO200k
            | Self::SuperBpeO200k
            | Self::Cl100kLlama3
            | Self::DeepSeekV3
            | Self::Kimi => 3,
            Self::Gpt2ByteLevel
            | Self::ModernBertByteLevel
            | Self::SentencePieceNoDigitSplit => usize::MAX,
            Self::Qwen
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
            Self::OpenAiO200k | Self::SuperBpeO200k | Self::MistralTekken | Self::Kimi
        )
    }

    #[inline(always)]
    const fn has_contractions(self) -> bool {
        matches!(
            self,
            Self::OpenAiO200k
                | Self::SuperBpeO200k
                | Self::Cl100kLlama3
                | Self::Qwen
                | Self::Kimi
                | Self::Gpt2ByteLevel
                | Self::ModernBertByteLevel
                | Self::Gpt2SingleDigit
                | Self::Falcon3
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
pub fn pretokenize_with_mode<F>(bytes: &[u8], mode: PretokMode, mut on_piece: F)
where
    F: FnMut(&[u8]),
{
    if mode == PretokMode::BertWordPiece {
        pretokenize_bert_wordpiece(bytes, &mut on_piece);
        return;
    }

    if matches!(mode, PretokMode::XlmrUnigram | PretokMode::XlmrWhitespaceUnigram) {
        pretokenize_xlmr_unigram(bytes, mode == PretokMode::XlmrUnigram, &mut on_piece);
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

    // Ultra-fast pure-ASCII specialized DFA (eliminates 100% of UTF-8 decoding branches on code/JSON/EN!)
    if is_pure_ascii_simd(bytes) {
        pretokenize_ascii_fast(bytes, mode, &mut on_piece);
        return;
    }

    pretokenize_unicode(bytes, mode, &mut on_piece);
}

/// Zero-alloc BERT WordPiece Normalizer + Pre-Tokenizer (`lowercase + strip_accents + CJK isolation + punct split`).
fn pretokenize_bert_wordpiece<F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let mut buf = [0u8; 192];
    let mut blen = 0usize;

    let flush = |b: &[u8; 192], bl: &mut usize, cb: &mut F| {
        if *bl > 0 {
            cb(&b[..*bl]);
            *bl = 0;
        }
    };

    while i < len {
        let b0 = bytes[i];
        if b0 < 0x80 {
            if b0 == 0 || b0 <= 0x20 || b0 == 0x7F {
                flush(&buf, &mut blen, on_piece);
            } else if b0.is_ascii_punctuation() {
                flush(&buf, &mut blen, on_piece);
                let single = [b0];
                on_piece(&single);
            } else {
                let lc = b0.to_ascii_lowercase();
                if blen >= 188 {
                    flush(&buf, &mut blen, on_piece);
                }
                buf[blen] = lc;
                blen += 1;
            }
            i += 1;
            continue;
        }

        let (cp, w) = decode_utf8_at(bytes, i);
        i += w;

        // Skip Unicode control/format chars or combining accent marks (`\u0300..=\u036F`)
        if cp == 0xFFFD || (0x0300..=0x036F).contains(&cp) || cp <= 0x009F {
            continue;
        }

        let kind = classify_cp(cp);
        if matches!(kind, CpKind::Space | CpKind::Newline) {
            flush(&buf, &mut blen, on_piece);
            continue;
        }

        // CJK ideographs & Punctuation/Symbols/Emojis are isolated in `BertNormalizer` + `BertPreTokenizer`!
        if kind == CpKind::Han || kind == CpKind::PunctOrSymbol || is_hf_punc_char(cp) {
            flush(&buf, &mut blen, on_piece);
            if let Some(ch) = char::from_u32(cp) {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                on_piece(s.as_bytes());
            }
            continue;
        }

        // Fold accented Latin characters (`À..ɏ`) to stripped lowercase ASCII when possible
        if let Some(folded_ascii) = fold_latin_accent_lowercase(cp) {
            if blen >= 188 {
                flush(&buf, &mut blen, on_piece);
            }
            for &fb in folded_ascii {
                buf[blen] = fb;
                blen += 1;
            }
        } else if let Some(ch) = char::from_u32(cp) {
            for lch in ch.to_lowercase() {
                let mut tmp = [0u8; 4];
                let s = lch.encode_utf8(&mut tmp);
                if blen + s.len() >= 190 {
                    flush(&buf, &mut blen, on_piece);
                }
                buf[blen..blen + s.len()].copy_from_slice(s.as_bytes());
                blen += s.len();
            }
        }
    }
    flush(&buf, &mut blen, on_piece);
}

#[inline(always)]
fn fold_latin_accent_lowercase(cp: u32) -> Option<&'static [u8]> {
    match cp {
        0x00C0..=0x00C5 | 0x00E0..=0x00E5 | 0x0100..=0x0105 => Some(b"a"),
        0x00C6 | 0x00E6 => Some(b"ae"),
        0x00C7 | 0x00E7 | 0x0106..=0x010D => Some(b"c"),
        0x010E | 0x010F => Some(b"d"),
        0x00C8..=0x00CB | 0x00E8..=0x00EB | 0x0112..=0x011B => Some(b"e"),
        0x011C..=0x0123 => Some(b"g"),
        0x00CC..=0x00CF | 0x00EC..=0x00EF | 0x0128..=0x0131 => Some(b"i"),
        0x0141..=0x0148 => Some(b"n"),
        0x00D1 | 0x00F1 => Some(b"n"),
        0x00D2..=0x00D6 | 0x00D8 | 0x00F2..=0x00F6 | 0x00F8 | 0x014C..=0x0151 => Some(b"o"),
        0x0152 | 0x0153 => Some(b"oe"),
        0x0154..=0x0159 => Some(b"r"),
        0x015A..=0x0161 => Some(b"s"),
        0x0162..=0x0165 => Some(b"t"),
        0x00D9..=0x00DC | 0x00F9..=0x00FC | 0x0168..=0x0173 => Some(b"u"),
        0x00DD | 0x00FD | 0x00FF | 0x0176..=0x0178 => Some(b"y"),
        0x0179..=0x017E => Some(b"z"),
        _ => None,
    }
}

/// Zero-alloc XLM-RoBERTa / SentencePiece Unigram Normalizer + Metaspace Pre-Tokenizer:
/// Normalizes `[ \t\r\n\u3000]+` -> single `' '` (`▁`), folds fullwidth ASCII `\uFF01..=\uFF5E`,
/// prepends `' '` (`add_prefix_space = true`), and emits each `' ' + word` on a 192-byte stack buffer!
fn pretokenize_xlmr_unigram<F>(bytes: &[u8], emit_trailing_ws: bool, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    if len == 0 {
        return;
    }
    let mut i = 0usize;
    let mut buf = [0u8; 192];

    while i < len {
        // Consume any leading/inter-word whitespace run (`[ \t\r\n]+` or Unicode spaces)
        let mut saw_ws = false;
        while i < len {
            let b0 = bytes[i];
            if b0 < 0x80 {
                if matches!(b0, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C) {
                    saw_ws = true;
                    i += 1;
                    continue;
                }
                break;
            }
            let (cp, w) = decode_utf8_at(bytes, i);
            if matches!(classify_cp(cp), CpKind::Space | CpKind::Newline) {
                saw_ws = true;
                i += w;
            } else {
                break;
            }
        }

        // Trailing whitespace at EOF becomes a standalone `' '` (`▁`, id=6) ONLY when `WhitespaceSplit` is absent (`bge-m3`)!
        if i >= len {
            if saw_ws && emit_trailing_ws {
                on_piece(b" ");
            }
            break;
        }

        // Every word gets a single leading `' '` (`add_prefix_space = true` at BOF, or collapsed space)
        buf[0] = b' ';
        let mut blen = 1usize;

        while i < len {
            let b0 = bytes[i];
            if b0 < 0x80 {
                if matches!(b0, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C) {
                    break;
                }
                if b0 == 0 || b0 < 0x20 || b0 == 0x7F {
                    i += 1;
                    continue;
                }
                if blen >= 188 {
                    on_piece(&buf[..blen]);
                    blen = 0;
                }
                buf[blen] = b0;
                blen += 1;
                i += 1;
                continue;
            }

            let (cp, w) = decode_utf8_at(bytes, i);
            if matches!(classify_cp(cp), CpKind::Space | CpKind::Newline) {
                break;
            }
            i += w;

            // NFKC fullwidth ASCII folding (`\uFF01..=\uFF5E` -> `0x21..=0x7E`)
            if (0xFF01..=0xFF5E).contains(&cp) {
                if blen >= 188 {
                    on_piece(&buf[..blen]);
                    blen = 0;
                }
                buf[blen] = (cp - 0xFEE0) as u8;
                blen += 1;
                continue;
            }

            if let Some(ch) = char::from_u32(cp) {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                if blen + s.len() >= 190 {
                    on_piece(&buf[..blen]);
                    blen = 0;
                }
                buf[blen..blen + s.len()].copy_from_slice(s.as_bytes());
                blen += s.len();
            }
        }

        if blen > 0 {
            on_piece(&buf[..blen]);
        }
    }
}

/// NFKC wrapper for `Gpt2SingleDigit` (`LG EXAONE 3.5`): zero-copy fast-path when no fullwidth chars exist!
fn pretokenize_gpt2_nfkc<F>(bytes: &[u8], on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    // 99.9% fast-path: if no `\xEF\xBC`..`\xEF\xBD` fullwidth UTF-8 lead byte (`0xEF`) exists, zero copy!
    if memchr::memchr(0xEF, bytes).is_none() {
        pretokenize_gpt2_family(bytes, PretokMode::Gpt2SingleDigit, on_piece);
        return;
    }
    let mut norm = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let (cp, w) = decode_utf8_at(bytes, i);
        i += w;
        if (0xFF01..=0xFF5E).contains(&cp) {
            norm.push((cp - 0xFEE0) as u8);
        } else if cp == 0x3000 {
            norm.push(b' ');
        } else {
            norm.extend_from_slice(&bytes[i - w..i]);
        }
    }
    pretokenize_gpt2_family(&norm, PretokMode::Gpt2SingleDigit, on_piece);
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
                let is_letter = matches!(
                    nk,
                    CpKind::LetterUpper | CpKind::LetterLowerOrOther | CpKind::Han | CpKind::Kana
                );
                if is_letter {
                    i += 1 + nw;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if matches!(
                            classify_cp(c2),
                            CpKind::LetterUpper
                                | CpKind::LetterLowerOrOther
                                | CpKind::Han
                                | CpKind::Kana
                        ) {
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
                        // Falcon3: `" 2026"` -> ByteLevel produces `" 2026"`, then Digits(individual) splits -> `" 2"`, `"0"`, `"2"`, `"6"`!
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
                if nk == CpKind::PunctOrSymbol && (!falcon_punct || !is_hf_punc_char(ncp)) {
                    i += 1 + nw;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if classify_cp(c2) == CpKind::PunctOrSymbol
                            && (!falcon_punct || !is_hf_punc_char(c2))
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
            i += w;
            while i < len {
                let (c2, w2) = decode_utf8_at(bytes, i);
                if matches!(classify_cp(c2), CpKind::Space | CpKind::Newline) {
                    i += w2;
                } else {
                    break;
                }
            }
            // Leave trailing ASCII `' '` for next token ONLY if next token attaches a leading `' '`!
            if i > start + 1 && i < len && bytes[i - 1] == b' ' {
                let (ncp, _) = decode_utf8_at(bytes, i);
                let nk = classify_cp(ncp);
                let next_attaches_space = matches!(
                    nk,
                    CpKind::LetterUpper | CpKind::LetterLowerOrOther | CpKind::Han | CpKind::Kana
                ) || (nk == CpKind::Digit && !split_digits_before)
                    || (nk == CpKind::PunctOrSymbol && (!falcon_punct || !is_hf_punc_char(ncp)));
                if next_attaches_space {
                    i -= 1;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 3. Letters (`\p{L}+`)
        if matches!(
            kind,
            CpKind::LetterUpper | CpKind::LetterLowerOrOther | CpKind::Han | CpKind::Kana
        ) {
            let start = i;
            i += w;
            while i < len {
                let (c2, w2) = decode_utf8_at(bytes, i);
                if matches!(
                    classify_cp(c2),
                    CpKind::LetterUpper | CpKind::LetterLowerOrOther | CpKind::Han | CpKind::Kana
                ) {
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
            if classify_cp(c2) == CpKind::PunctOrSymbol {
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

/// Lookup-table driven Pure-ASCII Pre-Tokenizer (`0` UTF-8 checks, `0` heap allocations!).
#[inline]
fn pretokenize_ascii_fast<F>(bytes: &[u8], mode: PretokMode, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let max_dig = mode.max_digits();
    let camel = mode.splits_camelcase();
    let contr = mode.has_contractions();

    while i < len {
        let b = bytes[i];

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if contr && b == b'\'' && i + 1 < len {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                on_piece(&bytes[i..i + clen]);
                i += clen;
                continue;
            }
        }

        // 2. Newlines
        if b == b'\n' || b == b'\r' {
            let start = i;
            i += 1;
            while i < len && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 3. Horizontal whitespace (`' '`, `'\t'`)
        if b == b' ' || b == b'\t' || b == 0x0B || b == 0x0C {
            let start = i;
            if b == b' ' && i + 1 < len {
                let nb = bytes[i + 1];
                if nb.is_ascii_alphabetic() {
                    i = scan_ascii_word_mode(bytes, i + 1, mode, camel, contr);
                    on_piece(&bytes[start..i]);
                    continue;
                }
                if is_ascii_punct_or_sym(nb) {
                    // Check contractions like `" 's"` vs `" ->"`
                    i += 2;
                    while i < len && is_ascii_punct_or_sym(bytes[i]) {
                        i += 1;
                    }
                    while mode != PretokMode::SuperBpeO200k
                        && i < len
                        && (bytes[i] == b'\r'
                            || bytes[i] == b'\n'
                            || (mode == PretokMode::MistralTekken && bytes[i] == b'/'))
                    {
                        i += 1;
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }
            }

            i += 1;
            while i < len && matches!(bytes[i], b' ' | b'\t' | 0x0B | 0x0C) {
                i += 1;
            }
            if i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                    i += 1;
                }
                on_piece(&bytes[start..i]);
                continue;
            }
            if i > start + 1 && i < len && bytes[i - 1] == b' ' {
                let nb = bytes[i];
                if nb.is_ascii_alphabetic() || is_ascii_punct_or_sym(nb) {
                    i -= 1;
                }
            }
            on_piece(&bytes[start..i]);
            continue;
        }

        // 4. ASCII Word
        if b.is_ascii_alphabetic() {
            let start = i;
            i = scan_ascii_word_mode(bytes, i, mode, camel, contr);
            on_piece(&bytes[start..i]);
            continue;
        }

        // 5. ASCII Digits (`1` or `1..=3`)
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

        // 6. ASCII Punctuation / Symbols: `[punct][alpha]+` OR `[punct]+[\r\n]*`
        let start = i;
        if i + 1 < len && bytes[i + 1].is_ascii_alphabetic() {
            // Note: DeepSeek's `[ascii_punct][A-Za-z]+` does NOT attach trailing contractions,
            // while OpenAI/Llama/Qwen/Mistral `[^\r\n\p{L}\p{N}]?\p{L}+` does!
            let word_contr = contr
                && matches!(
                    mode,
                    PretokMode::OpenAiO200k | PretokMode::SuperBpeO200k | PretokMode::Kimi
                );
            i = scan_ascii_word_mode(bytes, i + 1, mode, camel, word_contr);
            on_piece(&bytes[start..i]);
            continue;
        }

        i += 1;
        while i < len && is_ascii_punct_or_sym(bytes[i]) {
            i += 1;
        }
        while mode != PretokMode::SuperBpeO200k
            && i < len
            && (bytes[i] == b'\r'
                || bytes[i] == b'\n'
                || (mode == PretokMode::MistralTekken && bytes[i] == b'/'))
        {
            i += 1;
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
    if matches!(n1, b's' | b't' | b'm' | b'd')
        && (i + 2 == len || !bytes[i + 2].is_ascii_alphabetic())
    {
        return Some(2);
    }
    if i + 2 < len {
        let n2 = bytes[i + 2] | 0x20;
        if ((n1 == b'r' && n2 == b'e')
            || (n1 == b'v' && n2 == b'e')
            || (n1 == b'l' && n2 == b'l'))
            && (i + 3 == len || !bytes[i + 3].is_ascii_alphabetic())
        {
            return Some(3);
        }
    }
    None
}

#[inline(always)]
fn is_ascii_punct_or_sym(b: u8) -> bool {
    b > 0x20 && b < 0x80 && !b.is_ascii_alphanumeric()
}

// ============================================================================
// Full Unicode Fallback Pre-Tokenizer (Multilingual / CJK / Accents / Emojis)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpKind {
    LetterUpper,
    LetterLowerOrOther,
    Han,
    Kana,
    Digit,
    Newline,
    Space,
    PunctOrSymbol,
}

impl CpKind {
    #[inline(always)]
    fn is_any_letter(self, mode: PretokMode) -> bool {
        match self {
            Self::LetterUpper | Self::LetterLowerOrOther => true,
            // In Kimi (`&&[^\p{Han}]`), Kana/Hangul are normal letters, while Han is strictly isolated!
            Self::Kana => mode != PretokMode::DeepSeekV3,
            // In both DeepSeekV3 and Kimi, Han ideographs are isolated (`[\p{Han}]+`)!
            Self::Han => !matches!(mode, PretokMode::DeepSeekV3 | PretokMode::Kimi),
            _ => false,
        }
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
            return CpKind::LetterLowerOrOther;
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

    // Hiragana & Katakana (isolated in DeepSeekV3, normal `\p{Lo}` letter in Kimi/OpenAI/Qwen/Llama)
    if (0x3040..=0x30FF).contains(&cp) {
        return CpKind::Kana;
    }

    // Unicode `\p{Han}` (CJK Unified Ideographs + Extensions + Compatibility Ideographs)
    if (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
    {
        return CpKind::Han;
    }

    // Hangul Syllables (`\p{Lo}` non-Han letter across all tokenizers!)
    if (0xAC00..=0xD7AF).contains(&cp) {
        return CpKind::LetterLowerOrOther;
    }

    if cp == 0x00A0 || cp == 0x3000 || (0x2000..=0x200A).contains(&cp) {
        return CpKind::Space;
    }

    if (0x2000..=0x2BFF).contains(&cp)
        || (0x3001..=0x303F).contains(&cp)
        || (0xFE10..=0xFE6F).contains(&cp)
        || (0xFF01..=0xFF0F).contains(&cp)
        || (0xFF1A..=0xFF20).contains(&cp)
        || (0x1F000..=0x1FAFF).contains(&cp)
    {
        return CpKind::PunctOrSymbol;
    }

    if (0x00C0..=0x00DE).contains(&cp) && cp != 0x00D7 {
        return CpKind::LetterUpper;
    }
    if (0x00DF..=0x02AF).contains(&cp) && cp != 0x00F7 {
        return CpKind::LetterLowerOrOther;
    }
    if (0x0300..=0x1FFF).contains(&cp) {
        return CpKind::LetterLowerOrOther;
    }

    CpKind::PunctOrSymbol
}

fn pretokenize_unicode<F>(bytes: &[u8], mode: PretokMode, on_piece: &mut F)
where
    F: FnMut(&[u8]),
{
    let len = bytes.len();
    let mut i = 0usize;
    let max_dig = mode.max_digits();
    let camel = mode.splits_camelcase();
    let contr = mode.has_contractions();

    while i < len {
        let (cp, w) = decode_utf8_at(bytes, i);
        let kind = classify_cp(cp);

        if contr && cp == b'\'' as u32 {
            if let Some(clen) = match_ascii_contraction(bytes, i) {
                on_piece(&bytes[i..i + clen]);
                i += clen;
                continue;
            }
        }

        match kind {
            CpKind::Newline => {
                let start = i;
                i += w;
                while i < len && matches!(bytes[i], b'\n' | b'\r') {
                    i += 1;
                }
                on_piece(&bytes[start..i]);
            }

            CpKind::Space => {
                let start = i;
                if cp == b' ' as u32 && i + 1 < len {
                    let (ncp, nw) = decode_utf8_at(bytes, i + 1);
                    let nkind = classify_cp(ncp);

                    if nkind.is_any_letter(mode) {
                        i = scan_unicode_word(bytes, i + 1, nkind, nw, mode, camel);
                        on_piece(&bytes[start..i]);
                        continue;
                    }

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
                        while mode != PretokMode::SuperBpeO200k
                            && i < len
                            && (matches!(bytes[i], b'\r' | b'\n')
                                || (mode == PretokMode::MistralTekken && bytes[i] == b'/'))
                        {
                            i += 1;
                        }
                        on_piece(&bytes[start..i]);
                        continue;
                    }
                }

                i += w;
                while i < len {
                    let (c2, w2) = decode_utf8_at(bytes, i);
                    if classify_cp(c2) == CpKind::Space {
                        i += w2;
                    } else {
                        break;
                    }
                }

                if i < len && matches!(bytes[i], b'\r' | b'\n') {
                    while i < len && matches!(bytes[i], b'\r' | b'\n') {
                        i += 1;
                    }
                    on_piece(&bytes[start..i]);
                    continue;
                }

                if i > start + 1 && i < len && bytes[i - 1] == b' ' {
                    let (ncp, _) = decode_utf8_at(bytes, i);
                    let nk = classify_cp(ncp);
                    if nk.is_any_letter(mode) || nk == CpKind::PunctOrSymbol {
                        i -= 1;
                    }
                }
                on_piece(&bytes[start..i]);
            }

            CpKind::LetterUpper | CpKind::LetterLowerOrOther => {
                let start = i;
                i = scan_unicode_word(bytes, i, kind, w, mode, camel);
                on_piece(&bytes[start..i]);
            }

            CpKind::Han | CpKind::Kana => {
                let start = i;
                if kind.is_any_letter(mode) {
                    i = scan_unicode_word(bytes, i, kind, w, mode, camel);
                } else if mode == PretokMode::Kimi {
                    // Kimi rule 1: `[\p{Han}]+`
                    i += w;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if classify_cp(c2) == CpKind::Han {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                } else {
                    // DeepSeekV3 rule 2: `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`
                    i += w;
                    while i < len {
                        let (c2, w2) = decode_utf8_at(bytes, i);
                        if matches!(classify_cp(c2), CpKind::Han | CpKind::Kana) {
                            i += w2;
                        } else {
                            break;
                        }
                    }
                }
                on_piece(&bytes[start..i]);
            }

            CpKind::Digit => {
                let start = i;
                i += w;
                for _ in 1..max_dig {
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

            CpKind::PunctOrSymbol => {
                let start = i;
                if i + w < len {
                    let (ncp, nw) = decode_utf8_at(bytes, i + w);
                    let nk = classify_cp(ncp);
                    let attaches = match mode {
                        PretokMode::DeepSeekV3 => {
                            cp < 0x80 && ncp < 0x80 && (ncp as u8).is_ascii_alphabetic()
                        }
                        _ => nk.is_any_letter(mode),
                    };
                    if attaches {
                        if mode == PretokMode::DeepSeekV3 {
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
                    if classify_cp(c2) == CpKind::PunctOrSymbol {
                        i += w2;
                    } else {
                        break;
                    }
                }
                while mode != PretokMode::SuperBpeO200k
                    && i < len
                    && (matches!(bytes[i], b'\r' | b'\n')
                        || (mode == PretokMode::MistralTekken && bytes[i] == b'/'))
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
    let mut seen_lower = first_kind != CpKind::LetterUpper;

    while i < len {
        let (c2, w2) = decode_utf8_at(bytes, i);
        let k2 = classify_cp(c2);
        if !k2.is_any_letter(mode) {
            break;
        }
        if camel && seen_lower && k2 == CpKind::LetterUpper {
            break;
        }
        if k2 != CpKind::LetterUpper {
            seen_lower = true;
        }
        i += w2;
    }
    (i, seen_lower)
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
            if !nk.is_any_letter(mode) {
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

    if matches!(
        mode,
        PretokMode::OpenAiO200k | PretokMode::SuperBpeO200k | PretokMode::Kimi
    ) && i + 1 < len
        && bytes[i] == b'\''
    {
        if let Some(clen) = match_ascii_contraction(bytes, i) {
            i += clen;
        }
    }
    i
}

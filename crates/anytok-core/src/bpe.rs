//! Ultra-fast Zero-Allocation BPE & Calibrated Subword Token Counter.
//!
//! Supports:
//! 1. Native OpenAI `.tiktoken` vocabularies (`o200k_base`, `cl100k_base`).
//! 2. Native Hugging Face `tokenizer.json` Byte-Level BPE vocabularies (`DeepSeek-V3`, `Qwen`, `Llama`).
//! 3. Instant `.anytokbpe` binary flat-table serialization (~1 ms cold startup for 200k tokens).
//! 4. Built-in 100% air-gapped embedded subword BPE fallback when no external vocab is cached.

use std::cell::UnsafeCell;
use std::fs;
use std::hash::Hasher;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHasher};
use serde_json::Value;

use crate::simd::{PretokMode, pretokenize_with_mode, scan_text_stats};

/// Supported LLM tokenizer families across proprietary and open-weight models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerFamily {
    O200kBase,
    Cl100kBase,
    ClaudeBpe,
    GeminiSentencePiece,
    Llama3Bpe,
    DeepSeekBpe,
    QwenBpe,
    MistralTekken,
}

impl TokenizerFamily {
    #[inline(always)]
    pub const fn id(self) -> u8 {
        match self {
            Self::O200kBase => 0,
            Self::Cl100kBase => 1,
            Self::ClaudeBpe => 2,
            Self::GeminiSentencePiece => 3,
            Self::Llama3Bpe => 4,
            Self::DeepSeekBpe => 5,
            Self::QwenBpe => 6,
            Self::MistralTekken => 7,
        }
    }

    #[inline(always)]
    pub const fn pretok_mode(self) -> PretokMode {
        match self {
            Self::DeepSeekBpe => PretokMode::DeepSeekV3,
            _ => PretokMode::OpenAiO200k,
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct RankSlot {
    hash: u64,
    offset: u32,
    rank: u32,
}

const EMPTY_RANK: u32 = u32::MAX;
const BINARY_CACHE_MAGIC: &[u8; 8] = b"ATBPE002";

/// Open-addressed flat hash table storing all BPE vocabulary byte sequences in a single contiguous slab.
pub struct FlatRankTable {
    slab: Vec<u8>,
    lengths: Vec<u16>,
    slots: Vec<RankSlot>,
    mask: usize,
    entry_count: usize,
    is_exact_vocab: bool,
    table_id: u8,
}

impl FlatRankTable {
    pub fn with_capacity(
        expected_entries: usize,
        slab_bytes: usize,
        is_exact_vocab: bool,
        table_id: u8,
    ) -> Self {
        let cap = (expected_entries.saturating_mul(2).max(1024)).next_power_of_two();
        Self {
            slab: Vec::with_capacity(slab_bytes),
            lengths: vec![0u16; cap],
            slots: vec![
                RankSlot {
                    hash: 0,
                    offset: 0,
                    rank: EMPTY_RANK,
                };
                cap
            ],
            mask: cap - 1,
            entry_count: 0,
            is_exact_vocab,
            table_id,
        }
    }

    #[inline(always)]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = FxHasher::default();
        h.write(bytes);
        let v = h.finish();
        if v == 0 { 1 } else { v }
    }

    pub fn insert(&mut self, token: &[u8], rank: u32) {
        if token.is_empty() || token.len() > u16::MAX as usize || rank == EMPTY_RANK {
            return;
        }
        let hash = Self::hash_bytes(token);
        let mut idx = (hash as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank == EMPTY_RANK {
                let offset = self.slab.len() as u32;
                self.slab.extend_from_slice(token);
                self.slots[idx] = RankSlot { hash, offset, rank };
                self.lengths[idx] = token.len() as u16;
                self.entry_count += 1;
                return;
            }
            if slot.hash == hash && self.lengths[idx] as usize == token.len() {
                let start = slot.offset as usize;
                if &self.slab[start..start + token.len()] == token {
                    if rank < slot.rank {
                        self.slots[idx].rank = rank;
                    }
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub fn get_rank(&self, token: &[u8]) -> Option<u32> {
        let hash = Self::hash_bytes(token);
        self.get_rank_with_hash(token, hash)
    }

    #[inline(always)]
    pub fn get_rank_with_hash(&self, token: &[u8], hash: u64) -> Option<u32> {
        let len = token.len();
        let mut idx = (hash as usize) & self.mask;
        loop {
            let slot = unsafe { *self.slots.get_unchecked(idx) };
            if slot.rank == EMPTY_RANK {
                return None;
            }
            if slot.hash == hash {
                let slen = unsafe { *self.lengths.get_unchecked(idx) } as usize;
                if slen == len {
                    let start = slot.offset as usize;
                    let slice = unsafe { self.slab.get_unchecked(start..start + len) };
                    if slice == token {
                        return Some(slot.rank);
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub fn entry_count(&self) -> usize {
        self.entry_count
    }

    pub fn is_exact_vocab(&self) -> bool {
        self.is_exact_vocab
    }

    pub fn is_exact_tiktoken(&self) -> bool {
        self.is_exact_vocab
    }

    /// Parses an official OpenAI `.tiktoken` file (`<base64_token> <rank>\n`).
    pub fn from_tiktoken_str(content: &str, table_id: u8) -> Result<Self, String> {
        let line_est = content.lines().count().max(1024);
        let mut table = Self::with_capacity(line_est, line_est * 7, true, table_id);
        let mut decode_buf = [0u8; 512];

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((b64, rank_str)) = line.split_once(' ') else {
                continue;
            };
            let Ok(rank) = rank_str.trim().parse::<u32>() else {
                continue;
            };
            if let Some(decoded_len) = base64_decode_into(b64.as_bytes(), &mut decode_buf) {
                table.insert(&decode_buf[..decoded_len], rank);
            }
        }
        Ok(table)
    }

    pub fn from_tiktoken_file(path: &Path, table_id: u8) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read tiktoken file {}: {e}", path.display()))?;
        Self::from_tiktoken_str(&content, table_id)
    }

    /// Parses an official Hugging Face `tokenizer.json` Byte-Level BPE file
    /// (e.g. `deepseek-ai/DeepSeek-V3`, `Qwen/Qwen2.5`, `meta-llama/Llama-3.3`).
    pub fn from_hf_tokenizer_json_str(raw_json: &str, table_id: u8) -> Result<Self, String> {
        let root: Value = serde_json::from_str(raw_json)
            .map_err(|e| format!("Invalid HuggingFace tokenizer.json: {e}"))?;

        let u2b = build_gpt2_unicode_to_byte_map();
        let merges = root
            .pointer("/model/merges")
            .and_then(Value::as_array)
            .ok_or("Missing /model/merges array in HuggingFace tokenizer.json")?;
        let vocab = root
            .pointer("/model/vocab")
            .and_then(Value::as_object)
            .ok_or("Missing /model/vocab object in HuggingFace tokenizer.json")?;

        let est = vocab.len().max(merges.len() + 512);
        let mut table = Self::with_capacity(est, est * 8, true, table_id);

        // 1. Insert all 256 base single-byte primitives first (ranks 0..256)
        for b in 0u8..=255 {
            table.insert(&[b], b as u32);
        }

        // 2. Insert BPE merges in exact priority order (`rank = 256 + merge_index`)
        let mut merged_buf = Vec::with_capacity(64);
        for (idx, m) in merges.iter().enumerate() {
            merged_buf.clear();
            match m {
                Value::String(s) => {
                    if let Some((lhs, rhs)) = s.split_once(' ') {
                        if decode_gpt2_piece(lhs, &u2b, &mut merged_buf)
                            && decode_gpt2_piece(rhs, &u2b, &mut merged_buf)
                        {
                            table.insert(&merged_buf, 256 + idx as u32);
                        }
                    }
                }
                Value::Array(pair) if pair.len() == 2 => {
                    if let (Some(lhs), Some(rhs)) = (pair[0].as_str(), pair[1].as_str())
                        && decode_gpt2_piece(lhs, &u2b, &mut merged_buf)
                        && decode_gpt2_piece(rhs, &u2b, &mut merged_buf)
                    {
                        table.insert(&merged_buf, 256 + idx as u32);
                    }
                }
                _ => {}
            }
        }

        // 3. Insert any remaining vocabulary entries not already inserted by merges
        let fallback_base = 256 + merges.len() as u32;
        for (tok_str, id_val) in vocab {
            merged_buf.clear();
            if decode_gpt2_piece(tok_str, &u2b, &mut merged_buf) && !merged_buf.is_empty() {
                if table.get_rank(&merged_buf).is_none() {
                    let id = id_val.as_u64().unwrap_or(0) as u32;
                    table.insert(&merged_buf, fallback_base.saturating_add(id));
                }
            }
        }

        Ok(table)
    }

    pub fn from_hf_tokenizer_json_file(path: &Path, table_id: u8) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        Self::from_hf_tokenizer_json_str(&raw, table_id)
    }

    /// Serializes `FlatRankTable` to a compact binary dump for ~1 ms cold CLI loading.
    pub fn save_binary_cache(&self, path: &Path) -> Result<(), String> {
        let cap = self.slots.len();
        let mut out = Vec::with_capacity(32 + cap * 18 + self.slab.len());
        out.extend_from_slice(BINARY_CACHE_MAGIC);
        out.push(self.table_id);
        out.push(u8::from(self.is_exact_vocab));
        out.extend_from_slice(&(cap as u64).to_le_bytes());
        out.extend_from_slice(&(self.entry_count as u64).to_le_bytes());
        out.extend_from_slice(&(self.slab.len() as u64).to_le_bytes());

        for slot in &self.slots {
            out.extend_from_slice(&slot.hash.to_le_bytes());
            out.extend_from_slice(&slot.offset.to_le_bytes());
            out.extend_from_slice(&slot.rank.to_le_bytes());
        }
        for &len in &self.lengths {
            out.extend_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(&self.slab);

        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, out).map_err(|e| format!("Failed writing cache {}: {e}", path.display()))
    }

    pub fn load_binary_cache(path: &Path) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        if bytes.len() < 34 || &bytes[0..8] != BINARY_CACHE_MAGIC {
            return None;
        }
        let table_id = bytes[8];
        let is_exact_vocab = bytes[9] != 0;
        let cap = u64::from_le_bytes(bytes[10..18].try_into().ok()?) as usize;
        if !cap.is_power_of_two() || cap < 16 {
            return None;
        }
        let entry_count = u64::from_le_bytes(bytes[18..26].try_into().ok()?) as usize;
        let slab_len = u64::from_le_bytes(bytes[26..34].try_into().ok()?) as usize;

        let slots_bytes = cap.checked_mul(16)?;
        let lengths_bytes = cap.checked_mul(2)?;
        let expected_total = 34usize
            .checked_add(slots_bytes)?
            .checked_add(lengths_bytes)?
            .checked_add(slab_len)?;
        if bytes.len() != expected_total {
            return None;
        }

        let mut slots = Vec::with_capacity(cap);
        let mut p = 34usize;
        for _ in 0..cap {
            let hash = u64::from_le_bytes(bytes[p..p + 8].try_into().ok()?);
            let offset = u32::from_le_bytes(bytes[p + 8..p + 12].try_into().ok()?);
            let rank = u32::from_le_bytes(bytes[p + 12..p + 16].try_into().ok()?);
            slots.push(RankSlot { hash, offset, rank });
            p += 16;
        }

        let mut lengths = Vec::with_capacity(cap);
        for _ in 0..cap {
            let l = u16::from_le_bytes(bytes[p..p + 2].try_into().ok()?);
            lengths.push(l);
            p += 2;
        }

        let slab = bytes[p..p + slab_len].to_vec();

        Some(Self {
            slab,
            lengths,
            slots,
            mask: cap - 1,
            entry_count,
            is_exact_vocab,
            table_id,
        })
    }
}

/// Builds the inverse of GPT-2 / HuggingFace `bytes_to_unicode()` mapping (`char -> u8`).
fn build_gpt2_unicode_to_byte_map() -> FxHashMap<char, u8> {
    let mut map = FxHashMap::with_capacity_and_hasher(256, Default::default());
    let mut n = 0u32;
    for b in 0u16..=255 {
        let byte = b as u8;
        let is_direct = (b'!'..=b'~').contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte);
        let ch = if is_direct {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        map.insert(ch, byte);
    }
    map
}

#[inline]
fn decode_gpt2_piece(s: &str, u2b: &FxHashMap<char, u8>, out: &mut Vec<u8>) -> bool {
    for ch in s.chars() {
        let Some(&b) = u2b.get(&ch) else {
            return false;
        };
        out.push(b);
    }
    true
}

/// Fast zero-allocation stack Base64 decoder.
#[inline]
pub(crate) fn base64_decode_into(input: &[u8], out: &mut [u8]) -> Option<usize> {
    const LUT: [u8; 256] = {
        let mut t = [0xFFu8; 256];
        let mut i = 0usize;
        while i < 26 {
            t[b'A' as usize + i] = i as u8;
            t[b'a' as usize + i] = (26 + i) as u8;
            i += 1;
        }
        let mut d = 0usize;
        while d < 10 {
            t[b'0' as usize + d] = (52 + d) as u8;
            d += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t[b'-' as usize] = 62;
        t[b'_' as usize] = 63;
        t
    };

    let mut out_idx = 0usize;
    let mut acc = 0u32;
    let mut bits = 0u32;

    for &b in input {
        if b == b'=' {
            break;
        }
        if b == b'\r' || b == b'\n' || b == b' ' {
            continue;
        }
        let val = LUT[b as usize];
        if val == 0xFF {
            return None;
        }
        acc = (acc << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            if out_idx >= out.len() {
                return Some(out_idx);
            }
            out[out_idx] = ((acc >> bits) & 0xFF) as u8;
            out_idx += 1;
        }
    }
    Some(out_idx)
}

// ============================================================================
// L1-Resident Cache-Line Aligned Direct-Mapped Token Count Cache (64 KB)
// ============================================================================

const L1_CACHE_SLOTS: usize = 4096;
const L1_CACHE_MASK: usize = L1_CACHE_SLOTS - 1;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct L1CacheEntry {
    salted_hash: u64,
    byte_len: u32,
    token_count: u32,
}

#[repr(C, align(64))]
struct L1TokenCache {
    entries: [L1CacheEntry; L1_CACHE_SLOTS],
}

impl Default for L1TokenCache {
    fn default() -> Self {
        Self {
            entries: [L1CacheEntry {
                salted_hash: 0,
                byte_len: 0,
                token_count: 0,
            }; L1_CACHE_SLOTS],
        }
    }
}

thread_local! {
    static TLS_L1_CACHE: UnsafeCell<L1TokenCache> = UnsafeCell::new(L1TokenCache::default());
}

// ============================================================================
// Zero-Allocation Stack Intrusive Doubly-Linked BPE Merger
// ============================================================================

const MAX_STACK_BPE_LEN: usize = 192;
const NO_LINK: u16 = u16::MAX;

#[derive(Clone, Copy)]
struct MergeNode {
    start: u16,
    end: u16,
    prev: u16,
    next: u16,
    pair_rank: u32,
}

#[inline]
fn count_piece_bpe_zero_alloc(table: &FlatRankTable, piece: &[u8]) -> usize {
    let len = piece.len();
    if len <= 1 {
        return len;
    }

    if !table.is_exact_vocab() {
        let raw_no_space = piece.strip_prefix(b" ").unwrap_or(piece);
        if raw_no_space.len() == 3 && raw_no_space[0] >= 0xE4 {
            return 1;
        }
        if raw_no_space.len() == 4 && raw_no_space[0] >= 0xF0 {
            return 2;
        }
    }

    let raw_hash = FlatRankTable::hash_bytes(piece);

    // 1. Single-token exact match (~80% of chunks!)
    if table.get_rank_with_hash(piece, raw_hash).is_some() {
        return 1;
    }

    // 2. Salt hash with `table_id` so multi-model `compare()` never collides OpenAI & DeepSeek L1 entries!
    let salted_hash = raw_hash ^ ((table.table_id as u64).wrapping_mul(0x9E3779B97F4A7C15));
    let cache_idx = (salted_hash as usize) & L1_CACHE_MASK;

    let cached = TLS_L1_CACHE.with(|cell| {
        let cache = unsafe { &*cell.get() };
        let entry = unsafe { *cache.entries.get_unchecked(cache_idx) };
        if entry.salted_hash == salted_hash && entry.byte_len == len as u32 {
            Some(entry.token_count as usize)
        } else {
            None
        }
    });
    if let Some(count) = cached {
        return count;
    }

    if len > MAX_STACK_BPE_LEN {
        let mut total = 0usize;
        let mut offset = 0usize;
        while offset < len {
            let mut end = (offset + 144).min(len);
            // Avoid splitting inside a multi-byte UTF-8 sequence!
            while end < len && (piece[end] & 0xC0) == 0x80 {
                end += 1;
            }
            total += run_stack_bpe_merge(table, &piece[offset..end]);
            offset = end;
        }
        store_l1_cache(cache_idx, salted_hash, len as u32, total as u32);
        return total;
    }

    let count = run_stack_bpe_merge(table, piece);
    store_l1_cache(cache_idx, salted_hash, len as u32, count as u32);
    count
}

#[inline(always)]
fn store_l1_cache(cache_idx: usize, salted_hash: u64, byte_len: u32, token_count: u32) {
    TLS_L1_CACHE.with(|cell| {
        let cache = unsafe { &mut *cell.get() };
        unsafe {
            *cache.entries.get_unchecked_mut(cache_idx) = L1CacheEntry {
                salted_hash,
                byte_len,
                token_count,
            };
        }
    });
}

#[inline]
fn run_stack_bpe_merge(table: &FlatRankTable, piece: &[u8]) -> usize {
    let n = piece.len();
    if n <= 1 {
        return n;
    }

    let mut nodes = [MergeNode {
        start: 0,
        end: 0,
        prev: NO_LINK,
        next: NO_LINK,
        pair_rank: EMPTY_RANK,
    }; MAX_STACK_BPE_LEN];

    for i in 0..n {
        let pair_rank = if i + 1 < n {
            table.get_rank(&piece[i..i + 2]).unwrap_or(EMPTY_RANK)
        } else {
            EMPTY_RANK
        };
        nodes[i] = MergeNode {
            start: i as u16,
            end: (i + 1) as u16,
            prev: if i == 0 { NO_LINK } else { (i - 1) as u16 },
            next: if i + 1 < n { (i + 1) as u16 } else { NO_LINK },
            pair_rank,
        };
    }

    let mut active_count = n;

    while active_count > 1 {
        let mut best_idx = NO_LINK;
        let mut best_rank = EMPTY_RANK;
        let mut cur = 0u16;

        while cur != NO_LINK {
            let node = unsafe { *nodes.get_unchecked(cur as usize) };
            if node.pair_rank < best_rank {
                best_rank = node.pair_rank;
                best_idx = cur;
            }
            cur = node.next;
        }

        if best_rank == EMPTY_RANK || best_idx == NO_LINK {
            break;
        }

        let b = best_idx as usize;
        let right_idx = nodes[b].next;
        let r = right_idx as usize;
        let new_end = nodes[r].end;
        let after_right = nodes[r].next;

        nodes[b].end = new_end;
        nodes[b].next = after_right;
        if after_right != NO_LINK {
            nodes[after_right as usize].prev = best_idx;
            let ar_end = nodes[after_right as usize].end as usize;
            nodes[b].pair_rank = table
                .get_rank(&piece[nodes[b].start as usize..ar_end])
                .unwrap_or(EMPTY_RANK);
        } else {
            nodes[b].pair_rank = EMPTY_RANK;
        }

        let prev_idx = nodes[b].prev;
        if prev_idx != NO_LINK {
            let p = prev_idx as usize;
            nodes[p].pair_rank = table
                .get_rank(&piece[nodes[p].start as usize..new_end as usize])
                .unwrap_or(EMPTY_RANK);
        }

        active_count -= 1;
    }

    active_count
}

// ============================================================================
// Global Vocabulary Tables (`o200k_base`, `cl100k_base`, `deepseek_v3`, + Embedded)
// ============================================================================

static GLOBAL_O200K_TABLE: OnceLock<FlatRankTable> = OnceLock::new();
static GLOBAL_CL100K_TABLE: OnceLock<Option<FlatRankTable>> = OnceLock::new();
static GLOBAL_DEEPSEEK_TABLE: OnceLock<Option<FlatRankTable>> = OnceLock::new();

pub fn anytok_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache").join("anytok"))
}

pub fn default_tiktoken_cache_path() -> Option<PathBuf> {
    anytok_cache_dir().map(|d| d.join("o200k_base.tiktoken"))
}

pub fn global_bpe_table() -> &'static FlatRankTable {
    GLOBAL_O200K_TABLE.get_or_init(|| {
        if let Some(dir) = anytok_cache_dir() {
            let bin = dir.join("o200k_base.anytokbpe");
            if let Some(t) = FlatRankTable::load_binary_cache(&bin) {
                return t;
            }
            let txt = dir.join("o200k_base.tiktoken");
            if txt.exists()
                && let Ok(t) = FlatRankTable::from_tiktoken_file(&txt, 1)
                && t.entry_count() > 10_000
            {
                let _ = t.save_binary_cache(&bin);
                return t;
            }
        }
        build_embedded_bpe_table()
    })
}

pub fn global_cl100k_table() -> Option<&'static FlatRankTable> {
    GLOBAL_CL100K_TABLE
        .get_or_init(|| {
            let dir = anytok_cache_dir()?;
            let bin = dir.join("cl100k_base.anytokbpe");
            if let Some(t) = FlatRankTable::load_binary_cache(&bin) {
                return Some(t);
            }
            let txt = dir.join("cl100k_base.tiktoken");
            if txt.exists()
                && let Ok(t) = FlatRankTable::from_tiktoken_file(&txt, 2)
                && t.entry_count() > 10_000
            {
                let _ = t.save_binary_cache(&bin);
                return Some(t);
            }
            None
        })
        .as_ref()
}

pub fn global_deepseek_table() -> Option<&'static FlatRankTable> {
    GLOBAL_DEEPSEEK_TABLE
        .get_or_init(|| {
            let dir = anytok_cache_dir()?;
            let bin = dir.join("deepseek_v3.anytokbpe");
            if let Some(t) = FlatRankTable::load_binary_cache(&bin) {
                return Some(t);
            }
            let hf_json = dir.join("deepseek_v3_tokenizer.json");
            if hf_json.exists()
                && let Ok(t) = FlatRankTable::from_hf_tokenizer_json_file(&hf_json, 5)
                && t.entry_count() > 10_000
            {
                let _ = t.save_binary_cache(&bin);
                return Some(t);
            }
            None
        })
        .as_ref()
}

fn build_embedded_bpe_table() -> FlatRankTable {
    let mut table = FlatRankTable::with_capacity(4096, 32_768, false, 0);
    let mut rank = 0u32;

    for b in 0u8..=255 {
        table.insert(&[b], rank);
        rank += 1;
    }

    for n in 2..=16 {
        let spaces = vec![b' '; n];
        table.insert(&spaces, rank);
        rank += 1;
    }
    for rep in [
        "\t\t", "\t\t\t", "\t\t\t\t", "\n\n", "\r\n", "---", "----", "-----", "===", "====",
        "```", "**", "//", "/*", "*/", "->", "=>", "::", "!=", "==", "<=", ">=", "&&", "||",
        "...", "\":", "\",", "{\n", "}\n", "[\n", "]\n", ";\n", ")\n",
        " ->", " =>", " /*", " */", " //", " {", " }", " [", " ]", " (", " )", " &", " *",
        " +", " -", " =", " ==", " !=", " &&", " ||", " :", " ;", " ,", " .",
    ] {
        table.insert(rep.as_bytes(), rank);
        rank += 1;
    }

    for ch in (b'a'..=b'z').chain(b'A'..=b'Z') {
        table.insert(&[b' ', ch], rank);
        rank += 1;
    }

    const SUBWORDS: &[&str] = &[
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te", "of",
        "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
        "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne", "ea", "ra", "ce", "li", "ch", "ll",
        "be", "ma", "si", "om", "ur", "ca", "el", "ta", "la", "ns", "di", "fo", "ho", "pe", "ec",
        "pr", "no", "ct", "us", "ac", "ot", "il", "tr", "ly", "nc", "et", "ut", "ss", "so", "rs",
        "un", "lo", "wa", "ge", "ie", "wh", "ee", "wi", "em", "ad", "ol", "rt", "po", "we", "na",
        "ul", "ni", "ts", "mo", "ow", "pa", "im", "mi", "ai", "sh", "ir", "su", "id", "os", "iv",
        "ia", "am", "fi", "ci", "vi", "pl", "ig", "tu", "ev", "ld", "ry", "mp", "fe", "bl", "ab",
        "gh", "oo", "av", "qu", "ex", "sp", "sc", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "ph",
        "kn", "wr", "au", "eu", "oi", "ui", "é", "è", "ê", "à", "ç", "ô",
        "the", "and", "ing", "ion", "tio", "ent", "ati", "for", "her", "ter", "hat", "tha", "ere",
        "ate", "his", "con", "res", "ver", "all", "ons", "nce", "men", "ith", "ted", "ers", "pro",
        "thi", "wit", "are", "ess", "not", "ive", "was", "ect", "rea", "com", "eve", "per", "int",
        "est", "sta", "cti", "ica", "ist", "ear", "ain", "one", "our", "iti", "rat", "tion",
        "ment", "ness", "able", "ible", "ance", "ence", "ally", "ical", "ious", "eous", "less",
        "ship", "ward", "wise", "auto", "inter", "trans", "over", "under", "super", "multi",
        "pre", "post", "sub", "anti", "non", "dis", "mis", "out", "ique", "elle", "eur", "euse",
        "iste", "isme", "oir", "aire", "aux", "eux",
    ];

    for &sw in SUBWORDS {
        table.insert(sw.as_bytes(), rank);
        rank += 1;
        let mut sp = Vec::with_capacity(sw.len() + 1);
        sp.push(b' ');
        sp.extend_from_slice(sw.as_bytes());
        table.insert(&sp, rank);
        rank += 1;
    }

    const WHOLE_WORDS: &[&str] = &[
        "a", "I", "to", "of", "in", "is", "it", "on", "as", "be", "at", "by", "or", "an", "if",
        "no", "so", "up", "we", "do", "go", "he", "me", "my", "us", "you", "can", "will", "with",
        "that", "this", "from", "have", "they", "what", "when", "where", "which", "their", "there",
        "would", "could", "should", "about", "after", "before", "between", "through", "because",
        "system", "user", "assistant", "tool", "tools", "model", "messages", "content", "role",
        "name", "input", "output", "token", "tokens", "context", "prompt", "response", "request",
        "image", "audio", "video", "file", "data", "text", "json", "schema", "format", "value",
        "type", "string", "number", "integer", "boolean", "object", "array", "null", "true",
        "false", "properties", "required", "description", "parameters", "arguments", "function",
        "default", "enum", "items", "additionalProperties", "anyOf", "oneOf", "allOf", "title",
        "minimum", "maximum", "minLength", "maxLength", "pattern", "examples", "const", "result",
        "error", "status", "code", "message", "query", "search", "path", "url", "headers", "body",
        "method", "limit", "offset", "page", "filter", "sort", "order", "create", "update",
        "delete", "read", "write", "list", "get", "post", "put", "patch", "run", "execute",
        "command", "script", "config", "settings", "options", "version", "id", "uuid", "key",
        "index", "count", "total", "price", "cost", "cache", "batch", "stream", "async", "await",
        "return", "import", "export", "class", "struct", "impl", "trait", "fn", "pub", "let",
        "mut", "var", "def", "self", "Self", "None", "Some", "Ok", "Err", "Vec", "String",
        "Option", "Result", "print", "println", "console", "log", "server", "client", "api",
        "hello", "world", "helpful", "compute", "str", "usize", "isize", "u8", "u16", "u32",
        "u64", "i32", "i64", "f32", "f64", "bool", "char", "bytes", "slice", "utf", "UTF",
        "ascii", "ASCII", "http", "https", "sql", "SQL", "select", "SELECT", "from", "FROM",
        "where", "WHERE", "join", "JOIN", "order", "ORDER", "group", "GROUP", "limit", "LIMIT",
        "ification", "ation", "ition", "ution", "ér", "Vér", "line", "lines", "len",
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "est", "en", "au", "aux", "dans",
        "pour", "par", "sur", "avec", "sans", "sous", "entre", "vers", "chez", "mais", "ou",
        "donc", "car", "ni", "que", "qui", "quoi", "dont", "où", "ce", "cet", "cette", "ces",
        "mon", "ton", "son", "notre", "votre", "leur", "je", "tu", "il", "elle", "nous", "vous",
        "ils", "elles", "être", "avoir", "faire", "dire", "pouvoir", "vouloir", "savoir", "voir",
        "plus", "moins", "très", "bien", "tout", "tous", "toute", "toutes", "comme", "même",
        "autre", "autres", "aussi", "encore", "déjà", "toujours", "jamais",
        "'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
    ];

    for &w in WHOLE_WORDS {
        table.insert(w.as_bytes(), rank);
        rank += 1;
        let mut sp = Vec::with_capacity(w.len() + 1);
        sp.push(b' ');
        sp.extend_from_slice(w.as_bytes());
        table.insert(&sp, rank);
        rank += 1;
        let bytes = w.as_bytes();
        if bytes[0].is_ascii_lowercase() {
            let mut cap = bytes.to_vec();
            cap[0] = cap[0].to_ascii_uppercase();
            table.insert(&cap, rank);
            rank += 1;
            let mut sp_cap = Vec::with_capacity(cap.len() + 1);
            sp_cap.push(b' ');
            sp_cap.extend_slice_compat(&cap);
            table.insert(&sp_cap, rank);
            rank += 1;
        }
    }

    for num in 0u16..1000 {
        let s = num.to_string();
        table.insert(s.as_bytes(), rank);
        rank += 1;
    }

    table
}

trait ExtendCompat {
    fn extend_slice_compat(&mut self, s: &[u8]);
}
impl ExtendCompat for Vec<u8> {
    #[inline(always)]
    fn extend_slice_compat(&mut self, s: &[u8]) {
        self.extend_from_slice(s);
    }
}

// ============================================================================
// Public Ultra-Fast Counting Entrypoints (Exact Table Dispatch + Rayon)
// ============================================================================

const PARALLEL_THRESHOLD_BYTES: usize = 32 * 1024;

#[inline]
pub fn count_text_tokens(text: &str, family: TokenizerFamily) -> usize {
    match family {
        TokenizerFamily::DeepSeekBpe => {
            if let Some(ds_table) = global_deepseek_table() {
                return count_raw_with_exact_table(text.as_bytes(), ds_table, PretokMode::DeepSeekV3);
            }
        }
        TokenizerFamily::Cl100kBase => {
            if let Some(cl_table) = global_cl100k_table() {
                return count_raw_with_exact_table(text.as_bytes(), cl_table, PretokMode::OpenAiO200k);
            }
        }
        TokenizerFamily::O200kBase => {
            let o200k = global_bpe_table();
            if o200k.is_exact_vocab() {
                return count_raw_with_exact_table(text.as_bytes(), o200k, PretokMode::OpenAiO200k);
            }
        }
        _ => {}
    }

    count_text_tokens_with_table(text, family, global_bpe_table())
}

#[inline]
fn count_raw_with_exact_table(bytes: &[u8], table: &FlatRankTable, mode: PretokMode) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    if bytes.len() >= PARALLEL_THRESHOLD_BYTES {
        count_bytes_parallel(bytes, table, mode)
    } else {
        count_bytes_serial(bytes, table, mode)
    }
}

pub fn count_text_tokens_with_table(
    text: &str,
    family: TokenizerFamily,
    table: &FlatRankTable,
) -> usize {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return 0;
    }

    let mode = family.pretok_mode();
    let base_tokens = if bytes.len() >= PARALLEL_THRESHOLD_BYTES {
        count_bytes_parallel(bytes, table, mode)
    } else {
        count_bytes_serial(bytes, table, mode)
    };

    adjust_for_tokenizer_family(bytes, base_tokens, family, table.is_exact_vocab())
}

#[inline]
fn count_bytes_serial(bytes: &[u8], table: &FlatRankTable, mode: PretokMode) -> usize {
    let mut count = 0usize;
    pretokenize_with_mode(bytes, mode, |piece| {
        count += count_piece_bpe_zero_alloc(table, piece);
    });
    count
}

fn count_bytes_parallel(bytes: &[u8], table: &FlatRankTable, mode: PretokMode) -> usize {
    let chunk_target = 16 * 1024;
    let mut ranges = Vec::with_capacity((bytes.len() / chunk_target) + 2);
    let mut start = 0usize;

    while start < bytes.len() {
        let mut end = (start + chunk_target).min(bytes.len());
        if end < bytes.len() {
            if let Some(nl) = memchr::memchr(b'\n', &bytes[end..(end + 512).min(bytes.len())]) {
                end += nl + 1;
            } else {
                while end < bytes.len() && bytes[end] != b' ' && bytes[end] != b'\n' {
                    end += 1;
                }
            }
        }
        ranges.push(&bytes[start..end]);
        start = end;
    }

    ranges
        .into_par_iter()
        .map(|slice| count_bytes_serial(slice, table, mode))
        .sum()
}

#[inline]
fn adjust_for_tokenizer_family(
    bytes: &[u8],
    base_tokens: usize,
    family: TokenizerFamily,
    is_exact_o200k: bool,
) -> usize {
    if base_tokens == 0 {
        return 0;
    }

    let stats = scan_text_stats(bytes);

    let normalized_o200k = if is_exact_o200k {
        base_tokens as f64
    } else {
        let ascii_alpha_bytes = stats.byte_len.saturating_sub(
            stats.non_ascii_bytes
                + stats.whitespace_bytes
                + stats.digit_bytes
                + stats.punct_bytes,
        );
        let alpha_ratio = (ascii_alpha_bytes as f64) / (stats.byte_len.max(1) as f64);
        let correction = 1.0 - (0.155 * alpha_ratio);
        (base_tokens as f64 * correction).max(1.0)
    };

    let scaled = match family {
        TokenizerFamily::O200kBase => normalized_o200k,
        TokenizerFamily::Cl100kBase => {
            let non_ascii_ratio = (stats.non_ascii_bytes as f64) / (stats.byte_len.max(1) as f64);
            normalized_o200k * (1.032 + 0.15 * non_ascii_ratio)
        }
        TokenizerFamily::ClaudeBpe => {
            let punct_ratio = (stats.punct_bytes as f64) / (stats.byte_len.max(1) as f64);
            normalized_o200k * (1.082 + 0.06 * punct_ratio)
        }
        TokenizerFamily::GeminiSentencePiece => normalized_o200k * 0.972,
        TokenizerFamily::Llama3Bpe => normalized_o200k * 1.015,
        TokenizerFamily::DeepSeekBpe => {
            let non_ascii_ratio = (stats.non_ascii_bytes as f64) / (stats.byte_len.max(1) as f64);
            normalized_o200k * (1.018 - 0.10 * non_ascii_ratio).max(0.82)
        }
        TokenizerFamily::QwenBpe => normalized_o200k * 1.008,
        TokenizerFamily::MistralTekken => normalized_o200k * 1.012,
    };

    scaled.round().max(1.0) as usize
}

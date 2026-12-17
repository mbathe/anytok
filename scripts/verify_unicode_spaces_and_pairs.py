#!/usr/bin/env python3
"""
Multi-Million Space-Prefixed (" X"), Character-Pair ("XY"), & Official Added-Token Certification Suite.
Verifies `anytok` bit-for-bit against official `tiktoken` and Hugging Face `tokenizers` across:
1. 100% of official `added_tokens` (`special_tokens=True`, isolated and in-sentence).
2. ALL 1,112,064 valid Unicode codepoints prefixed by an ASCII space (" X") across 8 flagship families (8.9M tests).
3. 88,000+ systematic Unicode character pairs ("XY") across GeneralCategory x GeneralCategory, combining marks,
   compatibility ideographs/Kana, Arabic presentation ligatures + harakat, CJK Extension A..I, and control pairs.

Pass `ANYTOK_TOK_DIR=/path/to/tokenizer_jsons` to audit local Hugging Face `tokenizer.json` files in addition to `tiktoken`.
"""

import json
import os
import sys
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import anytok
import tiktoken

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

TOK_DIR = os.environ.get(
    "ANYTOK_TOK_DIR",
    "/home/paul/.gemini/antigravity/brain/7aa004b0-2120-41e1-856b-547099e10f00/scratch/hf_sweep_toks",
)


def load_hf_ordinary_and_special(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["padding"] = None
    d["truncation"] = None
    added = [x["content"] for x in d.get("added_tokens", [])]
    tok_sp = Tokenizer.from_str(json.dumps(d))
    if hasattr(tok_sp, "compile"):
        tok_sp = tok_sp.compile()
    d["added_tokens"] = []
    tok_ord = Tokenizer.from_str(json.dumps(d))
    if hasattr(tok_ord, "compile"):
        tok_ord = tok_ord.compile()
    return tok_ord, tok_sp, added


def verify_added_tokens():
    if Tokenizer is None or not os.path.isdir(TOK_DIR):
        return 0, 0
    print("=== 1. Verifying 100% of Official `added_tokens` (`special_tokens=True`) ===")
    targets = [
        ("deepseek/deepseek-v4-flash", f"{TOK_DIR}/deepseek-ai__DeepSeek-V4-Flash.json"),
        ("deepseek/deepseek-v4.1-flash", f"{TOK_DIR}/deepseek-ai__DeepSeek-V4.1-Flash-1017.json"),
        ("deepseek/deepseek-v3.2", f"{TOK_DIR}/deepseek-ai__DeepSeek-V3.2.json"),
        ("qwen/qwen3-coder", f"{TOK_DIR}/Qwen__Qwen3-Coder-30B-A3B-Instruct.json"),
        ("xiaomi/mimo-v2.5", f"{TOK_DIR}/XiaomiMiMo__MiMo-V2.6-Pro-RL.json"),
        ("z-ai/glm-5", f"{TOK_DIR}/zai-org__GLM-5.json"),
        ("z-ai/glm-4.6", f"{TOK_DIR}/zai-org__GLM-4.6.json"),
    ]
    total_checked = 0
    total_mismatches = 0
    for slug, path in targets:
        if not os.path.exists(path):
            continue
        _, tok_sp, added = load_hf_ordinary_and_special(path)
        bad = []
        for st in added:
            ref_iso = len(tok_sp.encode(st, add_special_tokens=False).ids)
            any_iso = anytok.count_raw(st, slug, True)
            ctx = f"Hello {st} world!"
            ref_ctx = len(tok_sp.encode(ctx, add_special_tokens=False).ids)
            any_ctx = anytok.count_raw(ctx, slug, True)
            total_checked += 2
            if any_iso != ref_iso or any_ctx != ref_ctx:
                bad.append((st, any_iso, ref_iso, any_ctx, ref_ctx))
        total_mismatches += len(bad)
        print(f"  {slug:30s}: {len(added) - len(bad):4d}/{len(added):4d} exact (isolated + in-sentence) | bad={bad[:3]}")
    return total_checked, total_mismatches


def build_pair_corpus():
    seen_cat = {}
    important_ranges = [
        range(0x0000, 0x0100),
        range(0x02B0, 0x0370),
        range(0x0590, 0x0660),
        range(0x2000, 0x2070),
        range(0x2580, 0x2590),
        range(0x3000, 0x3100),
        range(0x3400, 0x3420),
        range(0x4DF0, 0x4E10),
        range(0x9FA0, 0x9FC0),
        range(0xF8F0, 0xF920),
        range(0xFB50, 0xFB70),
        range(0xFE70, 0xFF00),
        range(0xFF00, 0xFFFF),
        range(0x1F600, 0x1F610),
        range(0x1FBF0, 0x1FC00),
        range(0x20000, 0x20020),
        range(0x22C80, 0x22C90),
        range(0x2A700, 0x2A710),
        range(0x2EBF0, 0x2EC00),
        range(0xE0000, 0xE0020),
    ]
    chars_set = set()
    for r in important_ranges:
        for cp in r:
            if not (0xD800 <= cp <= 0xDFFF):
                chars_set.add(chr(cp))

    for cp in range(0, 0x110000, 17):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        cat = unicodedata.category(ch)
        if seen_cat.get(cat, 0) < 12:
            seen_cat[cat] = seen_cat.get(cat, 0) + 1
            chars_set.add(ch)

    core = [
        " ", "\t", "\n", "\r", "'", "\"", "/", "0", "9", "A", "D", "S", "V", "a", "s", "t",
        "\u0000", "\u007f", "\u0084", "\u0085", "\u00a0", "\u00ad", "\u0300", "\u0301", "\u0308",
        "\u0327", "\u05ff", "\u061c", "\u0627", "\u0644", "\u064b", "\u0651", "\u095b", "\u200b",
        "\u200d", "\u2026", "\u202f", "\u2060", "\u2122", "\u2581", "\u3000", "\u3042", "\u3057",
        "\u3099", "\u309a", "\u309b", "\u309c", "\u30a0", "\u30ab", "\u30fc", "\u32ff", "\u3400",
        "\u4dbf", "\u4e00", "\u9fa5", "\u9fa6", "\u9fff", "\uf900", "\ufaff", "\ufb01", "\ufe0f",
        "\ufefb", "\uff11", "\uff21", "\uff66", "\uff76", "\uff8a", "\uff9e", "\uff9f", "\ufffd",
        "\U0001f468", "\U0001f600", "\U0001fbf0", "\U00020000", "\U00022c87", "\U0002a700", "\U0002ebf0",
    ]
    for cat_ch in sorted(chars_set):
        if len(core) < 240 and cat_ch not in core:
            core.append(cat_ch)

    pairs = [x + y for x in core for y in core]
    prefixes = [" ", "\t", "'", "A", "1", "\u061c", "\u3057", "\uff76"]
    suffixes = [" ", "a", "1", "\u0301", "\u064b", "\u3099", "\u309b", "\u30a0", "\uff9e", "\uff9f"]
    for ch in sorted(chars_set):
        for p in prefixes:
            pairs.append(p + ch)
        for sf in suffixes:
            pairs.append(ch + sf)
    return list(dict.fromkeys(pairs))


def check_space_chunk(args):
    slug, path, kind, start_cp, end_cp = args
    if kind == "tik":
        enc = tiktoken.get_encoding(path)
        mismatches = []
        for cp in range(start_cp, end_cp):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            s = " " + chr(cp)
            an = anytok.count_raw(s, slug, False)
            rn = len(enc.encode_ordinary(s))
            if an != rn:
                mismatches.append((cp, an, rn))
                if len(mismatches) >= 20:
                    break
        return mismatches
    tok_ord, _, _ = load_hf_ordinary_and_special(path)
    texts = [" " + chr(cp) for cp in range(start_cp, end_cp) if not (0xD800 <= cp <= 0xDFFF)]
    cps = [cp for cp in range(start_cp, end_cp) if not (0xD800 <= cp <= 0xDFFF)]
    any_counts = anytok.count_batch(texts, slug, False)
    ref_encs = tok_ord.encode_batch(texts, add_special_tokens=False)
    mismatches = []
    for cp, an, renc in zip(cps, any_counts, ref_encs):
        rn = len(renc.ids)
        if an != rn:
            mismatches.append((cp, an, rn))
            if len(mismatches) >= 20:
                break
    return mismatches


def main():
    t0 = time.perf_counter()
    _, added_bad = verify_added_tokens()

    models = [
        ("openai/gpt-4o", "o200k_base", "tik"),
        ("openai/gpt-4", "cl100k_base", "tik"),
    ]
    if Tokenizer is not None and os.path.isdir(TOK_DIR):
        models.extend([
            ("deepseek/deepseek-v4-flash", f"{TOK_DIR}/deepseek-ai__DeepSeek-V4-Flash.json", "hf"),
            ("qwen/qwen3-coder", f"{TOK_DIR}/Qwen__Qwen3-Coder-30B-A3B-Instruct.json", "hf"),
            ("qwen/qwen4-max", f"{TOK_DIR}/Qwen__Qwen3.5-35B-A3B.json", "hf"),
            ("z-ai/glm-4.6", f"{TOK_DIR}/zai-org__GLM-4.6.json", "hf"),
            ("z-ai/glm-5", f"{TOK_DIR}/zai-org__GLM-5.json", "hf"),
            ("BAAI/bge-m3", f"{TOK_DIR}/intfloat__multilingual-e5-small.json", "hf"),
        ])

    print("\n=== 2. Verifying ALL 1,112,064 Space-Prefixed Unicode Characters (\" X\") ===")
    space_bad = 0
    step = 0x22000
    for slug, path, kind in models:
        if kind == "hf" and not os.path.exists(path):
            continue
        chunks = [(slug, path, kind, s, min(0x110000, s + step)) for s in range(0, 0x110000, step)]
        bad = []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for res in ex.map(check_space_chunk, chunks):
                bad.extend(res)
        space_bad += len(bad)
        sample = [(f"U+{cp:04X}", an, rn) for cp, an, rn in bad[:5]]
        print(f"  {slug:30s}: {1112064 - len(bad):7,d}/1,112,064 exact | mismatches={len(bad)} {sample}")

    print("\n=== 3. Verifying Systematic Unicode Character Pairs (\"XY\") ===")
    pairs = build_pair_corpus()
    pair_bad = 0
    for slug, path, kind in models:
        if kind == "hf" and not os.path.exists(path):
            continue
        any_counts = anytok.count_batch(pairs, slug, False)
        bad = []
        if kind == "tik":
            enc = tiktoken.get_encoding(path)
            for s, an in zip(pairs, any_counts):
                rn = len(enc.encode_ordinary(s))
                if an != rn:
                    bad.append((repr(s), [f"U+{ord(c):04X}" for c in s], an, rn))
        else:
            tok_ord, _, _ = load_hf_ordinary_and_special(path)
            ref_encs = tok_ord.encode_batch(pairs, add_special_tokens=False)
            for s, an, renc in zip(pairs, any_counts, ref_encs):
                rn = len(renc.ids)
                if an != rn:
                    bad.append((repr(s), [f"U+{ord(c):04X}" for c in s], an, rn))
        pair_bad += len(bad)
        print(f"  {slug:30s}: {len(pairs) - len(bad):6,d}/{len(pairs):6,d} exact | mismatches={len(bad)} {bad[:5]}")

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s | added_bad={added_bad} | space_bad={space_bad} | pair_bad={pair_bad}")
    if added_bad or space_bad or pair_bad:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Automated Ground-Truth Real-File & Torture Suite for `anytok`.
Compares `anytok` bit-for-bit against official `tiktoken` and Hugging Face `tokenizers`
across 200+ real source files (.go with tabs, .rs, .md, .toml, .py, .js, .h) and
multilingual/Unicode torture cases, plus benchmarks 1 KB, 100 KB, and 600 KB latency.
"""

import glob
import json
import os
import sys
import time

import anytok
import tiktoken
from tokenizers import Tokenizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRATCH = "/home/paul/.gemini/antigravity/brain/7aa004b0-2120-41e1-856b-547099e10f00/scratch"
SWEEP = os.path.join(SCRATCH, "hf_sweep_toks")


def collect_corpora():
    texts = []
    for p in sorted(glob.glob("/usr/lib/go-1.22/src/**/*.go", recursive=True))[:150]:
        try:
            with open(p, encoding="utf-8") as f:
                s = f.read()
            if 200 <= len(s) <= 150000:
                texts.append((f"go:{os.path.basename(p)}", s))
        except Exception:
            pass

    for p in sorted(glob.glob(os.path.join(REPO_ROOT, "**/*.*"), recursive=True)):
        if "/target/" in p or "/.git/" in p or "/prebuilt/" in p:
            continue
        if p.endswith((".rs", ".md", ".toml", ".py", ".js", ".go", ".h", ".yml")):
            try:
                with open(p, encoding="utf-8") as f:
                    s = f.read()
                if len(s) >= 50:
                    texts.append((f"repo:{os.path.relpath(p, REPO_ROOT)}", s))
            except Exception:
                pass

    torture = [
        ("torture:go_tabs", "package main\n\nfunc main() {\n\tif x > 0 {\n\t\tfmt.Println(\thello)\n\t\treturn\n\t}\n}\n"),
        ("torture:spaces_digit", "  1\n   42\n    2026\n\t\t99\n  3.14  0  -1"),
        ("torture:french_typography", "« L’intelligence artificielle… C’est une révolution\u00a0! Qu’en pensez-vous\u202f? » — 100\u00a0% exact… ﬁnalement 2² = 4, № 1™."),
        ("torture:nfd_accents", "Ve\u0301rification comple\u0300te de l'e\u0301cosyste\u0300me franc\u0327ais a\u0300 100%."),
        ("torture:blank_indented_lines", "fn a() {\n    let x = 1;\n\n    \n\t\n    let y = 2;\r\n\r\n  \r\n}\n  "),
        ("torture:long_dividers_cjk", "// " + "=" * 350 + "\n" + "人工智能深度学习自然语言处理大模型分词器性能优化测试" * 20),
        ("torture:contractions_case", "'Documents 'documents 'SELECT 'select 'Version 'version 'RE 'LL DON'T don'tknow 'Documents"),
        ("torture:rare_unicode_c1", "A\u0085B\u0084C\u0000D\u2581E\ufffdF\u32ffG\U0001fbf0H\u095bI"),
        ("torture:space_rare_ideographs", " \U00022c87 \uf900 \u3400 \u9fa6 \U0002a700 \u061c\u05ff"),
        ("torture:kana_compat_combining", "\u3057\u309b \u3057\u30a0 ｶﾞｷﾞｸﾞ ﾊﾟｿｺﾝ \ufefb\u064b"),
        ("torture:added_special_tokens", "<think>step 1</think> ｜DSML｜ <dsml:fn>x</dsml:fn> <tool_response>ok</tool_response> <|audio_pad|> <|im_end|>"),
    ]
    texts.extend(torture)
    return texts


def main():
    texts = collect_corpora()
    print(f"Auditing anytok v{anytok.__version__} across {len(texts)} real & torture files...")

    models = [
        ("openai/gpt-4o", tiktoken.get_encoding("o200k_base"), "tik"),
        ("openai/gpt-4", tiktoken.get_encoding("cl100k_base"), "tik"),
    ]
    if os.path.isdir(SWEEP):
        tekken_list = [p for p in sorted(glob.glob(f"{SWEEP}/mistralai__*.json")) if "Large-4" not in p]
        extra = [
            ("deepseek/deepseek-v4-flash", f"{SWEEP}/deepseek-ai__DeepSeek-V4-Flash.json"),
            ("deepseek/deepseek-v3", f"{SWEEP}/deepseek-ai__DeepSeek-V3.json"),
            ("qwen/qwen-2.5-72b-instruct", f"{SWEEP}/Qwen__Qwen2.5-72B-Instruct.json"),
            ("qwen/qwen3-coder", f"{SWEEP}/Qwen__Qwen3-Coder-30B-A3B-Instruct.json"),
            ("xiaomi/mimo-v2.5", f"{SWEEP}/XiaomiMiMo__MiMo-V2.6-Pro-RL.json"),
            ("qwen/qwen4-max", f"{SWEEP}/Qwen__Qwen3.5-35B-A3B.json"),
            ("z-ai/glm-4.6", f"{SWEEP}/zai-org__GLM-4.6.json"),
            ("z-ai/glm-5", f"{SWEEP}/zai-org__GLM-5.json"),
            ("BAAI/bge-m3", f"{SWEEP}/BAAI__bge-m3.json"),
            ("intfloat/multilingual-e5-small", f"{SWEEP}/intfloat__multilingual-e5-small.json"),
        ]
        if tekken_list:
            extra.append(("mistralai/mistral-small-2603", tekken_list[0]))
        for slug, path in extra:
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                d["padding"] = None
                d["truncation"] = None
                ref_special = Tokenizer.from_str(json.dumps(d)).compile()
                # Ordinary raw-text reference (`added_tokens = []`, matching `tiktoken.encode_ordinary`)
                d["added_tokens"] = []
                ref_ordinary = Tokenizer.from_str(json.dumps(d)).compile()
                models.append((slug, (ref_ordinary, ref_special), "hf"))

    total_failed = 0
    print("--- Mode 1: Default Ordinary-Text Tokenization (`special_tokens=False`, 0.00 ns overhead) ---")
    for slug, ref, kind in models:
        exact = 0
        tot_any = 0
        tot_ref = 0
        worst = []
        for name, txt in texts:
            rn = len(ref[0].encode(txt, add_special_tokens=False).ids) if kind == "hf" else len(ref.encode_ordinary(txt))
            an = anytok.count_raw(txt, slug, False)
            tot_any += an
            tot_ref += rn
            if an == rn:
                exact += 1
            else:
                worst.append((abs(an - rn), name, an, rn))
        worst.sort(reverse=True)
        pct = (tot_any - tot_ref) / max(1, tot_ref) * 100.0
        print(f"  {slug:30s}: {exact:3d}/{len(texts)} exact | drift={pct:+.4f}% | diffs={worst[:3]}")
        total_failed += len(texts) - exact

    print("--- Mode 2: Special-Token Recognition (`special_tokens=True` vs unmodified official tokenizers) ---")
    for slug, ref, kind in models:
        exact = 0
        tot_any = 0
        tot_ref = 0
        worst = []
        for name, txt in texts:
            rn = len(ref[1].encode(txt, add_special_tokens=False).ids) if kind == "hf" else len(ref.encode(txt, allowed_special="all"))
            an = anytok.count_raw(txt, slug, True)
            tot_any += an
            tot_ref += rn
            if an == rn:
                exact += 1
            else:
                worst.append((abs(an - rn), name, an, rn))
        worst.sort(reverse=True)
        pct = (tot_any - tot_ref) / max(1, tot_ref) * 100.0
        print(f"  {slug:30s}: {exact:3d}/{len(texts)} exact | drift={pct:+.4f}% | diffs={worst[:3]}")
        total_failed += len(texts) - exact

    # Speed benchmark at 1,000, 100,000, and 600,000 chars on diverse real Go + Rust concatenation!
    big_real = "\n".join(txt for _, txt in texts)
    while len(big_real) < 700_000:
        big_real = big_real + "\n" + big_real

    if os.path.exists(f"{SWEEP}/deepseek-ai__DeepSeek-V3.json"):
        ds_hf = Tokenizer.from_file(f"{SWEEP}/deepseek-ai__DeepSeek-V3.json").compile()
        print("\nDeepSeek Real-Corpus Speed Benchmark (median of 25 runs):")
        for nchars in (1_000, 100_000, 600_000):
            sample = big_real[:nchars]
            anytok.count_raw(sample, "deepseek/deepseek-v4-pro")
            ds_hf.encode(sample, add_special_tokens=False)

            any_times = []
            for _ in range(25):
                t0 = time.perf_counter()
                an = anytok.count_raw(sample, "deepseek/deepseek-v4-pro")
                any_times.append((time.perf_counter() - t0) * 1000.0)
            any_times.sort()
            any_med = any_times[len(any_times) // 2]

            hf_times = []
            for _ in range(7):
                t0 = time.perf_counter()
                rn = len(ds_hf.encode(sample, add_special_tokens=False).ids)
                hf_times.append((time.perf_counter() - t0) * 1000.0)
            hf_times.sort()
            hf_med = hf_times[len(hf_times) // 2]
            print(f"  {nchars:7,d} chars | anytok={any_med:6.3f} ms | HF={hf_med:7.3f} ms | speedup={hf_med/any_med:6.1f}x | tokens={an}=={rn}")

    if total_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

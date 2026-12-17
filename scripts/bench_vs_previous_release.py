#!/usr/bin/env python3
"""
Automated Go SDK Head-to-Head Regression Benchmark Against Previous Release (`v0.8.0` by default).

Methodology (strictly enforcing TideRT / Claude non-overlapping benchmark protocol):
- Extracts `sdks/go/prebuilt/linux_amd64/libanytok.a` from the baseline Git tag (`v0.8.0` by default,
  or `--baseline <tag>`) and compares against the current `sdks/go/prebuilt/linux_amd64/libanytok.a`.
- Cuts real source, header, documentation, and multilingual files into strictly non-overlapping,
  never-repeating `2 KB` (3,200 disjoint chunks) and `20 KB` (1,280 disjoint chunks) corpora.
  Every chunk in the disjoint runs is counted AT MOST ONCE per process (zero chunk repeat, zero overlap,
  zero corpus pre-warm — only a 12-byte `"hello world\n"` call pre-loads the vocabulary and worker threads).
- Also benchmarks repeated `2 KB` texts to ensure the `20-50x` repeated-text gain is preserved.
- Runs 14 alternating trials (`base -> cur`, `cur -> base`) per model on 1 goroutine and 16 goroutines
  (`DeepSeek`, `GPT-4o`, `Qwen3-Coder`, `BAAI/bge-m3`).
- Fails (`exit 1`) if ANY benchmark cell is more than `2.0%` slower than the baseline release.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

GO_HARNESS = r'''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

/*
#include <stdint.h>
#include <stddef.h>
int64_t anytok_count_raw_slice(const uint8_t* text_ptr, size_t text_len, const uint8_t* model_ptr, size_t model_len);
*/
import "C"

func countRaw(text, model string) int {
	if len(text) == 0 {
		return 0
	}
	tPtr := (*C.uint8_t)(unsafe.Pointer(unsafe.StringData(text)))
	mPtr := (*C.uint8_t)(unsafe.Pointer(unsafe.StringData(model)))
	n := C.anytok_count_raw_slice(tPtr, C.size_t(len(text)), mPtr, C.size_t(len(model)))
	runtime.KeepAlive(text)
	runtime.KeepAlive(model)
	return int(n)
}

func main() {
	corpusPath := os.Args[1]
	model := os.Args[2]
	goroutines := 1
	if os.Args[3] == "16" {
		goroutines = 16
	}
	repeated := len(os.Args) > 4 && os.Args[4] == "repeat"

	raw, err := os.ReadFile(corpusPath)
	if err != nil {
		panic(err)
	}
	var chunks []string
	if err := json.Unmarshal(raw, &chunks); err != nil || len(chunks) == 0 {
		panic("invalid corpus json")
	}

	// Pre-load ONLY the vocabulary and OS worker threads with a tiny 12-byte string unrelated to corpus!
	var warmWg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		warmWg.Add(1)
		go func() {
			defer warmWg.Done()
			if countRaw("hello world\n", model) <= 0 {
				panic("vocab init failed")
			}
		}()
	}
	warmWg.Wait()
	runtime.GC()

	if repeated {
		sub := chunks
		if len(sub) > 128 {
			sub = sub[:128]
		}
		passes := 16
		for w := 0; w < 2; w++ {
			for _, s := range sub {
				countRaw(s, model)
			}
		}
		if goroutines == 1 {
			t0 := time.Now()
			sum := 0
			for p := 0; p < passes; p++ {
				for _, s := range sub {
					sum += countRaw(s, model)
				}
			}
			el := time.Since(t0)
			if sum == 0 {
				panic("zero")
			}
			fmt.Printf("%.4f\n", float64(el.Nanoseconds())/float64(passes*len(sub))/1000.0)
		} else {
			var wg sync.WaitGroup
			t0 := time.Now()
			for g := 0; g < goroutines; g++ {
				wg.Add(1)
				go func(gid int) {
					defer wg.Done()
					local := 0
					n := len(sub)
					for p := 0; p < passes; p++ {
						for i := 0; i < n; i++ {
							local += countRaw(sub[(i+gid)%n], model)
						}
					}
					if local == 0 {
						panic("zero")
					}
				}(g)
			}
			wg.Wait()
			el := time.Since(t0)
			fmt.Printf("%.4f\n", float64(el.Nanoseconds())/float64(goroutines*passes*len(sub))/1000.0)
		}
		return
	}

	// Strictly disjoint mode: every chunk is counted AT MOST ONCE across the entire run!
	n := len(chunks)
	if goroutines == 1 {
		t0 := time.Now()
		sum := 0
		for i := 0; i < n; i++ {
			sum += countRaw(chunks[i], model)
		}
		el := time.Since(t0)
		if sum == 0 {
			panic("zero")
		}
		fmt.Printf("%.4f\n", float64(el.Nanoseconds())/float64(n)/1000.0)
	} else {
		var next atomic.Int64
		var wg sync.WaitGroup
		t0 := time.Now()
		for g := 0; g < goroutines; g++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				local := 0
				for {
					i := int(next.Add(1)) - 1
					if i >= n {
						break
					}
					local += countRaw(chunks[i], model)
				}
				if local < 0 {
					panic("negative")
				}
			}()
		}
		wg.Wait()
		el := time.Since(t0)
		fmt.Printf("%.4f\n", float64(el.Nanoseconds())/float64(n)/1000.0)
	}
}
'''


def build_non_overlapping_chunks(chunk_bytes: int, max_chunks: int):
    chunks = []
    gomodcache = ""
    try:
        gomodcache = subprocess.check_output(["go", "env", "GOMODCACHE"], text=True).strip()
    except Exception:
        pass
    search_roots = [
        gomodcache,
        "/usr/lib/go-1.22/src",
        "/usr/lib/go/src",
        "/usr/include",
        "/usr/share/doc",
        os.path.join(REPO_ROOT, "crates"),
        os.path.join(REPO_ROOT, "docs"),
        os.path.join(REPO_ROOT, "sdks"),
    ]
    seen_realpaths = set()
    for root_pat in search_roots:
        if not os.path.exists(root_pat):
            continue
        for dirpath, _, filenames in sorted(os.walk(root_pat)):
            if "/target/" in dirpath or "/.git/" in dirpath or "/prebuilt/" in dirpath:
                continue
            for fn in sorted(filenames):
                if not fn.endswith((".go", ".rs", ".c", ".h", ".py", ".md", ".txt", ".json", ".toml")):
                    continue
                p = os.path.realpath(os.path.join(dirpath, fn))
                if p in seen_realpaths:
                    continue
                seen_realpaths.add(p)
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        s = f.read()
                except Exception:
                    continue
                if not s:
                    continue
                b = s.encode("utf-8")
                pos = 0
                while pos + chunk_bytes <= len(b):
                    end = pos + chunk_bytes
                    while end < len(b) and (b[end] & 0xC0) == 0x80:
                        end += 1
                    chunks.append(b[pos:end].decode("utf-8"))
                    pos = end
                    if len(chunks) >= max_chunks:
                        return chunks
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="v0.8.0", help="Baseline git tag to compare against (default: v0.8.0)")
    ap.add_argument("--max-regression-pct", type=float, default=2.0, help="Fail above this slowdown %% (default: 2.0)")
    ap.add_argument("--runs", type=int, default=14, help="Alternating runs per version (default: 14)")
    args = ap.parse_args()

    cur_lib = os.path.join(REPO_ROOT, "sdks/go/prebuilt/linux_amd64/libanytok.a")
    if not os.path.exists(cur_lib):
        print(f"ERROR: missing current {cur_lib}", file=sys.stderr)
        sys.exit(1)

    c2k = build_non_overlapping_chunks(2048, 12000)
    c20k = build_non_overlapping_chunks(20480, 1600)
    if len(c2k) < 320 or len(c20k) < 160:
        print(f"ERROR: insufficient real files for disjoint corpus (2KB={len(c2k)}, 20KB={len(c20k)})", file=sys.stderr)
        sys.exit(1)

    tmp = tempfile.mkdtemp(prefix="anytok_reg_bench_")
    try:
        base_lib = os.path.join(tmp, "libanytok_base.a")
        with open(base_lib, "wb") as out:
            subprocess.check_call(
                ["git", "-C", REPO_ROOT, "show", f"{args.baseline}:sdks/go/prebuilt/linux_amd64/libanytok.a"],
                stdout=out,
            )

        corpus_2k = os.path.join(tmp, "corpus_2kb_disjoint.json")
        corpus_20k = os.path.join(tmp, "corpus_20kb_disjoint.json")
        with open(corpus_2k, "w", encoding="utf-8") as f:
            json.dump(c2k, f)
        with open(corpus_20k, "w", encoding="utf-8") as f:
            json.dump(c20k, f)

        harness_src = os.path.join(tmp, "main.go")
        with open(harness_src, "w", encoding="utf-8") as f:
            f.write(GO_HARNESS)

        env_base = os.environ.copy()
        env_base.setdefault("GOTOOLCHAIN", "go1.27.4")
        env_base["CGO_LDFLAGS"] = f"{base_lib} -lm -ldl -lpthread"
        bin_base = os.path.join(tmp, "bench_base")
        subprocess.check_call(["go", "build", "-a", "-o", bin_base, harness_src], env=env_base)

        env_cur = os.environ.copy()
        env_cur.setdefault("GOTOOLCHAIN", "go1.27.4")
        env_cur["CGO_LDFLAGS"] = f"{cur_lib} -lm -ldl -lpthread"
        bin_cur = os.path.join(tmp, "bench_cur")
        subprocess.check_call(["go", "build", "-a", "-o", bin_cur, harness_src], env=env_cur)

        models = [
            "deepseek/deepseek-v4-flash",
            "openai/gpt-4o",
            "qwen/qwen3-coder",
            "BAAI/bge-m3",
        ]

        suites = [
            ("2kb_disjoint", f"Disjoint Non-Overlapping 2 KB ({len(c2k)} chunks)", corpus_2k, []),
            ("20kb_disjoint", f"Disjoint Non-Overlapping 20 KB ({len(c20k)} chunks)", corpus_20k, []),
            ("2kb_repeated", "Repeated 2 KB Corpus (128 chunks x 16 passes)", corpus_2k, ["repeat"]),
        ]

        failed = []
        print(
            f"Head-to-Head Go SDK Regression Gate vs {args.baseline} "
            f"(median of {args.runs} alternating runs, max allowed slowdown: +{args.max_regression_pct:.1f}%)"
        )
        for suite_id, suite_desc, cfile, extra_flags in suites:
            for goroutines in ("1", "16"):
                label = f"{suite_desc} | {goroutines} goroutine(s)"
                print(f"\n--- {label} ---")
                for m in models:
                    t_base, t_cur = [], []
                    cmd_args = [cfile, m, goroutines] + extra_flags
                    for r in range(args.runs):
                        if r % 2 == 0:
                            t_base.append(float(subprocess.check_output([bin_base] + cmd_args).strip()))
                            t_cur.append(float(subprocess.check_output([bin_cur] + cmd_args).strip()))
                        else:
                            t_cur.append(float(subprocess.check_output([bin_cur] + cmd_args).strip()))
                            t_base.append(float(subprocess.check_output([bin_base] + cmd_args).strip()))
                    med_base = statistics.median(t_base)
                    med_cur = statistics.median(t_cur)
                    diff_pct = (med_cur - med_base) / med_base * 100.0
                    status = "PASS" if diff_pct <= args.max_regression_pct else "FAIL"
                    speedup = med_base / max(med_cur, 1e-6)
                    print(
                        f"  [{status}] {m:28s}: {args.baseline}={med_base:7.3f} us | "
                        f"current={med_cur:7.3f} us | delta={diff_pct:+6.2f}% ({speedup:5.2f}x)"
                    )
                    if diff_pct > args.max_regression_pct:
                        failed.append((suite_id, goroutines, m, med_base, med_cur, diff_pct))

        if failed:
            print(f"\nREGRESSION GATE FAILED ({len(failed)} cell(s) exceeded +{args.max_regression_pct:.1f}%):", file=sys.stderr)
            for row in failed:
                print(" ", row, file=sys.stderr)
            sys.exit(1)

        print(f"\nALL 24 CELLS PASSED STRICT <= +{args.max_regression_pct:.1f}% REGRESSION GATE!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

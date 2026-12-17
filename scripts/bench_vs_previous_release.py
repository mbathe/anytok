#!/usr/bin/env python3
"""
Automated Go SDK Head-to-Head Regression Benchmark Against Previous Release (`v0.8.0` by default).

Methodology (matching TideRT / Claude benchmark protocol):
- Extracts `sdks/go/prebuilt/linux_amd64/libanytok.a` from the baseline Git tag (`v0.8.0` by default,
  or `--baseline <tag>`) and compares against the current `sdks/go/prebuilt/linux_amd64/libanytok.a`.
- Uses a real 2 KB corpus sliced from actual `.go`, `.rs`, `.md`, `.py`, `.toml`, and multilingual UTF-8 files.
- Vocabulary pre-loaded before timing; runs 10 alternating trials (`base -> cur`, `cur -> base`) per model
  on both 1 goroutine and 16 concurrent goroutines (`DeepSeek`, `GPT-4o`, `Qwen3-Coder`, `BAAI/bge-m3`).
- Fails (`exit 1`) if ANY benchmark cell is more than `2.0%` slower than the baseline release.
"""

import argparse
import glob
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
	uniqueCold := len(os.Args) > 4 && os.Args[4] == "cold"

	raw, err := os.ReadFile(corpusPath)
	if err != nil {
		panic(err)
	}
	var chunks []string
	if err := json.Unmarshal(raw, &chunks); err != nil || len(chunks) == 0 {
		panic("invalid corpus json")
	}

	// Pre-warm vocabulary & caches across corpus
	var sum int
	for _, c := range chunks {
		sum += countRaw(c, model)
	}
	if sum <= 0 {
		panic("unexpected zero sum")
	}

	passes := 12
	if uniqueCold {
		// Pre-generate 12 * len(chunks) distinct 2 KB texts so EVERY single call is 100% uncached at document level!
		distinct := make([]string, 0, passes*len(chunks))
		for p := 0; p < passes; p++ {
			prefix := fmt.Sprintf("/*u%04d*/", p*9973+17)
			for _, c := range chunks {
				distinct = append(distinct, prefix+c[len(prefix):])
			}
		}
		if goroutines == 1 {
			t0 := time.Now()
			for _, c := range distinct {
				countRaw(c, model)
			}
			el := time.Since(t0)
			fmt.Printf("%.4f\n", float64(el.Nanoseconds())/float64(len(distinct))/1000.0)
			return
		}
		var byG [16][]string
		for g := 0; g < goroutines; g++ {
			tag := byte('A' + (g % 26))
			slice := make([]string, len(distinct))
			for i, s := range distinct {
				b := []byte(s)
				b[2] = tag
				slice[i] = string(b)
			}
			byG[g] = slice
		}
		var wg sync.WaitGroup
		t0 := time.Now()
		for g := 0; g < goroutines; g++ {
			wg.Add(1)
			go func(gid int) {
				defer wg.Done()
				for _, s := range byG[gid] {
					countRaw(s, model)
				}
			}(g)
		}
		wg.Wait()
		el := time.Since(t0)
		fmt.Printf("%.4f\n", float64(el.Nanoseconds())/float64(goroutines*len(distinct))/1000.0)
		return
	}
	if goroutines == 1 {
		t0 := time.Now()
		for p := 0; p < passes; p++ {
			for _, c := range chunks {
				countRaw(c, model)
			}
		}
		el := time.Since(t0)
		usPerCall := float64(el.Nanoseconds()) / float64(passes*len(chunks)) / 1000.0
		fmt.Printf("%.4f\n", usPerCall)
	} else {
		var wg sync.WaitGroup
		t0 := time.Now()
		for g := 0; g < goroutines; g++ {
			wg.Add(1)
			go func(gid int) {
				defer wg.Done()
				n := len(chunks)
				for p := 0; p < passes; p++ {
					for i := 0; i < n; i++ {
						countRaw(chunks[(i+gid)%n], model)
					}
				}
			}(g)
		}
		wg.Wait()
		el := time.Since(t0)
		usPerCall := float64(el.Nanoseconds()) / float64(goroutines*passes*len(chunks)) / 1000.0
		fmt.Printf("%.4f\n", usPerCall)
	}
}
'''


def build_2kb_corpus():
    import json

    chunks = []
    candidates = sorted(glob.glob("/usr/lib/go-1.22/src/**/*.go", recursive=True))[:120]
    for p in sorted(glob.glob(os.path.join(REPO_ROOT, "**/*.*"), recursive=True)):
        if "/target/" in p or "/.git/" in p or "/prebuilt/" in p:
            continue
        if p.endswith((".rs", ".md", ".toml", ".py", ".go", ".js", ".h")):
            candidates.append(p)

    for p in candidates:
        try:
            with open(p, encoding="utf-8") as f:
                s = f.read()
            if len(s) >= 2048:
                chunks.append(s[:2048])
                if len(s) >= 6144:
                    chunks.append(s[2048:4096])
        except Exception:
            pass
        if len(chunks) >= 180:
            break

    # Include multilingual French/Unicode + code 2 KB texts
    fr_block = (
        "Bonjour ! Vérification de la performance du compteur de tokens TideRT sur 2 Ko : "
        "code Go (`\tfmt.Println(\"ok\")`), contractions ('Documents, 'SELECT), ponctuation « … », "
        "et idéogrammes CJK (人工智能分词器测试).\n"
    )
    for i in range(20):
        s = (f"Chapitre {i} — " + fr_block) * 15
        chunks.append(s[:2048])

    return json.dumps(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="v0.8.0", help="Baseline git tag to compare against (default: v0.8.0)")
    ap.add_argument("--max-regression-pct", type=float, default=2.0, help="Fail above this slowdown %% (default: 2.0)")
    ap.add_argument("--runs", type=int, default=10, help="Alternating runs per version (default: 10)")
    args = ap.parse_args()

    cur_lib = os.path.join(REPO_ROOT, "sdks/go/prebuilt/linux_amd64/libanytok.a")
    if not os.path.exists(cur_lib):
        print(f"ERROR: missing current {cur_lib}", file=sys.stderr)
        sys.exit(1)

    tmp = tempfile.mkdtemp(prefix="anytok_reg_bench_")
    try:
        base_lib = os.path.join(tmp, "libanytok_base.a")
        with open(base_lib, "wb") as out:
            subprocess.check_call(
                ["git", "-C", REPO_ROOT, "show", f"{args.baseline}:sdks/go/prebuilt/linux_amd64/libanytok.a"],
                stdout=out,
            )

        corpus_file = os.path.join(tmp, "corpus_2kb.json")
        with open(corpus_file, "w", encoding="utf-8") as f:
            f.write(build_2kb_corpus())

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

        failed = []
        print(
            f"Head-to-Head 2 KB Go SDK Regression Gate vs {args.baseline} "
            f"(median of {args.runs} alternating runs, max allowed slowdown: +{args.max_regression_pct:.1f}%)"
        )
        for mode_flag, mode_desc in [("cold", "100% Distinct Unseen 2 KB Texts"), ("warm", "Repeated 200-File 2 KB Corpus")]:
            for goroutines in ("1", "16"):
                label = f"{mode_desc} | {goroutines} goroutine(s)"
                print(f"\n--- {label} ---")
                for m in models:
                    t_base, t_cur = [], []
                    cmd_args = [corpus_file, m, goroutines] + (["cold"] if mode_flag == "cold" else [])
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
                        f"  [{status}] {m:28s}: {args.baseline}={med_base:6.3f} us | "
                        f"current={med_cur:6.3f} us | delta={diff_pct:+6.2f}% ({speedup:5.2f}x)"
                    )
                    if diff_pct > args.max_regression_pct:
                        failed.append((mode_flag, goroutines, m, med_base, med_cur, diff_pct))

        if failed:
            print(f"\nREGRESSION GATE FAILED ({len(failed)} cell(s) exceeded +{args.max_regression_pct:.1f}%):", file=sys.stderr)
            for row in failed:
                print(" ", row, file=sys.stderr)
            sys.exit(1)

        print(f"\nALL 8 CELLS PASSED STRICT <= +{args.max_regression_pct:.1f}% REGRESSION GATE!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

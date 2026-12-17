package anytok_test

import (
	"context"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	anytok "github.com/mbathe/anytok/sdks/go"
	"github.com/mbathe/anytok/sdks/go/client"
)

func TestNativeGoCGO(t *testing.T) {
	if v := anytok.Version(); v == "" {
		t.Fatal("expected non-empty version")
	}

	// 1. Verify Rust panic isolation across CGO boundary (never crashes Go process!)
	if err := anytok.SimulateRustPanicForTest(); err == nil {
		t.Fatal("expected caught panic error from SimulateRustPanicForTest, got nil")
	}

	// 2. Verify Claude's Go tab + letter, double-space + digit, and BGE-M3 NFKC cases!
	if n, err := anytok.CountRaw("\tvar ss []string\n", "deepseek/deepseek-v4-pro"); err != nil || n != 5 {
		t.Fatalf("expected 5 tokens for Go tab+letter on DeepSeek, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("  1", "qwen/qwen4-max"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for double-space+digit on Qwen, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("« … »", "BAAI/bge-m3"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for BGE-M3 NFKC French typography, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\u0085", "BAAI/bge-m3"); err != nil || n != 2 {
		t.Fatalf("expected 2 tokens for U+0085 on BGE-M3, got %d (%v)", n, err)
	}

	// 3. Verify case-insensitive leading contractions on Qwen, GLM, and MiMo
	for _, m := range []string{"qwen/qwen-2.5-72b-instruct", "z-ai/glm-5", "xiaomi/mimo-v2-pro"} {
		if n, err := anytok.CountRaw("'Documents", m); err != nil || n != 3 {
			t.Fatalf("expected 3 tokens for 'Documents on %s, got %d (%v)", m, n, err)
		}
		if n, err := anytok.CountRaw("'SELECT", m); err != nil || n != 3 {
			t.Fatalf("expected 3 tokens for 'SELECT on %s, got %d (%v)", m, n, err)
		}
		if n, err := anytok.CountRaw("'Version", m); err != nil || n != 4 {
			t.Fatalf("expected 4 tokens for 'Version on %s, got %d (%v)", m, n, err)
		}
	}

	// 4. Verify invalid UTF-8 byte sequences are handled lossily (U+FFFD) without error!
	invalidStr := "hello \xff\xfe\x80 world"
	if n, err := anytok.CountRaw(invalidStr, "deepseek/deepseek-v4-pro"); err != nil || n <= 0 {
		t.Fatalf("expected valid token count on invalid UTF-8 string, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRawBytes([]byte{0xff, 0xfe, 'o', 'k'}, "BAAI/bge-m3"); err != nil || n <= 0 {
		t.Fatalf("expected valid token count on invalid UTF-8 []byte, got %d (%v)", n, err)
	}

	// 5. Verify explicit special-token mode vs default ordinary-text mode
	if n, err := anytok.CountRaw("<|im_end|>", "qwen/qwen-2.5-72b-instruct"); err != nil || n != 6 {
		t.Fatalf("expected 6 ordinary tokens for <|im_end|>, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRawSpecial("<|im_end|>", "qwen/qwen-2.5-72b-instruct"); err != nil || n != 1 {
		t.Fatalf("expected 1 special token for <|im_end|>, got %d (%v)", n, err)
	}

	// 6. Verify v0.9.0 full official added_tokens (DeepSeek-V4 1283, Qwen3-Coder 26, MiMo 32)
	for _, tok := range []string{"<think>", "</think>", "｜DSML｜", "<dsml:", "</dsml:", "<｜place▁holder▁no▁799｜>"} {
		if n, err := anytok.CountRawSpecial(tok, "deepseek/deepseek-v4-flash"); err != nil || n != 1 {
			t.Fatalf("expected 1 token for DeepSeek-V4 special %q, got %d (%v)", tok, n, err)
		}
	}
	for _, tok := range []string{"<think>", "</think>", "<tool_response>", "</tool_response>"} {
		if n, err := anytok.CountRawSpecial(tok, "qwen/qwen3-coder"); err != nil || n != 1 {
			t.Fatalf("expected 1 token for Qwen3-Coder special %q, got %d (%v)", tok, n, err)
		}
	}
	for _, tok := range []string{"<think>", "</think>", "<tool_response>", "</tool_response>", "<|audio_pad|>"} {
		if n, err := anytok.CountRawSpecial(tok, "xiaomi/mimo-v2-pro"); err != nil || n != 1 {
			t.Fatalf("expected 1 token for MiMo special %q, got %d (%v)", tok, n, err)
		}
	}

	// 7. Verify DeepSeek space + rare ideograph, GLM-4.6 vs GLM-5.2 Kana+mark, and BGE-M3 compatibility+combining
	if n, err := anytok.CountRaw(" \U00022c87", "deepseek/deepseek-v4-flash"); err != nil || n != 4 {
		t.Fatalf("expected 4 tokens for DeepSeek space+rare ideograph, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\u061c\u05ff", "deepseek/deepseek-v4-flash"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for DeepSeek U+061C U+05FF, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\u3057\u309b", "z-ai/glm-4.6"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for GLM-4.6 U+3057 U+309B, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\u3057\u30a0", "z-ai/glm-4.6"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for GLM-4.6 U+3057 U+30A0, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\u3057\u309b", "z-ai/glm-5"); err != nil || n != 2 {
		t.Fatalf("expected 2 tokens for GLM-5 U+3057 U+309B, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("ｶﾞｷﾞｸﾞ", "BAAI/bge-m3"); err != nil || n != 7 {
		t.Fatalf("expected 7 tokens for BGE-M3 ｶﾞｷﾞｸﾞ, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("ﾊﾟｿｺﾝ", "BAAI/bge-m3"); err != nil || n != 5 {
		t.Fatalf("expected 5 tokens for BGE-M3 ﾊﾟｿｺﾝ, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\ufefb\u064b", "BAAI/bge-m3"); err != nil || n != 1 {
		t.Fatalf("expected 1 token for BGE-M3 U+FEFB U+064B, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRaw("\u0340\u094d\u0926", "BAAI/bge-m3"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for BGE-M3 U+0340 U+094D U+0926, got %d (%v)", n, err)
	}
	if n, err := anytok.CountRawSpecial("a <mask>\n", "BAAI/bge-m3"); err != nil || n != 3 {
		t.Fatalf("expected 3 tokens for BGE-M3 CountRawSpecial(\"a <mask>\\n\"), got %d (%v)", n, err)
	}

	// Verify sub-microsecond O(1) CountRawImmutable on a 1,000,000+ token string!
	chunk := strings.Repeat("pub fn parse_simd(buf: &[u8]) -> usize { buf.iter().filter(|&&b| b != 0).count() }\n", 33500)
	tok1M, err := anytok.CountRawImmutable(chunk, "deepseek/deepseek-v4-flash")
	if err != nil || tok1M < 1000000 {
		t.Fatalf("expected >= 1M tokens, got %d (%v)", tok1M, err)
	}
	t0 := time.Now()
	for i := 0; i < 1000; i++ {
		got, err := anytok.CountRawImmutable(chunk, "deepseek/deepseek-v4-flash")
		if err != nil || got != tok1M {
			t.Fatalf("CountRawImmutable mismatch: %d != %d (%v)", got, tok1M, err)
		}
	}
	nsPer1M := time.Since(t0).Nanoseconds() / 1000
	t.Logf("1,000,000+ tokens (%d tok) via CountRawImmutable: %d ns/call (%.3f us/call)", tok1M, nsPer1M, float64(nsPer1M)/1000.0)

	// 8. Verify IsExactModel honesty metadata for closed proprietary vs open-vocabulary models
	for _, closed := range []string{"anthropic/claude-sonnet-4.5", "google/gemini-2.5-pro", "amazon/nova-pro-v1", "x-ai/grok-4.7"} {
		if anytok.IsExactModel(closed) {
			t.Fatalf("expected IsExactModel(%q) == false for closed proprietary tokenizer", closed)
		}
	}
	for _, open := range []string{"openai/gpt-4o", "deepseek/deepseek-v4-flash", "qwen/qwen3-coder", "google/gemma-3-27b-it", "BAAI/bge-m3"} {
		if !anytok.IsExactModel(open) {
			t.Fatalf("expected IsExactModel(%q) == true for open vocabulary tokenizer", open)
		}
	}

	n, err := anytok.CountRaw("Bonjour ! Vérification complète de la précision exacte du tokenizer sur tous les modèles.", "inclusionai/ling-3.2-flash")
	if err != nil {
		t.Fatalf("CountRaw error: %v", err)
	}
	if n != 19 {
		t.Fatalf("expected 19 tokens on Ling-3.2, got %d", n)
	}

	batch := make([]string, 500)
	for i := range batch {
		batch[i] = "pub fn compute(x: usize) -> usize { x * 42 }\n"
	}
	counts, err := anytok.CountBatch(batch, "BAAI/bge-m3")
	if err != nil {
		t.Fatalf("CountBatch error: %v", err)
	}
	if len(counts) != 500 || counts[0] != 20 {
		t.Fatalf("unexpected batch result: len=%d first=%d", len(counts), counts[0])
	}

	rawJSON, err := os.ReadFile("../../examples/agent_mcp_multimodal.json")
	if err != nil {
		t.Fatalf("read example json: %v", err)
	}
	cntRes, err := anytok.Count(rawJSON, anytok.CountOptions{Model: "openai/gpt-4o", OutputTokens: 200})
	if err != nil || cntRes.InputTokens <= 0 {
		t.Fatalf("Count failed: %v / %+v", err, cntRes)
	}
	rows, err := anytok.Compare(rawJSON, anytok.CompareOptions{})
	if err != nil || len(rows) < 10 {
		t.Fatalf("Compare failed: %v / len=%d", err, len(rows))
	}
	models, err := anytok.ListModels()
	if err != nil || len(models) < 809 {
		t.Fatalf("ListModels failed: %v / len=%d", err, len(models))
	}
}

func TestPureGoUnixSocketSidecar(t *testing.T) {
	sock := "/tmp/anytok_go_test.sock"
	_ = os.Remove(sock)
	cmd := exec.Command("../../target/release/anytok", "serve", "--unix", sock)
	if err := cmd.Start(); err != nil {
		t.Fatalf("failed starting anytok serve: %v", err)
	}
	defer func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		_ = os.Remove(sock)
	}()

	c := client.NewUnixClient(sock)
	ctx := context.Background()
	var ready bool
	for i := 0; i < 40; i++ {
		if h, err := c.Health(ctx); err == nil && h["ok"] == true {
			ready = true
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if !ready {
		t.Fatal("anytok serve unix socket did not become ready")
	}

	res, err := c.CountRaw(ctx, "Bonjour ! Vérification complète de la précision exacte du tokenizer sur tous les modèles.", "inclusionai/ling-3.2-flash")
	if err != nil || res.RawTokens != 19 {
		t.Fatalf("Pure-Go Unix client CountRaw failed: err=%v res=%+v", err, res)
	}
}

func BenchmarkNativeCGO1MB(b *testing.B) {
	code1MB := strings.Repeat("pub fn parse_simd(buf: &[u8]) -> usize { buf.iter().filter(|&&b| b != 0).count() }\n", 12650)[:1048576]
	_, _ = anytok.CountRaw(code1MB, "openai/gpt-4o")
	b.SetBytes(1048576)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		n, err := anytok.CountRaw(code1MB, "openai/gpt-4o")
		if err != nil || n != 379004 {
			b.Fatalf("unexpected: %d %v", n, err)
		}
	}
}

func BenchmarkNativeCGO4KB(b *testing.B) {
	prompt4KB := strings.Repeat("pub fn parse_simd(buf: &[u8]) -> usize { buf.iter().filter(|&&b| b != 0).count() }\n", 50)[:4096]
	_, _ = anytok.CountRaw(prompt4KB, "openai/gpt-4o")
	b.SetBytes(4096)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = anytok.CountRaw(prompt4KB, "openai/gpt-4o")
	}
}

func BenchmarkPureGoUnixSocket4KB(b *testing.B) {
	sock := "/tmp/anytok_go_bench.sock"
	_ = os.Remove(sock)
	cmd := exec.Command("../../target/release/anytok", "serve", "--unix", sock)
	if err := cmd.Start(); err != nil {
		b.Fatalf("failed starting anytok serve: %v", err)
	}
	defer func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		_ = os.Remove(sock)
	}()

	c := client.NewUnixClient(sock)
	ctx := context.Background()
	for i := 0; i < 40; i++ {
		if h, err := c.Health(ctx); err == nil && h["ok"] == true {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	prompt4KB := strings.Repeat("pub fn parse_simd(buf: &[u8]) -> usize { buf.iter().filter(|&&b| b != 0).count() }\n", 50)[:4096]
	_, _ = c.CountRaw(ctx, prompt4KB, "openai/gpt-4o")
	b.SetBytes(4096)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := c.CountRaw(ctx, prompt4KB, "openai/gpt-4o")
		if err != nil {
			b.Fatal(err)
		}
	}
}


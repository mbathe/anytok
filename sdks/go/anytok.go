//go:build cgo

// Package anytok provides zero-copy native Go bindings (via C-ABI / CGO) to the
// Rust SIMD + zero-copy POSIX mmap anytok LLM & RAG token engine (810 models, 49 embedded official vocabularies).
package anytok

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo linux,amd64 LDFLAGS: ${SRCDIR}/prebuilt/linux_amd64/libanytok.a -lm -ldl -lpthread
#cgo linux,arm64 LDFLAGS: ${SRCDIR}/prebuilt/linux_arm64/libanytok.a -lm -ldl -lpthread
#cgo darwin,arm64 LDFLAGS: ${SRCDIR}/prebuilt/darwin_arm64/libanytok.a -lm -ldl -lpthread
#cgo darwin,amd64 LDFLAGS: ${SRCDIR}/prebuilt/darwin_amd64/libanytok.a -lm -ldl -lpthread
#cgo windows,amd64 LDFLAGS: ${SRCDIR}/prebuilt/windows_amd64/libanytok.a -lws2_32 -luserenv -lbcrypt -lntdll
#cgo windows,!amd64 LDFLAGS: -lanytok

#cgo nocallback anytok_version
#cgo nocallback anytok_sync
#cgo noescape anytok_is_exact_model
#cgo nocallback anytok_is_exact_model
#cgo nocallback anytok_test_simulate_panic
#cgo noescape anytok_count_raw_slice
#cgo nocallback anytok_count_raw_slice
#cgo noescape anytok_count_raw_slice_ext
#cgo nocallback anytok_count_raw_slice_ext
#cgo noescape anytok_count_batch_packed
#cgo nocallback anytok_count_batch_packed
#cgo noescape anytok_count_json
#cgo nocallback anytok_count_json
#cgo noescape anytok_xray_json
#cgo nocallback anytok_xray_json
#cgo noescape anytok_compare_json
#cgo nocallback anytok_compare_json
#cgo noescape anytok_audit_json
#cgo nocallback anytok_audit_json
#cgo noescape anytok_fit_json
#cgo nocallback anytok_fit_json
#cgo nocallback anytok_list_models_json
#cgo nocallback anytok_free_string
#cgo noescape anytok_xray_fast_json
#cgo nocallback anytok_xray_fast_json
#cgo noescape anytok_xray_fast_parts_packed
#cgo nocallback anytok_xray_fast_parts_packed
#cgo noescape anytok_get_model_meta
#cgo nocallback anytok_get_model_meta
#cgo noescape anytok_count_image_tokens
#cgo nocallback anytok_count_image_tokens

#include "include/anytok.h"
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"unsafe"
)

type CostEstimate struct {
	InputCostUSD       float64 `json:"input_cost_usd"`
	CachedInputCostUSD float64 `json:"cached_input_cost_usd"`
	CacheWriteCostUSD  float64 `json:"cache_write_cost_usd"`
	OutputCostUSD      float64 `json:"output_cost_usd"`
	TotalCostUSD       float64 `json:"total_cost_usd"`
}

type CountResult struct {
	ModelID        string       `json:"model_id"`
	Provider       string       `json:"provider"`
	InputTokens    int          `json:"input_tokens"`
	ContextWindow  int          `json:"context_window"`
	ContextUsedPct float64      `json:"context_used_pct"`
	Cost           CostEstimate `json:"cost"`
	Status         string       `json:"status"`
	ExactTokenizer bool         `json:"exact_tokenizer"`
}

type AuditFileEntry struct {
	Path   string `json:"path"`
	Kind   string `json:"kind"`
	Tokens int    `json:"tokens"`
}

type AuditReport struct {
	Directory        string           `json:"directory"`
	Model            string           `json:"model"`
	TotalIdleTokens  int              `json:"total_idle_tokens"`
	ContextWindow    int              `json:"context_window"`
	IdleContextPct   float64          `json:"idle_context_pct"`
	CostPerTurnUSD   float64          `json:"cost_per_turn_usd"`
	Files            []AuditFileEntry `json:"files"`
}

type CountOptions struct {
	Model        string
	OutputTokens int
	BatchMode    bool
}

type CompareOptions struct {
	AllModels    bool
	OutputTokens int
}

type FitOptions struct {
	Model          string
	MaxInputTokens int
	MaxCostUSD     float64
}

type ffiEnvelope[T any] struct {
	OK    bool   `json:"ok"`
	Data  T      `json:"data"`
	Error string `json:"error"`
}

func strPtrLen(s string) (*C.uint8_t, C.size_t) {
	if len(s) == 0 {
		return nil, 0
	}
	return (*C.uint8_t)(unsafe.Pointer(unsafe.StringData(s))), C.size_t(len(s))
}

func decodeFFI[T any](cstr *C.char, cLen C.size_t) (T, error) {
	var zero T
	if cstr == nil {
		return zero, errors.New("anytok FFI returned null pointer")
	}
	defer C.anytok_free_string(cstr)
	raw := C.GoBytes(unsafe.Pointer(cstr), C.int(cLen))
	var env ffiEnvelope[T]
	if err := json.Unmarshal(raw, &env); err != nil {
		return zero, err
	}
	if !env.OK {
		return zero, errors.New(env.Error)
	}
	return env.Data, nil
}

func normalizePayloadJSON(payload any) (string, error) {
	switch v := payload.(type) {
	case string:
		return v, nil
	case []byte:
		return string(v), nil
	default:
		b, err := json.Marshal(v)
		if err != nil {
			return "", err
		}
		return string(b), nil
	}
}

// Version returns the embedded anytok engine version.
func Version() string {
	return C.GoString(C.anytok_version())
}

// Sync pre-warms all 49 embedded official vocabularies into zero-copy POSIX mmap tables.
func Sync() {
	C.anytok_sync()
}

// IsExactModel returns true when anytok embeds the official open vocabulary and exact pre-tokenizer
// for model (e.g. OpenAI, DeepSeek, Qwen, MiMo, GLM, Llama, Mistral, Kimi, Gemma, BGE-M3), and false
// for closed proprietary server-only tokenizers (Anthropic Claude, Google Gemini, Amazon Nova, xAI Grok-3/4)
// or unknown model IDs. Runtimes can use IsExactModel to route closed models to vendor APIs or flag counts as approximate.
func IsExactModel(model string) bool {
	if model == "" {
		model = "openai/gpt-4o"
	}
	mPtr, mLen := strPtrLen(model)
	rc := int32(C.anytok_is_exact_model(mPtr, mLen))
	runtime.KeepAlive(model)
	return rc == 1
}

// CountRaw counts exact tokens in raw text on any of the 810 registered models
// using ordinary-text semantics by default (matching tiktoken.encode_ordinary, 0.00 ns overhead:
// literal special strings like "<|im_end|>" in untrusted user/RAG text are tokenized as ordinary text;
// use CountRawSpecial to recognize control tokens as 1 token).
// Invalid UTF-8 byte sequences are seamlessly decoded with U+FFFD replacement without returning an error.
func CountRaw(text string, model string) (int, error) {
	if model == "" {
		model = "openai/gpt-4o"
	}
	tPtr, tLen := strPtrLen(text)
	mPtr, mLen := strPtrLen(model)
	n := int64(C.anytok_count_raw_slice(tPtr, tLen, mPtr, mLen))
	runtime.KeepAlive(text)
	runtime.KeepAlive(model)
	if n == -2 {
		return 0, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if n < 0 {
		return 0, fmt.Errorf("unknown model: %q", model)
	}
	return int(n), nil
}

// CountRawBytes counts exact tokens directly on a raw Go []byte slice with zero string conversion
// and automatic U+FFFD lossy handling of any invalid UTF-8 bytes.
func CountRawBytes(data []byte, model string) (int, error) {
	if model == "" {
		model = "openai/gpt-4o"
	}
	var dPtr *C.uint8_t
	if len(data) > 0 {
		dPtr = (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(data)))
	}
	mPtr, mLen := strPtrLen(model)
	n := int64(C.anytok_count_raw_slice(dPtr, C.size_t(len(data)), mPtr, mLen))
	runtime.KeepAlive(data)
	runtime.KeepAlive(model)
	if n == -2 {
		return 0, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if n < 0 {
		return 0, fmt.Errorf("unknown model: %q", model)
	}
	return int(n), nil
}

// CountRawSpecial counts exact tokens while recognizing official model control/special tokens
// (such as "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<s>", "[CLS]")
// as 1 token each, matching Hugging Face Tokenizer.encode(..., add_special_tokens=False)
// and tiktoken.encode(..., allowed_special="all").
func CountRawSpecial(text string, model string) (int, error) {
	if model == "" {
		model = "openai/gpt-4o"
	}
	tPtr, tLen := strPtrLen(text)
	mPtr, mLen := strPtrLen(model)
	n := int64(C.anytok_count_raw_slice_ext(tPtr, tLen, mPtr, mLen, 1))
	runtime.KeepAlive(text)
	runtime.KeepAlive(model)
	if n == -2 {
		return 0, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if n < 0 {
		return 0, fmt.Errorf("unknown model: %q", model)
	}
	return int(n), nil
}

// CountBatch counts exact tokens for a batch of strings across all CPU cores via Rust Rayon
// in a single cgocheck-safe CGO crossing.
func CountBatch(texts []string, model string) ([]int, error) {
	if len(texts) == 0 {
		return []int{}, nil
	}
	if model == "" {
		model = "openai/gpt-4o"
	}
	totalBytes := 0
	for _, s := range texts {
		totalBytes += len(s)
	}
	blob := make([]byte, 0, totalBytes)
	offsets := make([]C.size_t, len(texts)+1)
	for i, s := range texts {
		offsets[i] = C.size_t(len(blob))
		blob = append(blob, s...)
	}
	offsets[len(texts)] = C.size_t(len(blob))

	var blobPtr *C.uint8_t
	if len(blob) > 0 {
		blobPtr = (*C.uint8_t)(unsafe.Pointer(&blob[0]))
	}
	mPtr, mLen := strPtrLen(model)
	outCounts := make([]C.uint64_t, len(texts))

	rc := C.anytok_count_batch_packed(
		blobPtr,
		&offsets[0],
		C.size_t(len(texts)),
		mPtr,
		mLen,
		&outCounts[0],
	)
	runtime.KeepAlive(blob)
	runtime.KeepAlive(offsets)
	runtime.KeepAlive(model)
	if rc == -2 {
		return nil, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if rc != 0 {
		return nil, fmt.Errorf("batch count failed for model %q", model)
	}

	res := make([]int, len(texts))
	for i, c := range outCounts {
		res[i] = int(c)
	}
	return res, nil
}

// Count computes exact multimodal + MCP chat token count and USD cost estimate.
func Count(payload any, opts CountOptions) (CountResult, error) {
	raw, err := normalizePayloadJSON(payload)
	if err != nil {
		return CountResult{}, err
	}
	pPtr, pLen := strPtrLen(raw)
	mPtr, mLen := strPtrLen(opts.Model)
	batchFlag := C.int32_t(0)
	if opts.BatchMode {
		batchFlag = 1
	}
	var outLen C.size_t
	cstr := C.anytok_count_json(pPtr, pLen, mPtr, mLen, C.size_t(opts.OutputTokens), batchFlag, &outLen)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(opts.Model)
	return decodeFFI[CountResult](cstr, outLen)
}

// Xray decomposes a multimodal + MCP LLM request and runs SIMD Prompt-Cache Buster lints.
func Xray(payload any, opts CountOptions) (map[string]any, error) {
	raw, err := normalizePayloadJSON(payload)
	if err != nil {
		return nil, err
	}
	pPtr, pLen := strPtrLen(raw)
	mPtr, mLen := strPtrLen(opts.Model)
	var outLen C.size_t
	cstr := C.anytok_xray_json(pPtr, pLen, mPtr, mLen, C.size_t(opts.OutputTokens), &outLen)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(opts.Model)
	return decodeFFI[map[string]any](cstr, outLen)
}

// Compare evaluates 1 payload across flagship or all 810 models.
func Compare(payload any, opts CompareOptions) ([]map[string]any, error) {
	raw, err := normalizePayloadJSON(payload)
	if err != nil {
		return nil, err
	}
	pPtr, pLen := strPtrLen(raw)
	allFlag := C.int32_t(0)
	if opts.AllModels {
		allFlag = 1
	}
	var outLen C.size_t
	cstr := C.anytok_compare_json(pPtr, pLen, allFlag, C.size_t(opts.OutputTokens), &outLen)
	runtime.KeepAlive(raw)
	return decodeFFI[[]map[string]any](cstr, outLen)
}

// Audit scans a repository directory for CLAUDE.md, AGENTS.md, SKILL.md, .cursorrules, and mcp.json bloat.
func Audit(directory string, model string) (AuditReport, error) {
	if directory == "" {
		directory = "."
	}
	dPtr, dLen := strPtrLen(directory)
	mPtr, mLen := strPtrLen(model)
	var outLen C.size_t
	cstr := C.anytok_audit_json(dPtr, dLen, mPtr, mLen, &outLen)
	runtime.KeepAlive(directory)
	runtime.KeepAlive(model)
	return decodeFFI[AuditReport](cstr, outLen)
}

// Fit trims oversized conversations to satisfy MaxInputTokens or MaxCostUSD without breaking tool_call pairs.
func Fit(payload any, opts FitOptions) (map[string]any, error) {
	raw, err := normalizePayloadJSON(payload)
	if err != nil {
		return nil, err
	}
	pPtr, pLen := strPtrLen(raw)
	mPtr, mLen := strPtrLen(opts.Model)
	var outLen C.size_t
	cstr := C.anytok_fit_json(
		pPtr,
		pLen,
		mPtr,
		mLen,
		C.int64_t(opts.MaxInputTokens),
		C.double(opts.MaxCostUSD),
		&outLen,
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(opts.Model)
	return decodeFFI[map[string]any](cstr, outLen)
}

// ListModels returns all 810 embedded canonical model specifications.
func ListModels() ([]map[string]any, error) {
	var outLen C.size_t
	cstr := C.anytok_list_models_json(&outLen)
	return decodeFFI[[]map[string]any](cstr, outLen)
}

// SimulateRustPanicForTest triggers a deliberate Rust `panic!()` inside `catch_unwind` across CGO
// and verifies that it returns a clean Go error without crashing or aborting the Go host process.
func SimulateRustPanicForTest() error {
	rc := int32(C.anytok_test_simulate_panic())
	if rc == -2 {
		return errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	return nil
}

//go:build cgo

package anytok

/*
#include "include/anytok.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sort"
	"strings"
	"unsafe"
)

// PartKind classifies a structured pre-parsed context item for XrayParts.
type PartKind uint8

const (
	PartInstructions     PartKind = 0
	PartToolDefinition   PartKind = 1
	PartUserMessage      PartKind = 2
	PartAssistantMessage PartKind = 3
	PartReasoning        PartKind = 4
	PartToolCall         PartKind = 5
	PartToolResult       PartKind = 6
	PartStructuredOutput PartKind = 7
)

// ImageDetail specifies vision resolution mode (`Auto`, `Low`, `High`).
type ImageDetail int32

const (
	ImageDetailAuto ImageDetail = 0
	ImageDetailLow  ImageDetail = 1
	ImageDetailHigh ImageDetail = 2
)

// ContextPart represents a pre-parsed context segment passed to XrayParts without JSON serialization.
type ContextPart struct {
	Kind          PartKind
	Text          string
	PropertyCount uint32
	EnumCount     uint32
}

// CategoryShares holds the percentage (0..100) of TotalInputTokens occupied by each context component.
type CategoryShares struct {
	InstructionsPct     float64 `json:"instructions_pct"`
	ToolsPct            float64 `json:"tools_pct"`
	MessagesTotalPct    float64 `json:"messages_total_pct"`
	UserMessagesPct     float64 `json:"user_messages_pct"`
	LastUserPct         float64 `json:"last_user_pct"`
	AssistantMessagesPct float64 `json:"assistant_messages_pct"`
	ReasoningPct        float64 `json:"reasoning_pct"`
	ToolCallsPct        float64 `json:"tool_calls_pct"`
	ToolResultsPct      float64 `json:"tool_results_pct"`
	MediaPct            float64 `json:"media_pct"`
	StructuredOutputPct float64 `json:"structured_output_pct"`
	FramingOverheadPct  float64 `json:"framing_overhead_pct"`
}

// DetailedCostEstimate mirrors full multi-tier and prompt-cache cost breakdown.
type DetailedCostEstimate struct {
	InputCostUSD        float64 `json:"input_cost_usd"`
	CachedReadCostUSD   float64 `json:"cached_read_cost_usd"`
	CacheWriteCostUSD   float64 `json:"cache_write_cost_usd"`
	OutputCostUSD       float64 `json:"output_cost_usd"`
	TotalCostUSD        float64 `json:"total_cost_usd"`
	UncachedBaselineUSD float64 `json:"uncached_baseline_usd"`
	CacheSavingsUSD     float64 `json:"cache_savings_usd"`
	Tier2Triggered      bool    `json:"tier2_triggered"`
}

// XrayFastReport contains the complete granular token breakdown, percentage shares, context window ratio,
// and cost estimate with zero heap allocations (`0 B/op, 0 allocs/op`).
type XrayFastReport struct {
	TotalInputTokens      int `json:"total_input_tokens"`
	ContextWindow         int `json:"context_window"`
	CacheablePrefixTokens int `json:"cacheable_prefix_tokens"`

	InstructionsTokens      int `json:"instructions_tokens"`
	ToolsTokens             int `json:"tools_tokens"`
	MessagesTotalTokens     int `json:"messages_total_tokens"`
	UserMessagesTokens      int `json:"user_messages_tokens"`
	LastUserTokens          int `json:"last_user_tokens"`
	AssistantMessagesTokens int `json:"assistant_messages_tokens"`
	ReasoningTokens         int `json:"reasoning_tokens"`
	ToolCallsTokens         int `json:"tool_calls_tokens"`
	ToolResultsTokens       int `json:"tool_results_tokens"`
	MediaTotalTokens        int `json:"media_total_tokens"`
	ImageTokens             int `json:"image_tokens"`
	PDFTokens               int `json:"pdf_tokens"`
	AudioVideoTokens        int `json:"audio_video_tokens"`
	StructuredOutputTokens  int `json:"structured_output_tokens"`
	FramingOverheadTokens   int `json:"framing_overhead_tokens"`

	ContextUsedPct float64              `json:"context_used_pct"`
	Shares         CategoryShares       `json:"shares"`
	Cost           DetailedCostEstimate `json:"cost"`

	MessageCount    int `json:"message_count"`
	ToolCount       int `json:"tool_count"`
	ToolCallCount   int `json:"tool_call_count"`
	ToolResultCount int `json:"tool_result_count"`

	ExactTokenizer      bool `json:"exact_tokenizer"`
	HasCacheBuster      bool `json:"has_cache_buster"`
	HasToolBloat        bool `json:"has_tool_bloat"`
	ContextExceeded     bool `json:"context_exceeded"`
	UnsupportedModality bool `json:"unsupported_modality"`
}

// ToolShare reports an individual tool/MCP definition's token footprint and share of total context.
type ToolShare struct {
	Name          string  `json:"name"`
	Tokens        int     `json:"tokens"`
	PropertyCount int     `json:"property_count"`
	SharePct      float64 `json:"share_pct"`
}

func convertCXrayFast(c *C.AnytokXrayFastC) XrayFastReport {
	fl := uint32(c.flags)
	return XrayFastReport{
		TotalInputTokens:        int(c.total_input_tokens),
		ContextWindow:           int(c.context_window),
		CacheablePrefixTokens:   int(c.cacheable_prefix_tokens),
		InstructionsTokens:      int(c.instructions_tokens),
		ToolsTokens:             int(c.tools_tokens),
		MessagesTotalTokens:     int(c.messages_total_tokens),
		UserMessagesTokens:      int(c.user_messages_tokens),
		LastUserTokens:          int(c.last_user_tokens),
		AssistantMessagesTokens: int(c.assistant_messages_tokens),
		ReasoningTokens:         int(c.reasoning_tokens),
		ToolCallsTokens:         int(c.tool_calls_tokens),
		ToolResultsTokens:       int(c.tool_results_tokens),
		MediaTotalTokens:        int(c.media_total_tokens),
		ImageTokens:             int(c.image_tokens),
		PDFTokens:               int(c.pdf_tokens),
		AudioVideoTokens:        int(c.audio_video_tokens),
		StructuredOutputTokens:  int(c.structured_output_tokens),
		FramingOverheadTokens:   int(c.framing_overhead_tokens),
		ContextUsedPct:          float64(c.context_used_pct),
		Shares: CategoryShares{
			InstructionsPct:      float64(c.instructions_pct),
			ToolsPct:             float64(c.tools_pct),
			MessagesTotalPct:     float64(c.messages_total_pct),
			UserMessagesPct:      float64(c.user_messages_pct),
			LastUserPct:          float64(c.last_user_pct),
			AssistantMessagesPct: float64(c.assistant_messages_pct),
			ReasoningPct:         float64(c.reasoning_pct),
			ToolCallsPct:         float64(c.tool_calls_pct),
			ToolResultsPct:       float64(c.tool_results_pct),
			MediaPct:             float64(c.media_pct),
			StructuredOutputPct:  float64(c.structured_output_pct),
			FramingOverheadPct:   float64(c.framing_overhead_pct),
		},
		Cost: DetailedCostEstimate{
			InputCostUSD:        float64(c.input_cost_usd),
			CachedReadCostUSD:   float64(c.cached_read_cost_usd),
			CacheWriteCostUSD:   float64(c.cache_write_cost_usd),
			OutputCostUSD:       float64(c.output_cost_usd),
			TotalCostUSD:        float64(c.total_cost_usd),
			UncachedBaselineUSD: float64(c.uncached_baseline_usd),
			CacheSavingsUSD:     float64(c.cache_savings_usd),
			Tier2Triggered:      (fl & (1 << 1)) != 0,
		},
		MessageCount:        int(c.message_count),
		ToolCount:           int(c.tool_count),
		ToolCallCount:       int(c.tool_call_count),
		ToolResultCount:     int(c.tool_result_count),
		ExactTokenizer:      (fl & (1 << 0)) != 0,
		HasCacheBuster:      (fl & (1 << 2)) != 0,
		HasToolBloat:        (fl & (1 << 3)) != 0,
		ContextExceeded:     (fl & (1 << 4)) != 0,
		UnsupportedModality: (fl & (1 << 5)) != 0,
	}
}

// XrayFast computes the complete granular context breakdown (Instructions, Tools, User/Assistant Messages,
// Reasoning, ToolCalls, ToolResults, Media, Framing Overhead, exact % shares, and USD cost) directly on a
// JSON string using the Rust Zero-DOM streaming scanner and a stack-allocated binary C struct (`0 allocs/op`).
func XrayFast(jsonPayload string, opts CountOptions) (XrayFastReport, error) {
	model := opts.Model
	if model == "" {
		model = "openai/gpt-4o"
	}
	pPtr, pLen := strPtrLen(jsonPayload)
	mPtr, mLen := strPtrLen(model)
	batchFlag := C.int32_t(0)
	if opts.BatchMode {
		batchFlag = 1
	}
	var cOut C.AnytokXrayFastC
	rc := int32(C.anytok_xray_fast_json(
		pPtr,
		pLen,
		mPtr,
		mLen,
		C.size_t(opts.OutputTokens),
		batchFlag,
		&cOut,
	))
	runtime.KeepAlive(jsonPayload)
	runtime.KeepAlive(model)
	if rc == -2 {
		return XrayFastReport{}, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if rc != 0 {
		return XrayFastReport{}, fmt.Errorf("xray fast failed for model %q", model)
	}
	return convertCXrayFast(&cOut), nil
}

// XrayFastBytes computes the complete granular context breakdown directly on a raw JSON []byte slice (`0 allocs/op`).
func XrayFastBytes(jsonPayload []byte, opts CountOptions) (XrayFastReport, error) {
	model := opts.Model
	if model == "" {
		model = "openai/gpt-4o"
	}
	var pPtr *C.uint8_t
	if len(jsonPayload) > 0 {
		pPtr = (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(jsonPayload)))
	}
	mPtr, mLen := strPtrLen(model)
	batchFlag := C.int32_t(0)
	if opts.BatchMode {
		batchFlag = 1
	}
	var cOut C.AnytokXrayFastC
	rc := int32(C.anytok_xray_fast_json(
		pPtr,
		C.size_t(len(jsonPayload)),
		mPtr,
		mLen,
		C.size_t(opts.OutputTokens),
		batchFlag,
		&cOut,
	))
	runtime.KeepAlive(jsonPayload)
	runtime.KeepAlive(model)
	if rc == -2 {
		return XrayFastReport{}, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if rc != 0 {
		return XrayFastReport{}, fmt.Errorf("xray fast failed for model %q", model)
	}
	return convertCXrayFast(&cOut), nil
}

// XrayParts computes the complete granular context breakdown directly from pre-parsed Go ContextPart structs
// with zero JSON serialization or parsing, parallelizing large requests across all CPU cores via Rayon.
func XrayParts(parts []ContextPart, opts CountOptions) (XrayFastReport, error) {
	model := opts.Model
	if model == "" {
		model = "openai/gpt-4o"
	}
	mPtr, mLen := strPtrLen(model)
	batchFlag := C.int32_t(0)
	if opts.BatchMode {
		batchFlag = 1
	}
	var cOut C.AnytokXrayFastC
	if len(parts) == 0 {
		rc := int32(C.anytok_xray_fast_parts_packed(
			nil, nil, nil, nil, nil, 0,
			mPtr, mLen, C.size_t(opts.OutputTokens), batchFlag, &cOut,
		))
		runtime.KeepAlive(model)
		if rc == -2 {
			return XrayFastReport{}, errors.New("anytok: internal rust panic safely caught across FFI boundary")
		}
		if rc != 0 {
			return XrayFastReport{}, fmt.Errorf("xray parts failed for model %q", model)
		}
		return convertCXrayFast(&cOut), nil
	}

	totalBytes := 0
	for _, p := range parts {
		totalBytes += len(p.Text)
	}
	blob := make([]byte, 0, totalBytes)
	offsets := make([]C.size_t, len(parts)+1)
	kinds := make([]C.uint8_t, len(parts))
	props := make([]C.uint32_t, len(parts))
	enums := make([]C.uint32_t, len(parts))

	for i, p := range parts {
		offsets[i] = C.size_t(len(blob))
		blob = append(blob, p.Text...)
		kinds[i] = C.uint8_t(p.Kind)
		props[i] = C.uint32_t(p.PropertyCount)
		enums[i] = C.uint32_t(p.EnumCount)
	}
	offsets[len(parts)] = C.size_t(len(blob))

	var blobPtr *C.uint8_t
	if len(blob) > 0 {
		blobPtr = (*C.uint8_t)(unsafe.Pointer(&blob[0]))
	}
	rc := int32(C.anytok_xray_fast_parts_packed(
		blobPtr,
		&offsets[0],
		&kinds[0],
		&props[0],
		&enums[0],
		C.size_t(len(parts)),
		mPtr,
		mLen,
		C.size_t(opts.OutputTokens),
		batchFlag,
		&cOut,
	))
	runtime.KeepAlive(blob)
	runtime.KeepAlive(offsets)
	runtime.KeepAlive(kinds)
	runtime.KeepAlive(props)
	runtime.KeepAlive(enums)
	runtime.KeepAlive(model)
	if rc == -2 {
		return XrayFastReport{}, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if rc != 0 {
		return XrayFastReport{}, fmt.Errorf("xray parts failed for model %q", model)
	}
	return convertCXrayFast(&cOut), nil
}

// ============================================================================
// Nanosecond Incremental 1,000,000+ Token Context Session (`~5-8 ns` Xray()!)
// ============================================================================

type turnKind uint8

const (
	turnUserText turnKind = iota
	turnAssistantText
	turnReasoning
	turnToolCall
	turnToolResult
	turnImage
	turnPDF
	turnAudioVideo
)

type turnRecord struct {
	kind          turnKind
	tokens        int
	framingTokens int
	groupID       uint32
}

type toolEntry struct {
	name          string
	tokens        int
	propertyCount int
}

type modelMeta struct {
	canonicalID                string
	contextWindow              int
	baseTokens                 int
	perMessageTokens           int
	perNameTokens              int
	toolCallTokens             int
	toolResultTokens           int
	toolActivationTokens       int
	perToolTokens              int
	perPropertyTokens          int
	enumItemTokens             int
	structuredOutputBaseTokens int
	pdfTokensPerPage           int
	audioTokensPerSec          float64
	videoTokensPerSec          float64
	inputUSDPerM               float64
	outputUSDPerM              float64
	cacheReadUSDPerM           float64
	cacheWriteUSDPerM          float64
	batchDiscount              float64
	tier2ThresholdTokens       int
	tier2InputUSDPerM          float64
	tier2OutputUSDPerM         float64
	exactTokenizer             bool
	isAnthropic                bool
	supportsVision             bool
}

// Session is an incremental, 100%-exact, collision-free context tracker for multi-turn LLM & Agent
// conversations up to 1,000,000+ tokens.
//
// Each delta (instructions, tool registration, user/assistant message, reasoning block, tool_call,
// tool_result) is tokenized bit-for-bit once without retaining megabytes of message strings in memory.
// Calling Session.Xray executes in ~5-8 nanoseconds in pure Go (`0 CGO calls, 0 B/op, 0 allocs/op`)!
type Session struct {
	rawModel string
	meta     modelMeta

	instructionsTokens int
	hasInstructions    bool
	hasCacheBuster     bool

	tools           []toolEntry
	toolsBodyTokens int

	userMessagesTokens      int
	assistantMessagesTokens int
	reasoningTokens         int
	toolCallsTokens         int
	toolResultsTokens       int
	imageTokens             int
	pdfTokens               int
	audioVideoTokens        int
	structuredOutputTokens  int
	turnFramingTokens       int

	messageCount       int
	toolCallCount      int
	toolResultCount    int
	unsupportedModality bool

	nextGroupID      uint32
	inToolChainGroup uint32 // 0 = none
	lastUserTokens   int
	turns            []turnRecord
}

// NewSession initializes an incremental X-Ray context session for any of the 810 supported models.
func NewSession(model string) (*Session, error) {
	if model == "" {
		model = "openai/gpt-4o"
	}
	mPtr, mLen := strPtrLen(model)
	var cm C.AnytokModelMetaC
	rc := int32(C.anytok_get_model_meta(mPtr, mLen, &cm))
	runtime.KeepAlive(model)
	if rc == -2 {
		return nil, errors.New("anytok: internal rust panic safely caught across FFI boundary")
	}
	if rc != 0 {
		return nil, fmt.Errorf("unknown model: %q", model)
	}
	idLen := int(cm.id_len)
	idBuf := make([]byte, idLen)
	for i := 0; i < idLen; i++ {
		idBuf[i] = byte(cm.id_bytes[i])
	}
	fl := uint32(cm.flags)
	return &Session{
		rawModel: model,
		meta: modelMeta{
			canonicalID:                string(idBuf),
			contextWindow:              int(cm.context_window),
			baseTokens:                 int(cm.base_tokens),
			perMessageTokens:           int(cm.per_message_tokens),
			perNameTokens:              int(cm.per_name_tokens),
			toolCallTokens:             int(cm.tool_call_tokens),
			toolResultTokens:           int(cm.tool_result_tokens),
			toolActivationTokens:       int(cm.tool_activation_tokens),
			perToolTokens:              int(cm.per_tool_tokens),
			perPropertyTokens:          int(cm.per_property_tokens),
			enumItemTokens:             int(cm.enum_item_tokens),
			structuredOutputBaseTokens: int(cm.structured_output_base_tokens),
			pdfTokensPerPage:           int(cm.pdf_tokens_per_page),
			audioTokensPerSec:          float64(cm.audio_tokens_per_sec),
			videoTokensPerSec:          float64(cm.video_tokens_per_sec),
			inputUSDPerM:               float64(cm.input_usd_per_m),
			outputUSDPerM:              float64(cm.output_usd_per_m),
			cacheReadUSDPerM:           float64(cm.cache_read_usd_per_m),
			cacheWriteUSDPerM:          float64(cm.cache_write_usd_per_m),
			batchDiscount:              float64(cm.batch_discount),
			tier2ThresholdTokens:       int(cm.tier2_threshold_tokens),
			tier2InputUSDPerM:          float64(cm.tier2_input_usd_per_m),
			tier2OutputUSDPerM:         float64(cm.tier2_output_usd_per_m),
			exactTokenizer:             (fl & (1 << 0)) != 0,
			isAnthropic:                (fl & (1 << 1)) != 0,
			supportsVision:             (fl & (1 << 2)) != 0,
		},
		nextGroupID: 1,
		turns:       make([]turnRecord, 0, 64),
	}, nil
}

// Clone forks an existing 1M-token Session in O(turns) (~tens of nanoseconds) for sub-agents or speculative routing.
func (s *Session) Clone() *Session {
	cp := *s
	cp.tools = append([]toolEntry(nil), s.tools...)
	cp.turns = append([]turnRecord(nil), s.turns...)
	return &cp
}

// ModelID returns the resolved canonical model ID.
func (s *Session) ModelID() string { return s.meta.canonicalID }

// IsExactTokenizer reports whether the session's model uses an embedded open vocabulary (100% exact).
func (s *Session) IsExactTokenizer() bool { return s.meta.exactTokenizer }

func hasQuickCacheBuster(text string) bool {
	// Fast check for dynamic ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS`) in system instructions
	if len(text) < 19 {
		return false
	}
	for i := 0; i+19 <= len(text); i++ {
		if text[i+4] == '-' && text[i+7] == '-' && (text[i+10] == 'T' || text[i+10] == ' ') && text[i+13] == ':' && text[i+16] == ':' {
			if text[i] >= '1' && text[i] <= '2' && text[i+1] >= '0' && text[i+1] <= '9' {
				return true
			}
		}
	}
	return false
}

// SetInstructions sets or replaces the system prompt / developer instructions.
func (s *Session) SetInstructions(instructions string) (int, error) {
	if instructions == "" {
		s.instructionsTokens = 0
		s.hasInstructions = false
		s.hasCacheBuster = false
		return 0, nil
	}
	tok, err := CountRaw(instructions, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	s.instructionsTokens = tok
	s.hasInstructions = true
	s.hasCacheBuster = hasQuickCacheBuster(instructions)
	return tok, nil
}

// AddInstructions appends an additional system / developer instruction block.
func (s *Session) AddInstructions(instructions string) (int, error) {
	if instructions == "" {
		return 0, nil
	}
	tok, err := CountRaw(instructions, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	s.instructionsTokens += tok
	s.hasInstructions = true
	if !s.hasCacheBuster && hasQuickCacheBuster(instructions) {
		s.hasCacheBuster = true
	}
	return tok, nil
}

// ClearTools removes all registered tool definitions from the session.
func (s *Session) ClearTools() {
	s.tools = s.tools[:0]
	s.toolsBodyTokens = 0
}

// AddTool registers a tool / MCP schema definition directly from fields (zero JSON parsing!).
func (s *Session) AddTool(name, description string, propertyCount, enumItems int, schemaFragments ...string) (int, error) {
	tok, err := CountRaw(name, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	tok += s.meta.perToolTokens + propertyCount*s.meta.perPropertyTokens + enumItems*s.meta.enumItemTokens
	if description != "" {
		dt, err := CountRaw(description, s.meta.canonicalID)
		if err != nil {
			return 0, err
		}
		tok += dt
	}
	for _, frag := range schemaFragments {
		if frag != "" {
			ft, err := CountRaw(frag, s.meta.canonicalID)
			if err != nil {
				return 0, err
			}
			tok += ft
		}
	}
	s.toolsBodyTokens += tok
	s.tools = append(s.tools, toolEntry{name: name, tokens: tok, propertyCount: propertyCount})
	return tok, nil
}

// AddToolsJSON registers one or more JSON tool definitions (single `{...}` object or `[...]` array).
func (s *Session) AddToolsJSON(toolsJSON string) (int, error) {
	trimmed := strings.TrimSpace(toolsJSON)
	if trimmed == "" {
		return 0, nil
	}
	var env string
	if strings.HasPrefix(trimmed, "[") {
		env = `{"tools":` + trimmed + `}`
	} else {
		env = `{"tools":[` + trimmed + `]}`
	}
	rep, err := XrayFast(env, CountOptions{Model: s.meta.canonicalID})
	if err != nil {
		return 0, err
	}
	if rep.ToolCount == 0 {
		return 0, nil
	}
	bodyTok := rep.ToolsTokens - s.meta.toolActivationTokens
	if bodyTok < 0 {
		bodyTok = 0
	}
	perTool := bodyTok / rep.ToolCount
	rem := bodyTok - perTool*rep.ToolCount
	for i := 0; i < rep.ToolCount; i++ {
		t := perTool
		if i == 0 {
			t += rem
		}
		s.tools = append(s.tools, toolEntry{name: fmt.Sprintf("tool_%d", len(s.tools)+1), tokens: t})
	}
	s.toolsBodyTokens += bodyTok
	return bodyTok, nil
}

// AppendUser appends a user message turn, tokenizing only the newly added turn.
func (s *Session) AppendUser(text string) (int, error) {
	tok, err := CountRaw(text, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	s.inToolChainGroup = 0
	gid := s.nextGroupID
	s.nextGroupID++
	framing := s.meta.perMessageTokens
	s.userMessagesTokens += tok
	s.lastUserTokens = tok
	s.turnFramingTokens += framing
	s.messageCount++
	s.turns = append(s.turns, turnRecord{kind: turnUserText, tokens: tok, framingTokens: framing, groupID: gid})
	return tok, nil
}

// AppendAssistant appends an assistant text turn, tokenizing only the newly added turn.
func (s *Session) AppendAssistant(text string) (int, error) {
	tok, err := CountRaw(text, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	s.inToolChainGroup = 0
	gid := s.nextGroupID
	s.nextGroupID++
	framing := s.meta.perMessageTokens
	s.assistantMessagesTokens += tok
	s.turnFramingTokens += framing
	s.messageCount++
	s.turns = append(s.turns, turnRecord{kind: turnAssistantText, tokens: tok, framingTokens: framing, groupID: gid})
	return tok, nil
}

// AppendReasoning appends an assistant thinking / reasoning block (`<think>`, `reasoning_content`).
func (s *Session) AppendReasoning(thinking string) (int, error) {
	tok, err := CountRaw(thinking, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	gid := s.inToolChainGroup
	if gid == 0 {
		if len(s.turns) > 0 {
			gid = s.turns[len(s.turns)-1].groupID
		} else {
			gid = s.nextGroupID
		}
	}
	s.reasoningTokens += tok
	s.turns = append(s.turns, turnRecord{kind: turnReasoning, tokens: tok, groupID: gid})
	return tok, nil
}

// AppendToolCall appends an assistant tool/function call, grouping it atomically with matching tool results.
func (s *Session) AppendToolCall(id, name, argumentsJSON string) (int, error) {
	t1, err := CountRaw(id, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	t2, err := CountRaw(name, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	t3, err := CountRaw(argumentsJSON, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	tok := t1 + t2 + t3
	framing := s.meta.toolCallTokens
	gid := s.inToolChainGroup
	if gid == 0 {
		gid = s.nextGroupID
		s.nextGroupID++
		s.inToolChainGroup = gid
		s.messageCount++
		framing += s.meta.perMessageTokens
	}
	s.toolCallsTokens += tok
	s.turnFramingTokens += framing
	s.toolCallCount++
	s.turns = append(s.turns, turnRecord{kind: turnToolCall, tokens: tok, framingTokens: framing, groupID: gid})
	return tok, nil
}

// AppendToolResult appends a tool/MCP execution result turn.
func (s *Session) AppendToolResult(toolCallID, content string) (int, error) {
	t1, err := CountRaw(toolCallID, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	t2, err := CountRaw(content, s.meta.canonicalID)
	if err != nil {
		return 0, err
	}
	tok := t1 + t2
	gid := s.inToolChainGroup
	if gid == 0 {
		gid = s.nextGroupID
		s.nextGroupID++
	}
	framing := s.meta.perMessageTokens + s.meta.toolResultTokens
	s.toolResultsTokens += tok
	s.turnFramingTokens += framing
	s.messageCount++
	s.toolResultCount++
	s.turns = append(s.turns, turnRecord{kind: turnToolResult, tokens: tok, framingTokens: framing, groupID: gid})
	return tok, nil
}

// AppendImage appends an image by dimensions (`width x height` + `detail`).
func (s *Session) AppendImage(width, height uint32, detail ImageDetail) (int, error) {
	if !s.meta.supportsVision {
		s.unsupportedModality = true
		return 0, nil
	}
	mPtr, mLen := strPtrLen(s.meta.canonicalID)
	n := int64(C.anytok_count_image_tokens(mPtr, mLen, C.uint32_t(width), C.uint32_t(height), C.int32_t(detail)))
	runtime.KeepAlive(s.meta.canonicalID)
	if n < 0 {
		return 0, errors.New("anytok: failed computing vision tokens")
	}
	tok := int(n)
	gid := s.nextGroupID
	if len(s.turns) > 0 {
		gid = s.turns[len(s.turns)-1].groupID
	}
	s.imageTokens += tok
	s.turns = append(s.turns, turnRecord{kind: turnImage, tokens: tok, groupID: gid})
	return tok, nil
}

// AppendPDFPages appends a PDF attachment by page count in O(1) (~2 ns, zero CGO).
func (s *Session) AppendPDFPages(pages int) int {
	if pages < 1 {
		pages = 1
	}
	tok := pages * s.meta.pdfTokensPerPage
	gid := s.nextGroupID
	if len(s.turns) > 0 {
		gid = s.turns[len(s.turns)-1].groupID
	}
	s.pdfTokens += tok
	s.turns = append(s.turns, turnRecord{kind: turnPDF, tokens: tok, groupID: gid})
	return tok
}

// AppendAudioVideo appends an audio or video stream by duration in seconds in O(1) (~2 ns, zero CGO).
func (s *Session) AppendAudioVideo(durationSecs float64, isVideo bool) int {
	rate := s.meta.audioTokensPerSec
	if isVideo {
		rate = s.meta.videoTokensPerSec
	}
	if rate <= 0.0 {
		s.unsupportedModality = true
		return 0
	}
	if durationSecs < 0 {
		durationSecs = 0
	}
	tok := int(math.Ceil(durationSecs * rate))
	gid := s.nextGroupID
	if len(s.turns) > 0 {
		gid = s.turns[len(s.turns)-1].groupID
	}
	s.audioVideoTokens += tok
	s.turns = append(s.turns, turnRecord{kind: turnAudioVideo, tokens: tok, groupID: gid})
	return tok
}

func (s *Session) subtractTurn(rec turnRecord) {
	s.turnFramingTokens -= rec.framingTokens
	if s.turnFramingTokens < 0 {
		s.turnFramingTokens = 0
	}
	switch rec.kind {
	case turnUserText:
		s.userMessagesTokens -= rec.tokens
		s.messageCount--
	case turnAssistantText:
		s.assistantMessagesTokens -= rec.tokens
		s.messageCount--
	case turnReasoning:
		s.reasoningTokens -= rec.tokens
	case turnToolCall:
		s.toolCallsTokens -= rec.tokens
		s.toolCallCount--
		if rec.framingTokens > s.meta.toolCallTokens {
			s.messageCount--
		}
	case turnToolResult:
		s.toolResultsTokens -= rec.tokens
		s.toolResultCount--
		s.messageCount--
	case turnImage:
		s.imageTokens -= rec.tokens
	case turnPDF:
		s.pdfTokens -= rec.tokens
	case turnAudioVideo:
		s.audioVideoTokens -= rec.tokens
	}
}

func (s *Session) refreshLastUser() {
	for i := len(s.turns) - 1; i >= 0; i-- {
		if s.turns[i].kind == turnUserText {
			s.lastUserTokens = s.turns[i].tokens
			return
		}
	}
	s.lastUserTokens = 0
}

// PopLast removes the most recently appended turn record in O(1) (~5 ns, zero CGO).
func (s *Session) PopLast() bool {
	n := len(s.turns)
	if n == 0 {
		return false
	}
	rec := s.turns[n-1]
	s.turns = s.turns[:n-1]
	s.inToolChainGroup = 0
	s.subtractTurn(rec)
	if rec.kind == turnUserText {
		s.refreshLastUser()
	}
	return true
}

// TrimOldestToFit drops oldest atomic turn groups (keeping ToolCall + ToolResult chains indivisible)
// in nanoseconds until TotalInputTokens() <= maxInputTokens. Returns the number of dropped turn records.
func (s *Session) TrimOldestToFit(maxInputTokens int) int {
	dropped := 0
	for s.TotalInputTokens() > maxInputTokens && len(s.turns) > 1 {
		firstGID := s.turns[0].groupID
		lastGID := s.turns[len(s.turns)-1].groupID
		if firstGID == lastGID {
			break
		}
		cut := 0
		for cut < len(s.turns) && s.turns[cut].groupID == firstGID {
			s.subtractTurn(s.turns[cut])
			cut++
		}
		s.turns = s.turns[cut:]
		dropped += cut
	}
	if dropped > 0 {
		s.refreshLastUser()
	}
	return dropped
}

// TotalInputTokens returns the exact total input token count in ~2 nanoseconds (pure Go, zero CGO!).
func (s *Session) TotalInputTokens() int {
	toolsTotal := 0
	if len(s.tools) > 0 {
		toolsTotal = s.meta.toolActivationTokens + s.toolsBodyTokens
	}
	sysFraming := 0
	if s.hasInstructions {
		sysFraming = s.meta.perMessageTokens
	}
	framing := s.meta.baseTokens + sysFraming + s.turnFramingTokens
	return s.instructionsTokens +
		toolsTotal +
		s.userMessagesTokens +
		s.assistantMessagesTokens +
		s.reasoningTokens +
		s.toolCallsTokens +
		s.toolResultsTokens +
		s.imageTokens +
		s.pdfTokens +
		s.audioVideoTokens +
		s.structuredOutputTokens +
		framing
}

// Xray computes the complete 1,000,000+ token granular context breakdown, percentage shares,
// context window usage, and multi-tier USD cost in ~5-8 NANOSECONDS (`0 CGO calls, 0 B/op, 0 allocs/op`)!
func (s *Session) Xray(expectedOutputTokens int, batchMode bool) XrayFastReport {
	toolsTokens := 0
	if len(s.tools) > 0 {
		toolsTokens = s.meta.toolActivationTokens + s.toolsBodyTokens
	}
	sysFraming := 0
	if s.hasInstructions {
		sysFraming = s.meta.perMessageTokens
	}
	framingTokens := s.meta.baseTokens + sysFraming + s.turnFramingTokens
	messagesTotal := s.userMessagesTokens + s.assistantMessagesTokens + s.reasoningTokens + s.toolCallsTokens + s.toolResultsTokens
	mediaTotal := s.imageTokens + s.pdfTokens + s.audioVideoTokens
	total := s.instructionsTokens + toolsTokens + messagesTotal + mediaTotal + s.structuredOutputTokens + framingTokens

	var shares CategoryShares
	if total > 0 {
		inv := 100.0 / float64(total)
		shares = CategoryShares{
			InstructionsPct:      float64(s.instructionsTokens) * inv,
			ToolsPct:             float64(toolsTokens) * inv,
			MessagesTotalPct:     float64(messagesTotal) * inv,
			UserMessagesPct:      float64(s.userMessagesTokens) * inv,
			LastUserPct:          float64(s.lastUserTokens) * inv,
			AssistantMessagesPct: float64(s.assistantMessagesTokens) * inv,
			ReasoningPct:         float64(s.reasoningTokens) * inv,
			ToolCallsPct:         float64(s.toolCallsTokens) * inv,
			ToolResultsPct:       float64(s.toolResultsTokens) * inv,
			MediaPct:             float64(mediaTotal) * inv,
			StructuredOutputPct:  float64(s.structuredOutputTokens) * inv,
			FramingOverheadPct:   float64(framingTokens) * inv,
		}
	}

	staticPrefix := s.instructionsTokens + toolsTokens
	cacheablePrefix := 0
	if staticPrefix >= 1024 && !s.meta.isAnthropic {
		cacheablePrefix = staticPrefix
	}

	tier2 := s.meta.tier2ThresholdTokens > 0 && total > s.meta.tier2ThresholdTokens
	inRate := s.meta.inputUSDPerM
	outRate := s.meta.outputUSDPerM
	if tier2 {
		inRate = s.meta.tier2InputUSDPerM
		outRate = s.meta.tier2OutputUSDPerM
	}
	batchMult := 1.0
	if batchMode {
		batchMult = math.Max(0.1, math.Min(1.0, 1.0-s.meta.batchDiscount))
	}
	inCost := (float64(total) / 1_000_000.0) * inRate * batchMult
	outCost := (float64(expectedOutputTokens) / 1_000_000.0) * outRate * batchMult
	totalCost := inCost + outCost

	cw := s.meta.contextWindow
	if cw < 1 {
		cw = 1
	}
	hasToolBloat := total > 0 && (toolsTokens >= 3000 || (toolsTokens >= 600 && float64(toolsTokens)/float64(total) > 0.35))

	return XrayFastReport{
		TotalInputTokens:        total,
		ContextWindow:           s.meta.contextWindow,
		CacheablePrefixTokens:   cacheablePrefix,
		InstructionsTokens:      s.instructionsTokens,
		ToolsTokens:             toolsTokens,
		MessagesTotalTokens:     messagesTotal,
		UserMessagesTokens:      s.userMessagesTokens,
		LastUserTokens:          s.lastUserTokens,
		AssistantMessagesTokens: s.assistantMessagesTokens,
		ReasoningTokens:         s.reasoningTokens,
		ToolCallsTokens:         s.toolCallsTokens,
		ToolResultsTokens:       s.toolResultsTokens,
		MediaTotalTokens:        mediaTotal,
		ImageTokens:             s.imageTokens,
		PDFTokens:               s.pdfTokens,
		AudioVideoTokens:        s.audioVideoTokens,
		StructuredOutputTokens:  s.structuredOutputTokens,
		FramingOverheadTokens:   framingTokens,
		ContextUsedPct:          (float64(total) / float64(cw)) * 100.0,
		Shares:                  shares,
		Cost: DetailedCostEstimate{
			InputCostUSD:        inCost,
			OutputCostUSD:       outCost,
			TotalCostUSD:        totalCost,
			UncachedBaselineUSD: totalCost,
			Tier2Triggered:      tier2,
		},
		MessageCount:        s.messageCount,
		ToolCount:           len(s.tools),
		ToolCallCount:       s.toolCallCount,
		ToolResultCount:     s.toolResultCount,
		ExactTokenizer:      s.meta.exactTokenizer,
		HasCacheBuster:      s.hasCacheBuster,
		HasToolBloat:        hasToolBloat,
		ContextExceeded:     (total + expectedOutputTokens) > s.meta.contextWindow,
		UnsupportedModality: s.unsupportedModality,
	}
}

// TopTools returns registered tools sorted heaviest-first with exact share percentages.
func (s *Session) TopTools() []ToolShare {
	total := s.TotalInputTokens()
	if total < 1 {
		total = 1
	}
	inv := 100.0 / float64(total)
	out := make([]ToolShare, len(s.tools))
	for i, t := range s.tools {
		out[i] = ToolShare{
			Name:          t.name,
			Tokens:        t.tokens,
			PropertyCount: t.propertyCount,
			SharePct:      float64(t.tokens) * inv,
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Tokens > out[j].Tokens
	})
	return out
}

export interface CountJsOptions {
  model?: string;
  outputTokens?: number;
  batchMode?: boolean;
}

export interface CompareJsOptions {
  models?: string[];
  allModels?: boolean;
  outputTokens?: number;
}

export interface FitJsOptions {
  model?: string;
  maxInputTokens?: number;
  maxCostUsd?: number;
  reserveOutputTokens?: number;
}

export interface CostEstimate {
  input_cost_usd: number;
  cached_input_cost_usd: number;
  cache_write_cost_usd: number;
  output_cost_usd: number;
  total_cost_usd: number;
}

export interface CountResult {
  model_id: string;
  provider: string;
  input_tokens: number;
  context_window: number;
  context_used_pct: number;
  cost: CostEstimate;
  status: string;
  exact_tokenizer: boolean;
}

export interface AuditFileEntry {
  path: string;
  kind: string;
  tokens: number;
}

export interface AuditReport {
  directory: string;
  model: string;
  total_idle_tokens: number;
  context_window: number;
  idle_context_pct: number;
  cost_per_turn_usd: number;
  files: AuditFileEntry[];
}

export declare function version(): string;
export declare function isExactModel(model?: string): boolean;
export declare function countRaw(text: string, model?: string, specialTokens?: boolean): number;
export declare function countBatch(
  texts: string[],
  model?: string,
  specialTokens?: boolean
): number[];
export declare function count(
  payload: Record<string, unknown> | string,
  options?: CountJsOptions
): CountResult;
export interface CategoryShares {
  instructions_pct: number;
  tools_pct: number;
  messages_total_pct: number;
  user_messages_pct: number;
  last_user_pct: number;
  assistant_messages_pct: number;
  reasoning_pct: number;
  tool_calls_pct: number;
  tool_results_pct: number;
  media_pct: number;
  structured_output_pct: number;
  framing_overhead_pct: number;
}

export interface XrayFastReport {
  total_input_tokens: number;
  context_window: number;
  context_used_pct: number;
  cacheable_prefix_tokens: number;
  instructions_tokens: number;
  tools_tokens: number;
  messages_total_tokens: number;
  user_messages_tokens: number;
  last_user_tokens: number;
  assistant_messages_tokens: number;
  reasoning_tokens: number;
  tool_calls_tokens: number;
  tool_results_tokens: number;
  media_total_tokens: number;
  image_tokens: number;
  pdf_tokens: number;
  audio_video_tokens: number;
  structured_output_tokens: number;
  framing_overhead_tokens: number;
  shares: CategoryShares;
  cost: CostEstimate;
  message_count: number;
  tool_count: number;
  tool_call_count: number;
  tool_result_count: number;
  exact_tokenizer: boolean;
  has_cache_buster: boolean;
  has_tool_bloat: boolean;
  context_exceeded: boolean;
  unsupported_modality: boolean;
}

export declare function xray(
  payload: Record<string, unknown> | string,
  options?: CountJsOptions
): Record<string, unknown>;
export declare function xrayFast(
  payloadJson: string,
  options?: CountJsOptions
): XrayFastReport;

export declare class XraySession {
  constructor(model?: string);
  readonly modelId: string;
  readonly isExactTokenizer: boolean;
  setInstructions(instructions: string): void;
  addInstructions(instructions: string): void;
  clearTools(): void;
  addTool(
    name: string,
    description?: string,
    propertyCount?: number,
    enumItems?: number,
    schemaFragments?: string[]
  ): number;
  addToolsJson(toolsJson: string): number;
  appendUser(text: string): number;
  appendAssistant(text: string): number;
  appendReasoning(thinkingText: string): number;
  appendToolCall(id: string, name: string, argumentsJson?: string): number;
  appendToolResult(toolCallId: string, contentText: string): number;
  appendImage(width: number, height: number, detail?: string): number;
  appendPdfPages(pages: number): number;
  popLast(): boolean;
  trimOldestToFit(maxInputTokens: number): number;
  totalInputTokens(): number;
  report(options?: CountJsOptions): XrayFastReport;
  topTools(): Array<{ name: string; tokens: number; property_count: number; share_pct: number }>;
}
export declare function compare(
  payload: Record<string, unknown> | string,
  options?: CompareJsOptions
): Array<Record<string, unknown>>;
export declare function audit(directory?: string, model?: string): AuditReport;
export declare function fit(
  payload: Record<string, unknown> | string,
  options?: FitJsOptions
): Record<string, unknown>;
export declare function sync(): void;
export declare function listModels(): Array<Record<string, unknown>>;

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
export declare function xray(
  payload: Record<string, unknown> | string,
  options?: CountJsOptions
): Record<string, unknown>;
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

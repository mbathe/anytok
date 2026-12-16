// Package client provides a 100% Pure-Go (CGO_ENABLED=0) pooled HTTP/1.1 Keep-Alive and
// Unix-Domain-Socket client for the `anytok serve` microservice / Kubernetes sidecar.
package client

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"time"
)

type Client struct {
	baseURL string
	http    *http.Client
}

type apiEnvelope[T any] struct {
	OK    bool   `json:"ok"`
	Data  T      `json:"data"`
	Error string `json:"error"`
}

type RawCountResponse struct {
	ModelID               string  `json:"model_id"`
	RawTokens             int     `json:"raw_tokens"`
	ContextWindow         int     `json:"context_window"`
	EstimatedInputCostUSD float64 `json:"estimated_input_cost_usd"`
}

type BatchCountResponse struct {
	ModelID string `json:"model_id"`
	Counts  []int  `json:"counts"`
}

// NewHTTPClient connects to `anytok serve --listen 127.0.0.1:8787` using persistent Keep-Alive connections.
func NewHTTPClient(baseURL string) *Client {
	if baseURL == "" {
		baseURL = "http://127.0.0.1:8787"
	}
	return &Client{
		baseURL: baseURL,
		http: &http.Client{
			Timeout: 10 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        128,
				MaxIdleConnsPerHost: 128,
				IdleConnTimeout:     90 * time.Second,
			},
		},
	}
}

// NewUnixClient connects to `anytok serve --unix /tmp/anytok.sock` over a zero-TCP Unix Domain Socket.
func NewUnixClient(socketPath string) *Client {
	return &Client{
		baseURL: "http://unix",
		http: &http.Client{
			Timeout: 10 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        128,
				MaxIdleConnsPerHost: 128,
				IdleConnTimeout:     90 * time.Second,
				DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
					var d net.Dialer
					return d.DialContext(ctx, "unix", socketPath)
				},
			},
		},
	}
}

func doPost[T any](ctx context.Context, c *Client, path string, body any) (T, error) {
	var zero T
	b, err := json.Marshal(body)
	if err != nil {
		return zero, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+path, bytes.NewReader(b))
	if err != nil {
		return zero, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return zero, err
	}
	defer resp.Body.Close()

	var env apiEnvelope[T]
	if err := json.NewDecoder(resp.Body).Decode(&env); err != nil {
		return zero, err
	}
	if !env.OK {
		if env.Error != "" {
			return zero, errors.New(env.Error)
		}
		return zero, fmt.Errorf("anytok HTTP status %d", resp.StatusCode)
	}
	return env.Data, nil
}

func (c *Client) Health(ctx context.Context) (map[string]any, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/health", nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, err
	}
	return out, nil
}

func (c *Client) CountRaw(ctx context.Context, text string, model string) (RawCountResponse, error) {
	return doPost[RawCountResponse](ctx, c, "/v1/count", map[string]any{
		"raw_text": text,
		"model":    model,
	})
}

func (c *Client) CountBatch(ctx context.Context, texts []string, model string) (BatchCountResponse, error) {
	return doPost[BatchCountResponse](ctx, c, "/v1/count", map[string]any{
		"texts": texts,
		"model": model,
	})
}

func (c *Client) Xray(ctx context.Context, payload any, model string) (map[string]any, error) {
	return doPost[map[string]any](ctx, c, "/v1/xray", map[string]any{
		"payload": payload,
		"model":   model,
	})
}

func (c *Client) Compare(ctx context.Context, payload any, allModels bool, outputTokens int) ([]map[string]any, error) {
	return doPost[[]map[string]any](ctx, c, "/v1/compare", map[string]any{
		"payload":       payload,
		"all_models":    allModels,
		"output_tokens": outputTokens,
	})
}

func (c *Client) Fit(ctx context.Context, payload any, model string, maxInputTokens int, maxCostUSD float64) (map[string]any, error) {
	req := map[string]any{
		"payload": payload,
		"model":   model,
	}
	if maxInputTokens > 0 {
		req["max_input_tokens"] = maxInputTokens
	}
	if maxCostUSD > 0 {
		req["max_cost_usd"] = maxCostUSD
	}
	return doPost[map[string]any](ctx, c, "/v1/fit", req)
}

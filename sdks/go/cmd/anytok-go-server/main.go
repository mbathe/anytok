// Command anytok-go-server demonstrates embedding anytok statically inside a Go 1.27.4 HTTP gateway
// (zero external .so files, zero network downloads, <9 us per 4 KB prompt, 0 allocs/op on CountRaw).
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"runtime"
	"time"

	anytok "github.com/mbathe/anytok/sdks/go"
)

type rawCountReq struct {
	Text   string   `json:"text"`
	Texts  []string `json:"texts"`
	Model  string   `json:"model"`
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func main() {
	addr := flag.String("listen", "127.0.0.1:8090", "HTTP listen address")
	preload := flag.Bool("preload", false, "Pre-warm all 49 embedded official vocabularies at startup")
	check := flag.Bool("self-test", false, "Run self-test and print Go + anytok build info then exit")
	flag.Parse()

	if *preload {
		anytok.Sync()
	}

	if *check {
		tok, err := anytok.CountRaw("Bonjour ! Vérification complète sur Go 1.27.4.", "qwen/qwen4-max")
		if err != nil {
			log.Fatalf("self-test failed: %v", err)
		}
		models, err := anytok.ListModels()
		if err != nil {
			log.Fatalf("list models failed: %v", err)
		}
		fmt.Printf("anytok-go-server OK | go=%s | anytok=%s | models=%d | test_tokens=%d\n",
			runtime.Version(), anytok.Version(), len(models), tok)
		return
	}

	mux := http.NewServeMux()

	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":         true,
			"go_version": runtime.Version(),
			"anytok":     anytok.Version(),
		})
	})

	mux.HandleFunc("POST /v1/count-raw", func(w http.ResponseWriter, r *http.Request) {
		t0 := time.Now()
		var req rawCountReq
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		if len(req.Texts) > 0 {
			counts, err := anytok.CountBatch(req.Texts, req.Model)
			if err != nil {
				writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"ok":         true,
				"counts":     counts,
				"elapsed_us": float64(time.Since(t0).Nanoseconds()) / 1000.0,
			})
			return
		}
		n, err := anytok.CountRaw(req.Text, req.Model)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":         true,
			"raw_tokens": n,
			"elapsed_us": float64(time.Since(t0).Nanoseconds()) / 1000.0,
		})
	})

	mux.HandleFunc("POST /v1/xray", func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		model := r.URL.Query().Get("model")
		rep, err := anytok.Xray(body, anytok.CountOptions{Model: model})
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "data": rep})
	})

	mux.HandleFunc("POST /v1/compare", func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		rows, err := anytok.Compare(body, anytok.CompareOptions{})
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "data": rows})
	})

	mux.HandleFunc("POST /v1/fit", func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		model := r.URL.Query().Get("model")
		rep, err := anytok.Fit(body, anytok.FitOptions{Model: model, MaxInputTokens: 4096})
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "data": rep})
	})

	log.Printf("anytok-go-server (%s / anytok v%s) listening on http://%s", runtime.Version(), anytok.Version(), *addr)
	log.Fatal(http.ListenAndServe(*addr, mux))
}

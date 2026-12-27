package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/testcheck"
)

// Exercise the same entry point as startup. No server command test that
// swaps the process arguments or stdout runs in parallel.
func agentCommand(t *testing.T, args ...string) (string, error) {
	t.Helper()
	oldArgs, oldFlags, oldOut := os.Args, flag.CommandLine, os.Stdout
	defer func() { os.Args, flag.CommandLine, os.Stdout = oldArgs, oldFlags, oldOut }()
	os.Args = append([]string{"server"}, args...)
	flag.CommandLine = flag.NewFlagSet("server", flag.ContinueOnError)
	out := testcheck.Must(os.CreateTemp(t.TempDir(), "stdout"))(t)
	defer out.Close()
	os.Stdout = out
	err := run()
	return string(testcheck.Must(os.ReadFile(out.Name()))(t)), err
}

const probeListing = `{"data":[{"id":"served-id","meta":{"n_ctx":8192,"n_ctx_train":131072,"max_output_tokens":96}}]}`

// The peer knows the wire contracts independently of the command. It can
// only return the random receipt if the assistant call was echoed and
// paired with its result in the protocol's own format.
func agentPeer(t *testing.T, alter func(path, stage, body string) string) *httptest.Server {
	t.Helper()
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Path
		respond := func(stage, body string) {
			if alter != nil {
				body = alter(path, stage, body)
			}
			fmt.Fprint(w, body)
		}
		if path == "/v1/models" && r.Method == "GET" {
			respond("models", probeListing)
			return
		}
		var req struct {
			Model    string
			Tools    []map[string]any
			Choice   any `json:"tool_choice"`
			Messages []map[string]any
			Input    []map[string]any
			Max      int `json:"max_tokens"`
			Output   int `json:"max_output_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			w.WriteHeader(400)
			return
		}
		if r.Header.Get("Authorization") != "Bearer fake-secret" || r.Method != "POST" || req.Model != "served-id" {
			t.Errorf("wrong authorization, verb or model on %s", path)
		}
		turns, limit := req.Messages, req.Max
		if path == "/v1/responses" {
			turns, limit = req.Input, req.Output
		}
		if limit != 96 || len(turns) == 0 {
			t.Errorf("wrong output cap or turns on %s", path)
			w.WriteHeader(400)
			return
		}
		if len(turns) == 3 {
			call, result := turns[1], turns[2]
			receipt := ""
			switch path {
			case "/v1/chat/completions":
				if call["role"] == "assistant" && call["tool_calls"].([]any)[0].(map[string]any)["id"] == "abc" && result["role"] == "tool" && result["tool_call_id"] == "abc" {
					receipt = result["content"].(string)
				}
				respond("result", fmt.Sprintf(`{"model":"served-id","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":%q}}]}`, receipt))
			case "/v1/messages":
				block := result["content"].([]any)[0].(map[string]any)
				if call["role"] == "assistant" && call["content"].([]any)[0].(map[string]any)["id"] == "abc" && result["role"] == "user" && block["type"] == "tool_result" && block["tool_use_id"] == "abc" {
					receipt = block["content"].(string)
				}
				respond("result", fmt.Sprintf(`{"model":"served-id","role":"assistant","stop_reason":"end_turn","content":[{"type":"text","text":%q}]}`, receipt))
			case "/v1/responses":
				if call["type"] == "function_call" && call["call_id"] == "abc" && result["type"] == "function_call_output" && result["call_id"] == "abc" {
					receipt = result["output"].(string)
				}
				respond("result", fmt.Sprintf(`{"model":"served-id","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":%q}]}]}`, receipt))
			}
			if receipt == "" {
				t.Errorf("%s missing paired result", path)
			}
			return
		}
		stage, name, city := "forced", "weather", "Oslo"
		choice := fmt.Sprint(req.Choice)
		if len(req.Tools) == 2 {
			stage, name, city = "selection", "local_time", "Paris"
			if strings.Contains(fmt.Sprint(turns), name) || strings.Contains(choice, name) || !strings.Contains(choice, "auto") {
				t.Errorf("selection gave the answer on %s", path)
			}
		} else if len(req.Tools) != 1 || !strings.Contains(choice, name) {
			t.Errorf("expected named forced call on %s", path)
		}
		if !strings.Contains(fmt.Sprint(req.Tools), name) || !strings.Contains(fmt.Sprint(turns), city) {
			t.Errorf("wrong tool definitions or question on %s", path)
		}
		switch path {
		case "/v1/chat/completions":
			respond(stage, fmt.Sprintf(`{"model":"served-id","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":"abc","type":"function","function":{"name":%q,"arguments":"{\"city\":\"%s\"}"}}]}}]}`, name, city))
		case "/v1/messages":
			if r.Header.Get("anthropic-version") == "" {
				t.Error("missing anthropic-version")
			}
			respond(stage, fmt.Sprintf(`{"model":"served-id","role":"assistant","stop_reason":"tool_use","content":[{"type":"tool_use","id":"abc","name":%q,"input":{"city":%q}}]}`, name, city))
		case "/v1/responses":
			respond(stage, fmt.Sprintf(`{"model":"served-id","status":"completed","output":[{"type":"function_call","call_id":"abc","name":%q,"arguments":"{\"city\":\"%s\"}"}]}`, name, city))
		default:
			t.Errorf("unexpected route %s", path)
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(peer.Close)
	return peer
}

func TestServerCheck(t *testing.T) {
	t.Setenv("OVERGO_API_KEY", "fake-secret")
	var stages atomic.Int32
	peer := agentPeer(t, func(path, stage, body string) string { stages.Add(1); return body })
	check := func(url string, extra ...string) (string, error) {
		return agentCommand(t, append([]string{"check", "-server", url, "-budget", "10s"}, extra...)...)
	}
	out := testcheck.Must(check(peer.URL + "/v1"))(t)
	if stages.Load() != 10 {
		t.Fatalf("requests %v", stages.Load())
	}
	for _, word := range []string{"served-id", "8192", "96", "below", "65536", "32000", "claude-code", "opencode", "codex", "forced", "result", "selection"} {
		if !strings.Contains(out, word) {
			t.Fatalf("missing %q in %s", word, out)
		}
	}
	for _, failure := range []struct{ path, stage, from, to string }{
		{"/v1/models", "models", "max_output_tokens", "other"},
		{"/v1/models", "models", "8192", "0"},
		{"/v1/chat/completions", "forced", "Oslo", "Berlin"},
		{"/v1/chat/completions", "forced", `{\"city\":\"Oslo\"}`, `{\"city\":\"Oslo\",\"city\":\"Oslo\"}`},
		{"/v1/messages", "selection", "local_time", "weather"},
		{"/v1/messages", "forced", `{"city":"Oslo"}`, `{"city":"Oslo","extra":true}`},
		{"/v1/responses", "forced", "completed", "incomplete"},
		{"/v1/responses", "selection", "Paris", ""},
		{"/v1/responses", "forced", "served-id", "another"},
		{"/v1/chat/completions", "result", "", `{"model":"served-id","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]}`},
		{"/v1/chat/completions", "forced", "", `{"model":"served-id","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"weather(Oslo)"}}]}`},
		{"/v1/messages", "forced", "", `{"model":"served-id","role":"assistant","stop_reason":"end_turn","content":[{"type":"text","text":"weather(Oslo)"}]}`},
		{"/v1/responses", "forced", "", `{"model":"served-id","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"weather(Oslo)"}]}]}`},
	} {
		broken := agentPeer(t, func(path, stage, body string) string {
			if path == failure.path && stage == failure.stage {
				if failure.from == "" {
					return failure.to
				}
				return strings.ReplaceAll(body, failure.from, failure.to)
			}
			return body
		})
		if out, err := check(broken.URL); err == nil || !strings.Contains(err.Error(), failure.stage) {
			t.Errorf("accepted or misdiagnosed %+v: %s %v", failure, out, err)
		}
	}
	for _, args := range [][]string{{"-budget", "0"}, {"-budget", "1ns"}, {"-max-tokens", "0"}} {
		if _, err := check(peer.URL, args...); err == nil {
			t.Errorf("ignored %v", args)
		}
	}
	denied := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "fake-secret", 401) }))
	defer denied.Close()
	if out, err := check(denied.URL); err == nil || !strings.Contains(err.Error(), "401") || strings.Contains(out+err.Error(), "fake-secret") {
		t.Errorf("authentication diagnostic %q %v", out, err)
	}
}

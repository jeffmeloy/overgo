package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/loop"
	"overgo/internal/testcheck"
)

func newCostTestRepo(t *testing.T, messages ...string) string {
	t.Helper()
	root := t.TempDir()
	git := func(arguments ...string) {
		t.Helper()
		command := exec.CommandContext(t.Context(), "git", arguments...)
		command.Dir = root
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", arguments, err, output)
		}
	}
	git("init", "-q")
	git("config", "user.email", "fixture@example.invalid")
	git("config", "user.name", "fixture")
	for _, message := range messages {
		git("commit", "-q", "--allow-empty", "-m", message)
	}
	return root
}

// TestALandingRecordsItsFullCost reads the cost each landing says back from its trailers and prints, for each worker,
// the steps its landings landed against what they cost, as the owner's review (2026-11-09) asked: benefit against the
// full cost, per worker. Of four landings, two by the local worker land three steps in 4 attempts, 900 s of their wall
// and 120 s of the gate, one names no recorded attempt, and one is from before landings said their cost, which is
// counted apart. A worker is named by its configured name, a later one by the local model it serves, else by its
// command.
func TestALandingRecordsItsFullCost(t *testing.T) {
	t.Parallel()
	root := newCostTestRepo(t,
		"a/old: before costs\n\nLanded-Row: a/old",
		"a/one: one step\n\nCost: said\n\nLanded-Row: a/one\nWorker-Attempts: 3\nWorker-Wall-Seconds: 600\nGate-Wall-Seconds: 60\nWorker: local qwen",
		"a/two,a/three: two steps\n\nLanded-Row: a/two\nLanded-Row: a/three\nWorker-Attempts: 1\nWorker-Wall-Seconds: 300\nGate-Wall-Seconds: 60\nWorker: local qwen",
		"a/four: by hand\n\nLanded-Row: a/four\nWorker-Attempts: 0\nWorker-Wall-Seconds: 0\nGate-Wall-Seconds: 45",
	)
	costs, unsaid, err := landingCosts(t.Context(), root, "2026-11-01")
	testcheck.NoError(t, err)
	var out bytes.Buffer
	printCosts(&out, costs, unsaid)
	report := out.String()
	for _, want := range []string{
		"local qwen: landed 3 steps in 2 landings, 4 worker attempts in 15m0s of their wall, the gate 2m0s\n",
		"no recorded attempt: landed 1 steps in 1 landings, 0 worker attempts in 0s of their wall, the gate 45s\n",
		"1 landings from before landings said their cost are not counted\n",
	} {
		if !strings.Contains(report, want) {
			t.Errorf("the report reads\n%s\nwant a line %q", report, want)
		}
	}
	for command, want := range map[string]string{
		"claude -p": "claude-master-lead",
		"go run ./cmd/loop -local-worker x -local-model qwen": "local qwen",
		"C:/tools/worker.exe -p":                              "worker",
	} {
		level := 1
		if want == "claude-master-lead" {
			level = 0
		}
		if got := workerName("claude-master-lead", level, strings.Fields(command)); got != want {
			t.Errorf("the worker %q at level %d is named %q, want %q", command, level, got, want)
		}
	}
}

// TestLoopCostsReadsTokenTrailersRefusalsAndLocalWorkerUsage verifies end-to-end token tracking:
// workLocally logs aggregated prompt/completion tokens from chat usage responses, and landingCosts/printCosts
// aggregate Worker-Prompt-Tokens / Worker-Completion-Tokens trailers alongside refused-attempt tokens.
func TestLoopCostsReadsTokenTrailersRefusalsAndLocalWorkerUsage(t *testing.T) {
	t.Parallel()
	turn := 0
	route := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		turn++
		w.Header().Set("Content-Type", "application/json")
		if turn == 1 {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{
					"finish_reason": "tool_calls",
					"message": map[string]any{
						"role": "assistant",
						"tool_calls": []map[string]any{{
							"id":   "call_1",
							"type": "function",
							"function": map[string]any{
								"name":      "echo",
								"arguments": `{"text":"hi"}`,
							},
						}},
					},
				}},
				"usage": map[string]any{"prompt_tokens": 300, "completion_tokens": 50},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"finish_reason": "stop",
				"message":       map[string]any{"role": "assistant", "content": "done"},
			}},
			"usage": map[string]any{"prompt_tokens": 450, "completion_tokens": 80},
		})
	}))
	t.Cleanup(route.Close)

	echo := workerTool{
		name:        "echo",
		description: "echo text",
		arguments:   []string{"text"},
		run:         func(args map[string]string) (string, error) { return "ok", nil },
	}
	var workerLog bytes.Buffer
	testcheck.Must(workLocally(t.Context(), route.URL, workerModel{name: "local"}, "the step", []workerTool{echo}, &workerLog))(t)
	if !strings.Contains(workerLog.String(), "local worker: tokens prompt=750 completion=130\n") {
		t.Fatalf("local worker log missing token summary:\n%s", workerLog.String())
	}

	root := newCostTestRepo(t,
		"a/one: one step\n\nLanded-Row: a/one\nWorker-Attempts: 1\nWorker-Wall-Seconds: 120\nGate-Wall-Seconds: 30\nWorker-Prompt-Tokens: 750\nWorker-Completion-Tokens: 130\nWorker: local qwen",
		"a/two: second step\n\nLanded-Row: a/two\nWorker-Attempts: 2\nWorker-Wall-Seconds: 180\nGate-Wall-Seconds: 30\nWorker-Prompt-Tokens: 1250\nWorker-Completion-Tokens: 270\nWorker: local qwen",
	)

	state := filepath.Join(root, ".overgo-runtime")
	testcheck.NoError(t, os.MkdirAll(state, 0o700))
	t0 := "2026-11-30T10:00:00Z"
	t1 := "2026-11-30T10:02:00Z"
	t2 := "2026-11-30T10:05:00Z"
	attempts := []map[string]any{
		{"step": "a/two", "worker": "local qwen", "started": t0},
		{"step": "a/two", "worker": "local qwen", "started": t0, "wall": 60000000000, "prompt_tokens": 800, "completion_tokens": 140},
		// Attempt started after the refusal run_started must not be counted as refused tokens.
		{"step": "a/two", "worker": "local qwen", "started": t2, "wall": 60000000000, "prompt_tokens": 450, "completion_tokens": 130},
		{"step": "a/three", "worker": "local qwen", "started": t0, "wall": 30000000000, "prompt_tokens": 400, "completion_tokens": 100},
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(state, "worker_attempts.json"), testcheck.Must(json.Marshal(attempts))(t), 0o600))
	refusals := []map[string]any{
		{"reference": "a/two", "class": "test", "run_started": t1},
		{"reference": "a/three", "class": "rules"},
		{"reference": "a/four", "class": "vet"},
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(state, "landing_refusals.json"), testcheck.Must(json.Marshal(refusals))(t), 0o600))

	costs, unsaid, err := landingCosts(t.Context(), root, "2026-11-01")
	testcheck.NoError(t, err)
	var out bytes.Buffer
	printCosts(&out, costs, unsaid)
	report := out.String()
	for _, want := range []string{
		"local qwen: landed 2 steps in 2 landings, 3 worker attempts in 5m0s of their wall, the gate 1m0s, 2000 prompt / 400 completion tokens\n",
		"refused attempts: 2 refusals, 1200 prompt / 240 completion tokens\n",
	} {
		if !strings.Contains(report, want) {
			t.Errorf("report missing %q:\n%s", want, report)
		}
	}
}

const tokenHelperEmitEnv = "OVERGO_TEST_EMIT_TOKENS"

// TestRunWorkerRecordsEmittedTokenUsage verifies that execWorld.RunWorker parses structured token usage
// lines from worker stdout and persists them to worker_attempts.json when the worker exits.
func TestRunWorkerRecordsEmittedTokenUsage(t *testing.T) {
	if os.Getenv(tokenHelperEmitEnv) == "1" {
		fmt.Println("local worker: tokens prompt=420 completion=85")
		return
	}
	root := t.TempDir()
	self := testcheck.Must(os.Executable())(t)
	t.Setenv(tokenHelperEmitEnv, "1")
	world := &execWorld{
		root: root,
		config: config{
			Name:   "token-worker",
			Worker: []string{self, "-test.run=^TestRunWorkerRecordsEmittedTokenUsage$"},
		},
	}
	testcheck.Must(world.RunWorker(loop.Step{Item: "demo", ID: "do"}, "prompt", ""))(t)

	var attempts []map[string]any
	raw := testcheck.Must(os.ReadFile(filepath.Join(root, ".overgo-runtime", "worker_attempts.json")))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &attempts))
	var gotPrompt, gotCompletion int
	for _, entry := range attempts {
		if p, ok := entry["prompt_tokens"].(float64); ok && int(p) > gotPrompt {
			gotPrompt = int(p)
		}
		if c, ok := entry["completion_tokens"].(float64); ok && int(c) > gotCompletion {
			gotCompletion = int(c)
		}
	}
	if gotPrompt != 420 || gotCompletion != 85 {
		t.Fatalf("recorded tokens = (%d, %d), want (420, 85); raw=%s", gotPrompt, gotCompletion, raw)
	}
}

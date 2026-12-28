//go:build modeltest

package inference

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/hfrepo"
	"overgo/internal/modelapi"
	"overgo/internal/modelartifact"
	"overgo/internal/modeltest"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
)

func TestFineTunesServeFromTheirSafetensors(t *testing.T) {
	const name = "DR-Tulu2-4B"
	t.Run(name, func(t *testing.T) {
		dir := modeltest.Directory(t, name)
		var receipt hfrepo.SourceReceipt
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("testdata/dr_tulu2_source.json"))(t), &receipt))
		if receipt.Source != "https://huggingface.co/allenai/DR-Tulu2-4B.git" || receipt.Revision != "bde87918a2252548660c1ed7cdb46bc87fc341d9" || len(receipt.Files) != 10 {
			t.Fatal("DR-Tulu2 source pin differs")
		}
		testcheck.Must(receipt.Verify(t.Context(), dir))(t)
		// This operator declaration is separate from the ten publisher files.
		// The shipped generation_config.json sets token IDs only.
		declaration := testcheck.Must(os.ReadFile("testdata/dr_tulu2_sampling.json"))(t)
		installed := testcheck.Must(os.ReadFile(filepath.Join(dir, modelartifact.ModelCardSamplingFile)))(t)
		if !bytes.Equal(installed, declaration) {
			t.Fatal("installed research sampling declaration differs from pinned settings")
		}
		checkResearchVision(t, dir, modeltest.Directory(t, "Qwen3.5-4B"))
		runner := testcheck.Must(openNativeFixtureRunner(t, dir, OpenOptions{}))(t)
		defer runner.Close()
		if runner.SpeculatesByDefault() {
			t.Fatal("checkpoint has no draft weights")
		}
		policy := runner.RuntimePolicy()
		// Ai2 dr-tulu2 9ef5fd0, drtulu2-client/drtulu2/configs/browsecomp-plus.json.
		for _, p := range []sampling.Policy{policy.Interactive.Sampling, policy.Serving.Sampling} {
			if p.Temperature != 1 || p.TopP != .95 || p.TopK != 20 || p.MinP != 0 || p.PresencePenalty != 1.5 || p.RepeatPenalty != 1 || p.RepeatLastN == 0 {
				t.Fatalf("research sampling differs from publisher: %+v", p)
			}
		}
		t.Logf("model %s sampling policy %s", receipt.Revision, policy.ID)
		checkResearchPrompts(t, runner)
	})
}

// Compare the entire vision catalog in both directions. Language-only
// training is not itself evidence that the image tower was retained.
func checkResearchVision(t *testing.T, dir, base string) {
	t.Helper()
	type payload struct {
		id    artifact.ID
		dtype string
		shape []uint64
	}
	vision := func(path string) map[string]payload {
		repo := testcheck.Must(hfrepo.Open(path))(t)
		defer repo.Close()
		out := map[string]payload{}
		for name, tensor := range repo.Tensors.Tensors {
			if !strings.HasPrefix(name, "model.visual.") {
				continue
			}
			id, n, err := artifact.Identify(artifact.KindFile, tensor.Reader())
			testcheck.NoError(t, err)
			if n != uint64(tensor.Size()) {
				t.Fatal("incomplete vision tensor", name)
			}
			out[name] = payload{id, tensor.DType, tensor.Shape}
		}
		return out
	}
	want, got := vision(base), vision(dir)
	if len(want) == 0 || len(want) != len(got) {
		t.Fatalf("vision tensors base %d fine-tune %d", len(want), len(got))
	}
	for name, w := range want {
		if g := got[name]; g.id != w.id || g.dtype != w.dtype || !slices.Equal(w.shape, g.shape) {
			t.Fatalf("vision tensor %s differs, verify the base revision before interpreting this", name)
		}
	}
	t.Logf("%d identical vision tensor payloads", len(got))
}

func checkResearchPrompts(t *testing.T, r *Runner) {
	t.Helper()
	tool := toolWeatherDefinition()
	tool.Function.Parameters["properties"].(map[string]any)["city"] = map[string]any{"description": "City name", "type": "string"}
	initial := []modelapi.ChatMessage{{Role: "system", Content: "Be concise."}, {Role: "user", Content: "Weather in Paris?"}}
	history := append(slices.Clone(initial), modelapi.ChatMessage{Role: "assistant", ReasoningContent: "Check the weather.", ToolCalls: []modelapi.ChatToolCall{{ID: "call_1", Type: "function", Function: modelapi.ChatToolFunction{Name: "weather", Arguments: `{"city":"Paris"}`}}}},
		modelapi.ChatMessage{Role: "tool", Content: "sunny", ToolCallID: "call_1"})
	const generation = "<|im_start|>assistant\n<think>\n"
	const plain = "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n" + generation
	manual := []modelapi.ChatTool{tool}
	for _, c := range []struct {
		name     string
		messages []modelapi.ChatMessage
		tools    []modelapi.ChatTool
		thinking bool
		want     string
	}{
		{"plain", initial, nil, true, plain},
		{"thinking-off", initial, nil, false, plain + "\n</think>\n\n"},
		{"tools", initial, manual, true, hermesToolOracle(false)},
		{"tool-result", history, manual, true, strings.Replace(hermesToolOracle(true), "<think>\n\n</think>", "<think>\nCheck the weather.\n</think>", 1)},
	} {
		t.Run(c.name, func(t *testing.T) {
			prompt := testcheck.Must(r.FormatChatWithOptions(c.messages, modelapi.ChatFormatOptions{Tools: c.tools, AddGenerationPrompt: true, EnableThinking: c.thinking}))(t)
			if prompt != c.want {
				t.Fatalf("rendered %q, want %q", prompt, c.want)
			}
			sampler := testcheck.Must(sampling.New(r.RuntimePolicy().Serving.Sampling.Config()))(t)
			generated := 0
			_, _, err := r.Generate(t.Context(), prompt, modelapi.GenerateOptions{MaxNewTokens: 8, Sampler: sampler, OnToken: func(modelapi.TokenEvent) error { generated++; return nil }, OnDraftSpan: func(int, int) { t.Error("unexpected draft") }})
			testcheck.NoError(t, err)
			if generated < 1 || generated > 8 {
				t.Fatalf("generated %d tokens outside the request", generated)
			}
			t.Logf("generated %d tokens", generated)
		})
	}
}

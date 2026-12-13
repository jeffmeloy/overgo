//go:build modeltest

package inference

import (
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
)

func TestNativeQwen35ChatTemplateMatchesPinnedOracle(t *testing.T) {
	runner := testcheck.Must(openFixtureRunner(t, modeltest.Directory(t, qwen35Fixture), 0))(t)
	defer runner.Close()
	got := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "Hello"},
	}))(t)
	want := "<|im_start|>system\nBe concise.<|im_end|>\n" +
		"<|im_start|>user\nHello<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n"
	if got != want {
		t.Fatalf("native Qwen3.5 Jinja prompt = %q, want %q", got, want)
	}
}

func TestNativeQwen35ToolChatTemplateMatchesPinnedOracle(t *testing.T) {
	runner := testcheck.Must(openFixtureRunner(t, modeltest.Directory(t, qwen35Fixture), 0))(t)
	defer runner.Close()
	tool := toolWeatherDefinition()
	tool.Function.Parameters["properties"].(map[string]any)["city"] = map[string]any{
		"description": "City name",
		"type":        "string",
	}
	got := testcheck.Must(runner.FormatChatWithOptions(
		[]modelapi.ChatMessage{
			{Role: "system", Content: "Be concise."},
			{Role: "user", Content: "Weather in Paris?"},
		},
		modelapi.ChatFormatOptions{
			Tools:               []modelapi.ChatTool{tool},
			AddGenerationPrompt: true,
			EnableThinking:      true,
		},
	))(t)
	want := hermesToolOracle(false)
	if got != want {
		t.Fatalf("native Qwen3.5 tool Jinja prompt = %q, want %q", got, want)
	}
	got = testcheck.Must(runner.FormatChatWithOptions(
		[]modelapi.ChatMessage{
			{Role: "system", Content: "Be concise."},
			{Role: "user", Content: "Weather in Paris?"},
			{
				Role: "assistant",
				ToolCalls: []modelapi.ChatToolCall{{
					ID:   "call_1",
					Type: "function",
					Function: modelapi.ChatToolFunction{
						Name:      "weather",
						Arguments: `{"city":"Paris"}`,
					},
				}},
			},
			{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
		},
		modelapi.ChatFormatOptions{
			Tools:               []modelapi.ChatTool{tool},
			AddGenerationPrompt: true,
			EnableThinking:      true,
		},
	))(t)
	want = hermesToolOracle(true)
	if got != want {
		t.Fatalf(
			"native Qwen3.5 tool-history Jinja prompt = %q, want %q",
			got,
			want,
		)
	}
}

func TestNativeBonsaiChatTemplateMatchesPinnedOracle(t *testing.T) {
	runner := testcheck.Must(openFixtureRunner(t, modeltest.Directory(t, bonsaiFixture), 0))(t)
	defer runner.Close()
	got := testcheck.Must(runner.FormatChat([]modelapi.ChatMessage{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "Hello"},
	}))(t)
	want := "<|im_start|>system\nBe concise.<|im_end|>\n" +
		"<|im_start|>user\nHello<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n"
	if got != want {
		t.Fatalf("native Bonsai Jinja prompt = %q, want %q", got, want)
	}
}

func TestNativeBonsaiToolChatTemplateMatchesPinnedOracle(t *testing.T) {
	runner := testcheck.Must(openFixtureRunner(t, modeltest.Directory(t, bonsaiFixture), 0))(t)
	defer runner.Close()
	tool := toolWeatherDefinition()
	tool.Function.Parameters["properties"].(map[string]any)["city"] = map[string]any{
		"description": "City name",
		"type":        "string",
	}
	got := testcheck.Must(runner.FormatChatWithOptions(
		[]modelapi.ChatMessage{
			{Role: "system", Content: "Be concise."},
			{Role: "user", Content: "Weather in Paris?"},
			{
				Role: "assistant",
				ToolCalls: []modelapi.ChatToolCall{{
					ID:   "call_1",
					Type: "function",
					Function: modelapi.ChatToolFunction{
						Name:      "weather",
						Arguments: `{"city":"Paris"}`,
					},
				}},
			},
			{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
		},
		modelapi.ChatFormatOptions{
			Tools:               []modelapi.ChatTool{tool},
			AddGenerationPrompt: true,
			EnableThinking:      true,
		},
	))(t)
	want := hermesToolOracle(true)
	if got != want {
		t.Fatalf(
			"native Bonsai tool-history Jinja prompt = %q, want %q",
			got,
			want,
		)
	}
}
